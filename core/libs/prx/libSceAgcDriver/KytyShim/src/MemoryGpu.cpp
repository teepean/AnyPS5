#include "kernel/memory.h"

#include "MemoryShim.hpp"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/scout.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"
#include "common/timer.h"

#include <atomic>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace Libs::LibKernel::Memory {

static Graphics::RenderContext* g_gpu_resources = nullptr;

static Graphics::RenderContext& GetGpuResources() {
	if (g_gpu_resources == nullptr) Shim::Fail("KytyShim memory: a GPU memory call came before InstallGpuResources\n");
	return *g_gpu_resources;
}

static bool IsGpuAddressRange(uint64_t vaddr, uint64_t size) {
	return Graphics::GuestRange {vaddr, size}.Valid();
}

static void MapGpuRange(uint64_t vaddr, uint64_t size) {
	if (g_gpu_resources == nullptr || !IsGpuAddressRange(vaddr, size)) return;
	g_gpu_resources->MapMemory(vaddr, size);
}

static void UnmapGpuRange(uint64_t vaddr, uint64_t size) {
	if (g_gpu_resources == nullptr || !IsGpuAddressRange(vaddr, size)) return;
	g_gpu_resources->UnmapMemory(vaddr, size);
}

bool TryPrepareHostWrite(uint64_t vaddr, uint64_t size) {
	return g_gpu_resources != nullptr && IsGpuAddressRange(vaddr, size) && g_gpu_resources->InvalidateMemory(vaddr, size);
}

bool TryPrepareHostOverwrite(uint64_t vaddr, uint64_t size) {
	return g_gpu_resources != nullptr && IsGpuAddressRange(vaddr, size) && g_gpu_resources->InvalidateMemoryForWrite(vaddr, size);
}

bool TryPrepareHostImageWrite(uint64_t vaddr, uint64_t size) {
	return TryPrepareHostWrite(vaddr, size);
}

void NoteGameFree(uint64_t vaddr, uint64_t size) {
	uint64_t first = 0;
	uint64_t end = 0;
	if (g_gpu_resources != nullptr && size != 0 && IsGpuAddressRange(vaddr, size) && g_gpu_resources->WatchedSpan(vaddr, size, &first, &end)) {
		g_gpu_resources->FreedByGame(vaddr, size);
	}
}

void DropHotReadsBacking(uint64_t, uint64_t) {}

void NoteEmulatorWrite(uint64_t vaddr, uint64_t size) {
	if (g_gpu_resources != nullptr) {
		g_gpu_resources->GetBufferCache().NoteHostWrite(vaddr, size);
		g_gpu_resources->GetTextureCache().NoteMetadataWrite(vaddr, size);
		g_gpu_resources->GetStrictWatch().InvalidateMemory(vaddr, size);
	}
	Graphics::Scout::NoteHostWriteIfOn(vaddr, size);
}

bool TryWriteBacking(uint64_t vaddr, const void* data, uint64_t size) {
	const bool written = Shim::TryWriteBackedRuns(vaddr, data, size);
	if (written) NoteEmulatorWrite(vaddr, size);
	return written;
}

bool TryWriteBackingQwords(uint64_t vaddr, const uint64_t* values, uint32_t count, uint64_t stride) {
	const bool written = Shim::TryWriteBackedQwords(vaddr, values, count, stride);
	if (written && count != 0) NoteEmulatorWrite(vaddr, uint64_t {count - 1u} * stride + sizeof(uint64_t));
	return written;
}

static bool IsGpuCleanBacking(uint64_t vaddr, uint64_t size) {
	if (g_gpu_resources != nullptr && IsGpuAddressRange(vaddr, size)) {
		auto& buffers = GetGpuResources().GetBufferCache();
		if (!Graphics::GuestGpu::IsGpuThread() || (buffers.MayBeGpuModified(vaddr, size) && buffers.HasGpuDirtyBytes(vaddr, size)) ||
		    GetGpuResources().GetTextureCache().IsRegionGpuModified(vaddr, size)) {
			return false;
		}
	}
	return true;
}

bool TryReadGpuCleanBacking(uint64_t vaddr, void* data, uint64_t size) {
	return IsGpuCleanBacking(vaddr, size) && TryReadBacking(vaddr, data, size);
}

bool GpuCleanBackingEquals(uint64_t vaddr, const void* expected, uint64_t size, bool (*equal)(const void*, const void*, uint64_t)) {
	if (!IsGpuCleanBacking(vaddr, size)) return false;
	if (const void* backing = FindBackingPointer(vaddr, size); backing != nullptr) {
		return equal != nullptr ? equal(backing, expected, size) : std::memcmp(backing, expected, size) == 0;
	}
	thread_local std::vector<uint8_t> bytes;
	bytes.resize(size);
	return TryReadBacking(vaddr, bytes.data(), size) && std::memcmp(bytes.data(), expected, size) == 0;
}

uint64_t WatchStrictRead(uint64_t vaddr, uint64_t size) {
	return g_gpu_resources != nullptr && IsGpuAddressRange(vaddr, size) ? GetGpuResources().GetStrictWatch().Watch(vaddr, size) : 0;
}

bool GpuCleanBackingEqualsSince(uint64_t vaddr, const void* expected, uint64_t size, uint64_t version, bool (*equal)(const void*, const void*, uint64_t)) {
	const auto* backing = static_cast<const uint8_t*>(FindBackingPointer(vaddr, size));
	if (version == 0 || backing == nullptr || g_gpu_resources == nullptr) return GpuCleanBackingEquals(vaddr, expected, size, equal);
	if (!IsGpuCleanBacking(vaddr, size)) return false;
	thread_local std::vector<std::pair<uint64_t, uint64_t>> runs;
	GetGpuResources().GetStrictWatch().Changed(vaddr, size, version, runs);
	const auto* recorded = static_cast<const uint8_t*>(expected);
	for (const auto& [offset, bytes] : runs) {
		if (equal != nullptr ? !equal(backing + offset, recorded + offset, bytes) : std::memcmp(backing + offset, recorded + offset, bytes) != 0) {
			return false;
		}
	}
	return true;
}

// yotei/debug-markers: synchronous readbacks the execute thread makes while reading shader specialization memory
// (TryReadBufferBacking), counted with their wall time in the [kyty-resolve] summary
std::atomic<uint64_t> g_execute_sync_readbacks {0};
std::atomic<uint64_t> g_execute_sync_readback_ns {0};
std::atomic<uint64_t> g_execute_sync_readback_ns_total {0};   // never reset (per-program deltas, KYTY_MAT_PROFILE_HASH)
uint64_t ExecuteSyncReadbackNsTotal() {
	return g_execute_sync_readback_ns_total.load(std::memory_order_relaxed);
}
std::pair<uint64_t, uint64_t> TakeExecuteSyncReadbacks() {
	return {g_execute_sync_readbacks.exchange(0, std::memory_order_relaxed),
	        g_execute_sync_readback_ns.exchange(0, std::memory_order_relaxed)};
}

bool TryReadBufferBacking(uint64_t vaddr, void* data, uint64_t size) {
	if (g_gpu_resources != nullptr && IsGpuAddressRange(vaddr, size)) {
		if (!Graphics::GuestGpu::IsGpuThread()) return false;
		auto& buffers = GetGpuResources().GetBufferCache();
		if (buffers.HasGpuDirtyBytes(vaddr, size)) {
			if (buffers.TryReadMirroredGpuWrites(vaddr, data, size)) return true;
			const auto begin = Common::SteadyNs();
			buffers.ReadMemory(vaddr, size);
			g_execute_sync_readback_ns.fetch_add(Common::SteadyNs() - begin, std::memory_order_relaxed);
			g_execute_sync_readback_ns_total.fetch_add(Common::SteadyNs() - begin, std::memory_order_relaxed);
			g_execute_sync_readbacks.fetch_add(1, std::memory_order_relaxed);
		}
	}
	return TryReadBacking(vaddr, data, size);
}

bool GuestRangeWatched(uint64_t vaddr, uint64_t size) {
	uint64_t first = 0;
	uint64_t end = 0;
	return g_gpu_resources != nullptr && IsGpuAddressRange(vaddr, size) && g_gpu_resources->WatchedSpan(vaddr, size, &first, &end);
}

bool MayBeGpuWritten(uint64_t vaddr, uint64_t size) {
	return g_gpu_resources != nullptr && IsGpuAddressRange(vaddr, size) && GetGpuResources().GetBufferCache().MayBeGpuModified(vaddr, size);
}

bool HasGpuWrittenBytes(uint64_t vaddr, uint64_t size) {
	return g_gpu_resources != nullptr && IsGpuAddressRange(vaddr, size) && Graphics::GuestGpu::IsGpuThread() &&
	       GetGpuResources().GetBufferCache().MayBeGpuModified(vaddr, size) && GetGpuResources().GetBufferCache().HasGpuDirtyBytes(vaddr, size);
}

bool MayFaultOnGpuRead(uint64_t vaddr, uint64_t size) {
	if (g_gpu_resources == nullptr || !IsGpuAddressRange(vaddr, size)) return false;
	auto& buffers = GetGpuResources().GetBufferCache();
	return buffers.MayBeGpuModified(vaddr, size) && buffers.IsRegionGpuModified(vaddr, size);
}

bool ReplayableGpuRead(uint64_t vaddr, uint64_t size) {
	if (g_gpu_resources == nullptr || !IsGpuAddressRange(vaddr, size)) return false;
	auto& buffers = GetGpuResources().GetBufferCache();
	return buffers.MayBeGpuModified(vaddr, size) && buffers.IsRegionGpuModified(vaddr, size) && buffers.NoGpuBytesNow(vaddr, size) &&
	       !GetGpuResources().GetTextureCache().IsRegionGpuModified(vaddr, size);
}

void NoteReplayedGpuRead() {
	Graphics::BufferCache::NoteReplayedRead();
}

bool TextureGpuModified(uint64_t vaddr, uint64_t size) {
	return g_gpu_resources != nullptr && g_gpu_resources->GetTextureCache().IsRegionGpuModified(vaddr, size);
}

void AllowReplayAfterReadback() {
	Graphics::BufferCache::AllowReplayAfterReadback();
}

bool TakeReplayAfterReadback(uint64_t* begin, uint64_t* end) {
	return Graphics::BufferCache::TakeReplayAfterReadback(begin, end);
}

void FinishReplayAfterReadback(bool replayed) {
	Graphics::BufferCache::NoteReplayAfterReadback(replayed);
	if (!replayed && g_gpu_resources != nullptr) {
		g_gpu_resources->GetBufferCache().WaitReadbackRelease();
	}
}

bool TryReadAroundGpuWrites(uint64_t vaddr, void* data, uint64_t size) {
	if (g_gpu_resources == nullptr || !IsGpuAddressRange(vaddr, size) || !Graphics::GuestGpu::IsGpuThread()) return false;
	auto& buffers = GetGpuResources().GetBufferCache();
	if (!buffers.MayBeGpuModified(vaddr, size) || !buffers.IsRegionGpuModified(vaddr, size) || GetGpuResources().GetTextureCache().IsRegionGpuModified(vaddr, size)) {
		return false;
	}
	if (buffers.HasGpuDirtyBytes(vaddr, size)) return buffers.TryReadMirroredGpuWrites(vaddr, data, size);
	return TryReadBacking(vaddr, data, size);
}

namespace {

struct AheadAroundCounters {
	std::atomic<uint64_t> read {0};
	std::atomic<uint64_t> gpu_bytes {0};
	std::atomic<uint64_t> image_page {0};
	// yotei/debug-markers: execute-side walker loads on pages that may fault, by outcome, and the GPU waits of the
	// mirrored reads.
	std::atomic<uint64_t> here_unprotected {0};
	std::atomic<uint64_t> here_not_gpu {0};
	std::atomic<uint64_t> here_texture {0};
	std::atomic<uint64_t> here_mirror_ok {0};
	std::atomic<uint64_t> here_mirror_failed {0};
	std::atomic<uint64_t> here_backing {0};
	std::atomic<uint64_t> mirror_waits {0};
	std::atomic<uint64_t> mirror_wait_ns {0};
	std::atomic<uint64_t> pages_backing {0};
	std::atomic<uint64_t> pages_per_load {0};
	std::atomic<uint64_t> line_fast_pages {0};
	std::atomic<uint64_t> line_fast_loads {0};
	std::atomic<uint64_t> load_samples {0};
	std::atomic<uint64_t> load_sample_ns {0};
	std::atomic<uint64_t> loads_here {0};
};

AheadAroundCounters g_ahead_around;

}

const uint8_t* FindAheadAroundBackingPage(uint64_t vaddr) {
	constexpr uint64_t PageSize = 4096;
	const auto         page     = vaddr & ~(PageSize - 1);
	if (g_gpu_resources == nullptr || !IsGpuAddressRange(page, PageSize)) return nullptr;
	if (GetGpuResources().GetTextureCache().MayHoldImages(page, PageSize)) {
		g_ahead_around.image_page.fetch_add(1, std::memory_order_relaxed);
		return nullptr;
	}
	return static_cast<const uint8_t*>(FindBackingPointer(page, PageSize));
}

// yotei/debug-markers (KYTY_AHEAD_STALE_GPU_READS=1): an ahead walker load on bytes the GPU wrote reads the guest
// backing instead of failing the resolution. The backing holds the value the last mirrored read wrote back (usually
// the previous frame's), so it is a prediction: the load is recorded like any other read around GPU writes, and
// Execute's revalidation (GuestReadLog::StillValid) reads those bytes again through the mirror and compares every
// byte, resolving again on a difference ("GPU write since the read around it").
bool AheadStaleGpuReads() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_AHEAD_STALE_GPU_READS");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

bool TryReadAroundGpuWritesAhead(uint64_t vaddr, void* data, uint64_t size, const uint8_t* page_backing) {
	if (page_backing == nullptr || g_gpu_resources == nullptr || ((vaddr ^ (vaddr + size - 1)) & ~uint64_t {0xfff}) != 0) {
		return false;
	}
	if (!GetGpuResources().GetBufferCache().NoGpuBytesNow(vaddr, size)) {
		g_ahead_around.gpu_bytes.fetch_add(1, std::memory_order_relaxed);
		if (!AheadStaleGpuReads()) return false;
	}
	std::memcpy(data, page_backing + (vaddr & 0xfffu), size);
	g_ahead_around.read.fetch_add(1, std::memory_order_relaxed);
	return true;
}

AheadAroundReads TakeAheadAroundReads() {
	return {.read               = g_ahead_around.read.exchange(0, std::memory_order_relaxed),
	        .gpu_bytes          = g_ahead_around.gpu_bytes.exchange(0, std::memory_order_relaxed),
	        .image_page         = g_ahead_around.image_page.exchange(0, std::memory_order_relaxed),
	        .here_unprotected   = g_ahead_around.here_unprotected.exchange(0, std::memory_order_relaxed),
	        .here_not_gpu       = g_ahead_around.here_not_gpu.exchange(0, std::memory_order_relaxed),
	        .here_texture       = g_ahead_around.here_texture.exchange(0, std::memory_order_relaxed),
	        .here_mirror_ok     = g_ahead_around.here_mirror_ok.exchange(0, std::memory_order_relaxed),
	        .here_mirror_failed = g_ahead_around.here_mirror_failed.exchange(0, std::memory_order_relaxed),
	        .here_backing       = g_ahead_around.here_backing.exchange(0, std::memory_order_relaxed),
	        .mirror_waits       = g_ahead_around.mirror_waits.exchange(0, std::memory_order_relaxed),
	        .mirror_wait_ns     = g_ahead_around.mirror_wait_ns.exchange(0, std::memory_order_relaxed),
	        .pages_backing      = g_ahead_around.pages_backing.exchange(0, std::memory_order_relaxed),
	        .pages_per_load     = g_ahead_around.pages_per_load.exchange(0, std::memory_order_relaxed),
	        .line_fast_pages    = g_ahead_around.line_fast_pages.exchange(0, std::memory_order_relaxed),
	        .line_fast_loads    = g_ahead_around.line_fast_loads.exchange(0, std::memory_order_relaxed),
	        .load_samples       = g_ahead_around.load_samples.exchange(0, std::memory_order_relaxed),
	        .load_sample_ns     = g_ahead_around.load_sample_ns.exchange(0, std::memory_order_relaxed),
	        .loads_here         = g_ahead_around.loads_here.exchange(0, std::memory_order_relaxed)};
}

void NoteMirrorReadWait(uint64_t ns) {
	g_ahead_around.mirror_waits.fetch_add(1, std::memory_order_relaxed);
	g_ahead_around.mirror_wait_ns.fetch_add(ns, std::memory_order_relaxed);
}

const uint8_t* FindAroundBackingPage(uint64_t vaddr) {
	constexpr uint64_t PageSize = 4096;
	const auto page = vaddr & ~(PageSize - 1);
	if (g_gpu_resources == nullptr || !IsGpuAddressRange(page, PageSize) || !Graphics::GuestGpu::IsGpuThread()) return nullptr;
	auto& buffers = GetGpuResources().GetBufferCache();
	if (!buffers.MayBeGpuModified(page, PageSize) || !buffers.IsRegionGpuModified(page, PageSize) || GetGpuResources().GetTextureCache().IsRegionGpuModified(page, PageSize)) {
		return nullptr;
	}
	return static_cast<const uint8_t*>(FindBackingPointer(page, PageSize));
}

bool TryReadAroundGpuWritesOnPage(uint64_t vaddr, void* data, uint64_t size, const uint8_t* page_backing) {
	auto& buffers = GetGpuResources().GetBufferCache();
	if (buffers.HasGpuDirtyBytes(vaddr, size)) return buffers.TryReadMirroredGpuWrites(vaddr, data, size);
	std::memcpy(data, page_backing + (vaddr & 0xfffu), size);
	return true;
}

void WriteBacking(uint64_t vaddr, const void* data, uint64_t size) noexcept {
	if (!TryWriteBacking(vaddr, data, size)) {
		Shim::Fail("KytyShim memory: required backing write failed, addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n", vaddr, size);
	}
}

void InvalidateMemory(uint64_t vaddr, uint64_t size) {
	if (size == 0) return;
	(void)GetGpuResources().InvalidateMemory(vaddr, size);
}

#if defined(ANYPS5_KYTY)
namespace {

bool LineFast() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_WALKER_LINE_FAST");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

Graphics::ShaderRecompiler::IR::SrtWalkerPage WalkerGuestPage(uint64_t address, bool ahead, const uint8_t*& backing) {
	constexpr uint64_t PageSize = 4096;
	backing = nullptr;
	if (!MayFaultOnGpuRead(address & ~(PageSize - 1), PageSize)) {
		return Graphics::ShaderRecompiler::IR::SrtWalkerPage::Direct;
	}
	if (!Graphics::GuestGpu::IsGpuThread()) {
		if (!ahead) return Graphics::ShaderRecompiler::IR::SrtWalkerPage::Direct;
		backing = FindAheadAroundBackingPage(address);
		return Graphics::ShaderRecompiler::IR::SrtWalkerPage::PerLoad;
	}
	if (ahead) return Graphics::ShaderRecompiler::IR::SrtWalkerPage::Direct;
	// yotei/debug-markers (KYTY_WALKER_PAGE_BACKING=1): classify the page once per walk. A page without GPU-dirty bytes
	// and without a GPU-modified texture region reads every dword from its backing view, which is what the per-dword
	// path returns for each of them; the walk runs on this thread, so no byte of the page turns GPU-dirty during it,
	// and the walker resets its page cache at the start of every walk. Other pages keep the per-load path.
	static const bool page_backing = [] {
		const char* value = std::getenv("KYTY_WALKER_PAGE_BACKING");
		return value != nullptr && value[0] == '1';
	}();
	if (page_backing) {
		const auto page = address & ~(PageSize - 1);
		if (const uint8_t* view = FindAroundBackingPage(page);
		    view != nullptr && !GetGpuResources().GetBufferCache().HasGpuDirtyBytes(page, PageSize)) {
			backing = view;
			g_ahead_around.pages_backing.fetch_add(1, std::memory_order_relaxed);
			return Graphics::ShaderRecompiler::IR::SrtWalkerPage::Backing;
		}
	}
	g_ahead_around.pages_per_load.fetch_add(1, std::memory_order_relaxed);
	// yotei/debug-markers (KYTY_WALKER_LINE_FAST=1): a per-load page whose bytes have no pending in-place GPU write and
	// no GPU-modified texture region keeps its backing view; each load then reads a dword whose 64-byte line the
	// buffer cache has no GPU-dirty byte on straight from that view (what the per-dword path returns for it) and
	// takes the per-dword path otherwise. Within a walk no line of the page turns GPU-dirty (only this thread records
	// GPU writes), lines only turn clean, and the walker classifies every page again in its next walk.
	if (LineFast()) {
		const auto page = address & ~(PageSize - 1);
		auto&      gpu  = GetGpuResources();
		if (gpu.GetBufferCache().InPlaceGpuWriteTick(page, PageSize) == 0 &&
		    !gpu.GetTextureCache().IsRegionGpuModified(page, PageSize)) {
			backing = static_cast<const uint8_t*>(FindBackingPointer(page, PageSize));
			if (backing != nullptr) g_ahead_around.line_fast_pages.fetch_add(1, std::memory_order_relaxed);
		}
	}
	return Graphics::ShaderRecompiler::IR::SrtWalkerPage::PerLoad;
}

bool WalkerGuestReadHere(uint64_t address, uint32_t& value, const uint8_t* backing);

bool WalkerGuestRead(uint64_t address, uint32_t& value, bool ahead, const uint8_t* backing) {
	if (ahead) return TryReadAroundGpuWritesAhead(address, &value, sizeof(value), backing);
	g_ahead_around.loads_here.fetch_add(1, std::memory_order_relaxed);
	thread_local uint32_t sample = 0;
	if ((++sample & 63u) != 0) return WalkerGuestReadHere(address, value, backing);
	const auto begin = Common::SteadyNs();
	const bool ok    = WalkerGuestReadHere(address, value, backing);
	g_ahead_around.load_sample_ns.fetch_add(Common::SteadyNs() - begin, std::memory_order_relaxed);
	g_ahead_around.load_samples.fetch_add(1, std::memory_order_relaxed);
	return ok;
}

bool WalkerGuestReadHere(uint64_t address, uint32_t& value, const uint8_t* backing) {
	if (backing != nullptr && !GetGpuResources().GetBufferCache().HasTrackedGpuDirtyBytes(address, sizeof(value))) {
		std::memcpy(&value, backing + (address & 0xfffu), sizeof(value));
		g_ahead_around.line_fast_loads.fetch_add(1, std::memory_order_relaxed);
		return true;
	}
	// Same decisions as MayFaultOnGpuRead && TryReadAroundGpuWrites, counted by outcome (yotei/debug-markers).
	if (!MayFaultOnGpuRead(address, sizeof(value))) {
		g_ahead_around.here_unprotected.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	if (g_gpu_resources == nullptr || !IsGpuAddressRange(address, sizeof(value)) || !Graphics::GuestGpu::IsGpuThread()) return false;
	auto& buffers = GetGpuResources().GetBufferCache();
	if (!buffers.MayBeGpuModified(address, sizeof(value)) || !buffers.IsRegionGpuModified(address, sizeof(value))) {
		g_ahead_around.here_not_gpu.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	if (GetGpuResources().GetTextureCache().IsRegionGpuModified(address, sizeof(value))) {
		g_ahead_around.here_texture.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	if (buffers.HasGpuDirtyBytes(address, sizeof(value))) {
		const bool ok = buffers.TryReadMirroredGpuWrites(address, &value, sizeof(value));
		(ok ? g_ahead_around.here_mirror_ok : g_ahead_around.here_mirror_failed).fetch_add(1, std::memory_order_relaxed);
		return ok;
	}
	g_ahead_around.here_backing.fetch_add(1, std::memory_order_relaxed);
	return TryReadBacking(address, &value, sizeof(value));
}

}
#endif

void InstallGpuResources(Graphics::RenderContext* resources) noexcept {
	if (resources != nullptr && g_gpu_resources != nullptr) Shim::Fail("KytyShim memory: InstallGpuResources called twice\n");
	if (resources == nullptr) Shim::SetGpuRangeHooks(nullptr, nullptr);
	g_gpu_resources = resources;
	if (resources != nullptr) Shim::SetGpuRangeHooks(&MapGpuRange, &UnmapGpuRange);
#if defined(ANYPS5_KYTY)
	if (resources != nullptr) {
		Graphics::ShaderRecompiler::IR::SetSrtWalkerGuestMemory({&WalkerGuestPage, &WalkerGuestRead});
	}
#endif
}

bool HandleGpuFault(Graphics::PageFaultAccess access, uint64_t fault_vaddr) noexcept {
	return g_gpu_resources != nullptr && g_gpu_resources->HandleFault(access, fault_vaddr);
}

}
