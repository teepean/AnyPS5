#include <ctime>
#include "graphics/host_gpu/renderer/cache/bufferCache.h"

#include "common/alignment.h"
#include "gpu_tiler_shaders/buffer_scatter_spv.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/hackNotice.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/spscQueue.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/scout.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/execHelpers.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <dlfcn.h>
#include <execinfo.h>
#include <mutex>
#include <atomic>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_set>
#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"
#include <utility>
#include <vector>

namespace Libs::Graphics {
extern std::array<std::atomic<uint64_t>, 3> g_rbq_refused;
extern std::array<std::atomic<uint64_t>, 2> g_rbq_tick;


namespace {

// KYTY_LANES: the semaphore waits of a submission outside the scheduler (the readback queue) for per-lane ticks
struct LaneWaits {
	LaneWaits(const MasterSemaphore& master, const LaneTicks& ticks, vk::PipelineStageFlags stage) {
		for (uint32_t lane = 0; lane < master.LaneCount(); lane++) {
			if (ticks.ticks[lane] != 0) {
				semaphores[count] = master.Handle(lane);
				values[count]     = ticks.ticks[lane];
				stages[count++]   = stage;
			}
		}
	}
	std::array<vk::Semaphore, MaxLanes>          semaphores {};
	std::array<uint64_t, MaxLanes>               values {};
	std::array<vk::PipelineStageFlags, MaxLanes> stages {};
	uint32_t                                     count = 0;
};

constexpr uint64_t MiB           = 1024 * 1024;
constexpr uint64_t GdsBufferSize = 64 * 1024;

std::pair<Buffer*, uint64_t> UploadMemory(GraphicContext& graphics, CommandScheduler& scheduler,
                                        StreamBuffer& staging, uint64_t size, uint64_t alignment,
                                        vk::BufferUsageFlags usage, const auto& write,
                                        bool wait = true) {
	const auto [mapped, offset] = staging.Map(size, alignment, wait);
	if (mapped != nullptr) {
		write(mapped, offset);
		staging.Commit();
		return {&staging, offset};
	}

	auto temporary = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Upload, 0,
	                                         usage, size);
	write(temporary->Mapped().data(), 0);
	temporary->Flush(0, size);
	auto* buffer = temporary.get();
	scheduler.DeferHostOperation([owner = std::move(temporary)]() mutable { owner.reset(); });
	return {buffer, 0};
}

constexpr uint64_t ReadAheadLimit = 256 * 1024;

struct ReadbackStats {
	std::atomic<uint64_t> cp_reads {0};
	std::atomic<uint64_t> cp_ns {0};
	std::atomic<uint64_t> cp_ordered {0};
	std::atomic<uint64_t> cp_ordered_ns {0};
	std::atomic<uint64_t> cp_not_waited {0};
	std::atomic<uint64_t> other_reads {0};
	std::atomic<uint64_t> other_ns {0};
	std::atomic<uint64_t> other_gpu_bytes {0};
	std::atomic<uint64_t> other_false_sharing {0};
	std::atomic<uint64_t> cp_staged {0};
	std::atomic<uint64_t> other_replayed {0};
	std::atomic<uint64_t> other_dispatch_ns {0};
	std::atomic<uint64_t> other_wait_ns {0};
	std::atomic<uint64_t> other_release_ns {0};
	std::atomic<uint64_t> released_async {0};
	std::atomic<uint64_t> replayed_after_copy {0};
	std::atomic<uint64_t> waited_after_copy {0};
	std::atomic<bool>     line_overflow {false};
	std::atomic<int64_t>  last_line {0};
	// the path of each other-thread readback and the time waited on it: an in-flight copy, the readback queue
	// (waits for the writer's tick only), a copy on the operation's queue (waits behind its recorded work)
	std::array<std::atomic<uint64_t>, 4> path_count {};
	std::array<std::atomic<uint64_t>, 4> path_wait_ns {};
};

ReadbackStats g_readback_stats;

// KYTY_FAST_INFLIGHT_WAITS=1 (experimental, off by default): a fault that only needs another reader's readback-queue
// copy waits for that copy, not for the graphics tick the copy is ordered at
bool FastInFlightWaits() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_FAST_INFLIGHT_WAITS");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

struct WriteBlockStats {
	std::atomic<uint64_t> faults {0};
	std::atomic<uint64_t> blocks {0};
	std::atomic<uint64_t> pages {0};
	std::atomic<uint64_t> uploaded {0};
	std::atomic<uint64_t> command {0};
	std::atomic<uint64_t> segment {0};
	std::atomic<uint64_t> gpu {0};
	std::atomic<uint64_t> image {0};
	std::atomic<uint64_t> buffer {0};
	std::atomic<uint64_t> other {0};
	std::atomic<uint64_t> already_open {0};
	std::atomic<uint64_t> command_image {0};
	std::atomic<int64_t>  last_line {0};
};

WriteBlockStats g_write_block_stats;


struct ReadbackReplay {
	bool     allowed   = false;
	bool     published = false;
	uint64_t begin     = 0;
	uint64_t end       = 0;
};

thread_local ReadbackReplay g_readback_replay;

int64_t SteadyNs() {
	return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
	    .count();
}


}

void BufferCache::WriteDataBuffer(Buffer& buffer, uint64_t address, const void* source,
                                  uint64_t size) {
	auto* bytes = static_cast<const uint8_t*>(source);
	while (size != 0) {
		const auto chunk  = std::min(size, m_staging_buffer.Size());
		const auto offset = m_staging_buffer.Copy(bytes, chunk, 4);
		const auto destination_offset = buffer.Offset(address);
		EXIT_IF(destination_offset > buffer.Size() || chunk > buffer.Size() - destination_offset);
		m_scheduler.EndRendering();
		const auto command = m_scheduler.Current().Handle();
		vk::BufferMemoryBarrier2 before {};
		before.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
		before.srcAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		before.dstStageMask  = vk::PipelineStageFlagBits2::eTransfer;
		before.dstAccessMask = vk::AccessFlagBits2::eTransferWrite;
		before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.buffer        = buffer.Handle();
		before.offset        = destination_offset;
		before.size          = chunk;
		vk::DependencyInfo dependency {};
		dependency.dependencyFlags          = vk::DependencyFlagBits::eByRegion;
		dependency.bufferMemoryBarrierCount = 1;
		dependency.pBufferMemoryBarriers    = &before;
		command.pipelineBarrier2(dependency);
		const vk::BufferCopy copy {offset, destination_offset, chunk};
		command.copyBuffer(m_staging_buffer.Handle(), buffer.Handle(), 1, &copy);
		auto after          = before;
		after.srcStageMask  = vk::PipelineStageFlagBits2::eTransfer;
		after.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
		after.dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
		after.dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		dependency.pBufferMemoryBarriers = &after;
		command.pipelineBarrier2(dependency);
		bytes += chunk;
		address += chunk;
		size -= chunk;
	}
}

void BufferCache::Register(BufferId id) {
	ChangeRegister<true>(id);
}

void BufferCache::Unregister(BufferId id) {
	ChangeRegister<false>(id);
}

template <bool insert>
void BufferCache::ChangeRegister(BufferId id) {
	auto& buffer = m_slot_buffers[id];
	// KYTY_LANES: every lane reads guest buffers through the BDA page table: the change counts as Kyty's own write
	// of the range, so another lane's next use of it waits for this lane (work already in flight on other lanes is
	// not ordered with it; counted in [kyty-lanes])
	if (m_scheduler.LaneCount() > 1) {
		NoteLaneUpload(buffer.CpuAddress(), buffer.Size());
		NoteLaneRegistration();
	}
	if constexpr (!insert) InvalidateCopyFeedback(buffer.CpuAddress(), buffer.Size());
	PageTable::PageRange pages {};
	EXIT_IF(!(GuestRange {buffer.CpuAddress(), buffer.Size()}.Valid()) ||
	        !PageTable::TryGetPageRange(buffer.CpuAddress(), buffer.Size(), pages));
	for (size_t page = pages.first; page < pages.last_exclusive; ++page) {
		if constexpr (insert) {
			m_page_table[page] = id;
		} else {
			m_page_table[page] = {};
		}
	}
	{
		const auto epoch = m_registration_epoch.load(std::memory_order_relaxed) + 1;
		for (auto region = buffer.CpuAddress() / TRACKER_REGION_SIZE,
		          last   = (buffer.CpuAddress() + buffer.Size() - 1) / TRACKER_REGION_SIZE;
		     region <= last && region < TRACKER_ADDRESS_SIZE / TRACKER_REGION_SIZE; ++region) {
			m_region_registrations[region].store(epoch, std::memory_order_release);
		}
		m_registration_epoch.store(epoch, std::memory_order_release);
	}
	const auto size_pages = pages.last_exclusive - pages.first;
	const auto table_offset = PageIndex(buffer.CpuAddress()) * sizeof(vk::DeviceAddress);
	if constexpr (insert) {
		m_buffers.emplace(buffer.CpuAddress(), id);
		m_register_epoch++;
		m_buffer_set_epoch++;
		NoteBufferRegions(buffer, true);
		if (buffer.InPlace()) {
			m_in_place->Register(buffer.Size(), m_memory_tracker.SetInPlace(buffer.CpuAddress(), buffer.Size()));
		} else {
			m_total_used_memory += buffer.Size();
		}
		buffer.lru_id = m_lru_cache.Insert(id, m_gc_tick);
		std::vector<vk::DeviceAddress> addresses;
		addresses.reserve(size_pages);
		for (uint64_t i = 0; i < size_pages; ++i) {
			addresses.push_back(buffer.BufferDeviceAddress() + (i << CACHING_PAGEBITS));
		}
		WriteDataBuffer(m_bda_pagetable_buffer, table_offset,
		                addresses.data(), addresses.size() * sizeof(vk::DeviceAddress));
	} else {
		m_buffers.erase(m_buffers.find(buffer.CpuAddress()));
		m_buffer_set_epoch++;
		NoteBufferRegions(buffer, false);
		if (buffer.InPlace()) {
			m_in_place->Unregister(buffer.Size(), m_memory_tracker.ClearInPlace(buffer.CpuAddress(), buffer.Size()));
		} else {
			m_total_used_memory -= buffer.Size();
		}
		m_lru_cache.Free(buffer.lru_id);
		m_bda_pagetable_buffer.Fill(table_offset,
		                            size_pages * sizeof(vk::DeviceAddress), 0);
		buffer.is_deleted = true;
	}
}

bool BufferCache::TouchLiveBuffer(BufferId id, vk::Buffer handle, uint64_t vaddr, uint64_t size) {
	auto* buffer = GetBufferIfLive(id);
	if (buffer == nullptr || buffer->Handle() != handle || !buffer->IsInBounds(vaddr, size)) {
		return false;
	}
	TouchBuffer(*buffer);
	return true;
}

void BufferCache::EnsureBufferContents(uint64_t vaddr, uint64_t size) {
	auto& buffer = m_slot_buffers[FindBuffer(vaddr, size)];
	(void)SynchronizeBuffer(buffer, vaddr, size, false, false);
}

void BufferCache::TouchBuffer(const Buffer& buffer) {
	m_lru_cache.Touch(buffer.lru_id, m_gc_tick);
}

void BufferCache::DeleteBuffer(BufferId id) {
	Unregister(id);
	if (m_scheduler.Active()) {
		m_scheduler.DeferHostOperation([this, id] {
			WaitReadbackQueueCopies(m_slot_buffers[id].Handle());
			m_slot_buffers.erase(id);
		});
	} else {
		m_slot_buffers.erase(id);
	}
}

namespace {
// sr64-9f KYTY_GPU_LINES_RECOMPUTE: set while CollectDownloadCopies subtracts ranges whose copy has not landed yet
thread_local bool t_download_collect = false;
int               LinesRecomputeMode() {
	static const int mode = [] {
		const char* value = std::getenv("KYTY_GPU_LINES_RECOMPUTE");
		return value != nullptr ? std::atoi(value) : 0;
	}();
	return mode;
}
}

void BufferCache::CollectDownloadCopies(const Buffer& buffer, uint64_t vaddr, uint64_t size,
                                        std::vector<vk::BufferCopy>& copies,
                                        uint64_t&                    total_size) {
	const auto buffer_address = buffer.CpuAddress();
	struct CollectScope {
		bool previous = std::exchange(t_download_collect, true);
		~CollectScope() { t_download_collect = previous; }
	} collect_scope;
	m_memory_tracker.ForEachDownloadRange<false>(
	    vaddr, size, [&](uint64_t address, uint64_t bytes) noexcept {
		    m_memory_tracker.ValidateGpuDirtyPages(m_gpu_modified_ranges, address, bytes,
		                                           "buffer download");
		    m_gpu_modified_ranges.ForEachInRange(address, bytes, [&](uint64_t start, uint64_t end) {
			    copies.emplace_back(start - buffer_address, total_size, end - start);
			    total_size += Common::AlignUp(end - start, 64);
		    });
		    if (m_gpu_modified_ranges.Subtract(address, bytes)) {
			    NoteGpuModifiedChange(address, bytes, false);
		    }
		    ForgetColorMetadataChecks(address, bytes);
	    });
	if (!copies.empty()) {
		Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferDownloadBytes, total_size);
	}
}

template <bool async>
bool BufferCache::DownloadBufferMemory(Buffer& buffer, uint64_t vaddr, uint64_t size) {
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size     = 0;
	const auto                  buffer_address = buffer.CpuAddress();
	CollectDownloadCopies(buffer, vaddr, size, copies, total_size);
	if (copies.empty()) {
		return false;
	}

	if constexpr (!async) {
		if (DownloadOnReadbackQueue(buffer, copies, total_size)) {
			return true;
		}
	}
	// KYTY_LANES: the copy is recorded on the current lane; GPU writes of other lanes to these bytes come first
	if (m_scheduler.LaneCount() > 1) {
		LaneTicks written = m_device_address_ticks;
		bool      unknown = false;
		for (const auto& copy: copies) {
			written.Merge(m_write_ticks.LatestLanes(buffer_address + copy.srcOffset,
			                                        buffer_address + copy.srcOffset + copy.size, unknown));
		}
		if (unknown) {
			written.Merge(m_scheduler.RecordedTicks());
		}
		m_scheduler.WaitOnLanes(written);
	}
	auto download = m_download_buffer.MapDownload(total_size, 64);
	for (auto& copy: copies) {
		copy.dstOffset += download.offset;
	}

	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto              native = command.Handle();
	vk::BufferMemoryBarrier before {};
	before.srcAccessMask       = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask       = vk::AccessFlagBits::eTransferRead;
	before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.buffer              = buffer.Handle();
	before.offset              = 0;
	before.size                = buffer.Size();
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 1, &before, 0,
	                       nullptr);
	native.copyBuffer(buffer.Handle(), download.buffer->Handle(),
	                  static_cast<uint32_t>(copies.size()), copies.data());

	auto after          = before;
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead;
	after.buffer        = download.buffer->Handle();
	after.offset        = download.offset;
	after.size          = total_size;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands |
	                           vk::PipelineStageFlagBits::eHost,
	                       {}, 0, nullptr, 1, &after, 0, nullptr);
	uint64_t written_begin = UINT64_MAX;
	uint64_t written_end   = 0;
	for (const auto& copy: copies) {
		written_begin = std::min(written_begin, buffer_address + copy.srcOffset);
		written_end   = std::max(written_end, buffer_address + copy.srcOffset + copy.size);
	}
	auto publish = [total_size, buffer_address, copies = std::move(copies),
	                download = std::move(download)] {
		download.buffer->Invalidate(download.offset, total_size);
		for (const auto& copy: copies) {
			Libs::LibKernel::Memory::WriteBacking(
			    buffer_address + copy.srcOffset,
			    download.mapped + (copy.dstOffset - download.offset), copy.size);
		}
	};
	if constexpr (async) {
		m_scheduler.DeferPriorityOperation(std::move(publish), written_begin,
		                                   written_end - written_begin);
	} else {
		const auto tick = m_scheduler.CurrentTick();
		m_scheduler.Wait(tick);
		m_scheduler.WaitPriorityOperations(tick);
		publish();
	}
	return true;
}

BufferCache::BufferCache(GraphicContext& graphics, CommandScheduler& scheduler,
                         PageManager& page_manager, TextureCache& texture_cache, RenderContext* resources)
    : m_graphics(graphics), m_scheduler(scheduler), m_resources(resources),
      m_fault_manager(graphics, scheduler, *this),
      m_gds_buffer(graphics, scheduler, MemoryUsage::Stream, 0, AllFlags, GdsBufferSize),
      m_bda_pagetable_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 0, AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress,
                             BDA_PAGETABLE_SIZE),
      m_memory_tracker(page_manager),
      m_staging_buffer(graphics, scheduler, MemoryUsage::Upload, 512 * MiB),
      m_stream_buffer(graphics, scheduler, MemoryUsage::Stream, 64 * MiB),
      m_download_buffer(graphics, scheduler, MemoryUsage::Download, 64 * MiB),
      m_device_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 128 * MiB),
      m_texture_cache(texture_cache) {
	if (InPlaceMemory::Requested()) {
		m_in_place = std::make_unique<InPlaceMemory>();
	}
	std::memset(m_gds_buffer.Mapped().data(), 0, static_cast<size_t>(m_gds_buffer.Size()));
	m_gds_buffer.Flush(0, m_gds_buffer.Size());
	SetVulkanObjectNameF(m_graphics.device, m_bda_pagetable_buffer.Handle(),
	                     "BDA Page Table Buffer");
	m_scheduler.BeginCommand();
	for (auto* buffer: {&m_bda_pagetable_buffer, m_fault_manager.GetFaultBuffer()}) {
		buffer->Fill(0, buffer->Size(), 0);
	}
	const auto null_id =
	    m_slot_buffers.insert(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0, AllFlags, 16);
	EXIT_IF(null_id != NULL_BUFFER_ID);
	SetVulkanObjectNameF(m_graphics.device, GetBuffer(null_id).Handle(), "Kyty.NullBuffer");
	GetBuffer(null_id).Fill(0, 16, 0);
	m_scheduler.SetSubmitHook(
	    [](void* self, CommandBuffer& command) {
		    static_cast<BufferCache*>(self)->RecordMirrorCopies(command);
	    },
	    this);
	if (!m_graphics.CanReportMemoryUsage()) {
		return;
	}
	constexpr int64_t GiB              = 1024ll * 1024 * 1024;
	constexpr int64_t target_threshold = 8 * GiB;
	const auto        budget =
	    static_cast<int64_t>(std::min<uint64_t>(m_graphics.GetTotalMemoryBudget(), INT64_MAX));
	const auto threshold = std::min(budget, target_threshold);
	const auto expected  = std::min(budget - 6 * threshold / 10, budget - GiB);
	const auto critical  = std::min(budget - 2 * threshold / 10, budget - GiB / 2);
	m_trigger_gc_memory  = static_cast<uint64_t>(std::max<int64_t>(expected, GiB));
	m_critical_gc_memory = static_cast<uint64_t>(std::max<int64_t>(critical, 2 * GiB));
}

BufferCache::~BufferCache() {
	m_scheduler.SetSubmitHook(nullptr, nullptr);
	if (m_scatter_pipeline) {
		m_graphics.device.destroyPipeline(m_scatter_pipeline);
	}
	if (m_scatter_layout) {
		m_graphics.device.destroyPipelineLayout(m_scatter_layout);
	}
	if (m_readback.pool) {
		m_graphics.device.destroyFence(m_readback.fence);
		m_graphics.device.destroyCommandPool(m_readback.pool);
	}
	for (auto& slot: m_readback_slots) {
		if (slot.queue.pool) {
			(void)m_graphics.device.waitForFences(1, &slot.queue.fence, VK_TRUE, UINT64_MAX);
			m_graphics.device.destroyFence(slot.queue.fence);
			m_graphics.device.destroyCommandPool(slot.queue.pool);
		}
	}
	if (!m_gpu_modified_ranges.Empty()) {
		EXIT("BufferCache: destroyed with pending GPU-modified ranges\n");
	}
	for (const auto& [vaddr, id]: m_buffers) {
		(void)vaddr;
		const auto& buffer = m_slot_buffers[id];
		if (m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size())) {
			EXIT("BufferCache: destroyed with GPU-modified buffer\n");
		}
	}
}

void BufferCache::InvalidateMemory(uint64_t vaddr, uint64_t size, bool guest_fault) {
	for (;;) {
		bool gpu_modified = false;
		m_memory_tracker.InvalidateRegion(vaddr, size, [&gpu_modified] { gpu_modified = true; });
		if (!gpu_modified) {
			return;
		}
		ReadMemory(vaddr, size, true, guest_fault);
	}
}

void BufferCache::InvalidateMemoryForWrite(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid memory-invalidation range\n");
	}
	bool requested = false;
	m_memory_tracker.InvalidateRegion(vaddr, size, [&] {
		if (std::exchange(requested, true)) return;
		if (GuestGpu::IsGpuThread()) {
			DiscardGpuWrites(vaddr, size);
			return;
		}
		m_scheduler.Context().GetGpu().SendUrgentCommandSync([this, vaddr, size] { DiscardGpuWrites(vaddr, size); });
	});
}

void BufferCache::DiscardGpuWrites(uint64_t vaddr, uint64_t size) {
	// KYTY_LANES: readbacks are recorded on the graphics lane (in-flight readback ticks are lane 0 ticks)
	const CommandScheduler::LaneScope lane_scope(0);
	const auto end   = vaddr + size;
	const auto first = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto last  = Common::AlignUp(end, TRACKER_PAGE_SIZE);
	if (!IsRegionRegistered(vaddr, size)) {
		return;
	}
	if (const auto inflight = InFlightReadbackTick(first, last); inflight != 0) {
		m_scheduler.Wait(inflight);
		m_scheduler.WaitPriorityOperations(inflight);
		std::erase_if(m_inflight_readbacks, [inflight](const InFlightReadback& readback) { return readback.tick <= inflight; });
	}
	for (const auto& [begin, stop]: {std::pair {first, vaddr}, std::pair {end, last}}) {
		if (begin >= stop || !m_gpu_modified_ranges.Intersects(begin, stop - begin)) continue;
		auto& buffer = m_slot_buffers[FindBuffer(Common::AlignDown(begin, TRACKER_PAGE_SIZE), TRACKER_PAGE_SIZE)];
		(void)DownloadBufferMemory<false>(buffer, begin, stop - begin);
	}
	if (m_gpu_modified_ranges.Subtract(first, last - first)) {
		NoteGpuModifiedChange(first, last - first, false);
	}
	ForgetColorMetadataChecks(first, last - first);
	UnmarkGpuModified(first, last - first);
	m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
}

void BufferCache::InvalidateUnlessGpuModified(uint64_t vaddr, uint64_t size) noexcept {
	if (GuestRange {vaddr, size}.Valid()) {
		m_memory_tracker.MarkRegionAsCpuModifiedUnlessGpuDirty(vaddr, size);
	}
}

BufferCache::WriteFaultOwner BufferCache::InvalidateGuestWriteFault(uint64_t vaddr) {
	// yotei/debug-markers KYTY_FAULT_BLOCK_KB=16|32: a guest write fault opens (marks written) this many KiB around its
	// page instead of the 64 KiB command block (fewer speculative uploads, maybe more faults)
	static const uint64_t FaultBlockSize = [] {
		const char* value = std::getenv("KYTY_FAULT_BLOCK_KB");
		const auto  kb    = value != nullptr ? std::strtoull(value, nullptr, 10) : 0ull;
		return (kb == 4 || kb == 8 || kb == 16 || kb == 32) ? kb * 1024ull : uint64_t {CommandBlocks::BlockSize};
	}();
	const auto page       = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto block      = Common::AlignDown(page, FaultBlockSize);
	const bool command    = m_memory_tracker.IsCommandBlock(page);
	const bool segment    = !command && m_memory_tracker.IsSegmentBlock(page);
	const bool open_block = command || segment;
	const auto owner_of   = [&](bool gpu, bool tracked) {
		return command   ? WriteFaultOwner::CommandBuffer
		       : segment ? WriteFaultOwner::CommandSegment
		       : gpu     ? WriteFaultOwner::GpuNeighbor
		       : tracked ? WriteFaultOwner::Buffer
		                 : WriteFaultOwner::Other;
	};
	const auto end  = block + FaultBlockSize;
	uint64_t   mark = TRACKER_PAGE_SIZE;
	// yotei/debug-markers KYTY_FAULT_OPEN_AHEAD=1: open the rest of the 64 KiB block on any guest write fault outside GPU-
	// modified memory, not only when the previous page is already CPU-dirty (fewer serialized faults per burst)
	static const bool open_ahead = [] {
		const char* value = std::getenv("KYTY_FAULT_OPEN_AHEAD");
		return value != nullptr && value[0] == '1';
	}();
	if (!open_block && page >= TRACKER_PAGE_SIZE && GuestRange {page - TRACKER_PAGE_SIZE, end - page}.Valid() &&
	    (open_ahead || m_memory_tracker.IsRegionCpuModified(page - TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE)) &&
	    !m_memory_tracker.IsRegionGpuModified(page, end - page) && MayMarkAhead()) {
		mark = end - page;
	}
	auto& stats   = g_write_block_stats;
	bool  gpu_any = false;
	if (m_memory_tracker.WriteFaultFindsOpen(page, FaultBlockSize, open_block, mark, &gpu_any)) {
		stats.already_open.fetch_add(1, std::memory_order_relaxed);
		return owner_of(gpu_any, false);
	}
	const auto probe = m_memory_tracker.FaultWrite(page, FaultBlockSize, open_block, mark);
	const auto owner = owner_of(probe.gpu, probe.tracked);
	// yotei/debug-markers KYTY_IN_PLACE_HOT=1: with command memory in place, any tracked guest write fault (not only in
	// command memory) asks for its buffer to be served in place; conversion still refuses GPU-written buffers
	static const bool in_place_hot = [] {
		const char* value = std::getenv("KYTY_IN_PLACE_HOT");
		return value != nullptr && value[0] == '1';
	}();
	if (m_in_place && (command || segment || in_place_hot) && probe.tracked) {
		m_in_place->RequestConversion(page);
	}
	if (probe.opened != 0) {
		stats.blocks.fetch_add(1, std::memory_order_relaxed);
		stats.pages.fetch_add(probe.opened, std::memory_order_relaxed);
	}
	if (!probe.done) {
		if (mark == TRACKER_PAGE_SIZE) {
			InvalidateMemory(vaddr, 1, true);
		} else {
			InvalidateMemory(page, mark, true);
		}
	}
	return owner;
}

BufferCache::WriteFaultOwner BufferCache::InvalidateFaultedPage(uint64_t vaddr) {
	static constexpr uint64_t FaultBlockSize = CommandBlocks::BlockSize;
	static_assert(TRACKER_REGION_SIZE % FaultBlockSize == 0);
	const auto page = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	if (!GuestGpu::IsGpuThread() && !GuestGpu::IsCommandProcessorThread() &&
	    GuestRange {Common::AlignDown(page, FaultBlockSize), FaultBlockSize}.Valid()) {
		return InvalidateGuestWriteFault(vaddr);
	}
	m_memory_tracker.NoteGuestWriteFault(page);
	const auto end = Common::AlignDown(page, FaultBlockSize) + FaultBlockSize;
	if (page >= TRACKER_PAGE_SIZE && GuestRange {page - TRACKER_PAGE_SIZE, end - page}.Valid() &&
	    m_memory_tracker.IsRegionCpuModified(page - TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE) &&
	    !m_memory_tracker.IsRegionGpuModified(page, end - page) && MayMarkAhead()) {
		InvalidateMemory(page, end - page, true);
		return WriteFaultOwner::Other;
	}
	InvalidateMemory(vaddr, 1, true);
	return WriteFaultOwner::Other;
}

bool BufferCache::MayMarkAhead() const noexcept {
	return m_indirect_writes_pending.load(std::memory_order_acquire) == 0;
}

void BufferCache::CountWriteFault(WriteFaultOwner owner, bool image) {
	auto& stats = g_write_block_stats;
	stats.faults.fetch_add(1, std::memory_order_relaxed);
	if (image && (owner == WriteFaultOwner::CommandBuffer || owner == WriteFaultOwner::CommandSegment)) {
		stats.command_image.fetch_add(1, std::memory_order_relaxed);
	}
	auto& counter = owner == WriteFaultOwner::CommandBuffer    ? stats.command
	                : owner == WriteFaultOwner::CommandSegment ? stats.segment
	                : owner == WriteFaultOwner::GpuNeighbor    ? stats.gpu
	                : image                                 ? stats.image
	                : owner == WriteFaultOwner::Buffer      ? stats.buffer
	                                                        : stats.other;
	counter.fetch_add(1, std::memory_order_relaxed);
}

// sr64-9f KYTY_GPU_READ_CALLERS=1: the execution thread's own readbacks (BufferCache::ReadMemory on a GPU thread, e.g.
// shader specialization reads of GPU-written descriptors), by caller pair, top 10 every 10 s as [kyty-gpu-read-callers]
// (count, wall ms, bytes, distinct 4 KiB pages, last address; callers = dladdr of the return addresses 1..7 up)
namespace {
bool RelaxDeferralOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_RELAX_DEFERRAL");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
std::atomic<uint64_t> g_relax_deferred {0};
}

namespace {
struct GpuReadCaller {
	std::array<void*, 7>         site {};
	uint64_t                     count = 0, ns = 0, bytes = 0, addr = 0;
	std::unordered_set<uint64_t> pages;
};
std::mutex                 g_gpu_callers_mutex;
std::vector<GpuReadCaller> g_gpu_callers;
int64_t                    g_gpu_callers_last = 0;
uint64_t                   g_gpu_callers_total = 0, g_gpu_callers_total_ns = 0;
int64_t                    SteadyNsLocal() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
bool GpuReadCallersOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_GPU_READ_CALLERS");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
std::string CallerName(void* site) {
	Dl_info     info {};
	const char* name = dladdr(site, &info) != 0 && info.dli_sname != nullptr ? info.dli_sname : "?";
	const auto  off  = info.dli_saddr != nullptr
	                       ? reinterpret_cast<uintptr_t>(site) - reinterpret_cast<uintptr_t>(info.dli_saddr)
	                       : reinterpret_cast<uintptr_t>(site);
	return fmt::format("{}+0x{:x}", name, off);
}
void NoteGpuReadCaller(const std::array<void*, 7>& sites, uint64_t ns, uint64_t vaddr, uint64_t size) {
	std::scoped_lock lock {g_gpu_callers_mutex};
	auto it = std::ranges::find_if(g_gpu_callers, [&](const GpuReadCaller& c) { return c.site == sites; });
	if (it == g_gpu_callers.end()) {
		g_gpu_callers.push_back({sites});
		it = g_gpu_callers.end() - 1;
	}
	it->count++;
	it->ns += ns;
	it->bytes += size;
	it->addr = vaddr;
	it->pages.insert(vaddr >> 12u);
	g_gpu_callers_total++;
	g_gpu_callers_total_ns += ns;
	const auto now = SteadyNsLocal();
	if (g_gpu_callers_last == 0) g_gpu_callers_last = now;
	if (now - g_gpu_callers_last < 10'000'000'000ll) return;
	g_gpu_callers_last = now;
	std::ranges::sort(g_gpu_callers, [](const GpuReadCaller& a, const GpuReadCaller& b) { return a.ns > b.ns; });
	std::string text = fmt::format("[kyty-gpu-read-callers] last 10 s (probe {}): {} readbacks {:.0f} ms;",
	                               reinterpret_cast<void*>(&SteadyNsLocal), g_gpu_callers_total,
	                               static_cast<double>(g_gpu_callers_total_ns) / 1e6);
	for (size_t i = 0; i < std::min<size_t>(10, g_gpu_callers.size()); i++) {
		const auto& c = g_gpu_callers[i];
		text += fmt::format(" {}x {:.0f}ms {}B {}pg @0x{:x} from", c.count, static_cast<double>(c.ns) / 1e6, c.bytes,
		                    c.pages.size(), c.addr);
		for (auto* site: c.site) text += " < " + CallerName(site);
		text += ";";
	}
	g_gpu_callers.clear();
	g_gpu_callers_total    = 0;
	g_gpu_callers_total_ns = 0;
	std::fprintf(stderr, "%s\n", text.c_str());
}
}

void BufferCache::ReadMemory(uint64_t vaddr, uint64_t size, bool is_write, bool guest_fault) {
	if (!GuestGpu::IsGpuThread() && CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported buffer readback from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
	if (!GuestGpu::IsGpuThread()) {
		ReadMemoryAsync(vaddr, size, is_write, guest_fault);
		return;
	}
	const bool note_caller = GpuReadCallersOn();
	const auto started     = note_caller ? SteadyNsLocal() : 0;
	ReadMemoryOnGpuThread(vaddr, size, is_write, guest_fault);
	if (note_caller) {
		void*                frames[8] {};
		const int            depth = backtrace(frames, 8);
		std::array<void*, 7> sites {};
		for (int i = 1; i < depth && i < 8; i++) sites[i - 1] = frames[i];
		NoteGpuReadCaller(sites, static_cast<uint64_t>(SteadyNsLocal() - started), vaddr, size);
	}
}

__attribute__((noinline)) void BufferCache::ReadMemoryOnGpuThread(uint64_t vaddr, uint64_t size, bool is_write,
                                                                  bool guest_fault) {
	m_scheduler.Context().GetGpu().SendUrgentCommandSync([this, vaddr, size, is_write, guest_fault] {
		const CommandScheduler::LaneScope lane_scope(0);
		if (is_write && !IsRegionRegistered(vaddr, size)) {
			return;
		}
		if (TryGuestReadFromFeedback(vaddr, size, is_write)) {
			return;
		}
		if (const auto in_place = InPlaceGpuWriteTick(vaddr, size); in_place != 0) {
			InPlaceMemory::NoteReadWait();
			m_scheduler.Wait(in_place);
		}
		auto&      buffer    = m_slot_buffers[FindBuffer(vaddr, size)];
		const auto read_size = guest_fault ? ReadAheadSize(buffer, vaddr, size) : size;

		const auto pages_begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
		const auto pages_end   = Common::AlignUp(vaddr + read_size, TRACKER_PAGE_SIZE);
		if (const auto inflight = InFlightReadbackTick(pages_begin, pages_end); inflight != 0) {
			m_scheduler.Wait(inflight);
			m_scheduler.WaitPriorityOperations(inflight);
			std::erase_if(m_inflight_readbacks, [inflight](const InFlightReadback& readback) {
				return readback.tick <= inflight;
			});
		}
		if (DownloadBufferMemory<false>(buffer, vaddr, read_size) ||
		    !m_gpu_modified_ranges.Intersects(pages_begin, pages_end - pages_begin)) {
			UnmarkGpuModified(vaddr, read_size);
		}
		if (is_write) {
			m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
		}
	}, false);
}

// yotei/debug-markers KYTY_CP_READ_CALLERS=1: the parse thread's (command processor's) readbacks by caller, top 8 every
// 10 s as [kyty-cp-read-callers] (dladdr of the return addresses two and three frames up)
namespace {
struct CpReadCaller {
	void*    site = nullptr;
	uint64_t count = 0, ns = 0, bytes = 0, addr = 0;
};
std::mutex                  g_cp_callers_mutex;
std::vector<CpReadCaller>   g_cp_callers;
uint64_t                    g_cp_callers_last = 0;
bool CpReadCallersOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_CP_READ_CALLERS");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
void NoteCpReadCaller(void* site, uint64_t ns, uint64_t vaddr, uint64_t size) {
	std::scoped_lock lock {g_cp_callers_mutex};
	auto it = std::ranges::find_if(g_cp_callers, [&](const CpReadCaller& c) { return c.site == site; });
	if (it == g_cp_callers.end()) {
		g_cp_callers.push_back({site});
		it = g_cp_callers.end() - 1;
	}
	it->count++;
	it->ns += ns;
	it->bytes += size;
	it->addr = vaddr;
	const auto now = SteadyNs();
	if (g_cp_callers_last == 0) g_cp_callers_last = now;
	if (now - g_cp_callers_last < 10'000'000'000ull) return;
	g_cp_callers_last = now;
	std::ranges::sort(g_cp_callers, [](const CpReadCaller& a, const CpReadCaller& b) { return a.ns > b.ns; });
	std::string text = "[kyty-cp-read-callers] last 10 s:";
	for (size_t i = 0; i < std::min<size_t>(8, g_cp_callers.size()); i++) {
		Dl_info info {};
		const char* name = dladdr(g_cp_callers[i].site, &info) != 0 && info.dli_sname != nullptr ? info.dli_sname : "?";
		const auto  off  = info.dli_saddr != nullptr ? reinterpret_cast<uintptr_t>(g_cp_callers[i].site) -
		                                                  reinterpret_cast<uintptr_t>(info.dli_saddr)
		                                            : 0;
		text += fmt::format(" {}+0x{:x} {}x {:.0f}ms {}B @0x{:x};", name, off, g_cp_callers[i].count,
		                    static_cast<double>(g_cp_callers[i].ns) / 1e6, g_cp_callers[i].bytes, g_cp_callers[i].addr);
	}
	g_cp_callers.clear();
	std::fprintf(stderr, "%s\n", text.c_str());
}
}

__attribute__((noinline)) void BufferCache::ReadMemoryAsync(uint64_t vaddr, uint64_t size, bool is_write, bool guest_fault) {
	const bool command_processor = GuestGpu::IsCommandProcessorThread();
	const auto started           = SteadyNs();
	ReadMemoryAsyncTimed(vaddr, size, is_write, guest_fault, command_processor);
	auto&      stats   = g_readback_stats;
	const auto elapsed = static_cast<uint64_t>(SteadyNs() - started);
	if (command_processor && CpReadCallersOn()) {
		void* frames[4] {};
		const int depth = backtrace(frames, 4);
		NoteCpReadCaller(depth > 2 ? frames[2] : frames[depth - 1], elapsed, vaddr, size);
	}
	(command_processor ? stats.cp_reads : stats.other_reads).fetch_add(1, std::memory_order_relaxed);
	(command_processor ? stats.cp_ns : stats.other_ns).fetch_add(elapsed, std::memory_order_relaxed);
}

void BufferCache::AllowReplayAfterReadback() noexcept {
	g_readback_replay = {.allowed = true};
}

bool BufferCache::TakeReplayAfterReadback(uint64_t* begin, uint64_t* end) noexcept {
	const auto replay = std::exchange(g_readback_replay, {});
	*begin            = replay.begin;
	*end              = replay.end;
	return replay.published;
}

void BufferCache::NoteReplayAfterReadback(bool replayed) noexcept {
	(replayed ? g_readback_stats.replayed_after_copy : g_readback_stats.waited_after_copy)
	    .fetch_add(1, std::memory_order_relaxed);
}

void BufferCache::WaitReadbackRelease() {
	m_scheduler.Context().GetGpu().SendReadbackCommandSync([] {});
}

void BufferCache::NoteReplayedRead() {
	g_readback_stats.other_replayed.fetch_add(1, std::memory_order_relaxed);
}

void BufferCache::NoteStagedCommandProcessorRead() {
	g_readback_stats.cp_staged.fetch_add(1, std::memory_order_relaxed);
}

extern std::array<std::atomic<uint64_t>, 5> g_bda_track_stats;

void BufferCache::LogWriteBlockSummary() {
	auto&      stats = g_write_block_stats;
	const auto now   = SteadyNs();
	auto       last  = stats.last_line.load(std::memory_order_relaxed);
	if (last == 0) {
		stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed);
		return;
	}
	if (now - last < 10'000'000'000 || !stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed)) {
		return;
	}
	const auto faults   = stats.faults.exchange(0, std::memory_order_relaxed);
	const auto blocks   = stats.blocks.exchange(0, std::memory_order_relaxed);
	const auto pages    = stats.pages.exchange(0, std::memory_order_relaxed);
	const auto uploaded = stats.uploaded.exchange(0, std::memory_order_relaxed);
	const auto command  = stats.command.exchange(0, std::memory_order_relaxed);
	const auto segment  = stats.segment.exchange(0, std::memory_order_relaxed);
	const auto gpu      = stats.gpu.exchange(0, std::memory_order_relaxed);
	const auto image    = stats.image.exchange(0, std::memory_order_relaxed);
	const auto buffer   = stats.buffer.exchange(0, std::memory_order_relaxed);
	const auto other    = stats.other.exchange(0, std::memory_order_relaxed);
	const auto open     = stats.already_open.exchange(0, std::memory_order_relaxed);
	const auto cmd_img  = stats.command_image.exchange(0, std::memory_order_relaxed);
	const auto opened   = RegionManager::TakeOpenedUploadBytes();
	const auto written  = MemoryTracker::TakeWrittenUploadStats();
	const auto tracker  = TrackingSpinLock::TakeContention(SpinLockClass::Tracker);
	const auto pagelock = TrackingSpinLock::TakeContention(SpinLockClass::Pages);
	const auto textures = TrackingSpinLock::TakeContention(SpinLockClass::Textures);
	const auto others   = TrackingSpinLock::TakeContention(SpinLockClass::Other);
	const auto seconds  = static_cast<double>(now - last) / 1e9;
	InPlaceMemory::LogSummary(seconds);
	if (tracker.waits + pagelock.waits + textures.waits + others.waits != 0) {
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-locks] summary of the last {:.0f} s: contended acquisitions of a TrackingSpinLock and time spent waiting: "
		    "{} on tracker regions ({:.1f} ms), {} on page manager regions ({:.1f} ms), {} on the texture cache ({:.1f} ms), {} "
		    "on others ({:.1f} ms)\n",
		    seconds, tracker.waits, static_cast<double>(tracker.ns) / 1e6, pagelock.waits,
		    static_cast<double>(pagelock.ns) / 1e6, textures.waits, static_cast<double>(textures.ns) / 1e6, others.waits,
		    static_cast<double>(others.ns) / 1e6));
	}
	if (faults == 0 && uploaded == 0 && written.uploads == 0) {
		return;
	}
	{
		if (BdaWriteTrackOn()) {
			::Log::WriteToConsoleAndLog(fmt::format(
			    "[kyty-bda-writes] last {:.0f} s: {} write-bitmap scans, {} pages marked GPU-modified after the fact, {} re-marked before a "
			    "device-address-writing dispatch, {} pages ever written through device addresses, {} released now\n",
			    seconds, g_bda_track_stats[0].exchange(0), g_bda_track_stats[1].exchange(0), g_bda_track_stats[2].exchange(0),
			    g_bda_track_stats[3].load(), g_bda_track_stats[4].load()));
		}
		const auto cu = MemoryTracker::TakeCommandUploads();
		std::array<uint64_t, 11> busy {};
		for (size_t i = 0; i < busy.size(); i++) busy[i] = RegionManager::s_busy_stats[i].exchange(0, std::memory_order_relaxed);
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-command-uploads] last {:.0f} s, MiB of command-block pages uploaded (cleaned) by: buffer sync {:.1f}, buffer sync in a "
		    "device-address pass {:.1f}, GPU-written buffer {:.1f}, span sync {:.1f}, span sync in a device-address pass {:.1f}\n",
		    seconds, cu[0] / 1048576.0, cu[1] / 1048576.0, cu[2] / 1048576.0, cu[3] / 1048576.0, cu[4] / 1048576.0));
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-keep-busy] summary of the last {:.0f} s: upload passes {} with a sync number, {} without; CPU-dirty pages "
		    "seen by keep-busy {}: kept writable {}, cleaned for too few faulting syncs {}, for revalidation {}, as GPU-written {}; kept pages not copied again in their upload generation {}; command pages left out of device-address passes {}; write frontier: kept writable {}, aged out {}\n",
		    seconds, busy[5], busy[6], busy[0], busy[1], busy[2], busy[3], busy[4], busy[7], busy[8], busy[9], busy[10]));
	}
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-write-blocks] summary of the last {:.0f} s: {} guest write faults, {} opened their 64 KiB block ({} clean pages "
	    "marked written with them), {} left to the page path; {:.1f} MiB of buffer uploads; faults by owner, first match: {} in "
	    "a command buffer the CP read, {} elsewhere in a command buffer segment, {} in a block with a page the GPU wrote, {} "
	    "watched by an image or texture, {} in a buffer of the cache, {} other; {:.1f} MiB of pages opened with a block handed "
	    "to uploads; {} found their page already open, {} in command memory also watched by an image or table; {} uploads of "
	    "buffers the GPU writes, {} copies made again for pages the guest wrote during the copy, {} uploads that kept the "
	    "region locks through the copy\n",
	    seconds, faults, blocks, pages, faults - std::min(faults, blocks),
	    static_cast<double>(uploaded) / (1024.0 * 1024.0), command, segment, gpu, image, buffer, other,
	    static_cast<double>(opened) / (1024.0 * 1024.0), open, cmd_img, written.uploads, written.again, written.locked));
}

void BufferCache::LogReadbackSummary() {
	LogWriteBlockSummary();
	auto&      stats = g_readback_stats;
	const auto now   = SteadyNs();
	auto       last  = stats.last_line.load(std::memory_order_relaxed);
	if (last == 0) {
		stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed);
		return;
	}
	if (now - last < 10'000'000'000 || !stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed)) {
		return;
	}
	const auto cp_reads    = stats.cp_reads.exchange(0, std::memory_order_relaxed);
	const auto other_reads = stats.other_reads.exchange(0, std::memory_order_relaxed);
	const auto cp_ns       = stats.cp_ns.exchange(0, std::memory_order_relaxed);
	const auto other_ns    = stats.other_ns.exchange(0, std::memory_order_relaxed);
	const auto ordered     = stats.cp_ordered.exchange(0, std::memory_order_relaxed);
	const auto ordered_ns  = stats.cp_ordered_ns.exchange(0, std::memory_order_relaxed);
	const auto not_waited  = stats.cp_not_waited.exchange(0, std::memory_order_relaxed);
	const auto gpu_bytes   = stats.other_gpu_bytes.exchange(0, std::memory_order_relaxed);
	const auto false_share = stats.other_false_sharing.exchange(0, std::memory_order_relaxed);
	const auto staged      = stats.cp_staged.exchange(0, std::memory_order_relaxed);
	const auto replayed    = stats.other_replayed.exchange(0, std::memory_order_relaxed);
	const auto dispatch_ns = stats.other_dispatch_ns.exchange(0, std::memory_order_relaxed);
	const auto wait_ns     = stats.other_wait_ns.exchange(0, std::memory_order_relaxed);
	const auto release_ns  = stats.other_release_ns.exchange(0, std::memory_order_relaxed);
	const auto async_rel   = stats.released_async.exchange(0, std::memory_order_relaxed);
	const auto replayed_cp = stats.replayed_after_copy.exchange(0, std::memory_order_relaxed);
	const auto waited_cp   = stats.waited_after_copy.exchange(0, std::memory_order_relaxed);
	if (cp_reads + other_reads + staged + replayed == 0) {
		return;
	}
	const auto seconds = [](uint64_t ns) { return static_cast<double>(ns) / 1e9; };
	{
		std::array<uint64_t, 4> count {}, wait {};
		for (size_t i = 0; i < 4; i++) {
			count[i] = stats.path_count[i].exchange(0, std::memory_order_relaxed);
			wait[i]  = stats.path_wait_ns[i].exchange(0, std::memory_order_relaxed);
		}
		const auto avg = [&](size_t i) { return count[i] != 0 ? static_cast<double>(wait[i]) / 1e6 / static_cast<double>(count[i]) : 0.0; };
		::Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-readback] paths: in-flight copy {} (wait {:.3f} s, {:.2f} ms each), readback queue {} ({:.3f} s, "
		    "{:.2f} ms), copy on the operation queue {} ({:.3f} s, {:.2f} ms), nothing to copy {}; readback queue refused: "
		    "not GPU-written {}, unknown write ticks {}, unsubmitted writes {}; reads with a tick first: in-flight readback {}, "
		    "in-place write {}\n",
		    count[0], seconds(wait[0]), avg(0), count[1], seconds(wait[1]), avg(1), count[2], seconds(wait[2]), avg(2),
		    count[3], g_rbq_refused[0].exchange(0), g_rbq_refused[1].exchange(0), g_rbq_refused[2].exchange(0),
		    g_rbq_tick[0].exchange(0), g_rbq_tick[1].exchange(0)));
	}
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-readback] summary of the last {:.0f} s: command processor {} readbacks in {:.3f} s ({} after the "
	    "operations it is ordered after only, {:.3f} s waiting for them, {} operations not waited for), {} register "
	    "tables read without a fault; other threads {} readbacks in {:.3f} s ({} of faulted reads on bytes the GPU "
	    "wrote, {} on other bytes of a GPU written page, {} on other bytes replayed on the backing view without a readback; "
	    "{:.3f} s handing them to the execution thread, {:.3f} s waiting for the GPU copy, {:.3f} s releasing them through "
	    "the execution thread; {} released without waiting, the faulted instruction replayed on the copy {} times and "
	    "waiting for the release {} times){}\n",
	    seconds(static_cast<uint64_t>(now - last)), cp_reads, seconds(cp_ns), ordered, seconds(ordered_ns), not_waited,
	    staged, other_reads, seconds(other_ns), gpu_bytes, false_share, replayed, seconds(dispatch_ns), seconds(wait_ns),
	    seconds(release_ns), async_rel, replayed_cp, waited_cp,
	    stats.line_overflow.load(std::memory_order_relaxed) ? "; GPU line table overflowed" : ""));
}

void BufferCache::ReadMemoryAsyncTimed(uint64_t vaddr, uint64_t size, bool is_write, bool guest_fault,
                                       bool command_processor) {
	auto&             gpu         = m_scheduler.Context().GetGpu();
	uint64_t          tick        = 0;
	uint64_t          read_size   = size;
	uint64_t          pages_begin = 0;
	uint64_t          pages_end   = 0;
	ReadbackQueueRead queue_read;
	const bool        ordered        = command_processor;
	const bool        readback_queue = !command_processor || ordered;
	if (ordered) {
		const auto started = SteadyNs();
		const auto skipped = gpu.WaitForOrderedOperations(
		    Common::AlignDown(vaddr, TRACKER_PAGE_SIZE), Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE) + ReadAheadLimit);
		auto& stats = g_readback_stats;
		stats.cp_ordered.fetch_add(1, std::memory_order_relaxed);
		stats.cp_ordered_ns.fetch_add(static_cast<uint64_t>(SteadyNs() - started), std::memory_order_relaxed);
		stats.cp_not_waited.fetch_add(skipped, std::memory_order_relaxed);
	}
	auto&      split          = g_readback_stats;
	const auto dispatch_start = SteadyNs();
	size_t     readback_path  = 3;
	std::vector<std::shared_ptr<std::atomic<bool>>> inflight_flags;
	const auto note_split     = [&](std::atomic<uint64_t>& counter, int64_t since) {
		if (!command_processor) {
			counter.fetch_add(static_cast<uint64_t>(SteadyNs() - since), std::memory_order_relaxed);
		}
	};
	gpu.SendReadbackCommandSync([&] {
		const CommandScheduler::LaneScope lane_scope(0);
		if (is_write && !IsRegionRegistered(vaddr, size)) {
			return;
		}
		if (TryGuestReadFromFeedback(vaddr, size, is_write)) {
			return;
		}
		auto& buffer = m_slot_buffers[FindBuffer(vaddr, size)];
		read_size    = guest_fault ? ReadAheadSize(buffer, vaddr, size) : size;
		pages_begin  = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
		pages_end    = Common::AlignUp(vaddr + read_size, TRACKER_PAGE_SIZE);
		tick         = InFlightReadbackTick(pages_begin, pages_end);
		if (const auto in_place = InPlaceGpuWriteTick(pages_begin, pages_end - pages_begin); in_place != 0) {
			InPlaceMemory::NoteReadWait();
			tick = std::max(tick, in_place);
		}
		bool       latest_unknown = false;
		const auto latest_writes  = m_write_ticks.LatestLanes(pages_begin, pages_end, latest_unknown);
		NoteReadbackWait(pages_begin, pages_end, false, latest_unknown || m_scheduler.IsOpen(latest_writes));
		const bool guest_read = guest_fault && !is_write;
		if (guest_read && !command_processor) {
			(m_gpu_modified_ranges.Intersects(vaddr, size) ? g_readback_stats.other_gpu_bytes
			                                                : g_readback_stats.other_false_sharing)
			    .fetch_add(1, std::memory_order_relaxed);
		}
		readback_path = tick != 0 ? 0 : 3;
		if (tick != 0) g_rbq_tick[InFlightReadbackTick(pages_begin, pages_end) != 0 ? 0 : 1].fetch_add(1, std::memory_order_relaxed);
		if (tick != 0 && !InFlightReadbacksPublishable(pages_begin, pages_end, inflight_flags)) {
			inflight_flags.clear();
		}
		if (tick == 0 && readback_queue &&
		    StartReadbackQueueRead(buffer, vaddr, read_size, pages_begin, pages_end, queue_read,
		                           guest_read)) {
			tick = queue_read.recorded;
			readback_path = 1;
		} else if (DownloadBufferMemory<true>(buffer, vaddr, read_size)) {
			readback_path = 2;
			const auto recorded = m_scheduler.CurrentTick();
			m_inflight_readbacks.push_back({pages_begin, pages_end, recorded});
			tick = std::max(tick, recorded);
		}
		if (guest_read) {
			NoteGuestReadPages(pages_begin, pages_end);
		}
		if (tick == 0) {
			ReleaseReadback(vaddr, size, pages_begin, pages_end, 0, is_write);
			return;
		}
		if (queue_read.slot == nullptr && tick >= m_scheduler.CurrentTick()) {
			m_scheduler.Flush();
		}
	});
	note_split(split.other_dispatch_ns, dispatch_start);
	if (tick == 0) {
		return;
	}
	const bool replay_after = g_readback_replay.allowed && !is_write && !command_processor;
	const auto release      = [&](Common::UniqueFunction<void>&& operation) {
		const auto release_start = SteadyNs();
		if (replay_after && gpu.PostReadbackCommand(std::move(operation))) {
			g_readback_replay.published = true;
			g_readback_replay.begin     = vaddr;
			g_readback_replay.end       = vaddr + read_size;
			split.released_async.fetch_add(1, std::memory_order_relaxed);
		} else if (RelaxDeferralOn() && !command_processor) {
			// sr64-9f KYTY_RELAX_DEFERRAL=1: the release's relaxed protections (unmarked GPU writes: no-access -> readable)
			// come back to this thread, which applies them instead of the execution thread (~0.6 ms/frame of its mprotect)
			std::vector<PageManager::DeferredRange> relaxed;
			gpu.SendReadbackCommandSync([&relaxed, op = std::move(operation)]() mutable {
				PageManager::SetRelaxSink(&relaxed);
				op();
				PageManager::SetRelaxSink(nullptr);
				if (!relaxed.empty()) PageManager::NoteRelaxPending(1);
			});
			for (const auto& range: relaxed) {
				m_memory_tracker.Pages().ApplyCurrentProtection(range.address, range.size);
			}
			if (!relaxed.empty()) PageManager::NoteRelaxPending(-1);
			g_relax_deferred.fetch_add(relaxed.size(), std::memory_order_relaxed);
		} else {
			gpu.SendReadbackCommandSync(std::move(operation));
		}
		note_split(split.other_release_ns, release_start);
	};
	const auto wait_start = SteadyNs();
	const auto note_path  = [&] {
		if (!command_processor) {
			split.path_count[readback_path].fetch_add(1, std::memory_order_relaxed);
			split.path_wait_ns[readback_path].fetch_add(static_cast<uint64_t>(SteadyNs() - wait_start),
			                                            std::memory_order_relaxed);
		}
	};
	if (queue_read.slot != nullptr) {
		FinishReadbackQueueRead(queue_read);
		note_split(split.other_wait_ns, wait_start);
		note_path();
		release([this, vaddr, size, pages_begin, pages_end, is_write, recorded = queue_read.recorded,
		         followers = std::move(queue_read.followers)] {
			const auto own = std::find_if(m_inflight_readbacks.begin(), m_inflight_readbacks.end(),
			                              [&](const InFlightReadback& readback) {
				                              return readback.begin == pages_begin &&
				                                     readback.end == pages_end &&
				                                     readback.tick == recorded;
			                              });
			if (own != m_inflight_readbacks.end()) {
				m_inflight_readbacks.erase(own);
			}
			ReleaseReadback(vaddr, size, pages_begin, pages_end, 0, is_write);
			if (!followers.empty()) {
				std::vector<uint64_t> pages;
				pages.reserve(followers.size());
				for (const auto& follower: followers) {
					pages.push_back(follower.page);
				}
				std::sort(pages.begin(), pages.end());
				std::erase_if(m_inflight_readbacks, [&](const InFlightReadback& readback) {
					return readback.tick == recorded &&
					       readback.end - readback.begin == TRACKER_PAGE_SIZE &&
					       std::binary_search(pages.begin(), pages.end(), readback.begin);
				});
				for (const auto& follower: followers) {
					if (InFlightReadbackTick(follower.page, follower.page + TRACKER_PAGE_SIZE) == 0 &&
					    !m_gpu_modified_ranges.Intersects(follower.page, TRACKER_PAGE_SIZE)) {
						UnmarkGpuModified(follower.page, TRACKER_PAGE_SIZE);
					}
				}
			}
		});
	} else {
		// only waiting for other readers' readback-queue copies: their bytes are in the backing once published, no need
		// to wait for the graphics tick they are ordered at (and all graphics work before it). Such a waiter releases
		// nothing itself: the in-flight entries at or before that tick may belong to copies not published yet, and
		// each copy's owner releases its own pages (as the readback-queue path does).
		const bool fast = readback_path == 0 && !inflight_flags.empty() && FastInFlightWaits();
		if (fast) {
			for (const auto& flag: inflight_flags) {
				flag->wait(false, std::memory_order_acquire);
			}
		} else {
			m_scheduler.GetMasterSemaphore().Wait(tick);
			m_scheduler.WaitPriorityOperations(tick);
		}
		note_split(split.other_wait_ns, wait_start);
		note_path();
		release([this, vaddr, size, pages_begin, pages_end, released = fast ? uint64_t {0} : tick, is_write] {
			ReleaseReadback(vaddr, size, pages_begin, pages_end, released, is_write);
		});
	}
}

void BufferCache::NoteGuestReadPages(uint64_t pages_begin, uint64_t pages_end) {
	const auto read = ++m_guest_reads;
	for (auto page = pages_begin; page < pages_end; page += TRACKER_PAGE_SIZE) {
		auto found = std::ranges::find(m_guest_read_pages, page, &GuestReadPage::page);
		if (found == m_guest_read_pages.end()) {
			if (m_guest_read_pages.size() >= MaxGuestReadPages) {
				found = std::ranges::min_element(m_guest_read_pages, {}, &GuestReadPage::read);
			} else {
				found = m_guest_read_pages.emplace(m_guest_read_pages.end());
			}
			found->page = page;
		}
		found->read = read;
	}
}

// yotei/debug-markers: why the readback queue refused a guest read (not GPU-written, unknown write ticks, unsubmitted
// writes), and why a read had an in-flight tick before trying it ([kyty-readback] refusals)
std::array<std::atomic<uint64_t>, 3> g_rbq_refused {};
std::array<std::atomic<uint64_t>, 2> g_rbq_tick {};

bool BufferCache::StartReadbackQueueRead(const Buffer& buffer, uint64_t vaddr, uint64_t size,
                                         uint64_t pages_begin, uint64_t pages_end,
                                         ReadbackQueueRead& read, bool followers) {
	if (!m_graphics.readback_queue || m_device_address_pending) {
		return false;
	}
	LaneTicks needed  = m_device_address_ticks;
	bool      unknown = false;
	bool      written = false;
	m_gpu_modified_ranges.ForEachInRange(pages_begin, pages_end - pages_begin, [&](uint64_t start,
	                                                                              uint64_t end) {
		needed.Merge(m_write_ticks.LatestLanes(start, end, unknown));
		written = true;
		for (const auto& [pending, bytes]: m_pending_writes) {
			unknown |= pending < end && start < pending + bytes;
		}
	});
	// yotei/debug-markers KYTY_READBACK_FLUSH_FIRST=1: when the GPU writes a guest read needs are recorded but not yet
	// submitted, submit them and read on the readback queue (which waits only for those writes) instead of recording a
	// copy at the end of the operation queue (which waits for everything recorded so far, ~a GPU frame)
	static const bool flush_first = [] {
		const char* value = std::getenv("KYTY_READBACK_FLUSH_FIRST");
		return value != nullptr && value[0] == '1';
	}();
	if (written && !unknown && flush_first && m_scheduler.IsUnsubmitted(needed)) {
		m_scheduler.Flush();
		const auto deadline = SteadyNs() + 3'000'000;
		while (m_scheduler.IsUnsubmitted(needed) && SteadyNs() < deadline) {
			Common::SpinPause();
		}
	}
	if (!written || unknown || m_scheduler.IsUnsubmitted(needed)) {
		(!written ? g_rbq_refused[0] : unknown ? g_rbq_refused[1] : g_rbq_refused[2]).fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	ReadbackQueueSlot* slot = nullptr;
	for (auto& candidate: m_readback_slots) {
		if (!candidate.busy.load(std::memory_order_acquire)) {
			slot = &candidate;
			break;
		}
	}
	if (slot == nullptr) {
		return false;
	}
	read.copies.clear();
	read.followers.clear();
	read.total_size = 0;
	CollectDownloadCopies(buffer, vaddr, size, read.copies, read.total_size);
	if (read.copies.empty()) {
		return false;
	}
	if (followers) {
		std::erase_if(m_guest_read_pages, [&](const GuestReadPage& entry) {
			return entry.read + GuestReadPageLifetime < m_guest_reads;
		});
		for (const auto& entry: m_guest_read_pages) {
			const auto page = entry.page;
			const auto end  = page + TRACKER_PAGE_SIZE;
			if ((page < pages_end && pages_begin < end) ||
			    !m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE) ||
			    InFlightReadbackTick(page, end) != 0 ||
			    m_texture_cache.IsRegionGpuModified(page, TRACKER_PAGE_SIZE)) {
				continue;
			}
			const auto* owner = m_page_table.Find(page >> PageTable::kPageBits);
			if (owner == nullptr || !*owner) {
				continue;
			}
			const auto& other = m_slot_buffers[*owner];
			if (!other.IsInBounds(page, TRACKER_PAGE_SIZE)) {
				continue;
			}
			LaneTicks latest       = m_device_address_ticks;
			bool      page_unknown = false;
			m_gpu_modified_ranges.ForEachInRange(page, TRACKER_PAGE_SIZE,
			                                     [&](uint64_t start, uint64_t finish) {
				                                     latest.Merge(m_write_ticks.LatestLanes(start, finish, page_unknown));
				                                     for (const auto& [pending, bytes]: m_pending_writes) {
					                                     page_unknown |=
					                                         pending < finish && start < pending + bytes;
				                                     }
			                                     });
			bool newer_pending = false;
			for (uint32_t lane = 0; lane < MaxLanes; lane++) {
				newer_pending |= latest.ticks[lane] > needed.ticks[lane] && !m_scheduler.IsFree(latest.ticks[lane]);
			}
			if (page_unknown || m_scheduler.IsUnsubmitted(latest) || newer_pending) {
				continue;
			}
			auto& follower = read.followers.emplace_back();
			CollectDownloadCopies(other, page, TRACKER_PAGE_SIZE, follower.copies, read.total_size);
			if (follower.copies.empty()) {
				read.followers.pop_back();
				continue;
			}
			follower.page           = page;
			follower.buffer_address = other.CpuAddress();
			follower.source         = other.Handle();
			needed.Merge(latest);
		}
	}
	slot->many   = !read.followers.empty();
	slot->source = buffer.Handle();
	slot->busy.store(true, std::memory_order_release);
	auto& queue  = slot->queue;
	auto& device = m_graphics.device;
	if (!queue.pool) {
		vk::CommandPoolCreateInfo pool_info {};
		pool_info.flags            = vk::CommandPoolCreateFlagBits::eResetCommandBuffer |
		                             vk::CommandPoolCreateFlagBits::eTransient;
		pool_info.queueFamilyIndex = m_graphics.readback_family;
		vk::CommandBufferAllocateInfo allocate {};
		allocate.level              = vk::CommandBufferLevel::ePrimary;
		allocate.commandBufferCount = 1;
		vk::FenceCreateInfo fence_info {};
		fence_info.flags = vk::FenceCreateFlagBits::eSignaled;
		if (device.createCommandPool(&pool_info, nullptr, &queue.pool) != vk::Result::eSuccess ||
		    (allocate.commandPool = queue.pool,
		     device.allocateCommandBuffers(&allocate, &queue.command) != vk::Result::eSuccess) ||
		    device.createFence(&fence_info, nullptr, &queue.fence) != vk::Result::eSuccess) {
			EXIT("BufferCache: could not create the readback queue resources\n");
		}
	}
	if (!queue.staging || queue.staging->Size() < read.total_size) {
		queue.staging = std::make_unique<Buffer>(
		    m_graphics, m_scheduler, MemoryUsage::Download, 0,
		    vk::BufferUsageFlagBits::eTransferDst,
		    std::max<uint64_t>(Common::AlignUp(read.total_size, 1024 * 1024), 1024 * 1024));
	}
	const auto command = queue.command;
	(void)device.resetFences(1, &queue.fence);
	(void)command.reset({});
	vk::CommandBufferBeginInfo begin_info {};
	begin_info.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
	(void)command.begin(&begin_info);
	command.copyBuffer(buffer.Handle(), queue.staging->Handle(),
	                   static_cast<uint32_t>(read.copies.size()), read.copies.data());
	for (const auto& follower: read.followers) {
		command.copyBuffer(follower.source, queue.staging->Handle(),
		                   static_cast<uint32_t>(follower.copies.size()), follower.copies.data());
	}
	vk::BufferMemoryBarrier after {};
	after.srcAccessMask       = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask       = vk::AccessFlagBits::eHostRead;
	after.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	after.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	after.buffer              = queue.staging->Handle();
	after.offset              = 0;
	after.size                = read.total_size;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
	                        {}, 0, nullptr, 1, &after, 0, nullptr);
	(void)command.end();
	LaneWaits waits(m_scheduler.GetMasterSemaphore(), needed, vk::PipelineStageFlagBits::eTransfer);
	vk::TimelineSemaphoreSubmitInfo timeline {};
	timeline.waitSemaphoreValueCount = waits.count;
	timeline.pWaitSemaphoreValues    = waits.values.data();
	vk::SubmitInfo submit {};
	submit.pNext              = &timeline;
	submit.waitSemaphoreCount = waits.count;
	submit.pWaitSemaphores    = waits.semaphores.data();
	submit.pWaitDstStageMask  = waits.stages.data();
	submit.commandBufferCount = 1;
	submit.pCommandBuffers    = &command;
	if (m_graphics.readback_queue.submit(1, &submit, queue.fence) != vk::Result::eSuccess) {
		EXIT("BufferCache: readback queue submission failed\n");
	}
	read.slot           = slot;
	read.buffer_address = buffer.CpuAddress();
	read.needed         = needed;
	read.recorded       = m_scheduler.CurrentTick();
	read.published      = std::make_shared<std::atomic<bool>>(false);
	m_inflight_readbacks.push_back({pages_begin, pages_end, read.recorded, read.published});
	if (read.followers.empty()) {
		m_scheduler.DeferPriorityOperation(
		    [published = read.published] { published->wait(false, std::memory_order_acquire); },
		    pages_begin, pages_end - pages_begin);
		return true;
	}
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	ranges.reserve(read.followers.size() + 1);
	ranges.emplace_back(pages_begin, pages_end - pages_begin);
	for (const auto& follower: read.followers) {
		m_inflight_readbacks.push_back({follower.page, follower.page + TRACKER_PAGE_SIZE, read.recorded, read.published});
		ranges.emplace_back(follower.page, TRACKER_PAGE_SIZE);
	}
	m_scheduler.DeferPriorityOperation(
	    [published = read.published] { published->wait(false, std::memory_order_acquire); }, ranges);
	return true;
}

void BufferCache::WaitReadbackQueueCopies(vk::Buffer buffer) {
	for (auto& slot: m_readback_slots) {
		if (slot.busy.load(std::memory_order_acquire) && (slot.source == buffer || slot.many)) {
			(void)m_graphics.device.waitForFences(1, &slot.queue.fence, VK_TRUE, UINT64_MAX);
		}
	}
}

// yotei/debug-markers KYTY_READBACK_SPLIT=1: a readback-queue read polls (every ~20 us) instead of blocking on its fence,
// to split its wait into the producer part (until the GPU work that wrote the bytes completed) and the copy part (from
// then until the readback queue's copy fence signalled); every 10 s as [kyty-readback-split]
namespace {
struct ReadbackSplitStats {
	std::atomic<uint64_t> reads {0}, producer_done_at_entry {0}, wait_ns {0}, producer_ns {0}, copy_ns {0};
	std::array<std::atomic<uint64_t>, 6> copy_buckets {};
	std::atomic<int64_t> last {0};
} g_readback_split;
bool ReadbackSplitOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_READBACK_SPLIT");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
}

void BufferCache::FinishReadbackQueueRead(ReadbackQueueRead& read) {
	auto& queue = read.slot->queue;
	if (ReadbackSplitOn()) {
		auto&      stats    = g_readback_split;
		const auto entered  = SteadyNs();
		int64_t    produced = m_scheduler.IsFree(read.needed) ? entered : 0;
		if (produced != 0) stats.producer_done_at_entry.fetch_add(1, std::memory_order_relaxed);
		for (;;) {
			if (m_graphics.device.getFenceStatus(queue.fence) == vk::Result::eSuccess) break;
			if (produced == 0 && m_scheduler.IsFree(read.needed)) produced = SteadyNs();
			const timespec pause {0, 20000};
			nanosleep(&pause, nullptr);
		}
		const auto done = SteadyNs();
		if (produced == 0) produced = done;
		stats.reads.fetch_add(1, std::memory_order_relaxed);
		stats.wait_ns.fetch_add(static_cast<uint64_t>(done - entered), std::memory_order_relaxed);
		stats.producer_ns.fetch_add(static_cast<uint64_t>(produced - entered), std::memory_order_relaxed);
		const auto copy = static_cast<uint64_t>(done - produced);
		stats.copy_ns.fetch_add(copy, std::memory_order_relaxed);
		const uint64_t edges[] = {50'000, 200'000, 500'000, 1'000'000, 3'000'000};
		size_t bucket = 0;
		while (bucket < 5 && copy >= edges[bucket]) bucket++;
		stats.copy_buckets[bucket].fetch_add(1, std::memory_order_relaxed);
		auto last = stats.last.load(std::memory_order_relaxed);
		if (last == 0) stats.last.compare_exchange_strong(last, done);
		else if (done - last >= 10'000'000'000 && stats.last.compare_exchange_strong(last, done)) {
			const auto n = std::max<uint64_t>(stats.reads.exchange(0), 1);
			std::fprintf(stderr,
			             "[kyty-readback-split] last 10 s: %llu readback-queue reads, %llu with the producer done at entry; "
			             "wait %.3f s = producer %.3f s + copy %.3f s (%.0f us each); copy part <50us %llu, <200us %llu, "
			             "<500us %llu, <1ms %llu, <3ms %llu, >=3ms %llu\n",
			             static_cast<unsigned long long>(n), static_cast<unsigned long long>(stats.producer_done_at_entry.exchange(0)),
			             static_cast<double>(stats.wait_ns.exchange(0)) / 1e9, static_cast<double>(stats.producer_ns.exchange(0)) / 1e9,
			             static_cast<double>(stats.copy_ns.load()) / 1e9, static_cast<double>(stats.copy_ns.exchange(0)) / 1e3 / n,
			             static_cast<unsigned long long>(stats.copy_buckets[0].exchange(0)),
			             static_cast<unsigned long long>(stats.copy_buckets[1].exchange(0)),
			             static_cast<unsigned long long>(stats.copy_buckets[2].exchange(0)),
			             static_cast<unsigned long long>(stats.copy_buckets[3].exchange(0)),
			             static_cast<unsigned long long>(stats.copy_buckets[4].exchange(0)),
			             static_cast<unsigned long long>(stats.copy_buckets[5].exchange(0)));
		}
	} else if (m_graphics.device.waitForFences(1, &queue.fence, VK_TRUE, UINT64_MAX) !=
	    vk::Result::eSuccess) {
		EXIT("BufferCache: readback queue wait failed\n");
	}
	m_scheduler.WaitPriorityOperations(read.needed);
	queue.staging->Invalidate(0, read.total_size);
	const auto* mapped = queue.staging->Mapped().data();
	for (const auto& copy: read.copies) {
		Libs::LibKernel::Memory::WriteBacking(read.buffer_address + copy.srcOffset,
		                                      mapped + copy.dstOffset, copy.size);
	}
	for (const auto& follower: read.followers) {
		for (const auto& copy: follower.copies) {
			Libs::LibKernel::Memory::WriteBacking(follower.buffer_address + copy.srcOffset,
			                                      mapped + copy.dstOffset, copy.size);
		}
	}
	read.slot->busy.store(false, std::memory_order_release);
	read.published->store(true, std::memory_order_release);
	read.published->notify_all();
}

bool BufferCache::InFlightReadbacksPublishable(uint64_t begin, uint64_t end,
                                               std::vector<std::shared_ptr<std::atomic<bool>>>& flags) const {
	flags.clear();
	for (const auto& readback: m_inflight_readbacks) {
		if (readback.begin < end && begin < readback.end) {
			if (!readback.published) {
				return false;
			}
			flags.push_back(readback.published);
		}
	}
	return !flags.empty();
}

uint64_t BufferCache::InFlightReadbackTick(uint64_t begin, uint64_t end) const {
	uint64_t tick = 0;
	for (const auto& readback: m_inflight_readbacks) {
		if (readback.begin < end && begin < readback.end) {
			tick = std::max(tick, readback.tick);
		}
	}
	return tick;
}

struct BufferCache::CopyFeedback {
	static constexpr uint64_t SlotSize  = 64 * 1024;
	static constexpr size_t   SlotCount = 512;
	struct Slot {
		uint64_t   address = 0, size = 0, tick = 0, mapping_epoch = 0;
		vk::Buffer owner   = nullptr;
	};
	Buffer                      download;
	std::array<Slot, SlotCount> slots {};
	std::vector<std::pair<uint64_t, size_t>> index;
	size_t                                   cursor = 0;
	[[nodiscard]] auto UpperBound(uint64_t address) {
		return std::upper_bound(index.begin(), index.end(), address,
		                        [](uint64_t value, const auto& entry) { return value < entry.first; });
	}
	[[nodiscard]] auto LowerBound(uint64_t address) {
		return std::lower_bound(index.begin(), index.end(), address,
		                        [](const auto& entry, uint64_t value) { return entry.first < value; });
	}
	bool Erase(uint64_t address) {
		const auto it = LowerBound(address);
		if (it == index.end() || it->first != address) return false;
		index.erase(it);
		return true;
	}
	bool Insert(uint64_t address, size_t slot) {
		const auto it = LowerBound(address);
		if (it != index.end() && it->first == address) return false;
		index.insert(it, {address, slot});
		return true;
	}
	std::array<uint16_t, 4096> granules {};
	void                       Count(const Slot& slot, int delta) {
		for (uint64_t g = slot.address >> 24u; g <= (slot.address + slot.size - 1) >> 24u; ++g)
			granules[g & 4095u] = static_cast<uint16_t>(granules[g & 4095u] + delta);
	}
	[[nodiscard]] bool MayOverlap(uint64_t vaddr, uint64_t size) const {
		const uint64_t first = vaddr >> 24u, last = (vaddr + size - 1) >> 24u;
		if (size == 0 || last - first >= granules.size()) return true;
		for (uint64_t g = first; g <= last; ++g)
			if (granules[g & 4095u] != 0) return true;
		return false;
	}
	CopyFeedback(GraphicContext& graphics, CommandScheduler& scheduler)
	    : download(graphics, scheduler, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst,
	               SlotCount * SlotSize) {
		const auto atom = graphics.physical_device_properties.limits.nonCoherentAtomSize;
		EXIT_IF(atom == 0 || SlotSize % atom != 0);
	}
};

void BufferCache::InvalidateCopyFeedback(uint64_t vaddr, uint64_t size) noexcept {
	if (!m_copy_feedback || m_copy_feedback->index.empty()) return;
	auto& feedback = *m_copy_feedback;
	if (!feedback.MayOverlap(vaddr, size)) return;
	auto it = feedback.LowerBound(vaddr);
	if (it != feedback.index.begin()) {
		const auto  prior = std::prev(it);
		const auto& slot  = feedback.slots[prior->second];
		if (slot.address + slot.size > vaddr) it = prior;
	}
	auto last = it;
	for (; last != feedback.index.end() && last->first < vaddr + size; ++last) {
		feedback.Count(feedback.slots[last->second], -1);
		feedback.slots[last->second].address = 0;
	}
	feedback.index.erase(it, last);
	m_copy_feedback_entries = feedback.index.size();
}

void BufferCache::ScheduleCopyFeedback(uint64_t vaddr, uint64_t size) {
	// KYTY_LANES: feedback copies are recorded on the graphics lane, over bytes no other lane is still writing
	if (CommandScheduler::CurrentLane() != 0) return;
	if (m_scheduler.LaneCount() > 1 && size != 0 && GuestRange {vaddr, size}.Valid()) {
		bool       unknown = false;
		const auto written = m_write_ticks.LatestLanes(vaddr, vaddr + size, unknown);
		for (uint32_t lane = 1; lane < MaxLanes; lane++) {
			if (written.ticks[lane] != 0 && !m_scheduler.IsFree(written.ticks[lane])) return;
		}
	}
	if (m_resources == nullptr) return;
	const auto mapping_epoch = m_resources->MappingEpoch();
	if (size == 0 || !GuestRange {vaddr, size}.Valid() || ((vaddr | size) & 3u) != 0 ||
	    size > CopyFeedback::SlotSize || !m_gpu_modified_ranges.Contains(vaddr, size) ||
	    m_texture_cache.IsRegionRegistered(vaddr, size) || !m_resources->IsMapped(vaddr, size)) {
		return;
	}
	const auto* owner_id = m_page_table.Find(vaddr >> PageTable::kPageBits);
	auto*       owner    = owner_id != nullptr && *owner_id ? GetBufferIfLive(*owner_id) : nullptr;
	if (owner == nullptr || !owner->IsInBounds(vaddr, size)) {
		return;
	}
	if (!m_copy_feedback) m_copy_feedback = std::make_unique<CopyFeedback>(m_graphics, m_scheduler);
	auto&  feedback = *m_copy_feedback;
	auto&  master   = m_scheduler.GetMasterSemaphore();
	size_t selected = CopyFeedback::SlotCount;
	for (unsigned refresh = 0; refresh < 2 && selected == CopyFeedback::SlotCount; ++refresh) {
		if (refresh != 0) master.Refresh();
		const auto completed = master.KnownGpuTick();
		for (unsigned evict = 0; evict < 2 && selected == CopyFeedback::SlotCount; ++evict) {
			for (size_t n = 0; n < CopyFeedback::SlotCount; ++n) {
				const auto  i    = (feedback.cursor + n) % CopyFeedback::SlotCount;
				const auto& slot = feedback.slots[i];
				if (slot.tick <= completed && (evict != 0 || slot.address == 0)) {
					selected = i;
					break;
				}
			}
		}
	}
	if (selected == CopyFeedback::SlotCount) {
		return;
	}
	if (m_resources->MappingEpoch() != mapping_epoch) return;
	auto& slot = feedback.slots[selected];
	if (slot.address != 0 && feedback.Erase(slot.address)) {
		feedback.Count(slot, -1);
	}
	InvalidateCopyFeedback(vaddr, size);
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto              native = command.Handle();
	vk::BufferMemoryBarrier before {};
	before.srcAccessMask       = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask       = vk::AccessFlagBits::eTransferRead;
	before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.buffer              = owner->Handle();
	before.offset              = owner->Offset(vaddr);
	before.size                = size;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eTransfer, {}, 0,
	                       nullptr, 1, &before, 0, nullptr);
	const vk::BufferCopy copy {owner->Offset(vaddr), selected * CopyFeedback::SlotSize, size};
	native.copyBuffer(owner->Handle(), feedback.download.Handle(), 1, &copy);
	auto after          = before;
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead;
	after.buffer        = feedback.download.Handle();
	after.offset        = selected * CopyFeedback::SlotSize;
	after.size          = size;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands | vk::PipelineStageFlagBits::eHost, {}, 0, nullptr,
	                       1, &after, 0, nullptr);
	slot = {vaddr, size, m_scheduler.CurrentTick(), mapping_epoch, owner->Handle()};
	if (feedback.Insert(vaddr, selected)) feedback.Count(slot, 1);
	m_copy_feedback_entries = feedback.index.size();
	feedback.cursor         = (selected + 1) % CopyFeedback::SlotCount;
}

bool BufferCache::TryReadCopyFeedback(Buffer& buffer, uint64_t vaddr, uint64_t size) {
	if (!m_copy_feedback || m_resources == nullptr) return false;
	const auto begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	if (!buffer.IsInBounds(begin, end - begin) || end - begin > CopyFeedback::SlotSize ||
	    m_texture_cache.IsRegionRegistered(begin, end - begin)) {
		return false;
	}
	std::vector<std::pair<uint64_t, uint64_t>> copies;
	m_memory_tracker.ForEachDownloadRange<false>(begin, end - begin, [&](uint64_t address, uint64_t bytes) noexcept {
		m_memory_tracker.ValidateGpuDirtyPages(m_gpu_modified_ranges, address, bytes, "copy feedback");
		m_gpu_modified_ranges.ForEachInRange(address, bytes,
		                                     [&](uint64_t first, uint64_t last) { copies.emplace_back(first, last - first); });
	});
	if (copies.empty()) return false;
	struct Part {
		uint64_t address, size, offset;
	};
	std::vector<Part> parts;
	auto&             feedback      = *m_copy_feedback;
	const auto        mapping_epoch = m_resources->MappingEpoch();
	uint64_t          latest_tick   = 0;
	for (const auto& [address, bytes_in]: copies) {
		auto cursor = address;
		while (cursor < address + bytes_in) {
			auto it = feedback.UpperBound(cursor);
			if (it == feedback.index.begin()) return false;
			--it;
			const auto& slot = feedback.slots[it->second];
			if (cursor >= slot.address + slot.size) return false;
			if (slot.owner != buffer.Handle() || m_resources->UnmappedSince(slot.mapping_epoch, slot.address, slot.size) ||
			    !m_resources->IsMapped(slot.address, slot.size)) {
				return false;
			}
			const auto bytes = std::min(address + bytes_in, slot.address + slot.size) - cursor;
			parts.push_back({cursor, bytes, it->second * CopyFeedback::SlotSize + cursor - slot.address});
			latest_tick = std::max(latest_tick, slot.tick);
			cursor += bytes;
		}
	}
	if (!m_scheduler.IsFree(latest_tick)) return false;
	m_scheduler.WaitPriorityOperations(latest_tick);
	if (m_resources->MappingEpoch() != mapping_epoch) return false;
	for (const auto& part: parts) feedback.download.Invalidate(part.offset, part.size);
	for (const auto& part: parts) {
		LibKernel::Memory::WriteBacking(part.address, feedback.download.Mapped().data() + part.offset, part.size);
	}
	for (const auto& [address, bytes]: copies) {
		if (m_gpu_modified_ranges.Subtract(address, bytes)) {
			NoteGpuModifiedChange(address, bytes, false);
		}
		ForgetColorMetadataChecks(address, bytes);
	}
	UnmarkGpuModified(begin, end - begin);
	return true;
}

bool BufferCache::TryGuestReadFromFeedback(uint64_t vaddr, uint64_t size, bool is_write) {
	if (m_copy_feedback_entries == 0 || !m_copy_feedback) return false;
	auto& feedback = *m_copy_feedback;
	if (!feedback.MayOverlap(vaddr, size) || !IsRegionRegistered(vaddr, size)) return false;
	auto first = vaddr, last = vaddr + size;
	if (auto it = feedback.UpperBound(vaddr); it != feedback.index.begin()) {
		const auto& slot = feedback.slots[std::prev(it)->second];
		if (slot.address <= vaddr && vaddr < slot.address + slot.size) {
			first = std::min(first, slot.address);
			last  = std::max(last, slot.address + slot.size);
		}
	}
	if (InFlightReadbackTick(Common::AlignDown(first, TRACKER_PAGE_SIZE), Common::AlignUp(last, TRACKER_PAGE_SIZE)) != 0)
		return false;
	auto& buffer = m_slot_buffers[FindBuffer(vaddr, size)];
	if (last - first == size || !buffer.IsInBounds(first, last - first) ||
	    !TryReadCopyFeedback(buffer, first, last - first)) {
		if (!TryReadCopyFeedback(buffer, vaddr, size)) return false;
	}
	if (is_write) m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
	return true;
}

void BufferCache::ReleaseReadback(uint64_t vaddr, uint64_t size, uint64_t pages_begin,
                                  uint64_t pages_end, uint64_t tick, bool is_write) {
	std::erase_if(m_inflight_readbacks,
	              [tick](const InFlightReadback& readback) { return readback.tick <= tick; });
	if (InFlightReadbackTick(pages_begin, pages_end) != 0) {
		return;
	}
	if (m_gpu_modified_ranges.Intersects(pages_begin, pages_end - pages_begin)) {
		// sr64-9f KYTY_GPU_LINES_RECOMPUTE=3/4: every readback of these pages has landed and GPU bytes remain on them:
		// recompute their current GPU lines from the exact ranges now (the downloads' Subtract did not)
		if (const int mode = LinesRecomputeMode(); mode == 3 || mode == 4) {
			ForgetCurrentGpuLines(pages_begin, pages_end - pages_begin);
		}
		return;
	}
	UnmarkGpuModified(pages_begin, pages_end - pages_begin);
	if (is_write) {
		m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
	}
}

uint64_t BufferCache::ReadAheadSize(const Buffer& buffer, uint64_t vaddr, uint64_t size) const {
	static constexpr uint64_t MaxReadAhead = ReadAheadLimit;
	const auto                faulting_begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto                faulting_end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	const auto                limit =
	    std::min(buffer.CpuAddress() + buffer.Size(), faulting_end + MaxReadAhead);
	// newest GPU write per lane (KYTY_LANES); unknown: a byte without a record or a write still pending
	const auto latest_write = [&](uint64_t begin, uint64_t end, bool& unknown) {
		LaneTicks latest;
		m_gpu_modified_ranges.ForEachInRange(begin, end - begin, [&](uint64_t first, uint64_t last) {
			latest.Merge(m_write_ticks.LatestLanes(first, last, unknown));
			for (const auto& [pending, bytes]: m_pending_writes) {
				if (pending < last && first < pending + bytes) {
					unknown = true;
				}
			}
		});
		return latest;
	};
	const auto none = [](const LaneTicks& ticks) {
		return std::ranges::all_of(ticks.ticks, [](uint64_t tick) { return tick == 0; });
	};
	bool       needed_unknown = false;
	const auto needed         = latest_write(faulting_begin, faulting_end, needed_unknown);
	if (!needed_unknown && none(needed)) {
		return size;
	}
	// with the faulting pages' writes still open everything is flushed anyway; else read ahead only pages whose
	// writes are submitted already
	const bool                     open = needed_unknown || m_scheduler.IsOpen(needed);
	std::array<uint64_t, MaxLanes> bound {};
	for (uint32_t lane = 0; lane < MaxLanes; lane++) {
		bound[lane] = open || lane >= m_scheduler.LaneCount()
		                  ? UINT64_MAX
		                  : m_scheduler.GetMasterSemaphore().CurrentTick(lane) - TickStep;
	}
	auto end    = faulting_end;
	auto cursor = faulting_end;
	while (cursor + TRACKER_PAGE_SIZE <= limit &&
	       !m_texture_cache.IsRegionGpuModified(cursor, TRACKER_PAGE_SIZE)) {
		if (!m_gpu_modified_ranges.Intersects(cursor, TRACKER_PAGE_SIZE)) {
			cursor += TRACKER_PAGE_SIZE;
			continue;
		}
		bool       page_unknown = false;
		const auto ticks        = latest_write(cursor, cursor + TRACKER_PAGE_SIZE, page_unknown);
		if ((page_unknown && !open) || (!page_unknown && none(ticks))) {
			break;
		}
		bool newer = false;
		for (uint32_t lane = 0; lane < MaxLanes; lane++) {
			newer |= ticks.ticks[lane] > bound[lane];
		}
		if (newer) {
			break;
		}
		cursor += TRACKER_PAGE_SIZE;
		end = cursor;
	}
	return end > faulting_end ? end - vaddr : size;
}

BufferId BufferCache::FindBuffer(uint64_t vaddr, uint64_t size) {
	if (vaddr == 0) {
		return NULL_BUFFER_ID;
	}
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid buffer discovery request\n");
	}
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			return *owner;
		}
	}
	return CreateBuffer(vaddr, size);
}

void BufferCache::CacheFaultedMemory(uint64_t vaddr, uint64_t size) {
	for (size_t i = 0; i < StaleRingSize; i++) {
		const auto address = m_stale_ring[i * 2].load(std::memory_order_relaxed);
		const auto length  = m_stale_ring[i * 2 + 1].load(std::memory_order_relaxed);
		if (length != 0 && address < vaddr + size && vaddr < address + length) {
			Common::HackNotice::Report(
			    "buffer released by age reached again by a device-address fault",
			    "BufferCache::CacheFaultedMemory", 0, 0,
			    "a shader read that memory before the buffer existed again (first read may be zero)");
			break;
		}
	}
	if (const auto id = FindBuffer(vaddr, size)) {
		m_slot_buffers[id].device_address_pinned = true;
	}
}

BufferCache::OverlapResult BufferCache::ResolveOverlaps(uint64_t vaddr, uint64_t size) {
	static constexpr int      StreamLeapThreshold = 16;
	static constexpr uint64_t StreamLeapSize      = CACHING_PAGESIZE * 128;

	auto       begin      = vaddr;
	auto       end        = vaddr + size;
	const auto find_first = [&](uint64_t address) {
		auto first = m_buffers.lower_bound(address);
		if (first != m_buffers.begin()) {
			const auto  previous = std::prev(first);
			const auto& buffer   = m_slot_buffers[previous->second];
			if (buffer.CpuAddress() + buffer.Size() > address) {
				first = previous;
			}
		}
		return first;
	};
	auto first           = find_first(begin);
	auto last            = first;
	int  stream_score    = 0;
	bool has_stream_leap = false;
	for (; last != m_buffers.end() && last->first < end; ++last) {
		const auto& buffer        = m_slot_buffers[last->second];
		const auto  buffer_begin  = buffer.CpuAddress();
		const auto  buffer_end    = buffer_begin + buffer.Size();
		const bool  expands_left  = buffer_begin < begin;
		const bool  expands_right = buffer_end > end;
		begin                     = std::min(begin, buffer_begin);
		end                       = std::max(end, buffer_end);
		if (!has_stream_leap && (stream_score += buffer.StreamScore()) > StreamLeapThreshold) {
			has_stream_leap = true;
			if (expands_left) {
				end += std::min(StreamLeapSize, (vaddr < LOWER_ADDRESS_SIZE ? LOWER_ADDRESS_SIZE
				                                       : LibKernel::Memory::kExtendedMemoryBase +
				                                             LibKernel::Memory::kExtendedMemorySize) - end);
			}
			if (expands_right) {
				const auto minimum = vaddr < LOWER_ADDRESS_SIZE
				                         ? CACHING_PAGESIZE * 2
				                         : LibKernel::Memory::kExtendedMemoryBase;
				if (begin > minimum) {
					begin -= std::min(StreamLeapSize, begin - minimum);
				}
				first = find_first(begin);
				begin = std::min(begin, first->first);
			}
		}
	}
	return {first, last, begin, end, has_stream_leap};
}

void BufferCache::JoinOverlap(BufferId new_id, BufferId overlap_id, bool accumulate_stream_score) {
	auto& new_buffer = m_slot_buffers[new_id];
	auto& overlap    = m_slot_buffers[overlap_id];
	if (accumulate_stream_score) {
		new_buffer.IncreaseStreamScore(overlap.StreamScore() + 1);
	}
	new_buffer.device_address_pinned |= overlap.device_address_pinned;
	if (!new_buffer.InPlace()) {
		new_buffer.CopyFrom(m_scheduler.Current(), overlap, 0,
		                    overlap.CpuAddress() - new_buffer.CpuAddress(), overlap.Size());
		NoteWrite(overlap.CpuAddress(), overlap.Size());
	}
	DeleteBuffer(overlap_id);
}

bool BufferCache::KeepBusyOnce() noexcept {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_KEEP_BUSY_ONCE");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

void BufferCache::NewUploadGeneration() noexcept {
	if (KeepBusyOnce()) RegionManager::s_upload_gen++;
}

void BufferCache::NoteOperationGeneration(uint64_t submit_id, bool sync) noexcept {
	static uint64_t last_submit = 0;
	if (submit_id != last_submit || sync) {
		last_submit = submit_id;
		NewUploadGeneration();
	}
}

BufferId BufferCache::CreateBuffer(uint64_t vaddr, uint64_t size) {
	NewUploadGeneration();
	const auto end = Common::AlignUp(vaddr + size, CACHING_PAGESIZE);
	vaddr = Common::AlignDown(vaddr, CACHING_PAGESIZE);
	size               = end - vaddr;
	const auto overlap = ResolveOverlaps(vaddr, size);

	constexpr auto flags = AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress;
	const auto     bytes = overlap.end - overlap.begin;
	std::optional<InPlaceMemory::Imported> imported;
	if (m_in_place && m_memory_tracker.TouchesCommandMemory(overlap.begin, bytes)) {
		if (m_gpu_modified_ranges.Intersects(overlap.begin, bytes) || m_memory_tracker.EverGpuWritten(overlap.begin, bytes)) {
			InPlaceMemory::NoteGpuWrittenRefusal();
		} else {
			imported = m_in_place->Import(m_graphics, overlap.begin, bytes, flags);
		}
	}
	const auto id = imported.has_value()
	                    ? m_slot_buffers.insert(m_graphics, m_scheduler, overlap.begin, bytes, imported->buffer,
	                                            imported->address)
	                    : m_slot_buffers.insert(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, overlap.begin, flags,
	                                            bytes);
	const auto& buffer = m_slot_buffers[id];
	SetVulkanObjectNameF(m_graphics.device, buffer.Handle(),
	                     "Kyty.GameBuffer[guest=0x{:016x} size=0x{:x}]", overlap.begin,
	                     overlap.end - overlap.begin);
	for (auto it = overlap.first; it != overlap.last;) {
		const auto old_id = (it++)->second;
		JoinOverlap(id, old_id, !overlap.has_stream_leap);
	}
	Register(id);
	return id;
}

bool BufferCache::NoImageStartsAt(uint64_t vaddr) const noexcept {
	TextureCache::ImagePageTable::PageRange pages {};
	return TextureCache::ImagePageTable::TryGetPageRange(vaddr, 1, pages) &&
	       !m_texture_cache.m_registered_pages.Any(pages.first, pages.last_exclusive);
}

void BufferCache::NoteLaneRegistration() {
	static uint64_t count = 0, busy = 0, logged_count = 0, logged_busy = 0;
	static auto     last  = std::chrono::steady_clock::now();
	count++;
	auto& master = m_scheduler.GetMasterSemaphore();
	for (uint32_t lane = 0; lane < m_scheduler.LaneCount(); lane++) {
		if (lane != CommandScheduler::CurrentLane() && !master.IsFree(master.CurrentTick(lane) - TickStep)) {
			busy++;
			break;
		}
	}
	if (const auto now = std::chrono::steady_clock::now(); now - last >= std::chrono::seconds(10)) {
		std::fprintf(stderr,
		             "[kyty-lanes] %llu buffer (un)registrations (BDA page table changes) in the last %.0f s, %llu while "
		             "another lane had work in flight\n",
		             static_cast<unsigned long long>(count - logged_count),
		             std::chrono::duration<double>(now - last).count(),
		             static_cast<unsigned long long>(busy - logged_busy));
		last         = now;
		logged_count = count;
		logged_busy  = busy;
	}
}

void BufferCache::NoteLaneUpload(uint64_t address, uint64_t bytes) noexcept {
	if (m_scheduler.LaneCount() == 1) {
		return;
	}
	m_upload_ticks.Assign(address, address + bytes, m_scheduler.CurrentTick(), m_scheduler.GetMasterSemaphore());
}

void BufferCache::WaitForOtherLaneUploads(uint64_t vaddr, uint64_t size) {
	if (m_scheduler.LaneCount() == 1 || size == 0) {
		return;
	}
	bool unknown = false;
	auto ticks   = m_upload_ticks.LatestLanes(vaddr, vaddr + size, unknown);
	ticks.ticks[CommandScheduler::CurrentLane()] = 0;
	for (const auto tick: ticks.ticks) {
		// the whole open command buffer waits: uploads of this operation may be batched in it already
		if (tick != 0) m_scheduler.WaitOnLane(tick, false);
	}
}

// yotei/debug-markers KYTY_KEEP_BUSY_ALL=1: outside device-address sync passes, uploads pass the frame number as the
// sync count, so pages the CPU rewrites every frame stay CPU-dirty and writable (RegionManager keep-busy: MinWrites 3,
// MaxGap 3, revalidated every 12) instead of faulting and being re-protected each frame
// KYTY_KEEP_BUSY_FRAMES=1 (with KYTY_KEEP_BUSY_ALL=1): device-address passes count in frames too. Their own pass
// numbers (++m_device_syncs) and the frame numbers are two counters, so a page uploaded by both kinds of pass never saw
// a "soon" repeat and was cleaned at every upload
uint32_t BufferCache::UploadSyncPass() const {
	static const bool all = [] {
		const char* value = std::getenv("KYTY_KEEP_BUSY_ALL");
		return value != nullptr && value[0] == '1';
	}();
	static const bool frames = [] {
		const char* value = std::getenv("KYTY_KEEP_BUSY_FRAMES");
		return value != nullptr && value[0] == '1';
	}();
	// KYTY_KEEP_BUSY_COMMANDS=1 acts as KYTY_KEEP_BUSY_ALL=1 for the sync numbers, keeping only command blocks
	static const bool commands = [] {
		const char* value = std::getenv("KYTY_KEEP_BUSY_COMMANDS");
		return value != nullptr && value[0] == '1';
	}();
	if (commands) {
		if (m_device_sync_pass != 0 && !frames) return m_device_sync_pass;
		return static_cast<uint32_t>(m_scheduler.Context().FrameNumber() | 0x80000000u);
	}
	if (m_device_sync_pass != 0 && !(all && frames)) return m_device_sync_pass;
	return all ? static_cast<uint32_t>(m_scheduler.Context().FrameNumber() | 0x80000000u) : 0u;
}

bool BufferCache::SynchronizeBuffer(Buffer& buffer, uint64_t vaddr, uint64_t size, bool is_written,
                                    bool is_texel_buffer) {
	WaitForOtherLaneUploads(vaddr, size);
	if (buffer.InPlace()) {
		if (is_texel_buffer && !is_written && !NoImageStartsAt(vaddr)) {
			NoteInPlaceGpuWrite(vaddr, size, InPlaceMemory::WriteKind::TexelBuffer);
			return SynchronizeBufferFromImage(buffer, vaddr, size);
		}
		return false;
	}
	if (!is_written && !m_memory_tracker.IsRegionCpuModified(vaddr, size)) {
		if (is_texel_buffer && !NoImageStartsAt(vaddr)) {
			return SynchronizeBufferFromImage(buffer, vaddr, size);
		}
		return false;
	}
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size = 0;
	const MemoryTracker::UploadScope upload_scope;
	m_memory_tracker.ForEachUploadRange(
	    vaddr, size, is_written,
	    [&](uint64_t address, uint64_t bytes) noexcept {
		    copies.emplace_back(total_size, buffer.Offset(address), bytes);
		    total_size += bytes;
		    NoteUpload(address, bytes);
	    },
	    [&]() noexcept {
		    RecordBufferUpload(buffer, copies, UploadCopies(buffer, copies, total_size));
		    copies.clear();
		    total_size = 0;
	    },
	    UploadSyncPass());
	if (is_texel_buffer && !is_written && !NoImageStartsAt(vaddr)) {
		return SynchronizeBufferFromImage(buffer, vaddr, size);
	}
	return false;
}

// yotei/debug-markers KYTY_UPLOAD_NO_WAR=1 (unsafe ceiling): buffer uploads skip their write-after-read barrier (all
// earlier GPU work before the copy), keeping only the barrier after the copy; sizes the drains uploads cost
static bool UploadNoWar() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_UPLOAD_NO_WAR");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

void BufferCache::RecordBufferUpload(Buffer& buffer, std::span<const vk::BufferCopy> copies,
                                     vk::Buffer source) {
	if (source && m_upload_batching && source == m_staging_buffer.Handle()) {
		m_upload_batch_buffers.push_back(
		    {buffer.Handle(), buffer.BufferDeviceAddress(), static_cast<uint32_t>(copies.size())});
		m_upload_batch_copies.insert(m_upload_batch_copies.end(), copies.begin(), copies.end());
	} else if (source) {
		auto& command = m_scheduler.Current();
		command.EndRendering();
		const auto native = command.Handle();
		vk::BufferMemoryBarrier before {};
		before.srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite |
		                       vk::AccessFlagBits::eTransferRead |
		                       vk::AccessFlagBits::eTransferWrite;
		before.dstAccessMask       = vk::AccessFlagBits::eTransferWrite;
		before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.buffer              = buffer.Handle();
		before.offset              = 0;
		before.size                = buffer.Size();
		if (!UploadNoWar())
		native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
		                       vk::PipelineStageFlagBits::eTransfer,
		                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 1, &before, 0, nullptr);
		native.copyBuffer(source, buffer.Handle(), static_cast<uint32_t>(copies.size()),
		                  copies.data());
		auto after          = before;
		after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
		after.dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
		native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
		                       vk::PipelineStageFlagBits::eAllCommands,
		                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 1, &after, 0, nullptr);
	}
}

void BufferCache::SynchronizeBuffers(std::span<Buffer* const>                       buffers,
                                     std::span<const std::pair<uint64_t, uint64_t>> ranges) {
	if (m_span_copies.size() < buffers.size()) {
		m_span_copies.resize(buffers.size());
	}
	m_span_sizes.assign(buffers.size(), 0);
	for (size_t index = 0; index < buffers.size(); index++) {
		m_span_copies[index].clear();
	}
	for (const auto& [address, bytes]: ranges) {
		WaitForOtherLaneUploads(address, bytes);
	}
	const MemoryTracker::UploadScope upload_scope;
	m_memory_tracker.ForEachUploadRanges(
	    ranges,
	    [&](size_t index, uint64_t address, uint64_t bytes) noexcept {
		    m_span_copies[index].emplace_back(m_span_sizes[index], buffers[index]->Offset(address),
		                                      bytes);
		    m_span_sizes[index] += bytes;
		    NoteUpload(address, bytes);
	    },
	    [&]() noexcept {
		    for (size_t index = 0; index < buffers.size(); index++) {
			    const auto source =
			        UploadCopies(*buffers[index], m_span_copies[index], m_span_sizes[index]);
			    RecordBufferUpload(*buffers[index], m_span_copies[index], source);
		    }
	    },
	    UploadSyncPass());
}

vk::Buffer BufferCache::UploadCopies(Buffer& buffer, std::span<vk::BufferCopy> copies,
                                     uint64_t total_size) {
	if (copies.empty()) {
		return nullptr;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferUploadBytes, total_size);
	g_write_block_stats.uploaded.fetch_add(total_size, std::memory_order_relaxed);

	auto*      host_copies = m_scheduler.HostCopies();
	const auto ring        = m_staging_buffer.Mapped();
	const bool hand_over   = host_copies != nullptr && m_staging_buffer.IsCoherent() &&
	                         GuestGpu::IsGpuThread();
	const auto source = UploadMemory(m_graphics, m_scheduler, m_staging_buffer, total_size, 16,
	    vk::BufferUsageFlagBits::eTransferSrc, [&](uint8_t* mapped, uint64_t base_offset) {
		const bool in_ring =
		    hand_over && mapped >= ring.data() && mapped < ring.data() + ring.size();
		if (auto& deferred = MemoryTracker::DeferredProtects(); !deferred.empty()) {
			bool queued = in_ring;
			for (const auto& copy: copies) {
				queued = queued && LibKernel::Memory::FindBackingPointer(buffer.CpuAddress() + copy.dstOffset, copy.size) != nullptr;
			}
			for (const auto& item: deferred) {
				if (queued) {
					host_copies->Call(
					    [](void* manager, uint64_t address, uint64_t size) {
						    static_cast<RegionManager*>(manager)->ApplyDeferredProtection(address, size);
					    },
					    item.manager, item.address, item.size);
				} else {
					item.manager->ApplyDeferredProtection(item.address, item.size);
				}
			}
			deferred.clear();
			if (queued) m_protect_jobs = host_copies->Flush();
		}
		for (auto& copy: copies) {
			const auto  address = buffer.CpuAddress() + copy.dstOffset;
			const void* backing =
			    in_ring ? LibKernel::Memory::FindBackingPointer(address, copy.size) : nullptr;
			if (backing != nullptr) {
				host_copies->Copy(mapped + copy.srcOffset, backing, copy.size);
			} else {
				if (m_protect_jobs != 0 && host_copies != nullptr) {
					host_copies->WaitFor(m_protect_jobs);
					m_protect_jobs = 0;
				}
				if (!LibKernel::Memory::CopySparseMemory(address, mapped + copy.srcOffset, copy.size)) {
					EXIT("BufferCache: failed to read sparse guest buffer memory\n");
				}
			}
			copy.srcOffset += base_offset;
		}
	}, !m_upload_batching);
	return source.first->Handle();
}

void BufferCache::StreamGuestData(uint8_t* destination, uint64_t vaddr, uint64_t size) {
	auto* copies = m_scheduler.HostCopies();
	if (copies != nullptr && m_stream_buffer.IsCoherent() && GuestGpu::IsGpuThread()) {
		if (const void* source = Libs::LibKernel::Memory::FindBackingPointer(vaddr, size)) {
			if (m_stream_in_place) {
				copies->CopyInline(destination, source, size);
			} else {
				copies->Copy(destination, source, size);
			}
			return;
		}
	}
	if (!LibKernel::Memory::TryReadBacking(vaddr, destination, size) &&
	    !LibKernel::Memory::CopySparseMemory(vaddr, destination, size)) {
		EXIT("BufferCache: failed to read sparse guest buffer memory at 0x%" PRIx64 " size 0x%" PRIx64
		     "\n",
		     vaddr, size);
	}
}

std::optional<uint64_t> BufferCache::StreamGuestRange(uint64_t vaddr, uint64_t size) {
	if (size == 0 || m_memory_tracker.IsRegionGpuModified(vaddr, size)) {
		return std::nullopt;
	}
	const uint64_t base   = vaddr & ~uint64_t {255};
	const uint64_t bytes  = vaddr + size - base;
	const void*    source = Libs::LibKernel::Memory::FindBackingPointer(base, bytes);
	if (source == nullptr) {
		return std::nullopt;
	}
	auto [mapped, offset] = m_stream_buffer.Map(bytes, 256, false);
	if (mapped == nullptr) {
		return std::nullopt;
	}
	auto* copies = m_scheduler.HostCopies();
	if (copies != nullptr && m_stream_buffer.IsCoherent() && GuestGpu::IsGpuThread()) {
		if (m_stream_in_place) {
			copies->CopyInline(mapped, source, bytes);
		} else {
			copies->Copy(mapped, source, bytes);
		}
	} else {
		std::memcpy(mapped, source, bytes);
	}
	m_stream_buffer.Commit();
	return offset + (vaddr - base);
}

std::optional<uint64_t> BufferCache::FindStreamCopy(uint64_t vaddr, uint64_t size) {
	if (m_memory_tracker.IsRegionGpuModified(vaddr, size)) {
		return std::nullopt;
	}
	const auto& stream = (*m_stream_memo)[((vaddr ^ (size << 40u)) * 0x9e3779b97f4a7c15ull >> 32u) % StreamMemoSlots];
	if (stream.vaddr == vaddr && stream.size == size &&
	    stream.window == m_scheduler.Context().GetRenderExecutor().DrawWindow() &&
	    stream.lap == m_stream_buffer.Lap() && stream.write_generation == m_gpu_write_generation) {
		return stream.offset;
	}
	return std::nullopt;
}

void BufferCache::NoteStreamCopy(uint64_t vaddr, uint64_t size, uint64_t offset) {
	(*m_stream_memo)[((vaddr ^ (size << 40u)) * 0x9e3779b97f4a7c15ull >> 32u) % StreamMemoSlots] = {
	    .vaddr            = vaddr,
	    .size             = size,
	    .window           = m_scheduler.Context().GetRenderExecutor().DrawWindow(),
	    .lap              = m_stream_buffer.Lap(),
	    .write_generation = m_gpu_write_generation,
	    .offset           = offset};
}

StreamBuffer& BufferCache::GetTableUploadBuffer() {
	if (!m_table_upload) {
		m_table_upload = std::make_unique<StreamBuffer>(m_graphics, m_scheduler, MemoryUsage::Stream, 32 * MiB);
	}
	return *m_table_upload;
}

vk::DeviceAddress BufferCache::TableUpload(const void* data, uint64_t size) {
	if (!m_table_upload) {
		m_table_upload = std::make_unique<StreamBuffer>(m_graphics, m_scheduler, MemoryUsage::Stream, 32 * MiB);
	}
	return m_table_upload->BufferDeviceAddress() + m_table_upload->Copy(data, size, 16);
}

uint64_t BufferCache::StreamUpload(const void* data, uint64_t size, uint64_t alignment) {
	auto* copies = m_scheduler.HostCopies();
	if (copies == nullptr || !m_stream_buffer.IsCoherent() || !GuestGpu::IsGpuThread()) {
		return m_stream_buffer.Copy(data, size, alignment);
	}
	const auto [mapped, offset] = m_stream_buffer.Map(size, alignment);
	EXIT_IF(mapped == nullptr);
	copies->CopyInline(mapped, data, size);
	m_stream_buffer.Commit();
	return offset;
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBuffer(uint64_t vaddr, uint64_t size,
                                                       bool is_written, bool is_texel_buffer,
                                                       BufferId id) {
	EXIT_IF(!(GuestRange {vaddr, size}.Valid()));
	if (is_written) {
		m_scheduler.Context().CollectHotPageWrites(vaddr, size);
	}
	return ObtainSynchronizedBuffer(vaddr, size, is_written, is_texel_buffer, id);
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainSynchronizedBuffer(
    uint64_t vaddr, uint64_t size, bool is_written, bool is_texel_buffer, BufferId id) {
	if (m_in_place && !is_texel_buffer) {
		const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
		if (owner != nullptr && *owner && m_slot_buffers[*owner].InPlace() &&
		    m_slot_buffers[*owner].IsInBounds(vaddr, size)) {
			auto& buffer = m_slot_buffers[*owner];
			TouchBuffer(buffer);
			if (is_written) {
				m_gpu_write_generation++;
				NoteInPlaceGpuWrite(vaddr, size);
			}
			return {&buffer, buffer.Offset(vaddr)};
		}
	}

	const bool  small_read = !is_written && size <= CACHING_PAGESIZE;
	StreamMemo* stream     = nullptr;
	uint64_t    window     = 0;
	if (small_read && !m_memory_tracker.IsRegionGpuModified(vaddr, size)) {
		window = m_scheduler.Context().GetRenderExecutor().DrawWindow();
		stream = &(*m_stream_memo)[((vaddr ^ (size << 40u)) * 0x9e3779b97f4a7c15ull >> 32u) %
		                           StreamMemoSlots];
		if (stream->vaddr == vaddr && stream->size == size && stream->window == window &&
		    stream->lap == m_stream_buffer.Lap() &&
		    stream->write_generation == m_gpu_write_generation) {
			return {&m_stream_buffer, stream->offset};
		}
	}

	const bool  plain_read = !is_written;
	ObtainMemo* memo       = nullptr;
	uint64_t    cpu_epoch  = 0;
	const auto  page       = vaddr >> CACHING_PAGEBITS;
	const bool  in_page    = plain_read && size != 0 &&
	                         ((vaddr + size - 1) >> CACHING_PAGEBITS) == page;
	PageMemo*   page_memo  = nullptr;
	uint32_t    page_bits  = 0;
	if (plain_read) {
		cpu_epoch = CpuDirtyEpoch(vaddr, size);
		if (in_page) {
			page_memo = &(*m_page_memo)[(page * 0x9e3779b97f4a7c15ull >> 32u) % PageMemoSlots];
			const auto first = (vaddr & (CACHING_PAGESIZE - 1)) / TRACKER_PAGE_SIZE;
			const auto last  = ((vaddr + size - 1) & (CACHING_PAGESIZE - 1)) / TRACKER_PAGE_SIZE;
			page_bits        = ((2u << last) - 1u) & ~((1u << first) - 1u);
			if (page_memo->page == page && page_memo->buffer_epoch == m_buffer_set_epoch &&
			    page_memo->cpu_epoch == cpu_epoch && (page_memo->clean & page_bits) == page_bits &&
			    (!is_texel_buffer || NoImageStartsAt(vaddr))) {
				auto& buffer = m_slot_buffers[page_memo->id];
				TouchBuffer(buffer);
				return {&buffer, vaddr - page_memo->buffer_address};
			}
		} else {
			const auto hash = (vaddr ^ (size << 40u)) * 0x9e3779b97f4a7c15ull;
			memo            = &(*m_obtain_memo)[(hash >> 32u) % ObtainMemoSlots];
			if (memo->vaddr == vaddr && memo->size == size && memo->texel == is_texel_buffer &&
			    memo->buffer_epoch == m_buffer_set_epoch && memo->cpu_epoch == cpu_epoch &&
			    (!is_texel_buffer || NoImageStartsAt(vaddr))) {
				auto& buffer = m_slot_buffers[memo->id];
				TouchBuffer(buffer);
				return {&buffer, memo->offset};
			}
		}
	}

	if (stream != nullptr && m_memory_tracker.IsRegionCpuModified(vaddr, size)) {
		const auto alignment = std::max<uint64_t>(
		    m_graphics.physical_device_properties.limits.minUniformBufferOffsetAlignment, 1);
		auto [mapped, offset] = m_stream_buffer.Map(size, alignment, false);
		if (mapped != nullptr) {
			StreamGuestData(mapped, vaddr, size);
			m_stream_buffer.Commit();
			*stream = {.vaddr            = vaddr,
			           .size             = size,
			           .window           = window,
			           .lap              = m_stream_buffer.Lap(),
			           .write_generation = m_gpu_write_generation,
			           .offset           = offset};
			return {&m_stream_buffer, offset};
		}
	}

	if (IsBufferInvalid(id) || !m_slot_buffers[id].IsInBounds(vaddr, size)) {
		id = FindBuffer(vaddr, size);
	}
	if (m_slot_buffers[id].InPlace()) {
		auto& buffer = m_slot_buffers[id];
		TouchBuffer(buffer);
		(void)SynchronizeBuffer(buffer, vaddr, size, is_written, is_texel_buffer);
		if (is_written) {
			m_gpu_write_generation++;
			NoteInPlaceGpuWrite(vaddr, size);
		}
		return {&buffer, buffer.Offset(vaddr)};
	}
	WrittenMemo* written = nullptr;
	uint64_t     written_cpu_epoch = 0;
	uint64_t     written_gpu_epoch = 0;
	if (is_written) {
		const auto hash   = (vaddr ^ (size << 40u)) * 0x9e3779b97f4a7c15ull;
		written           = &(*m_written_memo)[(hash >> 32u) % WrittenMemoSlots];
		written_cpu_epoch = RegionManager::CpuDirtyEpoch();
		written_gpu_epoch = RegionManager::GpuCleanEpoch();
		if (written->vaddr == vaddr && written->size == size &&
		    written->buffer_epoch == m_buffer_set_epoch && written->cpu_epoch == written_cpu_epoch &&
		    written->gpu_epoch == written_gpu_epoch &&
		    (IsBufferInvalid(id) || id == written->id)) {
			auto& buffer = m_slot_buffers[written->id];
			TouchBuffer(buffer);
			m_gpu_write_generation++;
			if (m_gpu_modified_ranges.Add(vaddr, size)) {
				NoteGpuModifiedChange(vaddr, size, true);
			}
			ForgetColorMetadataChecks(vaddr, size);
			NoteWrite(vaddr, size);
			return {&buffer, buffer.Offset(vaddr)};
		}
	}

	auto& buffer = m_slot_buffers[id];
	TouchBuffer(buffer);
	(void)SynchronizeBuffer(buffer, vaddr, size, is_written, is_texel_buffer);
	if (written != nullptr) {
		*written = {.vaddr        = vaddr,
		            .size         = size,
		            .buffer_epoch = m_buffer_set_epoch,
		            .cpu_epoch    = written_cpu_epoch,
		            .gpu_epoch    = written_gpu_epoch,
		            .id           = id};
	}
	if (page_memo != nullptr && (!is_texel_buffer || NoImageStartsAt(vaddr))) {
		const auto page_address = page << CACHING_PAGEBITS;
		if (page_memo->page == page && page_memo->buffer_epoch == m_buffer_set_epoch &&
		    page_memo->cpu_epoch == cpu_epoch && page_memo->id == id) {
			page_memo->clean |= page_bits;
		} else if (buffer.IsInBounds(page_address, CACHING_PAGESIZE)) {
			const bool all_clean =
			    !m_memory_tracker.IsRegionCpuModified(page_address, CACHING_PAGESIZE);
			*page_memo = {.page           = page,
			              .buffer_epoch   = m_buffer_set_epoch,
			              .cpu_epoch      = cpu_epoch,
			              .buffer_address = buffer.CpuAddress(),
			              .id             = id,
			              .clean          = all_clean ? AllPageBits : page_bits};
		}
	} else if (memo != nullptr && (!is_texel_buffer || NoImageStartsAt(vaddr))) {
		*memo = {.vaddr        = vaddr,
		         .size         = size,
		         .buffer_epoch = m_buffer_set_epoch,
		         .cpu_epoch    = cpu_epoch,
		         .offset       = buffer.Offset(vaddr),
		         .id           = id,
		         .texel        = is_texel_buffer};
	}
	if (is_written) {
		m_gpu_write_generation++;
		if (m_gpu_modified_ranges.Add(vaddr, size)) {
			NoteGpuModifiedChange(vaddr, size, true);
		}
		ForgetColorMetadataChecks(vaddr, size);
		NoteWrite(vaddr, size);
	}
	return {&buffer, buffer.Offset(vaddr)};
}

std::pair<Buffer*, uint64_t>
BufferCache::ObtainBufferWithProvenWrites(uint64_t vaddr, uint64_t size,
                                         std::span<const GuestRange> writes, BufferId id) {
	EXIT_IF(!(GuestRange {vaddr, size}.Valid()) || writes.empty());
	if (m_in_place || (vaddr & 3u) != 0) {
		return ObtainBuffer(vaddr, size, true, false, id);
	}
	if (IsBufferInvalid(id) || !m_slot_buffers[id].IsInBounds(vaddr, size)) {
		id = FindBuffer(vaddr, size);
	}
	auto& buffer = m_slot_buffers[id];
	TouchBuffer(buffer);
	(void)SynchronizeBuffer(buffer, vaddr, size, false, false);

	++m_gpu_write_generation;
	for (const auto& range: writes) {
		m_scheduler.Context().CollectHotPageWrites(range.address, range.size);
		(void)SynchronizeBuffer(buffer, range.address, range.size, true, false);
		if (m_gpu_modified_ranges.Add(range.address, range.size)) {
			NoteGpuModifiedChange(range.address, range.size, true);
		}
		ForgetColorMetadataChecks(range.address, range.size);
		NoteWrite(range.address, range.size);
	}
	return {&buffer, buffer.Offset(vaddr)};
}

bool BufferCache::PrepareDeviceAddressRead(uint64_t vaddr, uint64_t size) {
	if (size == 0) {
		return true;
	}
	if (!GuestRange {vaddr, size}.Valid()) {
		Common::HackNotice::Report("device address read outside guest memory skipped with the ray tracing data that "
		                           "needed it",
		                           "BufferCache::PrepareDeviceAddressRead", 0, 0,
		                           fmt::format("0x{:x}, {} bytes", vaddr, size));
		return false;
	}
	auto& buffer = m_slot_buffers[FindBuffer(vaddr, size)];
	TouchBuffer(buffer);
	(void)SynchronizeBuffer(buffer, vaddr, size, false, false);
	return true;
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBufferForImage(uint64_t vaddr, uint64_t size) {
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			TouchBuffer(buffer);
			(void)SynchronizeBuffer(buffer, vaddr, size, false, false);
			return {&buffer, buffer.Offset(vaddr)};
		}
	}
	if (IsRegionGpuModified(vaddr, size)) {
		return ObtainBuffer(vaddr, size, false, false);
	}
	return UploadMemory(m_graphics, m_scheduler, m_staging_buffer, size, 16,
	    vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eStorageBuffer,
	    [&](uint8_t* mapped, uint64_t) {
		if (!Libs::LibKernel::Memory::TryReadSparseBacking(vaddr, mapped, size) &&
		    !Libs::LibKernel::Memory::CopySparseMemory(vaddr, mapped, size)) {
			EXIT("BufferCache: failed to read mapped guest image backing\n");
		}
	});
}

void BufferCache::DrainHostCopies() {
	if (auto* copies = m_scheduler.HostCopies(); copies != nullptr && GuestGpu::IsGpuThread()) {
		copies->Drain();
	}
}

void BufferCache::FillBuffer(uint64_t vaddr, uint64_t size, uint32_t value, bool is_gds) {
	m_gpu_write_generation++;
	if ((vaddr & 3u) != 0 || size == 0 || (size & 3u) != 0 || size > UINT64_MAX - vaddr) {
		EXIT("BufferCache: fill range must be dword aligned\n");
	}
	if (is_gds) {
		if (vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - vaddr) {
			EXIT("BufferCache: GDS fill range is out of bounds\n");
		}
		m_gds_buffer.Fill(vaddr, size, value);
		return;
	}
	if (vaddr == 0) {
		EXIT("BufferCache: invalid fill memory address\n");
	}
	(void)m_texture_cache.ClearMeta(vaddr);
	if (!IsRegionGpuModified(vaddr, size) && !ServesInPlace(vaddr, size) && !DeferredLabelPending(vaddr, size)) {
		InvalidateMemory(vaddr, size);
		m_texture_cache.InvalidateMemory(vaddr, size);
		DrainHostCopies();
		auto* destination = reinterpret_cast<uint32_t*>(vaddr);
		std::fill(destination, destination + size / sizeof(uint32_t), value);
		LibKernel::Memory::NoteEmulatorWrite(vaddr, size);
		return;
	}

	m_texture_cache.InvalidateMemoryFromGPU(vaddr, size);
	m_in_place_write       = InPlaceMemory::WriteKind::DmaData;
	auto [dst, dst_offset] = ObtainBuffer(vaddr, size, true, true);
	m_in_place_write       = InPlaceMemory::WriteKind::Binding;
	m_texture_cache.ProtectPendingImageWriteBacks(vaddr, size);
	dst->Fill(dst_offset, size, value);
}

bool BufferCache::ReplicateBuffer(uint64_t destination, uint64_t count, uint64_t source,
                                  uint64_t pattern) {
	const auto size = count * sizeof(uint32_t);
	const auto from = pattern * sizeof(uint32_t);
	if (destination == 0 || source == 0 || ((destination | source) & 3u) != 0 || count == 0 ||
	    pattern == 0 || (destination < source + from && source < destination + size) ||
	    IsRegionGpuModified(destination, size) || IsRegionGpuModified(source, from) ||
	    m_texture_cache.FindImageFromRange(source, from) || ServesInPlace(destination, size) ||
	    DeferredLabelPending(destination, size)) {
		return false;
	}
	m_gpu_write_generation++;
	(void)m_texture_cache.ClearMeta(destination);
	InvalidateMemory(destination, size);
	m_texture_cache.InvalidateMemory(destination, size);
	DrainHostCopies();
	auto*      target = reinterpret_cast<uint8_t*>(destination);
	const auto first  = std::min(size, from);
	std::memcpy(target, reinterpret_cast<const void*>(source), first);
	for (uint64_t written = first; written < size;) {
		const auto chunk = std::min(written, size - written);
		std::memcpy(target + written, target, chunk);
		written += chunk;
	}
	LibKernel::Memory::NoteEmulatorWrite(destination, size);
	return true;
}

void BufferCache::CopyBuffer(uint64_t dst_vaddr, uint64_t src_vaddr, uint64_t size, bool dst_gds,
                             bool src_gds) {
	m_gpu_write_generation++;
	const bool dst_memory = !dst_gds;
	const bool src_memory = !src_gds;
	if ((dst_memory && dst_vaddr == 0) || (src_memory && src_vaddr == 0) || size == 0 ||
	    ((dst_gds || src_gds) && ((dst_vaddr | src_vaddr | size) & 3u) != 0) ||
	    size > UINT64_MAX - dst_vaddr || size > UINT64_MAX - src_vaddr || (dst_gds && src_gds) ||
	    (dst_gds && (dst_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - dst_vaddr)) ||
	    (src_gds && (src_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - src_vaddr))) {
		EXIT("BufferCache: invalid copy range, src=0x%016" PRIx64 " dst=0x%016" PRIx64
		     " size=0x%016" PRIx64 " src_gds=%d dst_gds=%d\n",
		     src_vaddr, dst_vaddr, size, static_cast<int>(src_gds), static_cast<int>(dst_gds));
	}
	if (src_memory && dst_memory && !IsRegionRegistered(dst_vaddr, size) &&
	    m_texture_cache.CopyToImage(dst_vaddr, src_vaddr, size)) {
		return;
	}
	if (src_memory && dst_memory && !IsRegionGpuModified(dst_vaddr, size) &&
	    !IsRegionGpuModified(src_vaddr, size) && !m_texture_cache.FindImageFromRange(src_vaddr, size) &&
	    !ServesInPlace(dst_vaddr, size) && !DeferredLabelPending(dst_vaddr, size)) {
		DrainHostCopies();
		std::memcpy(reinterpret_cast<void*>(dst_vaddr), reinterpret_cast<const void*>(src_vaddr),
		            size);
		LibKernel::Memory::NoteEmulatorWrite(dst_vaddr, size);
		return;
	}

	auto& command = m_scheduler.Current();
	if (dst_memory) {
		m_texture_cache.InvalidateMemoryFromGPU(dst_vaddr, size);
	}
	const auto src_id      = src_memory ? FindBuffer(src_vaddr, size) : BufferId {};
	const auto dst_id      = dst_memory ? FindBuffer(dst_vaddr, size) : BufferId {};
	auto [src, src_offset] = src_memory ? ObtainBuffer(src_vaddr, size, false, true, src_id)
	                                    : std::pair {&m_gds_buffer, src_vaddr};
	m_in_place_write       = InPlaceMemory::WriteKind::DmaData;
	auto [dst, dst_offset] = dst_memory ? ObtainBuffer(dst_vaddr, size, true, true, dst_id)
	                                    : std::pair {&m_gds_buffer, dst_vaddr};
	m_in_place_write       = InPlaceMemory::WriteKind::Binding;
	if (dst_memory) {
		m_texture_cache.ProtectPendingImageWriteBacks(dst_vaddr, size);
	}
	dst->CopyFrom(command, *src, src_offset, dst_offset, size);
	if (dst_memory) {
		m_texture_cache.ApplyPartialBufferCopy(dst_vaddr, size, *dst, dst_offset);
	}
}

void BufferCache::WriteTicks::Assign(uint64_t begin, uint64_t end, uint64_t tick, const MasterSemaphore& master) {
	if (begin >= end) {
		return;
	}
	auto& recent = m_recent[((begin ^ (end << 24u)) * 0x9e3779b97f4a7c15ull) >> 56u];
	if (recent.begin == begin && recent.end == end && recent.tick == tick) {
		return;
	}
	recent = {begin, end, tick};
	// yotei/debug-markers (libprosperopkg-80): KYTY_WRITE_TICKS_FAST=1 -- a range one record of this tick already covers
	// changes nothing (ops of one command buffer rewriting a buffer), and a new record merges with same-tick neighbours,
	// so contiguous writes of a tick stay one node (Latest/LatestLanes give the same answers either way)
	static const bool fast = [] {
		const char* value = std::getenv("KYTY_WRITE_TICKS_FAST");
		return value != nullptr && value[0] == '1';
	}();
	if (fast && !m_ranges.empty()) {
		const auto next = m_ranges.upper_bound(begin);
		if (next != m_ranges.begin()) {
			const auto covering = std::prev(next);
			if (covering->second.tick == tick && covering->second.end >= end) {
				return;
			}
		}
	}
	// KYTY_LANES: a still pending write of another lane over these bytes stays known
	const auto keep = [&](uint64_t first, uint64_t last, uint64_t old) {
		if (old != 0 && TickLane(old) != TickLane(tick) && !master.IsFree(old)) {
			m_superseded.push_back({std::max(first, begin), std::min(last, end), old});
		}
	};
	if (m_superseded.size() > 64) {
		std::erase_if(m_superseded, [&](const Superseded& entry) { return master.IsFree(entry.tick); });
	}
	auto it = m_ranges.lower_bound(begin);
	if (it != m_ranges.end() && it->first == begin && it->second.end == end) {
		keep(begin, end, it->second.tick);
		it->second.tick = tick;
		return;
	}
	if (it != m_ranges.begin()) {
		const auto previous = std::prev(it);
		if (previous->second.end > begin) {
			const auto right       = previous->second;
			previous->second.end = begin;
			it                     = m_ranges.emplace_hint(it, begin, right);
		}
	}
	while (it != m_ranges.end() && it->first < end) {
		keep(it->first, it->second.end, it->second.tick);
		if (it->second.end > end) {
			const auto tail = it->second;
			m_ranges.erase(it);
			m_ranges.emplace(end, tail);
			break;
		}
		it = m_ranges.erase(it);
	}
	auto added = m_ranges.emplace(begin, Range {end, tick}).first;
	if (fast) {
		if (added != m_ranges.begin()) {
			const auto previous = std::prev(added);
			if (previous->second.end == begin && previous->second.tick == tick) {
				previous->second.end = added->second.end;
				m_ranges.erase(added);
				added = previous;
			}
		}
		const auto following = std::next(added);
		if (following != m_ranges.end() && following->first == added->second.end && following->second.tick == tick) {
			added->second.end = following->second.end;
			m_ranges.erase(following);
		}
	}
}

uint64_t BufferCache::WriteTicks::Latest(uint64_t begin, uint64_t end) const {
	auto it = m_ranges.upper_bound(begin);
	if (it != m_ranges.begin()) {
		--it;
	}
	uint64_t latest = 0;
	uint64_t cursor = begin;
	for (; it != m_ranges.end() && it->first < end && cursor < end; ++it) {
		if (it->second.end <= cursor) {
			continue;
		}
		if (it->first > cursor) {
			return UINT64_MAX;
		}
		latest = std::max(latest, it->second.tick);
		cursor = it->second.end;
	}
	return cursor >= end ? latest : UINT64_MAX;
}

LaneTicks BufferCache::WriteTicks::LatestLanes(uint64_t begin, uint64_t end, bool& unknown) const {
	LaneTicks latest;
	auto      it = m_ranges.upper_bound(begin);
	if (it != m_ranges.begin()) {
		--it;
	}
	uint64_t cursor = begin;
	for (; it != m_ranges.end() && it->first < end && cursor < end; ++it) {
		if (it->second.end <= cursor) {
			continue;
		}
		if (it->first > cursor) {
			break;
		}
		latest.Add(it->second.tick);
		cursor = it->second.end;
	}
	if (cursor < end) {
		unknown = true;
	}
	for (const auto& entry: m_superseded) {
		if (entry.begin < end && begin < entry.end) {
			latest.Add(entry.tick);
		}
	}
	return latest;
}

void BufferCache::NoteReadbackWait(uint64_t begin, uint64_t end, bool device_address,
                                   bool drained) {
	const auto count = ++m_readback_count;
	if (device_address && (drained || m_device_address_hot != 0)) {
		m_device_address_hot = count;
	}
	std::erase_if(m_readback_hot, [count](const HotReadback& hot) {
		return count - hot.last_hit >= HotReadbackLifetime;
	});
	begin = Common::AlignDown(begin, TRACKER_PAGE_SIZE);
	end   = Common::AlignUp(end, TRACKER_PAGE_SIZE);
	for (auto& hot: m_readback_hot) {
		if (begin < hot.end && hot.begin < end) {
			hot.begin    = std::min(hot.begin, begin);
			hot.end      = std::max(hot.end, end);
			hot.last_hit = count;
			return;
		}
	}
	if (drained && !device_address) {
		if (m_readback_hot.size() == MaxHotReadbacks) {
			m_readback_hot.erase(std::ranges::min_element(m_readback_hot, {}, &HotReadback::last_hit));
		}
		m_readback_hot.push_back({begin, end, count});
	}
}

bool BufferCache::TakeFlushRequest() {
	if (!m_flush_requested) {
		return false;
	}
	if (m_flush_deferred_tick != 0 && m_scheduler.CurrentTick() != m_flush_deferred_tick) {
		m_flush_requested     = false;
		m_flush_deferred_tick = 0;
		return false;
	}
	const auto now = std::chrono::steady_clock::now();
	if (now - m_last_requested_flush < MinRequestedFlushInterval) {
		m_flush_deferred_tick = m_scheduler.CurrentTick();
		return false;
	}
	m_last_requested_flush = now;
	m_flush_requested      = false;
	m_flush_deferred_tick  = 0;
	return true;
}

bool BufferCache::CommitWriteTicks() {
	if (m_pending_writes.empty() && !m_device_address_pending) {
		return TakeFlushRequest();
	}
	const auto tick = m_scheduler.CurrentTick();
	for (const auto& [vaddr, size]: m_pending_writes) {
		m_write_ticks.Assign(vaddr, vaddr + size, tick, m_scheduler.GetMasterSemaphore());
	}
	if (!m_mirror_lines.empty()) {
		for (const auto& [vaddr, size]: m_pending_writes) {
			MarkMirrorLinesWritten(vaddr, size, tick);
		}
	}
	m_pending_writes.clear();
	if (m_device_address_pending) {
		m_device_address_pending = false;
		m_device_address_ticks.Add(tick);
	}
	return TakeFlushRequest();
}

void BufferCache::MarkMirrorLinesWritten(uint64_t vaddr, uint64_t size, uint64_t tick) {
	const auto end = size > UINT64_MAX - vaddr ? UINT64_MAX : vaddr + size;
	for (auto it = m_mirror_lines.lower_bound(Common::AlignDown(vaddr, MirrorLineSize));
	     it != m_mirror_lines.end() && it->first < end; ++it) {
		auto& line = it->second;
		line.tick  = 0;
		if (TickLane(tick) != 0) {
			line.foreign_tick = tick;
		}
		if (m_mirror_uses - line.last_use < MirrorFlushLifetime) {
			m_flush_requested = true;
		}
		if (line.dirty_tick != tick) {
			line.dirty_tick = tick;
			m_mirror_dirty.push_back(it->first);
		}
	}
}

void BufferCache::AddMirrorLine(uint64_t line) {
	if (m_mirror_free_slots.empty()) {
		if (m_mirror_lines.size() < MaxMirrorLines) {
			m_mirror_free_slots.push_back(static_cast<uint32_t>(m_mirror_lines.size()));
		} else {
			std::vector<uint64_t> uses;
			uses.reserve(m_mirror_lines.size());
			for (const auto& [address, entry]: m_mirror_lines) {
				uses.push_back(entry.last_use);
			}
			std::nth_element(uses.begin(), uses.begin() + uses.size() / 2, uses.end());
			const auto oldest = uses[uses.size() / 2];
			for (auto it = m_mirror_lines.begin(); it != m_mirror_lines.end();) {
				if (it->second.last_use <= oldest) {
					m_mirror_free_slots.push_back(it->second.slot);
					it = m_mirror_lines.erase(it);
				} else {
					++it;
				}
			}
		}
	}
	MirrorLine entry;
	entry.slot = m_mirror_free_slots.back();
	m_mirror_free_slots.pop_back();
	entry.last_use = ++m_mirror_uses;
	entry.dirty_tick = m_scheduler.GetMasterSemaphore().CurrentTick(0);
	m_mirror_lines.emplace(line, entry);
	m_mirror_dirty.push_back(line);
}

bool BufferCache::TryReadMirroredGpuWrites(uint64_t vaddr, void* data, uint64_t size) {
	if (size == 0 || size > MirrorMaxRead || m_device_address_pending ||
	    !GuestGpu::IsGpuThread()) {
		return false;
	}
	if (InFlightReadbackTick(vaddr, vaddr + size) != 0) {
		return false;
	}
	for (const auto& [address, bytes]: m_pending_writes) {
		if (address < vaddr + size && vaddr < address + bytes) {
			return false;
		}
	}
	LaneTicks needed  = m_device_address_ticks;
	bool      unknown = false;
	m_gpu_modified_ranges.ForEachInRange(vaddr, size, [&](uint64_t start, uint64_t end) {
		needed.Merge(m_write_ticks.LatestLanes(start, end, unknown));
	});
	if (unknown) {
		return false;
	}
	// KYTY_LANES: mirror copies are recorded on lane 0, after the writes of other lanes completed
	for (uint32_t lane = 1; lane < MaxLanes; lane++) {
		if (needed.ticks[lane] != 0 && !m_scheduler.IsFree(needed.ticks[lane])) {
			return false;
		}
	}
	const auto needed_graphics = needed.ticks[0];
	const auto open_graphics   = m_scheduler.GetMasterSemaphore().CurrentTick(0);
	const auto first = Common::AlignDown(vaddr, MirrorLineSize);
	const auto last  = Common::AlignUp(vaddr + size, MirrorLineSize);
	uint64_t   wait  = 0;
	bool       held  = true;
	std::array<uint32_t, MirrorMaxRead / MirrorLineSize + 1> slots {};
	for (auto line = first; line < last; line += MirrorLineSize) {
		const auto it = m_mirror_lines.find(line);
		if (it == m_mirror_lines.end()) {
			AddMirrorLine(line);
			held = false;
			continue;
		}
		auto& entry    = it->second;
		entry.last_use = ++m_mirror_uses;
		slots[(line - first) / MirrorLineSize] = entry.slot;
		if (entry.tick == 0 || entry.tick < needed_graphics) {
			held = false;
			if (entry.dirty_tick != open_graphics) {
				entry.dirty_tick = open_graphics;
				m_mirror_dirty.push_back(line);
			}
		}
		wait = std::max(wait, entry.tick);
	}
	if (!held || wait >= open_graphics) {
		return false;
	}
	const auto wait_start = std::chrono::steady_clock::now();
	m_scheduler.GetMasterSemaphore().Wait(wait);
	m_mirror_flush_use = m_mirror_uses;
	m_scheduler.WaitPriorityOperations(needed);
	if (const auto waited = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - wait_start).count();
	    waited > 5000) {
		Libs::LibKernel::Memory::NoteMirrorReadWait(static_cast<uint64_t>(waited));
	}
	if (!Libs::LibKernel::Memory::TryReadBacking(vaddr, data, size)) {
		return false;
	}
	const auto* mapped = m_mirror->Mapped().data();
	m_gpu_modified_ranges.ForEachInRange(vaddr, size, [&](uint64_t start, uint64_t end) {
		while (start < end) {
			const auto line   = Common::AlignDown(start, MirrorLineSize);
			const auto chunk  = std::min(end, line + MirrorLineSize) - start;
			const auto slot   = slots[(line - first) / MirrorLineSize];
			const auto offset = uint64_t {slot} * MirrorLineSize + (start - line);
			m_mirror->Invalidate(offset, chunk);
			std::memcpy(static_cast<uint8_t*>(data) + (start - vaddr), mapped + offset, chunk);
			Libs::LibKernel::Memory::WriteBacking(start, mapped + offset, chunk);
			start += chunk;
		}
	});
	if (m_gpu_modified_ranges.Subtract(vaddr, size)) {
		NoteGpuModifiedChange(vaddr, size, false);
		UnmarkPagesWithoutGpuBytes(vaddr, size);
	}
	return true;
}

void BufferCache::UnmarkPagesWithoutGpuBytes(uint64_t vaddr, uint64_t size) {
	const auto end = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	for (auto page = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE); page < end; page += TRACKER_PAGE_SIZE) {
		if (m_memory_tracker.IsRegionGpuModified(page, TRACKER_PAGE_SIZE) &&
		    !m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE) &&
		    InFlightReadbackTick(page, page + TRACKER_PAGE_SIZE) == 0) {
			UnmarkGpuModified(page, TRACKER_PAGE_SIZE);
		}
	}
}

void BufferCache::RecordMirrorCopies(CommandBuffer& command) {
	// KYTY_LANES: mirror copies are recorded on the graphics lane only
	if (m_mirror_dirty.empty() || !GuestGpu::IsGpuThread() || CommandScheduler::CurrentLane() != 0) {
		return;
	}
	if (!m_mirror) {
		m_mirror = std::make_unique<Buffer>(m_graphics, m_scheduler, MemoryUsage::Download, 0,
		                                    vk::BufferUsageFlagBits::eTransferDst,
		                                    uint64_t {MaxMirrorLines} * MirrorLineSize);
	}
	std::sort(m_mirror_dirty.begin(), m_mirror_dirty.end());
	m_mirror_dirty.erase(std::unique(m_mirror_dirty.begin(), m_mirror_dirty.end()),
	                     m_mirror_dirty.end());
	const auto tick = m_scheduler.CurrentTick();
	command.EndRendering();
	const auto native = command.Handle();
	vk::MemoryBarrier before {};
	before.srcAccessMask = vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask = vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, {}, 1, &before, 0, nullptr, 0,
	                       nullptr);
	std::vector<vk::BufferCopy> copies;
	const Buffer*               source = nullptr;
	const auto                  flush  = [&] {
		if (!copies.empty()) {
			native.copyBuffer(source->Handle(), m_mirror->Handle(),
			                  static_cast<uint32_t>(copies.size()), copies.data());
			copies.clear();
		}
	};
	std::vector<uint64_t> foreign;
	for (const auto line: m_mirror_dirty) {
		const auto it = m_mirror_lines.find(line);
		if (it == m_mirror_lines.end()) {
			continue;
		}
		if (it->second.foreign_tick != 0) {
			// written on another lane: copied once that write completed
			if (!m_scheduler.IsFree(it->second.foreign_tick)) {
				foreign.push_back(line);
				continue;
			}
			it->second.foreign_tick = 0;
		}
		const auto* owner = m_page_table.Find(line >> PageTable::kPageBits);
		if (owner == nullptr || !*owner) {
			continue;
		}
		const auto& buffer = m_slot_buffers[*owner];
		if (buffer.is_deleted || !buffer.IsInBounds(line, MirrorLineSize)) {
			continue;
		}
		if (&buffer != source) {
			flush();
			source = &buffer;
		}
		copies.push_back({buffer.Offset(line), uint64_t {it->second.slot} * MirrorLineSize,
		                  MirrorLineSize});
		it->second.tick = tick;
	}
	flush();
	m_mirror_dirty = std::move(foreign);
	vk::MemoryBarrier after {};
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
	                       {}, 1, &after, 0, nullptr, 0, nullptr);
}

bool BufferCache::DownloadOnReadbackQueue(Buffer& buffer, std::span<const vk::BufferCopy> copies,
                                          uint64_t total_size) {
	if (!m_graphics.readback_queue || m_device_address_pending) {
		return false;
	}
	const auto buffer_address = buffer.CpuAddress();
	LaneTicks  needed         = m_device_address_ticks;
	bool       unknown        = false;
	const auto readback_begin = buffer_address + copies.front().srcOffset;
	const auto readback_end   = buffer_address + copies.back().srcOffset + copies.back().size;
	for (const auto& copy: copies) {
		const auto begin = buffer_address + copy.srcOffset;
		const auto end   = begin + copy.size;
		for (const auto& [vaddr, size]: m_pending_writes) {
			if (vaddr < end && begin < vaddr + size) {
				NoteReadbackWait(readback_begin, readback_end, false, true);
				return false;
			}
		}
		needed.Merge(m_write_ticks.LatestLanes(begin, end, unknown));
	}
	const bool device_address = needed.ticks == m_device_address_ticks.ticks &&
	                            std::ranges::any_of(needed.ticks, [](uint64_t tick) { return tick != 0; });
	if (unknown || m_scheduler.IsOpen(needed)) {
		NoteReadbackWait(readback_begin, readback_end, device_address, true);
		return false;
	}
	NoteReadbackWait(readback_begin, readback_end, device_address, false);
	while (m_scheduler.IsUnsubmitted(needed)) {
		Common::SpinPause();
	}
	auto& device = m_graphics.device;
	if (!m_readback.pool) {
		vk::CommandPoolCreateInfo pool_info {};
		pool_info.flags            = vk::CommandPoolCreateFlagBits::eResetCommandBuffer |
		                             vk::CommandPoolCreateFlagBits::eTransient;
		pool_info.queueFamilyIndex = m_graphics.readback_family;
		vk::CommandBufferAllocateInfo allocate {};
		allocate.level              = vk::CommandBufferLevel::ePrimary;
		allocate.commandBufferCount = 1;
		const vk::FenceCreateInfo fence_info {};
		if (device.createCommandPool(&pool_info, nullptr, &m_readback.pool) != vk::Result::eSuccess ||
		    (allocate.commandPool = m_readback.pool,
		     device.allocateCommandBuffers(&allocate, &m_readback.command) != vk::Result::eSuccess) ||
		    device.createFence(&fence_info, nullptr, &m_readback.fence) != vk::Result::eSuccess) {
			EXIT("BufferCache: could not create the readback queue resources\n");
		}
	}
	if (!m_readback.staging || m_readback.staging->Size() < total_size) {
		m_readback.staging = std::make_unique<Buffer>(
		    m_graphics, m_scheduler, MemoryUsage::Download, 0,
		    vk::BufferUsageFlagBits::eTransferDst,
		    std::max<uint64_t>(Common::AlignUp(total_size, 1024 * 1024), 4 * MiB));
	}
	auto&                       staging = *m_readback.staging;
	const auto command = m_readback.command;
	(void)command.reset({});
	vk::CommandBufferBeginInfo begin_info {};
	begin_info.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
	(void)command.begin(&begin_info);
	command.copyBuffer(buffer.Handle(), staging.Handle(), static_cast<uint32_t>(copies.size()),
	                   copies.data());
	vk::BufferMemoryBarrier after {};
	after.srcAccessMask       = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask       = vk::AccessFlagBits::eHostRead;
	after.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	after.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	after.buffer              = staging.Handle();
	after.offset              = 0;
	after.size                = total_size;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eHost,
	                        {}, 0, nullptr, 1, &after, 0, nullptr);
	(void)command.end();
	LaneWaits waits(m_scheduler.GetMasterSemaphore(), needed, vk::PipelineStageFlagBits::eTransfer);
	vk::TimelineSemaphoreSubmitInfo timeline {};
	timeline.waitSemaphoreValueCount = waits.count;
	timeline.pWaitSemaphoreValues    = waits.values.data();
	vk::SubmitInfo submit {};
	submit.pNext              = &timeline;
	submit.waitSemaphoreCount = waits.count;
	submit.pWaitSemaphores    = waits.semaphores.data();
	submit.pWaitDstStageMask  = waits.stages.data();
	submit.commandBufferCount = 1;
	submit.pCommandBuffers    = &command;
	if (m_graphics.readback_queue.submit(1, &submit, m_readback.fence) != vk::Result::eSuccess) {
		EXIT("BufferCache: readback queue submission failed\n");
	}
	for (;;) {
		const auto status = device.getFenceStatus(m_readback.fence);
		if (status == vk::Result::eSuccess) {
			break;
		}
		if (status != vk::Result::eNotReady) {
			EXIT("BufferCache: readback queue wait failed: %s\n", vk::to_string(status).c_str());
		}
		Common::SpinPause();
	}
	(void)device.resetFences(1, &m_readback.fence);
	m_scheduler.WaitPriorityOperations(needed);
	staging.Invalidate(0, total_size);
	const auto* mapped = staging.Mapped().data();
	for (const auto& copy: copies) {
		Libs::LibKernel::Memory::WriteBacking(buffer_address + copy.srcOffset,
		                                      mapped + copy.dstOffset, copy.size);
	}
	return true;
}

bool BufferCache::IsRangeResident(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		return false;
	}
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	return owner != nullptr && *owner && m_slot_buffers[*owner].IsInBounds(vaddr, size);
}

bool BufferCache::IsRegionRegistered(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid registered-region query\n");
	}
	const auto candidate = m_buffers.lower_bound(vaddr + size);
	if (candidate == m_buffers.begin()) {
		return false;
	}
	const auto& [address, id] = *std::prev(candidate);
	return address + m_slot_buffers[id].Size() > vaddr;
}

void BufferCache::MarkColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) {
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0) {
			m_checked_color_metadata[slot].Add(vaddr, size);
		}
	}
}

bool BufferCache::IsColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) const {
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0 && !m_checked_color_metadata[slot].Contains(vaddr, size)) {
			return false;
		}
	}
	return true;
}

void BufferCache::ForgetColorMetadataChecks(uint64_t vaddr, uint64_t size) {
	for (auto& checked: m_checked_color_metadata) {
		checked.Subtract(vaddr, size);
	}
	m_texture_cache.NoteMetadataWrite(vaddr, size);
}

bool BufferCache::IsRegionGpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionGpuModified(vaddr, size) || InPlaceGpuWriteTick(vaddr, size) != 0;
}

bool BufferCache::ServesInPlace(uint64_t vaddr, uint64_t size) {
	if (!m_in_place || vaddr == 0 || size == 0 || !GuestRange {vaddr, size}.Valid() ||
	    !m_memory_tracker.TouchesCommandMemory(vaddr, size)) {
		return false;
	}
	return m_slot_buffers[FindBuffer(vaddr, size)].InPlace();
}

uint64_t BufferCache::InPlaceGpuWriteTick(uint64_t vaddr, uint64_t size) const {
	if (!m_in_place) {
		return 0;
	}
	return m_in_place->PendingGpuWrite(vaddr, size, m_scheduler.GetMasterSemaphore().KnownGpuTick());
}

uint64_t BufferCache::InPlaceGpuWriteBytesTick(uint64_t vaddr, uint64_t size) const {
	if (!m_in_place) {
		return 0;
	}
	return m_in_place->PendingGpuWriteBytes(vaddr, size, m_scheduler.GetMasterSemaphore().KnownGpuTick());
}

bool BufferCache::DeferredLabelPending(uint64_t vaddr, uint64_t size) const {
	return InPlaceMemory::MeetsDeferredLabel(vaddr, size);
}

bool BufferCache::IsRegionTrackedGpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionGpuModified(vaddr, size);
}

InPlaceMemory::WriteCover BufferCache::InPlaceGpuWriteCover(uint64_t vaddr, uint64_t size) const {
	if (!m_in_place) {
		return {};
	}
	return m_in_place->PendingGpuWriteCover(vaddr, size, m_scheduler.GetMasterSemaphore().KnownGpuTick());
}

void BufferCache::NoteInPlaceGpuWrite(uint64_t vaddr, uint64_t size) {
	NoteInPlaceGpuWrite(vaddr, size, m_in_place_write);
}

void BufferCache::NoteInPlaceGpuWrite(uint64_t vaddr, uint64_t size, InPlaceMemory::WriteKind kind) {
	if (m_scheduler.HasPendingGuestOperations(vaddr, size)) {
		InPlaceMemory::NoteGpuWriteOverPending();
	}
	if (InPlaceMemory::MeetsDeferredLabel(vaddr, size)) {
		EXIT("KYTY_COMMAND_MEMORY_IN_PLACE=1: the GPU writes 0x%016" PRIx64 "+0x%" PRIx64
		     " in place while a label deferred to the end of its tick is pending on these bytes; the order of the two "
		     "writes cannot be kept, run without KYTY_COMMAND_MEMORY_IN_PLACE\n",
		     vaddr, size);
	}
	m_in_place->NoteGpuWrite(vaddr, size, m_scheduler.CurrentTick(), m_scheduler.GetMasterSemaphore().KnownGpuTick(), kind);
}

void BufferCache::ServeInPlaceConversions() {
	if (!m_in_place) {
		return;
	}
	std::vector<uint64_t> pages;
	m_in_place->TakeConversions([&](uint64_t page) { pages.push_back(page); });
	for (const auto page: pages) {
		const auto* owner = m_page_table.Find(page >> PageTable::kPageBits);
		if (owner == nullptr || !*owner) {
			continue;
		}
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.InPlace() || buffer.in_place_refused) {
			continue;
		}
		const auto begin = buffer.CpuAddress();
		const auto bytes = buffer.Size();
		if (m_gpu_modified_ranges.Intersects(begin, bytes) || m_memory_tracker.EverGpuWritten(begin, bytes)) {
			InPlaceMemory::NoteGpuWrittenRefusal();
			buffer.in_place_refused = true;
			continue;
		}
		if (!m_in_place->CanImport(m_graphics, begin, bytes)) {
			buffer.in_place_refused = true;
			continue;
		}
		const auto id = CreateBuffer(begin, bytes);
		if (m_slot_buffers[id].InPlace()) {
			InPlaceMemory::NoteConversion();
		} else {
			m_slot_buffers[id].in_place_refused = true;
		}
	}
}

bool BufferCache::WriteAroundGpuWrites(uint64_t vaddr, const void* data, uint64_t size) {
	constexpr uint64_t MaxBytes = 4096;
	if (m_in_place && size != 0 && size <= MaxBytes && (vaddr & 3u) == 0 && (size & 3u) == 0 &&
	    GuestRange {vaddr, size}.Valid() && ServesInPlace(vaddr, size)) {
		auto&      target  = m_slot_buffers[FindBuffer(vaddr, size)];
		auto&      stream  = GetUtilityBuffer(MemoryUsage::Stream);
		const auto offset  = StreamUpload(data, size, 4);
		auto&      command = m_scheduler.Current();
		command.EndRendering();
		const auto        native = command.Handle();
		vk::MemoryBarrier before {};
		before.srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
		before.dstAccessMask = vk::AccessFlagBits::eTransferWrite;
		native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eTransfer, {}, 1,
		                       &before, 0, nullptr, 0, nullptr);
		const vk::BufferCopy copy {offset, target.Offset(vaddr), size};
		native.copyBuffer(stream.Handle(), target.Handle(), 1, &copy);
		vk::MemoryBarrier after {};
		after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
		after.dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
		native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eAllCommands, {}, 1,
		                       &after, 0, nullptr, 0, nullptr);
		NoteInPlaceGpuWrite(vaddr, size, InPlaceMemory::WriteKind::WriteData);
		m_gpu_write_generation++;
		return true;
	}
	if (size == 0 || size > MaxBytes || (vaddr & 3u) != 0 || (size & 3u) != 0 ||
	    !GuestRange {vaddr, size}.Valid() || !m_memory_tracker.IsRegionGpuModified(vaddr, size)) {
		return false;
	}
	Buffer*    buffer = nullptr;
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner && m_slot_buffers[*owner].IsInBounds(vaddr, size)) {
		buffer = &m_slot_buffers[*owner];
	} else if (IsRegionRegistered(vaddr, size)) {
		return false;
	}
	if (buffer == nullptr && HasGpuDirtyBytes(vaddr, size)) {
		return false;
	}
	if (!Libs::LibKernel::Memory::TryWriteBacking(vaddr, data, size)) {
		return false;
	}
	if (buffer == nullptr) {
		return true;
	}
	auto&      stream  = GetUtilityBuffer(MemoryUsage::Stream);
	const auto offset  = StreamUpload(data, size, 4);
	auto&      command = m_scheduler.Current();
	command.EndRendering();
	const auto native = command.Handle();
	vk::BufferMemoryBarrier before {};
	before.srcAccessMask       = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask       = vk::AccessFlagBits::eTransferWrite;
	before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.buffer              = buffer->Handle();
	before.offset              = buffer->Offset(vaddr);
	before.size                = size;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
	                       0, nullptr, 1, &before, 0, nullptr);
	const vk::BufferCopy copy {offset, buffer->Offset(vaddr), size};
	native.copyBuffer(stream.Handle(), buffer->Handle(), 1, &copy);
	NoteWrite(vaddr, size);
	auto after          = before;
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands,
	                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 1, &after, 0, nullptr);
	m_gpu_write_generation++;
	if (m_inflight_readbacks.empty() || InFlightReadbackTick(vaddr, vaddr + size) == 0) {
		if (m_gpu_modified_ranges.Subtract(vaddr, size)) {
			NoteGpuModifiedChange(vaddr, size, false);
			UnmarkPagesWithoutGpuBytes(vaddr, size);
		}
	}
	return true;
}

bool BufferCache::HasGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	return InPlaceGpuWriteTick(vaddr, size) != 0 || HasTrackedGpuDirtyBytes(vaddr, size);
}

bool BufferCache::HasTrackedGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	constexpr uint64_t PageSize = 4096;
	const auto         page     = vaddr / PageSize;
	if (!m_inflight_readbacks.empty() && size != 0 &&
	    InFlightReadbackTick(vaddr, vaddr + size) != 0) {
		return true;
	}
	if (size == 0 || (vaddr + size - 1) / PageSize != page) {
		return m_gpu_modified_ranges.Intersects(vaddr, size);
	}
	auto& mask = m_dirty_masks[page % m_dirty_masks.size()];
	if (mask.page != page) {
		mask.page = page;
		mask.bits.fill(0);
		const auto base = page * PageSize;
		m_gpu_modified_ranges.ForEachInRange(base, PageSize, [&](uint64_t start, uint64_t end) {
			const auto low  = std::max(start, base) - base;
			const auto high = std::min(end, base + PageSize) - base - 1;
			for (auto word = low / 64; word <= high / 64; word++) {
				const auto from = word == low / 64 ? low % 64 : 0;
				const auto to   = word == high / 64 ? high % 64 : 63;
				mask.bits[word] |= (~uint64_t {0} >> (63 - to)) & (~uint64_t {0} << from);
			}
		});
	}
	const auto first = vaddr % PageSize;
	const auto last  = first + size - 1;
	for (auto word = first / 64; word <= last / 64; word++) {
		const auto low  = word == first / 64 ? first % 64 : 0;
		const auto high = word == last / 64 ? last % 64 : 63;
		const auto bits = (~uint64_t {0} >> (63 - high)) & (~uint64_t {0} << low);
		if ((mask.bits[word] & bits) != 0) {
			return true;
		}
	}
	return false;
}

namespace {

constexpr uint64_t GpuLinePageBits = 12;
constexpr uint64_t GpuLineBits     = 6;
constexpr uint64_t GpuLineMaxPages = uint64_t {1} << 16u;
constexpr uint64_t GpuLineMemoPages = 256;
constexpr uint64_t GpuLineChunk     = 512;

uint64_t GpuLineMask(uint64_t page, uint64_t vaddr, uint64_t size) {
	const auto base  = page << GpuLinePageBits;
	const auto low   = (std::max(vaddr, base) - base) >> GpuLineBits;
	const auto high  = (std::min(vaddr + size, base + (uint64_t {1} << GpuLinePageBits)) - base - 1) >> GpuLineBits;
	return (~uint64_t {0} >> (63 - high)) & (~uint64_t {0} << low);
}

size_t GpuLineHash(uint64_t page) {
	return static_cast<size_t>((page * 0x9e3779b97f4a7c15ull) >> 40u);
}

}

void BufferCache::NoteGpuLines(uint64_t vaddr, uint64_t size) noexcept {
	const auto first = vaddr >> GpuLinePageBits;
	const auto last  = (vaddr + size - 1) >> GpuLinePageBits;
	if (last - first >= GpuLineMaxPages) {
		const auto end = vaddr + size;
		for (auto* list: {&m_gpu_line_current_ranges, &m_gpu_line_ever_ranges}) {
			bool kept = false;
			for (auto& range: *list) {
				if (range.begin.load(std::memory_order_relaxed) <= vaddr && end <= range.end.load(std::memory_order_relaxed)) {
					kept = true;
					break;
				}
			}
			for (auto& range: *list) {
				if (kept) {
					break;
				}
				if (range.end.load(std::memory_order_relaxed) == 0) {
					range.begin.store(vaddr, std::memory_order_relaxed);
					range.end.store(end, std::memory_order_release);
					kept = true;
				}
			}
			if (!kept) {
				m_gpu_line_overflow.store(true, std::memory_order_release);
				g_readback_stats.line_overflow.store(true, std::memory_order_relaxed);
			}
		}
		return;
	}
	const bool memo = last - first >= GpuLineMemoPages;
	if (memo) {
		for (const auto& range: m_gpu_line_memo) {
			if (range.begin.load(std::memory_order_relaxed) <= vaddr && vaddr + size <= range.end.load(std::memory_order_relaxed)) {
				return;
			}
		}
	}
	for (auto page = first; page <= last; page++) {
		const auto mask   = GpuLineMask(page, vaddr, size);
		const auto key    = page + 1;
		bool       stored = false;
		for (size_t probe = 0; probe < GpuLineProbes && !stored; probe++) {
			auto&    slot    = m_gpu_line_slots[(GpuLineHash(page) + probe) % GpuLineSlots];
			uint64_t current = slot.page.load(std::memory_order_acquire);
			if (current == 0 && slot.page.compare_exchange_strong(current, key, std::memory_order_acq_rel)) {
				current = key;
			}
			if (current == key) {
				slot.ever.fetch_or(mask, std::memory_order_release);
				slot.current.fetch_or(mask, std::memory_order_release);
				stored = true;
			}
		}
		if (!stored) {
			m_gpu_line_overflow.store(true, std::memory_order_release);
			g_readback_stats.line_overflow.store(true, std::memory_order_relaxed);
			return;
		}
	}
	if (memo) {
		auto& range = m_gpu_line_memo[m_gpu_line_memo_next++ % GpuLineMemo];
		range.end.store(0, std::memory_order_relaxed);
		range.begin.store(vaddr, std::memory_order_relaxed);
		range.end.store(vaddr + size, std::memory_order_release);
	}
}

void BufferCache::ForgetCurrentGpuLines(uint64_t vaddr, uint64_t size) noexcept {
	if (size == 0) {
		return;
	}
	const auto end = vaddr + size;
	for (auto& range: m_gpu_line_memo) {
		if (vaddr < range.end.load(std::memory_order_relaxed) && range.begin.load(std::memory_order_relaxed) < end) {
			range.end.store(0, std::memory_order_release);
		}
	}
	for (auto& range: m_gpu_line_current_ranges) {
		const auto range_end   = range.end.load(std::memory_order_relaxed);
		const auto range_begin = range.begin.load(std::memory_order_relaxed);
		if (range_end != 0 && vaddr <= range_begin && range_end <= end &&
		    !m_gpu_modified_ranges.Intersects(range_begin, range_end - range_begin)) {
			range.end.store(0, std::memory_order_release);
		}
	}
	const auto first = vaddr >> GpuLinePageBits;
	const auto last  = (end - 1) >> GpuLinePageBits;
	if (last - first >= GpuLineMaxPages) {
		return;
	}
	std::array<GpuLineSlot*, GpuLineChunk> slots {};
	std::array<uint64_t, GpuLineChunk>     kept {};
	for (auto chunk = first; chunk <= last; chunk += GpuLineChunk) {
		const auto chunk_last = std::min(last, chunk + GpuLineChunk - 1);
		bool       any        = false;
		for (auto page = chunk; page <= chunk_last; page++) {
			auto&      found = slots[page - chunk];
			const auto key   = page + 1;
			found            = nullptr;
			for (size_t probe = 0; probe < GpuLineProbes; probe++) {
				auto&      slot    = m_gpu_line_slots[(GpuLineHash(page) + probe) % GpuLineSlots];
				const auto current = slot.page.load(std::memory_order_acquire);
				if (current == key) {
					if (slot.current.load(std::memory_order_relaxed) != 0) {
						found = &slot;
						any   = true;
					}
					break;
				}
				if (current == 0) {
					break;
				}
			}
		}
		if (!any) {
			continue;
		}
		std::fill_n(kept.begin(), chunk_last - chunk + 1, 0);
		const auto base = chunk << GpuLinePageBits;
		m_gpu_modified_ranges.ForEachInRange(base, (chunk_last - chunk + 1) << GpuLinePageBits, [&](uint64_t from, uint64_t to) {
			const auto from_page = std::max(from >> GpuLinePageBits, chunk);
			const auto to_page   = std::min((to - 1) >> GpuLinePageBits, chunk_last);
			for (auto page = from_page; page <= to_page; page++) {
				kept[page - chunk] |= GpuLineMask(page, from, to - from);
			}
		});
		for (auto page = chunk; page <= chunk_last; page++) {
			if (auto* slot = slots[page - chunk]; slot != nullptr) {
				slot->current.store(kept[page - chunk], std::memory_order_release);
			}
		}
	}
}

// KYTY_BDA_WRITE_TRACK stats: 0 scans, 1 marked after the fact, 2 re-marked, 3 pages ever written, 4 released now
std::array<std::atomic<uint64_t>, 5> g_bda_track_stats {};

bool BufferCache::BdaWriteTrackOn() noexcept {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_BDA_WRITE_TRACK");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

void BufferCache::NoteBdaWrittenPages(std::span<const uint64_t> pages) {
	g_bda_track_stats[0].fetch_add(1, std::memory_order_relaxed);
	for (const auto page: pages) {
		if (m_bda_pages.size() < (uint64_t {1} << 20u)) m_bda_pages.insert(page);
		m_bda_released.erase(page);
		if (GuestRange {page, CACHING_PAGESIZE}.Valid() && !m_gpu_modified_ranges.Contains(page, CACHING_PAGESIZE)) {
			NoteGpuWrites(page, CACHING_PAGESIZE);
			g_bda_track_stats[1].fetch_add(1, std::memory_order_relaxed);
		}
	}
	g_bda_track_stats[3].store(m_bda_pages.size(), std::memory_order_relaxed);
	g_bda_track_stats[4].store(m_bda_released.size(), std::memory_order_relaxed);
}

void BufferCache::PremarkBdaPages() {
	if (m_bda_released.empty()) return;
	for (const auto page: m_bda_released) {
		if (GuestRange {page, CACHING_PAGESIZE}.Valid()) {
			NoteGpuWrites(page, CACHING_PAGESIZE);
			g_bda_track_stats[2].fetch_add(1, std::memory_order_relaxed);
		}
	}
	m_bda_released.clear();
}

void BufferCache::UnmarkGpuModified(uint64_t vaddr, uint64_t size) {
	if (BdaWriteTrackOn() && !m_bda_pages.empty() && size != 0) {
		for (auto page = Common::AlignDown(vaddr, CACHING_PAGESIZE); page < vaddr + size; page += CACHING_PAGESIZE) {
			if (m_bda_pages.contains(page)) m_bda_released.insert(page);
		}
	}
	m_memory_tracker.UnmarkRegionAsGpuModified(vaddr, size);
	ForgetCurrentGpuLines(Common::AlignDown(vaddr, TRACKER_PAGE_SIZE),
	                      Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE) - Common::AlignDown(vaddr, TRACKER_PAGE_SIZE));
}

bool BufferCache::GpuLinesClean(uint64_t vaddr, uint64_t size, bool ever) const noexcept {
	if (size == 0 || m_gpu_line_overflow.load(std::memory_order_acquire)) {
		return false;
	}
	const auto end = vaddr + size;
	for (const auto& range: ever ? m_gpu_line_ever_ranges : m_gpu_line_current_ranges) {
		const auto range_end = range.end.load(std::memory_order_acquire);
		if (range_end != 0 && vaddr < range_end && range.begin.load(std::memory_order_relaxed) < end) {
			return false;
		}
	}
	const auto first = vaddr >> GpuLinePageBits;
	const auto last  = (end - 1) >> GpuLinePageBits;
	if (last - first >= GpuLineMaxPages) {
		return false;
	}
	for (auto page = first; page <= last; page++) {
		const auto key   = page + 1;
		bool       found = false;
		for (size_t probe = 0; probe < GpuLineProbes; probe++) {
			const auto& slot    = m_gpu_line_slots[(GpuLineHash(page) + probe) % GpuLineSlots];
			const auto  current = slot.page.load(std::memory_order_acquire);
			if (current == key) {
				const auto lines = (ever ? slot.ever : slot.current).load(std::memory_order_acquire);
				if ((lines & GpuLineMask(page, vaddr, size)) != 0) {
					return false;
				}
				found = true;
				break;
			}
			if (current == 0) {
				found = true;
				break;
			}
		}
		if (!found) {
			return false;
		}
	}
	return true;
}

bool BufferCache::NeverGpuWritten(uint64_t vaddr, uint64_t size) const noexcept {
	return GpuLinesClean(vaddr, size, true) && InPlaceGpuWriteTick(vaddr, size) == 0;
}

bool BufferCache::NoGpuBytesNow(uint64_t vaddr, uint64_t size) const noexcept {
	return GpuLinesClean(vaddr, size, false) && InPlaceGpuWriteTick(vaddr, size) == 0;
}

void BufferCache::NoteGpuModifiedChange(uint64_t vaddr, uint64_t size, bool dirty) {
	constexpr uint64_t PageSize = 4096;
	if (size == 0) {
		return;
	}
	if (dirty) {
		NoteGpuLines(vaddr, size);
	} else {
		// sr64-9f KYTY_GPU_LINES_RECOMPUTE=4: the exact GPU-modified ranges shrank (read back and landed, overwritten by the
		// CPU or the emulator): recompute the pages' current GPU lines from them, so stale line bits stop refusing the
		// replay of guest reads on CPU bytes. Not for a download whose copy has not landed (CollectDownloadCopies
		// subtracts at record time): those pages are recomputed in ReleaseReadback. =1 (every shrink, unlanded downloads
		// included) let replays read the old backing and changed the game's culling (2026-11-27 static-view tests).
		if (const int mode = LinesRecomputeMode(); mode == 1 || (mode == 4 && !t_download_collect)) {
			const auto from = Common::AlignDown(vaddr, PageSize);
			ForgetCurrentGpuLines(from, Common::AlignUp(vaddr + size, PageSize) - from);
		}
	}
	const auto first = vaddr / PageSize;
	const auto last  = (vaddr + size - 1) / PageSize;
	const auto apply = [&](DirtyPageMask& mask) {
		const auto base = mask.page * PageSize;
		const auto low  = std::max(vaddr, base) - base;
		const auto high = std::min(vaddr + size, base + PageSize) - base - 1;
		for (auto word = low / 64; word <= high / 64; word++) {
			const auto from = word == low / 64 ? low % 64 : 0;
			const auto to   = word == high / 64 ? high % 64 : 63;
			const auto bits = (~uint64_t {0} >> (63 - to)) & (~uint64_t {0} << from);
			mask.bits[word] = dirty ? mask.bits[word] | bits : mask.bits[word] & ~bits;
		}
	};
	if (last - first >= m_dirty_masks.size()) {
		for (auto& mask: m_dirty_masks) {
			if (mask.page >= first && mask.page <= last) {
				apply(mask);
			}
		}
		return;
	}
	for (auto page = first; page <= last; page++) {
		auto& mask = m_dirty_masks[page % m_dirty_masks.size()];
		if (mask.page == page) {
			apply(mask);
		}
	}
}

bool BufferCache::IsRegionCpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionCpuModified(vaddr, size);
}

void BufferCache::CollectStaleBuffers(uint64_t tick) {
	static constexpr uint64_t StaleAge      = 2048;
	static constexpr uint64_t StalePeriod   = 8;
	static constexpr size_t   StaleVisitMax = 64;
	static constexpr size_t   StaleFreeMax  = 16;
	if (tick < StaleAge || tick % StalePeriod != 0) {
		return;
	}
	std::vector<BufferId> stale;
	std::vector<BufferId> kept;
	m_lru_cache.ForEachItemBelow(tick - StaleAge, [&](BufferId id) {
		const auto& buffer = m_slot_buffers[id];
		const bool  keep   = buffer.device_address_pinned ||
		                  m_gpu_modified_ranges.Intersects(buffer.CpuAddress(), buffer.Size()) ||
		                  m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size());
		(keep ? kept : stale).push_back(id);
		return stale.size() == StaleFreeMax || stale.size() + kept.size() == StaleVisitMax;
	});
	for (const auto id: kept) {
		m_lru_cache.Touch(m_slot_buffers[id].lru_id, tick);
	}
	for (const auto id: stale) {
		const auto& buffer = m_slot_buffers[id];
		const auto slot =
		    (m_stale_ring_next.fetch_add(1, std::memory_order_relaxed) % StaleRingSize) * 2;
		m_stale_ring[slot].store(buffer.CpuAddress(), std::memory_order_relaxed);
		m_stale_ring[slot + 1].store(buffer.Size(), std::memory_order_relaxed);
		m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
		if (m_record_released) {
			m_released_ranges.Add(buffer.CpuAddress(), buffer.Size());
		}
		DeleteBuffer(id);
	}
}

uint64_t BufferCache::DeleteUnmappedBuffers(uint64_t vaddr, uint64_t size) {
	if (size == 0 || UINT64_MAX - vaddr < size) return 0;
	const auto            end = vaddr + size;
	std::vector<BufferId> ids;
	uint64_t              bytes = 0;
	for (auto it = m_buffers.lower_bound(vaddr); it != m_buffers.end() && it->first < end; ++it) {
		const auto& buffer = m_slot_buffers[it->second];
		if (buffer.is_deleted || buffer.CpuAddress() + buffer.Size() > end ||
		    m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size()))
			continue;
		ids.push_back(it->second);
	}
	for (const auto id: ids) {
		auto& buffer = m_slot_buffers[id];
		bytes += buffer.Size();
		m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
		DeleteBuffer(id);
	}
	return bytes;
}

uint64_t BufferCache::SplitUnmappedBuffers(uint64_t vaddr, uint64_t size, FreeBlocksQuery free_blocks,
                                           FreeBlockSplits* splits) {
	if (m_resources == nullptr || size == 0 || UINT64_MAX - vaddr < size) return 0;
	const auto            end = vaddr + size;
	std::vector<BufferId> candidates;
	uint64_t              cut = 0, lowest = vaddr, highest = end;
	auto                  it = m_buffers.lower_bound(vaddr);
	if (it != m_buffers.begin()) {
		const auto& buffer = m_slot_buffers[std::prev(it)->second];
		if (buffer.CpuAddress() + buffer.Size() > vaddr) candidates.push_back(std::prev(it)->second);
	}
	for (; it != m_buffers.end() && it->first < end; ++it) {
		const auto& buffer = m_slot_buffers[it->second];
		if (buffer.CpuAddress() + buffer.Size() > end) candidates.push_back(it->second);
	}
	for (const auto id: candidates) {
		lowest  = std::min(lowest, m_slot_buffers[id].CpuAddress());
		highest = std::max(highest, m_slot_buffers[id].CpuAddress() + m_slot_buffers[id].Size());
	}
	constexpr uint64_t Gap = CACHING_PAGESIZE * 4;
	constexpr uint64_t                         MinFreeBlockSplit = uint64_t {1} << 20u;
	std::vector<std::pair<uint64_t, uint64_t>> free_list;
	bool                                       listed = false, have_list = false;
	for (const auto id: candidates) {
		const auto& old = m_slot_buffers[id];
		if (old.is_deleted) continue;
		const auto begin = old.CpuAddress(), stop = begin + old.Size();
		RangeSet   mapped;
		m_resources->MappedRanges(begin, stop - begin, mapped);
		mapped.Subtract(vaddr, size);
		std::vector<std::pair<uint64_t, uint64_t>> pieces;
		uint64_t                                   kept = 0;
		const auto                                 cut_pieces = [&] {
			pieces.clear();
			mapped.ForEach([&](uint64_t from, uint64_t to) {
				from = std::max(begin, from & ~(CACHING_PAGESIZE - 1));
				to   = std::min(stop, (to + CACHING_PAGESIZE - 1) & ~(CACHING_PAGESIZE - 1));
				if (!pieces.empty() && from <= pieces.back().second + Gap) {
					pieces.back().second = std::max(pieces.back().second, to);
				} else if (from < to) {
					pieces.emplace_back(from, to);
				}
			});
			kept = 0;
			for (const auto& [from, to]: pieces) kept += to - from;
		};
		cut_pieces();
		bool over_free_blocks = false;
		if (kept * 2 > stop - begin) {
			if (free_blocks == nullptr || stop - begin < MinFreeBlockSplit) continue;
			if (!std::exchange(listed, true)) {
				have_list = free_blocks(lowest, highest, &free_list);
				if (splits != nullptr) splits->lists++;
			}
			if (!have_list) continue;
			std::vector<std::pair<uint64_t, uint64_t>> over;
			for (const auto& [address, bytes]: free_list) {
				const auto from = std::max(begin, address), to = std::min(stop, address + bytes);
				if (from < to) over.emplace_back(from, to - from);
			}
			if (over.empty()) continue;
			for (const auto& [address, bytes]: over) mapped.Subtract(address, bytes);
			cut_pieces();
			if (kept * 2 > stop - begin) continue;
			for (const auto& [address, bytes]: over) InvalidateMemory(address, bytes);
			if (m_slot_buffers[id].is_deleted) continue;
			over_free_blocks = true;
		}
		bool     owned_outside = false;
		uint64_t at            = begin;
		for (const auto& [from, to]: pieces) {
			owned_outside = owned_outside || (from > at && m_gpu_modified_ranges.Intersects(at, from - at));
			at            = to;
		}
		if (owned_outside || (stop > at && m_gpu_modified_ranges.Intersects(at, stop - at))) continue;
		std::vector<BufferId> ids;
		for (const auto& [from, to]: pieces) {
			ids.push_back(m_slot_buffers.insert(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, from,
			                                    AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, to - from));
		}
		const auto& source = m_slot_buffers[id];
		for (size_t i = 0; i < ids.size(); ++i) {
			auto&      piece      = m_slot_buffers[ids[i]];
			const auto [from, to] = pieces[i];
			piece.device_address_pinned |= source.device_address_pinned;
			SetVulkanObjectNameF(m_graphics.device, piece.Handle(), "Kyty.GameBuffer[guest=0x{:016x} size=0x{:x}]", from,
			                     to - from);
			piece.CopyFrom(m_scheduler.Current(), source, from - begin, 0, to - from);
			NoteWrite(from, to - from);
		}
		cut += stop - begin - kept;
		if (over_free_blocks && splits != nullptr) splits->cut += stop - begin - kept;
		DeleteBuffer(id);
		for (const auto piece: ids) Register(piece);
	}
	return cut;
}

uint64_t BufferCache::DropFreedRange(uint64_t vaddr, uint64_t size, FreeBlocksQuery free_blocks,
                                     FreeBlockSplits* splits) {
	if (size == 0 || UINT64_MAX - vaddr < size) return 0;
	ForgetCommandBuffers(vaddr, size);
	if (!IsRegionRegistered(vaddr, size)) return 0;
	InvalidateMemory(vaddr, size);
	const auto deleted = DeleteUnmappedBuffers(vaddr, size);
	return deleted + SplitUnmappedBuffers(vaddr, size, free_blocks, splits);
}

void BufferCache::RunGarbageCollector() {
	ServeInPlaceConversions();
	const auto tick = m_gc_tick++;
	CollectStaleBuffers(tick);
	if (m_graphics.CanReportMemoryUsage()) {
		m_total_used_memory = m_graphics.GetDeviceMemoryUsage();
	}
	if (m_total_used_memory < m_trigger_gc_memory) {
		return;
	}

	const bool     aggressive = m_total_used_memory >= m_critical_gc_memory;
	const uint64_t age        = std::min<uint64_t>(aggressive ? 80 : 160, tick);
	const size_t   limit      = aggressive ? 64 : 32;

	std::vector<BufferId> dirty_buffers;
	size_t                retire_count = 0;
	m_lru_cache.ForEachItemBelow(tick - age, [&](BufferId id) {
		auto& buffer = m_slot_buffers[id];
		m_memory_tracker.ValidateGpuDirtyOwnership(m_gpu_modified_ranges, buffer.CpuAddress(),
		                                           buffer.Size(), "garbage collection");
		const bool dirty = m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size());
		if (dirty && !aggressive) {
			return false;
		}
		if (dirty) {
			(void)DownloadBufferMemory<true>(buffer, buffer.CpuAddress(), buffer.Size());
			dirty_buffers.push_back(id);
		} else {
			m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
			if (m_record_released) {
				m_released_ranges.Add(buffer.CpuAddress(), buffer.Size());
			}
			DeleteBuffer(id);
			Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferEvictions);
		}
		return ++retire_count == limit;
	});
	if (dirty_buffers.empty()) {
		return;
	}

	// KYTY_LANES: every lane's work recorded so far (the buffers may be in use on any lane)
	const auto completion = m_scheduler.RecordedTicks();
	m_scheduler.Wait(completion);
	m_scheduler.WaitPriorityOperations(completion);
	for (const auto id: dirty_buffers) {
		auto& buffer = m_slot_buffers[id];
		UnmarkGpuModified(buffer.CpuAddress(), buffer.Size());
		m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
		if (m_record_released) {
			m_released_ranges.Add(buffer.CpuAddress(), buffer.Size());
		}
		Unregister(id);
		m_slot_buffers.erase(id);
	}
}

void BufferCache::ProcessFaultBuffer() {
	m_fault_manager.ProcessFaultBuffer();
}

void BufferCache::ProcessUseBuffer() {
	m_fault_manager.ProcessUseBuffer([this](std::span<const uint64_t> pages) {
		for (const auto page: pages) {
			const auto* owner = m_page_table.Find(page >> PageTable::kPageBits);
			if (owner != nullptr && *owner) {
				TouchBuffer(m_slot_buffers[*owner]);
			}
		}
	});
}

void BufferCache::NoteGpuWrites(uint64_t vaddr, uint64_t size) {
	m_gpu_write_generation++;
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid GPU write range\n");
	}
	m_scheduler.Context().CollectHotPageWrites(vaddr, size);
	const auto end = vaddr + size;
	auto       it  = m_buffers.upper_bound(vaddr);
	if (it != m_buffers.begin()) {
		--it;
	}
	for (; it != m_buffers.end() && it->first < end; ++it) {
		const auto& buffer = m_slot_buffers[it->second];
		const auto  start  = std::max(buffer.CpuAddress(), vaddr);
		const auto  finish = std::min(buffer.CpuAddress() + buffer.Size(), end);
		if (start >= finish) {
			continue;
		}
		TouchBuffer(buffer);
		NoteWrite(start, finish - start);
		m_memory_tracker.MarkRegionAsGpuModifiedUnlessCpuDirty(
		    start, finish - start, [&](uint64_t page, uint64_t bytes) {
			    const auto first = std::max(page, start);
			    const auto last  = std::min(page + bytes, finish);
			    if (m_gpu_modified_ranges.Add(first, last - first)) {
				    NoteGpuModifiedChange(first, last - first, true);
			    }
		    });
	}
}

void BufferCache::FlushUploadBatch() {
	m_upload_batching = false;
	if (m_upload_batch_buffers.empty()) {
		return;
	}
	EXIT_IF(m_scheduler.CurrentTick() != m_upload_batch_tick);
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto native = command.Handle();
	if (m_upload_batch_buffers.size() > 1 && ScatterUploadBatch(native)) {
		m_upload_batch_buffers.clear();
		m_upload_batch_copies.clear();
		return;
	}
	vk::MemoryBarrier before {};
	before.srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite |
	                       vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite;
	before.dstAccessMask = vk::AccessFlagBits::eTransferWrite;
	if (!UploadNoWar())
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion, 1,
	                       &before, 0, nullptr, 0, nullptr);
	const auto staging = m_staging_buffer.Handle();
	size_t     first   = 0;
	for (const auto& batch: m_upload_batch_buffers) {
		native.copyBuffer(staging, batch.buffer, batch.count, m_upload_batch_copies.data() + first);
		first += batch.count;
	}
	vk::MemoryBarrier after {};
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands, vk::DependencyFlagBits::eByRegion,
	                       1, &after, 0, nullptr, 0, nullptr);
	m_upload_batch_buffers.clear();
	m_upload_batch_copies.clear();
}

bool BufferCache::ScatterUploadBatch(const CommandRecorder& native) {
	struct Job {
		uint64_t source;
		uint64_t destination;
		uint32_t size;
		uint32_t pad0;
		uint64_t pad1;
	};
	static_assert(sizeof(Job) == 32);
	constexpr uint64_t ScatterJobBytes = 4 * 1024;
	constexpr uint32_t MaxJobs         = 65535;
	const auto         staging         = m_staging_buffer.BufferDeviceAddress();
	uint64_t           job_count = 0;
	size_t             first     = 0;
	for (const auto& batch: m_upload_batch_buffers) {
		if (batch.address == 0 || staging == 0) {
			return false;
		}
		for (uint32_t i = 0; i < batch.count; i++) {
			const auto& copy = m_upload_batch_copies[first + i];
			if (((copy.srcOffset | copy.dstOffset | copy.size) & 3u) != 0) {
				return false;
			}
			job_count += (copy.size + ScatterJobBytes - 1) / ScatterJobBytes;
		}
		first += batch.count;
	}
	if (job_count == 0 || job_count > MaxJobs) {
		return false;
	}
	const auto bytes            = job_count * sizeof(Job);
	const auto [mapped, offset] = m_staging_buffer.Map(bytes, 16, false);
	if (mapped == nullptr) {
		return false;
	}
	uint8_t* job = mapped;
	first        = 0;
	for (const auto& batch: m_upload_batch_buffers) {
		for (uint32_t i = 0; i < batch.count; i++) {
			const auto& copy = m_upload_batch_copies[first + i];
			for (uint64_t done = 0; done < copy.size; done += ScatterJobBytes) {
				const Job value {staging + copy.srcOffset + done, batch.address + copy.dstOffset + done,
				                 static_cast<uint32_t>(std::min(ScatterJobBytes, copy.size - done)), 0, 0};
				std::memcpy(job, &value, sizeof(value));
				job += sizeof(value);
			}
		}
		first += batch.count;
	}
	m_staging_buffer.Commit();
	if (!m_scatter_pipeline) {
		const auto                   device = m_graphics.device;
		const vk::PushConstantRange  push {vk::ShaderStageFlagBits::eCompute, 0, 16};
		vk::PipelineLayoutCreateInfo layout_info {};
		layout_info.pushConstantRangeCount = 1;
		layout_info.pPushConstantRanges    = &push;
		RequireVulkanSuccess(device.createPipelineLayout(&layout_info, nullptr, &m_scatter_layout),
		                     "create buffer scatter pipeline layout");
		const auto                        module = CompileSPV(BUFFER_SCATTER_SPV, device);
		vk::PipelineShaderStageCreateInfo stage {};
		stage.stage  = vk::ShaderStageFlagBits::eCompute;
		stage.module = module;
		stage.pName  = "main";
		vk::ComputePipelineCreateInfo pipeline_info {};
		pipeline_info.stage  = stage;
		pipeline_info.layout = m_scatter_layout;
		const auto result    = device.createComputePipelines(nullptr, 1, &pipeline_info, nullptr, &m_scatter_pipeline);
		device.destroyShaderModule(module, nullptr);
		RequireVulkanSuccess(result, "create buffer scatter pipeline");
		SetVulkanObjectNameF(device, m_scatter_pipeline, "Kyty.BufferScatter");
	}
	vk::MemoryBarrier before {};
	before.srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eComputeShader, vk::DependencyFlagBits::eByRegion, 1,
	                       &before, 0, nullptr, 0, nullptr);
	struct Push {
		uint64_t jobs;
		uint32_t job_count;
		uint32_t pad;
	} push {staging + offset, static_cast<uint32_t>(job_count), 0};
	native.bindPipeline(vk::PipelineBindPoint::eCompute, m_scatter_pipeline);
	native.pushConstants(m_scatter_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
	native.dispatch(push.job_count, 1, 1);
	vk::MemoryBarrier after {};
	after.srcAccessMask = vk::AccessFlagBits::eShaderWrite;
	after.dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
	                       vk::PipelineStageFlagBits::eAllCommands, vk::DependencyFlagBits::eByRegion,
	                       1, &after, 0, nullptr, 0, nullptr);
	return true;
}

struct BufferCache::UploadBatch {
	BufferCache& cache;
	explicit UploadBatch(BufferCache& owner): cache(owner) {
		cache.m_upload_batching   = true;
		cache.m_upload_batch_tick = cache.m_scheduler.CurrentTick();
	}
	~UploadBatch() { cache.FlushUploadBatch(); }
	UploadBatch(const UploadBatch&)            = delete;
	UploadBatch& operator=(const UploadBatch&) = delete;
};

void BufferCache::SynchronizeBuffersInSpans(std::span<const std::pair<uint64_t, uint64_t>> spans) {
	const UploadBatch batch {*this};
	m_sync_spans.assign(spans.begin(), spans.end());
	std::ranges::sort(m_sync_spans);
	size_t merged = 0;
	for (const auto& span: m_sync_spans) {
		if (merged != 0 && span.first <= m_sync_spans[merged - 1].second) {
			m_sync_spans[merged - 1].second = std::max(m_sync_spans[merged - 1].second, span.second);
		} else {
			m_sync_spans[merged++] = span;
		}
	}
	m_sync_spans.resize(merged);
	m_span_buffers.clear();
	m_span_ranges.clear();
	RegionBits dirty;
	uint64_t   dirty_region = UINT64_MAX;
	bool       region_dirty = false;
	for (const auto& [first, last]: m_sync_spans) {
		for (auto at = first; at < last;) {
			const auto index = at / TRACKER_REGION_SIZE;
			const auto base  = index * TRACKER_REGION_SIZE;
			const auto end   = std::min(last, base + TRACKER_REGION_SIZE);
			if (index != dirty_region) {
				dirty_region = index;
				region_dirty = m_memory_tracker.CopyRegionCpuDirty(index, dirty);
			}
			const auto end_page = (end - base + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE;
			for (auto page = (at - base) / TRACKER_PAGE_SIZE; region_dirty && page < end_page;) {
				const auto [run, after] = dirty.FirstRangeFrom(page);
				if (run >= end_page) {
					break;
				}
				const auto begin  = std::max(base + run * TRACKER_PAGE_SIZE, at);
				const auto finish = std::min(base + std::min<uint64_t>(after, end_page) * TRACKER_PAGE_SIZE, end);
				CollectSpanBuffers(begin, finish - begin, m_span_buffers, m_span_ranges);
				page = after;
			}
			at = end;
		}
	}
	if (!m_span_buffers.empty()) {
		SynchronizeBuffers(m_span_buffers, m_span_ranges);
	}
}

void BufferCache::GrowRegionTables(uint64_t region) {
	if (region < m_region_buffer_count.size()) {
		return;
	}
	const auto words = region / 64 + 1;
	m_region_buffer_count.resize(words * 64, 0);
	m_synced_region_epochs.resize(words * 64, 0);
	m_buffer_region_bits.resize(words, 0);
	m_forced_region_bits.resize(words, 0);
	m_region_forces.resize(words * 64, 0);
}

void BufferCache::NoteBufferRegions(const Buffer& buffer, bool insert) {
	const auto first = buffer.CpuAddress() / TRACKER_REGION_SIZE;
	const auto last  = (buffer.CpuAddress() + buffer.Size() - 1) / TRACKER_REGION_SIZE;
	GrowRegionTables(last);
	for (auto index = first; index <= last; index++) {
		const auto bit = uint64_t {1} << (index % 64);
		if (insert) {
			m_region_buffer_count[index]++;
			m_buffer_region_bits[index / 64] |= bit;
			m_forced_region_bits[index / 64] |= bit;
			m_region_forces[index]++;
		} else {
			EXIT_IF(m_region_buffer_count[index] == 0);
			if (--m_region_buffer_count[index] == 0) {
				m_buffer_region_bits[index / 64] &= ~bit;
			}
		}
	}
}

void BufferCache::ForceSynchronization(uint64_t vaddr, uint64_t size) {
	if (size == 0 || m_buffer_region_bits.empty()) {
		return;
	}
	const auto first = vaddr / TRACKER_REGION_SIZE;
	const auto last  = std::min<uint64_t>((vaddr + size - 1) / TRACKER_REGION_SIZE, m_region_buffer_count.size() - 1);
	for (auto index = first; index <= last; index++) {
		m_forced_region_bits[index / 64] |= uint64_t {1} << (index % 64);
		m_region_forces[index]++;
	}
}

void BufferCache::AddToSet(RangeSet& set, SetRegions& state, uint64_t address, uint64_t size) {
	const bool covered = state.version == set.Version();
	if (!set.Add(address, size)) {
		return;
	}
	const auto end = address + size;
	for (auto index = address / TRACKER_REGION_SIZE; index <= (end - 1) / TRACKER_REGION_SIZE; index++) {
		if (index < state.regions.size()) {
			state.regions[index] = {};
		}
	}
	if (!covered) {
		return;
	}
	for (auto at = address; at < end;) {
		const auto index    = at / TRACKER_REGION_SIZE;
		const auto base     = index * TRACKER_REGION_SIZE;
		const auto stop     = std::min(end, base + TRACKER_REGION_SIZE);
		const auto found    = std::ranges::lower_bound(state.covered, index);
		const auto position = static_cast<size_t>(found - state.covered.begin());
		if (found == state.covered.end()) {
			state.covered.push_back(index);
			state.covered_pages.emplace_back();
		} else if (*found != index) {
			return;
		}
		state.covered_pages[position].SetRange((at - base) / TRACKER_PAGE_SIZE,
		                                       (stop - base + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE);
		at = stop;
	}
	state.version = set.Version();
}

void BufferCache::SynchronizeBuffersInSet(const RangeSet& set, SetRegions& state) {
	const UploadBatch batch {*this};
	static const bool skip_commands = [] {
		const char* value = std::getenv("KYTY_BDA_SKIP_COMMANDS");
		return value != nullptr && value[0] == '1';
	}();
	struct SkipScope {
		explicit SkipScope(const CommandBlocks* blocks) { RegionManager::t_skip_blocks = blocks; }
		~SkipScope() { RegionManager::t_skip_blocks = nullptr; }
	} skip_scope {skip_commands ? &m_memory_tracker.Commands() : nullptr};
	struct FrontierScope {
		explicit FrontierScope(const CommandBlocks* blocks) { RegionManager::t_frontier_blocks = blocks; }
		~FrontierScope() { RegionManager::t_frontier_blocks = nullptr; }
	} frontier_scope {&m_memory_tracker.Commands()};
	const auto sync = ++m_device_syncs;
	m_device_sync_pass = sync;
	struct EndPass {
		BufferCache& cache;
		~EndPass() {
			cache.m_device_sync_pass = 0;
			cache.m_kept_pages       = cache.m_memory_tracker.TakeKeptPages() || cache.m_kept_pages;
		}
	} end_pass {*this};
	auto& regions = state.regions;
	if (regions.size() < m_region_buffer_count.size()) {
		regions.resize(m_region_buffer_count.size());
	}
	if (state.version != set.Version()) {
		state.version = set.Version();
		state.covered.clear();
		state.covered_pages.clear();
		set.ForEach([&](uint64_t begin, uint64_t end) {
			for (auto at = begin; at < end;) {
				const auto index = at / TRACKER_REGION_SIZE;
				const auto base  = index * TRACKER_REGION_SIZE;
				const auto stop  = std::min(end, base + TRACKER_REGION_SIZE);
				if (state.covered.empty() || state.covered.back() != index) {
					state.covered.push_back(index);
					state.covered_pages.emplace_back();
				}
				state.covered_pages.back().SetRange((at - base) / TRACKER_PAGE_SIZE,
				                                    (stop - base + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE);
				at = stop;
			}
		});
	}
	m_set_visits.clear();
	size_t covered = 0;
	for (size_t word = 0; word < m_buffer_region_bits.size(); word++) {
		for (auto bits = m_buffer_region_bits[word]; bits != 0; bits &= bits - 1) {
			const auto index = word * 64 + static_cast<uint64_t>(std::countr_zero(bits));
			while (covered < state.covered.size() && state.covered[covered] < index) {
				covered++;
			}
			if (covered != state.covered.size() && state.covered[covered] == index) {
				m_set_visits.emplace_back(index, covered);
			}
		}
	}
	const auto visit = [&](const std::pair<uint64_t, size_t>& region, SetChunk& chunk) {
		const auto index = region.first;
		const auto epoch  = m_memory_tracker.RegionCpuDirtyEpoch(index);
		const auto forces = m_region_forces[index] + 1;
		auto&      synced = regions[index];
		const auto kept   = m_memory_tracker.RegionKeptSync(index);
		if (synced.second == forces && (epoch == 0 || synced.first == epoch) &&
		    (kept == 0 || kept < state.pass)) {
			return;
		}
		RegionBits dirty;
		if (m_memory_tracker.CopyRegionCpuDirty(index, dirty)) {
			dirty &= state.covered_pages[region.second];
			const auto base = index * TRACKER_REGION_SIZE;
			for (size_t page = 0; page < TRACKER_REGION_PAGES;) {
				const auto [first, after] = dirty.FirstRangeFrom(page);
				if (first >= TRACKER_REGION_PAGES) {
					break;
				}
				set.ForEachInRange(base + first * TRACKER_PAGE_SIZE, (after - first) * TRACKER_PAGE_SIZE,
				                   [&](uint64_t start, uint64_t end) {
					                   CollectSpanBuffers(start, end - start, chunk.buffers, chunk.ranges);
				                   });
				page = after;
			}
		}
		synced = {epoch, forces};
	};
	constexpr uint32_t Grain  = 8;
	const auto         count  = static_cast<uint32_t>(m_set_visits.size());
	const auto         chunks = (count + Grain - 1) / Grain;
	if (m_set_chunks.size() < chunks) {
		m_set_chunks.resize(chunks);
	}
	GetExecHelpers().ParallelFor(count, Grain, [&](uint32_t begin, uint32_t end) {
		auto& chunk = m_set_chunks[begin / Grain];
		chunk.buffers.clear();
		chunk.ranges.clear();
		for (auto visited = begin; visited < end; visited++) {
			visit(m_set_visits[visited], chunk);
		}
	});
	m_span_buffers.clear();
	m_span_ranges.clear();
	for (uint32_t chunk = 0; chunk < chunks; chunk++) {
		const auto& collected = m_set_chunks[chunk];
		m_span_buffers.insert(m_span_buffers.end(), collected.buffers.begin(), collected.buffers.end());
		m_span_ranges.insert(m_span_ranges.end(), collected.ranges.begin(), collected.ranges.end());
	}
	if (!m_span_buffers.empty()) {
		SynchronizeBuffers(m_span_buffers, m_span_ranges);
	}
	state.pass = sync;
}

void BufferCache::SynchronizeBuffersInRanges(const RangeSet& ranges, bool all) {
	const UploadBatch batch {*this};
	static const bool skip_commands = [] {
		const char* value = std::getenv("KYTY_BDA_SKIP_COMMANDS");
		return value != nullptr && value[0] == '1';
	}();
	struct SkipScope {
		explicit SkipScope(const CommandBlocks* blocks) { RegionManager::t_skip_blocks = blocks; }
		~SkipScope() { RegionManager::t_skip_blocks = nullptr; }
	} skip_scope {skip_commands ? &m_memory_tracker.Commands() : nullptr};
	struct FrontierScope {
		explicit FrontierScope(const CommandBlocks* blocks) { RegionManager::t_frontier_blocks = blocks; }
		~FrontierScope() { RegionManager::t_frontier_blocks = nullptr; }
	} frontier_scope {&m_memory_tracker.Commands()};
	const auto sync    = ++m_device_syncs;
	m_device_sync_pass = sync;
	(void)m_memory_tracker.TakeKeptPages();
	struct EndPass {
		BufferCache& cache;
		~EndPass() {
			cache.m_device_sync_pass = 0;
			cache.m_kept_pages       = cache.m_memory_tracker.TakeKeptPages();
		}
	} end_pass {*this};
	m_sync_regions.clear();
	for (size_t word = 0; word < m_buffer_region_bits.size(); word++) {
		const auto forced = m_forced_region_bits[word];
		m_forced_region_bits[word] = 0;
		for (auto bits = m_buffer_region_bits[word]; bits != 0; bits &= bits - 1) {
			const auto index = word * 64 + static_cast<uint64_t>(std::countr_zero(bits));
			const auto epoch = m_memory_tracker.RegionCpuDirtyEpoch(index);
			const auto kept = m_memory_tracker.RegionKeptSync(index);
			if (!all && (forced & (uint64_t {1} << (index % 64))) == 0 &&
			    (epoch == 0 || m_synced_region_epochs[index] == epoch) &&
			    (kept == 0 || kept < m_device_full_pass)) {
				continue;
			}
			m_sync_regions.emplace_back(index, epoch);
		}
	}
	for (const auto& [index, epoch]: m_sync_regions) {
		ranges.ForEachInRange(index * TRACKER_REGION_SIZE, TRACKER_REGION_SIZE,
		                      [this](uint64_t start, uint64_t end) {
			                      SynchronizeBuffersInRange(start, end - start);
		                      });
		m_synced_region_epochs[index] = epoch;
	}
	m_device_full_pass = sync;
}

void BufferCache::SynchronizeBuffersInRange(uint64_t vaddr, uint64_t size) {
	constexpr uint64_t MaxGap = 32 * TRACKER_PAGE_SIZE;
	m_memory_tracker.ForEachCpuDirtySpan(vaddr, size, MaxGap, [&](uint64_t span, uint64_t bytes) {
		m_span_buffers.clear();
		m_span_ranges.clear();
		CollectSpanBuffers(span, bytes, m_span_buffers, m_span_ranges);
		if (m_span_buffers.size() == 1) {
			(void)SynchronizeBuffer(*m_span_buffers[0], m_span_ranges[0].first,
			                        m_span_ranges[0].second, false, false);
		} else if (!m_span_buffers.empty()) {
			SynchronizeBuffers(m_span_buffers, m_span_ranges);
		}
	});
}

void BufferCache::CollectSpanBuffers(uint64_t span, uint64_t bytes, std::vector<Buffer*>& buffers,
                                     std::vector<std::pair<uint64_t, uint64_t>>& ranges) {
	const auto end = span + bytes;
	auto       it  = m_buffers.upper_bound(span);
	if (it != m_buffers.begin()) {
		--it;
	}
	for (; it != m_buffers.end() && it->first < end; ++it) {
		auto&      buffer = m_slot_buffers[it->second];
		const auto start  = std::max(buffer.CpuAddress(), span);
		const auto finish = std::min(buffer.CpuAddress() + buffer.Size(), end);
		if (start < finish) {
			buffers.push_back(&buffer);
			ranges.emplace_back(start, finish - start);
		}
	}
}

namespace {
struct MirrorRefusalNote {
	uint64_t line;
	uint64_t known;   // lane 0's completed GPU tick when the walk refused the load
	uint64_t ns;
};
std::mutex                g_ahead_refusal_mutex;
std::vector<MirrorRefusalNote> g_ahead_refusals;
std::atomic<bool>         g_ahead_refusals_pending {false};
BufferCache*              g_ahead_classify_cache = nullptr;
// 0 mirror could serve it (copy complete at refusal), 1 copy in flight, 2 written since and not mirrored again,
// 3 no mirror line, 4 dropped (queue over its cap)
std::array<uint64_t, 5>         g_ahead_classes {};
std::unordered_set<uint64_t>    g_ahead_lines;
uint64_t                        g_ahead_delay_ns = 0, g_ahead_classified = 0;
std::chrono::steady_clock::time_point g_ahead_last = std::chrono::steady_clock::now();
}

bool BufferCache::AheadClassifyOn() noexcept {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_AHEAD_REFUSE_CLASSIFY");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

void BufferCache::NoteAheadRefusal(uint64_t address) {
	auto* cache = g_ahead_classify_cache;
	if (cache == nullptr) return;
	const MirrorRefusalNote refusal {.line  = Common::AlignDown(address, MirrorLineSize),
	                            .known = cache->m_scheduler.GetMasterSemaphore().KnownGpuTick(0),
	                            .ns    = static_cast<uint64_t>(SteadyNs())};
	std::lock_guard lock(g_ahead_refusal_mutex);
	if (g_ahead_refusals.size() >= 65536) {
		g_ahead_classes[4]++;
		return;
	}
	g_ahead_refusals.push_back(refusal);
	g_ahead_refusals_pending.store(true, std::memory_order_release);
}

void BufferCache::ClassifyAheadRefusals() {
	if (g_ahead_classify_cache == nullptr) {
		g_ahead_classify_cache                       = this;
		ShaderRecompiler::IR::g_ahead_refusal_hook = &BufferCache::NoteAheadRefusal;
	}
	if (!g_ahead_refusals_pending.load(std::memory_order_acquire)) return;
	static thread_local std::vector<MirrorRefusalNote> taken;
	{
		std::lock_guard lock(g_ahead_refusal_mutex);
		taken.swap(g_ahead_refusals);
		g_ahead_refusals_pending.store(false, std::memory_order_relaxed);
	}
	const auto now = static_cast<uint64_t>(SteadyNs());
	for (const auto& refusal: taken) {
		const auto it = m_mirror_lines.find(refusal.line);
		size_t     cls = 3;
		if (it != m_mirror_lines.end()) {
			const auto tick = it->second.tick;
			cls = tick == 0 ? 2 : (TickLane(tick) == 0 && tick <= refusal.known) ? 0 : 1;
		}
		g_ahead_classes[cls]++;
		g_ahead_lines.insert(refusal.line);
		g_ahead_delay_ns += now - refusal.ns;
		g_ahead_classified++;
	}
	taken.clear();
	const auto wall = std::chrono::steady_clock::now();
	if (wall - g_ahead_last < std::chrono::seconds(10)) return;
	const double seconds = std::chrono::duration<double>(wall - g_ahead_last).count();
	g_ahead_last         = wall;
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-ahead-refusals] last {:.0f} s: {} refused ahead walks classified against the GPU mirror on execute ({:.0f} us "
	    "after the refusal on average), {} distinct 64-byte lines: mirror could have served it {}, mirror copy in flight {}, "
	    "written since and not mirrored again {}, no mirror line {}; dropped {}\n",
	    seconds, g_ahead_classified,
	    g_ahead_classified != 0 ? static_cast<double>(g_ahead_delay_ns) / 1e3 / static_cast<double>(g_ahead_classified) : 0.0,
	    g_ahead_lines.size(), g_ahead_classes[0], g_ahead_classes[1], g_ahead_classes[2], g_ahead_classes[3],
	    g_ahead_classes[4]));
	g_ahead_classes    = {};
	g_ahead_lines.clear();
	g_ahead_delay_ns   = 0;
	g_ahead_classified = 0;
}

}
