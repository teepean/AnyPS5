// yotei/debug-markers: native batched particle binning for Ghost of Yotei (KYTY_NATIVE_PARTICLES=1).
// The game bins each particle emitter with four one-workgroup wave64 compute dispatches (reset, cull + bin, prefix
// sum, scatter); about 1,200 of them per frame on the graphics queue. The command processor collects each run of
// one kind (graphicsRun.cpp) and this records one native dispatch for the whole run
// (shaders/yotei_particle_bins.comp). The game's buffers are used in place, through device addresses.

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/threads.h"
#include "gpu_blit_shaders/yotei_particle_bins_0_spv.h"
#include "gpu_blit_shaders/yotei_particle_bins_1_spv.h"
#include "gpu_blit_shaders/yotei_particle_bins_2_spv.h"
#include "gpu_blit_shaders/yotei_particle_bins_3_spv.h"
#include "gpu_blit_shaders/yotei_particle_bins_1_loop_spv.h"
#include "gpu_blit_shaders/yotei_particle_bins_3_loop_spv.h"
#include "gpu_blit_shaders/yotei_particle_bins_fused_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/native/nativeCall.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "kernel/memory.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstring>
#include <vector>

namespace Libs::Graphics {
namespace {

// Layouts shared with yotei_particle_bins.comp (std430).
struct GuestBufferGpu {
	uint64_t address = 0;
	uint32_t stride  = 0;
	uint32_t records = 0;
};
static_assert(sizeof(GuestBufferGpu) == 16);

struct InstanceGpu {
	GuestBufferGpu bins;
	GuestBufferGpu particles;
	GuestBufferGpu bin_bytes;
	GuestBufferGpu list;
	uint64_t       header = 0;
	float          planes[16] {};
	uint32_t       bin_count   = 0;
	uint32_t       cull        = 0;
	uint32_t       radius_mode = 0;
	uint32_t       mode        = 0;
	uint32_t       groups      = 0;
	uint32_t       group_base  = 0;
};
static_assert(sizeof(InstanceGpu) == 160);

struct PushGpu {
	uint64_t instances      = 0;
	uint64_t group_map      = 0;
	uint32_t instance_count = 0;
	uint32_t padding        = 0;
};

constexpr uint64_t MaxGuestBufferBytes = 256ull * 1024 * 1024;

struct Stats {
	std::atomic<uint64_t> instances {0};
	std::atomic<uint64_t> dropped {0};   // unreadable table or descriptor: the instance is left out
};
Stats g_stats[4];
// yotei/debug-markers: native particle dispatches and the bytes the native calls mark GPU-written (whole V# ranges).
std::atomic<uint64_t> g_native_dispatches {0};
std::atomic<uint64_t> g_written_bytes {0};
std::atomic<uint64_t> g_written_resolves {0};

bool ReadGuest(uint64_t address, void* data, uint64_t size) {
	return address != 0 && Libs::LibKernel::Memory::TryReadBufferBacking(address, data, size);
}

// A guest V# (buffer descriptor): base address 48 bits, stride 14 bits, num_records.
struct GuestVsharp {
	uint64_t base    = 0;
	uint32_t stride  = 0;
	uint32_t records = 0;
	[[nodiscard]] uint64_t Bytes() const {
		return stride != 0 ? uint64_t {stride} * records : uint64_t {records};
	}
};

GuestVsharp DecodeVsharp(const uint32_t* dwords) {
	GuestVsharp v;
	v.base    = uint64_t {dwords[0]} | (uint64_t {dwords[1] & 0xffffu} << 32u);
	v.stride  = (dwords[1] >> 16u) & 0x3fffu;
	v.records = dwords[2];
	return v;
}

} // namespace


namespace {

// One batched native dispatch of one binning step over all instances, with barriers before and after.
void RecordParticleKernel(BufferCache& cache, CommandBuffer& buffer, vk::PipelineLayout layout, vk::Pipeline pipeline,
                          int kind, const std::vector<InstanceGpu>& instances, const std::vector<uint32_t>& group_map,
                          bool loop = false, bool barrier_before = true) {
	if (instances.empty() || ((kind == 1 || kind == 3) && !loop && group_map.empty())) {
		return;
	}
	PushGpu push;
	push.instances      = cache.TableUpload(instances.data(), instances.size() * sizeof(InstanceGpu));
	push.instance_count = static_cast<uint32_t>(instances.size());
	uint32_t groups     = push.instance_count;
	if ((kind == 1 || kind == 3) && !loop) {
		push.group_map = cache.TableUpload(group_map.data(), group_map.size() * sizeof(uint32_t));
		groups         = static_cast<uint32_t>(group_map.size());
	}
	buffer.EndRendering();
	const auto command = buffer.Handle();
	// Everything recorded before (guest work and uploads) is visible; the batch is visible to everything after.
	const vk::MemoryBarrier2 before {.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands,
	                                 .srcAccessMask = vk::AccessFlagBits2::eMemoryWrite,
	                                 .dstStageMask  = vk::PipelineStageFlagBits2::eComputeShader,
	                                 .dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite};
	if (barrier_before) {
		command.pipelineBarrier2(vk::DependencyInfo {.memoryBarrierCount = 1, .pMemoryBarriers = &before});
	}
	const bool debug_marker = DebugMarkersEnabled();
	if (debug_marker) {
		// "native-particles 000000000000000<kind> e<emitters> g<workgroups>" for Nsight GPU Trace
		std::array<char, 48> detail {};
		std::snprintf(detail.data(), detail.size(), "e%zu g%u", instances.size(), groups);
		command.beginDebugLabel("native-particles", static_cast<uint64_t>(kind), detail.data());
	}
	command.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
	command.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
	command.dispatch(groups, 1, 1);
	if (debug_marker) {
		command.endDebugLabel();
	}
	ShaderAccessBarrier(command, vk::PipelineStageFlagBits::eComputeShader);
	g_native_dispatches.fetch_add(1, std::memory_order_relaxed);
}

void LogParticleStats() {
	static std::atomic<int64_t> last_log {0};
	const int64_t now = std::chrono::duration_cast<std::chrono::seconds>(
	                        std::chrono::steady_clock::now().time_since_epoch()).count();
	int64_t seen = last_log.load(std::memory_order_relaxed);
	if (now - seen >= 10 && last_log.compare_exchange_strong(seen, now)) {
		Log::WriteToConsoleAndLog(fmt::sprintf("[kyty-native] particle instances run natively: reset %" PRIu64 ", bin %" PRIu64 ", scan %" PRIu64
		     ", scatter %" PRIu64 "; left out (unreadable): %" PRIu64 "/%" PRIu64 "/%" PRIu64 "/%" PRIu64 "\n",
		     g_stats[0].instances.load(), g_stats[1].instances.load(), g_stats[2].instances.load(),
		     g_stats[3].instances.load(), g_stats[0].dropped.load(), g_stats[1].dropped.load(),
		     g_stats[2].dropped.load(), g_stats[3].dropped.load()));
		Log::WriteToConsoleAndLog(fmt::sprintf("[kyty-native] particle dispatches %" PRIu64 ", buffers resolved for writing %" PRIu64
		     " (%.1f MiB marked GPU-written), totals so far\n", g_native_dispatches.load(), g_written_resolves.load(),
		     static_cast<double>(g_written_bytes.load()) / (1024.0 * 1024.0)));
	}
}

} // namespace

void RenderExecutor::EnsureParticlePipelines() {
	if (m_particle_layout != nullptr) {
		return;
	}
	auto&                         graphics = m_context.GetGraphics();
	const vk::PushConstantRange   push {vk::ShaderStageFlagBits::eCompute, 0, sizeof(PushGpu)};
	vk::PipelineLayoutCreateInfo layout_info {};
	layout_info.pushConstantRangeCount = 1;
	layout_info.pPushConstantRanges    = &push;
	RequireVulkanSuccess(graphics.device.createPipelineLayout(&layout_info, nullptr, &m_particle_layout),
	                     "create native particle pipeline layout");
	const std::array<std::span<const uint32_t>, 7> code {
	    std::span<const uint32_t>(YOTEI_PARTICLE_BINS_0_SPV), std::span<const uint32_t>(YOTEI_PARTICLE_BINS_1_SPV),
	    std::span<const uint32_t>(YOTEI_PARTICLE_BINS_2_SPV), std::span<const uint32_t>(YOTEI_PARTICLE_BINS_3_SPV),
	    std::span<const uint32_t>(YOTEI_PARTICLE_BINS_1_LOOP_SPV), std::span<const uint32_t>(YOTEI_PARTICLE_BINS_3_LOOP_SPV),
	    std::span<const uint32_t>(YOTEI_PARTICLE_BINS_FUSED_SPV)};
	for (size_t i = 0; i < code.size(); i++) {
		m_particle_pipelines[i] =
		    CreateComputePipeline(graphics.device, code[i], m_particle_layout, "create native particle pipeline");
	}
}

void RenderExecutor::RunNativeParticles(CommandBuffer& buffer, int kind,
                                        const std::vector<NativeParticleDispatch>& items) {
	EXIT_IF(kind < 0 || kind > 3);
	m_context.GetCommandScheduler().PopPendingOperations();
	Common::LockGuard lock(m_context.GetMutex());
	auto& cache = m_context.GetBufferCache();
	EnsureParticlePipelines();

	// The game's tables are written by the CPU while it records the command buffer.
	std::vector<InstanceGpu> instances;
	std::vector<uint32_t>    group_map;
	instances.reserve(items.size());
	const auto resolve = [&](const GuestVsharp& v, bool written, GuestBufferGpu& out) {
		const uint64_t bytes = v.Bytes();
		if (v.base == 0 || bytes == 0 || bytes > MaxGuestBufferBytes) {
			return v.base == 0 || bytes == 0;   // an empty descriptor is legal (the shader's range check drops it)
		}
		const auto [guest_buffer, offset] = cache.ObtainBuffer(v.base, bytes, written);
		if (written) {
			g_written_resolves.fetch_add(1, std::memory_order_relaxed);
			g_written_bytes.fetch_add(bytes, std::memory_order_relaxed);
		}
		out.address = guest_buffer->BufferDeviceAddress() + offset;
		out.stride  = v.stride;
		out.records = v.records;
		return true;
	};
	const auto resolve_header = [&](uint64_t pointer, uint64_t& out) {
		uint64_t header = 0;
		if (!ReadGuest(pointer, &header, sizeof(header))) {
			return false;
		}
		header &= 0xffffffffffffull;
		if (header == 0) {
			return true;
		}
		const auto [guest_buffer, offset] = cache.ObtainBuffer(header, 16, false);
		out = guest_buffer->BufferDeviceAddress() + offset;
		return true;
	};

	for (const auto& item: items) {
		InstanceGpu instance;
		bool        ok = true;
		uint32_t    table[40] {};
		switch (kind) {
			case 0:     // reset: +0 bin count, +4 V# bins
			case 2: {   // scan: the same table layout
				ok = ReadGuest(item.table, table, 20);
				if (ok) {
					instance.bin_count = table[0];
					ok = resolve(DecodeVsharp(&table[1]), true, instance.bins);
				}
				break;
			}
			case 1: {   // bin: +0 radius mode, +4 cull, +8 mode, +0xc planes, +0x50 header*, +0x58/+0x68/+0x78/+0x88 V#s
				ok = ReadGuest(item.table, table, 0x98);
				if (ok) {
					instance.radius_mode = table[0];
					instance.cull        = table[1];
					instance.mode        = table[2];
					std::memcpy(instance.planes, &table[3], sizeof(instance.planes));
					ok = resolve_header(item.table + 0x50, instance.header) &&
					     resolve(DecodeVsharp(&table[0x58 / 4]), false, instance.particles) &&
					     resolve(DecodeVsharp(&table[0x68 / 4]), true, instance.bins) &&
					     resolve(DecodeVsharp(&table[0x78 / 4]), true, instance.list) &&
					     resolve(DecodeVsharp(&table[0x88 / 4]), true, instance.bin_bytes);
				}
				break;
			}
			case 3: {   // scatter: +0 header*, +0x8 V# bin bytes, +0x18 V# bins, +0x28 V# list
				ok = ReadGuest(item.table, table, 0x38);
				if (ok) {
					ok = resolve_header(item.table, instance.header) &&
					     resolve(DecodeVsharp(&table[0x8 / 4]), false, instance.bin_bytes) &&
					     resolve(DecodeVsharp(&table[0x18 / 4]), true, instance.bins) &&
					     resolve(DecodeVsharp(&table[0x28 / 4]), true, instance.list);
				}
				break;
			}
			default: ok = false; break;
		}
		if (!ok) {
			g_stats[kind].dropped.fetch_add(1, std::memory_order_relaxed);
			continue;
		}
		instance.groups     = item.groups;
		instance.group_base = static_cast<uint32_t>(group_map.size());
		if (kind == 1 || kind == 3) {
			group_map.insert(group_map.end(), item.groups, static_cast<uint32_t>(instances.size()));
		}
		instances.push_back(instance);
	}
	g_stats[kind].instances.fetch_add(instances.size(), std::memory_order_relaxed);
	if (instances.empty()) {
		return;
	}

	RecordParticleKernel(cache, buffer, m_particle_layout, m_particle_pipelines[kind], kind, instances, group_map);
	LogParticleStats();
}

// "#native:particles:<payload>" (nativeCall.h): sr64-fa's SR64 rewrite of sub_1257030 gathers one view context's
// emitters; the four binning steps run here back to back, each as one batched dispatch. Bin and scatter loop over
// each emitter's particles on the GPU (one workgroup per emitter), so no CPU-side particle counts are needed.
void RenderExecutor::RunNativeParticleCall(CommandBuffer& buffer, uint64_t payload) {
	m_context.GetCommandScheduler().PopPendingOperations();
	Common::LockGuard lock(m_context.GetMutex());
	auto& cache = m_context.GetBufferCache();
	EnsureParticlePipelines();
	Native::ParticlePayload head {};
	if (!ReadGuest(payload, &head, sizeof(head)) || head.header.magic != Native::PayloadMagic ||
	    head.header.version != 1 || head.header.entry_bytes != sizeof(Native::ParticleEntry) ||
	    head.header.count > 65536) {
		static std::atomic<uint32_t> bad {0};
		if (bad.fetch_add(1, std::memory_order_relaxed) < 8) {
			Log::WriteToConsoleAndLog(fmt::sprintf(
			    "[kyty-native] particles: bad payload at 0x%016" PRIx64 " (magic 0x%08x version %u entry %u count %u)\n",
			    payload, head.header.magic, head.header.version, head.header.entry_bytes, head.header.count));
		}
		return;
	}
	std::vector<Native::ParticleEntry> entries(head.header.count);
	if (!entries.empty() &&
	    !ReadGuest(payload + sizeof(head), entries.data(), entries.size() * sizeof(Native::ParticleEntry))) {
		return;
	}
	const auto resolve = [&](const uint32_t* dwords, bool written, GuestBufferGpu& out) {
		const GuestVsharp v     = DecodeVsharp(dwords);
		const uint64_t    bytes = v.Bytes();
		if (v.base == 0 || bytes == 0) {
			return true;
		}
		if (bytes > MaxGuestBufferBytes) {
			return false;
		}
		const auto [guest_buffer, offset] = cache.ObtainBuffer(v.base, bytes, written);
		if (written) {
			g_written_resolves.fetch_add(1, std::memory_order_relaxed);
			g_written_bytes.fetch_add(bytes, std::memory_order_relaxed);
		}
		out.address = guest_buffer->BufferDeviceAddress() + offset;
		out.stride  = v.stride;
		out.records = v.records;
		return true;
	};
	GuestBufferGpu particles, list, bin_bytes;
	if (!resolve(head.particles_vsharp, false, particles) || !resolve(head.list_vsharp, true, list) ||
	    !resolve(head.bin_bytes_vsharp, true, bin_bytes)) {
		return;
	}
	// One workgroup per emitter runs all four steps (fused kernel): the emitters are independent (own bins, disjoint
	// ranges of the shared buffers), so the device-wide drains of the original between the steps are not needed.
	// The game's own barrier helpers around the call order it against the other work.
	const bool               late_phases = (head.flags & 1u) != 0;
	std::vector<InstanceGpu> fused;
	fused.reserve(entries.size());
	const std::vector<uint32_t> no_map;
	for (const auto& entry: entries) {
		InstanceGpu inst;
		if (!resolve(entry.bins_vsharp, true, inst.bins)) {
			g_stats[0].dropped.fetch_add(1, std::memory_order_relaxed);
			continue;
		}
		inst.bin_count = entry.views;
		if (entry.counter_block != 0) {
			// +8 first, +0xC count are read by the bin and scatter steps (written by the game's particle update)
			const auto [block_buffer, block_offset] =
			    cache.ObtainBuffer(entry.counter_block & 0xffffffffffffull, 16, false);
			inst.header = block_buffer->BufferDeviceAddress() + block_offset;
		}
		inst.particles   = particles;
		inst.list        = list;
		inst.bin_bytes   = bin_bytes;
		inst.radius_mode = entry.radius_mode;
		inst.cull        = entry.cull;
		inst.mode        = entry.views;
		std::memcpy(inst.planes, head.view_data, sizeof(inst.planes));
		uint32_t phases = entry.phases & (late_phases ? 0xfu : 0x3u);
		if (inst.header == 0) {
			phases &= ~0xau;   // bin and scatter need the counter block
		}
		inst.groups = phases;
		for (int kind = 0; kind < 4; kind++) {
			if ((phases & (1u << kind)) != 0) {
				g_stats[kind].instances.fetch_add(1, std::memory_order_relaxed);
			}
		}
		fused.push_back(inst);
	}
	RecordParticleKernel(cache, buffer, m_particle_layout, m_particle_pipelines[6], 4, fused, no_map, false, false);
	LogParticleStats();
}

} // namespace Libs::Graphics
