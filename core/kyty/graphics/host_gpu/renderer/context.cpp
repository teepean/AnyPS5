#include "common/assert.h"
#include "common/logging/log.h"
#include "common/common.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"

#include <dlfcn.h>
#include <execinfo.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <string>
#include <vector>
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <utility>
#include <atomic>

namespace Libs::Graphics {

CommandBuffer::CommandBuffer(CommandScheduler& scheduler, CommandStream* stream)
    : m_scheduler(scheduler), m_context(scheduler.Context()), m_graphics(scheduler.Graphics()),
      m_stream(stream) {}

void CommandBuffer::InvalidateDynamicState() const {
	m_scheduler.GetDynamicState(m_lane).Invalidate();
}

CommandRecorder CommandBuffer::Handle() const {
	return m_stream != nullptr ? CommandRecorder(m_stream) : CommandRecorder(m_buffer);
}

void CommandBuffer::Begin() {
	EXIT_IF(m_rendering || m_pending_shader_writes || IsInvalid());
	if (m_stream != nullptr) {
		return;
	}
	auto buffer = m_buffer;

	vk::CommandBufferBeginInfo begin_info {};
	begin_info.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;

	auto result = buffer.begin(&begin_info);

	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
}

void CommandBuffer::End() const {
	EndRendering();
	if (m_stream != nullptr) {
		return;
	}
	auto buffer = m_buffer;

	auto result = buffer.end();

	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
}

std::atomic<uint64_t> g_render_begins {0};
std::atomic<uint64_t> g_render_ends {0};

namespace {

// KYTY_RENDER_PASS_STATS=1 (yotei/debug-markers): why render passes restart. A restart while rendering is
// classified by the RenderState field that differs; a pass ended by anyone else records a short backtrace of the
// code that ended it (module offsets, resolve with addr2line -f -C -e libSceAgcDriver.prx). Logged every 10 s.
bool RenderPassStatsEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_RENDER_PASS_STATS");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}

constexpr const char* RpDiffNames[] = {"color view",  "color layout", "color clear", "color count", "depth view",
                                       "depth layout", "depth/stencil flags or clear", "extent", "layers",
                                       "begin after an explicit end"};
std::atomic<uint64_t> g_rp_diff[std::size(RpDiffNames)];

struct EndCaller {
	std::atomic<uint64_t> key {0};
	std::atomic<uint64_t> count {0};
	uint64_t              frames[4] {};
};
EndCaller            g_end_callers[512];
thread_local bool    t_in_begin = false;

void NoteEndCaller() {
	void*     frames[7] {};
	const int n = backtrace(frames, 7);
	uint64_t  picked[4] {};
	for (int i = 0; i < 4 && i + 2 < n; i++) {
		picked[i] = reinterpret_cast<uint64_t>(frames[i + 2]);
	}
	const uint64_t key = picked[0] * 0x9e3779b97f4a7c15ull ^ picked[1] * 0xc2b2ae3d27d4eb4full ^ picked[2];
	for (uint32_t probe = 0; probe < 64; probe++) {
		auto&    slot = g_end_callers[(key + probe) & 511u];
		uint64_t seen = slot.key.load(std::memory_order_relaxed);
		if (seen == 0 && slot.key.compare_exchange_strong(seen, key)) {
			for (int i = 0; i < 4; i++) slot.frames[i] = picked[i];
			seen = key;
		}
		if (seen == key) {
			slot.count.fetch_add(1, std::memory_order_relaxed);
			return;
		}
	}
}

void ClassifyRestart(const RenderState& old_state, const RenderState& new_state) {
	bool any = false;
	const auto note = [&](size_t index) {
		g_rp_diff[index].fetch_add(1, std::memory_order_relaxed);
		any = true;
	};
	if (old_state.num_color_attachments != new_state.num_color_attachments) note(3);
	const uint32_t colors = std::min(old_state.num_color_attachments, new_state.num_color_attachments);
	bool view = false, layout = false, clear = false;
	for (uint32_t i = 0; i < colors; i++) {
		const auto& a = old_state.color_attachments[i];
		const auto& b = new_state.color_attachments[i];
		view |= a.image_view != b.image_view;
		layout |= a.image_layout != b.image_layout;
		clear |= a.clear_value != b.clear_value || a.depth_clear != b.depth_clear || a.stencil_clear != b.stencil_clear;
	}
	if (view) note(0);
	if (layout) note(1);
	if (clear) note(2);
	const auto& d0 = old_state.depth_stencil_attachment;
	const auto& d1 = new_state.depth_stencil_attachment;
	if (d0.image_view != d1.image_view) note(4);
	if (d0.image_layout != d1.image_layout) note(5);
	if (d0.has_depth != d1.has_depth || d0.has_stencil != d1.has_stencil || d0.depth_clear != d1.depth_clear ||
	    d0.stencil_clear != d1.stencil_clear || d0.clear_value != d1.clear_value) {
		note(6);
	}
	if (old_state.width != new_state.width || old_state.height != new_state.height) note(7);
	if (old_state.num_layers != new_state.num_layers) note(8);
	(void)any;
}

void MaybeLogRenderPassStats() {
	static std::atomic<int64_t> last {0};
	const int64_t now = std::chrono::duration_cast<std::chrono::seconds>(
	                        std::chrono::steady_clock::now().time_since_epoch()).count();
	int64_t seen = last.load(std::memory_order_relaxed);
	if (now - seen < 10 || !last.compare_exchange_strong(seen, now)) {
		return;
	}
	std::string line = "[kyty-rp] render pass restarts by cause so far:";
	for (size_t i = 0; i < std::size(RpDiffNames); i++) {
		line += fmt::format(" {} {};", RpDiffNames[i], g_rp_diff[i].load());
	}
	std::vector<std::pair<uint64_t, const EndCaller*>> top;
	for (const auto& slot: g_end_callers) {
		if (slot.count.load() != 0) top.emplace_back(slot.count.load(), &slot);
	}
	std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
	Dl_info info {};
	const uint64_t base = dladdr(reinterpret_cast<void*>(&MaybeLogRenderPassStats), &info) != 0
	                          ? reinterpret_cast<uint64_t>(info.dli_fbase) : 0;
	line += " | explicit ends by caller (count: module offsets):";
	for (size_t i = 0; i < top.size() && i < 14; i++) {
		line += fmt::format(" {}:", top[i].first);
		for (const auto frame: top[i].second->frames) {
			line += fmt::format(" {:x}", frame >= base ? frame - base : frame);
		}
		line += ";";
	}
	Log::WriteToConsoleAndLog(line + "\n");
}

}

void CommandBuffer::BeginRendering(const RenderState& state) const {
	if (m_rendering && m_render_state == state) {
		return;
	}
	if (RenderPassStatsEnabled()) {
		if (m_rendering) {
			ClassifyRestart(m_render_state, state);
		} else {
			g_rp_diff[std::size(RpDiffNames) - 1].fetch_add(1, std::memory_order_relaxed);
		}
		MaybeLogRenderPassStats();
	}
	t_in_begin = true;
	EndRendering();
	t_in_begin = false;
	g_render_begins.fetch_add(1, std::memory_order_relaxed);

	std::array<vk::RenderingAttachmentInfo, RENDER_COLOR_ATTACHMENTS_MAX> colors {};
	for (uint32_t i = 0; i < state.num_color_attachments; i++) {
		const auto& attachment = state.color_attachments[i];
		colors[i].imageView    = attachment.image_view;
		colors[i].imageLayout  = attachment.image_layout;
		colors[i].loadOp       = vk::AttachmentLoadOp::eLoad;
		colors[i].storeOp      = vk::AttachmentStoreOp::eStore;
	}

	const auto&                 depth_stencil = state.depth_stencil_attachment;
	vk::RenderingAttachmentInfo depth {};
	depth.imageView   = depth_stencil.image_view;
	depth.imageLayout = depth_stencil.image_layout;
	depth.loadOp =
	    depth_stencil.depth_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad;
	depth.storeOp                       = vk::AttachmentStoreOp::eStore;
	depth.clearValue.depthStencil.depth = std::bit_cast<float>(depth_stencil.clear_value[0]);

	vk::RenderingAttachmentInfo stencil {};
	stencil.imageView   = depth_stencil.image_view;
	stencil.imageLayout = depth_stencil.image_layout;
	stencil.loadOp =
	    depth_stencil.stencil_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad;
	stencil.storeOp                         = vk::AttachmentStoreOp::eStore;
	stencil.clearValue.depthStencil.stencil = depth_stencil.clear_value[1];

	vk::RenderingInfo rendering {};
	rendering.renderArea.extent    = {state.width, state.height};
	rendering.layerCount           = state.num_layers;
	rendering.colorAttachmentCount = state.num_color_attachments;
	rendering.pColorAttachments    = colors.data();
	rendering.pDepthAttachment     = depth_stencil.has_depth ? &depth : nullptr;
	rendering.pStencilAttachment   = depth_stencil.has_stencil ? &stencil : nullptr;
	const auto recorder = Handle();
	recorder.beginRendering(rendering);
	m_render_state = state;
	m_render_state.depth_stencil_attachment.depth_clear   = false;
	m_render_state.depth_stencil_attachment.stencil_clear = false;
	m_rendering                                           = true;
	m_context.GetOcclusionQueries().OnBeginRendering(recorder);
}

void CommandBuffer::EndRendering() const {
	if (m_rendering) {
		if (!t_in_begin && RenderPassStatsEnabled()) {
			NoteEndCaller();
		}
		g_render_ends.fetch_add(1, std::memory_order_relaxed);
		const auto recorder = Handle();
		m_context.GetOcclusionQueries().OnEndRendering(recorder);
		recorder.endRendering();
		m_rendering = false;
	}
	if (m_pending_shader_writes) {
		ShaderWriteBarrier(Handle(), std::exchange(m_pending_shader_writes, {}));
	}
}

}
