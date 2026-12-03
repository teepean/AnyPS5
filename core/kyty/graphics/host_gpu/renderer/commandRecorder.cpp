#include "graphics/host_gpu/renderer/commandRecorder.h"
#include <string>
#include <unordered_map>
#include <mutex>

#include <algorithm>
#include <cstdlib>
#include <immintrin.h>

namespace Libs::Graphics {

CommandStream::Chunk::Chunk(size_t capacity): capacity(capacity), arrays(capacity) {
	data = static_cast<std::byte*>(::operator new(capacity, std::align_val_t {Alignment}));
}

CommandStream::Chunk::~Chunk() {
	::operator delete(data, std::align_val_t {Alignment});
}

void CommandStream::NextChunk(size_t bytes) {
	if (m_current != nullptr && m_output != nullptr) {
		m_output->Push(std::move(m_chunks.back()));
		m_chunks.clear();
	}
	std::unique_ptr<Chunk> chunk;
	if (bytes <= ChunkCapacity) {
		if (m_output != nullptr) {
			chunk = m_output->TakeRecycled();
		} else if (!m_free.empty()) {
			chunk = std::move(m_free.back());
			m_free.pop_back();
		}
	}
	if (chunk == nullptr) {
		chunk = std::make_unique<Chunk>(std::max(ChunkCapacity, RoundUp(bytes)));
	}
	chunk->used   = 0;
	chunk->arrays = chunk->capacity;
	m_current     = chunk.get();
	m_chunks.push_back(std::move(chunk));
}

void CommandStream::Publish() {
	EXIT_IF(m_output == nullptr);
	if (m_current != nullptr) {
		_mm_sfence();
		m_output->Push(std::move(m_chunks.back()));
		m_chunks.clear();
		m_current = nullptr;
	}
}

std::vector<std::unique_ptr<CommandStream::Chunk>> CommandStream::TakeChunks() {
	EXIT_IF(m_output != nullptr);
	std::vector<std::unique_ptr<Chunk>> chunks;
	chunks.swap(m_chunks);
	m_current = nullptr;
	return chunks;
}

void CommandStream::Recycle(std::unique_ptr<Chunk> chunk) {
	if (chunk->capacity == ChunkCapacity) {
		m_free.push_back(std::move(chunk));
	}
}

void CommandChunkQueue::Recycle(ChunkPtr chunk) {
	if (chunk->capacity != CommandStream::ChunkCapacity) {
		return;
	}
	(void)m_recycled.TryPush(chunk);
}


namespace {
// KYTY_DEBUG_MARKERS=1 and KYTY_DEBUG_INTERNAL_LABELS=1 (yotei/debug-markers): a GPU label around each of Kyty's own
// commands (barriers, copies, clears, render-pass begins), so a GPU trace shows what Kyty's per-operation work is.
[[nodiscard]] bool InternalLabelsEnabled() {
	static const bool requested = [] {
		const char* value = std::getenv("KYTY_DEBUG_INTERNAL_LABELS");
		return value != nullptr && value[0] == '1';
	}();
	return requested && DebugMarkersEnabled();
}
struct InternalLabel {
	const CommandRecorder* recorder = nullptr;
	InternalLabel(const CommandRecorder& owner, const char* name) {
		if (InternalLabelsEnabled()) {
			recorder = &owner;
			owner.beginDebugLabel(name, 0);
		}
	}
	~InternalLabel() {
		if (recorder != nullptr) recorder->endDebugLabel();
	}
	InternalLabel(const InternalLabel&)            = delete;
	InternalLabel& operator=(const InternalLabel&) = delete;
};
}

// A zero-length internal label: marks that an operation recorded this command, without a range that could cross a
// render-pass boundary (Nsight drops labels begun outside and ended inside a render pass).
void CommandRecorder::internalMark(const char* name) const {
	if (InternalLabelsEnabled()) {
		beginDebugLabel(name, 0);
		endDebugLabel();
	}
}

namespace {

// KYTY_LANES: a compute-only queue accepts no graphics pipeline stages; such stages become ALL_COMMANDS
constexpr vk::PipelineStageFlags ComputeQueueStages =
    vk::PipelineStageFlagBits::eTopOfPipe | vk::PipelineStageFlagBits::eDrawIndirect |
    vk::PipelineStageFlagBits::eComputeShader | vk::PipelineStageFlagBits::eTransfer |
    vk::PipelineStageFlagBits::eBottomOfPipe | vk::PipelineStageFlagBits::eHost |
    vk::PipelineStageFlagBits::eAllCommands;
constexpr vk::PipelineStageFlags2 ComputeQueueStages2 =
    vk::PipelineStageFlagBits2::eTopOfPipe | vk::PipelineStageFlagBits2::eDrawIndirect |
    vk::PipelineStageFlagBits2::eComputeShader | vk::PipelineStageFlagBits2::eAllTransfer |
    vk::PipelineStageFlagBits2::eCopy | vk::PipelineStageFlagBits2::eClear |
    vk::PipelineStageFlagBits2::eBottomOfPipe | vk::PipelineStageFlagBits2::eHost |
    vk::PipelineStageFlagBits2::eAllCommands;

vk::PipelineStageFlags ComputeQueueStage(vk::PipelineStageFlags stages) {
	return (stages & ~ComputeQueueStages) ? vk::PipelineStageFlags {vk::PipelineStageFlagBits::eAllCommands} : stages;
}

vk::PipelineStageFlags2 ComputeQueueStage2(vk::PipelineStageFlags2 stages) {
	return (stages & ~ComputeQueueStages2) ? vk::PipelineStageFlags2 {vk::PipelineStageFlagBits2::eAllCommands}
	                                       : stages;
}

}

// KYTY_LANES: a graphics-only command recorded for a compute-queue lane is a Kyty bug (the queue would reject it)
void CommandRecorder::GraphicsOnly(const char* command) const {
	if (m_stream != nullptr && m_stream->ComputeOnly()) {
		EXIT("KYTY_LANES: %s recorded on a compute lane (graphics-only command)\n", command);
	}
}

void CommandRecorder::pipelineBarrier(vk::PipelineStageFlags src_stages,
                                      vk::PipelineStageFlags dst_stages,
                                      vk::DependencyFlags dependency, uint32_t memory_count,
                                      const vk::MemoryBarrier* memory, uint32_t buffer_count,
                                      const vk::BufferMemoryBarrier* buffers,
                                      uint32_t image_count, const vk::ImageMemoryBarrier* images,
                                      std::source_location site) const {
		CmdCounter(46);
	if (BarrierSitesOn()) NoteBarrierSite(site, memory_count + buffer_count + image_count);
	const InternalLabel internal_label(*this, "k-barrier");
	if (m_stream != nullptr && m_stream->ComputeOnly()) {
		src_stages = ComputeQueueStage(src_stages);
		dst_stages = ComputeQueueStage(dst_stages);
	}
	if (m_stream == nullptr) {
		m_direct.pipelineBarrier(src_stages, dst_stages, dependency, memory_count, memory,
		                         buffer_count, buffers, image_count, images);
		return;
	}
	EXIT_IF((memory_count != 0 && memory->pNext != nullptr) ||
	        (buffer_count != 0 && buffers->pNext != nullptr) ||
	        (image_count != 0 && images->pNext != nullptr));
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::MemoryBarrier) * memory_count) +
	                  CommandStream::RoundUp(sizeof(vk::BufferMemoryBarrier) * buffer_count) +
	                  CommandStream::RoundUp(sizeof(vk::ImageMemoryBarrier) * image_count) + 128);
	const auto* memory_copy  = m_stream->Copy(memory, memory_count);
	const auto* buffer_copy  = m_stream->Copy(buffers, buffer_count);
	const auto* image_copy   = m_stream->Copy(images, image_count);
	m_stream->Record([=](vk::CommandBuffer c) {
		c.pipelineBarrier(src_stages, dst_stages, dependency, memory_count, memory_copy,
		                  buffer_count, buffer_copy, image_count, image_copy);
	});
}

void CommandRecorder::pipelineBarrier2(const vk::DependencyInfo& dependency, std::source_location site) const {
		CmdCounter(0);
	if (BarrierSitesOn()) {
		NoteBarrierSite(site, dependency.memoryBarrierCount + dependency.bufferMemoryBarrierCount +
		                          dependency.imageMemoryBarrierCount);
	}
	const InternalLabel internal_label(*this, "k-barrier2");
	if (m_stream == nullptr) {
		m_direct.pipelineBarrier2(dependency);
		return;
	}
	EXIT_IF(dependency.pNext != nullptr);
	m_stream->Reserve(
	    CommandStream::RoundUp(sizeof(vk::DependencyInfo)) +
	    CommandStream::RoundUp(sizeof(vk::MemoryBarrier2) * dependency.memoryBarrierCount) +
	    CommandStream::RoundUp(sizeof(vk::BufferMemoryBarrier2) *
	                           dependency.bufferMemoryBarrierCount) +
	    CommandStream::RoundUp(sizeof(vk::ImageMemoryBarrier2) * dependency.imageMemoryBarrierCount) +
	    128);
	auto* copy                     = m_stream->Copy(&dependency, 1);
	copy->pMemoryBarriers          = m_stream->Copy(dependency.pMemoryBarriers,
	                                                dependency.memoryBarrierCount);
	copy->pBufferMemoryBarriers    = m_stream->Copy(dependency.pBufferMemoryBarriers,
	                                                dependency.bufferMemoryBarrierCount);
	copy->pImageMemoryBarriers     = m_stream->Copy(dependency.pImageMemoryBarriers,
	                                                dependency.imageMemoryBarrierCount);
	if (m_stream->ComputeOnly()) {
		const auto fix = [](auto* barriers, uint32_t count) {
			for (uint32_t i = 0; i < count; i++) {
				barriers[i].srcStageMask = ComputeQueueStage2(barriers[i].srcStageMask);
				barriers[i].dstStageMask = ComputeQueueStage2(barriers[i].dstStageMask);
			}
		};
		fix(const_cast<vk::MemoryBarrier2*>(copy->pMemoryBarriers), copy->memoryBarrierCount);
		fix(const_cast<vk::BufferMemoryBarrier2*>(copy->pBufferMemoryBarriers), copy->bufferMemoryBarrierCount);
		fix(const_cast<vk::ImageMemoryBarrier2*>(copy->pImageMemoryBarriers), copy->imageMemoryBarrierCount);
	}
	const vk::DependencyInfo* info = copy;
	m_stream->Record([=](vk::CommandBuffer c) { c.pipelineBarrier2(info); });
}

void CommandRecorder::bindDescriptorSets(vk::PipelineBindPoint bind_point,
                                         vk::PipelineLayout layout, uint32_t first_set,
                                         uint32_t set_count, const vk::DescriptorSet* sets,
                                         uint32_t        dynamic_count,
                                         const uint32_t* dynamic_offsets) const {
		CmdCounter(47);
	if (m_stream == nullptr) {
		m_direct.bindDescriptorSets(bind_point, layout, first_set, set_count, sets, dynamic_count,
		                            dynamic_offsets);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::DescriptorSet) * set_count) +
	                  CommandStream::RoundUp(sizeof(uint32_t) * dynamic_count) + 128);
	const auto* sets_copy    = m_stream->Copy(sets, set_count);
	const auto* offsets_copy = m_stream->Copy(dynamic_offsets, dynamic_count);
	m_stream->Record([=](vk::CommandBuffer c) {
		c.bindDescriptorSets(bind_point, layout, first_set, set_count, sets_copy, dynamic_count,
		                     offsets_copy);
	});
}

void CommandRecorder::pushDescriptorSetKHR(vk::PipelineBindPoint bind_point,
                                           vk::PipelineLayout layout, uint32_t set,
                                           uint32_t                      write_count,
                                           const vk::WriteDescriptorSet* writes) const {
	internalMark("k-desc");
		CmdCounter(2);
	if (m_stream == nullptr) {
		m_direct.pushDescriptorSetKHR(bind_point, layout, set, write_count, writes);
		return;
	}
	size_t bytes = CommandStream::RoundUp(sizeof(vk::WriteDescriptorSet) * write_count) + 128;
	for (uint32_t i = 0; i < write_count; i++) {
		const auto& write = writes[i];
		EXIT_IF(write.pNext != nullptr);
		if (write.pBufferInfo != nullptr) {
			bytes += CommandStream::RoundUp(sizeof(vk::DescriptorBufferInfo) * write.descriptorCount);
		}
		if (write.pImageInfo != nullptr) {
			bytes += CommandStream::RoundUp(sizeof(vk::DescriptorImageInfo) * write.descriptorCount);
		}
		if (write.pTexelBufferView != nullptr) {
			bytes += CommandStream::RoundUp(sizeof(vk::BufferView) * write.descriptorCount);
		}
	}
	m_stream->Reserve(bytes);
	auto* copy = m_stream->Copy(writes, write_count);
	for (uint32_t i = 0; i < write_count; i++) {
		auto& write = copy[i];
		if (write.pBufferInfo != nullptr) {
			write.pBufferInfo = m_stream->Copy(write.pBufferInfo, write.descriptorCount);
		}
		if (write.pImageInfo != nullptr) {
			write.pImageInfo = m_stream->Copy(write.pImageInfo, write.descriptorCount);
		}
		if (write.pTexelBufferView != nullptr) {
			write.pTexelBufferView = m_stream->Copy(write.pTexelBufferView, write.descriptorCount);
		}
	}
	const vk::WriteDescriptorSet* writes_copy = copy;
	m_stream->Record([=](vk::CommandBuffer c) {
		c.pushDescriptorSetKHR(bind_point, layout, set, write_count, writes_copy);
	});
}

void CommandRecorder::pushDescriptorSetWithTemplateKHR(vk::DescriptorUpdateTemplate update_template,
                                                       vk::PipelineLayout layout, uint32_t set,
                                                       const void* data, size_t size) const {
	internalMark("k-desc");
		CmdCounter(48);
	if (m_stream == nullptr) {
		m_direct.pushDescriptorSetWithTemplateKHR(update_template, layout, set, data);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(size) + 128);
	const void* data_copy = m_stream->Copy(static_cast<const std::byte*>(data), size);
	m_stream->Record([=](vk::CommandBuffer c) {
		c.pushDescriptorSetWithTemplateKHR(update_template, layout, set, data_copy);
	});
}

void CommandRecorder::pushConstants(vk::PipelineLayout layout, vk::ShaderStageFlags stages,
                                    uint32_t offset, uint32_t size, const void* values) const {
		CmdCounter(49);
	if (m_stream == nullptr) {
		m_direct.pushConstants(layout, stages, offset, size, values);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(size) + 128);
	const auto* values_copy = m_stream->Copy(static_cast<const std::byte*>(values), size);
	m_stream->Record([=](vk::CommandBuffer c) {
		c.pushConstants(layout, stages, offset, size, values_copy);
	});
}

void CommandRecorder::beginRendering(const vk::RenderingInfo& rendering) const {
	GraphicsOnly("beginRendering");
		CmdCounter(3);
	internalMark("k-rp-begin");
	if (m_stream == nullptr) {
		m_direct.beginRendering(rendering);
		return;
	}
	EXIT_IF(rendering.pNext != nullptr);
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::RenderingInfo)) +
	                  CommandStream::RoundUp(sizeof(vk::RenderingAttachmentInfo) *
	                                         rendering.colorAttachmentCount) +
	                  2 * CommandStream::RoundUp(sizeof(vk::RenderingAttachmentInfo)) + 128);
	auto* copy               = m_stream->Copy(&rendering, 1);
	copy->pColorAttachments  = m_stream->Copy(rendering.pColorAttachments,
	                                          rendering.colorAttachmentCount);
	copy->pDepthAttachment   = m_stream->Copy(rendering.pDepthAttachment, 1);
	copy->pStencilAttachment = m_stream->Copy(rendering.pStencilAttachment, 1);
	const vk::RenderingInfo* info = copy;
	m_stream->Record([=](vk::CommandBuffer c) { c.beginRendering(info); });
}

void CommandRecorder::bindVertexBuffers2(uint32_t first, uint32_t count,
                                         const vk::Buffer* buffers, const vk::DeviceSize* offsets,
                                         const vk::DeviceSize* sizes,
                                         const vk::DeviceSize* strides) const {
		CmdCounter(50);
	if (m_stream == nullptr) {
		m_direct.bindVertexBuffers2(first, count, buffers, offsets, sizes, strides);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::Buffer) * count) +
	                  3 * CommandStream::RoundUp(sizeof(vk::DeviceSize) * count) + 128);
	const auto* buffers_copy = m_stream->Copy(buffers, count);
	const auto* offsets_copy = m_stream->Copy(offsets, count);
	const auto* sizes_copy   = m_stream->Copy(sizes, count);
	const auto* strides_copy = m_stream->Copy(strides, count);
	m_stream->Record([=](vk::CommandBuffer c) {
		c.bindVertexBuffers2(first, count, buffers_copy, offsets_copy, sizes_copy, strides_copy);
	});
}

void CommandRecorder::copyBuffer(vk::Buffer source, vk::Buffer destination, uint32_t count,
                                 const vk::BufferCopy* regions) const {
		CmdCounter(51);
	const InternalLabel internal_label(*this, "k-copybuf");
	{   // sr64-9f: big copies in the hang report's work ring
		uint64_t bytes = 0;
		for (uint32_t i = 0; i < count; i++) {
			bytes += regions[i].size;
		}
		if (bytes >= Sr9fBigBytes) {
			Sr9fNoteInternalWork(Sr9fTransferTag(1, bytes));
		}
	}
	if (m_stream == nullptr) {
		m_direct.copyBuffer(source, destination, count, regions);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::BufferCopy) * count) + 128);
	const auto* copy = m_stream->Copy(regions, count);
	m_stream->Record(
	    [=](vk::CommandBuffer c) { c.copyBuffer(source, destination, count, copy); });
}

void CommandRecorder::copyImage(vk::Image source, vk::ImageLayout source_layout,
                                vk::Image destination, vk::ImageLayout destination_layout,
                                uint32_t count, const vk::ImageCopy* regions) const {
		CmdCounter(22);
	const InternalLabel internal_label(*this, "k-copyimg");
	if (m_stream == nullptr) {
		m_direct.copyImage(source, source_layout, destination, destination_layout, count,
		                   regions);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::ImageCopy) * count) + 128);
	const auto* copy = m_stream->Copy(regions, count);
	m_stream->Record([=](vk::CommandBuffer c) {
		c.copyImage(source, source_layout, destination, destination_layout, count, copy);
	});
}

void CommandRecorder::resolveImage(vk::Image source, vk::ImageLayout source_layout,
                                   vk::Image destination, vk::ImageLayout destination_layout,
                                   uint32_t count, const vk::ImageResolve* regions) const {
	GraphicsOnly("resolveImage");
		CmdCounter(23);
	const InternalLabel internal_label(*this, "k-resolve");
	if (m_stream == nullptr) {
		m_direct.resolveImage(source, source_layout, destination, destination_layout, count,
		                      regions);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::ImageResolve) * count) + 128);
	const auto* copy = m_stream->Copy(regions, count);
	m_stream->Record([=](vk::CommandBuffer c) {
		c.resolveImage(source, source_layout, destination, destination_layout, count, copy);
	});
}

void CommandRecorder::blitImage(vk::Image source, vk::ImageLayout source_layout,
                                vk::Image destination, vk::ImageLayout destination_layout,
                                uint32_t count, const vk::ImageBlit* regions,
                                vk::Filter filter) const {
	GraphicsOnly("blitImage");
		CmdCounter(52);
	const InternalLabel internal_label(*this, "k-blit");
	if (m_stream == nullptr) {
		m_direct.blitImage(source, source_layout, destination, destination_layout, count, regions,
		                   filter);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::ImageBlit) * count) + 128);
	const auto* copy = m_stream->Copy(regions, count);
	m_stream->Record([=](vk::CommandBuffer c) {
		c.blitImage(source, source_layout, destination, destination_layout, count, copy, filter);
	});
}

void CommandRecorder::copyImageToBuffer(vk::Image source, vk::ImageLayout source_layout,
                                        vk::Buffer destination, uint32_t count,
                                        const vk::BufferImageCopy* regions) const {
		CmdCounter(24);
	const InternalLabel internal_label(*this, "k-img2buf");
	{   // sr64-9f: big image transfers in the hang report's work ring
		uint64_t texels = 0;
		for (uint32_t i = 0; i < count; i++) {
			texels += uint64_t {regions[i].imageExtent.width} * regions[i].imageExtent.height *
			          regions[i].imageExtent.depth * std::max(regions[i].imageSubresource.layerCount, 1u);
		}
		if (texels >= Sr9fBigTexels) {
			Sr9fNoteInternalWork(Sr9fTransferTag(4, texels));
		}
	}
	if (m_stream == nullptr) {
		m_direct.copyImageToBuffer(source, source_layout, destination, count, regions);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::BufferImageCopy) * count) + 128);
	const auto* copy = m_stream->Copy(regions, count);
	m_stream->Record([=](vk::CommandBuffer c) {
		c.copyImageToBuffer(source, source_layout, destination, count, copy);
	});
}

void CommandRecorder::copyBufferToImage(vk::Buffer source, vk::Image destination,
                                        vk::ImageLayout destination_layout, uint32_t count,
                                        const vk::BufferImageCopy* regions) const {
		CmdCounter(25);
	const InternalLabel internal_label(*this, "k-buf2img");
	{   // sr64-9f: big image transfers in the hang report's work ring
		uint64_t texels = 0;
		for (uint32_t i = 0; i < count; i++) {
			texels += uint64_t {regions[i].imageExtent.width} * regions[i].imageExtent.height *
			          regions[i].imageExtent.depth * std::max(regions[i].imageSubresource.layerCount, 1u);
		}
		if (texels >= Sr9fBigTexels) {
			Sr9fNoteInternalWork(Sr9fTransferTag(3, texels));
		}
	}
	if (m_stream == nullptr) {
		m_direct.copyBufferToImage(source, destination, destination_layout, count, regions);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::BufferImageCopy) * count) + 128);
	const auto* copy = m_stream->Copy(regions, count);
	m_stream->Record([=](vk::CommandBuffer c) {
		c.copyBufferToImage(source, destination, destination_layout, count, copy);
	});
}

void CommandRecorder::clearColorImage(vk::Image image, vk::ImageLayout layout,
                                      const vk::ClearColorValue* color, uint32_t range_count,
                                      const vk::ImageSubresourceRange* ranges) const {
		CmdCounter(27);
	const InternalLabel internal_label(*this, "k-clearcolor");
	if (m_stream == nullptr) {
		m_direct.clearColorImage(image, layout, color, range_count, ranges);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::ClearColorValue)) +
	                  CommandStream::RoundUp(sizeof(vk::ImageSubresourceRange) * range_count) + 128);
	const auto* color_copy  = m_stream->Copy(color, 1);
	const auto* ranges_copy = m_stream->Copy(ranges, range_count);
	m_stream->Record([=](vk::CommandBuffer c) {
		c.clearColorImage(image, layout, color_copy, range_count, ranges_copy);
	});
}

void CommandRecorder::clearDepthStencilImage(vk::Image image, vk::ImageLayout layout,
                                             const vk::ClearDepthStencilValue* value,
                                             uint32_t                          range_count,
                                             const vk::ImageSubresourceRange*  ranges) const {
	GraphicsOnly("clearDepthStencilImage");
		CmdCounter(28);
	const InternalLabel internal_label(*this, "k-cleardepth");
	if (m_stream == nullptr) {
		m_direct.clearDepthStencilImage(image, layout, value, range_count, ranges);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::ClearDepthStencilValue)) +
	                  CommandStream::RoundUp(sizeof(vk::ImageSubresourceRange) * range_count) + 128);
	const auto* value_copy  = m_stream->Copy(value, 1);
	const auto* ranges_copy = m_stream->Copy(ranges, range_count);
	m_stream->Record([=](vk::CommandBuffer c) {
		c.clearDepthStencilImage(image, layout, value_copy, range_count, ranges_copy);
	});
}

void CommandRecorder::setViewport(uint32_t first, uint32_t count,
                                  const vk::Viewport* viewports) const {
		CmdCounter(53);
	if (m_stream == nullptr) {
		m_direct.setViewport(first, count, viewports);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::Viewport) * count) + 128);
	const auto* copy = m_stream->Copy(viewports, count);
	m_stream->Record([=](vk::CommandBuffer c) { c.setViewport(first, count, copy); });
}

void CommandRecorder::setScissor(uint32_t first, uint32_t count, const vk::Rect2D* scissors) const {
		CmdCounter(54);
	if (m_stream == nullptr) {
		m_direct.setScissor(first, count, scissors);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::Rect2D) * count) + 128);
	const auto* copy = m_stream->Copy(scissors, count);
	m_stream->Record([=](vk::CommandBuffer c) { c.setScissor(first, count, copy); });
}

void CommandRecorder::setViewportWithCount(uint32_t count, const vk::Viewport* viewports) const {
		CmdCounter(55);
	if (m_stream == nullptr) {
		m_direct.setViewportWithCount(count, viewports);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::Viewport) * count) + 128);
	const auto* copy = m_stream->Copy(viewports, count);
	m_stream->Record([=](vk::CommandBuffer c) { c.setViewportWithCount(count, copy); });
}

void CommandRecorder::setScissorWithCount(uint32_t count, const vk::Rect2D* scissors) const {
		CmdCounter(56);
	if (m_stream == nullptr) {
		m_direct.setScissorWithCount(count, scissors);
		return;
	}
	m_stream->Reserve(CommandStream::RoundUp(sizeof(vk::Rect2D) * count) + 128);
	const auto* copy = m_stream->Copy(scissors, count);
	m_stream->Record([=](vk::CommandBuffer c) { c.setScissorWithCount(count, copy); });
}


// yotei/debug-markers (KYTY_BARRIER_SITES=1): pipeline barriers per call site
namespace {
struct BarrierSiteKey {
	const char* file = nullptr;
	uint32_t    line = 0;
	bool        operator==(const BarrierSiteKey&) const = default;
};
struct BarrierSiteKeyHash {
	size_t operator()(const BarrierSiteKey& k) const {
		return std::hash<const void*> {}(k.file) ^ (static_cast<size_t>(k.line) * 0x9e3779b97f4a7c15ull);
	}
};
struct BarrierSiteCounts {
	uint64_t calls   = 0;
	uint64_t entries = 0;
};
std::mutex                                                                     g_barrier_sites_mutex;
std::unordered_map<BarrierSiteKey, BarrierSiteCounts, BarrierSiteKeyHash> g_barrier_sites;
}

bool BarrierSitesOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_BARRIER_SITES");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

void NoteBarrierSite(const std::source_location& site, uint32_t entries) {
	std::lock_guard lock(g_barrier_sites_mutex);
	auto&           counts = g_barrier_sites[{site.file_name(), site.line()}];
	counts.calls++;
	counts.entries += entries;
}

std::string BarrierSitesReport(double frames) {
	std::vector<std::pair<BarrierSiteKey, BarrierSiteCounts>> sites;
	{
		std::lock_guard lock(g_barrier_sites_mutex);
		sites.assign(g_barrier_sites.begin(), g_barrier_sites.end());
		g_barrier_sites.clear();
	}
	std::sort(sites.begin(), sites.end(), [](const auto& a, const auto& b) { return a.second.calls > b.second.calls; });
	uint64_t total = 0;
	for (const auto& site: sites) total += site.second.calls;
	std::string out = "[kyty-barrier-sites] per frame: " + std::to_string(static_cast<uint64_t>(static_cast<double>(total) / frames)) +
	                  " barrier calls;";
	for (size_t i = 0; i < sites.size() && i < 20; i++) {
		std::string file = sites[i].first.file;
		if (const auto slash = file.rfind('/'); slash != std::string::npos) file = file.substr(slash + 1);
		char text[160];
		std::snprintf(text, sizeof(text), " %s:%u %.1f (%.1f entries);", file.c_str(), sites[i].first.line,
		              static_cast<double>(sites[i].second.calls) / frames,
		              static_cast<double>(sites[i].second.entries) / frames);
		out += text;
	}
	return out;
}

}
