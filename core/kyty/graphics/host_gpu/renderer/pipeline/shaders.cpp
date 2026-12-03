#include "common/assert.h"
#include "graphics/host_gpu/renderer/pipeline/graphicsTranslated.h"
#include "common/common.h"
#if defined(ANYPS5_KYTY)
#include "common/logging/log.h"
#endif
#include "common/profiler.h"
#include "gpu_blit_shaders/gpu_mesh_indirect_spv.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#if defined(ANYPS5_KYTY)
#include "graphics/host_gpu/renderer/pipeline/pipelineLibrary.h"
#endif
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/rectListShader.h"
#include "graphics/shader/shader.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <array>
#include <bit>
#include <cinttypes>
#if defined(ANYPS5_KYTY)
#include <cstdlib>
#include <optional>
#include <filesystem>
#include <cstdio>
#include <vector>
#endif
#include <fmt/format.h>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics {

namespace {

struct DriverCreation {
	bool        active = false;
	const char* names[4] {};
	uint64_t    hashes[4] {};
};

thread_local DriverCreation t_driver_creation;

constexpr size_t                                   MaxDriverCreations = 64;
std::array<std::atomic<int64_t>, MaxDriverCreations> g_driver_creations {};

int64_t SteadyNs() {
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
	           std::chrono::steady_clock::now().time_since_epoch())
	    .count();
}

class ScopedDriverCreation {
public:
	ScopedDriverCreation(const std::array<const char*, 4>& names,
	                     const std::array<uint64_t, 4>&    hashes) {
		t_driver_creation.active = true;
		for (size_t i = 0; i < 4; i++) {
			t_driver_creation.names[i]  = names[i];
			t_driver_creation.hashes[i] = hashes[i];
		}
		const int64_t now = SteadyNs();
		for (size_t i = 0; i < MaxDriverCreations; i++) {
			int64_t free = 0;
			if (g_driver_creations[i].compare_exchange_strong(free, now, std::memory_order_acq_rel)) {
				m_slot = static_cast<int>(i);
				break;
			}
		}
	}
	~ScopedDriverCreation() {
		t_driver_creation = {};
		if (m_slot >= 0) {
			g_driver_creations[static_cast<size_t>(m_slot)].store(0, std::memory_order_release);
		}
	}

	ScopedDriverCreation(const ScopedDriverCreation&)            = delete;
	ScopedDriverCreation& operator=(const ScopedDriverCreation&) = delete;

private:
	int m_slot = -1;
};

}

DriverCreations GetDriverCreations(double slow_seconds) {
	DriverCreations result;
	const int64_t   now = SteadyNs();
	for (const auto& slot: g_driver_creations) {
		const int64_t began = slot.load(std::memory_order_acquire);
		if (began == 0) {
			continue;
		}
		const double seconds = static_cast<double>(now - began) / 1e9;
		result.running++;
		if (seconds >= slow_seconds) {
			result.slow++;
		}
		result.longest = std::max(result.longest, seconds);
	}
	return result;
}

void DescribeDriverPipelineCreation(std::string& report) {
	const auto& creation = t_driver_creation;
	if (!creation.active) {
		return;
	}
	report += "pipeline being created by the driver:";
	for (size_t i = 0; i < 4; i++) {
		if (creation.names[i] != nullptr) {
			report += fmt::format(" {} 0x{:016x}", creation.names[i], creation.hashes[i]);
		}
	}
	report += "\n";
}

static vk::BlendFactor GetBlendFactor(uint32_t factor) {
	switch (static_cast<Prospero::BlendFactor>(factor)) {
		case Prospero::BlendFactor::kZero: return vk::BlendFactor::eZero;
		case Prospero::BlendFactor::kOne: return vk::BlendFactor::eOne;
		case Prospero::BlendFactor::kSrcColor: return vk::BlendFactor::eSrcColor;
		case Prospero::BlendFactor::kOneMinusSrcColor: return vk::BlendFactor::eOneMinusSrcColor;
		case Prospero::BlendFactor::kSrcAlpha: return vk::BlendFactor::eSrcAlpha;
		case Prospero::BlendFactor::kOneMinusSrcAlpha: return vk::BlendFactor::eOneMinusSrcAlpha;
		case Prospero::BlendFactor::kDstAlpha: return vk::BlendFactor::eDstAlpha;
		case Prospero::BlendFactor::kOneMinusDstAlpha: return vk::BlendFactor::eOneMinusDstAlpha;
		case Prospero::BlendFactor::kDstColor: return vk::BlendFactor::eDstColor;
		case Prospero::BlendFactor::kOneMinusDstColor: return vk::BlendFactor::eOneMinusDstColor;
		case Prospero::BlendFactor::kSrcAlphaSaturate: return vk::BlendFactor::eSrcAlphaSaturate;
		case Prospero::BlendFactor::kConstantColor: return vk::BlendFactor::eConstantColor;
		case Prospero::BlendFactor::kOneMinusConstantColor:
			return vk::BlendFactor::eOneMinusConstantColor;
		case Prospero::BlendFactor::kSrc1Color: return vk::BlendFactor::eSrc1Color;
		case Prospero::BlendFactor::kOneMinusSrc1Color: return vk::BlendFactor::eOneMinusSrc1Color;
		case Prospero::BlendFactor::kSrc1Alpha: return vk::BlendFactor::eSrc1Alpha;
		case Prospero::BlendFactor::kOneMinusSrc1Alpha: return vk::BlendFactor::eOneMinusSrc1Alpha;
		case Prospero::BlendFactor::kConstantAlpha: return vk::BlendFactor::eConstantAlpha;
		case Prospero::BlendFactor::kOneMinusConstantAlpha:
			return vk::BlendFactor::eOneMinusConstantAlpha;
		default: EXIT("unknown factor: %u\n", factor);
	}
	return vk::BlendFactor::eZero;
}

static vk::BlendOp GetBlendOp(uint32_t op) {
	switch (static_cast<Prospero::BlendOp>(op)) {
		case Prospero::BlendOp::kAdd: return vk::BlendOp::eAdd;
		case Prospero::BlendOp::kSubtract: return vk::BlendOp::eSubtract;
		case Prospero::BlendOp::kMin: return vk::BlendOp::eMin;
		case Prospero::BlendOp::kMax: return vk::BlendOp::eMax;
		case Prospero::BlendOp::kReverseSubtract: return vk::BlendOp::eReverseSubtract;
		default: EXIT("unknown op: %u\n", op);
	}
	return vk::BlendOp::eAdd;
}

static void AddLayoutBindings(std::vector<vk::DescriptorSetLayoutBinding>& descriptor_bindings,
                              const ShaderRecompiler::IR::CompiledShaderInfo& program,
                              vk::ShaderStageFlagBits stage, bool native_bindings) {
	using Kind = ShaderRecompiler::IR::DescriptorBindingKind;
	for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
		const auto index = std::countr_zero(mask);
		const auto kind = static_cast<Kind>(index);
		const auto native = NativeDescriptorType(program.bindings, kind);
		const auto type   = !native_bindings || (kind != Kind::FlattenedSrt && kind != Kind::ShaderData)
		                        ? native
		                    : native == vk::DescriptorType::eUniformBuffer ? vk::DescriptorType::eUniformBufferDynamic
		                                                                   : vk::DescriptorType::eStorageBufferDynamic;
		descriptor_bindings.push_back({ShaderRecompiler::IR::NativeBinding(program.stage, kind), type,
		                               program.bindings.descriptor_counts[index], stage, nullptr});
	}
}

static void CreateLayouts(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                          std::span<const vk::DescriptorSetLayoutBinding> bindings) {
	const auto& limits = graphics.GetPhysicalDeviceProperties().limits;
	uint64_t descriptor_count = 0;
	uint64_t storage_buffers = 0;
	uint64_t samplers = 0;
	std::array<uint64_t, 32> stage_buffers {}, stage_resources {}, stage_samplers {};
	for (const auto& binding: bindings) {
		descriptor_count += binding.descriptorCount;
		const bool storage = binding.descriptorType == vk::DescriptorType::eStorageBuffer ||
		                     binding.descriptorType == vk::DescriptorType::eStorageBufferDynamic;
		const bool sampler = binding.descriptorType == vk::DescriptorType::eSampler;
		if (storage) storage_buffers += binding.descriptorCount;
		if (sampler) samplers += binding.descriptorCount;
		for (auto stages = static_cast<uint32_t>(binding.stageFlags); stages != 0; stages &= stages - 1u) {
			const auto stage = std::countr_zero(stages);
			if (storage) stage_buffers[stage] += binding.descriptorCount;
			if (sampler) stage_samplers[stage] += binding.descriptorCount;
			else
				stage_resources[stage] += binding.descriptorCount;
			if (stage_buffers[stage] > limits.maxPerStageDescriptorStorageBuffers ||
			    stage_resources[stage] > limits.maxPerStageResources ||
			    stage_samplers[stage] > limits.maxPerStageDescriptorSamplers) {
				EXIT("native descriptor stage %u exceeds device limits: buffers=%" PRIu64
				     "/%u resources=%" PRIu64 "/%u samplers=%" PRIu64 "/%u\n", stage, stage_buffers[stage],
				     limits.maxPerStageDescriptorStorageBuffers, stage_resources[stage], limits.maxPerStageResources,
				     stage_samplers[stage], limits.maxPerStageDescriptorSamplers);
			}
		}
	}
	if (storage_buffers > limits.maxDescriptorSetStorageBuffers) {
		EXIT("native storage-buffer descriptors exceed device limit: %" PRIu64 "/%u\n",
		     storage_buffers, limits.maxDescriptorSetStorageBuffers);
	}
	if (samplers > limits.maxDescriptorSetSamplers) {
		EXIT("native sampler descriptors exceed device limit: %" PRIu64 "/%u\n",
		     samplers, limits.maxDescriptorSetSamplers);
	}
	uint64_t                 sampled_images = 0;
	std::array<uint64_t, 32> stage_sampled {};
	for (const auto& binding: bindings) {
		if (binding.descriptorType != vk::DescriptorType::eSampledImage) continue;
		sampled_images += binding.descriptorCount;
		for (auto stages = static_cast<uint32_t>(binding.stageFlags); stages != 0; stages &= stages - 1u)
			stage_sampled[std::countr_zero(stages)] += binding.descriptorCount;
	}
	const auto max_stage_sampled = *std::ranges::max_element(stage_sampled);
	if (sampled_images > limits.maxDescriptorSetSampledImages ||
	    max_stage_sampled > limits.maxPerStageDescriptorSampledImages ||
	    sampled_images > DescriptorHeap::MaxSampledImages) {
		EXIT("pipeline needs %" PRIu64 " sampled images (%" PRIu64 " in one stage); the device allows "
		     "%u per set and %u per stage, a descriptor pool holds %u\n",
		     sampled_images, max_stage_sampled, limits.maxDescriptorSetSampledImages,
		     limits.maxPerStageDescriptorSampledImages, DescriptorHeap::MaxSampledImages);
	}
	pipeline.uses_push_descriptors =
	    !pipeline.native_bindings && descriptor_count <= graphics.max_push_descriptors;

	vk::DescriptorSetLayoutCreateInfo create {};
	create.flags        = pipeline.uses_push_descriptors
	                          ? vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR
	                          : vk::DescriptorSetLayoutCreateFlags {};
	create.bindingCount = static_cast<uint32_t>(bindings.size());
	create.pBindings    = bindings.data();
	EXIT_IF(graphics.device.createDescriptorSetLayout(
	            &create, nullptr, &pipeline.descriptor_set_layout) != vk::Result::eSuccess);
	if (!pipeline.uses_push_descriptors && !pipeline.native_bindings) {
		DescriptorHeap::RegisterLayout(pipeline.descriptor_set_layout, bindings);
	}
	// yotei/debug-markers (KYTY_GRAPHICS_TRANSLATED): 256 bytes when a stage is a translation (its data at byte 128)
	const vk::PushConstantRange push_constants {pipeline.push_stages, 0,
	                                            pipeline.translated_push ? GraphicsTranslated::PushConstantSize()
	                                                                     : ShaderRecompiler::IR::NativePushConstantSize};
	const std::array set_layouts {pipeline.descriptor_set_layout, graphics.image_heap_layout};

	vk::PipelineLayoutCreateInfo pipeline_layout_info {};
	pipeline_layout_info.setLayoutCount         = pipeline.uses_image_heap ? 2u : 1u;
	pipeline_layout_info.pSetLayouts            = set_layouts.data();
	pipeline_layout_info.pushConstantRangeCount = 1;
	pipeline_layout_info.pPushConstantRanges    = &push_constants;

	EXIT_NOT_IMPLEMENTED(graphics.device.createPipelineLayout(&pipeline_layout_info, nullptr,
	                                                          &pipeline.pipeline_layout) !=
	                     vk::Result::eSuccess);
}

#if defined(ANYPS5_KYTY)
namespace {

class GraphicsPipelineState {
public:
	GraphicsPipelineState(GraphicContext& graphics, const GraphicsPipelineKey& key,
	                      const std::array<const ShaderModule*, 4>& stages, bool native_bindings,
	                      bool generated_shaders)
	    : m_graphics(graphics), m_key(key), m_stages(stages) {
		const auto& rendering     = key.rendering;
		const auto& vertex_input  = key.vertex_input;
		const auto& static_params = key.static_params;
		const auto& vertex        = *stages[0];
		const auto* pixel         = stages[3];
		with_depth = rendering.depth_format != vk::Format::eUndefined ||
		             rendering.stencil_format != vk::Format::eUndefined;
		mesh = vertex.info.stage == ShaderType::Mesh;
		EXIT_NOT_IMPLEMENTED(mesh && !graphics.mesh_shader_enabled);
		const bool rect_list = static_params.patch_control_points != 0 && stages[1] == nullptr;

		if (vertex.mesh_task) {
			task_module = generated_shaders ? CompileSPV(GPU_MESH_INDIRECT_SPV, graphics.device)
			                                : vk::ShaderModule {};
			has_task = true;
		}
		if (rect_list && generated_shaders) {
			std::span<const RectListParameter> parameters;
			if (pixel != nullptr) parameters = pixel->rect_parameters;
			const auto shaders = BuildRectListShaders(parameters, vertex.info.param_export_mask);
			tess_control_shader_module = CompileSPV(shaders.control, graphics.device);
			tess_eval_shader_module    = CompileSPV(shaders.evaluation, graphics.device);
		}

		for (const auto* stage: stages) {
			if (stage != nullptr) {
				shader_stages[shader_stage_count++] = {.stage  = NativeShaderStage(stage->info.stage),
				                                       .module = stage->module,
				                                       .pName  = "main"};
			}
		}
		if (task_module) {
			shader_stages[shader_stage_count++] = {.stage  = vk::ShaderStageFlagBits::eTaskEXT,
			                                       .module = task_module,
			                                       .pName  = "main"};
		}
		if (tess_control_shader_module) {
			shader_stages[shader_stage_count++] = {.stage =
			                                           vk::ShaderStageFlagBits::eTessellationControl,
			                                       .module = tess_control_shader_module,
			                                       .pName  = "main"};
			shader_stages[shader_stage_count++] = {.stage =
			                                           vk::ShaderStageFlagBits::eTessellationEvaluation,
			                                       .module = tess_eval_shader_module,
			                                       .pName  = "main"};
		}

		for (uint32_t binding = 0; binding < vertex_input.binding_count; binding++) {
			input_desc[binding].binding   = binding;
			input_desc[binding].stride    = vertex_input.bindings[binding].stride;
			input_desc[binding].inputRate = vertex_input.bindings[binding].instance
			                                    ? vk::VertexInputRate::eInstance
			                                    : vk::VertexInputRate::eVertex;
		}
		for (uint32_t index = 0; index < vertex_input.attribute_count; index++) {
			input_attr[index].binding  = vertex_input.attributes[index].binding;
			input_attr[index].location = index;
			input_attr[index].offset   = vertex_input.attributes[index].offset;
			input_attr[index].format   = vertex.vertex_formats[index];
		}

		vertex_input_info.vertexBindingDescriptionCount   = vertex_input.binding_count;
		vertex_input_info.pVertexBindingDescriptions      = input_desc;
		vertex_input_info.vertexAttributeDescriptionCount = vertex_input.attribute_count;
		vertex_input_info.pVertexAttributeDescriptions    = input_attr;

		input_assembly.topology = static_params.topology;
		input_assembly.primitiveRestartEnable =
		    static_params.primitive_restart_enable ? VK_TRUE : VK_FALSE;

		depth_clip_control.negativeOneToOne = (static_params.negative_one_to_one ? VK_TRUE : VK_FALSE);
		viewport_state.pNext                = &depth_clip_control;

		clip_ext.depthClipEnable = static_params.depth_clip_enable ? VK_TRUE : VK_FALSE;
#if !defined(__APPLE__)
		rasterizer.depthClampEnable = VK_TRUE;
		rasterizer.pNext            = &clip_ext;
#endif
		EXIT_NOT_IMPLEMENTED(static_params.provoking_vtx_last &&
		                     !graphics.provoking_vertex_last_enabled);
		if (graphics.provoking_vertex_last_enabled) {
			provoking_vertex.provokingVertexMode = static_params.provoking_vtx_last
			    ? vk::ProvokingVertexModeEXT::eLastVertex : vk::ProvokingVertexModeEXT::eFirstVertex;
			provoking_vertex.pNext = rasterizer.pNext;
			rasterizer.pNext       = &provoking_vertex;
		}
		rasterizer.polygonMode = static_params.polygon_mode;

		multisampling.sampleShadingEnable  = static_params.sample_shading_enable ? VK_TRUE : VK_FALSE;
		multisampling.rasterizationSamples = vulkan_sample_count(static_params.samples);
		multisampling.minSampleShading     = 1.0f;
		multisampling.alphaToCoverageEnable =
		    static_params.alpha_to_coverage_enable ? VK_TRUE : VK_FALSE;

		for (uint32_t i = 0; i < rendering.color_count; i++) {
			EXIT_NOT_IMPLEMENTED((static_params.color_mask[i] & ~0x0fu) != 0);
			color_blend_attachment[i].colorWriteMask =
			    vk::ColorComponentFlags {static_params.color_mask[i]};
			color_blend_attachment[i].blendEnable = static_params.blend_enable[i] ? VK_TRUE : VK_FALSE;
			color_blend_attachment[i].srcColorBlendFactor =
			    GetBlendFactor(static_params.color_srcblend[i]);
			color_blend_attachment[i].dstColorBlendFactor =
			    GetBlendFactor(static_params.color_destblend[i]);
			color_blend_attachment[i].colorBlendOp = GetBlendOp(static_params.color_comb_fcn[i]);
			color_blend_attachment[i].srcAlphaBlendFactor =
			    (static_params.separate_alpha_blend[i]
			         ? GetBlendFactor(static_params.alpha_srcblend[i])
			         : color_blend_attachment[i].srcColorBlendFactor);
			color_blend_attachment[i].dstAlphaBlendFactor =
			    (static_params.separate_alpha_blend[i]
			         ? GetBlendFactor(static_params.alpha_destblend[i])
			         : color_blend_attachment[i].dstColorBlendFactor);
			color_blend_attachment[i].alphaBlendOp =
			    (static_params.separate_alpha_blend[i] ? GetBlendOp(static_params.alpha_comb_fcn[i])
			                                           : color_blend_attachment[i].colorBlendOp);
		}

		color_blending.attachmentCount = rendering.color_count;
		color_blending.pAttachments    = color_blend_attachment;

		push_stages = vk::ShaderStageFlagBits::eFragment;
		if (has_task) {
			push_stages |= vk::ShaderStageFlagBits::eTaskEXT;
		}
		for (const auto* stage: stages) {
			if (stage != nullptr) {
				const auto native_stage = NativeShaderStage(stage->info.stage);
				AddLayoutBindings(descriptor_bindings, stage->info, native_stage, native_bindings);
				uses_image_heap |= stage->info.info.uses_image_heap;
				push_stages |= native_stage;
				translated_push |= stage->translated;
			}
		}

		dynamic_states = {
		    vk::DynamicState::eViewportWithCount,
		    vk::DynamicState::eScissorWithCount,
		    vk::DynamicState::eLineWidth,
		    vk::DynamicState::eCullMode,
		    vk::DynamicState::eFrontFace,
		    vk::DynamicState::eDepthTestEnable,
		    vk::DynamicState::eDepthWriteEnable,
		    vk::DynamicState::eDepthCompareOp,
		    vk::DynamicState::eDepthBiasEnable,
		    vk::DynamicState::eDepthBias,
		    vk::DynamicState::eStencilTestEnable,
		    vk::DynamicState::eStencilOp,
		    vk::DynamicState::eStencilCompareMask,
		    vk::DynamicState::eStencilReference,
		    vk::DynamicState::eStencilWriteMask,
		    vk::DynamicState::eBlendConstants,
		};
#if !defined(__APPLE__)
		dynamic_states.push_back(vk::DynamicState::eDepthBoundsTestEnable);
		dynamic_states.push_back(vk::DynamicState::eDepthBounds);
#endif
		if (graphics.attachment_feedback_loop_enabled) {
			dynamic_states.push_back(vk::DynamicState::eAttachmentFeedbackLoopEnableEXT);
		}
		dynamic_state.dynamicStateCount = static_cast<uint32_t>(dynamic_states.size());
		dynamic_state.pDynamicStates    = dynamic_states.data();

		rendering_info.colorAttachmentCount    = rendering.color_count;
		rendering_info.pColorAttachmentFormats = rendering.color_formats.data();
		rendering_info.depthAttachmentFormat   = rendering.depth_format;
		rendering_info.stencilAttachmentFormat = rendering.stencil_format;
		tessellation_state.patchControlPoints  = static_params.patch_control_points;

		pipeline_info.pNext               = &rendering_info;
		pipeline_info.stageCount          = shader_stage_count;
		pipeline_info.pStages             = shader_stages.data();
		pipeline_info.pVertexInputState   = mesh ? nullptr : &vertex_input_info;
		pipeline_info.pInputAssemblyState = mesh ? nullptr : &input_assembly;
		pipeline_info.pTessellationState =
		    static_params.patch_control_points != 0 ? &tessellation_state : nullptr;
		pipeline_info.pViewportState      = &viewport_state;
		pipeline_info.pRasterizationState = &rasterizer;
		pipeline_info.pMultisampleState   = &multisampling;
		pipeline_info.pDepthStencilState  = (with_depth ? &depth_stencil_info : nullptr);
		pipeline_info.pColorBlendState    = &color_blending;
		pipeline_info.pDynamicState       = &dynamic_state;
	}
	~GraphicsPipelineState() {
		m_graphics.device.destroyShaderModule(tess_control_shader_module, nullptr);
		m_graphics.device.destroyShaderModule(tess_eval_shader_module, nullptr);
		m_graphics.device.destroyShaderModule(task_module, nullptr);
	}
	KYTY_CLASS_NO_COPY(GraphicsPipelineState);

	void ApplyLayout(PipelineCache::Pipeline& pipeline) {
		pipeline.push_stages = push_stages;
		pipeline.translated_push = translated_push;
		pipeline.uses_image_heap |= uses_image_heap;
		CreateLayouts(m_graphics, pipeline, descriptor_bindings);
	}

	vk::Result Create(vk::PipelineCache cache, vk::PipelineLayout layout, vk::PipelineCreateFlags flags,
	                  vk::Pipeline& out) {
		pipeline_info.layout = layout;
		pipeline_info.flags  = flags;
		const ScopedDriverCreation creation(
		    {Name(0, mesh ? "ms" : "vs"), Name(1, "hs"), Name(2, "ds"), Name(3, "ps")},
		    {Hash(0), Hash(1), Hash(2), Hash(3)});
		return m_graphics.device.createGraphicsPipelines(cache, 1, &pipeline_info, nullptr, &out);
	}

	vk::Pipeline CreateLibrary(vk::PipelineLayout layout, PipelineLibraryPart part) {
		using Flag = vk::GraphicsPipelineLibraryFlagBitsEXT;
		vk::GraphicsPipelineLibraryCreateInfoEXT library {};
		vk::PipelineRenderingCreateInfo          view_only {};
		vk::GraphicsPipelineCreateInfo           create {};
		std::array<vk::PipelineShaderStageCreateInfo, 6> picked {};
		uint32_t                                         picked_count = 0;
		const auto pick = [&](bool fragment) {
			for (uint32_t i = 0; i < shader_stage_count; i++) {
				if ((shader_stages[i].stage == vk::ShaderStageFlagBits::eFragment) == fragment) {
					picked[picked_count++] = shader_stages[i];
				}
			}
			create.stageCount = picked_count;
			create.pStages    = picked.data();
		};
		create.flags         = vk::PipelineCreateFlagBits::eLibraryKHR;
		create.pDynamicState = &dynamic_state;
		switch (part) {
			case PipelineLibraryPart::VertexInput:
				library.flags              = Flag::eVertexInputInterface;
				create.pVertexInputState   = &vertex_input_info;
				create.pInputAssemblyState = &input_assembly;
				break;
			case PipelineLibraryPart::PreRasterization:
				library.flags = Flag::ePreRasterizationShaders;
				library.pNext = &view_only;
				pick(false);
				create.pViewportState      = &viewport_state;
				create.pRasterizationState = &rasterizer;
				create.pTessellationState  = pipeline_info.pTessellationState;
				create.layout              = layout;
				break;
			case PipelineLibraryPart::FragmentShader:
				library.flags = Flag::eFragmentShader;
				library.pNext = &view_only;
				pick(true);
				create.pMultisampleState  = &multisampling;
				create.pDepthStencilState = &depth_stencil_info;
				create.layout             = layout;
				break;
			case PipelineLibraryPart::FragmentOutput:
				library.flags             = Flag::eFragmentOutputInterface;
				library.pNext             = &rendering_info;
				create.pMultisampleState  = &multisampling;
				create.pColorBlendState   = &color_blending;
				break;
		}
		create.pNext       = &library;
		vk::Pipeline handle = nullptr;
		vk::Result   result = vk::Result::eSuccess;
		{
			const ScopedDriverCreation creation(
			    {Name(0, "vs-lib"), Name(1, "hs-lib"), Name(2, "ds-lib"), Name(3, "ps-lib")},
			    {Hash(0), Hash(1), Hash(2), Hash(3)});
			result = m_graphics.device.createGraphicsPipelines(nullptr, 1, &create, nullptr, &handle);
		}
		return result == vk::Result::eSuccess ? handle : vk::Pipeline {};
	}

	[[nodiscard]] uint64_t Hash(size_t stage) const {
		return m_stages[stage] != nullptr ? m_stages[stage]->info.shader_hash : uint64_t {0};
	}
	[[nodiscard]] const char* Name(size_t stage, const char* stage_name) const {
		return m_stages[stage] != nullptr ? stage_name : nullptr;
	}

	GraphicContext&                            m_graphics;
	const GraphicsPipelineKey&                 m_key;
	const std::array<const ShaderModule*, 4>& m_stages;
	bool                                       mesh       = false;
	bool                                       with_depth = false;
	bool                                       has_task   = false;
	vk::ShaderModule                           tess_control_shader_module = nullptr;
	vk::ShaderModule                           tess_eval_shader_module    = nullptr;
	vk::ShaderModule                           task_module                = nullptr;
	std::array<vk::PipelineShaderStageCreateInfo, 6> shader_stages {};
	uint32_t                                         shader_stage_count = 0;
	vk::VertexInputAttributeDescription input_attr[ShaderVertexInputInfo::RES_MAX] {};
	vk::VertexInputBindingDescription   input_desc[ShaderVertexInputInfo::RES_MAX] {};
	vk::PipelineVertexInputStateCreateInfo                     vertex_input_info {};
	vk::PipelineInputAssemblyStateCreateInfo                   input_assembly {};
	vk::PipelineViewportDepthClipControlCreateInfoEXT          depth_clip_control {};
	vk::PipelineViewportStateCreateInfo                        viewport_state {};
	vk::PipelineRasterizationDepthClipStateCreateInfoEXT       clip_ext {};
	vk::PipelineRasterizationStateCreateInfo                   rasterizer {};
	vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT provoking_vertex {};
	vk::PipelineMultisampleStateCreateInfo                     multisampling {};
	vk::PipelineColorBlendAttachmentState color_blend_attachment[RENDER_COLOR_ATTACHMENTS_MAX] = {};
	vk::PipelineColorBlendStateCreateInfo       color_blending {};
	std::vector<vk::DescriptorSetLayoutBinding> descriptor_bindings;
	vk::ShaderStageFlags                        push_stages;
	bool                                        uses_image_heap = false;
	bool                                        translated_push = false;
	vk::PipelineDepthStencilStateCreateInfo     depth_stencil_info {};
	std::vector<vk::DynamicState>               dynamic_states;
	vk::PipelineDynamicStateCreateInfo          dynamic_state {};
	vk::PipelineTessellationStateCreateInfo     tessellation_state {};
	vk::PipelineRenderingCreateInfo             rendering_info {};
	vk::GraphicsPipelineCreateInfo              pipeline_info {};
};

}

void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const GraphicsPipelineKey&                 key,
                            const std::array<const ShaderModule*, 4>& stages,
                            vk::PipelineCache                          driver_cache) {
	GraphicsPipelineState state(graphics, key, stages, pipeline.native_bindings, true);
	state.ApplyLayout(pipeline);
	const auto result = state.Create(driver_cache, pipeline.pipeline_layout, {}, pipeline.pipeline);
	if (result != vk::Result::eSuccess) {
		EXIT("vkCreateGraphicsPipelines failed: %s, %s 0x%016" PRIx64 ", hs 0x%016" PRIx64
		     ", ds 0x%016" PRIx64 ", ps 0x%016" PRIx64 "\n",
		     vk::to_string(result).c_str(), state.mesh ? "ms" : "vs", state.Hash(0), state.Hash(1),
		     state.Hash(2), state.Hash(3));
	}
}

void CreateGraphicsPipelineLayout(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                                  const GraphicsPipelineKey&                 key,
                                  const std::array<const ShaderModule*, 4>& stages) {
	GraphicsPipelineState state(graphics, key, stages, pipeline.native_bindings, false);
	state.ApplyLayout(pipeline);
}

vk::Result CreateGraphicsPipelineWhole(GraphicContext& graphics, const PipelineCache::Pipeline& layout,
                                       const GraphicsPipelineKey&                 key,
                                       const std::array<const ShaderModule*, 4>& stages,
                                       vk::PipelineCache cache, vk::PipelineCreateFlags flags,
                                       vk::Pipeline& out) {
	GraphicsPipelineState state(graphics, key, stages, layout.native_bindings, true);
	return state.Create(cache, layout.pipeline_layout, flags, out);
}

vk::Pipeline CreateGraphicsPipelineLibrary(GraphicContext& graphics, vk::PipelineLayout layout,
                                           bool native_bindings, const GraphicsPipelineKey& key,
                                           const std::array<const ShaderModule*, 4>& stages,
                                           PipelineLibraryPart                         part) {
	GraphicsPipelineState state(graphics, key, stages, native_bindings,
	                            part == PipelineLibraryPart::PreRasterization);
	return state.CreateLibrary(layout, part);
}

vk::Pipeline LinkGraphicsPipeline(GraphicContext& graphics, vk::PipelineLayout layout,
                                  std::span<const vk::Pipeline> libraries) {
	vk::PipelineLibraryCreateInfoKHR linked {};
	linked.libraryCount = static_cast<uint32_t>(libraries.size());
	linked.pLibraries   = libraries.data();
	vk::GraphicsPipelineCreateInfo create {};
	create.pNext        = &linked;
	create.layout       = layout;
	vk::Pipeline handle = nullptr;
	if (graphics.device.createGraphicsPipelines(nullptr, 1, &create, nullptr, &handle) != vk::Result::eSuccess) {
		return {};
	}
	return handle;
}
#else
void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const GraphicsPipelineKey&                 key,
                            const std::array<const ShaderModule*, 4>& stages,
                            vk::PipelineCache                          driver_cache) {
	const auto& rendering     = key.rendering;
	const auto& vertex_input  = key.vertex_input;
	const auto& static_params = key.static_params;
	const auto& vertex        = *stages[0];
	const auto* pixel         = stages[3];
	const bool  with_depth    = rendering.depth_format != vk::Format::eUndefined ||
	                            rendering.stencil_format != vk::Format::eUndefined;
	const bool  mesh          = vertex.info.stage == ShaderType::Mesh;
	EXIT_NOT_IMPLEMENTED(mesh && !graphics.mesh_shader_enabled);
	const bool rect_list = static_params.patch_control_points != 0 && stages[1] == nullptr;

	vk::ShaderModule tess_control_shader_module = nullptr;
	vk::ShaderModule tess_eval_shader_module    = nullptr;
	const auto       task_module =
	    vertex.mesh_task ? CompileSPV(GPU_MESH_INDIRECT_SPV, graphics.device) : vk::ShaderModule {};

	if (rect_list) {
		std::span<const RectListParameter> parameters;
		if (pixel != nullptr) parameters = pixel->rect_parameters;
		const auto shaders = BuildRectListShaders(parameters, vertex.info.param_export_mask);
		tess_control_shader_module = CompileSPV(shaders.control, graphics.device);
		tess_eval_shader_module    = CompileSPV(shaders.evaluation, graphics.device);
	}

	vk::PipelineShaderStageCreateInfo shader_stages[4] {};
	uint32_t                          shader_stage_count = 0;
	for (const auto* stage: stages) {
		if (stage != nullptr) {
			shader_stages[shader_stage_count++] = {.stage  = NativeShaderStage(stage->info.stage),
			                                       .module = stage->module,
			                                       .pName  = "main"};
		}
	}
	if (task_module) {
		shader_stages[shader_stage_count++] = {.stage  = vk::ShaderStageFlagBits::eTaskEXT,
		                                       .module = task_module,
		                                       .pName  = "main"};
	}
	if (rect_list) {
		shader_stages[shader_stage_count++] = {.stage =
		                                           vk::ShaderStageFlagBits::eTessellationControl,
		                                       .module = tess_control_shader_module,
		                                       .pName  = "main"};
		shader_stages[shader_stage_count++] = {.stage =
		                                           vk::ShaderStageFlagBits::eTessellationEvaluation,
		                                       .module = tess_eval_shader_module,
		                                       .pName  = "main"};
	}

	vk::VertexInputAttributeDescription input_attr[ShaderVertexInputInfo::RES_MAX] {};
	vk::VertexInputBindingDescription   input_desc[ShaderVertexInputInfo::RES_MAX] {};

	for (uint32_t binding = 0; binding < vertex_input.binding_count; binding++) {
		input_desc[binding].binding   = binding;
		input_desc[binding].stride    = vertex_input.bindings[binding].stride;
		input_desc[binding].inputRate = vertex_input.bindings[binding].instance
		                                    ? vk::VertexInputRate::eInstance
		                                    : vk::VertexInputRate::eVertex;
	}
	for (uint32_t index = 0; index < vertex_input.attribute_count; index++) {
		input_attr[index].binding  = vertex_input.attributes[index].binding;
		input_attr[index].location = index;
		input_attr[index].offset   = vertex_input.attributes[index].offset;
		input_attr[index].format   = vertex.vertex_formats[index];
	}

	vk::PipelineVertexInputStateCreateInfo vertex_input_info {};
	vertex_input_info.vertexBindingDescriptionCount   = vertex_input.binding_count;
	vertex_input_info.pVertexBindingDescriptions      = input_desc;
	vertex_input_info.vertexAttributeDescriptionCount = vertex_input.attribute_count;
	vertex_input_info.pVertexAttributeDescriptions    = input_attr;

	vk::PipelineInputAssemblyStateCreateInfo input_assembly {};
	input_assembly.topology = static_params.topology;
	input_assembly.primitiveRestartEnable =
	    static_params.primitive_restart_enable ? VK_TRUE : VK_FALSE;

	vk::PipelineViewportDepthClipControlCreateInfoEXT depth_clip_control {};
	depth_clip_control.negativeOneToOne = (static_params.negative_one_to_one ? VK_TRUE : VK_FALSE);

	vk::PipelineViewportStateCreateInfo viewport_state {};
	viewport_state.pNext = &depth_clip_control;

	vk::PipelineRasterizationDepthClipStateCreateInfoEXT clip_ext {};
	clip_ext.depthClipEnable = static_params.depth_clip_enable ? VK_TRUE : VK_FALSE;

	vk::PipelineRasterizationStateCreateInfo rasterizer {};
#if !defined(__APPLE__)
	rasterizer.depthClampEnable = VK_TRUE;
	rasterizer.pNext = &clip_ext;
#endif
	vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT provoking_vertex {};
	EXIT_NOT_IMPLEMENTED(static_params.provoking_vtx_last &&
	                     !graphics.provoking_vertex_last_enabled);
	if (graphics.provoking_vertex_last_enabled) {
		provoking_vertex.provokingVertexMode = static_params.provoking_vtx_last
		    ? vk::ProvokingVertexModeEXT::eLastVertex : vk::ProvokingVertexModeEXT::eFirstVertex;
		provoking_vertex.pNext = rasterizer.pNext;
		rasterizer.pNext = &provoking_vertex;
	}
	rasterizer.polygonMode = static_params.polygon_mode;

	vk::PipelineMultisampleStateCreateInfo multisampling {};
	multisampling.sampleShadingEnable  = static_params.sample_shading_enable ? VK_TRUE : VK_FALSE;
	multisampling.rasterizationSamples = vulkan_sample_count(static_params.samples);
	multisampling.minSampleShading     = 1.0f;
	multisampling.alphaToCoverageEnable =
	    static_params.alpha_to_coverage_enable ? VK_TRUE : VK_FALSE;

	vk::PipelineColorBlendAttachmentState color_blend_attachment[RENDER_COLOR_ATTACHMENTS_MAX] = {};
	for (uint32_t i = 0; i < rendering.color_count; i++) {
		EXIT_NOT_IMPLEMENTED((static_params.color_mask[i] & ~0x0fu) != 0);
		color_blend_attachment[i].colorWriteMask =
		    vk::ColorComponentFlags {static_params.color_mask[i]};
		color_blend_attachment[i].blendEnable = static_params.blend_enable[i] ? VK_TRUE : VK_FALSE;
		color_blend_attachment[i].srcColorBlendFactor =
		    GetBlendFactor(static_params.color_srcblend[i]);
		color_blend_attachment[i].dstColorBlendFactor =
		    GetBlendFactor(static_params.color_destblend[i]);
		color_blend_attachment[i].colorBlendOp = GetBlendOp(static_params.color_comb_fcn[i]);
		color_blend_attachment[i].srcAlphaBlendFactor =
		    (static_params.separate_alpha_blend[i]
		         ? GetBlendFactor(static_params.alpha_srcblend[i])
		         : color_blend_attachment[i].srcColorBlendFactor);
		color_blend_attachment[i].dstAlphaBlendFactor =
		    (static_params.separate_alpha_blend[i]
		         ? GetBlendFactor(static_params.alpha_destblend[i])
		         : color_blend_attachment[i].dstColorBlendFactor);
		color_blend_attachment[i].alphaBlendOp =
		    (static_params.separate_alpha_blend[i] ? GetBlendOp(static_params.alpha_comb_fcn[i])
		                                           : color_blend_attachment[i].colorBlendOp);
	}

	vk::PipelineColorBlendStateCreateInfo color_blending {};
	color_blending.attachmentCount = rendering.color_count;
	color_blending.pAttachments    = color_blend_attachment;

	std::vector<vk::DescriptorSetLayoutBinding> descriptor_bindings;
	pipeline.push_stages = vk::ShaderStageFlagBits::eFragment;
	if (task_module) {
		pipeline.push_stages |= vk::ShaderStageFlagBits::eTaskEXT;
	}
	for (const auto* stage: stages) {
		if (stage != nullptr) {
			const auto native_stage = NativeShaderStage(stage->info.stage);
			AddLayoutBindings(descriptor_bindings, stage->info, native_stage, pipeline.native_bindings);
			pipeline.uses_image_heap |= stage->info.info.uses_image_heap;
			pipeline.push_stages |= native_stage;
			pipeline.translated_push |= stage->translated;
		}
	}
	CreateLayouts(graphics, pipeline, descriptor_bindings);

	vk::PipelineDepthStencilStateCreateInfo depth_stencil_info {};

	std::vector<vk::DynamicState> dynamic_states {
	    vk::DynamicState::eViewportWithCount,
	    vk::DynamicState::eScissorWithCount,
	    vk::DynamicState::eLineWidth,
	    vk::DynamicState::eCullMode,
	    vk::DynamicState::eFrontFace,
	    vk::DynamicState::eDepthTestEnable,
	    vk::DynamicState::eDepthWriteEnable,
	    vk::DynamicState::eDepthCompareOp,
	    vk::DynamicState::eDepthBiasEnable,
	    vk::DynamicState::eDepthBias,
	    vk::DynamicState::eStencilTestEnable,
	    vk::DynamicState::eStencilOp,
	    vk::DynamicState::eStencilCompareMask,
	    vk::DynamicState::eStencilReference,
	    vk::DynamicState::eStencilWriteMask,
	    vk::DynamicState::eBlendConstants,
	};
#if !defined(__APPLE__)
	dynamic_states.push_back(vk::DynamicState::eDepthBoundsTestEnable);
	dynamic_states.push_back(vk::DynamicState::eDepthBounds);
#endif
	if (graphics.attachment_feedback_loop_enabled) {
		dynamic_states.push_back(vk::DynamicState::eAttachmentFeedbackLoopEnableEXT);
	}

	vk::PipelineDynamicStateCreateInfo dynamic_state {};
	dynamic_state.dynamicStateCount = static_cast<uint32_t>(dynamic_states.size());
	dynamic_state.pDynamicStates    = dynamic_states.data();

	vk::GraphicsPipelineCreateInfo  pipeline_info {};
	vk::PipelineRenderingCreateInfo rendering_info {};
	rendering_info.colorAttachmentCount    = rendering.color_count;
	rendering_info.pColorAttachmentFormats = rendering.color_formats.data();
	rendering_info.depthAttachmentFormat   = rendering.depth_format;
	rendering_info.stencilAttachmentFormat = rendering.stencil_format;
	pipeline_info.pNext                    = &rendering_info;
	pipeline_info.stageCount               = shader_stage_count;
	pipeline_info.pStages                  = shader_stages;
	pipeline_info.pVertexInputState        = mesh ? nullptr : &vertex_input_info;
	pipeline_info.pInputAssemblyState      = mesh ? nullptr : &input_assembly;
	vk::PipelineTessellationStateCreateInfo tessellation_state {};
	tessellation_state.patchControlPoints = static_params.patch_control_points;
	pipeline_info.pTessellationState =
	    static_params.patch_control_points != 0 ? &tessellation_state : nullptr;
	pipeline_info.pViewportState      = &viewport_state;
	pipeline_info.pRasterizationState = &rasterizer;
	pipeline_info.pMultisampleState   = &multisampling;
	pipeline_info.pDepthStencilState  = (with_depth ? &depth_stencil_info : nullptr);
	pipeline_info.pColorBlendState    = &color_blending;
	pipeline_info.pDynamicState       = &dynamic_state;
	pipeline_info.layout              = pipeline.pipeline_layout;

	const auto hash = [&](size_t stage) {
		return stages[stage] != nullptr ? stages[stage]->info.shader_hash : uint64_t {0};
	};
	const auto name = [&](size_t stage, const char* stage_name) {
		return stages[stage] != nullptr ? stage_name : nullptr;
	};
	vk::Result result = vk::Result::eSuccess;
	{
		const ScopedDriverCreation creation(
		    {name(0, mesh ? "ms" : "vs"), name(1, "hs"), name(2, "ds"), name(3, "ps")},
		    {hash(0), hash(1), hash(2), hash(3)});
		result = graphics.device.createGraphicsPipelines(driver_cache, 1, &pipeline_info, nullptr,
		                                                 &pipeline.pipeline);
	}
	if (result != vk::Result::eSuccess) {
		EXIT("vkCreateGraphicsPipelines failed: %s, %s 0x%016" PRIx64 ", hs 0x%016" PRIx64
		     ", ds 0x%016" PRIx64 ", ps 0x%016" PRIx64 "\n",
		     vk::to_string(result).c_str(), mesh ? "ms" : "vs", hash(0), hash(1), hash(2), hash(3));
	}

	graphics.device.destroyShaderModule(tess_control_shader_module, nullptr);
	graphics.device.destroyShaderModule(tess_eval_shader_module, nullptr);
	graphics.device.destroyShaderModule(task_module, nullptr);
}

#endif

// KYTY_SHADER_DIAG=<hex hash>[,<hex hash>...]: driver statistics (registers, spills, shared memory, ...) of the
// compute pipelines of those shaders, logged once per pipeline ("[kyty-diag]"); needs
// VK_KHR_pipeline_executable_properties (enabled at device creation when the variable is set)
static bool ShaderDiagWanted(uint64_t hash) {
	static const std::vector<uint64_t> hashes = [] {
		std::vector<uint64_t> list;
		const char*           value = std::getenv("KYTY_SHADER_DIAG");
		for (const char* p = value; p != nullptr && *p != '\0';) {
			char*      end    = nullptr;
			const auto parsed = std::strtoull(p, &end, 16);
			if (end == p) break;
			list.push_back(parsed);
			p = *end == ',' ? end + 1 : end;
		}
		return list;
	}();
	return std::find(hashes.begin(), hashes.end(), hash) != hashes.end();
}

// KYTY_SHADER_DIAG: the SPIR-V of those shaders as <KYTY_SHADER_DIAG_DIR or _ShaderDiag>/<hash>-<kind>-<n>.spv
void DumpShaderDiagSpirv(uint64_t hash, std::span<const uint32_t> spirv, const char* kind) {
	if (spirv.empty() || !ShaderDiagWanted(hash)) {
		return;
	}
	static std::atomic<uint32_t> serial {0};
	const char*                  dir  = std::getenv("KYTY_SHADER_DIAG_DIR");
	const std::filesystem::path  base = dir != nullptr && *dir != '\0' ? dir : "_ShaderDiag";
	std::error_code              error;
	std::filesystem::create_directories(base, error);
	const auto path = base / fmt::format("{:016x}-{}-{}.spv", hash, kind, serial.fetch_add(1));
	if (FILE* file = std::fopen(path.string().c_str(), "wb"); file != nullptr) {
		std::fwrite(spirv.data(), sizeof(uint32_t), spirv.size(), file);
		std::fclose(file);
		Log::WriteToConsoleAndLog(fmt::format("[kyty-diag] cs 0x{:016x} SPIR-V ({} words) -> {}\n", hash, spirv.size(),
		                                      path.string()));
	}
}

static void LogPipelineStatistics(GraphicContext& graphics, vk::Pipeline pipeline, uint64_t hash, uint32_t wave_size,
                                  uint32_t spirv_words) {
	const vk::PipelineInfoKHR info {.pipeline = pipeline};
	uint32_t                  count = 0;
	if (graphics.device.getPipelineExecutablePropertiesKHR(&info, &count, nullptr) != vk::Result::eSuccess) {
		return;
	}
	std::vector<vk::PipelineExecutablePropertiesKHR> executables(count);
	(void)graphics.device.getPipelineExecutablePropertiesKHR(&info, &count, executables.data());
	for (uint32_t i = 0; i < count; i++) {
		const vk::PipelineExecutableInfoKHR executable {.pipeline = pipeline, .executableIndex = i};
		uint32_t                            stat_count = 0;
		(void)graphics.device.getPipelineExecutableStatisticsKHR(&executable, &stat_count, nullptr);
		std::vector<vk::PipelineExecutableStatisticKHR> stats(stat_count);
		(void)graphics.device.getPipelineExecutableStatisticsKHR(&executable, &stat_count, stats.data());
		std::string line = fmt::format("[kyty-diag] cs 0x{:016x} wave{} spirv_words={} executable {} \"{}\" subgroup {}:",
		                               hash, wave_size, spirv_words, i, executables[i].name.data(),
		                               executables[i].subgroupSize);
		for (const auto& stat: stats) {
			line += fmt::format(" {}=", stat.name.data());
			switch (stat.format) {
				case vk::PipelineExecutableStatisticFormatKHR::eBool32: line += stat.value.b32 ? "true" : "false"; break;
				case vk::PipelineExecutableStatisticFormatKHR::eInt64: line += std::to_string(stat.value.i64); break;
				case vk::PipelineExecutableStatisticFormatKHR::eUint64: line += std::to_string(stat.value.u64); break;
				case vk::PipelineExecutableStatisticFormatKHR::eFloat64: line += fmt::format("{:.3f}", stat.value.f64); break;
				default: line += "?"; break;
			}
		}
		Log::WriteToConsoleAndLog(line + "\n");
	}
}

// sr64-9f KYTY_COMPUTE_NO_OPT=1 | <hash>[,<hash>...] (SR64-work/e5/plog/computenoopt.py)
static bool ComputeNoOpt(uint64_t hash) {
	static const std::vector<uint64_t> hashes = [] {
		std::vector<uint64_t> list;
		const char*           value = std::getenv("KYTY_COMPUTE_NO_OPT");
		if (value == nullptr || value[0] == '\0') return list;
		if (value[0] == '1' && value[1] == '\0') {
			list.push_back(0);   // all
			return list;
		}
		while (*value != '\0') {
			char*      end = nullptr;
			const auto h   = std::strtoull(value, &end, 16);
			if (end == value) break;
			list.push_back(h);
			value = *end == ',' ? end + 1 : end;
		}
		return list;
	}();
	if (hashes.empty()) return false;
	return hashes.front() == 0 || std::find(hashes.begin(), hashes.end(), hash) != hashes.end();
}

vk::Result CreateComputePipeline(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                                 const ShaderModule& module, vk::PipelineCache driver_cache,
                                 bool lookup, std::chrono::nanoseconds* driver_time) {
	vk::PipelineShaderStageCreateInfo                     comp_shader_stage_info {};
	vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo comp_subgroup_size {};
	comp_shader_stage_info.stage  = vk::ShaderStageFlagBits::eCompute;
	comp_shader_stage_info.module = module.module;
	comp_shader_stage_info.pName  = "main";
	const auto wave_size = module.info.wave_size;
	if (graphics.compute_subgroup_size_control_enabled &&
	    wave_size >= graphics.min_subgroup_size && wave_size <= graphics.max_subgroup_size) {
		comp_subgroup_size.requiredSubgroupSize = wave_size;
		comp_shader_stage_info.pNext            = &comp_subgroup_size;
	}

	std::vector<vk::DescriptorSetLayoutBinding> descriptor_bindings;
	pipeline.native_bindings = module.info.table_mode;
	AddLayoutBindings(descriptor_bindings, module.info, vk::ShaderStageFlagBits::eCompute, module.info.table_mode);
	pipeline.uses_image_heap = module.info.info.uses_image_heap;
	pipeline.push_stages     = vk::ShaderStageFlagBits::eCompute;
	CreateLayouts(graphics, pipeline, descriptor_bindings);

	vk::ComputePipelineCreateInfo info {};
	if (module.info.info.uses_gds) {
		info.flags = vk::PipelineCreateFlagBits::eDispatchBase;
	}
	if (lookup) {
		info.flags |= vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired;
	}
	const bool no_opt = ComputeNoOpt(module.info.shader_hash);   // sr64-9f
	if (no_opt) {
		info.flags |= vk::PipelineCreateFlagBits::eDisableOptimization;
	}
	const bool diag = graphics.pipeline_executable_info_enabled && ShaderDiagWanted(module.info.shader_hash);
	if (diag) {
		info.flags |= vk::PipelineCreateFlagBits::eCaptureStatisticsKHR;
		// a cached pipeline has no statistics: compile it
		info.flags &= ~vk::PipelineCreateFlags(vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired);
		driver_cache = nullptr;
	}
	info.stage  = comp_shader_stage_info;
	info.layout = pipeline.pipeline_layout;

	using Clock = std::chrono::steady_clock;
	bool timing = driver_time != nullptr;
#if defined(ANYPS5_KYTY)
	static const auto log_ms = []() -> std::optional<int64_t> {
		const char* value = std::getenv("KYTY_PIPELINE_STALL_LOG_MS");
		if (value == nullptr) {
			return std::nullopt;
		}
		return std::strtoll(value, nullptr, 10);
	}();
	timing = timing || log_ms.has_value();
#endif
	Clock::time_point finished {};
	Clock::duration elapsed {};
	vk::Result result;
	{
		const ScopedDriverCreation creation({"cs", nullptr, nullptr, nullptr},
		                                    {module.info.shader_hash, 0, 0, 0});
		const auto started = timing ? Clock::now() : Clock::time_point {};
		result = graphics.device.createComputePipelines(driver_cache, 1, &info, nullptr, &pipeline.pipeline);
		if (timing) {
			finished = Clock::now();
			elapsed  = finished - started;
		}
	}
	if (driver_time != nullptr) {
		*driver_time = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed);
	}
	if (diag && result == vk::Result::eSuccess) {
		LogPipelineStatistics(graphics, pipeline.pipeline, module.info.shader_hash, module.info.wave_size,
		                      module.spirv_words);
	}
#if defined(ANYPS5_KYTY)
	if (log_ms && std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count() >= *log_ms) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "[kyty-gpl] compute-driver {:.6f} s 0x{:016x} module={} spirv_words={} mode={} result={} @{}\n",
		    std::chrono::duration<double>(elapsed).count(), module.info.shader_hash, module.id,
		    module.spirv_words, lookup ? (no_opt ? "lookup-no-opt" : "lookup") : (no_opt ? "create-no-opt" : "create"), vk::to_string(result),
		    finished.time_since_epoch().count()));
	}
#endif
	return result;
}

namespace {
// sr64-9f twostage.py: the background creation of full (inlined) compute pipelines and their hand-over
struct TwoStageJob {
	GraphicContext*    graphics;
	ShaderModule       module;
	vk::PipelineLayout layout;
	vk::Pipeline       fast;
	vk::PipelineCache  cache;
	double             fast_seconds;
};
struct TwoStage {
	std::mutex                                               mutex;
	std::condition_variable                                  wake;
	std::deque<TwoStageJob>                                  jobs;
	std::unordered_map<vk::Pipeline::CType, vk::Pipeline>    ready;   // fast -> full
	std::atomic<uint32_t>                                    ready_count {0};
	std::vector<std::pair<std::chrono::steady_clock::time_point, vk::Pipeline>> retired;
	GraphicContext*                                          graphics = nullptr;
	bool                                                     started  = false;
	vk::PipelineCache                                        persistent = nullptr;   // sr64-9f twostagepersist.py
	bool                                                     busy       = false;
	std::atomic<bool>                                        persist_dirty {false};
	static TwoStage& Get() {
		static auto* t = new TwoStage;   // never destroyed: the worker may outlive static destruction
		return *t;
	}
};

void TwoStageWorker() {
	auto& t = TwoStage::Get();
	for (;;) {
		TwoStageJob job;
		{
			std::unique_lock lock(t.mutex);
			t.wake.wait(lock, [&] { return !t.jobs.empty(); });
			job = std::move(t.jobs.front());
			t.jobs.pop_front();
		}
		vk::PipelineShaderStageCreateInfo                 stage {};
		vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup {};
		stage.stage  = vk::ShaderStageFlagBits::eCompute;
		stage.module = job.module.module;
		stage.pName  = "main";
		const auto wave_size = job.module.info.wave_size;
		if (job.graphics->compute_subgroup_size_control_enabled && wave_size >= job.graphics->min_subgroup_size &&
		    wave_size <= job.graphics->max_subgroup_size) {
			subgroup.requiredSubgroupSize = wave_size;
			stage.pNext                   = &subgroup;
		}
		vk::ComputePipelineCreateInfo info {};
		if (job.module.info.info.uses_gds) info.flags = vk::PipelineCreateFlagBits::eDispatchBase;
		info.stage  = stage;
		info.layout = job.layout;
		vk::Pipeline full = nullptr;
		const auto   t0   = std::chrono::steady_clock::now();
		// sr64-9f twostagepersist.py: into Kyty's persistent pipeline cache (saved to disk), so the next start's warm-up
		// lookup finds it; never the caller's cache, which may be a warm-up thread's (destroyed when the warm-up ends)
		vk::PipelineCache persist = nullptr;
		{
			std::lock_guard lock(t.mutex);
			persist = t.persistent;
			t.busy  = persist != nullptr;
		}
		const auto   result = job.graphics->device.createComputePipelines(persist, 1, &info, nullptr, &full);
		{
			std::lock_guard lock(t.mutex);
			t.busy = false;
		}
		if (persist != nullptr && result == vk::Result::eSuccess) {
			t.persist_dirty.store(true, std::memory_order_release);
		}
		const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		std::fprintf(stderr, "[kyty-two-stage] cs 0x%016llx: fast pipeline %.2f s, full pipeline %.2f s (%s)\n",
		             static_cast<unsigned long long>(job.module.info.shader_hash), job.fast_seconds, seconds,
		             vk::to_string(result).c_str());
		if (result != vk::Result::eSuccess || full == nullptr) continue;
		std::lock_guard lock(t.mutex);
		t.ready[static_cast<vk::Pipeline::CType>(job.fast)] = full;
		t.ready_count.fetch_add(1, std::memory_order_release);
	}
}

void QueueFullComputePipeline(GraphicContext& graphics, const ShaderModule& module, const PipelineCache::Pipeline& fast,
                              vk::PipelineCache cache, double fast_seconds) {
	auto&           t = TwoStage::Get();
	std::lock_guard lock(t.mutex);
	t.graphics = &graphics;
	if (!t.started) {
		t.started = true;
		std::thread(TwoStageWorker).detach();
	}
	t.jobs.push_back({&graphics, module, fast.pipeline_layout, fast.pipeline, cache, fast_seconds});
	t.wake.notify_one();
}
}

// sr64-9f twostage.py: on the execute thread, put a finished full pipeline in place of the fast one (same layout)
void TwoStageSwap(PipelineCache::Pipeline& pipeline, uint64_t hash) {
	auto& t = TwoStage::Get();
	if (t.ready_count.load(std::memory_order_acquire) == 0) return;
	std::lock_guard lock(t.mutex);
	const auto      now = std::chrono::steady_clock::now();
	for (auto it = t.retired.begin(); it != t.retired.end();) {   // fast pipelines 30 s after their swap
		if (now - it->first > std::chrono::seconds(30) && t.graphics != nullptr) {
			t.graphics->device.destroyPipeline(it->second, nullptr);
			it = t.retired.erase(it);
		} else {
			++it;
		}
	}
	const auto found = t.ready.find(static_cast<vk::Pipeline::CType>(pipeline.pipeline));
	if (found == t.ready.end()) return;
	t.retired.emplace_back(now, pipeline.pipeline);
	pipeline.pipeline = found->second;
	t.ready.erase(found);
	t.ready_count.fetch_sub(1, std::memory_order_release);
	std::fprintf(stderr, "[kyty-two-stage] cs 0x%016llx: full pipeline swapped in\n", static_cast<unsigned long long>(hash));
}

// sr64-9f twostagepersist.py
void TwoStageSetPersistentCache(vk::PipelineCache cache) {
	auto&           t = TwoStage::Get();
	std::lock_guard lock(t.mutex);
	t.persistent = cache;
}

bool TwoStageDropPersistentCache() {
	auto&           t = TwoStage::Get();
	std::lock_guard lock(t.mutex);
	t.persistent = nullptr;
	return t.busy;
}

bool TwoStageTakePersistDirty() {
	return TwoStage::Get().persist_dirty.exchange(false, std::memory_order_acq_rel);
}

void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const ShaderModule& module, vk::PipelineCache driver_cache) {
	if (const auto fast = FastShaderModuleFor(module.module); fast) {   // sr64-9f twostage.py
		if (FindComputePipeline(graphics, pipeline, module, driver_cache)) {   // the full pipeline is cached already
			return;
		}
		if (graphics.pipeline_cache_lookup_enabled) {   // sr64-9f twostagepersist.py: the driver's own disk cache
			const auto   t1    = std::chrono::steady_clock::now();
			const auto   probe = CreateComputePipeline(graphics, pipeline, module, nullptr, true);
			const double probe_seconds =
			    std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
			std::fprintf(stderr, "[kyty-two-stage] cs 0x%016llx: driver disk-cache probe %s in %.2f s\n",
			             static_cast<unsigned long long>(module.info.shader_hash), vk::to_string(probe).c_str(),
			             probe_seconds);
			if (probe == vk::Result::eSuccess && pipeline.pipeline != nullptr) {
				return;
			}
			graphics.device.destroyPipeline(pipeline.pipeline, nullptr);
			graphics.device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
			graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
			pipeline = {};
		}
		ShaderModule fast_module = module;
		fast_module.module       = fast;
		const auto t0            = std::chrono::steady_clock::now();
		if (CreateComputePipeline(graphics, pipeline, fast_module, driver_cache, false) == vk::Result::eSuccess &&
		    pipeline.pipeline != nullptr) {
			QueueFullComputePipeline(graphics, module, pipeline, driver_cache,
			                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
			return;
		}
	}
	const auto result = CreateComputePipeline(graphics, pipeline, module, driver_cache, false);
	if (result != vk::Result::eSuccess) {
		EXIT("vkCreateComputePipelines failed: %s, cs 0x%016" PRIx64 "\n", vk::to_string(result).c_str(),
		     module.info.shader_hash);
	}
}

bool FindComputePipeline(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                         const ShaderModule& module, vk::PipelineCache cache) {
	if (!graphics.pipeline_cache_lookup_enabled || cache == nullptr) {
		return false;
	}
	{   // sr64-9f twostageforce.py: KYTY_TWO_STAGE_FORCE=<hashes>: no warm-up lookup for these programs
		static const std::vector<uint64_t> forced = [] {
			std::vector<uint64_t> list;
			const char*           value = std::getenv("KYTY_TWO_STAGE_FORCE");
			while (value != nullptr && *value != '\0') {
				char*      end = nullptr;
				const auto h   = std::strtoull(value, &end, 16);
				if (end == value) break;
				list.push_back(h);
				value = *end == ',' ? end + 1 : end;
			}
			return list;
		}();
		if (std::find(forced.begin(), forced.end(), module.info.shader_hash) != forced.end()) {
			return false;
		}
	}
	if (CreateComputePipeline(graphics, pipeline, module, cache, true) == vk::Result::eSuccess &&
	    pipeline.pipeline != nullptr) {
		return true;
	}
	graphics.device.destroyPipeline(pipeline.pipeline, nullptr);
	graphics.device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
	graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
	pipeline = {};
	return false;
}

}
