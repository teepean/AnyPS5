// yotei/debug-markers (libprosperopkg-80, 2026-11-25): Kyty's plug-in path for translated graphics shaders.
// See graphicsTranslated.h for the switches and the files.
#include "graphics/host_gpu/renderer/pipeline/graphicsTranslated.h"

#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "kernel/memory.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"

#include <spirv-tools/libspirv.hpp>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace Libs::Graphics::GraphicsTranslated {

namespace {

namespace fs = std::filesystem;
using ShaderRecompiler::IR::DescriptorBindingKind;
using ShaderRecompiler::IR::StageInputKind;
using ShaderRecompiler::IR::StageOutputKind;

struct Settings {
	std::string           dump_dir;
	bool                  dump_all = false;
	std::vector<uint64_t> dump_hashes;
	std::string           translated_dir;
	bool                  pairs = false;
};

const Settings& Config() {
	static const Settings settings = [] {
		Settings s;
		if (const char* value = std::getenv("KYTY_GRAPHICS_DUMP"); value != nullptr && *value != '\0') {
			const std::string text(value);
			const auto        comma = text.find(',');
			s.dump_dir              = text.substr(0, comma);
			s.dump_all              = comma == std::string::npos;
			for (auto at = comma; at != std::string::npos;) {
				const auto next = text.find(',', at + 1);
				const auto item = text.substr(at + 1, next == std::string::npos ? std::string::npos : next - at - 1);
				if (item == "all") {
					s.dump_all = true;
				} else if (!item.empty()) {
					s.dump_hashes.push_back(std::strtoull(item.c_str(), nullptr, 16));
				}
				at = next;
			}
		}
		if (const char* value = std::getenv("KYTY_GRAPHICS_TRANSLATED"); value != nullptr && *value != '\0') {
			s.translated_dir = value;
		}
		if (const char* value = std::getenv("KYTY_GRAPHICS_PAIRS"); value != nullptr && *value != '\0' &&
		                                                            *value != '0') {
			s.pairs = true;
		}
		return s;
	}();
	return settings;
}

bool Wanted(uint64_t hash) {
	const auto& c = Config();
	return c.dump_all || std::ranges::find(c.dump_hashes, hash) != c.dump_hashes.end();
}

std::mutex                   g_mutex;
std::shared_mutex                                       g_reach_mutex;
std::unordered_map<uint64_t, std::vector<ReachNode>> g_reach;   // module id -> chains (never erased: stable pointers)
std::unordered_set<uint64_t> g_guest_dumped;
std::unordered_set<uint64_t> g_records_dumped;
bool                         g_dir_made = false;

fs::path DumpDir() {
	const auto dir = fs::path(Config().dump_dir) / "gdump";
	if (!g_dir_made) {
		std::error_code error;
		fs::create_directories(dir, error);
		g_dir_made = true;
	}
	return dir;
}

void WriteWords(const fs::path& path, std::span<const uint32_t> words) {
	std::ofstream out(path, std::ios::binary);
	out.write(reinterpret_cast<const char*>(words.data()), static_cast<std::streamsize>(words.size_bytes()));
}

std::string Name(ShaderType stage, uint64_t hash, uint64_t id) {
	return fmt::format("{}_{:016x}_{:016x}", ShaderRecompiler::StageName(stage), hash, id);
}

const char* InputKindName(StageInputKind kind) {
	switch (kind) {
		case StageInputKind::VertexIndex: return "VertexIndex";
		case StageInputKind::InvocationId: return "InvocationId";
		case StageInputKind::PrimitiveId: return "PrimitiveId";
		case StageInputKind::TessCoord: return "TessCoord";
		case StageInputKind::InstanceIndex: return "InstanceIndex";
		case StageInputKind::FragCoord: return "FragCoord";
		case StageInputKind::FrontFacing: return "FrontFacing";
		case StageInputKind::PackedAncillary: return "PackedAncillary";
		case StageInputKind::Layer: return "Layer";
		case StageInputKind::SampleId: return "SampleId";
		case StageInputKind::BaryCoordSmooth: return "BaryCoordSmooth";
		case StageInputKind::BaryCoordSmoothSample: return "BaryCoordSmoothSample";
		case StageInputKind::BaryCoordSmoothCentroid: return "BaryCoordSmoothCentroid";
		case StageInputKind::BaryCoordNoPerspective: return "BaryCoordNoPerspective";
		case StageInputKind::WorkgroupId: return "WorkgroupId";
		case StageInputKind::NumWorkgroups: return "NumWorkgroups";
		case StageInputKind::LocalInvocationId: return "LocalInvocationId";
		case StageInputKind::LocalInvocationIndex: return "LocalInvocationIndex";
		case StageInputKind::GlobalInvocationId: return "GlobalInvocationId";
		case StageInputKind::BaseVertex: return "BaseVertex";
		case StageInputKind::BaseInstance: return "BaseInstance";
		case StageInputKind::Parameter: return "Parameter";
	}
	return "?";
}

const char* OutputKindName(StageOutputKind kind) {
	switch (kind) {
		case StageOutputKind::Position: return "Position";
		case StageOutputKind::Parameter: return "Parameter";
		case StageOutputKind::Mrt: return "Mrt";
		case StageOutputKind::ObjectPrimitiveId: return "ObjectPrimitiveId";
		case StageOutputKind::Depth: return "Depth";
		case StageOutputKind::SampleMask: return "SampleMask";
		case StageOutputKind::PointSize: return "PointSize";
		case StageOutputKind::ClipDistance: return "ClipDistance";
		case StageOutputKind::CullDistance: return "CullDistance";
		case StageOutputKind::Layer: return "Layer";
		case StageOutputKind::ViewportIndex: return "ViewportIndex";
	}
	return "?";
}

std::string BindingKindName(uint32_t kind) {
	using K = DescriptorBindingKind;
	const auto k = static_cast<K>(kind);
	if (kind >= ShaderRecompiler::IR::FirstImageBinding && kind < static_cast<uint32_t>(K::Samplers)) {
		return fmt::format("image{}", kind - ShaderRecompiler::IR::FirstImageBinding);
	}
	switch (k) {
		case K::Buffers: return "Buffers";
		case K::Samplers: return "Samplers";
		case K::Gds: return "Gds";
		case K::BdaPagetable: return "BdaPagetable";
		case K::FaultBuffer: return "FaultBuffer";
		case K::FlattenedSrt: return "FlattenedSrt";
		case K::ShaderData: return "ShaderData";
		case K::SharedMemory: return "SharedMemory";
		case K::UniformBuffers: return "UniformBuffers";
		case K::MipStats: return "MipStats";
#if defined(ANYPS5_KYTY)
		case K::PackedTargets: return "PackedTargets";
#endif
		default: return fmt::format("kind{}", kind);
	}
}

int64_t Signed(uint32_t value) {
	return value == UINT32_MAX ? -1 : static_cast<int64_t>(value);
}

void WriteRecord(const ShaderModule& module, ShaderType stage, const ShaderVertexInputInfo* vertex,
                 const ShaderPixelInputInfo* pixel) {
	const auto& compiled = module.info;
	const auto& info     = compiled.info;
	const auto& bindings = compiled.bindings;
	const auto  hash     = compiled.shader_hash;
	std::string out;
	out += fmt::format("module stage {} hash {:016x} id {:016x} wave {} user_data_base {} table_mode {} push_data_start {} "
	                   "shader_data_dwords {} param_export_mask {:#x} has_address_writes {} spirv_words {} translated {}\n",
	                   ShaderRecompiler::StageName(stage), hash, module.id, compiled.wave_size, compiled.user_data_base,
	                   compiled.table_mode ? 1 : 0, Signed(bindings.push_data_start_dword), bindings.ShaderDataDwords(),
	                   compiled.param_export_mask, compiled.has_address_writes ? 1 : 0, module.spirv_words,
	                   module.translated ? 1 : 0);
	out += fmt::format("push_data user_data {} memory_offset {} memory_size {} mip_stats {}+{} strides {}+{} "
	                   "table_block {}+{} dispatch_thread {} ray_query {} flattened_srt_uniform {} index {}\n",
	                   info.user_data_registers.size(), bindings.memory_offset_dword, bindings.MemorySizeDword(),
	                   bindings.MipStatsDword(), bindings.mip_stats_count, bindings.StrideDword(), bindings.stride_count,
	                   bindings.TableBlockDword(), bindings.table_block_dwords, Signed(bindings.dispatch_thread_dword),
	                   Signed(bindings.ray_query_dword), bindings.flattened_srt_uniform ? 1 : 0,
	                   Signed(bindings.flattened_srt_uniform_index));
	for (auto mask = bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
		const auto kind = static_cast<uint32_t>(std::countr_zero(mask));
		out += fmt::format("binding set 0 binding {} kind {} count {}\n",
		                   ShaderRecompiler::IR::NativeBinding(stage, static_cast<DescriptorBindingKind>(kind)),
		                   BindingKindName(kind), bindings.descriptor_counts[kind]);
	}
	if (info.uses_image_heap) {
		out += fmt::format("binding set {} binding 0 kind ImageHeap\n", ShaderRecompiler::IR::ImageHeapSet);
	}
	out += fmt::format(
	    "flags uses_image_heap {} uses_device_address {} uses_dma {} dma_bounded {} uses_lds {} uses_gds {} "
	    "uses_flattened_srt {} coherent_buffers {} float16 {} float64 {} helper_invocation {} pixel_valid_mask {} "
	    "subgroup_ballot {} subgroup_shuffle {} subgroup_arithmetic {} relative_vgprs {}\n",
	    info.uses_image_heap ? 1 : 0, info.uses_device_address ? 1 : 0, info.uses_dma ? 1 : 0, info.dma_bounded ? 1 : 0,
	    info.uses_lds ? 1 : 0, info.uses_gds ? 1 : 0, info.uses_flattened_srt ? 1 : 0, info.coherent_buffers ? 1 : 0,
	    info.float16 ? 1 : 0, info.float64 ? 1 : 0, info.helper_invocation ? 1 : 0, info.pixel_valid_mask ? 1 : 0,
	    info.subgroup_ballot ? 1 : 0, info.subgroup_shuffle ? 1 : 0, info.subgroup_arithmetic ? 1 : 0,
	    info.relative_vgprs ? 1 : 0);
	std::vector<uint32_t> active;
	for (const auto& input: info.inputs) {
		if (input.kind == StageInputKind::Parameter) active.push_back(input.location);
	}
	for (size_t i = 0; i < info.inputs.size(); i++) {
		const auto& input = info.inputs[i];
		out += fmt::format("input {} kind {} location {} components {} per_vertex {} name {}", i,
		                   InputKindName(input.kind), input.location, input.component_count, input.per_vertex ? 1 : 0,
		                   input.debug_name.empty() ? "-" : input.debug_name);
		if (pixel != nullptr && input.kind == StageInputKind::Parameter) {
			out += fmt::format(" spirv_location {} flat {} custom {}",
			                   ShaderPixelParameterLocation(*pixel, active, input.location),
			                   ShaderPixelParameterIsFlat(*pixel, input.location) ? 1 : 0,
			                   ShaderPixelParameterIsCustom(*pixel, input.location) ? 1 : 0);
		}
		out += "\n";
	}
	for (size_t i = 0; i < info.outputs.size(); i++) {
		const auto& output = info.outputs[i];
		out += fmt::format("output {} kind {} index {} location {} name {}\n", i, OutputKindName(output.kind),
		                   output.index, output.location, output.debug_name.empty() ? "-" : output.debug_name);
	}
	out += "user_data_registers";
	for (const auto reg: info.user_data_registers) out += fmt::format(" {}", reg);
	out += "\n";
	for (size_t i = 0; i < info.buffers.size(); i++) {
		const auto& b = info.buffers[i];
		out += fmt::format("buffer {} pc {:#x} source {} descriptor_index {} uniform_index {} max_byte_extent {} "
		                   "stride {:#x} format {} swizzle {:#x} read {} written {} atomic {} formatted {} scalar {} "
		                   "live {} constant_only {} indirect_root {}\n",
		                   i, b.first_use_pc, b.source, Signed(b.descriptor_index), Signed(b.uniform_index),
		                   b.max_byte_extent, b.packed_stride, static_cast<uint32_t>(b.descriptor_format),
		                   b.descriptor_swizzle, b.read ? 1 : 0, b.written ? 1 : 0, b.atomic ? 1 : 0,
		                   b.formatted ? 1 : 0, b.scalar ? 1 : 0, b.live ? 1 : 0, b.constant_only ? 1 : 0,
		                   Signed(b.indirect_root));
	}
	// the image/sampler/pair lines of sr64-fa's compute .res, plus the Vulkan binding of the stage (set 0)
	for (size_t i = 0; i < info.images.size(); i++) {
		const auto& image   = info.images[i];
		const auto  binding = ShaderRecompiler::IR::DescriptorBindingForImage(image);
		out += fmt::format(
		    "image {} pc {:#x} class {} numeric {} dim {} cube {} depth {} mip {} mips {} binding {} element {} "
		    "conversion {} swizzle {:#x} srgb {} skip_degamma {} read {} written {} atomic {} atomic64 {} r128 {} "
		    "unfiltered_only {} sample_only {} heap {} table_capacity {} table_base {} vk_binding {} indirect_root {} "
		    "mapping_offset {} search_iterations {} table {} table_mapping_offset {} table_entry_mask {:#x} "
		    "indirect_resources {}\n",
		    i, image.first_use_pc, static_cast<uint32_t>(image.resource_class), static_cast<uint32_t>(image.numeric_class),
		    static_cast<uint32_t>(image.dimension), image.cube ? 1 : 0, image.depth_compare ? 1 : 0,
		    static_cast<uint32_t>(image.mip_mode), image.mip_count, binding ? static_cast<int>(*binding) : -1,
		    image.descriptor_index, static_cast<uint32_t>(image.conversion_format), image.shader_swizzle,
		    static_cast<uint32_t>(image.srgb_decode), image.skip_degamma ? 1 : 0, image.read ? 1 : 0,
		    image.written ? 1 : 0, image.atomic ? 1 : 0, image.atomic64 ? 1 : 0, image.r128 ? 1 : 0,
		    image.unfiltered_access_only ? 1 : 0, image.sample_access_only ? 1 : 0, image.heap ? 1 : 0,
		    image.table_capacity, Signed(image.table_descriptor_base),
		    binding ? static_cast<int64_t>(ShaderRecompiler::IR::NativeBinding(stage, *binding)) : -1,
		    Signed(image.indirect_root), image.indirect_mapping_offset, image.indirect_search_iterations,
		    Signed(image.table), image.table_mapping_offset, image.table_entry_mask,
		    fmt::format("{}", fmt::join(image.indirect_resources, ",")));
	}
	for (size_t i = 0; i < info.samplers.size(); i++) {
		const auto& sampler = info.samplers[i];
		out += fmt::format("sampler {} pc {:#x} depth {} point {} integer_border {} gather_lod {} indirect_root {}\n", i,
		                   sampler.first_use_pc, sampler.depth_compare ? 1 : 0, sampler.force_point_filtering ? 1 : 0,
		                   sampler.integer_border ? 1 : 0, sampler.gather_lod ? 1 : 0, Signed(sampler.indirect_root));
	}
	for (const auto& pair: info.sampled_pairs) {
		out += fmt::format("pair image {} sampler {} pc {:#x}\n", pair.image, pair.sampler, pair.first_use_pc);
	}
	if (vertex != nullptr) {
		for (size_t i = 0; i < module.vertex_formats.size(); i++) {
			out += fmt::format("vertex_format location {} format {}\n", i, vk::to_string(module.vertex_formats[i]));
		}
		out += "fetch_components";
		for (const auto c: info.vertex_fetch_components) out += fmt::format(" {}", static_cast<uint32_t>(c));
		out += fmt::format("\nfetch vertex_offset_sgpr {} instance_offset_sgpr {} attrib_reg {} buffer_reg {} resources {} "
		                   "buffers {} dynamic_fetch {} indirect_draw {} indirect_offsets vertex {} instance {}\n",
		                   info.vertex_offset_sgpr, info.instance_offset_sgpr, vertex->fetch_attrib_reg,
		                   vertex->fetch_buffer_reg, vertex->resources_num, vertex->buffers_num,
		                   vertex->has_dynamic_vertex_fetch ? 1 : 0, vertex->indirect_draw ? 1 : 0,
		                   static_cast<uint32_t>(vertex->indirect_offsets.vertex),
		                   static_cast<uint32_t>(vertex->indirect_offsets.instance));
		for (int i = 0; i < vertex->resources_num && i < ShaderVertexInputInfo::RES_MAX; i++) {
			const auto& r   = vertex->resources[i];
			const auto& dst = vertex->resources_dst[i];
			out += fmt::format("fetch_resource {} dst_vgpr {} count {} attr {} fetch_index {} buffer {} "
			                   "vsharp {:08x} {:08x} {:08x} {:08x}\n",
			                   i, dst.register_start, dst.registers_num, dst.attr_id, dst.fetch_index, dst.buffer_index,
			                   r.fields[0], r.fields[1], r.fields[2], r.fields[3]);
		}
		for (int i = 0; i < vertex->buffers_num && i < ShaderVertexInputInfo::RES_MAX; i++) {
			const auto& b = vertex->buffers[i];
			out += fmt::format("fetch_buffer {} addr {:#x} stride {} num_records {} fetch_index {}\n", i, b.addr,
			                   b.stride, b.num_records, b.fetch_index);
		}
		const auto& clip = vertex->clip_space;
		out += fmt::format("vertex logical_stage {} wave {} pa_cl_vs_out_cntl {:#x} user_clip_planes {:#x} "
		                   "clip_space {} scale {} {} offset {} {} half_extent {} {}\n",
		                   ShaderRecompiler::StageName(vertex->logical_stage), vertex->wave_size,
		                   vertex->pa_cl_vs_out_cntl, vertex->user_clip_planes, clip.enabled ? 1 : 0, clip.scale[0],
		                   clip.scale[1], clip.offset[0], clip.offset[1], clip.half_extent[0], clip.half_extent[1]);
		if (stage == ShaderType::Mesh) {
			const auto& m = vertex->mesh;
			out += fmt::format("mesh input_primitive {} output_primitive_size {} primitives_per_group {} "
			                   "vertices_per_group {} max_vertices {} max_primitives {} provoking_vertex {} fast_launch {} "
			                   "threads {} {} {} wave {} lds_dwords {}\n",
			                   m.input_primitive, m.output_primitive_size, m.primitives_per_group, m.vertices_per_group,
			                   m.max_vertices, m.max_primitives, m.provoking_vertex, m.fast_launch ? 1 : 0,
			                   m.threads_num[0], m.threads_num[1], m.threads_num[2], m.wave_size, m.lds_size_dwords);
		}
	}
	if (pixel != nullptr) {
		out += fmt::format(
		    "pixel input_num {} wave {} system_input_base {} custom_interpolation_mask {:#x} perspective_vgprs center {} "
		    "sample {} centroid {} pos {}{}{}{} front_face {} front_face_all_bits {} ancillary {} no_perspective {} "
		    "parameter_mode {} kill {} depth_export {} sample_mask_export {} sample_shading {} dual_source {} "
		    "object_primitive_id {} alpha_blend_source {} early_z {} target_shader_mask {:#x} packed_unorm {:#x} uint {:#x} "
		    "sint {:#x} round {:#x}\n",
		    pixel->input_num, pixel->wave_size, pixel->ps_system_input_base, pixel->custom_interpolation_mask,
		    Signed(pixel->ps_perspective_center_vgpr), Signed(pixel->ps_perspective_sample_vgpr),
		    Signed(pixel->ps_perspective_centroid_vgpr), pixel->ps_pos_x ? "x" : "", pixel->ps_pos_y ? "y" : "",
		    pixel->ps_pos_z ? "z" : "", pixel->ps_pos_w ? "w" : "", pixel->ps_front_face ? 1 : 0,
		    pixel->ps_front_face_all_bits ? 1 : 0, pixel->ps_ancillary ? 1 : 0, pixel->ps_no_perspective ? 1 : 0,
		    static_cast<uint32_t>(pixel->parameter_mode), pixel->ps_pixel_kill_enable ? 1 : 0,
		    pixel->ps_depth_export_enable ? 1 : 0, pixel->ps_sample_mask_export_enable ? 1 : 0,
		    pixel->ps_sample_shading ? 1 : 0, pixel->dual_source_blending ? 1 : 0, pixel->object_primitive_id ? 1 : 0,
		    static_cast<uint32_t>(pixel->alpha_blend_source), pixel->ps_early_z ? 1 : 0, pixel->target_shader_mask,
		    static_cast<uint32_t>(pixel->target_packed_unorm_mask), static_cast<uint32_t>(pixel->target_uint_mask),
		    static_cast<uint32_t>(pixel->target_sint_mask), static_cast<uint32_t>(pixel->target_round_mode));
		out += "target_output_mode";
		for (const auto m: pixel->target_output_mode) out += fmt::format(" {}", static_cast<uint32_t>(m));
		out += "\n";
		for (uint32_t i = 0; i < pixel->input_num && i < 32; i++) {
			out += fmt::format("interpolator {} {:#x}\n", i, pixel->interpolator_settings[i]);
		}
	}
	const auto    path = DumpDir() / (Name(stage, hash, module.id) + ".gres");
	std::ofstream file(path);
	file << out;
}

struct PairKey {
	uint64_t geometry_hash = 0, geometry_id = 0, pixel_hash = 0, pixel_id = 0;
	bool     operator==(const PairKey&) const = default;
};
struct PairKeyHash {
	size_t operator()(const PairKey& k) const {
		return static_cast<size_t>(k.geometry_id * 0x9e3779b97f4a7c15ull ^ k.pixel_id ^ (k.pixel_hash << 1u));
	}
};
struct PairCounts {
	char     geometry_stage[4] {};
	uint64_t draws = 0;
};
std::unordered_map<PairKey, PairCounts, PairKeyHash> g_pairs;
uint64_t                                             g_pair_draws = 0;
std::chrono::steady_clock::time_point                g_pairs_since;

void PrintPairs(std::chrono::steady_clock::time_point now) {
	const double seconds = std::chrono::duration<double>(now - g_pairs_since).count();
	std::vector<std::pair<PairKey, PairCounts>> ranked(g_pairs.begin(), g_pairs.end());
	std::ranges::sort(ranked, [](const auto& a, const auto& b) { return a.second.draws > b.second.draws; });
	std::unordered_map<uint64_t, uint64_t> by_pixel_hash;
	std::unordered_map<uint64_t, uint64_t> by_geometry_hash;
	for (const auto& [key, counts]: g_pairs) {
		by_pixel_hash[key.pixel_hash] += counts.draws;
		by_geometry_hash[key.geometry_hash] += counts.draws;
	}
	std::printf("[kyty-gpairs] %.1f s: %llu draws (%.0f/s), %zu module pairs, %zu geometry and %zu pixel programs\n",
	            seconds, static_cast<unsigned long long>(g_pair_draws), static_cast<double>(g_pair_draws) / seconds,
	            ranked.size(), by_geometry_hash.size(), by_pixel_hash.size());
	uint64_t shown = 0;
	for (size_t i = 0; i < ranked.size() && i < 40; i++) {
		const auto& [key, counts] = ranked[i];
		shown += counts.draws;
		std::printf("[kyty-gpairs]   %6.1f/s %5.1f %%  %s %016llx id %016llx  PS %016llx id %016llx\n",
		            static_cast<double>(counts.draws) / seconds,
		            100.0 * static_cast<double>(counts.draws) / static_cast<double>(g_pair_draws), counts.geometry_stage,
		            static_cast<unsigned long long>(key.geometry_hash), static_cast<unsigned long long>(key.geometry_id),
		            static_cast<unsigned long long>(key.pixel_hash), static_cast<unsigned long long>(key.pixel_id));
	}
	std::printf("[kyty-gpairs]   top 40 pairs: %.1f %% of the draws\n",
	            100.0 * static_cast<double>(shown) / static_cast<double>(std::max<uint64_t>(g_pair_draws, 1)));
	std::fflush(stdout);
	g_pairs.clear();
	g_pair_draws  = 0;
	g_pairs_since = now;
}

} // namespace

bool DumpOn() {
	static const bool on = !Config().dump_dir.empty();
	return on;
}

bool TranslatedOn() {
	static const bool on = !Config().translated_dir.empty();
	return on;
}

bool PairsOn() {
	static const bool on = Config().pairs;
	return on;
}

bool DrawHooksOn() {
	static const bool on = DumpOn() || PairsOn() || TranslatedOn();
	return on;
}

uint32_t PushConstantSize() {
	return TranslatedOn() ? 256u : ShaderRecompiler::IR::NativePushConstantSize;
}

bool IsGraphicsStage(ShaderType stage) {
	switch (stage) {
		case ShaderType::Vertex:
		case ShaderType::Pixel:
		case ShaderType::Mesh:
		case ShaderType::Local:
		case ShaderType::TessellationControl:
		case ShaderType::TessellationEvaluation: return true;
		default: return false;
	}
}

void NoteGuest(ShaderType stage, uint64_t hash, std::span<const uint32_t> code, std::span<const uint32_t> user_data) {
	if (!DumpOn() || !IsGraphicsStage(stage) || !Wanted(hash)) {
		return;
	}
	std::lock_guard lock(g_mutex);
	if (!g_guest_dumped.insert(hash).second) {
		return;
	}
	const auto base = DumpDir() / fmt::format("{}_{:016x}", ShaderRecompiler::StageName(stage), hash);
	WriteWords(fs::path(base.string() + ".code"), code);
	std::ofstream text(base.string() + ".txt");
	text << fmt::format("hash {:016x}\nstage {}\ncode_dwords {}\nuser_count {}\nuser", hash,
	                    ShaderRecompiler::StageName(stage), code.size(), user_data.size());
	for (const auto value: user_data) text << fmt::format(" {:08x}", value);
	text << "\n";
}

std::vector<uint32_t> NoteModule(ShaderType stage, uint64_t hash, uint64_t id, std::span<const uint32_t> spirv) {
	if (!IsGraphicsStage(stage) || (!DumpOn() && !TranslatedOn())) {
		return {};
	}
	const auto name = Name(stage, hash, id);
	if (DumpOn() && Wanted(hash)) {
		std::lock_guard lock(g_mutex);
		const auto      path = DumpDir() / (name + ".spv");
		std::error_code error;
		if (!fs::exists(path, error)) {
			WriteWords(path, spirv);
		}
	}
	if (!TranslatedOn()) {
		return {};
	}
	const auto      path = fs::path(Config().translated_dir) / (name + ".spv");
	std::error_code error;
	if (!fs::exists(path, error)) {
		return {};
	}
	std::ifstream         in(path, std::ios::binary | std::ios::ate);
	const auto            bytes = static_cast<size_t>(in.tellg());
	std::vector<uint32_t> words(bytes / sizeof(uint32_t));
	in.seekg(0);
	in.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(words.size() * sizeof(uint32_t)));
	if (words.size() < 5 || words[0] != 0x07230203u || bytes % sizeof(uint32_t) != 0) {
		std::printf("[kyty-gtrans] %s: %s is not SPIR-V, Kyty's module stays\n", name.c_str(), path.string().c_str());
		return {};
	}
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          messages;
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*, const spv_position_t& position,
	                                     const char* message) {
		messages += fmt::format("  word {}: {}\n", static_cast<uint64_t>(position.index), message);
	});
	spvtools::ValidatorOptions options;
	options.SetAllowOffsetTextureOperand(true);
	if (!tools.Validate(words.data(), words.size(), options)) {
		std::printf("[kyty-gtrans] %s: translated SPIR-V fails validation, Kyty's module stays:\n%s", name.c_str(),
		            messages.c_str());
		std::fflush(stdout);
		return {};
	}
	std::vector<ReachNode> reach;
	if (std::ifstream file(fs::path(Config().translated_dir) / (name + ".reach")); file) {
		std::string kind;
		ReachNode   node;
		while (file >> kind >> node.a >> node.offset >> node.extent) {
			node.user   = kind == "user";
			node.vsharp = kind == "vsharp";
			reach.push_back(node);
		}
	}
	std::printf("[kyty-gtrans] %s: translated SPIR-V (%zu words) replaces Kyty's (%zu words), %zu reach nodes\n",
	            name.c_str(), words.size(), spirv.size(), reach.size());
	if (!reach.empty()) {
		std::unique_lock lock(g_reach_mutex);
		g_reach[id]                    = reach;
		g_reach[id ^ PlainModuleIdXor] = std::move(reach);
	}
	std::fflush(stdout);
	return words;
}

void NoteDraw(std::span<const ShaderVertexInputInfo> vertex, const ShaderPixelInputInfo* pixel) {
	const ShaderModule* geometry = vertex.empty() ? nullptr : vertex.back().stage.module;
	const ShaderModule* ps       = pixel != nullptr ? pixel->stage.module : nullptr;
	if (DumpOn()) {
		for (const auto& stage: vertex) {
			const auto* module = stage.stage.module;
			if (module == nullptr || !Wanted(module->info.shader_hash)) continue;
			std::lock_guard lock(g_mutex);
			if (g_records_dumped.insert(module->id).second) {
				WriteRecord(*module, module->info.stage, &stage, nullptr);
			}
		}
		if (ps != nullptr && Wanted(ps->info.shader_hash)) {
			std::lock_guard lock(g_mutex);
			if (g_records_dumped.insert(ps->id).second) {
				WriteRecord(*ps, ShaderType::Pixel, nullptr, pixel);
			}
		}
	}
	if (PairsOn()) {
		std::lock_guard lock(g_mutex);
		const auto      now = std::chrono::steady_clock::now();
		if (g_pair_draws == 0 && g_pairs.empty()) {
			g_pairs_since = g_pairs_since.time_since_epoch().count() == 0 ? now : g_pairs_since;
		}
		const PairKey key {geometry != nullptr ? geometry->info.shader_hash : 0, geometry != nullptr ? geometry->id : 0,
		                   ps != nullptr ? ps->info.shader_hash : 0, ps != nullptr ? ps->id : 0};
		auto& counts = g_pairs[key];
		if (counts.draws == 0 && geometry != nullptr) {
			std::snprintf(counts.geometry_stage, sizeof(counts.geometry_stage), "%s",
			              ShaderRecompiler::StageName(geometry->info.stage));
		}
		counts.draws++;
		g_pair_draws++;
		if (now - g_pairs_since >= std::chrono::seconds(10)) {
			PrintPairs(now);
		}
	}
}


const std::vector<ReachNode>* Reach(uint64_t id) {
	std::shared_lock lock(g_reach_mutex);
	const auto       found = g_reach.find(id);
	return found != g_reach.end() ? &found->second : nullptr;
}

uint64_t ScalarSnapshot(BufferCache& cache, const std::vector<ReachNode>& reach, std::span<const uint32_t> user_sgprs) {
	// sr64-fa's TranslatedShaders::Snapshot (translatedShaders.cpp) for a graphics stage
	struct ScalarRange {   // prelude.py ScalarRange
		uint64_t lo;
		uint64_t dev;
		uint32_t size;
		uint32_t pad0;
		uint64_t pad1;
	};
	static_assert(sizeof(ScalarRange) == 32);
	constexpr size_t   MaxScalarNodes   = 32;
	constexpr uint64_t SnapshotMaxBytes = 4096;
	// per-thread scratch: no allocations per draw (this runs for every translated draw)
	thread_local std::vector<uint64_t>    value;
	thread_local std::vector<uint8_t>     data;
	thread_local std::vector<ScalarRange> ranges;
	thread_local std::vector<uint8_t>     table;
	value.assign(reach.size(), 0);
	data.clear();
	ranges.assign(std::min(reach.size(), MaxScalarNodes), ScalarRange {});
	bool any = false;
	for (size_t i = 0; i < reach.size(); i++) {
		const auto& node = reach[i];
		uint64_t    lo = 0, size = 0;
		if (node.user) {
			if (node.a + 1 < user_sgprs.size()) {
				value[i] = (uint64_t {user_sgprs[node.a + 1]} << 32u | user_sgprs[node.a]) & 0xffffffffffffull;
			}
			lo   = value[i];
			size = node.extent;
		} else if (node.a < i && value[node.a] != 0) {
			if (node.vsharp) {
				uint32_t v[4] {};
				if (LibKernel::Memory::TryReadGpuCleanBacking(value[node.a] + node.offset, v, sizeof(v))) {
					const uint32_t stride = (v[1] >> 16u) & 0x3fffu;
					lo   = (uint64_t {v[1] & 0xffffu} << 32u) | v[0];
					size = std::min<uint64_t>(stride != 0 ? uint64_t {stride} * v[2] : v[2], 65536);
				}
			} else {
				uint64_t loaded = 0;
				if (LibKernel::Memory::TryReadGpuCleanBacking(value[node.a] + node.offset, &loaded, sizeof(loaded))) {
					value[i] = loaded & 0xffffffffffffull;
				}
				lo   = value[i];
				size = node.extent;
			}
		}
		if (lo == 0 || size == 0) continue;
		// a pointer that is not a valid guest range at this draw (an unused node, a masked index): nothing to snapshot,
		// the translation's own reads go through the page table (and fault)
		if (!GuestRange {lo, size}.Valid()) continue;
		// wholly in one of Kyty's buffers and not modified by the CPU since: the page table reads it as it is (no copy)
		const bool resident = cache.IsRangeResident(lo, size);
		if (resident && !cache.IsRegionCpuModified(lo, size)) continue;
		if (size > SnapshotMaxBytes) {
			if (resident || cache.IsRegionRegistered(lo, size)) (void)cache.PrepareDeviceAddressRead(lo, size);
			continue;
		}
		if (i >= ranges.size()) continue;
		const auto at = (data.size() + 15u) & ~uint64_t {15};
		data.resize(at + size);
		if (LibKernel::Memory::TryReadGpuCleanBacking(lo, data.data() + at, size)) {
			ranges[i] = {.lo = lo, .dev = at, .size = static_cast<uint32_t>(size), .pad0 = 0, .pad1 = 0};
			any       = true;
		} else {
			data.resize(at);
		}
	}
	if (!any) return 0;
	const auto base = cache.TableUpload(data.data(), data.size());
	table.assign(16 + ranges.size() * sizeof(ScalarRange), 0);
	const auto           count = static_cast<uint32_t>(ranges.size());
	std::memcpy(table.data(), &count, sizeof(count));
	for (auto& range: ranges) {
		if (range.size != 0) range.dev += base;
	}
	std::memcpy(table.data() + 16, ranges.data(), ranges.size() * sizeof(ScalarRange));
	return cache.TableUpload(table.data(), table.size());
}

} // namespace Libs::Graphics::GraphicsTranslated
