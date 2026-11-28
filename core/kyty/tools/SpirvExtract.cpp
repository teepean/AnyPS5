#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineStoreFormat.h"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <tuple>

namespace {

using namespace Libs::Graphics;
using namespace ShaderStoreFormat;
using ShaderRecompiler::IR::IoAll;
using ShaderRecompiler::IR::Reader;
using ShaderRecompiler::IR::Writer;

constexpr size_t MaxRecordBytes = 64 * 1024 * 1024;
constexpr std::array Stages{"unknown", "vertex", "pixel", "compute", "mesh", "local",
                            "tessellation-control", "tessellation-evaluation"};


bool IsSpirv(std::span<const uint32_t> words) {
	return words.size() >= 5 && words.front() == 0x07230203 && words[3] != 0 && words[4] == 0;
}

template <class T> bool Read(std::istream& input, std::span<T> bytes) {
	return bool(input.read(reinterpret_cast<char*>(bytes.data()), bytes.size_bytes()));
}

bool ReadStoreHeader(std::istream& input) {
	uint64_t stamp = 0;
	ShaderRecompiler::Spirv::Profile profile;
	uint32_t max_shared_memory = 0;
	Writer layout;
	IoStoreHeader(layout, stamp, profile, max_shared_memory);
	if (!Read(input, std::span(layout.bytes))) return false;
	Reader reader{layout.bytes};
	IoStoreHeader(reader, stamp, profile, max_shared_memory);
	const bool current = reader.ok && stamp != 0 && max_shared_memory != 0;
	const auto has_frame_at = [&](size_t offset) {
		uint32_t magic = 0;
		input.clear();
		input.seekg(offset + sizeof(Frame));
		return Read(input, std::span(&magic, 1)) && magic == ZSTD_MAGICNUMBER;
	};
	const size_t current_size = layout.bytes.size();
	const size_t legacy_size = current_size + sizeof(bool);
	if ((!current || !has_frame_at(current_size)) && has_frame_at(legacy_size)) {
		std::vector<uint8_t> bytes(legacy_size);
		input.clear();
		input.seekg(0);
		bool wave_split = false;
		if (Read(input, std::span(bytes))) {
			Reader legacy{bytes};
			IoAll(legacy, stamp, profile.maintenance8, profile.native_float_min_max, profile.device_clock_period_ps,
			      profile.robust_buffer_access, profile.r8_srgb_views, profile.r8g8_srgb_views, profile.relaxed_float,
			      wave_split, profile.ray_query, profile.lds_lane_sync, max_shared_memory);
			if (legacy.ok && legacy.bytes.empty() && stamp != 0 && max_shared_memory != 0) {
				input.seekg(legacy_size);
				return bool(input);
			}
		}
	}
	input.clear();
	input.seekg(current_size);
	return current && bool(input);
}


struct Wanted {
	std::set<uint64_t> hashes;
	bool all = false;
	std::filesystem::path out;
	size_t written = 0;
};

void WriteSpirv(const std::filesystem::path& path, std::span<const uint32_t> words) {
	std::ofstream output(path, std::ios::binary);
	output.write(reinterpret_cast<const char*>(words.data()), static_cast<std::streamsize>(words.size_bytes()));
}

bool ExtractModule(std::span<const uint8_t> raw, Wanted& wanted, std::optional<bool>& shader_info_layout) {
	Reader reader{raw};
	Record type{};
	IoAll(reader, type);
	if (!reader.ok) return false;
	switch (type) {
		case Record::GraphicsPipeline:
			return reader.bytes.size() == sizeof(GraphicsPipelineKey);
		case Record::TessellationLayout: {
			uint64_t key = 0;
			ShaderTessellationInputInfo layout;
			if (reader.bytes.size() == sizeof(key) + 9 * sizeof(uint32_t)) return true;
			IoAll(reader, key, layout);
			return reader.ok && reader.bytes.empty();
		}
		case Record::Module: break;
		default: return false;
	}
	const auto decode = [&](bool has_relative_vgprs) {
		Reader module_reader{.bytes = reader.bytes, .allocation_budget = MaxRecordBytes,
		                     .shader_info_has_relative_vgprs = has_relative_vgprs};
		ShaderStoreFormat::Key key;
		ShaderModule module;
		std::vector<uint8_t> resource_plan;
		std::vector<uint32_t> spirv;
		std::vector<uint32_t> plain_spirv;
		IoStoreModule(module_reader, key, module, resource_plan, spirv, plain_spirv);
		if (!module_reader.ok || !module_reader.bytes.empty() || key.stage == ShaderType::Unknown ||
		    static_cast<size_t>(key.stage) >= Stages.size() || !IsSpirv(spirv) ||
		    (!plain_spirv.empty() && !IsSpirv(plain_spirv))) {
			return false;
		}
		if (wanted.all || wanted.hashes.count(key.hash) != 0) {
			char name[96];
			std::snprintf(name, sizeof(name), "%016llx-%s-%016llx", static_cast<unsigned long long>(key.hash),
			              Stages[static_cast<size_t>(key.stage)], static_cast<unsigned long long>(module.id));
			WriteSpirv(wanted.out / (std::string(name) + ".spv"), spirv);
			if (!plain_spirv.empty()) WriteSpirv(wanted.out / (std::string(name) + "-plain.spv"), plain_spirv);
			std::cout << name << " words=" << spirv.size() << " plain_words=" << plain_spirv.size() << '\n';
			wanted.written++;
		}
		return true;
	};
	if (shader_info_layout.has_value()) return decode(*shader_info_layout);
	for (const bool has_relative_vgprs: {true, false}) {
		if (decode(has_relative_vgprs)) {
			shader_info_layout = has_relative_vgprs;
			return true;
		}
	}
	return false;
}

bool ReadStore(const std::filesystem::path& path, Wanted& wanted) {
	std::ifstream input(path, std::ios::binary);
	if (!ReadStoreHeader(input)) {
		std::cerr << "Invalid or unreadable Kyty shader store header\n";
		return false;
	}
	std::vector<uint8_t> compressed;
	std::vector<uint8_t> raw;
	std::optional<bool> shader_info_layout;
	size_t bad = 0;
	for (size_t index = 1; input.peek() != std::char_traits<char>::eof(); ++index) {
		Frame frame;
		if (!Read(input, std::span(&frame, 1)) || frame.raw_size > MaxRecordBytes ||
		    frame.compressed_size > ZSTD_compressBound(MaxRecordBytes)) {
			std::cerr << "Invalid Kyty shader store frame " << index << '\n';
			return false;
		}
		compressed.resize(frame.compressed_size);
		if (!Read(input, std::span(compressed))) {
			std::cerr << "Truncated Kyty shader store record " << index << '\n';
			return false;
		}
		if (!DecodeShaderStoreFrame(frame, compressed, raw) || !ExtractModule(raw, wanted, shader_info_layout)) {
			bad++;
		}
	}
	if (bad != 0) std::cerr << bad << " records could not be decoded (skipped)\n";
	return true;
}

int Run(int argc, char** argv) {
	if (argc < 4) {
		std::cerr << "usage: kyty_spirv_extract <shader-store.shaders> <out-dir> <hash|all> [hash ...]\n";
		return 64;
	}
	Wanted wanted;
	wanted.out = argv[2];
	std::filesystem::create_directories(wanted.out);
	for (int i = 3; i < argc; ++i) {
		if (std::string(argv[i]) == "all") wanted.all = true;
		else wanted.hashes.insert(std::stoull(argv[i], nullptr, 16));
	}
	if (!ReadStore(argv[1], wanted)) return 2;
	std::cerr << wanted.written << " modules written\n";
	return wanted.written != 0 ? 0 : 1;
}

}

int main(int argc, char** argv) {
	try {
		return Run(argc, argv);
	} catch (const std::exception& e) {
		std::cerr << "error: " << e.what() << '\n';
		return 2;
	}
}
