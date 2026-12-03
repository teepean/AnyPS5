#include "graphics/host_gpu/renderer/translatedShaders.h"

#include "common/logging/log.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/shader.h"
#include "graphics/shader/shaderBindings.h"
#include "kernel/memory.h"

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#include <fcntl.h>
#include <unistd.h>

namespace Libs::Graphics {

namespace {

constexpr uint64_t MinRegion     = uint64_t {4} << 20u;
constexpr uint32_t ResultBytes   = 64;
constexpr uint32_t CompareGroups = 1024;
constexpr uint32_t VerifiedAfter = 8;
constexpr uint64_t SnapshotMaxBytes = 4096;   // larger scalar ranges are read through the page table
constexpr size_t   MaxScalarNodes   = 32;     // ScalarTable entries (one per reach node; prelude.py sxlate)

// push constants of translated programs (shader-sr prelude.py, "Push"), 112 of the 128 bytes of Kyty's layouts
struct TranslatedPush {
	uint64_t pages;
	uint64_t faults;
	uint64_t user_table;
	uint64_t counters;
	uint64_t wg_map;
	uint64_t scalars;
	uint32_t use_words;
	uint32_t user_count;
	uint32_t tgid_mask;
	uint32_t debug;
	uint32_t user[16];
};
static_assert(sizeof(TranslatedPush) == 128);

// push constants of compare.spv (shader-sr compare.comp)
struct ComparePush {
	uint64_t a;
	uint64_t b;
	uint64_t s;
	uint64_t result;
	uint32_t count;
	uint32_t mode;
};
static_assert(sizeof(ComparePush) == 40);

const char* Dir() {
	static const char* dir = std::getenv("KYTY_TRANSLATED_DIR");
	return dir != nullptr && dir[0] != '\0' ? dir : nullptr;
}

bool WitnessEnabled() {
	static const bool witness = std::getenv("KYTY_TRANSLATED_WITNESS") != nullptr;
	return witness;
}

uint32_t CheckPeriod() {
	static const uint32_t period = [] {
		const char* value = std::getenv("KYTY_TRANSLATED_CHECK_PERIOD");
		return value != nullptr && std::atoi(value) > 0 ? static_cast<uint32_t>(std::atoi(value)) : 4u;
	}();
	return period;
}

std::string Hash(uint64_t hash) {
	return fmt::format("0x{:016x}", hash);
}

void Note(const std::string& line) {
	::Log::WriteToConsoleAndLog(line + "\n");
}

bool ReadFile(const std::filesystem::path& path, std::vector<uint8_t>& bytes) {
	std::ifstream file(path, std::ios::binary);
	if (!file) {
		return false;
	}
	bytes.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
	return !bytes.empty();
}

void Barrier(const CommandRecorder& command) {
	CheckBarrier(command);
}

}

namespace {
std::atomic<TranslatedShaders*> g_translated {nullptr};
}

TranslatedShaders::TranslatedShaders(RenderContext& context): m_context(context) {
	Load();
	g_translated.store(this, std::memory_order_release);
}

TranslatedShaders::~TranslatedShaders() {
	{
		std::lock_guard lock(m_mutex);
		m_compile_stop = true;
	}
	m_compile_wake.notify_all();
	for (auto& thread: m_threads) {
		if (thread.joinable()) {
			thread.join();
		}
	}
	if (m_driver_cache != nullptr) {
		m_context.GetGraphics().device.destroyPipelineCache(m_driver_cache, nullptr);
	}
	const auto device = m_context.GetGraphics().device;
	for (auto& [hash, program]: m_programs) {
		for (auto& [layout, variant]: program.variants) {
			if (variant.pipeline.pipeline != nullptr) {
				device.destroyPipeline(variant.pipeline.pipeline, nullptr);
			}
		}
	}
	if (m_compare_pipeline != nullptr) {
		device.destroyPipeline(m_compare_pipeline, nullptr);
	}
	if (m_compare_layout != nullptr) {
		device.destroyPipelineLayout(m_compare_layout, nullptr);
	}
}

bool TranslatedShaders::Enabled() {
	return Dir() != nullptr;
}

bool TranslatedShaders::Replace() {
	static const bool replace = [] {
		const char* mode = std::getenv("KYTY_TRANSLATED_MODE");
		return mode != nullptr && (std::strcmp(mode, "replace") == 0 || std::strcmp(mode, "batch") == 0);
	}();
	return replace;
}

bool TranslatedShaders::Batching() {
	static const bool batch = [] {
		const char* mode = std::getenv("KYTY_TRANSLATED_MODE");
		return mode != nullptr && std::strcmp(mode, "batch") == 0;
	}();
	return batch;
}

void TranslatedShaders::Load() {
	namespace fs = std::filesystem;
	const char* dir = Dir();
	if (dir == nullptr) {
		return;
	}
	std::error_code error;
	std::unordered_map<std::string, size_t> by_name;
	for (const auto& entry: fs::directory_iterator(dir, error)) {
		const auto& path = entry.path();
		if (path.extension() != ".spv" || path.stem() == "compare") {
			continue;
		}
		// <name>.spv, or <name>.<16 hex digits: resource key>.spv (a specialisation of a translation with images)
		std::string name = path.stem().string();
		uint64_t    key  = 0;
		bool        keyed = false;
		if (const auto dot = name.rfind('.'); dot != std::string::npos && name.size() - dot == 17) {
			char* end = nullptr;
			key       = std::strtoull(name.c_str() + dot + 1, &end, 16);
			keyed     = end != nullptr && *end == '\0';
			if (keyed) {
				name.resize(dot);
			}
		}
		std::vector<uint8_t> spirv;
		if (!ReadFile(path, spirv) || spirv.size() % 4 != 0) {
			Note(fmt::format("[kyty-translated] {}: skipped (unreadable)", path.string()));
			continue;
		}
		std::vector<uint32_t> words(spirv.size() / 4);
		std::memcpy(words.data(), spirv.data(), spirv.size());
		auto found = by_name.find(name);
		if (found == by_name.end()) {
			Translation translation;
			translation.name = name;
			const auto base  = path.parent_path() / name;
			if (!ReadFile(fs::path(base.string() + ".code"), translation.code)) {
				Note(fmt::format("[kyty-translated] {}: skipped (needs {}.code)", path.string(), name));
				continue;
			}
			std::ifstream reach(base.string() + ".reach");
			std::string   kind;
			ReachNode     node;
			while (reach >> kind >> node.a >> node.offset >> node.extent) {
				node.user   = kind == "user";
				node.vsharp = kind == "vsharp";
				translation.reach.push_back(node);
			}
			if (std::ifstream bypass(base.string() + ".bypass"); bypass) {
				translation.bypass = true;
				std::string line;
				while (std::getline(bypass, line)) {
					std::istringstream words(line);
					std::string        word;
					words >> word;
					if (word == "write" || word == "read") {
						std::vector<uint32_t> chain;
						uint32_t              value = 0;
						while (words >> value) {
							chain.push_back(value);
						}
						if (chain.size() >= 2 && chain[0] + 1 < 16) {
							(word == "write" ? translation.writes : translation.reads).push_back(std::move(chain));
						} else {
							translation.bypass = false;   // memory it cannot follow: never taken
						}
					} else if (word == "walker") {
						std::string what;
						int         anchors = 0;
						words >> what >> anchors;
						translation.walker_cloth = what == "cloth";
						translation.walker_psfs  = what == "psfs";
						translation.anchors_g1   = anchors != 0;
						translation.bypass       = translation.bypass && (translation.walker_cloth || translation.walker_psfs);
					} else if (word == "sync") {
						words >> word;
						translation.sync_full = translation.sync_full || word == "full";
					}
				}
			}
			found = by_name.emplace(name, m_translations.size()).first;
			m_translations.push_back(std::move(translation));
		}
		auto& translation = m_translations[found->second];
		if (keyed) {
			translation.keyed_spirv[key] = std::move(words);
		} else {
			translation.spirv = std::move(words);
		}
	}
	std::string names;
	for (const auto& translation: m_translations) {
		names += fmt::format(" {} ({} bytes of guest code{})", translation.name, translation.code.size(),
		                     translation.bypass ? fmt::format(", bypass: {} written V#s{}", translation.writes.size(),
		                                                      translation.sync_full ? ", full sync" : "")
		                                        : "");
	}
	Note(fmt::format("[kyty-translated] {} translated program(s) from {}:{}; mode {}", m_translations.size(), dir, names,
	                 Replace() ? "replace" : fmt::format("check (one dispatch in {})", CheckPeriod())));
}

// KYTY_TRANSLATED_DUMP=<hash>,... or all: the guest code (up to 64 KB, less at the end of its mapping) and the CS
// registers of the first dispatch of each program, as <dir>/dump/<hash>.code and <hash>.txt (input for shader-sr)
void TranslatedShaders::Dump(uint64_t hash, const HW::ComputeShaderInfo& cs) {
	static const std::string list = [] {
		const char* value = std::getenv("KYTY_TRANSLATED_DUMP");
		return value != nullptr ? std::string(value) : std::string();
	}();
	if (list.empty() || !m_dumped.insert(hash).second) {
		return;
	}
	const auto name = fmt::format("{:016x}", hash);
	if (list != "all" && list.find(name) == std::string::npos) {
		return;
	}
	namespace fs = std::filesystem;
	const auto      dir = fs::path(Dir()) / "dump";
	std::error_code error;
	fs::create_directories(dir, error);
	const auto base = (dir / name).string();
	const int  fd   = open((base + ".code").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
	if (fd >= 0) {
		const auto* code = reinterpret_cast<const uint8_t*>(cs.cs_regs.data_addr);
		uint64_t    done = 0;
		while (code != nullptr && done < 0x10000) {
			const uint64_t chunk = std::min<uint64_t>(0x10000 - done, 4096 - ((cs.cs_regs.data_addr + done) & 4095u));
			const auto     wrote = write(fd, code + done, chunk);   // EFAULT at the end of the mapping
			if (wrote <= 0) {
				break;
			}
			done += static_cast<uint64_t>(wrote);
		}
		close(fd);
	}
	std::ofstream text(base + ".txt");
	const auto&   r = cs.cs_regs;
	text << fmt::format("hash {}\ncode 0x{:x}\nthreads {} {} {}\nuser_sgpr {}\ntgid {} {} {}\ntg_size {}\n"
	                    "tidig_comp_cnt {}\nlds_size {}\nwave_size {}\nscratch {}\nuser",
	                    name, r.data_addr, r.num_thread_x, r.num_thread_y, r.num_thread_z, r.user_sgpr,
	                    r.tgid_x_en ? 1 : 0, r.tgid_y_en ? 1 : 0, r.tgid_z_en ? 1 : 0, r.tg_size_en ? 1 : 0,
	                    r.tidig_comp_cnt, r.lds_size, r.wave_size, r.scratch_en ? 1 : 0);
	for (uint32_t i = 0; i < r.user_sgpr && i < 16u; i++) {
		text << fmt::format(" {:08x}", cs.cs_user_sgpr.value[i]);
	}
	text << "\n";
	Note(fmt::format("[kyty-translated] {}: guest code and registers dumped to {}.code/.txt", Hash(hash), base));
}

bool TranslatedShaders::Batchable(uint64_t hash) {
	std::lock_guard lock(m_mutex);
	const auto      found = m_programs.find(hash);
	return found == m_programs.end() || found->second.translation == nullptr ||
	       found->second.translation->keyed_spirv.empty();
}

void TranslatedShaders::DumpProgram(uint64_t hash, const HW::ComputeShaderInfo& cs, const ShaderModule* module) {
	std::lock_guard lock(m_mutex);
	Dump(hash, cs);
	if (module != nullptr) {
		DumpResources(hash, *module);
	}
}

uint64_t TranslatedShaders::ResourceKey(const ShaderModule& module) {
	uint64_t   key = 1469598103934665603ull;
	const auto mix = [&](uint64_t value) {
		for (int k = 0; k < 8; k++) {
			key ^= (value >> (8 * k)) & 0xffu;
			key *= 1099511628211ull;
		}
	};
	const auto& info = module.info.info;
	mix(info.images.size());
	for (const auto& image: info.images) {
		const auto binding = ShaderRecompiler::IR::DescriptorBindingForImage(image);
		for (const uint64_t v: {uint64_t {binding ? static_cast<uint32_t>(*binding) : 255u}, uint64_t {image.descriptor_index},
		                        uint64_t {image.first_use_pc}, uint64_t(image.resource_class), uint64_t(image.numeric_class),
		                        uint64_t(image.dimension), uint64_t {image.cube}, uint64_t {image.depth_compare},
		                        uint64_t(image.mip_mode), uint64_t {image.mip_count}, uint64_t(image.conversion_format),
		                        uint64_t {image.shader_swizzle}, uint64_t(image.srgb_decode), uint64_t {image.skip_degamma},
		                        uint64_t {image.heap}, uint64_t {image.table_capacity}, uint64_t {image.table_descriptor_base}}) {
			mix(v);
		}
	}
	mix(info.samplers.size());
	for (const auto& sampler: info.samplers) {
		mix(sampler.first_use_pc);
		mix(sampler.depth_compare);
		mix(sampler.indirect_root);
	}
	return key;
}

// KYTY_TRANSLATED_DUMP: <dir>/dump/<hash>.<resource key>.res, the program's images and samplers (shader-sr input)
void TranslatedShaders::DumpResources(uint64_t hash, const ShaderModule& module) {
	static const std::string list = [] {
		const char* value = std::getenv("KYTY_TRANSLATED_DUMP");
		return value != nullptr ? std::string(value) : std::string();
	}();
	if (list.empty()) {
		return;   // sr64-9f: before the formatting below (called for every dispatch; ~0.1 ms/frame on the execute thread)
	}
	const auto name = fmt::format("{:016x}", hash);
	if (list != "all" && list.find(name) == std::string::npos) {
		return;
	}
	const uint64_t key = ResourceKey(module);
	if (!m_dumped_resources.insert(hash ^ key).second) {
		return;
	}
	namespace fs = std::filesystem;
	const auto      dir = fs::path(Dir()) / "dump";
	std::error_code error;
	fs::create_directories(dir, error);
	const auto    path = dir / fmt::format("{}.{:016x}.res", name, key);
	std::ofstream out(path);
	const auto&   info = module.info.info;
	out << fmt::format("hash {} key {:016x} table_mode {} images {} samplers {}\n", name, key,
	                   module.info.table_mode ? 1 : 0, info.images.size(), info.samplers.size());
	for (size_t i = 0; i < info.images.size(); i++) {
		const auto& image   = info.images[i];
		const auto  binding = ShaderRecompiler::IR::DescriptorBindingForImage(image);
		out << fmt::format(
		    "image {} pc {:#x} class {} numeric {} dim {} cube {} depth {} mip {} mips {} binding {} element {} "
		    "conversion {} swizzle {:#x} srgb {} skip_degamma {} read {} written {} atomic {} atomic64 {} r128 {} "
		    "unfiltered_only {} sample_only {} heap {} table_capacity {} table_base {}\n",
		    i, image.first_use_pc, static_cast<uint32_t>(image.resource_class), static_cast<uint32_t>(image.numeric_class),
		    static_cast<uint32_t>(image.dimension), image.cube ? 1 : 0, image.depth_compare ? 1 : 0,
		    static_cast<uint32_t>(image.mip_mode), image.mip_count, binding ? static_cast<int>(*binding) : -1,
		    image.descriptor_index, static_cast<uint32_t>(image.conversion_format), image.shader_swizzle,
		    static_cast<uint32_t>(image.srgb_decode), image.skip_degamma ? 1 : 0, image.read ? 1 : 0, image.written ? 1 : 0,
		    image.atomic ? 1 : 0, image.atomic64 ? 1 : 0, image.r128 ? 1 : 0, image.unfiltered_access_only ? 1 : 0,
		    image.sample_access_only ? 1 : 0, image.heap ? 1 : 0, image.table_capacity,
		    static_cast<int64_t>(image.table_descriptor_base == UINT32_MAX ? -1 : image.table_descriptor_base));
	}
	for (size_t i = 0; i < info.samplers.size(); i++) {
		const auto& sampler = info.samplers[i];
		out << fmt::format("sampler {} pc {:#x} depth {} point {} integer_border {} gather_lod {} indirect_root {}\n", i,
		                   sampler.first_use_pc, sampler.depth_compare ? 1 : 0, sampler.force_point_filtering ? 1 : 0,
		                   sampler.integer_border ? 1 : 0, sampler.gather_lod ? 1 : 0,
		                   static_cast<int64_t>(sampler.indirect_root == UINT32_MAX ? -1 : sampler.indirect_root));
	}
	for (const auto& pair: info.sampled_pairs) {
		out << fmt::format("pair image {} sampler {} pc {:#x}\n", pair.image, pair.sampler, pair.first_use_pc);
	}
	Note(fmt::format("[kyty-translated] {}: resources of specialisation {:016x} dumped to {}", Hash(hash), key,
	                 path.string()));
}

PipelineCache::Pipeline* TranslatedShaders::Find(const PipelineCache::Pipeline& kyty, uint64_t hash,
                                                 const HW::ComputeShaderInfo& cs, const ShaderModule* module) {
	std::lock_guard lock(m_mutex);
	Dump(hash, cs);
	if (module != nullptr) {
		DumpResources(hash, *module);
	}
	if (m_translations.empty()) {
		return nullptr;
	}
	auto& program = m_programs[hash];
	if (program.state == State::Unseen) {
		program.state     = State::None;
		const auto* guest = reinterpret_cast<const uint8_t*>(cs.cs_regs.data_addr);
		for (const auto& translation: m_translations) {
			if (guest != nullptr && std::memcmp(guest, translation.code.data(), translation.code.size()) == 0) {
				program.translation = &translation;
				break;
			}
		}
		if (program.translation == nullptr) {
			return nullptr;
		}
		program.state = State::Ready;
		Note(fmt::format("[kyty-translated] {}: guest code at 0x{:x} is {}", Hash(hash), cs.cs_regs.data_addr,
		                 program.translation->name));
	}
	if (program.state != State::Ready) {
		return nullptr;
	}
	if (program.translation->bypass) {
		// the bypass finds this program by its code address from now on
		auto& entry = m_by_address[cs.cs_regs.data_addr];
		if (entry.hash != hash || entry.translation != program.translation) {
			entry = {.generation = ShaderMapGeneration(), .hash = hash, .translation = program.translation};
		}
	}
	const auto queue_compile = [&](uint64_t key, const std::vector<uint32_t>* spirv, const std::string& what) {
		auto& variant             = program.variants[key];
		variant.state             = State::Compiling;
		variant.pipeline          = kyty;
		variant.pipeline.pipeline = nullptr;
		Note(fmt::format("[kyty-translated] {}: compiling {}", Hash(hash), what));
		m_compile_queue.push_back({hash, kyty.pipeline_layout, program.translation, key, spirv});
		if (m_threads.empty()) {
			m_threads.emplace_back([this] { CompileWorker(); });
		}
		m_compile_wake.notify_one();
	};
	if (!program.translation->keyed_spirv.empty()) {
		// a translation with images: the variant for this specialisation's images (Kyty's bindings and types), with
		// Kyty's layout of this specialisation
		const uint64_t key   = module != nullptr ? ResourceKey(*module) : 0;
		const auto     spirv = program.translation->keyed_spirv.find(key);
		if (spirv == program.translation->keyed_spirv.end()) {
			if (program.missing.insert(key).second) {
				Note(fmt::format("[kyty-translated] {}: no translation of {} for specialisation {:016x} (Kyty's program runs)",
				                 Hash(hash), program.translation->name, key));
			}
			return nullptr;
		}
		const uint64_t variant_key = key * 0x9e3779b97f4a7c15ull ^ reinterpret_cast<uint64_t>(static_cast<VkPipelineLayout>(kyty.pipeline_layout));
		const auto     found       = program.variants.find(variant_key);
		if (found == program.variants.end()) {
			queue_compile(variant_key, &spirv->second, fmt::format("{}.{:016x}", program.translation->name, key));
			return nullptr;
		}
		return found->second.state == State::Ready ? &found->second.pipeline : nullptr;
	}
	// one translated pipeline per program: it uses no descriptor sets, and every layout of Kyty's program has the same
	// push constant range, so the pipeline (created with the first layout seen) runs under any of them; Kyty binds
	// its descriptor sets with its own layout
	for (auto& [layout, variant]: program.variants) {
		if (variant.state == State::Ready) {
			return &variant.pipeline;
		}
	}
	if (program.variants.empty()) {
		queue_compile(reinterpret_cast<uint64_t>(static_cast<VkPipelineLayout>(kyty.pipeline_layout)),
		              &program.translation->spirv, program.translation->name);
		return nullptr;
	}
	return nullptr;
}

void TranslatedShaders::CompileWorker() {
	std::unique_lock lock(m_mutex);
	for (;;) {
		m_compile_wake.wait(lock, [this] { return m_compile_stop || !m_compile_queue.empty(); });
		if (m_compile_stop) {
			return;
		}
		const auto job = m_compile_queue.front();
		m_compile_queue.pop_front();
		lock.unlock();
		Compile(job);
		lock.lock();
	}
}

// after each compile: the translated pipelines' cache goes to <dir>/pipeline-cache.bin (written as .new, then renamed)
void TranslatedShaders::SaveDriverCache() {
	if (m_driver_cache == nullptr) {
		return;
	}
	const auto device = m_context.GetGraphics().device;
	size_t     size   = 0;
	if (device.getPipelineCacheData(m_driver_cache, &size, nullptr) != vk::Result::eSuccess || size == 0) {
		return;
	}
	std::vector<uint8_t> blob(size);
	if (device.getPipelineCacheData(m_driver_cache, &size, blob.data()) != vk::Result::eSuccess) {
		return;
	}
	const auto path = std::filesystem::path(Dir()) / "pipeline-cache.bin";
	auto       temp = path;
	temp += ".new";
	{
		std::ofstream file(temp, std::ios::binary | std::ios::trunc);
		file.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(size));
		if (!file) {
			return;
		}
	}
	std::error_code error;
	std::filesystem::rename(temp, path, error);
}

void TranslatedShaders::Compile(const CompileJob& job) {
	const auto  hash        = job.hash;
	const auto  layout      = job.layout;
	const auto* translation = job.translation;
	const auto  device      = m_context.GetGraphics().device;
	vk::ShaderModuleCreateInfo module_info {};
	module_info.codeSize = job.spirv->size() * sizeof(uint32_t);
	module_info.pCode    = job.spirv->data();
	vk::ShaderModule module = nullptr;
	vk::Pipeline     pipeline = nullptr;
	const auto       started  = std::chrono::steady_clock::now();
	auto             result   = device.createShaderModule(&module_info, nullptr, &module);
	if (result == vk::Result::eSuccess) {
		vk::PipelineShaderStageCreateInfo stage {};
		stage.stage  = vk::ShaderStageFlagBits::eCompute;
		stage.module = module;
		stage.pName  = "main";
		vk::ComputePipelineCreateInfo pipeline_info {};
		pipeline_info.stage  = stage;
		pipeline_info.layout = layout;
		if (m_driver_cache == nullptr) {
			// <dir>/pipeline-cache.bin from earlier runs: used when its header matches this device and driver
			std::vector<uint8_t> blob;
			const auto           path  = std::filesystem::path(Dir()) / "pipeline-cache.bin";
			const auto&          props = m_context.GetGraphics().physical_device_properties;
			if (ReadFile(path, blob) && blob.size() >= 32) {
				uint32_t header[4] {};
				std::memcpy(header, blob.data(), sizeof(header));
				const bool same = header[1] == VK_PIPELINE_CACHE_HEADER_VERSION_ONE && header[2] == props.vendorID &&
				                  header[3] == props.deviceID &&
				                  std::memcmp(blob.data() + 16, props.pipelineCacheUUID.data(), VK_UUID_SIZE) == 0;
				if (!same) {
					blob.clear();
				}
			}
			vk::PipelineCacheCreateInfo cache_info {};
			cache_info.initialDataSize = blob.size();
			cache_info.pInitialData    = blob.empty() ? nullptr : blob.data();
			if (device.createPipelineCache(&cache_info, nullptr, &m_driver_cache) != vk::Result::eSuccess) {
				cache_info.initialDataSize = 0;
				cache_info.pInitialData    = nullptr;
				(void)device.createPipelineCache(&cache_info, nullptr, &m_driver_cache);
			}
			Note(fmt::format("[kyty-translated] pipeline cache: {} bytes from {}", blob.size(), path.string()));
		}
		result = device.createComputePipelines(m_driver_cache, 1, &pipeline_info, nullptr, &pipeline);
		device.destroyShaderModule(module, nullptr);
	}
	const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
	std::lock_guard lock(m_mutex);
	auto& variant = m_programs[hash].variants[job.variant];
	if (result != vk::Result::eSuccess) {
		variant.state = State::Failed;
		Note(fmt::format("[kyty-translated] {}: {} failed to compile: {}", Hash(hash), translation->name,
		                 vk::to_string(result)));
		return;
	}
	variant.pipeline.pipeline = pipeline;
	variant.state             = State::Ready;
	SaveDriverCache();
	Note(fmt::format("[kyty-translated] {}: {} compiled in {:.1f} s", Hash(hash), translation->name, seconds));
}

void TranslatedShaders::Snapshot(const Translation* translation, const HW::ComputeShaderInfo& cs) {
	auto& cache = m_context.GetBufferCache();
	m_scalars = 0;
	m_snapshot.clear();
	if (translation != nullptr && !translation->reach.empty()) {
		// resolve the chains on the CPU; every range that reads clean (CPU-written) goes into a snapshot the scalar
		// loads read; GPU-written or unreadable ranges stay with the page table (synced as before). The table has one
		// entry per reach node, in node order (the translation addresses a load's node by its index); an empty entry
		// (size 0): the node's memory is read through the page table
		std::vector<uint64_t>    value(translation->reach.size(), 0);
		std::vector<uint8_t>     data;
		std::vector<ScalarRange> ranges(std::min(translation->reach.size(), MaxScalarNodes), ScalarRange {});
		bool                     any = false;
		for (size_t i = 0; i < translation->reach.size(); i++) {
			const auto& node = translation->reach[i];
			uint64_t    lo = 0, size = 0;
			if (node.user) {
				if (node.a + 1 < 16) {
					value[i] = (uint64_t {cs.cs_user_sgpr.value[node.a + 1]} << 32u | cs.cs_user_sgpr.value[node.a]) &
					           0xffffffffffffull;
				}
				lo = value[i];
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
					if (LibKernel::Memory::TryReadGpuCleanBacking(value[node.a] + node.offset, &loaded,
					                                              sizeof(loaded))) {
						value[i] = loaded & 0xffffffffffffull;
					}
					lo   = value[i];
					size = node.extent;
				}
			}
			if (lo == 0 || size == 0) {
				continue;
			}
			// clean ranges are read from the snapshot; GPU-written ones are current in the cached buffers. Large ranges
			// (global tables behind s_buffer_load V#s) stay with the page table: Kyty's FindBuffers obtains them as V#
			// resources, and a CPU-modified one is synced here
			if (size > SnapshotMaxBytes) {
				if (cache.IsRegionRegistered(lo, size) && cache.IsRegionCpuModified(lo, size)) {
					(void)cache.PrepareDeviceAddressRead(lo, size);
				}
				continue;
			}
			if (i >= ranges.size()) {
				continue;
			}
			const auto at = (data.size() + 15u) & ~uint64_t {15};
			data.resize(at + size);
			if (LibKernel::Memory::TryReadGpuCleanBacking(lo, data.data() + at, size)) {
				ranges[i] = {.lo = lo, .dev = at, .size = static_cast<uint32_t>(size), .pad0 = 0, .pad1 = 0};
				any       = true;
				m_snapshot.emplace_back(lo, static_cast<uint32_t>(size));
			} else {
				data.resize(at);
			}
		}
		m_snapshot_bytes += data.size();
		m_snapshot_dispatches++;
		if (any) {
			const auto base = cache.TableUpload(data.data(), data.size());
			std::vector<uint8_t> table(16 + ranges.size() * sizeof(ScalarRange), 0);
			const uint32_t count = static_cast<uint32_t>(ranges.size());
			std::memcpy(table.data(), &count, sizeof(count));
			for (auto& range: ranges) {
				if (range.size != 0) {
					range.dev += base;
				}
			}
			std::memcpy(table.data() + 16, ranges.data(), ranges.size() * sizeof(ScalarRange));
			m_scalars = cache.TableUpload(table.data(), table.size());
		}
	}
}

void TranslatedShaders::PrepareMemory(const ShaderComputeInputInfo& input, uint64_t hash,
                                      const HW::ComputeShaderInfo& cs) {
	const auto& program   = input.stage.module->info;
	const auto& resources = *input.stage.resources;
	auto&       cache     = m_context.GetBufferCache();
	for (size_t i = 0; i < program.info.buffers.size() && i < resources.buffers.size(); i++) {
		const auto     r    = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
		const uint64_t base = r.Base48();
		uint64_t size = r.Stride() != 0 ? uint64_t {r.Stride()} * r.NumRecords() : uint64_t {r.NumRecords()};
		if (base == 0 || size == 0) {
			continue;
		}
		size = std::min<uint64_t>(size, uint64_t {256} << 20u);
		// only CPU-modified ranges need an upload (Kyty may have bound a streamed copy instead of syncing the cached
		// buffer the page table points at); nothing here may register or join a buffer (that moves the buffer cache
		// epochs and throws away the ahead-resolved operations): an unregistered range faults and is registered at
		// the end of the frame
		if (cache.IsRegionRegistered(base, size) && cache.IsRegionCpuModified(base, size)) {
			(void)cache.PrepareDeviceAddressRead(base, size);
		}
	}
	// the tables the scalar loads read: Kyty's own program gets their values on the CPU (flattened into its push data
	// or descriptors), so the cached GPU copies of these CPU-written pages are not kept up to date for it
	const Translation* translation = nullptr;
	{
		std::lock_guard lock(m_mutex);
		const auto      found = m_programs.find(hash);
		translation = found != m_programs.end() ? found->second.translation : nullptr;
	}
	Snapshot(translation, cs);
	static const bool full_sync = std::getenv("KYTY_TRANSLATED_FULL_SYNC") != nullptr;
	if (full_sync) {
		m_context.PrepareBda(false, true);
	} else if (!program.info.uses_dma) {
		// the fault bitmap is processed after the submit only when a program of it may fault
		m_context.PrepareBda(false, false);
	}
}

void TranslatedShaders::Push(const CommandBuffer& buffer, const PipelineCache::Pipeline& pipeline,
                             const HW::ComputeShaderInfo& cs) {
	auto&          cache = m_context.GetBufferCache();
	TranslatedPush push {};
	// a check that could not save the outputs: the translated program reads nothing and writes nothing
	push.pages      = m_refused_now ? 0 : cache.GetBdaPageTableBuffer()->BufferDeviceAddress();
	push.faults     = cache.GetFaultBuffer()->BufferDeviceAddress();
	push.use_words  = static_cast<uint32_t>(BufferCache::USE_BITMAP_OFFSET / sizeof(uint32_t));
	push.user_count = std::min<uint32_t>(cs.cs_regs.user_sgpr, 16u);
	push.tgid_mask  = (cs.cs_regs.tgid_x_en ? 1u : 0u) | (cs.cs_regs.tgid_y_en ? 2u : 0u) |
	                 (cs.cs_regs.tgid_z_en ? 4u : 0u);
	std::memcpy(push.user, cs.cs_user_sgpr.value, sizeof(push.user));
	if (m_counters == nullptr) {
		m_counters = std::make_unique<Buffer>(m_context.GetGraphics(), m_context.GetCommandScheduler(),
		                                      MemoryUsage::Download, 0,
		                                      AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, 352);
		std::memset(m_counters->Mapped().data(), 0, 352);
		m_counters->Flush(0, 352);
	}
	push.counters = m_counters->BufferDeviceAddress();
	push.wg_map   = 0;
	push.scalars  = m_scalars;
	if (std::exchange(m_probe_next, false)) {
		// probe this dispatch: counters [3..9] and [16..88) start at 0
		const auto command = buffer.Handle();
		command.fillBuffer(m_counters->Handle(), 12, 352 - 12, 0);
		Barrier(command);
		push.debug = 1;
	}
	m_refused_now = false;
	buffer.Handle().pushConstants(pipeline.pipeline_layout, pipeline.push_stages, 0, sizeof(push), &push);
}

// ---------------------------------------------------------------------------------------------------- check mode

bool TranslatedShaders::PrepareCheck() {
	if (m_ready) {
		return true;
	}
	namespace fs = std::filesystem;
	std::vector<uint8_t> spirv;
	if (!ReadFile(fs::path(Dir()) / "compare.spv", spirv) || spirv.size() % 4 != 0) {
		return false;
	}
	auto&       graphics  = m_context.GetGraphics();
	auto&       scheduler = m_context.GetCommandScheduler();
	const auto  device    = graphics.device;
	const vk::PushConstantRange push {vk::ShaderStageFlagBits::eCompute, 0, sizeof(ComparePush)};
	vk::PipelineLayoutCreateInfo layout_info {};
	layout_info.pushConstantRangeCount = 1;
	layout_info.pPushConstantRanges    = &push;
	if (device.createPipelineLayout(&layout_info, nullptr, &m_compare_layout) != vk::Result::eSuccess) {
		return false;
	}
	vk::ShaderModuleCreateInfo module_info {};
	module_info.codeSize = spirv.size();
	module_info.pCode    = reinterpret_cast<const uint32_t*>(spirv.data());
	vk::ShaderModule module = nullptr;
	if (device.createShaderModule(&module_info, nullptr, &module) != vk::Result::eSuccess) {
		return false;
	}
	vk::ComputePipelineCreateInfo pipeline_info {};
	pipeline_info.stage.stage  = vk::ShaderStageFlagBits::eCompute;
	pipeline_info.stage.module = module;
	pipeline_info.stage.pName  = "main";
	pipeline_info.layout       = m_compare_layout;
	const auto result = device.createComputePipelines(nullptr, 1, &pipeline_info, nullptr, &m_compare_pipeline);
	device.destroyShaderModule(module, nullptr);
	if (result != vk::Result::eSuccess) {
		return false;
	}
	m_results = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Download, 0,
	                                     AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress,
	                                     uint64_t {ResultBytes} * m_pending.size());
	m_ready = true;
	return true;
}

void TranslatedShaders::Reserve(uint64_t region) {
	if (region <= m_capacity) {
		return;
	}
	auto capacity = MinRegion;
	while (capacity < region) {
		capacity <<= 1u;
	}
	auto& graphics  = m_context.GetGraphics();
	auto& scheduler = m_context.GetCommandScheduler();
	if (m_scratch != nullptr) {
		scheduler.DeferHostOperation([retired = std::move(m_scratch)]() mutable { retired.reset(); });
	}
	m_scratch  = std::make_shared<Buffer>(graphics, scheduler, MemoryUsage::DeviceLocal, 0,
	                                      AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, 3 * capacity);
	m_capacity = capacity;
	SetVulkanObjectNameF(graphics.device, m_scratch->Handle(), "Translated Check Scratch");
}

uint32_t TranslatedShaders::TakeSlot() {
	for (uint32_t slot = 0; slot < m_pending.size(); slot++) {
		if (!m_pending[slot].busy) {
			return slot;
		}
	}
	return UINT32_MAX;
}

void TranslatedShaders::Refuse(uint64_t hash, const std::string& reason) {
	auto& program = m_programs[hash];
	if (!program.refused.empty()) {
		return;
	}
	program.refused = reason;
	Note(fmt::format("[kyty-translated] {}: not checked ({})", Hash(hash), reason));
}

bool TranslatedShaders::Sample(const PipelineCache::Pipeline& kyty, uint64_t hash, const HW::ComputeShaderInfo& cs,
                               const CommandBuffer& buffer, const ShaderModule* module) {
	if (Replace() || m_active || &buffer != &m_context.GetCommandScheduler().Current() ||
	    Find(kyty, hash, cs, module) == nullptr) {
		return false;
	}
	std::lock_guard lock(m_mutex);
	auto& program = m_programs[hash];
	if (!program.refused.empty()) {
		return false;
	}
	const auto index   = program.dispatches++;
	const auto every   = program.checks >= VerifiedAfter && program.differing == 0 ? uint64_t {CheckPeriod()} * 16u
	                                                                                 : uint64_t {CheckPeriod()};
	if (index % every != 0) {
		return false;
	}
	if (program.pending >= 2) {   // leave result slots to the other programs
		return false;
	}
	const auto slot = TakeSlot();
	if (slot == UINT32_MAX || !PrepareCheck()) {
		return false;
	}
	program.pending++;
	m_witness       = WitnessEnabled() && program.started++ % 2u == 1u;
	// one probed dispatch at a time (shared counters): the program's first sampled dispatch, or the one
	// KYTY_TRANSLATED_PROBE_AT=<n> names (n-th sample while no probe is pending)
	static const uint32_t probe_at = [] {
		const char* value = std::getenv("KYTY_TRANSLATED_PROBE_AT");
		return value != nullptr ? static_cast<uint32_t>(std::strtoul(value, nullptr, 10)) : 0u;
	}();
	m_probe_next    = !m_probe_pending && program.probed++ == probe_at;
	m_probe_pending = m_probe_pending || m_probe_next;
	m_pending[slot] = {.busy = true, .hash = hash, .dwords = 0, .index = index, .witness = m_witness,
	                   .probe = m_probe_next, .snapshot = {}, .outputs = {}};
	m_slot          = slot;
	m_hash          = hash;
	m_active        = true;
	return true;
}

void TranslatedShaders::Before(const PreparedBindings& bindings) {
	if (!m_active) {
		return;
	}
	std::string reason;
	if (!CollectCheckOutputs(m_context, bindings, m_outputs, reason)) {
		std::lock_guard lock(m_mutex);
		Refuse(m_hash, reason);
		m_programs[m_hash].pending--;
		m_pending[m_slot].busy = false;
		m_active               = false;
		m_refused_now          = true;
		return;
	}
	m_region = CheckOutputsBytes(m_outputs);
	Reserve(m_region);
	auto& scheduler = m_context.GetCommandScheduler();
	scheduler.EndRendering();
	const auto command = scheduler.Current().Handle();
	Barrier(command);
	command.fillBuffer(m_scratch->Handle(), m_capacity, m_region, 0);
	command.fillBuffer(m_scratch->Handle(), 2 * m_capacity, m_region, 0);
	CopyCheckOutputs(m_context, command, m_scratch->Handle(), m_outputs, 0, false);
	Barrier(scheduler.Current().Handle());
}

void TranslatedShaders::AfterTranslated() {
	if (!m_active) {
		return;
	}
	auto& scheduler = m_context.GetCommandScheduler();
	scheduler.EndRendering();
	Barrier(scheduler.Current().Handle());
	CopyCheckOutputs(m_context, scheduler.Current().Handle(), m_scratch->Handle(), m_outputs, m_capacity, false);
	Barrier(scheduler.Current().Handle());
	CopyCheckOutputs(m_context, scheduler.Current().Handle(), m_scratch->Handle(), m_outputs, 0, true);
	Barrier(scheduler.Current().Handle());
}

void TranslatedShaders::AfterSecond() {
	if (!m_active) {
		return;
	}
	// the witness's second translated run: its outputs go to region 2, the inputs are restored for Kyty's program
	auto& scheduler = m_context.GetCommandScheduler();
	scheduler.EndRendering();
	Barrier(scheduler.Current().Handle());
	CopyCheckOutputs(m_context, scheduler.Current().Handle(), m_scratch->Handle(), m_outputs, 2 * m_capacity, false);
	Barrier(scheduler.Current().Handle());
	CopyCheckOutputs(m_context, scheduler.Current().Handle(), m_scratch->Handle(), m_outputs, 0, true);
	Barrier(scheduler.Current().Handle());
}

void TranslatedShaders::AfterOriginal() {
	if (!m_active) {
		return;
	}
	if (!m_witness) {
		auto& scheduler = m_context.GetCommandScheduler();
		scheduler.EndRendering();
		Barrier(scheduler.Current().Handle());
		CopyCheckOutputs(m_context, scheduler.Current().Handle(), m_scratch->Handle(), m_outputs, 2 * m_capacity,
		                 false);
	}
	m_active        = false;
	auto& scheduler = m_context.GetCommandScheduler();
	scheduler.EndRendering();
	const auto command = scheduler.Current().Handle();
	const auto offset  = uint64_t {m_slot} * ResultBytes;
	command.fillBuffer(m_results->Handle(), offset, 8, 0);
	command.fillBuffer(m_results->Handle(), offset + 8, 8, 0xffffffffu);
	command.fillBuffer(m_results->Handle(), offset + 16, ResultBytes - 16, 0);
	Barrier(command);
	ComparePush push {.a      = m_scratch->BufferDeviceAddress() + m_capacity,
	                  .b      = m_scratch->BufferDeviceAddress() + 2 * m_capacity,
	                  .s      = m_scratch->BufferDeviceAddress(),
	                  .result = m_results->BufferDeviceAddress() + offset,
	                  .count  = static_cast<uint32_t>(m_region / 4),
	                  .mode   = 0};
	command.bindPipeline(vk::PipelineBindPoint::eCompute, m_compare_pipeline);
	command.pushConstants(m_compare_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
	command.dispatch(std::min<uint32_t>(CompareGroups, (push.count + 255u) / 256u), 1, 1);
	Barrier(command);
	push.mode = 1;
	command.pushConstants(m_compare_layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(push), &push);
	command.dispatch(1, 1, 1);
	Barrier(command);
	{
		std::lock_guard lock(m_mutex);
		m_pending[m_slot].dwords  = push.count;
		m_pending[m_slot].outputs = m_outputs;
		if (m_pending[m_slot].probe) {
			m_pending[m_slot].snapshot = m_snapshot;
		}
	}
	const auto slot = m_slot;
	scheduler.DeferHostOperation([weak = weak_from_this(), slot] {
		if (const auto self = weak.lock()) {
			self->Finish(slot);
		}
	});
}

// results (compare.comp): [0] differing dwords, [1] of them beyond 1e-3 relative (as floats; bitwise for other
// values), [2] first beyond, [3] first differing, [4]/[5] translated/Kyty at [2], [6]/[7] translated/Kyty at [3]
void TranslatedShaders::Finish(uint32_t slot) {
	m_results->Invalidate(uint64_t {slot} * ResultBytes, ResultBytes);
	const auto* words = reinterpret_cast<const uint32_t*>(m_results->Mapped().data() + uint64_t {slot} * ResultBytes);
	const auto  differ = words[0];
	const auto  big    = words[1];
	std::lock_guard lock(m_mutex);
	if (m_counters != nullptr) {
		// [1] buffer loads of an unsupported format, [2] two-warp handshakes that gave up
		m_counters->Invalidate(0, 16);
		const auto* counts = reinterpret_cast<const uint32_t*>(m_counters->Mapped().data());
		if (counts[1] != m_counters_seen[1] || counts[2] != m_counters_seen[2]) {
			Note(fmt::format("[kyty-translated] counters: {} loads of unsupported buffer formats, {} wave handshakes "
			                 "gave up",
			                 counts[1], counts[2]));
			m_counters_seen[1] = counts[1];
			m_counters_seen[2] = counts[2];
		}
	}
	auto pending    = std::move(m_pending[slot]);
	m_pending[slot] = {};
	auto& program   = m_programs[pending.hash];
	program.pending--;
	if (pending.probe) {
		m_probe_pending = false;
	}
	if (pending.probe && m_counters != nullptr) {
		m_counters->Invalidate(0, 352);
		const auto* p = reinterpret_cast<const uint32_t*>(m_counters->Mapped().data());
		std::string snapshot;
		for (const auto& [lo, size]: pending.snapshot) {
			snapshot += fmt::format(" 0x{:x}+{}", lo, size);
		}
		Note(fmt::format("[kyty-translated] {}: probe of dispatch {}: {} buffer stores, {} dropped, {} through swizzled V#s "
		                 "(last V# w1 0x{:08x} w3 0x{:08x}); {} threads with a missing page; snapshot{}",
		                 Hash(pending.hash), pending.index, p[3], p[4], p[6], p[8], p[9], p[5],
		                 snapshot.empty() ? std::string(" none") : snapshot));
		for (uint32_t i = 0; i < 24; i++) {
			const uint64_t address = uint64_t {p[16 + 3 * i]} | uint64_t {p[17 + 3 * i]} << 32u;
			if (address == 0) {
				break;
			}
			uint32_t   cpu    = 0;
			const bool read   = LibKernel::Memory::TryReadGpuCleanBacking(address, &cpu, sizeof(cpu));
			bool       in_snapshot = false;
			for (const auto& [lo, size]: pending.snapshot) {
				in_snapshot = in_snapshot || (address >= lo && address - lo < size);
			}
			Note(fmt::format("[kyty-translated]   s_load {:2}: 0x{:x} GPU 0x{:08x}, CPU {} {}{}{}", i, address,
			                 p[18 + 3 * i], read ? fmt::format("0x{:08x}", cpu) : std::string("(GPU-dirty or unmapped)"),
			                 read && cpu == p[18 + 3 * i] ? "same" : "DIFFERENT",
			                 m_context.IsMapped(address, 4) ? "" : ", not GPU-mapped",
			                 in_snapshot ? ", from the snapshot" : ", through the page table"));
		}
	}
	const auto changed_a = words[8], changed_b = words[9];
	if (pending.witness) {
		program.witnessed++;
		program.unsteady += differ != 0 ? 1u : 0u;
		if (differ != 0 || program.witnessed <= 2) {
			Note(fmt::format("[kyty-translated] {}: witness {}: two translated runs differ in {} of {} output dwords "
			                 "({} beyond 1e-3); they changed {} / {} dwords; witnesses {} (unsteady {})",
			                 Hash(pending.hash), pending.index, differ, pending.dwords, big, changed_a, changed_b,
			                 program.witnessed, program.unsteady));
		}
		return;
	}
	program.checks++;
	m_checks++;
	if (differ == 0) {
		program.clean++;
	} else if (big == 0) {
		program.close++;
	} else {
		program.differing++;
		m_differ++;
	}
	const auto where = [&](uint32_t dword) {
		const uint64_t byte = uint64_t {dword} * 4u;
		for (const auto& output: pending.outputs) {
			if (byte >= output.at && byte < output.at + output.size) {
				return fmt::format(" ({} at 0x{:x} + 0x{:x})", output.kind == 0 ? "buffer" : "image", output.key,
				                   byte - output.at);
			}
		}
		return std::string();
	};
	const auto value = [](uint32_t bits) {
		float f = 0;
		std::memcpy(&f, &bits, sizeof(f));
		return fmt::format("0x{:08x} ({:g})", bits, f);
	};
	if (differ != 0 || program.checks <= 2) {
		std::string detail;
		if (big != 0) {
			detail += fmt::format("; first beyond 1e-3 at dword {}{}: translated {}, Kyty {}", words[2], where(words[2]),
			                      value(words[4]), value(words[5]));
		}
		if (differ != 0) {
			detail += fmt::format("; first difference at dword {}{}: translated {}, Kyty {}", words[3],
			                      where(words[3]), value(words[6]), value(words[7]));
		}
		Note(fmt::format("[kyty-translated] {}: dispatch {}: {} of {} output dwords differ, {} beyond 1e-3, {} "
		                 "output(s); translated changed {}, Kyty changed {}{}; checks {} (same {}, close {}, differing {})",
		                 Hash(pending.hash), pending.index, differ, pending.dwords, big, pending.outputs.size(),
		                 changed_a, changed_b, detail, program.checks, program.clean, program.close,
		                 program.differing));
	}
}


// ---------------------------------------------------------------------------------------------------- batch mode

void TranslatedShaders::Batch(const PipelineCache::Pipeline& pipeline, uint64_t hash, const HW::ComputeShaderInfo& cs,
                              uint32_t groups_x, uint32_t groups_y, uint32_t groups_z, uint32_t queue) {
	const uint32_t user_count = std::min<uint32_t>(cs.cs_regs.user_sgpr, 16u);
	const uint32_t tgid_mask  = (cs.cs_regs.tgid_x_en ? 1u : 0u) | (cs.cs_regs.tgid_y_en ? 2u : 0u) |
	                           (cs.cs_regs.tgid_z_en ? 4u : 0u);
	const uint64_t groups     = uint64_t {groups_x} * groups_y * groups_z;
	OpenBatch*     batch      = nullptr;
	for (auto& open: m_open) {
		if (open.hash == hash && open.pipeline.pipeline == pipeline.pipeline && open.queue == queue &&
		    open.user_count == user_count && open.tgid_mask == tgid_mask && open.map.size() + groups <= 65536) {
			batch = &open;
			break;
		}
	}
	if (batch == nullptr) {
		if (m_open.size() >= 8) {
			FlushBatch();
		}
		auto& open      = m_open.emplace_back();
		open.pipeline   = pipeline;
		open.hash       = hash;
		open.queue      = queue;
		open.user_count = user_count;
		open.tgid_mask  = tgid_mask;
		batch           = &open;
	}
	BatchInstance instance {};
	std::memcpy(instance.user, cs.cs_user_sgpr.value, sizeof(instance.user));
	instance.first_group = static_cast<uint32_t>(batch->map.size());
	instance.groups[0]   = groups_x;
	instance.groups[1]   = groups_y;
	instance.groups[2]   = groups_z;
	instance.scalars     = m_scalars;
	const auto index     = static_cast<uint32_t>(batch->instances.size());
	batch->instances.push_back(instance);
	batch->map.insert(batch->map.end(), groups, index);
}

namespace {

constexpr uint64_t Mask48 = (uint64_t {1} << 48u) - 1;
using Ranges              = std::vector<std::pair<uint64_t, uint64_t>>;

bool ReadGuest(uint64_t address, void* out, size_t size) {
	return address != 0 && LibKernel::Memory::TryReadGpuCleanBacking(address, out, size);
}

uint32_t Dword(const uint8_t* bytes, size_t offset) {
	uint32_t value = 0;
	std::memcpy(&value, bytes + offset, sizeof(value));
	return value;
}

uint64_t Pointer(const uint8_t* bytes, size_t offset) {
	uint64_t value = 0;
	std::memcpy(&value, bytes + offset, sizeof(value));
	return value & Mask48;
}

// the guest range of the V# at bytes + offset: base, stride (0: none) and bytes; size 0 outside guest memory
struct VsharpRange {
	uint64_t base   = 0;
	uint32_t stride = 0;
	uint64_t size   = 0;
};
VsharpRange Vsharp(const uint8_t* bytes, size_t offset) {
	uint32_t v[4] {};
	std::memcpy(v, bytes + offset, sizeof(v));
	VsharpRange range;
	range.base   = (uint64_t {v[1] & 0xffffu} << 32u) | v[0];
	range.stride = (v[1] >> 16u) & 0x3fffu;
	range.size   = std::min<uint64_t>(range.stride != 0 ? uint64_t {range.stride} * v[2] : uint64_t {v[2]},
	                                  uint64_t {256} << 20u);
	if (!GuestRange {range.base, range.size}.Valid()) {
		range.size = 0;
	}
	return range;
}

void Add(Ranges& out, uint64_t base, uint64_t size) {
	if (GuestRange {base, size}.Valid()) {
		out.emplace_back(base, size);
	}
}
void Add(Ranges& out, const VsharpRange& range) {
	Add(out, range.base, range.size);
}

}   // namespace

bool TranslatedShaders::ChainMemory(const Translation& translation, const HW::ComputeShaderInfo& cs, Ranges& reads,
                                    Ranges& writes) {
	const auto follow = [&](const std::vector<uint32_t>& chain, Ranges& out) {
		uint64_t p = ((uint64_t {cs.cs_user_sgpr.value[chain[0] + 1]} << 32u) | cs.cs_user_sgpr.value[chain[0]]) &
		             Mask48;
		for (size_t k = 1; k + 1 < chain.size(); k++) {
			uint8_t next[8] {};
			if (p == 0 || !ReadGuest(p + chain[k], next, sizeof(next))) {
				return false;
			}
			p = Pointer(next, 0);
		}
		uint8_t v[16] {};
		if (p == 0 || !ReadGuest(p + chain.back(), v, sizeof(v))) {
			return false;
		}
		Add(out, Vsharp(v, 0));
		return true;
	};
	for (const auto& chain: translation.reads) {
		if (!follow(chain, reads)) {
			return false;
		}
	}
	for (const auto& chain: translation.writes) {
		if (!follow(chain, writes)) {
			return false;
		}
	}
	return true;
}

// The cloth solver (shader-sr native/cloth.glsl, the guest's four cloth programs): instance table T (user SGPRs 0-1),
// piece P = *(T+8), object block *(T+0x10), global table G = *(T+0) with the collision cache G0 and the anchors G1
// (1024-thread program), positions T.V#(0x38), the inactive pose T.V#(0x28), collider sets = the pointers in
// T.V#(0x18) (k < T.u8[0xa4]), the first of them also holding the palettes (V#s at +0x38, +0x78; cloth bones written
// at entries T[0xe0] + v, v < P[0]). Every range read is listed whole; writes exactly where they are partial.
bool TranslatedShaders::ClothMemory(const Translation& translation, const HW::ComputeShaderInfo& cs, Ranges& reads,
                                    Ranges& writes, Ranges& statics) {
	const uint64_t             T = ((uint64_t {cs.cs_user_sgpr.value[1]} << 32u) | cs.cs_user_sgpr.value[0]) & Mask48;
	std::array<uint8_t, 0x130> t {};
	if (!ReadGuest(T, t.data(), t.size())) {
		return false;
	}
	Add(reads, T, t.size());
	const uint64_t             G = Pointer(t.data(), 0), P = Pointer(t.data(), 8), O = Pointer(t.data(), 0x10);
	std::array<uint8_t, 0x120> p {};
	if (!ReadGuest(P, p.data(), p.size())) {
		return false;
	}
	Add(statics, P, p.size());
	Add(reads, O, 52);
	const uint32_t nverts = Dword(p.data(), 0);
	for (size_t offset = 0x18; offset <= 0x108; offset += 16) {
		Add(statics, Vsharp(p.data(), offset));   // the piece's asset data (bind pose, weights, constraints ...)
	}
	const auto sets = Vsharp(t.data(), 0x18), pose = Vsharp(t.data(), 0x28), positions = Vsharp(t.data(), 0x38);
	Add(reads, sets);
	Add(reads, pose);
	Add(reads, positions);
	Add(writes, positions);
	{
		// the inactive pose is written when the simulation is off (half T[0x64] == 0) and does not run
		uint16_t h64 = 0;
		float    dt  = 0;
		std::memcpy(&h64, t.data() + 0x64, sizeof(h64));
		std::memcpy(&dt, t.data() + 0xcc, sizeof(dt));
		if ((h64 & 0x7fffu) == 0 && !(dt > 0.0f && t[0xd8] != 0)) {
			Add(writes, pose);
		}
	}
	std::array<uint8_t, 32> g {};
	if (!ReadGuest(G, g.data(), g.size())) {
		return false;
	}
	Add(reads, G, g.size());
	const auto cache = Vsharp(g.data(), 0), anchors = Vsharp(g.data(), 16);
	Add(reads, cache);
	Add(writes, cache);
	if (translation.anchors_g1) {
		Add(reads, anchors);
		Add(writes, anchors);
	}
	if (sets.size < 8) {
		return false;
	}
	const uint32_t           nsets = std::min<uint32_t>(t[0xa4], 16);
	std::array<uint8_t, 128> pointers {};
	if (!ReadGuest(sets.base, pointers.data(), 8 * std::max<uint32_t>(nsets, 1))) {
		return false;
	}
	for (uint32_t k = 0; k < nsets; k++) {
		const uint64_t            set = Pointer(pointers.data(), 8 * k);
		std::array<uint8_t, 0xa0> bytes {};
		if (!ReadGuest(set, bytes.data(), bytes.size())) {
			return false;
		}
		Add(reads, set, bytes.size());
		Add(reads, Vsharp(bytes.data(), 0x38));
		Add(reads, Vsharp(bytes.data(), 0x78));
		Add(reads, Vsharp(bytes.data(), 0x88));
	}
	// the palettes (holder = the first set pointer, read even without sets)
	const uint64_t            holder = Pointer(pointers.data(), 0);
	std::array<uint8_t, 0x88> h {};
	if (!ReadGuest(holder, h.data(), h.size())) {
		return false;
	}
	Add(reads, holder, h.size());
	const uint32_t first   = Dword(t.data(), 0xe0);
	// KYTY_TRANSLATED_BYPASS_NO_PALETTE_MARK=1 (experiment): the cloth bones the solver writes into the palettes are not
	// marked GPU-written (the animation code writes the other bones of the same pages: every such CPU write would take
	// the GPU-neighbour fault path); the palettes are synced before the dispatch, so its writes land after the upload
	static const bool no_palette_mark = std::getenv("KYTY_TRANSLATED_BYPASS_NO_PALETTE_MARK") != nullptr;
	const auto     entries = [&](const VsharpRange& palette) {
        Add(reads, palette);
        if (palette.size == 0 || palette.stride == 0 || no_palette_mark) {
            return;
        }
        const uint64_t begin = uint64_t {first} * palette.stride;
        if (begin >= palette.size) {
            return;
        }
        Add(writes, palette.base + begin, std::min<uint64_t>(uint64_t {nverts} * palette.stride, palette.size - begin));
	};
	entries(Vsharp(h.data(), 0x38));
	if (Dword(h.data(), 0) != 0) {
		entries(Vsharp(h.data(), 0x78));
	}
	return true;
}

// Proxy Set Fill Streams (23b1940e56ef5b35): instance table T (user SGPRs 0-1, 620 bytes read), the table at *(T+0)
// (1,248 bytes), input V#s in T at 0x17c 0x18c 0x1a0 0x1b0 0x1c4 0x1d4 0x1e4 0x230, a counter V# at T+0x258
// (atomic add), and the stream record T.u32[0x250] (252 bytes) in the buffer of the V# at T+0x240: the V#s at record
// offsets 0x08 .. 0xd8 that it stores through (0xd8 also read, compare-swap). Constant tables are in the translation.
thread_local uint32_t g_walker_decline = 0;   // why the last walker declined: 0 first read, 1 range, 2 record, 3 other

bool TranslatedShaders::ProxyFillMemory(const HW::ComputeShaderInfo& cs, Ranges& reads, Ranges& writes) {
	const uint64_t             T = ((uint64_t {cs.cs_user_sgpr.value[1]} << 32u) | cs.cs_user_sgpr.value[0]) & Mask48;
	std::array<uint8_t, 0x270> t {};
	g_walker_decline = 0;
	if (!ReadGuest(T, t.data(), t.size())) {
		return false;
	}
	Add(reads, T, t.size());
	// the shader also loops over 20-byte sphere records at table0+0x4e0, count at table0+0x4dc (sr64-8a, 2026-11-26)
	const uint64_t table0  = Pointer(t.data(), 0);
	uint32_t       spheres = 0;
	if (table0 != 0) (void)ReadGuest(table0 + 0x4dc, &spheres, sizeof(spheres));
	Add(reads, table0, std::max<uint64_t>(1248, 0x4e0 + uint64_t {std::min<uint32_t>(spheres, 4096u)} * 20));
	for (const size_t offset: {0x17c, 0x18c, 0x1a0, 0x1b0, 0x1c4, 0x1d4, 0x1e4, 0x230}) {
		Add(reads, Vsharp(t.data(), offset));
	}
	const auto counter = Vsharp(t.data(), 0x258);
	Add(reads, counter);
	Add(writes, counter);
	const auto     table  = Vsharp(t.data(), 0x240);
	const uint64_t record = uint64_t {Dword(t.data(), 0x250)} * 252;
	if (table.size == 0 || record + 252 > table.size) {
		g_walker_decline = 1;
		return false;
	}
	std::array<uint8_t, 252> r {};
	if (!ReadGuest(table.base + record, r.data(), r.size())) {
		g_walker_decline = 2;
		return false;
	}
	Add(reads, table.base + record, r.size());
	for (const size_t offset: {0x08, 0x18, 0x28, 0x38, 0x68, 0x78, 0x88, 0x98, 0xa8, 0xb8, 0xc8, 0xd8}) {
		const auto stream = Vsharp(r.data(), offset);
		Add(reads, stream);
		Add(writes, stream);
	}
	return true;
}

// KYTY_TRANSLATED_MARK_LOG=<frame>: every GPU-written range the bypass marks during that frame and the next one (to
// join with the guest's write faults)
void TranslatedShaders::LogMark(const Translation* translation, uint64_t base, uint64_t size) {
	static const uint64_t from = [] {
		const char* value = std::getenv("KYTY_TRANSLATED_MARK_LOG");
		return value != nullptr ? std::strtoull(value, nullptr, 10) : UINT64_MAX;
	}();
	const uint64_t first = from != UINT64_MAX ? from : m_context.LogWindowFrom();
	if (first == 0 || first == UINT64_MAX) {
		return;
	}
	if (const auto frame = m_context.FrameNumber(); frame >= first && frame < first + 2) {
		Note(fmt::format("[kyty-translated] mark frame {}: {} 0x{:x}+{} (pages 0x{:x}-0x{:x})", frame,
		                 translation != nullptr ? translation->name : std::string("?"), base, size, base >> 12u,
		                 (base + size - 1) >> 12u));
	}
}

namespace {
// sr64-9f KYTY_CLOTH_GUARD_LOG=1 (SR64-work/e5/plog/clothguardlog.py)
bool ClothGuardLogOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_CLOTH_GUARD_LOG");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

struct ClothHeader {
	bool     read = false;
	uint64_t T = 0, P = 0, evals = 0;
	uint32_t nverts = 0, d8 = 0, groups = 0, bends = 0, a4 = 0, reason = 0;
};

// the guarded cloth's rules on the CPU's copy (cloth-guard-body.glsl): 1 nverts, 2 sets, 4 groups, 8 work
ClothHeader ReadClothHeader(uint64_t T, uint32_t max_verts, uint32_t bend_limit, uint32_t nt) {
	ClothHeader h;
	h.T = T;
	std::array<uint8_t, 0x130> t {};
	std::array<uint8_t, 0x120> p {};
	if (!ReadGuest(T, t.data(), t.size())) return h;
	h.P = Pointer(t.data(), 8);
	if (!ReadGuest(h.P, p.data(), p.size())) return h;
	h.read   = true;
	h.nverts = Dword(p.data(), 0);
	h.d8     = Dword(t.data(), 0xd8);
	h.groups = Dword(p.data(), 0x10);
	h.bends  = Dword(p.data(), 0x14);
	h.a4     = Dword(t.data(), 0xa4);
	const auto nv = static_cast<int32_t>(h.nverts);
	if (!(nv > 0 && static_cast<uint32_t>(nv) <= max_verts)) h.reason |= 1u;
	if ((h.a4 & 0xffu) > 16u) h.reason |= 2u;
	if (h.reason != 0) return h;
	if (h.groups > 4096u || h.bends > 4096u) {
		h.reason |= 4u;
		return h;
	}
	const auto pc8 = Vsharp(p.data(), 0xc8), pe8 = Vsharp(p.data(), 0xe8);
	const auto count_at = [](const VsharpRange& vb, uint64_t offset) -> uint32_t {
		uint32_t value = 0;
		return vb.size != 0 && offset + 4 <= vb.size && ReadGuest(vb.base + offset, &value, 4) ? value : 0u;
	};
	uint64_t sum = 0;
	for (uint32_t g = 0; g < h.groups; g++) sum += count_at(pc8, uint64_t {g} * 16u + 8u);
	for (uint32_t g = 0; g < h.bends; g++) sum += std::min(count_at(pe8, uint64_t {g} * 12u + 4u), bend_limit);
	const uint32_t iters_max = std::max((h.d8 >> 16u) & 0xffu, (h.d8 >> 8u) & 0xffu);
	h.evals = 2u * sum * std::max(h.d8 & 0xffu, 1u) * std::max(iters_max, 1u) / nt;
	if (h.evals > 1048576u) h.reason |= 8u;
	return h;
}

std::string ClothHeaderText(const ClothHeader& h) {
	if (!h.read) return fmt::format("T 0x{:x}: not readable", h.T);
	return fmt::format("T 0x{:x} P 0x{:x} nverts {} T+0xd8 {:08x} (substeps {}, iterations {}/{}) groups {} bends {} T+0xa4 "
	                   "{:08x} evals {} reasons {}",
	                   h.T, h.P, static_cast<int32_t>(h.nverts), h.d8, h.d8 & 0xffu, (h.d8 >> 8u) & 0xffu,
	                   (h.d8 >> 16u) & 0xffu, h.groups, h.bends, h.a4, h.evals, h.reason);
}

void ClothGuardLog(const std::string& name, const HW::ComputeShaderInfo& cs, std::unique_ptr<Buffer>& counters,
                   RenderContext& context) {
	struct State {
		uint64_t                                takes = 0, invalid = 0, gpu_seen = 0;
		bool                                    have_first = false;
		ClothHeader                             first;
		std::unordered_map<uint64_t, ClothHeader> last;
		int64_t                                 last_print = 0;
	};
	static State s;
	const uint32_t slot      = name.empty() ? 3u : static_cast<uint32_t>(name.back() - '0');
	const uint32_t max_verts = slot == 0 ? 64u : slot == 1 ? 512u : slot == 2 ? 1152u : 65536u;
	const uint32_t bend      = slot == 0 ? 64u : slot == 1 ? 512u : 0xffffffffu;
	const uint32_t nt        = slot == 0 ? 64u : slot == 3 ? 1024u : 512u;
	const uint64_t T = ((uint64_t {cs.cs_user_sgpr.value[1]} << 32u) | cs.cs_user_sgpr.value[0]) & Mask48;
	const auto     h = ReadClothHeader(T, max_verts, bend, nt);
	s.takes++;
	if (h.reason != 0 || !h.read) {
		s.invalid++;
		if (!s.have_first) {
			s.first      = h;
			s.have_first = true;
		}
	}
	if (s.last.size() > 8192) s.last.clear();
	s.last[T] = h;
	if (counters == nullptr) {
		counters = std::make_unique<Buffer>(context.GetGraphics(), context.GetCommandScheduler(), MemoryUsage::Download, 0,
		                                    AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, 352);
		std::memset(counters->Mapped().data(), 0, 352);
		counters->Flush(0, 352);
	}
	const auto now = static_cast<int64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                          std::chrono::steady_clock::now().time_since_epoch())
	                                          .count());
	if (s.last_print == 0) s.last_print = now;
	if (now - s.last_print < 10'000'000'000ll) return;
	s.last_print = now;
	counters->Invalidate(0, 352);
	auto* w = reinterpret_cast<uint32_t*>(counters->Mapped().data());
	const uint64_t refusals = w[10];
	std::string text = fmt::format("[kyty-cloth-guard] last 10 s: {} cloth takes, {} with a header the guard refuses on the CPU's copy{}; GPU refusals {} (total {})\n",
	                               s.takes, s.invalid, s.have_first ? " (first: " + ClothHeaderText(s.first) + ")" : std::string(),
	                               refusals - s.gpu_seen, refusals);
	s.gpu_seen = refusals;
	if (w[11] != 0) {
		ClothHeader g;
		g.read   = true;
		g.T      = (uint64_t {w[13]} << 32u) | w[12];
		g.P      = (uint64_t {w[15]} << 32u) | w[14];
		g.nverts = w[16];
		g.d8     = w[17];
		g.groups = w[18];
		g.bends  = w[19];
		g.evals  = (uint64_t {w[21]} << 32u) | w[20];
		g.a4     = w[22];
		g.reason = w[23];
		text += "[kyty-cloth-guard] GPU refused: " + ClothHeaderText(g) + "\n";
		text += "[kyty-cloth-guard]   CPU now:  " + ClothHeaderText(ReadClothHeader(g.T, max_verts, bend, nt)) + "\n";
		const auto at = s.last.find(g.T);
		text += "[kyty-cloth-guard]   CPU at its last take: " +
		        (at != s.last.end() ? ClothHeaderText(at->second) : std::string("(not taken in the last period)")) + "\n";
		w[11] = 0;
		counters->Flush(44, 4);
	}
	std::fputs(text.c_str(), stderr);
	s.takes      = 0;
	s.invalid    = 0;
	s.have_first = false;
}
}

bool TranslatedShaders::TryTake(const HW::ComputeShaderInfo& cs, uint32_t groups_x, uint32_t groups_y,
                                uint32_t groups_z, uint32_t queue) {
	static const bool enabled = Batching() && std::getenv("KYTY_TRANSLATED_BYPASS") != nullptr;
	// m_by_address: written by Find, which runs on this (the execute) thread too
	if (!enabled || m_by_address.empty()) {
		return false;
	}
	const auto found = m_by_address.find(cs.cs_regs.data_addr);
	if (found == m_by_address.end()) {
		return false;
	}
	const auto begin = std::chrono::steady_clock::now();
	auto&      entry = found->second;
	if (const auto generation = ShaderMapGeneration(); entry.generation != generation) {
		// the shader map changed: the code at the address must still be the translation's
		const auto* guest = reinterpret_cast<const uint8_t*>(cs.cs_regs.data_addr);
		if (std::memcmp(guest, entry.translation->code.data(), entry.translation->code.size()) != 0) {
			m_by_address.erase(found);
			return false;
		}
		entry.generation = generation;
	}
	const Translation*             translation = entry.translation;
	const uint64_t                 hash        = entry.hash;
	const PipelineCache::Pipeline* pipeline    = nullptr;
	{
		std::lock_guard lock(m_mutex);
		const auto      program = m_programs.find(hash);
		if (program == m_programs.end() || program->second.translation != translation ||
		    !translation->keyed_spirv.empty()) {
			return false;
		}
		for (auto& [key, variant]: program->second.variants) {
			if (variant.state == State::Ready) {
				pipeline = &variant.pipeline;
				break;
			}
		}
		program->second.dispatches++;
	}
	if (pipeline == nullptr) {
		return false;
	}
	// the dispatch's memory, as Kyty's preparation of it would obtain it, now (guest order): every range it reads is
	// registered and current on the GPU; every range it writes too, and then marked GPU-written in the open tick
	const auto t0 = std::chrono::steady_clock::now();
	m_take_reads.clear();
	m_take_writes.clear();
	m_take_statics.clear();
	const bool known = translation->walker_cloth  ? ClothMemory(*translation, cs, m_take_reads, m_take_writes, m_take_statics)
	                   : translation->walker_psfs ? ProxyFillMemory(cs, m_take_reads, m_take_writes)
	                                              : ChainMemory(*translation, cs, m_take_reads, m_take_writes);
	if (!known) {
		m_declined++;
		auto& stats = m_take_stats[translation];
		stats.declined++;
		stats.decline_reasons[std::min<uint32_t>(g_walker_decline, 3u)]++;
		return false;
	}
	if (translation->walker_cloth && ClothGuardLogOn()) {   // sr64-9f clothguardlog.py
		ClothGuardLog(translation->name, cs, m_counters, m_context);
	}
	// once per open batch for each range (instances share palettes and collider sets; nothing between the takes
	// of one batch may change what the batch reads: no guest sync, no other operation, no submit)
	const auto t1     = std::chrono::steady_clock::now();
	auto&      cache  = m_context.GetBufferCache();
	const auto first  = [&](uint64_t base, uint64_t size, uint64_t kind) {
		return m_batch_ranges.insert((base * 0x9e3779b97f4a7c15ull) ^ (size << 2u) ^ kind).second;
	};
	const auto obtain = [&](uint64_t base, uint64_t size) {
		if (!cache.IsRegionRegistered(base, size) || cache.IsRegionCpuModified(base, size)) {
			(void)cache.PrepareDeviceAddressRead(base, size);
			m_obtained++;
		}
	};
	for (const auto& [base, size]: m_take_reads) {
		if (first(base, size, 1)) {
			obtain(base, size);
		}
	}
	// asset data: once per frame (a CPU write to it is a streaming event, synced at the next frame's first take)
	if (const auto frame = m_context.FrameNumber(); frame != m_static_frame) {
		m_static_checked.clear();
		m_static_frame = frame;
	}
	for (const auto& [base, size]: m_take_statics) {
		if (m_static_checked.insert((base * 0x9e3779b97f4a7c15ull) ^ (size << 2u)).second) {
			obtain(base, size);
		}
	}
	const auto t1b = std::chrono::steady_clock::now();
	static const bool union_marks = std::getenv("KYTY_TRANSLATED_BYPASS_UNION") != nullptr;
	if (union_marks) {
		const auto mark = [&](uint64_t base, uint64_t size) {
			obtain(base, size);
			LogMark(translation, base, size);
			const auto m0 = std::chrono::steady_clock::now();
			cache.NoteGpuWrites(base, size);
			m_mark_ns += static_cast<uint64_t>(
			    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - m0).count());
			m_marks++;
			m_batch_marked.Add(base, size);
		};
		if (m_batch_programs.insert(translation).second) {
			if (const auto learned = m_learned.find(translation); learned != m_learned.end()) {
				learned->second.ForEach([&](uint64_t begin, uint64_t end) { mark(begin, end - begin); });
			}
		}
		auto& learning = m_batch_learning[translation];
		for (const auto& [base, size]: m_take_writes) {
			learning.Add(base, size);
			if (!m_batch_marked.Contains(base, size)) {
				mark(base, size);
			}
		}
		m_take_writes.clear();
	}
	for (const auto& [base, size]: m_take_writes) {
		if (first(base, size, 2)) {
			obtain(base, size);
			LogMark(translation, base, size);
			const bool already = cache.IsRegionGpuModified(base, size);
			const auto m0      = std::chrono::steady_clock::now();
			cache.NoteGpuWrites(base, size);
			const auto spent = static_cast<uint64_t>(
			    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - m0).count());
			m_mark_ns += spent;
			m_marks++;
			if (already) {
				m_marks_again++;
				m_mark_again_ns += spent;
			}
		}
	}
	m_reads_ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1b - t1).count());
	const auto t2 = std::chrono::steady_clock::now();
	if (translation->walker_cloth || translation->walker_psfs) {
		// everything it reads is registered and synced above (the tables its scalar loads read too): no snapshot
		m_scalars = 0;
		m_snapshot.clear();
	} else {
		Snapshot(translation, cs);
	}
	const auto t3 = std::chrono::steady_clock::now();
	Batch(*pipeline, hash, cs, groups_x, groups_y, groups_z, queue);
	const auto ns = [](auto a, auto b) {
		return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
	};
	m_phase_ns[0] += ns(begin, t0);
	m_phase_ns[1] += ns(t0, t1);
	m_phase_ns[2] += ns(t1, t2);
	m_phase_ns[3] += ns(t2, t3);
	m_phase_ns[4] += ns(t3, std::chrono::steady_clock::now());
	m_bypass_sync = m_bypass_sync || translation->sync_full;
	m_bypass_open = true;
	m_taken++;
	const auto take_ns = static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - begin).count());
	m_take_ns += take_ns;
	auto& stats = m_take_stats[translation];
	stats.taken++;
	stats.take_ns += take_ns;
	stats.walk_ns += ns(t0, t1);
	stats.reads_ns += ns(t1, t1b);
	stats.marks_ns += ns(t1b, t2);
	return true;
}

void TranslatedShaders::FlushBatchUnless(uint64_t code_address, uint32_t queue) {
	(void)code_address;   // other programs do not end the span: only a guest sync (or another queue) does
	if (!m_open.empty() && m_open.front().queue != queue) {
		m_flush_reasons[3]++;
		FlushBatch();
	}
}

bool TranslatedShaders::OpenOnlyOtherQueues(const void* scheduler, uint32_t queue) {
	auto* self = g_translated.load(std::memory_order_acquire);
	if (self == nullptr || self->m_open.empty() || scheduler != &self->m_context.GetCommandScheduler()) {
		return true;
	}
	for (const auto& open: self->m_open) {
		if (open.queue == queue) return false;
	}
	self->m_cross_queue_kept++;
	return true;
}

void TranslatedShaders::FlushPending(const void* scheduler, uint32_t reason) {
	auto* self = g_translated.load(std::memory_order_acquire);
	if (self != nullptr && !self->m_open.empty() && scheduler == &self->m_context.GetCommandScheduler()) {
		self->m_flush_reasons[std::min<uint32_t>(reason, 3u)]++;
		self->FlushBatch();
	}
}

void TranslatedShaders::FlushBatch() {
	if (m_open.empty() || m_batch_flushing) {
		return;
	}
	{
		// the emulator's frame counter (suspend points), every 10 s: to pick KYTY_TRANSLATED_MARK_LOG / KYTY_FAULT_LOG
		static auto last = std::chrono::steady_clock::now();
		if (const auto now = std::chrono::steady_clock::now(); now - last > std::chrono::seconds(10)) {
			last = now;
			Note(fmt::format("[kyty-translated] frame number {}", m_context.FrameNumber()));
		}
	}
	m_batch_flushing = true;
	auto& cache     = m_context.GetBufferCache();
	auto& scheduler = m_context.GetCommandScheduler();
	scheduler.EndRendering();
	if (m_bypass_open) {
		// bypass: what Kyty's preparation of each dispatch did, once for the batch: the fault buffer, and for a
		// program that reads CPU-written memory no snapshot holds the sync of every CPU-modified cached buffer
		// (PrepareBda syncs at most once per guest submission)
		const auto begin = std::chrono::steady_clock::now();
		m_context.PrepareBda(false, m_bypass_sync);
		m_full_syncs += m_bypass_sync ? 1u : 0u;
		m_bypass_open = false;
		m_bypass_sync = false;
		m_sync_ns += static_cast<uint64_t>(
		    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - begin).count());
	}
	const auto command = scheduler.Current().Handle();
	const bool labels  = DebugMarkersEnabled();
	// as Kyty's own dispatch: everything before is done (and visible to shaders) before the batch; what the batch
	// writes is visible to everything after it (no drain of later work)
	ShaderWriteHazardBarrier(command, vk::PipelineStageFlagBits::eComputeShader);
	for (auto& batch: m_open) {
		TranslatedPush push {};
		push.pages      = cache.GetBdaPageTableBuffer()->BufferDeviceAddress();
		push.faults     = cache.GetFaultBuffer()->BufferDeviceAddress();
		push.user_table = cache.TableUpload(batch.instances.data(), batch.instances.size() * sizeof(BatchInstance));
		push.wg_map     = cache.TableUpload(batch.map.data(), batch.map.size() * sizeof(uint32_t));
		push.counters   = m_counters != nullptr ? m_counters->BufferDeviceAddress() : 0;
		push.use_words  = static_cast<uint32_t>(BufferCache::USE_BITMAP_OFFSET / sizeof(uint32_t));
		push.user_count = batch.user_count;
		push.tgid_mask  = batch.tgid_mask;
		push.scalars    = 0;
		if (labels) {
			// one row per batch in GPU traces: "cs-batch <hash>" with the guest dispatch and workgroup counts
			const auto detail = fmt::format("b{} g{}", batch.instances.size(), batch.map.size());
			command.beginDebugLabel("cs-batch", batch.hash, detail.c_str());
		}
		command.bindPipeline(vk::PipelineBindPoint::eCompute, batch.pipeline.pipeline);
		command.pushConstants(batch.pipeline.pipeline_layout, batch.pipeline.push_stages, 0, sizeof(push), &push);
		command.dispatch(static_cast<uint32_t>(batch.map.size()), 1, 1);
		if (labels) {
			command.endDebugLabel();
		}
		m_batched += batch.instances.size();
		m_batches++;
		{
			std::lock_guard lock(m_mutex);
			if (const auto program = m_programs.find(batch.hash); program != m_programs.end()) {
				auto& stats = m_take_stats[program->second.translation];
				stats.batches++;
				stats.batched += batch.instances.size();
			}
		}
		const auto per_take = [&](size_t phase) {
			return m_taken != 0 ? static_cast<double>(m_phase_ns[phase]) / 1e3 / static_cast<double>(m_taken) : 0.0;
		};
		if ((m_batches & (m_batches - 1)) == 0 || m_batches % 4096 == 0) {
			Note(fmt::format("[kyty-translated] batches so far: {} guest dispatches in {} dispatches (this one: {}, {} "
			                 "dispatches, {} workgroups); flushes by: operation {}, guest sync {}, submit {}, other {}, kept across queues {}; "
			                 "snapshot {} bytes per dispatch; bypass: {} taken ({:.2f} us each), {} declined, {} ranges "
			                 "obtained, {} full syncs ({:.1f} us of flush preparation each); take us: find {:.2f} walk {:.2f} "
			                 "obtain {:.2f} (reads {:.2f}, marks {:.2f}: {} marks, {} on GPU-modified ranges {:.2f} us each, "
			                 "others {:.2f} us each) snapshot {:.2f} batch {:.2f}",
			                 m_batched, m_batches, Hash(batch.hash), batch.instances.size(), batch.map.size(),
			                 m_flush_reasons[0], m_flush_reasons[1], m_flush_reasons[2], m_flush_reasons[3], m_cross_queue_kept,
			                 m_snapshot_dispatches != 0 ? m_snapshot_bytes / m_snapshot_dispatches : 0, m_taken,
			                 m_taken != 0 ? static_cast<double>(m_take_ns) / 1e3 / static_cast<double>(m_taken) : 0.0,
			                 m_declined, m_obtained, m_full_syncs,
			                 m_full_syncs != 0 ? static_cast<double>(m_sync_ns) / 1e3 / static_cast<double>(m_full_syncs)
			                                   : 0.0,
			                 per_take(0), per_take(1), per_take(2),
			                 m_taken != 0 ? static_cast<double>(m_reads_ns) / 1e3 / static_cast<double>(m_taken) : 0.0,
			                 m_taken != 0 ? static_cast<double>(m_mark_ns) / 1e3 / static_cast<double>(m_taken) : 0.0,
			                 m_marks, m_marks_again,
			                 m_marks_again != 0 ? static_cast<double>(m_mark_again_ns) / 1e3 / static_cast<double>(m_marks_again) : 0.0,
			                 m_marks > m_marks_again ? static_cast<double>(m_mark_ns - m_mark_again_ns) / 1e3 /
			                                               static_cast<double>(m_marks - m_marks_again)
			                                         : 0.0,
			                 per_take(3), per_take(4)));
			std::string per_program;
			for (const auto& [translation, stats]: m_take_stats) {
				if (translation == nullptr) {
					continue;
				}
				const auto us = [&](uint64_t v) {
					return stats.taken != 0 ? static_cast<double>(v) / 1e3 / static_cast<double>(stats.taken) : 0.0;
				};
				per_program += fmt::format(
				    " {}: {} taken ({:.2f} us: walk {:.2f} reads {:.2f} marks {:.2f}), {} declined ({}/{}/{}/{}), "
				    "{:.1f} per batch;", translation->name,
				    stats.taken, us(stats.take_ns), us(stats.walk_ns), us(stats.reads_ns), us(stats.marks_ns),
				    stats.declined, stats.decline_reasons[0], stats.decline_reasons[1], stats.decline_reasons[2],
				    stats.decline_reasons[3],
				    stats.batches != 0 ? static_cast<double>(stats.batched) / static_cast<double>(stats.batches) : 0.0);
			}
			Note("[kyty-translated] per program:" + per_program);   // sync time: all bypass flushes, per full sync
		}
	}
	ShaderAccessBarrier(command, vk::PipelineStageFlagBits::eComputeShader);
	m_open.clear();
	m_batch_ranges.clear();
	for (auto& [translation, ranges]: m_batch_learning) {
		m_learned[translation] = std::move(ranges);
	}
	m_batch_learning.clear();
	m_batch_programs.clear();
	m_batch_marked.Clear();
	m_batch_flushing = false;
}

// for the command processor and the scheduler (no header: they only need this one call); reason: 0 another
// operation, 1 a dispatch after a guest sync, 2 a submit
void TranslatedFlushPending(const void* scheduler, uint32_t reason) {
	TranslatedShaders::FlushPending(scheduler, reason);
}

// yotei/debug-markers KYTY_BATCH_CROSS_QUEUE=1: true when every open batch belongs to another guest queue than `queue`
// (a draw or an unsynchronized dispatch of another queue then leaves them open: guest queues only order against each
// other through guest syncs, labels and waits, which still flush)
bool TranslatedOpenOnlyOtherQueues(const void* scheduler, uint32_t queue) {
	return TranslatedShaders::OpenOnlyOtherQueues(scheduler, queue);
}

}
