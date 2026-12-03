#include "graphics/host_gpu/vulkanCommon.h"

#include "common/assert.h"
#include "graphics/guest_gpu/gpu_defs.h"

#include <array>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <unordered_set>
#include <vector>

VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

namespace Libs::Graphics {
namespace {

struct FormatMapping {
	Prospero::BufferFormat guest;
	vk::Format             host;
};

constexpr FormatMapping kFormatMappings[] = {
    {Prospero::BufferFormat::k8UNorm, vk::Format::eR8Unorm},
    {Prospero::BufferFormat::k8SNorm, vk::Format::eR8Snorm},
    {Prospero::BufferFormat::k8UScaled, vk::Format::eR8Uscaled},
    {Prospero::BufferFormat::k8SScaled, vk::Format::eR8Sscaled},
    {Prospero::BufferFormat::k8UInt, vk::Format::eR8Uint},
    {Prospero::BufferFormat::k8SInt, vk::Format::eR8Sint},
    {Prospero::BufferFormat::k16UNorm, vk::Format::eR16Unorm},
    {Prospero::BufferFormat::k16SNorm, vk::Format::eR16Snorm},
    {Prospero::BufferFormat::k16UScaled, vk::Format::eR16Uscaled},
    {Prospero::BufferFormat::k16SScaled, vk::Format::eR16Sscaled},
    {Prospero::BufferFormat::k16UInt, vk::Format::eR16Uint},
    {Prospero::BufferFormat::k16SInt, vk::Format::eR16Sint},
    {Prospero::BufferFormat::k16Float, vk::Format::eR16Sfloat},
    {Prospero::BufferFormat::k8_8UNorm, vk::Format::eR8G8Unorm},
    {Prospero::BufferFormat::k8_8SNorm, vk::Format::eR8G8Snorm},
    {Prospero::BufferFormat::k8_8UScaled, vk::Format::eR8G8Uscaled},
    {Prospero::BufferFormat::k8_8SScaled, vk::Format::eR8G8Sscaled},
    {Prospero::BufferFormat::k8_8UInt, vk::Format::eR8G8Uint},
    {Prospero::BufferFormat::k8_8SInt, vk::Format::eR8G8Sint},
    {Prospero::BufferFormat::k32UInt, vk::Format::eR32Uint},
    {Prospero::BufferFormat::k32SInt, vk::Format::eR32Sint},
    {Prospero::BufferFormat::k32Float, vk::Format::eR32Sfloat},
    {Prospero::BufferFormat::k16_16UNorm, vk::Format::eR16G16Unorm},
    {Prospero::BufferFormat::k16_16SNorm, vk::Format::eR16G16Snorm},
    {Prospero::BufferFormat::k16_16UScaled, vk::Format::eR16G16Uscaled},
    {Prospero::BufferFormat::k16_16SScaled, vk::Format::eR16G16Sscaled},
    {Prospero::BufferFormat::k16_16UInt, vk::Format::eR16G16Uint},
    {Prospero::BufferFormat::k16_16SInt, vk::Format::eR16G16Sint},
    {Prospero::BufferFormat::k16_16Float, vk::Format::eR16G16Sfloat},
    {Prospero::BufferFormat::k11_11_10Float, vk::Format::eB10G11R11UfloatPack32},
    {Prospero::BufferFormat::k10_10_10_2UNorm, vk::Format::eA2B10G10R10UnormPack32},
    {Prospero::BufferFormat::k10_10_10_2SNorm, vk::Format::eA2B10G10R10SnormPack32},
    {Prospero::BufferFormat::k10_10_10_2UScaled, vk::Format::eA2B10G10R10UscaledPack32},
    {Prospero::BufferFormat::k10_10_10_2UInt, vk::Format::eA2B10G10R10UintPack32},
    {Prospero::BufferFormat::k8_8_8_8UNorm, vk::Format::eR8G8B8A8Unorm},
    {Prospero::BufferFormat::k8_8_8_8SNorm, vk::Format::eR8G8B8A8Snorm},
    {Prospero::BufferFormat::k8_8_8_8UScaled, vk::Format::eR8G8B8A8Uscaled},
    {Prospero::BufferFormat::k8_8_8_8SScaled, vk::Format::eR8G8B8A8Sscaled},
    {Prospero::BufferFormat::k8_8_8_8UInt, vk::Format::eR8G8B8A8Uint},
    {Prospero::BufferFormat::k8_8_8_8SInt, vk::Format::eR8G8B8A8Sint},
    {Prospero::BufferFormat::k32_32UInt, vk::Format::eR32G32Uint},
    {Prospero::BufferFormat::k32_32SInt, vk::Format::eR32G32Sint},
    {Prospero::BufferFormat::k32_32Float, vk::Format::eR32G32Sfloat},
    {Prospero::BufferFormat::k16_16_16_16UNorm, vk::Format::eR16G16B16A16Unorm},
    {Prospero::BufferFormat::k16_16_16_16SNorm, vk::Format::eR16G16B16A16Snorm},
    {Prospero::BufferFormat::k16_16_16_16UScaled, vk::Format::eR16G16B16A16Uscaled},
    {Prospero::BufferFormat::k16_16_16_16SScaled, vk::Format::eR16G16B16A16Sscaled},
    {Prospero::BufferFormat::k16_16_16_16UInt, vk::Format::eR16G16B16A16Uint},
    {Prospero::BufferFormat::k16_16_16_16SInt, vk::Format::eR16G16B16A16Sint},
    {Prospero::BufferFormat::k16_16_16_16Float, vk::Format::eR16G16B16A16Sfloat},
    {Prospero::BufferFormat::k32_32_32UInt, vk::Format::eR32G32B32Uint},
    {Prospero::BufferFormat::k32_32_32SInt, vk::Format::eR32G32B32Sint},
    {Prospero::BufferFormat::k32_32_32Float, vk::Format::eR32G32B32Sfloat},
    {Prospero::BufferFormat::k32_32_32_32UInt, vk::Format::eR32G32B32A32Uint},
    {Prospero::BufferFormat::k32_32_32_32SInt, vk::Format::eR32G32B32A32Sint},
    {Prospero::BufferFormat::k32_32_32_32Float, vk::Format::eR32G32B32A32Sfloat},
    {Prospero::BufferFormat::k8Srgb, vk::Format::eR8Unorm},
    {Prospero::BufferFormat::k8_8Srgb, vk::Format::eR8G8Unorm},
    {Prospero::BufferFormat::k8_8_8_8Srgb, vk::Format::eR8G8B8A8Srgb},
    {Prospero::BufferFormat::k9_9_9_5Float, vk::Format::eE5B9G9R9UfloatPack32},
    {Prospero::BufferFormat::k5_6_5UNorm, vk::Format::eB5G6R5UnormPack16},
    {Prospero::BufferFormat::k5_5_5_1UNorm, vk::Format::eA1R5G5B5UnormPack16},
    {Prospero::BufferFormat::k1_5_5_5UNorm, vk::Format::eR5G5B5A1UnormPack16},
    {Prospero::BufferFormat::k4_4_4_4UNorm, vk::Format::eR4G4B4A4UnormPack16},
    {Prospero::BufferFormat::kBc1UNorm, vk::Format::eBc1RgbaUnormBlock},
    {Prospero::BufferFormat::kBc1Srgb, vk::Format::eBc1RgbaSrgbBlock},
    {Prospero::BufferFormat::kBc2UNorm, vk::Format::eBc2UnormBlock},
    {Prospero::BufferFormat::kBc2Srgb, vk::Format::eBc2SrgbBlock},
    {Prospero::BufferFormat::kBc3UNorm, vk::Format::eBc3UnormBlock},
    {Prospero::BufferFormat::kBc3Srgb, vk::Format::eBc3SrgbBlock},
    {Prospero::BufferFormat::kBc4UNorm, vk::Format::eBc4UnormBlock},
    {Prospero::BufferFormat::kBc4SNorm, vk::Format::eBc4SnormBlock},
    {Prospero::BufferFormat::kBc5UNorm, vk::Format::eBc5UnormBlock},
    {Prospero::BufferFormat::kBc5SNorm, vk::Format::eBc5SnormBlock},
    {Prospero::BufferFormat::kBc6UFloat, vk::Format::eBc6HUfloatBlock},
    {Prospero::BufferFormat::kBc6SFloat, vk::Format::eBc6HSfloatBlock},
    {Prospero::BufferFormat::kBc7UNorm, vk::Format::eBc7UnormBlock},
    {Prospero::BufferFormat::kBc7Srgb, vk::Format::eBc7SrgbBlock},
};

constexpr auto MakeFormatLookup() {
	constexpr auto kMaxFormat = static_cast<size_t>(Prospero::BufferFormat::kBc7Srgb);
	std::array<vk::Format, kMaxFormat + 1> lookup {};
	lookup.fill(vk::Format::eUndefined);
	for (const auto& mapping: kFormatMappings) {
		lookup[static_cast<size_t>(mapping.guest)] = mapping.host;
	}
	return lookup;
}

constexpr auto kFormatLookup = MakeFormatLookup();

}

vk::Format VulkanFormat(Prospero::BufferFormat guest_format) {
	const auto index = static_cast<size_t>(guest_format);
	return index < kFormatLookup.size() ? kFormatLookup[index] : vk::Format::eUndefined;
}

void RequireVulkanSuccess(vk::Result result, const char* operation) {
	if (result != vk::Result::eSuccess) {
		EXIT("%s failed: %s (%d)\n", operation, vk::to_string(result).c_str(),
		     static_cast<int>(result));
	}
}

namespace {
// sr64-9f KYTY_HELPER_DONTINLINE_MIN=<N> (SR64-work/e5/plog/helperdontinline.py)
uint32_t HelperDontInlineMin() {
	static const uint32_t min_calls = [] {
		const char* value = std::getenv("KYTY_HELPER_DONTINLINE_MIN");
		return value != nullptr ? static_cast<uint32_t>(std::strtoul(value, nullptr, 10)) : 0u;
	}();
	return min_calls;
}

// a copy of code with DontInline on the big, much-called leaf helpers; empty when nothing qualifies
std::vector<uint32_t> MarkBigHelpersDontInline(std::span<const uint32_t> code, uint32_t min_calls) {
	constexpr uint32_t MinSize = 64;
	if (code.size() < 5) return {};
	std::unordered_map<uint32_t, uint32_t>                     size, calls;
	std::unordered_map<uint32_t, size_t>                       control_at;
	std::unordered_map<uint32_t, std::vector<uint32_t>>        callees;
	std::vector<uint32_t>                                      entries;
	uint32_t                                                   current = 0;
	for (size_t i = 5; i < code.size();) {
		const uint32_t count = code[i] >> 16u, opcode = code[i] & 0xffffu;
		if (count == 0 || i + count > code.size()) return {};
		if (opcode == 15 && count >= 3) entries.push_back(code[i + 2]);   // OpEntryPoint
		if (opcode == 54 && count >= 5) {                                 // OpFunction
			current             = code[i + 2];
			control_at[current] = i + 3;
		} else if (opcode == 56) {                                        // OpFunctionEnd
			current = 0;
		} else if (current != 0) {
			size[current]++;
		}
		if (opcode == 57 && count >= 4) {                                 // OpFunctionCall
			calls[code[i + 3]]++;
			if (current != 0) callees[current].push_back(code[i + 3]);
		}
		i += count;
	}
	std::unordered_set<uint32_t> marked;
	for (const auto& [function, at]: control_at) {
		if (std::find(entries.begin(), entries.end(), function) == entries.end() && size[function] >= MinSize &&
		    calls[function] >= min_calls) {
			marked.insert(function);
		}
	}
	for (bool changed = true; changed;) {   // keep only those that call no other marked function
		changed = false;
		for (auto it = marked.begin(); it != marked.end();) {
			const auto& list   = callees[*it];
			const bool  nested = std::any_of(list.begin(), list.end(),
			                                 [&](uint32_t callee) { return callee != *it && marked.contains(callee); });
			if (nested) {
				it      = marked.erase(it);
				changed = true;
			} else {
				++it;
			}
		}
	}
	if (marked.empty()) return {};
	std::vector<uint32_t> out(code.begin(), code.end());
	for (const auto function: marked) {
		auto& control = out[control_at[function]];
		control       = (control & ~1u) | 2u;   // DontInline, not Inline
	}
	static std::atomic<uint32_t> logged {0};
	if (logged.fetch_add(1, std::memory_order_relaxed) < 64) {
		std::fprintf(stderr, "[kyty-helper-dontinline] module of %zu words: %zu helper(s) marked DontInline\n", code.size(),
		             marked.size());
	}
	return out;
}
}

namespace {
bool TwoStageOn() {   // sr64-9f twostage.py
	static const bool on = [] {
		const char* value = std::getenv("KYTY_TWO_STAGE");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
std::mutex                                            g_fast_modules_mutex;
std::unordered_map<VkShaderModule, vk::ShaderModule> g_fast_modules;
}

uint32_t TwoStageMinWords() {
	static const uint32_t words = [] {
		const char* value = std::getenv("KYTY_TWO_STAGE_MIN_WORDS");
		return value != nullptr ? static_cast<uint32_t>(std::strtoul(value, nullptr, 10)) : 100000u;
	}();
	return words;
}

// the fast stage's rule (libprosperopkg-4a's harness): a copy of code with DontInline on 24+ instruction functions
// with 2+ calls, greedily by size x calls, no marked function calling or called by another; empty when none
std::vector<uint32_t> MarkGreedyDontInline(std::span<const uint32_t> code) {
	if (code.size() < 5) return {};
	std::unordered_map<uint32_t, uint32_t>              size, calls;
	std::unordered_map<uint32_t, size_t>                control_at;
	std::unordered_map<uint32_t, std::vector<uint32_t>> callees, callers;
	std::vector<uint32_t>                               entries;
	uint32_t                                            current = 0;
	for (size_t i = 5; i < code.size();) {
		const uint32_t count = code[i] >> 16u, opcode = code[i] & 0xffffu;
		if (count == 0 || i + count > code.size()) return {};
		if (opcode == 15 && count >= 3) entries.push_back(code[i + 2]);
		if (opcode == 54 && count >= 5) {
			current             = code[i + 2];
			control_at[current] = i + 3;
		} else if (opcode == 56) {
			current = 0;
		} else if (current != 0) {
			size[current]++;
			if (opcode == 57 && count >= 4) {
				calls[code[i + 3]]++;
				callees[current].push_back(code[i + 3]);
				callers[code[i + 3]].push_back(current);
			}
		}
		i += count;
	}
	std::vector<uint32_t> candidates;
	for (const auto& [function, at]: control_at) {
		if (std::find(entries.begin(), entries.end(), function) == entries.end() && size[function] >= 24 &&
		    calls[function] >= 2) {
			candidates.push_back(function);
		}
	}
	std::sort(candidates.begin(), candidates.end(), [&](uint32_t a, uint32_t b) {
		return uint64_t {size[a]} * calls[a] > uint64_t {size[b]} * calls[b];
	});
	std::unordered_set<uint32_t> marked;
	for (const auto function: candidates) {
		const auto touches = [&](const std::vector<uint32_t>& list) {
			return std::any_of(list.begin(), list.end(), [&](uint32_t f) { return marked.contains(f); });
		};
		if (touches(callees[function]) || touches(callers[function])) continue;
		marked.insert(function);
	}
	if (marked.empty()) return {};
	std::vector<uint32_t> out(code.begin(), code.end());
	for (const auto function: marked) {
		auto& control = out[control_at[function]];
		control       = (control & ~1u) | 2u;
	}
	static std::atomic<uint32_t> logged {0};
	if (logged.fetch_add(1, std::memory_order_relaxed) < 64) {
		std::fprintf(stderr, "[kyty-two-stage] module of %zu words: fast stage with %zu function(s) DontInline\n",
		             code.size(), marked.size());
	}
	return out;
}

vk::ShaderModule FastShaderModuleFor(vk::ShaderModule module) {
	if (!TwoStageOn() || module == nullptr) return nullptr;
	std::lock_guard lock(g_fast_modules_mutex);
	const auto      found = g_fast_modules.find(static_cast<VkShaderModule>(module));
	return found != g_fast_modules.end() ? found->second : vk::ShaderModule {};
}

vk::ShaderModule CompileSPV(std::span<const uint32_t> code, vk::Device device) {
	std::vector<uint32_t> marked;   // sr64-9f helperdontinline.py / twostage.py / twostagegreedy.py
	vk::ShaderModule      fast = nullptr;
	if (TwoStageOn()) {
		if (code.size() >= TwoStageMinWords()) {   // keep the original, make a greedy DontInline copy the fast stage
			marked = MarkGreedyDontInline(code);
			if (!marked.empty()) {
				vk::ShaderModuleCreateInfo fast_info {};
				fast_info.codeSize = marked.size() * sizeof(uint32_t);
				fast_info.pCode    = marked.data();
				if (device.createShaderModule(&fast_info, nullptr, &fast) != vk::Result::eSuccess) fast = nullptr;
			}
		}
	} else if (const auto min_calls = HelperDontInlineMin(); min_calls != 0) {
		marked = MarkBigHelpersDontInline(code, min_calls);
		if (!marked.empty()) code = marked;
	}
	vk::ShaderModuleCreateInfo create_info {};
	create_info.codeSize    = code.size_bytes();
	create_info.pCode       = code.data();
	vk::ShaderModule module = nullptr;
	RequireVulkanSuccess(device.createShaderModule(&create_info, nullptr, &module),
	                     "create SPIR-V shader module");
	if (fast) {   // sr64-9f twostage.py
		std::lock_guard lock(g_fast_modules_mutex);
		g_fast_modules[static_cast<VkShaderModule>(module)] = fast;
	}
	return module;
}

vk::Pipeline CreateComputePipeline(vk::Device device, std::span<const uint32_t> code,
                                   vk::PipelineLayout layout, const char* operation) {
	const auto                    shader = CompileSPV(code, device);
	vk::ComputePipelineCreateInfo create {};
	create.stage.stage    = vk::ShaderStageFlagBits::eCompute;
	create.stage.module   = shader;
	create.stage.pName    = "main";
	create.layout         = layout;
	vk::Pipeline pipeline = nullptr;
	const auto   result   = device.createComputePipelines(nullptr, 1, &create, nullptr, &pipeline);
	device.destroyShaderModule(shader, nullptr);
	RequireVulkanSuccess(result, operation);
	return pipeline;
}

}
