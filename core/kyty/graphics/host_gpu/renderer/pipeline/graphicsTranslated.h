#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_GRAPHICSTRANSLATED_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_GRAPHICSTRANSLATED_H_

// yotei/debug-markers (libprosperopkg-80, 2026-11-25): Kyty's plug-in path for translated graphics shaders (sr64-fa's
// gcn2glsl VS/MS/PS translations). A translation replaces one Kyty module, keyed by Kyty's module id (XXH3 over stage,
// hash, user-data count, static state, push-data start, resource specialisation and function code), so one id is
// exactly one interface: the translation declares a subset of that module's interface (same set/binding numbers,
// push-constant block, input/output locations and types, builtins) and Kyty binds everything as for its own module.
//
//   KYTY_GRAPHICS_DUMP=<dir>[,all|,<hash>,<hash>...]  writes into <dir>/gdump/:
//     <STAGE>_<hash>_<id>.spv   Kyty's SPIR-V of the module (the interface reference), at module creation
//     <STAGE>_<hash>_<id>.gres  the module's record (bindings, inputs, outputs, resources, stage input state), at its
//                               first draw
//     <STAGE>_<hash>.code/.txt  the guest code and the user SGPRs, when the program is first seen
//   KYTY_GRAPHICS_TRANSLATED=<dir>  <dir>/<STAGE>_<hash>_<id>.spv replaces Kyty's module (fresh compiles and modules
//     loaded from the shader store; validated with SPIRV-Tools, Kyty's module on failure). The store keeps Kyty's
//     SPIR-V. Graphics pipeline layouts get a 256-byte push range; a draw with a translated stage pushes Push at
//     byte 128 (PrepareBda light; KYTY_GRAPHICS_TRANSLATED_FULL_SYNC=1 for a full sync per translated draw).
//   KYTY_GRAPHICS_PAIRS=1  draws per frame per (geometry stage, pixel stage) module pair, printed every 10 s.

#include "graphics/shader/shader.h"

#include <cstdint>
#include <span>
#include <vector>

namespace Libs::Graphics {

struct ShaderModule;
class BufferCache;

namespace GraphicsTranslated {

// push-constant bytes 128..255 of a draw with a translated stage (Kyty's own push data stays in 0..127)
struct Push {
	uint64_t pages;               // Kyty's BDA page table (as in sr64-fa's compute push)
	uint64_t faults;              // Kyty's fault buffer
	uint64_t user;                // stream-buffer slot: dwords [0, 32) geometry-stage user SGPRs, [32, 64) pixel-stage,
	                              // [64, 96) geometry heap table bases (uint64 per heap root, by rank 0..15: the k-th
	                              // image with heap set and indirect_root == own index), [96, 128) pixel
	uint32_t use_words;           // the fault buffer's use-bitmap offset in dwords (as in the compute push)
	uint32_t geometry_user_count; // user SGPRs of the geometry stage (VS, MS or the last vertex stage)
	uint32_t pixel_user_count;
	uint32_t flags;               // bit 0: geometry stage translated, bit 1: pixel stage translated
	uint32_t geometry_user[10];   // the first user SGPRs of each stage, also inline (10 / 8)
	uint32_t pixel_user[8];
	uint64_t pixel_scalars;       // the stages' scalar snapshots (ScalarSnapshot; 0 = none), byte 240 / 248 of the push
	uint64_t geometry_scalars;
};
static_assert(sizeof(Push) == 128);
inline constexpr uint32_t PushOffset     = 128;
inline constexpr uint32_t UserSlotDwords = 128;
inline constexpr uint32_t HeapBaseDword  = 64;   // geometry; pixel at HeapBaseDword + 32
inline constexpr uint32_t HeapBaseImages = 16;

// scalar load chains of a translated module (<dir>/<STAGE>_<hash>_<id>.reach, shader-sr scalar_reach, the format of
// sr64-fa's compute .reach): "user <sgpr> <0> <extent>" = a pointer in user SGPRs sgpr, sgpr + 1; "load|vsharp <node>
// <offset> <extent>" = a pointer (or a V#) loaded from node + offset; extent = bytes the program reads through it
struct ReachNode {
	bool     user   = false;
	bool     vsharp = false;
	uint32_t a      = 0;
	uint32_t offset = 0;
	uint32_t extent = 0;
};
// the reach chains of a translated module (also under the plain variant's id), nullptr without a .reach file
[[nodiscard]] const std::vector<ReachNode>* Reach(uint64_t id);

[[nodiscard]] bool     DumpOn();
[[nodiscard]] bool     TranslatedOn();
[[nodiscard]] bool     PairsOn();
[[nodiscard]] bool     DrawHooksOn();
[[nodiscard]] uint32_t PushConstantSize(); // 256 with KYTY_GRAPHICS_TRANSLATED, else 128
[[nodiscard]] bool     IsGraphicsStage(ShaderType stage);

// GetProgram, graphics stages: the guest code and user SGPRs, once per program hash
void NoteGuest(ShaderType stage, uint64_t hash, std::span<const uint32_t> code, std::span<const uint32_t> user_data);

// module creation (fresh compile or shader-store load): dumps Kyty's SPIR-V; returns the translated SPIR-V that
// replaces it, or an empty vector. Thread safe.
[[nodiscard]] std::vector<uint32_t> NoteModule(ShaderType stage, uint64_t hash, uint64_t id,
                                               std::span<const uint32_t> spirv);

// every draw: the module records (first draw of each module id) and the pair counts
void NoteDraw(std::span<const ShaderVertexInputInfo> vertex, const ShaderPixelInputInfo* pixel);

// a translated stage's scalar snapshot for one draw, as sr64-fa's compute ScalarTable (prelude.py): the chains are
// resolved on the CPU from the stage's user SGPRs; ranges that read clean on the CPU (up to 4 KiB) are copied into the
// table-upload buffer, larger ones are synced for the page table. Returns the table's device address, 0 for none.
[[nodiscard]] uint64_t ScalarSnapshot(BufferCache& cache, const std::vector<ReachNode>& reach,
                                      std::span<const uint32_t> user_sgprs);

} // namespace GraphicsTranslated
} // namespace Libs::Graphics

#endif
