#pragma once

// yotei/debug-markers: "native calls" recorded by the SR64 build of Ghost of Yotei in place of the engine's own
// RDNA2 work. The rewritten engine function pushes the debug marker "#native:<id>:<hex payload address>" (and pops
// it right away) on the command buffer where the pass belonged; Kyty runs native pass <id> at that point of the
// guest operation stream and reads the payload (guest memory, written by the CPU before the submit) while it
// records the native work. Payload layouts below are shared with the SR64 side (keep them in sync).

#include <cstddef>
#include <cstdint>

namespace Libs::Graphics::Native {

struct Call {
	char     id[24] {};
	uint64_t payload = 0;
};

// "#native:<id>:<hex>" -> call; false for any other marker text.
[[nodiscard]] bool ParseCall(const char* text, size_t max_bytes, Call* call);

// Every payload starts with this header.
struct PayloadHeader {
	uint32_t magic;         // 'Y' 'N' 'P' '1' in memory order (0x31504e59)
	uint32_t version;       // 1
	uint32_t count;         // entries after the header (and after the pass's own header fields)
	uint32_t entry_bytes;   // size of one entry (sizeof(ParticleEntry) for "particles")
};
inline constexpr uint32_t PayloadMagic = 0x31504e59u;

// id "particles" (sr64-fa's yotei_particle_finalize, the SR64 replacement of sub_1257030): the four binning
// phases of one view context in one call. Little endian, 16-byte aligned, in the game's frame allocator.
struct ParticlePayload {
	PayloadHeader header;                // entry_bytes = sizeof(ParticleEntry)
	uint32_t      flags;                 // bit0: phases 3/4 (scan, scatter) run at all
	uint32_t      reserved[3];
	float         view_data[16];         // D table +0xC..+0x4B: four planes (xyz normal, w distance)
	uint32_t      particles_vsharp[4];   // global V# A (D table +0x58)
	uint32_t      list_vsharp[4];        // global V# B (D table +0x78, C table +0x28)
	uint32_t      bin_bytes_vsharp[4];   // global V# C (D table +0x88, C table +0x8)
	// followed by header.count ParticleEntry
};

struct ParticleEntry {
	uint32_t bins_vsharp[4];   // node[39] bins V# (R/S table +4, D table +0x68, C table +0x18); records = views
	uint64_t counter_block;    // node[36] (+8 first particle, +0xC particle count, +0x30 live count); 0 = none
	uint32_t radius_mode;      // D table +0 (e+164 == 1)
	uint32_t cull;             // D table +4 (e+160 == 0 && e+164 < 2)
	uint32_t views;            // D table +8; R/S bin count
	uint32_t phases;           // bit0 reset, bit1 bin, bit2 scan, bit3 scatter
	uint64_t node;             // the engine's emitter node (debug)
};
static_assert(sizeof(ParticlePayload) == 144);
static_assert(sizeof(ParticleEntry) == 48);

} // namespace Libs::Graphics::Native
