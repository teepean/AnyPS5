#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TRANSLATEDBYPASS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TRANSLATEDBYPASS_H_

#include "graphics/guest_gpu/hardwareContext.h"

#include <array>
#include <cstdint>

namespace Libs::Graphics {

class RenderContext;
class CommandBuffer;

// yotei/debug-markers: execute-side bypass for translated compute programs (sr64-fa's host in its AnyKyty clone).
//
// A translated program evaluates its s_load chains and V#s on the GPU through the BDA page table, so it needs none of
// Kyty's per-dispatch preparation (GetProgram, MaterializeResources, buffer and image bindings), which is the bulk of
// the execute thread's time per dispatch. Before any of that, RenderExecutor::DispatchDirect / DispatchIndirect offer
// the dispatch to the registered host. A dispatch the host takes is only queued by it; Kyty records nothing for it.
//
// Kyty calls the host's flush, with a full memory barrier before and after it, before anything that must see the
// taken dispatches as recorded: the next operation that is not a taken dispatch (draws, dispatches the host leaves to
// Kyty, labels, waits, writes, flips, host commands), a switch of the recording lane, urgent commands (readbacks for
// the game threads) and every submission of the command buffer they belong to. So the guest order is kept.
//
// Writes: Kyty learns nothing about the memory a taken dispatch writes. The host marks it with MarkGpuWritten on the
// execute thread (in its flush, or later through the execute thread) before anything can read it on the CPU.
struct BypassDispatch {
	const HW::ComputeShaderInfo* cs = nullptr;        // the CP's compute registers: code address, RSRC2, NUM_THREAD_*,
	                                                  // user SGPRs
	std::array<uint32_t, 3>      groups {};           // thread groups of a direct dispatch (0 for indirect)
	uint64_t                     indirect_args = 0;   // guest address of the indirect arguments, 0 for direct
	uint32_t                     mode          = 0;   // DISPATCH_INITIATOR
	bool                         async_compute = false;
	uint32_t                     lane          = 0;   // the recording lane (KYTY_LANES), 0 when lanes are off
};

struct BypassHost {
	// Takes the dispatch (true: Kyty records nothing for it now) or leaves it to Kyty (false).
	bool (*take)(void* userdata, RenderContext& context, const BypassDispatch& dispatch) = nullptr;
	// Records every taken dispatch into the command buffer; Kyty records the barriers around it and resets its own
	// compute bindings afterwards.
	void (*flush)(void* userdata, RenderContext& context, CommandBuffer& buffer) = nullptr;
	void* userdata = nullptr;
};

// Registers the host (or clears it with a default BypassHost). Call before the first guest dispatch.
void SetBypassHost(const BypassHost& host);
[[nodiscard]] const BypassHost* GetBypassHost() noexcept;

// Execute thread only: marks guest memory written by the GPU in the command buffer being recorded, as a dispatch
// binding a written buffer range does (CPU reads of it fault and read back, later GPU reads see it).
void MarkGpuWritten(RenderContext& context, uint64_t vaddr, uint64_t size);

}

#endif
