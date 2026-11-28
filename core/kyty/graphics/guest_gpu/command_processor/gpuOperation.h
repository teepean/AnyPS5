#ifndef GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_GPU_OPERATION_H
#define GRAPHICS_GUEST_GPU_COMMAND_PROCESSOR_GPU_OPERATION_H

#include "common/inlineFunction.h"
#include "graphics/host_gpu/renderer/render.h"

#include <array>
#include <cstdint>

namespace Libs::Graphics {

class CommandProcessor;

namespace HW {
class Context;
class UserConfig;
class Shader;
}

struct GpuRegisterState {
	const HW::Context*    context     = nullptr;
	const HW::UserConfig* user_config = nullptr;
	const HW::Shader*     shaders     = nullptr;
	uint64_t context_id = 0;
	uint64_t user_config_id = 0;
};

struct GpuNumInstances {
	uint32_t value    = 1;
	uint64_t sequence = 0;
};

struct IndirectDrawRegisters {
	uint32_t vertex_offset;
	uint32_t instance_offset;
	uint32_t index_offset;
	uint32_t draw_index;
};

struct GpuDrawIndirectArgs {
	uint64_t                 args_base         = 0;
	uint32_t                 data_offset       = 0;
	uint32_t                 max_count         = 1;
	const volatile uint32_t* count_addr        = nullptr;
	uint32_t                 stride            = 0;
	uint32_t                 draw_initiator    = 0;
	uint32_t                 index_buffer_size = 0;
	uint8_t                  index_type        = 0;
	bool                     indexed           = false;
	bool                     multi             = false;
	uint64_t                 index_base        = 0;
	IndirectDrawRegisters    registers {};
	const uint32_t*          run_offsets       = nullptr;
};
static_assert(sizeof(GpuDrawIndirectArgs) <= sizeof(DrawIndexArgs));

struct GpuDispatchArgs {
	uint32_t thread_group_x = 0;
	uint32_t thread_group_y = 0;
	uint32_t thread_group_z = 0;
	uint32_t mode           = 0;
	uint64_t args_addr      = 0;
};

struct GpuGuestWrite {
	uint64_t        address     = 0;
	const uint32_t* data        = nullptr;
	uint32_t        dwords      = 0;
	bool            one_address = false;
};

using GpuCallback = Common::InlineFunction<96>;

// KYTY_LANES: work of other lanes an operation waits for, from the guest's synchronization between its queues (a
// satisfied WAIT_REG_MEM or memory semaphore whose value another queue wrote): per lane the writer's operation
// sequence (written but not executed when the wait was decided) or its tick (already executed)
struct GpuLaneWaits {
	struct Wait {
		uint64_t value    = 0;
		uint8_t  lane     = 0;
		bool     sequence = false;
	};
	std::array<Wait, 3> waits {};
	uint8_t             count = 0;
	bool                all   = false;   // more than fit: every other lane's recorded work

	void Add(uint32_t lane, uint64_t value, bool sequence) noexcept {
		if (value == 0) return;
		for (uint8_t i = 0; i < count; i++) {
			if (waits[i].lane == lane && waits[i].sequence == sequence) {
				if (value > waits[i].value) waits[i].value = value;
				return;
			}
		}
		if (count == waits.size()) {
			all = true;
			return;
		}
		waits[count++] = {value, static_cast<uint8_t>(lane), sequence};
	}
	void Merge(const GpuLaneWaits& other) noexcept {
		all = all || other.all;
		for (uint8_t i = 0; i < other.count; i++) Add(other.waits[i].lane, other.waits[i].value, other.waits[i].sequence);
	}
	[[nodiscard]] bool Empty() const noexcept { return count == 0 && !all; }
};

enum class GpuOperationKind : uint8_t {
	DrawIndex,
	DrawAuto,
	DrawIndirect,
	DispatchDirect,
	DispatchIndirect,
	Callback,
};

struct GpuOperation {
	GpuOperationKind  kind      = GpuOperationKind::Callback;
	CommandProcessor* processor = nullptr;
	uint64_t          submit_id = 0;
	uint64_t          sequence  = 0;
	GpuRegisterState  state;
	GpuNumInstances   num_instances;
	RenderExecutor::ResolvedDraw* resolved = nullptr;
	RenderExecutor::AheadNote     ahead_note = RenderExecutor::AheadNote::NotAttempted;
	uint8_t                       ahead_refusal = 0;
	bool after_wait = false;
	GpuLaneWaits lane_waits;
	bool guest_sync = true;
	bool clean = false;
	bool stream_in_place = false;
	const void*     table_ticket   = nullptr;
	uint64_t        scout_sequence = 0;
	// KYTY_DEBUG_MARKERS=1: the game's open debug markers when the operation was parsed, as an interned
	// "outer/inner" path (never freed), or null.
	const char*     marker         = nullptr;
	union {
		DrawIndexArgs       draw_index;
		DrawAutoArgs        draw_auto;
		GpuDrawIndirectArgs draw_indirect;
		GpuDispatchArgs     dispatch;
	};
	GpuCallback callback;
	GpuGuestWrite guest_write;
	// sr64-9f KYTY_CALLBACK_DRAIN_EXACT: a callback that writes exactly [write_begin, write_begin + write_size) of guest
	// memory (write_size 0: none) and nothing else; such a callback drains the host copies only if one reads that range
	uint64_t callback_write_begin = 0;
	uint64_t callback_write_size  = 0;
	bool     callback_write_known = false;

	GpuOperation(): draw_index {} {}
};

}

#endif
