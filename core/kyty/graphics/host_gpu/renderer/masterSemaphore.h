#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_MASTERSEMAPHORE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_MASTERSEMAPHORE_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <array>
#include <atomic>

namespace Libs::Graphics {

struct GraphicContext;

// Lanes (async overlap): Kyty records every guest queue into a lane. Lane 0 is the graphics queue, lane k > 0 a
// queue of the compute family (KYTY_LANES routes guest queues to them). A tick names one submission of one lane:
// tick = n << TickLaneBits | lane. Each lane signals its own timeline semaphore with its ticks, so the ticks of one
// lane grow by TickStep and a tick says by itself which semaphore to wait for. Ticks of different lanes are not
// ordered: compare only ticks of the same lane (TickLane), and use LaneTicks where a resource can be in use on
// several lanes. Lane k starts with tick TickStep + k; the value k stands for "nothing of lane k" and is free.
inline constexpr uint32_t TickLaneBits = 3;
inline constexpr uint32_t MaxLanes     = 1u << TickLaneBits;
inline constexpr uint64_t TickStep     = MaxLanes;

[[nodiscard]] constexpr uint32_t TickLane(uint64_t tick) noexcept {
	return static_cast<uint32_t>(tick & (MaxLanes - 1u));
}

// one tick per lane (0 = nothing on that lane): a resource used by several lanes is free when all of them are
struct LaneTicks {
	std::array<uint64_t, MaxLanes> ticks {};

	void Add(uint64_t tick) noexcept {
		auto& slot = ticks[TickLane(tick)];
		if (tick > slot) slot = tick;
	}
	void Merge(const LaneTicks& other) noexcept {
		for (uint32_t lane = 0; lane < MaxLanes; lane++) {
			if (other.ticks[lane] > ticks[lane]) ticks[lane] = other.ticks[lane];
		}
	}
};

class MasterSemaphore {
public:
	explicit MasterSemaphore(GraphicContext& graphics);
	~MasterSemaphore();
	KYTY_CLASS_NO_COPY(MasterSemaphore);

	// the lane the calling thread records into: the execution thread sets it per guest operation, all other
	// threads are on lane 0 unless they set it
	[[nodiscard]] static uint32_t CurrentLane() noexcept;
	static void                   SetCurrentLane(uint32_t lane) noexcept;

	// lanes 1..count-1 get their semaphores before the first submission (RenderContext construction)
	void                   SetLaneCount(uint32_t count);
	[[nodiscard]] uint32_t LaneCount() const noexcept { return m_lane_count; }

	[[nodiscard]] uint64_t CurrentTick() const noexcept { return CurrentTick(CurrentLane()); }
	[[nodiscard]] uint64_t CurrentTick(uint32_t lane) const noexcept {
		return m_lanes[lane].current.load(std::memory_order_acquire);
	}
	// every lane's open tick: what a resource shared by all lanes waits for
	[[nodiscard]] LaneTicks CurrentTicks() const noexcept;
	[[nodiscard]] uint64_t  KnownGpuTick() const noexcept { return KnownGpuTick(CurrentLane()); }
	[[nodiscard]] uint64_t  KnownGpuTick(uint32_t lane) const noexcept {
		return m_lanes[lane].gpu.load(std::memory_order_acquire);
	}
	[[nodiscard]] bool IsFree(uint64_t tick) const noexcept { return KnownGpuTick(TickLane(tick)) >= tick; }
	[[nodiscard]] bool IsFree(const LaneTicks& ticks) const noexcept;
	[[nodiscard]] uint64_t NextTick() noexcept { return NextTick(CurrentLane()); }
	[[nodiscard]] uint64_t NextTick(uint32_t lane) noexcept {
		return m_lanes[lane].current.fetch_add(TickStep, std::memory_order_release);
	}
	[[nodiscard]] vk::Semaphore Handle() const noexcept { return Handle(CurrentLane()); }
	[[nodiscard]] vk::Semaphore Handle(uint32_t lane) const noexcept { return m_lanes[lane].semaphore; }
	[[nodiscard]] vk::Semaphore HandleOf(uint64_t tick) const noexcept { return Handle(TickLane(tick)); }

	void Refresh();
	void Refresh(uint32_t lane);
	void Wait(uint64_t tick);
	void Wait(const LaneTicks& ticks);
#if defined(ANYPS5_KYTY)
	void NoteWork(uint64_t tick, uint64_t shader) noexcept {
		const auto next = m_work_next.load(std::memory_order_relaxed);
		const auto at   = next % m_work.size();
		m_work_next.store(next + 1, std::memory_order_relaxed);
		m_work[at].tick.store(tick, std::memory_order_relaxed);
		m_work[at].shader.store(shader, std::memory_order_relaxed);
	}
#endif

private:
	struct Lane {
		vk::Semaphore         semaphore = nullptr;
		std::atomic<uint64_t> gpu {0};
		std::atomic<uint64_t> current {0};
	};
	void CreateLane(uint32_t lane);

	GraphicContext&          m_graphics;
	std::array<Lane, MaxLanes> m_lanes {};
	uint32_t                 m_lane_count = 1;
#if defined(ANYPS5_KYTY)
	struct Work {
		std::atomic<uint64_t> tick {0};
		std::atomic<uint64_t> shader {0};
	};
	std::array<Work, 65536> m_work {};   // yotei/debug-markers: was 512; draws are noted too
	std::atomic<uint32_t> m_work_next {0};
	void ReportStall(uint64_t tick);
#endif
};

}

#endif
