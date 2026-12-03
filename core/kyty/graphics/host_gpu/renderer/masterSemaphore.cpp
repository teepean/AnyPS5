#include "graphics/host_gpu/renderer/masterSemaphore.h"

#include "common/assert.h"
#include "common/debugCounters.h"
#include "graphics/host_gpu/graphicContext.h"

#if defined(ANYPS5_KYTY)
#include <algorithm>
#include <cinttypes>
#include <cstdio>
#endif

namespace Libs::Graphics {

static thread_local uint32_t t_current_lane = 0;

uint32_t MasterSemaphore::CurrentLane() noexcept {
	return t_current_lane;
}

void MasterSemaphore::SetCurrentLane(uint32_t lane) noexcept {
	t_current_lane = lane;
}

#if defined(ANYPS5_KYTY)
void MasterSemaphore::ReportStall(uint64_t tick) {
	static std::atomic_flag reported_gpu     = ATOMIC_FLAG_INIT;
	static std::atomic_flag reported_pending = ATOMIC_FLAG_INIT;
	const auto              lane             = TickLane(tick);
	const bool              pending          = tick >= CurrentTick(lane);
	if ((pending ? reported_pending : reported_gpu).test_and_set()) {
		return;
	}
	uint64_t reached = 0;
	(void)m_graphics.device.getSemaphoreCounterValue(m_lanes[lane].semaphore, &reached);
	if (pending) {
		std::fprintf(stderr,
		             "[kyty] tick %" PRIu64 " (lane %u) has been awaited for 10 s and is not submitted yet (next tick %" PRIu64
		             ", the GPU is at %" PRIu64 "): the CPU side holds it\n",
		             tick, lane, CurrentTick(lane), reached);
		return;
	}
	std::fprintf(stderr,
	             "[kyty] the GPU has not reached tick %" PRIu64 " (lane %u) in 10 s (it is at %" PRIu64 ", %" PRIu64
	             " ticks issued after it): the GPU stopped, look for an NVIDIA Xid in journalctl -k\n",
	             tick, lane, reached, (CurrentTick(lane) - TickStep - std::min(reached, CurrentTick(lane) - TickStep)) / TickStep);
	for (uint32_t other = 0; other < m_lane_count; other++) {
		uint64_t value = 0;
		(void)m_graphics.device.getSemaphoreCounterValue(m_lanes[other].semaphore, &value);
		std::fprintf(stderr, "[kyty] lane %u: GPU at %" PRIu64 ", next tick %" PRIu64 "\n", other, value, CurrentTick(other));
	}
	std::array<uint64_t, 64> shaders {};
	size_t                   count = 0;
	const auto               next  = m_work_next.load(std::memory_order_relaxed);
	for (uint32_t i = 1; i <= m_work.size() && count < shaders.size(); i++) {
		const auto& work = m_work[(next - i) % m_work.size()];
		if (work.tick.load(std::memory_order_relaxed) != reached + TickStep) {
			continue;
		}
		const auto shader = work.shader.load(std::memory_order_relaxed);
		if (std::find(shaders.begin(), shaders.begin() + count, shader) == shaders.begin() + count) {
			shaders[count++] = shader;
		}
	}
	std::fprintf(stderr, "[kyty] shaders of the unfinished tick %" PRIu64 " (bit 63 batched translated, 62 pixel, 61 vertex, else compute; sr64-9f: 0x1a<k>.. Kyty transfer k = 1 copy / 2 fill / 3 buf->img / 4 img->buf, low 48 bits bytes or texels; 0x0d.. dispatch, low 48 bits groups), last first:", reached + TickStep);
	for (size_t i = 0; i < count; i++) {
		std::fprintf(stderr, " 0x%016" PRIx64, shaders[i]);
	}
	std::fprintf(stderr, count == 0 ? " none recorded\n" : "\n");
}
#endif

void MasterSemaphore::CreateLane(uint32_t lane) {
	EXIT_IF(lane >= MaxLanes || m_lanes[lane].semaphore != nullptr);
	vk::SemaphoreTypeCreateInfo type_info {};
	type_info.semaphoreType = vk::SemaphoreType::eTimeline;
	type_info.initialValue  = lane;

	vk::SemaphoreCreateInfo create_info {};
	create_info.pNext = &type_info;

	auto&      slot   = m_lanes[lane];
	const auto result = m_graphics.device.createSemaphore(&create_info, nullptr, &slot.semaphore);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || slot.semaphore == nullptr);
	slot.gpu.store(lane, std::memory_order_release);
	slot.current.store(TickStep + lane, std::memory_order_release);
}

MasterSemaphore::MasterSemaphore(GraphicContext& graphics): m_graphics(graphics) {
	CreateLane(0);
}

MasterSemaphore::~MasterSemaphore() {
	for (uint32_t lane = 0; lane < m_lane_count; lane++) {
		m_graphics.device.destroySemaphore(m_lanes[lane].semaphore, nullptr);
	}
}

void MasterSemaphore::SetLaneCount(uint32_t count) {
	EXIT_IF(count == 0 || count > MaxLanes || count < m_lane_count);
	for (uint32_t lane = m_lane_count; lane < count; lane++) {
		CreateLane(lane);
	}
	m_lane_count = count;
}

LaneTicks MasterSemaphore::CurrentTicks() const noexcept {
	LaneTicks ticks;
	for (uint32_t lane = 0; lane < m_lane_count; lane++) {
		ticks.ticks[lane] = CurrentTick(lane);
	}
	return ticks;
}

bool MasterSemaphore::IsFree(const LaneTicks& ticks) const noexcept {
	for (uint32_t lane = 0; lane < m_lane_count; lane++) {
		if (ticks.ticks[lane] != 0 && !IsFree(ticks.ticks[lane])) {
			return false;
		}
	}
	return true;
}

void MasterSemaphore::Refresh(uint32_t lane) {
	auto&      slot    = m_lanes[lane];
	uint64_t   counter = 0;
	const auto result  = m_graphics.device.getSemaphoreCounterValue(slot.semaphore, &counter);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);

	auto known = slot.gpu.load(std::memory_order_acquire);
	while (known < counter &&
	       !slot.gpu.compare_exchange_weak(known, counter, std::memory_order_release,
	                                       std::memory_order_relaxed)) {
	}
}

void MasterSemaphore::Refresh() {
	for (uint32_t lane = 0; lane < m_lane_count; lane++) {
		Refresh(lane);
	}
}

void MasterSemaphore::Wait(uint64_t tick) {
	if (IsFree(tick)) {
		return;
	}
	const auto lane = TickLane(tick);
	EXIT_IF(lane >= m_lane_count);
	Refresh(lane);
	if (IsFree(tick)) {
		return;
	}

	vk::SemaphoreWaitInfo wait_info {};
	wait_info.semaphoreCount = 1;
	wait_info.pSemaphores    = &m_lanes[lane].semaphore;
	wait_info.pValues        = &tick;

	Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::GpuWaits,
	                                         Common::DebugCounters::Counter::GpuWaitNs);
#if defined(ANYPS5_KYTY)
	constexpr uint64_t StallNs = 10'000'000'000ull;
	auto result = m_graphics.device.waitSemaphores(&wait_info, StallNs);
	while (result == vk::Result::eTimeout) {
		ReportStall(tick);
		result = m_graphics.device.waitSemaphores(&wait_info, StallNs);
	}
#else
	const auto result = m_graphics.device.waitSemaphores(&wait_info, UINT64_MAX);
#endif
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
	Refresh(lane);
}

void MasterSemaphore::Wait(const LaneTicks& ticks) {
	for (uint32_t lane = 0; lane < m_lane_count; lane++) {
		if (ticks.ticks[lane] != 0) {
			Wait(ticks.ticks[lane]);
		}
	}
}

}
