#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/renderContext.h"

#include "common/stageDelay.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/inPlaceMemory.h"
#if defined(ANYPS5_KYTY)
#include "graphics/guest_gpu/graphicsRun.h"
#endif

#include <algorithm>
#include <cstring>
#include <cxxabi.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <mutex>
#include <vector>
#include <fmt/format.h>
#include "common/timer.h"
#include <chrono>
#include <cstdio>
#include <limits>
#include <optional>
#include <string>
#include <tuple>

#if defined(ANYPS5_KYTY)
#include <cstdlib>
#include <string_view>
#endif

namespace Libs::Graphics {
void TranslatedFlushPending(const void* scheduler, uint32_t reason);   // translatedShaders.cpp
}

namespace Libs::Graphics {

static thread_local CommandScheduler* g_deferred_callback_scheduler = nullptr;

CommandScheduler::CommandPool::CommandPool(GraphicContext& graphics, MasterSemaphore& master, uint32_t family,
                                           uint32_t lane)
    : m_graphics(graphics), m_master(master), m_lane(lane) {
	EXIT_IF(family == static_cast<uint32_t>(-1));
	vk::CommandPoolCreateInfo create {};
	create.queueFamilyIndex = family;
	create.flags            = vk::CommandPoolCreateFlagBits::eTransient |
	                          vk::CommandPoolCreateFlagBits::eResetCommandBuffer;
	const auto result       = graphics.device.createCommandPool(&create, nullptr, &m_pool);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || m_pool == nullptr);
}

CommandScheduler::CommandPool::~CommandPool() {
	m_graphics.device.destroyCommandPool(m_pool, nullptr);
}

size_t CommandScheduler::CommandPool::Grow() {
	const auto first = m_ticks.size();
	m_ticks.resize(first + GrowStep);
	m_buffers.resize(first + GrowStep);

	vk::CommandBufferAllocateInfo allocate {};
	allocate.commandPool        = m_pool;
	allocate.level              = vk::CommandBufferLevel::ePrimary;
	allocate.commandBufferCount = static_cast<uint32_t>(GrowStep);
	EXIT_IF(m_graphics.device.allocateCommandBuffers(&allocate, m_buffers.data() + first) !=
	        vk::Result::eSuccess);
	return first;
}

vk::CommandBuffer CommandScheduler::CommandPool::Commit() {
	return m_buffers[Acquire(m_master.CurrentTick(m_lane))];
}

std::pair<vk::CommandBuffer, size_t> CommandScheduler::CommandPool::CommitDeferred() {
	const auto index = Acquire(std::numeric_limits<uint64_t>::max());
	return {m_buffers[index], index};
}

void CommandScheduler::CommandPool::Retire(size_t index, uint64_t tick) {
	EXIT_IF(index >= m_ticks.size() || m_ticks[index] != std::numeric_limits<uint64_t>::max());
	m_ticks[index] = tick;
}

size_t CommandScheduler::CommandPool::Acquire(uint64_t busy_until) {
	auto       gpu_tick = m_master.KnownGpuTick(m_lane);
	const auto search   = [this, &gpu_tick, busy_until](size_t begin,
	                                                  size_t end) -> std::optional<size_t> {
		for (size_t index = begin; index < end; ++index) {
			if (gpu_tick >= m_ticks[index]) {
				m_ticks[index] = busy_until;
				return index;
			}
		}
		return std::nullopt;
	};

	auto found = search(m_hint, m_ticks.size());
	if (!found) {
		m_master.Refresh(m_lane);
		gpu_tick = m_master.KnownGpuTick(m_lane);
		found    = search(m_hint, m_ticks.size());
	}
	if (!found) {
		found = search(0, m_hint);
	}
	if (!found) {
		found           = Grow();
		m_ticks[*found] = busy_until;
	}

	m_hint = (*found + 1) % m_ticks.size();
	return *found;
}

CommandScheduler::LaneState::LaneState(CommandScheduler& owner, uint32_t lane_index, uint32_t family,
                                       vk::Queue lane_queue, Common::Mutex& lane_queue_mutex)
    : index(lane_index), queue(lane_queue), queue_mutex(lane_queue_mutex),
      command_pool(owner.m_graphics, owner.m_master, family, lane_index), stream(&chunk_queue),
      command(owner, owner.m_deferred ? &stream : nullptr) {
	command.m_lane = lane_index;
	stream.SetComputeOnly(lane_index != 0);
	submitted_tick.store(lane_index, std::memory_order_release);
}

bool CommandScheduler::InDeferredOperation() noexcept {
	return g_deferred_callback_scheduler != nullptr;
}

namespace {
std::atomic<CommandScheduler*> g_sr9f_note_scheduler {nullptr};   // sr64-9f: Sr9fNoteInternalWork
}

void Sr9fNoteInternalWork(uint64_t tag) noexcept {
#if defined(ANYPS5_KYTY)
	if (auto* scheduler = g_sr9f_note_scheduler.load(std::memory_order_relaxed); scheduler != nullptr) {
		scheduler->GetMasterSemaphore().NoteWork(scheduler->CurrentTick(), tag);
	}
#else
	(void)tag;
#endif
}

CommandScheduler::CommandScheduler(RenderContext& context, GraphicContext& graphics,
                                   bool deferred_recording)
    : m_master(graphics), m_context(context), m_graphics(graphics), m_deferred(deferred_recording) {
	if (m_deferred) {
		m_host_copies = std::make_unique<HostCopyQueue>(
		    [] { Config::ConfigureGpuStageThread(Config::GpuStageThread::HostCopy); });
	}
	m_lanes[0] = std::make_unique<LaneState>(*this, 0, graphics.queue_family, graphics.queue, graphics.queue_mutex);
	StartLaneThreads(*m_lanes[0]);
	g_sr9f_note_scheduler.store(this, std::memory_order_relaxed);
}

CommandScheduler::~CommandScheduler() {
	Shutdown();
}

void CommandScheduler::StartLaneThreads(LaneState& lane) {
	lane.priority_thread =
	    std::jthread([this, &lane](std::stop_token stop) { PriorityOperationsThread(lane, stop); });
	if (m_deferred) {
		lane.recording_thread = std::jthread([this, &lane] { RecordingThread(lane); });
	}
}

void CommandScheduler::SetLaneCount(uint32_t count) {
	EXIT_IF(count == 0 || count > MaxLanes || m_lane_count != 1 || count - 1 > m_graphics.compute_queue_count);
	if (count == 1) {
		return;
	}
	m_master.SetLaneCount(count);
	for (uint32_t lane = 1; lane < count; lane++) {
		m_lanes[lane] = std::make_unique<LaneState>(*this, lane, m_graphics.compute_family,
		                                            m_graphics.compute_queues[lane - 1],
		                                            m_graphics.compute_queue_mutexes[lane - 1]);
		StartLaneThreads(*m_lanes[lane]);
	}
	m_lane_count = count;
}

void CommandScheduler::Shutdown() {
	{
		Common::UniqueLock lock(m_operation_mutex);
		if (m_operation_state == OperationState::Closed) {
			return;
		}
		if (g_deferred_callback_scheduler == this) {
			EXIT_IF(m_operation_state == OperationState::Open);
			return;
		}
		if (m_operation_state == OperationState::Draining) {
			m_operation_available.wait(
			    lock.Native(), [this]() KYTY_REQUIRES(m_operation_mutex) { return m_operation_state == OperationState::Closed; });
			return;
		}
		m_operation_state = OperationState::Draining;
	}
	for (uint32_t index = 0; index < m_lane_count; index++) {
		if (!m_lanes[index]->command.IsInvalid()) {
			LaneScope scope(index);
			Submit();
		}
	}
	for (uint32_t index = 0; index < m_lane_count; index++) {
		m_master.Wait(m_master.CurrentTick(index) - TickStep);
	}
	for (uint32_t index = 0; index < m_lane_count; index++) {
		auto& lane = *m_lanes[index];
		if (lane.recording_thread.joinable()) {
			lane.chunk_queue.Stop();
			lane.recording_thread.join();
		}
	}
	PopPendingOperations();
	DrainPriorityOperations();
#if defined(ANYPS5_KYTY)
	DrainFlipCompletions();
	if (m_flip_thread.joinable()) {
		m_flip_thread.request_stop();
		m_flip_thread.join();
	}
#endif
	for (uint32_t index = 0; index < m_lane_count; index++) {
		auto& lane = *m_lanes[index];
		lane.priority_thread.request_stop();
		{
			Common::ScopedLock lock(m_operation_mutex);
		}
		lane.priority_changed.notify_all();
		if (lane.priority_thread.joinable()) {
			lane.priority_thread.join();
		}
	}
	{
		Common::ScopedLock lock(m_operation_mutex);
		for (uint32_t index = 0; index < m_lane_count; index++) {
			const auto& lane = *m_lanes[index];
			EXIT_IF(!lane.pending_operations.empty() || !lane.priority_operations.empty() ||
			        lane.priority_active_tick != 0);
		}
		EXIT_IF(!m_joined_operations.empty());
		m_operation_state = OperationState::Closed;
	}
	m_operation_available.notify_all();
}

void CommandScheduler::Begin(const HW::Context& registers, const HW::UserConfig& user_config,
                             const HW::Shader& shaders) {
	auto& lane = CurrentLaneState();
	if (!lane.command.IsInvalid()) {
		lane.command.Bind(registers, user_config, shaders);
		return;
	}
	{
		Common::ScopedLock lock(m_operation_mutex);
		EXIT_IF(m_operation_state != OperationState::Open);
	}
	lane.command.Bind(registers, user_config, shaders);
	BeginNext(lane);
}

void CommandScheduler::Flush() {
	SubmitInfo submit;
	Flush(submit);
}

void CommandScheduler::Flush(SubmitInfo& submit) {
	Submit(submit);
	BeginNext(CurrentLaneState());
}

void CommandScheduler::FlushLane(uint32_t index) {
	EXIT_IF(index >= m_lane_count);
	auto& lane = *m_lanes[index];
	if (lane.command.IsInvalid() || !lane.recorded.load(std::memory_order_relaxed)) {
		return;
	}
	LaneScope scope(index);
	Flush();
}

void CommandScheduler::FlushAllLanes() {
	for (uint32_t index = 0; index < m_lane_count; index++) {
		FlushLane(index);
	}
}

void CommandScheduler::FlushLaneForWait(uint32_t index) {
	auto& lane = *m_lanes[index];
	EXIT_IF(lane.command.IsInvalid());
	LaneScope scope(index);
	Flush();
}

void CommandScheduler::WaitOnLane(uint64_t tick, bool split) {
	const auto other = TickLane(tick);
	auto&      lane  = CurrentLaneState();
	if (tick == 0 || other == lane.index || other >= m_lane_count || IsFree(tick)) {
		return;
	}
	EXIT_IF(tick > m_master.CurrentTick(other));
	if (tick == m_master.CurrentTick(other)) {
		// the awaited work is still in the other lane's open command buffer: publish it first, so this lane never
		// waits for a submission that is not queued yet (no wait cycles between the queues)
		FlushLaneForWait(other);
	}
	if (split && lane.recorded.load(std::memory_order_relaxed) && !lane.command.IsInvalid()) {
		// what this lane recorded before the dependency doesn't wait for it
		Flush();
	}
	lane.cross_waits[other] = std::max(lane.cross_waits[other], tick);
}

void CommandScheduler::WaitOnLanes(const LaneTicks& ticks) {
	const auto current = CurrentLane();
	for (uint32_t index = 0; index < m_lane_count; index++) {
		if (index != current && ticks.ticks[index] != 0) {
			WaitOnLane(ticks.ticks[index]);
		}
	}
}

void CommandScheduler::JoinLanes() {
	if (m_lane_count == 1) {
		return;
	}
	m_join_count++;
	static auto last_log = std::chrono::steady_clock::now();
	static uint64_t logged = 0;
	if (const auto now = std::chrono::steady_clock::now(); now - last_log >= std::chrono::seconds(10)) {
		std::fprintf(stderr, "[kyty-lanes] %llu lane joins (BDA page table changes) in the last %.0f s\n",
		             static_cast<unsigned long long>(m_join_count - logged),
		             std::chrono::duration<double>(now - last_log).count());
		last_log = now;
		logged   = m_join_count;
	}
	const auto current = CurrentLane();
	if (m_join_lane != NoJoin && m_join_lane != current) {
		CompleteJoin();
	}
	WaitOnLanes(RecordedTicks());
	m_join_lane = current;
}

void CommandScheduler::CompleteJoin() {
	const auto joined = std::exchange(m_join_lane, NoJoin);
	if (joined == NoJoin) {
		return;
	}
	auto& lane = *m_lanes[joined];
	if (!lane.command.IsInvalid() && lane.recorded.load(std::memory_order_relaxed)) {
		LaneScope scope(joined);
		Flush();
	}
	const auto published = m_master.CurrentTick(joined) - TickStep;
	for (uint32_t index = 0; index < m_lane_count; index++) {
		if (index != joined) {
			auto& wait = m_lanes[index]->cross_waits[joined];
			wait       = std::max(wait, published);
		}
	}
}

LaneTicks CommandScheduler::RecordedTicks() const noexcept {
	LaneTicks ticks;
	for (uint32_t index = 0; index < m_lane_count; index++) {
		const auto& lane    = *m_lanes[index];
		const auto  current = m_master.CurrentTick(index);
		ticks.ticks[index]  = lane.recorded.load(std::memory_order_relaxed) && !lane.command.IsInvalid() ? current : current - TickStep;
	}
	return ticks;
}

bool CommandScheduler::IsOpen(const LaneTicks& ticks) const noexcept {
	for (uint32_t index = 0; index < m_lane_count; index++) {
		if (ticks.ticks[index] != 0 && IsOpen(ticks.ticks[index])) {
			return true;
		}
	}
	return false;
}

bool CommandScheduler::IsUnsubmitted(const LaneTicks& ticks) const noexcept {
	for (uint32_t index = 0; index < m_lane_count; index++) {
		if (ticks.ticks[index] != 0 && IsUnsubmitted(ticks.ticks[index])) {
			return true;
		}
	}
	return false;
}

bool CommandScheduler::IsFree(const LaneTicks& ticks) {
	for (uint32_t index = 0; index < m_lane_count; index++) {
		if (ticks.ticks[index] != 0 && !IsFree(ticks.ticks[index])) {
			return false;
		}
	}
	return true;
}

void CommandScheduler::Wait(const LaneTicks& ticks) {
	for (uint32_t index = 0; index < m_lane_count; index++) {
		if (ticks.ticks[index] != 0) {
			Wait(ticks.ticks[index]);
		}
	}
}

void CommandScheduler::WaitPriorityOperations(const LaneTicks& ticks) {
	for (uint32_t index = 0; index < m_lane_count; index++) {
		if (ticks.ticks[index] != 0) {
			WaitPriorityOperations(*m_lanes[index], ticks.ticks[index]);
		}
	}
}

void CommandScheduler::Finish() {
	CheckActive();
	// all GPU work of all lanes; idle lanes don't get an empty submission
	std::array<bool, MaxLanes> submitted {};
	for (uint32_t index = 0; index < m_lane_count; index++) {
		auto& lane = *m_lanes[index];
		if (Active(index) && !lane.command.IsInvalid() && (index == CurrentLane() || lane.recorded.load(std::memory_order_relaxed))) {
			LaneScope scope(index);
			Submit();
			submitted[index] = true;
		}
	}
	for (uint32_t index = 0; index < m_lane_count; index++) {
		m_master.Wait(m_master.CurrentTick(index) - TickStep);
	}
	for (uint32_t index = 0; index < m_lane_count; index++) {
		if (submitted[index]) {
			BeginNext(*m_lanes[index]);
		}
	}
	PopPendingOperations();
}

void CommandScheduler::Wait(uint64_t tick) {
	const auto index = TickLane(tick);
	EXIT_IF(index >= m_lane_count || tick > m_master.CurrentTick(index));
	if (tick == m_master.CurrentTick(index)) {
		LaneScope scope(index);
		CheckActive();
		const auto submitted_tick = Submit();
		EXIT_IF(submitted_tick != tick);
		m_master.Wait(tick);
		BeginNext(*m_lanes[index]);
	} else {
		m_master.Wait(tick);
	}
}

void CommandScheduler::PopPendingOperations() {
	for (uint32_t index = 0; index < m_lane_count; index++) {
		PopPendingOperations(*m_lanes[index]);
	}
	PopJoinedOperations();
}

void CommandScheduler::PopPendingOperations(LaneState& lane) {
	bool refreshed = false;
	if (const auto front = lane.pending_front_tick.load(std::memory_order_acquire);
	    front == UINT64_MAX) {
		return;
	} else if (!m_master.IsFree(front)) {
		constexpr uint32_t RefreshInterval = 8;
		if (const auto skips = lane.pending_skips.load(std::memory_order_relaxed) + 1;
		    skips < RefreshInterval) {
			lane.pending_skips.store(skips, std::memory_order_relaxed);
			return;
		}
		lane.pending_skips.store(0, std::memory_order_relaxed);
		m_master.Refresh(lane.index);
		refreshed = true;
		if (!m_master.IsFree(front)) {
			return;
		}
	}
	for (;;) {
		PendingOperation operation;
		{
			Common::ScopedLock lock(m_operation_mutex);
			if (lane.pending_operations.empty()) {
				return;
			}
			if (!m_master.IsFree(lane.pending_operations.front().tick)) {
				if (refreshed) {
					return;
				}
				m_master.Refresh(lane.index);
				refreshed = true;
				if (!m_master.IsFree(lane.pending_operations.front().tick)) {
					return;
				}
			}
			operation = std::move(lane.pending_operations.front());
			lane.pending_operations.pop();
			lane.pending_front_tick.store(lane.pending_operations.empty()
			                                  ? UINT64_MAX
			                                  : lane.pending_operations.front().tick,
			                              std::memory_order_release);
		}
		WaitPriorityOperations(lane, operation.tick);
		RunOperation(std::move(operation.callback));
	}
}

void CommandScheduler::DeferOperation(Common::UniqueFunction<void>&& operation, uint64_t address,
                                      uint64_t size) {
	QueueOperation(CurrentLaneState(), TrackGuestOperation(std::move(operation), address, size));
}

void CommandScheduler::DeferPriorityOperation(Common::UniqueFunction<void>&& operation,
                                              uint64_t address, uint64_t size) {
	QueuePriorityOperation(CurrentLaneState(), TrackGuestOperation(std::move(operation), address, size));
}

void CommandScheduler::DeferPriorityOperation(Common::UniqueFunction<void>&&                     operation,
                                              const std::vector<std::pair<uint64_t, uint64_t>>& ranges) {
	QueuePriorityOperation(CurrentLaneState(), TrackGuestOperation(std::move(operation), ranges));
}

#if defined(ANYPS5_KYTY)
void CommandScheduler::DeferPriorityOperationAfter(uint64_t tick, Common::UniqueFunction<void>&& operation,
                                                   uint64_t address, uint64_t size) {
	if (TickLane(tick) >= m_lane_count) {
		EXIT("DeferPriorityOperationAfter: tick %" PRIu64 " names lane %u, %u lanes exist\n", tick, TickLane(tick),
		     m_lane_count);
	}
	auto& lane = TickLaneState(tick);
	EXIT_IF(!Active(lane.index));
	EXIT_IF(tick == 0 || tick > m_master.CurrentTick(lane.index));
	auto tracked = TrackGuestOperation(std::move(operation), address, size);
	{
		Common::UniqueLock lock(m_operation_mutex);
		if (m_operation_state == OperationState::Open) {
			if (!lane.priority_operations.empty()) {
				tick = std::max(tick, lane.priority_operations.back().tick);
			}
			tick = std::max(tick, lane.priority_active_tick);
			lane.priority_operations.push({std::move(tracked), tick});
			lock.unlock();
			lane.priority_changed.notify_all();
			return;
		}
	}
	QueuePriorityOperation(lane, std::move(tracked));
}
#endif

void CommandScheduler::DeferHostOperation(Common::UniqueFunction<void>&& operation,
                                          bool                           priority) {
	if (priority) {
		QueuePriorityOperation(CurrentLaneState(), std::move(operation));
		return;
	}
	if (m_lane_count == 1) {
		QueueOperation(CurrentLaneState(), std::move(operation));
		return;
	}
	// KYTY_LANES: what a host operation releases may still be in use on any lane
	EXIT_IF(!operation);
	auto               ticks = RecordedTicks();
	Common::UniqueLock lock(m_operation_mutex);
	if (m_operation_state == OperationState::Open) {
		m_joined_operations.push_back({std::move(operation), ticks});
		m_joined_pending.store(true, std::memory_order_release);
		return;
	}
	if (g_deferred_callback_scheduler == this) {
		lock.unlock();
		operation();
		return;
	}
	m_operation_available.wait(lock.Native(),
	                           [this]() KYTY_REQUIRES(m_operation_mutex) { return m_operation_state == OperationState::Closed; });
	lock.unlock();
	operation();
}

void CommandScheduler::PopJoinedOperations() {
	if (!m_joined_pending.load(std::memory_order_acquire)) {
		return;
	}
	bool refreshed = false;
	for (;;) {
		Common::UniqueFunction<void> callback;
		{
			Common::ScopedLock lock(m_operation_mutex);
			if (m_joined_operations.empty()) {
				m_joined_pending.store(false, std::memory_order_release);
				return;
			}
			const auto& front = m_joined_operations.front();
			if (!m_master.IsFree(front.ticks)) {
				if (refreshed) {
					return;
				}
				m_master.Refresh();
				refreshed = true;
				if (!m_master.IsFree(front.ticks)) {
					return;
				}
			}
			callback = std::move(m_joined_operations.front().callback);
			m_joined_operations.pop_front();
		}
		RunOperation(std::move(callback));
	}
}

#if defined(ANYPS5_KYTY)
static bool EarlyFlipEnabled() {
	static const bool enabled = [] {
		const char*            value = std::getenv("KYTY_EARLY_FLIP");
		const std::string_view text {value == nullptr ? "" : value};
		if (!text.empty() && text != "0" && text != "1") {
			EXIT("invalid KYTY_EARLY_FLIP: %s (0 or 1)\n", value);
		}
		return text != "0";
	}();
	return enabled;
}

void CommandScheduler::DeferFlipCompletion(Common::UniqueFunction<void>&& complete) {
	// flips belong to the graphics queue
	LaneScope scope(0);
	CheckActive();
	EXIT_IF(!complete);
	const uint64_t previous = std::exchange(m_last_flip_tick, CurrentTick());
	if (!m_flips_in_place && InPlaceMemory::Live() && previous < CurrentTick()) {
		if (EarlyFlipEnabled()) {
			DrainFlipCompletions();
		}
		m_flips_in_place = true;
	}
	if (m_flips_in_place && previous != 0 && previous < CurrentTick()) {
		const auto started = std::chrono::steady_clock::now();
		m_master.Wait(previous);
		InPlaceMemory::NoteBoundedFlip(static_cast<uint64_t>(
		    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count()));
	}
	if (!EarlyFlipEnabled() || m_flips_in_place) {
		QueuePriorityOperation(*m_lanes[0], std::move(complete));
		return;
	}
	std::call_once(m_flip_thread_once, [this] {
		m_flip_thread =
		    std::jthread([this](std::stop_token stop) { FlipCompletionThread(stop); });
	});
	Common::ScopedLock lock(m_flip_mutex);
	m_flip_completions.push_back({std::move(complete), m_last_flip_tick, previous});
	m_flips_pending.store(true, std::memory_order_release);
}

void CommandScheduler::FlipCompletionThread(std::stop_token stop) {
	for (;;) {
		FlipCompletion flip;
		{
			Common::UniqueLock lock(m_flip_mutex);
			if (!m_flip_changed.wait(lock, stop, [this]() KYTY_REQUIRES(m_flip_mutex) {
				    return !m_flip_completions.empty() &&
				           SubmittedTick(0) >= m_flip_completions.front().submitted_tick;
			    })) {
				return;
			}
			flip = std::move(m_flip_completions.front());
			m_flip_completions.pop_front();
			m_flips_pending.store(!m_flip_completions.empty(), std::memory_order_release);
			m_flip_running = true;
		}
		if (flip.previous_tick != 0) {
			m_master.Wait(flip.previous_tick);
			WaitPriorityOperations(flip.previous_tick);
		}
		RunOperation(std::move(flip.complete));
		{
			Common::ScopedLock lock(m_flip_mutex);
			m_flip_running = false;
		}
		m_flip_changed.notify_all();
	}
}

void CommandScheduler::DrainFlipCompletions() {
	Common::UniqueLock lock(m_flip_mutex);
	m_flip_changed.wait(lock, [this]() KYTY_REQUIRES(m_flip_mutex) { return m_flip_completions.empty() && !m_flip_running; });
}
#endif

Common::UniqueFunction<void>
CommandScheduler::TrackGuestOperation(Common::UniqueFunction<void>&& operation, uint64_t address,
                                      uint64_t size) {
	EXIT_IF(!operation);
	uint64_t id = 0;
	{
		Common::ScopedLock lock(m_guest_writes_mutex);
		id = ++m_next_guest_write;
		m_guest_writes.push_back(
		    {id, address, size > UINT64_MAX - address ? UINT64_MAX : address + size});
	}
	return [this, id, operation = std::move(operation)]() mutable {
		operation();
		Common::ScopedLock lock(m_guest_writes_mutex);
		const auto it = std::find_if(m_guest_writes.begin(), m_guest_writes.end(),
		                             [id](const GuestWrite& write) { return write.id == id; });
		EXIT_IF(it == m_guest_writes.end());
		m_guest_writes.erase(it);
	};
}

Common::UniqueFunction<void>
CommandScheduler::TrackGuestOperation(Common::UniqueFunction<void>&&                     operation,
                                      const std::vector<std::pair<uint64_t, uint64_t>>& ranges) {
	EXIT_IF(!operation);
	uint64_t id = 0;
	{
		Common::ScopedLock lock(m_guest_writes_mutex);
		id = ++m_next_guest_write;
		for (const auto& [address, size]: ranges) {
			m_guest_writes.push_back(
			    {id, address, size > UINT64_MAX - address ? UINT64_MAX : address + size});
		}
	}
	return [this, id, operation = std::move(operation)]() mutable {
		operation();
		Common::ScopedLock lock(m_guest_writes_mutex);
		std::erase_if(m_guest_writes, [id](const GuestWrite& write) { return write.id == id; });
	};
}

#if defined(ANYPS5_KYTY)
uint64_t CommandScheduler::NewestPendingGuestOperation(uint64_t address, uint64_t size,
                                                        uint64_t after) {
	const auto      end = size > UINT64_MAX - address ? UINT64_MAX : address + size;
	Common::ScopedLock lock(m_guest_writes_mutex);
	for (auto it = m_guest_writes.rbegin(); it != m_guest_writes.rend() && it->id > after; ++it) {
		if (it->begin < end && address < it->end) {
			return it->id;
		}
	}
	return 0;
}
#endif

bool CommandScheduler::HasPendingGuestOperations(uint64_t address, uint64_t size) {
	const auto      end = size > UINT64_MAX - address ? UINT64_MAX : address + size;
	Common::ScopedLock lock(m_guest_writes_mutex);
	return std::any_of(m_guest_writes.begin(), m_guest_writes.end(), [&](const GuestWrite& write) {
		return write.begin < end && address < write.end;
	});
}

void CommandScheduler::QueueOperation(LaneState& lane, Common::UniqueFunction<void>&& operation) {
	EXIT_IF(!Active(lane.index));
	EXIT_IF(!operation);
	Common::UniqueLock lock(m_operation_mutex);
	if (m_operation_state == OperationState::Open) {
		lane.pending_operations.push({std::move(operation), m_master.CurrentTick(lane.index)});
		if (lane.pending_operations.size() == 1) {
			lane.pending_front_tick.store(lane.pending_operations.front().tick,
			                              std::memory_order_release);
		}
		return;
	}
	if (g_deferred_callback_scheduler == this) {
		lock.unlock();
		operation();
		return;
	}
	m_operation_available.wait(lock.Native(),
	                           [this]() KYTY_REQUIRES(m_operation_mutex) { return m_operation_state == OperationState::Closed; });
	lock.unlock();
	operation();
}

void CommandScheduler::QueuePriorityOperation(LaneState& lane, Common::UniqueFunction<void>&& operation) {
	EXIT_IF(!Active(lane.index));
	EXIT_IF(!operation);
	Common::UniqueLock lock(m_operation_mutex);
	if (m_operation_state == OperationState::Open) {
		lane.priority_operations.push({std::move(operation), m_master.CurrentTick(lane.index)});
		lock.unlock();
		lane.priority_changed.notify_all();
		return;
	}
	if (g_deferred_callback_scheduler == this) {
		lock.unlock();
		operation();
		return;
	}
	m_operation_available.wait(lock.Native(),
	                           [this]() KYTY_REQUIRES(m_operation_mutex) { return m_operation_state == OperationState::Closed; });
	lock.unlock();
	operation();
}

bool CommandScheduler::HasPendingPriorityOperations() {
	Common::ScopedLock lock(m_operation_mutex);
	for (uint32_t index = 0; index < m_lane_count; index++) {
		const auto& lane = *m_lanes[index];
		if (!lane.priority_operations.empty() || lane.priority_active_tick != 0) {
			return true;
		}
	}
	return false;
}

void CommandScheduler::PriorityOperationsThread(LaneState& lane, std::stop_token stop) {
	// operations deferred on a lane see that lane as their own
	MasterSemaphore::SetCurrentLane(lane.index);
	while (!stop.stop_requested()) {
		PendingOperation operation;
		{
			Common::UniqueLock lock(m_operation_mutex);
			lane.priority_changed.wait(lock.Native(), [&lane, &stop]() {
				return stop.stop_requested() || !lane.priority_operations.empty();
			});
			if (stop.stop_requested()) {
				return;
			}
			operation = std::move(lane.priority_operations.front());
			lane.priority_operations.pop();
			lane.priority_active_tick = operation.tick;
		}
		m_master.Wait(operation.tick);
		if (!stop.stop_requested()) {
			RunOperation(std::move(operation.callback));
		}
		{
			Common::ScopedLock lock(m_operation_mutex);
			lane.priority_active_tick = 0;
		}
		lane.priority_changed.notify_all();
	}
}

void CommandScheduler::DrainPriorityOperations() {
	EXIT_IF(g_deferred_callback_scheduler == this);
	for (uint32_t index = 0; index < m_lane_count; index++) {
		auto&              lane = *m_lanes[index];
		Common::UniqueLock lock(m_operation_mutex);
		lane.priority_changed.wait(lock.Native(), [&lane]() {
			return lane.priority_operations.empty() && lane.priority_active_tick == 0;
		});
	}
}

void CommandScheduler::WaitPriorityOperations(uint64_t tick) {
	const auto index = TickLane(tick);
	EXIT_IF(index >= m_lane_count);
	WaitPriorityOperations(*m_lanes[index], tick);
}

void CommandScheduler::WaitPriorityOperations(LaneState& lane, uint64_t tick) {
	EXIT_IF(g_deferred_callback_scheduler == this);
#if defined(ANYPS5_KYTY)
	if (tick >= m_master.CurrentTick(lane.index) && Active(lane.index) && !lane.command.IsInvalid() &&
	    GuestGpu::IsGpuThread()) {
		bool pending = false;
		{
			Common::ScopedLock lock(m_operation_mutex);
			pending = !lane.priority_operations.empty() || lane.priority_active_tick != 0;
		}
		if (pending) {
			LaneScope scope(lane.index);
			lane.command.EndRendering();
			Flush();
		}
	}
#endif
	Common::UniqueLock lock(m_operation_mutex);
	lane.priority_changed.wait(lock.Native(), [&lane, tick]() {
		const bool active_before_or_at =
		    lane.priority_active_tick != 0 && lane.priority_active_tick <= tick;
		const bool queued_before_or_at =
		    !lane.priority_operations.empty() && lane.priority_operations.front().tick <= tick;
		return !active_before_or_at && !queued_before_or_at;
	});
}

void CommandScheduler::RunOperation(Common::UniqueFunction<void>&& operation) {
	auto* previous                = g_deferred_callback_scheduler;
	g_deferred_callback_scheduler = this;
	operation();
	g_deferred_callback_scheduler = previous;
}

bool CommandScheduler::IsFree(uint64_t tick) {
	if (m_master.IsFree(tick)) {
		return true;
	}
	const auto index = TickLane(tick);
	if (index >= m_lane_count) {
		return true;
	}
	m_master.Refresh(index);
	return m_master.IsFree(tick);
}

void CommandScheduler::CheckActive() const {
	EXIT_IF(!Active());
}

CommandBuffer& CommandScheduler::Current() {
	auto& lane = CurrentLaneState();
	EXIT_IF(lane.command.IsInvalid());
	if (!lane.recorded.load(std::memory_order_relaxed)) {
		lane.recorded.store(true, std::memory_order_relaxed);
	}
	return lane.command;
}

CommandBuffer& CommandScheduler::BeginCommand() {
	auto& lane = CurrentLaneState();
	EXIT_IF(!lane.command.IsInvalid());
	if (m_deferred) {
		lane.command.m_open = true;
	} else {
		lane.command.m_buffer = lane.command_pool.Commit();
	}
	lane.command.Begin();
	lane.dynamic_state.Invalidate();
	lane.recorded.store(false, std::memory_order_relaxed);
	return lane.command;
}

// yotei/debug-markers KYTY_SUBMIT_STATS=1: submits per frame by caller (dladdr of the return addresses 3 and 4 frames up),
// top 10 every 10 s as [kyty-submits]
namespace {
struct SubmitCaller {
	void*    a = nullptr;
	void*    b = nullptr;
	uint64_t n = 0;
};
std::mutex                g_submit_mutex;
std::vector<SubmitCaller> g_submit_callers;
int64_t                   g_submit_last = 0;
uint64_t                  g_submit_frames_at = 0;
bool SubmitStatsOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_SUBMIT_STATS");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
std::string SubmitSym(void* address) {
	Dl_info info {};
	if (address != nullptr && dladdr(address, &info) != 0 && info.dli_sname != nullptr) {
		int   status    = 0;
		char* demangled = abi::__cxa_demangle(info.dli_sname, nullptr, nullptr, &status);
		std::string name = status == 0 && demangled != nullptr ? demangled : info.dli_sname;
		std::free(demangled);
		if (const auto paren = name.find('('); paren != std::string::npos) name.resize(paren);
		return fmt::format("{}+0x{:x}", name, static_cast<const char*>(address) - static_cast<const char*>(info.dli_saddr));
	}
	if (address != nullptr && dladdr(address, &info) != 0 && info.dli_fname != nullptr) {
		const char* base = std::strrchr(info.dli_fname, '/');
		return fmt::format("{}+0x{:x}", base != nullptr ? base + 1 : info.dli_fname,
		                   static_cast<const char*>(address) - static_cast<const char*>(info.dli_fbase));
	}
	return fmt::format("{}", address);
}
void NoteSubmitCaller(uint64_t frame) {
	void*     frames[6] {};
	const int depth = backtrace(frames, 6);
	void*     a     = depth > 2 ? frames[2] : nullptr;
	void*     b     = depth > 3 ? frames[3] : nullptr;
	std::lock_guard lock(g_submit_mutex);
	auto found = std::ranges::find_if(g_submit_callers, [&](const SubmitCaller& c) { return c.a == a && c.b == b; });
	if (found == g_submit_callers.end()) {
		g_submit_callers.push_back({a, b, 0});
		found = g_submit_callers.end() - 1;
	}
	found->n++;
	const auto now = Common::SteadyNs();
	if (g_submit_last == 0) {
		g_submit_last      = now;
		g_submit_frames_at = frame;
		return;
	}
	if (now - g_submit_last < 10000000000ll) return;
	const double frames_n = static_cast<double>(std::max<uint64_t>(frame - g_submit_frames_at, 1));
	g_submit_last      = now;
	g_submit_frames_at = frame;
	std::ranges::sort(g_submit_callers, [](const SubmitCaller& x, const SubmitCaller& y) { return x.n > y.n; });
	uint64_t total = 0;
	for (const auto& c: g_submit_callers) total += c.n;
	std::string out = fmt::format("[kyty-submits] {:.1f} submits per frame over {:.0f} frames; by caller:", static_cast<double>(total) / frames_n, frames_n);
	for (size_t i = 0; i < g_submit_callers.size() && i < 10; i++) {
		const auto& c = g_submit_callers[i];
		out += fmt::format(" {:.1f} {} <- {};", static_cast<double>(c.n) / frames_n, SubmitSym(c.a), SubmitSym(c.b));
	}
	g_submit_callers.clear();
	std::fprintf(stderr, "%s\n", out.c_str());
}
}

uint64_t CommandScheduler::Submit(SubmitInfo submit) {
	if (SubmitStatsOn()) NoteSubmitCaller(m_context.FrameNumber());
	auto& lane = CurrentLaneState();
	EXIT_IF(lane.command.IsInvalid());
	if (lane.index == 0) {
		TranslatedFlushPending(this, 2);   // sr64fa: a batched translated dispatch goes into this submit (write ticks)
	}
	if (m_join_lane != NoJoin && m_join_lane != lane.index) {
		// another lane changed shared state: this submission waits for it
		CompleteJoin();
	}
	if (m_pre_submit_hook != nullptr) {
		m_pre_submit_hook(m_pre_submit_hook_data, lane.command);
	}
	if (m_submit_hook != nullptr) {
		m_submit_hook(m_submit_hook_data, lane.command);
	}
	if (InPlaceMemory::Live()) {
		lane.command.EndRendering();
		vk::MemoryBarrier host {};
		host.srcAccessMask = vk::AccessFlagBits::eMemoryWrite;
		host.dstAccessMask = vk::AccessFlagBits::eHostRead | vk::AccessFlagBits::eHostWrite;
		lane.command.Handle().pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands, vk::PipelineStageFlagBits::eHost, {},
		                                      1, &host, 0, nullptr, 0, nullptr);
	}
	bool waited = false;
	for (uint32_t other = 0; other < m_lane_count; other++) {
		if (lane.cross_waits[other] != 0) {
			submit.AddWait(m_master.Handle(other), lane.cross_waits[other]);
			lane.cross_waits[other] = 0;
			waited                  = true;
		}
	}
	lane.stat_submits++;
	lane.stat_cross_waits += waited ? 1 : 0;
	if (m_lane_count > 1 && lane.index == 0) {
		static auto last_log = std::chrono::steady_clock::now();
		if (const auto now = std::chrono::steady_clock::now(); now - last_log >= std::chrono::seconds(10)) {
			std::string line;
			for (uint32_t index = 0; index < m_lane_count; index++) {
				auto& stats = *m_lanes[index];
				line += " lane " + std::to_string(index) + ": " + std::to_string(stats.stat_submits) + " submits, " +
				        std::to_string(stats.stat_cross_waits) + " waiting for another lane;";
				stats.stat_submits     = 0;
				stats.stat_cross_waits = 0;
			}
			std::fprintf(stderr, "[kyty-lanes] last %.0f s:%s\n", std::chrono::duration<double>(now - last_log).count(),
			             line.c_str());
			last_log = now;
		}
	}

	lane.command.End();
	lane.recorded.store(false, std::memory_order_relaxed);
	const auto tick = m_master.NextTick(lane.index);
	if (m_deferred) {
		auto* recorded = lane.stream.RecordSpecial<RecordedSubmit>(CommandStream::RecordKind::Submit);
		lane.stream.ResetBoundState();
		recorded->info = submit;
		recorded->tick = tick;
		recorded->host_copies = m_host_copies != nullptr ? m_host_copies->Flush() : 0;
		lane.stream.Publish();
		lane.command.m_open = false;
		return tick;
	}

	QueueSubmit(lane, lane.command.m_buffer, submit, tick);
	lane.command.m_buffer = nullptr;
	return tick;
}

void CommandScheduler::QueueSubmit(LaneState& lane, vk::CommandBuffer buffer, SubmitInfo& submit, uint64_t tick) {
	EXIT_IF(lane.queue == nullptr);
	submit.AddSignal(m_master.Handle(lane.index), tick);

	vk::TimelineSemaphoreSubmitInfo timeline_info {};
	timeline_info.waitSemaphoreValueCount   = submit.num_wait_semaphores;
	timeline_info.pWaitSemaphoreValues      = submit.wait_ticks.data();
	timeline_info.signalSemaphoreValueCount = submit.num_signal_semaphores;
	timeline_info.pSignalSemaphoreValues    = submit.signal_ticks.data();

	vk::SubmitInfo submit_info {};
	submit_info.pNext                = &timeline_info;
	submit_info.waitSemaphoreCount   = submit.num_wait_semaphores;
	submit_info.pWaitSemaphores      = submit.wait_semaphores.data();
	submit_info.pWaitDstStageMask    = submit.wait_stages.data();
	submit_info.commandBufferCount   = buffer != nullptr ? 1 : 0;
	submit_info.pCommandBuffers      = buffer != nullptr ? &buffer : nullptr;
	submit_info.signalSemaphoreCount = submit.num_signal_semaphores;
	submit_info.pSignalSemaphores    = submit.signal_semaphores.data();

	vk::Result result;
	{
		Common::LockGuard lock(lane.queue_mutex);
		result = lane.queue.submit(1, &submit_info, nullptr);
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::QueueSubmits);

	if (result != vk::Result::eSuccess) {
		EXIT("vkQueueSubmit failed: %s, tick=%" PRIu64 " (lane %u)\n", vk::to_string(result).c_str(), tick, lane.index);
	}
	lane.submitted_tick.store(tick, std::memory_order_release);
#if defined(ANYPS5_KYTY)
	if (lane.index == 0 && m_flips_pending.load(std::memory_order_acquire)) {
		{
			Common::ScopedLock lock(m_flip_mutex);
		}
		m_flip_changed.notify_all();
	}
#endif
}

void CommandScheduler::RecordingThread(LaneState& lane) {
	// causal profiling: KYTY_DELAY_RECORD_NS per replayed command
	KYTY_PROFILER_THREAD("Thread_GpuRecord");
	Config::ConfigureGpuStageThread(Config::GpuStageThread::Recording);
	MasterSemaphore::SetCurrentLane(lane.index);
	vk::CommandBuffer buffer       = nullptr;
	size_t            buffer_index = 0;
	const auto        acquire      = [&lane, &buffer, &buffer_index] {
		if (buffer == nullptr) {
			std::tie(buffer, buffer_index) = lane.command_pool.CommitDeferred();
			vk::CommandBufferBeginInfo begin_info {};
			begin_info.flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit;
			EXIT_NOT_IMPLEMENTED(buffer.begin(&begin_info) != vk::Result::eSuccess);
		}
		return buffer;
	};
	for (;;) {
		auto chunk = lane.chunk_queue.Pop();
		if (chunk == nullptr) {
			break;
		}
		Common::StageDelay(Common::DelayStage::Record, chunk->used / 64u);   // per 64 bytes of recorded commands
		CommandStream::Replay(*chunk, acquire, [&](const CommandStream::Entry& entry) {
			EXIT_IF(entry.kind != CommandStream::RecordKind::Submit);
			SubmitRecorded(lane, buffer, buffer_index,
			               *static_cast<const RecordedSubmit*>(entry.Payload()));
		});
		lane.chunk_queue.Recycle(std::move(chunk));
	}
	EXIT_IF(buffer != nullptr);
}

void CommandScheduler::SubmitRecorded(LaneState& lane, vk::CommandBuffer& buffer, size_t buffer_index,
                                      const RecordedSubmit& recorded) {
	if (buffer != nullptr) {
		EXIT_NOT_IMPLEMENTED(buffer.end() != vk::Result::eSuccess);
	}
	if (m_host_copies != nullptr) {
		m_host_copies->WaitFor(recorded.host_copies);
	}
	auto submit = recorded.info;
	QueueSubmit(lane, buffer, submit, recorded.tick);
	if (buffer != nullptr) {
		lane.command_pool.Retire(buffer_index, recorded.tick);
		buffer = nullptr;
	}
}

void CommandScheduler::BeginNext(LaneState& lane) {
	EXIT_IF(!Active(lane.index));
	LaneScope scope(lane.index);
	BeginCommand();
}

}
