#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_

#include "common/common.h"
#include "common/threadSafety.h"
#include "common/uniqueFunction.h"
#include "graphics/host_gpu/renderer/dynamicState.h"
#include "graphics/host_gpu/renderer/hostCopyQueue.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"
#include "graphics/host_gpu/renderer/render.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <utility>
#include <vector>

#if defined(ANYPS5_KYTY)
#include <deque>
#endif

namespace Libs::Graphics {

// Lanes (async overlap, KYTY_LANES): one scheduler object, one lane per Vulkan queue. Lane 0 is the graphics queue,
// lanes 1.. are queues of the compute family that the guest's asynchronous compute queues are routed to. Each lane
// has its own command stream, recording thread, command buffers, dynamic state, timeline semaphore (ticks carry
// their lane, see MasterSemaphore), deferred operations and priority-operation thread. The execution thread selects
// the lane of each guest operation (SelectLane); Current(), CurrentTick(), Flush(), Submit(), DeferOperation() and
// everything Kyty's caches record for the operation then use that lane, so a routed operation's uploads, copies and
// layout changes go into its own queue's stream. Wait(), IsFree() and WaitPriorityOperations() go to the lane of the
// tick. Ordering between lanes is explicit: WaitOnLane() makes the current lane's next submission wait for a tick of
// another lane (guest synchronization between the guest's queues). With one lane everything is as before.
class CommandScheduler {
public:
	CommandScheduler(RenderContext& context, GraphicContext& graphics,
	                 bool deferred_recording = false);
	~CommandScheduler();
	KYTY_CLASS_NO_COPY(CommandScheduler);

	// lanes 1..count-1 on graphics.compute_queues (called once, before the first Begin)
	void                   SetLaneCount(uint32_t count);
	[[nodiscard]] uint32_t LaneCount() const noexcept { return m_lane_count; }
	[[nodiscard]] static uint32_t CurrentLane() noexcept { return MasterSemaphore::CurrentLane(); }
	// execution thread: the lane the following recording goes to
	static void SelectLane(uint32_t lane) noexcept { MasterSemaphore::SetCurrentLane(lane); }
	// the current lane's next submission waits until the GPU reached `tick` of another lane (published first if it
	// is still open); with commands already recorded in the current lane they are submitted first, so only the
	// commands recorded from now on wait
	void WaitOnLane(uint64_t tick, bool split = true);
	// submits the lane's open command buffer if it has any commands (execution thread)
	void FlushLane(uint32_t lane);
	void FlushAllLanes();
	// the current lane's next submission waits for each other lane's tick in `ticks` (see WaitOnLane)
	void WaitOnLanes(const LaneTicks& ticks);
	// every lane's newest tick with recorded work: the open tick when commands were recorded into it, else the last
	// submitted one (what "all work so far" waits for)
	[[nodiscard]] LaneTicks RecordedTicks() const noexcept;
	// a change of state every lane reads (the BDA page table): the current lane's next commands wait for all other
	// lanes' recorded work, and the other lanes' next submissions wait for the current lane's work up to then
	// (completed when another lane submits). Execution thread.
	void JoinLanes();
	[[nodiscard]] uint64_t JoinCount() const noexcept { return m_join_count; }

	// selects a lane for a scope: work of one lane done from another lane's context (execution thread)
	class LaneScope {
	public:
		explicit LaneScope(uint32_t lane) noexcept: m_previous(MasterSemaphore::CurrentLane()) {
			MasterSemaphore::SetCurrentLane(lane);
		}
		~LaneScope() { MasterSemaphore::SetCurrentLane(m_previous); }
		LaneScope(const LaneScope&)            = delete;
		LaneScope& operator=(const LaneScope&) = delete;

	private:
		uint32_t m_previous;
	};

	// lane-aware tick tests (ticks carry their lane): the tick's lane has not submitted it yet / has not handed it
	// to vkQueueSubmit yet
	[[nodiscard]] bool IsOpen(uint64_t tick) const noexcept {
		return TickLane(tick) < m_lane_count && tick >= m_master.CurrentTick(TickLane(tick));
	}
	[[nodiscard]] bool IsOpen(const LaneTicks& ticks) const noexcept;
	[[nodiscard]] bool IsUnsubmitted(uint64_t tick) const noexcept {
		return TickLane(tick) < m_lane_count && tick > SubmittedTick(TickLane(tick));
	}
	[[nodiscard]] bool IsUnsubmitted(const LaneTicks& ticks) const noexcept;
	[[nodiscard]] bool IsFree(const LaneTicks& ticks);
	void               Wait(const LaneTicks& ticks);
	void               WaitPriorityOperations(const LaneTicks& ticks);

	void           Begin(const HW::Context& registers, const HW::UserConfig& user_config,
	                     const HW::Shader& shaders);
	void           EndRendering() { CurrentLaneState().command.EndRendering(); }
	void           Flush();
	void           Flush(SubmitInfo& submit);
	void           Finish();
	CommandBuffer& BeginCommand();
	uint64_t       Submit(SubmitInfo submit = {});
	void                      Shutdown();
	void                      Wait(uint64_t tick);
	void                      PopPendingOperations();
	void                      DrainPriorityOperations();
	[[nodiscard]] bool HasPendingGuestOperations(uint64_t address, uint64_t size);
	void               WaitPriorityOperations(uint64_t tick);
	void DeferOperation(Common::UniqueFunction<void>&& operation, uint64_t address = 0,
	                    uint64_t size = UINT64_MAX);
	void DeferPriorityOperation(Common::UniqueFunction<void>&& operation, uint64_t address = 0,
	                            uint64_t size = UINT64_MAX);
	void DeferPriorityOperation(Common::UniqueFunction<void>&&                     operation,
	                            const std::vector<std::pair<uint64_t, uint64_t>>& ranges);
#if defined(ANYPS5_KYTY)
	void DeferPriorityOperationAfter(uint64_t tick, Common::UniqueFunction<void>&& operation,
	                                 uint64_t address, uint64_t size);
	[[nodiscard]] uint64_t NewestPendingGuestOperation(uint64_t address, uint64_t size,
	                                                   uint64_t after);
#endif
	void DeferHostOperation(Common::UniqueFunction<void>&& operation, bool priority = false);
#if defined(ANYPS5_KYTY)
	void DeferFlipCompletion(Common::UniqueFunction<void>&& complete);
#endif
	[[nodiscard]] bool HasPendingPriorityOperations();
	[[nodiscard]] static bool InDeferredOperation() noexcept;

	[[nodiscard]] bool Active() const noexcept { return Active(CurrentLane()); }
	[[nodiscard]] bool Active(uint32_t lane) const noexcept {
		return lane < m_lane_count && m_lanes[lane]->command.m_registers != nullptr;
	}
	void                           CheckActive() const;
	CommandBuffer&                 Current();
	[[nodiscard]] uint64_t         CurrentTick() const noexcept { return m_master.CurrentTick(); }
	[[nodiscard]] bool             IsFree(uint64_t tick);
	[[nodiscard]] MasterSemaphore& GetMasterSemaphore() noexcept { return m_master; }
	[[nodiscard]] DynamicState&    GetDynamicState() noexcept { return CurrentLaneState().dynamic_state; }
	[[nodiscard]] DynamicState&    GetDynamicState(uint32_t lane) noexcept { return m_lanes[lane]->dynamic_state; }
	[[nodiscard]] uint64_t SubmittedTick() const noexcept { return SubmittedTick(CurrentLane()); }
	[[nodiscard]] uint64_t SubmittedTick(uint32_t lane) const noexcept {
		return m_lanes[lane]->submitted_tick.load(std::memory_order_acquire);
	}
	[[nodiscard]] RenderContext&   Context() const noexcept { return m_context; }
	[[nodiscard]] GraphicContext&  Graphics() const noexcept { return m_graphics; }
	[[nodiscard]] HostCopyQueue* HostCopies() noexcept { return m_host_copies.get(); }
	using SubmitHook = void (*)(void* userdata, CommandBuffer& command);
	void SetSubmitHook(SubmitHook hook, void* userdata) noexcept {
		m_submit_hook      = hook;
		m_submit_hook_data = userdata;
	}
	// runs before the submit hook: work that has to be recorded into the command buffer before it is submitted (the
	// translated-dispatch bypass flush, translatedBypass.h)
	void SetPreSubmitHook(SubmitHook hook, void* userdata) noexcept {
		m_pre_submit_hook      = hook;
		m_pre_submit_hook_data = userdata;
	}

private:
	struct LaneState;
	void QueueOperation(LaneState& lane, Common::UniqueFunction<void>&& operation);
	void QueuePriorityOperation(LaneState& lane, Common::UniqueFunction<void>&& operation);
	Common::UniqueFunction<void> TrackGuestOperation(Common::UniqueFunction<void>&& operation,
	                                                 uint64_t address, uint64_t size);
	Common::UniqueFunction<void> TrackGuestOperation(Common::UniqueFunction<void>&&                     operation,
	                                                 const std::vector<std::pair<uint64_t, uint64_t>>& ranges);

	class CommandPool {
	public:
		CommandPool(GraphicContext& graphics, MasterSemaphore& master, uint32_t family, uint32_t lane);
		~CommandPool();
		KYTY_CLASS_NO_COPY(CommandPool);

		vk::CommandBuffer Commit();
		[[nodiscard]] std::pair<vk::CommandBuffer, size_t> CommitDeferred();
		void                                               Retire(size_t index, uint64_t tick);

	private:
		static constexpr size_t GrowStep = 4;

		size_t Grow();
		size_t Acquire(uint64_t busy_until);

		GraphicContext&                m_graphics;
		MasterSemaphore&               m_master;
		const uint32_t                 m_lane;
		vk::CommandPool                m_pool = nullptr;
		std::vector<vk::CommandBuffer> m_buffers;
		std::vector<uint64_t>          m_ticks;
		size_t                         m_hint = 0;
	};

	enum class OperationState { Open, Draining, Closed };

	struct PendingOperation {
		Common::UniqueFunction<void> callback;
		uint64_t                     tick = 0;
	};

	struct RecordedSubmit {
		SubmitInfo info;
		uint64_t   tick            = 0;
		uint64_t   host_copies     = 0;
	};

	struct LaneState {
		LaneState(CommandScheduler& owner, uint32_t index, uint32_t family, vk::Queue queue,
		          Common::Mutex& queue_mutex);
		KYTY_CLASS_NO_COPY(LaneState);

		const uint32_t               index;
		vk::Queue                    queue;
		Common::Mutex&               queue_mutex;
		CommandPool                  command_pool;
		CommandChunkQueue            chunk_queue;
		CommandStream                stream;
		CommandBuffer                command;
		DynamicState                 dynamic_state;
		std::queue<PendingOperation> pending_operations;     // guarded by m_operation_mutex
		std::atomic<uint64_t>        pending_front_tick {UINT64_MAX};
		std::atomic<uint64_t>        submitted_tick {0};
		std::atomic<uint32_t>        pending_skips {0};
		std::queue<PendingOperation> priority_operations;    // guarded by m_operation_mutex
		uint64_t                     priority_active_tick = 0;   // guarded by m_operation_mutex
		std::condition_variable      priority_changed;
		// ticks of other lanes the next submission of this lane waits for (execution thread)
		std::array<uint64_t, MaxLanes> cross_waits {};
		// commands were recorded into the open command buffer since it began (written by the execution thread)
		std::atomic<bool>            recorded {false};
		// statistics ([kyty-lanes] every 10 s): submissions, and submissions that waited for another lane
		uint64_t                     stat_submits     = 0;
		uint64_t                     stat_cross_waits = 0;
		std::jthread                 priority_thread;
		std::jthread                 recording_thread;
	};

	[[nodiscard]] LaneState&       CurrentLaneState() noexcept { return *m_lanes[CurrentLane()]; }
	[[nodiscard]] const LaneState& CurrentLaneState() const noexcept { return *m_lanes[CurrentLane()]; }
	[[nodiscard]] LaneState&       TickLaneState(uint64_t tick) noexcept { return *m_lanes[TickLane(tick)]; }
	void StartLaneThreads(LaneState& lane);
	void FlushLaneForWait(uint32_t lane);
	void BeginNext(LaneState& lane);
	void RecordingThread(LaneState& lane);
	void SubmitRecorded(LaneState& lane, vk::CommandBuffer& buffer, size_t buffer_index,
	                    const RecordedSubmit& recorded);
	void QueueSubmit(LaneState& lane, vk::CommandBuffer buffer, SubmitInfo& submit, uint64_t tick);
	void PriorityOperationsThread(LaneState& lane, std::stop_token stop);
	void RunOperation(Common::UniqueFunction<void>&& operation);
	void PopPendingOperations(LaneState& lane);
	void WaitPriorityOperations(LaneState& lane, uint64_t tick);
#if defined(ANYPS5_KYTY)
	struct FlipCompletion {
		Common::UniqueFunction<void> complete;
		uint64_t                     submitted_tick = 0;
		uint64_t                     previous_tick  = 0;
	};
	void FlipCompletionThread(std::stop_token stop);
	void DrainFlipCompletions();
#endif

	MasterSemaphore              m_master;
	RenderContext&               m_context;
	GraphicContext&              m_graphics;
	const bool                   m_deferred;
	std::array<std::unique_ptr<LaneState>, MaxLanes> m_lanes;
	uint32_t                     m_lane_count = 1;
	// KYTY_LANES: host operations that release resources run once no lane can still use them (all lanes' work
	// recorded before them is complete); guarded by m_operation_mutex
	struct JoinedOperation {
		Common::UniqueFunction<void> callback;
		LaneTicks                    ticks;
	};
	std::deque<JoinedOperation>  m_joined_operations;
	static constexpr uint32_t    NoJoin     = UINT32_MAX;
	uint32_t                     m_join_lane = NoJoin;   // the lane whose work the other lanes must wait for next
	uint64_t                     m_join_count = 0;
	void                         CompleteJoin();
	std::atomic<bool>            m_joined_pending {false};
	void                         PopJoinedOperations();
	Common::AnnotatedMutex       m_operation_mutex;
	std::condition_variable      m_operation_available;
	OperationState               m_operation_state KYTY_GUARDED_BY(m_operation_mutex) = OperationState::Open;
	struct GuestWrite {
		uint64_t id    = 0;
		uint64_t begin = 0;
		uint64_t end   = 0;
	};
	Common::AnnotatedMutex       m_guest_writes_mutex;
	std::vector<GuestWrite>      m_guest_writes KYTY_GUARDED_BY(m_guest_writes_mutex);
	uint64_t                     m_next_guest_write KYTY_GUARDED_BY(m_guest_writes_mutex) = 0;
	std::unique_ptr<HostCopyQueue> m_host_copies;
	SubmitHook                     m_submit_hook      = nullptr;
	void*                          m_submit_hook_data = nullptr;
	SubmitHook                     m_pre_submit_hook      = nullptr;
	void*                          m_pre_submit_hook_data = nullptr;
#if defined(ANYPS5_KYTY)
	Common::AnnotatedMutex      m_flip_mutex;
	std::condition_variable_any m_flip_changed;
	std::deque<FlipCompletion>  m_flip_completions KYTY_GUARDED_BY(m_flip_mutex);
	std::atomic<bool>           m_flips_pending {false};
	bool                        m_flip_running KYTY_GUARDED_BY(m_flip_mutex) = false;
	uint64_t                    m_last_flip_tick = 0;
	bool                        m_flips_in_place = false;
	std::once_flag              m_flip_thread_once;
	std::jthread                m_flip_thread;
#endif
};

}

#endif
