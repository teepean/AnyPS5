#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRUN_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_GRAPHICSRUN_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/spscQueue.h"
#include "common/threads.h"
#include "common/uniqueFunction.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/scout.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <semaphore>
#include <span>
#include <thread>
#include <set>
#include <vector>

namespace Libs::Graphics {

class RenderContext;

class GuestGpu final {
public:
	explicit GuestGpu(RenderContext& renderer);
	~GuestGpu();
	KYTY_CLASS_NO_COPY(GuestGpu);

	void               Shutdown();
	[[nodiscard]] bool IsStopping();
	void               SendCommand(Common::UniqueFunction<void>&& command);
	void               SendCommandSync(Common::UniqueFunction<void>&& command);
	void SendUrgentCommandSync(Common::UniqueFunction<void>&& command, bool drain_copies = true);
	void SendReadbackCommandSync(Common::UniqueFunction<void>&& command);
	[[nodiscard]] bool PostReadbackCommand(Common::UniqueFunction<void>&& command);
	uint64_t WaitForOrderedOperations(uint64_t begin, uint64_t end);
	void NoteOrderedSequence(uint64_t sequence) noexcept { m_cp_ordered = std::max(m_cp_ordered, sequence); }

	void Submit(std::span<const uint32_t> commands);
	void SubmitCompute(uint32_t queue, std::span<const uint32_t> commands);
	void SubmitFlipPreparation(uint64_t request_id);
	void SuspendPoint();
#if defined(ANYPS5_KYTY)
	void NoteFrameSubmitted();
#endif
	void              WaitForIdle();
	[[nodiscard]] int GetFrameNum() const;

	[[nodiscard]] static bool IsGpuThread() noexcept;
	[[nodiscard]] static bool IsCommandProcessorThread() noexcept;
	static void RunUrgentCommandsWhileWaiting();

	[[nodiscard]] bool Pipelined() const noexcept { return m_pipelined; }
	[[nodiscard]] uint64_t NextSequence() const noexcept { return m_emitted + 1; }
	[[nodiscard]] bool     PriorityParseOn() const noexcept { return m_priority_parse; }
	uint64_t               EmitOperation(GpuOperation&& operation);
	void NoteGuestWrite(uint64_t sequence, uint64_t address, uint64_t size, const void* value, uint32_t lane = 0);
	void ReadDecisionMemory(const volatile void* address, void* value, size_t size);
	void ReadDecisionMemoryImpl(const volatile void* address, void* value, size_t size);
	// sr64-9f KYTY_DECISION_ASYNC=1 (parse thread): false when reading the decision value would wait for the GPU; a
	// helper thread then makes it readable and the caller suspends only its queue (retried like a blocked WAIT_REG_MEM)
	[[nodiscard]] bool DecisionReady(const volatile void* address, size_t size);
	// KYTY_LANES (parse thread): the writers of the values that decision reads saw since the last clear, as waits on
	// their lanes; a queue's satisfied wait hands them to its next operation
	void ClearDecisionWaits() noexcept { m_decision_waits = {}; }
	void TakeDecisionWaits(GpuLaneWaits& into) noexcept {
		into.Merge(m_decision_waits);
		m_decision_waits = {};
	}
	// a memory semaphore signal: waiters wait for the signalling queue's operations up to `sequence`
	void NoteSemaphoreSignal(uint64_t address, uint32_t lane, uint64_t sequence);
	void TakeSemaphoreWaits(uint64_t address, GpuLaneWaits& into) const;
	// execution thread: the tick (lane-tagged) an executed operation recorded into
	static void NoteExecutedTick(uint64_t sequence, uint64_t tick) noexcept;
	[[nodiscard]] static uint64_t ExecutedTick(uint64_t sequence) noexcept;
	// sr64-9f KYTY_PRIORITY_PARSE_THREAD: a parse thread waiting for execution gives up the parse lock meanwhile
	void                   WaitForExecution(uint64_t sequence) { ParseUnlockedWaitFor(sequence); }
	void WaitForExecution() { ParseUnlockedWaitFor(m_emitted); }
	void ParseUnlockedWaitFor(uint64_t sequence);
	[[nodiscard]] static bool IsPriorityQueueId(uint32_t queue_id);
#if defined(ANYPS5_KYTY)
	void NoteBlockedWait(uint64_t address, uint64_t size, uint64_t reference, uint64_t mask,
	                     uint32_t function);
	void NoteBlockedRewind(uint64_t control);
#else
	void NoteBlockedWait(uint64_t address, uint64_t size);
#endif
	[[nodiscard]] bool OtherQueueWaitsOn(uint64_t address, uint64_t size) const;
	[[nodiscard]] bool SubmissionsWaiting() const noexcept { return m_waiting_submissions.load(std::memory_order_relaxed) != 0; }
	// KYTY_PARSE_RING_YIELD (libprosperopkg-80): the newest executed operation sequence, and whether a queue other than
	// the one being parsed has a submission the parse thread could take now (not blocked on a wait)
	[[nodiscard]] uint64_t ExecutedSequence() const noexcept { return m_executed.Load(); }
	[[nodiscard]] bool     OtherQueueReady(uint64_t max_dwords = UINT64_MAX);
	[[nodiscard]] bool     PriorityQueueReady();   // KYTY_PARSE_BOUNDARY_WAITS=2: a priority queue has a ready submission
	[[nodiscard]] uint64_t WorkEpoch() const noexcept { return m_work_epoch.load(std::memory_order_acquire); }
	[[nodiscard]] uint32_t PendingWriteOverlaps(uint64_t address, uint64_t size, uint64_t up_to);   // parse thread
	[[nodiscard]] const GpuRegisterState& NeutralState() const noexcept { return m_neutral_state; }
#if defined(ANYPS5_KYTY)

	struct BlockedWait {
		uint64_t address   = 0;
		uint64_t reference = 0;
		uint64_t mask      = 0;
		uint32_t function  = 0;
		uint32_t bytes     = 0;
		uint32_t queue     = 0;
	};
	[[nodiscard]] size_t BlockedWaits(BlockedWait* waits, size_t capacity) const;
	[[nodiscard]] bool   HoldSubmissions(uint32_t timeout_ms);
	void                 ReleaseSubmissions();
#endif

private:
	static constexpr uint32_t ComputePipeCount     = 7;
	static constexpr uint32_t QueuesPerComputePipe = 8;
	static constexpr uint32_t ComputeQueueCount    = ComputePipeCount * QueuesPerComputePipe;
	static constexpr uint32_t ComputeQueueBase     = 0x20;
	static constexpr uint32_t QueueCount           = 1 + ComputeQueueCount;

	enum class SubmissionType { Commands, FlipPreparation, SuspendPoint };

	struct Submission {
		SubmissionType            type     = SubmissionType::Commands;
		uint32_t                  queue_id = 0;
		std::span<const uint32_t> commands;
		Pm4Execution              execution;
		bool                      blocked         = false;
		bool                      yielded         = false;
		uint64_t                  flip_request_id = 0;
		uint64_t                  scout_sequence  = 0;
#if defined(ANYPS5_KYTY)
		bool                      frame_end       = false;
		uint64_t                  wait_flushed    = 0;
#endif
	};

	void              Enqueue(Submission submission);
	void              ProcessCommands();
	void              ExecutionThread();
	void              ResolveThread();
	void              StopExecution();
	void              ExecuteSync(Common::UniqueFunction<void>&& command);
	bool              Process(Submission& submission);
	static void       ThreadRun(void* data);
	CommandProcessor& GetProcessor(uint32_t queue_id);

	RenderContext&                                 m_renderer;
	Common::Mutex                                  m_queue_mutex;
	std::mutex                                     m_shutdown_mutex;
	Common::CondVar                                m_work_available;
	Common::CondVar                                m_idle;
	std::array<std::deque<Submission>, QueueCount> m_queues;
	// sr64-9f KYTY_PRIORITY_PARSE_THREAD=1: the priority queues get their own parse thread; both parse threads hold
	// m_parse_lock while they parse and release it only while they wait for execution, so parse-side state is still
	// touched by one thread at a time, but a q82 submission no longer waits for the main parse thread to come round
	bool         m_priority_parse = false;
	std::mutex   m_parse_lock;
	std::jthread m_priority_parser;
	// sr64-9f review: priority submissions the priority parse thread popped and still parses (under m_queue_mutex);
	// WaitForIdle waits for them too (m_submission_count no longer counts them)
	uint32_t     m_priority_busy = 0;
	static void  PriorityParseThreadRun(GuestGpu* gpu);
	std::deque<Common::UniqueFunction<void>>       m_commands;
	std::atomic_uint32_t                           m_pending_commands {0};
	uint32_t                                       m_next_queue        = 0;
	uint32_t                                       m_submission_count  = 0;
	// m_submission_count for the parse thread's time slicing (KYTY_PARSE_SLICE_US), read without the queue lock
	std::atomic<uint32_t>                          m_waiting_submissions {0};
	bool                                           m_processing        = false;
	bool                                           m_accepting         = true;
	bool                                           m_stopping          = false;
	bool                                           m_shutdown_complete = false;
#if defined(ANYPS5_KYTY)
	static constexpr ptrdiff_t SuspendPointDepthMax = 64;
	static ptrdiff_t           SuspendPointDepth();
	std::shared_ptr<std::counting_semaphore<SuspendPointDepthMax>> m_suspend_point_ready =
	    std::make_shared<std::counting_semaphore<SuspendPointDepthMax>>(SuspendPointDepth());
	std::shared_ptr<std::binary_semaphore> m_frame_ready = std::make_shared<std::binary_semaphore>(1);
	std::atomic_bool                       m_frame_submitted {false};
#else
	std::shared_ptr<std::binary_semaphore> m_suspend_point_ready =
	    std::make_shared<std::binary_semaphore>(1);
#endif

	std::unique_ptr<CommandProcessor>                                m_gfx_cp;
	std::array<std::unique_ptr<CommandProcessor>, ComputeQueueCount> m_compute_cp;

	std::atomic_int m_done_num = 0;
	uint64_t        m_scout_sequence = 0;

	struct WaitRange {
		uint64_t begin = 0;
		uint64_t end   = 0;
	};
	std::array<WaitRange, QueueCount> m_wait_ranges {};
	uint32_t                          m_waiting_queues = 0;
	uint32_t                          m_current_queue  = 0;
#if defined(ANYPS5_KYTY)

	struct BlockedSlot {
		std::atomic_uint64_t sequence {0};
		std::atomic_uint64_t address {0};
		std::atomic_uint64_t reference {0};
		std::atomic_uint64_t mask {0};
		std::atomic_uint64_t shape {0};
	};
	std::array<BlockedSlot, QueueCount> m_blocked_slots;
	std::atomic_bool                    m_hold {false};
	bool                                m_in_submission = false;
	void RecordBlockedWait(uint64_t address, uint64_t reference, uint64_t mask, uint32_t function,
	                       uint32_t bytes);
#endif

	struct GuestWrite {
		uint64_t sequence = 0;
		uint64_t address  = 0;
		uint64_t size     = 0;
		bool     known    = false;
		uint8_t  lane     = 0;   // KYTY_LANES: the lane of the writing queue
		uint8_t  value[8] = {};
	};
	// KYTY_LANES (parse thread): executed guest writes by address -> the tick they were recorded into
	struct LaneWrite {
		uint64_t address = 0;
		uint64_t tick    = 0;
	};
	static constexpr size_t           LaneWriteSlots = 65536;
	std::unique_ptr<LaneWrite[]>      m_lane_writes = std::make_unique<LaneWrite[]>(LaneWriteSlots);
	void                              NoteLaneWrite(uint64_t address, uint64_t size, uint64_t sequence) noexcept;
	[[nodiscard]] uint64_t            LaneWriteTick(uint64_t address, uint64_t size) const noexcept;
	GpuLaneWaits                      m_decision_waits;
	struct SemaphoreSignal {
		uint64_t address  = 0;
		uint64_t sequence = 0;
		uint32_t lane     = 0;
	};
	std::vector<SemaphoreSignal>      m_semaphore_signals;

	const bool                      m_pipelined;
	const bool                      m_resolving;
	Common::SpscQueue<GpuOperation> m_operations;
	Common::SpscQueue<GpuOperation> m_resolved;
	// sr64-9f KYTY_PRIORITY_QUEUES=<hex ids>: those queues' operations skip the parse -> resolve -> execute rings; the
	// execution thread runs them before the next main operation (other queues' operations parsed earlier included), and
	// the executed sequence it publishes stays the contiguous prefix (out-of-order ones wait in m_out_of_order)
	Common::SpscQueue<GpuOperation> m_priority {1024};
	std::atomic<uint64_t>           m_priority_pushed {0};
	uint64_t                        m_priority_popped = 0;    // execution thread
	uint64_t                        m_contiguous      = 0;    // execution thread
	std::set<uint64_t>              m_out_of_order;           // execution thread
	void                            RunPriorityOperations();  // execution thread
	void                            PublishExecuted(uint64_t sequence, bool priority);
	static constexpr size_t         TableTicketRing = 1024;
	std::unique_ptr<Scout::Ticket[]> m_table_tickets = std::make_unique<Scout::Ticket[]>(TableTicketRing);
	uint64_t                        m_table_ticket_next = 0;
	Common::ProgressCounter         m_executed;
	uint64_t                        m_emitted = 0;
	static constexpr size_t PendingWriteCapacity = 16384;
	std::unique_ptr<GuestWrite[]> m_pending_writes;
	size_t                        m_pending_first = 0;
	size_t                        m_pending_count = 0;
	void                          ForgetExecutedWrites();
	uint64_t                      m_cp_ordered = 0;
	void PostUrgentCommandSync(Common::UniqueFunction<void>&& command, bool drain_copies);
	void                                      RunUrgentCommands();
	std::mutex                                m_urgent_mutex;
	std::vector<Common::UniqueFunction<void>> m_urgent_commands;
	std::atomic_uint32_t                      m_urgent_pending {0};
	uint32_t                                  m_urgent_drains = 0;
	std::atomic_uint64_t m_work_epoch {0};
	HW::Context                     m_neutral_context;
	HW::UserConfig                  m_neutral_user_config;
	HW::Shader                      m_neutral_shaders;
	GpuRegisterState                m_neutral_state;
	std::jthread                    m_executor;
	std::jthread                    m_resolver;

	std::jthread m_thread;

	friend class CommandProcessor;
};
}

#endif
