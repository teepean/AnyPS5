#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/renderer/laneRouting.h"

#include "common/stageDelay.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#if defined(ANYPS5_KYTY)
#include "common/fallback.h"
#include "common/runtimeSwitches.h"
#endif
#include "common/hackNotice.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "common/timer.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/command_processor/pm4Dispatch.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/labelOrder.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/guest_gpu/scout.h"
#include "graphics/guest_gpu/psrShaders.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/native/nativePasses.h"
#include "graphics/host_gpu/renderer/native/nativeCall.h"
#include "graphics/host_gpu/renderer/rayTracing.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/sync.h"
#include "graphics/presentation/videoOut.h"
#include "graphics/presentation/window.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"
#include "libs/errno.h"

#include <fmt/ranges.h>
#include <xxhash.h>

#include <algorithm>
#include <execinfo.h>
#include <pthread.h>
#include <condition_variable>
#include <mutex>
#include <string>
#include <cstring>
#include <unordered_map>
#include <ctime>
#include <array>
#include <filesystem>
#include <atomic>
#include <chrono>
#include <optional>
#include <cstdio>
#include <unistd.h>
#include <deque>
#include <memory>
#include <mutex>
#include <semaphore>
#include <string_view>
#include <thread>
#include <utility>
#include <type_traits>
#include <unordered_set>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace Libs::Graphics {
void TranslatedFlushPending(const void* scheduler, uint32_t reason);   // translatedShaders.cpp
bool TranslatedOpenOnlyOtherQueues(const void* scheduler, uint32_t queue);   // translatedShaders.cpp
}

namespace Libs::Graphics {

static thread_local CommandProcessor* g_current_processor = nullptr;
static thread_local bool              t_parse_lock_held   = false;   // sr64-9f KYTY_PRIORITY_PARSE_THREAD
static thread_local Pm4Execution*     g_current_execution = nullptr;
static thread_local bool              g_gpu_thread        = false;
static thread_local GuestGpu*         g_executing_gpu     = nullptr;
static thread_local bool              g_cp_thread         = false;
static thread_local GuestGpu*         g_gpu_state         = nullptr;

// KYTY_LANES: the guest queues are recorded into more than one lane, so waits between them become GPU waits
static bool LanesActive() {
	static const bool active = LaneRouting::LaneCount() > 1;
	return active;
}

// KYTY_LANES: sequence -> tick of executed operations (written by the execution thread, read by the parse thread)
namespace {
struct ExecutedTickSlot {
	std::atomic<uint64_t> sequence {0};
	std::atomic<uint64_t> tick {0};
};
constexpr size_t ExecutedTickSlots = 65536;
ExecutedTickSlot g_executed_ticks[ExecutedTickSlots];
}

// KYTY_LABEL_TRACE=<begin>-<end> (hex guest addresses): every RELEASE_MEM label write into the range is logged with
// a CLOCK_MONOTONIC timestamp (ns), the value, the guest queue and whether Kyty wrote it at execution ("early") or at
// GPU completion, to line up with the game's own waits on those labels
namespace {
struct LabelTraceRange {
	uint64_t begin   = 0;
	uint64_t end     = 0;
	uint64_t pointer = 0;   // "*<ptr>+<span>": the range follows the guest pointer at <ptr>, +/- <span>
	uint64_t span    = 0;
};
const LabelTraceRange& GetLabelTraceSpec() {
	static const LabelTraceRange range = [] {
		LabelTraceRange result;
		const char*     text = std::getenv("KYTY_LABEL_TRACE");
		if (text != nullptr && text[0] == '*') {
			char* end      = nullptr;
			result.pointer = std::strtoull(text + 1, &end, 16);
			result.span    = end != nullptr && *end == '+' ? std::strtoull(end + 1, nullptr, 16) : 0x10000;
			result.end     = 1;
			std::fprintf(stderr, "[kyty-labeltrace] tracing label writes within 0x%llx of the pointer at 0x%llx\n",
			             static_cast<unsigned long long>(result.span), static_cast<unsigned long long>(result.pointer));
		} else if (text != nullptr && text[0] != '\0') {
			char* end    = nullptr;
			result.begin = std::strtoull(text, &end, 16);
			if (end != nullptr && *end == '-') {
				result.end = std::strtoull(end + 1, nullptr, 16);
			}
			if (result.end <= result.begin) {
				result.end = result.begin + 8;
			}
			std::fprintf(stderr, "[kyty-labeltrace] tracing label writes in [0x%llx, 0x%llx)\n",
			             static_cast<unsigned long long>(result.begin), static_cast<unsigned long long>(result.end));
		}
		return result;
	}();
	return range;
}
// the current range (a pointer spec is read again each time: the game may set it late)
LabelTraceRange GetLabelTraceRange() {
	auto range = GetLabelTraceSpec();
	if (range.pointer != 0) {
		const auto target = *reinterpret_cast<const volatile uint64_t*>(range.pointer);
		range.begin       = target > range.span ? target - range.span : 0;
		range.end         = target == 0 ? 0 : target + range.span;
	}
	return range;
}
// KYTY_QUEUE_TRACE=<hex guest queue id> (e.g. 48): the parse thread's processing of that queue's submissions -- each
// Process call (new or resumed), how it ended (complete, blocked on a wait, yielded) and the waited label
int TracedQueue() {
	static const int queue = [] {
		const char* text = std::getenv("KYTY_QUEUE_TRACE");
		if (text != nullptr && std::strcmp(text, "all") == 0) return -2;   // sr64-9f: every queue
		return text != nullptr && text[0] != '\0' ? static_cast<int>(std::strtol(text, nullptr, 16)) : -1;
	}();
	return queue;
}
bool LabelTraceActive() {
	return GetLabelTraceSpec().end != 0;
}
int64_t MonotonicNs() {
	timespec now {};
	clock_gettime(CLOCK_MONOTONIC, &now);
	return static_cast<int64_t>(now.tv_sec) * 1000000000ll + now.tv_nsec;
}
void TraceLabelWrite(uint64_t address, uint64_t value, int queue, const char* how) {
	if (!LabelTraceActive()) {
		return;
	}
	const auto range = GetLabelTraceRange();
	if (address < range.begin || address >= range.end) {
		return;
	}
	timespec now {};
	clock_gettime(CLOCK_MONOTONIC, &now);
	std::fprintf(stderr, "[kyty-labeltrace] t=%lld addr=0x%llx value=0x%llx q%02x %s\n",
	             static_cast<long long>(now.tv_sec) * 1000000000ll + now.tv_nsec, static_cast<unsigned long long>(address),
	             static_cast<unsigned long long>(value), static_cast<unsigned>(queue), how);
}
}


#if defined(ANYPS5_KYTY)
namespace {
bool InPlaceLabelHeldBack(CommandScheduler& scheduler, uint64_t address, uint64_t size);
void SettleInPlaceLabels(CommandScheduler& scheduler, uint64_t address, uint64_t size);
}
#endif

constexpr size_t OperationQueueSize = 4096;
constexpr size_t ResolvedQueueSize = 256;
constexpr auto BlockedRetryInterval = std::chrono::microseconds(20);

static bool TableContinueEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_TABLE_XPR");
		return value == nullptr || value[0] == 0 || value[0] == '2';
	}();
	return enabled;
}

static bool IsDrawOperation(GpuOperationKind kind) {
	return kind == GpuOperationKind::DrawIndex || kind == GpuOperationKind::DrawAuto ||
	       kind == GpuOperationKind::DrawIndirect;
}

static void CopyFromGuest(void* destination, const volatile void* source, size_t size) {
	auto*      out     = static_cast<uint8_t*>(destination);
	const auto address = reinterpret_cast<uint64_t>(source);
	if ((address & 7u) == 0 && (size & 7u) == 0) {
		const auto* words = static_cast<const volatile uint64_t*>(source);
		for (size_t i = 0; i < size / 8u; i++) {
			const uint64_t word = words[i];
			std::memcpy(out + i * 8u, &word, 8u);
		}
		return;
	}
	if ((address & 3u) == 0 && (size & 3u) == 0) {
		const auto* words = static_cast<const volatile uint32_t*>(source);
		for (size_t i = 0; i < size / 4u; i++) {
			const uint32_t word = words[i];
			std::memcpy(out + i * 4u, &word, 4u);
		}
		return;
	}
	const auto* bytes = static_cast<const volatile uint8_t*>(source);
	for (size_t i = 0; i < size; i++) {
		out[i] = bytes[i];
	}
}

GuestGpu::GuestGpu(RenderContext& renderer)
    : m_renderer(renderer),
      m_pipelined((Config::GpuPipelineStages() & Config::GPU_PIPELINE_COMMAND_PROCESSOR) != 0),
      m_resolving(m_pipelined && (Config::GpuPipelineStages() & Config::GPU_PIPELINE_RESOLVE) != 0),
      m_operations(OperationQueueSize), m_resolved(ResolvedQueueSize),
      m_neutral_state {&m_neutral_context, &m_neutral_user_config, &m_neutral_shaders} {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	m_gfx_cp = std::make_unique<CommandProcessor>(renderer, 0);
	m_gfx_cp->Reset();
	if (m_pipelined) {
		m_pending_writes = std::make_unique<GuestWrite[]>(PendingWriteCapacity);
		m_gfx_cp->AttachPipeline(this);
		m_executor = std::jthread([this] { ExecutionThread(); });
		if (m_resolving) {
			m_resolver = std::jthread([this] { ResolveThread(); });
		}
	}
	Scout::Start(renderer);
	m_priority_parse = m_pipelined && [] {
		const char* value = std::getenv("KYTY_PRIORITY_PARSE_THREAD");
		return value != nullptr && value[0] == '1';
	}();
	if (m_priority_parse) {
		bool any = false;
		for (uint32_t id = 0; id < QueueCount; id++) any = any || IsPriorityQueueId(id);
		m_priority_parse = any;
	}
	m_thread = std::jthread(ThreadRun, this);
	if (m_priority_parse) {
		m_priority_parser = std::jthread(PriorityParseThreadRun, this);
	}
}

GuestGpu::~GuestGpu() {
	Shutdown();
}

void GuestGpu::Shutdown() {
	std::lock_guard shutdown_lock(m_shutdown_mutex);
	if (m_shutdown_complete) {
		return;
	}
	{
		Common::LockGuard lock(m_queue_mutex);
		m_accepting = false;
		m_stopping  = true;
		m_work_epoch.fetch_add(1, std::memory_order_release);
		m_work_available.SignalAll();
	}
	if (m_thread.joinable()) {
		m_thread.join();
	}
	Scout::Stop();
	m_shutdown_complete = true;
}

bool GuestGpu::IsStopping() {
	Common::LockGuard lock(m_queue_mutex);
	return m_stopping;
}

void GuestGpu::SendCommand(Common::UniqueFunction<void>&& command) {
	EXIT_IF(!command);
	if (IsGpuThread()) {
		command();
		return;
	}
	if (g_cp_thread) {
		m_gfx_cp->EmitHostCommand(std::move(command));
		return;
	}
	Common::LockGuard lock(m_queue_mutex);
	EXIT_IF(!m_accepting);
	m_commands.push_back(std::move(command));
	m_pending_commands.fetch_add(1, std::memory_order_release);
	m_work_epoch.fetch_add(1, std::memory_order_release);
	(m_priority_parse ? m_work_available.SignalAll() : m_work_available.Signal());
}

void GuestGpu::ProcessCommands() {
	EXIT_IF(!IsGpuThread() && !g_cp_thread);
	if (m_pending_commands.load(std::memory_order_acquire) != 0) {
		m_renderer.CollectHotPageWrites();
	}
	while (m_pending_commands.load(std::memory_order_acquire) != 0) {
		Common::UniqueFunction<void> command;
		{
			Common::LockGuard lock(m_queue_mutex);
			EXIT_IF(m_commands.empty());
			command = std::move(m_commands.front());
			m_commands.pop_front();
			EXIT_IF(m_pending_commands.fetch_sub(1, std::memory_order_acq_rel) == 0);
		}
		if (m_pipelined) {
			m_gfx_cp->EmitHostCommand(std::move(command));
		} else {
			command();
		}
	}
}

void GuestGpu::SendCommandSync(Common::UniqueFunction<void>&& command) {
	EXIT_IF(!command);
	if (IsGpuThread()) {
		command();
		return;
	}
	if (g_cp_thread) {
		ExecuteSync(std::move(command));
		return;
	}
	std::binary_semaphore done {0};
	SendCommand([operation = std::move(command), &done]() mutable {
		operation();
		done.release();
	});
	done.acquire();
}

void GuestGpu::SendUrgentCommandSync(Common::UniqueFunction<void>&& command, bool drain_copies) {
	EXIT_IF(!command);
	if (!m_pipelined || IsGpuThread() || g_cp_thread) {
		SendCommandSync(std::move(command));
		return;
	}
	PostUrgentCommandSync(std::move(command), drain_copies);
}

void GuestGpu::SendReadbackCommandSync(Common::UniqueFunction<void>&& command) {
	EXIT_IF(!command);
	if (m_pipelined && g_cp_thread) {
		PostUrgentCommandSync(std::move(command), false);
		return;
	}
	SendUrgentCommandSync(std::move(command), false);
}

bool GuestGpu::PostReadbackCommand(Common::UniqueFunction<void>&& command) {
	EXIT_IF(!command);
	if (!m_pipelined || IsGpuThread()) {
		return false;
	}
	{
		std::lock_guard lock(m_urgent_mutex);
		m_urgent_commands.push_back(std::move(command));
		m_urgent_pending.fetch_add(1, std::memory_order_release);
	}
	(m_resolving ? m_resolved : m_operations).Interrupt();
	return true;
}

uint64_t GuestGpu::WaitForOrderedOperations(uint64_t begin, uint64_t end) {
	EXIT_IF(!g_cp_thread);
	ForgetExecutedWrites();
	uint64_t needed = m_cp_ordered;
	for (size_t i = 0; i < m_pending_count; i++) {
		const auto& write = m_pending_writes[(m_pending_first + i) % PendingWriteCapacity];
		if (write.address < end && begin < write.address + write.size) {
			needed = std::max(needed, write.sequence);
		}
	}
	needed = std::min(needed, m_emitted);
	if (needed != 0) {
		WaitForExecution(needed);
	}
	return m_emitted - std::max(needed, m_executed.Load());
}

// yotei/debug-markers KYTY_URGENT_STATS=1: urgent (readback/fault) commands handed to the execute thread: how long they
// wait to start, by what the execute thread was running when posted, and how long they run ([kyty-urgent] every 10 s)
namespace {
struct UrgentStats {
	std::atomic<uint64_t> n {0}, wait_ns {0}, run_ns {0};
	// RunUrgentCommands batches: count, commands in them, time of the prologue (flushes) before the first command, and the
	// post-to-batch-entry part of the commands' waits
	std::atomic<uint64_t> batches {0}, batch_commands {0}, prologue_ns {0}, pickup_ns {0};
	std::atomic<int64_t>  batch_entered {0};
	std::array<std::atomic<uint64_t>, 5> bucket {};            // <50 us, <200 us, <1 ms, <5 ms, >=5 ms
	std::array<std::atomic<uint64_t>, 8> by_kind_n {}, by_kind_ns {}; // kind of the op running at post; 7 = idle
	std::atomic<int64_t> last {0};
};
UrgentStats              g_urgent;
std::atomic<int64_t>     g_exec_op_start {0};
std::atomic<uint8_t>     g_exec_op_kind {7};
bool UrgentStatsOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_URGENT_STATS");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
void NoteUrgent(uint8_t kind, int64_t posted, int64_t started, int64_t ended) {
	const auto wait = static_cast<uint64_t>(started - posted);
	const auto entered = g_urgent.batch_entered.load(std::memory_order_relaxed);
	g_urgent.pickup_ns.fetch_add(entered > posted ? static_cast<uint64_t>(entered - posted) : 0u, std::memory_order_relaxed);
	g_urgent.n.fetch_add(1, std::memory_order_relaxed);
	g_urgent.wait_ns.fetch_add(wait, std::memory_order_relaxed);
	g_urgent.run_ns.fetch_add(static_cast<uint64_t>(ended - started), std::memory_order_relaxed);
	const size_t b = wait < 50000 ? 0 : wait < 200000 ? 1 : wait < 1000000 ? 2 : wait < 5000000 ? 3 : 4;
	g_urgent.bucket[b].fetch_add(1, std::memory_order_relaxed);
	g_urgent.by_kind_n[kind & 7u].fetch_add(1, std::memory_order_relaxed);
	g_urgent.by_kind_ns[kind & 7u].fetch_add(wait, std::memory_order_relaxed);
	auto last = g_urgent.last.load(std::memory_order_relaxed);
	if (last == 0) {
		g_urgent.last.compare_exchange_strong(last, ended);
		return;
	}
	if (ended - last < 10000000000ll || !g_urgent.last.compare_exchange_strong(last, ended)) return;
	const auto n = std::max<uint64_t>(g_urgent.n.exchange(0), 1);
	const auto w = g_urgent.wait_ns.exchange(0), r = g_urgent.run_ns.exchange(0);
	std::string kinds;
	static const char* names[8] = {"draw-index", "draw-auto", "draw-indirect", "dispatch", "dispatch-indirect", "callback", "other", "idle"};
	for (size_t k = 0; k < 8; k++) {
		const auto kn = g_urgent.by_kind_n[k].exchange(0), kns = g_urgent.by_kind_ns[k].exchange(0);
		if (kn != 0) kinds += fmt::format(" {} {} ({:.3f} s);", names[k], kn, static_cast<double>(kns) / 1e9);
	}
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-urgent] last {:.0f} s: {} urgent commands, waiting {:.3f} s ({:.0f} us each), running {:.3f} s; waits <50us {}, <200us "
	    "{}, <1ms {}, <5ms {}, >=5ms {}; by the op running at post:{}; {} batches ({:.1f} commands each), prologue {:.3f} s, "
	    "post to batch entry {:.3f} s\n",
	    static_cast<double>(ended - last) / 1e9, n, static_cast<double>(w) / 1e9, static_cast<double>(w) / 1e3 / static_cast<double>(n),
	    static_cast<double>(r) / 1e9, g_urgent.bucket[0].exchange(0), g_urgent.bucket[1].exchange(0), g_urgent.bucket[2].exchange(0),
	    g_urgent.bucket[3].exchange(0), g_urgent.bucket[4].exchange(0), kinds, g_urgent.batches.load(),
	    static_cast<double>(g_urgent.batch_commands.exchange(0)) / static_cast<double>(std::max<uint64_t>(g_urgent.batches.exchange(0), 1)),
	    static_cast<double>(g_urgent.prologue_ns.exchange(0)) / 1e9, static_cast<double>(g_urgent.pickup_ns.exchange(0)) / 1e9));
}
}

// yotei/debug-markers KYTY_URGENT_WAIT_SPIN_US=<n>: a thread posting an urgent command (a game thread's readback) spins
// up to n us for it before sleeping, and the execute thread only makes a wake-up syscall for a poster that went to
// sleep (a binary_semaphore release always made one: ~0.6 ms per frame of execute)
static int64_t UrgentWaitSpinNs() {
	static const int64_t ns = [] {
		const char* value = std::getenv("KYTY_URGENT_WAIT_SPIN_US");
		return value != nullptr ? static_cast<int64_t>(std::atoll(value)) * 1000 : int64_t {-1};
	}();
	return ns;
}

void GuestGpu::PostUrgentCommandSync(Common::UniqueFunction<void>&& command, bool drain_copies) {
	const int64_t spin_ns = UrgentWaitSpinNs();
	if (spin_ns >= 0) {
		// bit 0: done, bit 1: the poster sleeps
		std::atomic<uint32_t> state {0};
		const bool    stats  = UrgentStatsOn();
		const int64_t posted = stats ? Common::SteadyNs() : 0;
		const uint8_t kind   = stats ? (g_exec_op_start.load(std::memory_order_relaxed) != 0 ? g_exec_op_kind.load(std::memory_order_relaxed) : 7) : 7;
		{
			std::lock_guard lock(m_urgent_mutex);
			m_urgent_commands.push_back([operation = std::move(command), &state, stats, posted, kind]() mutable {
				const int64_t started = stats ? Common::SteadyNs() : 0;
				operation();
				if (stats) NoteUrgent(kind, posted, started, Common::SteadyNs());
				if ((state.fetch_or(1u, std::memory_order_acq_rel) & 2u) != 0) {
					state.notify_one();
				}
			});
			m_urgent_drains += drain_copies ? 1 : 0;
			m_urgent_pending.fetch_add(1, std::memory_order_release);
		}
		(m_resolving ? m_resolved : m_operations).Interrupt();
		const int64_t until = spin_ns > 0 ? Common::SteadyNs() + spin_ns : 0;
		while ((state.load(std::memory_order_acquire) & 1u) == 0 && spin_ns > 0 && Common::SteadyNs() < until) {
			__builtin_ia32_pause();
		}
		if ((state.fetch_or(2u, std::memory_order_acq_rel) & 1u) == 0) {
			for (auto value = state.load(std::memory_order_acquire); (value & 1u) == 0;
			     value      = state.load(std::memory_order_acquire)) {
				state.wait(value, std::memory_order_acquire);
			}
		}
		return;
	}
	std::binary_semaphore done {0};
	const bool    stats  = UrgentStatsOn();
	const int64_t posted = stats ? Common::SteadyNs() : 0;
	const uint8_t kind   = stats ? (g_exec_op_start.load(std::memory_order_relaxed) != 0 ? g_exec_op_kind.load(std::memory_order_relaxed) : 7) : 7;
	{
		std::lock_guard lock(m_urgent_mutex);
		m_urgent_commands.push_back([operation = std::move(command), &done, stats, posted, kind]() mutable {
			const int64_t started = stats ? Common::SteadyNs() : 0;
			operation();
			if (stats) NoteUrgent(kind, posted, started, Common::SteadyNs());
			done.release();
		});
		m_urgent_drains += drain_copies ? 1 : 0;
		m_urgent_pending.fetch_add(1, std::memory_order_release);
	}
	(m_resolving ? m_resolved : m_operations).Interrupt();
	done.acquire();
}

void GuestGpu::RunUrgentCommands() {
	if (m_urgent_pending.load(std::memory_order_acquire) == 0) {
		return;
	}
#if defined(ANYPS5_KYTY)
	BufferCache::NewUploadGeneration();
#endif
	const int64_t urgent_entered = UrgentStatsOn() ? Common::SteadyNs() : 0;
	if (urgent_entered != 0) g_urgent.batch_entered.store(urgent_entered, std::memory_order_relaxed);
	m_renderer.GetRenderExecutor().InvalidateRenderTargetMemo();
	m_renderer.GetRenderExecutor().FlushDeferredDispatchBarrier();
	// translatedBypass.h: readbacks see what the bypass host took as recorded
	if (auto& executor = m_renderer.GetRenderExecutor(); executor.BypassPending()) {
		executor.FlushBypass(m_renderer.GetCommandScheduler().Current());
	}
	// urgent commands (readbacks for other threads) record on the graphics lane
	CommandScheduler::SelectLane(0);
	// sr64fa: readbacks see the batched translated dispatches as recorded
	// yotei/debug-markers KYTY_URGENT_KEEP_BATCH=1 (unsafe ceiling): urgent commands leave a pending translated batch open
	// (a readback that needs the GPU still flushes it through its submit), to size what per-readback flushes cost
	static const bool keep_batch = [] {
		const char* value = std::getenv("KYTY_URGENT_KEEP_BATCH");
		return value != nullptr && value[0] == '1';
	}();
	if (!keep_batch) TranslatedFlushPending(&m_renderer.GetCommandScheduler(), 3u);
	std::vector<Common::UniqueFunction<void>> commands;
	bool                                      drain = false;
	{
		std::lock_guard lock(m_urgent_mutex);
		commands.swap(m_urgent_commands);
		drain = std::exchange(m_urgent_drains, 0) != 0;
		m_urgent_pending.store(0, std::memory_order_relaxed);
	}
	if (drain) {
		if (auto* copies = m_renderer.GetCommandScheduler().HostCopies(); copies != nullptr) {
			copies->Drain();
		}
	}
	if (urgent_entered != 0) {
		g_urgent.batches.fetch_add(1, std::memory_order_relaxed);
		g_urgent.batch_commands.fetch_add(commands.size(), std::memory_order_relaxed);
		g_urgent.prologue_ns.fetch_add(static_cast<uint64_t>(Common::SteadyNs() - urgent_entered), std::memory_order_relaxed);
	}
	for (auto& command: commands) {
		command();
	}
}

void GuestGpu::Submit(std::span<const uint32_t> commands) {
	if (commands.empty()) {
		return;
	}
	if (LabelTraceActive()) {
		std::fprintf(stderr, "[kyty-labeltrace] t=%lld submit graphics dwords %zu\n", static_cast<long long>(MonotonicNs()),
		             commands.size());
	}
	Submission submission;
	submission.type     = SubmissionType::Commands;
	submission.queue_id = 0;
	submission.commands = commands;
	Enqueue(std::move(submission));
}

void GuestGpu::SubmitCompute(uint32_t queue, std::span<const uint32_t> commands) {
	EXIT_IF(commands.empty());

	EXIT_NOT_IMPLEMENTED(queue < ComputeQueueBase || queue >= ComputeQueueBase + ComputeQueueCount);

	const auto compute_queue = queue - ComputeQueueBase;
	if (LabelTraceActive()) {
		std::fprintf(stderr, "[kyty-labeltrace] t=%lld submit compute queue %u (index %u) dwords %zu\n",
		             static_cast<long long>(MonotonicNs()), queue, compute_queue, commands.size());
	}
	Submission submission;
	submission.type     = SubmissionType::Commands;
	submission.queue_id = 1 + compute_queue;
	submission.commands = commands;
	Enqueue(std::move(submission));
}

void GuestGpu::SubmitFlipPreparation(uint64_t request_id) {
	if (LabelTraceActive()) {
		std::fprintf(stderr, "[kyty-labeltrace] t=%lld submit flip %llu\n", static_cast<long long>(MonotonicNs()),
		             static_cast<unsigned long long>(request_id));
	}
	Submission submission;
	submission.type            = SubmissionType::FlipPreparation;
	submission.queue_id        = 0;
	submission.flip_request_id = request_id;
	Enqueue(std::move(submission));
#if defined(ANYPS5_KYTY)
	NoteFrameSubmitted();
#endif
}

#if defined(ANYPS5_KYTY)
ptrdiff_t GuestGpu::SuspendPointDepth() {
	static const ptrdiff_t depth = [] {
		constexpr ptrdiff_t DefaultDepth = 8;
		const char*         value        = std::getenv("KYTY_SUSPEND_POINT_DEPTH");
		if (value == nullptr || value[0] == '\0') {
			return DefaultDepth;
		}
		char*      end    = nullptr;
		const auto parsed = std::strtol(value, &end, 10);
		if (end == value || *end != '\0' || parsed < 1 || parsed > SuspendPointDepthMax) {
			EXIT("invalid KYTY_SUSPEND_POINT_DEPTH: %s (1 to %td)\n", value, SuspendPointDepthMax);
		}
		return static_cast<ptrdiff_t>(parsed);
	}();
	return depth;
}
#endif

#if defined(ANYPS5_KYTY)
void GuestGpu::NoteFrameSubmitted() {
	m_frame_submitted.store(true, std::memory_order_release);
}
#endif

void GuestGpu::SuspendPoint() {
	EXIT_IF(IsGpuThread() || CommandScheduler::InDeferredOperation());
	m_suspend_point_ready->acquire();
	Submission submission;
	submission.type = SubmissionType::SuspendPoint;
#if defined(ANYPS5_KYTY)
	submission.frame_end = m_frame_submitted.exchange(false, std::memory_order_acq_rel);
	if (submission.frame_end) {
		m_frame_ready->acquire();
	}
#endif
	Enqueue(std::move(submission));
	m_done_num++;
}

int GuestGpu::GetFrameNum() const {
	return m_done_num;
}

CommandProcessor& GuestGpu::GetProcessor(uint32_t queue_id) {
	if (queue_id == 0) {
		return *m_gfx_cp;
	}
	auto& processor = m_compute_cp[queue_id - 1];
	if (processor == nullptr) {
		processor = std::make_unique<CommandProcessor>(m_renderer, ComputeQueueBase + queue_id - 1);
		if (m_pipelined) {
			processor->AttachPipeline(this);
		}
	}
	return *processor;
}

// yotei/debug-markers (libprosperopkg-80): KYTY_PIPE_STATS=1 -- per frame, how long each GPU pipeline stage waited for a
// neighbour: parse for room in the operation queue (resolve behind), resolve for input (parse behind) and for room in the
// resolved queue (execute behind), execute for input (resolve/parse behind). Printed every 10 s as [kyty-pipe].
namespace {
struct PipeStats {
	std::atomic<uint64_t> parse_out {0}, resolve_in {0}, resolve_out {0}, execute_in {0};
	std::atomic<uint64_t> parse_out_n {0}, resolve_in_n {0}, resolve_out_n {0}, execute_in_n {0};
	uint64_t              last_ns = 0, frames_at_last = 0;
};
PipeStats g_pipe_stats;
std::atomic<uint64_t> g_parse_ring_yields {0};   // KYTY_PARSE_RING_YIELD
// what the parse thread was doing when the resolve thread started waiting for input: 0 parsing, 1 no submissions (waiting
// for the game), 2 every queue with submissions blocked on a wait; plus the label of the last blocked wait
std::atomic<uint8_t>  g_parse_state {0};
std::atomic<uint64_t> g_parse_blocked_label {0};
std::array<std::atomic<uint64_t>, 3> g_resolve_in_by_state {};
struct LabelWait {
	uint64_t label = 0;
	uint64_t ns    = 0;
	uint64_t count = 0;
};
std::array<LabelWait, 64> g_resolve_in_labels {};   // resolve thread only
void NoteResolveInWait(uint8_t state, uint64_t label, uint64_t ns) {
	g_resolve_in_by_state[std::min<uint8_t>(state, 2)].fetch_add(ns, std::memory_order_relaxed);
	if (state != 2) return;
	for (size_t i = 0; i < g_resolve_in_labels.size(); i++) {
		auto& slot = g_resolve_in_labels[(label / 8 + i) % g_resolve_in_labels.size()];
		if (slot.label == label || slot.label == 0) {
			slot.label = label;
			slot.ns += ns;
			slot.count++;
			return;
		}
	}
}
bool PipeStatsOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_PIPE_STATS");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
void NotePipeWait(std::atomic<uint64_t>& ns, std::atomic<uint64_t>& count, uint64_t since) {
	ns.fetch_add(Common::SteadyNs() - since, std::memory_order_relaxed);
	count.fetch_add(1, std::memory_order_relaxed);
}
void LogPipeStats(uint64_t frames) {
	auto&      s   = g_pipe_stats;
	const auto now = Common::SteadyNs();
	if (s.last_ns == 0) {
		s.last_ns        = now;
		s.frames_at_last = frames;
		return;
	}
	if (now - s.last_ns < 10'000'000'000ull) return;
	const auto   n    = std::max<uint64_t>(frames - s.frames_at_last, 1);
	const auto   take = [&](std::atomic<uint64_t>& v) { return static_cast<double>(v.exchange(0, std::memory_order_relaxed)); };
	const double f    = static_cast<double>(n);
	const double wall = static_cast<double>(now - s.last_ns) / 1e6 / f;
	const double po = take(s.parse_out) / 1e6 / f, ri = take(s.resolve_in) / 1e6 / f, ro = take(s.resolve_out) / 1e6 / f,
	             ei = take(s.execute_in) / 1e6 / f;
	const double pon = take(s.parse_out_n) / f, rin = take(s.resolve_in_n) / f, ron = take(s.resolve_out_n) / f,
	             ein = take(s.execute_in_n) / f;
	std::fprintf(stderr,
	             "[kyty-pipe] %llu frames, %.1f ms each: per frame parse waited %.2f ms for room (%.0f waits), resolve "
	             "waited %.2f ms for input (%.0f) and %.2f ms for room (%.0f), execute waited %.2f ms for input (%.0f)\n",
	             static_cast<unsigned long long>(n), wall, po, pon, ri, rin, ro, ron, ei, ein);
	// the resolve thread's input waits by what the parse thread was doing (the labels: copied without the resolve
	// thread's lock, a racy but harmless diagnostic read)
	std::string labels;
	std::array<LabelWait, 64> copy;
	for (size_t i = 0; i < copy.size(); i++) copy[i] = g_resolve_in_labels[i];
	std::ranges::sort(copy, [](const LabelWait& a, const LabelWait& b) { return a.ns > b.ns; });
	for (size_t i = 0; i < 8 && copy[i].ns != 0; i++) {
		char part[96];
		std::snprintf(part, sizeof(part), " 0x%llx %.2f ms (%.1f)", static_cast<unsigned long long>(copy[i].label),
		              static_cast<double>(copy[i].ns) / 1e6 / f, static_cast<double>(copy[i].count) / f);
		labels += part;
	}
	std::fprintf(stderr, "[kyty-pipe] parse ring yields per frame: %.1f\n",
	             static_cast<double>(g_parse_ring_yields.exchange(0, std::memory_order_relaxed)) / f);
	std::fprintf(stderr,
	             "[kyty-pipe] resolve input waits by parse state, per frame: parsing %.2f ms, no submissions (game) %.2f "
	             "ms, all queues blocked on waits %.2f ms; blocked on (cumulative):%s\n",
	             take(g_resolve_in_by_state[0]) / 1e6 / f, take(g_resolve_in_by_state[1]) / 1e6 / f,
	             take(g_resolve_in_by_state[2]) / 1e6 / f, labels.c_str());
	s.last_ns        = now;
	s.frames_at_last = frames;
}
}

namespace {
// KYTY_PRIORITY_QUEUES=<hex ids, comma separated> (sr64-9f): see graphicsRun.h, m_priority
std::array<bool, 256> PriorityQueues() {
	std::array<bool, 256> queues {};
	if (const char* text = std::getenv("KYTY_PRIORITY_QUEUES"); text != nullptr) {
		for (const char* p = text; *p != '\0';) {
			char*      end = nullptr;
			const auto id  = std::strtoul(p, &end, 16);
			if (end == p) break;
			if (id < queues.size()) queues[id] = true;
			p = *end == ',' ? end + 1 : end;
		}
	}
	return queues;
}
bool IsPriorityQueue(int id) {
	static const auto queues = PriorityQueues();
	static const bool any    = std::ranges::any_of(queues, [](bool q) { return q; });
	return any && id >= 0 && id < 256 && queues[static_cast<size_t>(id)];
}
std::atomic<uint64_t> g_priority_ops {0}, g_priority_ahead {0}, g_priority_held {0};
}

void GuestGpu::PublishExecuted(uint64_t sequence, bool priority) {
	// a main operation implies every earlier one has run (main ones in order, priority ones before it); a priority one
	// only extends the prefix when it is next, else it waits in m_out_of_order
	if (!priority || sequence <= m_contiguous + 1) {
		m_contiguous = std::max(m_contiguous, sequence);
	} else {
		m_out_of_order.insert(sequence);
		g_priority_held.fetch_add(1, std::memory_order_relaxed);
	}
	while (!m_out_of_order.empty() && *m_out_of_order.begin() <= m_contiguous + 1) {
		m_contiguous = std::max(m_contiguous, *m_out_of_order.begin());
		m_out_of_order.erase(m_out_of_order.begin());
	}
	m_executed.Publish(m_contiguous);
}

void GuestGpu::RunPriorityOperations() {
	bool ran = false;
	while (m_priority_popped != m_priority_pushed.load(std::memory_order_acquire)) {
		auto operation = m_priority.TryPop();
		if (!operation) break;
		m_priority_popped++;
		const auto sequence = operation->sequence;
		if (sequence > m_contiguous + 1) g_priority_ahead.fetch_add(1, std::memory_order_relaxed);
		g_priority_ops.fetch_add(1, std::memory_order_relaxed);
		operation->processor->Execute(*operation);
		operation.reset();
		PublishExecuted(sequence, true);
		ran = true;
	}
	if (ran) {
		// submit what the batch recorded: its EOP interrupts (the q82 relay) fire when their command buffer completes, and
		// the execution thread goes on recording the older main operations into the same buffer otherwise
		static const bool flush = [] {
			const char* value = std::getenv("KYTY_PRIORITY_FLUSH");
			return value == nullptr || value[0] != '0';
		}();
		if (flush) {
			m_renderer.GetCommandScheduler().Flush();
		}
		m_executed.Notify();
		static int64_t last = 0;
		const auto     now  = Common::SteadyNs();
		if (last == 0) last = now;
		if (now - last >= 10'000'000'000ll) {
			std::fprintf(stderr, "[kyty-priority] last %.0f s: %llu priority-queue operations, %llu ran ahead of older ones, %llu "
			             "held out of the published sequence, %zu held now\n",
			             static_cast<double>(now - last) / 1e9,
			             static_cast<unsigned long long>(g_priority_ops.exchange(0, std::memory_order_relaxed)),
			             static_cast<unsigned long long>(g_priority_ahead.exchange(0, std::memory_order_relaxed)),
			             static_cast<unsigned long long>(g_priority_held.exchange(0, std::memory_order_relaxed)),
			             m_out_of_order.size());
			last = now;
		}
	}
}

uint64_t GuestGpu::EmitOperation(GpuOperation&& operation) {
	Common::StageDelay(Common::DelayStage::Parse);
	const auto sequence = ++m_emitted;
	operation.sequence  = sequence;
	if (m_pipelined && operation.processor != nullptr && IsPriorityQueue(operation.processor->InterruptEventId())) {
		m_priority.Push(std::move(operation));
		m_priority_pushed.fetch_add(1, std::memory_order_release);
		(m_resolving ? m_resolved : m_operations).Interrupt();
		return sequence;
	}
	if (PipeStatsOn()) {
		if (!m_operations.TryPush(operation)) {
			const auto since = Common::SteadyNs();
			m_operations.Push(std::move(operation));
			NotePipeWait(g_pipe_stats.parse_out, g_pipe_stats.parse_out_n, since);
		}
		return sequence;
	}
	m_operations.Push(std::move(operation));
	return sequence;
}

void GuestGpu::NoteExecutedTick(uint64_t sequence, uint64_t tick) noexcept {
	auto& slot = g_executed_ticks[sequence % ExecutedTickSlots];
	slot.sequence.store(0, std::memory_order_relaxed);
	slot.tick.store(tick, std::memory_order_relaxed);
	slot.sequence.store(sequence, std::memory_order_release);
}

uint64_t GuestGpu::ExecutedTick(uint64_t sequence) noexcept {
	const auto& slot = g_executed_ticks[sequence % ExecutedTickSlots];
	if (slot.sequence.load(std::memory_order_acquire) != sequence) {
		return 0;
	}
	const auto tick = slot.tick.load(std::memory_order_relaxed);
	std::atomic_thread_fence(std::memory_order_acquire);
	return slot.sequence.load(std::memory_order_relaxed) == sequence ? tick : 0;
}

void GuestGpu::NoteLaneWrite(uint64_t address, uint64_t size, uint64_t sequence) noexcept {
	const auto tick = ExecutedTick(sequence);
	if (tick == 0 || size == 0) {
		return;
	}
	const auto first = address & ~uint64_t {7};
	const auto last  = (address + size - 1) & ~uint64_t {7};
	if (last - first > 15 * 8) {
		return;
	}
	for (auto word = first; word <= last; word += 8) {
		auto& slot = m_lane_writes[((word >> 3u) * 0x9e3779b97f4a7c15ull >> 40u) % LaneWriteSlots];
		slot       = {word, tick};
	}
}

uint64_t GuestGpu::LaneWriteTick(uint64_t address, uint64_t size) const noexcept {
	if (size == 0) {
		return 0;
	}
	const auto first = address & ~uint64_t {7};
	const auto last  = (address + size - 1) & ~uint64_t {7};
	for (auto word = first; word <= last && word - first <= 15 * 8; word += 8) {
		const auto& slot = m_lane_writes[((word >> 3u) * 0x9e3779b97f4a7c15ull >> 40u) % LaneWriteSlots];
		if (slot.address == word) {
			return slot.tick;
		}
	}
	return 0;
}

void GuestGpu::NoteSemaphoreSignal(uint64_t address, uint32_t lane, uint64_t sequence) {
	if (!LanesActive()) {
		return;
	}
	for (auto& signal: m_semaphore_signals) {
		if (signal.address == address) {
			signal = {address, sequence, lane};
			return;
		}
	}
	if (m_semaphore_signals.size() >= 256) {
		m_semaphore_signals.erase(m_semaphore_signals.begin());
	}
	m_semaphore_signals.push_back({address, sequence, lane});
}

void GuestGpu::TakeSemaphoreWaits(uint64_t address, GpuLaneWaits& into) const {
	for (const auto& signal: m_semaphore_signals) {
		if (signal.address == address) {
			into.Add(signal.lane, signal.sequence, true);
			return;
		}
	}
}

void GuestGpu::ForgetExecutedWrites() {
	const auto executed = m_executed.Load();
	while (m_pending_count != 0 && m_pending_writes[m_pending_first].sequence <= executed) {
		if (LanesActive()) {
			const auto& write = m_pending_writes[m_pending_first];
			NoteLaneWrite(write.address, write.size, write.sequence);
		}
		m_pending_first = (m_pending_first + 1) % PendingWriteCapacity;
		m_pending_count--;
	}
}

void GuestGpu::NoteGuestWrite(uint64_t sequence, uint64_t address, uint64_t size,
                              const void* value, uint32_t lane) {
	ForgetExecutedWrites();
	if (sequence <= m_executed.Load()) {
		if (LanesActive()) {
			NoteLaneWrite(address, size, sequence);
		}
		return;
	}
	if (m_pending_count == PendingWriteCapacity) {
		WaitForExecution(m_pending_writes[m_pending_first].sequence);
		ForgetExecutedWrites();
	}
	auto& write = m_pending_writes[(m_pending_first + m_pending_count) % PendingWriteCapacity];
	write       = {.sequence = sequence, .address = address, .size = size, .lane = static_cast<uint8_t>(lane)};
	if (value != nullptr && size <= sizeof(write.value)) {
		write.known = true;
		std::memcpy(write.value, value, size);
	}
	m_pending_count++;
}

// sr64-9f KYTY_DECISION_SITES=1: decision reads (COND_EXEC, BRANCH, WAIT_REG_MEM, SET_PREDICATION) whose guest copy took
// over 100 us (a readback of GPU-written memory), by caller, every 10 s as [kyty-decision-sites]: count, wall ms, last
// address, value and size, caller frames 1..4 as module offsets (base from the probe symbol DecisionSitesBaseProbe)
namespace {
struct DecisionSite {
	std::array<void*, 4> site {};
	uint64_t             count = 0, ns = 0, addr = 0, value = 0, size = 0;
};
std::mutex                g_decision_mutex;
std::vector<DecisionSite> g_decision_sites;
int64_t                   g_decision_last = 0;
__attribute__((noinline, used)) void DecisionSitesBaseProbe() {
	asm volatile("");
}
bool DecisionSitesOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_DECISION_SITES");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
void NoteDecisionSite(const std::array<void*, 4>& sites, uint64_t ns, uint64_t addr, const void* value, size_t size) {
	std::scoped_lock lock {g_decision_mutex};
	auto it = std::ranges::find_if(g_decision_sites, [&](const DecisionSite& d) { return d.site == sites; });
	if (it == g_decision_sites.end()) {
		g_decision_sites.push_back({sites});
		it = g_decision_sites.end() - 1;
	}
	it->count++;
	it->ns += ns;
	it->addr  = addr;
	it->size  = size;
	it->value = 0;
	std::memcpy(&it->value, value, std::min<size_t>(size, sizeof(it->value)));
	const auto now = Common::SteadyNs();
	if (g_decision_last == 0) g_decision_last = now;
	if (now - g_decision_last < 10'000'000'000ll) return;
	g_decision_last = now;
	std::ranges::sort(g_decision_sites, [](const DecisionSite& a, const DecisionSite& b) { return a.ns > b.ns; });
	std::string text = fmt::format("[kyty-decision-sites] last 10 s (probe {}):",
	                               reinterpret_cast<void*>(&DecisionSitesBaseProbe));
	for (size_t i = 0; i < std::min<size_t>(8, g_decision_sites.size()); i++) {
		const auto& d = g_decision_sites[i];
		text += fmt::format(" {}x {:.0f}ms @0x{:x} size {} value 0x{:x} from", d.count, static_cast<double>(d.ns) / 1e6,
		                    d.addr, d.size, d.value);
		for (auto* site: d.site) text += fmt::format(" < {}", site);
		text += ";";
	}
	g_decision_sites.clear();
	std::fprintf(stderr, "%s\n", text.c_str());
}
}

void GuestGpu::ReadDecisionMemory(const volatile void* address, void* value, size_t size) {
	if (DecisionSitesOn()) {
		const auto started = Common::SteadyNs();
		ReadDecisionMemoryImpl(address, value, size);
		const auto elapsed = Common::SteadyNs() - started;
		if (elapsed > 100'000) {
			void*                frames[5] {};
			const int            depth = backtrace(frames, 5);
			std::array<void*, 4> sites {};
			for (int i = 1; i < depth && i < 5; i++) sites[i - 1] = frames[i];
			NoteDecisionSite(sites, static_cast<uint64_t>(elapsed), reinterpret_cast<uint64_t>(address), value, size);
		}
		return;
	}
	ReadDecisionMemoryImpl(address, value, size);
}

// sr64-9f KYTY_DECISION_ASYNC=1: a COND_EXEC whose value needs the GPU (a pending write of unknown value not executed
// yet, or GPU-modified bytes) no longer blocks the parse thread for all queues (~5 ms per read, ~0.7 per frame in yotei's
// moving route): a helper thread waits for the write's execution and reads the bytes back (as a game thread's readback
// would), the packet's queue is suspended meanwhile and the parse thread serves the other queues; the retried packet then
// reads the value without waiting, unless the GPU wrote it again (then it takes the blocking path as before)
namespace {
bool DecisionAsyncOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_DECISION_ASYNC");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
struct DecisionHelper {
	std::mutex              mutex;
	std::condition_variable wake;
	std::atomic<int>        state {0};   // 0 idle, 1 running, 2 done
	uint64_t                address  = 0;
	uint64_t                size     = 0;
	uint64_t                sequence = 0;
	bool                    started  = false;
	std::atomic<uint64_t>   reads {0}, suspended_ns {0}, readbacks {0}, held_labels {0}, still_gpu {0};
	int64_t                 posted   = 0;
};
DecisionHelper g_decision_helper;
uint64_t*      g_decision_suspends = nullptr;
}

bool GuestGpu::DecisionReady(const volatile void* address, size_t size) {
	if (!DecisionAsyncOn() || !m_pipelined) {
		return true;
	}
	auto&      helper        = g_decision_helper;
	{
		static int64_t  last = 0;
		static uint64_t calls = 0, suspends = 0;
		calls++;
		const auto now = Common::SteadyNs();
		if (last == 0) last = now;
		if (now - last >= 10'000'000'000ll) {
			std::fprintf(stderr, "[kyty-decision-async] last %.0f s: %llu COND_EXEC reads, %llu suspended checks, %llu helper reads "
			             "(%llu with a readback), %.1f ms posted to done; blocking anyway: %llu in-place labels held back, %llu "
			             "still GPU-written after the helper\n",
			             static_cast<double>(now - last) / 1e9, static_cast<unsigned long long>(calls),
			             static_cast<unsigned long long>(suspends),
			             static_cast<unsigned long long>(helper.reads.exchange(0, std::memory_order_relaxed)),
			             static_cast<unsigned long long>(helper.readbacks.exchange(0, std::memory_order_relaxed)),
			             static_cast<double>(helper.suspended_ns.exchange(0, std::memory_order_relaxed)) / 1e6,
			             static_cast<unsigned long long>(helper.held_labels.exchange(0, std::memory_order_relaxed)),
			             static_cast<unsigned long long>(helper.still_gpu.exchange(0, std::memory_order_relaxed)));
			last = now;
			calls = suspends = 0;
		}
		g_decision_suspends = &suspends;
	}
	const auto begin         = reinterpret_cast<uint64_t>(address);
	const auto end           = begin + size;
	if (helper.state.load(std::memory_order_acquire) == 1 && helper.address == begin && helper.size == size) {
		(*g_decision_suspends)++;
		return false;   // the helper is reading this value: retried without scanning the pending writes again
	}
	bool       just_finished = false;
	if (helper.state.load(std::memory_order_acquire) == 2) {
		just_finished = helper.address == begin && helper.size == size;
		helper.state.store(0, std::memory_order_relaxed);
	}
	ForgetExecutedWrites();
	uint64_t needed = 0;
	for (size_t i = m_pending_count; i-- > 0;) {
		const auto* write = &m_pending_writes[(m_pending_first + i) % PendingWriteCapacity];
		if (write->address >= end || write->address + write->size <= begin) {
			continue;
		}
		if (write->known && write->address <= begin && end <= write->address + write->size) {
			return true;
		}
		needed = write->sequence;
		break;
	}
	auto&      buffers  = m_renderer.GetBufferCache();
	const bool unexecuted = needed != 0 && needed > m_executed.Load();
	const bool gpu_bytes  = !unexecuted && GuestRange {begin, size}.Valid() && buffers.MayBeGpuModified(begin, size) &&
	                        buffers.IsRegionGpuModified(begin, size);
	if (!unexecuted && !gpu_bytes) {
#if defined(ANYPS5_KYTY)
		if (InPlaceLabelHeldBack(m_renderer.GetCommandScheduler(), begin, size)) {
			helper.held_labels.fetch_add(1, std::memory_order_relaxed);
		}
#endif
		return true;
	}
	if (just_finished || helper.state.load(std::memory_order_acquire) == 1) {
		// the helper's read did not settle it (the GPU wrote it again): block as before; or another read is in flight
		if (!just_finished) (*g_decision_suspends)++;
		else helper.still_gpu.fetch_add(1, std::memory_order_relaxed);
		return just_finished;
	}
	(*g_decision_suspends)++;
	{
		std::lock_guard lock(helper.mutex);
		helper.address  = begin;
		helper.size     = size;
		helper.sequence = unexecuted ? needed : 0;
		helper.posted   = Common::SteadyNs();
		helper.state.store(1, std::memory_order_release);
		if (!helper.started) {
			helper.started = true;
			std::thread([this] {
				pthread_setname_np(pthread_self(), "kytyDecision");
				auto& h = g_decision_helper;
				for (;;) {
					uint64_t address = 0, bytes = 0, sequence = 0;
					{
						std::unique_lock lock(h.mutex);
						h.wake.wait(lock, [&] { return h.state.load(std::memory_order_acquire) == 1; });
						address  = h.address;
						bytes    = h.size;
						sequence = h.sequence;
					}
					if (sequence != 0) {
						WaitForExecution(sequence);
					}
					// bytes the GPU wrote are read back explicitly: right after the write's execution its page may not be
					// protected yet, so a plain read would neither fault nor read back (seen in daB1); then the same guest
					// read the parse thread makes (a fault on the page reads back or replays it) leaves it readable
					auto& cache = m_renderer.GetBufferCache();
					if (cache.MayBeGpuModified(address, bytes) && cache.IsRegionGpuModified(address, bytes)) {
						cache.ReadMemory(address, bytes);
						h.readbacks.fetch_add(1, std::memory_order_relaxed);
					}
					uint64_t scratch[2] {};
					CopyFromGuest(scratch, reinterpret_cast<const volatile void*>(address), std::min<uint64_t>(bytes, sizeof(scratch)));
					h.reads.fetch_add(1, std::memory_order_relaxed);
					h.suspended_ns.fetch_add(static_cast<uint64_t>(Common::SteadyNs() - h.posted), std::memory_order_relaxed);
					h.state.store(2, std::memory_order_release);
					{
						Common::LockGuard queue_lock(m_queue_mutex);
						m_work_epoch.fetch_add(1, std::memory_order_release);
						(m_priority_parse ? m_work_available.SignalAll() : m_work_available.Signal());
					}
				}
			}).detach();
		}
	}
	helper.wake.notify_one();
	return false;
}

// teemu decisionreadback.py KYTY_DECISION_READBACK=1: see ReadDecisionMemoryImpl; the tags below say which packet and
// queue read the value (set by CommandProcessor right before the read, taken by the read)
namespace {
bool DecisionReadbackOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_DECISION_READBACK");
		return value != nullptr && (value[0] == '1' || value[0] == '2');   // sr64-9f decisionreadback2.py: 2 = detect only
	}();
	return on;
}
bool DecisionReadbackDetectOnly() {   // sr64-9f decisionreadback2.py
	static const bool on = [] {
		const char* value = std::getenv("KYTY_DECISION_READBACK");
		return value != nullptr && value[0] == '2';
	}();
	return on;
}
thread_local const char* t_decision_kind   = nullptr;
thread_local const char* t_decision_marker = nullptr;
thread_local int         t_decision_queue  = -1;
std::atomic<uint64_t>    g_decision_rb_reads {0}, g_decision_rb_stale {0}, g_decision_rb_logged {0};
std::atomic<int64_t>     g_decision_rb_last {0};
void NoteDecisionReadbackStats() {
	const auto now  = Common::SteadyNs();
	auto       last = g_decision_rb_last.load(std::memory_order_relaxed);
	if (last == 0) {
		g_decision_rb_last.compare_exchange_strong(last, now);
		return;
	}
	if (now - last < 10'000'000'000ll || !g_decision_rb_last.compare_exchange_strong(last, now)) {
		return;
	}
	std::fprintf(stderr,
	             "[kyty-decision-readback] last %.0f s: %llu decision reads of GPU-modified bytes read back, %llu stale "
	             "plain reads\n",
	             static_cast<double>(now - last) / 1e9,
	             static_cast<unsigned long long>(g_decision_rb_reads.exchange(0, std::memory_order_relaxed)),
	             static_cast<unsigned long long>(g_decision_rb_stale.exchange(0, std::memory_order_relaxed)));
}
}

__attribute__((noinline)) void GuestGpu::ReadDecisionMemoryImpl(const volatile void* address, void* value, size_t size) {
	ForgetExecutedWrites();
	const auto begin = reinterpret_cast<uint64_t>(address);
	const auto end   = begin + size;
	for (size_t i = m_pending_count; i-- > 0;) {
		const auto* write = &m_pending_writes[(m_pending_first + i) % PendingWriteCapacity];
		if (write->address >= end || write->address + write->size <= begin) {
			continue;
		}
		if (write->known && write->address <= begin && end <= write->address + write->size) {
			std::memcpy(value, write->value + (begin - write->address), size);
			NoteOrderedSequence(write->sequence);
			if (LanesActive()) {
				m_decision_waits.Add(write->lane, write->sequence, true);
			}
			return;
		}
		if (LanesActive()) {
			m_decision_waits.Add(write->lane, write->sequence, true);
		}
		WaitForExecution(write->sequence);
		break;
	}
	if (LanesActive()) {
		ForgetExecutedWrites();
		if (const auto tick = LaneWriteTick(begin, size); tick != 0) {
			m_decision_waits.Add(TickLane(tick), tick, false);
		}
	}
#if defined(ANYPS5_KYTY)
	if (InPlaceLabelHeldBack(m_renderer.GetCommandScheduler(), begin, size)) {
		ExecuteSync([this, begin, size] { SettleInPlaceLabels(m_renderer.GetCommandScheduler(), begin, size); });
	}
#endif
	if (DecisionReadbackOn()) {   // teemu decisionreadback.py
		const char* kind   = t_decision_kind != nullptr ? t_decision_kind : "predication";
		const char* marker = t_decision_marker != nullptr ? t_decision_marker : "-";
		const int   queue  = t_decision_queue;
		t_decision_kind    = nullptr;
		t_decision_marker  = nullptr;
		t_decision_queue   = -1;
		auto& cache        = m_renderer.GetBufferCache();
		if (size <= 16 && GuestRange {begin, size}.Valid() && cache.MayBeGpuModified(begin, size) &&
		    cache.IsRegionGpuModified(begin, size)) {
			uint8_t plain[16] {};
			CopyFromGuest(plain, address, size);
			cache.ReadMemory(begin, size);
			CopyFromGuest(value, address, size);
			g_decision_rb_reads.fetch_add(1, std::memory_order_relaxed);
			if (std::memcmp(plain, value, size) != 0) {
				g_decision_rb_stale.fetch_add(1, std::memory_order_relaxed);
				const auto n = g_decision_rb_logged.fetch_add(1, std::memory_order_relaxed) + 1;
				if (n <= 200 || (n & (n - 1)) == 0) {
					uint64_t was = 0, now = 0;
					std::memcpy(&was, plain, std::min<size_t>(size, sizeof(was)));
					std::memcpy(&now, value, std::min<size_t>(size, sizeof(now)));
					std::fprintf(stderr,
					             "[stale-decision] #%llu t=%lld %s q%02x addr=0x%llx size %zu plain 0x%llx read back 0x%llx "
					             "marker=%s\n",
					             static_cast<unsigned long long>(n), static_cast<long long>(Common::SteadyNs()), kind,
					             static_cast<unsigned>(queue & 0xff), static_cast<unsigned long long>(begin), size,
					             static_cast<unsigned long long>(was), static_cast<unsigned long long>(now), marker);
				}
				if (DecisionReadbackDetectOnly()) {   // sr64-9f decisionreadback2.py: keep the old (plain) value
					std::memcpy(value, plain, size);
				}
			}
			NoteDecisionReadbackStats();
			return;
		}
		NoteDecisionReadbackStats();
	}
	CopyFromGuest(value, address, size);
}

void GuestGpu::ExecuteSync(Common::UniqueFunction<void>&& command) {
	m_gfx_cp->EmitHostCommand(std::move(command));
	WaitForExecution();
}

void GuestGpu::ExecutionThread() {
	KYTY_PROFILER_THREAD("Thread_GpuExecute");
	PageManager::NoteExecutionThread();
	Config::ConfigureGpuStageThread(Config::GpuStageThread::Execution);
	g_gpu_thread    = true;
	g_executing_gpu = this;
#if defined(ANYPS5_KYTY)
	PipelineCache::BeginExecuteThread();
#endif
	constexpr uint32_t NotifyInterval = 16;
	uint32_t           unnotified     = 0;
	auto&              operations     = m_resolving ? m_resolved : m_operations;
	for (;;) {
		if (m_urgent_pending.load(std::memory_order_relaxed) != 0) {
			RunUrgentCommands();
		}
		if (m_priority_popped != m_priority_pushed.load(std::memory_order_acquire)) {
			RunPriorityOperations();
		}
		auto operation = operations.TryPop();
		// yotei/debug-markers KYTY_EXEC_SPIN_US=<n>: before blocking for the next operation, the execute thread spins up to
		// n us for urgent commands (readbacks from game threads: ~60 % of them arrive while it is idle and pay a wakeup) or
		// new operations
		static const int64_t spin_ns = [] {
			const char* value = std::getenv("KYTY_EXEC_SPIN_US");
			return value != nullptr ? static_cast<int64_t>(std::atoll(value)) * 1000 : 0;
		}();
		if (!operation && spin_ns > 0) {
			m_executed.Notify();
			unnotified = 0;
			const auto until = Common::SteadyNs() + spin_ns;
			while (!operation && Common::SteadyNs() < until) {
				if (m_urgent_pending.load(std::memory_order_relaxed) != 0) {
					RunUrgentCommands();
				}
				operation = operations.TryPop();
				if (!operation) __builtin_ia32_pause();
			}
		}
		if (!operation) {
			m_executed.Notify();
			unnotified = 0;
			const auto since = PipeStatsOn() ? Common::SteadyNs() : 0;
			operation  = operations.Pop();
			if (since != 0) NotePipeWait(g_pipe_stats.execute_in, g_pipe_stats.execute_in_n, since);
			if (!operation) {
				if (operations.IsStopped()) {
					RunPriorityOperations();
					break;
				}
				continue;
			}
		}
		if (!m_resolving && operation->kind != GpuOperationKind::Callback) {
			const auto* next = operations.TryPeek();
			operation->stream_in_place = next != nullptr && !IsDrawOperation(next->kind);
		}
		// priority queues' operations pushed before this one was popped run first (they are older than it or concurrent)
		if (m_priority_popped != m_priority_pushed.load(std::memory_order_acquire)) {
			RunPriorityOperations();
		}
		if (UrgentStatsOn()) {
			const auto k = static_cast<uint8_t>(operation->kind);
			g_exec_op_kind.store(k <= 5 ? k : 6, std::memory_order_relaxed);
			g_exec_op_start.store(Common::SteadyNs(), std::memory_order_relaxed);
		}
		operation->processor->Execute(*operation);
		if (UrgentStatsOn()) g_exec_op_start.store(0, std::memory_order_relaxed);
		const auto sequence = operation->sequence;
		operation.reset();
		PublishExecuted(sequence, false);
		if ((sequence & 1023u) == 0) {
			BufferCache::LogReadbackSummary();
			m_renderer.GetRenderExecutor().LogResolveSummary();
			if (PipeStatsOn()) LogPipeStats(m_renderer.FrameNumber());
#if defined(ANYPS5_KYTY)
			CommandProcessor::LogLabelSummary();
#endif
		}
		if (++unnotified >= NotifyInterval) {
			m_executed.Notify();
			unnotified = 0;
		}
	}
	m_executed.Notify();
	g_gpu_thread    = false;
	g_executing_gpu = nullptr;
}

static bool IndirectDrawOffsets(IndirectDrawRegisters registers, ShaderIndirectOffsets& offsets);

void GuestGpu::ResolveThread() {
	KYTY_PROFILER_THREAD("Thread_GpuResolve");
	Config::ConfigureGpuStageThread(Config::GpuStageThread::Resolve);
	auto& executor = m_renderer.GetRenderExecutor();
#if defined(ANYPS5_KYTY)
	if (PipelineCache::NarrowProgramLock()) {
		PipelineCache::BeginAheadThread(0);
	}
#endif
	for (;;) {
		auto operation = m_operations.TryPop();
		if (!operation) {
			const auto since = PipeStatsOn() ? Common::SteadyNs() : 0;
			const auto state = g_parse_state.load(std::memory_order_relaxed);
			const auto label = g_parse_blocked_label.load(std::memory_order_relaxed);
			operation = m_operations.Pop();
			if (since != 0) {
				NotePipeWait(g_pipe_stats.resolve_in, g_pipe_stats.resolve_in_n, since);
				NoteResolveInWait(state, label, Common::SteadyNs() - since);
			}
			if (!operation) {
				break;
			}
		}
		if (operation->kind == GpuOperationKind::Callback) {
			const auto& write = operation->guest_write;
			if (write.dwords != 0 && write.data != nullptr) {
				PipelineCache::NoteAheadGuestWrite(operation->sequence, write.address,
				                                   std::span(write.data, write.dwords),
				                                   write.one_address);
			}
		} else {
			PipelineCache::RetireAheadGuestWrites(m_executed.Load());
		}
		uint32_t table_hint = 0;
		if (operation->kind == GpuOperationKind::DrawIndex || operation->kind == GpuOperationKind::DrawIndirect) {
			table_hint = executor.TableHint(*operation->state.shaders);
			if ((table_hint & 1u) != 0 && Scout::Running()) {
				const auto& shaders = *operation->state.shaders;
				const auto& vs      = shaders.GetVs();
				const auto& ps      = shaders.GetPs();
				int32_t     start   = -1;
				if (operation->kind == GpuOperationKind::DrawIndirect) {
					ShaderIndirectOffsets offsets;
					if (IndirectDrawOffsets(operation->draw_indirect.registers, offsets) &&
					    (offsets.vertex != ShaderIndirectOffsets::None || offsets.instance != ShaderIndirectOffsets::None))
						start = static_cast<int32_t>(uint32_t {offsets.instance} << 8u | offsets.vertex);
				}
				const std::array<uint64_t, 3> key {vs.es_regs.data_addr, ps.ps_regs.data_addr, static_cast<uint32_t>(start)};
				auto& ticket = m_table_tickets[m_table_ticket_next & (TableTicketRing - 1)];
				if (Scout::EvaluateAhead(
				        key, XXH3_64bits(key.data(), sizeof(key)),
				        {vs.gs_user_sgpr.value, std::min<uint32_t>(vs.gs_regs.rsrc2.user_sgpr, HW::UserSgprInfo::SGPRS_MAX)},
				        {ps.ps_user_sgpr.value, std::min<uint32_t>(ps.ps_regs.rsrc2.user_sgpr, HW::UserSgprInfo::SGPRS_MAX)},
				        ticket)) {
					operation->table_ticket = &ticket;
					m_table_ticket_next++;
				}
			}
		}
		const bool resolve_dispatch = operation->kind == GpuOperationKind::DispatchDirect ||
		                              operation->kind == GpuOperationKind::DispatchIndirect;
		const auto resolve_begin    = operation->kind != GpuOperationKind::Callback ? Common::SteadyNs() : 0;
		if ((operation->kind == GpuOperationKind::DrawIndex ||
		     operation->kind == GpuOperationKind::DrawIndirect) &&
		    table_hint == 1u) {
			operation->ahead_note = RenderExecutor::AheadNote::TableSkip;
		} else if (operation->kind == GpuOperationKind::DrawIndex ||
		           operation->kind == GpuOperationKind::DrawAuto) {
			operation->ahead_note = RenderExecutor::AheadNote::NotPrepared;
			operation->resolved =
			    executor.ResolveDrawAhead(*operation->state.context, *operation->state.user_config,
			                              *operation->state.shaders, {}, false, operation->state.context_id,
			                              operation->state.user_config_id);
		} else if (operation->kind == GpuOperationKind::DrawIndirect) {
			ShaderIndirectOffsets offsets;
			if (IndirectDrawOffsets(operation->draw_indirect.registers, offsets)) {
				operation->ahead_note = RenderExecutor::AheadNote::NotPrepared;
				operation->resolved = executor.ResolveDrawAhead(
				    *operation->state.context, *operation->state.user_config,
				    *operation->state.shaders, offsets, true, operation->state.context_id,
				    operation->state.user_config_id);
			}
		} else if (operation->kind == GpuOperationKind::DispatchDirect ||
		           operation->kind == GpuOperationKind::DispatchIndirect) {
			operation->ahead_note = RenderExecutor::AheadNote::NotPrepared;
			if (operation->kind == GpuOperationKind::DispatchDirect) {
				const uint32_t groups[] = {operation->dispatch.thread_group_x,
				                           operation->dispatch.thread_group_y,
				                           operation->dispatch.thread_group_z};
				operation->resolved = executor.ResolveDispatchAhead(
				    *operation->state.context, *operation->state.shaders, groups,
				    operation->dispatch.mode, operation->processor->IsAsyncComputeQueue());
			} else {
				operation->resolved = executor.ResolveIndirectDispatchAhead(
				    *operation->state.context, *operation->state.shaders, operation->dispatch.mode,
				    operation->dispatch.args_addr,
				    operation->processor->IsAsyncComputeQueue());
			}
		}
		if (operation->kind != GpuOperationKind::Callback) {
			// KYTY_AHEAD_HEAP_WALK: an operation only walked ahead still runs as not prepared
			if (operation->resolved != nullptr && !RenderExecutor::IsPrewalk(operation->resolved)) {
				operation->ahead_note = RenderExecutor::AheadNote::Prepared;
			}
			operation->ahead_refusal = RenderExecutor::TakeAheadRefusal();
			RenderExecutor::NoteAhead(resolve_dispatch, operation->ahead_note, Common::SteadyNs() - resolve_begin);
			const auto* next = m_operations.TryPeek();
			operation->stream_in_place = next != nullptr && !IsDrawOperation(next->kind);
		}
		Common::StageDelay(Common::DelayStage::Resolve);
		if (PipeStatsOn()) {
			if (!m_resolved.TryPush(*operation)) {
				const auto since = Common::SteadyNs();
				m_resolved.Push(std::move(*operation));
				NotePipeWait(g_pipe_stats.resolve_out, g_pipe_stats.resolve_out_n, since);
			}
			continue;
		}
		m_resolved.Push(std::move(*operation));
	}
	m_resolved.Stop();
}

void GuestGpu::StopExecution() {
	WaitForExecution();
	m_operations.Stop();
	if (m_resolver.joinable()) {
		m_resolver.join();
	}
	if (m_executor.joinable()) {
		m_executor.join();
	}
}

void CommandProcessor::Reset() {
	m_sh_ctx.Reset();
	m_ucfg.Reset();
	m_ctx.Reset();
	m_ctx_dirty    = true;
	m_ucfg_dirty   = true;
	m_sh_ctx_dirty = true;
	m_saved_ctx.reset();
	m_index_type_and_size              = 0;
	m_index_buffer_size                = 0;
	m_index_base_addr                  = 0;
	m_num_instances.value              = 1;
	m_num_instances.sequence++;
	m_predicate_skip                   = false;
	m_draw_indirect_args_base_addr     = 0;
	m_dispatch_indirect_args_base_addr = 0;
	if (TableContinueEnabled()) {
		if (m_draw_observer == nullptr) m_draw_observer = std::make_unique<DrawStateObserver>();
		m_draw_observer->Invalidate();
	}
}

void CommandProcessor::ResetQueue(uint32_t op) {
	if ((op & Pm4::ResetQueueOp::PopContext) != 0 && m_saved_ctx.has_value()) {
		ApplyContextStateOperation(ContextStateOperation::Pop);
	}
	if ((op & Pm4::ResetQueueOp::CxState) != 0) {
		m_ctx.Reset();
	}
	if ((op & Pm4::ResetQueueOp::ShState) != 0) {
		m_sh_ctx.Reset();
	}
	if ((op & Pm4::ResetQueueOp::UcState) != 0) {
		m_ucfg.Reset();
	}
}

void CommandProcessor::ApplyContextStateOperation(ContextStateOperation operation) {
	m_ctx_dirty = true;
	switch (operation) {
		case ContextStateOperation::Clear: m_ctx.Reset(); break;
		case ContextStateOperation::Push:
			EXIT_IF(m_saved_ctx.has_value());
			m_saved_ctx.emplace(m_ctx);
			break;
		case ContextStateOperation::Pop:
			EXIT_IF(!m_saved_ctx.has_value());
			m_ctx = *m_saved_ctx;
			m_saved_ctx.reset();
			break;
		case ContextStateOperation::PushClear:
			EXIT_IF(m_saved_ctx.has_value());
			m_saved_ctx.emplace(m_ctx);
			m_ctx.Reset();
			break;
	}
}

bool CommandProcessor::GuestMarkersEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_DEBUG_MARKERS");
		const char* skip  = std::getenv("KYTY_SKIP_MARKERS");
		const char* native = std::getenv("KYTY_NATIVE_PASSES");
		return (value != nullptr && value[0] == '1' && value[1] == '\0') || (skip != nullptr && skip[0] != '\0') ||
		       (native != nullptr && native[0] != '\0');
	}();
	return enabled;
}

namespace {

// KYTY_SKIP_MARKERS="<name>;<name>*;...": marker names whose spans lose their draws and dispatches
// (a trailing '*' matches a prefix). KYTY_SKIP_MARKERS_FILE=<path>: only while that file exists.
struct SkipMarkerName {
	std::string text;
	bool        prefix = false;
};

const std::vector<SkipMarkerName>& SkipMarkerNames() {
	static const std::vector<SkipMarkerName> names = [] {
		std::vector<SkipMarkerName> list;
		const char*                 value = std::getenv("KYTY_SKIP_MARKERS");
		if (value == nullptr) {
			return list;
		}
		std::string all(value);
		size_t      start = 0;
		while (start <= all.size()) {
			size_t end = all.find(';', start);
			if (end == std::string::npos) {
				end = all.size();
			}
			std::string item = all.substr(start, end - start);
			if (!item.empty()) {
				SkipMarkerName name;
				name.prefix = item.back() == '*';
				name.text   = name.prefix ? item.substr(0, item.size() - 1) : item;
				Log::WriteToConsoleAndLog(fmt::sprintf("[kyty-skip-markers] draws and dispatches inside marker \"%s\"%s are dropped\n", name.text.c_str(),
				     name.prefix ? " (prefix)" : ""));
				list.push_back(std::move(name));
			}
			start = end + 1;
		}
		return list;
	}();
	return names;
}

bool MarkerNameSkipped(const char* text, size_t max_bytes) {
	const auto& names = SkipMarkerNames();
	if (names.empty()) {
		return false;
	}
	// yotei/debug-markers KYTY_SKIP_MARKERS_EVERY=<n>: a named span is dropped on all but every n-th occurrence (per
	// name, parse order; once-per-frame passes then run every n-th frame), e.g. 2 = half-rate updates
	static const uint32_t every = [] {
		const char* value = std::getenv("KYTY_SKIP_MARKERS_EVERY");
		return value != nullptr ? static_cast<uint32_t>(std::max(0, std::atoi(value))) : 0u;
	}();
	static std::array<uint32_t, 32> seen {};
	const size_t length = strnlen(text, max_bytes);
	for (size_t i = 0; i < names.size(); i++) {
		const auto& name = names[i];
		if (name.prefix ? (length >= name.text.size() && std::memcmp(text, name.text.data(), name.text.size()) == 0)
		                : (length == name.text.size() && std::memcmp(text, name.text.data(), length) == 0)) {
			if (every > 1 && i < seen.size()) {
				return (seen[i]++ % every) != 0;
			}
			return true;
		}
	}
	return false;
}

bool SkipMarkersActive() {
	static const char* file = std::getenv("KYTY_SKIP_MARKERS_FILE");
	if (file == nullptr) {
		return true;
	}
	static std::atomic<uint32_t> checks {0};
	static std::atomic<bool>     active {false};
	if ((checks.fetch_add(1, std::memory_order_relaxed) & 255u) == 0) {
		std::error_code error;
		const bool      now = std::filesystem::exists(file, error);
		if (now != active.exchange(now)) {
			Log::WriteToConsoleAndLog(fmt::sprintf("[kyty-skip-markers] %s (KYTY_SKIP_MARKERS_FILE)\n", now ? "dropping from now on" : "running again"));
		}
	}
	return active.load(std::memory_order_relaxed);
}

std::atomic<uint64_t> g_skipped_marker_ops[3];   // draws, dispatches, indirect draws

}

bool CommandProcessor::NativeCallMarker(const char* text, size_t max_bytes) {
	Native::Call call;
	if (!Native::ParseCall(text, max_bytes, &call)) {
		return false;
	}
	const bool async_queue = IsAsyncComputeQueue();
	EmitHostCommand([this, call, async_queue] {
		m_renderer.GetRenderExecutor().RunNativeCall(CurrentBuffer(), call.id, call.payload, async_queue);
	});
	return true;
}

bool CommandProcessor::SkipInMarkerSpan(int kind) {
	if (m_guest_skip.empty() || m_guest_skip.back() == 0 || !SkipMarkersActive()) {
		return false;
	}
	const uint64_t total = g_skipped_marker_ops[kind].fetch_add(1, std::memory_order_relaxed) + 1;
	if ((total & 0xffffu) == 0) {
		Log::WriteToConsoleAndLog(fmt::sprintf("[kyty-skip-markers] dropped so far: %" PRIu64 " draws, %" PRIu64 " dispatches, %" PRIu64 " indirect draws\n",
		     g_skipped_marker_ops[0].load(), g_skipped_marker_ops[1].load(), g_skipped_marker_ops[2].load()));
	}
	return true;
}

namespace {

// Marker paths live for the whole run: operations keep plain pointers to them.
const char* InternGuestMarker(std::string&& path) {
	static std::mutex                      mutex;
	static std::unordered_set<std::string> paths;
	std::scoped_lock                       lock(mutex);
	return paths.insert(std::move(path)).first->c_str();
}

}

void CommandProcessor::PushGuestMarker(const char* text, size_t max_bytes) {
	// KYTY_NATIVE_PASSES: the span's guest work is dropped and a native pass runs at its pop
	const int native = Native::PassForMarker(text, max_bytes);
	const bool parent_skipped = !m_guest_skip.empty() && m_guest_skip.back() != 0;
	m_guest_native.push_back(parent_skipped ? -1 : native);
	const uint8_t skip = (parent_skipped || native >= 0 || MarkerNameSkipped(text, max_bytes)) ? 1 : 0;
	m_guest_skip.push_back(skip);
	if (m_guest_markers.size() >= 32) {
		m_guest_markers.push_back(m_guest_markers.back());
		return;
	}
	std::string path = m_guest_markers.empty() ? std::string {} : std::string(m_guest_markers.back()) + "/";
	path.append(text, strnlen(text, max_bytes));
	m_guest_markers.push_back(InternGuestMarker(std::move(path)));
}

void CommandProcessor::PopGuestMarker() {
	if (!m_guest_markers.empty()) {
		m_guest_markers.pop_back();
	}
	if (!m_guest_skip.empty()) {
		m_guest_skip.pop_back();
	}
	if (!m_guest_native.empty()) {
		const int native = m_guest_native.back();
		m_guest_native.pop_back();
		if (native >= 0 && SkipMarkersActive()) {
			const bool async_queue = IsAsyncComputeQueue();
			EmitHostCommand([this, native, async_queue] {
				m_renderer.GetRenderExecutor().RunNativePass(CurrentBuffer(), native, async_queue);
			});
		}
	}
}

GpuOperation CommandProcessor::MakeOperation(GpuOperationKind kind) {
	if (!m_particle_batch.empty() && !m_particle_flushing) {
		FlushParticleBatch();
	}
	GpuOperation operation;
	operation.kind          = kind;
	operation.processor     = this;
	operation.marker        = m_guest_markers.empty() ? nullptr : m_guest_markers.back();
	operation.submit_id     = m_submit_id;
	operation.num_instances = m_num_instances;
	operation.after_wait    = std::exchange(m_wait_since_operation, false);
	operation.lane_waits    = std::exchange(m_lane_waits, {});
	operation.guest_sync    = std::exchange(m_acquire_since_operation, false) || operation.after_wait;
	operation.clean         = m_draw_observer != nullptr &&
	                          (kind == GpuOperationKind::DrawIndex || kind == GpuOperationKind::DrawIndirect) &&
	                          m_draw_observer->LastClean();
	if (m_scout_sequence != 0 && (kind == GpuOperationKind::DrawIndex || kind == GpuOperationKind::DrawAuto ||
	                              kind == GpuOperationKind::DrawIndirect)) {
		operation.scout_sequence = m_scout_sequence;
	}
	if (m_pipeline == nullptr) {
		operation.state = {&m_ctx, &m_ucfg, &m_sh_ctx};
	} else if (kind == GpuOperationKind::Callback) {
		operation.state = m_pipeline->NeutralState();
	} else {
		operation.state = SnapshotState(m_pipeline->NextSequence());
	}
	return operation;
}

// sr64-9f KYTY_PARSE_BLOCKS=1: what holds the parse thread inside a queue's processing -- packets that took over 0.3 ms
// by opcode, and waits for a register-state snapshot slot (the ring of KYTY_SNAPSHOT_RING slots is full: execute is
// behind) -- every 10 s as [kyty-parse-blocks]
namespace {
bool ParseBlocksOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_PARSE_BLOCKS");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
int ParseBoundaryWaitsMode() {
	static const int mode = [] {
		const char* value = std::getenv("KYTY_PARSE_BOUNDARY_WAITS");
		return value != nullptr ? std::atoi(value) : 0;
	}();
	return mode;
}
bool ParseBoundaryWaitsOn() {
	return ParseBoundaryWaitsMode() != 0;
}
std::atomic<uint64_t> g_boundary_waits {0}, g_boundary_wait_ns {0}, g_boundary_yields {0}, g_boundary_fetch {0};
void NoteBoundaryWait(uint64_t ns, bool yielded, bool fetch) {
	g_boundary_waits.fetch_add(1, std::memory_order_relaxed);
	g_boundary_wait_ns.fetch_add(ns, std::memory_order_relaxed);
	if (yielded) g_boundary_yields.fetch_add(1, std::memory_order_relaxed);
	if (fetch) g_boundary_fetch.fetch_add(1, std::memory_order_relaxed);
}
std::atomic<uint64_t> g_fetch_syncs {0}, g_fetch_sync_waits {0}, g_fetch_sync_overlap {0}, g_fetch_gpu_modified {0};
std::atomic<uint64_t> g_fetch_skips {0};
bool FetchSyncExactOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_FETCH_SYNC_EXACT");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
std::unordered_set<uint64_t> g_fetch_blocks;   // parse thread
bool FetchBlocksSeen(uint64_t address, uint64_t size) {
	for (auto block = address >> 16u; block <= (address + size - 1) >> 16u; block++)
		if (!g_fetch_blocks.contains(block)) return false;
	return true;
}
void MarkFetchBlocksSeen(uint64_t address, uint64_t size) {
	for (auto block = address >> 16u; block <= (address + size - 1) >> 16u; block++) g_fetch_blocks.insert(block);
}
void NoteFetchSkip() {
	g_fetch_skips.fetch_add(1, std::memory_order_relaxed);
}
void NoteFetchSync(uint32_t overlaps, bool waits) {
	g_fetch_syncs.fetch_add(1, std::memory_order_relaxed);
	if (waits) g_fetch_sync_waits.fetch_add(1, std::memory_order_relaxed);
	if (overlaps != 0) g_fetch_sync_overlap.fetch_add(1, std::memory_order_relaxed);
}
void NoteFetchGpuModified() {
	g_fetch_gpu_modified.fetch_add(1, std::memory_order_relaxed);
}
std::array<uint64_t, 256> g_slow_packets {}, g_slow_packet_ns {};
uint64_t                  g_snapshot_waits = 0, g_snapshot_wait_ns = 0, g_snapshot_wait_max = 0;
int64_t                   g_parse_blocks_last = 0;
void LogParseBlocks() {
	const auto now = Common::SteadyNs();
	if (g_parse_blocks_last == 0) g_parse_blocks_last = now;
	if (now - g_parse_blocks_last < 10'000'000'000ll) return;
	g_parse_blocks_last = now;
	std::string text = fmt::format("[kyty-parse-blocks] last 10 s: fetch syncs {} ({} skipped as exact, {} waited, {} with a pending CP write on the "
	                               "IB, {} IBs GPU-modified after the wait); boundary waits {} ({:.1f} ms, {} yielded to another queue, {} "
	                               "fetch syncs); snapshot slot waits in packets {} ({:.1f} ms, max {:.2f} ms); packets > 0.3 ms:",
	                               g_fetch_syncs.exchange(0), g_fetch_skips.exchange(0), g_fetch_sync_waits.exchange(0), g_fetch_sync_overlap.exchange(0),
	                               g_fetch_gpu_modified.exchange(0),
	                               g_boundary_waits.exchange(0), static_cast<double>(g_boundary_wait_ns.exchange(0)) / 1e6,
	                               g_boundary_yields.exchange(0), g_boundary_fetch.exchange(0), g_snapshot_waits,
	                               static_cast<double>(g_snapshot_wait_ns) / 1e6, static_cast<double>(g_snapshot_wait_max) / 1e6);
	std::array<size_t, 256> order {};
	for (size_t i = 0; i < order.size(); i++) order[i] = i;
	std::ranges::sort(order, [](size_t a, size_t b) { return g_slow_packet_ns[a] > g_slow_packet_ns[b]; });
	for (size_t k = 0; k < 8 && g_slow_packets[order[k]] != 0; k++) {
		text += fmt::format(" op 0x{:02x} {}x {:.1f} ms;", order[k], g_slow_packets[order[k]],
		                    static_cast<double>(g_slow_packet_ns[order[k]]) / 1e6);
	}
	g_slow_packets = {};
	g_slow_packet_ns = {};
	g_snapshot_waits = g_snapshot_wait_ns = g_snapshot_wait_max = 0;
	std::fprintf(stderr, "%s\n", text.c_str());
}
void NoteParsePacket(uint32_t opcode, uint64_t ns) {
	if (ns > 300'000) {
		g_slow_packets[opcode & 255u]++;
		g_slow_packet_ns[opcode & 255u] += ns;
	}
	LogParseBlocks();
}
void NoteSnapshotWait(uint64_t ns) {
	g_snapshot_waits++;
	g_snapshot_wait_ns += ns;
	g_snapshot_wait_max = std::max(g_snapshot_wait_max, ns);
}
}

size_t CommandProcessor::SnapshotRingSize() {
	static const size_t size = [] {
		const char* value = std::getenv("KYTY_SNAPSHOT_RING");
		const auto  slots = value != nullptr ? std::strtoull(value, nullptr, 10) : 0ull;
		return slots >= 16 && slots <= (1ull << 20) ? static_cast<size_t>(slots) : size_t {512};
	}();
	return size;
}

template <typename T>
const T* CommandProcessor::Snapshot(SnapshotRing<T>& ring, const T& live, bool& dirty,
                                    uint64_t sequence, uint64_t* id) {
	static_assert(std::is_trivially_copyable_v<T>);
	if (dirty || ring.current == SnapshotRing<T>::NoCurrent) {
		if (ring.slots == nullptr) {
			ring.size     = SnapshotRingSize();
			ring.slots    = std::make_unique<typename SnapshotRing<T>::Slot[]>(ring.size);
			ring.last_use = std::make_unique<uint64_t[]>(ring.size);
		}
		auto& slot = ring.slots[ring.next];
		if (ParseBlocksOn() && ring.last_use[ring.next] > m_pipeline->ExecutedSequence()) {
			const auto t0 = Common::SteadyNs();
			m_pipeline->WaitForExecution(ring.last_use[ring.next]);
			NoteSnapshotWait(static_cast<uint64_t>(Common::SteadyNs() - t0));
		}
		m_pipeline->WaitForExecution(ring.last_use[ring.next]);
		slot.value   = live;
		slot.id      = s_snapshot_ids.fetch_add(1, std::memory_order_relaxed) + 1;
		ring.current = ring.next;
		ring.next    = ring.next + 1 == ring.size ? 0 : ring.next + 1;
		dirty        = false;
	}
	ring.last_use[ring.current] = sequence;
	if (id != nullptr) {
		*id = ring.slots[ring.current].id;
	}
	return &ring.slots[ring.current].value;
}

bool CommandProcessor::SnapshotWouldBlock() const {
	if (m_pipeline == nullptr) return false;
	const auto executed = m_pipeline->ExecutedSequence();
	const auto blocks   = [executed](const auto& ring, bool dirty) {
		using Ring = std::remove_cvref_t<decltype(ring)>;
		if (ring.slots == nullptr || (!dirty && ring.current != Ring::NoCurrent)) return false;
		return ring.last_use[ring.next] > executed;
	};
	return blocks(m_ctx_snapshots, m_ctx_dirty) || blocks(m_ucfg_snapshots, m_ucfg_dirty) ||
	       blocks(m_sh_ctx_snapshots, m_sh_ctx_dirty);
}

bool CommandProcessor::PacketWouldWait(uint32_t opcode) const {
	if (m_pipeline == nullptr) return false;
	if (opcode == Pm4::IT_INDIRECT_BUFFER && m_fetch_sync_sequence != 0 &&
	    m_fetch_sync_sequence > m_pipeline->ExecutedSequence()) {
		return true;
	}
	return SnapshotWouldBlock();
}

uint32_t GuestGpu::PendingWriteOverlaps(uint64_t address, uint64_t size, uint64_t up_to) {
	ForgetExecutedWrites();
	uint32_t n = 0;
	for (size_t i = 0; i < m_pending_count; i++) {
		const auto* write = &m_pending_writes[(m_pending_first + i) % PendingWriteCapacity];
		if (write->sequence <= up_to && write->address < address + size && address < write->address + write->size) n++;
	}
	return n;
}

bool GuestGpu::PriorityQueueReady() {
	Common::LockGuard lock(m_queue_mutex);
	for (uint32_t id = 0; id < QueueCount; id++) {
		if (id != m_current_queue && !m_queues[id].empty() && !m_queues[id].front().blocked &&
		    IsPriorityQueue(GetProcessor(id).InterruptEventId()))
			return true;
	}
	return false;
}

bool GuestGpu::OtherQueueReady(uint64_t max_dwords) {
	Common::LockGuard lock(m_queue_mutex);
	for (uint32_t id = 0; id < QueueCount; id++) {
		if (id != m_current_queue && !m_queues[id].empty() && !m_queues[id].front().blocked &&
		    m_queues[id].front().commands.size() <= max_dwords)
			return true;
	}
	return false;
}

GpuRegisterState CommandProcessor::SnapshotState(uint64_t sequence) {
	GpuRegisterState state;
	state.context     = Snapshot(m_ctx_snapshots, m_ctx, m_ctx_dirty, sequence, &state.context_id);
	state.user_config = Snapshot(m_ucfg_snapshots, m_ucfg, m_ucfg_dirty, sequence, &state.user_config_id);
	state.shaders     = Snapshot(m_sh_ctx_snapshots, m_sh_ctx, m_sh_ctx_dirty, sequence);
	return state;
}

uint64_t CommandProcessor::Emit(GpuOperation&& operation) {
	if (m_pipeline != nullptr) {
		if (operation.kind != GpuOperationKind::Callback) {
			const auto next = m_pipeline->NextSequence();
			if (next != m_ctx_snapshots.last_use[m_ctx_snapshots.current]) {
				// sr64-9f KYTY_PRIORITY_PARSE_THREAD: the other parse thread emitted while this one waited (parse lock
				// released) between the snapshot and here; the slots' last use is this operation's real sequence (a
				// later one only delays the slots' reuse)
				EXIT_IF(!m_pipeline->PriorityParseOn());
				m_ctx_snapshots.last_use[m_ctx_snapshots.current]       = next;
				m_ucfg_snapshots.last_use[m_ucfg_snapshots.current]     = next;
				m_sh_ctx_snapshots.last_use[m_sh_ctx_snapshots.current] = next;
			}
		}
		return m_pipeline->EmitOperation(std::move(operation));
	}
	Execute(operation);
	return 0;
}

void CommandProcessor::NoteGuestWrite(uint64_t sequence, uint64_t address, uint64_t size,
                                      const void* value) {
	YieldIfWaitedOn(address, size);
	if (m_interrupt_event_id == 0 && size != 0 && Scout::Running()) Scout::NoteWrite(reinterpret_cast<const void*>(address), static_cast<uint32_t>(std::min<uint64_t>(size, UINT32_MAX)));
	if (m_pipeline != nullptr && size != 0) {
		m_pipeline->NoteGuestWrite(sequence, address, size, value, m_lane);
	}
}

void CommandProcessor::EmitHostCommand(Common::UniqueFunction<void>&& command) {
	EmitCallback(std::move(command));
}

void CommandProcessor::NoteDecisionKind(const char* kind) noexcept {   // teemu decisionreadback.py
	t_decision_kind = kind;
}

bool CommandProcessor::DecisionReady(const volatile void* address, size_t size) {
	if (m_pipeline == nullptr || m_pipeline->DecisionReady(address, size)) {
		NoteDecisionKind("condexec");   // teemu decisionreadback.py
		return true;
	}
	SuspendPm4();
	return false;
}

void CommandProcessor::ReadDecisionMemory(const volatile void* address, void* value,
                                          size_t size) {
	if (m_pipeline != nullptr) {
		t_decision_queue  = m_interrupt_event_id;   // teemu decisionreadback.py
		t_decision_marker = m_guest_markers.empty() ? "-" : m_guest_markers.back();
		m_pipeline->ReadDecisionMemory(address, value, size);
		return;
	}
#if defined(ANYPS5_KYTY)
	SettleInPlaceLabels(GetScheduler(), reinterpret_cast<uint64_t>(address), size);
#endif
	CopyFromGuest(value, address, size);
}

namespace {
bool CallbackDrainExactOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_CALLBACK_DRAIN_EXACT");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
// sr64-9f KYTY_CALLBACK_DRAIN_EXACT (v3): the drain an early guest write needs (the label is visible at once): every
// queued host job (copies and deferred protections) done first
void DrainHostCopiesForEarlyWrite(CommandScheduler& scheduler) {
	auto* copies = scheduler.HostCopies();
	if (copies == nullptr) return;
	static const bool urgent_in_drain = [] {
		const char* value = std::getenv("KYTY_URGENT_IN_DRAIN");
		return value != nullptr && value[0] == '1';
	}();
	if (urgent_in_drain) {
		copies->DrainWhile([] { GuestGpu::RunUrgentCommandsWhileWaiting(); });
	} else {
		copies->Drain();
	}
}
}

uint64_t CommandProcessor::EmitCallbackWriting(GpuCallback&& callback, uint64_t address, uint64_t size,
                                               const GpuGuestWrite& write) {
	auto operation                 = MakeOperation(GpuOperationKind::Callback);
	operation.callback             = std::move(callback);
	operation.callback_write_begin = address;
	operation.callback_write_size  = size;
	operation.callback_write_known = true;
	operation.guest_write          = write;
	return Emit(std::move(operation));
}

uint64_t CommandProcessor::EmitCallback(GpuCallback&& callback, const GpuGuestWrite& write) {
	auto operation        = MakeOperation(GpuOperationKind::Callback);
	operation.callback    = std::move(callback);
	operation.guest_write = write;
	return Emit(std::move(operation));
}

// KYTY_LANES: an operation records into its guest queue's lane. What is still pending for the previous lane's
// command buffer (the deferred dispatch barrier) is recorded there first.
void CommandProcessor::EnterLane() {
	// in-place guest memory keeps one lane (its write tracking is not lane-aware)
	const auto lane = InPlaceMemory::Live() ? 0u : m_lane;
	if (CommandScheduler::CurrentLane() == lane) {
		return;
	}
	m_renderer.GetRenderExecutor().FlushDeferredDispatchBarrier();
	m_renderer.GetRenderExecutor().EndDeferredShaderWrites();
	m_renderer.GetRenderExecutor().InvalidateRenderTargetMemo();
	CommandScheduler::SelectLane(lane);
}

// KYTY_LANES: the operation's commands wait on the GPU for the other lanes' work the guest synchronized with
void CommandProcessor::ApplyLaneWaits(const GpuLaneWaits& waits) {
	auto& scheduler = GetScheduler();
	if (scheduler.LaneCount() == 1) {
		return;
	}
	if (waits.all) {
		scheduler.WaitOnLanes(scheduler.RecordedTicks());
	}
	const auto lane = CommandScheduler::CurrentLane();
	for (uint8_t i = 0; i < waits.count; i++) {
		const auto& wait = waits.waits[i];
		if (wait.lane == lane) {
			continue;
		}
		const auto tick = wait.sequence ? GuestGpu::ExecutedTick(wait.value) : wait.value;
		if (tick != 0 && TickLane(tick) != lane) {
			scheduler.WaitOnLane(tick);
		}
	}
}

// KYTY_LABEL_LATENCY=1: per guest queue, how long RELEASE_MEM labels take from parse to execution (when Kyty writes
// most labels) and from execution to the GPU finishing the tick they were recorded into ([kyty-labels] every 10 s)
namespace {
bool LabelLatencyEnabled() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_LABEL_LATENCY");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
struct LabelLatency {
	static constexpr size_t                       Queues = 0x60;
	std::array<std::atomic<uint64_t>, Queues>     count {}, exec_ns {}, exec_max {}, gpu_count {}, gpu_ns {}, gpu_max {};
	std::atomic<uint64_t>                         last_ns {0};
};
LabelLatency& GetLabelLatency() {
	static LabelLatency latency;
	return latency;
}
void AtomicMax(std::atomic<uint64_t>& slot, uint64_t value) {
	auto seen = slot.load(std::memory_order_relaxed);
	while (value > seen && !slot.compare_exchange_weak(seen, value, std::memory_order_relaxed)) {
	}
}
void NoteLabelLatency(int queue_id, uint64_t parse_ns, CommandScheduler& scheduler) {
	auto&      latency = GetLabelLatency();
	const auto queue   = std::min<size_t>(static_cast<size_t>(queue_id), LabelLatency::Queues - 1);
	const auto now     = Common::SteadyNs();
	latency.count[queue].fetch_add(1, std::memory_order_relaxed);
	latency.exec_ns[queue].fetch_add(now - parse_ns, std::memory_order_relaxed);
	AtomicMax(latency.exec_max[queue], now - parse_ns);
	scheduler.DeferHostOperation(
	    [queue, now] {
		    auto&      stats = GetLabelLatency();
		    const auto gpu   = Common::SteadyNs() - now;
		    stats.gpu_count[queue].fetch_add(1, std::memory_order_relaxed);
		    stats.gpu_ns[queue].fetch_add(gpu, std::memory_order_relaxed);
		    AtomicMax(stats.gpu_max[queue], gpu);
	    },
	    true);
	auto last = latency.last_ns.load(std::memory_order_relaxed);
	if (last == 0) {
		latency.last_ns.store(now, std::memory_order_relaxed);
		return;
	}
	if (now - last < 10'000'000'000ull || !latency.last_ns.compare_exchange_strong(last, now)) {
		return;
	}
	std::string line;
	for (size_t q = 0; q < LabelLatency::Queues; q++) {
		const auto n = latency.count[q].exchange(0, std::memory_order_relaxed);
		const auto g = latency.gpu_count[q].exchange(0, std::memory_order_relaxed);
		const auto e = latency.exec_ns[q].exchange(0, std::memory_order_relaxed);
		const auto em = latency.exec_max[q].exchange(0, std::memory_order_relaxed);
		const auto gn = latency.gpu_ns[q].exchange(0, std::memory_order_relaxed);
		const auto gm = latency.gpu_max[q].exchange(0, std::memory_order_relaxed);
		if (n == 0) continue;
		char part[160];
		std::snprintf(part, sizeof(part), " q%02zx %llu labels: parse->execute avg %.2f max %.1f ms, execute->GPU done avg %.2f max %.1f ms;",
		              q, static_cast<unsigned long long>(n), static_cast<double>(e) / 1e6 / static_cast<double>(n),
		              static_cast<double>(em) / 1e6, g != 0 ? static_cast<double>(gn) / 1e6 / static_cast<double>(g) : 0.0,
		              static_cast<double>(gm) / 1e6);
		line += part;
	}
	std::fprintf(stderr, "[kyty-labels] last %.1f s:%s\n", static_cast<double>(now - last) / 1e9, line.c_str());
}
}

// KYTY_EXEC_STATS=1: execution-thread CPU time per guest queue and operation kind ([kyty-exec] every 10 s)
namespace {
struct ExecStats {
	static constexpr size_t Queues = 0x60;
	std::array<std::array<uint64_t, 6>, Queues> ns {};
	std::array<std::array<uint64_t, 6>, Queues> ops {};
	uint64_t                                    last_ns = 0;
	uint64_t                                    frames_at_last = 0;
};
bool ExecStatsEnabled() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_EXEC_STATS");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
ExecStats& GetExecStats() {
	static ExecStats stats;
	return stats;
}
void NoteExecStats(int queue, GpuOperationKind kind, uint64_t ns, uint64_t frames) {
	auto&      stats = GetExecStats();
	const auto q     = std::min<size_t>(static_cast<size_t>(queue), ExecStats::Queues - 1);
	const auto k     = std::min<size_t>(static_cast<size_t>(kind), 5);
	stats.ns[q][k] += ns;
	stats.ops[q][k]++;
	const auto now = Common::SteadyNs();
	if (stats.last_ns == 0) {
		stats.last_ns        = now;
		stats.frames_at_last = frames;
		return;
	}
	if (now - stats.last_ns < 10'000'000'000ull) {
		return;
	}
	const auto   frame_count = std::max<uint64_t>(frames - stats.frames_at_last, 1);
	const double wall_ms     = static_cast<double>(now - stats.last_ns) / 1e6;
	std::string  line;
	double       total = 0;
	static constexpr const char* Kinds[] = {"draw", "auto", "drawi", "cs", "csi", "cb"};
	for (size_t qi = 0; qi < ExecStats::Queues; qi++) {
		uint64_t q_ns = 0, q_ops = 0;
		for (size_t ki = 0; ki < 6; ki++) {
			q_ns += stats.ns[qi][ki];
			q_ops += stats.ops[qi][ki];
		}
		if (q_ops == 0) continue;
		total += static_cast<double>(q_ns) / 1e6;
		char head[96];
		std::snprintf(head, sizeof(head), " q%02zx %.2f ms/frame (%llu ops/frame:", qi,
		              static_cast<double>(q_ns) / 1e6 / static_cast<double>(frame_count),
		              static_cast<unsigned long long>(q_ops / frame_count));
		line += head;
		for (size_t ki = 0; ki < 6; ki++) {
			if (stats.ops[qi][ki] == 0) continue;
			char part[64];
			std::snprintf(part, sizeof(part), " %s %.1f us x%llu", Kinds[ki],
			              static_cast<double>(stats.ns[qi][ki]) / 1e3 / static_cast<double>(stats.ops[qi][ki]),
			              static_cast<unsigned long long>(stats.ops[qi][ki] / frame_count));
			line += part;
		}
		line += ");";
	}
	std::fprintf(stderr, "[kyty-exec] %.1f s, %llu frames: execute thread in operations %.1f ms/frame (%.0f %% of wall);%s\n",
	             wall_ms / 1e3, static_cast<unsigned long long>(frame_count), total / static_cast<double>(frame_count),
	             100.0 * total / wall_ms, line.c_str());
	stats.ns  = {};
	stats.ops = {};
	stats.last_ns        = now;
	stats.frames_at_last = frames;
}
}

// yotei/debug-markers (KYTY_DISPATCH_TIMES=1): execute-thread time per dispatched program (code address), printed every
// 10 s as [kyty-dispatch-times] (top 40): for picking dispatches to hand to the translated-dispatch bypass
namespace {
struct DispatchTime {
	uint64_t ns    = 0;
	uint64_t count = 0;
	uint64_t hash  = 0;
	uint32_t flags = 0;
	int      queue = 0;
};
bool DispatchTimesOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_DISPATCH_TIMES");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
void NoteDispatchTime(int queue, uint64_t code, uint64_t hash, uint32_t flags, uint64_t ns, uint64_t frames) {
	static std::unordered_map<uint64_t, DispatchTime> times;
	static uint64_t                                    last_ns = 0, frames_at_last = 0;
	auto& time = times[code];
	time.ns += ns;
	time.count++;
	if (hash != 0) time.hash = hash;
	time.flags |= flags;
	time.queue = queue;
	const auto now = Common::SteadyNs();
	if (last_ns == 0) {
		last_ns        = now;
		frames_at_last = frames;
		return;
	}
	if (now - last_ns < 10'000'000'000ull) return;
	const auto frame_count = static_cast<double>(std::max<uint64_t>(frames - frames_at_last, 1));
	std::vector<std::pair<uint64_t, DispatchTime>> sorted(times.begin(), times.end());
	std::ranges::sort(sorted, [](const auto& a, const auto& b) { return a.second.ns > b.second.ns; });
	double total = 0;
	for (const auto& [c, t]: sorted) total += static_cast<double>(t.ns);
	std::fprintf(stderr, "[kyty-dispatch-times] %.1f s, %.0f frames: %zu programs, %.2f ms/frame in dispatches\n",
	             static_cast<double>(now - last_ns) / 1e9, frame_count, sorted.size(), total / 1e6 / frame_count);
	for (size_t i = 0; i < std::min<size_t>(sorted.size(), 40); i++) {
		const auto& [c, t] = sorted[i];
		std::fprintf(stderr,
		             "[kyty-dispatch-times] code=0x%010llx hash=0x%016llx q%02x %.1f/frame %.1f us %.3f ms/frame%s%s%s%s\n",
		             static_cast<unsigned long long>(c), static_cast<unsigned long long>(t.hash), t.queue,
		             static_cast<double>(t.count) / frame_count, static_cast<double>(t.ns) / 1e3 / static_cast<double>(t.count),
		             static_cast<double>(t.ns) / 1e6 / frame_count, (t.flags & 1u) != 0 ? " images" : "",
		             (t.flags & 2u) != 0 ? " image-heap" : "", (t.flags & 4u) != 0 ? " address-writes" : "",
		             (t.flags & 8u) != 0 ? " bypassed" : "");
	}
	times.clear();
	last_ns        = now;
	frames_at_last = frames;
}
}

// KYTY_DELAY_EXECUTE_ONLY=<filter> limits the execute-stage delay (causal profiling) to some operations:
// "draws" (graphics queue draws), "gfx-other" (graphics queue non-draws), "async" (asynchronous compute queues)
static bool ExecuteDelayApplies(int queue, GpuOperationKind kind) {
	static const int filter = [] {
		const char* value = std::getenv("KYTY_DELAY_EXECUTE_ONLY");
		if (value == nullptr) return 0;
		const std::string_view text {value};
		return text == "draws" ? 1 : text == "gfx-other" ? 2 : text == "async" ? 3 : 0;
	}();
	const bool draw = kind == GpuOperationKind::DrawIndex || kind == GpuOperationKind::DrawAuto ||
	                  kind == GpuOperationKind::DrawIndirect;
	switch (filter) {
		case 1: return queue == 0 && draw;
		case 2: return queue == 0 && !draw;
		case 3: return queue >= 0x20;
		default: return true;
	}
}

// yotei/debug-markers (libprosperopkg-80, 2026-11-25): KYTY_EXEC_TIMELINE=<start s>:<length s> records every executed
// operation in that window of the run (seconds from the first executed operation): execute start and end (steady ns,
// the clock of the label and queue traces' t=), parse sequence, guest queue, kind, program hash (dispatches), guest
// marker. Written once at the window end to kyty-exec-timeline-<pid>.txt (current directory).
namespace {
struct ExecTimelineEntry {
	uint64_t    start;
	uint64_t    end;
	uint64_t    sequence;
	uint64_t    hash;
	const char* marker;
	uint32_t    queue;
	uint32_t    kind;
};
struct ExecTimeline {
	bool                           on = false;
	uint64_t                       origin = 0, from = 0, until = 0;
	bool                           written = false;
	std::vector<ExecTimelineEntry> entries;
};
ExecTimeline& Timeline() {
	static ExecTimeline timeline = [] {
		ExecTimeline t;
		const char* value = std::getenv("KYTY_EXEC_TIMELINE");
		double      start = 0, length = 0;
		if (value != nullptr && std::sscanf(value, "%lf:%lf", &start, &length) == 2 && length > 0) {
			t.on     = true;
			t.origin = Common::SteadyNs();
			t.from   = t.origin + static_cast<uint64_t>(start * 1e9);
			t.until  = t.from + static_cast<uint64_t>(length * 1e9);
			t.entries.reserve(4u << 20u);
		}
		return t;
	}();
	return timeline;
}
void WriteExecTimeline(ExecTimeline& t) {
	t.written = true;
	char name[96];
	std::snprintf(name, sizeof(name), "kyty-exec-timeline-%d.txt", static_cast<int>(getpid()));
	FILE* file = std::fopen(name, "w");
	if (file == nullptr) return;
	std::fprintf(file, "# start_ns end_ns sequence queue kind hash marker (kind: 0 draw 1 auto 2 drawi 3 cs 4 csi 5 cb)\n");
	for (const auto& e: t.entries) {
		std::fprintf(file, "%llu %llu %llu %u %u %016llx %s\n", static_cast<unsigned long long>(e.start),
		             static_cast<unsigned long long>(e.end), static_cast<unsigned long long>(e.sequence), e.queue, e.kind,
		             static_cast<unsigned long long>(e.hash), e.marker != nullptr && e.marker[0] != '\0' ? e.marker : "-");
	}
	std::fclose(file);
	std::fprintf(stderr, "[kyty-exec-timeline] %zu operations written to %s\n", t.entries.size(), name);
	t.entries = {};
}
}

namespace {
std::atomic<uint64_t> g_drain_skipped {0}, g_drain_kept_known {0}, g_drain_kept_unknown {0};
std::atomic<int64_t>  g_drain_last {0};
void LogDrains() {
	const auto now  = Common::SteadyNs();
	auto       last = g_drain_last.load(std::memory_order_relaxed);
	if (last == 0) {
		g_drain_last.compare_exchange_strong(last, now);
		return;
	}
	if (now - last < 10'000'000'000ll || !g_drain_last.compare_exchange_strong(last, now)) return;
	std::fprintf(stderr, "[kyty-callback-drains] last 10 s: %llu skipped (no pending host copy reads the written range), "
	             "%llu kept (overlap), %llu kept (unknown writes)\n",
	             static_cast<unsigned long long>(g_drain_skipped.exchange(0)),
	             static_cast<unsigned long long>(g_drain_kept_known.exchange(0)),
	             static_cast<unsigned long long>(g_drain_kept_unknown.exchange(0)));
}
void NoteDrainSkipped() {
	g_drain_skipped.fetch_add(1, std::memory_order_relaxed);
	LogDrains();
}
void NoteDrainKept(bool known) {
	(known ? g_drain_kept_known : g_drain_kept_unknown).fetch_add(1, std::memory_order_relaxed);
	LogDrains();
}
}

// sr64-9f KYTY_GPU_OP_TIMES=1: GPU time per operation (timestamp queries; SR64-work/e5/plog/gpuoptimes2.py)
namespace {
struct GpuOpTimes {
	static constexpr uint32_t PoolSize = 1u << 16u;
	struct Rec {
		uint32_t    query;
		uint64_t    a, b;   // dispatch: hash (or 0), code address; draw: vertex code, pixel code
		const char* marker;
		uint32_t    kind, queue;
		uint64_t    seq;
	};
	struct Key {
		uint64_t  a, b;
		uintptr_t marker;
		uint32_t  kind, queue;
		auto      operator<=>(const Key&) const = default;
	};
	struct Agg {
		uint64_t    count = 0, ns = 0, raw_ns = 0, max_ns = 0;
		const char* marker = nullptr;
	};
	bool                 on = false;
	bool                 created = false;
	uint64_t             long_ns = 5'000'000;
	vk::Device           device;
	vk::QueryPool        pool;
	double               period_ns = 1.0;
	uint32_t             next = 0;
	std::vector<uint8_t> busy;
	std::deque<Rec>      pending;
	std::map<Key, Agg>   agg;
	uint64_t             last_end = 0, outside_ns = 0, dropped = 0, ops = 0, longs = 0;
	int64_t              last_print = 0;
	uint64_t             frames_at = 0;
	static GpuOpTimes& Get() {
		static GpuOpTimes t = [] {
			GpuOpTimes g;
			const char* value = std::getenv("KYTY_GPU_OP_TIMES");
			g.on              = value != nullptr && value[0] == '1';
			if (const char* ms = std::getenv("KYTY_GPU_OP_LONG_MS"); ms != nullptr) {
				g.long_ns = static_cast<uint64_t>(std::strtod(ms, nullptr) * 1e6);
			}
			return g;
		}();
		return t;
	}
	bool Create(GraphicContext& graphics) {
		if (created) return pool != nullptr;
		created   = true;
		device    = graphics.device;
		period_ns = graphics.physical_device_properties.limits.timestampPeriod;
		vk::QueryPoolCreateInfo info {};
		info.queryType  = vk::QueryType::eTimestamp;
		info.queryCount = PoolSize;
		if (device.createQueryPool(&info, nullptr, &pool) != vk::Result::eSuccess) {
			pool = nullptr;
			std::fprintf(stderr, "[kyty-gpu-op-times] could not create the timestamp query pool\n");
			return false;
		}
		device.resetQueryPool(pool, 0, PoolSize);
		busy.assign(PoolSize / 2, 0);
		return true;
	}
	static std::string Marker(const char* m) {
		std::string s = m != nullptr && m[0] != '\0' ? m : "-";
		for (auto& c: s) {
			if (c == ' ') c = '_';
		}
		return s;
	}
	void Poll(uint64_t frame) {
		while (!pending.empty()) {
			const auto& r = pending.front();
			std::array<uint64_t, 4> data {};
			const auto result = device.getQueryPoolResults(pool, r.query, 2, sizeof(data), data.data(), 2 * sizeof(uint64_t),
			                                               vk::QueryResultFlagBits::e64 |
			                                                   vk::QueryResultFlagBits::eWithAvailability);
			if (result != vk::Result::eSuccess || data[1] == 0 || data[3] == 0) break;
			const auto begin = static_cast<uint64_t>(static_cast<double>(data[0]) * period_ns);
			const auto end   = static_cast<uint64_t>(static_cast<double>(data[2]) * period_ns);
			uint64_t   attributed = 0, gap = 0;
			if (end > last_end) {
				const auto from = std::max(begin, last_end);
				attributed      = end > from ? end - from : 0;
				if (last_end != 0 && begin > last_end) {
					gap = begin - last_end;
					outside_ns += gap;
				}
				last_end = end;
			}
			const uint64_t raw = end > begin ? end - begin : 0;
			auto&          a   = agg[{r.a, r.b, reinterpret_cast<uintptr_t>(r.marker), r.kind, r.queue}];
			a.count++;
			a.ns += attributed;
			a.raw_ns += raw;
			a.max_ns = std::max(a.max_ns, attributed);
			a.marker = r.marker;
			if (attributed >= long_ns || raw >= 4 * long_ns) {
				longs++;
				std::fprintf(stderr,
				             "[kyty-gpu-op-long] %.2f ms (raw %.2f, idle gap before %.2f) q%u k%u %016llx %llx %s seq %llu "
				             "flip %llu\n",
				             static_cast<double>(attributed) / 1e6, static_cast<double>(raw) / 1e6,
				             static_cast<double>(gap) / 1e6, r.queue, r.kind, static_cast<unsigned long long>(r.a),
				             static_cast<unsigned long long>(r.b), Marker(r.marker).c_str(),
				             static_cast<unsigned long long>(r.seq), static_cast<unsigned long long>(frame));
			}
			busy[r.query / 2] = 0;
			pending.pop_front();
		}
		const auto now = Common::SteadyNs();
		if (last_print == 0) {
			last_print = now;
			frames_at  = frame;
			return;
		}
		if (now - last_print < 10'000'000'000ll) return;
		const double frames = static_cast<double>(std::max<uint64_t>(frame - frames_at, 1));
		last_print = now;
		frames_at  = frame;
		std::vector<std::pair<Key, Agg>> rows(agg.begin(), agg.end());
		std::ranges::sort(rows, [](const auto& x, const auto& y) { return x.second.ns > y.second.ns; });
		uint64_t total = 0, worst = 0;
		for (const auto& [k, a]: rows) {
			total += a.ns;
			worst = std::max(worst, a.max_ns);
		}
		std::string text = fmt::format(
		    "[kyty-gpu-op-times] {:.0f} frames: attributed {:.2f} ms/frame, outside operations {:.2f} ms/frame, {} ops, "
		    "{} dropped, {} programs, longest op {:.2f} ms, {} ops of {:.1f} ms or more\n",
		    frames, static_cast<double>(total) / 1e6 / frames, static_cast<double>(outside_ns) / 1e6 / frames, ops,
		    dropped, rows.size(), static_cast<double>(worst) / 1e6, longs, static_cast<double>(long_ns) / 1e6);
		for (size_t i = 0; i < std::min<size_t>(rows.size(), 40); i++) {
			const auto& [k, a] = rows[i];
			text += fmt::format("[kyty-gpu-op-times] {:.3f} ms/frame {:.1f}/frame raw {:.3f} max {:.2f} q{} k{} {:016x} {:x} {}\n",
			                    static_cast<double>(a.ns) / 1e6 / frames, static_cast<double>(a.count) / frames,
			                    static_cast<double>(a.raw_ns) / 1e6 / frames, static_cast<double>(a.max_ns) / 1e6, k.queue,
			                    k.kind, k.a, k.b, Marker(a.marker));
		}
		std::fputs(text.c_str(), stderr);
		agg.clear();
		outside_ns = 0;
		ops        = 0;
		dropped    = 0;
		longs      = 0;
	}
};
} // namespace

void CommandProcessor::Execute(GpuOperation& operation) {
	EXIT_IF(operation.processor != this);
	if (BufferCache::AheadClassifyOn()) m_renderer.GetBufferCache().ClassifyAheadRefusals();
	struct TimelineRecord {
		CommandProcessor& cp;
		GpuOperation&     operation;
		uint64_t          start;
		~TimelineRecord() {
			if (start == 0) return;
			auto&      t   = Timeline();
			const auto end = Common::SteadyNs();
			if (end > t.until) {
				if (!t.written) WriteExecTimeline(t);
				return;
			}
			const bool dispatch = operation.kind == GpuOperationKind::DispatchDirect ||
			                      operation.kind == GpuOperationKind::DispatchIndirect;
			t.entries.push_back({.start    = start,
			                     .end      = end,
			                     .sequence = operation.sequence,
			                     .hash     = dispatch ? cp.m_renderer.GetRenderExecutor().m_last_dispatch.hash : 0,
			                     .marker   = operation.marker,
			                     .queue    = static_cast<uint32_t>(cp.m_interrupt_event_id),
			                     .kind     = static_cast<uint32_t>(operation.kind)});
		}
	} timeline_record {*this, operation, [] {
		                    auto& t = Timeline();
		                    if (!t.on || t.written) return uint64_t {0};
		                    const auto now = Common::SteadyNs();
		                    return now >= t.from ? now : uint64_t {0};
	                    }()};
	// sr64fa: batched translated dispatches (translatedShaders.h); their batches live on lane 0, so other lanes leave
	// them to lane 0's next operation or submit (libprosperopkg-80, combined tree)
	// (sr64fa: they end at any other operation and at a guest sync - acquire, wait, or a folded partial flush - before
	// a dispatch)
	static const bool cross_queue = [] {
		const char* value = std::getenv("KYTY_BATCH_CROSS_QUEUE");
		return value != nullptr && value[0] == '1';
	}();
	if ((operation.kind != GpuOperationKind::DispatchDirect || operation.guest_sync) &&
	    CommandScheduler::CurrentLane() == 0 &&
	    !(cross_queue && !operation.guest_sync &&
	      (IsDrawOperation(operation.kind) || operation.kind == GpuOperationKind::DispatchIndirect) &&
	      TranslatedOpenOnlyOtherQueues(&GetScheduler(), static_cast<uint32_t>(m_interrupt_event_id)))) {
		TranslatedFlushPending(&GetScheduler(), operation.kind != GpuOperationKind::DispatchDirect ? 0u : 1u);
	}
	if (ExecuteDelayApplies(m_interrupt_event_id, operation.kind)) {
		Common::StageDelay(Common::DelayStage::Execute);
	}
	struct ExecTimer {
		CommandProcessor& cp;
		GpuOperationKind  kind;
		uint64_t          start;
		~ExecTimer() {
			if (start != 0) {
				NoteExecStats(cp.m_interrupt_event_id, kind, Common::SteadyNs() - start, cp.m_renderer.FlipNumber());
			}
		}
	} exec_timer {*this, operation.kind, ExecStatsEnabled() ? Common::SteadyNs() : 0};
	struct DispatchTimer {
		CommandProcessor& cp;
		uint64_t          code;
		uint64_t          start;
		~DispatchTimer() {
			if (start == 0) return;
			const auto& last = cp.m_renderer.GetRenderExecutor().m_last_dispatch;
			NoteDispatchTime(cp.m_interrupt_event_id, code, last.hash, last.flags, Common::SteadyNs() - start,
			                 cp.m_renderer.FlipNumber());
		}
	} dispatch_timer {*this,
	                  (operation.kind == GpuOperationKind::DispatchDirect ||
	                   operation.kind == GpuOperationKind::DispatchIndirect) && operation.state.shaders != nullptr
	                      ? operation.state.shaders->GetCs().cs_regs.data_addr
	                      : 0,
	                  DispatchTimesOn() &&
	                          (operation.kind == GpuOperationKind::DispatchDirect ||
	                           operation.kind == GpuOperationKind::DispatchIndirect)
	                      ? (m_renderer.GetRenderExecutor().m_last_dispatch = {}, Common::SteadyNs())
	                      : 0};
	// translatedBypass.h: what the bypass host took is recorded before anything else (on the lane it was taken on);
	// a dispatch on the same lane is offered to the host first and flushes only if the host leaves it to Kyty
	if (auto& executor = m_renderer.GetRenderExecutor(); executor.BypassPending()) {
		const bool dispatch = operation.kind == GpuOperationKind::DispatchDirect ||
		                      operation.kind == GpuOperationKind::DispatchIndirect;
		const auto lane     = InPlaceMemory::Live() ? 0u : m_lane;
		if (!dispatch || CommandScheduler::CurrentLane() != lane) executor.FlushBypass(CurrentBuffer());
	}
	EnterLane();
	// KYTY_LANES: which tick the operation's commands went into (waiters on its writes wait for it)
	struct NoteExecuted {
		CommandProcessor& cp;
		uint64_t          sequence;
		~NoteExecuted() {
			if (sequence != 0 && LanesActive()) {
				GuestGpu::NoteExecutedTick(sequence, cp.GetScheduler().CurrentTick());
			}
		}
	} note_executed {*this, operation.sequence};
	if (operation.scout_sequence != 0 && Scout::Running()) Scout::EnterSubmission(operation.scout_sequence);
	BindState(operation.state);
	if (!operation.lane_waits.Empty()) {
		ApplyLaneWaits(operation.lane_waits);
	}
	// causal profiling (KYTY_DELAY_GPU_BYTES=<bytes>): extra GPU work on the graphics lane, a buffer fill per
	// non-draw operation (draws are left alone so render passes are not split)
	if (static const uint64_t gpu_bytes = [] {
		    const char* value = std::getenv("KYTY_DELAY_GPU_BYTES");
		    return value != nullptr ? std::strtoull(value, nullptr, 10) & ~uint64_t {3} : 0ull;
	    }();
	    gpu_bytes != 0 && CommandScheduler::CurrentLane() == 0 && operation.kind != GpuOperationKind::DrawIndex &&
	    operation.kind != GpuOperationKind::DrawAuto && operation.kind != GpuOperationKind::DrawIndirect &&
	    !GetScheduler().Current().IsRendering() && [] {
		    // KYTY_DELAY_GPU_EVERY=<n>: only every n-th such operation (few large fills keep the CPU cost negligible)
		    static const uint64_t every = [] {
			    const char* value = std::getenv("KYTY_DELAY_GPU_EVERY");
			    return value != nullptr ? std::max<uint64_t>(std::strtoull(value, nullptr, 10), 1) : 1ull;
		    }();
		    static uint64_t counter = 0;
		    return ++counter % every == 0;
	    }()) {
		static std::unique_ptr<Buffer> scratch;
		if (!scratch) {
			scratch = std::make_unique<Buffer>(m_renderer.GetGraphics(), GetScheduler(), MemoryUsage::DeviceLocal, 0,
			                                   vk::BufferUsageFlagBits::eTransferDst, gpu_bytes);
		}
		scratch->Fill(0, gpu_bytes, 0);
	}
	// sr64-9f KYTY_GPU_OP_TIMES=1: timestamps around the operation (lane 0)
	struct GpuOpTimer {
		CommandProcessor& cp;
		GpuOperation&     op;
		uint32_t          query;
		~GpuOpTimer() {
			if (query == UINT32_MAX) return;
			auto& t = GpuOpTimes::Get();
			if (CommandScheduler::CurrentLane() != 0) {
				t.busy[query / 2] = 0;
				return;
			}
			cp.GetScheduler().Current().Handle().writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, t.pool, query + 1);
			const bool dispatch = op.kind == GpuOperationKind::DispatchDirect || op.kind == GpuOperationKind::DispatchIndirect;
			uint64_t   a = 0, b = 0;
			if (dispatch) {
				a = cp.m_renderer.GetRenderExecutor().m_last_dispatch.hash;
				b = op.state.shaders != nullptr ? op.state.shaders->GetCs().cs_regs.data_addr : 0;
			} else if (IsDrawOperation(op.kind) && op.state.shaders != nullptr) {
				a = op.state.shaders->GetVs().gs_regs.data_addr != 0 ? op.state.shaders->GetVs().gs_regs.data_addr
				                                                     : op.state.shaders->GetVs().es_regs.data_addr;
				b = op.state.shaders->GetPs().ps_regs.data_addr;
			}
			t.pending.push_back({query, a, b, op.marker, static_cast<uint32_t>(op.kind),
			                     static_cast<uint32_t>(cp.m_interrupt_event_id), op.sequence});
			t.ops++;
			t.Poll(cp.m_renderer.FlipNumber());
		}
	} gpu_op_timer {*this, operation, [&]() -> uint32_t {
		                auto& t = GpuOpTimes::Get();
		                if (!t.on || CommandScheduler::CurrentLane() != 0 || !t.Create(m_renderer.GetGraphics())) {
			                return UINT32_MAX;
		                }
		                const auto query = t.next;
		                if (t.busy[query / 2] != 0) {
			                t.dropped++;
			                return UINT32_MAX;
		                }
		                t.next = (t.next + 2) % GpuOpTimes::PoolSize;
		                t.busy[query / 2] = 1;
		                t.device.resetQueryPool(t.pool, query, 2);
		                GetScheduler().Current().Handle().writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, t.pool, query);
		                return query;
	                }()};
	RenderExecutor::s_exec_sequence = operation.sequence;
	RenderExecutor::s_exec_queue    = static_cast<uint32_t>(m_interrupt_event_id);
	m_renderer.GetRenderExecutor().SetTableTicket(operation.table_ticket);
	m_renderer.NoteOperation(operation.submit_id, operation.after_wait);
#if defined(ANYPS5_KYTY)
	BufferCache::NoteOperationGeneration(operation.submit_id, operation.after_wait || operation.guest_sync ||
	                                                              operation.kind == GpuOperationKind::Callback);
#endif
	auto& executor = m_renderer.GetRenderExecutor();
	executor.SetGuestMarker(operation.marker);
	// KYTY_DEBUG_MARKERS=1 (yotei/debug-markers): one GPU label around everything the operation records -- the
	// guest draw/dispatch (inner cs/ps/... labels) plus Kyty's own work for it (uploads, barriers, detiling,
	// callbacks), so a GPU trace separates Kyty's per-operation overhead from the game's shaders.
	struct OperationLabel {
		CommandProcessor* cp = nullptr;
		~OperationLabel() {
			if (cp != nullptr) cp->CurrentBuffer().Handle().endDebugLabel();
		}
	} operation_label;
	if (Libs::Graphics::DebugMarkersEnabled()) {
		static constexpr const char* KindNames[] = {"op-draw", "op-draw", "op-draw", "op-cs", "op-csi", "op-cb"};
		const auto kind = static_cast<size_t>(operation.kind);
		std::array<char, 16> detail {};
		std::snprintf(detail.data(), detail.size(), "q%u", static_cast<unsigned>(m_interrupt_event_id));
		CurrentBuffer().Handle().beginDebugLabel(kind < 6 ? KindNames[kind] : "op", 0, detail.data(), operation.marker);
		operation_label.cp = this;
	}
	executor.UseContextId(operation.state.context_id, operation.state.user_config_id);
	executor.BeginGuestOperation(static_cast<uint32_t>(m_interrupt_event_id),
	                             operation.kind == GpuOperationKind::DispatchDirect ||
	                                 operation.kind == GpuOperationKind::DispatchIndirect,
	                             operation.kind == GpuOperationKind::DrawIndex ||
	                                 operation.kind == GpuOperationKind::DrawAuto ||
	                                 operation.kind == GpuOperationKind::DrawIndirect,
	                             operation.guest_sync);
	if (operation.after_wait) {
		executor.InvalidateRenderTargetMemo();
	}
	if (operation.kind != GpuOperationKind::DrawIndex &&
	    operation.kind != GpuOperationKind::DrawAuto &&
	    operation.kind != GpuOperationKind::DrawIndirect) {
		executor.InvalidateRenderTargetMemo();
		// KYTY_NO_CALLBACK_DRAIN=1 (yotei/debug-markers, unsafe ceiling test): callbacks don't wait for the host copies
		// first (a callback that writes guest memory a pending copy reads could then be seen early by the GPU)
		static const bool no_callback_drain = [] {
			const char* value = std::getenv("KYTY_NO_CALLBACK_DRAIN");
			return value != nullptr && value[0] == '1';
		}();
		// KYTY_URGENT_IN_DRAIN=1 (libprosperopkg-80): while the drain waits for the host copies, serve urgent commands
		// (game threads' readbacks) instead of leaving them waiting until this operation is done
		static const bool urgent_in_drain = [] {
			const char* value = std::getenv("KYTY_URGENT_IN_DRAIN");
			return value != nullptr && value[0] == '1';
		}();
		static const bool drain_exact = [] {
			const char* value = std::getenv("KYTY_CALLBACK_DRAIN_EXACT");
			return value != nullptr && value[0] == '1';
		}();
		auto* exact_copies = drain_exact && operation.kind == GpuOperationKind::Callback && operation.callback_write_known
		                         ? GetScheduler().HostCopies()
		                         : nullptr;
		const uint64_t overlap = exact_copies != nullptr
		                             ? exact_copies->SourcePendingUpTo(operation.callback_write_begin, operation.callback_write_size)
		                             : 0;
		if (exact_copies != nullptr && overlap == 0) {
			NoteDrainSkipped();
		} else if (exact_copies != nullptr) {
			// wait only for the copies up to the last one that reads the written range (they complete in order)
			NoteDrainKept(true);
			(void)exact_copies->Flush();
			exact_copies->WaitFor(overlap);
		} else if (auto* copies = GetScheduler().HostCopies();
		    copies != nullptr && operation.kind == GpuOperationKind::Callback && !no_callback_drain) {
			if (drain_exact) NoteDrainKept(operation.callback_write_known);
			if (urgent_in_drain) {
				copies->DrainWhile([] { GuestGpu::RunUrgentCommandsWhileWaiting(); });
			} else {
				copies->Drain();
			}
		}
	}
	m_renderer.GetBufferCache().SetStreamInPlace(operation.stream_in_place);
#if defined(ANYPS5_KYTY)
	const bool submit_when_idle = operation.kind != GpuOperationKind::Callback;
#else
	const bool submit_when_idle = false;
#endif
	struct CommitWriteTicks {
		RenderContext& renderer;
		bool           submit_when_idle;
		~CommitWriteTicks() {
			auto& scheduler = renderer.GetCommandScheduler();
			if (renderer.GetBufferCache().CommitWriteTicks()) {
				scheduler.Flush();
			} else if (submit_when_idle) {
				const auto submitted = scheduler.SubmittedTick();
				if (submitted + TickStep != scheduler.CurrentTick()) {
					return;
				}
				auto& master = scheduler.GetMasterSemaphore();
				bool  idle   = master.IsFree(submitted);
				if (!idle) {
					static thread_local std::chrono::steady_clock::time_point last_refresh {};
					const auto now = std::chrono::steady_clock::now();
					if (now - last_refresh >= std::chrono::microseconds(25)) {
						last_refresh = now;
						master.Refresh();
						idle = master.IsFree(submitted);
					}
				}
				// KYTY_IDLE_SUBMIT (yotei/debug-markers): 1 (default) submits whenever the GPU is idle; 0 never does;
				// "pass" doesn't while a render pass is open (every such submit splits the pass: the next draw
				// begins a new one, ~40 us each on NVIDIA).
				static const int mode = [] {
					const char* value = std::getenv("KYTY_IDLE_SUBMIT");
					if (value == nullptr) return 1;
					if (value[0] == '0') return 0;
					if (value[0] == 'p') return 2;
					return 1;
				}();
				if (idle && mode == 2 && scheduler.Current().IsRendering()) {
					idle = false;
				}
				if (idle && mode != 0) {
					scheduler.Flush();
				}
			}
		}
	} commit_write_ticks {m_renderer, submit_when_idle};
	switch (operation.kind) {
		case GpuOperationKind::DrawIndex:
		case GpuOperationKind::DrawAuto: {
			executor.BeginAheadOperation(operation.resolved, operation.ahead_note, operation.ahead_refusal);
			if (operation.kind == GpuOperationKind::DrawIndex) {
				ExecuteDrawIndex(operation, operation.draw_index);
			} else {
				ExecuteDrawAuto(operation, operation.draw_auto);
			}
			executor.EndAheadOperation();
			if (operation.resolved != nullptr) {
				RenderExecutor::ReleaseResolvedDraw(operation.resolved);
			}
			break;
		}
		case GpuOperationKind::DrawIndirect:
			executor.BeginAheadOperation(operation.resolved, operation.ahead_note, operation.ahead_refusal);
			ExecuteDrawIndirect(operation);
			executor.EndAheadOperation();
			if (operation.resolved != nullptr) {
				RenderExecutor::ReleaseResolvedDraw(operation.resolved);
			}
			break;
		case GpuOperationKind::DispatchDirect: {
			const auto& dispatch = operation.dispatch;
			executor.BeginAheadOperation(operation.resolved, operation.ahead_note, operation.ahead_refusal);
			ExecuteDispatchDirect(operation, dispatch.thread_group_x, dispatch.thread_group_y,
			                      dispatch.thread_group_z, dispatch.mode);
			executor.EndAheadOperation();
			if (operation.resolved != nullptr) {
				RenderExecutor::ReleaseResolvedDraw(operation.resolved);
			}
			break;
		}
		case GpuOperationKind::DispatchIndirect:
			executor.BeginAheadOperation(operation.resolved, operation.ahead_note, operation.ahead_refusal);
			ExecuteDispatchIndirect(operation);
			executor.EndAheadOperation();
			if (operation.resolved != nullptr) {
				RenderExecutor::ReleaseResolvedDraw(operation.resolved);
			}
			break;
		case GpuOperationKind::Callback:
			if (operation.callback) {
				operation.callback();
			}
			break;
	}
	if (auto* copies = GetScheduler().HostCopies(); copies != nullptr) {
		(void)copies->Flush();
	}
}

void CommandProcessor::BindState(const GpuRegisterState& state) {
	GetScheduler().Begin(*state.context, *state.user_config, *state.shaders);
}

void CommandProcessor::BufferInit() {
	if (m_pipeline == nullptr) {
		Emit(MakeOperation(GpuOperationKind::Callback));
	}
}

void CommandProcessor::BufferFlush() {
	// writes no guest memory (KYTY_CALLBACK_DRAIN_EXACT: no host-copy drain for it)
	EmitCallbackWriting([this] { GetScheduler().Flush(); }, 0, 0);
}

// KYTY_LANES: what a blocked wait needs may be pending on any lane
void CommandProcessor::BufferFlushAllLanes() {
	EmitCallback([this] {
		GetScheduler().Flush();
		GetScheduler().FlushAllLanes();
	});
}

void CommandProcessor::NoteRecordedWork() {
	const auto tick = GetScheduler().CurrentTick();
	if (tick != m_batch_tick) {
		m_batch_tick = tick;
		m_batch_work = 0;
	}
	m_batch_work++;
}

void CommandProcessor::BufferFlushIfBatchReady() {
	// writes no guest memory (KYTY_CALLBACK_DRAIN_EXACT: no host-copy drain for it)
	EmitCallbackWriting([this] {
		constexpr uint32_t MinBatchWork = 64;
		if (GetScheduler().CurrentTick() == m_batch_tick && m_batch_work >= MinBatchWork) {
			GetScheduler().Flush();
		}
	}, 0, 0);
}

void CommandProcessor::BufferWait() {
	EmitCallback([this] { GetScheduler().Finish(); });
}

void CommandProcessor::RunGarbageCollector() {
	EmitCallback([this] { m_renderer.RunGarbageCollector(); });
}

#if defined(ANYPS5_KYTY)
void CommandProcessor::WaitForRewind(bool valid, const uint32_t* control) {
	if (!valid) {
		if (g_gpu_state != nullptr) {
			g_gpu_state->NoteBlockedRewind(reinterpret_cast<uint64_t>(control));
		}
		SuspendPm4();
	} else {
		m_renderer.CollectHotPageWrites();
	}
}
#else
void CommandProcessor::WaitForRewind(bool valid) {
	if (!valid) {
		SuspendPm4();
	} else {
		m_renderer.CollectHotPageWrites();
	}
}
#endif

bool TestWaitRegMemValue(uint64_t value, uint64_t ref, uint64_t mask, uint32_t func) {
	switch (func) {
		case 0: return true;
		case 1: return (value & mask) < ref;
		case 2: return (value & mask) <= ref;
		case 3: return (value & mask) == ref;
		case 4: return (value & mask) != ref;
		case 5: return (value & mask) >= ref;
		case 6: return (value & mask) > ref;
		default: EXIT("unknown wait compare function: %" PRIu32 "\n", func);
	}

	return false;
}

// yotei/debug-markers KYTY_WAIT_STATS=1: WAIT_REG_MEM waits that blocked a queue's parse, per waiting queue: how many and
// how long until the awaited value showed (resume), plus the address that blocked longest ([kyty-waits] every 10 s)
namespace {
struct WaitQueueStats {
	uint64_t n = 0, ns = 0, max_ns = 0, max_addr = 0;
};
std::mutex                                 g_wait_stats_mutex;
std::array<WaitQueueStats, 256>            g_wait_stats {};
int64_t                                    g_wait_stats_last = 0;
bool WaitStatsOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_WAIT_STATS");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
void NoteWaitBlocked(uint32_t queue, uint64_t addr, int64_t ns) {
	std::lock_guard lock(g_wait_stats_mutex);
	auto& q = g_wait_stats[queue & 255u];
	q.n++;
	q.ns += static_cast<uint64_t>(ns);
	if (static_cast<uint64_t>(ns) > q.max_ns) {
		q.max_ns   = static_cast<uint64_t>(ns);
		q.max_addr = addr;
	}
	const auto now = Common::SteadyNs();
	if (g_wait_stats_last == 0) g_wait_stats_last = now;
	if (now - g_wait_stats_last < 10000000000ll) return;
	const double seconds = static_cast<double>(now - g_wait_stats_last) / 1e9;
	g_wait_stats_last    = now;
	std::string out = fmt::format("[kyty-waits] last {:.0f} s, WAIT_REG_MEM that blocked parse, by waiting queue:", seconds);
	for (size_t i = 0; i < g_wait_stats.size(); i++) {
		auto& w = g_wait_stats[i];
		if (w.n == 0) continue;
		out += fmt::format(" q{} {} waits {:.3f} s (max {:.2f} ms at 0x{:x});", i, w.n, static_cast<double>(w.ns) / 1e9,
		                   static_cast<double>(w.max_ns) / 1e6, w.max_addr);
		w = {};
	}
	::Log::WriteToConsoleAndLog(out + "\n");
}
}

template <typename T>
void CommandProcessor::WaitRegMem(uint32_t func, const T* addr, T ref, T mask, uint32_t wait_op) {
	EXIT_IF(addr == nullptr);
	if ((wait_op & ~1u) != 0) {
		EXIT("unsupported wait_reg_mem operation: 0x%08" PRIx32 "\n", wait_op);
	}

	if (!m_particle_batch.empty()) {
		FlushParticleBatch();
	}
	m_wait_since_operation = true;
	if (m_pipeline != nullptr) {
		m_pipeline->ClearDecisionWaits();
	}
	NoteDecisionKind("waitregmem");   // teemu decisionreadback.py
	if (TestWaitRegMemValue(ReadDecisionValue<T>(addr), ref, mask, func)) {
		if (m_wait_blocked_since != 0) {
			if (WaitStatsOn()) {
				NoteWaitBlocked(static_cast<uint32_t>(m_interrupt_event_id), m_wait_blocked_addr,
				                Common::SteadyNs() - m_wait_blocked_since);
			}
			m_wait_blocked_since = 0;
		}
		// KYTY_LANES: the next operation waits for the lanes that wrote the awaited value
		if (m_pipeline != nullptr) {
			m_pipeline->TakeDecisionWaits(m_lane_waits);
		}
		m_renderer.CollectHotPageWrites();
	} else {
		if (g_gpu_state != nullptr) {
#if defined(ANYPS5_KYTY)
			g_gpu_state->NoteBlockedWait(reinterpret_cast<uint64_t>(addr), sizeof(T), ref, mask,
			                             func);
#else
			g_gpu_state->NoteBlockedWait(reinterpret_cast<uint64_t>(addr), sizeof(T));
#endif
		}
		if (WaitStatsOn() && m_wait_blocked_since == 0) {
			m_wait_blocked_since = Common::SteadyNs();
			m_wait_blocked_addr  = reinterpret_cast<uint64_t>(addr);
		}
		SuspendPm4();
	}
}

// KYTY_YIELD_SHORT_MAX=<dwords> (yotei/debug-markers, off by default): a compute-queue submission with at most that many
// dwords left finishes instead of yielding when it writes a label another queue waits on. Yotei's Ocean query ACB
// (1,275 dwords) yields right after it starts and resumes ~20 ms later, behind the graphics command buffer; the main
// thread spins on its result label meanwhile. Finishing it delays the waiter by the rest of the short submission only,
// and if it blocks on the waiter, blocking hands the parse thread over anyway.
static uint32_t YieldShortMaxDwords() {
	static const uint32_t dwords = [] {
		const char* value = std::getenv("KYTY_YIELD_SHORT_MAX");
		return value != nullptr ? static_cast<uint32_t>(std::strtoul(value, nullptr, 10)) : 0u;
	}();
	return dwords;
}

void CommandProcessor::YieldIfWaitedOn(uint64_t address, uint64_t size) {
	if (g_gpu_state != nullptr && g_current_execution != nullptr &&
	    g_gpu_state->OtherQueueWaitsOn(address, size)) {
		if (const auto max = YieldShortMaxDwords(); max != 0 && m_interrupt_event_id != 0) {
			uint64_t remaining = 0;
			for (const auto& cursor: g_current_execution->m_buffer_stack) {
				remaining += cursor.commands.size() - std::min<uint64_t>(cursor.offset_dw, cursor.commands.size());
			}
			if (remaining <= max) return;
		}
		g_current_execution->m_yield = true;
	}
}

template void CommandProcessor::WaitRegMem<uint32_t>(uint32_t, const uint32_t*, uint32_t, uint32_t,
                                                     uint32_t);
template void CommandProcessor::WaitRegMem<uint64_t>(uint32_t, const uint64_t*, uint64_t, uint64_t,
                                                     uint32_t);

void CommandProcessor::MemSemaphore(uint64_t* counter, bool signal, bool write) {
	if (signal) {
		*counter = write ? 1u : *counter + 1u;
		// KYTY_LANES: a waiter waits for this queue's operations so far
		if (m_pipeline != nullptr) {
			m_pipeline->NoteSemaphoreSignal(reinterpret_cast<uint64_t>(counter), m_lane, m_pipeline->NextSequence() - 1);
		}
		YieldIfWaitedOn(reinterpret_cast<uint64_t>(counter), sizeof(*counter));
	} else if (*counter == 0) {
		if (g_gpu_state != nullptr) {
#if defined(ANYPS5_KYTY)
			g_gpu_state->NoteBlockedWait(reinterpret_cast<uint64_t>(counter), sizeof(*counter), 0,
			                             ~uint64_t {0}, 6);
#else
			g_gpu_state->NoteBlockedWait(reinterpret_cast<uint64_t>(counter), sizeof(*counter));
#endif
		}
		SuspendPm4();
	} else {
		(*counter)--;
		if (m_pipeline != nullptr) {
			m_pipeline->TakeSemaphoreWaits(reinterpret_cast<uint64_t>(counter), m_lane_waits);
		}
		m_renderer.CollectHotPageWrites();
	}
}

void CommandProcessor::WriteData(uint64_t address, const uint32_t* src, uint32_t dw_num,
                                 uint32_t write_control) {
	const uint32_t dst_sel = ((write_control >> 30u) & 0x1u) | ((write_control >> 7u) & 0x1eu);
	const bool     write_one_address = ((write_control >> 16u) & 0x1u) != 0;

	switch (dst_sel) {
		case 0:
		case 2:
		case 4:
		case 5:
		case 6: break;
		case 10:
		case 11:
			if ((write_control >> 30u) > 1u) {
				EXIT("unsupported writeData engine 0x%02" PRIx32 "\n", write_control >> 30u);
			}
			break;
		default: EXIT("unsupported writeData destination selector 0x%02" PRIx32 "\n", dst_sel);
	}
	if (dw_num == 0) {
		return;
	}
	if (dst_sel == 6) {
		EmitCallback([this, address, src, dw_num, write_one_address] {
			auto& buffers = m_renderer.GetBufferCache();
			auto  offset  = address;
			for (uint32_t i = 0; i < dw_num; i++, offset += !write_one_address) {
				buffers.FillBuffer((offset & 0xffffu) * 4u, 4u, src[i], true);
			}
		});
		return;
	}

	auto*      dst      = reinterpret_cast<uint32_t*>(address);
	if (LabelTraceActive()) {
		const auto range = GetLabelTraceRange();
		if (address >= range.begin && address < range.end) {
			std::fprintf(stderr, "[kyty-labeltrace] t=%lld addr=0x%llx value=0x%x q%02x writedata seq=%llu marker=%s\n",
			             static_cast<long long>(MonotonicNs()), static_cast<unsigned long long>(address),
			             write_one_address ? src[dw_num - 1] : src[0], static_cast<unsigned>(m_interrupt_event_id),
			             static_cast<unsigned long long>(m_pipeline != nullptr ? m_pipeline->NextSequence() : 0),
			             m_guest_markers.empty() ? "-" : m_guest_markers.back());
		}
	}
	// writes guest memory at once: keeps the full host-copy drain (an early write, like an early label)
	const auto sequence = EmitCallback([this, dst, src, dw_num, write_one_address] {
		const auto* data  = write_one_address ? src + dw_num - 1 : src;
		const auto  bytes = uint64_t {write_one_address ? 1u : dw_num} * sizeof(uint32_t);
#if defined(ANYPS5_KYTY)
		SettleInPlaceLabels(GetScheduler(), reinterpret_cast<uint64_t>(dst), bytes);
#endif
		if (m_renderer.WriteAroundGpuWrites(dst, data, bytes)) {
			LibKernel::Memory::NoteEmulatorWrite(reinterpret_cast<uint64_t>(dst), bytes);
			return;
		}
		m_renderer.PrepareGpuWrite(dst, bytes);
		auto* output = static_cast<volatile uint32_t*>(dst);
		for (uint32_t i = 0; i < dw_num; i++) {
			*output = src[i];
			output += !write_one_address;
		}
		LibKernel::Memory::NoteEmulatorWrite(reinterpret_cast<uint64_t>(dst), bytes);
	}, {.address = reinterpret_cast<uint64_t>(dst), .data = src, .dwords = dw_num, .one_address = write_one_address});
	if (write_one_address) {
		NoteGuestWrite(sequence, reinterpret_cast<uint64_t>(dst), sizeof(uint32_t),
		               src + dw_num - 1);
	} else {
		NoteGuestWrite(sequence, reinterpret_cast<uint64_t>(dst),
		               uint64_t {dw_num} * sizeof(uint32_t), src);
	}
}

void CommandProcessor::WriteReferenceClock(uint64_t dst_address, uint32_t num_bytes) {
	if (dst_address == 0 || (num_bytes != sizeof(uint32_t) && num_bytes != sizeof(uint64_t)) ||
	    (dst_address & (num_bytes - 1u)) != 0) {
		EXIT("invalid reference-clock copy, dst=0x%016" PRIx64 " size=%u\n", dst_address,
		     num_bytes);
	}
	const auto sequence = EmitCallback([this, dst_address, num_bytes] {
#if defined(ANYPS5_KYTY)
		SettleInPlaceLabels(GetScheduler(), dst_address, num_bytes);
#endif
		auto& buffers = m_renderer.GetBufferCache();
		if (GuestRange {dst_address, num_bytes}.Valid() &&
		    !buffers.IsRegionGpuModified(dst_address, num_bytes)) {
			void* address = reinterpret_cast<void*>(dst_address);
			m_renderer.PrepareGpuWrite(address, num_bytes);
			m_deferred_labels.fetch_add(1, std::memory_order_relaxed);
#if defined(ANYPS5_KYTY)
			s_deferred_labels.fetch_add(1, std::memory_order_relaxed);
#endif
			GetScheduler().DeferPriorityOperation(
			    [this, address, num_bytes] {
				    const auto value = Sync::ReadReferenceClock();
				    m_renderer.WriteFromCompletion(address, &value, num_bytes);
				    m_deferred_labels.fetch_sub(1, std::memory_order_release);
#if defined(ANYPS5_KYTY)
				    s_deferred_labels.fetch_sub(1, std::memory_order_release);
#endif
			    },
			    dst_address, num_bytes);
			GetScheduler().Flush();
			return;
		}
		const auto value = Sync::ReadReferenceClock();
		std::memcpy(reinterpret_cast<void*>(dst_address), &value, num_bytes);
		LibKernel::Memory::NoteEmulatorWrite(dst_address, num_bytes);
		static std::atomic<uint32_t> clock_log_count {0};
		if (clock_log_count.fetch_add(1) < 64) {
			LOGF("\t copy_data reference clock: dst=0x%016" PRIx64 " value=0x%016" PRIx64
			     " size=%u\n",
			     dst_address, value, num_bytes);
		}
	});
	NoteGuestWrite(sequence, dst_address, num_bytes);
}

void CommandProcessor::DmaData(uint8_t dst_sel, uint64_t dst_address_or_offset, uint8_t src_sel,
                               uint64_t src_address_or_offset_or_immediate, uint32_t num_bytes) {
	if (num_bytes == 0) {
		return;
	}
	auto decode_gds = [](uint8_t selector, bool& is_gds) {
		switch (selector) {
			case 0:
			case 3: is_gds = false; return true;
			case 1: is_gds = true; return true;
			default: return false;
		}
	};
	if (dst_sel == 2) {
		if (src_sel != 3) {
			EXIT("unsupported dmaData nowhere source selector 0x%02" PRIx8 "\n", src_sel);
		}
		return;
	}
	bool dst_gds = false;
	if (!decode_gds(dst_sel, dst_gds)) {
		EXIT("unsupported dmaData destination selector 0x%02" PRIx8 "\n", dst_sel);
	}
	bool src_gds = false;
	if (src_sel != 2) {
		if (!decode_gds(src_sel, src_gds)) {
			EXIT("unsupported dmaData source selector 0x%02" PRIx8 "\n", src_sel);
		}
		if (src_gds && dst_gds) {
			EXIT("unsupported dmaData GDS-to-GDS copy\n");
		}
	}
	// KYTY_CALLBACK_DRAIN_EXACT: FillBuffer / CopyBuffer drain the host copies on their CPU paths; the GPU paths write
	// no guest memory, so only a pending copy of the destination has to complete first
	const auto sequence = EmitCallbackWriting([=, this] {
		ExecuteDmaData(dst_gds, dst_address_or_offset, src_sel, src_gds,
		               src_address_or_offset_or_immediate, num_bytes);
	}, dst_gds ? uint64_t {0} : dst_address_or_offset, dst_gds ? uint64_t {0} : uint64_t {num_bytes});
	if (!dst_gds) {
		NoteGuestWrite(sequence, dst_address_or_offset, num_bytes);
	}
}

void CommandProcessor::ExecuteDmaData(bool dst_gds, uint64_t dst_address_or_offset,
                                      uint8_t src_sel, bool src_gds,
                                      uint64_t src_address_or_offset_or_immediate,
                                      uint32_t num_bytes) {
	auto& buffer_cache = m_renderer.GetBufferCache();
#if defined(ANYPS5_KYTY)
	if (!dst_gds) {
		SettleInPlaceLabels(GetScheduler(), dst_address_or_offset, num_bytes);
	}
#endif
	if (src_sel == 2) {
		buffer_cache.FillBuffer(
		    dst_address_or_offset, num_bytes,
		    static_cast<uint32_t>(src_address_or_offset_or_immediate & 0xffffffffu), dst_gds);
		return;
	}
	if (!src_gds) {
		m_renderer.GetOcclusionQueries().WaitForCounters(src_address_or_offset_or_immediate,
		                                                 num_bytes);
	}
	buffer_cache.CopyBuffer(dst_address_or_offset, src_address_or_offset_or_immediate, num_bytes,
	                        dst_gds, src_gds);
}

void GuestGpu::Enqueue(Submission submission) {
	Common::LockGuard lock(m_queue_mutex);
	EXIT_IF(!m_accepting);
	if (submission.queue_id == 0 && submission.type == SubmissionType::Commands) {
		if (Scout::Running()) {
			submission.scout_sequence = ++m_scout_sequence;
		}
	}
	const bool priority = m_priority_parse && IsPriorityQueueId(submission.queue_id);
	m_queues[submission.queue_id].push_back(std::move(submission));
	m_submission_count++;
	m_waiting_submissions.store(m_submission_count, std::memory_order_relaxed);
	m_work_epoch.fetch_add(1, std::memory_order_release);
	if (priority) {
		m_work_available.SignalAll();
	} else {
		(m_priority_parse ? m_work_available.SignalAll() : m_work_available.Signal());
	}
}

void GuestGpu::WaitForIdle() {
	EXIT_IF(IsGpuThread() || CommandScheduler::InDeferredOperation());
	Common::LockGuard lock(m_queue_mutex);
	while (m_processing || !m_commands.empty() || m_submission_count != 0 || m_priority_busy != 0) {
		m_idle.Wait(&m_queue_mutex);
	}
}

bool GuestGpu::IsPriorityQueueId(uint32_t queue_id) {
	// the interrupt event id of queue 0 is 0, of compute queue i ComputeQueueBase + i - 1 (as GetProcessor creates them)
	return IsPriorityQueue(queue_id == 0 ? 0 : static_cast<int>(ComputeQueueBase + queue_id - 1));
}

void GuestGpu::ParseUnlockedWaitFor(uint64_t sequence) {
	if (!t_parse_lock_held || m_executed.Load() >= sequence) {
		m_executed.WaitFor(sequence);
		return;
	}
	// the other parse thread may run (and set m_current_queue) while this one waits
	const auto queue  = m_current_queue;
	t_parse_lock_held = false;
	m_parse_lock.unlock();
	m_executed.WaitFor(sequence);
	m_parse_lock.lock();
	t_parse_lock_held = true;
	m_current_queue   = queue;
}

namespace {
std::atomic<uint64_t> g_ppt_submissions {0}, g_ppt_wait_ns {0}, g_ppt_last {0};
void NotePriorityParse(uint64_t picked_ns, uint64_t waited_ns) {
	g_ppt_submissions.fetch_add(1, std::memory_order_relaxed);
	g_ppt_wait_ns.fetch_add(waited_ns, std::memory_order_relaxed);
	auto last = g_ppt_last.load(std::memory_order_relaxed);
	if (last == 0) {
		g_ppt_last.compare_exchange_strong(last, picked_ns);
		return;
	}
	if (picked_ns - last < 10'000'000'000ull || !g_ppt_last.compare_exchange_strong(last, picked_ns)) return;
	const auto n = g_ppt_submissions.exchange(0);
	std::fprintf(stderr, "[kyty-priority-parse] last 10 s: %llu priority submissions parsed on their own thread, %.3f ms "
	             "waiting for the parse lock on average\n", static_cast<unsigned long long>(n),
	             n != 0 ? static_cast<double>(g_ppt_wait_ns.exchange(0)) / 1e6 / static_cast<double>(n) : 0.0);
}
}

void GuestGpu::PriorityParseThreadRun(GuestGpu* gpu) {
	g_cp_thread = true;
	g_gpu_state = gpu;
#if KYTY_PLATFORM != KYTY_PLATFORM_WINDOWS
	(void)pthread_setname_np(pthread_self(), "kytyGpuParseP");
#endif
	for (;;) {
		Submission submission;
		{
			Common::LockGuard lock(gpu->m_queue_mutex);
			int selected = -1;
			for (;;) {
				for (uint32_t id = 0; id < QueueCount; id++) {
					if (IsPriorityQueueId(id) && !gpu->m_queues[id].empty() && !gpu->m_queues[id].front().blocked &&
					    !gpu->m_hold.load(std::memory_order_acquire)) {
						selected = static_cast<int>(id);
						break;
					}
				}
				if (selected >= 0 || gpu->m_stopping) break;
				// nothing ready: a blocked submission is retried after the next work epoch or 1 ms
				const auto epoch = gpu->m_work_epoch.load(std::memory_order_acquire);
				gpu->m_queue_mutex.Unlock();
				Common::SpinWait spin;
				while (gpu->m_work_epoch.load(std::memory_order_acquire) == epoch && spin.Spin()) {
				}
				gpu->m_queue_mutex.Lock();
				if (gpu->m_work_epoch.load(std::memory_order_acquire) == epoch && !gpu->m_stopping) {
					gpu->m_work_available.WaitFor(&gpu->m_queue_mutex, 1);
				}
				for (uint32_t id = 0; id < QueueCount; id++) {
					if (IsPriorityQueueId(id) && !gpu->m_queues[id].empty()) gpu->m_queues[id].front().blocked = false;
				}
			}
			if (selected < 0) {
				return;   // stopping, no priority work left
			}
			auto& queue = gpu->m_queues[static_cast<uint32_t>(selected)];
			submission  = std::move(queue.front());
			queue.pop_front();
			gpu->m_submission_count--;
			gpu->m_waiting_submissions.store(gpu->m_submission_count, std::memory_order_relaxed);
			gpu->m_priority_busy++;
		}
		bool complete = true;
		{
			const auto picked = Common::SteadyNs();
			std::lock_guard parse(gpu->m_parse_lock);
			NotePriorityParse(static_cast<uint64_t>(picked), static_cast<uint64_t>(Common::SteadyNs() - picked));
			t_parse_lock_held = true;
			complete          = gpu->Process(submission);
			t_parse_lock_held = false;
		}
		Common::LockGuard lock(gpu->m_queue_mutex);
		gpu->m_priority_busy--;
		if (!complete) {
			submission.blocked = !submission.yielded;
			gpu->m_queues[submission.queue_id].push_front(std::move(submission));
			gpu->m_submission_count++;
			gpu->m_waiting_submissions.store(gpu->m_submission_count, std::memory_order_relaxed);
		}
		// the main parse thread signals idle; wake it when this was the last work
		if (gpu->m_commands.empty() && gpu->m_submission_count == 0) {
			gpu->m_work_available.SignalAll();
			gpu->m_idle.SignalAll();
		}
	}
}

void GuestGpu::ThreadRun(void* data) {
	auto* gpu = static_cast<GuestGpu*>(data);
	EXIT_IF(gpu == nullptr);
	KYTY_PROFILER_THREAD("Thread_Gpu");
	g_gpu_thread = !gpu->m_pipelined;
	g_cp_thread  = gpu->m_pipelined;
	g_gpu_state  = gpu;
	if (gpu->m_pipelined) {
		Config::ConfigureGpuStageThread(Config::GpuStageThread::CommandProcessor);
	}

	std::optional<std::chrono::steady_clock::time_point> blocked_since;
	bool                                                  spin_blocked = false;

	for (;;) {
		Submission                   submission;
		Common::UniqueFunction<void> command;
		bool                         should_stop    = false;
		if (spin_blocked) {
			spin_blocked      = false;
			const auto epoch  = gpu->m_work_epoch.load(std::memory_order_acquire);
			const auto target = std::chrono::steady_clock::now() + BlockedRetryInterval;
			while (gpu->m_work_epoch.load(std::memory_order_acquire) == epoch &&
			       std::chrono::steady_clock::now() < target) {
				Common::SpinPause();
			}
		}
		if (gpu->m_pipelined) {
			bool     no_work = false;
			uint64_t epoch   = 0;
			{
				Common::LockGuard lock(gpu->m_queue_mutex);
				no_work = gpu->m_commands.empty() && gpu->m_submission_count == 0 &&
				          !gpu->m_stopping;
			}
			if (no_work) {
				g_parse_state.store(1, std::memory_order_relaxed);
				gpu->WaitForExecution();
				{
					Common::LockGuard lock(gpu->m_queue_mutex);
					epoch = gpu->m_work_epoch.load(std::memory_order_acquire);
					if (gpu->m_commands.empty() && gpu->m_submission_count == 0) {
						gpu->m_processing = false;
						gpu->m_idle.SignalAll();
					}
				}
				Common::SpinWait spin;
				while (gpu->m_work_epoch.load(std::memory_order_acquire) == epoch && spin.Spin()) {
				}
			}
		}
		{
			Common::LockGuard lock(gpu->m_queue_mutex);
			while (gpu->m_commands.empty() && gpu->m_submission_count == 0 && !gpu->m_stopping) {
				gpu->m_processing = false;
				gpu->m_idle.Signal();
				gpu->m_work_available.Wait(&gpu->m_queue_mutex);
			}
			if (gpu->m_stopping && gpu->m_commands.empty() && gpu->m_submission_count == 0) {
				gpu->m_processing = false;
				gpu->m_idle.SignalAll();
				should_stop = true;
			} else if (!gpu->m_commands.empty()) {
				command = std::move(gpu->m_commands.front());
				gpu->m_commands.pop_front();
				EXIT_IF(gpu->m_pending_commands.fetch_sub(1, std::memory_order_acq_rel) == 0);
				gpu->m_processing = true;
#if defined(ANYPS5_KYTY)
			} else if (gpu->m_hold.load(std::memory_order_acquire) && !gpu->m_stopping) {
				gpu->m_processing = false;
				gpu->m_work_available.WaitFor(&gpu->m_queue_mutex, 100);
				continue;
#endif
			} else {
				int selected_queue = -1;
				for (uint32_t offset = 0; offset < QueueCount; offset++) {
					const auto id = (gpu->m_next_queue + offset) % QueueCount;
					if (!gpu->m_queues[id].empty() && !gpu->m_queues[id].front().blocked &&
					    !(gpu->m_priority_parse && IsPriorityQueueId(id))) {
						selected_queue = static_cast<int>(id);
						break;
					}
				}
				if (selected_queue < 0) {
					g_parse_state.store(2, std::memory_order_relaxed);
					gpu->m_processing = false;
					const auto now    = std::chrono::steady_clock::now();
					if (gpu->m_pipelined && !blocked_since) {
						blocked_since = now;
					}
					if (gpu->m_pipelined && now - *blocked_since < Common::SpinBudget()) {
						spin_blocked = true;
					} else {
						gpu->m_work_available.WaitFor(&gpu->m_queue_mutex, 100);
					}
					for (auto& queue: gpu->m_queues) {
						if (!queue.empty()) {
							queue.front().blocked = false;
						}
					}
					continue;
				}
				auto& queue = gpu->m_queues[static_cast<uint32_t>(selected_queue)];
				submission  = std::move(queue.front());
				queue.pop_front();
				gpu->m_submission_count--;
				gpu->m_waiting_submissions.store(gpu->m_submission_count, std::memory_order_relaxed);
				gpu->m_next_queue = (static_cast<uint32_t>(selected_queue) + 1) % QueueCount;
				gpu->m_processing = true;
#if defined(ANYPS5_KYTY)
				gpu->m_in_submission = true;
#endif
			}
		}
		if (should_stop) {
			gpu->m_gfx_cp->BufferWait();
			if (gpu->m_pipelined) {
				gpu->StopExecution();
			}
			g_gpu_state  = nullptr;
			g_gpu_thread = false;
			g_cp_thread  = false;
			return;
		}

		if (command) {
			g_parse_state.store(0, std::memory_order_relaxed);
			EXIT_IF(g_current_processor != nullptr);
			if (gpu->m_pipelined) {
				gpu->m_gfx_cp->EmitHostCommand(std::move(command));
				continue;
			}
			{
				Common::DebugCounters::ScopedTimer busy(
				    Common::DebugCounters::Counter::GpuThreadBusyNs);
				command();
			}

			Common::LockGuard lock(gpu->m_queue_mutex);
			gpu->m_processing = false;
			if (gpu->m_commands.empty() && gpu->m_submission_count == 0) {
				gpu->m_idle.SignalAll();
			}
			continue;
		}

		g_parse_state.store(0, std::memory_order_relaxed);
		const bool complete = [&] {
			Common::DebugCounters::ScopedTimer busy(
			    Common::DebugCounters::Counter::GpuThreadBusyNs);
			if (!gpu->m_priority_parse) {
				return gpu->Process(submission);
			}
			std::lock_guard parse(gpu->m_parse_lock);
			t_parse_lock_held = true;
			const bool done   = gpu->Process(submission);
			t_parse_lock_held = false;
			return done;
		}();
		if (complete) {
			blocked_since.reset();
		}

		Common::LockGuard lock(gpu->m_queue_mutex);
#if defined(ANYPS5_KYTY)
		gpu->m_in_submission = false;
		if (gpu->m_hold.load(std::memory_order_acquire)) {
			gpu->m_idle.SignalAll();
		}
#endif
		if (submission.yielded) {
			blocked_since.reset();
			for (auto& queue: gpu->m_queues) {
				if (!queue.empty()) {
					queue.front().blocked = false;
				}
			}
		}
		if (!complete) {
			submission.blocked = !submission.yielded;
			gpu->m_queues[submission.queue_id].push_front(std::move(submission));
			gpu->m_submission_count++;
			gpu->m_waiting_submissions.store(gpu->m_submission_count, std::memory_order_relaxed);
		} else {
			for (auto& queue: gpu->m_queues) {
				if (!queue.empty()) {
					queue.front().blocked = false;
				}
			}
		}
		if (gpu->m_pipelined) {
			continue;
		}
		gpu->m_processing = false;
		if (gpu->m_commands.empty() && gpu->m_submission_count == 0) {
			gpu->m_idle.SignalAll();
		}
	}
}

#if defined(ANYPS5_KYTY)
void GuestGpu::NoteBlockedWait(uint64_t address, uint64_t size, uint64_t reference,
                               uint64_t mask, uint32_t function) {
#else
void GuestGpu::NoteBlockedWait(uint64_t address, uint64_t size) {
#endif
	auto& range = m_wait_ranges[m_current_queue];
	if (range.begin == range.end) {
		m_waiting_queues++;
	}
	range = {address, address + size};
	g_parse_blocked_label.store(address, std::memory_order_relaxed);
#if defined(ANYPS5_KYTY)
	RecordBlockedWait(address, reference, mask, function, static_cast<uint32_t>(size));
#endif
}
#if defined(ANYPS5_KYTY)

void GuestGpu::NoteBlockedRewind(uint64_t control) {
	RecordBlockedWait(control, 0, 0, 0, 0);
}

void GuestGpu::RecordBlockedWait(uint64_t address, uint64_t reference, uint64_t mask,
                                 uint32_t function, uint32_t bytes) {
	auto&      slot     = m_blocked_slots[m_current_queue];
	const auto sequence = slot.sequence.load(std::memory_order_relaxed);
	slot.sequence.store(sequence + 1, std::memory_order_relaxed);
	std::atomic_thread_fence(std::memory_order_release);
	slot.address.store(address, std::memory_order_relaxed);
	slot.reference.store(reference, std::memory_order_relaxed);
	slot.mask.store(mask, std::memory_order_relaxed);
	slot.shape.store(function | (uint64_t {bytes} << 32u), std::memory_order_relaxed);
	slot.sequence.store(sequence + 2, std::memory_order_release);
}

size_t GuestGpu::BlockedWaits(BlockedWait* waits, size_t capacity) const {
	size_t count = 0;
	for (uint32_t queue = 0; queue < QueueCount && count < capacity; queue++) {
		const auto& slot = m_blocked_slots[queue];
		for (int attempt = 0; attempt < 4; attempt++) {
			const auto before = slot.sequence.load(std::memory_order_acquire);
			if ((before & 1u) != 0) {
				continue;
			}
			BlockedWait wait;
			wait.address     = slot.address.load(std::memory_order_relaxed);
			wait.reference   = slot.reference.load(std::memory_order_relaxed);
			wait.mask        = slot.mask.load(std::memory_order_relaxed);
			const auto shape = slot.shape.load(std::memory_order_relaxed);
			std::atomic_thread_fence(std::memory_order_acquire);
			if (slot.sequence.load(std::memory_order_relaxed) != before) {
				continue;
			}
			if (wait.address != 0) {
				wait.function  = static_cast<uint32_t>(shape);
				wait.bytes     = static_cast<uint32_t>(shape >> 32u);
				wait.queue     = queue;
				waits[count++] = wait;
			}
			break;
		}
	}
	return count;
}

bool GuestGpu::HoldSubmissions(uint32_t timeout_ms) {
	EXIT_IF(IsGpuThread() || g_cp_thread);
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
	Common::LockGuard lock(m_queue_mutex);
	m_hold.store(true, std::memory_order_release);
	while (m_in_submission || m_priority_busy != 0) {
		if (std::chrono::steady_clock::now() >= deadline) {
			m_hold.store(false, std::memory_order_release);
			m_work_epoch.fetch_add(1, std::memory_order_release);
			(m_priority_parse ? m_work_available.SignalAll() : m_work_available.Signal());
			return false;
		}
		m_idle.WaitFor(&m_queue_mutex, 50);
	}
	return true;
}

void GuestGpu::ReleaseSubmissions() {
	Common::LockGuard lock(m_queue_mutex);
	m_hold.store(false, std::memory_order_release);
	m_work_epoch.fetch_add(1, std::memory_order_release);
	(m_priority_parse ? m_work_available.SignalAll() : m_work_available.Signal());
}
#endif

bool GuestGpu::OtherQueueWaitsOn(uint64_t address, uint64_t size) const {
	if (m_waiting_queues == 0) {
		return false;
	}
	for (uint32_t queue = 0; queue < QueueCount; queue++) {
		const auto& range = m_wait_ranges[queue];
		if (queue != m_current_queue && range.begin < address + size && address < range.end) {
			return true;
		}
	}
	return false;
}

bool GuestGpu::Process(Submission& submission) {
	m_current_queue = submission.queue_id;
#if defined(ANYPS5_KYTY)
	if (m_blocked_slots[m_current_queue].address.load(std::memory_order_relaxed) != 0) {
		RecordBlockedWait(0, 0, 0, 0, 0);
	}
#endif
	if (auto& range = m_wait_ranges[m_current_queue]; range.begin != range.end) {
		range = {};
		m_waiting_queues--;
	}
	submission.yielded = false;
	auto& cp           = GetProcessor(submission.queue_id);
	const bool traced  = TracedQueue() == -2 || (TracedQueue() >= 0 && cp.InterruptEventId() == TracedQueue());
	if (traced) {
		std::fprintf(stderr, "[kyty-queuetrace] t=%lld q%02x process %s (%zu dwords)\n", static_cast<long long>(MonotonicNs()),
		             static_cast<unsigned>(cp.InterruptEventId()), submission.execution.MadeProgress() ? "resume" : "begin",
		             submission.commands.size());
	}

	cp.BufferInit();
	bool complete = true;

	switch (submission.type) {
		case SubmissionType::Commands: {
			if (submission.scout_sequence != 0) submission.execution.SetScoutSequence(submission.scout_sequence);
			const auto result  = cp.Process(submission.execution, submission.commands);
			complete           = result == Pm4ProcessResult::Complete;
			submission.yielded = result == Pm4ProcessResult::Yielded;
			if (traced) {
				const auto& wait = m_wait_ranges[m_current_queue];
				std::fprintf(stderr, "[kyty-queuetrace] t=%lld q%02x process %s%s0x%llx\n",
				             static_cast<long long>(MonotonicNs()), static_cast<unsigned>(cp.InterruptEventId()),
				             complete ? "complete" : submission.yielded ? "yielded" : "blocked",
				             !complete && !submission.yielded ? " on label " : " ",
				             static_cast<unsigned long long>(wait.begin));
			}
			if (submission.execution.MadeProgress() && !submission.yielded) {
				cp.BufferFlush();
			}
#if defined(ANYPS5_KYTY)
			if (submission.execution.MadeProgress()) {
				submission.wait_flushed = 0;
			} else if (!complete && !submission.yielded) {
				const auto& range = m_wait_ranges[m_current_queue];
				if (range.begin != range.end) {
					const auto newest = m_renderer.GetCommandScheduler().NewestPendingGuestOperation(
					    range.begin, range.end - range.begin, submission.wait_flushed);
					if (newest != 0) {
						cp.BufferFlushAllLanes();
						submission.wait_flushed = newest;
					}
				}
			}
#endif
			break;
		}
		case SubmissionType::FlipPreparation:
			cp.PrepareCpuFlip(submission.flip_request_id);
			break;
		case SubmissionType::SuspendPoint:
			cp.RunGarbageCollector();
			cp.EmitHostCommand([this, ready = m_suspend_point_ready] {
				m_renderer.GetCommandScheduler().DeferHostOperation([ready] { ready->release(); },
				                                                    true);
			});
#if defined(ANYPS5_KYTY)
			if (submission.frame_end) {
				cp.EmitHostCommand([this, frame = m_frame_ready] {
					m_renderer.GetCommandScheduler().DeferHostOperation([frame] { frame->release(); },
					                                                    true);
				});
			}
#endif
			cp.BufferFlush();
			cp.Reset();
			break;
	}

	return complete;
}

static std::atomic<uint64_t> g_guest_submissions {0};

Pm4ProcessResult CommandProcessor::Process(Pm4Execution&             execution,
                                           std::span<const uint32_t> commands) {
	KYTY_PROFILER_BLOCK("CommandProcessor::Process");
	EXIT_IF(g_current_execution != nullptr);
	EXIT_IF(commands.size() > UINT32_MAX);
	if (execution.m_buffer_stack.empty() && !commands.empty()) {
		m_submit_id = g_guest_submissions.fetch_add(1, std::memory_order_relaxed) + 1;
		m_renderer.CollectHotPageWrites();
		m_renderer.GetBufferCache().NoteCommandBuffer(reinterpret_cast<uint64_t>(commands.data()), commands.size_bytes());
		execution.m_buffer_stack.push_back({commands});
	}
	execution.m_suspended     = false;
	execution.m_yield         = false;
	execution.m_made_progress = false;

	struct ExecutionScope {
		explicit ExecutionScope(Pm4Execution& execution) { g_current_execution = &execution; }
		~ExecutionScope() { g_current_execution = nullptr; }
	} execution_scope(execution);

	ProcessPm4(execution);
	if (execution.m_buffer_stack.empty()) {
		return Pm4ProcessResult::Complete;
	}
	return execution.m_suspended ? Pm4ProcessResult::Blocked : Pm4ProcessResult::Yielded;
}

void CommandProcessor::ProcessIndirectBuffer(std::span<const uint32_t> commands, bool chain) {
	EXIT_IF(g_current_execution == nullptr);
	EXIT_IF(!g_current_execution->m_next_buffer.empty());
	m_renderer.GetBufferCache().NoteCommandBuffer(reinterpret_cast<uint64_t>(commands.data()), commands.size_bytes());
	g_current_execution->m_next_buffer = commands;
	g_current_execution->m_chain       = chain;
}

void CommandProcessor::SyncFetchWithExecution() {
	if (m_pipeline != nullptr) {
		m_fetch_sync_sequence = m_pipeline->NextSequence() - 1;
		m_pipeline->NoteOrderedSequence(m_fetch_sync_sequence);
	}
}

const uint32_t* CommandProcessor::StageIndirectRegisters(uint32_t opcode, const uint32_t* packet,
                                                         uint32_t packet_dw) {
	if ((opcode != Pm4::IT_SET_CONTEXT_REG_INDIRECT && opcode != Pm4::IT_SET_SH_REG_INDIRECT &&
	     opcode != Pm4::IT_SET_UCONFIG_REG_INDIRECT) ||
	    packet_dw < 5 || m_pipeline == nullptr) {
		return packet;
	}
	const auto     address = (uint64_t {packet[1]} & 0xfffffffcu) | (uint64_t {packet[2]} << 32u);
	const uint32_t count   = packet[4] & 0x3fffu;
	const uint64_t bytes   = uint64_t {count} * ((packet[3] & Pm4::LOAD_REG_INDEX_OFFSET_AND_DATA) != 0 ? 8u : 4u);
	if (address == 0 || bytes == 0 || !GuestRange {address, bytes}.Valid() ||
	    !LibKernel::Memory::MayFaultOnGpuRead(address, bytes) ||
	    !m_renderer.GetBufferCache().NeverGpuWritten(address, bytes) ||
	    m_renderer.GetTextureCache().IsRegionGpuModified(address, bytes)) {
		return packet;
	}
	m_indirect_stage.assign(size_t {count} * 2u, 0u);
	if (!LibKernel::Memory::TryReadBacking(address, m_indirect_stage.data(), bytes)) {
		return packet;
	}
	const auto staged = reinterpret_cast<uint64_t>(m_indirect_stage.data());
	std::copy_n(packet, m_indirect_packet.size(), m_indirect_packet.begin());
	m_indirect_packet[1] = (static_cast<uint32_t>(staged) & 0xfffffffcu) | (packet[1] & 3u);
	m_indirect_packet[2] = static_cast<uint32_t>(staged >> 32u);
	BufferCache::NoteStagedCommandProcessorRead();
	return m_indirect_packet.data();
}

void CommandProcessor::PrepareCommandFetch(std::span<const uint32_t> commands) {
	if (m_fetch_sync_sequence == 0 || m_pipeline == nullptr) {
		return;
	}
	const auto address = reinterpret_cast<uint64_t>(commands.data());
	const auto size    = commands.size_bytes();
	if (ParseBlocksOn()) {
		NoteFetchSync(m_pipeline->PendingWriteOverlaps(address, size, m_fetch_sync_sequence),
		              m_fetch_sync_sequence > m_pipeline->ExecutedSequence());
	}
	// sr64-9f KYTY_FETCH_SYNC_EXACT=1 (idea: libprosperopkg-4a): PFP_SYNC_ME orders the command fetch after the CP-side
	// writes before it, not after every operation. An indirect buffer whose pages the GPU never wrote and that no pending
	// CP write (WRITE_DATA, COPY_DATA, DMA_DATA, RELEASE_MEM, event writes) overlaps is final in guest memory: the fetch
	// does not wait for execution (Kyty's full drain cost ~4-7 ms per sync in yotei's moving route, ~3 per frame). A 64
	// KiB block seen for the first time still takes the full wait once (a shader writing command memory for the first time
	// while unexecuted is the case this would get wrong).
	if (FetchSyncExactOn() && size != 0 && GuestRange {address, size}.Valid() &&
	    m_fetch_sync_sequence > m_pipeline->ExecutedSequence()) {
		auto& cache = m_renderer.GetBufferCache();
		if (FetchBlocksSeen(address, size) && !cache.EverGpuWritten(address, size) &&
		    m_pipeline->PendingWriteOverlaps(address, size, m_fetch_sync_sequence) == 0) {
			m_fetch_sync_sequence = 0;
			NoteFetchSkip();
			return;
		}
	}
	if (FetchSyncExactOn() && size != 0) MarkFetchBlocksSeen(address, size);
	m_pipeline->WaitForExecution(std::exchange(m_fetch_sync_sequence, 0));
	auto&      buffers = m_renderer.GetBufferCache();
	if (size != 0 && GuestRange {address, size}.Valid() && buffers.MayBeGpuModified(address, size) &&
	    buffers.IsRegionGpuModified(address, size)) {
		if (ParseBlocksOn()) NoteFetchGpuModified();
		buffers.ReadMemory(address, size);
	}
}

void CommandProcessor::SuspendPm4() {
	EXIT_IF(g_current_execution == nullptr);
	g_current_execution->m_suspended = true;
}

// KYTY_PARSE_SLICE_US=<us>: a queue gives the parse thread back (yields) after that much parsing while submissions of
// other queues wait, so a short asynchronous submission isn't held behind a long graphics command buffer
static uint64_t ParseSliceNs() {
	static const uint64_t ns = [] {
		const char* value = std::getenv("KYTY_PARSE_SLICE_US");
		return value != nullptr ? static_cast<uint64_t>(std::strtoull(value, nullptr, 10)) * 1000u : 0u;
	}();
	return ns;
}

// KYTY_PARSE_RING_YIELD=1 (libprosperopkg-80): a queue whose next operation would wait for a register-state snapshot
// slot (the execute thread is behind) gives the parse thread to another queue that has work ready, before the packet;
// a short asynchronous submission (the Ocean query, the q82 job the main thread waits on) is then parsed right away
// instead of after the long graphics command buffer
// KYTY_PARSE_RING_YIELD=<max dwords>: only submissions that small get the parse thread (1: any submission)
static uint64_t ParseRingYieldMaxDwords() {
	static const uint64_t max = [] {
		const char* value = std::getenv("KYTY_PARSE_RING_YIELD");
		if (value == nullptr || value[0] == '\0') return uint64_t {0};
		const auto n = std::strtoull(value, nullptr, 10);
		return n <= 1 ? UINT64_MAX : static_cast<uint64_t>(n);
	}();
	return max;
}
void CommandProcessor::ProcessPm4(Pm4Execution& execution) {
	const bool debug_dump = graphics_debug_dump_enabled();
	const auto slice_ns    = ParseSliceNs();
	const auto slice_start = slice_ns != 0 ? Common::SteadyNs() : 0;
	uint32_t   slice_packets = 0;
	const auto ring_yield_max = ParseRingYieldMaxDwords();
	const bool ring_yield     = ring_yield_max != 0 && m_pipeline != nullptr && g_gpu_state != nullptr;
	while (!execution.m_buffer_stack.empty()) {
		if (g_gpu_state != nullptr) {
			g_gpu_state->ProcessCommands();
		}
		auto& cursor = execution.m_buffer_stack.back();
		if (cursor.offset_dw == cursor.commands.size()) {
			execution.m_buffer_stack.pop_back();
			continue;
		}
		if (ring_yield && SnapshotWouldBlock() && g_gpu_state->OtherQueueReady(ring_yield_max)) {
			// the packet is not consumed: this submission resumes here
			g_parse_ring_yields.fetch_add(1, std::memory_order_relaxed);
			execution.m_yield = true;
			if (!m_particle_batch.empty()) {
				FlushParticleBatch();
			}
			return;
		}
		// sr64-9f KYTY_PARSE_BOUNDARY_WAITS=1: a packet that would wait for execution (a register-state snapshot slot, or
		// PFP_SYNC_ME's fetch sync before an indirect buffer: both used to block inside the packet, ~6 s per 10 s in yotei's
		// moving route) waits here, before it starts, so a submission of another queue arriving meanwhile (q82, which the
		// main thread waits for) still gets the parse thread: the packet is not consumed and this submission resumes here
		if (ParseBoundaryWaitsOn() && m_pipeline != nullptr && g_gpu_state != nullptr) {
			const auto* const next   = cursor.commands.data() + cursor.offset_dw;
			const auto        op     = (next[0] >> 8u) & 0xffu;
			if (PacketWouldWait(op)) {
				const auto since = Common::SteadyNs();
				auto       epoch = g_gpu_state->WorkEpoch() - 1;
				bool       other = false;
				while (PacketWouldWait(op)) {
					if (const auto now_epoch = g_gpu_state->WorkEpoch(); now_epoch != epoch) {
						epoch = now_epoch;
						if (ParseBoundaryWaitsMode() == 2 ? g_gpu_state->PriorityQueueReady()
						                                  : g_gpu_state->OtherQueueReady(ring_yield_max != 0 ? ring_yield_max : UINT64_MAX)) {
							other = true;
							break;
						}
					}
					Common::SpinPause();
				}
				NoteBoundaryWait(static_cast<uint64_t>(Common::SteadyNs() - since), other, op == Pm4::IT_INDIRECT_BUFFER);
				if (other) {
					execution.m_yield = true;
					if (!m_particle_batch.empty()) {
						FlushParticleBatch();
					}
					return;
				}
			}
		}

		const auto* const packet        = cursor.commands.data() + cursor.offset_dw;
		const auto        total_dw      = static_cast<uint32_t>(cursor.commands.size());
		const auto        remaining_dw  = total_dw - cursor.offset_dw;
		const auto        packet_header = packet[0];
		const auto        opcode        = (packet_header >> 8u) & 0xffu;

		if (packet_header == 0x80000000u || Pm4::PacketSizeDw(packet_header) == 1u) {
			cursor.offset_dw++;
			execution.m_made_progress = true;
			continue;
		}

		if (remaining_dw < 2) {
			static std::atomic<uint32_t> tail_log_count {0};
			if (tail_log_count.fetch_add(1, std::memory_order_relaxed) < 16) {
				LOGF("CP: trailing dword 0x%08" PRIx32 " at offset=0x%05" PRIx32 "\n", packet[0],
				     total_dw - remaining_dw);
			}
			cursor.offset_dw++;
			execution.m_made_progress = true;
			continue;
		}

		if (debug_dump) {
			LOGF("CP packet: offset=0x%05" PRIx32 " cmd_id=0x%08" PRIx32 " op=0x%02" PRIx32
			     " len=%" PRIu32 "\n",
			     cursor.offset_dw, packet_header, opcode, KYTY_PM4_LEN(packet_header));
		}

		const auto* const view = StageIndirectRegisters(opcode, packet, std::min(KYTY_PM4_LEN(packet_header), remaining_dw));

		if ((packet_header & 1u) != 0 && ShouldSkipPredicatedPackets()) {
			auto packet_dw = KYTY_PM4_LEN(packet_header);
			EXIT_NOT_IMPLEMENTED(packet_dw > remaining_dw);
			if (m_draw_observer != nullptr) m_draw_observer->ObservePacket(opcode, view, packet_dw, true);
			cursor.offset_dw += packet_dw;
			execution.m_made_progress = true;
			continue;
		}

		auto handler = g_cp_op_func[opcode];
		if (m_draw_observer != nullptr) {
			m_draw_observer->ObservePacket(opcode, view, std::min(KYTY_PM4_LEN(packet_header), remaining_dw), false);
		}

		if (handler == nullptr) {
			const auto offset = cursor.offset_dw;
			LOGF("unknown PM4 packet: data=0x%016" PRIx64 ", num_dw=%" PRIu32
			     ", offset=0x%05" PRIx32 ", current=0x%016" PRIx64 "\n",
			     reinterpret_cast<uint64_t>(packet - offset), total_dw, offset,
			     reinterpret_cast<uint64_t>(packet));
			const auto  dump_begin = (offset > 8 ? offset - 8 : 0);
			const auto  dump_end   = std::min<uint32_t>(total_dw, offset + 16);
			auto* const base       = packet - offset;
			for (uint32_t i = dump_begin; i < dump_end; i++) {
				LOGF("\t%05" PRIx32 "%s %08" PRIx32 "\n", i, (i == offset ? ":" : " "), base[i]);
			}
			EXIT("unknown op\n\t%05" PRIx32 ":\n\tcmd_id = %08" PRIx32 "\n", offset, packet_header);
		}

		const bool scout_draw = execution.m_scout_sequence != 0 && Scout::IsDraw(opcode);
		if (scout_draw) {
			m_scout_sequence = execution.m_scout_sequence;
		}
		const auto block_t0  = ParseBlocksOn() ? Common::SteadyNs() : 0;
		const auto packet_dw =
		    handler(*this, packet_header & ~1u, view + 1, remaining_dw, total_dw) + 1;
		if (block_t0 != 0) NoteParsePacket(opcode, static_cast<uint64_t>(Common::SteadyNs() - block_t0));
		EXIT_IF(packet_dw > remaining_dw);
		if (scout_draw) {
			m_scout_sequence = 0;
		}
		if (execution.m_suspended) {
			if (!m_particle_batch.empty()) {
				FlushParticleBatch();
			}
			return;
		}
		cursor.offset_dw += packet_dw;
		execution.m_made_progress = true;
		if (slice_ns != 0 && (++slice_packets & 31u) == 0 && g_gpu_state != nullptr &&
		    static_cast<uint64_t>(Common::SteadyNs() - slice_start) >= slice_ns && g_gpu_state->SubmissionsWaiting()) {
			execution.m_yield = true;
		}
		if (!execution.m_next_buffer.empty()) {
			if (execution.m_chain) {
				cursor = {execution.m_next_buffer};
			} else {
				execution.m_buffer_stack.push_back({execution.m_next_buffer});
			}
			execution.m_next_buffer = {};
		}
		if (execution.m_yield) {
			if (!m_particle_batch.empty()) {
				FlushParticleBatch();
			}
			return;
		}
	}
	if (!m_particle_batch.empty()) {
		FlushParticleBatch();
	}
}

void CommandProcessor::SetIndexType(uint32_t index_type_and_size) {
	m_index_type_and_size = index_type_and_size & 0x3u;
}

void CommandProcessor::SetIndexBaseAddress(uint64_t index_base_addr) {
	m_index_base_addr = index_base_addr;
}

void CommandProcessor::SetIndexBufferSize(uint32_t index_buffer_size) {
	m_index_buffer_size = index_buffer_size;
}

void CommandProcessor::SetDrawIndirectArgsBaseAddress(uint64_t draw_indirect_args_base_addr) {
	m_draw_indirect_args_base_addr = draw_indirect_args_base_addr;
}

void CommandProcessor::SetDispatchIndirectArgsBaseAddress(
    uint64_t dispatch_indirect_args_base_addr) {
	m_dispatch_indirect_args_base_addr = dispatch_indirect_args_base_addr;
}

void CommandProcessor::SetNumInstances(uint32_t num_instances) {
	if (num_instances == 0) {
		num_instances = 1;
	}

	m_num_instances.value = num_instances;
	m_num_instances.sequence++;
}

uint32_t CommandProcessor::ResolveNumInstances(const GpuOperation& operation) {
	if (m_has_indirect_instances &&
	    m_indirect_instances_sequence == operation.num_instances.sequence) {
		const auto& gpu = m_gpu_indirect_instances;
		if (gpu.address != 0) {
			uint32_t count = gpu.count;
			if (gpu.count_address != 0) {
				const uint32_t written =
				    *reinterpret_cast<const volatile uint32_t*>(gpu.count_address);
				count = std::min(written, count);
			}
			m_indirect_instances =
			    count != 0 ? *reinterpret_cast<const volatile uint32_t*>(
			                     gpu.address + uint64_t {count - 1} * gpu.stride +
			                     offsetof(vk::DrawIndirectCommand, instanceCount))
			               : m_indirect_instances;
			m_gpu_indirect_instances = {};
		}
		return m_indirect_instances;
	}
	return operation.num_instances.value;
}

void CommandProcessor::SetPredication(uint32_t condition, uint32_t op, uint32_t wait_op,
                                      const volatile void* address) {
	uint64_t value = 0;

	switch (op) {
		case 0x00:
			m_predicate_skip = false;
			return;
		case 0x01: {
			EXIT_NOT_IMPLEMENTED(address == nullptr);
			constexpr uint64_t      ready_bit = 1ull << 63u;
			std::array<uint64_t, 32> results {};
			ReadDecisionMemory(address, results.data(), sizeof(results));
			for (uint32_t db = 0; db < 16u; db++) {
				const auto begin = results[db * 2u];
				const auto end   = results[db * 2u + 1u];
				if ((begin & end & ready_bit) == 0) {
					if (wait_op == 0) {
						if (!m_occlusion_wait_requested) {
							m_occlusion_wait_requested = true;
							EmitCallback([this] {
								auto& queries = m_renderer.GetOcclusionQueries();
								if (queries.HasPendingDumps()) {
									GetScheduler().Finish();
									queries.PublishCompleted(true);
								}
							});
						}
						SuspendPm4();
					} else {
						m_predicate_skip = false;
					}
					return;
				}
				value += end - begin;
			}
			m_occlusion_wait_requested = false;
		} break;
		case 0x03:
			EXIT_NOT_IMPLEMENTED(address == nullptr);
			value = ReadDecisionValue<uint64_t>(address);
			break;
		default: EXIT("unknown predication op: 0x%08" PRIx32 "\n", op);
	}
	switch (condition) {
		case 0x00: m_predicate_skip = (value != 0); break;
		case 0x01: m_predicate_skip = (value == 0); break;
		default: EXIT("unknown predication condition: 0x%08" PRIx32 "\n", condition);
	}
}

void CommandProcessor::DrawIndex(DrawIndexArgs args) {
	if (SkipInMarkerSpan(0)) {
		return;
	}
	args.index_type_and_size = m_index_type_and_size;
	auto operation       = MakeOperation(GpuOperationKind::DrawIndex);
	operation.draw_index = args;
	Emit(std::move(operation));
}

// yotei/debug-markers KYTY_GPU_INSTANCES=1: a direct indexed draw whose instance count comes from a GPU-written
// indirect record does not read it on the CPU (a readback that waits for the whole GPU queue) while the page is GPU-
// modified; the executor copies the count into an indexed-indirect record on the GPU instead
static bool GpuInstancesOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_GPU_INSTANCES");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

uint64_t CommandProcessor::GpuInstanceAddress(const GpuOperation& operation) {
	if (!GpuInstancesOn() || !m_has_indirect_instances ||
	    m_indirect_instances_sequence != operation.num_instances.sequence) {
		return 0;
	}
	const auto& gpu = m_gpu_indirect_instances;
	if (gpu.address == 0 || gpu.count_address != 0 || gpu.count == 0) {
		return 0;
	}
	const auto address =
	    gpu.address + uint64_t {gpu.count - 1} * gpu.stride + offsetof(vk::DrawIndirectCommand, instanceCount);
	return m_renderer.GetBufferCache().IsRegionGpuModified(address, sizeof(uint32_t)) ? address : 0;
}

void CommandProcessor::ExecuteDrawIndex(const GpuOperation& operation, DrawIndexArgs args) {
	NoteRecordedWork();
	if (args.instance_count == 0) {
		if (const auto address = GpuInstanceAddress(operation); address != 0) {
			args.gpu_instance_address = address;
			args.instance_count       = 1;
		} else {
			args.instance_count = ResolveNumInstances(operation);
		}
	}
	auto& executor = m_renderer.GetRenderExecutor();
	if (args.indirect.address == 0 && args.gpu_instance_address == 0 &&
	    executor.TableXprTry(CurrentBuffer(), 0, 1, 0, 0, 0, vk::IndexType::eUint16, &args, operation.clean)) {
		executor.NoteTableServed();
		return;
	}
	executor.DrawIndex(CurrentBuffer(), args);
	if (args.indirect.address == 0) {
		executor.NativeXprEndDraw();
	}
}

const void* CommandProcessor::IndexAddress(uint64_t base, uint32_t type_and_size,
                                           uint32_t first_index) {
	uint64_t index_size = 0;
	switch (type_and_size) {
		case 0: index_size = 2; break;
		case 1: index_size = 4; break;
		case 2: index_size = 1; break;
		default: EXIT("unknown index_type_and_size: %u\n", type_and_size);
	}
	return reinterpret_cast<const void*>(base + first_index * index_size);
}

const void* CommandProcessor::IndexAddress(uint32_t first_index) const {
	return IndexAddress(m_index_base_addr, m_index_type_and_size, first_index);
}

void CommandProcessor::DrawIndexOffset(uint32_t index_offset, uint32_t index_count) {
	DrawIndex({.index_count = index_count, .index_addr = IndexAddress(index_offset)});
}

static bool IndirectDrawOffsets(IndirectDrawRegisters registers, ShaderIndirectOffsets& offsets) {
	if (registers.index_offset != Pm4::SH_NOP || registers.draw_index != Pm4::SH_NOP) {
		return false;
	}
	for (const auto [location, slot]: {std::pair {registers.vertex_offset, &offsets.vertex},
	                                   std::pair {registers.instance_offset, &offsets.instance}}) {
		if (location == Pm4::SH_NOP) {
			continue;
		}
		const uint32_t index = location - Pm4::SPI_SHADER_USER_DATA_GS_0;
		if (index >= HW::UserSgprInfo::SGPRS_MAX) {
			return false;
		}
		*slot = static_cast<uint8_t>(index);
	}
	return true;
}

void CommandProcessor::DrawIndirectMulti(uint32_t data_offset, uint32_t max_count_or_count,
                                         const volatile uint32_t* count_addr,
                                         uint32_t stride_in_bytes, IndirectDrawRegisters registers,
                                         uint32_t draw_initiator, bool indexed, const uint32_t* run_offsets) {
	if (SkipInMarkerSpan(2)) {
		return;
	}
	EXIT_NOT_IMPLEMENTED((draw_initiator & ~0x20u) != (indexed ? 0u : 2u));
	EXIT_NOT_IMPLEMENTED(m_draw_indirect_args_base_addr == 0);
	EXIT_NOT_IMPLEMENTED((stride_in_bytes & 3u) != 0 ||
	                     stride_in_bytes < (indexed ? sizeof(vk::DrawIndexedIndirectCommand)
	                                                : sizeof(vk::DrawIndirectCommand)));

	auto operation          = MakeOperation(GpuOperationKind::DrawIndirect);
	operation.draw_indirect = {.args_base         = m_draw_indirect_args_base_addr,
	                           .data_offset       = data_offset,
	                           .max_count         = max_count_or_count,
	                           .count_addr        = count_addr,
	                           .stride            = stride_in_bytes,
	                           .draw_initiator    = draw_initiator,
	                           .index_buffer_size = m_index_buffer_size,
	                           .index_type        = static_cast<uint8_t>(m_index_type_and_size),
	                           .indexed           = indexed,
	                           .multi             = true,
	                           .index_base        = m_index_base_addr,
	                           .registers         = registers,
	                           .run_offsets       = run_offsets};
	Emit(std::move(operation));
}

bool CommandProcessor::TakesDrawRuns() const {
	const auto& executor = m_renderer.GetRenderExecutor();
	return executor.TableDrewDraws() && (executor.TableHint(m_sh_ctx) & 1u) != 0;
}

void CommandProcessor::DrawIndirectRun(const uint32_t* packets, uint32_t count, IndirectDrawRegisters registers,
                                       uint32_t draw_initiator) {
	DrawIndirectMulti(packets[0], count, nullptr, sizeof(vk::DrawIndexedIndirectCommand), registers, draw_initiator,
	                  true, packets);
}

static bool PatchUserSgpr(HW::Shader& shaders, uint32_t location, uint32_t value) {
	const auto in  = [location](uint32_t base) { return location >= base && location < base + 32u; };
	const auto set = [value](const HW::UserSgprInfo& sgprs, uint32_t id, auto&& setter) {
		if (sgprs.value[id] == value) {
			return false;
		}
		setter(id, value);
		return true;
	};
	if (in(Pm4::SPI_SHADER_USER_DATA_GS_0)) {
		return set(shaders.GetVs().gs_user_sgpr, location - Pm4::SPI_SHADER_USER_DATA_GS_0,
		           [&](uint32_t id, uint32_t v) { shaders.SetGsUserSgpr(id, v); });
	}
	if (in(Pm4::SPI_SHADER_USER_DATA_HS_0)) {
		return set(shaders.GetVs().hs_user_sgpr, location - Pm4::SPI_SHADER_USER_DATA_HS_0,
		           [&](uint32_t id, uint32_t v) { shaders.SetHsUserSgpr(id, v); });
	}
	if (in(Pm4::SPI_SHADER_USER_DATA_PS_0)) {
		return set(shaders.GetPs().ps_user_sgpr, location - Pm4::SPI_SHADER_USER_DATA_PS_0,
		           [&](uint32_t id, uint32_t v) { shaders.SetPsUserSgpr(id, v); });
	}
	EXIT("unsupported indirect draw offset register 0x%" PRIx32 "\n", location);
	return false;
}

bool CommandProcessor::PatchIndirectDrawOffsets(const GpuOperation& operation,
                                                uint32_t vertex_offset, uint32_t instance_offset,
                                                uint32_t first_index, uint32_t draw_index) {
	const auto& registers = operation.draw_indirect.registers;
	if (registers.vertex_offset == Pm4::SH_NOP && registers.instance_offset == Pm4::SH_NOP &&
	    registers.index_offset == Pm4::SH_NOP && registers.draw_index == Pm4::SH_NOP) {
		return false;
	}
	const std::pair<uint32_t, uint32_t> writes[] = {{registers.vertex_offset, vertex_offset},
	                                                {registers.instance_offset, instance_offset},
	                                                {registers.index_offset, first_index},
	                                                {registers.draw_index, draw_index}};
	if (m_pipeline == nullptr) {
		for (const auto& [location, value]: writes) {
			if (location == Pm4::SH_NOP) {
				continue;
			}
			EXIT_NOT_IMPLEMENTED(location >= Pm4::SH_NUM ||
			                     g_hw_sh_indirect_func[location] == nullptr);
			g_hw_sh_indirect_func[location](*this, location, value);
		}
		return true;
	}
	if (m_indirect_shaders == nullptr) {
		m_indirect_shaders = std::make_unique<HW::Shader>();
	}
	*m_indirect_shaders = *operation.state.shaders;
	bool changed        = false;
	for (const auto& [location, value]: writes) {
		if (location != Pm4::SH_NOP) {
			changed |= PatchUserSgpr(*m_indirect_shaders, location, value);
		}
	}
	if (changed) {
		m_renderer.GetRenderExecutor().UseResolvedDraw(nullptr);
	}
	GetScheduler().Begin(*operation.state.context, *operation.state.user_config,
	                     *m_indirect_shaders);
	return true;
}

void CommandProcessor::ExecuteDrawIndirect(const GpuOperation& operation) {
	const auto& indirect = operation.draw_indirect;
	if (indirect.max_count == 0) {
		return;
	}
	const auto  args_addr = indirect.args_base + indirect.data_offset;
	const auto& registers = indirect.registers;
	const auto record_address = [&](uint32_t i) {
		return indirect.run_offsets != nullptr ? indirect.args_base + indirect.run_offsets[5 * i]
		                                       : args_addr + uint64_t {i} * indirect.stride;
	};
	const auto count_address = reinterpret_cast<uint64_t>(indirect.count_addr);
	uint32_t   first_cpu_draw = 0;
	DrawIndirectArgs records {args_addr, indirect.max_count, indirect.stride};
	records.count_address = count_address;
	if ((count_address == 0 || (m_renderer.GetGraphics().indirect_draws_enabled &&
	                            (count_address & 3u) == 0)) &&
	    IndirectDrawOffsets(registers, records.offsets) &&
	    (!indirect.indexed || indirect.index_buffer_size != 0)) {
		m_gpu_indirect_instances = records;
		if (indirect.run_offsets != nullptr) {
			m_gpu_indirect_instances.address = record_address(indirect.max_count - 1);
			m_gpu_indirect_instances.count   = 1;
		}
		m_indirect_instances_sequence = operation.num_instances.sequence;
		m_has_indirect_instances      = true;
		NoteRecordedWork();
		auto& executor = m_renderer.GetRenderExecutor();
		if (indirect.indexed && count_address == 0 && indirect.max_count <= 64 &&
		    indirect.stride >= sizeof(vk::DrawIndexedIndirectCommand) && (indirect.stride & 3u) == 0 &&
		    (indirect.index_type == 0 || indirect.index_type == 1) &&
		    executor.TableXprTry(CurrentBuffer(), args_addr, indirect.max_count, indirect.stride,
		                         indirect.index_base,
		                         uint64_t {indirect.index_buffer_size} * (indirect.index_type == 0 ? 2u : 4u),
		                         indirect.index_type == 0 ? vk::IndexType::eUint16 : vk::IndexType::eUint32,
		                         nullptr, operation.clean, records.offsets, indirect.run_offsets)) {
			Common::DebugCounters::Add(Common::DebugCounters::Counter::IndirectDraws, indirect.max_count);
			executor.NoteTableServed();
			return;
		}
		while (indirect.run_offsets != nullptr && first_cpu_draw < indirect.max_count) {
			DrawIndirectArgs record = records;
			record.address          = record_address(first_cpu_draw);
			record.count            = 1;
			const bool drawn_one =
			    executor.DrawIndex(CurrentBuffer(), {.index_count         = indirect.index_buffer_size,
			                                         .index_addr          = IndexAddress(indirect.index_base,
			                                                                             indirect.index_type, 0),
			                                         .index_type_and_size = indirect.index_type,
			                                         .indirect            = record});
			executor.NativeXprEndDraw();
			if (!drawn_one) break;
			Common::DebugCounters::Add(Common::DebugCounters::Counter::IndirectDraws, 1);
			if (++first_cpu_draw == indirect.max_count) return;
		}
		if (indirect.run_offsets == nullptr) {
			const bool drawn =
			    indirect.indexed
			        ? executor.DrawIndex(CurrentBuffer(),
			                             {.index_count         = indirect.index_buffer_size,
			                              .index_addr          = IndexAddress(indirect.index_base,
			                                                                  indirect.index_type, 0),
			                              .index_type_and_size = indirect.index_type,
			                              .indirect            = records})
			        : executor.DrawAuto(CurrentBuffer(), {.indirect = records});
			executor.NativeXprEndDraw();
			if (drawn) {
				Common::DebugCounters::Add(Common::DebugCounters::Counter::IndirectDraws,
				                           indirect.max_count);
				return;
			}
		}
	}

	uint32_t draw_count = indirect.max_count;
	if (indirect.count_addr != nullptr) {
		draw_count = *indirect.count_addr;
		if (draw_count > indirect.max_count) {
			draw_count = indirect.max_count;
		}
	}
	m_gpu_indirect_instances = {};
	if (draw_count <= first_cpu_draw) {
		return;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::IndirectDraws, draw_count - first_cpu_draw);

	const uint32_t max_indices = indirect.index_buffer_size != 0 ? indirect.index_buffer_size : UINT32_MAX;
	for (uint32_t i = first_cpu_draw; i < draw_count; i++) {
		const auto* record_addr = reinterpret_cast<const void*>(record_address(i));

		if (!indirect.indexed) {
			vk::DrawIndirectCommand args {};
			std::memcpy(&args, record_addr, sizeof(args));
			m_indirect_instances          = args.instanceCount;
			m_indirect_instances_sequence = operation.num_instances.sequence;
			m_has_indirect_instances      = true;
			PatchIndirectDrawOffsets(operation, args.firstVertex, args.firstInstance, 0, i);
			ExecuteDrawAuto(operation, {.vertex_count   = args.vertexCount,
			                            .instance_count = args.instanceCount,
			                            .first_vertex   = args.firstVertex,
			                            .first_instance = args.firstInstance,
			                            .offset_source  = DrawOffsetSource::IndirectArgs});
			continue;
		}

		vk::DrawIndexedIndirectCommand args {};
		std::memcpy(&args, record_addr, sizeof(args));
		PatchIndirectDrawOffsets(operation, static_cast<uint32_t>(args.vertexOffset),
		                         args.firstInstance, args.firstIndex, i);

		const auto*    index_addr = IndexAddress(indirect.index_base, indirect.index_type, args.firstIndex);
		const uint32_t index_count = std::min(args.indexCount, max_indices);
		m_indirect_instances          = args.instanceCount;
		m_indirect_instances_sequence = operation.num_instances.sequence;
		m_has_indirect_instances      = true;
		ExecuteDrawIndex(operation, {.index_count         = index_count,
		                             .index_addr          = index_addr,
		                             .instance_count      = args.instanceCount,
		                             .index_type_and_size = indirect.index_type,
		                             .base_vertex    = args.vertexOffset,
		                             .first_instance = args.firstInstance,
		                             .offset_source  = DrawOffsetSource::IndirectArgs});
	}
}

Psr::Shader CommandProcessor::ComputePsrShader(uint64_t data_addr) {
	auto [it, inserted] = m_cs_psr_shaders.try_emplace(data_addr, Psr::Shader::None);
	if (inserted) {
		it->second = Psr::IdentifyShader(data_addr);
	}
	return it->second;
}

static void ReadGuestAroundGpuWrites(uint64_t vaddr, void* data, uint64_t size) {
	if (!Libs::LibKernel::Memory::TryReadAroundGpuWrites(vaddr, data, size)) {
		std::memcpy(data, reinterpret_cast<const void*>(vaddr), size);
	}
}

static uint32_t ReadRefitBlasSize(uint64_t blas) {
	uint32_t size = 0;
	ReadGuestAroundGpuWrites(blas + 16, &size, sizeof(size));
	return size;
}

static void ReportRefitOutsideGuest(std::span<const std::pair<uint64_t, uint32_t>> dropped) {
	for (const auto& [blas, size]: dropped) {
		Common::HackNotice::Report("BLAS refit skipped for a BLAS outside guest memory", "CommandProcessor::EmitHleRefit",
		                           0, 0, fmt::format("BLAS 0x{:x}, {} bytes", blas, size));
	}
}

bool CommandProcessor::HleBlasDispatch(uint64_t data_addr) {
	if (data_addr == 0 || !m_renderer.GetRayTracing()->Enabled()) {
		return false;
	}
	using Psr::Shader;
	const auto shader       = ComputePsrShader(data_addr);
	const bool base515      = Psr::LibraryGeneration() == Psr::Generation::Base515;
	const bool refit_shader = shader == Shader::QbvhFanRefitCopyDispatchArgs ||
	                          shader == Shader::QbvhFanRefitAsync ||
	                          shader == Shader::QbvhFanRefitRecoverAabbs ||
	                          shader == Shader::QbvhRefitBottomLevel ||
	                          (base515 && shader == Shader::QbvhFanRefitAsyncShaderMesh);
	if (base515 && m_hle_refit_window && shader != Shader::QbvhFanRefitCopyDispatchArgs) {
		EmitHleRefitArgs();
	}
	if (!refit_shader) {
#if defined(ANYPS5_KYTY)
		if (shader == Shader::BasicsFillDword) {
			return false;
		}
#endif
		if (m_hle_refit_window && shader != Shader::None) {
			Psr::StopReplacement("a BLAS refit runs a pass the native refit does not replace",
			                     ShaderRegisteredName(data_addr));
			if (shader == Shader::MortonCaptureMemory) {
				m_hle_refit_window = false;
				EmitHleRefit();
			}
		}
		return false;
	}
	if (!m_hle_refit_window) {
		if (shader != Shader::QbvhFanRefitCopyDispatchArgs || !Psr::ReplacementEnabled()) {
			return false;
		}
		m_hle_refit_window = true;
		m_hle_refit_blases.clear();
		m_hle_refit_geometries.clear();
		m_hle_refit_finished = 0;
		m_hle_refit_args     = 0;
	}
	const auto& user = GetShCtx().GetCs().cs_user_sgpr.value;
#if defined(ANYPS5_KYTY)
	const bool base148 = Psr::LibraryGeneration() == Psr::Generation::Base148;
#endif
	if (shader == Shader::QbvhFanRefitCopyDispatchArgs) {
#if defined(ANYPS5_KYTY)
		const uint64_t blas = (uint64_t {user[0]} | (uint64_t {user[1]} << 32u)) & 0xffffffffffffull;
		if (!base148 || std::find(m_hle_refit_blases.begin(), m_hle_refit_blases.end(), blas) ==
		                    m_hle_refit_blases.end()) {
			m_hle_refit_blases.push_back(blas);
		}
#else
		m_hle_refit_blases.push_back((uint64_t {user[0]} | (uint64_t {user[1]} << 32u)) &
		                             0xffffffffffffull);
#endif
	} else if (shader == Shader::QbvhFanRefitAsyncShaderMesh) {
		return false;
	} else if (shader == Shader::QbvhFanRefitAsync) {
#if defined(ANYPS5_KYTY)
		const bool geometry_s6 = Psr::LibraryGeneration() == Psr::Generation::Base252 || base148;
#else
		const bool geometry_s6 = Psr::LibraryGeneration() == Psr::Generation::Base252;
#endif
		m_hle_refit_geometries.push_back(
		    {.blas     = uint64_t {user[4]} | (uint64_t {user[5] & 0xffffu} << 32u),
		     .table    = uint64_t {user[0]} | (uint64_t {user[1] & 0xffffu} << 32u),
		     .geometry = geometry_s6 ? user[6] : user[8]});
	} else if (shader == Shader::QbvhRefitBottomLevel &&
	           ++m_hle_refit_finished == m_hle_refit_blases.size()) {
		m_hle_refit_window = false;
		EmitHleRefit();
	}
	return true;
}

void CommandProcessor::EmitHleRefitArgs() {
	if (m_hle_refit_args >= m_hle_refit_blases.size()) {
		return;
	}
	std::vector<uint64_t> blases(m_hle_refit_blases.begin() + static_cast<ptrdiff_t>(m_hle_refit_args),
	                             m_hle_refit_blases.end());
	m_hle_refit_args = m_hle_refit_blases.size();
	EmitHostCommand([this, blases = std::move(blases)] {
		auto&                                     context = m_renderer;
		auto&                                     cache   = context.GetBufferCache();
		auto                                      refit   = blases;
		std::vector<uint32_t>                     sizes;
		std::vector<RayTracing::HleRefitGeometry> none;
		ReportRefitOutsideGuest(RayTracing::DropHleRefitOutsideGuest(refit, sizes, none, ReadRefitBlasSize));
		for (size_t i = 0; i < refit.size(); i++) {
			if (refit[i] != 0 && sizes[i] > RayTracing::HleRefitBlasHeaderBytes) {
				(void)cache.ObtainBuffer(refit[i], sizes[i], true);
			}
		}
		context.PrepareBda(true, false);
		auto& command = context.GetCommandScheduler().Current();
		command.EndRendering();
		context.GetRayTracing()->RecordHleRefit(command.Handle(), refit, {}, 2, true);
	});
}

void CommandProcessor::EmitHleRefit() {
	const auto     generation    = Psr::LibraryGeneration();
#if defined(ANYPS5_KYTY)
	const uint32_t header_layout = generation == Psr::Generation::Base252 || generation == Psr::Generation::Base148
	                                   ? 1u
	                               : generation == Psr::Generation::Base515 ? 2u
	                                                                        : 0u;
#else
	const uint32_t header_layout = generation == Psr::Generation::Base252   ? 1u
	                               : generation == Psr::Generation::Base515 ? 2u
	                                                                        : 0u;
#endif
	if (header_layout == 2) {
		EmitHleRefitArgs();
	}
	EmitHostCommand([this, blases = m_hle_refit_blases, refs = m_hle_refit_geometries, header_layout] {
		auto&                                          context = m_renderer;
		auto&                                          cache   = context.GetBufferCache();
		std::vector<RayTracing::HleRefitGeometry> geometries;
		geometries.reserve(refs.size());
		uint64_t last_vertices = 0;
		for (const auto& ref: refs) {
			if (ref.blas == 0 || ref.table == 0) {
				continue;
			}
			std::array<uint32_t, 30> entry {};
			ReadGuestAroundGpuWrites(ref.table + uint64_t {ref.geometry} * 120u, entry.data(),
			                         sizeof(entry));
			RayTracing::HleRefitGeometry geometry {.blas = ref.blas, .geometry = ref.geometry};
			std::memcpy(geometry.vsharp.data(), &entry[2], sizeof(geometry.vsharp));
			std::memcpy(geometry.matrix.data(), &entry[14], sizeof(geometry.matrix));
			ShaderBufferResource vsharp;
			std::memcpy(vsharp.fields, geometry.vsharp.data(), sizeof(vsharp.fields));
			if (vsharp.Base48() != 0 && vsharp.Base48() != last_vertices && vsharp.GetSize() != 0) {
				if (!cache.PrepareDeviceAddressRead(vsharp.Base48(), vsharp.GetSize())) {
					continue;
				}
				last_vertices = vsharp.Base48();
			}
			geometries.push_back(geometry);
		}
		auto                  refit = blases;
		std::vector<uint32_t> sizes;
		ReportRefitOutsideGuest(RayTracing::DropHleRefitOutsideGuest(refit, sizes, geometries, ReadRefitBlasSize));
		constexpr uint32_t header_bytes = RayTracing::HleRefitBlasHeaderBytes;
		for (size_t i = 0; i < refit.size(); i++) {
			const auto blas = refit[i];
			const auto size = sizes[i];
			if (blas != 0 && size > header_bytes && header_layout == 2) {
				(void)cache.ObtainBuffer(blas, size, true);
			} else if (blas != 0 && size > header_bytes) {
				(void)cache.PrepareDeviceAddressRead(blas, header_bytes);
				(void)cache.ObtainBuffer(blas + header_bytes, size - header_bytes, true);
			}
		}
		context.PrepareBda(true, false);
		auto& command = context.GetCommandScheduler().Current();
		command.EndRendering();
		context.GetRayTracing()->RecordHleRefit(command.Handle(), refit, geometries, header_layout);
	});
}

bool CommandProcessor::HleTlasBuild::Native() const {
	return count == 0 || (input != 0 && stride >= 96 && stride % 16 == 0 &&
	                      count <= RayTracing::HleTlasMaxInstances);
}

bool CommandProcessor::HleTlasDispatch(uint64_t data_addr) {
	if (data_addr == 0 || !m_renderer.GetRayTracing()->Enabled()) {
		return false;
	}
	using Psr::Shader;
	const auto shader = ComputePsrShader(data_addr);
	if (shader == Shader::None) {
		return false;
	}
	if (!Psr::IsTopLevelBuildShader(shader)) {
		if (m_hle_tlas_window) {
			Psr::StopReplacement("a top level build runs a pass the native build does not replace",
			                     ShaderRegisteredName(data_addr));
			if (shader == Shader::MortonCaptureMemory) {
				m_hle_tlas_window = false;
				if (!m_hle_tlas_observe) {
					m_hle_tlas_builds.resize(m_hle_tlas_finished);
					EmitHleTlas();
				}
			}
		}
		return false;
	}
	const auto& user = GetShCtx().GetCs().cs_user_sgpr.value;
	const auto  list = [&] {
		const bool base252 = Psr::LibraryGeneration() == Psr::Generation::Base252;
		const auto v       = base252 ? 4u : 6u;
		return HleTlasBuild {.input  = uint64_t {user[v]} | (uint64_t {user[v + 1] & 0xffffu} << 32u),
		                     .stride = (user[v + 1] >> 16u) & 0x3fffu,
		                     .count  = user[v + 2],
		                     .format = base252 ? RayTracing::HleTlasFormat::Base252
		                                       : RayTracing::HleTlasFormat::Base460};
	};
	if (m_guest_tlas_builds != 0) {
		if (shader == Shader::MortonComputeBoundingBoxForInstances) {
			m_guest_tlas_builds++;
		} else if (shader == Shader::CollapseToQbvhSimpleTop) {
			m_guest_tlas_builds--;
		}
		return false;
	}
	if (!m_hle_tlas_window) {
		if (shader != Shader::MortonComputeBoundingBoxForInstances || !Psr::ReplacementEnabled()) {
			return false;
		}
		if (!list().Native()) {
			m_guest_tlas_builds = 1;
			return false;
		}
		m_hle_tlas_window = true;
		m_hle_tlas_builds.clear();
		m_hle_tlas_finished = 0;
		m_hle_tlas_observe = !m_hle_tlas_known;
	}
	if (m_hle_tlas_observe) {
		if (shader == Shader::MortonComputeBoundingBoxForInstances) {
			m_hle_tlas_builds.emplace_back();
		} else if (shader == Shader::CollapseToQbvhSimpleTop && ++m_hle_tlas_finished >= m_hle_tlas_builds.size()) {
			m_hle_tlas_window = false;
			m_hle_tlas_known  = Psr::ReplacementEnabled();
		}
		return false;
	}
	if (shader == Shader::MortonComputeBoundingBoxForInstances) {
		m_hle_tlas_builds.push_back(list());
	}
	if (shader != Shader::CollapseToQbvhSimpleTop) {
		return true;
	}
	if (m_hle_tlas_finished < m_hle_tlas_builds.size()) {
		m_hle_tlas_builds[m_hle_tlas_finished].header =
		    (uint64_t {user[0]} | (uint64_t {user[1]} << 32u)) & 0xffffffffffffull;
	}
	if (++m_hle_tlas_finished < m_hle_tlas_builds.size()) {
		return true;
	}
	m_hle_tlas_window = false;
	EmitHleTlas();
	return true;
}

void CommandProcessor::EmitHleTlas() {
	EmitHostCommand([this, builds = m_hle_tlas_builds] {
		auto&                 context = m_renderer;
		auto&                 cache   = context.GetBufferCache();
		std::vector<uint8_t>  list;
		std::vector<uint64_t> blases;
		std::vector<uint8_t>  recorded(builds.size());
		for (size_t index = 0; index < builds.size(); index++) {
			const auto& build = builds[index];
			if (build.header == 0 || !build.Native()) {
				Common::HackNotice::Report(
				    "native TLAS build skipped for an instance list it cannot read",
				    "CommandProcessor::HleTlasDispatch", 0, build.stride,
				    fmt::format("{} instances of {} bytes at 0x{:x}, TLAS at 0x{:x}", build.count,
				                build.stride, build.input, build.header));
				continue;
			}
			std::array<uint32_t, 32> header {};
			const auto size = RayTracing::HleTlasHeader(build.count, build.format, header);
			if (!GuestRange {build.header, size}.Valid()) {
				Common::HackNotice::Report("native TLAS build skipped for a TLAS outside guest memory",
				                           "CommandProcessor::HleTlasDispatch", 0, build.stride,
				                           fmt::format("TLAS at 0x{:x}, {} bytes", build.header, size));
				continue;
			}
			if (build.count != 0) {
				const auto bytes = uint64_t {build.stride} * build.count;
				if (!cache.PrepareDeviceAddressRead(build.input, bytes)) {
					continue;
				}
				list.resize(bytes);
				ReadGuestAroundGpuWrites(build.input, list.data(), bytes);
				blases.clear();
				for (uint32_t i = 0; i < build.count; i++) {
					uint64_t blas = 0;
					std::memcpy(&blas, list.data() + uint64_t {i} * build.stride, sizeof(blas));
					if (blas != 0) {
						blases.push_back(blas);
					}
				}
				std::ranges::sort(blases);
				blases.erase(std::unique(blases.begin(), blases.end()), blases.end());
				constexpr uint64_t BlasReadSize = 256 + 64;
				for (const auto blas: blases) {
					if (context.IsMapped(blas, BlasReadSize) && !cache.IsRegionGpuModified(blas, BlasReadSize)) {
						(void)cache.PrepareDeviceAddressRead(blas, BlasReadSize);
					}
				}
			}
			Libs::LibKernel::Memory::WriteBacking(build.header, header.data(), sizeof(header));
			cache.InvalidateUnlessGpuModified(build.header, sizeof(header));
			(void)cache.ObtainBuffer(build.header + 256u, size - 256u, true);
			context.NoteHleTlas(build.header, size, build.count != 0 ? blases : std::vector<uint64_t> {});
			recorded[index] = 1;
		}
		context.PrepareBda(true, false);
		auto& command = context.GetCommandScheduler().Current();
		command.EndRendering();
		for (size_t index = 0; index < builds.size(); index++) {
			if (recorded[index] != 0) {
				const auto& build = builds[index];
				context.GetRayTracing()->RecordHleTlas(command.Handle(), build.input,
				                                            build.count, build.stride,
				                                            build.header, build.format);
			}
		}
	});
}

void CommandProcessor::PsrBlasDispatch(uint64_t data_addr) {
	if (data_addr == 0 || !m_renderer.GetRayTracing()->Enabled()) {
		return;
	}
	using Psr::Shader;
	const auto shader = ComputePsrShader(data_addr);
	if (shader == Shader::Trinity) {
		Psr::StopReplacement("the game builds kTrinity BVHs", ShaderRegisteredName(data_addr));
	}
	const auto generation = Psr::LibraryGeneration();
	if (!Psr::ReplacementEnabled() ||
	    (generation != Psr::Generation::Base460 && generation != Psr::Generation::Base252 &&
	     generation != Psr::Generation::Base148)) {
		m_psr_blas_builds.clear();
		m_psr_captured.clear();
		return;
	}
	const bool base252 = generation == Psr::Generation::Base252;
	const bool base148 = generation == Psr::Generation::Base148;
	auto       pass    = shader;
	if (base252 && shader == Shader::CollapseToQbvhSimpleTop && !m_hle_tlas_window && m_guest_tlas_builds == 0) {
		pass = Shader::CollapseToQbvhSimpleBottom;
	}
	if (pass != Shader::MortonComputeBoundingBoxForVertices && pass != Shader::MortonComputeCodeForMesh &&
	    pass != Shader::CollapseToQbvhSimpleBottom && pass != Shader::MortonCaptureMemory &&
	    pass != Shader::DecompressHeaderBase && pass != Shader::DecompressComputeFanNode) {
		return;
	}
	const auto& user = GetShCtx().GetCs().cs_user_sgpr.value;
	const auto address = [&](uint32_t sgpr) {
		return uint64_t {user[sgpr]} | (uint64_t {user[sgpr + 1] & 0xffffu} << 32u);
	};
	if (shader == Shader::MortonCaptureMemory) {
		if (m_psr_captured.size() >= 4096) {
			m_psr_captured.clear();
		}
		m_psr_captured[address(0)] = user[2];
		if (!base148) {
			EmitHostCommand([this, memory = address(0), size = user[2]] { m_renderer.NoteGuestBvhMemory(memory, size); });
		}
		return;
	}
	if (shader == Shader::DecompressHeaderBase || shader == Shader::DecompressComputeFanNode) {
		const auto blas = base148 ? uint64_t {user[7]} | (uint64_t {user[2] & 0xffffu} << 32u)
		                          : uint64_t {user[6]} | (uint64_t {user[1] & 0xffffu} << 32u);
		const auto it   = m_psr_captured.find(blas);
		if (it == m_psr_captured.end()) {
			return;
		}
		if (shader == Shader::DecompressComputeFanNode) {
			m_psr_decompressed      = blas;
			m_psr_decompressed_size = it->second;
		}
		return;
	}
	constexpr uint32_t GeometryStride = 120;
	constexpr uint32_t MaxGeometries  = 1024;
	constexpr size_t MaxBuilds = 4096;
	if (shader == Shader::MortonComputeBoundingBoxForVertices || shader == Shader::MortonComputeCodeForMesh) {
		const auto table = address(0);
		const auto count = user[2];
		const auto geometry = shader == Shader::MortonComputeBoundingBoxForVertices ? user[9]
		                      : base252 || base148                                  ? user[6] >> 18u
		                                                                            : user[7];
		if (m_psr_blas_builds.size() >= MaxBuilds) {
			m_psr_blas_builds.clear();
		}
		auto& state = m_psr_blas_builds[address(4)];
		if (table != state.table || count != state.seen.size()) {
			state.table = count != 0 && count <= MaxGeometries ? table : 0;
			state.seen.assign(state.table != 0 ? count : 0, 0);
		}
		if (geometry < state.seen.size()) {
			state.seen[geometry] = 1;
		}
		return;
	}
	const auto blas = address(0);
	const auto primitives = base252 || base148 ? user[14] + 1u : user[14];
	const auto it         = m_psr_blas_builds.find(address(2));
	if (it == m_psr_blas_builds.end()) {
		return;
	}
	const auto table = it->second.table;
	const auto seen  = std::move(it->second.seen);
	m_psr_blas_builds.erase(it);
	if (blas == 0 || table == 0 || std::ranges::find(seen, 0) != seen.end()) {
		return;
	}
	RayTracing::GuestBlasBuild build {.blas_va = blas, .header_layout = base148 ? 2u : base252 ? 1u : 0u};
	std::vector<uint32_t>            entries(seen.size() * GeometryStride / 4);
	ReadGuestAroundGpuWrites(table, entries.data(), entries.size() * 4);
	uint64_t triangles = 0;
	for (size_t g = 0; g < seen.size(); g++) {
		const auto* entry = &entries[g * GeometryStride / 4];
		if (entry[0] != 1) {
			return;
		}
		build.geometries.emplace_back(entry[8], (entry[1] & 1u) != 0);
		triangles += entry[8];
	}
	if (triangles == 0 || primitives < triangles) {
		return;
	}
	m_psr_blas_built = std::move(build);
}

void CommandProcessor::GuestTlasDispatch(uint64_t data_addr) {
	if (data_addr == 0 || !m_renderer.GetRayTracing()->Enabled()) {
		return;
	}
	using Psr::Shader;
	const auto shader = ComputePsrShader(data_addr);
	if (shader == Shader::MortonComputeBoundingBoxForInstances) {
		EmitHostCommand([this] { m_renderer.ForgetHleTlas(0); });
	} else if (shader == Shader::CollapseToQbvhSimpleTop) {
		const auto& user = GetShCtx().GetCs().cs_user_sgpr.value;
		EmitHostCommand([this, header = (uint64_t {user[0]} | (uint64_t {user[1]} << 32u)) & 0xffffffffffffull] {
			m_renderer.ForgetHleTlas(header);
		});
	}
}

void CommandProcessor::EmitPsrBlasBuilt() {
	if (m_psr_decompressed != 0) {
		EmitHostCommand([this, blas = m_psr_decompressed, size = m_psr_decompressed_size] {
			m_renderer.GetRayTracing()->NoteGuestBlasDecompressed(blas, size);
		});
		m_psr_decompressed = 0;
	}
	if (m_psr_blas_built.blas_va == 0) {
		return;
	}
	EmitHostCommand([this, build = std::move(m_psr_blas_built)] {
		m_renderer.GetRayTracing()->NoteGuestBlasBuilds(std::span(&build, 1));
	});
	m_psr_blas_built = {};
}

namespace {

// KYTY_SKIP_SHADERS=<hash>[,<hash>...] (hex, 0x optional): the guest dispatches of these compute shaders are
// dropped before they become operations, so they cost neither the Kyty stages nor the GPU. For ceiling tests
// only: whatever those dispatches would have written stays as it was.
const std::vector<uint64_t>& SkippedShaders() {
	static const std::vector<uint64_t> skipped = [] {
		std::vector<uint64_t> hashes;
		const char*           value = std::getenv("KYTY_SKIP_SHADERS");
		while (value != nullptr && *value != '\0') {
			char*      end  = nullptr;
			const auto hash = std::strtoull(value, &end, 16);
			if (end == value) {
				break;
			}
			hashes.push_back(hash);
			value = *end == ',' ? end + 1 : end;
		}
		for (const auto hash: hashes) {
			LOGF("[kyty-skip] dispatches of compute shader 0x%016" PRIx64 " are dropped (KYTY_SKIP_SHADERS)\n", hash);
		}
		return hashes;
	}();
	return skipped;
}

bool SkipDispatch(uint64_t cs_address, bool async_queue) {
	// KYTY_SKIP_ASYNC_DISPATCHES=1: drop every dispatch of the PS5 async compute queues (ceiling of overlapping them).
	static const bool skip_async = [] {
		const char* value = std::getenv("KYTY_SKIP_ASYNC_DISPATCHES");
		const bool  on    = value != nullptr && value[0] == '1';
		if (on) {
			LOGF("[kyty-skip] all dispatches of the async compute queues are dropped (KYTY_SKIP_ASYNC_DISPATCHES)\n");
		}
		return on;
	}();
	if (skip_async && async_queue) {
		return true;
	}
	// KYTY_SKIP_ASYNC_FILE=<path>: the same, but only while that file exists (checked every 256 async dispatches),
	// so a bench can turn it on after the world has loaded (loading needs the async compute results).
	static const char* skip_async_file = std::getenv("KYTY_SKIP_ASYNC_FILE");
	if (skip_async_file != nullptr && async_queue) {
		static std::atomic<uint32_t> checks {0};
		static std::atomic<bool>     active {false};
		if ((checks.fetch_add(1, std::memory_order_relaxed) & 255u) == 0) {
			std::error_code error;
			const bool      now = std::filesystem::exists(skip_async_file, error);
			if (now != active.exchange(now)) {
				LOGF("[kyty-skip] async compute dispatches %s (KYTY_SKIP_ASYNC_FILE)\n", now ? "dropped from now on" : "run again");
			}
		}
		if (active.load(std::memory_order_relaxed)) {
			return true;
		}
	}
	const auto& skipped = SkippedShaders();
	if (skipped.empty() || cs_address == 0) {
		return false;
	}
	const uint64_t hash = ShaderHashAt(cs_address);
	return std::find(skipped.begin(), skipped.end(), hash) != skipped.end();
}

}

namespace {

// KYTY_NATIVE_PARTICLES=1: Ghost of Yotei's particle binning shaders (one wave64 workgroup per emitter) are
// replaced by native batched dispatches. Gated by KYTY_SKIP_MARKERS_FILE like the marker skips.
int NativeParticleKind(uint64_t hash) {
	switch (hash) {
		case 0xda2b8cf2bbe8408dull: return 0;   // reset bins
		case 0xd37c399c300bf369ull: return 1;   // cull + bin particles
		case 0xaad79df74b12139full: return 2;   // prefix sum of the bins
		case 0xc35bd03cbd76019dull: return 3;   // scatter binned particle indices
		default: return -1;
	}
}

bool NativeParticlesEnabled() {
	static const bool enabled = [] {
		const char* value = std::getenv("KYTY_NATIVE_PARTICLES");
		const bool  on    = value != nullptr && value[0] == '1';
		if (on) {
			Log::WriteToConsoleAndLog(fmt::sprintf("[kyty-native] particle binning dispatches run as native batches (KYTY_NATIVE_PARTICLES)\n"));
		}
		return on;
	}();
	return enabled;
}

std::atomic<uint64_t> g_particle_batched[4];
std::atomic<uint64_t> g_particle_batches[4];

}

bool CommandProcessor::TryBatchParticleDispatch(uint32_t thread_group_x, uint32_t thread_group_y,
                                                uint32_t thread_group_z) {
	if (!NativeParticlesEnabled() || !SkipMarkersActive()) {
		return false;
	}
	const uint64_t cs_address = GetShCtx().GetCs().cs_regs.data_addr;
	if (cs_address != m_particle_cs_addr) {
		m_particle_cs_addr = cs_address;
		m_particle_cs_kind = cs_address != 0 ? NativeParticleKind(ShaderHashAt(cs_address)) : -1;
	}
	const int kind = m_particle_cs_kind;
	if (kind < 0 || thread_group_y != 1 || thread_group_z != 1 || thread_group_x == 0 ||
	    ((kind == 0 || kind == 2) && thread_group_x != 1)) {
		return false;
	}
	const auto& sgpr  = GetShCtx().GetCs().cs_user_sgpr.value;
	const uint64_t table = static_cast<uint64_t>(sgpr[0]) | (static_cast<uint64_t>(sgpr[1] & 0xffffu) << 32u);
	if (table == 0) {
		return false;
	}
	if (!m_particle_batch.empty() && (m_particle_kind != kind || m_particle_batch.size() >= 4096)) {
		FlushParticleBatch();
	}
	m_particle_kind = kind;
	m_particle_batch.push_back({table, thread_group_x});
	g_particle_batched[kind].fetch_add(1, std::memory_order_relaxed);
	return true;
}

void CommandProcessor::FlushParticleBatch() {
	if (m_particle_batch.empty() || m_particle_flushing) {
		return;
	}
	m_particle_flushing = true;
	std::vector<RenderExecutor::NativeParticleDispatch> items;
	items.reserve(m_particle_batch.size());
	for (const auto& item: m_particle_batch) {
		items.push_back({item.table, item.groups});
	}
	m_particle_batch.clear();
	const int kind = m_particle_kind;
	g_particle_batches[kind].fetch_add(1, std::memory_order_relaxed);
	// The batch records its own barriers before and after: the guest sync flags stay for the next operation.
	const bool wait_flag    = std::exchange(m_wait_since_operation, false);
	const bool acquire_flag = std::exchange(m_acquire_since_operation, false);
	EmitHostCommand([this, kind, items = std::move(items)] {
		m_renderer.GetRenderExecutor().RunNativeParticles(CurrentBuffer(), kind, items);
	});
	m_wait_since_operation    = m_wait_since_operation || wait_flag;
	m_acquire_since_operation = m_acquire_since_operation || acquire_flag;
	m_particle_flushing       = false;
	static std::atomic<int64_t> last_log {0};
	const int64_t now = std::chrono::duration_cast<std::chrono::seconds>(
	                        std::chrono::steady_clock::now().time_since_epoch()).count();
	int64_t seen = last_log.load(std::memory_order_relaxed);
	if (now - seen >= 10 && last_log.compare_exchange_strong(seen, now)) {
		Log::WriteToConsoleAndLog(fmt::sprintf("[kyty-native] particle dispatches batched so far: reset %" PRIu64 " in %" PRIu64 ", bin %" PRIu64 " in %" PRIu64
		     ", scan %" PRIu64 " in %" PRIu64 ", scatter %" PRIu64 " in %" PRIu64 " batches\n",
		     g_particle_batched[0].load(), g_particle_batches[0].load(), g_particle_batched[1].load(),
		     g_particle_batches[1].load(), g_particle_batched[2].load(), g_particle_batches[2].load(),
		     g_particle_batched[3].load(), g_particle_batches[3].load()));
	}
}

void CommandProcessor::DispatchDirect(uint32_t thread_group_x, uint32_t thread_group_y,
                                      uint32_t thread_group_z, uint32_t mode) {
	if (SkipInMarkerSpan(1)) {
		return;
	}
	if (TryBatchParticleDispatch(thread_group_x, thread_group_y, thread_group_z)) {
		return;
	}
	if (SkipDispatch(GetShCtx().GetCs().cs_regs.data_addr, IsAsyncComputeQueue())) {
		return;
	}
	PsrBlasDispatch(GetShCtx().GetCs().cs_regs.data_addr);
	if (HleTlasDispatch(GetShCtx().GetCs().cs_regs.data_addr) ||
	    HleBlasDispatch(GetShCtx().GetCs().cs_regs.data_addr)) {
		return;
	}
	GuestTlasDispatch(GetShCtx().GetCs().cs_regs.data_addr);
	GetShCtx().SetCsWaveSize(Pm4::ComputeWaveSize(mode));
	auto operation     = MakeOperation(GpuOperationKind::DispatchDirect);
	operation.dispatch = {.thread_group_x = thread_group_x,
	                      .thread_group_y = thread_group_y,
	                      .thread_group_z = thread_group_z,
	                      .mode           = mode};
	Emit(std::move(operation));
	EmitPsrBlasBuilt();
}

void CommandProcessor::ExecuteDispatchDirect(const GpuOperation& operation, uint32_t thread_group_x,
                                             uint32_t thread_group_y, uint32_t thread_group_z,
                                             uint32_t mode) {
	NoteRecordedWork();

	m_renderer.GetRenderExecutor().DispatchDirect(CurrentBuffer(), thread_group_x,
	                                              thread_group_y, thread_group_z, mode,
	                                              IsAsyncComputeQueue());
}

void CommandProcessor::ProcessPssr(const Pssr::Request& request) {
	EXIT_NOT_IMPLEMENTED(IsAsyncComputeQueue());
	EmitHostCommand([this, request] {
		m_renderer.GetRenderExecutor().ProcessPssr(CurrentBuffer(), request);
	});
}

void CommandProcessor::DispatchIndirect(uint64_t args_addr, uint32_t mode) {
	if (SkipInMarkerSpan(1)) {
		return;
	}
	if (SkipDispatch(GetShCtx().GetCs().cs_regs.data_addr, IsAsyncComputeQueue())) {
		return;
	}
	PsrBlasDispatch(GetShCtx().GetCs().cs_regs.data_addr);
	if (HleTlasDispatch(GetShCtx().GetCs().cs_regs.data_addr) ||
	    HleBlasDispatch(GetShCtx().GetCs().cs_regs.data_addr)) {
		return;
	}
	GuestTlasDispatch(GetShCtx().GetCs().cs_regs.data_addr);
	EXIT_NOT_IMPLEMENTED(args_addr == 0 || (args_addr & 3u) != 0);
	GetShCtx().SetCsWaveSize(Pm4::ComputeWaveSize(mode));
	auto operation     = MakeOperation(GpuOperationKind::DispatchIndirect);
	operation.dispatch = {.mode = mode, .args_addr = args_addr};
	Emit(std::move(operation));
	EmitPsrBlasBuilt();
}

void CommandProcessor::ExecuteDispatchIndirect(const GpuOperation& operation) {
	const auto& dispatch = operation.dispatch;
	NoteRecordedWork();
	if ((dispatch.mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0) {
		m_renderer.GetRenderExecutor().DispatchIndirectThreads(CurrentBuffer(), dispatch.args_addr,
		                                                       dispatch.mode,
		                                                       IsAsyncComputeQueue());
		return;
	}
	m_renderer.GetRenderExecutor().DispatchIndirect(CurrentBuffer(),
	                                                dispatch.args_addr, dispatch.mode,
	                                                IsAsyncComputeQueue());
}

void CommandProcessor::DrawIndexAuto(DrawAutoArgs args) {
	if (SkipInMarkerSpan(0)) {
		return;
	}
	auto operation      = MakeOperation(GpuOperationKind::DrawAuto);
	operation.draw_auto = args;
	Emit(std::move(operation));
}

void CommandProcessor::ExecuteDrawAuto(const GpuOperation& operation, DrawAutoArgs args) {
	NoteRecordedWork();
	if (args.instance_count == 0) {
		if (const auto address = GpuInstanceAddress(operation); address != 0) {
			args.gpu_instance_address = address;
			args.instance_count       = 1;
		} else {
			args.instance_count = ResolveNumInstances(operation);
		}
	}
	m_renderer.GetRenderExecutor().DrawAuto(CurrentBuffer(), args);
}

void CommandProcessor::WaitFlipDone(const uint64_t* label) {
	EmitCallback([this, label] {
		GetScheduler().Flush();
		m_renderer.GetVideoOut().WaitFlipDone(label);
	});
}

void CommandProcessor::ReleaseMem(uint32_t data_sel, uint32_t interrupt_selector, void* address,
                                  uint64_t data, uint32_t interrupt_context_id,
                                  bool gl2_writeback) {
	if (graphics_debug_dump_enabled()) {
		LOGF("CommandProcessor::ReleaseMem()\n"
		     "\t data_sel           = %" PRIu32 "\n"
		     "\t interrupt_selector = %" PRIu32 "\n"
		     "\t address            = 0x%016" PRIx64 "\n"
		     "\t data               = 0x%016" PRIx64 "\n"
		     "\t interrupt_context  = 0x%08" PRIx32 "\n",
		     data_sel, interrupt_selector, reinterpret_cast<uint64_t>(address), data,
		     interrupt_context_id);
	}

	EXIT_NOT_IMPLEMENTED(interrupt_selector > 4);
	const bool interrupt = (interrupt_selector != 0 && interrupt_selector != 3);
	if (address == nullptr || interrupt_selector == 4 ||
	    (interrupt_selector == 1 && !IsAsyncComputeQueue())) {
		data_sel = 0;
	}
	if (gl2_writeback) {
		WriteBackImages();
	}
	if (data_sel == 0 && !interrupt) {
		return;
	}

	const uint64_t parse_ns = LabelLatencyEnabled() ? Common::SteadyNs() : 0;
	if (LabelTraceActive() && (data_sel == 1 || data_sel == 2)) {
		const auto  range = GetLabelTraceRange();
		const auto  vaddr = reinterpret_cast<uint64_t>(address);
		if (vaddr >= range.begin && vaddr < range.end) {
			std::fprintf(stderr, "[kyty-labeltrace] t=%lld addr=0x%llx value=0x%llx q%02x parse seq=%llu marker=%s\n",
			             static_cast<long long>(MonotonicNs()), static_cast<unsigned long long>(vaddr),
			             static_cast<unsigned long long>(data_sel == 1 ? static_cast<uint32_t>(data) : data),
			             static_cast<unsigned>(m_interrupt_event_id),
			             static_cast<unsigned long long>(m_pipeline != nullptr ? m_pipeline->NextSequence() : 0),
			             m_guest_markers.empty() ? "-" : m_guest_markers.back());
		}
	}
	// KYTY_CALLBACK_DRAIN_EXACT (v3): a label written at the end of a tick or after a GPU wait comes after the tick's host
	// copies anyway (a submit waits for them); one written at once drains them itself (ExecuteReleaseMem), because only
	// the drain orders the input snapshots (and their deferred protections) before the game can see the label
	const auto release_bytes = data_sel <= 3 || data_sel == 5 ? uint64_t {0} : UINT64_MAX;
	auto release_callback = [=, this] {
		if (parse_ns != 0) {
			NoteLabelLatency(m_interrupt_event_id, parse_ns, GetScheduler());
		}
		ExecuteReleaseMem(data_sel, interrupt, address, data, interrupt_context_id);
	};
	const auto sequence = release_bytes != UINT64_MAX
	                          ? EmitCallbackWriting(std::move(release_callback), reinterpret_cast<uint64_t>(address), release_bytes)
	                          : EmitCallback(std::move(release_callback));
	const auto destination = reinterpret_cast<uint64_t>(address);
	switch (data_sel) {
		case 1: {
			const auto value = static_cast<uint32_t>(data);
			NoteGuestWrite(sequence, destination, sizeof(value), &value);
			break;
		}
		case 2: NoteGuestWrite(sequence, destination, sizeof(data), &data); break;
		case 3: NoteGuestWrite(sequence, destination, sizeof(data)); break;
		case 5:
			NoteGuestWrite(sequence, destination,
			               uint64_t {static_cast<uint32_t>(data) >> 16u} * sizeof(uint32_t));
			break;
		default: break;
	}
}

#if defined(ANYPS5_KYTY)
bool CommandProcessor::LabelsAfterDumps() {
	static const bool enabled = [] {
		const char*            value = std::getenv("KYTY_LABELS_AFTER_DUMPS");
		const std::string_view text {value == nullptr ? "" : value};
		if (!text.empty() && text != "0" && text != "1") {
			EXIT("invalid KYTY_LABELS_AFTER_DUMPS: %s (0 or 1)\n", value);
		}
		return text != "0";
	}();
	return enabled;
}

namespace {
constexpr size_t LabelWaitBuckets = 8;
constexpr std::array<uint64_t, LabelWaitBuckets - 1> LabelWaitLimitsNs {100'000,   250'000,   500'000,  1'000'000,
                                                                       2'000'000, 4'000'000, 8'000'000};

struct LabelOrderStats {
	std::atomic<uint64_t> around {0};
	std::atomic<uint64_t> drains {0};
	std::atomic<uint64_t> drain_ns {0};
	std::atomic<int64_t>  last_line {0};
	std::atomic<uint64_t> deferred {0};
	std::atomic<uint64_t> immediate {0};
	std::atomic<uint64_t> covered {0};
	std::atomic<uint64_t> block_only {0};
	std::array<std::atomic<uint64_t>, static_cast<size_t>(InPlaceMemory::WriteKind::Count)> cover_kinds {};
	std::atomic<uint64_t> cover_same_tick {0};
	std::atomic<uint64_t> cover_exact {0};
	std::array<std::atomic<uint64_t>, LabelOrder::ReasonCount> reasons {};
	std::array<std::atomic<uint64_t>, LabelWaitBuckets>        waits {};
	std::array<std::atomic<uint64_t>, LabelWaitBuckets>        wait_ns {};
	std::mutex                                                 addresses_mutex;
	std::unordered_set<uint64_t>                               addresses;
	std::atomic<uint64_t> own_tick_block {0};
	std::atomic<uint64_t> own_tick_page {0};
	std::atomic<uint64_t> own_tick_copy {0};
	std::atomic<uint64_t> settles {0};
};
LabelOrderStats g_label_stats;

bool InPlaceLabelHeldBack(CommandScheduler&, uint64_t address, uint64_t size) {
	return InPlaceMemory::MeetsDeferredLabel(address, size);
}

void SettleInPlaceLabels(CommandScheduler& scheduler, uint64_t address, uint64_t size) {
	if (InPlaceLabelHeldBack(scheduler, address, size)) {
		const auto tick = scheduler.CurrentTick();
		scheduler.Wait(tick);
		scheduler.WaitPriorityOperations(tick);
		g_label_stats.settles.fetch_add(1, std::memory_order_relaxed);
	}
}

void NoteLabelAddress(uint64_t address) {
	std::lock_guard lock(g_label_stats.addresses_mutex);
	g_label_stats.addresses.insert(address);
}

void NoteLabelDrain(const LabelOrder::Facts& facts, uint64_t waited_ns, const InPlaceMemory::WriteCover& cover,
                    uint64_t tick) {
	auto& stats = g_label_stats;
	stats.reasons[static_cast<size_t>(LabelOrder::DrainReason(facts))].fetch_add(1, std::memory_order_relaxed);
	if (facts.in_place_bytes) {
		stats.covered.fetch_add(1, std::memory_order_relaxed);
		for (size_t kind = 0; kind < stats.cover_kinds.size(); kind++) {
			if ((cover.kinds >> kind & 1u) != 0) {
				stats.cover_kinds[kind].fetch_add(1, std::memory_order_relaxed);
			}
		}
		stats.cover_same_tick.fetch_add(cover.tick == tick ? 1 : 0, std::memory_order_relaxed);
		stats.cover_exact.fetch_add(cover.exact ? 1 : 0, std::memory_order_relaxed);
	} else if (facts.in_place_block) {
		stats.block_only.fetch_add(1, std::memory_order_relaxed);
	}
	const auto bucket = static_cast<size_t>(
	    std::upper_bound(LabelWaitLimitsNs.begin(), LabelWaitLimitsNs.end(), waited_ns) - LabelWaitLimitsNs.begin());
	stats.waits[bucket].fetch_add(1, std::memory_order_relaxed);
	stats.wait_ns[bucket].fetch_add(waited_ns, std::memory_order_relaxed);
}

int64_t LabelClockNs() {
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
	           std::chrono::steady_clock::now().time_since_epoch())
	    .count();
}
}

void CommandProcessor::LogLabelSummary() {
	auto&      stats = g_label_stats;
	const auto now   = LabelClockNs();
	auto       last  = stats.last_line.load(std::memory_order_relaxed);
	if (last == 0) {
		stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed);
		return;
	}
	if (now - last < 10'000'000'000 || !stats.last_line.compare_exchange_strong(last, now, std::memory_order_relaxed)) {
		return;
	}
	const auto take      = [](std::atomic<uint64_t>& value) { return value.exchange(0, std::memory_order_relaxed); };
	const auto around    = take(stats.around);
	const auto drains    = take(stats.drains);
	const auto drain_ns  = take(stats.drain_ns);
	const auto deferred  = take(stats.deferred);
	const auto immediate = take(stats.immediate);
	const auto covered   = take(stats.covered);
	const auto block     = take(stats.block_only);
	const auto same_tick = take(stats.cover_same_tick);
	const auto exact     = take(stats.cover_exact);
	std::array<uint64_t, static_cast<size_t>(InPlaceMemory::WriteKind::Count)> kinds {};
	for (size_t i = 0; i < kinds.size(); i++) {
		kinds[i] = take(stats.cover_kinds[i]);
	}
	const auto over      = InPlaceMemory::TakeGpuWritesOverPending();
	std::array<uint64_t, LabelOrder::ReasonCount> reasons {};
	std::array<uint64_t, LabelWaitBuckets>        waits {};
	std::array<double, LabelWaitBuckets>          wait_ms {};
	for (size_t i = 0; i < reasons.size(); i++) {
		reasons[i] = take(stats.reasons[i]);
	}
	for (size_t i = 0; i < waits.size(); i++) {
		waits[i]   = take(stats.waits[i]);
		wait_ms[i] = static_cast<double>(take(stats.wait_ns[i])) / 1e6;
	}
	size_t addresses = 0;
	{
		std::lock_guard lock(stats.addresses_mutex);
		addresses = stats.addresses.size();
		stats.addresses.clear();
	}
	const auto own_block      = take(stats.own_tick_block);
	const auto own_page       = take(stats.own_tick_page);
	const auto own_copy       = take(stats.own_tick_copy);
	const auto settles        = take(stats.settles);
	if (around + drains + own_block + own_page + own_copy == 0) {
		return;
	}
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-labels] summary of the last {:.0f} s: {} RELEASE_MEM labels on a page the GPU wrote elsewhere deferred "
	    "behind the pending labels; the execute thread drained the GPU {} times to keep a label in order ({:.3f} s)\n",
	    static_cast<double>(now - last) / 1e9, around, drains, static_cast<double>(drain_ns) / 1e9));
	const auto reason = [&reasons](LabelOrder::Reason id) { return reasons[static_cast<size_t>(id)]; };
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-label-drains] summary of the last {:.0f} s: {} RELEASE_MEM labels at {} addresses: {} deferred to the end "
	    "of a tick, {} written at once, {} written after a drain; drained because: {} not deferable, {} own bytes under an "
	    "in-place GPU write in flight, {} own bytes GPU-written in the cache, {} around writes off, {} no backing view, {} "
	    "only the 64 KiB block under an in-place GPU write in flight, {} on a GPU-written page with no label pending, {} "
	    "other; of the drained labels {} lie under an in-place GPU write in flight and {} only share its block; drain "
	    "waits under 0.1/0.25/0.5/1/2/4/8 ms and above: {} ({:.1f} ms, in the same order {:.1f}); {} in-place GPU writes "
	    "noted over a pending completion write; {} labels that only share the block of an in-place write and {} on a "
	    "GPU-written page with no label pending deferred to their own tick, {} drains before a later write or decision read "
	    "of the bytes of such a label\n",
	    static_cast<double>(now - last) / 1e9, deferred + immediate + drains, addresses, deferred, immediate, drains,
	    reason(LabelOrder::Reason::NotDeferable), reason(LabelOrder::Reason::InPlaceBytes),
	    reason(LabelOrder::Reason::CacheBytes), reason(LabelOrder::Reason::AroundOff),
	    reason(LabelOrder::Reason::NoBacking), reason(LabelOrder::Reason::InPlaceBlock),
	    reason(LabelOrder::Reason::NoLabelPending), reason(LabelOrder::Reason::Other), covered, block,
	    fmt::join(waits, "/"), static_cast<double>(drain_ns) / 1e6, fmt::join(wait_ms, "/"), over, own_block, own_page,
	    settles));
	const auto kind = [&kinds](InPlaceMemory::WriteKind id) { return kinds[static_cast<size_t>(id)]; };
	::Log::WriteToConsoleAndLog(fmt::format(
	    "[kyty-label-covers] summary of the last {:.0f} s: of {} drained labels under an in-place GPU write in flight, {} "
	    "lie under a WRITE_DATA copy, {} under a DMA_DATA fill or copy, {} under a buffer bound for writing, {} under a "
	    "texel buffer filled from an image (a label under several kinds counts in each); for {} the newest such write was "
	    "noted in the label's own tick, for {} in an earlier one; for {} a write covers exactly the label's bytes; "
	    "{} labels under WRITE_DATA or DMA_DATA copies only deferred to their own tick\n",
	    static_cast<double>(now - last) / 1e9, covered, kind(InPlaceMemory::WriteKind::WriteData),
	    kind(InPlaceMemory::WriteKind::DmaData), kind(InPlaceMemory::WriteKind::Binding),
	    kind(InPlaceMemory::WriteKind::TexelBuffer), same_tick, covered - same_tick, exact, own_copy));
}

bool CommandProcessor::LabelsAroundGpuWrites() {
	static const bool enabled = [] {
		const char*            value = std::getenv("KYTY_LABELS_AROUND_GPU_WRITES");
		const std::string_view text {value == nullptr ? "" : value};
		if (!text.empty() && text != "0" && text != "1") {
			EXIT("invalid KYTY_LABELS_AROUND_GPU_WRITES: %s (0 or 1)\n", value);
		}
		return text != "0";
	}();
	return enabled;
}

#endif
void CommandProcessor::ExecuteReleaseMem(uint32_t data_sel, bool interrupt, void* address,
                                         uint64_t data, uint32_t interrupt_context_id) {
	(void)CurrentBuffer().Handle();

	const auto write_label = [this, address](const void* value, uint64_t size) {
		const auto vaddr   = reinterpret_cast<uint64_t>(address);
		auto&      buffers = m_renderer.GetBufferCache();
		if (!GuestRange {vaddr, size}.Valid() || !buffers.IsRegionGpuModified(vaddr, size) ||
		    buffers.HasGpuDirtyBytes(vaddr, size) ||
		    !LibKernel::Memory::TryWriteBacking(vaddr, value, size)) {
			m_renderer.PrepareGpuWrite(address, size);
			std::memcpy(address, value, size);
			LibKernel::Memory::NoteEmulatorWrite(vaddr, size);
		}
	};
#if defined(ANYPS5_KYTY)
	const auto labels_pending = [this] {
		return (m_labels_after_dumps ? s_deferred_labels : m_deferred_labels)
		    .load(std::memory_order_acquire);
	};
#else
	const auto labels_pending = [this] { return m_deferred_labels.load(std::memory_order_acquire); };
#endif
	const bool at_completion = InPlaceMemory::Live();
#if defined(ANYPS5_KYTY)
	bool drained = false;
#endif
	if (data_sel != 0 &&
	    (at_completion || m_renderer.GetOcclusionQueries().HasPendingDumps() || labels_pending() != 0)) {
		const auto     vaddr = reinterpret_cast<uint64_t>(address);
		const uint64_t size  = data_sel == 1 ? sizeof(uint32_t) : sizeof(uint64_t);
		auto&          buffers   = m_renderer.GetBufferCache();
		const bool     deferable = data_sel <= 3 && GuestRange {vaddr, size}.Valid();
		const bool     gpu_page  = deferable && buffers.IsRegionGpuModified(vaddr, size);
		bool           plain     = deferable && !gpu_page;
#if defined(ANYPS5_KYTY)
		bool around = gpu_page && m_labels_around_gpu_writes && labels_pending() != 0 &&
		              !buffers.HasGpuDirtyBytes(vaddr, size) &&
		              LibKernel::Memory::FindBackingPointer(vaddr, size) != nullptr;
		LabelOrder::Facts         facts {.deferable = deferable};
		InPlaceMemory::WriteCover cover;
		if (deferable) {
			facts.around_enabled = m_labels_around_gpu_writes;
		}
		const auto gather = [&] {
			facts.tracked_page   = buffers.IsRegionTrackedGpuModified(vaddr, size);
			facts.tracked_bytes  = buffers.HasTrackedGpuDirtyBytes(vaddr, size);
			facts.in_place_block = buffers.InPlaceGpuWriteTick(vaddr, size) != 0;
			cover                = facts.in_place_block ? buffers.InPlaceGpuWriteCover(vaddr, size) : InPlaceMemory::WriteCover {};
			facts.in_place_bytes = cover.tick != 0;
			constexpr uint32_t Ordered = 1u << static_cast<uint32_t>(InPlaceMemory::WriteKind::WriteData) |
			                             1u << static_cast<uint32_t>(InPlaceMemory::WriteKind::DmaData);
			facts.in_place_ordered = facts.in_place_bytes && (cover.kinds & ~Ordered) == 0;
			facts.backing        = LibKernel::Memory::FindBackingPointer(vaddr, size) != nullptr;
			facts.label_pending  = labels_pending() != 0;
		};
		bool     gathered = false;
		uint64_t own_tick = 0;
		if (at_completion && gpu_page && !around) {
			gather();
			gathered         = true;
			const auto route = LabelOrder::AtCompletion(facts);
			if (route != LabelOrder::Route::Drain) {
				plain  = route == LabelOrder::Route::Defer;
				around = route == LabelOrder::Route::DeferAround;
				(facts.in_place_bytes ? g_label_stats.own_tick_copy : plain ? g_label_stats.own_tick_block : g_label_stats.own_tick_page)
				    .fetch_add(1, std::memory_order_relaxed);
				own_tick = InPlaceMemory::NoteDeferredLabel(vaddr, size);
			}
		}
#else
		const bool around = false;
#endif
		if (deferable && (plain || around)) {
			if (plain) {
				m_renderer.PrepareGpuWrite(address, size);
			}
#if defined(ANYPS5_KYTY)
			else {
				g_label_stats.around.fetch_add(1, std::memory_order_relaxed);
			}
#endif
			if (at_completion) {
				InPlaceMemory::NoteLabelAtCompletion();
			}
#if defined(ANYPS5_KYTY)
			g_label_stats.deferred.fetch_add(1, std::memory_order_relaxed);
			NoteLabelAddress(vaddr);
#endif
			m_deferred_labels.fetch_add(1, std::memory_order_relaxed);
#if defined(ANYPS5_KYTY)
			s_deferred_labels.fetch_add(1, std::memory_order_relaxed);
#endif
#if defined(ANYPS5_KYTY)
			auto write_deferred = [this, address, data, data_sel, own_tick] {
#else
			auto write_deferred = [this, address, data, data_sel] {
#endif
				if (data_sel == 1) {
					const auto value = static_cast<uint32_t>(data);
					m_renderer.WriteFromCompletion(address, &value, sizeof(value));
					TraceLabelWrite(reinterpret_cast<uint64_t>(address), value, m_interrupt_event_id, "completion");
				} else {
					const uint64_t value = data_sel == 3 ? Sync::ReadReferenceClock() : data;
					m_renderer.WriteFromCompletion(address, &value, sizeof(value));
					TraceLabelWrite(reinterpret_cast<uint64_t>(address), value, m_interrupt_event_id, "completion");
				}
#if defined(ANYPS5_KYTY)
				if (own_tick != 0) {
					InPlaceMemory::ForgetDeferredLabel(own_tick);
				}
#endif
				m_deferred_labels.fetch_sub(1, std::memory_order_release);
#if defined(ANYPS5_KYTY)
				s_deferred_labels.fetch_sub(1, std::memory_order_release);
#endif
			};
#if defined(ANYPS5_KYTY)
			// occlusion query dumps are graphics-lane work (KYTY_LANES: other lanes keep their own order)
			if (m_labels_after_dumps && !at_completion && CommandScheduler::CurrentLane() == 0) {
				GetScheduler().DeferPriorityOperationAfter(
				    std::max<uint64_t>(m_renderer.GetOcclusionQueries().LastPendingDumpTick(), TickStep),
				    std::move(write_deferred), vaddr, size);
			} else {
				GetScheduler().DeferPriorityOperation(std::move(write_deferred), vaddr, size);
			}
#else
			GetScheduler().DeferPriorityOperation(std::move(write_deferred), vaddr, size);
#endif
			if (interrupt) {
				DeferEopInterrupt(interrupt_context_id);
			}
			return;
		}
		if (labels_pending() != 0 || at_completion) {
			auto&      scheduler = GetScheduler();
			const auto tick      = scheduler.CurrentTick();
#if defined(ANYPS5_KYTY)
			if (deferable && !gathered) {
				gather();
			}
			const auto started = LabelClockNs();
#endif
			scheduler.Wait(tick);
			scheduler.WaitPriorityOperations(tick);
#if defined(ANYPS5_KYTY)
			const auto waited = static_cast<uint64_t>(LabelClockNs() - started);
			g_label_stats.drains.fetch_add(1, std::memory_order_relaxed);
			g_label_stats.drain_ns.fetch_add(waited, std::memory_order_relaxed);
			NoteLabelDrain(facts, waited, cover, tick);
			NoteLabelAddress(vaddr);
			drained = true;
#endif
		}
	}
#if defined(ANYPS5_KYTY)
	if (data_sel != 0 && data_sel != 5 && !drained) {
		g_label_stats.immediate.fetch_add(1, std::memory_order_relaxed);
		NoteLabelAddress(reinterpret_cast<uint64_t>(address));
	}
	const bool early_write = data_sel >= 1 && data_sel <= 3 && !drained;
#else
	const bool early_write = data_sel >= 1 && data_sel <= 3;
#endif
	if (early_write && CallbackDrainExactOn()) {
		DrainHostCopiesForEarlyWrite(GetScheduler());
	}
	switch (data_sel) {
		case 0: break;
		case 1: {
			const auto value = static_cast<uint32_t>(data);
			write_label(&value, sizeof(value));
			TraceLabelWrite(reinterpret_cast<uint64_t>(address), value, m_interrupt_event_id, "early");
			break;
		}
		case 3: data = Sync::ReadReferenceClock(); [[fallthrough]];
		case 2:
			write_label(&data, sizeof(data));
			TraceLabelWrite(reinterpret_cast<uint64_t>(address), data, m_interrupt_event_id, "early");
			break;
		case 5: {
			GetScheduler().Finish();
			const auto gds = static_cast<uint32_t>(data);
			Sync::ReadGds(*m_renderer.GetBufferCache().GetGdsBuffer(),
			              static_cast<uint32_t*>(address), gds & 0xffffu, gds >> 16u);
			break;
		}
		default: EXIT("unknown release_mem data selector: %" PRIu32 "\n", data_sel);
	}

	if (interrupt) {
		DeferEopInterrupt(interrupt_context_id);
	}
}

void CommandProcessor::WriteBackImages() {
	if (!m_renderer.GetTextureCache().StorageReadbackEnabled()) {
		return;
	}
	EmitCallback([this] {
		if (m_renderer.GetTextureCache().WriteBackImages()) {
			GetScheduler().Flush();
		}
	});
}

// yotei/debug-markers (libprosperopkg-80, 2026-11-25): an EOP interrupt is delivered when the command buffer holding its
// RELEASE_MEM completes on the GPU (a deferred host operation), i.e. after everything recorded into that buffer later.
// KYTY_INTERRUPT_TRACE=1 logs each interrupt's record -> delivery delay; KYTY_EOP_FLUSH=1 submits the command buffer
// right after an interrupt-bearing RELEASE_MEM, so the interrupt fires as soon as the GPU has done the work before it.
static bool InterruptTraceOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_INTERRUPT_TRACE");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}
static bool EopFlushOn() {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_EOP_FLUSH");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

void CommandProcessor::DeferEopInterrupt(uint32_t interrupt_context_id) {
	(void)CurrentBuffer().Handle();
	const int64_t recorded = InterruptTraceOn() ? MonotonicNs() : 0;
	GetScheduler().DeferHostOperation(
	    [&renderer = m_renderer, event_id = m_interrupt_event_id, interrupt_context_id, recorded] {
		    if (recorded != 0) {
			    const int64_t fired = MonotonicNs();
			    std::fprintf(stderr, "[kyty-irq] t=%lld q%x ctx %u recorded %lld delay %.3f ms\n",
			                 static_cast<long long>(fired), static_cast<unsigned>(event_id), interrupt_context_id,
			                 static_cast<long long>(recorded), static_cast<double>(fired - recorded) / 1e6);
		    }
		    renderer.TriggerInterrupt(event_id, interrupt_context_id);
	    },
	    true);
	if (EopFlushOn()) {
		GetScheduler().Flush();
	}
}

void CommandProcessor::TriggerEvent(uint32_t event_type, uint32_t event_index,
                                    uint64_t event_address) {
	if (graphics_debug_dump_enabled()) {
		LOGF("CommandProcessor::TriggerEvent()\n"
		     "\t event_type  = 0x%08" PRIx32 "\n"
		     "\t event_index = 0x%08" PRIx32 "\n"
		     "\t address     = 0x%016" PRIx64 "\n",
		     event_type, event_index, event_address);
	}

	// KYTY_FOLD_NOOP_EVENTS=1 (yotei/debug-markers): RDNA2 partial-flush and cache-flush events are GPU no-ops in
	// Kyty (ExecuteTriggerEvent ignores them), but each became a callback operation of its own. Instead mark the
	// next operation as guest sync, which keeps their ordering role (the pending dispatch barrier is flushed there).
	static const bool fold_noop_events = [] {
		const char* value = std::getenv("KYTY_FOLD_NOOP_EVENTS");
		return value != nullptr && value[0] == '1';
	}();
	if (fold_noop_events) {
		const bool cache_index = event_index == 0x00000000 || event_index == 0x00000007;
		switch (event_type) {
			case 0x00000007:
			case 0x0000000f:
			case 0x00000010: NoteAcquireMem(); return;
			case 0x00000016:
			case 0x00000031:
			case 0x0000002a:
			case 0x0000002c:
			case 0x0000002e:
				if (cache_index) {
					NoteAcquireMem();
					return;
				}
				break;
			default: break;
		}
	}
	const auto sequence = EmitCallback([this, event_type, event_index, event_address] {
		ExecuteTriggerEvent(event_type, event_index, event_address);
	});
	if (event_type == 0x00000039) {
		NoteGuestWrite(sequence, event_address, 16u * 2u * sizeof(uint64_t));
	}
}

void CommandProcessor::ExecuteTriggerEvent(uint32_t event_type, uint32_t event_index,
                                           uint64_t event_address) {
	const auto valid_cache_event_index = event_index == 0x00000000 || event_index == 0x00000007;
	switch (event_type) {
		case 0x00000007:
		case 0x0000000f:
		case 0x00000010: break;
		case 0x00000016:
		case 0x00000031:
		case 0x0000002a:
		case 0x0000002c:
		case 0x0000002e:
			if (!valid_cache_event_index) {
				EXIT("unknown event type: 0x%08" PRIx32 ", 0x%08" PRIx32 "\n", event_type,
				     event_index);
			}
			break;
		case 0x0000000d:
		case 0x0000000e:
		case 0x00000012:
		case 0x00000017:
		case 0x00000018:
		case 0x00000019:
		case 0x0000001a:
		case 0x0000001b:
		case 0x00000038:
		case 0x0000003a:
			LOGF("\t temporary: ignoring unsupported event_write type 0x%08" PRIx32
			     ", index 0x%08" PRIx32 "\n",
			     event_type, event_index);
			break;
		case 0x00000039: {
			if (event_index != 0x00000001 || event_address == 0 || (event_address & 0x7u) != 0) {
				EXIT("invalid occlusion-counter dump: index=0x%08" PRIx32 ", address=0x%016" PRIx64
				     "\n",
				     event_index, event_address);
			}
			auto& queries = m_renderer.GetOcclusionQueries();
			if (queries.Enabled()) {
				queries.Dump(GetScheduler(), event_address);
				break;
			}
			static std::once_flag warning_once;
			std::call_once(warning_once, [] {
				std::printf("Warning: game uses occlusion queries, which are treated as always "
				            "visible without --occlusion-queries; GPU usage may be higher and FPS "
				            "may be lower.\n");
			});

			constexpr uint64_t ready_bit    = 1ull << 63u;
			constexpr uint64_t counter_mask = ready_bit - 1u;
			auto*              results      = reinterpret_cast<volatile uint64_t*>(event_address);
			const auto         value        = ready_bit | m_synthetic_occlusion_counter;
			for (uint32_t db = 0; db < 16u; db++) {
				results[db * 2u] = value;
			}
			m_synthetic_occlusion_counter = (m_synthetic_occlusion_counter + 1u) & counter_mask;
			break;
		}
		default:
#if defined(ANYPS5_KYTY)
			if (Common::Fallback::Enabled()) {
				Common::HackNotice::Report("GPU event ignored: Kyty does not know the event type",
				                           "ExecuteTriggerEvent", 0, uint64_t {event_index} << 32u | event_type);
				break;
			}
#endif
			EXIT("unknown event type: 0x%08" PRIx32 ", 0x%08" PRIx32 "\n", event_type, event_index);
	}
}

void CommandProcessor::WriteLodStats(void* dst, uint32_t size, uint32_t control) {
	EmitCallback([this, dst, size, control] {
		m_renderer.GetLodStats().Report(reinterpret_cast<uint64_t>(dst), size, control);
	});
}

#if defined(ANYPS5_KYTY)
static void NoteAbFlip() {
	if (!Common::Ab::Configured()) return;
	for (const auto& line: Common::Ab::AtFlip()) ::Log::WriteToConsoleAndLog(line);
}

#endif
void CommandProcessor::Flip(int handle, int index, int flip_mode, int64_t flip_arg) {
	if (graphics_debug_dump_enabled()) {
		LOGF("CommandProcessor::Flip()\n");
	}

	EmitCallback([this, handle, index, flip_mode, flip_arg] {
		auto& command = CurrentBuffer();
		m_renderer.GetOcclusionQueries().OnFrame();
#if defined(ANYPS5_KYTY)
		m_renderer.NoteFlip();
#endif
		auto  request = Sync::PrepareVideoOutFlip(command, handle, index, flip_mode, flip_arg);
#if defined(ANYPS5_KYTY)
		GetScheduler().DeferFlipCompletion(
		    [&renderer = m_renderer, request] { renderer.GetVideoOut().CompleteFlip(request); });
#else
		GetScheduler().DeferHostOperation(
		    [&renderer = m_renderer, request] { renderer.GetVideoOut().CompleteFlip(request); },
		    true);
#endif
		GetScheduler().Flush();
#if defined(ANYPS5_KYTY)
		NoteAbFlip();
#endif
	});
}

void CommandProcessor::PrepareCpuFlip(uint64_t request_id) {
	if (g_current_processor != nullptr) {
		EXIT("invalid graphics-thread CPU flip preparation\n");
	}
	m_renderer.CollectHotPageWrites();
	EmitCallback([this, request_id] {
		struct ProcessorScope {
			explicit ProcessorScope(CommandProcessor& processor) {
				g_current_processor = &processor;
			}
			~ProcessorScope() { g_current_processor = nullptr; }
		};
		ProcessorScope processor_scope(*this);

#if defined(ANYPS5_KYTY)
		m_renderer.NoteFlip();
#endif
		m_renderer.GetVideoOut().PrepareFlip(request_id, CurrentBuffer());
#if defined(ANYPS5_KYTY)
		GetScheduler().DeferFlipCompletion(
		    [this, request_id] { m_renderer.GetVideoOut().CompleteFlip(request_id); });
#else
		GetScheduler().DeferHostOperation(
		    [this, request_id] { m_renderer.GetVideoOut().CompleteFlip(request_id); }, true);
#endif
		GetScheduler().Flush();
#if defined(ANYPS5_KYTY)
		NoteAbFlip();
#endif
	});
}

void GuestGpu::RunUrgentCommandsWhileWaiting() {
	if (g_executing_gpu != nullptr) {
		g_executing_gpu->RunUrgentCommands();
	}
}

bool GuestGpu::IsGpuThread() noexcept {
	return g_gpu_thread;
}

bool GuestGpu::IsCommandProcessorThread() noexcept {
	return g_cp_thread;
}

}
