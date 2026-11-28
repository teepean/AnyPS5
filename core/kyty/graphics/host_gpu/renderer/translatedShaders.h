#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TRANSLATEDSHADERS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TRANSLATEDSHADERS_H_

// sr64fa/native-cloth: compute programs translated ahead of time by SR64's static shader recompiler
// (SRW64-games/ps5-agc/shader-sr, gcn2glsl.py: one guest lane per host thread, guest memory through the BDA page
// table). KYTY_TRANSLATED_DIR=<dir> holds <name>.spv and <name>.code (the guest code it was translated from); a
// dispatch whose guest code matches a .code file byte for byte gets the translated SPIR-V, built with the pipeline
// layout of Kyty's own program, so every binding and memory preparation of Kyty's program stays as it is.
// KYTY_TRANSLATED_MODE=check (default): one dispatch in KYTY_TRANSLATED_CHECK_PERIOD (default 4) runs the translated
// program first, on the dispatch's inputs, then Kyty's program on the same inputs, and the outputs of both are
// compared (<dir>/compare.spv); the game keeps Kyty's results. =replace: the translated program runs instead.

#include "graphics/host_gpu/renderer/checkOutputs.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics {

class Buffer;
class CommandBuffer;
class RenderContext;
struct PreparedBindings;
struct ShaderComputeInputInfo;
namespace HW {
struct ComputeShaderInfo;
}

class TranslatedShaders: public std::enable_shared_from_this<TranslatedShaders> {
public:
	explicit TranslatedShaders(RenderContext& context);
	~TranslatedShaders();
	TranslatedShaders(const TranslatedShaders&)            = delete;
	TranslatedShaders& operator=(const TranslatedShaders&) = delete;

	[[nodiscard]] static bool Enabled();
	[[nodiscard]] static bool Replace();    // KYTY_TRANSLATED_MODE=replace or batch
	[[nodiscard]] static bool Batching();   // KYTY_TRANSLATED_MODE=batch

	// batch mode: consecutive dispatches of a translated program on one guest queue (no guest sync between them, as
	// every other operation and every submit flushes first) run as one dispatch; each guest dispatch keeps its user
	// data and workgroup ids through a table. Batch: after Kyty's preparation of the dispatch (instead of its own
	// dispatch); FlushBatch: records the batched dispatch.
	void Batch(const PipelineCache::Pipeline& pipeline, uint64_t hash, const HW::ComputeShaderInfo& cs,
	           uint32_t groups_x, uint32_t groups_y, uint32_t groups_z, uint32_t queue);
	void FlushBatch();
	void FlushBatchUnless(uint64_t code_address, uint32_t queue);
	// bypass (batch mode with KYTY_TRANSLATED_BYPASS set): a direct dispatch of a translated program that declares
	// its memory (<name>.bypass) is batched before any of Kyty's preparation of it (resolution, resources, bindings):
	// true when taken. The program is found by its code address once Kyty's path has identified it (Find). The
	// flush syncs the CPU-written memory the batch reads and marks the ranges it writes as GPU-written.
	[[nodiscard]] bool TryTake(const HW::ComputeShaderInfo& cs, uint32_t groups_x, uint32_t groups_y,
	                           uint32_t groups_z, uint32_t queue);
	// from the command processor (any operation but DispatchDirect) and the scheduler (before a submit)
	static bool OpenOnlyOtherQueues(const void* scheduler, uint32_t queue);
	static void FlushPending(const void* scheduler, uint32_t reason);

	// The translated pipeline for this program, nullptr when there is none (or it is still compiling).
	// batch mode: a translation that uses Kyty's images needs each dispatch's descriptor sets, so it runs unbatched
	[[nodiscard]] bool Batchable(uint64_t hash);
	// KYTY_TRANSLATED_DUMP for dispatches that do not go through Find (indirect dispatches)
	void DumpProgram(uint64_t hash, const HW::ComputeShaderInfo& cs, const ShaderModule* module = nullptr);
	[[nodiscard]] PipelineCache::Pipeline* Find(const PipelineCache::Pipeline& kyty, uint64_t hash,
	                                            const HW::ComputeShaderInfo& cs, const ShaderModule* module = nullptr);
	// The images and samplers of a program's specialisation as Kyty binds them (set 0: binding = descriptor kind,
	// element = descriptor_index; samplers: binding 51, element = sampler index); the key of the translation variant
	[[nodiscard]] static uint64_t ResourceKey(const ShaderModule& module);
	// Before Kyty's FindBuffers: the buffers of the dispatch become readable through the BDA page table.
	void PrepareMemory(const ShaderComputeInputInfo& input, uint64_t hash, const HW::ComputeShaderInfo& cs);
	// After Kyty's CommitBindings: the translated program's push constants (page table, fault buffer, user data).
	void Push(const CommandBuffer& buffer, const PipelineCache::Pipeline& pipeline, const HW::ComputeShaderInfo& cs);

	// check mode: record(5) = translated, AfterTranslated, record(6) = Kyty's program, AfterOriginal
	[[nodiscard]] bool Sample(const PipelineCache::Pipeline& kyty, uint64_t hash, const HW::ComputeShaderInfo& cs,
	                          const CommandBuffer& buffer, const ShaderModule* module = nullptr);
	void               Before(const PreparedBindings& bindings);
	void               AfterTranslated();
	void               AfterSecond();     // witness: the second translated run (record pass 7)
	void               AfterOriginal();
	[[nodiscard]] bool Witness() const noexcept { return m_witness; }

private:
	// scalar load chain of the program (shader-sr scalar_reach, <name>.reach): a pointer from user SGPRs (user)
	// or loaded from (parent node + offset); extent = bytes the program reads through it
	struct ReachNode {
		bool     user   = false;
		bool     vsharp = false;   // a V# at (parent + offset): s_buffer_loads read its whole range
		uint32_t a      = 0;
		uint32_t offset = 0;
		uint32_t extent = 0;
	};
	// <name>.bypass (shader-sr gcn2glsl.store_vsharps): the memory of a taken dispatch, which the host obtains as
	// Kyty's preparation of the dispatch would (read ranges synced, written ranges synced and marked GPU-written, at
	// take time, so the bookkeeping keeps the guest order). "write <sgpr> <o1> ... <on>" / "read ...": a V# the
	// program writes / reads through, over its whole range: p = the pointer in user SGPRs sgpr, sgpr + 1;
	// p = *(p + o) & (2^48 - 1) for o1 .. o(n-1); the V# is at p + on. "walker cloth <anchors in G1: 0|1>": the cloth
	// solver's exact ranges (TranslatedShaders::ClothMemory: its collider sets, and only the palette entries it
	// writes) instead of the chains. "sync full": also sync every CPU-modified cached buffer before the batch.
	struct Translation {
		std::string            name;
		std::vector<uint8_t>   code;
		std::vector<uint32_t>  spirv;
		std::vector<ReachNode> reach;
		bool                     bypass    = false;   // <name>.bypass exists
		bool                     sync_full = false;
		std::vector<std::vector<uint32_t>> writes;
		std::vector<std::vector<uint32_t>> reads;
		bool                               walker_cloth = false;
		bool                               walker_psfs  = false;
		bool                               anchors_g1   = false;
		// <name>.<resource key>.spv: a translation that uses Kyty's images, one per specialisation (ResourceKey)
		std::unordered_map<uint64_t, std::vector<uint32_t>> keyed_spirv;
	};
	enum class State { Unseen, None, Compiling, Ready, Failed };
	struct Variant {
		State                   state = State::Unseen;
		PipelineCache::Pipeline pipeline {};
	};
	struct Program {
		State                                         state       = State::Unseen;
		const Translation*                            translation = nullptr;
		std::unordered_map<uint64_t, Variant>          variants;   // by layout, or by resource key and layout
		std::unordered_set<uint64_t>                  missing;    // resource keys without a translation
		uint64_t                dispatches = 0;
		uint32_t                checks     = 0;
		uint32_t                pending    = 0;
		uint32_t                probed     = 0;
		uint32_t                started    = 0;
		uint32_t                witnessed  = 0;
		uint32_t                unsteady   = 0;
		uint32_t                clean      = 0;
		uint32_t                close      = 0;
		uint32_t                differing  = 0;
		std::string             refused;
	};
	struct BatchInstance {
		uint32_t user[16];
		uint32_t first_group;
		uint32_t groups[3];
		uint64_t scalars;
		uint32_t pad[2];
	};
	static_assert(sizeof(BatchInstance) == 96);
	struct ScalarRange {   // prelude.py ScalarRange
		uint64_t lo;
		uint64_t dev;
		uint32_t size;
		uint32_t pad0;
		uint64_t pad1;
	};
	static_assert(sizeof(ScalarRange) == 32);
	struct Pending {
		bool                     busy   = false;
		uint64_t                 hash   = 0;
		uint64_t                 dwords = 0;
		uint64_t                 index  = 0;
		bool                     witness = false;
		bool                     probe   = false;
		std::vector<std::pair<uint64_t, uint32_t>> snapshot;   // the probed dispatch's snapshot ranges
		std::vector<CheckOutput> outputs;
	};

	void     Load();
	void     LogMark(const Translation* translation, uint64_t base, uint64_t size);
	// the scalar snapshot of a dispatch (m_scalars, m_snapshot)
	void     Snapshot(const Translation* translation, const HW::ComputeShaderInfo& cs);
	// bypass: the guest memory a dispatch reads and writes (false: some of it could not be read on the CPU)
	[[nodiscard]] static bool ChainMemory(const Translation& translation, const HW::ComputeShaderInfo& cs,
	                                      std::vector<std::pair<uint64_t, uint64_t>>& reads,
	                                      std::vector<std::pair<uint64_t, uint64_t>>& writes);
	// statics: ranges of asset data (written once, when the asset loads): checked once per frame
	[[nodiscard]] static bool ClothMemory(const Translation& translation, const HW::ComputeShaderInfo& cs,
	                                      std::vector<std::pair<uint64_t, uint64_t>>& reads,
	                                      std::vector<std::pair<uint64_t, uint64_t>>& writes,
	                                      std::vector<std::pair<uint64_t, uint64_t>>& statics);
	[[nodiscard]] static bool ProxyFillMemory(const HW::ComputeShaderInfo& cs,
	                                          std::vector<std::pair<uint64_t, uint64_t>>& reads,
	                                          std::vector<std::pair<uint64_t, uint64_t>>& writes);
	void     Dump(uint64_t hash, const HW::ComputeShaderInfo& cs);
	void     DumpResources(uint64_t hash, const ShaderModule& module);
	bool     PrepareCheck();
	void     Reserve(uint64_t region);
	void     Finish(uint32_t slot);
	void     Refuse(uint64_t hash, const std::string& reason);
	uint32_t TakeSlot();

	RenderContext&                        m_context;
	std::mutex                            m_mutex;
	std::vector<Translation>              m_translations;
	std::unordered_map<uint64_t, Program> m_programs;
	std::vector<std::thread>              m_threads;
	// one compile worker, in the order programs are seen (the first layout of each program first), with a
	// pipeline cache shared by all translated pipelines (the layouts differ only in descriptor sets they don't use)
	struct CompileJob {
		uint64_t                     hash;
		vk::PipelineLayout           layout;
		const Translation*           translation;
		uint64_t                     variant;
		const std::vector<uint32_t>* spirv;
	};
	void Compile(const CompileJob& job);
	std::deque<CompileJob>                m_compile_queue;
	std::condition_variable               m_compile_wake;
	bool                                  m_compile_stop  = false;
	vk::PipelineCache                     m_driver_cache  = nullptr;
	void                                  CompileWorker();
	void                                  SaveDriverCache();   // called with m_mutex held
	std::unordered_set<uint64_t>          m_dumped;
	std::unordered_set<uint64_t>          m_dumped_resources;   // hash ^ resource key
	// check
	std::shared_ptr<Buffer>               m_scratch;
	uint64_t                              m_capacity = 0;
	std::unique_ptr<Buffer>               m_results;
	std::unique_ptr<Buffer>               m_counters;      // translated programs' counters (prelude.py)
	std::array<uint32_t, 4>               m_counters_seen {};
	std::array<Pending, 16>               m_pending {};
	std::vector<CheckOutput>              m_outputs;
	uint64_t                              m_region  = 0;
	uint64_t                              m_hash    = 0;
	uint32_t                              m_slot    = UINT32_MAX;
	bool                                  m_active  = false;
	bool                                  m_ready   = false;
	bool                                  m_refused_now = false;
	bool                                  m_witness     = false;
	uint64_t                              m_scalars     = 0;    // ScalarTable of the dispatch being prepared
	std::vector<std::pair<uint64_t, uint32_t>> m_snapshot;      // its ranges (for the probe log)
	bool                                  m_probe_next  = false;
	bool                                  m_probe_pending = false;
	// batch
	// open batches of the current sync-free span, one per program/layout/queue (the guest orders nothing between
	// dispatches without a sync, so batches of different programs may be recorded in any order)
	struct OpenBatch {
		std::vector<BatchInstance> instances;
		std::vector<uint32_t>      map;        // workgroup -> instance
		PipelineCache::Pipeline    pipeline {};
		uint64_t                   hash       = 0;
		uint32_t                   queue      = 0;
		uint32_t                   user_count = 0;
		uint32_t                   tgid_mask  = 0;
	};
	std::vector<OpenBatch>                m_open;
	// bypass: code address -> program found by Find (checked again when the shader map changes)
	struct ByAddress {
		uint64_t           generation  = 0;
		uint64_t           hash        = 0;
		const Translation* translation = nullptr;
	};
	std::unordered_map<uint64_t, ByAddress>    m_by_address;
	std::unordered_set<uint64_t>               m_batch_ranges;   // ranges the open batches' takes obtained
	// KYTY_TRANSLATED_BYPASS_UNION: written ranges marked once per batch: at a program's first take in a batch the
	// union its previous batch wrote, later only what that does not cover
	std::unordered_map<const Translation*, RangeSet> m_learned;          // per program: what its last batch wrote
	std::unordered_map<const Translation*, RangeSet> m_batch_learning;   // what this batch's takes write
	std::unordered_set<const Translation*>           m_batch_programs;
	RangeSet                                         m_batch_marked;
	std::vector<std::pair<uint64_t, uint64_t>> m_take_writes;     // of the dispatch being taken
	std::vector<std::pair<uint64_t, uint64_t>> m_take_reads;
	std::vector<std::pair<uint64_t, uint64_t>> m_take_statics;
	std::unordered_set<uint64_t>               m_static_checked;   // asset ranges checked in this frame
	uint64_t                                   m_static_frame = UINT64_MAX;
	uint64_t                                   m_obtained     = 0;   // ranges synced by takes
	std::array<uint64_t, 5>                    m_phase_ns {};        // take: find, walk, obtain, snapshot, batch
	struct TakeStats {
		uint64_t taken = 0, declined = 0, take_ns = 0, batches = 0, batched = 0;
		uint64_t walk_ns = 0, reads_ns = 0, marks_ns = 0;
		std::array<uint64_t, 4> decline_reasons {};   // walker: first read, range, record, other
	};
	std::unordered_map<const Translation*, TakeStats> m_take_stats;
	uint32_t                                          m_decline_reason = 0;   // set by the walkers
	uint64_t                                   m_reads_ns = 0, m_mark_ns = 0, m_marks = 0, m_marks_again = 0;
	uint64_t                                   m_mark_again_ns = 0;
	bool                                       m_bypass_sync  = false;   // a taken dispatch needs the full sync
	bool                                       m_bypass_open  = false;   // a taken dispatch is in the open batches
	uint64_t                                   m_taken        = 0;
	uint64_t                                   m_take_ns      = 0;
	uint64_t                                   m_sync_ns      = 0;
	uint64_t                                   m_full_syncs   = 0;
	uint64_t                                   m_declined     = 0;
	bool                                  m_batch_flushing   = false;
	uint64_t m_cross_queue_kept = 0;
	std::array<uint64_t, 4>               m_flush_reasons {};
	uint64_t                              m_snapshot_bytes = 0;
	uint64_t                              m_snapshot_dispatches = 0;
	uint64_t                              m_batched   = 0;
	uint64_t                              m_batches   = 0;
	vk::PipelineLayout                    m_compare_layout   = nullptr;
	vk::Pipeline                          m_compare_pipeline = nullptr;
	uint64_t                              m_checks = 0;
	uint64_t                              m_differ = 0;
};

}

#endif
