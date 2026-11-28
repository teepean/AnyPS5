#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGEHEAPPREDICTIONS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGEHEAPPREDICTIONS_H_

#include "common/threadSafety.h"
#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"

#include <algorithm>
#include <atomic>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_map>

#include <cstdlib>

namespace Libs::Graphics {

// KYTY_AHEAD_IMAGE_HEAP=1: the resolve thread prepares programs that take image heap slots with the last results
// Execute published, and Execute replays the heap requests and compares them (off by default)
[[nodiscard]] inline bool AheadImageHeapOn() noexcept {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_AHEAD_IMAGE_HEAP");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

// KYTY_E5_CEILING=1 (yotei/debug-markers, E5 ceiling measurement): with KYTY_AHEAD_IMAGE_HEAP=1, tables are predicted
// by (root, step, first, table) only -- address, size and count change every frame -- and Execute patches the slot
// buffer address and count into the flattened SRT instead of resolving again when only those differ
[[nodiscard]] inline bool E5CeilingOn() noexcept {
	static const bool on = [] {
		const char* value = std::getenv("KYTY_E5_CEILING");
		return value != nullptr && value[0] == '1';
	}();
	return on;
}

struct ImageHeapPredictionsTestAccess;

// yotei/debug-markers: restored from simnJS 6e83eb0d66^ for KYTY_AHEAD_IMAGE_HEAP=1 (opt-in)
class ImageHeapPredictions final {
public:
	using Request    = ShaderRecompiler::IR::ImageHeapRequest;
	using List       = ShaderRecompiler::IR::ImageHeapList;
	using View       = ShaderRecompiler::IR::ImageHeapView;
	using Prediction = ShaderRecompiler::IR::ImageHeapPrediction;

	static constexpr size_t MaxPublished = size_t {1} << 16u;

	void PublishTable(const Request& request, bool acquired, const View& view) {
		if (request.root == nullptr) return;
		if (!m_lock.try_lock()) return;
		auto& published = Entry(m_tables, KeyOf(request));
		if (RootsOn()) {
			// KYTY_AHEAD_HEAP_ROOTS=1: one prediction per (table, root); programs sharing a table keep their own
			auto entry = std::ranges::find_if(published.others, [&](const PublishedRoot& other) {
				return other.root == *request.root;
			});
			if (entry == published.others.end()) {
				if (published.others.size() >= (E5CeilingOn() ? MaxRootsE5 : MaxRoots)) published.others.erase(published.others.begin());
				published.others.push_back({.root = *request.root});
				entry = published.others.end() - 1;
			}
			Publish(entry->prediction, acquired, view);
			m_lock.unlock();
			return;
		}
		if (!(published.root == *request.root)) published.root = *request.root;
		Publish(published.prediction, acquired, view);
		m_lock.unlock();
	}

	void PublishList(const List& list, bool acquired, const View& view) {
		if (!m_lock.try_lock()) return;
		Publish(Entry(m_lists, ListKey {list.owner, list.resource}), acquired, view);
		m_lock.unlock();
	}

	// yotei/debug-markers: why predictions were missing (taken by [kyty-resolve])
	static inline std::atomic<uint64_t> s_lock_busy {0}, s_table_unknown {0}, s_list_unknown {0}, s_known {0};
	// yotei/debug-markers: execute-side replay outcomes of predicted acquisitions (exact; same kinds, other slots;
	// other kinds; acquired differs)
	static inline std::atomic<uint64_t> s_replay_exact {0}, s_replay_slots {0}, s_replay_kinds {0}, s_replay_acquired {0};
	// unknown tables whose key was published, but for another root (another program reading the same table)
	static inline std::atomic<uint64_t> s_table_root_mismatch {0};
	// E5 ceiling: replays whose slot address/count were patched; patches that found no flattened SRT triple
	static inline std::atomic<uint64_t> s_replay_patched {0}, s_replay_patch_missing {0};
	[[nodiscard]] static bool RootsOn() {
		static const bool on = [] {
			const char* value = std::getenv("KYTY_AHEAD_HEAP_ROOTS");
			return (value != nullptr && value[0] == '1') || E5CeilingOn();
		}();
		return on;
	}
	// KYTY_AHEAD_HEAP_SHAPE=1 (yotei/debug-markers): tables are keyed by their shape (size, step, first, count) without
	// the base address, which changes from frame to frame
	[[nodiscard]] static bool ShapeKeyOn() {
		static const bool on = [] {
			const char* value = std::getenv("KYTY_AHEAD_HEAP_SHAPE");
			return value != nullptr && value[0] == '1';
		}();
		return on;
	}

	[[nodiscard]] bool PredictTable(const Request& request, Prediction& prediction) {
		if (request.root == nullptr) return false;
		if (!m_lock.try_lock()) {
			s_lock_busy.fetch_add(1, std::memory_order_relaxed);
			return false;
		}
		const auto found   = m_tables.find(KeyOf(request));
		const bool present = found != m_tables.end();
		bool       known   = false;
		if (present && RootsOn()) {
			const auto entry = std::ranges::find_if(found->second.others, [&](const PublishedRoot& other) {
				return other.root == *request.root;
			});
			known = entry != found->second.others.end();
			if (known) prediction = entry->prediction;
		} else {
			known = present && found->second.root == *request.root;
			if (known) prediction = found->second.prediction;
		}
		m_lock.unlock();
		(known ? s_known : s_table_unknown).fetch_add(1, std::memory_order_relaxed);
		if (!known && present) s_table_root_mismatch.fetch_add(1, std::memory_order_relaxed);
		return known;
	}

	[[nodiscard]] bool PredictList(const List& list, Prediction& prediction) {
		if (list.root == nullptr) return false;
		if (!m_lock.try_lock()) {
			s_lock_busy.fetch_add(1, std::memory_order_relaxed);
			return false;
		}
		const auto found = m_lists.find({list.owner, list.resource});
		const bool known = found != m_lists.end() && found->second.acquired;
		(known ? s_known : s_list_unknown).fetch_add(1, std::memory_order_relaxed);
		if (known) {
			prediction            = found->second;
			prediction.slot_count = static_cast<uint32_t>(list.values.size() + 1u);
		}
		m_lock.unlock();
		return known;
	}

private:
	friend struct ImageHeapPredictionsTestAccess;

	class KYTY_CAPABILITY("try lock") TryLock {
	public:
		[[nodiscard]] bool try_lock() noexcept KYTY_TRY_ACQUIRE(true) KYTY_NO_THREAD_SAFETY_ANALYSIS {
			return !m_flag.test(std::memory_order_relaxed) && !m_flag.test_and_set(std::memory_order_acquire);
		}
		void unlock() noexcept KYTY_RELEASE() KYTY_NO_THREAD_SAFETY_ANALYSIS { m_flag.clear(std::memory_order_release); }

	private:
		std::atomic_flag m_flag;
	};

	struct TableKey {
		uint64_t base  = 0;
		uint64_t size  = 0;
		uint64_t step  = 0;
		uint64_t first = 0;
		uint64_t count = 0;
		bool     table = false;
		bool     operator==(const TableKey&) const = default;
	};
	struct TableKeyHash {
		size_t operator()(const TableKey& key) const noexcept {
			return std::hash<uint64_t> {}(key.base ^ (key.first * 0x9e3779b97f4a7c15ull) ^ (key.step << 17u) ^
			                              (key.size << 29u) ^ key.count) ^
			       size_t {key.table};
		}
	};
	struct ListKey {
		const void* owner    = nullptr;
		uint32_t    resource = 0;
		bool        operator==(const ListKey&) const = default;
	};
	struct ListKeyHash {
		size_t operator()(const ListKey& key) const noexcept {
			return std::hash<const void*> {}(key.owner) ^ (size_t {key.resource} * 0x9e3779b97f4a7c15ull);
		}
	};
	struct PublishedRoot {
		ShaderRecompiler::IR::ImageResource root;
		Prediction                          prediction;
	};
	static constexpr size_t MaxRoots = 8;
	static constexpr size_t MaxRootsE5 = 256;
	struct PublishedTable {
		ShaderRecompiler::IR::ImageResource root;
		Prediction                          prediction;
		std::vector<PublishedRoot>          others;   // KYTY_AHEAD_HEAP_ROOTS=1
	};

	[[nodiscard]] static TableKey KeyOf(const Request& request) {
		const bool e5 = E5CeilingOn();
		return {.base  = ShapeKeyOn() || e5 ? 0 : request.base,
		        .size  = e5 ? 0 : request.size,
		        .step  = request.step,
		        .first = request.first,
		        .count = e5 ? 0 : request.count,
		        .table = request.table};
	}

	template <typename Map>
	static typename Map::mapped_type& Entry(Map& map, const typename Map::key_type& key) {
		if (map.size() >= MaxPublished && !map.contains(key)) map.clear();
		return map[key];
	}

	static void Publish(Prediction& published, bool acquired, const View& view) {
		published.acquired   = acquired;
		published.slots      = acquired ? view.slots : 0;
		published.slot_count = acquired ? view.slot_count : 0;
		if (!acquired) {
			published.kinds.clear();
		} else if (!std::ranges::equal(published.kinds, view.kinds)) {
			published.kinds.assign(view.kinds.begin(), view.kinds.end());
		}
	}

	TryLock                                                    m_lock;
	std::unordered_map<TableKey, PublishedTable, TableKeyHash> m_tables KYTY_GUARDED_BY(m_lock);
	std::unordered_map<ListKey, Prediction, ListKeyHash>       m_lists KYTY_GUARDED_BY(m_lock);
};

}

#endif
