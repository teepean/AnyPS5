#include "graphics/host_gpu/renderer/laneRouting.h"

#include "common/assert.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace Libs::Graphics::LaneRouting {

namespace {

struct Routing {
	std::array<uint32_t, 256> lane_of_queue {};   // guest queue id -> lane (0 = graphics)
	uint32_t                  count = 1;
};

const Routing& Get() {
	static const Routing routing = [] {
		Routing     result;
		const char* text = std::getenv("KYTY_LANES");
		if (text == nullptr) {
			return result;
		}
		// lanes separated by ',', guest queues sharing a lane joined by '+', e.g. 0x51,0x20,0x52+0x53
		const char* at = text;
		while (*at != '\0') {
			if (result.count == MaxLanes) {
				EXIT("KYTY_LANES: at most %u lanes besides the graphics lane\n", MaxLanes - 1);
			}
			const auto lane = result.count++;
			for (;;) {
				char*      end   = nullptr;
				const auto value = std::strtoul(at, &end, 0);
				if (end == at || value < 0x20 || value > 0xff || (*end != ',' && *end != '+' && *end != '\0') ||
				    result.lane_of_queue[value] != 0) {
					EXIT("invalid KYTY_LANES: %s (guest queue ids >= 0x20, ',' between lanes, '+' within one)\n", text);
				}
				result.lane_of_queue[value] = lane;
				std::fprintf(stderr, "[kyty-lanes] guest queue 0x%02lx records into lane %u (a compute queue)\n", value,
				             lane);
				at = end;
				if (*at != '+') break;
				at++;
			}
			if (*at == ',') at++;
		}
		return result;
	}();
	return routing;
}

}

uint32_t LaneCount() {
	return Get().count;
}

void NoteUntracked(Untracked kind) noexcept {
	static std::array<std::atomic<uint64_t>, static_cast<size_t>(Untracked::Count)> counts {};
	static std::atomic<int64_t>                                                         last_log {0};
	counts[static_cast<size_t>(kind)].fetch_add(1, std::memory_order_relaxed);
	const auto now  = std::chrono::steady_clock::now().time_since_epoch().count();
	auto       last = last_log.load(std::memory_order_relaxed);
	if (now - last < 10'000'000'000ll || !last_log.compare_exchange_strong(last, now)) {
		return;
	}
	std::fprintf(stderr,
	             "[kyty-lanes] image use on compute lanes so far: images %llu, storage images %llu, image heap binds "
	             "%llu (each image waits for its last other-lane use)\n",
	             static_cast<unsigned long long>(counts[0].load()), static_cast<unsigned long long>(counts[1].load()),
	             static_cast<unsigned long long>(counts[2].load()));
}

uint32_t LaneOfQueue(uint32_t queue_id) {
	return queue_id < 256 ? Get().lane_of_queue[queue_id] : 0u;
}

}
