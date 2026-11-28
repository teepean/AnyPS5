#ifndef EMULATOR_COMMON_STAGEDELAY_H_
#define EMULATOR_COMMON_STAGEDELAY_H_

#include <chrono>
#include <cstdint>
#include <cstdlib>

namespace Common {

// Causal profiling (KYTY_DELAY_<STAGE>_NS=<ns>): each named pipeline stage spins that long per unit of work. A stage
// on the frame's critical path then costs fps in proportion; one off it doesn't.
enum class DelayStage { Parse, Resolve, Execute, Record };

inline uint64_t StageDelayNs(DelayStage stage) {
	static const uint64_t delays[4] = {
	    [] { const char* v = std::getenv("KYTY_DELAY_PARSE_NS"); return v != nullptr ? std::strtoull(v, nullptr, 10) : 0ull; }(),
	    [] { const char* v = std::getenv("KYTY_DELAY_RESOLVE_NS"); return v != nullptr ? std::strtoull(v, nullptr, 10) : 0ull; }(),
	    [] { const char* v = std::getenv("KYTY_DELAY_EXECUTE_NS"); return v != nullptr ? std::strtoull(v, nullptr, 10) : 0ull; }(),
	    [] { const char* v = std::getenv("KYTY_DELAY_RECORD_NS"); return v != nullptr ? std::strtoull(v, nullptr, 10) : 0ull; }(),
	};
	return delays[static_cast<int>(stage)];
}

inline void StageDelay(DelayStage stage, uint64_t units = 1) {
	const auto ns = StageDelayNs(stage);
	if (ns == 0) {
		return;
	}
	const auto until = std::chrono::steady_clock::now() + std::chrono::nanoseconds(ns * units);
	while (std::chrono::steady_clock::now() < until) {
	}
}

}

#endif
