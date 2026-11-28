#include "graphics/host_gpu/renderer/native/nativePasses.h"
#include "graphics/host_gpu/renderer/native/nativeCall.h"

#include "common/logging/log.h"
#include "graphics/host_gpu/renderer/render.h"

#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace Libs::Graphics::Native {
namespace {

// Implementations a marker can be mapped to.
enum class Kind : uint8_t {
	Drop,    // the guest work is dropped, nothing is recorded (same as KYTY_SKIP_MARKERS)
	Probe,   // records only a native no-op (end of the render pass): proves the plumbing
};

struct Entry {
	std::string marker;
	std::string pass;
	Kind        kind = Kind::Drop;
	std::atomic<uint64_t> runs {0};
	std::atomic<uint64_t> async_runs {0};
};

std::vector<Entry*>& Entries() {
	static std::vector<Entry*> entries = [] {
		std::vector<Entry*> list;
		const char*         value = std::getenv("KYTY_NATIVE_PASSES");
		if (value == nullptr) {
			return list;
		}
		const std::string all(value);
		size_t            start = 0;
		while (start <= all.size()) {
			size_t end = all.find(';', start);
			if (end == std::string::npos) {
				end = all.size();
			}
			const std::string item = all.substr(start, end - start);
			const size_t      equal = item.find('=');
			if (!item.empty()) {
				auto* entry   = new Entry;   // lives for the whole run
				entry->marker = equal == std::string::npos ? item : item.substr(0, equal);
				entry->pass   = equal == std::string::npos ? std::string("drop") : item.substr(equal + 1);
				if (entry->pass == "probe") {
					entry->kind = Kind::Probe;
				} else if (entry->pass != "drop") {
					Log::WriteToConsoleAndLog(fmt::sprintf("[kyty-native] unknown pass \"%s\" for marker \"%s\": the span is only dropped\n",
					     entry->pass.c_str(), entry->marker.c_str()));
					entry->pass = "drop";
				}
				Log::WriteToConsoleAndLog(fmt::sprintf("[kyty-native] marker \"%s\" -> native pass \"%s\"\n", entry->marker.c_str(), entry->pass.c_str()));
				list.push_back(entry);
			}
			start = end + 1;
		}
		return list;
	}();
	return entries;
}

void MaybeLog() {
	static std::atomic<int64_t> last {0};
	const int64_t now  = std::chrono::duration_cast<std::chrono::seconds>(
	                         std::chrono::steady_clock::now().time_since_epoch()).count();
	int64_t       seen = last.load(std::memory_order_relaxed);
	if (now - seen < 10 || !last.compare_exchange_strong(seen, now)) {
		return;
	}
	std::string line = "[kyty-native] runs so far:";
	for (const auto* entry: Entries()) {
		char text[160];
		std::snprintf(text, sizeof(text), " %s=%s %" PRIu64 " (async %" PRIu64 ");", entry->marker.c_str(),
		              entry->pass.c_str(), entry->runs.load(), entry->async_runs.load());
		line += text;
	}
	LOGF("%s\n", line.c_str());
}

} // namespace

int PassForMarker(const char* text, size_t max_bytes) {
	const auto& entries = Entries();
	if (entries.empty()) {
		return -1;
	}
	const size_t length = strnlen(text, max_bytes);
	for (size_t i = 0; i < entries.size(); i++) {
		if (entries[i]->marker.size() == length && std::memcmp(entries[i]->marker.data(), text, length) == 0) {
			return static_cast<int>(i);
		}
	}
	return -1;
}

const char* PassName(int pass) {
	const auto& entries = Entries();
	return pass >= 0 && static_cast<size_t>(pass) < entries.size() ? entries[pass]->pass.c_str() : "none";
}

void NoteRun(int pass, bool async_queue) {
	const auto& entries = Entries();
	if (pass < 0 || static_cast<size_t>(pass) >= entries.size()) {
		return;
	}
	entries[pass]->runs.fetch_add(1, std::memory_order_relaxed);
	if (async_queue) {
		entries[pass]->async_runs.fetch_add(1, std::memory_order_relaxed);
	}
	MaybeLog();
}

} // namespace Libs::Graphics::Native

namespace Libs::Graphics {

// Runs on the execute thread, in the guest operation order, where the replaced span ended.
void RenderExecutor::RunNativePass(CommandBuffer& buffer, int pass, bool async_compute) {
	Native::NoteRun(pass, async_compute);
	const char* name = Native::PassName(pass);
	if (std::strcmp(name, "probe") == 0) {
		// Native work is recorded outside the guest's render pass.
		buffer.EndRendering();
	}
}

} // namespace Libs::Graphics

namespace Libs::Graphics::Native {

bool ParseCall(const char* text, size_t max_bytes, Call* call) {
	static constexpr char Prefix[] = "#native:";
	const size_t length = strnlen(text, max_bytes);
	if (length <= sizeof(Prefix) - 1 || std::memcmp(text, Prefix, sizeof(Prefix) - 1) != 0) {
		return false;
	}
	size_t i = sizeof(Prefix) - 1;
	size_t n = 0;
	while (i < length && text[i] != ':' && n + 1 < sizeof(call->id)) {
		call->id[n++] = text[i++];
	}
	call->id[n] = '\0';
	if (n == 0 || i >= length || text[i] != ':') {
		return false;
	}
	i++;
	uint64_t value  = 0;
	size_t   digits = 0;
	for (; i < length && digits < 16; i++, digits++) {
		const char c = text[i];
		const int  d = (c >= '0' && c <= '9') ? c - '0' : (c >= 'a' && c <= 'f') ? c - 'a' + 10
		             : (c >= 'A' && c <= 'F') ? c - 'A' + 10 : -1;
		if (d < 0) {
			break;
		}
		value = (value << 4u) | static_cast<uint64_t>(d);
	}
	if (digits == 0) {
		return false;
	}
	call->payload = value;
	return true;
}

} // namespace Libs::Graphics::Native

namespace Libs::Graphics {

// "#native:<id>:<payload>" markers of the SR64 build (nativeCall.h), in guest operation order.
void RenderExecutor::RunNativeCall(CommandBuffer& buffer, const char* id, uint64_t payload, bool async_compute) {
	(void)async_compute;
	static std::atomic<uint64_t> calls {0};
	calls.fetch_add(1, std::memory_order_relaxed);
	if (std::strcmp(id, "particles") == 0) {
		RunNativeParticleCall(buffer, payload);
		return;
	}
	if (std::strcmp(id, "probe") == 0) {
		buffer.EndRendering();
		return;
	}
	static std::atomic<uint32_t> unknown {0};
	if (unknown.fetch_add(1, std::memory_order_relaxed) < 16) {
		Log::WriteToConsoleAndLog(fmt::sprintf("[kyty-native] unknown native call \"%s\" (payload 0x%016" PRIx64 "): ignored\n", id, payload));
	}
}

} // namespace Libs::Graphics
