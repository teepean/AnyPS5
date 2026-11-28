#pragma once

// yotei/debug-markers: native passes that replace the game's own GPU work inside one of its debug-marker spans
// (AGC push/pop marker packets). KYTY_NATIVE_PASSES="<marker>=<pass>;<marker>=<pass>;...": inside each named
// span the guest's draws and dispatches are dropped (like KYTY_SKIP_MARKERS; sync and state packets still run)
// and the native pass is recorded in their place when the span is popped. KYTY_SKIP_MARKERS_FILE gates both.

#include <cstddef>
#include <cstdint>

namespace Libs::Graphics::Native {

// Pass id for the text of a pushed marker (the marker's own name, not its path), or -1.
[[nodiscard]] int PassForMarker(const char* text, size_t max_bytes);

// Name of a configured pass ("probe", ...).
[[nodiscard]] const char* PassName(int pass);

// Bookkeeping for the periodic "[kyty-native]" log line.
void NoteRun(int pass, bool async_queue);

} // namespace Libs::Graphics::Native
