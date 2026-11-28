#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_LANEROUTING_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_LANEROUTING_H_

#include <cstdint>

namespace Libs::Graphics::LaneRouting {

// KYTY_LANES=<lanes, comma separated; each: guest queue ids joined by '+', decimal or 0x hex> (async overlap): the
// listed asynchronous compute queues of the guest (interrupt event id >= 0x20, e.g. 0x51 for Yotei's cloth) record
// into scheduler lanes on queues of the compute family (one Vulkan queue per lane, at most 7), so they run next to the
// graphics queue as on the PS5 (see CommandScheduler). E.g. 0x51,0x20,0x52+0x53. Unset or empty: one lane, as before.
[[nodiscard]] uint32_t LaneCount();
// the lane of a guest queue: 0 (graphics) unless KYTY_LANES routes it
[[nodiscard]] uint32_t LaneOfQueue(uint32_t queue_id);

// diagnostics: image use on lanes other than 0 (cross-lane order per image: Image::UseOnLane); counted per kind and
// logged as [kyty-lanes] every 10 s
enum class Untracked : uint32_t { Image, StorageImage, ImageHeap, Count };
void NoteUntracked(Untracked kind) noexcept;

}

#endif
