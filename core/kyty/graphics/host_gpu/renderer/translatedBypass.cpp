#include "graphics/host_gpu/renderer/translatedBypass.h"

#include "common/assert.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/renderContext.h"

#include <atomic>

namespace Libs::Graphics {

namespace {
BypassHost              g_host;
std::atomic<bool>       g_host_set {false};
}

void SetBypassHost(const BypassHost& host) {
	g_host = host;
	g_host_set.store(host.take != nullptr && host.flush != nullptr, std::memory_order_release);
}

const BypassHost* GetBypassHost() noexcept {
	return g_host_set.load(std::memory_order_acquire) ? &g_host : nullptr;
}

void MarkGpuWritten(RenderContext& context, uint64_t vaddr, uint64_t size) {
	EXIT_IF(!GuestGpu::IsGpuThread());
	if (size == 0) return;
	context.GetBufferCache().NoteGpuWrites(vaddr, size);
}

}
