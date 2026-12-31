// SPDX-License-Identifier: BSD-2-Clause-Patent
// No waits while holding queue, device or shadow locks. Snapshot the dependency
// at FIFO admission, never at wait time (the latter may include later work).
namespace nm_readback_wait {
static std::atomic<uint64_t> requests{0}, sleeps{0}, peakUs{0}, timeouts{0};
static bool enabled() {
    static const bool yes = [] {
        return !nm_v2_is_desktop_process() && !getenv("NATIVE_METAL_DISABLE_READBACK_WAIT");
    }();
    return yes;
}
static void wait(NMV2CommandBuffer *writer) {
    requests.fetch_add(1, std::memory_order_relaxed);
    [writer->_waitCond lock];
    if (!writer->_completionStatePublished) {
        const double start = nm_v2_uptime_sec();
        NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:2.0];
        ++writer->_waitCondWaiters;
        sleeps.fetch_add(1, std::memory_order_relaxed);
        while (!writer->_completionStatePublished) {
            if (![writer->_waitCond waitUntilDate:deadline]) {
                if (!writer->_completionStatePublished) timeouts.fetch_add(1, std::memory_order_relaxed);
                break;
            }
        }
        --writer->_waitCondWaiters;
        const uint64_t dt = uint64_t((nm_v2_uptime_sec() - start) * 1e6);
        uint64_t prev = peakUs.load(std::memory_order_relaxed);
        while (dt > prev && !peakUs.compare_exchange_weak(prev, dt, std::memory_order_relaxed)) {}
    }
    [writer->_waitCond unlock];
}
}  // namespace nm_readback_wait
