// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "NMFrameReport.hpp"
#ifndef NM_FRAME_REPORT
#define NM_FRAME_REPORT NM_BALDUR_IPAD_CAPS
#endif
namespace nm_frame_report {
static Stats stats;
static bool enabled() {
    if constexpr (!NM_FRAME_REPORT) return false;
    static bool yes = !getenv("NATIVE_METAL_DISABLE_FRAME_REPORT") && !getenv("NATIVE_METAL_DISABLE_APP_REPORT");
    return yes;
}
static bool app() {
    if (!enabled()) return false;
    static const bool yes = [] {
        const char *p = getprogname();
        return p && !nm_baldur_desktop(p) && !nm_baldur_icon_service(p) && !nm_baldur_snapshot_client(p) &&
               strcmp(p, "WindowServer") && [[NSBundle mainBundle].bundlePath hasSuffix:@".app"];
    }();
    return yes;
}
static bool board() {
    if (!enabled()) return false;
    static const bool yes = getprogname() && !strcmp(getprogname(), "backboardd");
    return yes;
}
static void page(char *dst) {
    static Receiver receiver;
    receiver.page(dst);
}
static thread_local unsigned building;
struct Scope {
    Kind kind;
    bool active;
    uint64_t start = 0;
    explicit Scope(Kind k, bool measure = true) : kind(k), active(measure && app()) {
        if (!active) return;
        if (k == Build && building++) return;
        if (k == Pace) ++stats.counters[PaceCalls];
        if (k == Encoder) ++stats.counters[EncoderWaits];
        if (k == Disk) {
            if (building) stats.time[Build].change(-1);
            start = now();
            ++stats.counters[Reads];
        }
        stats.time[k].change(1);
    }
    ~Scope() {
        if (!active || (kind == Build && --building)) return;
        stats.time[kind].change(-1);
        if (kind == Disk) {
            raise(stats.counters[ReadMs], (now() - start) / ms);
            if (building) stats.time[Build].change(1);
        }
    }
};
static void compiled(uint64_t ns) {
    if (app()) {
        ++stats.counters[Compiles];
        raise(stats.counters[CompileMs], ns / ms);
    }
}
static void negative(const char *name) {
    if (!app()) return;
    static const char *const selectors[] = {
#include "NMUnsupportedAnswers.inc"
    };
    static_assert(sizeof selectors / sizeof *selectors <= 64);
    unsigned i = 0;
    for (auto s : selectors) {
        if (!strcmp(name, s)) {
            stats.unsupported.fetch_or(1ull << i);
            return;
        }
        ++i;
    }
}
static void gpu(bool &tracking, bool start) {
    if (app() && tracking != start) {
        tracking = start;
        stats.time[GPU].change(start ? 1 : -1);
    }
}
// Only one outstanding job. A failed registration or set/post disables all
// future IPC in this process; no retries on the render queue.
static A due{};
static void publish() {
    static Channel wire;
    static uint32_t session = 1 + arc4random_uniform(65535), sequence = 0;
    uint64_t t = now();
    Sample stable{};
    if (!stats.trySnapshot(stable)) {
        due.store(t + sec);
        return;
    }
    if ((!sequence && wire.open(session % 4)) || sequence == 65535 || !wire.send((session << 16) | ++sequence, stable))
        return;
    due.store(t + sec);
}
static void present(const FrameWork &work, bool show) {
    static const bool init = [] {
        NSNotificationCenter *center = [NSNotificationCenter defaultCenter];
        [center addObserverForName:@"UIApplicationDidEnterBackgroundNotification"
                            object:nil
                             queue:nil
                        usingBlock:^(NSNotification *) { stats.epoch.fetch_or(1); }];
        [center addObserverForName:@"UIApplicationWillEnterForegroundNotification"
                            object:nil
                             queue:nil
                        usingBlock:^(NSNotification *) {
                            stats.epoch.fetch_add(2);
                            stats.epoch.fetch_and(~1ull);
                        }];
        return true;
    }();
    (void)init;
    stats.present(0, 0, 0, &work, show);
    if (!show) return;
    uint64_t d = due.load();
    if (!(stats.epoch.load() & 1) && now() >= d && due.compare_exchange_strong(d, UINT64_MAX))
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{ publish(); });
}
}  // namespace nm_frame_report
