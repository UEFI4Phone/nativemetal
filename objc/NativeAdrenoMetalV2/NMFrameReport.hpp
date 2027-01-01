// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <atomic>
#include <pthread.h>
#include <notify.h>
#include <dispatch/dispatch.h>
#include <ctime>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>

namespace nm_frame_report {
using A = std::atomic<uint64_t>;
constexpr uint64_t sec = 1000000000, ms = 1000000;
inline uint64_t now() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

// Union of overlapping intervals. At a transition checkpoint the elapsed
// ticks iff depth was nonzero. Also checkpoint in-flight work at present.
// 10us ticks; both counters wrap at ~671s, much longer than a frame.
struct Meter {
    static constexpr uint64_t mask = (1ull << 26) - 1;
    A state{};
    uint64_t change(int delta, uint64_t when = 0) {
        uint64_t old = state.load();
        for (;;) {
            uint64_t t = ((when ? when : now()) / 10000) & mask;
            uint64_t depth = old >> 52, total = old & mask;
            if (depth) total = (total + ((t - (old >> 26)) & mask)) & mask;
            if ((depth == 4095 && delta > 0) || (!depth && delta < 0)) return total;
            if (state.compare_exchange_weak(old, ((depth + delta) << 52) | (t << 26) | total)) return total;
        }
    }
};
enum Kind { Build, GPU, Wait, Disk, Drawable, Callback, Pace, Encoder, N };
enum Field {
    Frames,
    Hitches,
    Worst,
    Pipeline,
    Busy,
    Blocked,
    Other,
    Compiles,
    CompileMs,
    Failures,
    Reads,
    ReadMs,
    DiskHitch,
    MaskLo,
    MaskHi,
    To20,
    To40,
    To60,
    To100,
    Over100,
    OverSecond,
    CpuHitch,
    DrawableHitch,
    CallbackHitch,
    PaceHitch,
    EncoderHitch,
    UnknownHitch,
    PaceCalls,
    EncoderWaits,
    InFlightHitch,
    CpuMissing,
    TargetW,
    TargetH,
    TargetFmt,
    TargetSamples,
    Passes,
    Draws,
    Dispatches,
    WinningDraws,
    LoadLo,
    LoadHi,
    StoreLo,
    StoreHi,
    WorkDropped,
    SampleFrame,
    Fields
};
struct Sample {
    uint32_t v[Fields]{};
};
static void raise(A &a, uint64_t x) {
    uint64_t v = a.load();
    while (x > v && !a.compare_exchange_weak(v, x)) {}
}
#include "NMFrameWork.hpp"
struct Stats {
    A writers{}, revision{};
    FrameWork unpresented{};
    struct Update {
        Stats &s;
        explicit Update(Stats &a) : s(a) { ++s.writers; }
        ~Update() {
            ++s.revision;
            --s.writers;
        }
    };
    Meter time[N];
    A counters[Fields]{}, unsupported{}, epoch{};
    std::atomic_flag writing = ATOMIC_FLAG_INIT;
    // Only the winning presenter accesses this ring. A simultaneous
    // presentation still counts as a frame but doesn't enter the average.
    uint64_t history[60]{}, sum = 0, last = 0, base[N]{}, generation = 0;
    unsigned used = 0, next = 0;
    uint64_t previousTid = 0, previousCpu = 0;
    void present(uint64_t when = 0, uint64_t tid = 0, uint64_t cpu = 0, const FrameWork *work = nullptr,
                 bool show = true) {
        uint64_t e = epoch.load();
        if (e & 1) return;
        Update update(*this);
        if (show) ++counters[Frames];
        if (writing.test_and_set()) {
            ++counters[WorkDropped];
            return;
        }
        if (e != generation) {
            unpresented = {};
            generation = e;
            last = 0;
            used = next = 0;
            sum = 0;
        }
        if (work) unpresented.add(*work);
        if (!show) {
            writing.clear();
            return;
        }
        const auto &w = unpresented;
        counters[TargetW] = w.width;
        counters[TargetH] = w.height;
        counters[TargetFmt] = w.fmt;
        counters[TargetSamples] = w.samples;
        counters[Passes] = w.passes;
        counters[Draws] = w.draws;
        counters[Dispatches] = w.dispatches;
        counters[WinningDraws] = w.weight;
        counters[LoadLo] = uint32_t(w.loads);
        counters[LoadHi] = w.loads >> 32;
        counters[StoreLo] = uint32_t(w.stores);
        counters[StoreHi] = w.stores >> 32;
        counters[SampleFrame] = counters[Frames].load();
        unpresented = {};
        uint64_t t = when ? when : now(), interval = t - last, span[N];
        if (!when) {
            if (pthread_threadid_np(nullptr, &tid)) tid = 0;
            cpu = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
        }
        const uint64_t delta = cpu - previousCpu;
        const bool valid = tid && previousTid == tid && previousCpu && delta <= interval + ms;
        previousTid = tid;
        previousCpu = cpu;
        for (unsigned i = 0; i < N; i++) {
            uint64_t value = time[i].change(0, when);
            span[i] = ((value - base[i]) & Meter::mask) * 10000;
            base[i] = value;
        }
        // A long foreground gap is not a hitch and never trains the rolling
        // window. Ignore the first present of a new foreground epoch.
        if (last && generation == e && t > last)
            ++counters[interval <= 20 * ms    ? To20
                       : interval <= 40 * ms  ? To40
                       : interval <= 60 * ms  ? To60
                       : interval <= 100 * ms ? To100
                       : interval <= sec      ? Over100
                                              : OverSecond];
        if (!last || interval > sec || e != generation) {
            used = next = 0;
            sum = 0;
        } else {
            if (used && interval > 50 * ms && interval * used > 2 * sum) {
                ++counters[Hitches];
                raise(counters[Worst], interval / ms);
                Field cause = span[Build] > interval / 2                               ? Pipeline
                              : span[GPU] > interval / 2                               ? Busy
                              : span[Wait] > interval / 2 || span[Disk] > interval / 2 ? Blocked
                                                                                       : Other;
                ++counters[cause];
                // Orthogonal breakdown of ALL hitches; keep the old taxonomy
                // untouched. Concurrent spans are not additive or causal.
                if (!valid) ++counters[CpuMissing];
                if (span[GPU] > interval / 2) ++counters[InFlightHitch];
                Field detail = UnknownHitch;
                unsigned hits = 0;
                auto note = [&](bool b, Field f) {
                    if (b) {
                        ++hits;
                        detail = f;
                    }
                };
                note(valid && delta > interval / 2, CpuHitch);
                note(span[Drawable] > interval / 2, DrawableHitch);
                note(span[Callback] > interval / 2, CallbackHitch);
                note(span[Pace] > interval / 2, PaceHitch);
                note(span[Encoder] > interval / 2, EncoderHitch);
                ++counters[hits == 1 ? detail : UnknownHitch];
                if (cause == Blocked && span[Disk] > interval / 2) ++counters[DiskHitch];
            }
            sum += interval - history[next];
            history[next] = interval;
            if (used < 60) ++used;
            next = (next + 1) % 60;
        }
        if (!used) std::fill_n(history, 60, 0);
        generation = e;
        last = t;
        writing.clear();
    }
    Sample copyFields() {
        Sample s;
        for (unsigned i = 0; i < Fields; i++) s.v[i] = uint32_t(std::min<uint64_t>(counters[i], UINT32_MAX));
        auto bits = unsupported.load();
        s.v[MaskLo] = uint32_t(bits);
        s.v[MaskHi] = uint32_t(bits >> 32);
        return s;
    }
    // Concurrent presenters update the frame count even when a sample is
    // skipped. Use a writer count and a completed generation, not odd/even
    // parity (two overlapping writers could masquerade as a stable pair).
    bool trySnapshot(Sample &out) {
        for (int attempt = 0; attempt < 4; attempt++) {
            auto before = revision.load();
            if (writers.load()) continue;
            Sample s = copyFields();
            if (!writers.load() && revision.load() == before) {
                out = s;
                return true;
            }
        }
        return false;
    }
    Sample snapshot() {
        Sample s{};
        trySnapshot(s);
        return s;
    }
};
// Fixed namespace. Odd/even header brackets a write. Each word carries the
// same random session + sequence to reject interleaved writers. No identity.
struct Channel {
    static constexpr unsigned words = Fields + 1;
    int tokens[words + 1]{};
    char name[64]{};
    unsigned opened = 0;
    uint32_t open(unsigned slot) {
        for (int i = words; i >= 0; --i) {
            snprintf(name, sizeof name, "org.unixnu.nm.frame.%u.%d", slot, i);
            uint32_t rc = notify_register_check(name, tokens + i);
            if (rc) return rc;
            ++opened;
        }
        return 0;
    }
    ~Channel() {
        while (opened) notify_cancel(tokens[words + 1 - opened--]);
    }
    static constexpr uint64_t version = 0x4381000000000000ull;
    bool send(uint32_t stamp, const Sample &s) {
        uint64_t h = version | (uint64_t(stamp) << 1);
        if (notify_set_state(tokens[0], h | 1)) return false;
        for (unsigned i = 0; i < words; i++)
            if (notify_set_state(tokens[i + 1],
                                 (uint64_t(stamp) << 32) | (i == Fields ? uint32_t(now() / sec) : s.v[i])))
                return false;
        return !notify_set_state(tokens[0], h) && !notify_post(name);
    }
};
constexpr unsigned pageCount = 23;
struct Record {
    uint32_t stamp = 0;
    uint64_t received = 0;
    Sample data{};
    void format(char *dst, unsigned page, uint64_t t) const {
        auto v = data.v;
        unsigned id = stamp >> 16;
        char status = t - received >= 5 * sec ? 'S' : 'L';
        // Hex, all pairs fit at UINT32_MAX. Never truncate a counter.
        static constexpr unsigned pairs[][2] = {{Frames, Hitches},
                                                {Pipeline, Busy},
                                                {Blocked, Other},
                                                {Compiles, CompileMs},
                                                {MaskHi, MaskLo},
                                                {Failures, Worst},
                                                {Reads, ReadMs},
                                                {DiskHitch, Hitches},
                                                {To20, To40},
                                                {To60, To100},
                                                {Over100, OverSecond},
                                                {CpuHitch, DrawableHitch},
                                                {CallbackHitch, PaceHitch},
                                                {EncoderHitch, UnknownHitch},
                                                {PaceCalls, EncoderWaits},
                                                {InFlightHitch, CpuMissing},
                                                {TargetW, TargetH},
                                                {TargetFmt, TargetSamples},
                                                {Passes, Draws},
                                                {Dispatches, WinningDraws},
                                                {LoadHi, LoadLo},
                                                {StoreHi, StoreLo},
                                                {SampleFrame, WorkDropped}};
        static_assert(sizeof pairs / sizeof pairs[0] == pageCount);
        if (page >= pageCount) {
            dst[0] = 0;
            return;
        }
        auto p = pairs[page];
        snprintf(dst, 32, "FR%c:%04X%c,%X,%X", "0123456789ABCDEFGHIJKLM"[page], id, status, v[p[0]], v[p[1]]);
    }
};
struct Reader : Record {
    Channel wire;
    bool poll(uint64_t t) {
        uint64_t h = 0, x = 0;
        if (wire.opened != Channel::words + 1 || notify_get_state(wire.tokens[0], &h) ||
            (h & 0xfffffffe00000001ull) != Channel::version)
            return false;
        uint32_t id = uint32_t(h >> 1);
        if (!(id >> 16) || !(id & 65535) || ((stamp >> 16) == (id >> 16) && id <= stamp)) return false;
        Sample s;
        for (unsigned i = 0; i < Channel::words; i++) {
            if (notify_get_state(wire.tokens[i + 1], &x) || (x >> 32) != id) return false;
            if (i < Fields)
                s.v[i] = uint32_t(x);
            else if (uint32_t(t / sec) - uint32_t(x) > 5)
                return false;
        }
        if (notify_get_state(wire.tokens[0], &x) || x != h) return false;
        auto v = s.v;
        if (uint64_t(v[To20]) + v[To40] + v[To60] + v[To100] + v[Over100] + v[OverSecond] >= v[Frames] ||
            v[SampleFrame] > v[Frames])
            return false;
        if (!v[Frames] || v[Hitches] > v[Frames] || v[Worst] > 1000 || (v[Hitches] ? v[Worst] < 50 : v[Worst] != 0) ||
            v[Hitches] != uint64_t(v[Pipeline]) + v[Busy] + v[Blocked] + v[Other] ||
            v[Hitches] != uint64_t(v[CpuHitch]) + v[DrawableHitch] + v[CallbackHitch] + v[PaceHitch] + v[EncoderHitch] +
                              v[UnknownHitch] ||
            v[InFlightHitch] > v[Hitches] || v[CpuMissing] > v[Hitches] || v[DiskHitch] > v[Blocked] ||
            v[CompileMs] > 3600000 || v[ReadMs] > 3600000 || (!v[Compiles] && v[CompileMs]) || (!v[Reads] && v[ReadMs]))
            return false;
        if ((stamp >> 16) == (id >> 16))
            for (unsigned i = 0; i < TargetW; i++)
                if (v[i] < data.v[i]) return false;
        stamp = id;
        received = t;
        data = s;
        return true;
    }
};
struct Receiver {
    Reader slots[4];
    // Keep up to eight sessions independently of their four transport slots.
    // A collision must not evict a program that stopped a moment ago.
    Record saved[8];
    Record pinned{}, pinnedWork{};
    void remember(const Record &r) {
        Record *free = nullptr;
        for (auto &s : saved) {
            if ((s.stamp >> 16) == (r.stamp >> 16)) {
                if (r.stamp > s.stamp) s = r;
                return;
            }
            if (!free && (!s.stamp || r.received > s.received + 305 * sec)) free = &s;
        }
        if (free) *free = r;
    }
    uint32_t error = 0;
    uint64_t next = 0;
    unsigned pos = 0;
    bool ever = false;
    Receiver() {
        int token = -1;
        const char *name = "org.unixnu.nm.frame.check";
        error = notify_register_check(name, &token);
        if (error) return;
        uint64_t r = arc4random(), x = 0;
        if (!(error = notify_set_state(token, r)) && !(error = notify_post(name)) &&
            !(error = notify_get_state(token, &x)) && x != r)
            error = 1001;
        notify_cancel(token);
        if (!error)
            for (unsigned i = 0; i < 4; i++)
                if ((error = slots[i].wire.open(i))) break;
    }
    void page(char *dst) {
        uint64_t t = now();
        if (error) {
            snprintf(dst, 32, "FRS:%u", error);
            return;
        }
        if (t >= next) {
            next = t + sec;
            for (auto &s : slots)
                if (s.poll(t)) {
                    remember(s);
                    ever = true;
                }
        }
        // Four blocks of 11 pages per program: the pages G to M of one sample first, then four of 0 to F. All of 0 to F
        // come from one sample too.
        static_assert(pageCount == 23);
        constexpr unsigned block = 7 + 4, span = 4 * block, cycle = 1 + 8 * span;
        for (unsigned i = 0; i < cycle; i++) {
            unsigned p = pos;
            pos = (pos + 1) % cycle;
            if (!p) {
                strcpy(dst, "FRS:ok");
                return;
            }
            if (!ever) {
                strcpy(dst, "FRN:0");
                pos = 0;
                return;
            }
            auto &s = saved[(p - 1) / span];
            const unsigned offset = (p - 1) % span;
            if (!s.received) {
                // Skip the entire empty slot rather than polling 44 times.
                pos = (pos + span - 1 - offset) % cycle;
                continue;
            }
            const unsigned part = offset % block;
            if (!offset) pinned = s;
            if (!part) pinnedWork = s;
            if (part < 7)
                pinnedWork.format(dst, 16 + part, t);
            else
                pinned.format(dst, 4 * (offset / block) + (part - 7), t);
            return;
        }
    }
};
}  // namespace nm_frame_report
