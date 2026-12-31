// SPDX-License-Identifier: BSD-2-Clause-Patent AND MIT
// A840 workload hints adapted from GuangYiDing/NativeMetal opd2515 cb9fc5f,
// cpp/pm4-a8xx/{src/emitter_a8xx.cpp,tests/a8xx_perf_rules_test.cpp}.
// Copyright (c) 2026, UniXNU contributors. Copyright (c) mzakamin-hub and contributors.
// See NOTICE.opd2515. Only policies; no register, descriptor or emitter code imported.
// Included in emitter.cpp after pixel_format_bpp, inside nm::pm4's anonymous namespace.
namespace pass_shadow {
inline bool enabled() {
    static const bool on = [] {
        const char *v = std::getenv("NATIVE_METAL_DISABLE_PASS_SHADOW");
        return !(v && v[0] == '1');
    }();
    return on;
}
inline void add(uint64_t &sum, uint64_t value) {
    sum = value > UINT64_MAX - sum ? UINT64_MAX : sum + value;
}
inline uint64_t direct_triangles(const NmCommandRecord &cmd) {
    const bool indexed = cmd.opcode == NM_CMD_DRAW_INDEXED_PRIMITIVES;
    if (!indexed && cmd.opcode != NM_CMD_DRAW_PRIMITIVES) return 0;
    const uint32_t prim = uint32_t(cmd.inline_args[indexed ? 1 : 0]);
    const uint32_t count = indexed ? uint32_t(cmd.inline_args[2]) : uint32_t(cmd.inline_args[1] >> 32);
    const uint32_t copies = uint32_t(cmd.inline_args[2] >> (indexed ? 32 : 0));
    if (prim == NM_PRIM_TRIANGLE_LIST) return uint64_t(count / 3) * copies;
    if (prim == NM_PRIM_TRIANGLE_STRIP || prim == NM_PRIM_TRIANGLE_FAN)
        return count > 2 ? uint64_t(count - 2) * copies : 0;
    return 0;
}

inline void classify(NmShadowPass &r, bool fixed) {
    auto hint = [&](NmShadowHint h, NmShadowReason why) { r.hint = h; r.reason = why; };
    // Recommendations are for later comparison, never proof of HW eligibility.
    // Give hazards priority over cost. Apply no changes to the actual planner.
    if (fixed) return hint(NM_SH_KEEP, NM_SH_FIXED_CLIENT);
    if (r.fb_mask || r.fb_barriers || (r.flags & NM_SH_RASTER_ORDER))
        return hint(NM_SH_KEEP, NM_SH_FEEDBACK);
    if (r.flags & (NM_SH_GENERAL_BARRIER | NM_SH_UNSAFE_REPLAY | NM_SH_INDIRECT))
        return hint(NM_SH_KEEP, NM_SH_ORDERING);
    if (!r.active || r.layers != 1 || (r.flags & (NM_SH_EMPTY | NM_SH_UNKNOWN_BYTES | NM_SH_OVERFLOW | NM_SH_EXACT_BLIT)))
        return hint(NM_SH_KEEP, NM_SH_UNSUPPORTED);
    if (r.unbacked || r.samples > 1 || r.resolve)
        return hint(NM_SH_GMEM, NM_SH_TILED_ONLY);

    const uint64_t area = uint64_t(r.width) * r.height;
    if (r.flags & NM_SH_SCISSOR) {
        if (!(r.flags & NM_SH_KNOWN_BOX)) return hint(NM_SH_KEEP, NM_SH_UNSUPPORTED);
        const uint64_t box = uint64_t(r.x1 - r.x0) * (r.y1 - r.y0);
        if (box < area) {
            if (!r.clear && !(r.store & ~r.load))
                return hint(NM_SH_GMEM_CLIPPED, NM_SH_PARTIAL_UI);
            return hint(NM_SH_KEEP, NM_SH_PARTIAL_UI);
        }
    }
    if ((r.active & 0x100) && r.colors && r.draws >= 32 && area > 512u * 512u && r.triangles)
        return hint((r.tiles ? r.active_tiles : r.min_tiles) > 1 ? NM_SH_GMEM_VSC_LRZ : NM_SH_GMEM_LRZ,
                    NM_SH_DEPTH_SCENE);
    if (r.transient) return hint(NM_SH_GMEM, NM_SH_TRANSIENT);
    if (!r.colors) return hint(NM_SH_KEEP, NM_SH_NO_PREFERENCE);
    if (r.ubwc == r.active && !(r.active & 0x300) && !(r.flags & NM_SH_SCISSOR))
        return hint(NM_SH_DIRECT, NM_SH_COMPRESSED);
    if (r.draws < 5 && area <= 512u * 512u && !(r.flags & NM_SH_SCISSOR))
        return hint(NM_SH_DIRECT, NM_SH_SMALL);
    if (!(r.active & 0x300) && r.colors == 1 && r.draws <= 2 &&
        r.triangles && r.triangles <= 2 && area > 512u * 512u)
        return hint(NM_SH_DIRECT, NM_SH_POST_CANDIDATE);
    hint(NM_SH_KEEP, NM_SH_NO_PREFERENCE);
}

inline void attachment(NmShadowPass &r, uint32_t &cpp_sum, const NmRenderPassAttachmentDesc &a,
                       uint32_t index, uint32_t load, uint32_t store) {
    const uint16_t bit = uint16_t(1u << index);
    r.active |= bit;
    r.formats[index] = a.pixel_format;
    if (index < 8) ++r.colors;
    if (load == NM_LOAD_ACTION_LOAD) r.load |= bit;
    if (load == NM_LOAD_ACTION_CLEAR) r.clear |= bit;
    if (store == NM_STORE_ACTION_STORE || store == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE)
        r.store |= bit;
    if (store == NM_STORE_ACTION_MULTISAMPLE_RESOLVE || store == NM_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE)
        r.resolve |= bit;
    if (!((r.load | r.store) & bit)) r.transient |= bit;
    if (!a.va) r.unbacked |= bit; // Physical, not MTLStorageMode: backed emulations may also be transient.
    if (a.layout == NM_LAYOUT_UBWC_4) r.ubwc |= bit;
    if (a.layout == NM_LAYOUT_TILED_6_3) r.tiled |= bit;
    if (a.layout == NM_LAYOUT_LINEAR || a.layout == NM_LAYOUT_SCANOUT_LINEAR) r.linear |= bit;
    const uint32_t cpp = index == 9 ? 1 : a.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8
        ? 4 : pixel_format_bpp(a.pixel_format);
    if (!cpp) r.flags |= NM_SH_UNKNOWN_BYTES;
    cpp_sum += cpp;
    const uint64_t transfers = (uint64_t(bool(r.load & bit)) + bool(r.store & bit)) * r.samples + bool(r.resolve & bit);
    uint64_t bytes = uint64_t(r.width) * r.height;
    if (__builtin_mul_overflow(bytes, uint64_t(r.layers) * cpp, &bytes) ||
        __builtin_mul_overflow(bytes, transfers, &bytes) ||
        __builtin_add_overflow(r.logical_bytes, bytes, &r.logical_bytes)) {
        r.logical_bytes = UINT64_MAX;
        r.flags |= NM_SH_OVERFLOW;
    }
}

template <typename Facts>
inline NmShadowPass describe(const NmRenderPassBeginPayload &rp, const NmRenderPassAttachmentDesc *sep,
                             const Facts &f, bool raster_order, bool exact_blit, bool unsafe, bool fixed,
                             uint32_t route, bool vsc_buffer, bool gmem, uint32_t sources,
                             uint32_t tiles, uint32_t active_tiles) {
    NmShadowPass r{};
    r.width = rp.render_width;
    r.height = rp.render_height;
    r.layers = std::max(1u, rp.reserved);
    r.samples = std::max(1u, rp.sample_count);
    r.draws = f.draws;
    r.triangles = f.triangles;
    r.fb_mask = f.fb_mask;
    r.fb_barriers = f.fb_barriers;
    r.route = uint8_t(route);
    r.actual = gmem ? NM_RENDER_MODE_GMEM : NM_RENDER_MODE_SYSMEM;
    r.source_passes = sources;
    r.tiles = tiles;
    r.active_tiles = active_tiles;
    if (sources > 1) r.flags |= NM_SH_FUSED;
    if (raster_order) r.flags |= NM_SH_RASTER_ORDER;
    if (f.general_barrier) r.flags |= NM_SH_GENERAL_BARRIER;
    if (unsafe || f.unsafe_multitile_gmem) r.flags |= NM_SH_UNSAFE_REPLAY;
    if (exact_blit) r.flags |= NM_SH_EXACT_BLIT;
    if (!vsc_buffer) r.flags |= NM_SH_NO_VSC_BUFFER;
    if (f.indirect) r.flags |= NM_SH_INDIRECT;
    if (f.indexed) r.flags |= NM_SH_INDEXED;
    if (f.triangles == UINT64_MAX) r.flags |= NM_SH_OVERFLOW;
    if (!r.draws) r.flags |= NM_SH_EMPTY;
    if (f.scissor) r.flags |= NM_SH_SCISSOR;
    if (r.draws && !f.scissor) {
        r.x1 = r.width;
        r.y1 = r.height;
        r.flags |= NM_SH_KNOWN_BOX;
    } else if (f.sc_clip_ok && f.sc_ux1 > f.sc_ux0 && f.sc_uy1 > f.sc_uy0) {
        r.x0 = f.sc_ux0;
        r.y0 = f.sc_uy0;
        r.x1 = f.sc_ux1;
        r.y1 = f.sc_uy1;
        r.flags |= NM_SH_KNOWN_BOX;
    }
    uint32_t cpp_sum = 0;
    for (unsigned i = 0; i < rp.color_count; ++i) {
        const auto &a = rp.colors[i];
        if (a.pixel_format != NM_FMT_NONE) attachment(r, cpp_sum, a, i, a.load_action, a.store_action);
    }
    if (rp.has_depth_stencil) {
        const auto &ds = rp.depth_stencil;
        if (ds.pixel_format != NM_FMT_STENCIL8) attachment(r, cpp_sum, ds, 8, ds.load_action, ds.store_action);
        if (sep) {
            attachment(r, cpp_sum, *sep, 9, sep->load_action, sep->store_action);
        } else if (ds.pixel_format == NM_FMT_STENCIL8 || ds.pixel_format == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
            const bool separate = ds.flags & NM_ATT_FLAG_HAS_STENCIL_ACTIONS;
            const uint32_t load = separate ? (ds.flags >> NM_ATT_FLAG_STENCIL_LOAD_SHIFT) & NM_ATT_FLAG_STENCIL_LOAD_MASK : ds.load_action;
            const uint32_t store = separate ? (ds.flags >> NM_ATT_FLAG_STENCIL_STORE_SHIFT) & NM_ATT_FLAG_STENCIL_STORE_MASK : ds.store_action;
            attachment(r, cpp_sum, ds, 9, load, store);
        }
    }
    // Match gmem_a740.cpp's A840 usable size after the CCU carve-out.
    // This bound does not run the planner again or imply legal tile dimensions.
    if (cpp_sum && !(r.flags & NM_SH_UNKNOWN_BYTES)) {
        constexpr uint32_t usable = 0x0fcc000u;
        uint64_t bytes = uint64_t(r.width) * r.height;
        if (__builtin_mul_overflow(bytes, uint64_t(cpp_sum) * r.samples, &bytes) ||
            __builtin_mul_overflow(bytes, uint64_t(r.layers), &bytes) ||
            bytes > uint64_t(UINT32_MAX) * usable)
            r.flags |= NM_SH_OVERFLOW;
        else
            r.min_tiles = uint32_t(bytes / usable + (bytes % usable != 0));
    }
    classify(r, fixed);
    return r;
}

// Diagnostics for successful *emissions*, not a count of retired GPU work.
// The hook accepts the existing 19.2 MHz profiling timestamps only. It never
// requests profiling, emits commands, waits on a fence or changes a route.
struct Sample {
    NmShadowPass row;
    uint32_t start, end;
};
struct Batch {
    Sample samples[NM_SHADOW_ROWS];
    NmShadowStats sums;
    uint64_t serial;
    bool pending;
    void begin() {
        sums = {};
        serial = 0;
        pending = false;
    }
    void append(const NmShadowPass &r, uint32_t first, uint32_t last) {
        samples[sums.emitted % NM_SHADOW_ROWS] = {r, first, last};
        ++sums.emitted;
        ++sums.hints[r.hint];
        ++sums.reasons[r.reason];
        if (r.actual == NM_RENDER_MODE_GMEM) ++sums.gmem;
        if (r.flags & NM_SH_VSC) ++sums.vsc;
        if (r.flags & NM_SH_LRZ) ++sums.lrz;
        add(sums.draws, r.draws);
        add(sums.triangles, r.triangles);
        add(sums.logical_bytes, r.logical_bytes);
        pending |= (first < last && last < 2048);
    }
};
static thread_local Batch current{};
struct History {
    NmShadowPass shape;
    uint64_t mean;
};
struct Process {
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    std::atomic<uint64_t> lost{0};
    NmShadowStats totals{};
    NmShadowPass rows[NM_SHADOW_ROWS]{};
    History history[128]{};

    // No padding in the key; compare fields on collision. Latency includes
    // binning where present, not the cost of any subsequent pass.
    static bool same(const NmShadowPass &a, const NmShadowPass &b) {
        return a.width == b.width && a.height == b.height && a.layers == b.layers &&
               a.samples == b.samples && a.draws == b.draws && a.triangles == b.triangles &&
               a.route == b.route && a.actual == b.actual && a.flags == b.flags &&
               a.tiles == b.tiles && a.active_tiles == b.active_tiles &&
               a.source_passes == b.source_passes && a.fb_mask == b.fb_mask && a.fb_barriers == b.fb_barriers &&
               a.x0 == b.x0 && a.y0 == b.y0 && a.x1 == b.x1 && a.y1 == b.y1 &&
               a.active == b.active && a.load == b.load && a.clear == b.clear &&
               a.store == b.store && a.resolve == b.resolve && a.unbacked == b.unbacked &&
               a.linear == b.linear && a.tiled == b.tiled && a.ubwc == b.ubwc &&
               std::memcmp(a.formats, b.formats, sizeof(a.formats)) == 0;
    }
    History &bucket(const NmShadowPass &r) {
        const uint32_t k = (r.width * 0x9e3779b9u) ^ (r.height * 0x85ebca6bu) ^
            (r.draws * 0xc2b2ae35u) ^ (r.flags * 0x27d4eb2du) ^ (r.active * 31u) ^ r.actual;
        return history[(k ^ (k >> 16)) % 128];
    }
    void publish(Batch &b) {
        const auto &s = b.sums;
        if (!s.emitted) return;
        if (busy.test_and_set(std::memory_order_acquire)) {
            lost.fetch_add(s.emitted, std::memory_order_relaxed);
            return;
        }
        const uint64_t first = s.emitted > NM_SHADOW_ROWS ? s.emitted - NM_SHADOW_ROWS : 0;
        for (uint64_t i = first; i < s.emitted; ++i) {
            const auto &r = b.samples[i % NM_SHADOW_ROWS].row;
            auto &dst = rows[(totals.emitted + i) % NM_SHADOW_ROWS];
            dst = r;
            if (totals.timed) {
                const auto &h = bucket(r);
                if (h.mean && same(h.shape, r)) dst.prior_ns = h.mean;
            }
        }
        totals.emitted += s.emitted;
        totals.overwritten = totals.emitted > NM_SHADOW_ROWS ? totals.emitted - NM_SHADOW_ROWS : 0;
        b.serial = totals.emitted;
        add(totals.draws, s.draws);
        add(totals.triangles, s.triangles);
        add(totals.logical_bytes, s.logical_bytes);
        totals.gmem += s.gmem;
        totals.vsc += s.vsc;
        totals.lrz += s.lrz;
        for (unsigned i = 0; i < NM_SH_HINTS; ++i) totals.hints[i] += s.hints[i];
        for (unsigned i = 0; i < NM_SH_REASONS; ++i) totals.reasons[i] += s.reasons[i];
        busy.clear(std::memory_order_release);
    }
    void complete(Batch &b, const uint64_t *ticks, uint32_t slots) {
        if (!b.pending || !b.serial || !ticks || slots > 2048) return;
        b.pending = false;
        if (busy.test_and_set(std::memory_order_acquire)) return;
        const uint64_t n = b.sums.emitted;
        for (uint64_t i = n > NM_SHADOW_ROWS ? n - NM_SHADOW_ROWS : 0; i < n; ++i) {
            const auto &a = b.samples[i % NM_SHADOW_ROWS];
            if (a.start >= a.end || a.end >= slots || !ticks[a.start] || ticks[a.end] <= ticks[a.start]) continue;
            uint64_t dt = ticks[a.end] - ticks[a.start];
            if (dt > 19200000ULL * 60u) continue;
            const uint64_t ns = (dt * 10000u + 96u) / 192u;
            auto &h = bucket(a.row);
            if (!h.mean || !same(h.shape, a.row)) {
                h.shape = a.row;
                h.mean = ns;
            } else {
                h.mean = (h.mean * 3 + ns + 2) / 4;
            }
            const uint64_t k = b.serial - n + i;
            if (totals.emitted - k <= NM_SHADOW_ROWS) rows[k % NM_SHADOW_ROWS].gpu_ns = ns;
            ++totals.timed;
            add(totals.gpu_ns, ns);
        }
        busy.clear(std::memory_order_release);
    }
    int snapshot(NmShadowStats *out, NmShadowPass *dest, uint32_t capacity) {
        if (!out || (capacity && !dest) || busy.test_and_set(std::memory_order_acquire)) return 0;
        *out = totals;
        out->lost = lost.load(std::memory_order_relaxed);
        out->copied = uint32_t(std::min<uint64_t>(std::min<uint32_t>(capacity, NM_SHADOW_ROWS), totals.emitted));
        for (uint32_t i = 0; i < out->copied; ++i)
            dest[i] = rows[(totals.emitted - out->copied + i) % NM_SHADOW_ROWS];
        busy.clear(std::memory_order_release);
        return 1;
    }
};
static Process process{};
} // namespace pass_shadow
