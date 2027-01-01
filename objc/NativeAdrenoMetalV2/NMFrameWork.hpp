// SPDX-License-Identifier: BSD-2-Clause-Patent
// Included in nm_frame_report. Count logical attachment sample-pixels, not DDR
// transactions. Each resolve writes one sample. Color, depth, stencil count
// separately, even if the latter two share storage.
struct FrameWork {
    uint64_t loads = 0, stores = 0;
    uint32_t passes = 0, draws = 0, dispatches = 0;
    uint32_t width = 0, height = 0, fmt = 0, samples = 0, weight = 0;
    void add(const FrameWork &b) {
        passes += b.passes;
        draws += b.draws;
        dispatches += b.dispatches;
        loads += b.loads;
        stores += b.stores;
        if (b.width &&
            (b.weight > weight || (b.weight == weight && uint64_t(b.width) * b.height >= uint64_t(width) * height))) {
            width = b.width;
            height = b.height;
            fmt = b.fmt;
            samples = b.samples;
            weight = b.weight;
        }
    }
};
struct PassWork {
    FrameWork work;
    uint32_t start = 0;
    uint64_t pixels = 0;
    uint8_t actions[10]{};
    void begin(unsigned w, unsigned h, unsigned layers, unsigned samples, unsigned startDraw) {
        start = startDraw;
        work.width = w;
        work.height = h;
        work.samples = samples ? samples : 1;
        pixels = uint64_t(w) * h * (layers ? layers : 1);
        work.passes = 1;
    }
    void attachment(unsigned i, unsigned format, bool load, unsigned store) {
        if (i >= 10) return;
        if (i < 8 && !work.fmt) work.fmt = format;
        if (load) work.loads += pixels * work.samples;
        actions[i] = uint8_t(store);
    }
    void finish(FrameWork &cb, unsigned draws) {
        if (!work.passes) return;
        for (auto a : actions) work.stores += pixels * ((a & 1u ? work.samples : 0u) + (a & 2u ? 1u : 0u));
        work.weight = draws - start;
        if (!work.fmt) work.width = 0;
        cb.add(work);
        work.passes = 0;
    }
};
