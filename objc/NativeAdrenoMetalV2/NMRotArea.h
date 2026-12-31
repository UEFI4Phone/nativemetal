// SPDX-License-Identifier: BSD-2-Clause-Patent
// Changed area of a display surface that is drawn sideways. Rectangles only grow: rounding and
// joining may add unchanged pixels, never drop a changed one.
#pragma once
#include <stdint.h>

struct NMRotArea {
    struct Rect {
        uint32_t x0, y0, x1, y1;
        uint64_t pixels() const { return uint64_t(x1 - x0) * (y1 - y0); }
        bool holds(const Rect &r) const { return x0 <= r.x0 && y0 <= r.y0 && x1 >= r.x1 && y1 >= r.y1; }
        Rect with(const Rect &r) const {
            return {x0 < r.x0 ? x0 : r.x0, y0 < r.y0 ? y0 : r.y0, x1 > r.x1 ? x1 : r.x1, y1 > r.y1 ? y1 : r.y1};
        }
    };
    static constexpr uint32_t kAlign = 16;      // whole cache lines and A2D blocks
    static constexpr uint64_t kJoin = 256 * 256; // a second copy costs about this many pixels
    uint32_t n = 0;
    Rect r[2] = {};

    bool empty() const { return n == 0; }
    uint64_t pixels() const { return (n > 0 ? r[0].pixels() : 0) + (n > 1 ? r[1].pixels() : 0); }
    void clear() { n = 0; }
    void fill(uint32_t w, uint32_t h) { n = 1; r[0] = {0, 0, w, h}; }
    // Copying everything is as good once this much of the surface is touched.
    bool nearly(uint32_t w, uint32_t h) const { return pixels() * 8 >= uint64_t(w) * h * 7; }

    // [x0, x1) x [y0, y1) in a w x h surface.
    void add(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t w, uint32_t h) {
        x1 = x1 < w ? x1 : w;
        y1 = y1 < h ? y1 : h;
        if (x0 >= x1 || y0 >= y1) return;
        const uint32_t m = kAlign - 1;
        const uint32_t ax = (x1 + m) & ~m, ay = (y1 + m) & ~m;
        add(Rect{x0 & ~m, y0 & ~m, ax < w ? ax : w, ay < h ? ay : h});
    }
    void add(const NMRotArea &o) {
        for (uint32_t i = 0; i < o.n; ++i) add(o.r[i]);
    }

private:
    void add(const Rect &c) {
        for (uint32_t i = 0; i < n; ++i) if (r[i].holds(c)) return;
        if (n < 2) {
            r[n++] = c;
        } else {
            // Three rectangles, room for two: join the pair that adds least.
            const uint64_t a = r[0].with(c).pixels() + r[1].pixels();
            const uint64_t b = r[1].with(c).pixels() + r[0].pixels();
            const uint64_t d = r[0].with(r[1]).pixels() + c.pixels();
            if (a <= b && a <= d) r[0] = r[0].with(c);
            else if (b <= d) r[1] = r[1].with(c);
            else { r[0] = r[0].with(r[1]); r[1] = c; }
        }
        if (n == 2) {
            const Rect u = r[0].with(r[1]);
            if (u.pixels() <= pixels() + kJoin) { r[0] = u; n = 1; }
        }
    }
};

// Logical rectangle -> x, y, w, h on the stored surface, for the turns 1 (90) and 3 (270):
// 1: P[x = logicalH - 1 - ly, y = lx]    3: P[x = ly, y = logicalW - 1 - lx]
static inline void nm_rot_to_plane(const NMRotArea::Rect &a, uint32_t w, uint32_t h, uint8_t mode, uint32_t out[4]) {
    out[0] = mode == 1 ? h - a.y1 : a.y0;
    out[1] = mode == 1 ? a.x0 : w - a.x1;
    out[2] = a.y1 - a.y0;
    out[3] = a.x1 - a.x0;
}
