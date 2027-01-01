// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <atomic>
struct NMSamplePattern {
    uint32_t count, xy;
};
// Only exact points on the 1/16 grid until off-grid rounding is established.
static inline bool nm_sample_pattern(const MTLSamplePosition *points, NSUInteger count, uint32_t samples,
                                     NMSamplePattern &out) {
    out = {};
    if (!count) return true;
    if (!points || count != samples || (count != 2 && count != 4)) return false;
    for (NSUInteger i = 0; i < count; ++i) {
        const float x = points[i].x * 16, y = points[i].y * 16;
        if (!(x >= 0 && x <= 15 && y >= 0 && y <= 15) || x != (float)(uint32_t)x || y != (float)(uint32_t)y)
            return false;
        out.xy |= (uint32_t(x) | (uint32_t(y) << 4)) << (8 * i);
    }
    out.count = (uint32_t)count;
    return true;
}

// Capability stays off. Fail soft on a request, not on an encoding error.
static inline void nm_default_samples(NMSamplePattern &pattern) {
    pattern = {};
    static std::atomic_flag once = ATOMIC_FLAG_INIT;
    if (!once.test_and_set(std::memory_order_relaxed))
        fprintf(stderr, "[NM-V2] invalid sample positions; using defaults\n");
}
