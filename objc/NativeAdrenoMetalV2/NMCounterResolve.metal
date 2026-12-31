// SPDX-License-Identifier: BSD-2-Clause-Patent
// MTLBlitCommandEncoder resolveCounters: raw 19.2 MHz GPU ticks to nanoseconds of the CPU's uptime clock.
#include <metal_stdlib>
using namespace metal;

struct Clock { ulong ticks0, ns0; };  // one instant in both clocks

kernel void nm_counter_resolve(device const ulong *samples [[buffer(0)]],
                               device ulong *out [[buffer(1)]],
                               constant Clock &clock [[buffer(2)]],
                               uint i [[thread_position_in_grid]]) {
    const ulong t = samples[i];
    // 1e9 / 19.2e6 = 625 / 12. Unwritten samples stay MTLCounterErrorValue.
    const bool before = t < clock.ticks0;
    const ulong d = (before ? clock.ticks0 - t : t - clock.ticks0) * 625 / 12;
    out[i] = t == ~0ul ? t : (before ? clock.ns0 - d : clock.ns0 + d);
}
