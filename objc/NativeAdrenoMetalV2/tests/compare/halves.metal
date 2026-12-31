// float: 1e-3
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;

// Both compilers may keep the precision of a float between two half operations, so the results differ a little.
kernel void arithmetic(device const float4 *in [[buffer(0)]], device float4 *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    const half a = half(in[i].y), b = half(in[(i + 7) % 64].y);
    out[i] = float4(a * b, max(a, b), float(a), a * a);
}
