// float: 1e-6
// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;

#define KERNEL(name, value) \
    kernel void name(device const float4 *in [[buffer(0)]], device float4 *out [[buffer(1)]], uint i [[thread_position_in_grid]]) { \
        const float a = in[i].y, b = in[(i + 7) % 64].y, corner = in[i].w; \
        out[i] = value; \
    }

KERNEL(arithmetic, float4(a + b, a * b, fma(a, b, corner), a - b))
KERNEL(rounding, float4(floor(a), ceil(a), rint(a), trunc(a)))
KERNEL(comparing, float4(max(a, corner), min(a, corner), clamp(a, -1.0f, 1.0f), saturate(a)))
