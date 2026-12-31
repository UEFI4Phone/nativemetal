// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;

// Every kernel here gets one uint4 for each thread (see nmv2_compare_input) and writes one uint4.
#define KERNEL(name, value) \
    kernel void name(device const uint4 *in [[buffer(0)]], device uint4 *out [[buffer(1)]], uint i [[thread_position_in_grid]]) { \
        const uint4 x = in[i]; \
        out[i] = value; \
    }

KERNEL(arithmetic, uint4(x.x + x.y, x.x - x.y, x.x * x.y, x.x / (x.z + 1)))
KERNEL(shifts, uint4(x.x << (x.z & 31), x.x >> (x.z & 31), uint(int(x.x) >> (x.z & 31)), rotate(x.x, x.z)))
KERNEL(bits, uint4(popcount(x.x), clz(x.x), ctz(x.x), reverse_bits(x.x)))
KERNEL(high_and_saturating, uint4(mulhi(x.x, x.y), addsat(x.x, x.y), uint(mulhi(int(x.x), int(x.y))), subsat(x.x, x.y)))
KERNEL(fields, uint4(extract_bits(x.x, 5, 9), insert_bits(x.x, x.y, 7, 11), uint(extract_bits(int(x.x), 3, 6)), select(x.x, x.y, x.z > 31)))
