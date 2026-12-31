// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;

kernel void saturating_multiply_add(device const uint4 *in [[buffer(0)]], device uint4 *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    const uint4 x = in[i];
    out[i] = uint4(madsat(ushort(x.x), ushort(x.z), ushort(x.y)), as_type<ushort>(madsat(short(x.x), short(x.z), short(x.y))),
                   madsat(uchar(x.x), uchar(x.z), uchar(x.y)), as_type<uchar>(madsat(char(x.x), char(x.z), char(x.y))));
}
