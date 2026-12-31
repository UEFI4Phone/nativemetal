// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
struct Pixel { uint value; };
kernel void tile(imageblock<Pixel, imageblock_layout_explicit> block,
                   device uint *out [[buffer(0)]],
                   ushort2 tid [[thread_position_in_threadgroup]],
                   uint2 gid [[threadgroup_position_in_grid]]) {
    block.data(tid)->value = 1u + tid.x + 16u * tid.y;
    threadgroup_barrier(mem_flags::mem_threadgroup_imageblock);
    if (all(tid == ushort2(0)))
        out[gid.x + 4u * gid.y] = block.data(ushort2(15,15))->value + 1000u * gid.y + gid.x;
}
