// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
struct Cell { uint word [[raster_order_group(0)]]; };
kernel void consume(imageblock<Cell,imageblock_layout_explicit> b, ushort2 tid [[thread_position_in_threadgroup]],uint2 gid [[threadgroup_position_in_grid]], device uint *out [[buffer(0)]]) {
    uint v=b.data(tid)->word;
    out[(gid.y*16u+tid.y)*64u+gid.x*16u+tid.x]=v;
    b.data(tid)->word=v+1u;
}
kernel void readPeer(imageblock<Cell,imageblock_layout_explicit> b, ushort2 tid [[thread_position_in_threadgroup]],uint2 gid [[threadgroup_position_in_grid]], device uint *out [[buffer(0)]]) {
    uint v=b.data(ushort2(15-tid.x,tid.y))->word;
    if (tid.x < 8) out[(gid.y*16u+tid.y)*64u+gid.x*16u+tid.x]=v;
}
kernel void collision(imageblock<Cell,imageblock_layout_explicit> b, ushort2 tid [[thread_position_in_threadgroup]],device uint *out [[buffer(30)]]) {
    out[tid.x]=b.data(tid)->word;
}
struct Big { uint2 v; };
kernel void wrongSize(imageblock<Big,imageblock_layout_explicit> b,ushort2 tid [[thread_position_in_threadgroup]],device uint *out [[buffer(0)]]) {
    out[tid.x]=b.data(tid)->v.x;
}
kernel void ordinary(device uint *out [[buffer(0)]],uint i [[thread_position_in_grid]]){out[i]=i+17;}
