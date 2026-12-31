#include <metal_stdlib>
using namespace metal;
kernel void f(threadgroup float *l [[threadgroup(0)]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { l[i&7]=i; simdgroup_barrier(mem_flags::mem_threadgroup); o[i]=l[(i+1)&7]; }
