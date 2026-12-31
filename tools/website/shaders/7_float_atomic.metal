#include <metal_stdlib>
using namespace metal;
kernel void f(device atomic_float *b [[buffer(1)]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i]=atomic_fetch_add_explicit(b,1.5f,memory_order_relaxed); }
