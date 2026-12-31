#include <metal_stdlib>
using namespace metal;
kernel void f(uint z [[thread_index_in_simdgroup]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i]=float4(simd_sum(float(i)),simd_max(float(i)),quad_sum(float(i)),simd_prefix_exclusive_sum(float(i))); }
