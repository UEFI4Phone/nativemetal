#include <metal_stdlib>
using namespace metal;
kernel void f(uint q [[thread_index_in_simdgroup]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i]=float4(simd_shuffle_xor(float(i),1u),simd_broadcast_first(float(i)),simd_shuffle(float(i),ushort(q^3)),0); }
