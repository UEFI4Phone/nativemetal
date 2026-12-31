#include <metal_stdlib>
using namespace metal;
kernel void f(constant uint *b [[buffer(1)]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i]=float4(extract_bits(b[i],3,5),insert_bits(b[i],7u,2,4),reverse_bits(b[i]),popcount(b[i])); }
