#include <metal_stdlib>
using namespace metal;
constant int k [[function_constant(0)]]; constant int kk = is_function_constant_defined(k) ? k : 3;
kernel void f(uint z [[thread_index_in_simdgroup]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i]=float4(kk); }
