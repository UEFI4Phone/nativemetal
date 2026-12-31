#include <metal_stdlib>
using namespace metal;
kernel void f(uint q [[thread_index_in_quadgroup]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { quad_vote v=quad_ballot(q!=1); o[i]=float4(v.all(),v.any(),quad_all(i>2),0); }
