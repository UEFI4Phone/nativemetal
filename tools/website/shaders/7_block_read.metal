#include <metal_stdlib>
using namespace metal;
kernel void f(texture2d<float,access::read> t [[texture(0)]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { auto x=t.block_read<2,1>(int2(i,0)); o[i]=x.value<0,0>()+x.value<1,0>(); }
