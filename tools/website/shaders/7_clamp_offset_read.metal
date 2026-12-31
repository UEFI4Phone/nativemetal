#include <metal_stdlib>
using namespace metal;
kernel void f(texture2d<float,access::read> t [[texture(0)]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { constexpr sampler e(coord::pixel,address::clamp_to_edge,filter::nearest); o[i]=t.read(e,int2(i,0),int2(1,-1)); }
