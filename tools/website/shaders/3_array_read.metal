#include <metal_stdlib>
using namespace metal;
kernel void f(array<texture2d<float>,16> t [[texture(0)]], array<sampler,4> s [[sampler(0)]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i]=t[i&15].sample(s[i&3],float2(0),level(0)); }
