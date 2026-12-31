#include <metal_stdlib>
using namespace metal;
kernel void f(texturecube_array<float> t [[texture(0)]], sampler s [[sampler(0)]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i]=t.sample(s,float3(1,0,0),i,level(0)); }
