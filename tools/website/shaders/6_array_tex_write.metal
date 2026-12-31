#include <metal_stdlib>
using namespace metal;
kernel void f(array<texture2d<float,access::write>,8> t [[texture(0)]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { t[i&7].write(float4(i),uint2(i,0)); o[i]=1; }
