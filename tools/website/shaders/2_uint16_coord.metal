#include <metal_stdlib>
using namespace metal;
kernel void f(texture2d<float,access::read> t [[texture(0)]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i]=t.read(ushort2(i,1)); }
