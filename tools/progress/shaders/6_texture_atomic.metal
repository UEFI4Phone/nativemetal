#include <metal_stdlib>
using namespace metal;
kernel void f(texture2d<uint,access::read_write> t [[texture(0)]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i]=float4(t.atomic_fetch_add(uint2(i,0),uint4(1))); }
