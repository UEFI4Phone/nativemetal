#include <metal_stdlib>
using namespace metal;
kernel void f(texture2d<float,access::read_write> t [[texture(0)]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { float4 a=t.read(uint2(i,0)); t.write(a*2,uint2(i,1)); o[i]=a; }
