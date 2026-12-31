#include <metal_stdlib>
using namespace metal;
kernel void f(texturecube<float,access::read_write> t [[texture(0)]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { float4 a=t.read(uint2(i,0),2); t.write(a,uint2(i,1),3); o[i]=a; }
