#include <metal_stdlib>
using namespace metal;
kernel void f(constant ulong *b [[buffer(1)]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { ulong x=b[i]*b[i+1]/(b[i+2]|1); long y=long(x)>>3; o[i]=float4(uint(x),uint(x>>32),uint(y),popcount(x)); }
