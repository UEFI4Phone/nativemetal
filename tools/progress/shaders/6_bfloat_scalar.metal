#include <metal_stdlib>
using namespace metal;
kernel void f(constant bfloat *b [[buffer(1)]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { bfloat x=b[i]*bfloat(2); o[i]=float4(float(x)); }
