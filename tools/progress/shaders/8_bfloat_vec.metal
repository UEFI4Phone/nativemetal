#include <metal_stdlib>
using namespace metal;
kernel void f(constant bfloat4 *b [[buffer(1)]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i]=float4(b[i]); }
