#include <metal_stdlib>
using namespace metal;
float g(const float *p) { return *p*2; }
kernel void f(threadgroup float *l [[threadgroup(0)]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { l[0]=i; o[i]=float4(g(l),g((device float*)o),0,0); }
