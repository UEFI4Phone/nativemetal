#include <metal_stdlib>
using namespace metal;
struct A { texture2d<float> t; sampler s; device float4 *b; };
kernel void f(constant A &a [[buffer(1)]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i]=a.t.sample(a.s,float2(0),level(0))+a.b[i]; }
