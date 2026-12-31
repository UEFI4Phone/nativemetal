#include <metal_stdlib>
using namespace metal;
kernel void f(device float *b [[buffer(0)]]) { simdgroup_float8x8 x,y; simdgroup_load(x,b); simdgroup_load(y,b+64); simdgroup_store(x*y,b); }
