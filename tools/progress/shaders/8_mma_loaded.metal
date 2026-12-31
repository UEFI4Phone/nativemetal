#include <metal_stdlib>
using namespace metal;
kernel void f(device float *b [[buffer(0)]]) { simdgroup_float8x8 x,y,z,r; simdgroup_load(x,b); simdgroup_load(y,b+64); simdgroup_load(z,b+128); simdgroup_multiply_accumulate(r,x,y,z); simdgroup_store(r,b); }
