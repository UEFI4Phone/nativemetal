#include <metal_stdlib>
using namespace metal;
#include <metal_raytracing>
using namespace raytracing;
kernel void f(primitive_acceleration_structure a [[buffer(1)]], device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { intersector<triangle_data> x; ray r(float3(i),float3(0,0,1)); auto h=x.intersect(r,a); o[i]=h.distance; }
