#include <metal_stdlib>
using namespace metal;
vertex float4 f(uint v [[vertex_id]], uint b [[base_vertex]], uint i [[instance_id]], uint bi [[base_instance]]) { return float4(v,b,i,bi); }
