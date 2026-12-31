#include <metal_stdlib>
using namespace metal;
struct VV { float4 p [[position]]; uint v [[viewport_array_index]]; uint l [[render_target_array_index]]; };
vertex VV f(uint i [[vertex_id]]) { return {float4(i),i&1,i&3}; }
