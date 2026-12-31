#include <metal_stdlib>
using namespace metal;
struct VO { float4 p [[position]]; float2 uv; };
struct O { float4 c [[color(0)]]; uint s [[stencil]]; };
fragment O f(VO in [[stage_in]]) { return {float4(1),uint(in.uv.x)}; }
