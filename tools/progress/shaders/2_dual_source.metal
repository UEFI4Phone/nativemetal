#include <metal_stdlib>
using namespace metal;
struct VO { float4 p [[position]]; float2 uv; };
struct O { float4 a [[color(0),index(0)]]; float4 b [[color(0),index(1)]]; };
fragment O f(VO in [[stage_in]]) { return {float4(1),float4(in.uv.x)}; }
