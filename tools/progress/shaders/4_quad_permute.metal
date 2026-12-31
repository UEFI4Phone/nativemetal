#include <metal_stdlib>
using namespace metal;
struct VO { float4 p [[position]]; float2 uv; };
fragment float4 f(VO in [[stage_in]]) { return float4(quad_shuffle_xor(in.uv.x,1u),quad_broadcast(in.uv.y,2u),0,1); }
