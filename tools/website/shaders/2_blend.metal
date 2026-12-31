#include <metal_stdlib>
using namespace metal;
struct VO { float4 p [[position]]; float2 uv; };
fragment float4 f(VO in [[stage_in]], float4 d [[color(0)]]) { return d*0.5+in.uv.x; }
