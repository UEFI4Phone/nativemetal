#include <metal_stdlib>
using namespace metal;
struct VO { float4 p [[position]]; float2 uv; };
fragment float4 f(VO in [[stage_in]], uint p [[primitive_id]]) { return float4(p); }
