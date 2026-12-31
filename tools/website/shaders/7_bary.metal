#include <metal_stdlib>
using namespace metal;
struct VO { float4 p [[position]]; float2 uv; };
fragment float4 f(VO in [[stage_in]], float3 b [[barycentric_coord]]) { return float4(b,1); }
