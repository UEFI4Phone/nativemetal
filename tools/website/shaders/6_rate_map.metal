#include <metal_stdlib>
using namespace metal;
struct VO { float4 p [[position]]; float2 uv; };
fragment float4 f(VO in [[stage_in]], constant rasterization_rate_map_data &d [[buffer(0)]]) { rasterization_rate_map_decoder m(d); return float4(m.map_screen_to_physical_coordinates(in.uv),0,1); }
