#include <metal_stdlib>
using namespace metal;
struct VO { float4 p [[position]]; float2 uv; };
fragment float4 f(VO in [[stage_in]], device atomic_uint *c [[buffer(0)]]) { return float4(atomic_fetch_add_explicit(c,1u,memory_order_relaxed)); }
