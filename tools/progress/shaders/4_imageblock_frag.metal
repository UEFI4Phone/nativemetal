#include <metal_stdlib>
using namespace metal;
struct VO { float4 p [[position]]; float2 uv; };
struct IB { float4 a [[raster_order_group(0)]]; };
struct O { IB b [[imageblock_data]]; };
fragment O f(VO in [[stage_in]], IB old [[imageblock_data]]) { O o; o.b.a=old.a+in.uv.x; return o; }
