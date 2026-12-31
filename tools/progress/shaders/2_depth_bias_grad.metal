#include <metal_stdlib>
using namespace metal;
struct VO { float4 p [[position]]; float2 uv; };
fragment float4 f(VO in [[stage_in]], depth2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) { return float4(t.sample_compare(s,in.uv,0.5,bias(1)),t.sample_compare(s,in.uv,0.5,gradient2d(in.uv,in.uv)),0,1); }
