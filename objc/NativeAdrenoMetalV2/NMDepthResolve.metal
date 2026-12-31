// Source of kNmDepthResolveMetallib (NMDepthResolveMetallib.h) and its runtime fallback in NMDepthResolve.inc.
// Compiled with -std=metal3.1; regenerate the header after any change.
#include <metal_stdlib>
using namespace metal;
constant uint kFilter [[function_constant(0)]];       // 0 sample 0, 1 min, 2 max
constant bool kFollowDepth [[function_constant(1)]];  // stencil takes the sample the depth filter picked
vertex float4 nm_ds_resolve_vs(uint i [[vertex_id]]) {
    return float4(float2((i << 1) & 2, i & 2) * float2(2, -2) + float2(-1, 1), 0, 1);
}
static float pick(depth2d_ms<float> t, uint2 p, thread uint &which) {
    float d = t.read(p, 0);
    which = 0;
    if (kFilter != 0) {
        for (uint s = 1; s < t.get_num_samples(); ++s) {
            const float v = t.read(p, s);
            if (kFilter == 1 ? v < d : v > d) { d = v; which = s; }
        }
    }
    return d;
}
struct D { float d [[depth(any)]]; };
struct S { uint s [[stencil]]; };
struct DS { float d [[depth(any)]]; uint s [[stencil]]; };
fragment D nm_ds_resolve_d(float4 p [[position]], depth2d_ms<float> dt [[texture(0)]]) {
    uint w;
    return {pick(dt, uint2(p.xy), w)};
}
fragment S nm_ds_resolve_s(float4 p [[position]], texture2d_ms<uint> st [[texture(1)]]) {
    return {st.read(uint2(p.xy), 0).x};
}
fragment DS nm_ds_resolve_ds(float4 p [[position]], depth2d_ms<float> dt [[texture(0)]], texture2d_ms<uint> st [[texture(1)]]) {
    uint w;
    DS o;
    o.d = pick(dt, uint2(p.xy), w);
    o.s = st.read(uint2(p.xy), kFollowDepth ? w : 0).x;
    return o;
}
// Stencil alone, following the depth filter (the depth attachment itself is not resolved).
fragment S nm_ds_resolve_s_by_d(float4 p [[position]], depth2d_ms<float> dt [[texture(0)]], texture2d_ms<uint> st [[texture(1)]]) {
    uint w;
    (void)pick(dt, uint2(p.xy), w);
    return {st.read(uint2(p.xy), w).x};
}
