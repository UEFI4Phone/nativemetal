// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;
struct Resources { command_buffer icb [[id(0)]]; render_pipeline_state rp [[id(1)]]; compute_pipeline_state cp [[id(2)]]; };
kernel void encode(constant Resources &r [[buffer(0)]], device uint *result [[buffer(1)]],
                   device ushort *indices [[buffer(2)]], device uint2 *range [[buffer(3)]],
                   constant uint &flags [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) *range = uint2(1, 2);
    if (flags & 1) {
        compute_command cmd(r.icb, i);
        if (flags & 2) cmd.set_compute_pipeline_state(r.cp);
        if (flags & 4) cmd.set_kernel_buffer(result + 4*i, 0);
        if (flags & 8) cmd.concurrent_dispatch_threads(uint3(4,1,1),uint3(2,1,1));
        else cmd.concurrent_dispatch_threadgroups(uint3(2,1,1),uint3(2,1,1));
        if ((flags & 16) && i == 1) cmd.reset();
    } else {
        render_command cmd(r.icb, i);
        if (flags & 2) cmd.set_render_pipeline_state(r.rp);
        if (flags & 4) cmd.set_vertex_buffer(result, 0);
        if (flags & 8) cmd.draw_indexed_primitives(primitive_type::triangle,3,indices,1,0,i);
        else cmd.draw_primitives(primitive_type::triangle,0,3,1,i);
        if ((flags & 16) && i == 1) cmd.reset();
    }
}
kernel void work(device uint *dst [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    dst[i] = 101 + i;
}
vertex float4 vs(uint v [[vertex_id]], uint i [[instance_id]], device const uint *src [[buffer(0)]]) {
    float2 p = float2(v == 1 ? 2 : -1, v == 2 ? 2 : -1);
    return float4((p.x+2*i-3)*.25f + src[0], p.y,0,1);
}
fragment uint fs() { return 73; }

struct DrawArgs { command_buffer b [[id(0)]]; };
kernel void icb_render(constant DrawArgs &a [[buffer(0)]], device uint2 *r [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    if (!i) *r = uint2(1,2);
    render_command command(a.b,i);
    command.draw_primitives(primitive_type::triangle,0,3,1,i);
}
