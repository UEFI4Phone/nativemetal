#include <metal_stdlib>
using namespace metal;
struct C { command_buffer c [[id(0)]]; };
kernel void f(device C &c [[buffer(0)]], uint i [[thread_position_in_grid]]) { render_command r(c.c,i); r.draw_primitives(primitive_type::triangle,0,3,1,0); }
