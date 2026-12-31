#include <metal_stdlib>
using namespace metal;
kernel void f(coherent(device) device float4 *o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i]=o[i+1]; atomic_thread_fence(mem_flags::mem_device,memory_order_seq_cst,thread_scope_device); }
