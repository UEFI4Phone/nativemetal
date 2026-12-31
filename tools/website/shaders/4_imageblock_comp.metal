#include <metal_stdlib>
using namespace metal;
struct IB { float4 a; };
kernel void f(imageblock<IB,imageblock_layout_explicit> ib, ushort2 l [[thread_position_in_threadgroup]], texture2d<float,access::write> t [[texture(0)]], uint2 g [[thread_position_in_grid]]) { threadgroup_imageblock IB* p=ib.data(l); p->a=float4(1); t.write(p->a,g); }
