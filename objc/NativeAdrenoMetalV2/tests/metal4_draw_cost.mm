// SPDX-License-Identifier: BSD-2-Clause-Patent
// CPU time of one draw: the same draws through Metal 3 and through Metal 4 on the same driver.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#include <algorithm>
#include <vector>
#include <time.h>
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
static double cpu() {
    timespec t;
    clock_gettime(getenv("ALL") ? CLOCK_PROCESS_CPUTIME_ID : CLOCK_THREAD_CPUTIME_ID, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
int main() {
    @autoreleasepool {
        const char *on = getenv("NM_METAL4");
        if (!on || strcmp(on, "1")) return 0;
        auto d = nm_v2_create_host_test_device();
        NSError *e = nil;
        auto lib = [d newLibraryWithSource:@R"(#include <metal_stdlib>
using namespace metal;
vertex float4 v(uint i [[vertex_id]], device const packed_float3 *p [[buffer(0)]], constant float4x4 &m [[buffer(1)]]) { return m * float4(p[i], 1); }
fragment float4 f(float4 p [[position]], texture2d<float> a [[texture(0)]], texture2d<float> b [[texture(1)]], texture2d<float> c [[texture(2)]], sampler s [[sampler(0)]]) { return a.sample(s, p.xy) + b.sample(s, p.xy) + c.sample(s, p.xy); }
)" options:nil error:&e];
        auto rd = [MTLRenderPipelineDescriptor new];
        rd.vertexFunction = [lib newFunctionWithName:@"v"];
        rd.fragmentFunction = [lib newFunctionWithName:@"f"];
        rd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        auto pso = [d newRenderPipelineStateWithDescriptor:rd error:&e];
        if (!pso) {
            NSLog(@"%@", e);
            return 1;
        }
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                     width:256
                                                                    height:256
                                                                 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        auto target = [d newTextureWithDescriptor:td];
        id<MTLTexture> t[3];
        for (auto &x : t) x = [d newTextureWithDescriptor:td];
        auto sd = [MTLSamplerDescriptor new];
        sd.supportArgumentBuffers = YES;
        auto s = [d newSamplerStateWithDescriptor:sd];
        auto vb = [d newBufferWithLength:1 << 20 options:0], ub = [d newBufferWithLength:1 << 20 options:0];
        const int N = 2000;
        auto q3 = [d newCommandQueue];
        auto q4 = [d newMTL4CommandQueue];
        auto al = [d newCommandAllocator];
        auto ad = [MTL4ArgumentTableDescriptor new];
        ad.maxBufferBindCount = 2;
        auto vt = [d newArgumentTableWithDescriptor:ad error:&e];
        ad = [MTL4ArgumentTableDescriptor new];
        ad.maxTextureBindCount = 3;
        ad.maxSamplerStateBindCount = 1;
        auto ft = [d newArgumentTableWithDescriptor:ad error:&e];
        for (int i = 0; i < 3; ++i) [ft setTexture:t[i].gpuResourceID atIndex:i];
        [ft setSamplerState:s.gpuResourceID atIndex:0];
        [vt setAddress:vb.gpuAddress atIndex:0];
        std::vector<double> a, b, r, c;
        for (int k = 0; k < 15; ++k) @autoreleasepool {
                double x = cpu();
                auto p = [MTLRenderPassDescriptor new];
                p.colorAttachments[0].texture = target;
                p.colorAttachments[0].loadAction = MTLLoadActionClear;
                p.colorAttachments[0].storeAction = MTLStoreActionStore;
                auto cb = [q3 commandBuffer];
                auto en = [cb renderCommandEncoderWithDescriptor:p];
                [en setRenderPipelineState:pso];
                [en setVertexBuffer:vb offset:0 atIndex:0];
                [en setVertexBuffer:ub offset:0 atIndex:1];
                for (int i = 0; i < 3; ++i) [en setFragmentTexture:t[i] atIndex:i];
                [en setFragmentSamplerState:s atIndex:0];
                for (int i = 0; i < N; ++i) {
                    [en setVertexBufferOffset:i * 64 atIndex:1];
                    [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                }
                [en endEncoding];
                [cb commit];
                a.push_back(cpu() - x);
                [cb waitUntilCompleted];
                x = cpu();
                cb = [q3 commandBuffer];
                en = [cb renderCommandEncoderWithDescriptor:p];
                for (int i = 0; i < N; ++i) {
                    [en setRenderPipelineState:pso];
                    [en setVertexBuffer:vb offset:0 atIndex:0];
                    [en setVertexBuffer:ub offset:i * 64 atIndex:1];
                    for (int j = 0; j < 3; ++j) [en setFragmentTexture:t[j] atIndex:j];
                    [en setFragmentSamplerState:s atIndex:0];
                    [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                }
                [en endEncoding];
                [cb commit];
                c.push_back(cpu() - x);
                [cb waitUntilCompleted];
                x = cpu();
                auto p4 = [MTL4RenderPassDescriptor new];
                p4.colorAttachments[0].texture = target;
                p4.colorAttachments[0].loadAction = MTLLoadActionClear;
                p4.colorAttachments[0].storeAction = MTLStoreActionStore;
                auto c4 = [d newCommandBuffer];
                [c4 beginCommandBufferWithAllocator:al];
                auto e4 = [c4 renderCommandEncoderWithDescriptor:p4];
                [e4 setRenderPipelineState:pso];
                [e4 setArgumentTable:vt atStages:MTLRenderStageVertex];
                [e4 setArgumentTable:ft atStages:MTLRenderStageFragment];
                for (int i = 0; i < N; ++i) {
                    [vt setAddress:ub.gpuAddress + i * 64 atIndex:1];
                    [e4 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                }
                r.push_back(cpu() - x);
                [e4 endEncoding];
                [c4 endCommandBuffer];
                [q4 commit:&c4 count:1];
                b.push_back(cpu() - x);
                auto ev = [d newSharedEvent];
                [q4 signalEvent:ev value:1];
                [ev waitUntilSignaledValue:1 timeoutMS:5000];
            }
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        std::sort(r.begin(), r.end());
        std::sort(c.begin(), c.end());
        printf("Metal 3 with everything set again for each draw %.2f us; Metal 4 recording alone %.2f us\n", c[7] / N,
               r[7] / N);
        printf("cost of one draw on the CPU: Metal 3 %.2f us, Metal 4 %.2f us (%.1f times)\n", a[7] / N, b[7] / N,
               b[7] / a[7]);
        return 0;
    }
}
