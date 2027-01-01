// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cassert>
#include <cstdio>
int main() {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        assert(dev);
        NSError *error = nil;
        auto lib = [dev newLibraryWithSource:@R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        struct V {float4 p [[position]]; uint d [[flat]];};
        vertex V order_vertex(uint i [[vertex_id]]) {
            uint j=i%3;return {float4(j==1?3:-1,j==2?3:-1,0,1),16u<<(i/3)};
        }
        struct Out {float4 c [[color(0),raster_order_group(1)]];};
        fragment Out order(V v [[stage_in]],float4 old [[color(0),raster_order_group(1)]]) {
            return {float4(old.x*0.5f+float(v.d)/255.0f,0,0,1)};
        }
    )MSL" options:nil error:&error];
        if (!lib) {
            NSLog(@"%@", error);
            return 1;
        }
        auto pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"order_vertex"];
        pd.fragmentFunction = [lib newFunctionWithName:@"order"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        auto pipe = [dev newRenderPipelineStateWithDescriptor:pd error:&error];
        if (!pipe) {
            NSLog(@"%@", error);
            return 2;
        }
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                     width:64
                                                                    height:64
                                                                 mipmapped:NO];
        td.storageMode = MTLStorageModeShared;
        td.usage = MTLTextureUsageRenderTarget;
        auto rt = [dev newTextureWithDescriptor:td];
        assert(rt);
        auto q = [dev newCommandQueue];
        assert(q);
        for (unsigned n = 1; n <= 3; ++n) {
            auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = rt;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            auto cb = [q commandBuffer];
            auto e = [cb renderCommandEncoderWithDescriptor:rp];
            assert(e);
            [e setRenderPipelineState:pipe];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:n == 1 ? 3 : 6];
            if (n == 3) [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:6 vertexCount:3];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(!cb.error);
            uint8_t bytes[64 * 64 * 4];
            [rt getBytes:bytes bytesPerRow:256 fromRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0];
            unsigned expected = n == 1 ? 16 : n == 2 ? 40 : 84;
            printf("%s: %u primitives, expected %u first %u\n", dev.name.UTF8String, n, expected, bytes[2]);
            fflush(stdout);
            for (unsigned i = 0; i < 4096; ++i) assert(bytes[4 * i + 2] == expected);
        }
        puts("PASS Mac raster order: 12288 pixels, within and across draws");
    }
}
