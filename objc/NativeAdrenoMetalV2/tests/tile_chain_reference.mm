// SPDX-License-Identifier: BSD-2-Clause-Patent
// Exercise tile copy-back by consuming the same explicit imageblock twice.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cassert>
int main(int argc, char **argv) {
    @autoreleasepool {
        assert(argc == 2);
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        assert(dev);
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&err];
        assert(src);
        src = [src stringByAppendingString:@R"MSL(
        vertex float4 chain_vertex(uint i [[vertex_id]]) {return float4(i==1?3:-1,i==2?3:-1,0,1);}
        struct Output { Cell value [[imageblock_data]]; };
        fragment Output chain_first(float4 p [[position]]) {return {{uint(p.x)+1000u*uint(p.y)}};}
    )MSL"];
        auto lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            NSLog(@"%@", err);
            return 1;
        }
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.tileWidth = 16;
        pass.tileHeight = 16;
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                     width:64
                                                                    height:32
                                                                 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModeMemoryless;
        auto att = pass.colorAttachments[0];
        att.texture = [dev newTextureWithDescriptor:td];
        assert(att.texture);
        att.loadAction = MTLLoadActionDontCare;
        att.storeAction = MTLStoreActionDontCare;
        auto rp = [MTLRenderPipelineDescriptor new];
        rp.vertexFunction = [lib newFunctionWithName:@"chain_vertex"];
        rp.fragmentFunction = [lib newFunctionWithName:@"chain_first"];
        rp.colorAttachments[0].pixelFormat = td.pixelFormat;
        auto fs = [dev newRenderPipelineStateWithDescriptor:rp error:&err];
        assert(fs);
        auto t = [MTLTileRenderPipelineDescriptor new];
        t.rasterSampleCount = 1;
        t.threadgroupSizeMatchesTileSize = YES;
        t.tileFunction = [lib newFunctionWithName:@"consume"];
        t.colorAttachments[0].pixelFormat = td.pixelFormat;
        auto cs = [dev newRenderPipelineStateWithTileDescriptor:t
                                                        options:MTLPipelineOptionNone
                                                     reflection:nil
                                                          error:&err];
        assert(cs);
        pass.imageblockSampleLength = MAX(cs.imageblockSampleLength, fs.imageblockSampleLength);
        auto q = [dev newCommandQueue];
        auto cb = [q commandBuffer];
        auto enc = [cb renderCommandEncoderWithDescriptor:pass];
        assert(enc);
        [enc setRenderPipelineState:fs];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc setRenderPipelineState:cs];
        id<MTLBuffer> dst[2];
        for (unsigned k = 0; k < 2; ++k) {
            dst[k] = [dev newBufferWithLength:64 * 32 * 4 options:MTLResourceStorageModeShared];
            assert(dst[k]);
            memset(dst[k].contents, 0xff, dst[k].length);
            [enc setTileBuffer:dst[k] offset:0 atIndex:0];
            [enc dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            NSLog(@"%@", cb.error);
            return 2;
        }
        for (unsigned k = 0; k < 2; ++k)
            for (unsigned i = 0; i < 2048; ++i) {
                const unsigned got = ((unsigned *)dst[k].contents)[i];
                const unsigned want = i % 64 + 1000 * (i / 64) + k;
                if (got != want) {
                    fprintf(stderr, "dispatch %u pixel %u: %u != %u\n", k, i, got, want);
                    return 3;
                }
            }
        printf("%s PASS memoryless 64x32 fragment -> consume & update -> consume: 4096 values\n", dev.name.UTF8String);
    }
}
