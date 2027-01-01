// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <initializer_list>
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#define CHECK(c)                                                                                                       \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            NSLog(@"FAIL %s line %d %@", #c, __LINE__, err);                                                           \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)
int main() {
    @autoreleasepool {
        NSError *err = nil;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        CHECK(dev);
        NSString *source =
            [NSString stringWithContentsOfFile:[[@(__FILE__) stringByDeletingLastPathComponent]
                                                   stringByAppendingPathComponent:@"indirect_commands.metal"]
                                      encoding:NSUTF8StringEncoding
                                         error:&err];
        CHECK(source);
        auto lib = [dev newLibraryWithSource:source options:nil error:&err];
        CHECK(lib);
        NSLog(@"%@", dev.name);
        auto encode = [lib newFunctionWithName:@"encode"];
        auto writer = [dev newComputePipelineStateWithFunction:encode error:&err];
        CHECK(writer);
        auto pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"vs"];
        pd.fragmentFunction = [lib newFunctionWithName:@"fs"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatR32Uint;
        pd.supportIndirectCommandBuffers = YES;
        auto rp = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
        CHECK(rp);
        auto cd = [MTLComputePipelineDescriptor new];
        cd.computeFunction = [lib newFunctionWithName:@"work"];
        cd.supportIndirectCommandBuffers = YES;
        auto cp = [dev newComputePipelineStateWithDescriptor:cd options:0 reflection:nil error:&err];
        CHECK(cp);
        auto queue = [dev newCommandQueue];
#include "indirect_draws.inc"
        uint16_t idx[] = {2, 1, 0, 0};
        auto indices = [dev newBufferWithBytes:idx length:sizeof(idx) options:0];
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                     width:4
                                                                    height:1
                                                                 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModeShared;
        auto target = [dev newTextureWithDescriptor:td];
        CHECK(target && indices);
        enum {
            Compute = 1,
            OwnPipeline = 2,
            OwnBuffers = 4,
            IndexedOrThreads = 8,
            Empty = 16,
            Middle = 32,
            Dynamic = 64,
            Split = 128
        };
        for (unsigned f : {0u, 2u, 4u, 6u, 8u, 14u, 16u, 32u, 64u, 128u, 1u, 5u, 7u, 13u, 15u, 21u, 37u, 71u, 135u})
            @autoreleasepool {
                auto d = [MTLIndirectCommandBufferDescriptor new];
                bool compute = f & Compute;
                d.commandTypes =
                    compute ? (f & IndexedOrThreads ? MTLIndirectCommandTypeConcurrentDispatchThreads
                                                    : MTLIndirectCommandTypeConcurrentDispatch)
                            : (f & IndexedOrThreads ? MTLIndirectCommandTypeDrawIndexed : MTLIndirectCommandTypeDraw);
                d.inheritPipelineState = !(f & OwnPipeline);
                d.inheritBuffers = !(f & OwnBuffers);
                d.maxKernelBufferBindCount = compute && !d.inheritBuffers;
                d.maxVertexBufferBindCount = !compute && !d.inheritBuffers;
                auto icb = [dev newIndirectCommandBufferWithDescriptor:d maxCommandCount:4 options:0];
                auto ae = [encode newArgumentEncoderWithBufferIndex:0];
                auto args = [dev newBufferWithLength:ae.encodedLength options:0];
                auto result = [dev newBufferWithLength:64 options:0];
                auto range = [dev newBufferWithLength:8 options:0];
                CHECK(icb && ae && args && result && range);
                [ae setArgumentBuffer:args offset:0];
                [ae setIndirectCommandBuffer:icb atIndex:0];
                [ae setRenderPipelineState:rp atIndex:1];
                [ae setComputePipelineState:cp atIndex:2];
                auto cb = [queue commandBuffer];
                auto w = [cb computeCommandEncoder];
                [w setComputePipelineState:writer];
                [w setBuffer:args offset:0 atIndex:0];
                [w setBuffer:result offset:0 atIndex:1];
                [w setBuffer:indices offset:0 atIndex:2];
                [w setBuffer:range offset:0 atIndex:3];
                [w setBytes:&f length:4 atIndex:4];
                [w useResource:icb usage:MTLResourceUsageWrite];
                [w dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
                [w endEncoding];
                if (f & Split) {
                    [cb commit];
                    [cb waitUntilCompleted];
                    err = cb.error;
                    CHECK(cb.status == MTLCommandBufferStatusCompleted);
                    cb = [queue commandBuffer];
                }
                NSRange span =
                    (f & (Middle | Dynamic)) ? NSMakeRange(1, 2) : NSMakeRange(0, compute && d.inheritBuffers ? 1 : 4);
                auto execute = [&](auto e) {
                    if (f & Dynamic)
                        [e executeCommandsInBuffer:icb indirectBuffer:range indirectBufferOffset:0];
                    else
                        [e executeCommandsInBuffer:icb withRange:span];
                    [e endEncoding];
                };
                if (compute) {
                    auto e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    if (d.inheritPipelineState) [e setComputePipelineState:cp];
                    [e useResource:result usage:MTLResourceUsageWrite];
                    if (d.inheritBuffers) [e setBuffer:result offset:0 atIndex:0];
                    execute(e);
                } else {
                    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
                    pass.colorAttachments[0].texture = target;
                    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
                    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
                    auto e = [cb renderCommandEncoderWithDescriptor:pass];
                    if (d.inheritPipelineState) [e setRenderPipelineState:rp];
                    if (d.inheritBuffers) [e setVertexBuffer:result offset:0 atIndex:0];
                    [e useResource:result usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
                    [e useResource:indices usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
                    execute(e);
                }
                [cb commit];
                [cb waitUntilCompleted];
                err = cb.error;
                CHECK(cb.status == MTLCommandBufferStatusCompleted);
                uint32_t pixels[4];
                if (!compute)
                    [target getBytes:pixels bytesPerRow:16 fromRegion:MTLRegionMake2D(0, 0, 4, 1) mipmapLevel:0];
                printf("%02x:", f);
                for (unsigned i = 0; i < 4; ++i) {
                    bool active = NSLocationInRange(i, span) && !(i == 1 && (f & Empty));
                    for (unsigned j = 0; j < (compute ? 4 : 1); ++j) {
                        unsigned value = compute ? ((uint32_t *)result.contents)[4 * i + j] : pixels[i];
                        printf(" %u", value);
                        CHECK(value == (active ? (compute ? 101 + j : 73) : 0));
                    }
                }
                puts(" OK");
            }
    }
}
