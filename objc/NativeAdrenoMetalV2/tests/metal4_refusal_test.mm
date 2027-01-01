// SPDX-License-Identifier: BSD-2-Clause-Patent
// With the driver on the host: verify the public encoder will not commit a prefix
// after the second draw is rejected, even with a sealed sibling in the batch.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <atomic>
#include <memory>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef NDEBUG
#error This test requires assertions.
#endif
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
@protocol NM4RenderFeedback
- (void)nm4_commit:(const id<MTL4CommandBuffer> *)buffers count:(NSUInteger)count completion:(void (^)(NSError *))done;
@end

static void refused(void (^call)(void)) {
    bool rejected = false;
    @try {
        call();
    } @catch (NSException *ex) {
        assert([ex.name isEqualToString:NSInvalidArgumentException]);
        rejected = true;
    }
    assert(rejected);
}

int main() {
    @autoreleasepool {
        auto d = nm_v2_create_host_test_device();
        assert(d);
        auto q = [d newMTL4CommandQueue];
        if (!getenv("NM_METAL4") || strcmp(getenv("NM_METAL4"), "1")) {
            assert(!q);
            puts("PASS Metal 4 queue absent by default");
            return 0;
        }
        assert(q);
        NSError *error = nil;
        auto library = [d newLibraryWithSource:@R"(
        #include <metal_stdlib>
        using namespace metal;
        vertex float4 v(uint n [[vertex_id]]) {
            return float4(n==1 ? 3:-1, n==2 ? 3:-1, 0, 1);
        }
        fragment float4 f() { return float4(1); }
    )" options:nil error:&error];
        assert(library && !error);
        auto pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [library newFunctionWithName:@"v"];
        pd.fragmentFunction = [library newFunctionWithName:@"f"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        auto p = [d newRenderPipelineStateWithDescriptor:pd error:&error];
        assert(p && !error);
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                     width:32
                                                                    height:16
                                                                 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        auto pass = [MTL4RenderPassDescriptor new];
        pass.colorAttachments[0].texture = [d newTextureWithDescriptor:td];
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        auto ib = [d newBufferWithLength:16 options:MTLResourceStorageModeShared];
        assert(ib.gpuAddress);
        for (unsigned kind = 0; kind < 2; ++kind) {
            @autoreleasepool {
                auto pool = [d newCommandAllocator];
                auto good = [d newCommandBuffer];
                auto bad = [d newCommandBuffer];
                [good beginCommandBufferWithAllocator:pool];
                [good endCommandBuffer];
                [bad beginCommandBufferWithAllocator:pool];
                auto enc = [bad renderCommandEncoderWithDescriptor:pass];
                assert(enc);
                [enc setRenderPipelineState:p];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                if (!kind) {
                    refused(
                        ^{ [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:NSUIntegerMax vertexCount:3]; });
                } else {
                    refused(^{
                        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                        indexCount:3
                                         indexType:MTLIndexTypeUInt16
                                       indexBuffer:ib.gpuAddress
                                 indexBufferLength:4];
                    });
                }
                // A subsequent valid draw must not recover a partial render encoder.
                refused(^{ [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3]; });
                refused(^{ [enc endEncoding]; });
                refused(^{ [bad endCommandBuffer]; });
                auto callbacks = std::make_shared<std::atomic<unsigned>>(0u);
                id<NM4RenderFeedback> feedback = (id<NM4RenderFeedback>)q;
                refused(^{
                    id<MTL4CommandBuffer> batch[] = {good, bad};
                    [feedback nm4_commit:batch
                                   count:2
                              completion:^(NSError *err) {
                                  (void)err;
                                  callbacks->fetch_add(1);
                              }];
                });
                assert(!callbacks->load());
                // Atomic rejection must leave good sealed; it can still complete once.
                auto sem = dispatch_semaphore_create(0);
                [feedback nm4_commit:&good
                               count:1
                          completion:^(NSError *err) {
                              assert(!err);
                              callbacks->fetch_add(1);
                              dispatch_semaphore_signal(sem);
                          }];
                assert(dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);
                assert(callbacks->load() == 1);
            }
        }
        puts("PASS invalid second primitive/indexed draw: no prefix seal, batch rejected, good sibling resubmits "
             "exactly once");
    }
}
