// SPDX-License-Identifier: BSD-2-Clause-Patent
// NMV2 host mock checks adapter entry and submission; no simulated pixel claims.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cassert>
#include <cstdio>
#include <cstring>
#ifdef NDEBUG
#error Assertions must stay active
#endif
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
@protocol BlitCommit
- (void)nm4_commit:(const id<MTL4CommandBuffer> *)batch count:(NSUInteger)n completion:(void (^)(NSError *))done;
@end
int main() {
    @autoreleasepool {
        auto d = nm_v2_create_host_test_device();
        assert(d);
        auto q = [d newMTL4CommandQueue];
        auto alloc = [d newCommandAllocator];
        auto cb = [d newCommandBuffer];
        if (!getenv("NM_METAL4") || strcmp(getenv("NM_METAL4"), "1")) {
            assert(!q && !cb && !alloc);
            puts("PASS Metal 4 default-off");
            return 0;
        }
        assert(q && alloc && cb);
        auto src = [d newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        auto dst = [d newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                     width:16
                                                                    height:16
                                                                 mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        auto a = [d newTextureWithDescriptor:td], b = [d newTextureWithDescriptor:td];
        assert(src && dst && a && b);
        [cb beginCommandBufferWithAllocator:alloc];
        auto e = [cb computeCommandEncoder];
        assert(e);
        bool bad = false;
        @try {
            [e copyFromBuffer:src sourceOffset:NSUIntegerMax toBuffer:dst destinationOffset:0 size:4];
        } @catch (NSException *err) { bad = [err.name isEqualToString:NSInvalidArgumentException]; }
        assert(bad);
        [e fillBuffer:src range:NSMakeRange(0, 4096) value:0x31];
        [e copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:4096];
        [e copyFromBuffer:dst
                   sourceOffset:0
              sourceBytesPerRow:256
            sourceBytesPerImage:0
                     sourceSize:MTLSizeMake(16, 16, 1)
                      toTexture:a
               destinationSlice:0
               destinationLevel:0
              destinationOrigin:MTLOriginMake(0, 0, 0)];
        [e copyFromTexture:a toTexture:b];
        [e copyFromTexture:b
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(16, 16, 1)
                            toBuffer:src
                   destinationOffset:0
              destinationBytesPerRow:256
            destinationBytesPerImage:0];
        [e endEncoding];
        [cb endCommandBuffer];
        auto done = dispatch_semaphore_create(0);
        [(id<BlitCommit>)q nm4_commit:&cb
                                count:1
                           completion:^(NSError *err) {
                               if (err) NSLog(@"%@", err);
                               assert(!err);
                               dispatch_semaphore_signal(done);
                           }];
        assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)));
        [alloc reset];
        puts("PASS NMV2 Metal 4: invalid range refusal, fill, buffer and 2D texture copies, submit, reset");
    }
}
