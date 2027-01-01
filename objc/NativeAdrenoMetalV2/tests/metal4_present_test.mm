// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Metal/Metal.h>
#include <cassert>
#include <atomic>
#include <cstdio>
#include <time.h>
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" void nm_test_display_delay(unsigned);
@protocol Deferred
- (void)commitBlock:(dispatch_block_t)handler;
@end
static double now() { return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) / 1e6; }
@interface SlowDrawable : NSObject <MTLDrawable>
@property (strong) id<MTLTexture> texture;
@property (strong) id<Deferred> queue;
@property (copy) dispatch_block_t show;
@property BOOL reject;
@end
@implementation SlowDrawable
- (void)signalOnCommandQueue:(id<Deferred>)q {
    if (self.reject) [NSException raise:NSInvalidArgumentException format:@"test failure"];
    self.queue = q;
}
- (void)present {
    [self.queue commitBlock:self.show];
}
- (void)presentAtTime:(CFTimeInterval)t {
    (void)t;
    [self present];
}
- (void)presentAfterMinimumDuration:(CFTimeInterval)t {
    (void)t;
    [self present];
}
- (void)addPresentedHandler:(MTLDrawablePresentedHandler)h {
    (void)h;
    [NSException raise:NSInvalidArgumentException format:@"test only"];
}
- (CFTimeInterval)presentedTime {
    return 0;
}
- (NSUInteger)drawableID {
    return 1;
}
@end
int main() {
    @autoreleasepool {
        auto d = nm_v2_create_host_test_device();
        auto q = [d newMTL4CommandQueue];
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                     width:64
                                                                    height:64
                                                                 mipmapped:NO];
        td.storageMode = MTLStorageModeShared;
        td.usage = MTLTextureUsageRenderTarget;
        auto make = [&] {
            auto x = [SlowDrawable new];
            x.texture = [d newTextureWithDescriptor:td];
            assert(x.texture);
            return x;
        };
        auto retry = make();
        retry.reject = YES;
        bool caught = false;
        @try {
            [q signalDrawable:retry];
        } @catch (NSException *) { caught = true; }
        assert(caught);
        retry.reject = NO;
        [q signalDrawable:retry];
        auto done = dispatch_semaphore_create(0);
        retry.show = ^{ dispatch_semaphore_signal(done); };
        [retry present];
        assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)));
        nm_test_display_delay(50);
        __block int seq = 0;
        for (int i = 0; i < 3; i++) {
            auto x = make();
            [q waitForDrawable:x];
            double start = now();
            [q signalDrawable:x];
            double ms = now() - start;
            x.show = ^{
                double delay = now() - start;
                assert(delay >= 49.99 && seq++ == i);
                printf("frame %d return %.3f ms shown %.3f ms\n", i, ms, delay);
                dispatch_semaphore_signal(done);
            };
            [x present];
            assert(ms < 1);
        }
        for (int i = 0; i < 3; i++)
            assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)));
        assert(seq == 3);
        puts("PASS FIFO + failed signal retry");
    }
}
