// SPDX-License-Identifier: BSD-2-Clause-Patent
// The GPU work of some frames fails after signalDrawable: has returned. The frames after it must still be shown, in order.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <atomic>
#include <time.h>
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
static std::atomic<bool> gFail{false};
static IMP oldError;
static id failing(id self, SEL s) {
    if (gFail && !NSThread.isMainThread) return [NSError errorWithDomain:@"test" code:1 userInfo:nil];
    return ((id (*)(id, SEL))oldError)(self, s);
}
@protocol Deferred
- (void)commitBlock:(dispatch_block_t)b;
@end
@interface Frame : NSObject <MTLDrawable>
@property (strong) id<MTLTexture> texture;
@property (strong) id<Deferred> q;
@property (copy) dispatch_block_t show;
@end
@implementation Frame
- (void)signalOnCommandQueue:(id<Deferred>)q {
    self.q = q;
}
- (void)present {
    [self.q commitBlock:self.show];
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
        if (!q) {
            puts("no Metal 4 queue");
            return 1;
        }
        Method m = class_getInstanceMethod(NSClassFromString(@"NMV2CommandBuffer"), @selector(error));
        oldError = method_setImplementation(m, (IMP)failing);
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                     width:64
                                                                    height:64
                                                                 mipmapped:NO];
        td.storageMode = MTLStorageModeShared;
        td.usage = MTLTextureUsageRenderTarget;
        NSMutableString *order = [NSMutableString new];
        NSMutableArray *all = [NSMutableArray new];
        for (int i = 0; i < 8; ++i) {
            auto f = [Frame new];
            f.texture = [d newTextureWithDescriptor:td];
            [all addObject:f];
            f.show = ^{
                @synchronized(order) {
                    [order appendFormat:@"%d ", i];
                }
            };
            gFail = i == 2 || i == 5;
            @try {
                [q waitForDrawable:f];
                [q signalDrawable:f];
            } @catch (NSException *e) { printf("frame %d: %s\n", i, e.reason.UTF8String); }
            [f present];
            usleep(60000);
            gFail = false;
        }
        usleep(300000);
        @synchronized(order) {
            printf("shown: %s(frames 2 and 5 failed on the GPU)\n", order.UTF8String);
        }
        Frame *f = all[2];
        @try {
            [q signalDrawable:f];
            [f present];
            usleep(100000);
            @synchronized(order) {
                printf("frame 2 again: %s\n", order.UTF8String);
                return [order isEqualToString:@"0 1 3 4 6 7 2 "] ? 0 : 1;
            }
        } @catch (NSException *e) { printf("frame 2 again: %s\n", e.reason.UTF8String); }
        return 1;
    }
}
