// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Metal/Metal.h>
#include <cassert>
#include <cstdio>
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
@interface ProbeSurface : NSObject <MTLDrawable>
@property (strong) id<MTLTexture> texture;
@property NSUInteger calls;
@end
@implementation ProbeSurface
- (void)present {
    ++_calls;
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
    if (_calls) h(self);
}
- (CFTimeInterval)presentedTime {
    return _calls ? 1 : 0;
}
- (NSUInteger)drawableID {
    return 1;
}
@end
int main() {
    @autoreleasepool {
        auto dev = nm_v2_create_host_test_device();
        auto q = [dev newMTL4CommandQueue];
        assert(q);
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                       width:64
                                                                      height:64
                                                                   mipmapped:NO];
        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        auto dr = [ProbeSurface new];
        dr.texture = [dev newTextureWithDescriptor:desc];
        [q waitForDrawable:dr];
        [q signalDrawable:dr];
        assert(!dr.calls);
        bool refused = false;
        @try {
            [q signalDrawable:dr];
        } @catch (NSException *) { refused = true; }
        assert(refused);
        [dr present];
        assert(dr.calls == 1);
        puts("PASS drawable handoff: client presents once");
    }
}
