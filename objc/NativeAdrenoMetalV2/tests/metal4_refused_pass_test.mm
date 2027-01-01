// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Metal/Metal.h>
#include <cassert>
#include <cstdio>
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
int main() {
    @autoreleasepool {
        auto d = nm_v2_create_host_test_device();
        auto q = [d newMTL4CommandQueue];
        auto b = [d newCommandBuffer];
        auto a = [d newCommandAllocator];
        [b beginCommandBufferWithAllocator:a];
        __block NSString *reason = nil;
        @try {
            [b renderCommandEncoderWithDescriptor:[MTL4RenderPassDescriptor new]];
        } @catch (NSException *e) { reason = e.reason; }
        assert([reason containsString:@"missing render target"]);
        [b endCommandBuffer];
        auto done = dispatch_semaphore_create(0);
        auto o = [MTL4CommitOptions new];
        [o addFeedbackHandler:^(id<MTL4CommitFeedback> f) {
            assert(f.error && [reason containsString:f.error.localizedDescription]);
            dispatch_semaphore_signal(done);
        }];
        [q commit:&b count:1 options:o];
        assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5000000000)));
        [a reset];
        [b beginCommandBufferWithAllocator:a];
        [b endCommandBuffer];
        [q commit:&b count:1];
        puts("PASS invalid descriptor: immediate reason + error feedback + reset");
    }
}
