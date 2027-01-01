// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <atomic>
#ifdef NDEBUG
#error feedback validation requires assertions
#endif
#if NM_V2_HOST_TEST
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
#endif
static int specific;
static void verify(id<MTLDevice> d, bool custom) {
    auto desc = [MTL4CommandQueueDescriptor new];
    desc.label = @"feedback";
    auto target = dispatch_queue_create("metal4.test.feedback", DISPATCH_QUEUE_SERIAL);
    dispatch_queue_set_specific(target, &specific, &specific, nullptr);
    if (custom) desc.feedbackQueue = target;
    NSError *err = nil;
    auto q = [d newMTL4CommandQueueWithDescriptor:desc error:&err];
    assert(q && !err && [q.label isEqualToString:desc.label]);
    // SDK declares this field assign. Drop the descriptor's reference while
    // both our local target and the queue's retained copy are alive.
    if (custom) desc.feedbackQueue = nil;
    auto alloc = [d newCommandAllocator];
    auto opts = [MTL4CommitOptions new];
    auto done = dispatch_semaphore_create(0);
    constexpr unsigned batches = 32;
    __block unsigned events = 0;
    __block id<MTL4CommitFeedback> previous = nil;
    // Prevent any custom callbacks from running until options have been reused.
    if (custom) dispatch_suspend(target);
    for (unsigned i = 0; i < batches; ++i) {
        @autoreleasepool {
            id<MTL4CommandBuffer> cbs[] = {[d newCommandBuffer], [d newCommandBuffer]};
            for (auto cb : cbs) {
                [cb beginCommandBufferWithAllocator:alloc];
                [cb endCommandBuffer];
            }
            for (unsigned h = 0; h < 2; ++h) {
                [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
                    assert(!feedback.error);
                    assert(feedback.GPUStartTime >= 0 && feedback.GPUEndTime >= feedback.GPUStartTime);
                    assert((dispatch_get_specific(&specific) == &specific) == custom);
                    assert(events / 2 == i);  // batches are ordered; handlers within one batch share feedback.
                    assert((events % 2 == 1) == (feedback == previous));
                    ++events;
                    previous = feedback;
                    dispatch_semaphore_signal(done);
                }];
            }
#if NM_V2_HOST_TEST
            if (i == 0) {
                id<MTL4CommandBuffer> bad[] = {cbs[0], cbs[0]};
                bool refused = false;
                @try {
                    [q commit:bad count:2 options:opts];
                } @catch (NSException *) { refused = true; }
                assert(refused);
            }
#endif
            [q commit:cbs count:2 options:opts];
        }
    }
    opts = nil;
    if (custom) dispatch_resume(target);
    for (unsigned i = 0; i < 2 * batches; ++i)
        assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)));
    assert(events == 2 * batches);
    printf("PASS: %s queue, 32 x 2-CB batches, 64 ordered handlers, options reuse\n", custom ? "custom" : "default");
}
int main() {
    @autoreleasepool {
#if NM_V2_HOST_TEST
        auto d = nm_v2_create_host_test_device();
        if (!getenv("NM_METAL4")) {
            NSError *e = nil;
            assert(![d newMTL4CommandQueueWithDescriptor:[MTL4CommandQueueDescriptor new] error:&e] && e);
            puts("PASS: descriptor queue disabled by default");
            return 0;
        }
#else
        auto d = MTLCreateSystemDefaultDevice();
#endif
        assert(d);
        verify(d, true);
        verify(d, false);
    }
}
