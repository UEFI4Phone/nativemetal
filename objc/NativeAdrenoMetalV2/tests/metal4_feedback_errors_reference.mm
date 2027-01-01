// SPDX-License-Identifier: BSD-2-Clause-Patent
// Standalone completion fixture: injected legacy failures, real Apple option blocks.
#include "../NMMetal4Queue.hpp"
#include <objc/message.h>
#include <cassert>
#include <cstdio>
static void nm4_require(bool ok, NSString *) { assert(ok); }
#include "../NMMetal4Feedback.inc"

@interface FailedSubmission : NSObject
@property (nonatomic, strong) NSError *error;
@property (nonatomic, copy) MTLCommandBufferHandler handler;
@end
@implementation FailedSubmission
- (MTLCommandBufferStatus)status {
    return MTLCommandBufferStatusError;
}
- (CFTimeInterval)GPUStartTime {
    return 1.25;
}
- (CFTimeInterval)GPUEndTime {
    return 1.5;
}
- (void)addCompletedHandler:(MTLCommandBufferHandler)handler {
    self.handler = handler;
}
- (void)commit {
    self.handler((id<MTLCommandBuffer>)(id)self);
    self.handler = nil;
}
@end
@interface FailureQueue : NSObject
@property (nonatomic, strong) NSError *next;
@end
@implementation FailureQueue
- (id<MTLCommandBuffer>)commandBuffer {
    auto cb = [FailedSubmission new];
    cb.error = self.next;
    return (id<MTLCommandBuffer>)(id)cb;
}
@end
int main() {
    @autoreleasepool {
        using namespace nm4;
        FailureQueue *source = [FailureQueue new];
        Queue q((id<MTLCommandQueue>)(id)source);
        auto pool = std::make_shared<Queue::Allocator>(q);
        auto options = [MTL4CommitOptions new];
        auto done = dispatch_semaphore_create(0);
        __block int calls = 0;
        for (int i = 0; i < 2; ++i) {
            NSError *expected = i ? [NSError errorWithDomain:@"fixture" code:7 userInfo:nil] : nil;
            source.next = expected;
            auto b = std::make_shared<Queue::Buffer>(q);
            assert(b->begin(pool) == Error::ok);
            assert(b->end() == Error::ok);
            [options addFeedbackHandler:^(id<MTL4CommitFeedback> f) {
                assert(f.GPUStartTime == 1.25 && f.GPUEndTime == 1.5);
                if (expected)
                    assert(f.error == expected);
                else
                    assert([f.error.domain isEqualToString:MTL4CommandQueueErrorDomain] &&
                           f.error.code == MTL4CommandQueueErrorInternal);
                assert(++calls == i + 1);
                dispatch_semaphore_signal(done);
            }];
            NM4CommitHandlers handlers(options);
            assert(handlers.receiver);
            handlers.detach(options);
            assert(q.commitBatch({b}, nil, handlers.makeFeedback(nil)) == Error::ok);
            assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC)));
            assert(b->status() == Phase::failed && pool->reset() == Error::ok);
        }
        puts("PASS: explicit NSError preserved and missing error synthesized; batch failed; timestamps forwarded");
    }
}
