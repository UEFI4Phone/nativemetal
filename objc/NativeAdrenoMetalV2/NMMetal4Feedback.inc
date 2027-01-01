// Copyright (c) 2026, UniXNU contributors. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adapted from DinnerABC, UniXNU/NativeMetal PR #167, 17aedcc2353440640cb7e1d4464b959206e66912,
// NativeAdrenoMetalV2_MTL4.inc (commit feedback dispatcher). See repository LICENSE.
// Metal 4 submits an atomic batch as one legacy CB. Use that CB's own times, not host wall time.
@interface NM4CommitFeedback : NSObject <MTL4CommitFeedback>
@property (nonatomic, strong) NSError *error;
@property (nonatomic) CFTimeInterval GPUStartTime;
@property (nonatomic) CFTimeInterval GPUEndTime;
@end
@implementation NM4CommitFeedback
@end

struct NM4CommitHandlers {
    id receiver = nil;
    static SEL getSelector() { return sel_registerName("commitFeedbackDispatch"); }
    static SEL setSelector() { return sel_registerName("setCommitFeedbackDispatch:"); }
    static SEL executeSelector() { return sel_registerName("executeBlocksWithCommitFeedback:"); }
    explicit NM4CommitHandlers(MTL4CommitOptions *opts) {
        // The public API registers handlers but does not expose them to a driver.
        // Check the SDK bridge before taking ownership; never silently drop feedback.
        nm4_require([opts isKindOfClass:MTL4CommitOptions.class] && [opts respondsToSelector:getSelector()] &&
                        [opts respondsToSelector:setSelector()],
                    @"commit feedback unavailable on this runtime");
        receiver = ((id (*)(id, SEL))objc_msgSend)(opts, getSelector());
        nm4_require(!receiver || [receiver respondsToSelector:executeSelector()], @"invalid feedback dispatcher");
    }
    void detach(MTL4CommitOptions *opts) const { ((void (*)(id, SEL, id))objc_msgSend)(opts, setSelector(), nil); }
    void restore(MTL4CommitOptions *opts) const {
        ((void (*)(id, SEL, id))objc_msgSend)(opts, setSelector(), receiver);
    }
    nm4::BatchFeedback makeFeedback(dispatch_queue_t target) const {
        id sink = receiver;
        return ^(nm4::Error code, NSError *err, CFTimeInterval start, CFTimeInterval end) {
            NM4CommitFeedback *feedback = [NM4CommitFeedback new];
            feedback.GPUStartTime = start;
            feedback.GPUEndTime = end;
            feedback.error = err;
            if (!err && code != nm4::Error::ok) {
                feedback.error =
                    [NSError errorWithDomain:MTL4CommandQueueErrorDomain
                                        code:MTL4CommandQueueErrorInternal
                                    userInfo:@{NSLocalizedDescriptionKey : @"Metal 4 submission did not complete"}];
            }
            dispatch_block_t invoke = ^{ ((void (*)(id, SEL, id))objc_msgSend)(sink, executeSelector(), feedback); };
            // Already on the queue domain's private serial feedback queue.
            if (target)
                dispatch_async(target, invoke);
            else
                invoke();
        };
    }
};
