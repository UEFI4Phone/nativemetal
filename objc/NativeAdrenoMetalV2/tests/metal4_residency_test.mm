// SPDX-License-Identifier: BSD-2-Clause-Patent
// Host-only NMV2 mock. Verify leases reach the actual legacy residency path,
// not merely that an adapter stored an NSArray or returned without raising.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <thread>
#ifdef NDEBUG
#error Assertions must stay active
#endif
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
@protocol ResidencyCommit
- (void)nm4_commit:(const id<MTL4CommandBuffer> *)batch count:(NSUInteger)n completion:(void (^)(NSError *))done;
@end
static bool leased(id<MTLBuffer> buf) {
    // Same observation as nmv2_objc_runtime_test's no-copy residency test;
    // the mock can use the atomic NMV2Buffer flag without managed pages.
    Ivar iv = class_getInstanceVariable(object_getClass(buf), "_gpuEverWritten");
    assert(iv);
    auto p = (const char *)(__bridge const void *)buf + ivar_getOffset(iv);
    return reinterpret_cast<const std::atomic<bool> *>(p)->load(std::memory_order_acquire);
}
static void rejects(void (^body)()) {
    bool bad = false;
    @try {
        body();
    } @catch (NSException *e) { bad = [e.name isEqualToString:NSInvalidArgumentException]; }
    assert(bad);
}
static id<MTLResidencySet> make(id<MTLDevice> d, id<MTLBuffer> buf = nil) {
    NSError *err = nil;
    auto s = [d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
    assert(s && !err && s.device == d);
    if (buf) {
        assert(!leased(buf));
        [s addAllocation:buf];
        [s commit];
        assert(s.allocationCount == 1);
    }
    return s;
}
static void submit(id<MTL4CommandQueue> q, id<MTL4CommandBuffer> cb, id<MTL4CommandBuffer> cb2 = nil) {
    auto done = dispatch_semaphore_create(0);
    id<MTL4CommandBuffer> batch[] = {cb, cb2};
    [(id<ResidencyCommit>)q nm4_commit:batch
                                 count:cb2 ? 2 : 1
                            completion:^(NSError *error) {
                                if (error) NSLog(@"%@", error);
                                assert(!error);
                                dispatch_semaphore_signal(done);
                            }];
    assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)));
}
int main() {
    @autoreleasepool {
        auto d = nm_v2_create_host_test_device();
        assert(d);
        auto a = [d newMTL4CommandQueue], b = [d newMTL4CommandQueue];
        auto pool = [d newCommandAllocator];
        auto cb = [d newCommandBuffer];
        if (!getenv("NM_METAL4") || strcmp(getenv("NM_METAL4"), "1")) {
            assert(!a && !b && !pool && !cb);
            puts("PASS default off");
            return 0;
        }
        auto other = nm_v2_create_host_test_device();
        assert(other && d != other);
        auto foreign = make(other);
        assert(a && b && a != b && pool && cb);
        auto newBuf = [&] { return [d newBufferWithLength:128 options:MTLResourceStorageModeShared]; };
        auto qBuf = newBuf(), cbBuf = newBuf(), batchBuf = newBuf(), badBuf = newBuf(), removedBuf = newBuf();
        auto queueSet = make(d, qBuf), local = make(d, cbBuf), second = make(d, batchBuf), bad = make(d, badBuf),
             removed = make(d, removedBuf);
        rejects(^{ [cb useResidencySet:local]; });
        [a addResidencySet:queueSet];
        id<MTLResidencySet> many[] = {queueSet, removed, removed};
        [a addResidencySets:many count:3];
        [a removeResidencySet:removed];
        rejects(^{
            id<MTLResidencySet> values[] = {bad, foreign};
            [a addResidencySets:values count:2];
        });
        rejects(^{
            id<MTLResidencySet> values[] = {queueSet, foreign};
            [a removeResidencySets:values count:2];
        });
        // The two facades intentionally share an underlying legacy queue.
        [cb beginCommandBufferWithAllocator:pool];
        [cb endCommandBuffer];
        submit(b, cb);
        assert(!leased(qBuf) && !leased(removedBuf) && !leased(badBuf));
        [pool reset];
        [cb beginCommandBufferWithAllocator:pool];
        rejects(^{
            id<MTLResidencySet> values[] = {bad, foreign};
            [cb useResidencySets:values count:2];
        });
        [cb useResidencySet:local];
        [cb endCommandBuffer];
        rejects(^{ [cb useResidencySet:bad]; });
        auto cb2 = [d newCommandBuffer];
        [cb2 beginCommandBufferWithAllocator:pool];
        id<MTLResidencySet> more[] = {local, second, second};
        [cb2 useResidencySets:more count:3];
        [cb2 endCommandBuffer];
        assert(!leased(qBuf) && !leased(cbBuf) && !leased(batchBuf));
        submit(a, cb, cb2);
        assert(leased(qBuf) && leased(cbBuf) && leased(batchBuf) && !leased(badBuf) && !leased(removedBuf));
        [a removeResidencySets:many count:3];
        // Existing set objects with newly committed buffers let us distinguish
        // a stale range from a correctly reset command buffer and queue.
        auto again = newBuf();
        for (id<MTLResidencySet> s in @[ queueSet, local, second ]) {
            [s addAllocation:again];
            [s commit];
        }
        [pool reset];
        [cb beginCommandBufferWithAllocator:pool];
        [cb endCommandBuffer];
        submit(a, cb);
        assert(!leased(again));
        for (unsigned i = 0; i < 31; i++) [a addResidencySet:make(d)];
        rejects(^{
            id<MTLResidencySet> values[] = {bad, removed};
            [a addResidencySets:values count:2];
        });
        [a addResidencySet:local];
        [a addResidencySet:local];
        rejects(^{ [a addResidencySet:bad]; });
        [pool reset];
        [cb beginCommandBufferWithAllocator:pool];
        [cb endCommandBuffer];
        submit(a, cb);
        assert(leased(again) && !leased(badBuf) && !leased(removedBuf));
        __weak id<MTLResidencySet> held;
        [pool reset];
        [cb beginCommandBufferWithAllocator:pool];
        @autoreleasepool {
            auto temp = make(d);
            held = temp;
            [cb useResidencySet:temp];
        }
        assert(held);
        [cb endCommandBuffer];
        submit(b, cb);
        // Test all three public commit paths with distinct never-used buffers.
        // At return NMV2 has already applied its residency leases synchronously.
        for (int path = 0; path < 3; path++) {
            auto qb = newBuf(), lb = newBuf();
            auto qs = make(d, qb), ls = make(d, lb);
            [b addResidencySet:qs];
            auto fresh = [d newCommandBuffer];
            auto dedicated = [d newCommandAllocator];
            [fresh beginCommandBufferWithAllocator:dedicated];
            [fresh useResidencySet:ls];
            [fresh endCommandBuffer];
            assert(!leased(qb) && !leased(lb));
            if (!path) {
                [b commit:&fresh count:1];
            } else {
                auto options = [MTL4CommitOptions new];
                auto ready = dispatch_semaphore_create(0);
                if (path == 2)
                    [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
                        assert(!feedback.error);
                        dispatch_semaphore_signal(ready);
                    }];
                [b commit:&fresh count:1 options:options];
                if (path == 2)
                    assert(!dispatch_semaphore_wait(ready, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)));
            }
            [b removeResidencySet:qs];
            assert(leased(qb) && leased(lb));
            printf("PASS public commit path=%d queue+command-buffer lease\n", path);
        }
        std::thread workers[4];
        for (int i = 0; i < 4; i++)
            workers[i] = std::thread([b, d] {
                @autoreleasepool {
                    auto s = make(d);
                    for (int n = 0; n < 128; n++) {
                        [b addResidencySet:s];
                        [b removeResidencySet:s];
                    }
                }
            });
        for (auto &w : workers) w.join();
        puts("PASS: NMV2 legacy leases, queue isolation, 2-CB union, hold/reset, duplicate and 32-limit, atomic "
             "foreign refusal, 4x128 concurrent queue cycles");
    }
}
