// Copyright (c) 2026, UniXNU contributors. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adapted from DinnerABC, UniXNU/NativeMetal #167, commit 17aedcc2,
// NativeAdrenoMetalV2_MTL4.inc (see repository LICENSE).
// All queues from the same NM4Domain share a legacy queue. Registering sets
// on it directly would leak queue A's sets into queue B's unrelated submits.
// A queue facade owns its own list, bound to each legacy CB at commit instead.

static NSArray<id<MTLResidencySet>> *nm4CheckedSets(id<MTLDevice> dev, const id<MTLResidencySet> *sets, NSUInteger n) {
    nm4_require(!n || (sets && n <= NSUIntegerMax / sizeof(id)), @"invalid residency array");
    if (!n) return nil;
    auto list = [NSMutableOrderedSet<id<MTLResidencySet>> orderedSet];
    for (NSUInteger i = 0; i < n; ++i) {
        id<MTLResidencySet> s = sets[i];
        nm4_require([s isKindOfClass:NMV2ResidencySet.class] && s.device == dev, @"invalid or foreign residency set");
        [list addObject:s];
    }
    return [list.array copy];
}

struct NM4QueueResidency {
    using Sets = NSArray<id<MTLResidencySet>> *;
    std::mutex mutex;
    Sets members = nil;
    Sets snapshot() {
        std::lock_guard<std::mutex> lock(mutex);
        return members;
    }
    nm4::Error change(Sets list, bool add) {
        if (!list.count) return nm4::Error::ok;
        std::lock_guard<std::mutex> lock(mutex);
        NSMutableArray<id<MTLResidencySet>> *next = members ? [members mutableCopy] : [NSMutableArray array];
        for (id<MTLResidencySet> s in list) {
            NSUInteger pos = [next indexOfObjectIdenticalTo:s];
            if (add && pos == NSNotFound) {
                if (next.count >= 32) return nm4::Error::invalid;
                [next addObject:s];
            } else if (!add && pos != NSNotFound) {
                [next removeObjectAtIndex:pos];
            }
        }
        members = next.count ? [next copy] : nil;
        return nm4::Error::ok;
    }
};
