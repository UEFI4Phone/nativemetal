// SPDX-License-Identifier: BSD-2-Clause-Patent
// Metal 4 does not present. The owner calls present after signalDrawable:.
// CAMetalLayer acquisition is the display-release boundary on this backend.
static NMV2Texture *nmAcquiredTexture(id<MTLDrawable> drawable, id<MTLDevice> device) {
    nm4_require(drawable && [drawable respondsToSelector:@selector(texture)] &&
                    [drawable respondsToSelector:@selector(present)],
                @"requires an acquired layer drawable");
    id tex = ((id (*)(id, SEL))objc_msgSend)(drawable, @selector(texture));
    nm4_require([tex isKindOfClass:NMV2Texture.class] && [tex device] == device,
                @"drawable texture belongs to another device");
    if ([drawable respondsToSelector:@selector(presentedTime)])
        nm4_require(drawable.presentedTime == 0, @"drawable already presented");
    return (NMV2Texture *)tex;
}
- (void)waitForDrawable:(id<MTLDrawable>)drawable {
    auto tex = nmAcquiredTexture(drawable, self.device);
    SEL wait = sel_registerName("waitOnCommandQueue:");
    if ([drawable respondsToSelector:wait]) {
        ((void (*)(id, SEL, id))objc_msgSend)(drawable, wait, self);
        return;
    }
    // nextDrawable has already acquired the display lease. Record the
    // backing dependency on our queue, without waiting on the caller thread.
    id<MTLCommandBuffer> b = [domain->legacy commandBuffer];
    nm4_require([b isKindOfClass:NMV2CommandBuffer.class], @"drawable acquire buffer unavailable");
    auto cb = (NMV2CommandBuffer *)b;
    std::vector<NMV2CmdPhysAccess> accesses;
    nm_v2_append_texture_accesses(accesses, tex, YES);
    if (!accesses.empty())
        nm4_require([cb _recordCommandAccesses:accesses allowSplit:NO outDidSplit:nullptr],
                    @"drawable acquisition conflict");
    [cb->_retainedObjects addObject:drawable];
    [cb commit];
}
// 24A446 QuartzCore: signalOnCommandQueue: schedules its shared event.
// layer_private_present sends commitBlock: after signalDrawable:. Each
// callback inherits the previous ticket, even if completion arrives early.
- (void)commitBlock:(dispatch_block_t)block {
    nm4_require(block != nil, @"nil drawable completion");
    auto next = [NMDisplayTicket new];
    dispatch_group_enter(next->group);
    NMDisplayTicket *prev = nil;
    NMV2_LOCK_RAW(displayLock) {
        prev = tailDisplay;
        tailDisplay = next;
    }
    dispatch_block_t copied = [block copy];
    auto invoke = ^{
        if (!prev || !prev->failed)
            copied();
        else
            NSLog(@"Metal 4 display handoff failed");
        dispatch_group_leave(next->group);
    };
    auto q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    if (prev)
        dispatch_group_notify(prev->group, q, invoke);
    else
        dispatch_async(q, invoke);
}
- (void)signalDrawable:(id<MTLDrawable>)drawable {
    auto tex = nmAcquiredTexture(drawable, self.device);
    static char key;
    static NMV2Lock lock{};
    auto ticket = [NMDisplayTicket new];
    bool duplicate = false;
    NMV2_LOCK_RAW(lock) { duplicate = objc_getAssociatedObject(drawable, &key) != nil; }
    nm4_require(!duplicate, @"drawable already signalled");
    auto fail = ^{
        NMV2_LOCK_RAW(lock) {
            if (objc_getAssociatedObject(drawable, &key) == ticket)
                objc_setAssociatedObject(drawable, &key, nil, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        }
    };
    id<MTLCommandBuffer> b = [domain->legacy commandBuffer];
    if (![b isKindOfClass:NMV2CommandBuffer.class] || !tex->_res.token_id) {
        fail();
        nm4_require(false, @"drawable backing unavailable");
    }
    auto cb = (NMV2CommandBuffer *)b;
    [cb _enqueuePresentDrawable:drawable mode:kNMV2SignalOnly param:0];
    if (cb.error) {
        fail();
        nm4_require(false, cb.error.localizedDescription);
    }
    dispatch_group_enter(ticket->group);
    NMV2_LOCK_RAW(displayLock) {
        auto prior = tailDisplay;
        tailDisplay = ticket;
        if (prior) {
            dispatch_group_enter(ticket->group);
            dispatch_group_notify(prior->group, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                                  ^{ dispatch_group_leave(ticket->group); });
        }
    }
    [cb addCompletedHandler:^(id<MTLCommandBuffer> work) {
        NMV2_LOCK_RAW(lock) { ticket->failed = work.error != nil || work.status != MTLCommandBufferStatusCompleted; }
        if (ticket->failed) fail();
#if NM_V2_HOST_TEST
        if (unsigned ms = mockDisplayDelay.load()) {
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, ms * NSEC_PER_MSEC),
                           dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                           ^{ dispatch_group_leave(ticket->group); });
            return;
        }
#endif
        dispatch_group_leave(ticket->group);
    }];
    [cb commit];
    if (cb.error) {
        fail();
        nm4_require(false, cb.error.localizedDescription);
    }
    SEL signal = sel_registerName("signalOnCommandQueue:");
    if ([drawable respondsToSelector:signal]) ((void (*)(id, SEL, id))objc_msgSend)(drawable, signal, self);
    // Synchronous failures (including a throwing drawable) leave no marker.
    NMV2_LOCK_RAW(lock) {
        duplicate = objc_getAssociatedObject(drawable, &key) != nil;
        if (!duplicate && !ticket->failed)
            objc_setAssociatedObject(drawable, &key, ticket, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    nm4_require(!duplicate, @"drawable already signalled");
}
