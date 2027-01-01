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
- (void)signalDrawable:(id<MTLDrawable>)drawable {
    auto tex = nmAcquiredTexture(drawable, self.device);
    static char key;
    static NMV2Lock lock{};
    NMV2_LOCK_RAW(lock) {
        nm4_require(!objc_getAssociatedObject(drawable, &key), @"drawable already signalled");
        objc_setAssociatedObject(drawable, &key, @YES, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    id<MTLCommandBuffer> b = [domain->legacy commandBuffer];
    nm4_require([b isKindOfClass:NMV2CommandBuffer.class] && tex->_res.token_id, @"drawable backing unavailable");
    auto cb = (NMV2CommandBuffer *)b;
    [cb _enqueuePresentDrawable:drawable mode:kNMV2SignalOnly param:0];
    [cb commit];
    // Conservative handoff: rotation, shadow publishes and the display
    // barrier have to finish before the client can immediately present.
    [b waitUntilCompleted];
    nm4_require(b.status == MTLCommandBufferStatusCompleted && !b.error,
                b.error.localizedDescription ?: @"drawable release failed");
}
