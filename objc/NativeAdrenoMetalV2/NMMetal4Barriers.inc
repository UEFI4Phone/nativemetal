// SPDX-License-Identifier: BSD-2-Clause-Patent
// Barriers and fences are recorded at their place between the draws and dispatches and replayed there. A barrier that
// waits for earlier encoders becomes a full barrier before the pass opens, because loading the targets already reads
// them; one that later encoders wait for comes after the pass, when its targets are stored. Always the full barrier:
// waiting for too much is slow, waiting for too little is wrong. Unknown stages, foreign fences and calls after
// endEncoding are refused. CPU feedback, residency and memory visibility are separate and do not stand in for each other.
static bool nmStageMask(MTLStages s, bool graphics, bool queue) {
    const NSUInteger mask =
        queue      ? (MTLStageVertex | MTLStageFragment | MTLStageBlit | MTLStageDispatch | MTLStageMachineLearning |
                 MTLStageMesh | MTLStageObject | MTLStageTile | MTLStageResourceState | MTLStageAccelerationStructure)
        : graphics ? (MTLStageVertex | MTLStageFragment)
                   : (MTLStageBlit | MTLStageDispatch);
    return s == MTLStageAll || (s && !(s & ~mask));
}
static void nmFullBarrier(NM4CommandBuffer *buffer) {
    nm4_check(buffer->handle->recordOrderedSegment(^bool(id<MTLCommandBuffer> legacy) {
        auto cb = (NMV2CommandBuffer *)legacy;
        if (!cb->_batch || nm_v2_batch_barrier(cb->_batch, 1u, 1u) != NM_V2_OK) return false;
        cb->_hasGpuCommands = YES;
        return true;
    }));
}
- (void)nmBarrier:(MTLStages)a before:(MTLStages)b options:(MTL4VisibilityOptions)o direction:(int)dir {
    nm4_require(owner && nmStageMask(a, !!render, true) && nmStageMask(b, !!render, true) &&
                    !(o & ~(MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias)),
                @"unsupported synchronization stages or visibility");
    if (!render) {
        nmFullBarrier(owner);
        return;
    }
    if (dir < 0) {
        nmFullBarrier(owner);
        return;
    }
    if (dir > 0) {
        afterStore = YES;
        return;
    }
    render->update(^(id<MTLRenderCommandEncoder> enc) {
        MTLRenderStages stages = MTLRenderStageVertex | MTLRenderStageFragment;
        [enc memoryBarrierWithScope:(MTLBarrierScope)(MTLBarrierScopeBuffers | MTLBarrierScopeTextures | 4u)
                        afterStages:stages
                       beforeStages:stages];
    });
}
- (void)barrierAfterQueueStages:(MTLStages)a beforeStages:(MTLStages)b visibilityOptions:(MTL4VisibilityOptions)o {
    [self nmBarrier:a before:b options:o direction:-1];
}
- (void)barrierAfterStages:(MTLStages)a beforeQueueStages:(MTLStages)b visibilityOptions:(MTL4VisibilityOptions)o {
    [self nmBarrier:a before:b options:o direction:1];
}
- (void)barrierAfterEncoderStages:(MTLStages)a
              beforeEncoderStages:(MTLStages)b
                visibilityOptions:(MTL4VisibilityOptions)o {
    [self nmBarrier:a before:b options:o direction:0];
}
- (void)nmFence:(id<MTLFence>)f stages:(MTLStages)s update:(BOOL)update {
    nm4_require(owner && [f isKindOfClass:NMV2Fence.class] && f.device == owner.device &&
                    nmStageMask(s, !!render, false),
                @"invalid fence device or stages");
    if (render) {
        render->update(^(id<MTLRenderCommandEncoder> enc) {
            auto stages = MTLRenderStageVertex | MTLRenderStageFragment;
            if (update)
                [enc updateFence:f afterStages:stages];
            else
                [enc waitForFence:f beforeStages:stages];
        });
    } else {
        nm4_check(owner->handle->recordOrderedSegment(^bool(id<MTLCommandBuffer> cb) {
            auto enc = [cb computeCommandEncoder];
            if (!enc) return false;
            if (update)
                [enc updateFence:f];
            else
                [enc waitForFence:f];
            [enc endEncoding];
            return !cb.error;
        }));
    }
}
- (void)updateFence:(id<MTLFence>)f afterEncoderStages:(MTLStages)s {
    [self nmFence:f stages:s update:YES];
}
- (void)waitForFence:(id<MTLFence>)f beforeEncoderStages:(MTLStages)s {
    [self nmFence:f stages:s update:NO];
}
