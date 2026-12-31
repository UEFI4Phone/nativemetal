// SPDX-License-Identifier: BSD-2-Clause-Patent
// First slice: one independent explicit block dispatch, with a render
// segment on either side. No implicit attachment reads and no persistence between dispatches.
- (void)setTileBuffer:(id<MTLBuffer> _Nullable)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (!_tilePass || _ended) return;
    if (index >= 31 || (buffer && (buffer.device != self.device || offset >= buffer.length || offset % 4))) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"tile buffer range or device"];
        return;
    }
    _tilePass->buffers[index] = buffer;
    _tilePass->offsets[index] = offset;
}
- (void)setTileBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (!_tilePass || _ended) return;
    if (index >= 31 || !_tilePass->buffers[index]) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"tile offset without buffer"];
        return;
    }
    [self setTileBuffer:_tilePass->buffers[index] offset:offset atIndex:index];
}
- (void)setTileBuffers:(const id<MTLBuffer> __nullable[__nonnull])buffers
               offsets:(const NSUInteger[__nonnull])offsets
             withRange:(NSRange)range {
    if (!_tilePass || _ended) return;
    if (range.location > 31 || range.length > 31 - range.location) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"tile buffer array range"];
        return;
    }
    for (NSUInteger i = 0; i < range.length; ++i)
        [self setTileBuffer:buffers[i] offset:offsets[i] atIndex:range.location + i];
}
- (void)dispatchThreadsPerTile:(MTLSize)t {
    if (_ended || !_cmdBuf || !_cmdBuf->_batch) return;
    auto state = _tilePass;
    auto pso = state ? state->pipeline : nil;
    if (!pso || state->dispatched || (_pipeline && _pipeline->_fsFbFetchMask) || _vertexAmpCount > 1 ||
        _tier2HeapsBound || _tess || _rotTargetCount || _cmdBuf->_error) {
        [self _recordError:NM_V2_ERR_UNSUPPORTED
                   message:@"needs a single explicit tile dispatch without feedback or amplification"];
        return;
    }
    auto cs = pso->_tilePipeline;
    if (t.depth != 1 || !t.width || !t.height || t.width != state->width || t.height != state->height ||
        t.width > pso.maxTotalThreadsPerThreadgroup / t.height || _renderWidth % t.width || _renderHeight % t.height ||
        state->sampleBytes < pso.imageblockSampleLength || [pso imageblockMemoryLengthForDimensions:t] > 32768u ||
        ((uint64_t(cs->_sharedSizeBytes) + 15u) & ~15ull) + [pso imageblockMemoryLengthForDimensions:t] > 32768u) {
        [self _recordError:NM_V2_ERR_INVALID_ARG
                   message:@"unsupported tile extent, sample length or shared allocation"];
        return;
    }
    uint32_t mask = cs->_function->_usedBufSlotMask;
    for (unsigned i = 0; i < 32; i++)
        if ((mask & (1u << i)) && (i >= 31 || !state->buffers[i])) {
            [self _recordError:NM_V2_ERR_INVALID_ARG message:@"missing reflected tile buffer"];
            return;
        }
    // Split only an offscreen, backed STORE target. End and reopen physical
    // passes without releasing the user encoder, retained objects or slot table.
    if (_pendingIndexedDrawCount && ![self _flushPendingIndexedDraws]) {
        [self _recordError:NM_V2_ERR_BACKEND message:@"tile split failed to flush draws"];
        return;
    }
    int32_t rc = nm_v2_batch_end_render_pass(_cmdBuf->_batch);
    if (rc) {
        [self _recordError:rc message:@"tile segment close"];
        return;
    }
    _cmdBuf->_inRenderPass = NO;
    state->dispatched = YES;
    rc = nm_v2_batch_barrier(_cmdBuf->_batch, 1, 1);
    if (!rc) {
        id<MTLComputeCommandEncoder> ce = [_cmdBuf computeCommandEncoder];
        if (!ce)
            rc = NM_V2_ERR_BACKEND;
        else {
            [ce setComputePipelineState:cs];
            [ce setImageblockWidth:t.width height:t.height];
            for (unsigned i = 0; i < 31; ++i)
                if (mask & (1u << i)) [ce setBuffer:state->buffers[i] offset:state->offsets[i] atIndex:i];
            [ce dispatchThreadgroups:MTLSizeMake(_renderWidth / t.width, _renderHeight / t.height, 1)
                threadsPerThreadgroup:t];
            [ce endEncoding];
            rc = nm_v2_batch_barrier(_cmdBuf->_batch, 1, 1);
        }
    }
    auto resume = state->pass;
    resume.colors[0].load_action = NM_LOAD_ACTION_LOAD;
    int32_t open = nm_v2_batch_begin_render_pass_mrt_ex(_cmdBuf->_batch, &resume, nullptr, 0, state->layers);
    _cmdBuf->_inRenderPass = (open == NM_V2_OK);
    _cmdBuf->_gpuUboStageCacheCount = 0;
    // Keep Metal state; rebind graphics on the next physical pass.
    _hasDrawnInPass = NO;
    _fbDirtyRectCount = 0;
    _fbDirtyMask = 0;
    _fbDirtyFullRt = NO;
    _hasEmittedVsBindless = _hasEmittedFsBindless = NO;
    _lastVsBindlessPso = _lastFsBindlessPso = nil;
    _vsBindlessDirty = _fsBindlessDirty = YES;
    _vsDirtyBufMask = _vsDirectUboDirtyBufMask = _vsDirtyVbSlotMask = _vsBufMask;
    _fsDirtyBufMask = _fsDirectUboDirtyBufMask = _fsBufMask;
    _pipelineStateDirty = (_pipeline != nil);
    _vertexBuffersDirty = _depthStencilDirty = _viewportScissorDirty = YES;
    _blendColorDirty = _depthBiasDirty = YES;
    if (rc || open) [self _recordError:rc ?: open message:@"tile barrier or resume failed"];
}
