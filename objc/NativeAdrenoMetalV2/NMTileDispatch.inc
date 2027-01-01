// SPDX-License-Identifier: BSD-2-Clause-Patent
// Cells: one 32-bit word per sample shared by consecutive physical passes.
// No implicit color or depth alias: slot 30 belongs exclusively to the driver.
- (void)setTileBuffer:(id<MTLBuffer> _Nullable)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (!_tilePass || _ended) return;
    if (index >= 30 || (buffer && (buffer.device != self.device || offset >= buffer.length || offset % 4))) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"tile buffer range or device"];
        return;
    }
    _tilePass->buffers[index] = buffer;
    _tilePass->offsets[index] = offset;
}
- (void)setTileBufferOffset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (!_tilePass || _ended) return;
    if (index >= 30 || !_tilePass->buffers[index]) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"tile offset without buffer"];
        return;
    }
    [self setTileBuffer:_tilePass->buffers[index] offset:offset atIndex:index];
}
- (void)setTileBuffers:(const id<MTLBuffer> __nullable[__nonnull])buffers
               offsets:(const NSUInteger[__nonnull])offsets
             withRange:(NSRange)range {
    if (!_tilePass || _ended) return;
    if (range.location > 30 || range.length > 30 - range.location) {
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
    if (!pso || (state->dispatched && !state->wroteCells) || (_pipeline && _pipeline->_fsFbFetchMask) ||
        _vertexAmpCount > 1 || _tier2HeapsBound || _tess || _rotTargetCount || _cmdBuf->_error) {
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
    for (unsigned i = 0; i < 30; i++)
        if ((mask & (1u << i)) && !state->buffers[i]) {
            [self _recordError:NM_V2_ERR_INVALID_ARG message:@"missing reflected tile buffer"];
            return;
        }
    if (![self _ensureCells]) return;
    if ([self _splitCells:pso threads:t]) state->dispatched = YES;
}

- (BOOL)_ensureCells {
    auto state = _tilePass;
    if (!state || _ended || !_cmdBuf || !_cmdBuf->_batch) return NO;
    if (state->cells) return YES;
    if (!_renderWidth || !_renderHeight || _renderWidth > 16384 || _renderHeight > 16384) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"invalid fragment cell dimensions"];
        return NO;
    }
    const uint32_t pitch = (_renderWidth + 15u) & ~15u;
    const NSUInteger length = nm_tile_targets::cell_bytes(_renderWidth, _renderHeight, state->pass.sample_count);
    if (!length) {
        [self _recordError:NM_V2_ERR_UNSUPPORTED message:@"pass imageblock exceeds 64 MiB"];
        return NO;
    }
    id<MTLBuffer> b = [self.device newBufferWithLength:length options:MTLResourceStorageModeShared];
    if (!b || b.length < length || !b.contents) {
        [self _recordError:NM_V2_ERR_BACKEND message:@"cannot allocate imageblock storage"];
        return NO;
    }
    uint32_t *base = (uint32_t *)b.contents;
    memset(base, 0, length);
    base[0] = _renderWidth;
    base[1] = _renderHeight;
    base[2] = pitch;
    base[3] = state->pass.sample_count == 4 ? 4 : 0;
    state->cells = b;
    nm_v2_cb_retain_fast(_cmdBuf, b);
    return YES;
}

- (BOOL)_prepareCells:(const NMV2DrawTail *_Nullable)tail {
    auto state = _tilePass;
    if (!state || !tail || tail->flags != NM_V2_DRAW_BUNDLE_DRAW_DIRECT ||
        tail->draw_prim_type != NM_PRIM_TRIANGLE_LIST || tail->draw_count != 3 || tail->draw_instance_count != 1 ||
        _vertexAmpCount > 1 || _viewportCount > 1 || _tier2HeapsBound || _tess || _rotTargetCount || _cmdBuf->_error) {
        [self _recordError:NM_V2_ERR_UNSUPPORTED message:@"imageblock requires a single unamplified triangle per draw"];
        return NO;
    }
    if ((_fsBufMask & (1u << 30)) &&
        (!state->cells || _slots->fragmentBuffers[30] != state->cells || _slots->fragmentOffsets[30] != 0)) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"fragment slot 30 reserved for imageblock"];
        return NO;
    }
    if ((_pipeline->_cellAccess & 1) && !state->wroteCells && !state->dispatched) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"imageblock read without a producer"];
        return NO;
    }
    if (![self _ensureCells]) return NO;
    if (state->pendingCells && ![self _splitCells:nil threads:MTLSizeMake(0, 0, 0)]) return NO;
    [self setFragmentBuffer:state->cells offset:0 atIndex:30];
    if (_slots->fragmentBuffers[30] != state->cells) {
        [self _recordError:NM_V2_ERR_BACKEND message:@"cannot bind fragment imageblock"];
        return NO;
    }
    state->pendingCells = YES;
    if (_pipeline->_cellAccess & 2u) state->wroteCells = YES;
    return YES;
}

- (BOOL)_splitCells:(NMV2RenderPipelineState *_Nullable)pso threads:(MTLSize)t {
    auto state = _tilePass;
    auto cs = pso ? pso->_tilePipeline : nil;
    uint32_t mask = cs ? cs->_function->_usedBufSlotMask : 0;
    if (_pendingIndexedDrawCount && ![self _flushPendingIndexedDraws]) {
        [self _recordError:NM_V2_ERR_BACKEND message:@"tile split failed to flush draws"];
        return NO;
    }
    // STORE transient color only to its private lease, never externally.
    int32_t rc = 0;
    for (unsigned i = 0; i < state->pass.color_count && !rc; ++i)
        rc = nm_v2_batch_set_color_store_action(_cmdBuf->_batch, i, NM_STORE_ACTION_STORE, nullptr);
    if (!rc && state->pass.has_depth_stencil)
        rc = nm_v2_batch_set_depth_store_action(_cmdBuf->_batch, NM_STORE_ACTION_STORE);
    if (!rc) rc = nm_v2_batch_end_render_pass(_cmdBuf->_batch);
    if (rc) {
        [self _recordError:rc message:@"tile segment close"];
        return NO;
    }
    _cmdBuf->_inRenderPass = NO;
    state->pendingCells = NO;
    rc = nm_v2_batch_barrier(_cmdBuf->_batch, 1, 1);
    if (!rc && cs) {
        id<MTLComputeCommandEncoder> ce = [_cmdBuf computeCommandEncoder];
        if (!ce)
            rc = NM_V2_ERR_BACKEND;
        else {
            [ce setComputePipelineState:cs];
            [ce setImageblockWidth:t.width height:t.height];
            [ce setBuffer:state->cells offset:0 atIndex:30];
            for (unsigned i = 0; i < 30; ++i)
                if (mask & (1u << i)) [ce setBuffer:state->buffers[i] offset:state->offsets[i] atIndex:i];
            [ce dispatchThreadgroups:MTLSizeMake(_renderWidth / t.width, _renderHeight / t.height, 1)
                threadsPerThreadgroup:t];
            [ce endEncoding];
            rc = nm_v2_batch_barrier(_cmdBuf->_batch, 1, 1);
        }
    }
    auto resume = state->pass;
    for (unsigned i = 0; i < resume.color_count; ++i) resume.colors[i].load_action = NM_LOAD_ACTION_LOAD;
    if (resume.has_depth_stencil) resume.depth_stencil.load_action = NM_LOAD_ACTION_LOAD;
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
    // The end of a pass puts the default sample positions back.
    const NMSamplePattern pattern = _activePattern;
    _activePattern = {};
    if (_cmdBuf->_inRenderPass) [self _applyPattern:pattern];
    if (rc || open) [self _recordError:rc ?: open message:@"tile barrier or resume failed"];
    return !rc && !open && !_cmdBuf->_error;
}
