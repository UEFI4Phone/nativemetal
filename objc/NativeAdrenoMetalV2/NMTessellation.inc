// SPDX-License-Identifier: BSD-2-Clause-Patent
// Tessellation without the hull and domain shader stages: compute kernels (NMTessellate.metal) read the
// tessellation factors and write points and triangles, and the post-tessellation vertex function runs as a plain
// vertex shader over those points. The kernels run in a command batch in front of the one with the render pass.
// Work before the pass may share that batch as long as it writes no buffer (_patchesAllowed).
// Included by NativeAdrenoMetalV2.mm before NMV2DeviceMethods' implementation.
#include "NMTessellateMetallib.h"

struct NMV2TessParams {  // Params in NMTessellate.metal
    uint32_t patchCount, instanceCount, patchStart, baseInstance;
    uint32_t controlPoints, controlPointIndexed, patchIndexed;
    uint32_t quad, partition, counterclockwise, factorStep, instanceStride;
    float scale, maxFactor;
    uint32_t firstControlPoint, headerAt, heapStart, heapEnd;
};

// What a render pipeline with a post-tessellation vertex function adds to its state.
@interface NMV2TessState : NSObject {
@public
    NMV2TessParams _params;
    BOOL _scaled;          // tessellationFactorScaleEnabled
    uint8_t _indexType;    // MTLTessellationControlPointIndexType
    uint8_t _pointSlot, _indexSlot;  // vertex buffer slots the function leaves free
}
@end
@implementation NMV2TessState
@end

// A command buffer's room for tessellated patches: small structures of each draw, placed by the CPU, then a heap from
// which nm_tess_place takes what the points and triangles really need. Reused when the command buffer has completed.
@interface NMV2TessPool : NSObject {
@public
    os_unfair_lock _lock;
    NSMutableArray<NSArray<NMV2Buffer *> *> *_free;  // room, heap state
    NSUInteger _freeBytes;
    NSUInteger _heapBytes;  // what recent command buffers needed
}
@end
@implementation NMV2TessPool
@end
static constexpr NSUInteger kNmTessLeast = 32u << 20, kNmTessMost = 256u << 20;
@interface NMV2TessChunk : NSObject {
@public
    NMV2TessPool *_pool;
    NSArray<NMV2Buffer *> *_buffers;
    NSUInteger _used, _heapStart;
}
@end
@implementation NMV2TessChunk
- (void)dealloc {
    if (!_buffers) return;
    const NSUInteger needed = (NSUInteger)((const uint32_t *)_buffers[1].contents)[1] * 16u, size = _buffers[0]->_length;
    NSMutableArray *dropped = [NSMutableArray array];  // released outside the lock
    os_unfair_lock_lock(&_pool->_lock);
    _pool->_heapBytes = std::max(needed, _pool->_heapBytes - _pool->_heapBytes / 256u);
    [_pool->_free addObject:_buffers];
    _pool->_freeBytes += size;
    while (_pool->_freeBytes > 3u * size) {
        NSArray<NMV2Buffer *> *oldest = _pool->_free[0];
        _pool->_freeBytes -= oldest[0]->_length;
        [dropped addObject:oldest];
        [_pool->_free removeObjectAtIndex:0];
    }
    os_unfair_lock_unlock(&_pool->_lock);
}
@end

// Of a render encoder that was given tessellation factors.
@interface NMV2TessPass : NSObject {
@public
    NMV2Buffer *_factors;
    NSUInteger _offset, _instanceStride;
    float _scale;  // 0 until it is set, as on Apple's GPUs: a pipeline that uses the scale draws nothing then
    NMV2CmdSegment *_segment;  // the kernels of this pass
}
@end
@implementation NMV2TessPass
@end

static NSString *nm_v2_tess_cache_key(NSString *key, NMV2TessState *t) {
    NSString *params = [[NSData dataWithBytes:&t->_params length:sizeof(t->_params)] base64EncodedStringWithOptions:0];
    return [key stringByAppendingFormat:@":t%@%d%d", params, t->_scaled, t->_indexType];
}

// `fn` as a plain vertex shader for the tessellator's points, and the state for the pipeline.
static NMV2Function *nm_v2_post_tessellation_function(NMV2Function *fn, MTLRenderPipelineDescriptor *d, NMV2TessState **out, NSError **error) {
#if NM_V2_HAS_AIR_COMPILER
    const auto fail = [&](int32_t code, NSString *text) -> NMV2Function * {
        if (error) *error = nm_make_error(code, text);
        return nil;
    };
    NSMutableData *constants = [NSMutableData data];
    uint32_t buffers = 0;
    if (d.vertexDescriptor && !nm_v2_fetch_attributes(d.vertexDescriptor, constants, buffers, error)) return nil;
    NMV2TessState *t = [[NMV2TessState alloc] init];
    NMV2TessParams &p = t->_params;
    p.quad = fn.patchType == MTLPatchTypeQuad;
    p.partition = (uint32_t)d.tessellationPartitionMode;
    p.counterclockwise = d.tessellationOutputWindingOrder == MTLWindingCounterClockwise;
    p.factorStep = (uint32_t)d.tessellationFactorStepFunction;
    p.maxFactor = (float)d.maxTessellationFactor;
    t->_scaled = d.isTessellationFactorScaleEnabled;
    t->_indexType = (uint8_t)d.tessellationControlPointIndexType;
    if (p.partition > MTLTessellationPartitionModeFractionalEven || p.factorStep > MTLTessellationFactorStepFunctionPerPatchAndPerInstance ||
        d.tessellationFactorFormat != MTLTessellationFactorFormatHalf || t->_indexType > MTLTessellationControlPointIndexTypeUInt32 ||
        d.maxTessellationFactor < 1u || d.maxTessellationFactor > 64u) {
        return fail(NM_V2_ERR_INVALID_ARG, @"invalid tessellation state in the render pipeline descriptor");
    }
    NMV2FreeSlots slots(fn);
    slots.used |= buffers;
    NmAirFetchSetup setup{0xffu, 0u, 0xffu, 0xffu};
    setup.point_buffer = slots.take();
    if (t->_indexType) {
        setup.index_buffer = slots.take();
        setup.index_type = t->_indexType;
    }
    if (setup.point_buffer == 0xffu || (t->_indexType && setup.index_buffer == 0xffu)) {
        return fail(NM_V2_ERR_UNSUPPORTED, @"tessellation needs one free vertex buffer index, two with control point indices");
    }
    t->_pointSlot = setup.point_buffer;
    t->_indexSlot = setup.index_buffer;
    nm_v2_fetch_constant(constants, NM_AIR_FC_FETCH_SETUP, &setup, sizeof(setup));
    NMV2Function *clone = nm_v2_clone_function_for_compile(fn);
    clone->_fetchConstants = constants;
    *out = t;
    return clone;
#else
    (void)fn; (void)d; (void)out;
    if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"tessellation needs the AIR compiler");
    return nil;
#endif
}

enum { kNmTessCount, kNmTessWrite, kNmTessQuad, kNmTessSum = 4, kNmTessPlace, kNmTessIndirect, kNmTessKernels };  // count and write: + kNmTessQuad
static NSArray<id<MTLComputePipelineState>> *nm_v2_tess_kernels(id<MTLDevice> dev) {
    static os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;
    static const char kKey = 0;
    os_unfair_lock_lock(&lock);
    NSArray *kernels = objc_getAssociatedObject(dev, &kKey);
    os_unfair_lock_unlock(&lock);
    if (kernels) return kernels;
    NSError *err = nil;
    for (int fromSource = 0; fromSource < 2 && !kernels; ++fromSource) {
        id<MTLLibrary> lib = nil;
        if (fromSource) {
            lib = [dev newLibraryWithSource:@(kNmTessellateSource) options:nil error:&err];
        } else if ([(id)dev respondsToSelector:@selector(_newLibraryFromMetallibNSData:error:)]) {
            lib = [(id<NMDsMetallibLoader>)dev _newLibraryFromMetallibNSData:[NSData dataWithBytes:kNmTessellateMetallib
                                                                                            length:sizeof(kNmTessellateMetallib)]
                                                                       error:&err];
        }
        NSMutableArray *made = [NSMutableArray array];
        for (NSString *name in @[@"nm_tess_count", @"nm_tess_write", @"nm_tess_count_quad", @"nm_tess_write_quad",
                                @"nm_tess_sum", @"nm_tess_place", @"nm_tess_indirect"]) {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            id pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
            if (pso) [made addObject:pso];
        }
        if (made.count == kNmTessKernels) kernels = made;
    }
    if (!kernels) {
        nm_v2_oslog_err("tessellation pipelines failed: %s", err ? err.localizedDescription.UTF8String : "unknown");
        return nil;
    }
    os_unfair_lock_lock(&lock);
    objc_setAssociatedObject(dev, &kKey, kernels, OBJC_ASSOCIATION_RETAIN);
    os_unfair_lock_unlock(&lock);
    return kernels;
}

static NMV2TessPool *nm_v2_tess_pool(id<MTLDevice> dev) {
    static os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;
    static const char kKey = 0;
    os_unfair_lock_lock(&lock);
    NMV2TessPool *pool = objc_getAssociatedObject(dev, &kKey);
    if (!pool) {
        pool = [[NMV2TessPool alloc] init];
        pool->_lock = OS_UNFAIR_LOCK_INIT;
        pool->_free = [NSMutableArray array];
        objc_setAssociatedObject(dev, &kKey, pool, OBJC_ASSOCIATION_RETAIN);
    }
    os_unfair_lock_unlock(&lock);
    return pool;
}

// `bytes` for a draw's small structures in a chunk whose heap the draw may use.
static NMV2TessChunk *nm_v2_tess_room(NMV2CommandBuffer *cb, NSUInteger bytes, NSUInteger *offset) {
    NMV2TessChunk *c = cb->_tessChunk;
    if (!c || c->_heapStart - c->_used < bytes) {
        id<MTLDevice> dev = cb.device;
        c = [[NMV2TessChunk alloc] init];
        c->_pool = nm_v2_tess_pool(dev);
        os_unfair_lock_lock(&c->_pool->_lock);
        // A quarter is for the small structures.
        const NSUInteger want = std::max(c->_pool->_heapBytes + c->_pool->_heapBytes / 4u, 3u * bytes) / 3u * 4u;
        NSUInteger size = kNmTessLeast;
        while (size < want && size < kNmTessMost) size *= 2u;
        for (NSUInteger i = 0; i < c->_pool->_free.count; ++i) {
            if (c->_pool->_free[i][0]->_length < size) continue;
            c->_buffers = c->_pool->_free[i];
            c->_pool->_freeBytes -= c->_buffers[0]->_length;
            [c->_pool->_free removeObjectAtIndex:i];
            break;
        }
        os_unfair_lock_unlock(&c->_pool->_lock);
        if (!c->_buffers) {
            id room = [dev newBufferWithLength:size options:MTLResourceStorageModePrivate];
            id heap = [dev newBufferWithLength:16u options:MTLResourceStorageModeShared];
            if (!room || !heap) return nil;
            c->_buffers = @[room, heap];
        }
#if defined(NM_V2_HOST_TEST)
        // Model a nonzero prior allocation; mock BOs otherwise start zero-filled.
        memset(c->_buffers[1].contents, 0xa5, 16u);
#endif
        memset(c->_buffers[1].contents, 0, 16u);
#if defined(NM_V2_HOST_TEST)
        const uint32_t cleanHeap[4] = {};
        if (memcmp(c->_buffers[1].contents, cleanHeap, sizeof(cleanHeap))) {
            fprintf(stderr, "tessellation: stale shared heap before dispatch\n");
            abort();
        }
#endif
        c->_heapStart = c->_buffers[0]->_length / 4u;
        if (c->_heapStart < bytes) return nil;
        NMV2_LOCK(cb) { [cb->_retainedObjects addObject:c]; }
        cb->_tessChunk = c;
    }
    *offset = c->_used;
    c->_used += bytes;
    return c;
}

// Records compute work that runs before the open render pass of `enc`.
static BOOL nm_v2_tess_before_pass(NMV2RenderCommandEncoder *enc, void (^work)(id<MTLComputeCommandEncoder>)) {
    NMV2CommandBuffer *cb = enc->_cmdBuf;
    NMV2CmdSegment *seg = enc->_tess->_segment;
    if (!seg) {
        NMV2DeviceState *st = nm_v2_cb_device_state(cb);
        NmV2CommandBatch *batch = nullptr;
        if (!st || !st->_dev || nm_v2_batch_create(st->_dev, &batch) != NM_V2_OK || !batch) return NO;
        seg = enc->_tess->_segment = [[NMV2CmdSegment alloc] init];
        seg->_kind = kNMV2SegGpuBatch;
        seg->_batch = batch;
        NMV2_LOCK(cb) {
            if (!cb->_segments) cb->_segments = [[NSMutableArray alloc] init];
            [cb->_segments addObject:seg];
        }
    }
    // The pass's batch and all that belongs to it steps aside, as in -_sealCurrentBatchSegment.
    const auto exchange = [&] {
        NMV2_LOCK(cb) {
            std::swap(cb->_batch, seg->_batch);
            NSMutableArray *shadows = cb->_curBatchShadowSyncs, *copies = cb->_curBatchDeferredUboCopies;
            cb->_curBatchShadowSyncs = seg->_shadowSyncs;
            cb->_curBatchDeferredUboCopies = seg->_deferredUboCopies;
            seg->_shadowSyncs = shadows;
            seg->_deferredUboCopies = copies;
            cb->_curBatchDirectAccesses.swap(seg->_directAccesses);
            for (size_t &i : cb->_lastDirectAccIdx) i = SIZE_MAX;
            cb->_gpuUboStageCacheCount = 0u;
            cb->_dataArenaMarkedForBatch = NO;
            cb->_descArenaMarkedForBatch = NO;
        }
    };
    const BOOL commands = cb->_hasGpuCommands, writes = cb->_curBatchHasGpuBufferWrite;
    exchange();
    cb->_inRenderPass = NO;
#if defined(NM_V2_HOST_TEST)
    if (cb->_inRenderPass) return NO; // prepass must not inherit the parent render scope
#endif
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    work(ce);
    [ce endEncoding];
    cb->_inRenderPass = YES;
    exchange();
    cb->_hasGpuCommands = commands;
    cb->_curBatchHasGpuBufferWrite = writes;
    NMV2_LOCK(cb) {
        // Work that had to be split left its first part behind this segment.
        if (cb->_segments.lastObject != seg) {
            [cb->_segments removeObjectIdenticalTo:seg];
            [cb->_segments addObject:seg];
        }
    }
    return YES;
}

struct NMV2PatchDraw {
    __unsafe_unretained id<MTLBuffer> patchIndex, controlPointIndex, indirect;
    NSUInteger controlPoints, start, count, instances, baseInstance;
    NSUInteger patchIndexOffset, controlPointIndexOffset, indirectOffset;
};

static void nm_v2_draw_patches(NMV2RenderCommandEncoder *enc, const NMV2PatchDraw &d) {
    NMV2CommandBuffer *cb = enc->_cmdBuf;
    if (enc->_ended || !cb || !cb->_batch || !enc->_slots) return;
    NMV2TessState *t = enc->_pipeline ? enc->_pipeline->_tess : nil;
    NMV2TessPass *pass = enc->_tess;
    if (!t) return [enc _recordError:NM_V2_ERR_INVALID_ARG message:@"patches need a pipeline with a post-tessellation vertex function"];
    if (!pass || !pass->_factors) return [enc _recordError:NM_V2_ERR_INVALID_ARG message:@"patches need a tessellation factor buffer"];
    if ((d.controlPointIndex != nil) != (t->_indexType != 0u) || d.controlPoints > 32u) {
        return [enc _recordError:NM_V2_ERR_INVALID_ARG message:@"patch draw does not fit the pipeline's control points"];
    }
    if (!d.indirect && (d.count == 0u || d.instances == 0u)) return;
    if (!cb->_patchesAllowed) {  // only with NATIVE_METAL_DISABLE_SEAL_WRITES
        return [enc _recordError:NM_V2_ERR_UNSUPPORTED message:@"patches after buffer writes in the same command batch"];
    }
    NMV2TessParams p = t->_params;
    const NSUInteger factorBytes = p.quad ? 12u : 8u, factorRoom = pass->_factors->_length - std::min<NSUInteger>(pass->_offset, pass->_factors->_length);
    static constexpr NSUInteger kMostIndirect = 65536u;
    NSUInteger patches = d.count * d.instances;
    if (d.indirect) {
        patches = kMostIndirect;  // fewer when the factors tell
        if (p.factorStep == MTLTessellationFactorStepFunctionPerPatchAndPerInstance && pass->_instanceStride) patches = std::min(patches, factorRoom / factorBytes);
    } else if (d.count > UINT32_MAX / d.instances || patches > (4u << 20)) {
        return [enc _recordError:NM_V2_ERR_UNSUPPORTED message:@"too many patches in one draw"];
    }
    if (patches == 0u || factorRoom < factorBytes) {
        return [enc _recordError:NM_V2_ERR_INVALID_ARG message:@"tessellation factor buffer is too small"];
    }
    p.patchCount = (uint32_t)d.count;
    p.instanceCount = (uint32_t)d.instances;
    p.patchStart = (uint32_t)d.start;
    p.baseInstance = (uint32_t)d.baseInstance;
    p.controlPoints = (uint32_t)d.controlPoints;
    p.controlPointIndexed = d.controlPointIndex != nil;
    p.patchIndexed = d.patchIndex != nil;
    p.instanceStride = (uint32_t)pass->_instanceStride;
    p.scale = t->_scaled ? (float)(__fp16)pass->_scale : 1.0f;  // Apple's GPUs keep the scale as a half
    NSUInteger controlPointOffset = d.controlPointIndexOffset;
    if (t->_indexType == MTLTessellationControlPointIndexTypeUInt16) {  // the shader reads words
        p.firstControlPoint = (uint32_t)(controlPointOffset >> 1) & 1u;
        controlPointOffset &= ~(NSUInteger)3u;
    }
    NSUInteger at = 0;
    const auto place = [&](NSUInteger bytes) { const NSUInteger o = at; at = (at + bytes + 63u) & ~(NSUInteger)63u; return o; };
    const NSUInteger oHeader = place(16u), oParams = place(sizeof(p)), oDispatch = place(24u), oDraw = place(20u), oCounts = place(patches * 4u),
                     oBlocks = place((patches + 63u) / 64u * 8u + 8u);
    NSUInteger base = 0;
    NSArray<id<MTLComputePipelineState>> *kernels = nm_v2_tess_kernels(cb.device);
    NMV2TessChunk *chunk = kernels ? nm_v2_tess_room(cb, at, &base) : nil;
    if (!chunk) return [enc _recordError:NM_V2_ERR_BACKEND message:@"tessellation: out of memory or no kernels"];
    NMV2Buffer *room = chunk->_buffers[0], *heap = chunk->_buffers[1];
    p.headerAt = (uint32_t)(base + oHeader);
    p.heapStart = (uint32_t)chunk->_heapStart;
    p.heapEnd = (uint32_t)room->_length;
    const BOOL ok = nm_v2_tess_before_pass(enc, ^(id<MTLComputeCommandEncoder> ce) {
        const MTLSize one = MTLSizeMake(1, 1, 1), group = MTLSizeMake(64, 1, 1);
        if (d.indirect) {
            const uint32_t most = (uint32_t)patches;
            [ce setComputePipelineState:kernels[kNmTessIndirect]];
            [ce setBytes:&p length:sizeof(p) atIndex:0];
            [ce setBuffer:d.indirect offset:d.indirectOffset atIndex:1];
            [ce setBuffer:room offset:base + oParams atIndex:2];
            [ce setBuffer:room offset:base + oDispatch atIndex:3];
            [ce setBytes:&most length:sizeof(most) atIndex:4];
            [ce dispatchThreadgroups:one threadsPerThreadgroup:one];
            [ce setBuffer:room offset:base + oParams atIndex:0];
        } else {
            [ce setBytes:&p length:sizeof(p) atIndex:0];
        }
        const auto run = [&](int kernel, NSUInteger groups, NSUInteger args) {
            [ce setComputePipelineState:kernels[kernel]];
            if (d.indirect) [ce dispatchThreadgroupsWithIndirectBuffer:room indirectBufferOffset:base + oDispatch + args threadsPerThreadgroup:group];
            else [ce dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:group];
        };
        [ce setBuffer:pass->_factors offset:pass->_offset atIndex:1];
        // A buffer has to be there; without patch indices it is not read.
        [ce setBuffer:d.patchIndex ?: (id<MTLBuffer>)room offset:d.patchIndex ? d.patchIndexOffset : base atIndex:2];
        [ce setBuffer:room offset:base + oCounts atIndex:3];
        [ce setBuffer:room offset:base + oBlocks atIndex:4];
        const int kind = p.quad ? kNmTessQuad : 0;
        run(kNmTessCount + kind, (patches + 63u) / 64u, 0u);
        run(kNmTessSum, ((patches + 63u) / 64u + 63u) / 64u, 12u);
        [ce setComputePipelineState:kernels[kNmTessPlace]];
        [ce setBuffer:room offset:base + oDraw atIndex:5];
        [ce setBuffer:room offset:base + oHeader atIndex:6];
        [ce setBuffer:heap offset:0 atIndex:7];
        [ce dispatchThreadgroups:one threadsPerThreadgroup:one];
        [ce setBuffer:room offset:base + oHeader + 16u atIndex:5];
        [ce setBuffer:room offset:0 atIndex:6];
        run(kNmTessWrite + kind, (patches + 63u) / 64u, 0u);
    });
    if (!ok) return [enc _recordError:NM_V2_ERR_BACKEND message:@"tessellation: no command batch"];

    // The draw, with the hidden buffers in slots that are the app's again afterwards.
    NMV2RenderSlotTable *s = enc->_slots;
    struct Saved {
        uint8_t slot;
        __unsafe_unretained NMV2Buffer *buffer;
        __unsafe_unretained NMV2TransientBO *transient;
        uint64_t offset, size;
        uint32_t bound;
    } saved[2];
    uint32_t n = 0;
    const auto bind = [&](uint8_t slot, id<MTLBuffer> buffer, NSUInteger offset) {
        saved[n++] = {slot, s->vertexBuffers[slot], s->vertexTransientBuffers[slot], s->vertexOffsets[slot], s->vertexSizes[slot], enc->_vsBufMask & 1u << slot};
        [enc setVertexBuffer:buffer offset:offset atIndex:slot];
    };
    bind(t->_pointSlot, room, base + oHeader);
    if (d.controlPointIndex) bind(t->_indexSlot, d.controlPointIndex, controlPointOffset);
    [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt32 indexBuffer:room indexBufferOffset:0
                indirectBuffer:room indirectBufferOffset:base + oDraw];
    while (n--) {
        const Saved &v = saved[n];
        const uint32_t bit = 1u << v.slot;
        s->vertexBuffers[v.slot] = v.buffer;
        s->vertexTransientBuffers[v.slot] = v.transient;
        s->vertexOffsets[v.slot] = v.offset;
        s->vertexSizes[v.slot] = v.size;
        enc->_vsBufMask = (enc->_vsBufMask & ~bit) | v.bound;
        enc->_vsDirtyVbSlotMask |= bit;
        enc->_vsDirtyBufMask |= bit;
        enc->_vsDirectUboDirtyBufMask |= bit;
    }
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wobjc-protocol-method-implementation"
@interface NMV2RenderCommandEncoder (NMTessellation)
@end
@implementation NMV2RenderCommandEncoder (NMTessellation)
- (NMV2TessPass *)_tessPass {
    if (!_tess) _tess = [[NMV2TessPass alloc] init];
    return _tess;
}
- (void)setTessellationFactorBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset instanceStride:(NSUInteger)instanceStride {
    if (_ended || !_cmdBuf) return;
    NMV2TessPass *t = [self _tessPass];
    t->_factors = [(id)buffer isKindOfClass:[NMV2Buffer class]] ? (NMV2Buffer *)buffer : nil;
    t->_offset = offset;
    t->_instanceStride = instanceStride;
}
- (void)setTessellationFactorScale:(float)scale { [self _tessPass]->_scale = scale; }
- (void)drawPatches:(NSUInteger)controlPoints patchStart:(NSUInteger)start patchCount:(NSUInteger)count
         patchIndexBuffer:(id<MTLBuffer>)patchIndex patchIndexBufferOffset:(NSUInteger)patchIndexOffset
            instanceCount:(NSUInteger)instances baseInstance:(NSUInteger)baseInstance {
    nm_v2_draw_patches(self, {patchIndex, nil, nil, controlPoints, start, count, instances, baseInstance, patchIndexOffset, 0, 0});
}
- (void)drawPatches:(NSUInteger)controlPoints patchIndexBuffer:(id<MTLBuffer>)patchIndex patchIndexBufferOffset:(NSUInteger)patchIndexOffset
       indirectBuffer:(id<MTLBuffer>)indirect indirectBufferOffset:(NSUInteger)indirectOffset {
    if (!indirect) return [self _recordError:NM_V2_ERR_INVALID_ARG message:@"drawPatches without an indirect buffer"];
    nm_v2_draw_patches(self, {patchIndex, nil, indirect, controlPoints, 0, 0, 0, 0, patchIndexOffset, 0, indirectOffset});
}
- (void)drawIndexedPatches:(NSUInteger)controlPoints patchStart:(NSUInteger)start patchCount:(NSUInteger)count
              patchIndexBuffer:(id<MTLBuffer>)patchIndex patchIndexBufferOffset:(NSUInteger)patchIndexOffset
       controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndex controlPointIndexBufferOffset:(NSUInteger)controlPointIndexOffset
                 instanceCount:(NSUInteger)instances baseInstance:(NSUInteger)baseInstance {
    if (!controlPointIndex) return [self _recordError:NM_V2_ERR_INVALID_ARG message:@"drawIndexedPatches without a control point index buffer"];
    nm_v2_draw_patches(self, {patchIndex, controlPointIndex, nil, controlPoints, start, count, instances, baseInstance,
                              patchIndexOffset, controlPointIndexOffset, 0});
}
- (void)drawIndexedPatches:(NSUInteger)controlPoints patchIndexBuffer:(id<MTLBuffer>)patchIndex patchIndexBufferOffset:(NSUInteger)patchIndexOffset
       controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndex controlPointIndexBufferOffset:(NSUInteger)controlPointIndexOffset
                indirectBuffer:(id<MTLBuffer>)indirect indirectBufferOffset:(NSUInteger)indirectOffset {
    if (!controlPointIndex || !indirect) return [self _recordError:NM_V2_ERR_INVALID_ARG message:@"drawIndexedPatches without its buffers"];
    nm_v2_draw_patches(self, {patchIndex, controlPointIndex, indirect, controlPoints, 0, 0, 0, 0,
                              patchIndexOffset, controlPointIndexOffset, indirectOffset});
}
@end

@interface NMV2DeferredRenderCommandEncoder (NMTessellation)
@end
@implementation NMV2DeferredRenderCommandEncoder (NMTessellation)
- (void)setTessellationFactorBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset instanceStride:(NSUInteger)instanceStride {
    [self _push:^(NMV2RenderCommandEncoder *e) { [e setTessellationFactorBuffer:buffer offset:offset instanceStride:instanceStride]; }];
}
- (void)setTessellationFactorScale:(float)scale {
    [self _push:^(NMV2RenderCommandEncoder *e) { [e setTessellationFactorScale:scale]; }];
}
- (void)drawPatches:(NSUInteger)controlPoints patchStart:(NSUInteger)start patchCount:(NSUInteger)count
         patchIndexBuffer:(id<MTLBuffer>)patchIndex patchIndexBufferOffset:(NSUInteger)patchIndexOffset
            instanceCount:(NSUInteger)instances baseInstance:(NSUInteger)baseInstance {
    [self _push:^(NMV2RenderCommandEncoder *e) {
        [e drawPatches:controlPoints patchStart:start patchCount:count patchIndexBuffer:patchIndex patchIndexBufferOffset:patchIndexOffset
            instanceCount:instances baseInstance:baseInstance];
    }];
}
- (void)drawPatches:(NSUInteger)controlPoints patchIndexBuffer:(id<MTLBuffer>)patchIndex patchIndexBufferOffset:(NSUInteger)patchIndexOffset
       indirectBuffer:(id<MTLBuffer>)indirect indirectBufferOffset:(NSUInteger)indirectOffset {
    [self _push:^(NMV2RenderCommandEncoder *e) {
        [e drawPatches:controlPoints patchIndexBuffer:patchIndex patchIndexBufferOffset:patchIndexOffset indirectBuffer:indirect indirectBufferOffset:indirectOffset];
    }];
}
- (void)drawIndexedPatches:(NSUInteger)controlPoints patchStart:(NSUInteger)start patchCount:(NSUInteger)count
              patchIndexBuffer:(id<MTLBuffer>)patchIndex patchIndexBufferOffset:(NSUInteger)patchIndexOffset
       controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndex controlPointIndexBufferOffset:(NSUInteger)controlPointIndexOffset
                 instanceCount:(NSUInteger)instances baseInstance:(NSUInteger)baseInstance {
    [self _push:^(NMV2RenderCommandEncoder *e) {
        [e drawIndexedPatches:controlPoints patchStart:start patchCount:count patchIndexBuffer:patchIndex patchIndexBufferOffset:patchIndexOffset
            controlPointIndexBuffer:controlPointIndex controlPointIndexBufferOffset:controlPointIndexOffset instanceCount:instances baseInstance:baseInstance];
    }];
}
- (void)drawIndexedPatches:(NSUInteger)controlPoints patchIndexBuffer:(id<MTLBuffer>)patchIndex patchIndexBufferOffset:(NSUInteger)patchIndexOffset
       controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndex controlPointIndexBufferOffset:(NSUInteger)controlPointIndexOffset
                indirectBuffer:(id<MTLBuffer>)indirect indirectBufferOffset:(NSUInteger)indirectOffset {
    [self _push:^(NMV2RenderCommandEncoder *e) {
        [e drawIndexedPatches:controlPoints patchIndexBuffer:patchIndex patchIndexBufferOffset:patchIndexOffset controlPointIndexBuffer:controlPointIndex
            controlPointIndexBufferOffset:controlPointIndexOffset indirectBuffer:indirect indirectBufferOffset:indirectOffset];
    }];
}
@end
#pragma clang diagnostic pop

#if defined(NM_V2_HOST_TEST)
extern "C" bool nm_r41_tess_state(id<MTLRenderCommandEncoder> e, unsigned mask) {
    NMV2RenderCommandEncoder *enc = (NMV2RenderCommandEncoder *)e;
    if (!enc || !enc->_cmdBuf || !enc->_cmdBuf->_inRenderPass || !enc->_cmdBuf->_tessChunk) return false;
    const uint32_t zero[4] = {};
    return (enc->_vsDirtyVbSlotMask & enc->_vsDirtyBufMask & enc->_vsDirectUboDirtyBufMask & mask) == mask &&
           memcmp(enc->_cmdBuf->_tessChunk->_buffers[1].contents, zero, sizeof(zero)) == 0;
}
#endif
