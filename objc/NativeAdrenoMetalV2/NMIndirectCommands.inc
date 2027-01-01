// SPDX-License-Identifier: BSD-2-Clause-Patent
// Indirect command buffers whose commands are encoded on the CPU (MTLIndirectRenderCommand,
// MTLIndirectComputeCommand). Every slot keeps what the app recorded; executeCommandsInBuffer: replays the
// range into the encoder with the inheritance rules of the descriptor and then puts the encoder's own state
// back. The recorded commands are read when executeCommandsInBuffer: is encoded.
// GPU writing is limited to the process opt-in and validated inherited commands.
// Included by NativeAdrenoMetalV2.mm before the device methods.

#include "nm_icb.h"
struct NMV2IcbBinding {
    __strong id<MTLBuffer> buffer;
    NSUInteger offset;
    NSUInteger stride;  // MTLAttributeStrideStatic unless given
    uint8_t index;
};

struct NMV2IcbCommand {
    enum Kind : uint8_t { kNone, kDraw, kDrawIndexed, kDrawPatches, kDrawIndexedPatches, kThreadgroups, kThreads };
    Kind kind = kNone;
    BOOL barrier = NO;
    // Render state; the has* flags tell what the command set itself.
    BOOL hasDepthBias = NO, hasClip = NO, hasCull = NO, hasWinding = NO, hasFill = NO;
    MTLDepthClipMode clip = MTLDepthClipModeClip;
    MTLCullMode cull = MTLCullModeNone;
    MTLWinding winding = MTLWindingClockwise;
    MTLTriangleFillMode fill = MTLTriangleFillModeFill;
    float bias[3] = {0.0f, 0.0f, 0.0f};
    __strong id pipeline = nil;
    __strong id<MTLDepthStencilState> depthStencil = nil;
    std::vector<NMV2IcbBinding> vertexOrKernel, fragment;
    std::vector<std::pair<uint8_t, NSUInteger>> threadgroupMemory;
    // Draw or dispatch. n[]: vertexStart, vertexCount, instanceCount, baseInstance / indexCount, indexType,
    // indexBufferOffset, instanceCount, baseInstance / the patch arguments in the order of the method.
    MTLPrimitiveType prim = MTLPrimitiveTypeTriangle;
    NSUInteger n[9] = {};
    NSInteger baseVertex = 0;
    __strong id<MTLBuffer> buffers[3] = {nil, nil, nil};
    MTLSize grid = {}, group = {};
    BOOL hasRegion = NO;
    MTLRegion region = {};
};

static void nm_v2_icb_bind(std::vector<NMV2IcbBinding> &list, id<MTLBuffer> buffer, NSUInteger offset, NSUInteger stride, NSUInteger index) {
    if (index >= kNMV2MaxComputeBufferSlots) return;
    for (NMV2IcbBinding &b : list) {
        if (b.index == index) {
            b.buffer = buffer;
            b.offset = offset;
            b.stride = stride;
            return;
        }
    }
    list.push_back({buffer, offset, stride, (uint8_t)index});
}

@interface NMV2IndirectCommandBuffer : NMV2Object <MTLIndirectCommandBuffer> {
@public
    id<MTLDevice> _device;
    id<MTLBuffer> _backing;  // gives the object a GPU address and a size
    MTLIndirectCommandBufferDescriptor *_desc;
    MTLResourceOptions _options;
    std::vector<NMV2IcbCommand> _commands;
    NMV2Lock _lock;  // protects the one-way CPU vs GPU encoding decision
    uint32_t _gpuToken;
    BOOL _cpuAccess;
    NMV2Buffer *_gpuStore;
    NmIcbHeader _gpuHeader;
}
@property(copy) NSString *label;
@end

@interface NMV2IndirectCommand : NMV2Object <MTLIndirectRenderCommand, MTLIndirectComputeCommand> {
@public
    NMV2IndirectCommandBuffer *_icb;
    NSUInteger _index;
}
@end

@implementation NMV2IndirectCommandBuffer
+ (const char *)nmV2ReferenceIOGPUClassName { return "IOGPUMetalIndirectCommandBuffer"; }
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)size { return _commands.size(); }
- (MTLResourceID)gpuResourceID { return MTLResourceID{_backing.gpuAddress}; }
- (NSUInteger)allocatedSize { return _backing.allocatedSize; }
- (MTLResourceOptions)resourceOptions { return _options; }
- (MTLCPUCacheMode)cpuCacheMode { return (MTLCPUCacheMode)((_options >> MTLResourceCPUCacheModeShift) & 0xfu); }
- (MTLStorageMode)storageMode { return (MTLStorageMode)((_options >> MTLResourceStorageModeShift) & 0xfu); }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeTracked; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state { (void)state; return MTLPurgeableStateNonVolatile; }
- (id<MTLHeap>)heap { return nil; }
- (NSUInteger)heapOffset { return 0; }
- (void)makeAliasable {}
- (BOOL)isAliasable { return NO; }
- (kern_return_t)setOwnerWithIdentity:(task_id_token_t)token { (void)token; return KERN_SUCCESS; }
- (void)resetWithRange:(NSRange)range {
    if (_gpuStore) [NSException raise:NSInvalidArgumentException format:@"CPU reset of GPU ICB"];
    if (range.location > _commands.size() || range.length > _commands.size() - range.location) return;
    for (NSUInteger i = 0; i < range.length; ++i) _commands[range.location + i] = NMV2IcbCommand{};
}
- (id)_commandAtIndex:(NSUInteger)index {
    if (index >= _commands.size()) return nil;
    if (nm_features::icb()) {
        BOOL mixed = NO;
        NMV2_LOCK(self) {
            mixed = (_gpuStore != nil);
            if (!mixed) _cpuAccess = YES;
        }
        if (mixed) [NSException raise:NSInvalidArgumentException format:@"CPU access to GPU ICB"];
    }
    NMV2IndirectCommand *c = [[NMV2IndirectCommand alloc] init];
    c->_icb = self;
    c->_index = index;
    return c;
}
- (id<MTLIndirectRenderCommand>)indirectRenderCommandAtIndex:(NSUInteger)index { return [self _commandAtIndex:index]; }
- (id<MTLIndirectComputeCommand>)indirectComputeCommandAtIndex:(NSUInteger)index { return [self _commandAtIndex:index]; }
@end

@implementation NMV2IndirectCommand
#define NM_ICB_CMD NMV2IcbCommand &c = _icb->_commands[_index]
- (void)reset { _icb->_commands[_index] = NMV2IcbCommand{}; }
- (void)setBarrier { NM_ICB_CMD; c.barrier = YES; }
- (void)clearBarrier { NM_ICB_CMD; c.barrier = NO; }
// Render
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)state { NM_ICB_CMD; c.pipeline = state; }
- (void)setDepthStencilState:(id<MTLDepthStencilState>)state { NM_ICB_CMD; c.depthStencil = state; }
- (void)setDepthBias:(float)bias slopeScale:(float)slope clamp:(float)clamp {
    NM_ICB_CMD;
    c.hasDepthBias = YES;
    c.bias[0] = bias;
    c.bias[1] = slope;
    c.bias[2] = clamp;
}
- (void)setDepthClipMode:(MTLDepthClipMode)mode { NM_ICB_CMD; c.hasClip = YES; c.clip = mode; }
- (void)setCullMode:(MTLCullMode)mode { NM_ICB_CMD; c.hasCull = YES; c.cull = mode; }
- (void)setFrontFacingWinding:(MTLWinding)winding { NM_ICB_CMD; c.hasWinding = YES; c.winding = winding; }
- (void)setTriangleFillMode:(MTLTriangleFillMode)mode { NM_ICB_CMD; c.hasFill = YES; c.fill = mode; }
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self setVertexBuffer:buffer offset:offset attributeStride:MTLAttributeStrideStatic atIndex:index];
}
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    NM_ICB_CMD;
    nm_v2_icb_bind(c.vertexOrKernel, buffer, offset, stride, index);
}
- (void)setFragmentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    NM_ICB_CMD;
    nm_v2_icb_bind(c.fragment, buffer, offset, MTLAttributeStrideStatic, index);
}
- (void)drawPrimitives:(MTLPrimitiveType)type vertexStart:(NSUInteger)start vertexCount:(NSUInteger)count
         instanceCount:(NSUInteger)instances baseInstance:(NSUInteger)baseInstance {
    NM_ICB_CMD;
    c.kind = NMV2IcbCommand::kDraw;
    c.prim = type;
    c.n[0] = start;
    c.n[1] = count;
    c.n[2] = instances;
    c.n[3] = baseInstance;
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)type indexCount:(NSUInteger)count indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)buffer indexBufferOffset:(NSUInteger)offset instanceCount:(NSUInteger)instances
                   baseVertex:(NSInteger)baseVertex baseInstance:(NSUInteger)baseInstance {
    NM_ICB_CMD;
    c.kind = NMV2IcbCommand::kDrawIndexed;
    c.prim = type;
    c.n[0] = count;
    c.n[1] = indexType;
    c.n[2] = offset;
    c.n[3] = instances;
    c.n[4] = baseInstance;
    c.baseVertex = baseVertex;
    c.buffers[0] = buffer;
}
- (void)drawPatches:(NSUInteger)controlPoints patchStart:(NSUInteger)start patchCount:(NSUInteger)count
      patchIndexBuffer:(id<MTLBuffer>)patchIndex patchIndexBufferOffset:(NSUInteger)patchIndexOffset
         instanceCount:(NSUInteger)instances baseInstance:(NSUInteger)baseInstance
    tessellationFactorBuffer:(id<MTLBuffer>)factors tessellationFactorBufferOffset:(NSUInteger)factorOffset
    tessellationFactorBufferInstanceStride:(NSUInteger)factorStride {
    NM_ICB_CMD;
    c.kind = NMV2IcbCommand::kDrawPatches;
    const NSUInteger n[9] = {controlPoints, start, count, patchIndexOffset, instances, baseInstance, factorOffset, factorStride, 0};
    memcpy(c.n, n, sizeof(n));
    c.buffers[0] = patchIndex;
    c.buffers[1] = factors;
    c.buffers[2] = nil;
}
- (void)drawIndexedPatches:(NSUInteger)controlPoints patchStart:(NSUInteger)start patchCount:(NSUInteger)count
      patchIndexBuffer:(id<MTLBuffer>)patchIndex patchIndexBufferOffset:(NSUInteger)patchIndexOffset
    controlPointIndexBuffer:(id<MTLBuffer>)cpIndex controlPointIndexBufferOffset:(NSUInteger)cpIndexOffset
         instanceCount:(NSUInteger)instances baseInstance:(NSUInteger)baseInstance
    tessellationFactorBuffer:(id<MTLBuffer>)factors tessellationFactorBufferOffset:(NSUInteger)factorOffset
    tessellationFactorBufferInstanceStride:(NSUInteger)factorStride {
    NM_ICB_CMD;
    c.kind = NMV2IcbCommand::kDrawIndexedPatches;
    const NSUInteger n[9] = {controlPoints, start, count, patchIndexOffset, instances, baseInstance, factorOffset, factorStride, cpIndexOffset};
    memcpy(c.n, n, sizeof(n));
    c.buffers[0] = patchIndex;
    c.buffers[1] = factors;
    c.buffers[2] = cpIndex;
}
// Mesh shaders do not exist here, so neither do their pipelines.
- (void)setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index { (void)length; (void)index; }
- (void)setObjectBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index { (void)buffer; (void)offset; (void)index; }
- (void)setMeshBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index { (void)buffer; (void)offset; (void)index; }
- (void)drawMeshThreadgroups:(MTLSize)grid threadsPerObjectThreadgroup:(MTLSize)object threadsPerMeshThreadgroup:(MTLSize)mesh {
    (void)grid; (void)object; (void)mesh;
}
- (void)drawMeshThreads:(MTLSize)grid threadsPerObjectThreadgroup:(MTLSize)object threadsPerMeshThreadgroup:(MTLSize)mesh {
    (void)grid; (void)object; (void)mesh;
}
// Compute
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state { NM_ICB_CMD; c.pipeline = state; }
- (void)setKernelBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self setKernelBuffer:buffer offset:offset attributeStride:MTLAttributeStrideStatic atIndex:index];
}
- (void)setKernelBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    NM_ICB_CMD;
    nm_v2_icb_bind(c.vertexOrKernel, buffer, offset, stride, index);
}
- (void)concurrentDispatchThreadgroups:(MTLSize)grid threadsPerThreadgroup:(MTLSize)group {
    NM_ICB_CMD;
    c.kind = NMV2IcbCommand::kThreadgroups;
    c.grid = grid;
    c.group = group;
}
- (void)concurrentDispatchThreads:(MTLSize)grid threadsPerThreadgroup:(MTLSize)group {
    NM_ICB_CMD;
    c.kind = NMV2IcbCommand::kThreads;
    c.grid = grid;
    c.group = group;
}
- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height { (void)width; (void)height; }
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    NM_ICB_CMD;
    if (index >= kNMV2MaxComputeBufferSlots) return;
    for (auto &m : c.threadgroupMemory) {
        if (m.first == index) {
            m.second = length;
            return;
        }
    }
    c.threadgroupMemory.emplace_back((uint8_t)index, length);
}
- (void)setStageInRegion:(MTLRegion)region { NM_ICB_CMD; c.hasRegion = YES; c.region = region; }
#undef NM_ICB_CMD
@end

static id nm_v2_new_icb(id<MTLDevice> dev, MTLIndirectCommandBufferDescriptor *desc, NSUInteger count, MTLResourceOptions options) {
    // 16384 commands is Metal's limit for one indirect command buffer.
    if (!desc || count == 0u || count > 16384u) return nil;
    NMV2IndirectCommandBuffer *icb = [[NMV2IndirectCommandBuffer alloc] init];
    icb->_device = dev;
    icb->_desc = [desc copy];
    icb->_options = options;
    icb->_backing = [dev newBufferWithLength:count * 16u options:MTLResourceStorageModeShared];
    if (!icb->_backing) return nil;
    icb->_commands.resize(count);
    return icb;
}

// The execution range as the CPU sees it now. A range that a shader wrote is only known on the GPU, and there
// is no way to stop a replayed command from there.
static NSError *nm_v2_icb_indirect_range(id<MTLBuffer> buffer, NSUInteger offset, NSRange *out) {
    NMV2Buffer *b = [(id)buffer isKindOfClass:[NMV2Buffer class]] ? (NMV2Buffer *)buffer : nil;
    if (!b || (offset & 3u) != 0u || offset > b->_length || b->_length - offset < sizeof(MTLIndirectCommandBufferExecutionRange)) {
        return nm_make_error(NM_V2_ERR_INVALID_ARG, @"executeCommandsInBuffer: bad indirect range buffer");
    }
    if (b.storageMode == MTLStorageModePrivate || b->_gpuEverWritten.load(std::memory_order_acquire)) {
        return nm_make_error(NM_V2_ERR_UNSUPPORTED, @"executeCommandsInBuffer: an execution range written by the GPU is not supported");
    }
    MTLIndirectCommandBufferExecutionRange r;
    memcpy(&r, (const uint8_t *)b.contents + offset, sizeof(r));
    *out = NSMakeRange(r.location, r.length);
    return nil;
}

static BOOL nm_v2_icb_check_range(NMV2IndirectCommandBuffer *icb, NSRange range) {
    return icb && range.location <= icb->_commands.size() && range.length <= icb->_commands.size() - range.location;
}

static void nm_v2_icb_error(NMV2CommandBuffer *cb, NSError *error) {
    if (!cb || !error) return;
    NMV2_LOCK(cb) {
        if (!cb->_error) cb->_error = error;
    }
}

#include "NMIndirectDispatch.inc"
#include "NMIndirectDraw.inc"
// The classes adopt the protocols but leave these methods to the categories here.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wobjc-protocol-method-implementation"
@interface NMV2RenderCommandEncoder (NMIndirectCommands)
@end
@implementation NMV2RenderCommandEncoder (NMIndirectCommands)
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range {
    if (_ended || !_slots || range.length == 0u) return;
    NMV2IndirectCommandBuffer *icb = [(id)buffer isKindOfClass:[NMV2IndirectCommandBuffer class]] ? (NMV2IndirectCommandBuffer *)buffer : nil;
    if (!nm_v2_icb_check_range(icb, range)) {
        [self _recordError:NM_V2_ERR_INVALID_ARG message:@"executeCommandsInBuffer: range outside the indirect command buffer"];
        return;
    }
    if (icb->_gpuStore) {
        nm_icb_draw(self, icb, range, nil, 0);
        return;
    }
    MTLIndirectCommandBufferDescriptor *d = icb->_desc;
    const BOOL ownPipeline = !d.inheritPipelineState, ownBuffers = !d.inheritBuffers;
    // Properties of iOS 26; inherited when the descriptor does not know them.
    BOOL ownDss = NO, ownBias = NO, ownClip = NO, ownCull = NO, ownWinding = NO, ownFill = NO;
    if (@available(macOS 26.0, iOS 26.0, *)) {
        ownDss = !d.inheritDepthStencilState;
        ownBias = !d.inheritDepthBias;
        ownClip = !d.inheritDepthClipMode;
        ownCull = !d.inheritCullMode;
        ownWinding = !d.inheritFrontFacingWinding;
        ownFill = !d.inheritTriangleFillMode;
    }
    // The encoder's state, put back at the end. The bound objects are retained by the command buffer.
    NMV2RenderSlotTable *s = _slots;
    NMV2RenderPipelineState *const pipeline = _pipeline;
    NMV2DepthStencilState *const depthStencil = _depthStencil;
    const uint32_t cull = _cullMode, winding = _frontFacingCw, fill = _fillMode, clip = _depthClipClamp;
    const float bias[3] = {_depthBias, _depthSlopeScale, _depthBiasClamp};
    const uint32_t vsMask = _vsBufMask, fsMask = _fsBufMask, strideMask = _vsStrideMask;
    struct Slot {
        __unsafe_unretained NMV2Buffer *buffer;
        __unsafe_unretained NMV2TransientBO *transient;
        uint64_t offset, size;
        uint32_t stride;
    } vs[kNMV2MaxComputeBufferSlots], fs[kNMV2MaxComputeBufferSlots];
    if (ownBuffers) {
        for (uint32_t i = 0; i < kNMV2MaxComputeBufferSlots; ++i) {
            vs[i] = {s->vertexBuffers[i], s->vertexTransientBuffers[i], s->vertexOffsets[i], s->vertexSizes[i], s->vertexAttributeStrides[i]};
            fs[i] = {s->fragmentBuffers[i], s->fragmentTransientBuffers[i], s->fragmentOffsets[i], s->fragmentSizes[i], 0u};
        }
    }

    for (NSUInteger i = 0; i < range.length; ++i) {
        const NMV2IcbCommand &c = icb->_commands[range.location + i];
        if (c.kind == NMV2IcbCommand::kNone || c.kind >= NMV2IcbCommand::kThreadgroups) continue;
        if (ownPipeline) {
            if (!c.pipeline) continue;  // a command without a pipeline draws nothing
            [self setRenderPipelineState:c.pipeline];
        }
        if (ownBuffers) {
            // Slots the command leaves out are unbound, not what an earlier command or the encoder had there.
            uint32_t vsSet = 0u, fsSet = 0u;
            for (const NMV2IcbBinding &b : c.vertexOrKernel) {
                if (!b.buffer) continue;
                vsSet |= 1u << b.index;
                if (b.stride != MTLAttributeStrideStatic || (_vsStrideMask >> b.index & 1u) != 0u) {
                    [self setVertexBuffer:b.buffer offset:b.offset attributeStride:b.stride atIndex:b.index];
                } else {
                    [self setVertexBuffer:b.buffer offset:b.offset atIndex:b.index];
                }
            }
            for (const NMV2IcbBinding &b : c.fragment) {
                if (!b.buffer) continue;
                fsSet |= 1u << b.index;
                [self setFragmentBuffer:b.buffer offset:b.offset atIndex:b.index];
            }
            for (uint32_t m = _vsBufMask & ~vsSet; m; m &= m - 1u) [self setVertexBuffer:nil offset:0 atIndex:(NSUInteger)__builtin_ctz(m)];
            for (uint32_t m = _fsBufMask & ~fsSet; m; m &= m - 1u) [self setFragmentBuffer:nil offset:0 atIndex:(NSUInteger)__builtin_ctz(m)];
        }
        if (ownDss) [self setDepthStencilState:c.depthStencil];
        if (ownBias) [self setDepthBias:c.bias[0] slopeScale:c.bias[1] clamp:c.bias[2]];
        if (ownClip) [self setDepthClipMode:c.clip];
        if (ownCull) [self setCullMode:c.cull];
        if (ownWinding) [self setFrontFacingWinding:c.winding];
        if (ownFill) [self setTriangleFillMode:c.fill];
        if (c.barrier) {
            [self memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures
                             afterStages:MTLRenderStageVertex
                            beforeStages:MTLRenderStageVertex];
        }
        const NSUInteger *n = c.n;
        switch (c.kind) {
            case NMV2IcbCommand::kDraw:
                [self drawPrimitives:c.prim vertexStart:n[0] vertexCount:n[1] instanceCount:n[2] baseInstance:n[3]];
                break;
            case NMV2IcbCommand::kDrawIndexed:
                [self drawIndexedPrimitives:c.prim indexCount:n[0] indexType:(MTLIndexType)n[1] indexBuffer:c.buffers[0]
                          indexBufferOffset:n[2] instanceCount:n[3] baseVertex:c.baseVertex baseInstance:n[4]];
                break;
            case NMV2IcbCommand::kDrawPatches:
                [self setTessellationFactorBuffer:c.buffers[1] offset:n[6] instanceStride:n[7]];
                [self drawPatches:n[0] patchStart:n[1] patchCount:n[2] patchIndexBuffer:c.buffers[0]
                    patchIndexBufferOffset:n[3] instanceCount:n[4] baseInstance:n[5]];
                break;
            case NMV2IcbCommand::kDrawIndexedPatches:
                [self setTessellationFactorBuffer:c.buffers[1] offset:n[6] instanceStride:n[7]];
                [self drawIndexedPatches:n[0] patchStart:n[1] patchCount:n[2] patchIndexBuffer:c.buffers[0]
                    patchIndexBufferOffset:n[3] controlPointIndexBuffer:c.buffers[2] controlPointIndexBufferOffset:n[8]
                    instanceCount:n[4] baseInstance:n[5]];
                break;
            default: break;
        }
    }

    if (ownBuffers) {
        for (uint32_t i = 0; i < kNMV2MaxComputeBufferSlots; ++i) {
            const uint32_t bit = 1u << i;
            if (s->vertexBuffers[i] != vs[i].buffer || s->vertexTransientBuffers[i] != vs[i].transient ||
                s->vertexOffsets[i] != vs[i].offset || s->vertexSizes[i] != vs[i].size || s->vertexAttributeStrides[i] != vs[i].stride) {
                s->vertexBuffers[i] = vs[i].buffer;
                s->vertexTransientBuffers[i] = vs[i].transient;
                s->vertexOffsets[i] = vs[i].offset;
                s->vertexSizes[i] = vs[i].size;
                s->vertexAttributeStrides[i] = vs[i].stride;
                _vsDirtyVbSlotMask |= bit;
                _vsDirtyBufMask |= bit;
                _vsDirectUboDirtyBufMask |= bit;
            }
            if (s->fragmentBuffers[i] != fs[i].buffer || s->fragmentTransientBuffers[i] != fs[i].transient ||
                s->fragmentOffsets[i] != fs[i].offset || s->fragmentSizes[i] != fs[i].size) {
                s->fragmentBuffers[i] = fs[i].buffer;
                s->fragmentTransientBuffers[i] = fs[i].transient;
                s->fragmentOffsets[i] = fs[i].offset;
                s->fragmentSizes[i] = fs[i].size;
                _fsDirtyBufMask |= bit;
                _fsDirectUboDirtyBufMask |= bit;
            }
        }
        _vsBufMask = vsMask;
        _fsBufMask = fsMask;
        _vsStrideMask = strideMask;
    }
    if (ownPipeline && pipeline) [self setRenderPipelineState:pipeline];
    if (ownDss) [self setDepthStencilState:depthStencil];
    if (ownBias) [self setDepthBias:bias[0] slopeScale:bias[1] clamp:bias[2]];
    if (ownClip) [self setDepthClipMode:clip ? MTLDepthClipModeClamp : MTLDepthClipModeClip];
    if (ownWinding) [self setFrontFacingWinding:winding ? MTLWindingClockwise : MTLWindingCounterClockwise];
    if (ownFill) [self setTriangleFillMode:fill ? MTLTriangleFillModeLines : MTLTriangleFillModeFill];
    if (_cullMode != cull) {
        _cullMode = cull;
        _depthBiasDirty = YES;
    }
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer indirectBuffer:(id<MTLBuffer>)indirectBuffer
           indirectBufferOffset:(NSUInteger)offset {
    if (_ended) return;
    if ([(id)buffer isKindOfClass:[NMV2IndirectCommandBuffer class]] &&
        ((NMV2IndirectCommandBuffer *)buffer)->_gpuStore) {
        if (!indirectBuffer)
            [self _recordError:NM_V2_ERR_INVALID_ARG message:@"missing ICB range"];
        else
            nm_icb_draw(self, (NMV2IndirectCommandBuffer *)buffer, {}, indirectBuffer, offset);
        return;
    }
    NSRange range = {};
    NSError *err = nm_v2_icb_indirect_range(indirectBuffer, offset, &range);
    if (err) nm_v2_icb_error(_cmdBuf, err);
    else [self executeCommandsInBuffer:buffer withRange:range];
}
@end

@interface NMV2DeferredRenderCommandEncoder (NMIndirectCommands)
@end
@implementation NMV2DeferredRenderCommandEncoder (NMIndirectCommands)
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range {
    [self _push:^(NMV2RenderCommandEncoder *e) { [e executeCommandsInBuffer:buffer withRange:range]; }];
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer indirectBuffer:(id<MTLBuffer>)indirectBuffer
           indirectBufferOffset:(NSUInteger)offset {
    [self _push:^(NMV2RenderCommandEncoder *e) {
        [e executeCommandsInBuffer:buffer indirectBuffer:indirectBuffer indirectBufferOffset:offset];
    }];
}
@end

@interface NMV2ComputeCommandEncoder (NMIndirectCommands)
@end
@implementation NMV2ComputeCommandEncoder (NMIndirectCommands)
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range {
    if (!_cmdBuf || range.length == 0u) return;
    NMV2IndirectCommandBuffer *icb = [(id)buffer isKindOfClass:[NMV2IndirectCommandBuffer class]] ? (NMV2IndirectCommandBuffer *)buffer : nil;
    if (!nm_v2_icb_check_range(icb, range)) {
        nm_v2_icb_error(_cmdBuf, nm_make_error(NM_V2_ERR_INVALID_ARG, @"executeCommandsInBuffer: range outside the indirect command buffer"));
        return;
    }
    if (icb->_gpuStore) {
        nm_icb_dispatch(self, icb, range, nil, 0);
        return;
    }
    const BOOL ownPipeline = !icb->_desc.inheritPipelineState, ownBuffers = !icb->_desc.inheritBuffers;
    NMV2ComputePipelineState *const pipeline = _unspecializedPipeline;
    const uint32_t mask = _csBufMask;
    struct Slot {
        __unsafe_unretained NMV2Buffer *buffer;
        __unsafe_unretained NMV2TransientBO *transient;
        __strong NSData *bytes;
        uint64_t offset, size;
    } cs[kNMV2MaxComputeBufferSlots];
    uint64_t tgMem[kNMV2MaxComputeBufferSlots];
    memcpy(tgMem, _threadgroupMemLengths, sizeof(tgMem));
    if (ownBuffers) {
        for (uint32_t i = 0; i < kNMV2MaxComputeBufferSlots; ++i) {
            cs[i] = {_boundBuffers[i], _boundTransientBuffers[i], _boundInlineBytes[i], _boundOffsets[i], _boundSizes[i]};
        }
    }

    for (NSUInteger i = 0; i < range.length; ++i) {
        const NMV2IcbCommand &c = icb->_commands[range.location + i];
        if (c.kind != NMV2IcbCommand::kThreadgroups && c.kind != NMV2IcbCommand::kThreads) continue;
        if (ownPipeline) {
            if (!c.pipeline) continue;
            [self setComputePipelineState:c.pipeline];
        }
        if (ownBuffers) {
            uint32_t set = 0u;
            for (const NMV2IcbBinding &b : c.vertexOrKernel) {
                if (!b.buffer) continue;
                set |= 1u << b.index;
                if (b.stride != MTLAttributeStrideStatic) [self setBuffer:b.buffer offset:b.offset attributeStride:b.stride atIndex:b.index];
                else [self setBuffer:b.buffer offset:b.offset atIndex:b.index];
            }
            for (uint32_t m = _csBufMask & ~set; m; m &= m - 1u) [self setBuffer:nil offset:0 atIndex:(NSUInteger)__builtin_ctz(m)];
        }
        for (const auto &m : c.threadgroupMemory) [self setThreadgroupMemoryLength:m.second atIndex:m.first];
        if (c.hasRegion) [self setStageInRegion:c.region];
        if (c.barrier) [self memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
        if (c.kind == NMV2IcbCommand::kThreadgroups) [self dispatchThreadgroups:c.grid threadsPerThreadgroup:c.group];
        else [self dispatchThreads:c.grid threadsPerThreadgroup:c.group];
    }

    if (ownBuffers) {
        for (uint32_t i = 0; i < kNMV2MaxComputeBufferSlots; ++i) {
            if (_boundBuffers[i] == cs[i].buffer && _boundTransientBuffers[i] == cs[i].transient && _boundInlineBytes[i] == cs[i].bytes &&
                _boundOffsets[i] == cs[i].offset && _boundSizes[i] == cs[i].size) continue;
            _boundBuffers[i] = cs[i].buffer;
            _boundTransientBuffers[i] = cs[i].transient;
            _boundInlineBytes[i] = cs[i].bytes;
            _boundOffsets[i] = cs[i].offset;
            _boundSizes[i] = cs[i].size;
            _csDirtyBufMask |= 1u << i;
        }
        _csBufMask = mask;
    }
    for (uint32_t i = 0; i < kNMV2MaxComputeBufferSlots; ++i) {
        if (_threadgroupMemLengths[i] != tgMem[i]) [self setThreadgroupMemoryLength:(NSUInteger)tgMem[i] atIndex:i];
    }
    if (ownPipeline && pipeline) [self setComputePipelineState:pipeline];
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer indirectBuffer:(id<MTLBuffer>)indirectBuffer
           indirectBufferOffset:(NSUInteger)offset {
    if ([(id)buffer isKindOfClass:[NMV2IndirectCommandBuffer class]] &&
        ((NMV2IndirectCommandBuffer *)buffer)->_gpuStore) {
        if (!indirectBuffer) {
            nm_v2_icb_error(_cmdBuf, nm_make_error(NM_V2_ERR_INVALID_ARG, @"missing GPU ICB range buffer"));
            return;
        }
        nm_icb_dispatch(self, (NMV2IndirectCommandBuffer *)buffer, NSMakeRange(0, buffer.size), indirectBuffer, offset);
        return;
    }
    NSRange range = {};
    NSError *err = nm_v2_icb_indirect_range(indirectBuffer, offset, &range);
    if (err) nm_v2_icb_error(_cmdBuf, err);
    else [self executeCommandsInBuffer:buffer withRange:range];
}
@end

// The blit encoder's commands act on the recorded commands at once: like executeCommandsInBuffer:, in encoding order.
@interface NMV2BlitCommandEncoder (NMIndirectCommands)
@end
@implementation NMV2BlitCommandEncoder (NMIndirectCommands)
- (void)resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range {
    if ([(id)buffer isKindOfClass:[NMV2IndirectCommandBuffer class]] &&
        ((NMV2IndirectCommandBuffer *)buffer)->_gpuStore) {
        nm_icb_copy(_cmdBuf, nil, range, (NMV2IndirectCommandBuffer *)buffer, range.location);
        return;
    }
    if ([(id)buffer isKindOfClass:[NMV2IndirectCommandBuffer class]]) [buffer resetWithRange:range];
}
- (void)copyIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)source sourceRange:(NSRange)range
                      destination:(id<MTLIndirectCommandBuffer>)destination destinationIndex:(NSUInteger)index {
    NMV2IndirectCommandBuffer *s = [(id)source isKindOfClass:[NMV2IndirectCommandBuffer class]] ? (NMV2IndirectCommandBuffer *)source : nil;
    NMV2IndirectCommandBuffer *d = [(id)destination isKindOfClass:[NMV2IndirectCommandBuffer class]] ? (NMV2IndirectCommandBuffer *)destination : nil;
    if (!nm_v2_icb_check_range(s, range) || !nm_v2_icb_check_range(d, NSMakeRange(index, range.length))) {
        nm_v2_icb_error(_cmdBuf, nm_make_error(NM_V2_ERR_INVALID_ARG, @"copyIndirectCommandBuffer: range outside a buffer"));
        return;
    }
    if (s->_gpuStore || d->_gpuStore) {
        nm_icb_copy(_cmdBuf, s, range, d, index);
        return;
    }
    const std::vector<NMV2IcbCommand> tmp(s->_commands.begin() + (ptrdiff_t)range.location,
                                          s->_commands.begin() + (ptrdiff_t)(range.location + range.length));
    std::copy(tmp.begin(), tmp.end(), d->_commands.begin() + (ptrdiff_t)index);
}
- (void)optimizeIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range {
    if ([(id)buffer isKindOfClass:[NMV2IndirectCommandBuffer class]] &&
        ((NMV2IndirectCommandBuffer *)buffer)->_gpuStore) {
        nm_v2_icb_error(_cmdBuf, nm_make_error(NM_V2_ERR_UNSUPPORTED, @"GPU ICB optimization unsupported"));
        return;
    }
    (void)buffer; (void)range;  // a replay has nothing to optimise
}
@end
#pragma clang diagnostic pop
