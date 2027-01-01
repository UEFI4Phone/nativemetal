// SPDX-License-Identifier: BSD-2-Clause-Patent
// Restricted opt-in adapters. Do not claim protocol completeness. One ordering
// domain per device; reject unrepresentable calls instead of dropping work.
#include "NMMetal4Queue.hpp"
#include "NMMetal4Tensor.inc"
using NM4Core = nm4::Queue;
static void nm4_require(bool ok, NSString *why) {
    if (!ok) [NSException raise:NSInvalidArgumentException format:@"Metal 4: %@", why];
}
static void nm4_check(nm4::Error e) {
    if (e != nm4::Error::ok)
        [NSException raise:NSInvalidArgumentException format:@"Metal 4 operation refused (%u)", unsigned(e)];
}
static NMV2Buffer *nm4_buffer_for_va(id<MTLDevice> device, uint64_t address) {
    NMV2DeviceState *st = nm_v2_state(device);
    NMV2Buffer *buffer = nil;
    if (st && address) {
        os_unfair_lock_lock(&st->_bufVaMapLock);
        auto it = st->_bufVaMap.upper_bound(address);
        while (it != st->_bufVaMap.begin()) {
            --it;
            if (address < it->second.endVa && it->second.res.token_id) {
                buffer = it->second.owner;
                if (buffer) break;
            }
            if (address - it->first > (2ull << 30)) break;
        }
        os_unfair_lock_unlock(&st->_bufVaMapLock);
    }
    return buffer;
}
@interface NM4Domain : NSObject {
@public
    id<MTLCommandQueue> legacy;
    std::unique_ptr<NM4Core> queue;
}
@end
@implementation NM4Domain
@end
@interface NM4WeakDomain : NSObject
@property (nonatomic, weak) NM4Domain *value;
@end
@implementation NM4WeakDomain
@end
static NM4Domain *nm4_domain(id<MTLDevice> dev) {
    if (!nm_features::metal4()) return nil;
    static char key;
    static NMV2Lock domainLock{};
    NMV2_LOCK_RAW(domainLock) {
        NM4WeakDomain *ref = objc_getAssociatedObject(dev, &key);
        NM4Domain *d = ref.value;
        if (d) return d;
        if (!ref) {
            ref = [NM4WeakDomain new];
            objc_setAssociatedObject(dev, &key, ref, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        }
        d = [NM4Domain new];
        d->legacy = [dev newCommandQueue];
        if (!d->legacy) return nil;
        d->queue = std::make_unique<NM4Core>(d->legacy);
        ref.value = d;
        return d;
    }
}
@interface NM4Object : NSObject {
@public
    NM4Domain *domain;
}
@property (copy) NSString *label;
- (id<MTLDevice>)device;
@end
@implementation NM4Object
- (id<MTLDevice>)device {
    return domain->legacy.device;
}
@end
@interface NM4CommandAllocator : NM4Object {
@public
    std::shared_ptr<NM4Core::Allocator> pool;
}
@end
@implementation NM4CommandAllocator
- (void)reset {
    // A program resets when its event was signalled, which can be before our completion handler ran. The recordings
    // belong to the command buffers, so a new pool takes nothing away from those that still finish.
    if (pool->onlyRunning())
        pool = std::make_shared<NM4Core::Allocator>(*domain->queue);
    else
        nm4_check(pool->reset());
}
@end
@interface NM4ArgumentTable : NM4Object {
@public
    std::unique_ptr<NM4Core::Arguments> args;
    BOOL supportsStrides;
}
@end
@implementation NM4ArgumentTable
- (NMV2Tensor *)nm4_tensorAtIndex:(NSUInteger)i {
    return (NMV2Tensor *)args->tensorAt(i);
}
- (void)setAddress:(MTLGPUAddress)address atIndex:(NSUInteger)index {
    if (!address) {
        nm4_check(args->clearBuffer(index));
        return;
    }
    if (args->changeOffset(index, address)) return;
    NMV2Buffer *buffer = nm4_buffer_for_va(self.device, address);
    const uint64_t offset = buffer ? address - buffer.gpuAddress : UINT64_MAX;
    nm4_check(args->setAddress(index, buffer, address, buffer && offset < buffer.length ? buffer.length - offset : 0));
}
- (void)setAddress:(MTLGPUAddress)address attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    if (!address) {
        nm4_check(args->clearBuffer(index));
        return;
    }
    nm4_require(supportsStrides && (stride == NSUIntegerMax || (stride > 0 && stride <= 4095)),
                @"invalid vertex stride or table not enabled");
    auto b = nm4_buffer_for_va(self.device, address);
    nm4_require(b && address >= b.gpuAddress && address - b.gpuAddress < b.length, @"vertex address not mapped");
    nm4_check(args->setAddress(index, b, address, b.length - (address - b.gpuAddress), stride));
}
- (void)setResource:(MTLResourceID)resourceID atBufferIndex:(NSUInteger)index {
    const uint64_t rid = resourceID._impl;
    if (!rid) {
        nm4_check(args->clearBuffer(index));
        return;
    }
    NMV2Tensor *tensor = rid ? (NMV2Tensor *)nmTensors.lookup(rid, self.device) : nil;
    if (tensor) {
        nm4_check(args->setTensor(index, tensor));
        return;
    }
    NMV2Buffer *buffer = rid ? nm4_buffer_for_va(self.device, rid) : nil;
    if (buffer && [buffer gpuResourceID]._impl != rid) buffer = nil;
    nm4_check(args->setAddress(index, buffer, rid, buffer ? buffer.length : 0));
}
- (void)setTexture:(MTLResourceID)resourceID atIndex:(NSUInteger)index {
    const uint64_t rid = resourceID._impl;
    id obj = rid ? nm4res_lookup_texture(self.device, rid) : nil;
    NMV2Texture *tex = nm_v2_as_texture(obj);
    if (tex && (tex.device != self.device || !nm4res_texture_current(tex, rid))) tex = nil;
    nm4_check(args->setTexture(index, tex));
}
- (void)setSamplerState:(MTLResourceID)resourceID atIndex:(NSUInteger)index {
    const uint64_t rid = resourceID._impl;
    id obj = rid ? nm4res_lookup_sampler(self.device, rid) : nil;
    NMV2SamplerState *smp = nm_v2_as_sampler(obj);
    if (smp && (smp.device != self.device || !nm4res_sampler_current(smp, rid))) smp = nil;
    nm4_check(args->setSampler(index, smp));
}
@end
@interface NM4CommandBuffer : NM4Object {
@public
    NM4Core::Handle handle;
    BOOL encoding;
    NSError *passError;
    NSUInteger debugDepth;
}
- (id)rejectPass:(NSString *)why;
@end
static bool nm4PsoMatchesPass(id<MTLRenderPipelineState> p, const nm4::RenderPassSnapshot &snapshot,
                              id<MTLDevice> dev) {
    NMV2RenderPipelineState *pso = nm_v2_as_render_pso(p);
    if (!pso || !dev || pso.device != dev || !pso->_hasMrtExt) return false;
    for (unsigned i = 0; i < snapshot.colorCount; i++) {
        if (!snapshot.colors[i].active) {
            if (pso->_mrtExt.mrts[i].pixel_format != NM_FMT_NONE) return false;
            continue;
        }
        const uint16_t want = nm_v2_map_mtl_pixel_format((uint64_t)snapshot.colors[i].pixelFormat);
        if (!want || pso->_mrtExt.mrts[i].pixel_format != want) return false;
    }
    for (unsigned i = snapshot.colorCount; i < 8; i++)
        if (pso->_mrtExt.mrts[i].pixel_format != NM_FMT_NONE) return false;
    NMV2DeviceState *st = nm_v2_state(dev);
    const NSUInteger eff = nm_v2_effective_sample_count(snapshot.sampleCount, nm_v2_state_chip_id(st));
    return pso->_descTemplate.sample_count == eff;
}
@interface NM4Encoder : NSObject {
@public
    NM4CommandBuffer *owner;
    NM4ArgumentTable *table;
    id<MTLComputePipelineState> compute;
    id<MTLRenderPipelineState> raster;
    id<MTLTexture> color;
    MTLRenderPassDescriptor *frozenPass;
    std::unique_ptr<nm4::RenderPass> render;
    BOOL drawn;
    BOOL drawRejected, afterStore;
    std::shared_ptr<nm4::RenderPassSnapshot> pass;
    NM4ArgumentTable *vertexTable;
    NM4ArgumentTable *fragmentTable;
    std::array<NSUInteger, 31> localBytes;
    NSMutableArray<NSString *> *debugGroups;
}
@property (copy) NSString *label;
- (void)nm4_drawIndexed:(MTLPrimitiveType)t
             indexCount:(NSUInteger)c
              indexType:(MTLIndexType)ty
                address:(MTLGPUAddress)addr
                 length:(NSUInteger)len
          instanceCount:(NSUInteger)ic
             baseVertex:(NSInteger)bv
           baseInstance:(NSUInteger)bi;
@end
@implementation NM4Encoder
#include "NMMetal4RenderState.inc"
- (void)setThreadgroupMemoryLength:(NSUInteger)n atIndex:(NSUInteger)i {
    nm4_require(owner && !render && i < localBytes.size() && !(n & 15) && n <= 32768,
                @"invalid compute threadgroup memory index, alignment or size");
    NSUInteger total = n;
    for (size_t j = 0; j < localBytes.size(); ++j)
        if (j != i) total += localBytes[j];
    nm4_require(total <= owner.device.maxThreadgroupMemoryLength, @"threadgroup memory exceeds device limit");
    localBytes[i] = n;
}
- (void)pushDebugGroup:(NSString *)name {
    nm4_require(owner && name, @"debug group needs an active encoder and a name");
    if (!debugGroups) debugGroups = [NSMutableArray new];
    NSString *s = [name copy];
    [debugGroups addObject:s];
    if (render) render->update(^(id<MTLRenderCommandEncoder> e) { [e pushDebugGroup:s]; });
}
- (void)popDebugGroup {
    nm4_require(owner && debugGroups.count, @"unmatched encoder debug group");
    [debugGroups removeLastObject];
    if (render) render->update(^(id<MTLRenderCommandEncoder> e) { [e popDebugGroup]; });
}
- (void)insertDebugSignpost:(NSString *)name {
    nm4_require(owner && name, @"invalid signpost");
    NSString *s = [name copy];
    if (render) render->update(^(id<MTLRenderCommandEncoder> e) { [e insertDebugSignpost:s]; });
    if (getenv("NM_TRACE_GROUPS")) NSLog(@"%@ %@: %@", self.label, debugGroups, s);
}
- (void)setVisibilityResultMode:(MTLVisibilityResultMode)m offset:(NSUInteger)off {
    nm4_require(render && pass && m <= MTLVisibilityResultModeCounting &&
                    (m == MTLVisibilityResultModeDisabled ||
                     (pass->visibility && !(off & 7) && off <= pass->visibility.length - 8)),
                @"visibility result buffer missing or offset invalid");
    render->update(^(id<MTLRenderCommandEncoder> e) { [e setVisibilityResultMode:m offset:off]; });
}
- (void)setColorStoreAction:(MTLStoreAction)s atIndex:(NSUInteger)i {
    nm4_require(render && i < 8 && pass->colors[i].active && nm4::nm4ValidStoreAction(s) && s != MTLStoreActionUnknown,
                @"invalid color store target or action");
    auto a = frozenPass.colorAttachments[i];
    nm4_require(nm4::nm4HasResolveStore(s) == (a.resolveTexture != nil) &&
                    (a.texture.storageMode != MTLStorageModeMemoryless || s == MTLStoreActionDontCare ||
                     s == MTLStoreActionMultisampleResolve),
                @"incompatible color store/resolve");
    a.storeAction = s;
}
- (void)setDepthStoreAction:(MTLStoreAction)s {
    nm4_require(render && pass->depth.active && nm4::nm4ValidStoreAction(s) && s != MTLStoreActionUnknown &&
                    nm4::nm4HasResolveStore(s) == (frozenPass.depthAttachment.resolveTexture != nil),
                @"invalid depth store action");
    frozenPass.depthAttachment.storeAction = s;
}
- (void)setStencilStoreAction:(MTLStoreAction)s {
    nm4_require(render && pass->stencil && (s == MTLStoreActionStore || s == MTLStoreActionDontCare),
                @"invalid stencil store action");
    frozenPass.stencilAttachment.storeAction = s;
}
#include "NMMetal4Barriers.inc"
#include "NMMetal4Blit.inc"
#include "NMMetal4TensorCopy.inc"
- (void)setComputePipelineState:(id<MTLComputePipelineState>)p {
    nm4_require(owner && !color && p && p.device == owner.device, @"compute pipeline");
    compute = p;
}
- (void)setArgumentTable:(id<MTL4ArgumentTable>)t {
    nm4_require(owner && !color && [(id)t isKindOfClass:NM4ArgumentTable.class] &&
                    ((NM4ArgumentTable *)t)->domain == owner->domain,
                @"argument table");
    table = (NM4ArgumentTable *)t;
}
- (void)dispatchThreadgroups:(MTLSize)n threadsPerThreadgroup:(MTLSize)w {
    nm4_require(owner && !color && table && compute, @"compute state");
    nm4_check(owner->handle->computeGrid(compute, *table->args, n, w, false, nil, 0, false, localBytes));
}
// Copyright (c) 2026, UniXNU contributors. BSD-2-Clause-Patent.
// Adapted from DinnerABC #167 (17aedcc2) with explicit range rejection.
- (void)dispatchThreadgroupsWithIndirectBuffer:(MTLGPUAddress)address threadsPerThreadgroup:(MTLSize)group {
    nm4_require(owner && !color && table && compute && address && !(address & 3u),
                @"invalid indirect dispatch state or address");
    id<MTLBuffer> buf = nm4_buffer_for_va(owner.device, address);
    nm4_require(buf && buf.gpuAddress && address >= buf.gpuAddress, @"unknown indirect argument buffer");
    nm4_check(owner->handle->computeGrid(compute, *table->args, {1, 1, 1}, group, false, buf, address - buf.gpuAddress,
                                         false, localBytes));
}
- (void)dispatchThreadsWithIndirectBuffer:(MTLGPUAddress)address {
    (void)address;
    nm4_require(false, @"24-byte dynamic threadgroup shape is not supported by this backend");
}
- (void)dispatchThreads:(MTLSize)n threadsPerThreadgroup:(MTLSize)w {
    nm4_require(owner && !color && table && compute, @"compute state");
    nm4_check(owner->handle->computeGrid(compute, *table->args, n, w, true, nil, 0, false, localBytes));
}
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)p {
    nm4_require(owner && color && render && pass && p && nm4PsoMatchesPass(p, *pass, owner.device),
                @"render pipeline (format/sample mismatch)");
    nm4_check(render->setPipelineState(p));
    raster = p;
}
- (void)setViewport:(MTLViewport)v {
    nm4_require(owner && color && render, @"render encoder");
    nm4_check(render->setViewport(v));
}
- (void)setViewports:(const MTLViewport *)v count:(NSUInteger)n {
    nm4_require(v && n == 1, @"single viewport only");
    [self setViewport:v[0]];
}
- (void)setScissorRect:(MTLScissorRect)r {
    nm4_require(owner && color && render, @"render encoder");
    nm4_check(render->setScissorRect(r));
}
- (void)setScissorRects:(const MTLScissorRect *)r count:(NSUInteger)n {
    nm4_require(r && n == 1, @"single scissor only");
    [self setScissorRect:r[0]];
}
- (void)setVertexBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    nm4_require(owner && color && render, @"render encoder");
    nm4_check(render->setVertexBuffer(b, o, i));
}
- (void)setFragmentBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    nm4_require(owner && color && render, @"render encoder");
    nm4_check(render->setFragmentBuffer(b, o, i));
}
- (void)setArgumentTable:(id<MTL4ArgumentTable>)t atStages:(MTLRenderStages)stages {
    nm4_require(owner && color && t && [(id)t isKindOfClass:NM4ArgumentTable.class] &&
                    ((NM4ArgumentTable *)t)->domain == owner->domain && stages &&
                    (stages & ~(MTLRenderStageVertex | MTLRenderStageFragment)) == 0,
                @"render argument table stages");
    if (stages & MTLRenderStageVertex) vertexTable = (NM4ArgumentTable *)t;
    if (stages & MTLRenderStageFragment) fragmentTable = (NM4ArgumentTable *)t;
}
- (void)nm4_snapshotDraw {
    nm4_require(owner && color && render && raster && !drawRejected, @"render encoder");
    drawRejected = YES;
    nm4_check(owner->handle->snapshotTables(*render, vertexTable ? vertexTable->args.get() : nullptr,
                                            fragmentTable ? fragmentTable->args.get() : nullptr));
}
// DinnerABC #167 render indirect selectors; preserve the address bounds.
- (void)drawPrimitives:(MTLPrimitiveType)t indirectBuffer:(MTLGPUAddress)a {
    [self nm4_snapshotDraw];
    auto arg = nm4_buffer_for_va(owner.device, a);
    nm4_require(arg && arg.gpuAddress && a >= arg.gpuAddress && !(a & 3), @"indirect argument address");
    nm4_check(render->drawIndirect(t, arg, a - arg.gpuAddress));
    drawRejected = NO;
    drawn = YES;
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t
                    indexType:(MTLIndexType)ty
                  indexBuffer:(MTLGPUAddress)b
            indexBufferLength:(NSUInteger)len
               indirectBuffer:(MTLGPUAddress)a {
    [self nm4_snapshotDraw];
    auto arg = nm4_buffer_for_va(owner.device, a);
    auto idx = nm4_buffer_for_va(owner.device, b);
    nm4_require(arg && arg.gpuAddress && a >= arg.gpuAddress && !(a & 3) && idx && idx.gpuAddress &&
                    b >= idx.gpuAddress,
                @"indirect indexed addresses");
    nm4_check(render->drawIndirect(t, arg, a - arg.gpuAddress, idx, b - idx.gpuAddress, len, ty));
    drawRejected = NO;
    drawn = YES;
}
- (void)drawPrimitives:(MTLPrimitiveType)t vertexStart:(NSUInteger)s vertexCount:(NSUInteger)n {
    [self nm4_snapshotDraw];
    nm4_check(render->draw(t, s, n, 1, 0));
    drawRejected = NO;
    drawn = YES;
}
- (void)drawPrimitives:(MTLPrimitiveType)t
           vertexStart:(NSUInteger)s
           vertexCount:(NSUInteger)n
         instanceCount:(NSUInteger)i {
    [self nm4_snapshotDraw];
    nm4_check(render->draw(t, s, n, i, 0));
    drawRejected = NO;
    drawn = YES;
}
- (void)drawPrimitives:(MTLPrimitiveType)t
           vertexStart:(NSUInteger)s
           vertexCount:(NSUInteger)n
         instanceCount:(NSUInteger)i
          baseInstance:(NSUInteger)b {
    [self nm4_snapshotDraw];
    nm4_check(render->draw(t, s, n, i, b));
    drawRejected = NO;
    drawn = YES;
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t
                   indexCount:(NSUInteger)c
                    indexType:(MTLIndexType)ty
                  indexBuffer:(id<MTLBuffer>)b
            indexBufferOffset:(NSUInteger)o {
    [self nm4_snapshotDraw];
    nm4_check(render->drawIndexed(t, c, ty, b, o, 1, 0, 0));
    drawRejected = NO;
    drawn = YES;
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t
                   indexCount:(NSUInteger)c
                    indexType:(MTLIndexType)ty
                  indexBuffer:(id<MTLBuffer>)b
            indexBufferOffset:(NSUInteger)o
                instanceCount:(NSUInteger)i {
    [self nm4_snapshotDraw];
    nm4_check(render->drawIndexed(t, c, ty, b, o, i, 0, 0));
    drawRejected = NO;
    drawn = YES;
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t
                   indexCount:(NSUInteger)c
                    indexType:(MTLIndexType)ty
                  indexBuffer:(id<MTLBuffer>)b
            indexBufferOffset:(NSUInteger)o
                instanceCount:(NSUInteger)i
                   baseVertex:(NSInteger)bv
                 baseInstance:(NSUInteger)bi {
    [self nm4_snapshotDraw];
    nm4_check(render->drawIndexed(t, c, ty, b, o, i, bv, bi));
    drawRejected = NO;
    drawn = YES;
}
- (void)nm4_drawIndexed:(MTLPrimitiveType)t
             indexCount:(NSUInteger)c
              indexType:(MTLIndexType)ty
                address:(MTLGPUAddress)addr
                 length:(NSUInteger)len
          instanceCount:(NSUInteger)ic
             baseVertex:(NSInteger)bv
           baseInstance:(NSUInteger)bi {
    [self nm4_snapshotDraw];
    const NSUInteger elem = ty == MTLIndexTypeUInt16 ? 2 : (ty == MTLIndexTypeUInt32 ? 4 : 0);
    nm4_require(elem && addr && len && c && !(len % elem) && !(addr % elem) && c <= len / elem, @"indexed draw range");
    id<MTLBuffer> buffer = nm4_buffer_for_va(owner.device, addr);
    const uint64_t base = buffer.gpuAddress;
    nm4_require(buffer && buffer.device == owner.device && base && addr >= base && addr - base < buffer.length &&
                    len <= buffer.length - (addr - base),
                @"index buffer bounds");
    NSUInteger offset = (NSUInteger)(addr - base);
    nm4_check(render->drawIndexed(t, c, ty, buffer, offset, ic, bv, bi));
    drawRejected = NO;
    drawn = YES;
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t
                   indexCount:(NSUInteger)c
                    indexType:(MTLIndexType)ty
                  indexBuffer:(MTLGPUAddress)b
            indexBufferLength:(NSUInteger)l {
    [self nm4_drawIndexed:t indexCount:c indexType:ty address:b length:l instanceCount:1 baseVertex:0 baseInstance:0];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t
                   indexCount:(NSUInteger)c
                    indexType:(MTLIndexType)ty
                  indexBuffer:(MTLGPUAddress)b
            indexBufferLength:(NSUInteger)l
                instanceCount:(NSUInteger)i {
    [self nm4_drawIndexed:t indexCount:c indexType:ty address:b length:l instanceCount:i baseVertex:0 baseInstance:0];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t
                   indexCount:(NSUInteger)c
                    indexType:(MTLIndexType)ty
                  indexBuffer:(MTLGPUAddress)b
            indexBufferLength:(NSUInteger)l
                instanceCount:(NSUInteger)i
                   baseVertex:(NSInteger)bv
                 baseInstance:(NSUInteger)bi {
    [self nm4_drawIndexed:t indexCount:c indexType:ty address:b length:l instanceCount:i baseVertex:bv baseInstance:bi];
}
- (void)endEncoding {
    nm4_require(!debugGroups.count, @"unclosed encoder debug group");
    if (color) {
        nm4_require(owner && render && !drawRejected, @"empty render or ended encoder");
        for (unsigned i = 0; i < pass->colorCount; i++)
            if (pass->colors[i].active && frozenPass.colorAttachments[i].storeAction == MTLStoreActionUnknown)
                [owner rejectPass:@"missing deferred color store action"];
        if (pass->stencil && frozenPass.stencilAttachment.storeAction == MTLStoreActionUnknown)
            [owner rejectPass:@"missing deferred stencil store action"];
        if (pass->depth.active && frozenPass.depthAttachment.storeAction == MTLStoreActionUnknown)
            [owner rejectPass:@"missing deferred depth store action"];
        nm4_check(owner->handle->replayRender(frozenPass, *render));
        if (afterStore) nmFullBarrier(owner);
        render.reset();
        pass.reset();
        frozenPass = nil;
        color = nil;
        vertexTable = nil;
        fragmentTable = nil;
        raster = nil;
        owner->encoding = NO;
        owner = nil;
        return;
    }
    nm4_require(owner, @"empty compute or ended encoder");
    owner->encoding = NO;
    owner = nil;
}
@end
#include "NMMetal4Residency.inc"
#include "NMMetal4ML.inc"
@implementation NM4CommandBuffer
- (void)pushDebugGroup:(NSString *)name {
    nm4_require(name && !encoding, @"command debug group requires name and no active encoder");
    NSString *s = [name copy];
    nm4_check(handle->recordOrderedSegment(^bool(id<MTLCommandBuffer> cb) {
        [cb pushDebugGroup:s];
        return true;
    }));
    ++debugDepth;
}
- (void)popDebugGroup {
    nm4_require(debugDepth && !encoding, @"unmatched command debug group");
    nm4_check(handle->recordOrderedSegment(^bool(id<MTLCommandBuffer> cb) {
        [cb popDebugGroup];
        return true;
    }));
    --debugDepth;
}
- (NSError *)error {
    return passError;
}
- (id)rejectPass:(NSString *)why {
    if (!passError) passError = nm_make_error(NM_V2_ERR_INVALID_ARG, why);
    nm4_require(false, why);
    return nil;
}
- (id<MTL4MachineLearningCommandEncoder>)machineLearningCommandEncoder {
    nm4_require(!encoding && handle->status() == nm4::Phase::recording, @"not recording or encoder active");
    NM4MLEncoder *e = [NM4MLEncoder new];
    e->owner = self;
    encoding = YES;
    return (id<MTL4MachineLearningCommandEncoder>)e;
}
- (void)useResidencySet:(id<MTLResidencySet>)s {
    [self useResidencySets:&s count:1];
}
- (void)useResidencySets:(const id<MTLResidencySet> *)sets count:(NSUInteger)n {
    nm4_check(handle->useResidencySets(nm4CheckedSets(self.device, sets, n)));
}
- (void)beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)a {
    nm4_require(!encoding && [(id)a isKindOfClass:NM4CommandAllocator.class], @"allocator");
    nm4_require(((NM4CommandAllocator *)a)->domain == domain, @"foreign allocator");
    // Programs use one command buffer for all frames and begin the next one while the last one runs. The queue keeps
    // the running recording.
    if (handle->status() == nm4::Phase::submitted) handle = std::make_shared<NM4Core::Buffer>(*domain->queue);
    nm4_check(handle->begin(((NM4CommandAllocator *)a)->pool));
    passError = nil;
}
- (id)computeCommandEncoder {
    nm4_require(!encoding && handle->status() == nm4::Phase::recording, @"not recording or encoder active");
    NM4Encoder *e = [NM4Encoder new];
    e->owner = self;
    encoding = YES;
    return e;
}
- (id)renderCommandEncoderWithDescriptor:(MTL4RenderPassDescriptor *)d {
    auto snapshot = std::make_shared<nm4::RenderPassSnapshot>();
    nm4_require(!encoding && handle->status() == nm4::Phase::recording, @"render pass requires recording");
    if (!nm4FreezeRenderPass(d, self.device, *snapshot)) {
        if (!d) return [self rejectPass:@"missing render pass descriptor"];
        if (d.renderTargetArrayLength > 1) return [self rejectPass:@"layered rendering unavailable"];
        if (d.rasterizationRateMap || d.supportColorAttachmentMapping)
            return [self rejectPass:@"unsupported rate map or color mapping"];
        if (d.tileWidth || d.tileHeight || d.imageblockSampleLength || d.threadgroupMemoryLength)
            return [self rejectPass:@"tile/imageblock render pass unsupported"];
        for (unsigned i = 0; i < 8; ++i) {
            auto a = d.colorAttachments[i];
            if (a.texture || a.resolveTexture)
                return [self rejectPass:[NSString stringWithFormat:@"invalid attachment set: color %u format=%lu "
                                                                   @"level=%lu slice=%lu samples=%lu store=%lu",
                                                                   i, (unsigned long)a.texture.pixelFormat,
                                                                   (unsigned long)a.level, (unsigned long)a.slice,
                                                                   (unsigned long)a.texture.sampleCount,
                                                                   (unsigned long)a.storeAction]];
        }
        return [self rejectPass:@"missing render target or incompatible depth/stencil attachment"];
    }
    auto legacy = nm4MakeRenderPassDescriptor(*snapshot);
    if (!legacy) return [self rejectPass:@"failed to create legacy render pass"];
    NM4Encoder *e = [self computeCommandEncoder];
    e->pass = snapshot;
    e->color = snapshot->depth.texture ?: snapshot->stencil.texture;
    for (unsigned i = 0; !e->color && i < snapshot->colorCount; i++) e->color = snapshot->colors[i].texture;
    e->frozenPass = legacy;
    e->render = std::make_unique<nm4::RenderPass>(self.device, snapshot->width, snapshot->height);
    return e;
}
- (id)renderCommandEncoderWithDescriptor:(MTL4RenderPassDescriptor *)d options:(MTL4RenderEncoderOptions)opts {
    if (opts != MTL4RenderEncoderOptionNone) return [self rejectPass:@"unsupported suspend/resume render pass"];
    return [self renderCommandEncoderWithDescriptor:d];
}
- (void)endCommandBuffer {
    nm4_require(!debugDepth, @"unclosed command debug group");
    nm4_require(!encoding, @"encoder active");
    nm4_check(handle->end());
}
@end
#include "NMMetal4Feedback.inc"
#if NM_V2_HOST_TEST
static std::atomic<unsigned> mockDisplayDelay{0};
extern "C" void nm_test_display_delay(unsigned ms) { mockDisplayDelay.store(ms); }
#endif
@interface NMDisplayTicket : NSObject {
@public
    dispatch_group_t group;
    BOOL failed;
}
@end
@implementation NMDisplayTicket
- (instancetype)init {
    if ((self = [super init])) group = dispatch_group_create();
    return self;
}
@end
@interface NM4CommandQueue : NM4Object {
    NMV2Lock displayLock;
    NMDisplayTicket *tailDisplay;
    NM4QueueResidency _nm4Residency;
@public
    dispatch_queue_t feedbackQueue;
}
@end
@implementation NM4CommandQueue
#include "NMMetal4Drawable.inc"
- (void)addResidencySet:(id<MTLResidencySet>)s {
    nm4_check(_nm4Residency.change(nm4CheckedSets(self.device, &s, 1), true));
}
- (void)addResidencySets:(const id<MTLResidencySet> *)sets count:(NSUInteger)n {
    nm4_check(_nm4Residency.change(nm4CheckedSets(self.device, sets, n), true));
}
- (void)removeResidencySet:(id<MTLResidencySet>)s {
    nm4_check(_nm4Residency.change(nm4CheckedSets(self.device, &s, 1), false));
}
- (void)removeResidencySets:(const id<MTLResidencySet> *)sets count:(NSUInteger)n {
    nm4_check(_nm4Residency.change(nm4CheckedSets(self.device, sets, n), false));
}
- (std::vector<NM4Core::Handle>)nm4_batch:(const id<MTL4CommandBuffer> *)buffers count:(NSUInteger)count {
    nm4_require(buffers && count && count <= 256, @"batch count");
    std::vector<NM4Core::Handle> batch;
    batch.reserve(count);
    for (NSUInteger i = 0; i < count; i++) {
        nm4_require([(id)buffers[i] isKindOfClass:NM4CommandBuffer.class], @"foreign buffer");
        batch.push_back(((NM4CommandBuffer *)buffers[i])->handle);
    }
    return batch;
}
- (NSError *)batchFailure:(const id<MTL4CommandBuffer> *)buffers count:(NSUInteger)count {
    for (NSUInteger i = 0; i < count; ++i) {
        NM4CommandBuffer *b = (NM4CommandBuffer *)buffers[i];
        nm4_require(b->domain == domain, @"foreign command buffer");
        if (b->passError) {
            auto why = b->passError;
            if (!b->encoding) b->handle->discard();
            return why;
        }
    }
    return nil;
}
- (void)nm4_commit:(const id<MTL4CommandBuffer> *)buffers
             count:(NSUInteger)count
        completion:(void (^)(NSError *))completion {
    auto batch = [self nm4_batch:buffers count:count];
    if (auto why = [self batchFailure:buffers count:count]) {
        if (completion)
            dispatch_async(domain->queue->feedbackQueue(), ^{ completion(why); });
        else
            nm4_require(false, why.localizedDescription);
        return;
    }
    nm4_check(domain->queue->commitBatchWithResidency(
        _nm4Residency.snapshot(), std::move(batch), ^(nm4::Error code, NSError *e) {
            if (completion)
                completion(code == nm4::Error::ok ? nil : (e ?: nm_make_error(NM_V2_ERR_BACKEND, @"Metal4 execution")));
            else if (code != nm4::Error::ok)
                NSLog(@"NativeMetal execution failed %@", e);
        }));
}
- (void)commit:(const id<MTL4CommandBuffer> *)buffers count:(NSUInteger)count {
    [self nm4_commit:buffers count:count completion:nil];
}
- (void)commit:(const id<MTL4CommandBuffer> *)buffers count:(NSUInteger)count options:(MTL4CommitOptions *)opts {
    if (!opts) {
        [self commit:buffers count:count];
        return;
    }
    auto batch = [self nm4_batch:buffers count:count];
    NM4CommitHandlers handlers(opts);
    if (auto why = [self batchFailure:buffers count:count]) {
        nm4_require(handlers.receiver != nil, why.localizedDescription);
        auto feedback = handlers.makeFeedback(feedbackQueue);
        handlers.detach(opts);
        dispatch_async(domain->queue->feedbackQueue(), ^{ feedback(nm4::Error::encoding, why, 0, 0); });
        return;
    }
    if (!handlers.receiver) {
        nm4_check(domain->queue->commitBatchWithResidency(_nm4Residency.snapshot(), std::move(batch), nil));
        return;
    }
    auto detail = handlers.makeFeedback(feedbackQueue);
    handlers.detach(opts);
    auto code = domain->queue->commitBatchWithResidency(_nm4Residency.snapshot(), std::move(batch), nil, detail);
    if (code != nm4::Error::ok) {
        // Invalid/rejected batches were never submitted and get no callback.
        // Preserve the handlers so the caller may fix the batch and retry.
        handlers.restore(opts);
        nm4_check(code);
    }
}
- (void)orderEvent:(id<MTLEvent>)ev value:(uint64_t)val signal:(BOOL)sig {
    auto b = std::make_shared<NM4Core::Buffer>(*domain->queue);
    nm4_check(b->begin(std::make_shared<NM4Core::Allocator>(*domain->queue)));
    nm4_check(b->event(ev, val, sig));
    nm4_check(b->end());
    nm4_check(domain->queue->commit(b, ^(nm4::Error code, NSError *e) {
        if (code != nm4::Error::ok) NSLog(@"NativeMetal event failed %@", e);
    }));
}
- (void)signalEvent:(id<MTLEvent>)event value:(uint64_t)value {
    [self orderEvent:event value:value signal:YES];
}
- (void)waitForEvent:(id<MTLEvent>)event value:(uint64_t)value {
    [self orderEvent:event value:value signal:NO];
}
@end
@interface NM4Compiler : NM4Object
@property (nonatomic, strong) id<MTL4PipelineDataSetSerializer> pipelineDataSetSerializer;
@end
@implementation NM4Compiler
- (id<MTL4CompilerTask>)newLibraryWithDescriptor:(MTL4LibraryDescriptor *)desc
                               completionHandler:(MTLNewLibraryCompletionHandler)done {
    nm4_require(done != nil, @"library completion handler required");
    MTL4LibraryDescriptor *snapshot = [MTL4LibraryDescriptor new];
    if (desc.source) snapshot.source = [desc.source copy];
    if (desc.options) snapshot.options = [desc.options copy];
    if (desc.name) snapshot.name = [desc.name copy];
    NM4CompilerTask *task = [[NM4CompilerTask alloc] initWithCompiler:(id<MTL4Compiler>)(id)self];
    [task nm4_setStatus:MTL4CompilerTaskStatusScheduled];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        [task nm4_setStatus:MTL4CompilerTaskStatusCompiling];
        NSError *error = nil;
        auto lib = [self newLibraryWithDescriptor:snapshot error:&error];
        [task nm4_setStatus:MTL4CompilerTaskStatusFinished];
        done(lib, error);
        [task nm4_markCompleted];
    });
    return task;
}
- (id<MTLLibrary>)newLibraryWithDescriptor:(MTL4LibraryDescriptor *)desc error:(NSError **)error {
    if (![desc isKindOfClass:MTL4LibraryDescriptor.class] || !desc.source.length) {
        if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"Metal 4 library requires MSL source");
        return nil;
    }
    auto lib = [self.device newLibraryWithSource:desc.source options:desc.options error:error];
    if (lib && desc.name.length) lib.label = desc.name;
    return lib;
}
- (id<MTL4MachineLearningPipelineState>)newMachineLearningPipelineStateWithDescriptor:
                                            (MTL4MachineLearningPipelineDescriptor *)descriptor
                                                                                error:(NSError **)error {
    return [[NMV2MTL4MachineLearningPipelineState alloc] initWithDevice:self.device descriptor:descriptor error:error];
}
- (id<MTL4CompilerTask>)
    newMachineLearningPipelineStateWithDescriptor:(MTL4MachineLearningPipelineDescriptor *)descriptor
                                completionHandler:(MTL4NewMachineLearningPipelineStateCompletionHandler)done {
    nm4_require(done != nil, @"ML completion handler required");
    MTL4MachineLearningPipelineDescriptor *frozen = [descriptor copy];
    NM4CompilerTask *task = [[NM4CompilerTask alloc] initWithCompiler:(id<MTL4Compiler>)(id)self];
    [task nm4_setStatus:MTL4CompilerTaskStatusScheduled];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        [task nm4_setStatus:MTL4CompilerTaskStatusCompiling];
        NSError *error = nil;
        auto pipeline = [self newMachineLearningPipelineStateWithDescriptor:frozen error:&error];
        [task nm4_setStatus:MTL4CompilerTaskStatusFinished];
        done(pipeline, error);
        [task nm4_markCompleted];
    });
    return task;
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)d
                                               compilerTaskOptions:(id)opts
                                                             error:(NSError **)err {
    return nm4::Compiler(self.device, self.pipelineDataSetSerializer).renderPipeline(d, opts, err);
}
- (id<MTLRenderPipelineState>)nm4_newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)d
                                            depthAttachmentPixelFormat:(MTLPixelFormat)depth
                                          stencilAttachmentPixelFormat:(MTLPixelFormat)stencil
                                                   compilerTaskOptions:(id)opts
                                                                 error:(NSError **)err {
    return nm4::Compiler(self.device, self.pipelineDataSetSerializer)
        .renderPipelineWithDepthStencil(d, depth, stencil, opts, err);
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)d
                                          dynamicLinkingDescriptor:(MTL4RenderPipelineDynamicLinkingDescriptor *)link
                                               compilerTaskOptions:(id)opts
                                                             error:(NSError **)err {
    if (link) {
        if (err) *err = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Metal 4: dynamic linking descriptor unsupported");
        return nil;
    }
    return [self newRenderPipelineStateWithDescriptor:d compilerTaskOptions:opts error:err];
}
- (id)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)d
                        compilerTaskOptions:(id)opts
                                      error:(NSError **)err {
    return nm4::Compiler(self.device, self.pipelineDataSetSerializer).computePipeline(d, opts, err);
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)d
                                            dynamicLinkingDescriptor:(MTL4PipelineStageDynamicLinkingDescriptor *)link
                                                 compilerTaskOptions:(id)opts
                                                               error:(NSError **)err {
    if (link) {
        if (err) *err = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Metal 4: dynamic linking descriptor unsupported");
        return nil;
    }
    return [self newComputePipelineStateWithDescriptor:d compilerTaskOptions:opts error:err];
}
- (id<MTL4CompilerTask>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)d
                                          compilerTaskOptions:(id)opts
                                            completionHandler:(MTLNewComputePipelineStateCompletionHandler)done {
    return nm4::Compiler(self.device, self.pipelineDataSetSerializer)
        .computePipelineAsync(d, opts, (id<MTL4Compiler>)(id)self, done);
}
- (id<MTL4CompilerTask>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)d
                                         compilerTaskOptions:(id)opts
                                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)done {
    return nm4::Compiler(self.device, self.pipelineDataSetSerializer)
        .renderPipelineAsync(d, opts, (id<MTL4Compiler>)(id)self, done);
}
static NM4CompilerTask *nm4RejectAsync(id<MTL4Compiler> owner, NSError *error, void (^done)(id, NSError *)) {
    NM4CompilerTask *task = [[NM4CompilerTask alloc] initWithCompiler:owner];
    [task nm4_setStatus:MTL4CompilerTaskStatusScheduled];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        [task nm4_setStatus:MTL4CompilerTaskStatusFinished];
        if (done) done(nil, error);
        [task nm4_markCompleted];
    });
    return task;
}
- (id<MTL4CompilerTask>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)d
                                     dynamicLinkingDescriptor:(MTL4PipelineStageDynamicLinkingDescriptor *)link
                                          compilerTaskOptions:(id)opts
                                            completionHandler:(MTLNewComputePipelineStateCompletionHandler)done {
    if (!link) return [self newComputePipelineStateWithDescriptor:d compilerTaskOptions:opts completionHandler:done];
    return nm4RejectAsync((id<MTL4Compiler>)(id)self,
                          nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Metal 4: dynamic linking descriptor unsupported"),
                          ^(id pso, NSError *e) {
                              (void)pso;
                              if (done) done(nil, e);
                          });
}
- (id<MTL4CompilerTask>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)d
                                    dynamicLinkingDescriptor:(MTL4RenderPipelineDynamicLinkingDescriptor *)link
                                         compilerTaskOptions:(id)opts
                                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)done {
    if (!link) return [self newRenderPipelineStateWithDescriptor:d compilerTaskOptions:opts completionHandler:done];
    return nm4RejectAsync((id<MTL4Compiler>)(id)self,
                          nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Metal 4: dynamic linking descriptor unsupported"),
                          ^(id pso, NSError *e) {
                              (void)pso;
                              if (done) done(nil, e);
                          });
}
@end
