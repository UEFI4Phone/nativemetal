// SPDX-License-Identifier: BSD-2-Clause-Patent
// Restricted opt-in adapters. Do not claim protocol completeness. One ordering
// domain per device; reject unrepresentable calls instead of dropping work.
#include "NMMetal4Queue.hpp"
using NM4Core = nm4::Queue;
static void nm4_require(bool ok, NSString *why) {
    if (!ok) [NSException raise:NSInvalidArgumentException format:@"Metal 4: %@", why];
}
static void nm4_check(nm4::Error e) {
    if (e != nm4::Error::ok)
        [NSException raise:NSInvalidArgumentException format:@"Metal 4: call refused (%u)", unsigned(e)];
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
}
@end
@implementation NM4ArgumentTable
- (void)setAddress:(MTLGPUAddress)address atIndex:(NSUInteger)index {
    NMV2DeviceState *st = nm_v2_state(self.device);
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
    const uint64_t offset = buffer ? address - buffer.gpuAddress : UINT64_MAX;
    nm4_check(args->setAddress(index, buffer, address, buffer && offset < buffer.length ? buffer.length - offset : 0));
}
@end
@interface NM4CommandBuffer : NM4Object {
@public
    NM4Core::Handle handle;
    BOOL encoding;
}
@end
@interface NM4Encoder : NSObject {
@public
    NM4CommandBuffer *owner;
    NM4ArgumentTable *table;
    id<MTLComputePipelineState> compute;
    id<MTLRenderPipelineState> raster;
    id<MTLTexture> color;
    BOOL drawn;
}
@end
@implementation NM4Encoder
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
    nm4_require(owner && table && compute && n.height == 1 && n.depth == 1 && w.height == 1 && w.depth == 1,
                @"dense 1D dispatch only");
    nm4_check(owner->handle->compute(compute, *table->args, n.width, w.width));
}
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)p {
    nm4_require(owner && color && p && p.device == owner.device, @"render pipeline");
    raster = p;
}
- (void)drawPrimitives:(MTLPrimitiveType)t vertexStart:(NSUInteger)s vertexCount:(NSUInteger)n {
    nm4_require(owner && color && raster && !drawn && t == MTLPrimitiveTypeTriangle && !s && n == 3,
                @"single procedural triangle only");
    nm4_check(owner->handle->draw(raster, color));
    drawn = YES;
}
- (void)endEncoding {
    nm4_require(owner && (!color || drawn), @"empty render or ended encoder");
    owner->encoding = NO;
    owner = nil;
}
@end
@implementation NM4CommandBuffer
- (void)beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)a {
    nm4_require(!encoding && [(id)a isKindOfClass:NM4CommandAllocator.class], @"allocator");
    // Programs use one command buffer for all frames and begin the next one while the last one runs. The queue keeps
    // the running recording.
    if (handle->status() == nm4::Phase::submitted) handle = std::make_shared<NM4Core::Buffer>(*domain->queue);
    nm4_check(handle->begin(((NM4CommandAllocator *)a)->pool));
}
- (id)computeCommandEncoder {
    nm4_require(!encoding && handle->status() == nm4::Phase::recording, @"not recording or encoder active");
    NM4Encoder *e = [NM4Encoder new];
    e->owner = self;
    encoding = YES;
    return e;
}
- (id)renderCommandEncoderWithDescriptor:(MTL4RenderPassDescriptor *)d {
    if (!d || d.depthAttachment.texture || d.stencilAttachment.texture || d.visibilityResultBuffer ||
        d.rasterizationRateMap || d.renderTargetArrayLength > 1 || d.tileWidth || d.tileHeight ||
        d.imageblockSampleLength || d.threadgroupMemoryLength)
        return nil;
    for (unsigned i = 1; i < 8; i++)
        if (d.colorAttachments[i].texture) return nil;
    auto a = d.colorAttachments[0];
    auto c = a.clearColor;
    if (!a.texture || a.level || a.slice || a.depthPlane || a.resolveTexture || a.loadAction != MTLLoadActionClear ||
        a.storeAction != MTLStoreActionStore || c.red != 0 || c.green != 0 || c.blue != 0 || c.alpha != 1 ||
        (d.renderTargetWidth && d.renderTargetWidth != a.texture.width) ||
        (d.renderTargetHeight && d.renderTargetHeight != a.texture.height))
        return nil;
    NM4Encoder *e = [self computeCommandEncoder];
    e->color = a.texture;
    return e;
}
- (void)endCommandBuffer {
    nm4_require(!encoding, @"encoder active");
    nm4_check(handle->end());
}
@end
@interface NM4CommandQueue : NM4Object
@end
@implementation NM4CommandQueue
- (void)nm4_commit:(const id<MTL4CommandBuffer> *)buffers
             count:(NSUInteger)count
        completion:(void (^)(NSError *))completion {
    nm4_require(buffers && count && count <= 256, @"batch count");
    std::vector<NM4Core::Handle> batch;
    batch.reserve(count);
    for (NSUInteger i = 0; i < count; i++) {
        nm4_require([(id)buffers[i] isKindOfClass:NM4CommandBuffer.class], @"foreign buffer");
        batch.push_back(((NM4CommandBuffer *)buffers[i])->handle);
    }
    nm4_check(domain->queue->commitBatch(std::move(batch), ^(nm4::Error code, NSError *e) {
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
    nm4_require(!opts, @"MTL4CommitOptions unsupported; use test feedback selector");
    [self commit:buffers count:count];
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
@end
@implementation NM4Compiler
- (id)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)d
                        compilerTaskOptions:(id)opts
                                      error:(NSError **)err {
    if (!opts && [d.computeFunctionDescriptor isKindOfClass:MTL4LibraryFunctionDescriptor.class] &&
        !d.supportBinaryLinking && !d.staticLinkingDescriptor.functionDescriptors.count &&
        !d.staticLinkingDescriptor.privateFunctionDescriptors.count && !d.staticLinkingDescriptor.groups.count &&
        !d.maxTotalThreadsPerThreadgroup && !d.requiredThreadsPerThreadgroup.width &&
        !d.threadGroupSizeIsMultipleOfThreadExecutionWidth) {
        auto fn = (MTL4LibraryFunctionDescriptor *)d.computeFunctionDescriptor;
        return nm4::Compiler(self.device).compute(fn.library, fn.name, err);
    }
    if (err) *err = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Metal 4 needs a kernel that is named and not specialized");
    return nil;
}
@end
