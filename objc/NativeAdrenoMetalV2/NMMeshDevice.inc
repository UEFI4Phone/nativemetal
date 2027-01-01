// SPDX-License-Identifier: BSD-2-Clause-Patent
// Explicit pre-lowered library only. A mesh draw owns a fresh pass, so no
// compute can be reordered around earlier draws or another open encoder.
#include "NMMeshExpansion.hpp"
@interface NMMeshPlan : NSObject {
@public
    nm_mesh::Expansion _program;
    id<MTLDevice> _device;
    __weak id<MTLCommandBuffer> _submitted;
    std::atomic<bool> _taken;
    NSUInteger _bytes;
}
@end
static std::atomic<NSUInteger> nmMeshBytes{};
@implementation NMMeshPlan
- (void)dealloc {
    if (_bytes) nmMeshBytes.fetch_sub(_bytes);
}
- (NSError *)encodeOn:(id<MTLCommandBuffer>)cb
                         target:(id<MTLTexture>)target
           drawMeshThreadgroups:(MTLSize)grid
    threadsPerObjectThreadgroup:(MTLSize)obj
      threadsPerMeshThreadgroup:(MTLSize)mesh
                      parameter:(uint32_t)param {
    if (!nm_features::mesh() || !cb || cb.device != _device || cb.status != MTLCommandBufferStatusNotEnqueued ||
        !target || target.device != _device || target.textureType != MTLTextureType2D || target.sampleCount != 1 ||
        target.pixelFormat != MTLPixelFormatRGBA8Unorm || target.storageMode == MTLStorageModeMemoryless ||
        !(target.usage & MTLTextureUsageRenderTarget) || mesh.width != 1 || mesh.height != 1 || mesh.depth != 1 ||
        grid.height != 1 || grid.depth != 1 || grid.width != (_program.object ? 1u : _program.groups) ||
        (_program.object && (obj.width != 1 || obj.height != 1 || obj.depth != 1)) || _taken.exchange(true))
        return nm_mesh::failure(@"invalid or reused mesh draw");
    _submitted = cb;
    if (auto err = _program.encode(cb, param)) return err;
    auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
    auto a = rp.colorAttachments[0];
    a.texture = target;
    a.loadAction = MTLLoadActionClear;
    a.storeAction = MTLStoreActionStore;
    a.clearColor = MTLClearColorMake(0, 0, 0, 1);
    auto e = [cb renderCommandEncoderWithDescriptor:rp];
    if (!e) return nm_mesh::failure(@"mesh render encoder unavailable");
    _program.draw(e);
    [e endEncoding];
    // Keep the aggregate scratch debit through completion, without a CB cycle.
    id keep = self;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        (void)done;
        (void)[keep class];
    }];
    return cb.error;
}
- (NSError *)validateCompleted:(id<MTLCommandBuffer>)cb {
    if (!cb || cb != _submitted) return nm_mesh::failure(@"unrelated command buffer");
    return _program.validateCompleted(cb);
}
@end
static NMMeshPlan *nmPrepareMesh(id<MTLDevice> device, id<MTLLibrary> library, NSUInteger groups, BOOL object,
                                 NSError **error) {
    using namespace nm_mesh;
    auto reject = [&](NSString *reason) -> NMMeshPlan * {
        if (error) *error = failure(reason);
        return nil;
    };
    NSUInteger fixed = 32 + (object ? 16 : 0);
    if (!nm_features::mesh() || !library || library.device != device || !groups || groups > (budget - fixed) / 304)
        return reject(@"disabled, foreign or oversized pre-lowered mesh");
    NSUInteger bytes = fixed + 304 * groups;
    auto p = [NMMeshPlan new];
    p->_device = device;
    NSUInteger used = nmMeshBytes.load();
    do {
        if (used > budget - bytes) return reject(@"aggregate mesh budget exceeded");
    } while (!nmMeshBytes.compare_exchange_weak(used, used + bytes));
    p->_bytes = bytes;
    auto col = [MTLRenderPipelineColorAttachmentDescriptor new];
    col.pixelFormat = MTLPixelFormatRGBA8Unorm;
    if (auto e = prepare(device, library, col, groups, bytes, p->_program, object)) {
        if (error) *error = e;
        return nil;
    }
    return p;
}
