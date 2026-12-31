// SPDX-License-Identifier: BSD-2-Clause-Patent
// Depth and stencil resolve of real MSAA attachments (MTLRenderPassDepthAttachmentDescriptor.resolveTexture,
// depthResolveFilter, stencilResolveFilter). RB cannot resolve depth or stencil with a filter, so the
// resolve is a full-screen pass right after the app's pass: the MSAA planes are read as textures and the
// resolve texture is the depth/stencil attachment. Included by NativeAdrenoMetalV2.mm before
// NMV2RenderCommandEncoder's implementation.
#include "NMDepthResolveMetallib.h"

@protocol NMDsMetallibLoader
- (id<MTLLibrary>)_newLibraryFromMetallibNSData:(NSData *)data error:(NSError **)error;
@end

// Low 2 bits: MTLMultisampleDepthResolveFilter; bit 2: stencil follows the depth filter.
static uint8_t nm_v2_ds_resolve_filter(MTLRenderPassDepthAttachmentDescriptor *d,
                                       MTLRenderPassStencilAttachmentDescriptor *s) {
    const NSUInteger df = d ? (NSUInteger)d.depthResolveFilter : 0u;
    const BOOL follow = s && s.stencilResolveFilter == MTLMultisampleStencilResolveFilterDepthResolvedSample;
    return (uint8_t)((df <= 2u ? df : 0u) | (follow ? 4u : 0u));
}

static id<MTLRenderPipelineState> nm_v2_ds_resolve_pso(id<MTLDevice> dev, NSString *fs, uint8_t filter,
                                                       MTLPixelFormat depthFmt, MTLPixelFormat stencilFmt) {
    static os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;
    static const char kCacheKey = 0;
    NSString *key = [NSString stringWithFormat:@"%@/%u/%lu/%lu", fs, filter, (unsigned long)depthFmt, (unsigned long)stencilFmt];
    os_unfair_lock_lock(&lock);
    NSMutableDictionary *cache = objc_getAssociatedObject(dev, &kCacheKey);
    if (!cache) {
        cache = [NSMutableDictionary dictionary];
        objc_setAssociatedObject(dev, &kCacheKey, cache, OBJC_ASSOCIATION_RETAIN);
    }
    id<MTLRenderPipelineState> pso = cache[key];
    os_unfair_lock_unlock(&lock);
    if (pso) return pso;
    NSError *err = nil;
    // The embedded metallib works in every sandbox; the source is only a fallback (as for the YCbCr shader).
    for (int fromSource = 0; fromSource < 2 && !pso; ++fromSource) {
        id<MTLLibrary> lib = nil;
        if (fromSource) {
            lib = [dev newLibraryWithSource:@(kNmDepthResolveSource) options:nil error:&err];
        } else if ([(id)dev respondsToSelector:@selector(_newLibraryFromMetallibNSData:error:)]) {
            lib = [(id<NMDsMetallibLoader>)dev _newLibraryFromMetallibNSData:[NSData dataWithBytes:kNmDepthResolveMetallib
                                                                                            length:sizeof(kNmDepthResolveMetallib)]
                                                                       error:&err];
        }
        if (!lib) continue;
        MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
        const uint32_t kind = filter & 3u;
        const BOOL follow = (filter & 4u) != 0u;
        [fc setConstantValue:&kind type:MTLDataTypeUInt atIndex:0];
        [fc setConstantValue:&follow type:MTLDataTypeBool atIndex:1];
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"nm_ds_resolve_vs"];
        pd.fragmentFunction = [lib newFunctionWithName:fs constantValues:fc error:&err];
        pd.depthAttachmentPixelFormat = depthFmt;
        pd.stencilAttachmentPixelFormat = stencilFmt;
        if (pd.vertexFunction && pd.fragmentFunction) pso = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
    }
    if (!pso) {
        nm_v2_oslog_err("depth/stencil resolve pipeline %s failed: %s", fs.UTF8String,
                        err ? err.localizedDescription.UTF8String : "unknown");
        return nil;
    }
    os_unfair_lock_lock(&lock);
    if (cache[key]) pso = cache[key];
    else cache[key] = pso;
    os_unfair_lock_unlock(&lock);
    return pso;
}

static id<MTLDepthStencilState> nm_v2_ds_resolve_state(id<MTLDevice> dev, BOOL depth, BOOL stencil) {
    MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
    dd.depthCompareFunction = MTLCompareFunctionAlways;
    dd.depthWriteEnabled = depth;
    if (stencil) {
        MTLStencilDescriptor *sd = [MTLStencilDescriptor new];
        sd.stencilCompareFunction = MTLCompareFunctionAlways;
        sd.depthStencilPassOperation = MTLStencilOperationReplace;
        sd.stencilFailureOperation = MTLStencilOperationReplace;
        sd.depthFailureOperation = MTLStencilOperationReplace;
        sd.readMask = sd.writeMask = 0xffu;
        dd.frontFaceStencil = dd.backFaceStencil = sd;
    }
    return [dev newDepthStencilStateWithDescriptor:dd];
}

// Runs the pending depth/stencil resolves of a finished pass. `depthSrc` is the pass's MSAA depth attachment,
// needed when only the stencil is resolved with the depth-resolved-sample filter.
static NSError *nm_v2_encode_ds_resolves(NMV2CommandBuffer *cb, const NMV2SingleSampleResolveCopy *copies, uint32_t count,
                                         NMV2Texture *depthSrc) {
    id<MTLDevice> dev = cb.device;
    for (uint32_t i = 0; i < count; ++i) @autoreleasepool {
        const NMV2SingleSampleResolveCopy &c = copies[i];
        if (c.layers > 1u) return nm_make_error(NM_V2_ERR_UNSUPPORTED, @"layered MSAA depth/stencil resolve is not supported");
        const BOOL depth = (c.aspectMask & 1u) != 0u, stencil = (c.aspectMask & 2u) != 0u;
        const BOOL byDepth = stencil && !depth && (c.filter & 4u) != 0u && depthSrc != nil;
        NSString *fs = depth ? (stencil ? @"nm_ds_resolve_ds" : @"nm_ds_resolve_d")
                             : (byDepth ? @"nm_ds_resolve_s_by_d" : @"nm_ds_resolve_s");
        id<MTLTexture> stencilView = c.src;
        if (stencil && c.src->_nmPixelFormat == NM_FMT_DEPTH32_FLOAT_STENCIL8) {
            stencilView = [c.src newTextureViewWithPixelFormat:MTLPixelFormatX32_Stencil8];
            if (!stencilView) return nm_make_error(NM_V2_ERR_BACKEND, @"MSAA stencil resolve: no stencil view of the attachment");
        }
        const MTLPixelFormat fmt = c.dst.pixelFormat;
        id<MTLRenderPipelineState> pso = nm_v2_ds_resolve_pso(dev, fs, depth || byDepth ? c.filter : 0u,
                                                              depth ? fmt : MTLPixelFormatInvalid,
                                                              stencil ? fmt : MTLPixelFormatInvalid);
        id<MTLDepthStencilState> dss = nm_v2_ds_resolve_state(dev, depth, stencil);
        if (!pso || !dss) return nm_make_error(NM_V2_ERR_BACKEND, @"MSAA depth/stencil resolve: pipeline creation failed");
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        if (depth) {
            rp.depthAttachment.texture = c.dst;
            rp.depthAttachment.loadAction = MTLLoadActionDontCare;
            rp.depthAttachment.storeAction = MTLStoreActionStore;
        }
        if (stencil) {
            rp.stencilAttachment.texture = c.dst;
            rp.stencilAttachment.loadAction = MTLLoadActionDontCare;
            rp.stencilAttachment.storeAction = MTLStoreActionStore;
        }
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        if (!enc) return cb.error ?: nm_make_error(NM_V2_ERR_BACKEND, @"MSAA depth/stencil resolve: pass creation failed");
        enc.label = @"NativeMetal depth/stencil resolve";
        [enc setRenderPipelineState:pso];
        [enc setDepthStencilState:dss];
        [enc setFragmentTexture:depth ? c.src : (byDepth ? depthSrc : nil) atIndex:0];
        if (stencil) [enc setFragmentTexture:stencilView atIndex:1];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
    }
    return nil;
}
