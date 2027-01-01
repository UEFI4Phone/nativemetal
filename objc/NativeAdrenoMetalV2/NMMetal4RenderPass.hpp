// Copyright (c) 2026, UniXNU contributors. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Immutable translation snapshot for MTL4RenderPassDescriptor. All resources
// are retained here and no caller-owned descriptor is consulted after freeze.
#pragma once
#import <Metal/Metal.h>
#include <cmath>
#include <algorithm>

namespace nm4 {

struct RenderPassSnapshot {
    struct ColorAttachment {
        bool active = false;
        __strong id<MTLTexture> texture = nil;
        MTLPixelFormat pixelFormat = MTLPixelFormatInvalid;
        NSUInteger width = 0;
        NSUInteger height = 0;
        NSUInteger sampleCount = 0;
        NSUInteger level = 0;
        NSUInteger slice = 0;
        NSUInteger depthPlane = 0;
        MTLLoadAction loadAction = MTLLoadActionDontCare;
        MTLStoreAction storeAction = MTLStoreActionDontCare;
        MTLClearColor clearColor = MTLClearColorMake(0, 0, 0, 1);
        __strong id<MTLTexture> resolveTexture = nil;
        NSUInteger resolveLevel = 0;
        NSUInteger resolveSlice = 0;
        NSUInteger resolveDepthPlane = 0;
    };
    struct DepthAttachment {
        bool active = false;
        __strong id<MTLTexture> texture = nil;
        MTLPixelFormat pixelFormat = MTLPixelFormatInvalid;
        NSUInteger width = 0;
        NSUInteger height = 0;
        NSUInteger sampleCount = 0;
        NSUInteger level = 0;
        NSUInteger slice = 0;
        NSUInteger depthPlane = 0;
        MTLLoadAction loadAction = MTLLoadActionDontCare;
        MTLStoreAction storeAction = MTLStoreActionDontCare;
        double clearDepth = 1.0;
        MTLMultisampleDepthResolveFilter resolveFilter = MTLMultisampleDepthResolveFilterSample0;
        __strong id<MTLTexture> resolveTexture = nil;
        NSUInteger resolveLevel = 0;
        NSUInteger resolveSlice = 0;
        NSUInteger resolveDepthPlane = 0;
    };

    ColorAttachment colors[8];
    id<MTLBuffer> visibility = nil;
    MTLRenderPassStencilAttachmentDescriptor *stencil = nil;
    unsigned colorCount = 0;
    DepthAttachment depth;
    NSUInteger width = 0;
    NSUInteger height = 0;
    NSUInteger sampleCount = 0;
    NSUInteger renderTargetWidth = 0;
    NSUInteger renderTargetHeight = 0;
    NSUInteger renderTargetArrayLength = 0;
    NSUInteger defaultRasterSampleCount = 0;
};

inline bool nm4IsColorFormat(MTLPixelFormat f) {
    switch (f) {
        case MTLPixelFormatR8Unorm:
        case MTLPixelFormatR8Unorm_sRGB:
        case MTLPixelFormatRG8Unorm:
        case MTLPixelFormatRGBA8Unorm:
        case MTLPixelFormatRGBA8Unorm_sRGB:
        case MTLPixelFormatRGBA8Snorm:
        case MTLPixelFormatBGRA8Unorm:
        case MTLPixelFormatBGRA8Unorm_sRGB:
        case MTLPixelFormatRGB10A2Unorm:
        case MTLPixelFormatRGB10A2Uint:
        case MTLPixelFormatRG11B10Float:
        case MTLPixelFormatBGR10A2Unorm:
        case MTLPixelFormatRG16Unorm:
        case MTLPixelFormatRG16Float:
        case MTLPixelFormatR32Float:
        case MTLPixelFormatRGBA16Unorm:
        case MTLPixelFormatRGBA16Float:
        case MTLPixelFormatRGBA32Float: return true;
        default: return false;
    }
}

inline bool nm4IsDepthFormat(MTLPixelFormat f) {
    switch (f) {
        case MTLPixelFormatDepth16Unorm:
        case MTLPixelFormatDepth32Float:
        case MTLPixelFormatDepth32Float_Stencil8: return true;
        default: return false;
    }
}

inline bool nm4FiniteColor(MTLClearColor c) {
    return std::isfinite(c.red) && std::isfinite(c.green) && std::isfinite(c.blue) && std::isfinite(c.alpha);
}

inline bool nm4ValidLoadAction(MTLLoadAction a) {
    return a == MTLLoadActionDontCare || a == MTLLoadActionLoad || a == MTLLoadActionClear;
}

inline bool nm4HasResolveStore(MTLStoreAction s) {
    return s == MTLStoreActionMultisampleResolve || s == MTLStoreActionStoreAndMultisampleResolve;
}

inline bool nm4ValidStoreAction(MTLStoreAction s) {
    return s == MTLStoreActionDontCare || s == MTLStoreActionStore || s == MTLStoreActionUnknown ||
           nm4HasResolveStore(s);
}

inline NSUInteger mipSize(NSUInteger n, NSUInteger level) {
    return level >= sizeof(n) * 8 ? 0 : std::max<NSUInteger>(1, n >> level);
}
inline bool renderSubresource(id<MTLTexture> t, NSUInteger level, NSUInteger slice, NSUInteger plane,
                              NSUInteger layers) {
    if (!t || level >= t.mipmapLevelCount || level >= sizeof(NSUInteger) * 8) return false;
    NSUInteger slices = 1, depth = 1;
    switch (t.textureType) {
        case MTLTextureType2D:
        case MTLTextureType2DMultisample: break;
        case MTLTextureType2DArray:
        case MTLTextureType2DMultisampleArray: slices = t.arrayLength; break;
        case MTLTextureTypeCube:
        case MTLTextureTypeCubeArray: slices = t.arrayLength * 6; break;
        case MTLTextureType3D: depth = mipSize(t.depth, level); break;
        default: return false;
    }
    return slice < slices && plane < depth &&
           layers <= (t.textureType == MTLTextureType3D ? depth - plane : slices - slice);
}

inline bool nm4FreezeRenderPass(MTL4RenderPassDescriptor *d, id<MTLDevice> device, RenderPassSnapshot &out) {
    if (!d || !device) return false;
    if (d.renderTargetArrayLength > UINT32_MAX) return false;
    if (d.tileWidth || d.tileHeight || d.imageblockSampleLength || d.threadgroupMemoryLength) return false;
    if ((d.visibilityResultBuffer &&
         (d.visibilityResultBuffer.device != device || d.visibilityResultBuffer.length < 8)) ||
        d.visibilityResultType != MTLVisibilityResultTypeReset)
        return false;
    if (d.rasterizationRateMap || d.supportColorAttachmentMapping) return false;
    if ([d getSamplePositions:nil count:0] != 0) return false;

    out = RenderPassSnapshot{};
    out.visibility = d.visibilityResultBuffer;
    out.renderTargetArrayLength = d.renderTargetArrayLength;
    out.renderTargetWidth = d.renderTargetWidth;
    out.renderTargetHeight = d.renderTargetHeight;
    out.defaultRasterSampleCount = d.defaultRasterSampleCount;

    for (NSUInteger i = 0; i < 8; ++i) {
        auto a = d.colorAttachments[i];
        if (!a || !a.texture) {
            if (a && a.resolveTexture) return false;
            continue;
        }
        id<MTLTexture> tex = a.texture;
        for (NSUInteger j = 0; j < i; ++j) {
            const auto &prior = out.colors[j];
            if (prior.texture == tex && prior.level == a.level && prior.slice == a.slice &&
                prior.depthPlane == a.depthPlane)
                return false;
        }
        if (tex.device != device) return false;
        if (!(tex.usage & MTLTextureUsageRenderTarget)) return false;
        if (!tex.width || !tex.height) return false;
        if (!renderSubresource(tex, a.level, a.slice, a.depthPlane, d.renderTargetArrayLength)) return false;
        const NSUInteger samples = tex.sampleCount ? tex.sampleCount : 1;
        if (samples != 1 && samples != 2 && samples != 4) return false;
        if (!nm4IsColorFormat(tex.pixelFormat)) return false;
        if (!nm4ValidLoadAction(a.loadAction) || !nm4ValidStoreAction(a.storeAction)) return false;
        if (!nm4FiniteColor(a.clearColor)) return false;
        if (tex.storageMode == MTLStorageModeMemoryless &&
            (a.loadAction == MTLLoadActionLoad ||
             (a.storeAction != MTLStoreActionDontCare && a.storeAction != MTLStoreActionMultisampleResolve &&
              a.storeAction != MTLStoreActionUnknown)))
            return false;
        const bool wantsResolve = nm4HasResolveStore(a.storeAction);
        if (wantsResolve && samples <= 1) return false;
        if (wantsResolve != (a.resolveTexture != nil)) return false;
        auto &dst = out.colors[i];
        dst.active = true;
        dst.texture = tex;
        dst.pixelFormat = tex.pixelFormat;
        dst.width = mipSize(tex.width, a.level);
        dst.height = mipSize(tex.height, a.level);
        dst.sampleCount = samples;
        dst.level = a.level;
        dst.slice = a.slice;
        dst.depthPlane = a.depthPlane;
        dst.loadAction = a.loadAction;
        dst.storeAction = a.storeAction;
        dst.clearColor = a.clearColor;
        if (wantsResolve) {
            id<MTLTexture> r = a.resolveTexture;
            if (!r || r.device != device || r == tex) return false;
            if (!(r.usage & MTLTextureUsageRenderTarget)) return false;
            if (r.textureType != MTLTextureType2D || r.sampleCount != 1) return false;
            if (r.pixelFormat != tex.pixelFormat) return false;
            if (r.width != dst.width || r.height != dst.height) return false;
            if (r.storageMode == MTLStorageModeMemoryless) return false;
            if (a.resolveLevel || a.resolveSlice || a.resolveDepthPlane) return false;
            dst.resolveTexture = r;
            dst.resolveLevel = a.resolveLevel;
            dst.resolveSlice = a.resolveSlice;
            dst.resolveDepthPlane = a.resolveDepthPlane;
        }
        out.colorCount = (unsigned)i + 1u;
    }
    id<MTLTexture> primary = d.depthAttachment.texture ?: d.stencilAttachment.texture;
    if (!primary && !out.colorCount) return false;
    const auto level = d.depthAttachment.texture ? d.depthAttachment.level : d.stencilAttachment.level;
    out.width = mipSize(primary.width, level);
    out.height = mipSize(primary.height, level);
    out.sampleCount = primary.sampleCount;
    for (unsigned i = 0; i < out.colorCount; i++) {
        auto &c = out.colors[i];
        if (!c.active) continue;
        if (!out.sampleCount) {
            out.width = c.width;
            out.height = c.height;
            out.sampleCount = c.sampleCount;
        }
        if (c.width != out.width || c.height != out.height || c.sampleCount != out.sampleCount) return false;
    }
    if (out.renderTargetWidth && out.renderTargetWidth > out.width) return false;
    if (out.renderTargetHeight && out.renderTargetHeight > out.height) return false;
    if (out.defaultRasterSampleCount && out.defaultRasterSampleCount != out.sampleCount) return false;

    auto sa = d.stencilAttachment;
    if (sa.resolveTexture) return false;
    if (sa.texture) {
        id<MTLTexture> st = sa.texture;
        if (st.device != device || !(st.usage & MTLTextureUsageRenderTarget) || st.width != out.width ||
            st.height != out.height || st.sampleCount != out.sampleCount ||
            st.textureType != (out.sampleCount > 1 ? MTLTextureType2DMultisample : MTLTextureType2D) ||
            (st.pixelFormat != MTLPixelFormatStencil8 && st.pixelFormat != MTLPixelFormatDepth32Float_Stencil8) ||
            sa.level || sa.slice || sa.depthPlane || !nm4ValidLoadAction(sa.loadAction) ||
            (sa.storeAction != MTLStoreActionStore && sa.storeAction != MTLStoreActionDontCare &&
             sa.storeAction != MTLStoreActionUnknown) ||
            (st.storageMode == MTLStorageModeMemoryless &&
             (sa.loadAction == MTLLoadActionLoad || sa.storeAction != MTLStoreActionDontCare)))
            return false;
        out.stencil = [sa copy];
    }

    auto dep = d.depthAttachment;
    if (dep && dep.resolveTexture && !dep.texture) return false;
    if (dep && dep.texture) {
        id<MTLTexture> tex = dep.texture;
        if (tex.device != device) return false;
        if (!(tex.usage & MTLTextureUsageRenderTarget)) return false;
        if (!tex.width || !tex.height) return false;
        if (!renderSubresource(tex, dep.level, dep.slice, dep.depthPlane, d.renderTargetArrayLength)) return false;
        const NSUInteger samples = tex.sampleCount ? tex.sampleCount : 1;
        if (samples != out.sampleCount) return false;
        if (!nm4IsDepthFormat(tex.pixelFormat)) return false;
        if (mipSize(tex.width, dep.level) != out.width || mipSize(tex.height, dep.level) != out.height) return false;
        if (!nm4ValidLoadAction(dep.loadAction) || !nm4ValidStoreAction(dep.storeAction)) return false;
        if (!std::isfinite(dep.clearDepth)) return false;
        if (tex.storageMode == MTLStorageModeMemoryless &&
            (dep.loadAction == MTLLoadActionLoad ||
             (dep.storeAction != MTLStoreActionDontCare && dep.storeAction != MTLStoreActionMultisampleResolve &&
              dep.storeAction != MTLStoreActionUnknown)))
            return false;
        const bool wantsResolve = nm4HasResolveStore(dep.storeAction);
        if (wantsResolve && samples <= 1) return false;
        if (wantsResolve != (dep.resolveTexture != nil)) return false;
        if (dep.depthResolveFilter != MTLMultisampleDepthResolveFilterSample0 &&
            dep.depthResolveFilter != MTLMultisampleDepthResolveFilterMin &&
            dep.depthResolveFilter != MTLMultisampleDepthResolveFilterMax)
            return false;
        auto &dst = out.depth;
        dst.active = true;
        dst.texture = tex;
        dst.pixelFormat = tex.pixelFormat;
        dst.width = mipSize(tex.width, dep.level);
        dst.height = mipSize(tex.height, dep.level);
        dst.sampleCount = samples;
        dst.level = dep.level;
        dst.slice = dep.slice;
        dst.depthPlane = dep.depthPlane;
        dst.loadAction = dep.loadAction;
        dst.storeAction = dep.storeAction;
        dst.clearDepth = dep.clearDepth;
        dst.resolveFilter = dep.depthResolveFilter;
        if (wantsResolve) {
            id<MTLTexture> r = dep.resolveTexture;
            if (!r || r.device != device || r == tex) return false;
            if (!(r.usage & MTLTextureUsageRenderTarget)) return false;
            if (r.textureType != MTLTextureType2D || r.sampleCount != 1) return false;
            if (r.pixelFormat != tex.pixelFormat) return false;
            if (r.width != dst.width || r.height != dst.height) return false;
            if (r.storageMode == MTLStorageModeMemoryless) return false;
            if (dep.resolveLevel || dep.resolveSlice || dep.resolveDepthPlane) return false;
            dst.resolveTexture = r;
            dst.resolveLevel = dep.resolveLevel;
            dst.resolveSlice = dep.resolveSlice;
            dst.resolveDepthPlane = dep.resolveDepthPlane;
        }
    }
    return true;
}

// Build a fresh standard descriptor from the frozen snapshot. The result is
// owned only by the encoder submission and cannot be mutated by the client.
inline MTLRenderPassDescriptor *nm4MakeRenderPassDescriptor(const RenderPassSnapshot &s) {
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    if (!pass) return nil;
    for (unsigned i = 0; i < s.colorCount; ++i) {
        const auto &src = s.colors[i];
        if (!src.active) continue;
        auto dst = pass.colorAttachments[i];
        dst.texture = src.texture;
        dst.level = src.level;
        dst.slice = src.slice;
        dst.depthPlane = src.depthPlane;
        dst.resolveTexture = src.resolveTexture;
        dst.resolveLevel = src.resolveLevel;
        dst.resolveSlice = src.resolveSlice;
        dst.resolveDepthPlane = src.resolveDepthPlane;
        dst.loadAction = src.loadAction;
        dst.storeAction = src.storeAction;
        dst.clearColor = src.clearColor;
    }
    if (s.visibility) pass.visibilityResultBuffer = s.visibility;
    if (s.stencil) pass.stencilAttachment = s.stencil;
    if (s.depth.active) {
        const auto &src = s.depth;
        auto dst = pass.depthAttachment;
        dst.texture = src.texture;
        dst.level = src.level;
        dst.slice = src.slice;
        dst.depthPlane = src.depthPlane;
        dst.resolveTexture = src.resolveTexture;
        dst.resolveLevel = src.resolveLevel;
        dst.resolveSlice = src.resolveSlice;
        dst.resolveDepthPlane = src.resolveDepthPlane;
        dst.loadAction = src.loadAction;
        dst.storeAction = src.storeAction;
        dst.clearDepth = src.clearDepth;
        dst.depthResolveFilter = src.resolveFilter;
    }
    if (s.renderTargetWidth) pass.renderTargetWidth = s.renderTargetWidth;
    if (s.renderTargetHeight) pass.renderTargetHeight = s.renderTargetHeight;
    if (s.renderTargetArrayLength) pass.renderTargetArrayLength = s.renderTargetArrayLength;
    if (s.defaultRasterSampleCount) pass.defaultRasterSampleCount = s.defaultRasterSampleCount;
    return pass;
}

}  // namespace nm4
