// Copyright (c) 2026, UniXNU contributors. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Blit validation for the Metal 4 opt-in adapter. See LICENSE at the repository root.
#pragma once
#import <Metal/Metal.h>

namespace nm4::blit {
using Command = void (^)(id<MTLBlitCommandEncoder>);
inline bool fits(NSUInteger offset, NSUInteger size, NSUInteger capacity) {
    return size && offset < capacity && size <= capacity - offset;
}
inline bool buffer(id<MTLDevice> dev, id<MTLBuffer> buf, NSUInteger off, NSUInteger bytes) {
    return buf && buf.device == dev && fits(off, bytes, buf.length);
}
inline NSUInteger pixelBytes(MTLPixelFormat format, bool mip = false) {
    switch (format) {
        case MTLPixelFormatR8Unorm:
        case MTLPixelFormatR8Snorm: return 1;
        case MTLPixelFormatR16Float:
        case MTLPixelFormatRG8Unorm:
        case MTLPixelFormatRG8Snorm: return 2;
        case MTLPixelFormatRGBA8Unorm:
        case MTLPixelFormatBGRA8Unorm:
        case MTLPixelFormatRGBA8Unorm_sRGB:
        case MTLPixelFormatBGRA8Unorm_sRGB:
        case MTLPixelFormatRGBA8Snorm:
        case MTLPixelFormatRGB10A2Unorm:
        case MTLPixelFormatRG11B10Float:
        case MTLPixelFormatRG16Float: return 4;
        case MTLPixelFormatRGBA16Float: return 8;
        default: break;
    }
    if (mip) return 0;
    switch (format) {
        case MTLPixelFormatR8Uint:
        case MTLPixelFormatR8Sint: return 1;
        case MTLPixelFormatR16Uint:
        case MTLPixelFormatR16Sint:
        case MTLPixelFormatRG8Uint:
        case MTLPixelFormatRG8Sint: return 2;
        case MTLPixelFormatRGBA8Uint:
        case MTLPixelFormatRGBA8Sint:
        case MTLPixelFormatR32Float:
        case MTLPixelFormatR32Uint:
        case MTLPixelFormatR32Sint:
        case MTLPixelFormatRG16Uint:
        case MTLPixelFormatRG16Sint: return 4;
        case MTLPixelFormatRG32Float:
        case MTLPixelFormatRG32Uint:
        case MTLPixelFormatRG32Sint:
        case MTLPixelFormatRGBA16Uint:
        case MTLPixelFormatRGBA16Sint: return 8;
        case MTLPixelFormatRGBA32Float:
        case MTLPixelFormatRGBA32Uint:
        case MTLPixelFormatRGBA32Sint: return 16;
        default: return 0;
    }
}
inline NSUInteger slices(id<MTLTexture> t) {
    switch (t.textureType) {
        case MTLTextureType2D:
        case MTLTextureType2DArray: return t.arrayLength;
        case MTLTextureTypeCube:
        case MTLTextureTypeCubeArray: return t.arrayLength <= NSUIntegerMax / 6 ? t.arrayLength * 6 : 0;
        default: return 0;
    }
}
inline bool texture(id<MTLDevice> dev, id<MTLTexture> t) {
    return t && t.device == dev && t.storageMode != MTLStorageModeMemoryless && t.sampleCount == 1 && t.width &&
           t.height && t.mipmapLevelCount && t.mipmapLevelCount <= sizeof(NSUInteger) * 8 && slices(t) &&
           pixelBytes(t.pixelFormat);
}
inline NSUInteger levelSize(NSUInteger n, NSUInteger level) {
    const NSUInteger v = n >> level;
    return v ? v : 1;
}
inline bool region(id<MTLDevice> dev, id<MTLTexture> t, NSUInteger slice, NSUInteger level, MTLOrigin p, MTLSize size) {
    return texture(dev, t) && slice < slices(t) && level < t.mipmapLevelCount && p.z == 0 && size.depth == 1 &&
           fits(p.x, size.width, levelSize(t.width, level)) && fits(p.y, size.height, levelSize(t.height, level));
}
inline bool levels(id<MTLDevice> dev, id<MTLTexture> a, NSUInteger sa, NSUInteger la, id<MTLTexture> b, NSUInteger sb,
                   NSUInteger lb, NSUInteger sc, NSUInteger lc) {
    if (!texture(dev, a) || !texture(dev, b) || a.pixelFormat != b.pixelFormat || !fits(sa, sc, slices(a)) ||
        !fits(sb, sc, slices(b)) || !fits(la, lc, a.mipmapLevelCount) || !fits(lb, lc, b.mipmapLevelCount))
        return false;
    if (a == b && sa < sb + sc && sb < sa + sc && la < lb + lc && lb < la + lc) return false;
    return levelSize(a.width, la) == levelSize(b.width, lb) && levelSize(a.height, la) == levelSize(b.height, lb);
}
inline bool transfer(id<MTLDevice> dev, id<MTLBuffer> buf, NSUInteger off, NSUInteger pitch, NSUInteger image,
                     MTLSize size, id<MTLTexture> t, NSUInteger slice, NSUInteger level, MTLOrigin origin) {
    if (!region(dev, t, slice, level, origin, size)) return false;
    const NSUInteger bytes = pixelBytes(t.pixelFormat);
    if (off % bytes || pitch % bytes || image % bytes || pitch > UINT32_MAX || image > UINT32_MAX ||
        size.width > pitch / bytes)
        return false;
    const NSUInteger last = size.width * bytes;
    // Only the actual texels of the final row need fit, not its trailing pad.
    if (!buffer(dev, buf, off, last)) return false;
    return size.height - 1 <= (buf.length - off - last) / pitch && (!image || size.height <= image / pitch);
}
}  // namespace nm4::blit
