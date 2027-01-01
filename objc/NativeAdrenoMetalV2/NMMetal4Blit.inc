// Copyright (c) 2026, UniXNU contributors. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adapted from DinnerABC, UniXNU/NativeMetal PR #167:
// 17aedcc2353440640cb7e1d4464b959206e66912, NativeAdrenoMetalV2_MTL4.inc.
// See repository LICENSE. Instead of an immediate _ensureBlit, retain each
// validated operation for the same CB's ordered legacy encoder replay.

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture toTexture:(id<MTLTexture>)destinationTexture {
    nm4_require(owner && !color, @"blit requires a live compute encoder");
    id<MTLDevice> dev = owner.device;
    nm4_require(nm4::blit::levels(dev, sourceTexture, 0, 0, destinationTexture, 0, 0, nm4::blit::slices(sourceTexture),
                                  sourceTexture.mipmapLevelCount) &&
                    nm4::blit::slices(sourceTexture) == nm4::blit::slices(destinationTexture) &&
                    sourceTexture.mipmapLevelCount == destinationTexture.mipmapLevelCount,
                @"invalid or unsupported blit");
    nm4_check(owner->handle->recordBlit(^(id<MTLBlitCommandEncoder> encoder) {
        [encoder copyFromTexture:sourceTexture toTexture:destinationTexture];
    }));
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
             sliceCount:(NSUInteger)sliceCount
             levelCount:(NSUInteger)levelCount {
    nm4_require(owner && !color, @"blit requires a live compute encoder");
    id<MTLDevice> dev = owner.device;
    nm4_require(nm4::blit::levels(dev, sourceTexture, sourceSlice, sourceLevel, destinationTexture, destinationSlice,
                                  destinationLevel, sliceCount, levelCount),
                @"invalid or unsupported blit");
    nm4_check(owner->handle->recordBlit(^(id<MTLBlitCommandEncoder> encoder) {
        [encoder copyFromTexture:sourceTexture
                     sourceSlice:sourceSlice
                     sourceLevel:sourceLevel
                       toTexture:destinationTexture
                destinationSlice:destinationSlice
                destinationLevel:destinationLevel
                      sliceCount:sliceCount
                      levelCount:levelCount];
    }));
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
            sourceSlice:(NSUInteger)sourceSlice
            sourceLevel:(NSUInteger)sourceLevel
           sourceOrigin:(MTLOrigin)sourceOrigin
             sourceSize:(MTLSize)sourceSize
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
      destinationOrigin:(MTLOrigin)destinationOrigin {
    nm4_require(owner && !color, @"blit requires a live compute encoder");
    id<MTLDevice> dev = owner.device;
    nm4_require(nm4::blit::region(dev, sourceTexture, sourceSlice, sourceLevel, sourceOrigin, sourceSize) &&
                    nm4::blit::region(dev, destinationTexture, destinationSlice, destinationLevel, destinationOrigin,
                                      sourceSize) &&
                    sourceTexture.pixelFormat == destinationTexture.pixelFormat &&
                    (sourceTexture != destinationTexture || sourceSlice != destinationSlice ||
                     sourceLevel != destinationLevel || sourceOrigin.x + sourceSize.width <= destinationOrigin.x ||
                     destinationOrigin.x + sourceSize.width <= sourceOrigin.x ||
                     sourceOrigin.y + sourceSize.height <= destinationOrigin.y ||
                     destinationOrigin.y + sourceSize.height <= sourceOrigin.y),
                @"invalid or unsupported blit");
    nm4_check(owner->handle->recordBlit(^(id<MTLBlitCommandEncoder> encoder) {
        [encoder copyFromTexture:sourceTexture
                     sourceSlice:sourceSlice
                     sourceLevel:sourceLevel
                    sourceOrigin:sourceOrigin
                      sourceSize:sourceSize
                       toTexture:destinationTexture
                destinationSlice:destinationSlice
                destinationLevel:destinationLevel
               destinationOrigin:destinationOrigin];
    }));
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
                 sourceSlice:(NSUInteger)sourceSlice
                 sourceLevel:(NSUInteger)sourceLevel
                sourceOrigin:(MTLOrigin)sourceOrigin
                  sourceSize:(MTLSize)sourceSize
                    toBuffer:(id<MTLBuffer>)destinationBuffer
           destinationOffset:(NSUInteger)destinationOffset
      destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
    destinationBytesPerImage:(NSUInteger)destinationBytesPerImage {
    nm4_require(owner && !color, @"blit requires a live compute encoder");
    id<MTLDevice> dev = owner.device;
    nm4_require(nm4::blit::transfer(dev, destinationBuffer, destinationOffset, destinationBytesPerRow,
                                    destinationBytesPerImage, sourceSize, sourceTexture, sourceSlice, sourceLevel,
                                    sourceOrigin),
                @"invalid or unsupported blit");
    nm4_check(owner->handle->recordBlit(^(id<MTLBlitCommandEncoder> encoder) {
        [encoder copyFromTexture:sourceTexture
                         sourceSlice:sourceSlice
                         sourceLevel:sourceLevel
                        sourceOrigin:sourceOrigin
                          sourceSize:sourceSize
                            toBuffer:destinationBuffer
                   destinationOffset:destinationOffset
              destinationBytesPerRow:destinationBytesPerRow
            destinationBytesPerImage:destinationBytesPerImage];
    }));
}

- (void)copyFromTexture:(id<MTLTexture>)sourceTexture
                 sourceSlice:(NSUInteger)sourceSlice
                 sourceLevel:(NSUInteger)sourceLevel
                sourceOrigin:(MTLOrigin)sourceOrigin
                  sourceSize:(MTLSize)sourceSize
                    toBuffer:(id<MTLBuffer>)destinationBuffer
           destinationOffset:(NSUInteger)destinationOffset
      destinationBytesPerRow:(NSUInteger)destinationBytesPerRow
    destinationBytesPerImage:(NSUInteger)destinationBytesPerImage
                     options:(MTLBlitOption)options {
    nm4_require(owner && !color, @"blit requires a live compute encoder");
    id<MTLDevice> dev = owner.device;
    nm4_require(options == MTLBlitOptionNone &&
                    nm4::blit::transfer(dev, destinationBuffer, destinationOffset, destinationBytesPerRow,
                                        destinationBytesPerImage, sourceSize, sourceTexture, sourceSlice, sourceLevel,
                                        sourceOrigin),
                @"invalid or unsupported blit");
    nm4_check(owner->handle->recordBlit(^(id<MTLBlitCommandEncoder> encoder) {
        [encoder copyFromTexture:sourceTexture
                         sourceSlice:sourceSlice
                         sourceLevel:sourceLevel
                        sourceOrigin:sourceOrigin
                          sourceSize:sourceSize
                            toBuffer:destinationBuffer
                   destinationOffset:destinationOffset
              destinationBytesPerRow:destinationBytesPerRow
            destinationBytesPerImage:destinationBytesPerImage
                             options:options];
    }));
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
          sourceOffset:(NSUInteger)sourceOffset
              toBuffer:(id<MTLBuffer>)destinationBuffer
     destinationOffset:(NSUInteger)destinationOffset
                  size:(NSUInteger)size {
    nm4_require(owner && !color, @"blit requires a live compute encoder");
    id<MTLDevice> dev = owner.device;
    nm4_require(nm4::blit::buffer(dev, sourceBuffer, sourceOffset, size) &&
                    nm4::blit::buffer(dev, destinationBuffer, destinationOffset, size) &&
                    (sourceBuffer != destinationBuffer || sourceOffset + size <= destinationOffset ||
                     destinationOffset + size <= sourceOffset),
                @"invalid or unsupported blit");
    nm4_check(owner->handle->recordBlit(^(id<MTLBlitCommandEncoder> encoder) {
        [encoder copyFromBuffer:sourceBuffer
                   sourceOffset:sourceOffset
                       toBuffer:destinationBuffer
              destinationOffset:destinationOffset
                           size:size];
    }));
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
           sourceOffset:(NSUInteger)sourceOffset
      sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
    sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
             sourceSize:(MTLSize)sourceSize
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
      destinationOrigin:(MTLOrigin)destinationOrigin {
    nm4_require(owner && !color, @"blit requires a live compute encoder");
    id<MTLDevice> dev = owner.device;
    nm4_require(nm4::blit::transfer(dev, sourceBuffer, sourceOffset, sourceBytesPerRow, sourceBytesPerImage, sourceSize,
                                    destinationTexture, destinationSlice, destinationLevel, destinationOrigin),
                @"invalid or unsupported blit");
    nm4_check(owner->handle->recordBlit(^(id<MTLBlitCommandEncoder> encoder) {
        [encoder copyFromBuffer:sourceBuffer
                   sourceOffset:sourceOffset
              sourceBytesPerRow:sourceBytesPerRow
            sourceBytesPerImage:sourceBytesPerImage
                     sourceSize:sourceSize
                      toTexture:destinationTexture
               destinationSlice:destinationSlice
               destinationLevel:destinationLevel
              destinationOrigin:destinationOrigin];
    }));
}

- (void)copyFromBuffer:(id<MTLBuffer>)sourceBuffer
           sourceOffset:(NSUInteger)sourceOffset
      sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
    sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
             sourceSize:(MTLSize)sourceSize
              toTexture:(id<MTLTexture>)destinationTexture
       destinationSlice:(NSUInteger)destinationSlice
       destinationLevel:(NSUInteger)destinationLevel
      destinationOrigin:(MTLOrigin)destinationOrigin
                options:(MTLBlitOption)options {
    nm4_require(owner && !color, @"blit requires a live compute encoder");
    id<MTLDevice> dev = owner.device;
    nm4_require(options == MTLBlitOptionNone &&
                    nm4::blit::transfer(dev, sourceBuffer, sourceOffset, sourceBytesPerRow, sourceBytesPerImage,
                                        sourceSize, destinationTexture, destinationSlice, destinationLevel,
                                        destinationOrigin),
                @"invalid or unsupported blit");
    nm4_check(owner->handle->recordBlit(^(id<MTLBlitCommandEncoder> encoder) {
        [encoder copyFromBuffer:sourceBuffer
                   sourceOffset:sourceOffset
              sourceBytesPerRow:sourceBytesPerRow
            sourceBytesPerImage:sourceBytesPerImage
                     sourceSize:sourceSize
                      toTexture:destinationTexture
               destinationSlice:destinationSlice
               destinationLevel:destinationLevel
              destinationOrigin:destinationOrigin
                        options:options];
    }));
}

- (void)generateMipmapsForTexture:(id<MTLTexture>)texture {
    nm4_require(owner && !color, @"blit requires a live compute encoder");
    id<MTLDevice> dev = owner.device;
    nm4_require(nm4::blit::texture(dev, texture) && texture.mipmapLevelCount > 1 &&
                    nm4::blit::pixelBytes(texture.pixelFormat, true),
                @"invalid or unsupported blit");
    nm4_check(owner->handle->recordBlit(
        ^(id<MTLBlitCommandEncoder> encoder) { [encoder generateMipmapsForTexture:texture]; }));
}

- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value {
    nm4_require(owner && !color, @"blit requires a live compute encoder");
    id<MTLDevice> dev = owner.device;
    nm4_require(nm4::blit::buffer(dev, buffer, range.location, range.length), @"invalid or unsupported blit");
    nm4_check(owner->handle->recordBlit(
        ^(id<MTLBlitCommandEncoder> encoder) { [encoder fillBuffer:buffer range:range value:value]; }));
}
