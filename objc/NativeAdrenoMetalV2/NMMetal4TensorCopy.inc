// Copyright (c) 2026, UniXNU contributors. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adapted from DinnerABC #168 24ffe220 (see LICENSE). The deferred Metal 4 blit
// segment snapshots all extents and retains both tensor views through completion.
- (void)copyFromTensor:(id<MTLTensor>)src
             sourceOrigin:(MTLTensorExtents *)so
         sourceDimensions:(MTLTensorExtents *)sd
                 toTensor:(id<MTLTensor>)dst
        destinationOrigin:(MTLTensorExtents *)to
    destinationDimensions:(MTLTensorExtents *)td {
    nm4_require(owner && !color && [src isKindOfClass:NMV2Tensor.class] && [dst isKindOfClass:NMV2Tensor.class] &&
                    src.device == owner.device && dst.device == owner.device,
                @"foreign tensor or invalid encoder");
    NMV2Tensor *a = (NMV2Tensor *)src, *b = (NMV2Tensor *)dst;
    const NSUInteger rank = a->_rank;
    nm4_require(so && sd && to && td && rank == b->_rank && so.rank == rank && sd.rank == rank && to.rank == rank &&
                    td.rank == rank && a->_dataType == b->_dataType,
                @"tensor rank or data type mismatch");
    uint64_t ab = a->_backingBuffer.gpuAddress + a->_bufferOffset;
    uint64_t bb = b->_backingBuffer.gpuAddress + b->_bufferOffset;
    uint64_t aspan = a->_elemSize, bspan = b->_elemSize;
    for (NSUInteger i = 0; i < rank; ++i) {
        NSInteger x = [so extentAtDimensionIndex:i], y = [to extentAtDimensionIndex:i];
        NSInteger n = [sd extentAtDimensionIndex:i];
        nm4_require(x >= 0 && y >= 0 && n > 0 && n == [td extentAtDimensionIndex:i] && n <= a->_dims[i] - x &&
                        n <= b->_dims[i] - y,
                    @"tensor slice bounds");
        // Each view's validated total byte span fits UINT32_MAX.
        ab += x * a->_strides[i] * a->_elemSize;
        bb += y * b->_strides[i] * b->_elemSize;
        aspan += (n - 1) * a->_strides[i] * a->_elemSize;
        bspan += (n - 1) * b->_strides[i] * b->_elemSize;
    }
    nm4_require(ab < bb ? bb - ab >= aspan : ab - bb >= bspan, @"overlapping tensor spans");
    MTLTensorExtents *o1 = [so copy], *d1 = [sd copy], *o2 = [to copy], *d2 = [td copy];
    nm4_check(owner->handle->recordBlit(
        ^(id<MTLBlitCommandEncoder> be) { nm_v2_mtl4_encode_copy_tensor(be, a, o1, d1, b, o2, d2); }));
}
#if defined(__MAC_27_0) || defined(__IPHONE_27_0)
- (void)copyFromTensor:(id<MTLTensor>)src
             sourceOrigin:(MTLTensorExtents *)so
         sourceDimensions:(MTLTensorExtents *)sd
              sourcePlane:(MTLTensorPlaneType)sp
                 toTensor:(id<MTLTensor>)dst
        destinationOrigin:(MTLTensorExtents *)to
    destinationDimensions:(MTLTensorExtents *)td
         destinationPlane:(MTLTensorPlaneType)dp {
    nm4_require(sp == MTLTensorPlaneTypeData && dp == MTLTensorPlaneTypeData, @"tensor data plane only");
    [self copyFromTensor:src
                 sourceOrigin:so
             sourceDimensions:sd
                     toTensor:dst
            destinationOrigin:to
        destinationDimensions:td];
}
#endif
