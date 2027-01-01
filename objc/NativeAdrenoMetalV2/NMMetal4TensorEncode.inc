// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adapted from DinnerABC, UniXNU/NativeMetal #168, 24ffe220 (see LICENSE). Copies a part of a tensor as buffer copies.
NS_ASSUME_NONNULL_BEGIN
static void nm_v2_mtl4_encode_copy_tensor(id<MTLBlitCommandEncoder> be, id<MTLTensor> sourceTensor,
                                          MTLTensorExtents *sourceOrigin, MTLTensorExtents *sourceDimensions,
                                          id<MTLTensor> destinationTensor, MTLTensorExtents *destinationOrigin,
                                          MTLTensorExtents *destinationDimensions) {
    if (!be || ![sourceTensor isKindOfClass:[NMV2Tensor class]] ||
        ![destinationTensor isKindOfClass:[NMV2Tensor class]])
        return;
    NMV2Tensor *src = (NMV2Tensor *)sourceTensor;
    NMV2Tensor *dst = (NMV2Tensor *)destinationTensor;
    if (src->_rank != dst->_rank || src->_elemSize != dst->_elemSize) return;
    const NSUInteger rank = src->_rank;
    const NSUInteger elemSize = src->_elemSize;
    if (!sourceOrigin || !sourceDimensions || !destinationOrigin || !destinationDimensions) return;
    if (sourceOrigin.rank != rank || sourceDimensions.rank != rank || destinationOrigin.rank != rank ||
        destinationDimensions.rank != rank)
        return;

    if (rank == 0u) {
        [be copyFromBuffer:src->_backingBuffer
                 sourceOffset:src->_bufferOffset
                     toBuffer:dst->_backingBuffer
            destinationOffset:dst->_bufferOffset
                         size:elemSize];
        return;
    }

    NSInteger sOrig[MTL_TENSOR_MAX_RANK] = {0}, dOrig[MTL_TENSOR_MAX_RANK] = {0};
    NSInteger sDims[MTL_TENSOR_MAX_RANK] = {0};
    for (NSUInteger i = 0u; i < rank; ++i) {
        sOrig[i] = [sourceOrigin extentAtDimensionIndex:i];
        dOrig[i] = [destinationOrigin extentAtDimensionIndex:i];
        sDims[i] = [sourceDimensions extentAtDimensionIndex:i];
        const NSInteger dDim = [destinationDimensions extentAtDimensionIndex:i];
        if (sDims[i] != dDim || sDims[i] <= 0) return;
        if (sOrig[i] < 0 || sDims[i] > src->_dims[i] - sOrig[i]) return;
        if (dOrig[i] < 0 || sDims[i] > dst->_dims[i] - dOrig[i]) return;
    }

    // Check full contiguity for single GPU blit.
    BOOL srcContig = (src->_strides[0] == 1);
    BOOL dstContig = (dst->_strides[0] == 1);
    uint64_t totalElems = (uint64_t)sDims[0];
    for (NSUInteger i = 1u; i < rank; ++i) {
        if ((uint64_t)src->_strides[i] != totalElems) srcContig = NO;
        if ((uint64_t)dst->_strides[i] != totalElems) dstContig = NO;
        totalElems *= (uint64_t)sDims[i];
    }
    uint64_t sBaseOff = 0ULL, dBaseOff = 0ULL;
    for (NSUInteger i = 0u; i < rank; ++i) {
        sBaseOff += (uint64_t)sOrig[i] * (uint64_t)src->_strides[i];
        dBaseOff += (uint64_t)dOrig[i] * (uint64_t)dst->_strides[i];
    }
    if (srcContig && dstContig) {
        [be copyFromBuffer:src->_backingBuffer
                 sourceOffset:src->_bufferOffset + (NSUInteger)(sBaseOff * elemSize)
                     toBuffer:dst->_backingBuffer
            destinationOffset:dst->_bufferOffset + (NSUInteger)(dBaseOff * elemSize)
                         size:(NSUInteger)(totalElems * elemSize)];
        return;
    }

    // Row-by-row GPU blit for strided / sub-slice copies.
    const BOOL innerContig = (src->_strides[0] == 1 && dst->_strides[0] == 1);
    const NSUInteger outerStart = innerContig ? 1u : 0u;
    const NSUInteger rowBytes = innerContig ? ((NSUInteger)sDims[0] * elemSize) : elemSize;
    NSInteger coords[MTL_TENSOR_MAX_RANK] = {0};
    for (;;) {
        uint64_t sOff = sBaseOff, dOff = dBaseOff;
        for (NSUInteger i = outerStart; i < rank; ++i) {
            sOff += (uint64_t)coords[i] * (uint64_t)src->_strides[i];
            dOff += (uint64_t)coords[i] * (uint64_t)dst->_strides[i];
        }
        [be copyFromBuffer:src->_backingBuffer
                 sourceOffset:src->_bufferOffset + (NSUInteger)(sOff * elemSize)
                     toBuffer:dst->_backingBuffer
            destinationOffset:dst->_bufferOffset + (NSUInteger)(dOff * elemSize)
                         size:rowBytes];
        NSUInteger dim = outerStart;
        while (dim < rank) {
            coords[dim] += 1;
            if (coords[dim] < sDims[dim]) break;
            coords[dim] = 0;
            ++dim;
        }
        if (dim >= rank) break;
    }
}
NS_ASSUME_NONNULL_END
