// Copyright (c) 2026, UniXNU contributors. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adapted from DinnerABC, UniXNU/NativeMetal PR #168 (24ffe220652c61224084dbb7de27daa07d49ac8f).
// See LICENSE at the repository root. Only the existing Metal 4 opt-in may create tensors.

NS_ASSUME_NONNULL_BEGIN
- (MTLSizeAndAlign)tensorSizeAndAlignWithDescriptor:(MTLTensorDescriptor *)descriptor {
    if (!nm_features::metal4()) return MTLSizeAndAlign{0, 0};
    NSUInteger elemSize = 0u, byteSize = 0u, align = 0u, rank = 0u;
    NSInteger dims[MTL_TENSOR_MAX_RANK] = {0}, strides[MTL_TENSOR_MAX_RANK] = {0};
    if (!nm_v2_tensor_validate_and_layout(descriptor, descriptor.strides != nil, &elemSize, &byteSize, &align, dims,
                                          strides, &rank, nil)) {
        return MTLSizeAndAlign{0u, 0u};
    }
    return MTLSizeAndAlign{byteSize, align};
}

- (nullable id<MTLTensor>)newTensorWithDescriptor:(MTLTensorDescriptor *)descriptor error:(NSError **)error {
    if (!nm_features::metal4()) {
        if (error) *error = nm_v2_tensor_error(MTLTensorErrorInternalError, @"Metal 4 is disabled");
        return nil;
    }
    return [[NMV2Tensor alloc] initWithDevice:(id<MTLDevice>)self
                                   descriptor:descriptor
                                wrappedBuffer:nil
                                       offset:0u
                                        error:error];
}

#if defined(__MAC_27_0) || defined(__IPHONE_27_0)
- (nullable id<MTLTensor>)newTensorWithDescriptor:(MTLTensorDescriptor *)descriptor
                                      attachments:(MTLTensorBufferAttachments *)attachments
                                            error:(NSError **)error {
    if (!nm_features::metal4()) {
        if (error) *error = nm_v2_tensor_error(MTLTensorErrorInternalError, @"Metal 4 is disabled");
        return nil;
    }
    if (!attachments) {
        if (error) *error = nm_v2_tensor_error(MTLTensorErrorInvalidDescriptor, @"MTLTensorBufferAttachments is nil");
        return nil;
    }
    id<MTLBuffer> dataBuf = [attachments bufferForPlane:MTLTensorPlaneTypeData];
    if (!dataBuf) {
        if (error)
            *error = nm_v2_tensor_error(MTLTensorErrorInvalidDescriptor, @"Missing data plane buffer attachment");
        return nil;
    }
    const NSUInteger offset = [attachments offsetForPlane:MTLTensorPlaneTypeData];
    return [[NMV2Tensor alloc] initWithDevice:(id<MTLDevice>)self
                                   descriptor:descriptor
                                wrappedBuffer:dataBuf
                                       offset:offset
                                        error:error];
}
#endif
NS_ASSUME_NONNULL_END
