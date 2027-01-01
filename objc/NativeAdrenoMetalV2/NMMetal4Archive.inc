// Copyright (c) 2026, UniXNU contributors. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adapted from snwct/NativeMetal_SM8750 0789c12 NMV2Metal4Compiler.mm.
// An explicit archive lookup must never compile on a miss, even for a hot PSO.
@implementation NM4Archive
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)desc
                                                               error:(NSError **)error {
    auto legacy = nm4c::translateCompute(_device, desc, nil, error);
    if (!legacy) return nil;
    legacy.binaryArchives = @[ _binary ];
    return nm4c::compileCompute(_device, legacy, error, MTLPipelineOptionFailOnBinaryArchiveMiss);
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor *)desc
                                            dynamicLinkingDescriptor:(MTL4PipelineStageDynamicLinkingDescriptor *)link
                                                               error:(NSError **)error {
    if (link) {
        nm4c::fail(error, @"NMBA: dynamic linking unsupported");
        return nil;
    }
    return [self newComputePipelineStateWithDescriptor:desc error:error];
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)desc
                                                             error:(NSError **)error {
    auto legacy = nm4c::translateRender(_device, desc, nil, MTLPixelFormatInvalid, MTLPixelFormatInvalid, error);
    if (!legacy) return nil;
    legacy.binaryArchives = @[ _binary ];
    return [_device newRenderPipelineStateWithDescriptor:legacy
                                                 options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                              reflection:nil
                                                   error:error];
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor *)desc
                                          dynamicLinkingDescriptor:(MTL4RenderPipelineDynamicLinkingDescriptor *)link
                                                             error:(NSError **)error {
    if (link) {
        nm4c::fail(error, @"NMBA: dynamic linking unsupported");
        return nil;
    }
    return [self newRenderPipelineStateWithDescriptor:desc error:error];
}
- (id<MTL4BinaryFunction>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor *)desc error:(NSError **)error {
    (void)desc;
    nm4c::fail(error, @"NMBA: standalone binary functions unsupported");
    return nil;
}
@end
