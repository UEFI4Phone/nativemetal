// SPDX-License-Identifier: BSD-2-Clause-Patent
// Compute-backed explicit block, single sample, single 2D BGRA8 target.
// This is not a claim of attachment imageblock or tile-local persistence.
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor *)d
                                                               options:(MTLPipelineOption)options
                                                            reflection:
                                                                (MTLAutoreleasedRenderPipelineReflection *)reflection
                                                                 error:(NSError **)error {
    if (reflection) *reflection = nil;
    if (error) *error = nil;
    auto reject = [&](NSString *why) -> id<MTLRenderPipelineState> {
        if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, why);
        return nil;
    };
    if (!nm_tile_shaders_enabled() || !nm_v2_is_generation_8(nm_v2_state_chip_id(nm_v2_state(self))))
        return reject(@"tile shader prototype disabled");
    id<MTLDevice> dev = (id<MTLDevice>)self;
    if (!d || ![d.tileFunction isKindOfClass:NMV2Function.class] || d.tileFunction.device != dev ||
        d.tileFunction.functionType != MTLFunctionTypeKernel)
        return reject(@"tile requires a local kernel");
    if (options != MTLPipelineOptionNone || d.binaryArchives.count || d.preloadedLibraries.count ||
        d.supportAddingBinaryFunctions || d.linkedFunctions.functions.count ||
        d.linkedFunctions.binaryFunctions.count || d.linkedFunctions.privateFunctions.count ||
        d.linkedFunctions.groups.count)
        return reject(@"tile linking, archives and reflection unsupported");
    if (d.rasterSampleCount != 1 || !d.threadgroupSizeMatchesTileSize ||
        d.colorAttachments[0].pixelFormat != MTLPixelFormatBGRA8Unorm)
        return reject(@"tile requires single-sample BGRA8 and one thread per pixel");
    for (unsigned i = 1; i < 8; i++)
        if (d.colorAttachments[i].pixelFormat != MTLPixelFormatInvalid) return reject(@"tile MRT unsupported");
    if (@available(macOS 26.0, iOS 26.0, *)) {
        auto size = d.requiredThreadsPerThreadgroup;
        if (size.width || size.height || size.depth) return reject(@"fixed tile threadgroup size unsupported");
    }
    auto cs = (NMV2ComputePipelineState *)[dev newComputePipelineStateWithFunction:d.tileFunction error:error];
    if (!cs) return nil;
    auto fn = cs->_function;
    if (!fn || !cs->_shaderRes.token_id || !cs->_imageblockSampleBytes || !fn->_hasBindingReflection ||
        fn->_usesArgbufSlots || fn->_usedTexSlotMaskLo || fn->_usedTexSlotMaskHi || fn->_usedSampSlotMask ||
        fn->_dynTgSlotCount || fn->_inlineSamplerCount)
        return reject(@"tile requires explicit imageblock and buffer-only bindings");
    auto p = [[NMV2RenderPipelineState alloc] init];
    p->_device = dev;
    p->_backendBox = cs->_backendBox;
    p->_label = [d.label copy];
    p->_tilePipeline = cs;
    p->_tileThreadLimit =
        MIN(cs.maxTotalThreadsPerThreadgroup, d.maxTotalThreadsPerThreadgroup ?: cs.maxTotalThreadsPerThreadgroup);
    return p;
}
- (void)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor *)desc
                                         options:(MTLPipelineOption)options
                               completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)completion {
    MTLTileRenderPipelineDescriptor *snapshot = [desc copy];
    nm_v2_dispatch_async_compile(^{
        NSError *err = nil;
        auto p = [(id<MTLDevice>)self newRenderPipelineStateWithTileDescriptor:snapshot
                                                                       options:options
                                                                    reflection:nil
                                                                         error:&err];
        if (completion) completion(p, nil, err);
    });
}
