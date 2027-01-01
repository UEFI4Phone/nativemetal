// SPDX-License-Identifier: BSD-2-Clause-Patent
// Compute-backed explicit block, 1x or 4x, 1-4 dense 2D targets.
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
        return reject(@"tile shaders are off or this GPU has none");
    id<MTLDevice> dev = (id<MTLDevice>)self;
    if (!d || ![d.tileFunction isKindOfClass:NMV2Function.class] || d.tileFunction.device != dev ||
        d.tileFunction.functionType != MTLFunctionTypeKernel)
        return reject(@"tile requires a local kernel");
    if (options != MTLPipelineOptionNone || d.binaryArchives.count || d.preloadedLibraries.count ||
        d.supportAddingBinaryFunctions || d.linkedFunctions.functions.count ||
        d.linkedFunctions.binaryFunctions.count || d.linkedFunctions.privateFunctions.count ||
        d.linkedFunctions.groups.count)
        return reject(@"tile linking, archives and reflection unsupported");
    const auto key = nm_tile_targets::formats(d);
    if ((d.rasterSampleCount != 1 && d.rasterSampleCount != 4) || !d.threadgroupSizeMatchesTileSize || !key)
        return reject(@"tile requires 1-4 dense supported 1x/4x targets and one thread per pixel");
    if (@available(macOS 26.0, iOS 26.0, *)) {
        auto size = d.requiredThreadsPerThreadgroup;
        if (size.width || size.height || size.depth) return reject(@"fixed tile threadgroup size unsupported");
    }
#if NM_V2_HAS_AIR_COMPILER
    auto variant = nm_cell_variant((NMV2Function *)d.tileFunction, NM_AIR_FC_TILE_CELL, d.rasterSampleCount);
    if (!variant) return reject(@"tile requires standalone AIR");
    auto cs = (NMV2ComputePipelineState *)[dev newComputePipelineStateWithFunction:variant error:error];
#else
    return reject(@"tile requires AIR");
    NMV2ComputePipelineState *cs = nil;
#endif
    if (!cs) return nil;
    auto fn = cs->_function;
    if (!fn || !(fn->_usedBufSlotMask & (1u << 30)) || !cs->_shaderRes.token_id || !cs->_imageblockSampleBytes ||
        !fn->_hasBindingReflection || fn->_usesArgbufSlots || fn->_usedTexSlotMaskLo || fn->_usedTexSlotMaskHi ||
        fn->_usedSampSlotMask || fn->_dynTgSlotCount || fn->_inlineSamplerCount)
        return reject(@"tile requires explicit imageblock and buffer-only bindings");
    auto p = [[NMV2RenderPipelineState alloc] init];
    p->_device = dev;
    p->_backendBox = cs->_backendBox;
    p->_label = [d.label copy];
    p->_tileSamples = d.rasterSampleCount;
    p->_tilePipeline = cs;
    p->_tileFormats = key;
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
