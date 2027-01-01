// SPDX-License-Identifier: BSD-2-Clause-Patent
// Rebuild through the ordinary AIR pipeline. No native binary loader and no
// sharing of mutable descriptor state between a parent and its children.
static bool nm_link_same(NMV2Function *a, NMV2Function *b) {
    if (!a || !b) return false;
    if (a == b) return true;
    // A compiled entry's binary hash may differ from its prototype. Compare
    // immutable library bytes instead, including the actual symbol signature.
    return !a->_isStitched && !b->_isStitched && a->_device == b->_device && a->_functionType == b->_functionType &&
           [a->_name isEqual:b->_name] && [(a->_specializedName ?: @"") isEqual:(b->_specializedName ?: @"")] &&
           a->_metallibData.length && [a->_metallibData isEqualToData:b->_metallibData] &&
           !memcmp(a->_fcHash, b->_fcHash, 32);
}

static bool nm_link_member(NMV2Function *fn, NMV2Function *primary, NSArray *linked) {
    if (nm_link_same(fn, primary)) return true;
    for (NMV2Function *candidate in linked)
        if (nm_link_same(fn, candidate)) return true;
    return false;
}

static id nm_link_error(NSError **error, NSString *reason) {
    if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, reason);
    return nil;
}

static MTLLinkedFunctions *nm_link_extend(id<MTLDevice> dev, id entry, MTLLinkedFunctions *base, NSArray *libraries,
                                          NSArray *extra, NSError **error) {
#if !NM_V2_HAS_AIR_COMPILER
    (void)dev;
    (void)entry;
    (void)base;
    (void)libraries;
    (void)extra;
    return nm_link_error(error, @"adding functions requires the AIR compiler");
#else
    if (!dev || ![entry isKindOfClass:NMV2Function.class] || ![extra isKindOfClass:NSArray.class] || !extra.count)
        return nm_link_error(error, @"missing AIR entry or empty binary function list");
    NMV2Function *root = entry;
    if (root->_device != dev || !root->_metallibData.length || root->_isStitched)
        return nm_link_error(error, @"expected a local AIR pipeline");
    NSArray *libs = nm_v2_effective_preloaded_libraries(libraries, root);
    for (id lib in libs)
        if ((![lib isKindOfClass:NMV2DynamicLibrary.class] && ![lib isKindOfClass:NMV2Library.class]) ||
            [lib device] != dev)
            return nm_link_error(error, @"invalid preloaded library");
    for (id item in extra) {
        NMV2Function *fn = item;
        if (![item isKindOfClass:NMV2Function.class] || fn->_device != dev ||
            fn->_functionType != MTLFunctionTypeVisible || !(fn->_options & MTLFunctionOptionCompileToBinary) ||
            !fn->_metallibData.length || !fn->_name.length || fn->_isStitched || fn->_dependentLibraries.count)
            return nm_link_error(error, @"expected local binary visible functions with self-contained AIR");
    }
    MTLLinkedFunctions *result = base ? [base copy] : [MTLLinkedFunctions new];
    result.binaryFunctions = [(base.binaryFunctions ?: @[]) arrayByAddingObjectsFromArray:extra];
    uint32_t missing = 0;
    NSArray *resolved = nm_v2_collect_linked_functions(result, nullptr, &missing, libs);
    if (missing) return nm_link_error(error, @"unresolved linked functions");
    NSMutableSet *seen = [NSMutableSet setWithObject:root.name];
    for (NMV2Function *fn in resolved) {
        if (fn->_device != dev || fn->_isStitched || [seen containsObject:fn.name])
            return nm_link_error(error, @"foreign, stitched or ambiguous linked function");
        [seen addObject:fn.name];
    }
    return result;
#endif
}

static id<MTLComputePipelineState> nm_link_compute(id<MTLDevice> dev, MTLComputePipelineDescriptor *source,
                                                   NSArray *extra, NSError **error) {
    if (!source.supportAddingBinaryFunctions)
        return nm_link_error(error, @"compute descriptor did not enable adding binary functions");
    MTLComputePipelineDescriptor *d = [source copy];
    MTLLinkedFunctions *lf =
        nm_link_extend(dev, d.computeFunction, d.linkedFunctions, d.preloadedLibraries, extra, error);
    if (!lf) return nil;
    d.linkedFunctions = lf;
    d.binaryArchives = nil;
    return [dev newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:error];
}

static id<MTLRenderPipelineState> nm_link_render(id<MTLDevice> dev, MTLRenderPipelineDescriptor *source,
                                                 MTLRenderPipelineFunctionsDescriptor *extra, NSError **error) {
    if (!source || ![extra isKindOfClass:MTLRenderPipelineFunctionsDescriptor.class] ||
        extra.tileAdditionalBinaryFunctions.count)
        return nm_link_error(error, @"expected vertex or fragment binary functions");
    NSArray *vs = extra.vertexAdditionalBinaryFunctions;
    NSArray *fs = extra.fragmentAdditionalBinaryFunctions;
    if ((!vs.count && !fs.count) || (vs.count && !source.supportAddingVertexBinaryFunctions) ||
        (fs.count && !source.supportAddingFragmentBinaryFunctions))
        return nm_link_error(error, @"empty or disabled render stage");
    MTLRenderPipelineDescriptor *d = [source copy];
    if (vs.count) {
        MTLLinkedFunctions *lf =
            nm_link_extend(dev, d.vertexFunction, d.vertexLinkedFunctions, d.vertexPreloadedLibraries, vs, error);
        if (!lf) return nil;
        d.vertexLinkedFunctions = lf;
    }
    if (fs.count) {
        MTLLinkedFunctions *lf =
            nm_link_extend(dev, d.fragmentFunction, d.fragmentLinkedFunctions, d.fragmentPreloadedLibraries, fs, error);
        if (!lf) return nil;
        d.fragmentLinkedFunctions = lf;
    }
    d.binaryArchives = nil;
    return [dev newRenderPipelineStateWithDescriptor:d error:error];
}
