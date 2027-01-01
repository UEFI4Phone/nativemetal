// SPDX-License-Identifier: BSD-2-Clause-Patent
// Specialize private functions only; the constant (including the stage)
// participates in the AIR cache key. Do not publish this as a plain PSO.
#include "air_to_nir/mtlb_parser.hpp"
#include "air_to_nir/bitcode_reader.hpp"
static NMV2Function *nm_cell_variant(NMV2Function *fn, uint32_t tag, uint32_t enable) {
    if (!fn || fn->_fetchConstants.length || !nm_v2_fn_has_air_source(fn)) return nil;
    NMV2Function *v = nm_v2_clone_function_for_compile(fn);
    NSMutableData *constants = [NSMutableData data];
    nm_v2_fetch_constant(constants, tag, &enable, sizeof(enable));
    v->_fetchConstants = [constants copy];
    v->_hasAirCacheKey = NO;
    memset(v->_airCacheKey, 0, sizeof(v->_airCacheKey));
    return v;
}
// 0: ordinary; bit 0: consumes, bit 1: produces. Inspect the entry itself,
// not every entry in the same metallib. No negative answer enables a write.
static uint32_t nm_cell_access(NMV2Function *fn) {
    if (!fn) return 0;

    NSData *data = nil;
    NSString *name = nil;
    NMV2_LOCK(fn) {
        if (fn->_cellScan) return fn->_cellScan - 1;
        data = fn->_metallibData;
        name = fn->_name;
    }
    if (!data || !name) return 0;
    uint32_t access = 0;
    static constexpr char marker[] = "air.imageblock_data";
    if (memmem(data.bytes, data.length, marker, sizeof(marker) - 1)) {
        nm::air::MtlbArchive archive;
        std::string reason;
        if (!nm::air::parse_mtlb((const uint8_t *)data.bytes, data.length, false, archive, reason)) return 0;
        const auto *entry = archive.find_function(name.UTF8String);
        nm::air::AirModule m;
        if (!entry || !entry->has_bitcode ||
            !nm::air::parse_air_bitcode(entry->bitcode_ptr, entry->bitcode_size, m, reason) ||
            !nm::air::parse_air_metadata(m, reason))
            return 0;
        for (const auto &e : m.entries) {
            if (e.stage != nm::air::AirStage::Fragment || e.func_name != name.UTF8String) continue;
            for (const auto &a : e.inputs)
                if (a.kind == nm::air::AirArgKind::FragmentImageblock) access |= 1;
            for (const auto &o : e.outputs)
                if (o.kind == nm::air::AirOutputKind::FragmentImageblock) access |= 2;
        }
    }
    NMV2_LOCK(fn) {
        if (fn->_metallibData == data && fn->_name == name) fn->_cellScan = uint8_t(access + 1);
    }
    return access;
}
static bool nm_cell_pipeline(MTLRenderPipelineDescriptor *d) {
    if ((d.rasterSampleCount != 1 && d.rasterSampleCount != 4) || d.maxVertexAmplificationCount > 1 ||
        !nm_tile_targets::formats(d) || d.stencilAttachmentPixelFormat != MTLPixelFormatInvalid ||
        (d.depthAttachmentPixelFormat != MTLPixelFormatInvalid &&
         d.depthAttachmentPixelFormat != MTLPixelFormatDepth32Float) ||
        !d.rasterizationEnabled || d.alphaToCoverageEnabled || d.fragmentLinkedFunctions.functions.count ||
        d.fragmentLinkedFunctions.binaryFunctions.count || d.fragmentLinkedFunctions.groups.count ||
        d.fragmentLinkedFunctions.privateFunctions.count || d.fragmentPreloadedLibraries.count)
        return false;
    return true;
}
