// SPDX-License-Identifier: BSD-2-Clause-Patent
// A840 single-target subset. Like AetherMetal's stage_io + Pipeline, carry the
// ordering requirement separately from a shader's color-read mask. Do not
// emulate device/texture order with a per-draw barrier: two overlapping
// primitives can be part of one draw.
#include "air_to_nir/mtlb_parser.hpp"
#include "air_to_nir/bitcode_reader.hpp"
namespace nm_raster_order {
static bool enabled() {
#if defined(NM_V2_HOST_TEST)
    return nm_switch_on("NM_RASTER_ORDER");
#else
    static const bool on = nm_switch_on("NM_RASTER_ORDER");
    return on;
#endif
}
enum Order : uint8_t { Unknown, Plain, Color, Reject };

// The markers live in the AIR metadata string table. Check immutable library
// bytes once; don't unpack every entry in a framework on every PSO lookup.
static bool tagged(const void *bytes, size_t n) {
    static constexpr char marker[] = "air.raster_order_group";
    return bytes && n >= sizeof(marker) - 1 && memmem(bytes, n, marker, sizeof(marker) - 1);
}
static Order inspect(NSData *data, NSString *name, NMV2Library *lib) {
    const bool shared = lib && lib->_metallibData == data;
    uint8_t tags = shared ? lib->_rasterTags.load(std::memory_order_relaxed) : 0;
    if (!tags) {
        tags = tagged(data.bytes, data.length) ? 2 : 1;
        if (shared) lib->_rasterTags.store(tags, std::memory_order_relaxed);
    }
    if (tags == 1) return Plain;
    nm::air::MtlbArchive archive;
    std::string why;
    if (!nm::air::parse_mtlb((const uint8_t *)data.bytes, data.length, false, archive, why)) return Reject;
    auto *f = archive.find_function(name.UTF8String);
    if (f && f->has_bitcode && !tagged(f->bitcode_ptr, f->bitcode_size)) return Plain;
    nm::air::AirModule mod;
    if (!f || !f->has_bitcode || !nm::air::parse_air_bitcode(f->bitcode_ptr, f->bitcode_size, mod, why) ||
        !nm::air::parse_air_metadata(mod, why))
        return Reject;
    for (const auto &ep : mod.entries) {
        if (ep.func_name != name.UTF8String || ep.stage != nm::air::AirStage::Fragment) continue;
        uint32_t group = UINT32_MAX;
        auto accept = [&](uint32_t n) {
            if (n >= 8 || (group != UINT32_MAX && group != n)) return false;
            group = n;
            return true;
        };
        for (const auto &a : ep.inputs) {
            if (a.raster_order_group == UINT32_MAX) continue;
            if (a.kind != nm::air::AirArgKind::RenderTargetInput || a.location_index_global_val_id != UINT32_MAX ||
                a.location_index != 0 || !accept(a.raster_order_group))
                return Reject;
        }
        for (const auto &o : ep.outputs) {
            if (o.raster_order_group == UINT32_MAX) continue;
            if (o.kind != nm::air::AirOutputKind::RenderTarget || o.rt_index_global_val_id != UINT32_MAX ||
                o.rt_color_idx_global_val_id != UINT32_MAX || o.rt_index || o.rt_color_idx ||
                !accept(o.raster_order_group))
                return Reject;
        }
        return group == UINT32_MAX ? Plain : Color;
    }
    return Reject;
}
// This is an optimization eligibility predicate, not a PSO validator.
// An ineligible group must still reach the ordinary pipeline compiler.
static bool use_ordering(NMV2Function *fn, MTLRenderPipelineDescriptor *desc) {
    NSData *data = nil;
    NSString *name = nil;
    NMV2Library *lib = nil;
    Order kind = Unknown;
    NMV2_LOCK(fn) {
        kind = static_cast<Order>(fn->_rasterClass);
        if (kind == Unknown) {
            data = fn->_metallibData;
            name = fn->_name;
            lib = fn->_parentLibrary;
        }
    }
    if (kind == Unknown) {
        // Stitched, foreign and deferred GLIR entries may not have raw AIR.
        if (!data || !name) return false;
        kind = inspect(data, name, lib);
        NMV2_LOCK(fn) {
            if (fn->_metallibData == data && fn->_name == name) fn->_rasterClass = kind;
        }
    }
    if (kind != Color) return false;
    // Only the function metadata is cached. Recheck each descriptor so
    // a depth/MRT variant never inherits the ordering of a color-only PSO.
    if (desc.rasterSampleCount != 1 || desc.colorAttachments[0].pixelFormat == MTLPixelFormatInvalid ||
        desc.maxVertexAmplificationCount > 1 || desc.depthAttachmentPixelFormat != MTLPixelFormatInvalid ||
        desc.stencilAttachmentPixelFormat != MTLPixelFormatInvalid)
        return false;
    for (unsigned i = 1; i < 8; ++i)
        if (desc.colorAttachments[i].pixelFormat != MTLPixelFormatInvalid) return false;
    return true;
}
}  // namespace nm_raster_order
