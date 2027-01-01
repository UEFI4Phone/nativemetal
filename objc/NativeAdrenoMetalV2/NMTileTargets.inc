// SPDX-License-Identifier: BSD-2-Clause-Patent
// One explicit uint cell per sample, NOT one cell per render target.
// Keep the exact ordered vector of formats so independently created PSOs
// cannot bind a different pass. A zero key always means unsupported.
namespace nm_tile_targets {
// Header plus a row-padded, sample-interleaved uint plane. The cap
// includes the header; reject before attempting a large allocation.
static constexpr uint64_t cell_bytes(uint32_t width, uint32_t height, uint32_t samples) {
    if (!width || !height || width > 16384 || height > 16384 || (samples != 1 && samples != 4)) return 0;
    const uint64_t bytes = 16 + 4ull * ((width + 15u) & ~15u) * height * samples;
    return bytes <= 64ull * 1024 * 1024 ? bytes : 0;
}
static_assert(cell_bytes(3040, 1904, 4) == 0);
static_assert(cell_bytes(3040, 1904, 1) == 23152656);
static_assert(cell_bytes(2048, 2048, 4) == 0);
static_assert(cell_bytes(2047, 2047, 4) == 16 + 16ull * 2048 * 2047);
static bool supported(MTLPixelFormat f) {
    switch (f) {
        case MTLPixelFormatBGRA8Unorm:
        case MTLPixelFormatBGRA8Unorm_sRGB:
        case MTLPixelFormatRGBA8Unorm:
        case MTLPixelFormatRGBA8Unorm_sRGB:
        case MTLPixelFormatRGB10A2Unorm:
        case MTLPixelFormatRG11B10Float:
        case MTLPixelFormatRGBA16Float:
        case MTLPixelFormatR32Float:
        case MTLPixelFormatRG16Float: return true;
        default: return false;
    }
}
template <class T> static uint64_t formats(T d) {
    uint64_t key = 0;
    unsigned count = 0;
    for (unsigned i = 0; i < 8; ++i) {
        MTLPixelFormat f = d.colorAttachments[i].pixelFormat;
        if (f == MTLPixelFormatInvalid) continue;
        if (i != count || i >= 4 || !supported(f)) return 0;
        key |= uint64_t(f) << (16 * i);
        ++count;
    }
    return key;
}
static NMV2TilePass *make(const NmV2RenderPassDesc &rp, NMV2Texture * __strong * tex, NMV2Texture *z, uint16_t ml,
                          MTLRenderPassDescriptor *desc, uint32_t layers) {
    const auto type = rp.sample_count == 4 ? MTLTextureType2DMultisample : MTLTextureType2D;
    if (!rp.color_count || rp.color_count > 4) return nil;
    uint64_t key = 0;
    for (unsigned i = 0; i < rp.color_count; ++i) {
        auto t = tex[i];
        if (!t || t.textureType != type || t->_iosurface || t->_iosurfaceRoot || t->_iosurfaceShadowRoot ||
            !supported(t.pixelFormat))
            return nil;
        if (!(ml & (1u << i)) && ((rp.colors[i].store_action != NM_STORE_ACTION_STORE &&
                                   rp.colors[i].store_action != NM_STORE_ACTION_DONT_CARE) ||
                                  t.storageMode == MTLStorageModeMemoryless))
            return nil;
        key |= uint64_t(t.pixelFormat) << (16 * i);
    }
    // Real, stored D32 only. Never turn a memoryless depth allocation
    // into a public store, or re-open a combined stencil view as depth.
    if (rp.has_depth_stencil &&
        (!z || (ml & (1u << 8)) || rp.stencil_flags || z.textureType != type ||
         z.pixelFormat != MTLPixelFormatDepth32Float || z.storageMode == MTLStorageModeMemoryless || z->_iosurface ||
         z->_iosurfaceRoot || z->_iosurfaceShadowRoot || rp.depth_stencil.store_action != NM_STORE_ACTION_STORE))
        return nil;
    auto state = [NMV2TilePass new];
    state->pass = rp;
    state->layers = layers;
    state->formats = key;
    for (unsigned i = 0; i < rp.color_count; ++i)
        if (ml & (1u << i)) state->pass.colors[i].store_action = NM_STORE_ACTION_DONT_CARE;
    state->width = desc.tileWidth;
    state->height = desc.tileHeight;
    state->sampleBytes = desc.imageblockSampleLength;
    return state;
}
}  // namespace nm_tile_targets
