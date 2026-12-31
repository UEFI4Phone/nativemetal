// SPDX-License-Identifier: BSD-2-Clause-Patent
// Process-local CPU diagnostics; this is neither wire ABI nor a route selection interface.
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum NmShadowHint {
    NM_SH_KEEP, NM_SH_DIRECT, NM_SH_GMEM, NM_SH_GMEM_CLIPPED, NM_SH_GMEM_LRZ, NM_SH_GMEM_VSC_LRZ, NM_SH_HINTS
};
enum NmShadowReason {
    NM_SH_FIXED_CLIENT, NM_SH_FEEDBACK, NM_SH_ORDERING, NM_SH_UNSUPPORTED, NM_SH_TILED_ONLY,
    NM_SH_PARTIAL_UI, NM_SH_DEPTH_SCENE, NM_SH_TRANSIENT, NM_SH_COMPRESSED, NM_SH_SMALL,
    NM_SH_POST_CANDIDATE, NM_SH_NO_PREFERENCE, NM_SH_REASONS
};
enum NmShadowFlag {
    NM_SH_VSC = 1, NM_SH_LRZ = 2, NM_SH_INDIRECT = 4, NM_SH_INDEXED = 8,
    NM_SH_SCISSOR = 16, NM_SH_KNOWN_BOX = 32, NM_SH_RASTER_ORDER = 64, NM_SH_GENERAL_BARRIER = 128,
    NM_SH_UNSAFE_REPLAY = 256, NM_SH_EXACT_BLIT = 512, NM_SH_UNKNOWN_BYTES = 1024,
    NM_SH_EMPTY = 2048, NM_SH_FUSED = 4096, NM_SH_OVERFLOW = 8192, NM_SH_NO_VSC_BUFFER = 16384
};
enum { NM_SHADOW_ROWS = 64 };
typedef struct NmShadowPass {
    uint32_t width, height, layers, samples, draws, flags;
    uint32_t tiles, active_tiles; // Actual GMEM plan only; 0 for SYSMEM.
    uint32_t min_tiles; // Uncompressed full-area lower bound; 0 if unknown.
    uint32_t fb_mask, fb_barriers, source_passes;
    uint32_t x0, y0, x1, y1; // Scissor bounding box (not pixel coverage), if KNOWN_BOX.
    // Bits 0..7: colour slots, 8 depth, 9 stencil. No VA or surface ID recorded.
    uint16_t active, load, clear, store, resolve, transient, unbacked, linear, tiled, ubwc;
    uint16_t formats[10];
    uint8_t colors, route, actual, hint, reason;
    uint64_t triangles; // Direct input primitives incl. instances. Upper bound if indexed, partial if indirect.
    uint64_t logical_bytes; // Full-area attachment loads/stores + single-sample resolves, before compression.
    uint64_t prior_ns, gpu_ns; // 0 = unknown. Physical pass, including any merged subpasses.
} NmShadowPass;

typedef struct NmShadowStats {
    uint64_t emitted, lost, overwritten, draws, triangles, logical_bytes;
    uint64_t gmem, vsc, lrz, timed, gpu_ns;
    uint64_t hints[NM_SH_HINTS], reasons[NM_SH_REASONS];
    uint32_t copied;
} NmShadowStats;

// Nonblocking. Returns 0 if busy; copied rows are chronological, newest last.
int nm_pm4_a840_shadow_snapshot(NmShadowStats *stats, NmShadowPass *rows, uint32_t capacity);
// Submitter only: consume existing completed profiler ticks on the emitting thread, once per batch.
void nm_pm4_a840_shadow_completed(const uint64_t *ticks, uint32_t slots);
#ifdef __cplusplus
}
#endif
