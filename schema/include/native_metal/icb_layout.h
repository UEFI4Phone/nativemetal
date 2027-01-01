/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* What the memory of an indirect command buffer looks like. Three parties use it: the front end (commands encoded and executed
 * on the CPU), the shader compiler (render_command and compute_command in a kernel) and the tests. A command buffer handle in
 * an argument buffer is an opaque token; `stride` bytes per command follow it. A command of zeros is an empty
 * one, so filling with zeros resets. */
#ifndef NATIVE_METAL_ICB_LAYOUT_H
#define NATIVE_METAL_ICB_LAYOUT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NM_ICB_MAGIC 0x4243494eu /* "NICB" */
#define NM_ICB_MAX_BUFFER_SLOTS 31u

// One writable destination per compute encoder. Supplied via
// the internal VA table, never loaded from application-controlled memory.
typedef struct NmIcbGrant {
    uint64_t address;
    uint32_t token;
    uint32_t count;
} NmIcbGrant;
#define NM_ICB_GRANT_OFFSET 400u
#define NM_ICB_GRANT_END 416u
typedef struct NmIcbHeader {
    uint32_t magic;
    uint32_t command_count;
    uint32_t stride;             /* bytes from one command to the next, a multiple of 16 */
    uint32_t fragment_offset;    /* where the fragment buffers lie in a command */
    uint32_t threadgroup_offset; /* the threadgroup memory lengths (one uint32_t each) */
    uint32_t vertex_slots;       /* vertex buffers, or the kernel's in a buffer of compute commands */
    uint32_t fragment_slots;
    uint32_t threadgroup_slots;
    uint32_t error; /* sticky: an invalid command or binding index */
    uint32_t reserved[7];
} NmIcbHeader;

enum NmIcbOp {
    NM_ICB_OP_NONE = 0,
    NM_ICB_OP_DRAW = 1,         /* args: first vertex, vertices, instances, base instance */
    NM_ICB_OP_DRAW_INDEXED = 2, /* args: indices, instances, base vertex, base instance */
    NM_ICB_OP_DRAW_PATCHES = 3, /* args: first patch, patches, instances, base instance, factor stride, factor scale */
    NM_ICB_OP_DRAW_INDEXED_PATCHES = 4, /* the same */
    NM_ICB_OP_DISPATCH_GROUPS = 5,      /* args: groups x y z, threads per group x y z */
    NM_ICB_OP_DISPATCH_THREADS = 6,     /* args: threads x y z, threads per group x y z */
};

/* Bits of NmIcbCommand.state_mask: the command brings this state itself. */
enum NmIcbState {
    NM_ICB_STATE_CULL = 1u << 0,
    NM_ICB_STATE_WINDING = 1u << 1,
    NM_ICB_STATE_FILL = 1u << 2,
    NM_ICB_STATE_CLIP = 1u << 3,
    NM_ICB_STATE_DEPTH_BIAS = 1u << 4,
    NM_ICB_STATE_DEPTH_STENCIL = 1u << 5,
};

typedef struct NmIcbCommand {
    uint32_t op;
    uint32_t primitive;    /* MTLPrimitiveType, or the control points per patch */
    uint32_t index_type;   /* MTLIndexType */
    uint32_t barrier;      /* not zero: wait for the commands before this one */
    uint64_t pipeline;     /* gpuResourceID of the pipeline, 0 = none set */
    uint64_t index_buffer; /* GPU address of the first index, of the patch indices for patches */
    uint32_t args[8];
    uint64_t control_point_index_buffer;
    uint64_t factor_buffer;
    uint32_t state_mask;
    uint32_t cull_mode;
    uint32_t winding;
    uint32_t fill_mode;
    uint32_t clip_mode;
    float depth_bias[3];    /* bias, slope scale, clamp */
    uint64_t depth_stencil; /* gpuResourceID */
    uint64_t reserved;
} NmIcbCommand;

/* One bound buffer. The vertex (or kernel) buffers follow NmIcbCommand, the fragment buffers those. */
typedef struct NmIcbBinding {
    uint64_t address; /* 0 = nothing bound */
    uint64_t stride;  /* attribute stride, 0 = the pipeline's */
} NmIcbBinding;

#ifdef __cplusplus
}
static_assert(sizeof(NmIcbHeader) == 64 && sizeof(NmIcbCommand) == 128 && sizeof(NmIcbBinding) == 16);
static_assert(offsetof(NmIcbCommand, pipeline) == 16 && offsetof(NmIcbCommand, args) == 32 &&
              offsetof(NmIcbCommand, control_point_index_buffer) == 64 && offsetof(NmIcbCommand, state_mask) == 80 &&
              offsetof(NmIcbCommand, depth_stencil) == 112);
#endif

#endif /* NATIVE_METAL_ICB_LAYOUT_H */
