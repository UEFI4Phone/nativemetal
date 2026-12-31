/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* Written by tools/gpus.py from schema/gpus.json. Change the JSON file, not this one. */
#pragma once

#include <stddef.h>
#include <stdint.h>

typedef struct NmGpuInfo {
    const char *name;
    uint32_t chip_id;      /* with chip_mask: the numbers that the kernel driver reports for this GPU */
    uint32_t chip_mask;
    uint32_t generation;   /* 7 or 8: the command format */
    uint32_t tile_align_w; /* tiles are a multiple of this */
    uint32_t tile_align_h;
    uint32_t tile_max_w;
    uint32_t tile_max_h;
    uint32_t tile_memory;  /* bytes of tile memory that a pass can use */
} NmGpuInfo;

static const NmGpuInfo NM_GPUS[] = {
    {"840", 0x44050a00u, 0xffffff00u, 8u, 96u, 32u, 4032u, 4032u, 0xfcc000u},
    {"750", 0x43051401u, 0xffffffffu, 7u, 96u, 32u, 2016u, 2032u, 0x2ac000u},
    {"740", 0x43050a01u, 0xffffffffu, 7u, 96u, 32u, 2016u, 2032u, 0x2f4000u},
};

/* NULL for a GPU that the driver does not know. Refuse to start then, never go on with the values of another one. */
static inline const NmGpuInfo *nm_gpu_info(uint32_t chip_id) {
    for (size_t i = 0; i < sizeof(NM_GPUS) / sizeof(NM_GPUS[0]); ++i) {
        if ((chip_id & NM_GPUS[i].chip_mask) == NM_GPUS[i].chip_id) return &NM_GPUS[i];
    }
    return NULL;
}
