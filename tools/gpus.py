#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Writes the GPU table for C and Rust from schema/gpus.json.

    python3 tools/gpus.py           writes schema/include/native_metal/gpus.h and schema/rust/src/gpus.rs
    python3 tools/gpus.py --check   writes nothing and fails when those two files are out of date
"""
import json
import sys
from pathlib import Path

SCHEMA = Path(__file__).resolve().parent.parent / "schema"
STATES = ("porting", "untested", "elsewhere", "distant")

C_FILE = """\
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
%s
};

/* NULL for a GPU that the driver does not know. Refuse to start then, never go on with the values of another one. */
static inline const NmGpuInfo *nm_gpu_info(uint32_t chip_id) {
    for (size_t i = 0; i < sizeof(NM_GPUS) / sizeof(NM_GPUS[0]); ++i) {
        if ((chip_id & NM_GPUS[i].chip_mask) == NM_GPUS[i].chip_id) return &NM_GPUS[i];
    }
    return NULL;
}
"""

RUST_FILE = """\
// SPDX-License-Identifier: BSD-2-Clause-Patent
//! Written by tools/gpus.py from schema/gpus.json. Change the JSON file, not this one.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuInfo {
    pub name: &'static str,
    /// With `chip_mask`: the numbers that the kernel driver reports for this GPU.
    pub chip_id: u32,
    pub chip_mask: u32,
    /// 7 or 8: the command format.
    pub generation: u32,
    /// Tiles are a multiple of this.
    pub tile_align: (u32, u32),
    pub tile_max: (u32, u32),
    /// Bytes of tile memory that a pass can use.
    pub tile_memory: u32,
}

pub static GPUS: [GpuInfo; %d] = [
%s
];

/// `None` for a GPU that the driver does not know. Refuse to start then, never go on with the values of another one.
pub fn gpu_info(chip_id: u32) -> Option<&'static GpuInfo> {
    GPUS.iter()
        .find(|gpu| chip_id & gpu.chip_mask == gpu.chip_id)
}
"""


def load():
    gpus = json.loads((SCHEMA / "gpus.json").read_text(encoding="utf-8"))["gpus"]
    for gpu in gpus:
        if gpu["state"] not in STATES:
            raise SystemExit("Adreno %s: unknown state %s" % (gpu["name"], gpu["state"]))
        if ("driver" in gpu) != (gpu["state"] in ("porting", "untested")):
            raise SystemExit("Adreno %s: a GPU has a 'driver' part when the driver accepts it" % gpu["name"])
        if (gpu["state"] == "porting") != bool(gpu["devices"]):
            raise SystemExit("Adreno %s: 'porting' needs a device on which it was run" % gpu["name"])
    return gpus


def render(gpus):
    c_rows, rust_rows = [], []
    for gpu in gpus:
        if "driver" not in gpu:
            continue
        own = gpu["driver"]
        chip, mask, memory = (int(v, 16) for v in (gpu["chip"], gpu["mask"], own["tile_memory"]))
        c_rows.append('    {"%s", 0x%08xu, 0x%08xu, %du, %du, %du, %du, %du, 0x%06xu},' % (
            gpu["name"], chip, mask, gpu["generation"], *gpu["tile"], *own["tile_max"], memory))
        rust_rows.append("""\
    GpuInfo {
        name: "%s",
        chip_id: 0x%04x_%04x,
        chip_mask: 0x%04x_%04x,
        generation: %d,
        tile_align: (%d, %d),
        tile_max: (%d, %d),
        tile_memory: 0x%02x_%04x,
    },""" % (gpu["name"], chip >> 16, chip & 0xffff, mask >> 16, mask & 0xffff, gpu["generation"], *gpu["tile"],
             *own["tile_max"], memory >> 16, memory & 0xffff))
    return {"include/native_metal/gpus.h": C_FILE % "\n".join(c_rows),
            "rust/src/gpus.rs": RUST_FILE % (len(rust_rows), "\n".join(rust_rows))}


def main():
    old = []
    for name, text in render(load()).items():
        path = SCHEMA / name
        if "--check" not in sys.argv:
            path.write_text(text, encoding="utf-8")
        elif not path.is_file() or path.read_text(encoding="utf-8") != text:
            old.append("schema/" + name)
    if old:
        raise SystemExit("run python3 tools/gpus.py, out of date: " + ", ".join(old))


if __name__ == "__main__":
    main()
