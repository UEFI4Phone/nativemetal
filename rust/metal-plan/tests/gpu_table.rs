// SPDX-License-Identifier: BSD-2-Clause-Patent
//! The planner still has its own constants for each GPU. They must say the same as `schema/gpus.json`.

use metal_plan::layout::{
    ADRENO740_TILE_ALIGN_H, ADRENO740_TILE_ALIGN_W, ADRENO740_TILE_MAX_H, ADRENO740_TILE_MAX_W,
    ADRENO840_TILE_MAX_H, ADRENO840_TILE_MAX_W, gmem_usable_bytes_for_chip,
};
use native_metal_schema::{GPUS, gpu_info, is_adreno840_chip, is_supported_adreno_chip};

#[test]
fn planner_constants_match_the_table() {
    for gpu in &GPUS {
        let tile_max = if is_adreno840_chip(gpu.chip_id) {
            (ADRENO840_TILE_MAX_W, ADRENO840_TILE_MAX_H)
        } else {
            (ADRENO740_TILE_MAX_W, ADRENO740_TILE_MAX_H)
        };
        assert!(is_supported_adreno_chip(gpu.chip_id), "{}", gpu.name);
        assert_eq!(
            gpu.tile_memory,
            gmem_usable_bytes_for_chip(gpu.chip_id),
            "{}",
            gpu.name
        );
        assert_eq!(
            gpu.tile_align,
            (ADRENO740_TILE_ALIGN_W, ADRENO740_TILE_ALIGN_H),
            "{}",
            gpu.name
        );
        assert_eq!(gpu.tile_max, tile_max, "{}", gpu.name);
    }
}

#[test]
fn revisions_share_an_entry_and_unknown_gpus_have_none() {
    assert_eq!(gpu_info(0x4405_0a01), gpu_info(0x4405_0a31));
    assert_eq!(gpu_info(0x4305_1401).map(|gpu| gpu.name), Some("750"));
    for unknown in [0, 0x4405_0001, 0x4403_0a20, 0x4401_0000, 0x4305_0a00] {
        assert_eq!(gpu_info(unknown), None);
        assert!(!is_supported_adreno_chip(unknown));
    }
}
