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

pub static GPUS: [GpuInfo; 3] = [
    GpuInfo {
        name: "840",
        chip_id: 0x4405_0a00,
        chip_mask: 0xffff_ff00,
        generation: 8,
        tile_align: (96, 32),
        tile_max: (4032, 4032),
        tile_memory: 0xfc_c000,
    },
    GpuInfo {
        name: "750",
        chip_id: 0x4305_1401,
        chip_mask: 0xffff_ffff,
        generation: 7,
        tile_align: (96, 32),
        tile_max: (2016, 2032),
        tile_memory: 0x2a_c000,
    },
    GpuInfo {
        name: "740",
        chip_id: 0x4305_0a01,
        chip_mask: 0xffff_ffff,
        generation: 7,
        tile_align: (96, 32),
        tile_max: (2016, 2032),
        tile_memory: 0x2f_4000,
    },
];

/// `None` for a GPU that the driver does not know. Refuse to start then, never go on with the values of another one.
pub fn gpu_info(chip_id: u32) -> Option<&'static GpuInfo> {
    GPUS.iter()
        .find(|gpu| chip_id & gpu.chip_mask == gpu.chip_id)
}
