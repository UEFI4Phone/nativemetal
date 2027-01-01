// SPDX-License-Identifier: BSD-2-Clause-Patent
// Explicit one-word fragment -> tile bridge. Like AetherMetal imageblock.cpp,
// use absolute display coordinates, but keep all accesses inside an SSBO.
// b_.shader's shared storage is a different layout: eight bytes per sample.
// The pass owns slot 30, 16 bytes of header and pitch*height*samples uints. The
// encoder checks allocation bounds and requires exactly one lane per pixel.
struct TileCell {
    nir_def *slot = nullptr;
    nir_def *global_off = nullptr;
    nir_def *local_off = nullptr;
    nir_def *inside = nullptr;
};

void tile_cell_barrier() {
    struct _nir_barrier_indices idx{};
    idx.execution_scope = idx.memory_scope = SCOPE_WORKGROUP;
    idx.memory_modes = nir_var_mem_shared;
    idx.memory_semantics = NIR_MEMORY_ACQ_REL;
    _nir_build_barrier(&b_, idx);
}

bool prepare_tile_cell(TileCell &cell) {
    const auto it = opts_.func_constants.find(NM_AIR_FC_TILE_CELL);
    if (it == opts_.func_constants.end()) return true;
    uint32_t mode = 0;
    if (!fetch_constant(NM_AIR_FC_TILE_CELL, mode) || it->second.type != NM_AIR_FC_UINT32 || (mode != 1 && mode != 4) ||
        (mode == 4 && opts_.single_sample) || entry_.stage != AirStage::Compute || !opts_.bindless ||
        opts_.raster_sample_count != 1 || imageblock_stride_ != 8 || (opts_.global_addr_buffer_mask & (1u << 30)) ||
        is_compact_slot_used(30))
        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "invalid tile cell contract or slot 30 collision");

    // The compute VA table reflects bytes per pixel, including all samples.
    imageblock_stride_ *= mode;
    unsigned blocks = 0;
    for (const auto &arg : entry_.inputs) {
        if (arg.kind == AirArgKind::Imageblock) {
            if (arg.type_size != 4 || ++blocks != 1)
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "tile cell requires one four-byte block");
        } else if (arg.kind == AirArgKind::Buffer) {
            if (arg.location_index >= 30 || arg.array_length != 1 || arg.location_index_global_val_id != UINT32_MAX)
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "invalid tile cell buffer binding");
        } else if (arg.kind == AirArgKind::ArgumentBuffer || arg.kind == AirArgKind::Texture ||
                   arg.kind == AirArgKind::Sampler || arg.kind == AirArgKind::StageFetch ||
                   arg.kind == AirArgKind::VisibleFunctionTable)
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "tile cell accepts direct buffers only");
    }
    if (blocks != 1) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "missing explicit tile cell");
    AirArgMeta arg{};
    arg.kind = AirArgKind::Buffer;
    arg.arg_name = "__nm_tile_cell";
    arg.location_index = 30;
    arg.address_space = 1;
    arg.access = NM_AIR_ACCESS_READ | NM_AIR_ACCESS_WRITE;
    arg.type_size = 4;
    arg.buffer_size = 16;  // fixed prefix, data extent provided by the bound descriptor
    mark_compact_slot_used(30);
    record_binding(NM_AIR_BIND_BUFFER_DEVICE, arg, 30);
    module_has_device_writes_ = true;
    cell.slot = make_bindless_handle(stage_desc_set(), 30);
    struct _nir_load_ssbo_indices load{};
    load.align_mul = 4;
    load.access = ACCESS_COHERENT;
    nir_def *hdr = _nir_build_load_ssbo(&b_, 4, 32, cell.slot, nir_imm_int(&b_, 0), load);
    nir_def *width = nir_channel(&b_, hdr, 0);
    nir_def *height = nir_channel(&b_, hdr, 1);
    nir_def *pitch = nir_channel(&b_, hdr, 2);
    nir_def *tw = imageblock_parameter(0), *th = imageblock_parameter(1);
    nir_def *group = nir_load_workgroup_id(&b_), *tid = nir_load_local_invocation_id(&b_);
    nir_def *lx = nir_channel(&b_, tid, 0), *ly = nir_channel(&b_, tid, 1);
    nir_def *x = nir_iadd(&b_, lx, nir_imul(&b_, tw, nir_channel(&b_, group, 0)));
    nir_def *y = nir_iadd(&b_, ly, nir_imul(&b_, th, nir_channel(&b_, group, 1)));
    cell.inside = nir_iand(&b_, nir_ult(&b_, x, width), nir_ult(&b_, y, height));
    cell.global_off = nir_iadd_imm(&b_, nir_imul_imm(&b_, nir_iadd(&b_, x, nir_imul(&b_, y, pitch)), 4 * mode), 16);
    cell.local_off = nir_iadd(&b_, imageblock_parameter(2),
                              nir_imul_imm(&b_, nir_iadd(&b_, lx, nir_imul(&b_, ly, tw)), imageblock_stride_));

    // Never predicate the barrier. In a partial group, out-of-image lanes
    // initialize padding only; no SSBO pixel is read or written for them.
    nir_if *valid = nir_push_if(&b_, cell.inside);
    nir_def *word = _nir_build_load_ssbo(&b_, mode, 32, cell.slot, cell.global_off, load);
    nir_push_else(&b_, valid);
    nir_def *padding = nir_imm_zero(&b_, mode, 32);
    nir_pop_if(&b_, valid);
    word = nir_if_phi(&b_, word, padding);
    struct _nir_store_shared_indices store{};
    store.align_mul = 4;
    store.write_mask = (1u << mode) - 1;
    _nir_build_store_shared(&b_, word, cell.local_off, store);
    tile_cell_barrier();
    return true;
}

void finish_tile_cell(const TileCell &cell) {
    if (!cell.slot) return;
    const unsigned mode = imageblock_stride_ / 8;
    tile_cell_barrier();
    nir_if *valid = nir_push_if(&b_, cell.inside);
    struct _nir_load_shared_indices load{};
    load.align_mul = 4;
    nir_def *word = _nir_build_load_shared(&b_, mode, 32, cell.local_off, load);
    struct _nir_store_ssbo_indices store{};
    store.align_mul = 4;
    store.write_mask = (1u << mode) - 1;
    store.access = ACCESS_COHERENT;
    _nir_build_store_ssbo(&b_, word, cell.slot, cell.global_off, store);
    nir_pop_if(&b_, valid);
}
