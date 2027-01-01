// SPDX-License-Identifier: BSD-2-Clause-Patent
// An explicit contract is required because fragment cells are not ordinary
// attachments. Slot 30 is a retained DeviceBuffer; the caller is responsible
// for producer/consumer ordering and unique coverage within each draw.
bool fragment_cell_runtime_ = false;
bool prepare_fragment_block() {
    uint32_t access = 0;
    for (const auto &arg : entry_.inputs) {
        if (arg.kind != AirArgKind::FragmentImageblock) continue;
        if (arg.type_size != 4 || (access & NM_AIR_ACCESS_READ) || arg.fc_pred_global_val_id != UINT32_MAX)
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported fragment imageblock input layout");
        access |= NM_AIR_ACCESS_READ;
    }
    for (const auto &out : entry_.outputs) {
        if (out.kind != AirOutputKind::FragmentImageblock) continue;
        if (out.imageblock_bytes != 4 || (access & NM_AIR_ACCESS_WRITE) || out.fc_pred_global_val_id != UINT32_MAX)
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported fragment imageblock output layout");
        access |= NM_AIR_ACCESS_WRITE;
    }
    auto contract = opts_.func_constants.find(NM_AIR_FC_FRAGMENT_CELL);
    fragment_cell_runtime_ = contract != opts_.func_constants.end();
    if (!access && !fragment_cell_runtime_) return true;
    uint32_t bytes = 0;
    if (fragment_cell_runtime_) {
        uint32_t version = 0;
        if (!access || entry_.stage != AirStage::Fragment ||
            (opts_.raster_sample_count != 1 && opts_.raster_sample_count != 4) ||
            (opts_.raster_sample_count == 4 && opts_.single_sample) || !opts_.bindless || !opts_.fs_desc_set_1 ||
            contract->second.type != NM_AIR_FC_UINT32 || !fetch_constant(NM_AIR_FC_FRAGMENT_CELL, version) ||
            version != (opts_.raster_sample_count == 4 ? 0x104u : 1u))
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "invalid fragment cell contract");
        if (version == 0x104u) b_.shader->info.fs.uses_sample_shading = true;
        // The shader reads the header even for a write-only cell.
        access |= NM_AIR_ACCESS_READ;
        bytes = 16u;
    } else {
#ifdef NM_AIR_TEST_FRAGMENT_IMAGEBLOCK
        const auto &f = opts_.fragment_block;
        if (entry_.stage != AirStage::Fragment || opts_.raster_sample_count != 1 || f.layers != 1 ||
            !f.unique_coverage || !opts_.bindless || opts_.tier2_argbuf || !f.width || !f.height || f.width > 16384 ||
            f.height > 16384 || f.pitch_pixels < f.width || f.stride_bytes < 4 || f.stride_bytes % 4 ||
            uint64_t(f.pitch_pixels) * f.height > f.size_bytes / f.stride_bytes)
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        "invalid single-layer fragment imageblock backing or coverage");
        if ((access & NM_AIR_ACCESS_READ) && !f.producer_retired)
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unordered fragment imageblock read");
        bytes = f.size_bytes;
#else
        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "fragment imageblock requires pass backing and ordering");
#endif
    }
    for (const auto &arg : entry_.inputs) {
        if (fragment_cell_runtime_ && opts_.raster_sample_count == 4 && arg.kind == AirArgKind::SampleId) continue;
        if (arg.kind != AirArgKind::Position && arg.kind != AirArgKind::FragmentImageblock)
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported fragment imageblock companion input");
    }
    for (const auto &out : entry_.outputs) {
        if (out.kind != AirOutputKind::RenderTarget && out.kind != AirOutputKind::FragmentImageblock)
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported fragment imageblock companion output");
    }
    // A shader with device writes is not a read-only module. In
    // particular the update case must not get an isam.v replacement.
    if (access & NM_AIR_ACCESS_WRITE) {
        module_has_device_writes_ = true;
        b_.shader->info.fs.early_fragment_tests = true;
        fragment_block_write_required_ = true;
    }
    AirArgMeta scratch{};
    scratch.arg_name = "__nm_fragment_cell";
    scratch.kind = AirArgKind::Buffer;
    scratch.address_space = 1;
    scratch.location_index = 30;
    scratch.access = access;
    scratch.buffer_size = bytes;
    scratch.type_size = 4;
    mark_compact_slot_used(scratch.location_index);
    record_binding(NM_AIR_BIND_BUFFER_DEVICE, scratch, scratch.location_index);
    return true;
}

bool fragment_block_write_required_ = false;
bool fragment_block_store_emitted_ = false;

// AetherMetal 02e1f93, stage_io.cpp / imageblock.cpp: absolute fragment
// coordinates, not local tile coordinates. Use a bounded SSBO instead of
// a raw VA. Reject out-of-bounds access, including helper lanes.
PointerRef fragment_cell(nir_def *&inside) {
    nir_def *pos = nir_load_frag_coord(&b_);
    nir_def *x = nir_f2u32(&b_, nir_channel(&b_, pos, 0));
    nir_def *y = nir_f2u32(&b_, nir_channel(&b_, pos, 1));
    PointerRef ptr{};
    ptr.kind = PtrKind::DeviceBuffer;
    ptr.address_space = 1;
    ptr.access = NM_AIR_ACCESS_READ | NM_AIR_ACCESS_WRITE;
    ptr.desc_slot = ptr.metal_index = 30;
#ifdef NM_AIR_TEST_FRAGMENT_IMAGEBLOCK
    if (!fragment_cell_runtime_) {
        const auto &f = opts_.fragment_block;
        inside = nir_iand(&b_, nir_ult_imm(&b_, x, f.width), nir_ult_imm(&b_, y, f.height));
        nir_def *i = nir_iadd(&b_, x, nir_imul_imm(&b_, y, f.pitch_pixels));
        ptr.buffer_size = f.size_bytes;
        ptr.byte_offset = nir_imul_imm(&b_, i, f.stride_bytes);
        return ptr;
    }
#endif
    meta_.uses_bindless = true;
    nir_def *buf = make_bindless_handle(stage_desc_set(), 30u);
    struct _nir_get_ssbo_size_indices si{};
    nir_def *bytes = _nir_build_get_ssbo_size(&b_, 32, buf, si);
    nir_def *has_header = nir_uge_imm(&b_, bytes, 16u);
    nir_if *valid = nir_push_if(&b_, has_header);
    struct _nir_load_ssbo_indices ld{};
    ld.align_mul = 4;
    ld.access = ACCESS_COHERENT;
    nir_def *h = _nir_build_load_ssbo(&b_, 4, 32, buf, nir_imm_int(&b_, 0), ld);
    nir_push_else(&b_, valid);
    nir_def *empty = nir_imm_zero(&b_, 4, 32);
    nir_pop_if(&b_, valid);
    h = nir_if_phi(&b_, h, empty);
    nir_def *w = nir_channel(&b_, h, 0);
    nir_def *height = nir_channel(&b_, h, 1);
    nir_def *pitch = nir_channel(&b_, h, 2);
    inside = nir_iand(&b_, nir_ult(&b_, x, w), nir_ult(&b_, y, height));
    auto require = [&](nir_def *cond) { inside = nir_iand(&b_, inside, cond); };
    require(has_header);
    const bool ms4 = opts_.raster_sample_count == 4;
    require(nir_ieq_imm(&b_, nir_channel(&b_, h, 3), ms4 ? 4 : 0));
    require(nir_uge(&b_, pitch, w));
    require(nir_ult_imm(&b_, pitch, 16385));
    require(nir_ult_imm(&b_, height, 16385));
    // Check the whole cell plane, not just the current lane. Dimension
    // bounds ensure the product and address fit in uint32_t on valid paths.
    nir_def *cells = nir_imul(&b_, height, pitch);
    nir_def *capacity = nir_ushr_imm(&b_, nir_iadd_imm(&b_, bytes, -16), ms4 ? 4 : 2);
    require(nir_uge(&b_, capacity, cells));
    nir_def *i = nir_iadd(&b_, x, nir_imul(&b_, y, pitch));
    if (ms4) {
        auto sample = nir_load_sample_id(&b_);
        require(nir_ult_imm(&b_, sample, 4));
        i = nir_iadd(&b_, nir_ishl_imm(&b_, i, 2), sample);
    }
    ptr.byte_offset = nir_iadd_imm(&b_, nir_ishl_imm(&b_, i, 2), 16);
    return ptr;
}
bool fragment_word_type(uint32_t tid) const {
    if (tid >= cur_mod_->types.size()) return false;
    const auto &s = cur_mod_->types[tid];
    if (s.kind != TypeKind::Struct || s.fields.size() != 1 || s.fields[0] >= cur_mod_->types.size()) return false;
    const auto &el = cur_mod_->types[s.fields[0]];
    return el.kind == TypeKind::Integer && el.bit_width == 32;
}
bool load_fragment_block(uint32_t tid, AirVal &av) {
    if (!fragment_word_type(tid)) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "fragment cell must contain one i32");
    nir_def *inside = nullptr;
    auto ptr = fragment_cell(inside);
    ptr.pointee_tid = cur_mod_->types[tid].fields[0];
    // A prior pass can write this surface: do not promote a read-only
    // fragment to a reorderable TP fetch. RMW already follows LSU.
    ptr.is_promoted_lsu_ssbo = fragment_cell_runtime_ && !fragment_block_write_required_;
    nir_if *guard = nir_push_if(&b_, inside);
    AirVal word{};
    const bool ok = lower_load(ptr, ptr.pointee_tid, 4, word);
    nir_push_else(&b_, guard);
    nir_def *outside = nir_undef(&b_, 1, 32);
    nir_pop_if(&b_, guard);
    if (!ok || !word.ssa) return fail(NM_AIR_ERR_NIR_LOWERING_FAILED, "fragment cell load failed");
    word.ssa = nir_if_phi(&b_, word.ssa, outside);
    av.type_id = tid;
    av.is_agg = true;
    av.agg.push_back(std::move(word));
    return true;
}
bool store_fragment_block(const AirVal &val) {
    if (!fragment_word_type(val.type_id) || !val.is_agg || val.agg.size() != 1 || !val.agg[0].ssa)
        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "invalid fragment cell store");
    nir_def *inside = nullptr;
    auto ptr = fragment_cell(inside);
    ptr.pointee_tid = cur_mod_->types[val.type_id].fields[0];
    nir_if *guard = nir_push_if(&b_, inside);
    const bool ok = lower_store(ptr, val.agg[0], 4);
    fragment_block_store_emitted_ |= ok;
    nir_pop_if(&b_, guard);
    return ok;
}
