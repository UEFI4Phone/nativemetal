// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adapted from opd2515, XiaoDingSiRen. Keep CPU-only runtime fail-closed.
if (IndirectCommandLowering::is_mine(name)) {
    if (!opts_.indirect_commands || !opts_.bindless || imageblock_stride_ || entry_.stage != AirStage::Compute)
        return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + ": GPU ICB encoding is disabled");
    std::vector<nir_def *> values;
    for (const AirVal &a : args) {
        values.push_back(a.is_ptr ? materialize_buffer_va(a.ptr) : a.ssa);
        if (!values.back()) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + ": invalid ICB argument");
    }
    auto table = make_bindless_handle(stage_desc_set(), 31u);
    if (IndirectCommandLowering(&b_, values).lower(name, table, icb_writes_)) {
        uses_buffer_va_table_ = meta_.uses_bindless = true;
        return true;
    }
    return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + ": unknown ICB operation or signature");
}
