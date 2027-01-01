// SPDX-License-Identifier: BSD-2-Clause-Patent
// f2f32(i2f16(x)) cannot contract to i2f32(x): the explicit half
// intermediate may have already rounded or overflowed.
nir_def *extend_float(nir_def *value, unsigned bits) {
    if (value->bit_size == 16 && bits == 32) {
        auto *parent = nir_def_instr(value);
        if (parent->type == nir_instr_type_alu) {
            auto op = nir_instr_as_alu(parent)->op;
            if (op == nir_op_i2f16 || op == nir_op_u2f16) {
                const auto saved = b_.fp_math_ctrl;
                b_.fp_math_ctrl |= nir_fp_no_transform;
                auto *result = nir_f2f32(&b_, value);
                b_.fp_math_ctrl = saved;
                return result;
            }
        }
    }
    return nir_f2fN(&b_, value, bits);
}
