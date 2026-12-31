// SPDX-License-Identifier: BSD-2-Clause-Patent
// int32 -> float32 -> bfloat16 can round twice (0x40400001 is
// just above a BF16 midpoint). Normalize first and keep all 24
// discarded bits through round-to-nearest-even. INT_MIN is handled
// as an unsigned magnitude. Addition naturally carries into exponent.
nir_def *int32_to_bf16(nir_def *x, bool is_signed) {
    nir_def *mag = is_signed ? nir_iabs(&b_, x) : x;
    nir_def *msb = nir_ufind_msb(&b_, nir_ior_imm(&b_, mag, 1));
    nir_def *shift = nir_isub(&b_, nir_imm_int(&b_, 31), msb);
    nir_def *norm = nir_ishl(&b_, mag, shift);
    nir_def *sig = nir_ushr_imm(&b_, norm, 24);
    nir_def *tail = nir_iand_imm(&b_, norm, 0xffffff);
    nir_def *carry = nir_uge_imm(&b_, nir_iadd(&b_, tail, nir_iand_imm(&b_, sig, 1)), 0x800001);
    nir_def *exp = nir_ishl_imm(&b_, nir_iadd_imm(&b_, msb, 126), 7);
    nir_def *bits = nir_iadd(&b_, exp, nir_iadd(&b_, sig, nir_b2i32(&b_, carry)));
    if (is_signed) bits = nir_ior(&b_, bits, nir_iand_imm(&b_, nir_ushr_imm(&b_, x, 16), 0x8000));
    return nir_u2u16(&b_, nir_bcsel(&b_, nir_ieq_imm(&b_, mag, 0), nir_imm_int(&b_, 0), bits));
}

// MTLCompiler emits scalar FPTrunc/FPExt but uses air.convert for
// bfloat2/3/4. BF16 is a 16-bit bit pattern in NIR, NOT an FP16 value.
// Match the full overload against AIR types before reusing the typed
// cast path; integer signedness is only present in the intrinsic name.
bool lower_bf16_convert(const std::string &name, const AirInst &inst, const std::vector<AirVal> &args, AirVal &out) {
    auto invalid = [&] { return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "unsupported BF16 conversion: " + name); };
    if (args.size() != 1 || !args[0].ssa || args[0].is_ptr) return invalid();
    const AirVal &src = args[0];
    const bool to_bf = is_bf16_type(inst.type_id);
    if (to_bf == is_bf16_type(src.type_id)) return invalid();
    auto scalar = [&](uint32_t tid, uint32_t &lanes) -> const AirType * {
        if (tid >= cur_mod_->types.size()) return nullptr;
        const auto &t = cur_mod_->types[tid];
        lanes = 1;
        if (t.kind != TypeKind::Vector) return &t;
        if (t.count < 2 || t.count > 4 || t.elem_type >= cur_mod_->types.size()) return nullptr;
        lanes = static_cast<uint32_t>(t.count);
        return &cur_mod_->types[t.elem_type];
    };
    uint32_t sn = 0, dn = 0;
    const AirType *s = scalar(src.type_id, sn);
    const AirType *d = scalar(inst.type_id, dn);
    if (!s || !d || sn != dn || sn != src.ssa->num_components || (to_bf ? d : s)->kind != TypeKind::BFloat16 ||
        src.ssa->bit_size != nir_bit_size_for_scalar(*s))
        return invalid();

    const auto &other = *(to_bf ? s : d);
    const std::string shape = sn == 1 ? "" : "v" + std::to_string(sn);
    const std::string bf = "f." + shape + "bf16";
    auto matches = [&](const std::string &ty) {
        return name == "air.convert." + (to_bf ? bf + "." + ty : ty + "." + bf);
    };
    if (other.kind == TypeKind::Float || other.kind == TypeKind::Half) {
        if (!matches("f." + shape + (other.kind == TypeKind::Half ? "f16" : "f32"))) return invalid();
        if (!to_bf) return lower_cast_val(src, inst.type_id, 8u, out);
        // Apple M1 Pro canonicalizes vector NaNs to sign|0x7fff.
        nir_def *f = src.ssa->bit_size == 32 ? src.ssa : nir_f2f32(&b_, src.ssa);
        nir_def *abs = nir_iand_imm(&b_, f, 0x7fffffff);
        nir_def *nan = nir_uge_imm(&b_, abs, 0x7f800001);
        nir_def *hi = nir_ushr_imm(&b_, f, 16);
        nir_def *rounded = nir_iadd(&b_, nir_iadd_imm(&b_, f, 0x7fff), nir_iand_imm(&b_, hi, 1));
        out.ssa = nir_u2u16(&b_, nir_bcsel(&b_, nan, nir_ior_imm(&b_, hi, 0x7fff), nir_ushr_imm(&b_, rounded, 16)));
        return true;
    }
    if (other.kind == TypeKind::Integer && (other.bit_width == 8 || other.bit_width == 16 || other.bit_width == 32)) {
        const std::string bits = shape + "i" + std::to_string(other.bit_width);
        const bool sign = matches("s." + bits);
        if (!sign && !matches("u." + bits)) return invalid();
        if (to_bf && other.bit_width == 32) {
            out.ssa = int32_to_bf16(src.ssa, sign);
            return true;
        }
        return lower_cast_val(src, inst.type_id, (to_bf ? 5u : 3u) + unsigned(sign), out);
    }
    return invalid();
}
