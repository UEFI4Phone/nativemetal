// SPDX-License-Identifier: BSD-2-Clause-Patent
// Metal standard-library functions that Apple's front end leaves as air.* calls and that
// lower_call() did not know: inverse hyperbolics, frexp/ilogb/nextafter, wide and saturating
// integer multiplies, the remaining quad-scoped group functions, vote masks and sample positions.
// Included at the end of lower_call(), right before the "unsupported intrinsic" failure.
        {
            auto as_f32 = [&](nir_def *v) { return v->bit_size == 16u ? nir_f2f32(&b_, v) : v; };
            auto from_f32 = [&](nir_def *v, unsigned bs) { return bs == 16u ? nir_f2f16(&b_, v) : v; };
            auto ln = [&](nir_def *v) { return nir_fmul_imm(&b_, nir_flog2(&b_, v), 0.6931471805599453); };
            // 0.5*ln((1+s)/(1-s)) with an odd series near zero, where the logarithm loses all its bits.
            auto atanh_core = [&](nir_def *s) {
                nir_def *s2 = nir_fmul(&b_, s, s);
                nir_def *p = nir_imm_float(&b_, 1.0f / 11.0f);
                for (float c : {1.0f / 9.0f, 1.0f / 7.0f, 1.0f / 5.0f, 1.0f / 3.0f, 1.0f})
                    p = nir_fmad(&b_, p, s2, nir_imm_float(&b_, c));
                nir_def *one = nir_imm_float(&b_, 1.0f);
                nir_def *lg = nir_fmul_imm(&b_, ln(nir_fdiv(&b_, nir_fadd(&b_, one, s), nir_fsub(&b_, one, s))), 0.5);
                return nir_bcsel(&b_, nir_flt_imm(&b_, nir_fabs(&b_, s), 0.25f), nir_fmul(&b_, p, s), lg);
            };
            // ln(1+u), u >= 0
            auto log1p_pos = [&](nir_def *u) {
                nir_def *small = nir_fmul_imm(&b_, atanh_core(nir_fdiv(&b_, u, nir_fadd_imm(&b_, u, 2.0))), 2.0);
                return nir_bcsel(&b_, nir_flt_imm(&b_, u, 0.5f), small, ln(nir_fadd_imm(&b_, u, 1.0)));
            };
            if (starts_with(op, "air.atanh.") && a0()) {
                out.ssa = from_f32(atanh_core(as_f32(a0())), a0()->bit_size);
                return true;
            }
            if (starts_with(op, "air.asinh.") && a0()) {
                nir_def *x = as_f32(a0()), *ax = nir_fabs(&b_, x);
                nir_def *x2 = nir_fmul(&b_, x, x);
                nir_def *u = nir_fadd(&b_, ax, nir_fdiv(&b_, x2, nir_fadd_imm(&b_, nir_fsqrt(&b_, nir_fadd_imm(&b_, x2, 1.0)), 1.0)));
                nir_def *big = nir_fadd_imm(&b_, ln(ax), 0.6931471805599453);
                nir_def *r = nir_bcsel(&b_, nir_flt(&b_, nir_imm_float(&b_, 1e9f), ax), big, log1p_pos(u));
                nir_def *sign = nir_iand_imm(&b_, x, 0x80000000u);
                out.ssa = from_f32(nir_ior(&b_, nir_iand_imm(&b_, r, 0x7fffffffu), sign), a0()->bit_size);
                return true;
            }
            if (starts_with(op, "air.acosh.") && a0()) {
                nir_def *x = as_f32(a0());
                nir_def *t = nir_fadd_imm(&b_, x, -1.0);
                nir_def *u = nir_fadd(&b_, t, nir_fsqrt(&b_, nir_fmul(&b_, t, nir_fadd_imm(&b_, t, 2.0))));
                nir_def *big = nir_fadd_imm(&b_, ln(x), 0.6931471805599453);
                nir_def *r = nir_bcsel(&b_, nir_flt(&b_, nir_imm_float(&b_, 1e9f), x), big, log1p_pos(u));
                nir_def *nan = nir_imm_int(&b_, 0x7fc00000);
                out.ssa = from_f32(nir_bcsel(&b_, nir_flt_imm(&b_, x, 1.0f), nan, r), a0()->bit_size);
                return true;
            }
            if ((starts_with(op, "air.frexp.") || starts_with(op, "air.ilogb.")) && a0()) {
                nir_def *x = as_f32(a0());
                nir_def *ax = nir_iand_imm(&b_, x, 0x7fffffffu);
                // A half subnormal is a normal float; only a float subnormal needs the 2^25 step.
                nir_def *sub = nir_ult_imm(&b_, ax, 0x00800000u);
                nir_def *xn = nir_bcsel(&b_, sub, nir_fmul_imm(&b_, x, 33554432.0), x);
                nir_def *axn = nir_iand_imm(&b_, xn, 0x7fffffffu);
                nir_def *e = nir_iadd(&b_, nir_ushr_imm(&b_, axn, 23),
                                      nir_bcsel(&b_, sub, nir_imm_int(&b_, -126 - 25), nir_imm_int(&b_, -126)));
                nir_def *zero = nir_ieq_imm(&b_, axn, 0);
                nir_def *inf_nan = nir_uge_imm(&b_, ax, 0x7f800000u);
                if (starts_with(op, "air.ilogb.")) {
                    // FP_ILOGB0 = INT_MIN, FP_ILOGBNAN = INT_MAX, infinity = INT_MAX (metal_types)
                    out.ssa = nir_bcsel(&b_, zero, nir_imm_int(&b_, INT32_MIN),
                                        nir_bcsel(&b_, inf_nan, nir_imm_int(&b_, INT32_MAX), nir_iadd_imm(&b_, e, -1)));
                    return true;
                }
                nir_def *keep = nir_ior(&b_, zero, inf_nan);
                nir_def *m = nir_ior_imm(&b_, nir_iand_imm(&b_, xn, 0x807fffffu), 0x3f000000u);
                nir_def *frac = from_f32(nir_bcsel(&b_, keep, x, m), a0()->bit_size);
                nir_def *ex = nir_bcsel(&b_, keep, nir_imm_int(&b_, 0), e);
                if (args.size() >= 2 && args[1].is_ptr) {
                    AirVal ev;
                    ev.ssa = ex;
                    // Opaque pointers carry no pointee type; the exponent is int or intN like the value.
                    const auto &types = cur_mod_->types;
                    const auto is_i32 = [&](uint32_t t) {
                        return t < types.size() && types[t].kind == TypeKind::Integer && types[t].bit_width == 32u;
                    };
                    uint32_t tid = UINT32_MAX;
                    for (uint32_t t = 0; t < types.size() && tid == UINT32_MAX; ++t) {
                        if (ex->num_components == 1u ? is_i32(t)
                                                     : (types[t].kind == TypeKind::Vector && is_i32(types[t].elem_type) &&
                                                        types[t].count == ex->num_components)) {
                            tid = t;
                        }
                    }
                    if (tid == UINT32_MAX) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " exponent type not found");
                    ev.type_id = tid;
                    if (!lower_store(args[1].ptr, ev, 4)) return false;
                    out.ssa = frac;
                    return true;
                }
                if (inst.type_id < cur_mod_->types.size() && cur_mod_->types[inst.type_id].kind == TypeKind::Struct &&
                    cur_mod_->types[inst.type_id].fields.size() >= 2) {
                    AirVal f0, f1;
                    f0.type_id = cur_mod_->types[inst.type_id].fields[0]; f0.ssa = frac;
                    f1.type_id = cur_mod_->types[inst.type_id].fields[1]; f1.ssa = ex;
                    out.is_agg = true;
                    out.agg = {f0, f1};
                    return true;
                }
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " without an exponent destination");
            }
            if (starts_with(op, "air.nextafter.") && a0() && a1()) {
                // Walk the ordered integer image of the floats: sign-magnitude -> two's complement.
                nir_def *x = a0(), *y = a1();
                const unsigned bs = x->bit_size;
                const uint64_t sign_bit = uint64_t(1) << (bs - 1u);
                nir_def *mn = nir_imm_intN_t(&b_, sign_bit, bs);
                auto order = [&](nir_def *v) {
                    return nir_bcsel(&b_, nir_ilt_imm(&b_, v, 0), nir_isub(&b_, mn, v), v);
                };
                nir_def *kx = order(x), *ky = order(y);
                nir_def *k = nir_bcsel(&b_, nir_ilt(&b_, kx, ky), nir_iadd_imm(&b_, kx, 1), nir_iadd_imm(&b_, kx, -1));
                nir_def *back = nir_bcsel(&b_, nir_ilt_imm(&b_, k, 0), nir_isub(&b_, mn, k), k);
                nir_def *r = nir_bcsel(&b_, nir_ieq(&b_, kx, ky), y, back);
                nir_def *x_nan = nir_fneu(&b_, x, x), *y_nan = nir_fneu(&b_, y, y);
                out.ssa = nir_bcsel(&b_, x_nan, x, nir_bcsel(&b_, y_nan, y, r));
                return true;
            }

            // Integer: 2N-bit products
            const bool is_s = contains(op, ".s.");
            auto umul_hi64 = [&](nir_def *a, nir_def *b, nir_def *&lo_out) {
                nir_def *al = nir_unpack_64_2x32_split_x(&b_, a), *ah = nir_unpack_64_2x32_split_y(&b_, a);
                nir_def *bl = nir_unpack_64_2x32_split_x(&b_, b), *bh = nir_unpack_64_2x32_split_y(&b_, b);
                auto wide = [&](nir_def *p, nir_def *q) {
                    return nir_pack_64_2x32_split(&b_, nir_imul(&b_, p, q), nir_umul_high(&b_, p, q));
                };
                auto lo32 = [&](nir_def *v) { return nir_u2u64(&b_, nir_unpack_64_2x32_split_x(&b_, v)); };
                auto hi32 = [&](nir_def *v) { return nir_u2u64(&b_, nir_unpack_64_2x32_split_y(&b_, v)); };
                nir_def *p0 = wide(al, bl), *p1 = wide(al, bh), *p2 = wide(ah, bl), *p3 = wide(ah, bh);
                nir_def *mid = nir_iadd(&b_, hi32(p0), nir_iadd(&b_, lo32(p1), lo32(p2)));
                lo_out = nir_pack_64_2x32_split(&b_, nir_unpack_64_2x32_split_x(&b_, p0),
                                                nir_unpack_64_2x32_split_x(&b_, mid));
                return nir_iadd(&b_, p3, nir_iadd(&b_, hi32(p1), nir_iadd(&b_, hi32(p2), hi32(mid))));
            };
            auto mul_hi = [&](nir_def *a, nir_def *b, nir_def *&lo_out) -> nir_def * {
                const unsigned bs = a->bit_size;
                if (bs == 64u) {
                    nir_def *hi = umul_hi64(a, b, lo_out);
                    if (!is_s) return hi;
                    nir_def *z = nir_imm_int64(&b_, 0);
                    hi = nir_isub(&b_, hi, nir_bcsel(&b_, nir_ilt_imm(&b_, a, 0), b, z));
                    return nir_isub(&b_, hi, nir_bcsel(&b_, nir_ilt_imm(&b_, b, 0), a, z));
                }
                lo_out = nir_imul(&b_, a, b);
                if (bs == 32u) return is_s ? nir_imul_high(&b_, a, b) : nir_umul_high(&b_, a, b);
                nir_def *p = is_s ? nir_imul(&b_, nir_i2i32(&b_, a), nir_i2i32(&b_, b))
                                  : nir_imul(&b_, nir_u2u32(&b_, a), nir_u2u32(&b_, b));
                return nir_u2uN(&b_, nir_ushr_imm(&b_, p, static_cast<int>(bs)), bs);
            };
            if (starts_with(op, "air.mul_hi.") && a0() && a1()) {
                nir_def *lo = nullptr;
                out.ssa = mul_hi(a0(), a1(), lo);
                return true;
            }
            if (starts_with(op, "air.mad_hi.") && a0() && a1() && a2()) {
                nir_def *lo = nullptr;
                out.ssa = nir_iadd(&b_, mul_hi(a0(), a1(), lo), a2());
                return true;
            }
            if (starts_with(op, "air.mad_sat.") && a0() && a1() && a2()) {
                nir_def *a = a0(), *b = a1(), *c = a2();
                const unsigned bs = a->bit_size;
                const uint64_t umax = bs == 64u ? ~uint64_t(0) : (uint64_t(1) << bs) - 1u;
                const uint64_t smax = umax >> 1u;
                if (bs == 64u) {
                    nir_def *lo = nullptr, *hi = mul_hi(a, b, lo);
                    nir_def *sum = nir_iadd(&b_, lo, c);
                    nir_def *carry = nir_ult(&b_, sum, lo);
                    if (!is_s) {
                        nir_def *ovf = nir_ior(&b_, nir_ine_imm(&b_, hi, 0), carry);
                        out.ssa = nir_bcsel(&b_, ovf, nir_imm_int64(&b_, -1), sum);
                        return true;
                    }
                    nir_def *top = nir_iadd(&b_, nir_iadd(&b_, hi, nir_ishr_imm(&b_, c, 63)), nir_b2i64(&b_, carry));
                    nir_def *fits = nir_ieq(&b_, top, nir_ishr_imm(&b_, sum, 63));
                    nir_def *sat = nir_bcsel(&b_, nir_ilt_imm(&b_, top, 0), nir_imm_int64(&b_, INT64_MIN),
                                             nir_imm_int64(&b_, INT64_MAX));
                    out.ssa = nir_bcsel(&b_, fits, sum, sat);
                    return true;
                }
                const unsigned wbs = bs * 2u < 32u ? 32u : bs * 2u;
                auto widen = [&](nir_def *v) { return is_s ? nir_i2iN(&b_, v, wbs) : nir_u2uN(&b_, v, wbs); };
                nir_def *p = nullptr;
                if (bs == 32u) {
                    nir_def *lo = nullptr, *hi = mul_hi(a, b, lo);
                    p = nir_pack_64_2x32_split(&b_, lo, hi);
                } else {
                    p = nir_imul(&b_, widen(a), widen(b));
                }
                p = nir_iadd(&b_, p, widen(c));
                p = is_s ? nir_imin(&b_, nir_imax(&b_, p, nir_imm_intN_t(&b_, ~smax, wbs)), nir_imm_intN_t(&b_, smax, wbs))
                         : nir_umin(&b_, p, nir_imm_intN_t(&b_, umax, wbs));
                out.ssa = nir_u2uN(&b_, p, bs);
                return true;
            }

            // Quad-scoped group functions. Clustered reductions only see the active lanes of a quad, so
            // everything is derived from them instead of reading lanes that may be switched off.
            if (starts_with(op, "air.quad_")) {
                auto quad_lane = [&]() { return nir_iand_imm(&b_, nir_load_subgroup_invocation(&b_), 3); };
                auto quad_reduce = [&](nir_def *v, nir_op rop) {
                    struct _nir_reduce_indices ri{};
                    ri.reduction_op = static_cast<unsigned>(rop);
                    ri.cluster_size = 4u;
                    return _nir_build_reduce(&b_, v, ri);
                };
                auto quad_mask = [&](nir_def *cond) {
                    nir_def *bit = nir_ishl(&b_, nir_imm_int(&b_, 1), quad_lane());
                    if (cond) {
                        if (cond->bit_size != 1u) cond = nir_ine_imm(&b_, cond, 0);
                        bit = nir_bcsel(&b_, cond, bit, nir_imm_int(&b_, 0));
                    }
                    return quad_reduce(bit, nir_op_ior);
                };
                if (op == "air.quad_is_helper_thread") {
                    nir_def *h = (entry_.stage == AirStage::Fragment) ? nir_is_helper_invocation(&b_, 1)
                                                                      : nir_imm_false(&b_);
                    out.ssa = cast_sysval_to_type(nir_b2i32(&b_, h), inst.type_id);
                    return true;
                }
                if (starts_with(op, "air.quad_vote_all") && a0()) {
                    out.ssa = cast_sysval_to_type(
                        nir_b2i32(&b_, nir_ieq_imm(&b_, nir_iand_imm(&b_, nir_u2u32(&b_, a0()), 15), 15)), inst.type_id);
                    return true;
                }
                if (starts_with(op, "air.quad_vote_any") && a0()) {
                    out.ssa = cast_sysval_to_type(
                        nir_b2i32(&b_, nir_ine_imm(&b_, nir_iand_imm(&b_, nir_u2u32(&b_, a0()), 15), 0)), inst.type_id);
                    return true;
                }
                meta_.uses_subgroups = true;
                if (op == "air.quad_is_first") {
                    nir_def *first = nir_find_lsb(&b_, quad_mask(nullptr));
                    out.ssa = cast_sysval_to_type(nir_b2i32(&b_, nir_ieq(&b_, first, quad_lane())), inst.type_id);
                    return true;
                }
                if (starts_with(op, "air.quad_ballot") && a0()) {
                    out.ssa = cast_sysval_to_type(quad_mask(a0()), inst.type_id);
                    return true;
                }
                if (starts_with(op, "air.quad_active_threads_mask")) {
                    out.ssa = cast_sysval_to_type(quad_mask(nullptr), inst.type_id);
                    return true;
                }
                if (op == "air.quad_all" && a0()) {
                    nir_def *no = (a0()->bit_size == 1u) ? nir_inot(&b_, a0()) : nir_ieq_imm(&b_, a0(), 0);
                    out.ssa = cast_sysval_to_type(nir_b2i32(&b_, nir_ieq_imm(&b_, quad_mask(no), 0)), inst.type_id);
                    return true;
                }
                if (op == "air.quad_any" && a0()) {
                    out.ssa = cast_sysval_to_type(nir_b2i32(&b_, nir_ine_imm(&b_, quad_mask(a0()), 0)), inst.type_id);
                    return true;
                }
                if (starts_with(op, "air.quad_broadcast_first.") && a0()) {
                    nir_def *first = nir_find_lsb(&b_, quad_mask(nullptr));
                    nir_def *lane = nir_ior(&b_, nir_iand_imm(&b_, nir_load_subgroup_invocation(&b_), ~3), first);
                    out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_shuffle(&b_, c, lane); });
                    return true;
                }
                if ((starts_with(op, "air.quad_shuffle_rotate_down.") || starts_with(op, "air.quad_shuffle_rotate_up.")) &&
                    a0() && a1()) {
                    const bool down = starts_with(op, "air.quad_shuffle_rotate_down.");
                    nir_def *inv = nir_load_subgroup_invocation(&b_), *d = as_u32(a1());
                    nir_def *t = nir_iand_imm(&b_, down ? nir_iadd(&b_, inv, d) : nir_isub(&b_, inv, d), 3);
                    nir_def *lane = nir_ior(&b_, nir_iand_imm(&b_, inv, ~3), t);
                    out.ssa = apply_per_comp(a0(), [&](nir_def *c) { return _nir_build_shuffle(&b_, c, lane); });
                    return true;
                }
                if (starts_with(op, "air.quad_prefix_") && a0()) {
                    const bool incl = contains(op, "_inclusive_"), prod = contains(op, "_product.");
                    const bool fp = contains(op, "f32") || contains(op, "f16");
                    const nir_op rop = prod ? (fp ? nir_op_fmul : nir_op_imul) : (fp ? nir_op_fadd : nir_op_iadd);
                    nir_def *lane = quad_lane();
                    out.ssa = apply_per_comp(a0(), [&](nir_def *c) {
                        const unsigned bs = c->bit_size;
                        nir_def *ident = fp ? nir_imm_floatN_t(&b_, prod ? 1.0 : 0.0, bs)
                                            : nir_imm_intN_t(&b_, prod ? 1 : 0, bs);
                        nir_def *r = ident;
                        for (int k = 1; k < 4; ++k) {
                            nir_def *part = quad_reduce(nir_bcsel(&b_, nir_ult_imm(&b_, lane, static_cast<uint64_t>(k)), c, ident), rop);
                            r = nir_bcsel(&b_, nir_ieq_imm(&b_, lane, k), part, r);
                        }
                        return incl ? nir_build_alu2(&b_, rop, r, c) : r;
                    });
                    return true;
                }
            }
            // simd_vote masks: all()/any() of a 64-bit lane mask, over the lanes this simdgroup can have.
            if ((starts_with(op, "air.simd_vote_all") || starts_with(op, "air.simd_vote_any")) && a0()) {
                if (simd32()) {
                    // Ballots are zero-extended to i64. Only the low 32 bits
                    // denote lanes; comparing against the wave size breaks all().
                    meta_.uses_subgroups = true;
                    nir_def *bits = nir_u2u32(&b_, a0());
                    nir_def *hit =
                        starts_with(op, "air.simd_vote_all") ? nir_ieq_imm(&b_, bits, -1) : nir_ine_imm(&b_, bits, 0);
                    out.ssa = cast_sysval_to_type(nir_b2i32(&b_, hit), inst.type_id);
                    return true;
                }
                nir_def *v = nir_u2u64(&b_, a0());
                nir_def *hit = nullptr;
                if (starts_with(op, "air.simd_vote_all")) {
                    meta_.uses_subgroups = true;
                    // full = size >= 64 ? ~0 : (1 << size) - 1
                    nir_def *sz = nir_load_subgroup_size(&b_);
                    nir_def *full = nir_bcsel(&b_, nir_uge_imm(&b_, sz, 64), nir_imm_int64(&b_, -1),
                                              nir_iadd_imm(&b_, nir_ishl(&b_, nir_imm_int64(&b_, 1), sz), -1));
                    hit = nir_ieq(&b_, nir_iand(&b_, v, full), full);
                } else {
                    hit = nir_ine_imm(&b_, v, 0);
                }
                out.ssa = cast_sysval_to_type(nir_b2i32(&b_, hit), inst.type_id);
                return true;
            }
            if (starts_with(op, "air.get_sample_position.") && a0()) {
                if (entry_.stage != AirStage::Fragment) {
                    return fail(NM_AIR_ERR_UNSUPPORTED_STAGE, op + " is only valid in fragment shaders");
                }
                out.ssa = opts_.single_sample ? nir_imm_vec2(&b_, 0.5f, 0.5f)
                                              : nir_load_sample_pos_from_id(&b_, 32, as_u32(a0()));
                return true;
            }
        }
