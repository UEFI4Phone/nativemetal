// SPDX-License-Identifier: BSD-2-Clause-Patent
// [[stage_in]] that the vertex fetch hardware does not read: compute kernels (MTLStageInputOutputDescriptor)
// and post-tessellation vertex functions. The layout arrives as function constants NM_AIR_FC_FETCH_*; the
// attributes are read from the encoder's buffers like any other buffer argument.
// Post-tessellation functions run as plain vertex shaders over the points NMTessellate.metal wrote, see
// NmAirFetchSetup in air_to_nir_cabi.h.
// Included inside AirLowering in air_to_nir.cpp.

    std::vector<AirArgMeta> patch_control_points_;  // fields of the struct a control point call returns

    template <typename T> bool fetch_constant(uint32_t index, T &out) const {
        static_assert(sizeof(T) <= sizeof(FuncConstBinding::data));
        const auto it = opts_.func_constants.find(index);
        if (it == opts_.func_constants.end() || it->second.size != sizeof(T)) return false;
        std::memcpy(&out, it->second.data, sizeof(T));
        return true;
    }

    static bool is_fetched_arg(AirArgKind k) {
        return k == AirArgKind::StageFetch || k == AirArgKind::PatchControlPoints;
    }

    // Before any slot is handed out: the buffers of fetched attributes keep their own.
    void reserve_fetch_slots() {
        NmAirFetchSetup setup{};
        if (!fetch_constant(NM_AIR_FC_FETCH_SETUP, setup)) return;
        for (uint32_t s : {setup.index_buffer, setup.point_buffer, setup.region_buffer}) {
            if (s < 31u) mark_compact_slot_used(s);
        }
        for (uint32_t i = 0; i < 31u; ++i) {
            NmAirFetchAttribute a{};
            if (fetch_constant(NM_AIR_FC_FETCH_ATTRIBUTE + i, a)) mark_compact_slot_used(a.buffer);
        }
    }

    // `count` words at byte offset `off`, which is a multiple of four.
    nir_def *fetch_words(uint32_t buffer, nir_def *off, uint32_t count) {
        AirArgMeta arg;
        arg.kind = AirArgKind::Buffer;
        arg.location_index = buffer;
        arg.address_space = 1u;
        arg.access = NM_AIR_ACCESS_READ;
        arg.type_size = arg.type_align = 4u;
        if (!opts_.bindless) {
            b_.shader->info.num_ssbos = std::max(b_.shader->info.num_ssbos, static_cast<uint8_t>(buffer + 1));
        }
        record_binding(NM_AIR_BIND_BUFFER_DEVICE, arg, buffer);
        struct _nir_load_ssbo_indices idx{};
        idx.access = static_cast<enum gl_access_qualifier>(
            ACCESS_NON_WRITEABLE | (module_has_device_writes_ ? 0 : ACCESS_CAN_REORDER));
        idx.align_mul = 4u;
        nir_def *buf = opts_.bindless ? make_bindless_handle(stage_desc_set(), buffer)
                                      : nir_imm_int(&b_, static_cast<int>(buffer));
        return _nir_build_load_ssbo(&b_, count, 32, buf, off, idx);
    }

    struct FetchFormat {
        uint8_t comps, bits;
        char kind;  // u, i: integers; U, I: normalized; f: float; others: packed
    };
    static FetchFormat fetch_format(uint32_t f) {  // MTLVertexFormat and MTLAttributeFormat
        static constexpr char kinds8_16[] = {'u', 'i', 'U', 'I'};
        if (f >= 1u && f <= 12u) return {static_cast<uint8_t>(2u + (f - 1u) % 3u), 8u, kinds8_16[(f - 1u) / 3u]};
        if (f >= 13u && f <= 24u) return {static_cast<uint8_t>(2u + (f - 13u) % 3u), 16u, kinds8_16[(f - 13u) / 3u]};
        if (f >= 25u && f <= 27u) return {static_cast<uint8_t>(f - 23u), 16u, 'f'};
        if (f >= 28u && f <= 31u) return {static_cast<uint8_t>(f - 27u), 32u, 'f'};
        if (f >= 32u && f <= 35u) return {static_cast<uint8_t>(f - 31u), 32u, 'i'};
        if (f >= 36u && f <= 39u) return {static_cast<uint8_t>(f - 35u), 32u, 'u'};
        if (f == 40u || f == 41u) return {4u, 10u, f == 40u ? 'I' : 'U'};
        if (f == 42u) return {4u, 8u, 'B'};
        if (f >= 45u && f <= 48u) return {1u, 8u, kinds8_16[f - 45u]};
        if (f >= 49u && f <= 52u) return {1u, 16u, kinds8_16[f - 49u]};
        if (f == 53u) return {1u, 16u, 'f'};
        if (f == 54u) return {3u, 11u, 'R'};
        if (f == 55u) return {3u, 9u, 'E'};
        return {0u, 0u, 0};
    }

    // An unsigned float with 5 exponent bits, as in RG11B10.
    nir_def *fetch_small_float(nir_def *w, uint32_t shift, uint32_t mantissa) {
        nir_def *h = nir_ishl_imm(&b_, nir_ubitfield_extract_imm(&b_, w, shift, mantissa + 5u), 10u - mantissa);
        return nir_f2f32(&b_, nir_u2u16(&b_, h));
    }

    // The attribute's four components as 32-bit values; missing ones are 0, 0, 0, 1.
    bool fetch_decode(const FetchFormat &f, nir_def *const *w, nir_def **out, bool &is_float) {
        is_float = !(f.kind == 'u' || f.kind == 'i');
        for (uint32_t c = 0; c < 4u; ++c) {
            out[c] = is_float ? nir_imm_float(&b_, c == 3u ? 1.0f : 0.0f) : nir_imm_int(&b_, c == 3u ? 1 : 0);
        }
        if (f.kind == 'R') {
            out[0] = fetch_small_float(w[0], 0u, 6u);
            out[1] = fetch_small_float(w[0], 11u, 6u);
            out[2] = fetch_small_float(w[0], 22u, 5u);
            return true;
        }
        if (f.kind == 'E') {
            // 2^(e - 15 - 9), built as a float
            nir_def *e = nir_ubitfield_extract_imm(&b_, w[0], 27u, 5u);
            nir_def *scale = nir_ishl_imm(&b_, nir_iadd_imm(&b_, e, 127 - 24), 23u);
            for (uint32_t c = 0; c < 3u; ++c) {
                out[c] = nir_fmul(&b_, nir_u2f32(&b_, nir_ubitfield_extract_imm(&b_, w[0], 9u * c, 9u)), scale);
            }
            return true;
        }
        for (uint32_t c = 0; c < f.comps; ++c) {
            uint32_t bits = f.bits, bit = c * f.bits;
            if (f.bits == 10u && c == 3u) bits = 2u;
            nir_def *word = w[bit / 32u];
            const uint32_t dst = f.kind == 'B' && c < 3u ? 2u - c : c;
            const bool sign = f.kind == 'i' || f.kind == 'I';
            nir_def *v = bits == 32u ? word
                         : sign      ? nir_ibitfield_extract_imm(&b_, word, bit % 32u, bits)
                                     : nir_ubitfield_extract_imm(&b_, word, bit % 32u, bits);
            switch (f.kind) {
                case 'f':
                    if (bits == 16u) v = nir_f2f32(&b_, nir_u2u16(&b_, v));
                    break;
                case 'U':
                case 'B':
                    v = nir_fmul_imm(&b_, nir_u2f32(&b_, v), 1.0 / static_cast<double>((1u << bits) - 1u));
                    break;
                case 'I':
                    v = nir_fmax(&b_, nir_fmul_imm(&b_, nir_i2f32(&b_, v), 1.0 / static_cast<double>((1u << (bits - 1u)) - 1u)),
                                 nir_imm_float(&b_, -1.0f));
                    break;
                default: break;
            }
            out[dst] = v;
        }
        return true;
    }

    // What the prepass wrote: a header of four words (control points per patch, base instance, whether a
    // control point index buffer is bound, what to add to its index), then u, v, patch id and instance id for each point.
    nir_def *patch_header(uint32_t word) {
        NmAirFetchSetup setup{};
        if (!fetch_constant(NM_AIR_FC_FETCH_SETUP, setup) || setup.point_buffer >= 31u) return nullptr;
        return nir_channel(&b_, fetch_words(setup.point_buffer, nir_imm_int(&b_, 0), 4u), word);
    }
    nir_def *patch_point(uint32_t word) {
        NmAirFetchSetup setup{};
        if (!fetch_constant(NM_AIR_FC_FETCH_SETUP, setup) || setup.point_buffer >= 31u) return nullptr;
        nir_def *off = nir_iadd_imm(&b_, nir_ishl_imm(&b_, nir_load_vertex_id(&b_), 4u), 16);
        return nir_channel(&b_, fetch_words(setup.point_buffer, off, 4u), word);
    }
    bool is_patch_function() const {
        NmAirFetchSetup setup{};
        return entry_.stage == AirStage::Vertex && fetch_constant(NM_AIR_FC_FETCH_SETUP, setup) && setup.point_buffer < 31u;
    }

    // One attribute as a value of AIR type `tid`. `control_point` is the index inside the patch.
    bool fetch_attribute(uint32_t location, uint32_t tid, nir_def *control_point, AirVal &av) {
        av.type_id = tid;
        NmAirFetchAttribute a{};
        NmAirFetchSetup setup{};
        const FetchFormat f = fetch_constant(NM_AIR_FC_FETCH_ATTRIBUTE + location, a) &&
                                      fetch_constant(NM_AIR_FC_FETCH_SETUP, setup)
                                  ? fetch_format(a.format)
                                  : FetchFormat{0u, 0u, 0};
        if (!f.comps || a.buffer >= 31u) {
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        "stage_in attribute " + std::to_string(location) + " has no layout or an unknown format");
        }
        const auto indexed = [&](nir_def *i, uint32_t slot) -> nir_def * {  // 16 or 32-bit index buffer
            if (setup.index_type == 2u) return nir_channel(&b_, fetch_words(slot, nir_ishl_imm(&b_, i, 2u), 1u), 0);
            nir_def *w = nir_channel(&b_, fetch_words(slot, nir_iand_imm(&b_, nir_ishl_imm(&b_, i, 1u), ~3ull), 1u), 0);
            return nir_ubitfield_extract(&b_, w, nir_ishl_imm(&b_, nir_iand_imm(&b_, i, 1u), 4u), nir_imm_int(&b_, 16));
        };
        const auto divided = [&](nir_def *i) { return a.step_rate > 1u ? nir_udiv_imm(&b_, i, a.step_rate) : i; };
        nir_def *index = nullptr;
        switch (a.step) {  // MTLStepFunction
            case 0: index = nir_imm_int(&b_, 0); break;
            case 2:
                if (nir_def *base = patch_header(1u)) {
                    index = nir_iadd(&b_, base, divided(nir_isub(&b_, patch_point(3u), base)));
                }
                break;
            case 3: index = patch_point(2u); break;
            case 4:
                if (nir_def *n = control_point ? patch_header(0u) : nullptr) {
                    index = nir_iadd(&b_, nir_imul(&b_, patch_point(2u), n), control_point);
                    if (setup.index_type && setup.index_buffer < 31u) {
                        nir_def *at = nir_iadd(&b_, index, patch_header(3u));
                        index = nir_bcsel(&b_, nir_ine_imm(&b_, patch_header(2u), 0), indexed(at, setup.index_buffer), index);
                    }
                }
                break;
            case 5: case 6: case 7: case 8:
                if (entry_.stage == AirStage::Compute) {
                    const unsigned c = a.step == 6u || a.step == 8u ? 1u : 0u;
                    index = divided(nir_iadd(&b_, nir_imul(&b_, nir_channel(&b_, nir_load_workgroup_id(&b_), c),
                                                           nir_channel(&b_, nir_load_workgroup_size(&b_), c)),
                                             nir_channel(&b_, nir_load_local_invocation_id(&b_), c)));
                    if (a.step >= 7u) index = setup.index_type && setup.index_buffer < 31u ? indexed(index, setup.index_buffer) : nullptr;
                    // As Apple's GPUs do it: the origin moves neither the step rate nor the index buffer.
                    if (index && setup.region_buffer < 31u) index = nir_iadd(&b_, index, nir_channel(&b_, fetch_region(0u), c));
                }
                break;
            default: break;
        }
        if (!index) {
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                        "stage_in attribute " + std::to_string(location) + ": step function " + std::to_string(a.step) + " does not fit");
        }
        nir_def *off = nir_iadd_imm(&b_, nir_imul_imm(&b_, index, a.stride), a.offset);
        const uint32_t bytes = f.bits == 10u || f.kind == 'R' || f.kind == 'E' ? 4u : f.comps * f.bits / 8u;
        const uint32_t words = (bytes + 3u) / 4u;
        nir_def *w[4] = {};
        if (((a.stride | a.offset) & 3u) == 0u) {
            nir_def *v = fetch_words(a.buffer, off, words);
            for (uint32_t i = 0; i < words; ++i) w[i] = nir_channel(&b_, v, i);
        } else {
            nir_def *at = nir_iand_imm(&b_, off, ~3ull), *shift = nir_ishl_imm(&b_, nir_iand_imm(&b_, off, 3u), 3u);
            nir_def *lo = nir_channel(&b_, fetch_words(a.buffer, at, 1u), 0);
            for (uint32_t i = 0; i < words; ++i) {
                nir_def *hi = nir_channel(&b_, fetch_words(a.buffer, nir_iadd_imm(&b_, at, 4u * (i + 1u)), 1u), 0);
                // hi << (32 - shift) without the undefined shift by 32
                w[i] = nir_ior(&b_, nir_ushr(&b_, lo, shift),
                               nir_ishl(&b_, nir_ishl_imm(&b_, hi, 1u), nir_isub_imm(&b_, 31, shift)));
                lo = hi;
            }
        }
        nir_def *c[4];
        bool from_float = false;
        if (!fetch_decode(f, w, c, from_float)) return false;
        uint32_t nc = 1, bs = 32;
        bool fp = false;
        get_vec_info(tid, nc, bs, fp);
        if (nc > 4u) return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "stage_in attribute type");
        nir_def *v = nir_vec(&b_, c, nc);
        if (fp && !from_float) v = f.kind == 'i' ? nir_i2f32(&b_, v) : nir_u2f32(&b_, v);
        if (!fp && from_float) v = nir_f2i32(&b_, v);
        if (fp && bs == 16u) v = nir_f2f16(&b_, v);
        if (!fp && bs == 1u) v = nir_ine_imm(&b_, v, 0);
        else if (!fp && bs != 32u) v = f.kind == 'i' ? nir_i2iN(&b_, v, bs) : nir_u2uN(&b_, v, bs);
        av.ssa = v;
        return true;
    }

    // stage_in arguments that need the fetch, after all other arguments are bound.
    bool bind_fetched_arg(const AirArgMeta &arg, uint32_t tid, AirVal &av) {
        NmAirFetchSetup setup{};
        if (!fetch_constant(NM_AIR_FC_FETCH_SETUP, setup)) {
            // The status a function has whose missing parts only the pipeline descriptor brings.
            return fail(NM_AIR_ERR_MISSING_LINKED_FUNCTION, "stage_in needs the pipeline's stage input or vertex descriptor");
        }
        if (arg.unused) {
            av = make_zero_val(tid);
            return true;
        }
        if (arg.kind == AirArgKind::PatchControlPoints) {
            // An opaque handle; the call below knows the entry's control points.
            if (arg.control_points) patch_control_points_ = *arg.control_points;
            av = AirVal{};
            av.type_id = tid;
            av.is_ptr = true;
            av.ptr.kind = PtrKind::Invalid;
            av.ptr.byte_offset = nir_imm_int(&b_, 0);
            return true;
        }
        return fetch_attribute(arg.location_index, tid, nullptr, av);
    }

    // { attributes } = f.MTL_CONTROL_POINT_FN(index, handle)
    bool lower_control_point_call(const std::vector<AirVal> &args, uint32_t ret_tid, AirVal &out) {
        if (args.empty() || !args[0].ssa || ret_tid >= cur_mod_->types.size()) {
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "malformed control point call");
        }
        nir_def *cp = as_u32(args[0].ssa);
        const AirType &t = cur_mod_->types[ret_tid];
        if (t.kind != TypeKind::Struct) {
            return patch_control_points_.size() == 1u
                       ? fetch_attribute(patch_control_points_[0].location_index, ret_tid, cp, out)
                       : fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "control point call returns no struct");
        }
        if (t.fields.size() != patch_control_points_.size()) {
            return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "control point fields do not match their metadata");
        }
        out = AirVal{};
        out.type_id = ret_tid;
        out.is_agg = true;
        const std::vector<uint32_t> fields(t.fields.begin(), t.fields.end());
        for (size_t i = 0; i < fields.size(); ++i) {
            AirVal v;
            if (patch_control_points_[i].unused) v = make_zero_val(fields[i]);
            else if (!fetch_attribute(patch_control_points_[i].location_index, fields[i], cp, v)) return false;
            out.agg.push_back(std::move(v));
        }
        return true;
    }

    // Origin (0) or size (1) of setStageInRegion:, zero without one.
    nir_def *fetch_region(uint32_t which) {
        NmAirFetchSetup setup{};
        if (!fetch_constant(NM_AIR_FC_FETCH_SETUP, setup) || setup.region_buffer >= 31u) return nir_imm_zero(&b_, 3, 32);
        return fetch_words(setup.region_buffer, nir_imm_int(&b_, static_cast<int>(which * 12u)), 3u);
    }
