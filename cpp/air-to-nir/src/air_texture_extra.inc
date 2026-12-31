// SPDX-License-Identifier: BSD-2-Clause-Patent
// texture.calculate_{clamped,unclamped}_lod(): getlod returns (clamped, unclamped) and, unlike
// sampling, takes no array layer. Included at the end of lower_texture_call().
        if (starts_with(name, "air.calculate_clamped_lod_") || starts_with(name, "air.calculate_unclamped_lod_")) {
            if (entry_.stage != AirStage::Fragment) {
                return fail(NM_AIR_ERR_UNSUPPORTED_STAGE, name + " is only valid in fragment shaders");
            }
            const AirVal *smp = nullptr;
            nir_def *coord = nullptr;
            for (size_t i = 1; i < args.size(); ++i) {
                if (args[i].is_ptr && !smp) smp = &args[i];
                else if (args[i].ssa && !coord && is_fp_type(args[i].type_id)) coord = args[i].ssa;
            }
            const uint32_t nc = is_array ? ccomps - 1u : ccomps;
            if (!smp || !coord || coord->num_components < nc || (coord->bit_size != 16 && coord->bit_size != 32)) {
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " malformed operands");
            }
            if (coord->bit_size == 16) coord = nir_f2f32(&b_, coord);
            nir_tex_instr *tex = nir_tex_instr_create(b_.shader, opts_.bindless ? 3u : 1u);
            tex->op = nir_texop_lod;
            tex->sampler_dim = dim;
            tex->is_array = is_array;
            tex->coord_components = static_cast<uint8_t>(nc);
            tex->dest_type = nir_type_float32;
            unsigned si = 0;
            if (opts_.bindless) {
                tex->src[si++] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, make_tex_bindless_handle(tex_ptr));
                tex->src[si++] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, make_sampler_bindless_handle(smp->ptr));
            } else {
                tex->texture_index = tex_ptr.metal_index;
                tex->sampler_index = smp->ptr.metal_index;
            }
            tex->src[si++] = nir_tex_src_for_ssa(nir_tex_src_coord, resize_vec(coord, nc));
            nir_def_init(&tex->instr, &tex->def, 2, 32);
            nir_builder_instr_insert(&b_, &tex->instr);
            nir_def *lod = nir_channel(&b_, &tex->def, starts_with(name, "air.calculate_clamped_lod_") ? 0 : 1);
            uint32_t rnc = 1, rbs = 32;
            bool rfp = true;
            if (!get_vec_info(inst.type_id, rnc, rbs, rfp) || !rfp || rnc != 1 || (rbs != 16 && rbs != 32))
                return fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, name + " requires scalar floating LOD");
            out.type_id = inst.type_id;
            out.ssa = rbs == 16u ? nir_f2f16(&b_, lod) : lod;
            return true;
        }
