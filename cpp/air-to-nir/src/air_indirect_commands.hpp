// SPDX-License-Identifier: BSD-2-Clause-Patent
// Inherited-state subset. Neither the AIR handle nor the mutable record header
// supplies a pointer, stride or bound. The driver sets a single grant in UBO 31.
#pragma once

#include "air_to_nir_internal.hpp"
// Relative, so that nothing that builds this directory needs another include path.
#include "../../../schema/include/native_metal/icb_layout.h"

#ifdef NM_AIR_HAS_MESA

#include <cstddef>
#include <initializer_list>
#include <string>
#include <vector>

namespace nm::air {

class IndirectCommandLowering {
public:
    // `args` are the arguments of the call; a pointer is its 64-bit address.
    IndirectCommandLowering(nir_builder *b, const std::vector<nir_def *> &args) : b_(b), a_(args) {}

    static bool is_mine(const std::string &name) {
        return name.rfind("air.", 0) == 0 && (name.find("_render_command") != std::string::npos ||
                                              name.find("_compute_command") != std::string::npos);
    }

    // False: a function this does not know, or not the arguments it should have. Then nothing has been built.
    bool lower(const std::string &name, nir_def *table, uint32_t &writes) {
        auto scalar = [&](unsigned i, unsigned bits, unsigned lanes = 1) {
            return i < a_.size() && a_[i] && a_[i]->bit_size == bits && a_[i]->num_components == lanes;
        };
        if (!scalar(0, 64) || !scalar(1, 32)) return false;
        const auto call = name.substr(0, name.find('.', 4));
        uint32_t op = 0;
        if (call == "air.draw_primitives_render_command") {
            if (a_.size() != 7) return false;
            for (unsigned i = 2; i < 7; i++)
                if (!scalar(i, 32)) return false;
            op = NM_ICB_OP_DRAW;
        } else if (call == "air.concurrent_dispatch_threadgroups_compute_command" ||
                   call == "air.concurrent_dispatch_threads_compute_command") {
            if (a_.size() != 4 || !scalar(2, 32, 3) || !scalar(3, 32, 3)) return false;
            op = call.starts_with("air.concurrent_dispatch_threads_") ? NM_ICB_OP_DISPATCH_THREADS
                                                                      : NM_ICB_OP_DISPATCH_GROUPS;
        } else if ((call != "air.reset_render_command" && call != "air.reset_compute_command") || a_.size() != 2) {
            return false;
        }
        writes |= 1u << op;
        struct _nir_load_ubo_indices idx{};
        idx.align_mul = 16;
        idx.range = NM_ICB_GRANT_END;
        auto grant = _nir_build_load_ubo(b_, 4, 32, table, imm(NM_ICB_GRANT_OFFSET), idx);
        auto address = nir_pack_64_2x32(b_, nir_trim_vector(b_, grant, 2));
        auto token = nir_u2u64(b_, nir_channel(b_, grant, 2));
        auto valid = nir_iand(b_, nir_ieq(b_, token, a_[0]), nir_ult(b_, a_[1], nir_channel(b_, grant, 3)));
        nir_push_if(b_, valid);
        auto offset = nir_iadd_imm(b_, nir_imul_imm(b_, a_[1], sizeof(NmIcbCommand)), sizeof(NmIcbHeader));
        auto record = nir_iadd(b_, address, nir_u2u64(b_, offset));
        constexpr auto args = offsetof(NmIcbCommand, args);
        if (op == NM_ICB_OP_DRAW) {
            store(record, 0, {imm(op), a_[2]});
            store(record, args, {a_[3], a_[4], a_[5], a_[6]});
        } else if (op) {
            auto lane = [&](unsigned i) { return nir_channel(b_, a_[2 + i / 3], i % 3); };
            store(record, 0, {imm(op)});
            store(record, args, {lane(0), lane(1), lane(2), lane(3)});
            store(record, args + 16, {lane(4), lane(5)});
        } else {
            auto zero = imm(0);
            for (unsigned i = 0; i < sizeof(NmIcbCommand); i += 16) store(record, i, {zero, zero, zero, zero});
        }
        nir_push_else(b_, nullptr);
        store(address, offsetof(NmIcbHeader, error), {imm(1)});
        nir_pop_if(b_, nullptr);
        return true;
    }

private:
    void store(nir_def *address, uint32_t offset, std::initializer_list<nir_def *> words) {
        nir_def *lanes[4];
        unsigned n = 0;
        for (nir_def *w : words) lanes[n++] = w;
        struct _nir_store_global_indices x{};
        x.write_mask = (1u << n) - 1u;
        x.align_mul = 16;
        x.align_offset = offset & 15u;
        _nir_build_store_global(b_, n == 1 ? lanes[0] : nir_vec(b_, lanes, n), nir_iadd_imm(b_, address, offset), x);
    }
    nir_def *imm(uint32_t v) { return nir_imm_int(b_, static_cast<int>(v)); }
    nir_builder *b_;
    const std::vector<nir_def *> &a_;
};

}  // namespace nm::air

#endif  // NM_AIR_HAS_MESA
