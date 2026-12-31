// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <map>
#include "native_metal/command_batch.h"
#include "pm4_a740/ib_writer.hpp"

// A840 register expectations from the in-tree A6XX_VFD XML fields and
// Mesa fd6_format_table.c: VTC(R11G11B10_FLOAT, 11_11_10_FLOAT, WZYX).
static void check(uint32_t chip, uint32_t fmt, uint32_t dst, uint32_t expectedMask, uint32_t offset, bool instanced,
                  NmEmitStatus status) {
    nm::pm4::IbLimits limits{};
    limits.chip_id = chip;
    nm::pm4::IbWriter w(limits);
    NmVertexInputPayload vi{};
    vi.binding_count = vi.attr_count = 1;
    vi.bindings[0] = {NM_ADRENO740_VA_START + 0x320000ULL, 8192, 16, instanced ? 1u : 0u};
    vi.attrs[0] = {0, offset, fmt, dst};
    assert(w.ensure_budget(256, 0, 0, NM_IB_SEG_CONTAINS_RENDER_PASS) == NM_EMIT_OK);
    assert(w.begin_pass(1, true) == NM_EMIT_OK);
    assert(nm::pm4::emit_vertex_input_state(w, vi) == status);
    if (status != NM_EMIT_OK) return;
    assert(w.end_pass(1) == NM_EMIT_OK);
    nm::pm4::SegmentedBatch batch{};
    assert(w.finish(batch) == NM_EMIT_OK);
    std::map<uint32_t, uint32_t> reg;
    const auto &words = batch.words;
    for (size_t i = 0; i < words.size();) {
        const uint32_t tag = words[i] >> 28;
        const uint32_t n = words[i] & (tag == 4 ? 127u : 16383u);
        assert((tag == 4 || tag == 7) && i + n < words.size());
        if (tag == 4)
            for (uint32_t j = 0; j < n; ++j) reg[((words[i] >> 8) & 0x3ffff) + j] = words[i + j + 1];
        i += 1 + n;
    }
    assert(reg.at(0xa000) == 0x101u);
    if (NM_IS_ADRENO840_CHIP_ID(chip)) assert((reg.at(0x9b0c) & 63u) == 1u);
    const uint32_t fetch = (offset << 5) | (instanced ? 1u << 17 : 0u) | (66u << 20) | (3u << 30);
    assert(reg.at(0xa090) == fetch);
    assert(reg.at(0xa091) == 1);
    assert(reg.at(0xa0d0) == (((dst & 255u) << 4) | expectedMask));
}
int main() {
    for (uint32_t chip : {0x44050a01u, 0x44050a31u, 0x43051401u, 0x43050a01u}) {
        constexpr uint32_t f = NM_VTX_FMT_RG11B10_FLOAT;
        check(chip, f, 4, 7, 4, false, NM_EMIT_OK);
        check(chip, f, 0x30c, 3, 0, true, NM_EMIT_OK);
        check(chip, f, 0xf08, 15, 0xffc, false, NM_EMIT_OK);
        check(chip, f, 0xfc, 0, 8, false, NM_EMIT_OK);
        check(chip, f, 0, 7, 0x1000, false, NM_EMIT_ERR_INVALID_ARGUMENT);
        check(chip, 0xffffffffu, 0, 0, 0, false, NM_EMIT_ERR_UNSUPPORTED_FEATURE);
    }
    puts("PASS packed VFD: 4 chips x 6, including A840 01/31, natural/partial/expanded/dead masks, bad offset/format");
}
