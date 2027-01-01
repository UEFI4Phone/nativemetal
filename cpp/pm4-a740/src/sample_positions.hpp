// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include "pm4_a740/ib_writer.hpp"

namespace nm::pm4 {
// Register definitions: Mesa a6xx.xml, a6xx_msaa_sample_pos_cntl and
// a6xx_programmable_msaa_pos. IbWriter remaps GRAS 80a4..6 to 8237..9.
// On A8xx the TPL1 slot is BIN_SIZE, not a location control.
inline NmEmitStatus emit_sample_positions(IbWriter &writer, const NmCommandRecord &cmd, uint32_t samples) {
    if (!writer.is_a840()) return NM_EMIT_ERR_UNSUPPORTED_FEATURE;
    const uint64_t count = cmd.inline_args[0], xy = cmd.inline_args[1];
    if (!writer.in_pass() || (samples != 2 && samples != 4) || (count && count != samples) ||
        xy > (count == 4   ? 0xffffffffULL
              : count == 2 ? 0xffffULL
                           : 0ULL))
        return NM_EMIT_ERR_INVALID_ARGUMENT;
    const uint32_t enable = count ? 2u : 0u;
    const auto packed = static_cast<uint32_t>(xy);
    const std::pair<uint32_t, uint32_t> registers[] = {
        {0x80a4, enable}, {0x8804, enable}, {0x80a5, packed}, {0x80a6, 0}, {0x8805, packed}, {0x8806, 0},
    };
    return writer.emit_context_reg_bunch(registers, count ? 6 : 2);
}
}  // namespace nm::pm4
