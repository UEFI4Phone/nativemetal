// Copyright (c) 2026, UniXNU contributors. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause-Patent
// DinnerABC / UniXNU NativeMetal PR #170 (29f5e84e), operation ABI only.
// ABI number describes the verified service contract, not the host chip.
#pragma once
#include <cstddef>
#include <cstdint>
namespace nm4htp {
struct Op {
    uint32_t op, x, w, y, m, n, k, ih, iw, r, s, t, p;
    float a;
};
static_assert(sizeof(Op) == 56 && offsetof(Op, a) == 52 && alignof(Op) == 4);
}  // namespace nm4htp
