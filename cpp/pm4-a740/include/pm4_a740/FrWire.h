// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <stdint.h>
// Fixed size, no user pointers. User metadata is advisory; never used for scheduling.
enum { FR_VERSION=0x46520101u, FR_CAP=40, FR_METHOD=0x7103u, FR_NONE=65535 };
struct FrPass {
    uint32_t index, tag, x,y,z;
    uint16_t kind, flags, begin, end;
    char name[40];
    uint32_t pso,lx,ly,lz;
    uint16_t pixelBytes,logical;
};
struct FrReport {
    uint32_t version, fence, generation, total, count, deep, phase, wait_ok;
    uint64_t started, ended;
    FrPass pass[FR_CAP];
};
static_assert(sizeof(FrPass)==88 && sizeof(FrReport)==3568,"GFR wire ABI");
