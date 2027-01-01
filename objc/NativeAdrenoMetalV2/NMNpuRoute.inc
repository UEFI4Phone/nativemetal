// Copyright (c) 2026, UniXNU contributors. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adapted from DinnerABC / UniXNU NativeMetal PR #170, 29f5e84e.
// Execute only at the ordered ML boundary, never on the recording thread.
#include "NMNpuRpc.hpp"
#include <atomic>
namespace nm4htp {
enum Counter : unsigned { Accepted, Cpu, Unavailable, Failed, Ineligible, Injected, Count };
static std::atomic<uint64_t> totals[Count]{};
static inline void note(Counter c) { totals[c].fetch_add(1, std::memory_order_relaxed); }
using Transport = int (*)(const Op &, const void *, size_t, const void *, size_t, void *, size_t, const void *);
#if defined(NM_V2_HOST_TEST) && NM_V2_HOST_TEST
static std::atomic<Transport> testTransport{nullptr};
extern "C" void nm4_test_htp_transport(Transport fn) { testTransport.store(fn); }
extern "C" uint64_t nm4_test_htp_count(unsigned i) { return i < Count ? totals[i].load() : 0; }
#endif
static bool testing() {
#if defined(NM_V2_HOST_TEST) && NM_V2_HOST_TEST
    return testTransport.load() != nullptr;
#else
    return false;
#endif
}
static int dispatch(const Op &op, const void *x, size_t nx, const void *w, size_t nw, void *y, size_t ny,
                    const void *values = nullptr) {
    if (!x || !nx || !y || !ny || ny > (1u << 27) || (nw && !w)) return -1;
    int rc;
#if defined(NM_V2_HOST_TEST) && NM_V2_HOST_TEST
    if (auto fn = testTransport.load()) {
        // Host negative probes deliberately write garbage before returning
        // failure. The real transport also stages output in session DMA.
        std::unique_ptr<uint8_t[]> tmp(new (std::nothrow) uint8_t[ny]);
        if (!tmp) return -2;
        rc = fn(op, x, nx, w, nw, tmp.get(), ny, values);
        if (!rc) std::memcpy(y, tmp.get(), ny);
    } else
#endif
        rc = invoke(op, x, nx, w, nw, y, ny, values);
    if (rc) note(rc == -1 ? Unavailable : Failed);
    return rc;
}
}  // namespace nm4htp
#include "NMNpuMatmul.inc"
#include "NMNpuOps.inc"

static bool nm4HtpRoute(const NMV2MTL4MLDispatch &d) {
    using namespace nm4htp;
    if (!nm_v2_mtl4_valid_bindings(d) || !d.pso->_postOps.empty() || d.pso->_opKind == NM_V2_ML_OP_CHAIN) {
        note(Ineligible);
        return false;
    }
    const bool matrix = d.pso->_opKind == NM_V2_ML_OP_MATMUL;
    if (matrix && !nm_features::opt("NM_METAL4_NPU_FORCE")) {
        auto &a = d.pso->_bindings[0], &b = d.pso->_bindings[1];
        // Upstream #170's measured FP16 threshold. MM32 requires exact
        // conversion and is for explicit comparison only.
        if (a.dataType != MTLTensorDataTypeFloat16 || uint64_t(a.dims[0]) * a.dims[1] * b.dims[0] < 2097152ULL) {
            note(Ineligible);
            return false;
        }
    }
    if (!testing() && !available()) {
        note(Unavailable);
        return false;
    }
    const bool hit = matrix ? nm4HtpMatmul(d) : nm4HtpPoint(d);
    if (hit) note(testing() ? Injected : Accepted);
    return hit;
}
