// SPDX-License-Identifier: BSD-2-Clause-Patent
// Use the actual ML package, encoder and completion path. No DSP required.
#if !NM_V2_HOST_TEST
#error Host-only test
#endif
#include "../NMNpuAbi.hpp"
#include <atomic>
#define NM_TEST_ML_FIXTURE 1
#include "metal4_ml_test.mm"
using Op = nm4htp::Op;
using Invoke = int (*)(const Op &, const void *, size_t, const void *, size_t, void *, size_t, const void *);
extern "C" void nm4_test_htp_transport(Invoke);
extern "C" uint64_t nm4_test_htp_count(unsigned);
static std::atomic<unsigned> calls;
static int transport(const Op &op, const void *a, size_t nx, const void *b, size_t nw, void *y, size_t ny,
                     const void *v) {
    ++calls;
    assert(op.op == 2 && op.m == 3 && op.n == 2 && op.k == 4 && !v && nx == 24 && nw == 16 && ny == 24);
    const auto *x = static_cast<const __fp16 *>(a), *bt = static_cast<const __fp16 *>(b);
    float *r = static_cast<float *>(y);
    for (unsigned i = 0; i < 3; i++)
        for (unsigned j = 0; j < 2; j++) {
            float value = 0;
            for (unsigned k = 0; k < 4; k++) {
                assert(x[i * 4 + k] == float(i * 4 + k + 1) && bt[j * 4 + k] == float(k * 2 + j + 1));
                value += float(x[i * 4 + k]) * float(bt[j * 4 + k]);
            }
            r[i * 2 + j] = value;
        }
    if (getenv("FAIL_TRANSPORT")) {
        memset(y, 0xa5, ny);
        return -2;
    }
    return 0;
}
int main() {
    @autoreleasepool {
        auto dev = nm_v2_create_host_test_device();
        assert(dev);
        if (!getenv("NM_METAL4")) {
            assert(![dev newMTL4CommandQueue]);
            puts("PASS default Metal4 disabled");
            return 0;
        }
        const bool injected = getenv("INJECT") != nullptr;
        if (injected) nm4_test_htp_transport(transport);
        const bool enabled = getenv("NM_METAL4_NPU") && !getenv("NM_METAL4_NPU_OFF");
        const bool tryMM = enabled && getenv("NM_METAL4_NPU_FORCE");
        const bool reached = tryMM && injected;
        const bool fail = reached && getenv("FAIL_TRANSPORT");
        test_metal4_ml_pipeline_and_encoder_e2e(dev);
        if (getenv("NM_METAL4_NPU_ONLY")) {
            assert(!injected && calls.load() == 0 && nm4_test_htp_count(0) == 0 && nm4_test_htp_count(1) == 0 &&
                   nm4_test_htp_count(2) == 1);
            puts("PASS NPU-only reported failure; no CPU fallback or false NPU hit");
            return 0;
        }
        assert(calls.load() == unsigned(reached));
        assert(nm4_test_htp_count(0) == 0);  // never count a mock as Hexagon execution
        assert(nm4_test_htp_count(1) == (reached && !fail ? 1 : 2));
        assert(nm4_test_htp_count(2) == unsigned(tryMM && !injected));
        assert(nm4_test_htp_count(3) == unsigned(fail));
        assert(nm4_test_htp_count(5) == unsigned(reached && !fail));
        printf("PASS ordered ML: hardware=0 cpu=%llu unavailable=%llu fault=%llu ineligible=%llu mock=%llu\n",
               nm4_test_htp_count(1), nm4_test_htp_count(2), nm4_test_htp_count(3), nm4_test_htp_count(4),
               nm4_test_htp_count(5));
    }
}
