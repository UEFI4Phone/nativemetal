// SPDX-License-Identifier: BSD-2-Clause-Patent
// Host-only packet test. Uses an in-memory consumer of method-3 frames;
// no RPC, device, filesystem or external model needed. The real binding
// validator is exercised in the separate NMV2 driver tests.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>
#include <bit>
#include <type_traits>
#include "../NMNpuAbi.hpp"
#ifdef NDEBUG
#error Assertions must be enabled
#endif

@interface InputMemory : NSObject {
@public
    void *address;
}
- (void *)contents;
@end
@implementation InputMemory
- (void *)contents {
    return address;
}
@end
struct View {
    MTLTensorDataType _dataType;
    NSInteger _dims[2];
    size_t _elemSize, _bufferOffset, _rank;
    InputMemory *_backingBuffer;
};
enum { NM_V2_ML_OP_MATMUL = 1 };
struct Spec {
    bool isOutput;
};
struct Plan {
    unsigned _opKind = NM_V2_ML_OP_MATMUL;
    Spec _bindings[3] = {{false}, {false}, {true}};
};
struct NMV2MTL4MLDispatch {
    Plan *pso;
    std::vector<View *> tensors;
    bool valid = true;
};
static bool nm_v2_mtl4_valid_bindings(const NMV2MTL4MLDispatch &d) { return d.valid; }

namespace nm4htp {
static unsigned calls;
static int rc;
static std::vector<_Float16> expectedA, expectedBt;
static Op expected;
static int dispatch(const Op &op, const void *x, size_t nx, const void *w, size_t nw, void *y, size_t ny,
                    const void *values = nullptr) {
    ++calls;
    assert(!values && !memcmp(&op, &expected, sizeof(op)));
    assert(nx == expectedA.size() * 2 && !memcmp(x, expectedA.data(), nx));
    assert(nw == expectedBt.size() * 2 && !memcmp(w, expectedBt.data(), nw));
    assert(ny == op.m * op.n * (op.op == 1 ? 2 : 4));
    if (rc) return rc;
    const auto *a = static_cast<const _Float16 *>(x), *bt = static_cast<const _Float16 *>(w);
    for (unsigned r = 0; r < op.m; r++)
        for (unsigned c = 0; c < op.n; c++) {
            float sum = 0;
            for (unsigned i = 0; i < op.k; i++) sum += float(a[r * op.k + i]) * float(bt[c * op.k + i]);
            if (op.op == 1)
                static_cast<_Float16 *>(y)[r * op.n + c] = _Float16(sum);
            else
                static_cast<float *>(y)[r * op.n + c] = sum;
        }
    return 0;
}
}  // namespace nm4htp
#include "../NMNpuMatmul.inc"

static void precision() {
    unsigned accepted = 0, rejected = 0;
    for (unsigned i = 0; i <= 65535; i++) {
        float f = std::bit_cast<_Float16>(uint16_t(i));
        uint32_t bits = std::bit_cast<uint32_t>(f);
        uint16_t h = 0;
        if ((i & 0x7c00) == 0x7c00) {
            assert(!nm4HtpHalfExact(bits, h));
            ++rejected;
        } else {
            assert(nm4HtpHalfExact(bits, h) && h == i);
            assert(!nm4HtpHalfExact(bits + 1, h));
            ++accepted;
        }
    }
    assert(accepted == 63488 && rejected == 2048);
    printf("PASS %u finite half patterns + %u neighboring inexact FP32 values + %u nonfinite rejections\n", accepted,
           accepted, rejected);
}
template <class T> static void check(unsigned m, unsigned n, unsigned k) {
    using namespace nm4htp;
    constexpr bool f32 = std::is_same_v<T, float>;
    constexpr size_t guard = 16;
    std::vector<T> a(m * k + 2 * guard, T(-13)), b(k * n + 2 * guard, T(-11)), y(m * n + 2 * guard, T(17));
    expectedA.resize(m * k);
    expectedBt.resize(k * n);
    for (unsigned i = 0; i < m * k; i++) a[guard + i] = expectedA[i] = _Float16((int(i % 17) - 7) * 0.25f);
    for (unsigned i = 0; i < k; i++)
        for (unsigned j = 0; j < n; j++)
            b[guard + i * n + j] = expectedBt[j * k + i] = _Float16((int((i + 5 * j) % 13) - 9) * 0.125f);
    auto expect = y, origA = a, origB = b;
    auto view = [](unsigned x, unsigned z, void *base) {
        auto mem = [InputMemory new];
        mem->address = base;
        return View{
            f32 ? MTLTensorDataTypeFloat32 : MTLTensorDataTypeFloat16, {x, z}, sizeof(T), guard * sizeof(T), 2, mem};
    };
    View av = view(k, m, a.data()), bv = view(n, k, b.data()), yv = view(n, m, y.data());
    Plan plan;
    NMV2MTL4MLDispatch d{&plan, {&av, &bv, &yv}};
    expected = {};
    expected.op = f32 ? 2 : 1;
    expected.m = m;
    expected.n = n;
    expected.k = k;
    calls = 0;
    rc = -7;
    assert(!nm4HtpMatmul(d) && calls == 1 && expect == y);
    calls = 0;
    rc = 0;
    auto reject = [&] { assert(!nm4HtpMatmul(d) && calls == 0 && expect == y); };
    d.valid = false;
    reject();
    d.valid = true;
    yv._dims[0]++;
    reject();
    yv._dims[0]--;
    auto save = av._dims[0];
    av._dims[0] = bv._dims[1] = 8193;
    reject();
    av._dims[0] = bv._dims[1] = save;
    av._dims[1] = yv._dims[1] = 65536;
    bv._dims[0] = yv._dims[0] = 65536;
    reject();
    av._dims[1] = yv._dims[1] = m;
    bv._dims[0] = yv._dims[0] = n;
    plan._bindings[1].isOutput = true;
    reject();
    plan._bindings[1].isOutput = false;
    a[guard] = T(__builtin_inff());
    reject();
    a[guard] = origA[guard];
    b[guard + k * n - 1] = T(__builtin_nanf(""));
    reject();
    b[guard + k * n - 1] = origB[guard + k * n - 1];
    if constexpr (f32) {
        a[guard] = 0.1f;
        reject();
        a[guard] = origA[guard];
        b[guard + k * n - 1] = 0.1f;
        reject();
        b[guard + k * n - 1] = origB[guard + k * n - 1];
    }
    assert(nm4HtpMatmul(d) && calls == 1);
    for (unsigned r = 0; r < m; r++)
        for (unsigned c = 0; c < n; c++) {
            float sum = 0;
            for (unsigned i = 0; i < k; i++) sum += float(a[guard + r * k + i]) * float(b[guard + i * n + c]);
            expect[guard + r * n + c] = T(sum);
        }
    assert(a == origA && b == origB && y == expect);
    printf("PASS MM%u M=%u N=%u K=%u raw A, transposed B, exact output, canaries + failed dispatch\n", f32 ? 32 : 16, m,
           n, k);
}
int main() {
    @autoreleasepool {
        precision();
        check<float>(1, 1, 1);
        check<_Float16>(1, 1, 1);
        check<float>(2, 3, 4);
        check<_Float16>(2, 3, 4);
        check<float>(7, 19, 33);
        check<_Float16>(7, 19, 33);
        check<float>(4, 64, 64);
        check<_Float16>(4, 64, 64);
    }
}
