// SPDX-License-Identifier: BSD-2-Clause-Patent
// ABI-selection unit tests for DinnerABC #170-derived mappings. The dispatch
// recorder is a test double, not a provider and not evidence of NPU execution.
#import <Metal/Metal.h>
#include "../NMNpuAbi.hpp"
#include <cassert>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <vector>
#ifdef NDEBUG
#error Assertions required
#endif

enum Kind {
    NM_V2_ML_OP_MATMUL,
    NM_V2_ML_OP_ADD,
    NM_V2_ML_OP_MUL,
    NM_V2_ML_OP_RELU,
    NM_V2_ML_OP_GELU,
    NM_V2_ML_OP_SILU,
    NM_V2_ML_OP_TANH,
    NM_V2_ML_OP_SOFTMAX,
    NM_V2_ML_OP_LAYERNORM,
    NM_V2_ML_OP_RMSNORM,
    NM_V2_ML_OP_SUB,
    NM_V2_ML_OP_DIV,
    NM_V2_ML_OP_SIGMOID,
    NM_V2_ML_OP_SDPA,
    NM_V2_ML_OP_CONV2D,
    NM_V2_ML_OP_CHAIN
};
struct Spec {
    size_t index;
    bool isOutput;
    size_t rank;
    MTLTensorDataType dataType;
    NSInteger dims[4];
};
struct State {
    Kind _opKind;
    std::vector<Kind> _postOps;
    std::vector<Spec> _bindings;
};
@class HtpTestBytes;
struct Tensor {
    HtpTestBytes *_backingBuffer;
    size_t _elemSize, _byteSize, _bufferOffset;
};
@interface HtpTestBytes : NSObject
@property (nonatomic, strong) NSMutableData *data;
- (void *)contents;
@end
@implementation HtpTestBytes
- (void *)contents {
    return self.data.mutableBytes;
}
@end
struct NMV2MTL4MLDispatch {
    State *pso;
    std::vector<Tensor *> tensors;
    bool acceptable;
};
// Shape and layout tests use independent pointer/size storage and run through
// the real mapper; the driver itself performs the preceding dense-view check.
static bool nm_v2_mtl4_valid_bindings(const NMV2MTL4MLDispatch &d) {
    return d.acceptable && d.tensors.size() == d.pso->_bindings.size();
}
static float nm_v2_f16_to_f32(uint16_t bits) {
    __fp16 h;
    memcpy(&h, &bits, 2);
    return h;
}
static uint16_t nm_v2_f32_to_f16(float x) {
    __fp16 h = x;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}
namespace nm4htp {
static Op want{};
static const void *px, *pw, *pv;
static size_t bx, bw, by;
static int mode = 0;
static unsigned calls = 0;
inline int dispatch(const Op &op, const void *x, size_t nx, const void *w, size_t nw, void *y, size_t ny,
                    const void *values = nullptr) {
    ++calls;
    assert(!memcmp(&op, &want, sizeof(op)));
    assert(x == px && nx == bx && ny == by && nw == bw && values == pv);
    if (op.op == 9 || op.op == 10) {
        auto *weights = static_cast<const uint16_t *>(w);
        assert(weights);
        for (unsigned i = 0; i < op.k; i++) {
            assert(weights[i] == 0x3c00);
            if (op.op == 9) assert(weights[i + op.k] == 0);
        }
    } else
        assert(w == pw);
    if (mode == 1) return -1;
    auto *dst = static_cast<uint16_t *>(y);
    for (unsigned i = 0; i < ny / 2; i++)
        dst[i] = op.op == 13 ? nm_v2_f32_to_f16(0.5f * (1.0f + erff(0.70710678118654752440f))) : 0x3800;
    if (mode == 2) dst[ny / 2 - 1] = 0x7c00;
    if (mode == 3) dst[ny / 2 - 1] ^= 1;
    return 0;
}
}  // namespace nm4htp
#include "../NMNpuOps.inc"

static void check(Kind kind, unsigned opcode) {
    using namespace nm4htp;
    const bool conv = opcode == 6, attn = opcode == 17, pair = opcode == 15 || opcode == 16;
    const unsigned n = attn ? 4 : (conv || pair ? 3 : 2);
    State p{kind, {}, {}};
    Tensor tensors[4]{};
    NMV2MTL4MLDispatch d{&p, {}, true};
    auto add = [&](NSInteger cols, NSInteger rows) {
        auto i = d.tensors.size();
        size_t sz = size_t(cols * rows) * 2;
        auto *store = [HtpTestBytes new];
        store.data = [NSMutableData dataWithLength:sz + 16];
        tensors[i] = {store, 2, sz, 8};
        auto *v = static_cast<uint16_t *>([store contents]);
        for (size_t k = 0; k < (sz + 16) / 2; ++k) v[k] = i == n - 1 ? 0x55aa : 0x3c00;
        p._bindings.push_back({i, i == n - 1, conv ? 4u : 2u, MTLTensorDataTypeFloat16, {cols, rows, 1, 1}});
        d.tensors.push_back(&tensors[i]);
    };
    want = {};
    want.op = opcode;
    if (conv) {
        add(7, 6);
        add(3, 2);
        add(5, 5);
        want.m = want.n = want.k = want.t = 1;
        want.ih = 6;
        want.iw = 7;
        want.r = 2;
        want.s = 3;
    } else if (attn) {
        add(4, 3);
        add(4, 5);
        add(4, 5);
        add(4, 3);
        want.m = 3;
        want.n = 5;
        want.k = 4;
        want.a = 0.5f;
    } else {
        for (unsigned i = 0; i < n; i++) add(7, 3);
        want.m = 3;
        want.n = 1;
        want.k = 7;
        if (opcode == 9 || opcode == 10) want.a = 1e-5f;
    }
    auto ptr = [&](unsigned i) { return static_cast<uint16_t *>([tensors[i]._backingBuffer contents]) + 4; };
    px = ptr(0);
    pw = n > 2 ? ptr(1) : nullptr;
    pv = attn ? ptr(2) : nullptr;
    bx = tensors[0]._byteSize;
    by = tensors[n - 1]._byteSize;
    bw = n > 2 ? tensors[1]._byteSize * (attn ? 2u : 1u) : (opcode == 9 ? 28u : opcode == 10 ? 14u : 0u);
    auto *y = ptr(n - 1);
    auto unchanged = [&] {
        for (size_t i = 0; i < by / 2; i++) assert(y[i] == 0x55aa);
    };
    auto rejected = [&] {
        auto before = calls;
        assert(!nm4HtpPoint(d));
        assert(calls == before);
        unchanged();
    };
    d.acceptable = false;
    rejected();
    d.acceptable = true;
    p._postOps.push_back(NM_V2_ML_OP_RELU);
    rejected();
    p._postOps.clear();
    p._bindings[0].dataType = MTLTensorDataTypeFloat32;
    rejected();
    p._bindings[0].dataType = MTLTensorDataTypeFloat16;
    p._bindings.back().isOutput = false;
    rejected();
    p._bindings.back().isOutput = true;
    ++tensors[0]._byteSize;
    rejected();
    --tensors[0]._byteSize;
    ++tensors[0]._bufferOffset;
    rejected();
    --tensors[0]._bufferOffset;
    std::swap(p._bindings.back().dims[0], p._bindings.back().dims[1]);
    if (!conv) rejected();
    std::swap(p._bindings.back().dims[0], p._bindings.back().dims[1]);
    if (conv) {
        p._bindings[0].dims[0] = 7;
        p._bindings[0].dims[1] = 3;
        p._bindings[0].dims[2] = 2;
        rejected();
        p._bindings[0].dims[1] = 6;
        p._bindings[0].dims[2] = 1;
    }
    if (attn) {
        std::swap(p._bindings[2].dims[0], p._bindings[2].dims[1]);
        rejected();
        std::swap(p._bindings[2].dims[0], p._bindings[2].dims[1]);
    }
    for (auto bad : {NM_V2_ML_OP_MATMUL, NM_V2_ML_OP_CHAIN, NM_V2_ML_OP_TANH, NM_V2_ML_OP_SIGMOID, NM_V2_ML_OP_SUB,
                     NM_V2_ML_OP_DIV}) {
        p._opKind = bad;
        rejected();
    }
    p._opKind = kind;
    mode = 1;
    assert(!nm4HtpPoint(d));
    unchanged();
    if (opcode >= 9 && opcode <= 13) {
        mode = 2;
        assert(!nm4HtpPoint(d));
        unchanged();
        if (opcode == 13) {
            mode = 3;
            assert(!nm4HtpPoint(d));
            unchanged();
        }
    }
    mode = 0;
    assert(nm4HtpPoint(d));
    assert(y[-1] == 0x55aa && y[by / 2] == 0x55aa);
    for (size_t i = 0; i < by / 2; i++)
        assert(y[i] == (opcode == 13 ? nm_v2_f32_to_f16(0.5f * (1 + erff(0.7071067811865475f))) : 0x3800));
}
int main() {
    @autoreleasepool {
        check(NM_V2_ML_OP_CONV2D, 6);
        check(NM_V2_ML_OP_LAYERNORM, 9);
        check(NM_V2_ML_OP_RMSNORM, 10);
        check(NM_V2_ML_OP_SOFTMAX, 11);
        check(NM_V2_ML_OP_SILU, 12);
        check(NM_V2_ML_OP_GELU, 13);
        check(NM_V2_ML_OP_RELU, 14);
        check(NM_V2_ML_OP_ADD, 15);
        check(NM_V2_ML_OP_MUL, 16);
        check(NM_V2_ML_OP_SDPA, 17);
        assert(nm4htp::calls == 26);
        puts("PASS 10 HTP ABI mappings, shape/type refusals, offset spans, guards, rollback; host mock only");
    }
}
