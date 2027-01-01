// Copyright (c) 2026, UniXNU contributors. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adapted from DinnerABC, UniXNU/NativeMetal #170
// 29f5e84ed8c58c491e599f079200b8d3148ee6f7 (see repository LICENSE).
// Method 3 uses plain FP16 panels A[M,K], B-transposed[N,K] for *both*
// MM and MM32. The HMX method 10 packing is NOT interchangeable.
#include <cstdlib>
#include <cstring>
#include <memory>

// Test finite binary32 values for exact binary16 representation using the
// source bits. This is independent of fast-math, rounding and flush-to-zero.
// Do not silently round even if the caller explicitly requests offload.
static inline bool nm4HtpHalfExact(uint32_t bits, uint16_t &packed) {
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 255u, frac = bits & 0x7fffffu;
    if (!(bits & 0x7fffffffu)) {
        packed = uint16_t(sign);
        return true;
    }
    if (exp < 103u || exp > 142u) return false;  // nonfinite or outside [2^-24,2^16)
    if (exp >= 113u) {
        if (frac & 8191u) return false;
        packed = uint16_t(sign | ((exp - 112u) << 10) | (frac >> 13));
    } else {
        const uint32_t sig = 0x800000u | frac, shift = 126u - exp;
        if (sig & ((1u << shift) - 1u)) return false;
        packed = uint16_t(sign | (sig >> shift));
    }
    return true;
}

static bool nm4HtpMatmul(const NMV2MTL4MLDispatch &d) {
    if (!d.pso || d.pso->_opKind != NM_V2_ML_OP_MATMUL || d.tensors.size() != 3 || !nm_v2_mtl4_valid_bindings(d))
        return false;
    auto *a = d.tensors[0], *b = d.tensors[1], *y = d.tensors[2];
    if (a->_rank != 2 || b->_rank != 2 || y->_rank != 2 || a->_dataType != b->_dataType ||
        a->_dataType != y->_dataType || d.pso->_bindings[0].isOutput || d.pso->_bindings[1].isOutput ||
        !d.pso->_bindings[2].isOutput)
        return false;
    const bool f32 = a->_dataType == MTLTensorDataTypeFloat32;
    if (!f32 && a->_dataType != MTLTensorDataTypeFloat16) return false;
    const size_t elem = f32 ? 4u : 2u;
    if (a->_elemSize != elem || b->_elemSize != elem || y->_elemSize != elem) return false;
    const auto M = a->_dims[1], K = a->_dims[0], N = b->_dims[0];
    if (M <= 0 || M > 65536 || N <= 0 || N > 65536 || K <= 0 || K > 8192 || b->_dims[1] != K || y->_dims[0] != N ||
        y->_dims[1] != M)
        return false;
    const size_t na = size_t(M) * K, nb = size_t(N) * K, ny = size_t(M) * N;
    constexpr size_t limit = size_t(1) << 27;
    if (na > limit / 2 || nb > limit / 2 || ny > limit / elem) return false;
    const auto *pa = static_cast<const uint8_t *>([a->_backingBuffer contents]);
    const auto *pb = static_cast<const uint8_t *>([b->_backingBuffer contents]);
    auto *py = static_cast<uint8_t *>([y->_backingBuffer contents]);
    if (!pa || !pb || !py) return false;
    pa += a->_bufferOffset;
    pb += b->_bufferOffset;
    py += y->_bufferOffset;

    // FP16 A is already dense. Repack B on every call: a tensor view may
    // have changed in place. No shared scratch or lock across callers.
    const size_t nx = f32 ? na : 0;
    std::unique_ptr<uint16_t, decltype(&std::free)> scratch(
        static_cast<uint16_t *>(std::malloc((nx + nb) * sizeof(uint16_t))), &std::free);
    if (!scratch) return false;
    auto *bt = scratch.get() + nx;
    auto pack = [f32](const uint8_t *ptr, uint16_t &dst) {
        if (f32) {
            uint32_t bits;
            std::memcpy(&bits, ptr, sizeof(bits));
            return nm4HtpHalfExact(bits, dst);
        }
        std::memcpy(&dst, ptr, sizeof(dst));
        return (dst & 0x7c00u) != 0x7c00u;
    };
    for (size_t i = 0; i < na; ++i) {
        uint16_t word;
        if (!pack(pa + i * elem, word)) return false;
        if (f32) scratch.get()[i] = word;
    }
    constexpr size_t tile = 16;
    for (size_t r0 = 0; r0 < size_t(K); r0 += tile)
        for (size_t c0 = 0; c0 < size_t(N); c0 += tile)
            for (size_t r = r0; r < r0 + tile && r < size_t(K); ++r)
                for (size_t c = c0; c < c0 + tile && c < size_t(N); ++c)
                    if (!pack(pb + (r * N + c) * elem, bt[c * K + r])) return false;

    nm4htp::Op op{};
    op.op = f32 ? 2u : 1u;
    op.m = uint32_t(M);
    op.n = uint32_t(N);
    op.k = uint32_t(K);
    const void *x = f32 ? static_cast<const void *>(scratch.get()) : pa;
    // dispatch copies out only on success; any nonzero status leaves y
    // untouched for the original FP32-accumulating CPU implementation.
    return nm4htp::dispatch(op, x, na * 2, bt, nb * 2, py, ny * elem) == 0;
}
