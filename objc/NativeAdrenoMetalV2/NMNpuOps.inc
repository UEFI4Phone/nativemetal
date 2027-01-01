// Copyright (c) 2026, UniXNU contributors. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Dispatch ABI/eligibility adapted from DinnerABC, UniXNU/NativeMetal #170,
// 29f5e84ed8c58c491e599f079200b8d3148ee6f7. Ordered caller owns the bindings.
// No graph partitioning: a rejected dispatch must leave the entire CPU job intact.
#include "NMNpuAbi.hpp"
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <new>

static bool nm4HtpPoint(const NMV2MTL4MLDispatch &d) {
    if (!nm_v2_mtl4_valid_bindings(d) || !d.pso->_postOps.empty()) return false;
    const auto kind = d.pso->_opKind;
    nm4htp::Op op{};
    size_t arity = 2;
    switch (kind) {
        case NM_V2_ML_OP_CONV2D:
            op.op = 6;
            arity = 3;
            break;
        case NM_V2_ML_OP_LAYERNORM: op.op = 9; break;
        case NM_V2_ML_OP_RMSNORM: op.op = 10; break;
        case NM_V2_ML_OP_SOFTMAX: op.op = 11; break;
        case NM_V2_ML_OP_SILU: op.op = 12; break;
        case NM_V2_ML_OP_GELU: op.op = 13; break;
        case NM_V2_ML_OP_RELU: op.op = 14; break;
        case NM_V2_ML_OP_ADD:
            op.op = 15;
            arity = 3;
            break;
        case NM_V2_ML_OP_MUL:
            op.op = 16;
            arity = 3;
            break;
        case NM_V2_ML_OP_SDPA:
            op.op = 17;
            arity = 4;
            break;
        default: return false;
    }
    if (d.tensors.size() != arity) return false;
    const auto &specs = d.pso->_bindings;
    const size_t rank = op.op == 6 ? 4 : 2;
    constexpr size_t limit = 1u << 27;
    std::array<uint16_t *, 4> ptr{};
    std::array<size_t, 4> bytes{};
    for (size_t i = 0; i < arity; ++i) {
        const auto &s = specs[i];
        auto *t = d.tensors[i];
        if (s.index != i || bool(s.isOutput) != (i + 1 == arity) || s.rank != rank ||
            s.dataType != MTLTensorDataTypeFloat16 || t->_elemSize != 2)
            return false;
        size_t size = 2;
        for (size_t j = 0; j < rank; ++j) {
            if (s.dims[j] <= 0 || size_t(s.dims[j]) > limit / size) return false;
            size *= size_t(s.dims[j]);
        }
        if (size != t->_byteSize) return false;
        auto *base = static_cast<uint8_t *>([t->_backingBuffer contents]);
        if (!base || (reinterpret_cast<uintptr_t>(base + t->_bufferOffset) & 1u)) return false;
        ptr[i] = reinterpret_cast<uint16_t *>(base + t->_bufferOffset);
        bytes[i] = size;
    }
    const auto &x = specs[0].dims;
    const auto &w = specs[1].dims;
    const auto &y = specs.back().dims;
    if (op.op == 6) {
        // No interleaving conversion: NCHW/OIHW and HWC/OHWI coincide only here.
        if (x[2] != 1 || x[3] != 1 || w[2] != 1 || w[3] != 1 || y[2] != 1 || y[3] != 1 || x[0] > 8192 || x[1] > 8192 ||
            w[0] > 31 || w[1] > 31 || w[0] > x[0] || w[1] > x[1] || y[0] != x[0] - w[0] + 1 || y[1] != x[1] - w[1] + 1)
            return false;
        op.m = op.n = op.k = op.t = 1;
        op.ih = x[1];
        op.iw = x[0];
        op.r = w[1];
        op.s = w[0];
        return nm4htp::dispatch(op, ptr[0], bytes[0], ptr[1], bytes[1], ptr[2], bytes[2]) == 0;
    }
    if (op.op == 17) {
        // K and V are separate equal-sized input spans, not one contiguous range.
        const auto &v = specs[2].dims;
        if (x[0] > 256 || x[1] > 65536 || w[1] > 65536 || x[0] != w[0] || w[0] != v[0] || w[1] != v[1] ||
            y[0] != v[0] || y[1] != x[1] || bytes[1] > limit / 2 || bytes[1] != bytes[2])
            return false;
        op.m = x[1];
        op.n = w[1];
        op.k = x[0];
        op.a = static_cast<float>(1.0 / std::sqrt(static_cast<double>(op.k)));
        return nm4htp::dispatch(op, ptr[0], bytes[0], ptr[1], 2 * bytes[1], ptr[3], bytes[3], ptr[2]) == 0;
    }
    if (x[1] > 65536 || x[0] > 8192 || y[0] != x[0] || y[1] != x[1]) return false;
    op.m = x[1];
    op.n = 1;
    op.k = x[0];
    if (op.op >= 14) {
        if (arity == 3 && (x[0] != w[0] || x[1] != w[1])) return false;
        return nm4htp::dispatch(op, ptr[0], bytes[0], arity == 3 ? ptr[1] : nullptr, arity == 3 ? bytes[1] : 0,
                                ptr[arity - 1], bytes[arity - 1]) == 0;
    }
    // LayerNorm uses gamma=1 followed by beta=0. RMSNorm takes gamma only.
    const uint16_t *weights = nullptr;
    size_t nw = 0;
    if (op.op == 9 || op.op == 10) {
        static const auto affine = [] {
            std::array<uint16_t, 16384> a{};
            for (size_t i = 0; i < 8192; ++i) a[i] = 0x3c00;
            return a;
        }();
        weights = affine.data() + 8192 - op.k;
        nw = op.k * (op.op == 9 ? 4u : 2u);
        op.a = 1e-5f;
    }
    // Validate row outputs before publishing any bytes. A failing numerical check
    // is indistinguishable from a refused RPC to the ordered fallback.
    const size_t count = bytes[1] / 2;
    std::unique_ptr<uint16_t[]> temp(new (std::nothrow) uint16_t[count]);
    if (!temp || nm4htp::dispatch(op, ptr[0], bytes[0], weights, nw, temp.get(), bytes[1]) != 0) return false;
    for (size_t i = 0; i < count; ++i) {
        if ((temp[i] & 0x7c00u) == 0x7c00u) return false;
        if (op.op == 13) {
            const float a = nm_v2_f16_to_f32(ptr[0][i]);
            const float gelu = 0.5f * a * (1.0f + erff(a * 0.70710678118654752440f));
            if (temp[i] != nm_v2_f32_to_f16(gelu)) return false;
        }
    }
    std::memcpy(ptr[1], temp.get(), bytes[1]);
    return true;
}
