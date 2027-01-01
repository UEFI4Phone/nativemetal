// Copyright (c) 2026, UniXNU contributors. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Protocol reference: DinnerABC, UniXNU/NativeMetal #170, 29f5e84e,
// NativeAdrenoMetalV2_MTL4_ML.inc. Only the already trusted, signed service
// is eligible. No session policy changes or direct-plan selectors.
#pragma once
#include "NMNpuAbi.hpp"
#include <atomic>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <mutex>

namespace nm4htp::rpc {
inline constexpr char library[] = "/Library/UniXNU/libcdsprpc.dylib";
inline constexpr char module[] = "file:///libbaldur_htp_skel.so?baldur_htp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
inline constexpr uint32_t query = 0x02000100u, execute = 0x03030100u;
// Based on PiPiGaui/NativeHexagon #5 (DinnerABC dd8311a2),
// package/QcomCdsp/HexagonTarget.h and scripts/libcdsprpc.c.
// Attribute 6 is a firmware id. Neither the ELF flags nor the decimal
// architecture number is an acceptable replacement for this query.
struct DspInfo {
    uint32_t domain, attribute, value;
};
static_assert(sizeof(DspInfo) == 12);
struct Profile {
    uint32_t id, arch, contexts;
};
inline constexpr Profile baldur{0x8081u, 81, 8};
inline constexpr Profile sheng{0x01008c73u, 73, 4};
constexpr const Profile *identify(uint32_t id) { return id == baldur.id ? &baldur : id == sheng.id ? &sheng : nullptr; }
inline bool accepts(const Profile &p, const uint32_t (&c)[8]) {
    return c[0] == 1 && c[1] == p.arch && c[2] == 128 && c[3] >= 1 && c[3] <= p.contexts && c[6] != 0 && c[7] >= 64;
}
union Arg {
    struct {
        void *ptr;
        size_t size;
    } buf;
    uint64_t handle;
};
static_assert(sizeof(Arg) == 16 && alignof(Arg) == 8);
static_assert(sizeof(size_t) == 8);

struct Counters {
    std::atomic<uint64_t> noService{0}, missingExport{0}, denied{0}, badAbi{0}, transportError{0}, completed{0},
        badTarget{0};
};
inline Counters &stats() {
    static Counters counters;
    return counters;
}
inline bool approvedFacts(int status, const uint32_t facts[3]) {
    return status == 0 && facts[0] == 1 && facts[1] == 3 && facts[2] == 7;
}

class SystemRpc {
    void *image = nullptr;
    // Required future, platform-owned C ABI (not part of standard FastRPC):
    // int unixnu_cdsp_verify_signed_module_v1(const char *uri, uint32_t *facts,
    //                                         size_t bytes);
    // Return 0, with exactly 12 bytes of facts {1,3,7}: verifier ABI 1,
    // domain 3 (CDSP), flags 1=platform-approved runtime, 2=verified module
    // signature, 4=signature enforcement for the default domain. The platform
    // must enforce those facts for the entire session, not just at lookup.
    int (*verify)(const char *, uint32_t *, size_t) = nullptr;
    int (*control)(uint32_t, void *, uint32_t) = nullptr;
    int (*open64)(const char *, uint64_t *) = nullptr;
    int (*close64)(uint64_t) = nullptr;
    int (*invoke64)(uint64_t, uint32_t, Arg *) = nullptr;
    void *(*alloc)(int, uint32_t, int) = nullptr;
    void (*dealloc)(void *) = nullptr;

    template <class F> bool resolve(const char *name, F &fn) {
        auto symbol = dlsym(image, name);
        Dl_info src{};
        if (!symbol || !dladdr(symbol, &src) || !src.dli_fname || std::strcmp(src.dli_fname, library) != 0)
            return false;
        fn = reinterpret_cast<F>(symbol);
        return true;
    }

public:
    SystemRpc() = default;
    SystemRpc(const SystemRpc &) = delete;
    ~SystemRpc() {
        if (image) dlclose(image);
    }
    bool trusted() {
        // Never load a binary into the process. Only use a platform service
        // already mapped by the system at the exact installation path.
        if (!image) {
            image = dlopen(library, RTLD_NOLOAD | RTLD_NOW | RTLD_LOCAL | RTLD_FIRST);
            if (!image) {
                ++stats().noService;
                return false;
            }
            if (!resolve("unixnu_cdsp_verify_signed_module_v1", verify) || !resolve("remote_handle_control", control) ||
                !resolve("remote_handle64_open", open64) || !resolve("remote_handle64_close", close64) ||
                !resolve("remote_handle64_invoke", invoke64) || !resolve("rpcmem_alloc", alloc) ||
                !resolve("rpcmem_free", dealloc)) {
                ++stats().missingExport;
                dlclose(image);
                image = nullptr;
                return false;
            }
        }
        uint32_t facts[3]{};
        const int rc = verify(module, facts, sizeof(facts));
        if (!approvedFacts(rc, facts)) {
            ++stats().denied;
            return false;
        }
        return true;
    }
    uint32_t targetId() {
        DspInfo info{3, 6, 0};  // CDSP, GET_DSP_INFO property 6
        if (!control || control(2, &info, sizeof(info)) != 0 || info.domain != 3 || info.attribute != 6) return 0;
        return info.value;
    }
    int open(uint64_t &handle) { return open64(module, &handle); }
    int call(uint64_t handle, uint32_t method, Arg *args) { return invoke64(handle, method, args); }
    void close(uint64_t handle) { close64(handle); }
    void *allocate(size_t bytes) { return alloc(25, 1u, static_cast<int>(bytes)); }
    void release(void *ptr) { dealloc(ptr); }
};

// One operation, buffer-relative offsets zero, no fused/packed extensions.
// Reject all dimension/length inconsistencies before acquiring an RPC session.
inline bool valid(const Op &op, size_t nx, size_t nw, size_t ny, bool kv) {
    constexpr size_t limit = 1u << 27;
    const size_t m = op.m, n = op.n, k = op.k;
    if (op.x || op.w || op.y || !m || m > 65536 || !n || n > 65536 || !k || k > 8192 || nx > limit || nw > limit ||
        ny > limit || kv != (op.op == 17))
        return false;
    if (op.op != 6 && (op.ih || op.iw || op.r || op.s || op.t || op.p)) return false;
    switch (op.op) {
        case 1:
        case 2:  // MM16, MM32; FP16 X and transposed W in both cases
            return nx == m * k * 2 && nw == n * k * 2 && ny == m * n * (op.op == 2 ? 4u : 2u);
        case 6:  // fp16, 1x1 channels only: HWC and NCHW identical
            return m == 1 && n == 1 && k == 1 && op.t == 1 && !op.p && op.ih <= 8192 && op.iw <= 8192 && op.r && op.s &&
                   op.r <= 31 && op.s <= 31 && op.ih >= op.r && op.iw >= op.s && nx == 2u * op.ih * op.iw &&
                   nw == 2u * op.r * op.s && ny == 2u * (op.ih - op.r + 1u) * (op.iw - op.s + 1u);
        case 17:  // attention: W and values each hold half of nw
            return k <= 256 && std::isfinite(op.a) && op.a > 0 && nx == m * k * 2 && nw == n * k * 4 && ny == nx;
        default:
            if (n != 1 || nx != m * k * 2 || ny != nx) return false;
            switch (op.op) {
                case 9:
                case 10: return std::isfinite(op.a) && op.a > 0 && nw == k * (op.op == 9 ? 4u : 2u);
                case 11:
                case 12:
                case 13:
                case 14: return !nw;
                case 15:
                case 16: return nw == nx;
                default: return false;
            }
    }
}

template <class Transport> class Session {
    struct Storage {
        void *ptr = nullptr;
        size_t size = 0;
    };
    Transport &rpc;
    std::mutex mutex;
    uint32_t boundId = 0;
    uint64_t handle = 0;
    uint32_t caps[8]{};
    Storage slots[3]{};

    void reset() {
        if (handle) rpc.close(handle);
        handle = 0;
        boundId = 0;
        for (auto &slot : slots) {
            if (slot.ptr) rpc.release(slot.ptr);
            slot = {};
        }
        std::memset(caps, 0, sizeof(caps));
    }
    int connect() {
        if (!rpc.trusted()) {
            reset();
            return -1;
        }
        // Do not even open a module when the trusted runtime has no
        // recognized target. Revoke cached mappings on target change.
        const Profile *target = identify(rpc.targetId());
        if (!target || (handle && boundId != target->id)) {
            ++stats().badTarget;
            reset();
            return -1;
        }
        if (handle) return 0;
        if (rpc.open(handle) != 0 || !handle) {
            handle = 0;
            return -1;
        }
        Arg version{};
        version.buf = {caps, sizeof(caps)};
        if (rpc.call(handle, query, &version) != 0) {
            reset();
            return -2;
        }
        if (!accepts(*target, caps)) {
            ++stats().badAbi;
            reset();
            return -1;
        }
        boundId = target->id;
        return 0;
    }
    bool reserve(Storage &slot, size_t size) {
        if (slot.size >= size) return true;
        const size_t capacity = (size + 4095u) & ~size_t(4095);
        if (slot.ptr) rpc.release(slot.ptr);
        slot = {};
        void *ptr = rpc.allocate(capacity);
        if (!ptr) return false;
        slot = {ptr, capacity};
        return true;
    }

public:
    explicit Session(Transport &transport) : rpc(transport) {}
    Session(const Session &) = delete;
    ~Session() { reset(); }
    bool available() {
        std::unique_lock<std::mutex> guard(mutex, std::try_to_lock);
        return guard.owns_lock() && rpc.trusted();
    }
    int run(const Op &op, const void *x, size_t nx, const void *w, size_t nw, void *y, size_t ny, const void *values) {
        if (!x || !y || (nw && !w) || !valid(op, nx, nw, ny, values != nullptr)) return -1;
        std::unique_lock<std::mutex> guard(mutex, std::try_to_lock);
        if (!guard) return -1;
        if (int rc = connect()) return rc;
        if (caps[6] < op.k || (op.op == 17 && caps[4] < 262144u)) return -1;
        const size_t wireW = nw ? nw : 128u;
        if (!reserve(slots[0], nx) || !reserve(slots[1], wireW) || !reserve(slots[2], ny)) {
            reset();
            return -2;
        }
        std::memcpy(slots[0].ptr, x, nx);
        // Always refresh operands, including reused weight addresses.
        if (!nw)
            std::memset(slots[1].ptr, 0, wireW);
        else if (values) {
            std::memcpy(slots[1].ptr, w, nw / 2);
            std::memcpy(static_cast<unsigned char *>(slots[1].ptr) + nw / 2, values, nw / 2);
        } else
            std::memcpy(slots[1].ptr, w, nw);
        std::memset(slots[2].ptr, 0, ny);
        Op copy = op;
        Arg args[4]{};
        args[0].buf = {&copy, sizeof(copy)};
        args[1].buf = {slots[0].ptr, nx};
        args[2].buf = {slots[1].ptr, wireW};
        args[3].buf = {slots[2].ptr, ny};
        if (rpc.call(handle, execute, args) != 0) {
            reset();
            return -2;
        }
        std::memcpy(y, slots[2].ptr, ny);
        return 0;
    }
};

inline Session<SystemRpc> &systemSession() {
    static SystemRpc runtime;
    static Session<SystemRpc> session(runtime);
    return session;
}
}  // namespace nm4htp::rpc

namespace nm4htp {
// Check whether packing is worth attempting. No DSP open, allocation or RPC;
// true does NOT imply the device answered the v73 capabilities query.
inline bool available() { return rpc::systemSession().available(); }
inline int invoke(const Op &op, const void *x, size_t nx, const void *w, size_t nw, void *y, size_t ny,
                  const void *values) {
    const int rc = rpc::systemSession().run(op, x, nx, w, nw, y, ny, values);
    if (rc == 0) ++rpc::stats().completed;
    if (rc == -2) ++rpc::stats().transportError;
    return rc;
}
}  // namespace nm4htp
