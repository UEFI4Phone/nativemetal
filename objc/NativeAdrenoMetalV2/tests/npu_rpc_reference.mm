// SPDX-License-Identifier: BSD-2-Clause-Patent
// Controlled protocol fixture. Does not load a DSP runtime or prove acceleration.
#include "../NMNpuRpc.hpp"
#include <TargetConditionals.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <atomic>
#ifdef NDEBUG
#error assertions required
#endif

using namespace nm4htp;
struct Fixture {
    bool approved = true, failAllocation = false;
    int opens = 0, closes = 0, allocated = 0, released = 0, queries = 0, submits = 0;
    uint32_t failMethod = 0;
    uint32_t id = 0x01008c73u;
    uint32_t targetId() { return id; }
    uint32_t caps[8] = {1, 73, 128, 4, 262144, 0, 8192, 64};
    uint8_t expected = 0;
    std::atomic<bool> wait{false}, inside{false};
    bool trusted() { return approved; }
    int open(uint64_t &h) {
        h = 0xa11u;
        ++opens;
        return 0;
    }
    void close(uint64_t h) {
        assert(h == 0xa11u);
        ++closes;
    }
    void *allocate(size_t size) {
        assert(size && !(size % 4096) && size <= (1u << 27));
        if (failAllocation) return nullptr;
        ++allocated;
        return std::malloc(size);
    }
    void release(void *ptr) {
        assert(ptr);
        ++released;
        std::free(ptr);
    }
    int call(uint64_t h, uint32_t method, rpc::Arg *args) {
        assert(h == 0xa11u);
        if (method == 0x02000100u) {
            ++queries;
            assert(args[0].buf.size == sizeof(caps));
            std::memcpy(args[0].buf.ptr, caps, sizeof(caps));
            return failMethod == method ? 9 : 0;
        }
        assert(method == 0x03030100u && args[0].buf.size == 56);
        ++submits;
        auto &op = *static_cast<const Op *>(args[0].buf.ptr);
        auto *weights = static_cast<uint8_t *>(args[2].buf.ptr);
        if (op.op == 17) {
            assert(args[2].buf.size == 16 && weights[0] == 13 && weights[7] == 13 && weights[8] == 21 &&
                   weights[15] == 21);
        } else if (op.op == 14) {
            assert(args[2].buf.size == 128);
            for (unsigned i = 0; i < 128; ++i) assert(!weights[i]);
        } else {
            assert(op.op == 15 && args[1].buf.size == 16 && args[2].buf.size == 16);
            assert(weights[0] == expected);
        }
        assert(args[3].buf.size == 16);
        auto *out = static_cast<uint8_t *>(args[3].buf.ptr);
        for (unsigned i = 0; i < 16; ++i) {
            assert(!out[i]);
            out[i] = 0x77;
        }
        inside = true;
        while (wait) std::this_thread::yield();
        return failMethod == method ? 1 : 0;
    }
};
int main() {
    Fixture f;
    Op op{};
    op.op = 15;
    op.m = 2;
    op.n = 1;
    op.k = 4;
    uint8_t x[16]{}, w[16]{}, y[16]{};
    uint32_t facts[3] = {1, 3, 7};
    assert(rpc::approvedFacts(0, facts) && !rpc::approvedFacts(-1, facts));
    for (unsigned i = 0; i < 3; ++i) {
        auto saved = facts[i];
        facts[i] = 0;
        assert(!rpc::approvedFacts(0, facts));
        facts[i] = saved;
    }
    for (unsigned flags = 0; flags < 7; ++flags) {
        facts[2] = flags;
        assert(!rpc::approvedFacts(0, facts));
    }
    // Host verification only. Never call the platform path on a device test.
#if TARGET_OS_OSX
    assert(!available());
    assert(invoke(op, x, 16, w, 16, y, 16, nullptr) == -1);
    assert(rpc::stats().noService + rpc::stats().missingExport + rpc::stats().denied == 2);
    assert(!rpc::stats().completed && !rpc::stats().transportError);
    for (auto b : y) assert(!b);
#endif
    {
        rpc::Session<Fixture> session(f);
        auto call = [&]() { return session.run(op, x, 16, w, 16, y, 16, nullptr); };
        f.approved = false;
        assert(!session.available());
        assert(call() == -1);
        assert(!f.opens);
        f.approved = true;
        assert(session.available() && !f.opens && !f.queries);
        assert(session.run(op, x, 15, w, 16, y, 16, nullptr) == -1);
        assert(session.run(op, x, 16, w, 16, y, 16, w) == -1);
        assert(session.run(op, x, 16, w, 16, y, 0, nullptr) == -1);
        assert(!f.opens);
        for (int idx : {0, 1, 2, 3, 6, 7}) {
            auto old = f.caps[idx];
            f.caps[idx] = idx == 1 ? 81 : 0;
            assert(call() == -1 && !f.submits && f.closes == f.opens);
            f.caps[idx] = old;
        }
        assert(f.queries == 6 && !f.allocated && rpc::stats().badAbi == 6);
        f.failMethod = rpc::query;
        assert(call() == -2 && f.opens == f.closes);
        f.failMethod = 0;
        assert(call() == 0);
        assert(f.allocated == 3);
        auto queries = f.queries, opens = f.opens;
        w[0] = f.expected = 3;
        assert(call() == 0 && f.queries == queries && f.opens == opens && f.allocated == 3);
        for (auto b : y) assert(b == 0x77);
        op.op = 14;
        assert(session.run(op, x, 16, nullptr, 0, y, 16, nullptr) == 0);
        uint8_t v[8];
        std::memset(v, 21, 8);
        std::memset(w, 13, 8);
        op.op = 17;
        op.a = 0.5f;
        assert(session.run(op, x, 16, w, 16, y, 16, v) == 0);
        assert(f.allocated == 3);
        op.op = 15;
        op.a = 0;
        w[0] = f.expected = 9;
        f.wait = true;
        f.inside = false;
        std::thread tx([&]() { assert(call() == 0); });
        while (!f.inside) std::this_thread::yield();
        assert(!session.available() && call() == -1);
        f.wait = false;
        tx.join();
        f.failMethod = rpc::execute;
        std::memset(y, 0xde, 16);
        assert(call() == -2 && f.allocated == f.released && f.opens == f.closes);
        for (auto b : y) assert(b == 0xde);
        f.failMethod = 0;
        f.failAllocation = true;
        assert(call() == -2 && f.opens == f.closes);
        f.failAllocation = false;
        assert(call() == 0);
        f.approved = false;
        assert(call() == -1 && f.opens == f.closes);
        f.approved = true;
        assert(call() == 0);
    }
    assert(f.allocated == f.released && f.opens == f.closes);
    Fixture y700;
    {
        rpc::Session<Fixture> session(y700);
        y700.expected = w[0];
        auto call = [&]() { return session.run(op, x, 16, w, 16, y, 16, nullptr); };
        for (auto id : {0u, 81u, 0x81u, 661u, 0x8082u}) {
            y700.id = id;
            assert(call() == -1 && !y700.opens);
        }
        y700.id = rpc::baldur.id;
        assert(call() == -1 && !y700.submits);  // v73 module on v81 service
        y700.caps[1] = 81;
        y700.caps[3] = 9;
        assert(call() == -1 && !y700.submits);
        y700.caps[3] = 8;
        y700.caps[7] = 63;
        assert(call() == -1 && !y700.submits);
        y700.caps[7] = 64;
        assert(call() == 0 && y700.submits == 1);
        auto n = y700.queries;
        assert(call() == 0 && y700.queries == n && y700.allocated == 3);
        y700.id = rpc::sheng.id;
        assert(call() == -1 && y700.submits == 2 && y700.allocated == y700.released);
        assert(call() == -1 && y700.submits == 2);  // v81 module on v73 service
        y700.caps[1] = 73;
        assert(call() == -1 && y700.submits == 2);  // eight workers on v73
        y700.id = rpc::baldur.id;
        y700.caps[1] = 81;
        y700.caps[3] = 1;
        assert(call() == 0 && y700.submits == 3);
        y700.approved = false;
        assert(call() == -1 && y700.submits == 3);
    }
    assert(y700.allocated == y700.released && y700.opens == y700.closes);
    puts("PASS v81 fixture: attr6 0x8081 + ABI 1, 1/8 workers, target mismatch, trust loss, stale session cleanup");
    printf("PASS: fixture only, unavailable by default; bad ABI/HVX/limits refused, "
           "reuse, contended fallback, K/V, atomic output; opens/closes=%d/%d DMA=%d/%d\n",
           f.opens, f.closes, f.allocated, f.released);
}
