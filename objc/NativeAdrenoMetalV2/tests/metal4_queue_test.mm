// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "../NMMetal4Queue.hpp"
#include <cassert>
#include <cstdio>
#include <atomic>
#include <thread>
#include <algorithm>
#include <ctime>
using namespace nm4;
static void waitFor(dispatch_semaphore_t s) {
    assert(dispatch_semaphore_wait(s, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);
}
static void lifecycle(id<MTLDevice> dev) {
    Queue q([dev newCommandQueue]), other([dev newCommandQueue]);
    assert(q.valid());
    auto a = std::make_shared<Queue::Allocator>(q);
    auto b = std::make_shared<Queue::Buffer>(q);
    assert(b->end() == Error::state);
    assert(b->begin(a) == Error::ok);
    assert(b->begin(a) == Error::state);
    assert(q.commit(b, nil) == Error::state);
    assert(a->reset() == Error::state);
    assert(b->end() == Error::ok);
    assert(other.commit(b, nil) == Error::foreign);
    assert(a->reset() == Error::state);
    auto s = dispatch_semaphore_create(0);
    assert(q.commit(b, ^(Error e, NSError *err) {
        assert(e == Error::ok && !err);
        dispatch_semaphore_signal(s);
    }) == Error::ok);
    assert(q.commit(b, nil) == Error::state);
    waitFor(s);
    assert(b->status() == Phase::complete);
    assert(a->reset() == Error::ok && a->generation() == 2);
    assert(b->begin(a) == Error::ok && b->discard() == Error::ok);
    assert(b->begin(a) == Error::ok);
    b.reset();
    assert(a->reset() == Error::ok);
    puts("lifecycle: state, generation, foreign queue, completion, discard, abandonment PASS");
}

static void compute(id<MTLDevice> dev) {
    NSError *error = nil;
    NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                     "kernel void k(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]])"
                     "{out[i] = 0x7080u + i * 19u;}";
    auto lib = [dev newLibraryWithSource:src options:nil error:&error];
    auto pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k"] error:&error];
    assert(pso && !error);
    constexpr size_t n = 272;
    auto make = [&] {
        auto buf = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
        memset(buf.contents, 0xA5, n);
        return buf;
    };
    auto old = make(), bridge = make(), untouched = make();
    auto legacy = [dev newCommandQueue];
    auto cb = [legacy commandBuffer];
    auto enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:old offset:16 atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted);
    Compiler compiler(dev);
    assert(!compiler.compute(lib, @"missing", &error) && error);
    error = nil;
    pso = compiler.compute(lib, @"k", &error);
    assert(pso && !error);
    assert(compiler.compute(lib, @"k", &error) && !error);
    puts("compiler: missing kernel rejected; repeated kernel request PASS");
    Queue q(legacy);
    Queue::Arguments table(q, 1);
    auto a = std::make_shared<Queue::Allocator>(q);
    auto b = std::make_shared<Queue::Buffer>(q);
    assert(b->begin(a) == Error::ok);
    assert(table.setAddress(1, bridge, bridge.gpuAddress, n) == Error::invalid);
    assert(table.setAddress(0, bridge, bridge.gpuAddress + 16, n) == Error::invalid);
    assert(table.setAddress(0, bridge, bridge.gpuAddress - 16, n) == Error::invalid);
    assert(b->compute(pso, table, 2, 32) == Error::invalid);
    assert(table.setAddress(0, bridge, bridge.gpuAddress + 16, n - 16) == Error::ok);
    assert(b->compute(pso, table, 2, 0) == Error::invalid);
    assert(b->compute(pso, table, 2, 32) == Error::ok);
    assert(table.setAddress(0, untouched, untouched.gpuAddress, n) == Error::ok);
    assert(b->end() == Error::ok);
    auto s = dispatch_semaphore_create(0);
    assert(q.commit(b, ^(Error e, NSError *) {
        assert(e == Error::ok);
        dispatch_semaphore_signal(s);
    }) == Error::ok);
    waitFor(s);
    assert(!memcmp(old.contents, bridge.contents, n));
    for (size_t i = 0; i < n / 4; ++i) {
        assert(((uint32_t *)old.contents)[i] == (i < 4 ? 0xA5A5A5A5u : 0x7080u + (i - 4) * 19));
        assert(((uint32_t *)untouched.contents)[i] == 0xA5A5A5A5u);
    }
    puts("compute: bridge vs legacy vs CPU 272/272 bytes; rebinding, offsets, lengths PASS");
    if (@available(macOS 26.0, *)) {
        auto queue4 = [dev newMTL4CommandQueue];
        if (!queue4) {
            puts("native Metal4 queue unavailable");
            return;
        }
        auto native = make();
        auto alloc4 = [dev newCommandAllocator];
        auto cmd4 = [dev newCommandBuffer];
        auto desc = [MTL4ArgumentTableDescriptor new];
        desc.maxBufferBindCount = 1;
        auto args4 = [dev newArgumentTableWithDescriptor:desc error:&error];
        auto resident = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
        assert(alloc4 && cmd4 && args4 && resident && !error);
        [resident addAllocation:native];
        [resident commit];
        [args4 setAddress:native.gpuAddress + 16 atIndex:0];
        [cmd4 beginCommandBufferWithAllocator:alloc4];
        [cmd4 useResidencySet:resident];
        auto enc4 = [cmd4 computeCommandEncoder];
        [enc4 setComputePipelineState:pso];
        [enc4 setArgumentTable:args4];
        [enc4 dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc4 endEncoding];
        [cmd4 endCommandBuffer];
        auto opts = [MTL4CommitOptions new];
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> info) {
            assert(!info.error);
            dispatch_semaphore_signal(s);
        }];
        [queue4 commit:&cmd4 count:1 options:opts];
        waitFor(s);
        assert(!memcmp(native.contents, bridge.contents, n));
        puts("compute: native Mac Metal4 vs bridge 272/272 bytes PASS");
    }
}

static void batchEvents(id<MTLDevice> dev) {
    Queue q([dev newCommandQueue]);
    auto pool = std::make_shared<Queue::Allocator>(q);
    auto first = std::make_shared<Queue::Buffer>(q);
    auto last = std::make_shared<Queue::Buffer>(q);
    auto gate = [dev newSharedEvent], result = [dev newSharedEvent];
    assert(first->begin(pool) == Error::ok);
    assert(first->event(nil, 1, false) == Error::foreign);
    assert(first->event(gate, 1, false) == Error::ok);
    assert(first->end() == Error::ok);
    assert(last->begin(pool) == Error::ok);
    assert(last->event(result, 42, true) == Error::ok);
    assert(q.commitBatch({}, nil) == Error::invalid);
    assert(q.commitBatch({first, first}, nil) == Error::invalid);
    assert(q.commitBatch({first, last}, nil) == Error::state);
    assert(first->status() == Phase::sealed);
    assert(last->end() == Error::ok);
    auto s = dispatch_semaphore_create(0);
    assert(q.commitBatch({first, last}, ^(Error e, NSError *err) {
        assert(e == Error::ok && !err);
        dispatch_semaphore_signal(s);
    }) == Error::ok);
    assert(pool->reset() == Error::state);
    assert(first->discard() == Error::state);
    assert(!result.signaledValue);
    gate.signaledValue = 1;
    waitFor(s);
    assert(result.signaledValue == 42 && pool->reset() == Error::ok);
    assert(first->status() == Phase::complete && last->status() == Phase::complete);
    puts("batch: empty, duplicate, unsealed, in-flight reset, wait/signal (2:1) PASS");
}

static void reRecord(id<MTLDevice> dev) {
    NSError *error = nil;
    NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                     "kernel void bump(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]])"
                     "{out[i] = out[i] + 1u;}";
    auto lib = [dev newLibraryWithSource:src options:nil error:&error];
    assert(lib && !error);
    auto pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bump"] error:&error];
    assert(pso && !error);
    constexpr size_t bytes = 256;
    auto dataA = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    auto dataB = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    assert(dataA && dataB);
    memset(dataA.contents, 0, bytes);
    memset(dataB.contents, 0, bytes);
    Queue q([dev newCommandQueue]);
    assert(q.valid());
    auto pool = std::make_shared<Queue::Allocator>(q);
    auto cmd = std::make_shared<Queue::Buffer>(q);
    Queue::Arguments argsA(q, 1), argsB(q, 1);
    assert(argsA.setAddress(0, dataA, dataA.gpuAddress, bytes) == Error::ok);
    assert(argsB.setAddress(0, dataB, dataB.gpuAddress, bytes) == Error::ok);

    auto gate = [dev newSharedEvent];
    auto c1 = std::make_shared<std::atomic<unsigned>>(0);
    assert(cmd->begin(pool) == Error::ok);
    assert(cmd->event(gate, 1, false) == Error::ok);
    assert(cmd->compute(pso, argsA, 1, 32) == Error::ok);
    assert(cmd->end() == Error::ok);
    auto s1 = dispatch_semaphore_create(0);
    assert(q.commit(cmd, ^(Error e, NSError *err) {
        assert(e == Error::ok && !err);
        assert(cmd->status() == Phase::complete);
        ++(*c1);
        dispatch_semaphore_signal(s1);
    }) == Error::ok);
    assert(cmd->status() == Phase::submitted);
    assert(cmd->begin(pool) == Error::state);
    assert(cmd->end() == Error::state);
    assert(cmd->discard() == Error::state);
    assert(pool->reset() == Error::state);
    assert(pool->generation() == 1);
    assert(c1->load() == 0);
    gate.signaledValue = 1;
    waitFor(s1);
    assert(c1->load() == 1);
    assert(cmd->status() == Phase::complete);
    assert(pool->reset() == Error::ok && pool->generation() == 2);
    for (size_t i = 0; i < bytes / 4; ++i) assert(((uint32_t *)dataA.contents)[i] == (i < 32 ? 1u : 0u));

    memset(dataA.contents, 0xA5, bytes);
    memset(dataB.contents, 0, bytes);
    auto c2 = std::make_shared<std::atomic<unsigned>>(0);
    assert(cmd->begin(pool) == Error::ok);
    assert(cmd->compute(pso, argsB, 1, 32) == Error::ok);
    assert(cmd->end() == Error::ok);
    auto s2 = dispatch_semaphore_create(0);
    assert(q.commit(cmd, ^(Error e, NSError *err) {
        assert(e == Error::ok && !err);
        assert(cmd->status() == Phase::complete);
        ++(*c2);
        dispatch_semaphore_signal(s2);
    }) == Error::ok);
    waitFor(s2);
    assert(c2->load() == 1);
    for (size_t i = 0; i < bytes / 4; ++i) {
        assert(((uint32_t *)dataA.contents)[i] == 0xA5A5A5A5u);
        assert(((uint32_t *)dataB.contents)[i] == (i < 32 ? 1u : 0u));
    }
    assert(pool->reset() == Error::ok && pool->generation() == 3);

    memset(dataA.contents, 0, bytes);
    memset(dataB.contents, 0, bytes);
    assert(cmd->begin(pool) == Error::ok);
    assert(cmd->compute(pso, argsA, 1, 32) == Error::ok);
    assert(cmd->discard() == Error::ok);
    assert(cmd->status() == Phase::idle);
    assert(pool->reset() == Error::ok && pool->generation() == 4);
    assert(cmd->begin(pool) == Error::ok);
    assert(cmd->compute(pso, argsB, 1, 32) == Error::ok);
    assert(cmd->end() == Error::ok);
    auto c3 = std::make_shared<std::atomic<unsigned>>(0);
    auto s3 = dispatch_semaphore_create(0);
    assert(q.commit(cmd, ^(Error e, NSError *err) {
        assert(e == Error::ok && !err);
        ++(*c3);
        dispatch_semaphore_signal(s3);
    }) == Error::ok);
    waitFor(s3);
    assert(c3->load() == 1);
    for (size_t i = 0; i < bytes / 4; ++i) {
        assert(((uint32_t *)dataA.contents)[i] == 0u);
        assert(((uint32_t *)dataB.contents)[i] == (i < 32 ? 1u : 0u));
    }

    auto alt = std::make_shared<Queue::Allocator>(q);
    assert(alt->generation() == 1);
    memset(dataA.contents, 0, bytes);
    auto c4 = std::make_shared<std::atomic<unsigned>>(0);
    assert(cmd->begin(alt) == Error::ok);
    assert(cmd->compute(pso, argsA, 1, 32) == Error::ok);
    assert(cmd->end() == Error::ok);
    auto s4 = dispatch_semaphore_create(0);
    assert(q.commit(cmd, ^(Error e, NSError *err) {
        assert(e == Error::ok && !err);
        ++(*c4);
        dispatch_semaphore_signal(s4);
    }) == Error::ok);
    waitFor(s4);
    assert(c4->load() == 1);
    for (size_t i = 0; i < bytes / 4; ++i) assert(((uint32_t *)dataA.contents)[i] == (i < 32 ? 1u : 0u));
    assert(pool->generation() == 4);
    assert(pool->reset() == Error::ok && pool->generation() == 5);
    assert(alt->reset() == Error::ok && alt->generation() == 2);
    puts("re-record: submitted refusal, same-CB reset reuse, stale/discard/new-allocator ops cleared PASS");
}

static void batchRejection(id<MTLDevice> dev) {
    Queue q([dev newCommandQueue]), other([dev newCommandQueue]);
    assert(q.valid() && other.valid());
    auto poolQ = std::make_shared<Queue::Allocator>(q);
    auto poolO = std::make_shared<Queue::Allocator>(other);
    auto good1 = std::make_shared<Queue::Buffer>(q);
    auto good2 = std::make_shared<Queue::Buffer>(q);
    auto unsealed = std::make_shared<Queue::Buffer>(q);
    auto foreign = std::make_shared<Queue::Buffer>(other);
    auto evQ = [dev newSharedEvent], evO = [dev newSharedEvent];
    assert(good1->begin(poolQ) == Error::ok);
    assert(good1->event(evQ, 11, true) == Error::ok);
    assert(good1->end() == Error::ok);
    assert(good2->begin(poolQ) == Error::ok && good2->end() == Error::ok);
    assert(unsealed->begin(poolQ) == Error::ok);
    assert(foreign->begin(poolO) == Error::ok);
    assert(foreign->event(evO, 22, true) == Error::ok);
    assert(foreign->end() == Error::ok);
    auto rejected = std::make_shared<std::atomic<unsigned>>(0);
    Feedback reject = ^(Error e, NSError *err) {
        (void)e;
        (void)err;
        ++(*rejected);
    };
    assert(q.commitBatch({}, reject) == Error::invalid);
    assert(q.commitBatch({good1, good1}, reject) == Error::invalid);
    assert(q.commitBatch({good1, good2, good1}, reject) == Error::invalid);
    assert(q.commitBatch({good1, unsealed}, reject) == Error::state);
    assert(q.commitBatch({unsealed, good1}, reject) == Error::state);
    Queue::Handle empty;
    assert(q.commitBatch({good1, empty}, reject) == Error::foreign);
    assert(q.commitBatch({good1, foreign}, reject) == Error::foreign);
    assert(q.commitBatch({foreign, good1}, reject) == Error::foreign);
    std::vector<Queue::Handle> tooMany(257, good1);
    assert(q.commitBatch(tooMany, reject) == Error::invalid);
    assert(good1->status() == Phase::sealed && good2->status() == Phase::sealed);
    assert(unsealed->status() == Phase::recording && foreign->status() == Phase::sealed);
    assert(evQ.signaledValue == 0 && evO.signaledValue == 0);
    assert(rejected->load() == 0);
    assert(poolQ->reset() == Error::state && poolO->reset() == Error::state);
    assert(poolQ->generation() == 1 && poolO->generation() == 1);
    assert(unsealed->end() == Error::ok);
    auto acceptedQ = std::make_shared<std::atomic<unsigned>>(0);
    auto acceptedO = std::make_shared<std::atomic<unsigned>>(0);
    auto sQ = dispatch_semaphore_create(0), sO = dispatch_semaphore_create(0);
    assert(q.commitBatch({good1, good2, unsealed}, ^(Error e, NSError *err) {
        assert(e == Error::ok && !err);
        assert(good1->status() == Phase::complete && good2->status() == Phase::complete &&
               unsealed->status() == Phase::complete);
        ++(*acceptedQ);
        dispatch_semaphore_signal(sQ);
    }) == Error::ok);
    assert(other.commitBatch({foreign}, ^(Error e, NSError *err) {
        assert(e == Error::ok && !err);
        assert(foreign->status() == Phase::complete);
        ++(*acceptedO);
        dispatch_semaphore_signal(sO);
    }) == Error::ok);
    waitFor(sQ);
    waitFor(sO);
    assert(acceptedQ->load() == 1 && acceptedO->load() == 1 && rejected->load() == 0);
    assert(evQ.signaledValue == 11 && evO.signaledValue == 22);
    assert(poolQ->reset() == Error::ok && poolQ->generation() == 2);
    assert(poolO->reset() == Error::ok && poolO->generation() == 2);
    puts("batch rejection: empty/oversize/duplicate/unsealed/null/foreign atomic, no callback/execution, later commit "
         "PASS");
}

static void unfinishedReset(id<MTLDevice> dev) {
    Queue q([dev newCommandQueue]);
    auto pool = std::make_shared<Queue::Allocator>(q);
    assert(pool->generation() == 1);
    auto x = std::make_shared<Queue::Buffer>(q);
    auto y = std::make_shared<Queue::Buffer>(q);
    auto gate = [dev newSharedEvent];
    assert(x->begin(pool) == Error::ok);
    assert(x->event(gate, 1, false) == Error::ok);
    assert(y->begin(pool) == Error::ok);
    assert(pool->reset() == Error::state && pool->generation() == 1);
    assert(x->end() == Error::ok);
    assert(pool->reset() == Error::state && pool->generation() == 1);
    assert(y->end() == Error::ok);
    assert(pool->reset() == Error::state && pool->generation() == 1);
    auto cX = std::make_shared<std::atomic<unsigned>>(0);
    auto sX = dispatch_semaphore_create(0);
    assert(q.commit(x, ^(Error e, NSError *err) {
        assert(e == Error::ok && !err);
        assert(x->status() == Phase::complete);
        ++(*cX);
        dispatch_semaphore_signal(sX);
    }) == Error::ok);
    assert(x->status() == Phase::submitted);
    assert(pool->reset() == Error::state && pool->generation() == 1);
    gate.signaledValue = 1;
    waitFor(sX);
    assert(cX->load() == 1 && x->status() == Phase::complete);
    assert(pool->reset() == Error::state && pool->generation() == 1);
    auto cY = std::make_shared<std::atomic<unsigned>>(0);
    auto sY = dispatch_semaphore_create(0);
    assert(q.commit(y, ^(Error e, NSError *err) {
        assert(e == Error::ok && !err);
        assert(y->status() == Phase::complete);
        ++(*cY);
        dispatch_semaphore_signal(sY);
    }) == Error::ok);
    waitFor(sY);
    assert(cY->load() == 1 && y->status() == Phase::complete);
    assert(pool->reset() == Error::ok && pool->generation() == 2);

    auto z = std::make_shared<Queue::Buffer>(q);
    assert(z->begin(pool) == Error::ok);
    assert(pool->reset() == Error::state && pool->generation() == 2);
    z.reset();
    assert(pool->reset() == Error::ok && pool->generation() == 3);

    auto dropped = std::make_shared<Queue::Buffer>(q);
    auto gate2 = [dev newSharedEvent];
    assert(dropped->begin(pool) == Error::ok);
    assert(dropped->event(gate2, 1, false) == Error::ok);
    assert(dropped->end() == Error::ok);
    auto cD = std::make_shared<std::atomic<unsigned>>(0);
    auto sD = dispatch_semaphore_create(0);
    assert(q.commit(dropped, ^(Error e, NSError *err) {
        assert(e == Error::ok && !err);
        ++(*cD);
        dispatch_semaphore_signal(sD);
    }) == Error::ok);
    dropped.reset();
    assert(pool->reset() == Error::state && pool->generation() == 3);
    gate2.signaledValue = 1;
    waitFor(sD);
    assert(cD->load() == 1);
    assert(pool->reset() == Error::ok && pool->generation() == 4);

    auto d = std::make_shared<Queue::Buffer>(q);
    assert(d->begin(pool) == Error::ok);
    assert(pool->reset() == Error::state && pool->generation() == 4);
    assert(d->discard() == Error::ok);
    assert(pool->reset() == Error::ok && pool->generation() == 5);
    puts("reset: unfinished recording/sealed/submitted/dropped-handle refusal, abandoned/discard release, generation "
         "PASS");
}

static void crossQueue(id<MTLDevice> dev) {
    NSError *error = nil;
    NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                     "kernel void mark(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]])"
                     "{out[i] = 123u;}";
    auto lib = [dev newLibraryWithSource:src options:nil error:&error];
    assert(lib && !error);
    auto pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mark"] error:&error];
    assert(pso && !error);
    constexpr size_t bytes = 128;
    auto out = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    assert(out);
    memset(out.contents, 0, bytes);
    Queue q([dev newCommandQueue]), other([dev newCommandQueue]);
    assert(q.valid() && other.valid());
    auto poolQ = std::make_shared<Queue::Allocator>(q);
    auto poolO = std::make_shared<Queue::Allocator>(other);
    auto bQ = std::make_shared<Queue::Buffer>(q);
    auto bO = std::make_shared<Queue::Buffer>(other);
    std::shared_ptr<Queue::Allocator> none;
    assert(bQ->begin(none) == Error::foreign);
    assert(bQ->status() == Phase::idle);
    assert(bQ->begin(poolO) == Error::foreign);
    assert(bQ->status() == Phase::idle);
    assert(poolO->generation() == 1);
    auto evQ = [dev newSharedEvent], evO = [dev newSharedEvent];
    assert(bQ->begin(poolQ) == Error::ok);
    assert(bQ->event(evQ, 7, true) == Error::ok);
    assert(bQ->end() == Error::ok);
    assert(bO->begin(poolO) == Error::ok);
    assert(bO->event(evO, 9, true) == Error::ok);
    assert(bO->end() == Error::ok);
    auto rejected = std::make_shared<std::atomic<unsigned>>(0);
    Feedback reject = ^(Error e, NSError *err) {
        (void)e;
        (void)err;
        ++(*rejected);
    };
    assert(other.commit(bQ, reject) == Error::foreign);
    assert(q.commit(bO, reject) == Error::foreign);
    assert(q.commitBatch({bQ, bO}, reject) == Error::foreign);
    assert(other.commitBatch({bQ, bO}, reject) == Error::foreign);
    assert(q.commitBatch({bO, bQ}, reject) == Error::foreign);
    assert(bQ->status() == Phase::sealed && bO->status() == Phase::sealed);
    assert(evQ.signaledValue == 0 && evO.signaledValue == 0);
    assert(rejected->load() == 0);
    assert(poolQ->reset() == Error::state && poolQ->generation() == 1);
    assert(poolO->reset() == Error::state && poolO->generation() == 1);
    Queue::Arguments tableQ(q, 1), tableO(other, 1);
    assert(tableQ.setAddress(0, out, out.gpuAddress, bytes) == Error::ok);
    assert(tableO.setAddress(0, out, out.gpuAddress, bytes) == Error::ok);
    auto rec = std::make_shared<Queue::Buffer>(q);
    assert(rec->begin(poolQ) == Error::ok);
    assert(rec->compute(pso, tableO, 1, 32) == Error::foreign);
    assert(rec->status() == Phase::recording);
    assert(rec->discard() == Error::ok);
    assert(poolQ->generation() == 1);
    auto cQ = std::make_shared<std::atomic<unsigned>>(0);
    auto cO = std::make_shared<std::atomic<unsigned>>(0);
    auto sQ = dispatch_semaphore_create(0), sO = dispatch_semaphore_create(0);
    assert(q.commit(bQ, ^(Error e, NSError *err) {
        assert(e == Error::ok && !err);
        assert(bQ->status() == Phase::complete);
        ++(*cQ);
        dispatch_semaphore_signal(sQ);
    }) == Error::ok);
    assert(other.commit(bO, ^(Error e, NSError *err) {
        assert(e == Error::ok && !err);
        assert(bO->status() == Phase::complete);
        ++(*cO);
        dispatch_semaphore_signal(sO);
    }) == Error::ok);
    waitFor(sQ);
    waitFor(sO);
    assert(cQ->load() == 1 && cO->load() == 1 && rejected->load() == 0);
    assert(evQ.signaledValue == 7 && evO.signaledValue == 9);
    assert(poolQ->reset() == Error::ok && poolQ->generation() == 2);
    assert(poolO->reset() == Error::ok && poolO->generation() == 2);
    puts("ownership: cross-queue buffer/allocator/arguments/batch refused atomically, owning commits PASS");
}

static void callbackOnce(id<MTLDevice> dev) {
    Queue q([dev newCommandQueue]);
    auto pool = std::make_shared<Queue::Allocator>(q);
    auto rejected = std::make_shared<std::atomic<unsigned>>(0);
    Feedback reject = ^(Error e, NSError *err) {
        (void)e;
        (void)err;
        ++(*rejected);
    };
    auto b1 = std::make_shared<Queue::Buffer>(q);
    assert(b1->begin(pool) == Error::ok && b1->end() == Error::ok);
    auto c1 = std::make_shared<std::atomic<unsigned>>(0);
    auto s1 = dispatch_semaphore_create(0);
    assert(q.commit(b1, ^(Error e, NSError *err) {
        assert(e == Error::ok && !err);
        assert(b1->status() == Phase::complete);
        ++(*c1);
        dispatch_semaphore_signal(s1);
    }) == Error::ok);
    waitFor(s1);
    assert(c1->load() == 1 && b1->status() == Phase::complete);
    assert(q.commit(b1, reject) == Error::state);
    assert(rejected->load() == 0);
    auto b2 = std::make_shared<Queue::Buffer>(q);
    assert(b2->begin(pool) == Error::ok && b2->end() == Error::ok);
    auto c2 = std::make_shared<std::atomic<unsigned>>(0);
    auto s2 = dispatch_semaphore_create(0);
    assert(q.commit(b2, ^(Error e, NSError *err) {
        assert(e == Error::ok && !err);
        assert(c1->load() == 1 && c2->load() == 0 && rejected->load() == 0);
        assert(b1->status() == Phase::complete && b2->status() == Phase::complete);
        ++(*c2);
        dispatch_semaphore_signal(s2);
    }) == Error::ok);
    waitFor(s2);
    assert(c1->load() == 1 && c2->load() == 1 && rejected->load() == 0);
    auto b3 = std::make_shared<Queue::Buffer>(q);
    auto b4 = std::make_shared<Queue::Buffer>(q);
    assert(b3->begin(pool) == Error::ok && b3->end() == Error::ok);
    assert(b4->begin(pool) == Error::ok && b4->end() == Error::ok);
    auto cb = std::make_shared<std::atomic<unsigned>>(0);
    auto sb = dispatch_semaphore_create(0);
    assert(q.commitBatch({b3, b4}, ^(Error e, NSError *err) {
        assert(e == Error::ok && !err);
        assert(b3->status() == Phase::complete && b4->status() == Phase::complete);
        assert(c1->load() == 1 && c2->load() == 1 && rejected->load() == 0);
        ++(*cb);
        dispatch_semaphore_signal(sb);
    }) == Error::ok);
    waitFor(sb);
    assert(cb->load() == 1 && b3->status() == Phase::complete && b4->status() == Phase::complete);
    auto sealed = std::make_shared<Queue::Buffer>(q);
    auto unsealed = std::make_shared<Queue::Buffer>(q);
    assert(sealed->begin(pool) == Error::ok && sealed->end() == Error::ok);
    assert(unsealed->begin(pool) == Error::ok);
    Queue other([dev newCommandQueue]);
    auto foreignPool = std::make_shared<Queue::Allocator>(other);
    auto foreign = std::make_shared<Queue::Buffer>(other);
    assert(foreign->begin(foreignPool) == Error::ok && foreign->end() == Error::ok);
    assert(q.commitBatch({sealed, sealed}, reject) == Error::invalid);
    assert(q.commitBatch({sealed, unsealed}, reject) == Error::state);
    assert(q.commitBatch({sealed, foreign}, reject) == Error::foreign);
    Queue::Handle empty;
    assert(q.commit(empty, reject) == Error::foreign);
    assert(q.commitBatch({}, reject) == Error::invalid);
    assert(sealed->status() == Phase::sealed && unsealed->status() == Phase::recording &&
           foreign->status() == Phase::sealed);
    assert(rejected->load() == 0);
    assert(pool->reset() == Error::state && foreignPool->reset() == Error::state);
    auto c3 = std::make_shared<std::atomic<unsigned>>(0);
    auto s3 = dispatch_semaphore_create(0);
    assert(q.commit(sealed, ^(Error e, NSError *err) {
        assert(e == Error::ok && !err);
        assert(sealed->status() == Phase::complete);
        assert(c1->load() == 1 && c2->load() == 1 && cb->load() == 1 && rejected->load() == 0);
        ++(*c3);
        dispatch_semaphore_signal(s3);
    }) == Error::ok);
    waitFor(s3);
    assert(c3->load() == 1 && rejected->load() == 0);
    assert(unsealed->discard() == Error::ok);
    assert(foreign->discard() == Error::ok);
    assert(pool->reset() == Error::ok && foreignPool->reset() == Error::ok);
    puts("callback: one feedback per accepted commit/batch, zero on refusal, no duplicate across commits PASS");
}

static void draw(id<MTLDevice> dev) {
    NSError *error = nil;
    NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                     "vertex float4 v(uint i [[vertex_id]]) { return float4(i==1?3.0:-1.0,i==2?3.0:-1.0,0,1); }"
                     "fragment float4 f(float4 p [[position]]) {return float4(p.x<8,p.y<5,1,1);}";
    auto lib = [dev newLibraryWithSource:src options:nil error:&error];
    Compiler compiler(dev);
    assert(!compiler.triangle(lib, @"f", @"v", &error) && error);
    error = nil;
    auto pso = compiler.triangle(lib, @"v", @"f", &error);
    assert(pso && !error);
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                 width:17
                                                                height:11
                                                             mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget;
    auto target = [dev newTextureWithDescriptor:td];
    Queue q([dev newCommandQueue]);
    auto pool = std::make_shared<Queue::Allocator>(q);
    auto b = std::make_shared<Queue::Buffer>(q);
    assert(b->begin(pool) == Error::ok);
    td.pixelFormat = MTLPixelFormatBGRA8Unorm;
    assert(b->draw(pso, [dev newTextureWithDescriptor:td]) == Error::invalid);
    assert(b->draw(pso, target) == Error::ok);
    assert(b->end() == Error::ok);
    auto s = dispatch_semaphore_create(0);
    assert(q.commit(b, ^(Error e, NSError *) {
        assert(e == Error::ok);
        dispatch_semaphore_signal(s);
    }) == Error::ok);
    waitFor(s);
    uint8_t data[11][17][4];
    [target getBytes:data bytesPerRow:68 fromRegion:MTLRegionMake2D(0, 0, 17, 11) mipmapLevel:0];
    for (int y = 0; y < 11; ++y)
        for (int x = 0; x < 17; ++x) {
            const auto p = data[y][x];
            assert(p[0] == (x < 8 ? 255 : 0) && p[1] == (y < 5 ? 255 : 0) && p[2] == 255 && p[3] == 255);
        }
    puts("draw: RGBA8 single attachment 17x11 vs CPU 187/187 pixels PASS");
}

static void concurrent(id<MTLDevice> dev) {
    constexpr size_t n = 128;
    auto q = std::make_shared<Queue>([dev newCommandQueue]);
    auto pool = std::make_shared<Queue::Allocator>(*q);
    auto f = std::make_shared<std::atomic<unsigned>>(0);
    auto s = dispatch_semaphore_create(0);
    uint64_t times[n]{};
    auto worker = [&](size_t start) {
        for (size_t i = start; i < n; i += 2) @autoreleasepool {
                auto a = std::make_shared<Queue::Buffer>(*q);
                auto b = std::make_shared<Queue::Buffer>(*q);
                assert(a->begin(pool) == Error::ok && a->end() == Error::ok);
                assert(b->begin(pool) == Error::ok && b->end() == Error::ok);
                auto begin = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
                assert(q->commitBatch({a, b}, ^(Error e, NSError *err) {
                    assert(e == Error::ok && !err);
                    assert(a->status() == Phase::complete && b->status() == Phase::complete);
                    assert(++(*f) <= n);
                    dispatch_semaphore_signal(s);
                }) == Error::ok);
                times[i] = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - begin;
            }
    };
    std::thread left(worker, 0), right(worker, 1);
    left.join();
    right.join();
    for (size_t i = 0; i < n; ++i) waitFor(s);
    assert(*f == n && pool->reset() == Error::ok);
    std::sort(times, times + n);
    printf("2 threads, %zu batches x 2 empty recordings, %u callbacks; submit CPU p50 %.2f us p99 %.2f us\n", n,
           f->load(), times[n / 2] / 1000., times[(99 * n + 99) / 100 - 1] / 1000.);
}
int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            puts("no Mac GPU");
            return 77;
        }
        printf("GPU: %s\n", dev.name.UTF8String);
        compute(dev);
        lifecycle(dev);
        draw(dev);
        batchEvents(dev);
        reRecord(dev);
        batchRejection(dev);
        unfinishedReset(dev);
        crossQueue(dev);
        callbackOnce(dev);
        concurrent(dev);
    }
}
