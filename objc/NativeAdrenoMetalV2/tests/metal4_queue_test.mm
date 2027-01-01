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
        concurrent(dev);
    }
}
