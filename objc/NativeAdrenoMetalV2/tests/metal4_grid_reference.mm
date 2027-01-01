// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Metal/Metal.h>
#include "../NMMetal4Queue.hpp"
#include <cassert>
#include <cstdio>
int main() {
    @autoreleasepool {
        auto d = MTLCreateSystemDefaultDevice();
        NSError *e = nil;
        assert(d);
        auto l = [d newLibraryWithSource:@R"(
 #include <metal_stdlib>
 using namespace metal;
 kernel void mark(device uint* out[[buffer(0)]],uint3 pos[[thread_position_in_grid]]){
  uint i=pos.x+pos.y*32+pos.z*512;out[i]=0x12340000u+i;
 })" options:nil error:&e];
        if (!l) NSLog(@"%@", e);
        assert(l);
        auto p = nm4::Compiler(d).compute(l, @"mark", &e);
        assert(p);
        nm4::Queue q([d newCommandQueue]);
        auto pool = std::make_shared<nm4::Queue::Allocator>(q);
        auto buffer = [d newBufferWithLength:4 * 4096 options:MTLResourceStorageModeShared];
        auto ok = nm4::Error::ok, invalid = nm4::Error::invalid;
        nm4::Queue::Arguments t(q, 1);
        assert(t.setAddress(0, buffer, buffer.gpuAddress, buffer.length) == ok);
        for (bool exact : {false, true}) {
            memset(buffer.contents, 0xc7, buffer.length);
            auto cmd = std::make_shared<nm4::Queue::Buffer>(q);
            assert(cmd->begin(pool) == ok);
            MTLSize shape = {4, 2, 2}, grid = exact ? MTLSizeMake(13, 5, 3) : MTLSizeMake(4, 4, 2);
            assert(cmd->computeGrid(p, t, grid, {4, 0, 2}, exact) == invalid);
            assert(cmd->computeGrid(p, t, grid, {128, 128, 128}, exact) == invalid);
            assert(cmd->computeGrid(p, t, {1, 1, NSUIntegerMax}, shape, exact) == invalid);
            assert(cmd->computeGrid(p, t, grid, shape, exact) == ok);
            assert(cmd->end() == ok);
            auto done = dispatch_semaphore_create(0);
            assert(q.commit(cmd, ^(nm4::Error rc, NSError *err) {
                assert(!err && rc == nm4::Error::ok);
                dispatch_semaphore_signal(done);
            }) == ok);
            assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5000000000)));
            unsigned touched = 0;
            for (unsigned i = 0; i < 4096; i++) {
                unsigned x = i % 32, y = i / 32 % 16, z = i / 512;
                bool live = exact ? (x < 13 && y < 5 && z < 3) : (x < 16 && y < 8 && z < 4);
                assert(((uint32_t *)buffer.contents)[i] == (live ? 0x12340000u + i : 0xc7c7c7c7u));
                touched += live;
            }
            printf("PASS %s 3D: %u writes, %u intact guards\n", exact ? "exact" : "group", touched, 4096 - touched);
        }
    }
}
