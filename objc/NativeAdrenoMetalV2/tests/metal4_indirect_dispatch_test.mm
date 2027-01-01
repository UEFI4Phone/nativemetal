// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Metal/Metal.h>
#include <cassert>
#include <initializer_list>
#include <cstdio>
#include <cstring>
#ifdef NDEBUG
#error Requires assertions
#endif
#if NM_V2_HOST_TEST
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
#else
#include "../NMMetal4Queue.hpp"
#endif
int main() {
    @autoreleasepool {
#if NM_V2_HOST_TEST
        auto d = nm_v2_create_host_test_device();
#else
        auto d = MTLCreateSystemDefaultDevice();
#endif
        assert(d);
        auto queue = [d newMTL4CommandQueue];
#if NM_V2_HOST_TEST
        if (!getenv("NM_METAL4")) {
            assert(!queue);
            puts("PASS indirect off");
            return 0;
        }
#endif
        assert(queue);
        NSError *err = nil;
        auto l = [d newLibraryWithSource:@R"(
 #include <metal_stdlib>
 using namespace metal;
 kernel void produce(device uint* b[[buffer(0)]]){b[1]=2;b[2]=3;b[3]=2;}
 kernel void consume(device uint* b[[buffer(0)]], uint3 p[[thread_position_in_grid]]){
  uint i=p.x+p.y*16+p.z*128;b[i]=i+9;
 })" options:nil error:&err];
        if (!l) NSLog(@"%@", err);
        assert(l);
        auto cc = [d newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
        assert(cc);
        auto mk = [&](NSString *name) {
            auto fd = [MTL4LibraryFunctionDescriptor new];
            fd.library = l;
            fd.name = name;
            auto desc = [MTL4ComputePipelineDescriptor new];
            desc.computeFunctionDescriptor = fd;
            auto ps = [cc newComputePipelineStateWithDescriptor:desc compilerTaskOptions:nil error:&err];
            if (!ps) NSLog(@"%@", err);
            assert(ps);
            return ps;
        };
        auto writer = mk(@"produce"), reader = mk(@"consume");
        const MTLSize shape = {4, 2, 2};
        auto grid = [d newBufferWithLength:16 options:MTLResourceStorageModePrivate];
        auto output = [d newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        assert(output && grid);
        auto done = dispatch_semaphore_create(0);
#if !NM_V2_HOST_TEST
        auto verify = [&]() {
            unsigned touched = 0;
            for (unsigned i = 0; i < 1024; i++) {
                bool live = i % 16 < 8 && i / 16 % 8 < 6 && i / 128 < 4;
                touched += live;
                assert(((uint32_t *)output.contents)[i] == (live ? i + 9 : 0x73737373u));
            }
            assert(touched == 192);
        };
        nm4::Queue q([d newCommandQueue]);
        auto pool = std::make_shared<nm4::Queue::Allocator>(q);
        auto cmd = std::make_shared<nm4::Queue::Buffer>(q);
        auto ok = nm4::Error::ok;
        nm4::Queue::Arguments t(q, 1);
        assert(cmd->begin(pool) == ok);
        memset(output.contents, 0x73, 4096);
        assert(t.setAddress(0, grid, grid.gpuAddress, 16) == ok);
        assert(cmd->compute(writer, t, 1, 1) == ok);
        assert(t.setAddress(0, output, output.gpuAddress, 4096) == ok);
        for (NSUInteger off : {2ul, 8ul, NSUIntegerMax})
            assert(cmd->computeGrid(reader, t, {1, 1, 1}, shape, false, grid, off) == nm4::Error::invalid);
        assert(cmd->computeGrid(reader, t, {1, 1, 1}, shape, false, grid, 4) == ok);
        assert(cmd->end() == ok);
        assert(q.commit(cmd, ^(nm4::Error rc, NSError *e) {
            assert(rc == nm4::Error::ok && !e);
            dispatch_semaphore_signal(done);
        }) == ok);
        assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5000000000)));
        verify();
        puts("PASS bridge: GPU-generated private grid at offset 4, 192 writes/832 guards");
        grid = [d newBufferWithLength:16 options:MTLResourceStorageModePrivate];
#endif
        memset(output.contents, 0x73, 4096);
        auto a = [d newCommandAllocator];
        auto cb = [d newCommandBuffer];
        [cb beginCommandBufferWithAllocator:a];
        auto rs = [d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
        assert(rs);
        [rs addAllocation:grid];
        [rs addAllocation:output];
        [rs commit];
        [cb useResidencySet:rs];
        auto td = [MTL4ArgumentTableDescriptor new];
        td.maxBufferBindCount = 1;
        auto table = [d newArgumentTableWithDescriptor:td error:&err];
        assert(table);
        auto enc = [cb computeCommandEncoder];
        assert(enc);
        [table setAddress:grid.gpuAddress atIndex:0];
        [enc setArgumentTable:table];
        [enc setComputePipelineState:writer];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];
        enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:reader];
        [table setAddress:output.gpuAddress atIndex:0];
        [enc setArgumentTable:table];
#if NM_V2_HOST_TEST
        for (MTLGPUAddress address :
             {MTLGPUAddress(0), grid.gpuAddress + 2, grid.gpuAddress + 8, MTLGPUAddress(~3ull)}) {
            bool bad = false;
            @try {
                [enc dispatchThreadgroupsWithIndirectBuffer:address threadsPerThreadgroup:shape];
            } @catch (NSException *) { bad = true; }
            assert(bad);
        }
        bool bad = false;
        @try {
            [enc dispatchThreadsWithIndirectBuffer:grid.gpuAddress];
        } @catch (NSException *) { bad = true; }
        assert(bad);
#else
        [enc barrierAfterEncoderStages:MTLStageDispatch
                   beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];
#endif
        [enc dispatchThreadgroupsWithIndirectBuffer:grid.gpuAddress + 4 threadsPerThreadgroup:shape];
        [enc endEncoding];
        [cb endCommandBuffer];
        auto opts = [MTL4CommitOptions new];
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> f) {
            if (f.error) NSLog(@"%@", f.error);
            assert(!f.error);
            dispatch_semaphore_signal(done);
        }];
        [queue commit:&cb count:1 options:opts];
        assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5000000000)));
#if NM_V2_HOST_TEST
        puts("PASS NMV2: private indirect grid submitted, 5 negative cases rejected, no pixel execution");
#else
        verify();
        puts("PASS native Metal 4: GPU-generated private grid 192 writes/832 guards");
#endif
    }
}
