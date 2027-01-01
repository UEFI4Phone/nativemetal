// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <initializer_list>
#include <unistd.h>
#include <cassert>
#include <cstdio>
#ifdef NDEBUG
#error assertions must stay enabled
#endif
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);

int main() {
    @autoreleasepool {
        auto dev = nm_v2_create_host_test_device();
        assert(dev);
        NSError *err = nil;
        auto compiler = [dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
        if (!getenv("NM_METAL4")) {
            assert(!compiler);
            puts("PASS: Metal4 compiler disabled by default");
            return 0;
        }
        assert(compiler && !err);
        auto lib = [dev newLibraryWithSource:@R"(
#include <metal_stdlib>
using namespace metal;
kernel void k(device uint *p [[buffer(0)]], uint x [[thread_position_in_grid]]) {p[x]+=7;}
kernel void volume(device uint *p [[buffer(0)]], uint3 a [[thread_position_in_grid]]) {
    p[a.x+8*a.y+16*a.z]=a.x+1;
}
vertex float4 v(uint i [[vertex_id]]) {return float4(i==1?3:-1,i==2?3:-1,0,1);}
fragment float4 f() {return float4(1);}
)" options:nil error:&err];
        assert(lib && !err);
        auto fn = [&](NSString *name) {
            auto f = [MTL4LibraryFunctionDescriptor new];
            f.name = name;
            f.library = lib;
            return f;
        };
        auto ck = [MTL4ComputePipelineDescriptor new];
        ck.computeFunctionDescriptor = fn(@"k");
        auto plain = [compiler newComputePipelineStateWithDescriptor:ck compilerTaskOptions:nil error:&err];
        assert(plain && !err);
        ck.maxTotalThreadsPerThreadgroup = 32;
        ck.requiredThreadsPerThreadgroup = MTLSizeMake(16, 1, 1);
        auto limit = [compiler newComputePipelineStateWithDescriptor:ck
                                            dynamicLinkingDescriptor:nil
                                                 compilerTaskOptions:nil
                                                               error:&err];
        assert(limit && !err && limit.maxTotalThreadsPerThreadgroup == 32);
        assert(limit.requiredThreadsPerThreadgroup.width == 16);
        assert(plain.maxTotalThreadsPerThreadgroup > 32);
        auto desc = [MTL4ArgumentTableDescriptor new];
        desc.maxBufferBindCount = 1;
        auto args = [dev newArgumentTableWithDescriptor:desc error:&err];
        auto out = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
        assert(args && out && !err);
        [args setAddress:out.gpuAddress atIndex:0];
        auto alloc = [dev newCommandAllocator];
        auto cb = [dev newCommandBuffer];
        [cb beginCommandBufferWithAllocator:alloc];
        auto enc = [cb computeCommandEncoder];
        assert(enc);
        [enc setArgumentTable:args];
        [enc setComputePipelineState:limit];
        for (unsigned width : {8u, 32u, 48u}) {
            bool rejected = false;
            @try {
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
            } @catch (NSException *) { rejected = true; }
            assert(rejected);
        }
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
        // Shape matters even where both groups contain 16 threads.
        bool wrongShape = false;
        @try {
            [enc dispatchThreads:MTLSizeMake(4, 2, 2) threadsPerThreadgroup:MTLSizeMake(4, 2, 2)];
        } @catch (NSException *) { wrongShape = true; }
        assert(wrongShape);
        auto volume = [MTL4ComputePipelineDescriptor new];
        volume.computeFunctionDescriptor = fn(@"volume");
        volume.requiredThreadsPerThreadgroup = MTLSizeMake(4, 2, 2);
        auto volumePSO = [compiler newComputePipelineStateWithDescriptor:volume compilerTaskOptions:nil error:&err];
        assert(volumePSO && !err);
        [enc setComputePipelineState:volumePSO];
        [enc dispatchThreadgroups:MTLSizeMake(2, 1, 2) threadsPerThreadgroup:MTLSizeMake(4, 2, 2)];
        [enc dispatchThreads:MTLSizeMake(7, 2, 3) threadsPerThreadgroup:MTLSizeMake(4, 2, 2)];
        [enc endEncoding];
        [cb endCommandBuffer];
        auto q = [dev newMTL4CommandQueue];
        id<MTL4CommandBuffer> bufs[] = {cb};
        [q commit:bufs count:1];
        auto ev = [dev newSharedEvent];
        [q signalEvent:ev value:1];
        for (int i = 0; i < 5000 && ev.signaledValue < 1; i++) usleep(1000);
        assert(ev.signaledValue == 1);
        puts("PASS: constrained PSO isolated; 3 illegal widths rejected, 16 submitted");
        auto rp = [MTL4RenderPipelineDescriptor new];
        rp.vertexFunctionDescriptor = fn(@"v");
        rp.fragmentFunctionDescriptor = fn(@"f");
        rp.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        auto render = [compiler newRenderPipelineStateWithDescriptor:rp
                                            dynamicLinkingDescriptor:nil
                                                 compilerTaskOptions:nil
                                                               error:&err];
        assert(render && !err);
        __block unsigned hits = 0;
        __block id<MTL4CompilerTask> task = nil;
        auto ready = dispatch_semaphore_create(0);
        task = [compiler newRenderPipelineStateWithDescriptor:rp
                                          compilerTaskOptions:nil
                                            completionHandler:^(id<MTLRenderPipelineState> ps, NSError *e) {
                                                assert(!dispatch_semaphore_wait(
                                                    ready, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)));
                                                assert(ps && !e && task.compiler == compiler &&
                                                       task.status == MTL4CompilerTaskStatusFinished);
                                                [task waitUntilCompleted];
                                                ++hits;
                                            }];
        rp.vertexFunctionDescriptor = fn(@"k");
        dispatch_semaphore_signal(ready);
        [task waitUntilCompleted];
        assert(hits == 1);
        auto bad = [compiler newRenderPipelineStateWithDescriptor:rp
                                         dynamicLinkingDescriptor:nil
                                              compilerTaskOptions:nil
                                                completionHandler:^(id<MTLRenderPipelineState> ps, NSError *e) {
                                                    assert(!ps && e);
                                                    ++hits;
                                                }];
        [bad waitUntilCompleted];
        assert(hits == 2);
        auto ok = [compiler newComputePipelineStateWithDescriptor:ck
                                              compilerTaskOptions:nil
                                                completionHandler:^(id<MTLComputePipelineState> ps, NSError *e) {
                                                    assert(ps && !e && ps.requiredThreadsPerThreadgroup.width == 16);
                                                    ++hits;
                                                }];
        ck.requiredThreadsPerThreadgroup = MTLSizeMake(64, 1, 1);
        [ok waitUntilCompleted];
        assert(hits == 3);
        auto fail = [compiler newComputePipelineStateWithDescriptor:ck
                                           dynamicLinkingDescriptor:nil
                                                compilerTaskOptions:nil
                                                  completionHandler:^(id<MTLComputePipelineState> ps, NSError *e) {
                                                      assert(!ps && e);
                                                      ++hits;
                                                  }];
        [fail waitUntilCompleted];
        assert(hits == 4);
        puts("PASS: 4 async selectors success/error, mutation snapshots, callback self-wait, owner, exactly-once");
    }
}
