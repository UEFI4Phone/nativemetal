// SPDX-License-Identifier: BSD-2-Clause-Patent
// Apple Metal4 compiler vs bridge translation, separate PSOs and shared submit oracle.
#include "../NMMetal4Queue.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>
#ifdef NDEBUG
#error requires live assertions
#endif
int main() {
    @autoreleasepool {
        auto d = MTLCreateSystemDefaultDevice();
        assert(d);
        NSError *e = nil;
        auto native = [d newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&e];
        assert(native && !e);
        auto queue = [d newCommandQueue];
        assert(queue);
        nm4::Compiler bridge(d);
        id<MTLLibrary> libraries[2];
        for (unsigned i = 0; i < 2; ++i) {
            NSString *src = [NSString stringWithFormat:@R"(
#include <metal_stdlib>
using namespace metal;
constant uint factor [[function_constant(0)]];
kernel void same(device uint *p [[buffer(0)]], uint x [[thread_position_in_grid]]) {
    p[x] = factor*(x+1)+%uu;
})", 17 * i];
            libraries[i] = [d newLibraryWithSource:src options:nil error:&e];
            assert(libraries[i] && !e);
        }
        const uint32_t factors[] = {9, 13, 9};
        for (unsigned round = 0; round < 3; ++round)
            for (unsigned i = 0; i < 2; ++i) {
                auto base = [MTL4LibraryFunctionDescriptor new];
                base.library = libraries[i];
                base.name = @"same";
                auto spec = [MTL4SpecializedFunctionDescriptor new];
                spec.functionDescriptor = base;
                auto cv = [MTLFunctionConstantValues new];
                uint32_t m = factors[round];
                [cv setConstantValue:&m type:MTLDataTypeUInt atIndex:0];
                spec.constantValues = cv;
                auto cd = [MTL4ComputePipelineDescriptor new];
                cd.computeFunctionDescriptor = spec;
                auto a = [native newComputePipelineStateWithDescriptor:cd compilerTaskOptions:nil error:&e];
                if (!a) NSLog(@"%@", e);
                assert(a && !e);
                auto b = bridge.computePipeline(cd, nil, &e);
                if (!b) NSLog(@"%@", e);
                assert(b && !e);
                auto execute = [&](id<MTLComputePipelineState> ps) {
                    auto out = [d newBufferWithLength:128 options:MTLResourceStorageModeShared];
                    memset(out.contents, 0xff, 128);
                    auto cb = [queue commandBuffer];
                    auto enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:ps];
                    [enc setBuffer:out offset:0 atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    assert(!cb.error);
                    return out;
                };
                auto x = execute(a), y = execute(b);
                assert(!memcmp(x.contents, y.contents, 128));
                for (unsigned j = 0; j < 32; ++j) assert(((uint32_t *)y.contents)[j] == m * (j + 1) + 17 * i);
            }
        puts("PASS: Apple MTL4Compiler vs bridge vs CPU: same-name libraries, constants 9/13/9, 768/768 bytes");
    }
}
