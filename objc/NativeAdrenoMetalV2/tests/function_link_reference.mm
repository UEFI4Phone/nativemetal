// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError *e = nil;
#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        if (!(x)) {                                                                                                    \
            NSLog(@"failed at %d: %@", __LINE__, e);                                                                   \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)
        CHECK(dev.supportsFunctionPointers);
        printf("GPU %s\n", dev.name.UTF8String);
        NSString *prefix = @"#include <metal_stdlib>\nusing namespace metal;\n";
        auto lib = [&](NSString *body) {
            return [dev newLibraryWithSource:[prefix stringByAppendingString:body] options:nil error:&e];
        };
        auto kernel = lib(@"kernel void probe(device uint *out [[buffer(0)]], "
                           "visible_function_table<uint(uint)> table [[buffer(1)]], "
                           "uint i [[thread_position_in_grid]]) {out[i]=table[i&1](i);}");
        CHECK(kernel);
        auto cd = [MTLComputePipelineDescriptor new];
        cd.computeFunction = [kernel newFunctionWithName:@"probe"];
        cd.supportAddingBinaryFunctions = YES;
        auto parent = [dev newComputePipelineStateWithDescriptor:cd options:0 reflection:nil error:&e];
        CHECK(parent);
        auto binary = [&](NSString *name, unsigned delta) {
            auto l = lib([NSString stringWithFormat:@"[[visible]] uint %@(uint i) {return i+%uu;}", name, delta]);
            auto fd = [MTLFunctionDescriptor functionDescriptor];
            fd.name = name;
            fd.options = MTLFunctionOptionCompileToBinary;
            return [l newFunctionWithDescriptor:fd error:&e];
        };
        auto a = binary(@"same", 7), b = binary(@"same", 31), c = binary(@"other", 101);
        CHECK(a && b && c);
        auto queue = [dev newCommandQueue];
        auto buf = [dev newBufferWithLength:32 options:MTLResourceStorageModeShared];
        id<MTLComputePipelineState> old = nil;
        for (int pass = 0; pass < 3; ++pass) {
            auto f = pass == 1 ? b : a;
            auto pso =
                pass == 2 ? old : [parent newComputePipelineStateWithAdditionalBinaryFunctions:@[ f, c ] error:&e];
            CHECK(pso);
            if (!pass) old = pso;
            auto td = [MTLVisibleFunctionTableDescriptor visibleFunctionTableDescriptor];
            td.functionCount = 2;
            auto table = [pso newVisibleFunctionTableWithDescriptor:td];
            auto h = [pso functionHandleWithFunction:f], k = [pso functionHandleWithFunction:c];
            CHECK(h && k && table);
            for (unsigned flip = 0; flip < 2; ++flip) {
                [table setFunction:h atIndex:flip];
                [table setFunction:k atIndex:!flip];
                auto cb = [queue commandBuffer];
                auto enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:buf offset:0 atIndex:0];
                [enc setVisibleFunctionTable:table atBufferIndex:1];
                [enc dispatchThreads:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                e = cb.error;
                CHECK(cb.status == MTLCommandBufferStatusCompleted);
                printf("pass=%d flip=%u:", pass, flip);
                for (unsigned i = 0; i < 8; ++i) {
                    unsigned value = ((unsigned *)buf.contents)[i];
                    printf(" %u", value);
                    CHECK(value == i + ((i & 1) == flip ? (pass == 1 ? 31 : 7) : 101));
                }
                puts("");
            }
        }
        return 0;
    }
}
