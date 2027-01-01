// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        NSError *e = nil;
#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        if (!(x)) {                                                                                                    \
            NSLog(@"failed at %d: %@", __LINE__, e);                                                                   \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)
        auto lib = [&](NSString *body) {
            NSString *prefix = @"#include <metal_stdlib>\nusing namespace metal;\n";
            return [dev newLibraryWithSource:[prefix stringByAppendingString:body] options:nil error:&e];
        };
        auto stages = lib(@"kernel void k(device uint *x [[buffer(0)]]) {x[0]=7;}"
                           "vertex float4 v(uint i [[vertex_id]]) {return float4(float(i),0,0,1);}"
                           "fragment float4 p() {return float4(1);}");
        CHECK(stages);
        auto binary = [&](unsigned delta) {
            auto l = lib([NSString stringWithFormat:@"[[visible]] uint same(uint i) {return i+%uu;}", delta]);
            auto fd = [MTLFunctionDescriptor functionDescriptor];
            fd.name = @"same";
            fd.options = MTLFunctionOptionCompileToBinary;
            return [l newFunctionWithDescriptor:fd error:&e];
        };
        auto a = binary(7), b = binary(31);
        CHECK(a && b);
        auto cd = [MTLComputePipelineDescriptor new];
        cd.computeFunction = [stages newFunctionWithName:@"k"];
        cd.supportAddingBinaryFunctions = YES;
        auto parent = [dev newComputePipelineStateWithDescriptor:cd options:0 reflection:nil error:&e];
        CHECK(parent);
        [cd reset];
        auto x = [parent newComputePipelineStateWithAdditionalBinaryFunctions:@[ a ] error:&e];
        CHECK(x);
        auto y = [parent newComputePipelineStateWithAdditionalBinaryFunctions:@[ b ] error:&e];
        CHECK(y);
        CHECK([x functionHandleWithFunction:a] && ![x functionHandleWithFunction:b]);
        CHECK([y functionHandleWithFunction:b] && ![y functionHandleWithFunction:a]);
        CHECK(![parent functionHandleWithFunction:a]);
        CHECK(![x newComputePipelineStateWithAdditionalBinaryFunctions:@[ b ] error:&e] && e);
        puts("PASS compute snapshot, same-name isolation and collision rejection");
        e = nil;
        auto vis = lib(@"[[visible]] uint same(uint i) {return i+31u;}");
        CHECK(vis);
        auto dyn = [dev newDynamicLibrary:vis error:&e];
        CHECK(dyn);
        cd.computeFunction = [stages newFunctionWithName:@"k"];
        cd.supportAddingBinaryFunctions = YES;
        cd.preloadedLibraries = @[ dyn ];
        auto pre = [dev newComputePipelineStateWithDescriptor:cd options:0 reflection:nil error:&e];
        CHECK(pre);
        CHECK([pre functionHandleWithFunction:[vis newFunctionWithName:@"same"]]);
        CHECK(![pre functionHandleWithFunction:a]);
        cd.preloadedLibraries = @[];
        CHECK(![pre newComputePipelineStateWithAdditionalBinaryFunctions:@[ a ] error:&e] && e);
        puts("PASS preloaded library retained and distinct same-name addition rejected");
        e = nil;
        auto rd = [MTLRenderPipelineDescriptor new];
        rd.vertexFunction = [stages newFunctionWithName:@"v"];
        rd.fragmentFunction = [stages newFunctionWithName:@"p"];
        rd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        rd.supportAddingVertexBinaryFunctions = rd.supportAddingFragmentBinaryFunctions = YES;
        auto r = [dev newRenderPipelineStateWithDescriptor:rd error:&e];
        CHECK(r);
        [rd reset];
        auto extra = [MTLRenderPipelineFunctionsDescriptor new];
        extra.vertexAdditionalBinaryFunctions = @[ a ];
        extra.fragmentAdditionalBinaryFunctions = @[ b ];
        auto z = [r newRenderPipelineStateWithAdditionalBinaryFunctions:extra error:&e];
        CHECK(z);
        CHECK([z functionHandleWithFunction:a stage:MTLRenderStageVertex]);
        CHECK(![z functionHandleWithFunction:a stage:MTLRenderStageFragment]);
        CHECK([z functionHandleWithFunction:b stage:MTLRenderStageFragment]);
        CHECK(![z functionHandleWithFunction:b stage:MTLRenderStageVertex]);
        CHECK(![r functionHandleWithFunction:a stage:MTLRenderStageVertex]);
        puts("PASS vertex/fragment separation and parent preservation");
        auto tableLib = lib(@"kernel void probe(device uint *out [[buffer(0)]], "
                             "visible_function_table<uint(uint)> table [[buffer(1)]], "
                             "uint i [[thread_position_in_grid]]) {out[i]=table[i&1](i);}");
        CHECK(tableLib);
        [cd reset];
        cd.computeFunction = [tableLib newFunctionWithName:@"probe"];
        CHECK(cd.computeFunction);
        cd.supportAddingBinaryFunctions = YES;
        e = nil;
        auto unbound = [dev newComputePipelineStateWithDescriptor:cd options:0 reflection:nil error:&e];
        CHECK(!unbound && e);
        printf("LIMIT unbound VFT: %s\n", e.localizedDescription.UTF8String);
        return 0;
    }
}
