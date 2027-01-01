// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Metal/Metal.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef NDEBUG
#error archive checks must stay enabled
#endif
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" void nm_v2_binary_archive_diag_stats(uint64_t *, uint64_t *, uint64_t *, uint64_t *);
struct Stats {
    uint64_t compiles, hits, misses, rejected;
    Stats() { nm_v2_binary_archive_diag_stats(&compiles, &hits, &misses, &rejected); }
};
int main() {
    @autoreleasepool {
        auto d = nm_v2_create_host_test_device();
        assert(d);
        auto tmp = [NSURL fileURLWithPath:[NSString stringWithUTF8String:getenv("TMPDIR")] isDirectory:YES];
        auto url = [tmp URLByAppendingPathComponent:[[NSUUID UUID].UUIDString stringByAppendingString:@".nmba"]];
        auto sd = [MTL4PipelineDataSetSerializerDescriptor new];
        assert(![d newPipelineDataSetSerializerWithDescriptor:sd]);  // unsupported descriptor-only capture
        sd.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
        auto serializer = [d newPipelineDataSetSerializerWithDescriptor:sd];
        NSError *err = nil;
        if (!getenv("NM_METAL4")) {
            assert(!serializer && ![d newArchiveWithURL:url error:&err] && err);
            puts("PASS: opt-in archive disabled");
            return 0;
        }
        assert(serializer);
        assert(![serializer serializeAsPipelinesScriptWithError:&err] && err);
        err = nil;
        auto cd = [MTL4CompilerDescriptor new];
        cd.pipelineDataSetSerializer = serializer;
        auto compiler = [d newCompilerWithDescriptor:cd error:&err];
        assert(compiler && !err && compiler.pipelineDataSetSerializer == serializer);
        auto lib = [d newLibraryWithSource:@R"(
#include <metal_stdlib>
using namespace metal;
kernel void k(device uint *p [[buffer(0)]], uint i [[thread_position_in_grid]]){p[i]+=7;}
kernel void k2(device uint *p [[buffer(0)]], uint i [[thread_position_in_grid]]){p[i]+=11;}
vertex float4 v(uint i[[vertex_id]]){return float4(i==1?3:-1,i==2?3:-1,0,1);}
fragment float4 f(){return float4(1);}
)" options:nil error:&err];
        assert(lib && !err);
        auto fn = [&](NSString *name) {
            auto f = [MTL4LibraryFunctionDescriptor new];
            f.name = name;
            f.library = lib;
            return f;
        };
        auto cp = [MTL4ComputePipelineDescriptor new];
        cp.computeFunctionDescriptor = fn(@"k");
        auto rp = [MTL4RenderPipelineDescriptor new];
        rp.vertexFunctionDescriptor = fn(@"v");
        rp.fragmentFunctionDescriptor = fn(@"f");
        rp.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        auto ck = [compiler newComputePipelineStateWithDescriptor:cp compilerTaskOptions:nil error:&err];
        if (!ck) NSLog(@"capture compute %@", err);
        assert(ck && !err);
        __block bool received = false;
        auto task = [compiler newRenderPipelineStateWithDescriptor:rp
                                               compilerTaskOptions:nil
                                                 completionHandler:^(id<MTLRenderPipelineState> ps, NSError *e) {
                                                     if (!ps) NSLog(@"capture render %@", e);
                                                     assert(ps && !e);
                                                     received = true;
                                                 }];
        [task waitUntilCompleted];
        assert(received);
        auto bad = [NSURL URLWithString:@"invalid:foo"];
        assert(![serializer serializeAsArchiveAndFlushToURL:bad error:&err] && err);
        err = nil;
        assert([serializer serializeAsArchiveAndFlushToURL:url error:&err] && !err);
        NSData *data = [NSData dataWithContentsOfURL:url];
        assert(data.length > 8 && !memcmp(data.bytes, "NMBA0001", 8));
        auto a = [d newArchiveWithURL:url error:&err];
        assert(a && !err);
        // Successful flush starts a fresh archive, not an append-only list.
        auto emptyURL = [url URLByAppendingPathExtension:@"empty"];
        assert([serializer serializeAsArchiveAndFlushToURL:emptyURL error:&err] && !err);
        auto empty = [d newArchiveWithURL:emptyURL error:&err];
        assert(empty && !err);
        assert(![empty newComputePipelineStateWithDescriptor:cp error:&err] && err);
        err = nil;
        auto link = [MTL4RenderPipelineDynamicLinkingDescriptor new];
        assert(![a newRenderPipelineStateWithDescriptor:rp dynamicLinkingDescriptor:link error:&err] && err);
        err = nil;
        auto clink = [MTL4PipelineStageDynamicLinkingDescriptor new];
        assert(![a newComputePipelineStateWithDescriptor:cp dynamicLinkingDescriptor:clink error:&err] && err);
        err = nil;
        Stats before;
        auto ac = [a newComputePipelineStateWithDescriptor:cp error:&err];
        if (!ac) NSLog(@"strict compute %@", err);
        assert(ac && !err);
        auto ar = [a newRenderPipelineStateWithDescriptor:rp error:&err];
        if (!ar) NSLog(@"strict render %@", err);
        assert(ar && !err);
        Stats strict;
        assert(strict.hits == before.hits + 2 && strict.compiles == before.compiles);
        auto plain = [d newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
        assert(plain && !err);
        auto opts = [MTL4CompilerTaskOptions new];
        opts.lookupArchives = @[ empty, a ];
        assert([plain newComputePipelineStateWithDescriptor:cp compilerTaskOptions:opts error:&err] && !err);
        assert([plain newRenderPipelineStateWithDescriptor:rp compilerTaskOptions:opts error:&err] && !err);
        Stats lookup;
        assert(lookup.hits == strict.hits + 2 && lookup.compiles == before.compiles);
        cp.computeFunctionDescriptor = fn(@"k2");
        assert([plain newComputePipelineStateWithDescriptor:cp compilerTaskOptions:opts error:&err] && !err);
        Stats fallback;
        assert(fallback.misses == lookup.misses + 1);
        assert(![a newComputePipelineStateWithDescriptor:cp error:&err] && err);
        err = nil;
        rp.colorAttachments[0].writeMask = MTLColorWriteMaskRed;
        assert(![a newRenderPipelineStateWithDescriptor:rp error:&err] && err);
        err = nil;
        Stats refused;
        assert(refused.rejected == fallback.rejected + 2 && refused.compiles == fallback.compiles);
        auto broken = [url URLByAppendingPathExtension:@"bad"];
        assert([[data subdataWithRange:NSMakeRange(0, 8)] writeToURL:broken atomically:YES]);
        assert(![d newArchiveWithURL:broken error:&err] && err);
        err = nil;
        auto invalid = [url URLByAppendingPathExtension:@"foreign"];
        NSData *foreign = [@"not an NMBA archive" dataUsingEncoding:NSUTF8StringEncoding];
        assert([foreign writeToURL:invalid atomically:YES]);
        assert(![d newArchiveWithURL:invalid error:&err] && err);
        puts("PASS: post-flush empty, multi-archive lookup, non-NMBA and dynamic linking rejected");
        printf("PASS: NMBA %lu bytes, 2 strict + 2 lookup hits, no AIR recompile, 1 fallback, 2 fail-on-miss, "
               "truncated rejected\n",
               (unsigned long)data.length);
    }
}
