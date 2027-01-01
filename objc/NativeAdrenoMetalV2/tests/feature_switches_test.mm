// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <unistd.h>
#ifdef NDEBUG
#error Probe requires assertions
#endif
#include "../NMMeshExpansion.hpp"
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
@protocol NMMeshDeviceTest
- (id)nm_newMeshPipelineWithLoweredLibrary:(id<MTLLibrary>)lib
                                    groups:(NSUInteger)n
                                    object:(BOOL)obj
                                     error:(NSError **)e;
@end
@protocol NMMeshPlanTest
- (NSError *)encodeOn:(id<MTLCommandBuffer>)cb
                         target:(id<MTLTexture>)target
           drawMeshThreadgroups:(MTLSize)grid
    threadsPerObjectThreadgroup:(MTLSize)obj
      threadsPerMeshThreadgroup:(MTLSize)mesh
                      parameter:(uint32_t)param;
- (NSError *)validateCompleted:(id<MTLCommandBuffer>)cb;
@end
static void meshTest(id<MTLDevice> d, bool enabled) {
    NSError *err = nil;
    auto probe = (id<NMMeshDeviceTest>)d;
    assert(![probe nm_newMeshPipelineWithLoweredLibrary:nil groups:0 object:NO error:&err] && err);
    auto src = [nm_mesh::source() stringByAppendingString:@R"(
kernel void nm_mesh_generate(uint i [[threadgroup_position_in_grid]],device MeshGroup *buf [[buffer(0)]],constant uint &n [[buffer(1)]]) {
 device MeshGroup &g=buf[i]; g.count=n;
 g.pos[0]=float4(-1,-1,0,1);g.pos[1]=float4(3,-1,0,1);g.pos[2]=float4(-1,3,0,1);
 g.rgba[0]=float4(1,0,0,1);g.indices[0]=0;g.indices[1]=1;g.indices[2]=2;
}
fragment float4 nm_mesh_fragment(MeshVertex in [[stage_in]]) {return in.rgba;}
)"];
    err = nil;
    auto lib = [d newLibraryWithSource:src options:nil error:&err];
    assert(lib);
    assert(![probe nm_newMeshPipelineWithLoweredLibrary:lib groups:NSUIntegerMax object:NO error:&err] && err);
    err = nil;
    id<NMMeshPlanTest> p = [probe nm_newMeshPipelineWithLoweredLibrary:lib groups:1 object:NO error:&err];
    if (!enabled) {
        assert(!p && err);
        puts("PASS mesh disabled");
        return;
    }
    if (!p) NSLog(@"mesh: %@", err);
    assert(p);
    auto q = [d newCommandQueue];
    auto cb = [q commandBuffer];
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                   width:32
                                                                  height:32
                                                               mipmapped:NO];
    desc.usage = MTLTextureUsageRenderTarget;
    auto t = [d newTextureWithDescriptor:desc];
    auto one = MTLSizeMake(1, 1, 1);
    assert([p encodeOn:cb
                             target:t
               drawMeshThreadgroups:MTLSizeMake(2, 1, 1)
        threadsPerObjectThreadgroup:one
          threadsPerMeshThreadgroup:one
                          parameter:1]);
    err = [p encodeOn:cb
                             target:t
               drawMeshThreadgroups:one
        threadsPerObjectThreadgroup:one
          threadsPerMeshThreadgroup:one
                          parameter:1];
    if (err) NSLog(@"encode: %@", err);
    assert(!err);
    assert([p encodeOn:cb
                             target:t
               drawMeshThreadgroups:one
        threadsPerObjectThreadgroup:one
          threadsPerMeshThreadgroup:one
                          parameter:1]);
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) NSLog(@"submit: %@", cb.error);
    assert(!cb.error && ![p validateCompleted:cb]);
#ifdef NM_ON_DEVICE
    uint8_t rgba[32 * 32 * 4];
    [t getBytes:rgba bytesPerRow:128 fromRegion:MTLRegionMake2D(0, 0, 32, 32) mipmapLevel:0];
    for (unsigned i = 0; i < sizeof(rgba); i++) assert(rgba[i] == ((i % 4 == 0 || i % 4 == 3) ? 255 : 0));
    puts("PASS Mesh pixels 1024");
#else
    puts("PASS mesh via NMV2 host pipeline + commands; not pixel execution");
#endif
}
@protocol NM4Feedback
- (void)nm4_commit:(const id<MTL4CommandBuffer> *)buffers count:(NSUInteger)count completion:(void (^)(NSError *))done;
@end
static void m4Test(id<MTLDevice> d, bool enabled) {
    auto q = [d newMTL4CommandQueue];
    auto alloc = [d newCommandAllocator];
    auto cb = [d newCommandBuffer];
    NSError *e = nil;
    auto td = [MTL4ArgumentTableDescriptor new];
    td.maxBufferBindCount = 1;
    auto args = [d newArgumentTableWithDescriptor:td error:&e];
    if (!enabled) {
        assert(!q && !alloc && !cb && !args);
        puts("PASS Metal4 off");
        return;
    }
    assert(q && cb && alloc && args && !e);
    auto lib = [d
        newLibraryWithSource:
            @"#include <metal_stdlib>\nusing namespace metal; kernel void add_seven(device uint *v [[buffer(0)]],uint "
            @"i [[thread_position_in_grid]]){v[i]+=7;} vertex float4 full_screen_vertex(uint i [[vertex_id]]) {return "
            @"float4(i==1?3:-1,i==2?3:-1,0,1);} fragment float4 white_fragment(){return float4(1);}"
                     options:nil
                       error:&e];
    assert(lib);
    auto comp = [d newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&e];
    assert(comp);
    auto fd = [MTL4LibraryFunctionDescriptor new];
    fd.name = @"add_seven";
    fd.library = lib;
    auto pd = [MTL4ComputePipelineDescriptor new];
    pd.computeFunctionDescriptor = fd;
    auto kernel = [comp newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&e];
    if (!kernel) NSLog(@"compile: %@", e);
    assert(kernel && !e);
    auto again = [comp newComputePipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&e];
    assert(kernel == again);
    auto out = [d newBufferWithLength:256 options:MTLResourceStorageModeShared];
    assert(out && out.gpuAddress && out.contents);
    memset(out.contents, 0, 256);
    bool rejected = false;
    @try {
        [args setAddress:out.gpuAddress + 1 atIndex:0];
    } @catch (NSException *ex) { rejected = true; }
    assert(rejected);
    [args setAddress:out.gpuAddress atIndex:0];
    [cb beginCommandBufferWithAllocator:alloc];
    auto enc = [cb computeCommandEncoder];
    assert(enc);
    [enc setComputePipelineState:kernel];
    [enc setArgumentTable:args];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    [cb endCommandBuffer];
    rejected = false;
    @try {
        [alloc reset];
    } @catch (NSException *ex) { rejected = true; }
    assert(rejected);
    auto b2 = [d newCommandBuffer];
    [b2 beginCommandBufferWithAllocator:alloc];
    {
        auto rpd = [MTL4RenderPipelineDescriptor new];
        auto vf = [MTL4LibraryFunctionDescriptor new];
        vf.library = lib;
        vf.name = @"full_screen_vertex";
        auto ff = [MTL4LibraryFunctionDescriptor new];
        ff.library = lib;
        ff.name = @"white_fragment";
        rpd.vertexFunctionDescriptor = vf;
        rpd.fragmentFunctionDescriptor = ff;
        rpd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        e = nil;
        auto tri = [comp newRenderPipelineStateWithDescriptor:rpd compilerTaskOptions:nil error:&e];
        if (!tri) NSLog(@"Compiler test error %@", e);
        assert(tri && !e);
        auto invalid = [MTL4RenderPipelineDescriptor new];
        invalid.fragmentFunctionDescriptor = ff;
        invalid.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        e = nil;
        assert(![comp newRenderPipelineStateWithDescriptor:invalid compilerTaskOptions:nil error:&e] && e);
        rpd.vertexDescriptor.attributes[30].format = MTLVertexFormatFloat4;
        e = nil;
        assert(![comp newRenderPipelineStateWithDescriptor:rpd compilerTaskOptions:nil error:&e] && e);
        e = nil;
    }
    auto rpd = [MTLRenderPipelineDescriptor new];
    rpd.vertexFunction = [lib newFunctionWithName:@"full_screen_vertex"];
    rpd.fragmentFunction = [lib newFunctionWithName:@"white_fragment"];
    rpd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    auto tri = [d newRenderPipelineStateWithDescriptor:rpd error:&e];
    assert(tri);
    auto rt = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                 width:17
                                                                height:11
                                                             mipmapped:NO];
    rt.usage = MTLTextureUsageRenderTarget;
    auto pass = [MTL4RenderPassDescriptor new];
    auto a = pass.colorAttachments[0];
    a.texture = [d newTextureWithDescriptor:rt];
    a.loadAction = MTLLoadActionClear;
    a.storeAction = MTLStoreActionStore;
    a.clearColor = MTLClearColorMake(0, 0, 0, 1);
    auto re = [b2 renderCommandEncoderWithDescriptor:pass];
    assert(re);
    [re setRenderPipelineState:tri];
    [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [re endEncoding];
    [b2 endCommandBuffer];
    auto done = dispatch_semaphore_create(0);
    id<MTL4CommandBuffer> batch[] = {cb, b2};
    [(id<NM4Feedback>)q nm4_commit:batch
                             count:2
                        completion:^(NSError *err) {
                            assert(!err);
                            dispatch_semaphore_signal(done);
                        }];
    assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)));
#ifdef NM_ON_DEVICE
    for (unsigned i = 0; i < 64; i++) assert(((uint32_t *)out.contents)[i] == (i < 32 ? 7u : 0u));
    uint8_t rgba[17 * 11 * 4];
    [a.texture getBytes:rgba bytesPerRow:17 * 4 fromRegion:MTLRegionMake2D(0, 0, 17, 11) mipmapLevel:0];
    for (auto x : rgba) assert(x == 255);
    puts("PASS Metal4 compute and 187 pixels");
#endif
    [alloc reset];
    [cb beginCommandBufferWithAllocator:alloc];
    [cb endCommandBuffer];
    [q commit:batch count:1];
    auto ev = [d newSharedEvent];
    [q signalEvent:ev value:1];
    for (int i = 0; i < 1000 && ev.signaledValue < 1; i++) usleep(1000);
    assert(ev.signaledValue == 1);
    puts("PASS Metal4 NMV2: allocator/table, invalid binding, compute PSO reuse, triangle, 2-CB completion and signal");
}
// What an ordinary program does for every frame: one command buffer for all of them, three allocators in turn, a table
// that is larger than the kernel needs, and a reset as soon as the event of the frame was signalled. The Mac's own GPU
// runs the same, so that we know it is allowed.
static void m4Frames(id<MTLDevice> d, bool apple, bool computes) {
    constexpr unsigned frames = 60;
    NSError *e = nil;
    auto lib =
        [d newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
                                 "kernel void frame(device uint *out [[buffer(0)]], device uint *sum [[buffer(5)]],"
                                 "uint i [[thread_position_in_grid]]) { out[i] = i + 1; sum[i] += i; }"
                        options:nil
                          error:&e];
    auto kernel = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"frame"] error:&e];
    assert(kernel && !e);
    auto td = [MTL4ArgumentTableDescriptor new];
    td.maxBufferBindCount = 8;
    auto table = [d newArgumentTableWithDescriptor:td error:&e];
    auto q = [d newMTL4CommandQueue];
    auto cb = [d newCommandBuffer];
    id<MTL4CommandAllocator> allocators[3] = {
        [d newCommandAllocator], [d newCommandAllocator], [d newCommandAllocator]};
    auto out = [d newBufferWithLength:128 options:MTLResourceStorageModeShared];
    auto sum = [d newBufferWithLength:128 options:MTLResourceStorageModeShared];
    auto event = [d newSharedEvent];
    assert(table && q && cb && allocators[2] && out && sum && event && !e);
    memset(sum.contents, 0, 128);
    if (apple) {
        auto resident = [d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&e];
        [resident addAllocation:out];
        [resident addAllocation:sum];
        [resident commit];
        [q addResidencySet:resident];
    }
    [table setAddress:out.gpuAddress atIndex:0];
    [table setAddress:sum.gpuAddress atIndex:5];
    for (unsigned f = 1; f <= frames; ++f) {
        if (f > 3) assert([event waitUntilSignaledValue:f - 3 timeoutMS:5000]);
        auto allocator = allocators[f % 3];
        [allocator reset];
        [cb beginCommandBufferWithAllocator:allocator];
        auto enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:kernel];
        [enc setArgumentTable:table];
        if (apple)
            [enc barrierAfterQueueStages:MTLStageDispatch
                            beforeStages:MTLStageDispatch
                       visibilityOptions:MTL4VisibilityOptionDevice];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb endCommandBuffer];
        [q commit:&cb count:1];
        [q signalEvent:event value:f];
    }
    assert([event waitUntilSignaledValue:frames timeoutMS:5000]);
    for (unsigned i = 0; computes && i < 32; ++i)
        assert(((uint32_t *)out.contents)[i] == i + 1 && ((uint32_t *)sum.contents)[i] == frames * i);
    printf("PASS Metal4 %u frames with one command buffer on %s\n", frames, d.name.UTF8String);
}
int main() {
    @autoreleasepool {
#ifdef NM_ON_DEVICE
        setbuf(stdout, nullptr);
        auto d = MTLCreateSystemDefaultDevice();
        assert(d);
        printf("device=%s class=%s\n", d.name.UTF8String, NSStringFromClass([d class]).UTF8String);
        if (![d respondsToSelector:@selector(nm_newMeshPipelineWithLoweredLibrary:groups:object:error:)]) {
            fprintf(stderr, "NOT TESTED: this needs the NativeMetal driver\n");
            return 2;
        }
        if (getenv("NM_INDIRECT_COMMANDS") && !strcmp(getenv("NM_INDIRECT_COMMANDS"), "1")) {
            auto dev = d;
            auto queue = [dev newCommandQueue];
            NSError *err = nil;
            auto path = [[NSBundle mainBundle] pathForResource:@"indirect_commands" ofType:@"metal"];
            if (!path) path = @"indirect_commands.metal";
            auto msl = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&err];
            if (!msl) {
                NSLog(@"%@", err);
                return 2;
            }
            auto lib = [dev newLibraryWithSource:msl options:nil error:&err];
            if (!lib) {
                NSLog(@"%@", err);
                return 2;
            }
#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        if (!(x)) {                                                                                                    \
            NSLog(@"ICB failed line %d %@", __LINE__, err);                                                            \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)
#include "indirect_draws.inc"
#undef CHECK
            return 0;
        }
#else
        auto d = nm_v2_create_host_test_device();
        assert(d);
#endif
        m4Test(d, getenv("NM_METAL4") && !strcmp(getenv("NM_METAL4"), "1"));
        if (getenv("NM_METAL4") && !strcmp(getenv("NM_METAL4"), "1")) {
#ifdef NM_ON_DEVICE
            m4Frames(d, false, true);
#else
            auto mac = MTLCreateSystemDefaultDevice();
            if ([mac supportsFamily:MTLGPUFamilyMetal4]) m4Frames(mac, true, true);
            m4Frames(d, false, false);
#endif
        }
        meshTest(d, getenv("NM_MESH_SHADERS") && !strcmp(getenv("NM_MESH_SHADERS"), "1"));
    }
}
