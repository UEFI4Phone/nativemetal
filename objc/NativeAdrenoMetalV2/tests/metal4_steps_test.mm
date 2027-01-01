// SPDX-License-Identifier: BSD-2-Clause-Patent
// The second list: things that real Metal 4 programs use and that metal4_frame_test.mm does not try.
// Each step has its own command buffer, so one refused step does not disturb the next one.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstring>
#include <functional>
#include <vector>
#if NM_V2_HOST_TEST
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
#endif
static int bad, all;
#if NM_V2_HOST_TEST
constexpr bool kDriver = true;
#else
constexpr bool kDriver = false;  // on Apple's GPU
#endif
// What we do not have yet. Take a step out of this list when it works.
static const char *const kMissing[] = {"one pipeline for several color formats (specialization)",
                                       "one pass recorded in two parts (suspend and resume)",
                                       "thread count from a buffer", "timestamps inside a command buffer"};
static bool missing(const char *name) {
    for (auto m : kMissing)
        if (kDriver && !strcmp(m, name)) return true;
    return false;
}
static void need(bool ok, NSString *why) {
    if (!ok) [NSException raise:@"x" format:@"%@", why];
}
static void step(const char *name, std::function<void()> f) {
    ++all;
    fflush(stdout);
    @autoreleasepool {
        @try {
            f();
            printf("  ok       %s\n", name);
            if (missing(name)) {
                printf("  works now, take it out of kMissing: %s\n", name);
                ++bad;
            }
        } @catch (NSException *e) {
            printf("  REFUSED  %s: %s\n", name, [[e.reason componentsSeparatedByString:@"\n"][0] UTF8String]);
            if (!missing(name)) ++bad;
        }
    }
}
static NSString *src = @R"(#include <metal_stdlib>
using namespace metal;
constant bool red [[function_constant(0)]];
struct V { float4 p [[position]]; float2 uv; };
vertex float4 depthv(uint i [[vertex_id]], device const float4 *p [[buffer(0)]]) { return p[i]; }
vertex V fullv(uint i [[vertex_id]]) { float2 p = float2(i == 1 ? 3 : -1, i == 2 ? 3 : -1); return {float4(p, .5, 1), p * .5 + .5}; }
struct L { float4 p [[position]]; uint layer [[render_target_array_index]]; };
vertex L layerv(uint i [[vertex_id]], uint n [[instance_id]]) { float2 p = float2(i == 1 ? 3 : -1, i == 2 ? 3 : -1); return {float4(p, .5, 1), n}; }
fragment float4 white() { return 1; }
fragment float4 constf() { return red ? float4(1, 0, 0, 1) : float4(0, 1, 0, 1); }
struct Five { float4 a [[color(0)]], b [[color(1)]], c [[color(2)]], d [[color(3)]], e [[color(4)]]; };
fragment Five five() { return {1, 1, 1, 1, 1}; }
struct Gap { float4 a [[color(0)]], c [[color(2)]]; };
fragment Gap gap() { return {1, 1}; }
struct In { float3 p [[attribute(0)]]; float2 uv [[attribute(1)]]; };
vertex V inv(In i [[stage_in]]) { return {float4(i.p, 1), i.uv}; }
struct Material { texture2d<float> t; sampler s; constant float4 *color; };
fragment float4 bindless(V v [[stage_in]], constant Material *m [[buffer(0)]]) { return m[1].t.sample(m[1].s, v.uv) * *m[1].color; }
fragment float4 texf(V v [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) { return t.sample(s, v.uv); }
fragment float4 fetch(float4 c [[color(0)]]) { return c * .5; }
kernel void tg(uint i [[thread_index_in_threadgroup]], threadgroup float *t [[threadgroup(0)]], device float *o [[buffer(0)]]) { t[i] = i; threadgroup_barrier(mem_flags::mem_threadgroup); o[i] = t[63 - i]; }
kernel void plain(uint i [[thread_position_in_grid]], device float *o [[buffer(0)]]) { o[i] = i; }
kernel void writet(uint2 i [[thread_position_in_grid]], texture2d<float, access::write> o [[texture(0)]]) { o.write(1, i); }
)";
static void run(id<MTLDevice> d, bool apple) {
    printf("\n== %s\n", apple ? "Apple's own Metal 4" : "NativeMetal");
    NSError *e = nil;
    auto q = [d newMTL4CommandQueue];
    auto comp = [d newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&e];
    auto lo = [MTLCompileOptions new];
    auto lib = [d newLibraryWithSource:src options:lo error:&e];
    if (!lib) {
        NSLog(@"%@", e);
        exit(1);
    }
    auto rset = [d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&e];
    if (rset) { [q addResidencySet:rset]; }
    auto keep = [&](id<MTLAllocation> a) {
        if (a && rset) @synchronized(rset) {
                [rset addAllocation:a];
                [rset commit];
            }
    };
    auto tex = [&](MTLTextureType type, MTLPixelFormat f, int w, int h, int layers, int mips, int samples,
                   bool memoryless) {
        auto t = [MTLTextureDescriptor new];
        t.textureType = type;
        t.pixelFormat = f;
        t.width = w;
        t.height = h;
        if (type == MTLTextureType3D)
            t.depth = layers;
        else if (type == MTLTextureType2DArray)
            t.arrayLength = layers;
        t.mipmapLevelCount = mips;
        t.sampleCount = samples;
        t.storageMode = memoryless ? MTLStorageModeMemoryless : MTLStorageModePrivate;
        t.usage = MTLTextureUsageRenderTarget |
                  (memoryless ? 0
                              : MTLTextureUsageShaderRead |
                                    (samples == 1 && f == MTLPixelFormatRGBA8Unorm ? MTLTextureUsageShaderWrite : 0));
        auto r = [d newTextureWithDescriptor:t];
        need(r, @"no texture");
        if (!memoryless) keep(r);
        return r;
    };
    auto buf = [&](size_t n) {
        auto b = [d newBufferWithLength:n options:0];
        keep(b);
        return b;
    };
    const auto C = MTLPixelFormatRGBA8Unorm, D = MTLPixelFormatDepth32Float;
    const auto T2 = MTLTextureType2D;
    auto color = tex(T2, C, 64, 64, 1, 1, 1, false), img = tex(T2, C, 64, 64, 1, 1, 1, false);
    auto data = buf(65536);
    auto sd = [MTLSamplerDescriptor new];
    sd.supportArgumentBuffers = YES;
    auto sm = [d newSamplerStateWithDescriptor:sd];
    auto fn = [&](NSString *n) {
        auto f = [MTL4LibraryFunctionDescriptor new];
        f.name = n;
        f.library = lib;
        return f;
    };
    auto desc = [&](NSString *v, NSString *f, std::vector<MTLPixelFormat> c, int samples = 1) {
        auto r = [MTL4RenderPipelineDescriptor new];
        r.vertexFunctionDescriptor = fn(v);
        if (f) r.fragmentFunctionDescriptor = fn(f);
        for (unsigned i = 0; i < c.size(); ++i) r.colorAttachments[i].pixelFormat = c[i];
        r.rasterSampleCount = samples;
        return r;
    };
    auto make = [&](MTL4RenderPipelineDescriptor *r) {
        NSError *x = nil;
        auto p = [comp newRenderPipelineStateWithDescriptor:r compilerTaskOptions:nil error:&x];
        need(p, x.localizedDescription ?: @"nil");
        return p;
    };
    auto table = [&](int nb, int nt, int ns) {
        auto a = [MTL4ArgumentTableDescriptor new];
        a.maxBufferBindCount = nb;
        a.maxTextureBindCount = nt;
        a.maxSamplerStateBindCount = ns;
        NSError *x = nil;
        auto t = [d newArgumentTableWithDescriptor:a error:&x];
        need(t, x.localizedDescription);
        return t;
    };
    auto submit = [&](std::function<void(id<MTL4CommandBuffer>)> f) {
        auto al = [d newCommandAllocator];
        auto cb = [d newCommandBuffer];
        [cb beginCommandBufferWithAllocator:al];
        f(cb);
        [cb endCommandBuffer];
        auto s = dispatch_semaphore_create(0);
        __block NSString *err = nil;
        auto o = [MTL4CommitOptions new];
        [o addFeedbackHandler:^(id<MTL4CommitFeedback> x) {
            err = x.error.localizedDescription;
            dispatch_semaphore_signal(s);
        }];
        [q commit:&cb count:1 options:o];
        need(!dispatch_semaphore_wait(s, dispatch_time(DISPATCH_TIME_NOW, 5000000000)), @"never finished");
        need(!err, err);
    };
    auto c0 = [&](id<MTLTexture> t) {
        auto p = [MTL4RenderPassDescriptor new];
        p.colorAttachments[0].texture = t;
        p.colorAttachments[0].loadAction = MTLLoadActionClear;
        p.colorAttachments[0].storeAction = MTLStoreActionStore;
        return p;
    };
    auto draw = [&](MTL4RenderPassDescriptor *p, id<MTLRenderPipelineState> s, int inst = 1,
                    id<MTL4ArgumentTable> t = nil) {
        submit([&](id<MTL4CommandBuffer> cb) {
            auto en = [cb renderCommandEncoderWithDescriptor:p];
            need(en, @"no encoder");
            [en setRenderPipelineState:s];
            if (t) [en setArgumentTable:t atStages:MTLRenderStageVertex | MTLRenderStageFragment];
            [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:inst];
            [en endEncoding];
        });
    };
    auto white = make(desc(@"fullv", @"white", {C}));
    puts(" targets");
    step("shadow cascade: depth into slice 2 of an array", [&] {
        auto t = tex(MTLTextureType2DArray, D, 64, 64, 4, 1, 1, false);
        auto p = [MTL4RenderPassDescriptor new];
        p.depthAttachment.texture = t;
        p.depthAttachment.slice = 2;
        p.depthAttachment.loadAction = MTLLoadActionClear;
        p.depthAttachment.storeAction = MTLStoreActionStore;
        auto a = table(1, 0, 0);
        [a setAddress:data.gpuAddress atIndex:0];
        draw(p, make(desc(@"depthv", nil, {})), 1, a);
    });
    step("bloom: color into mip level 1", [&] {
        auto p = c0(tex(T2, C, 64, 64, 1, 3, 1, false));
        p.colorAttachments[0].level = 1;
        draw(p, white);
    });
    step("reflection: color into one face of a cube", [&] {
        auto p = c0(tex(MTLTextureTypeCube, C, 64, 64, 1, 1, 1, false));
        p.colorAttachments[0].slice = 3;
        draw(p, white);
    });
    step("color into plane 5 of a 3D texture", [&] {
        auto p = c0(tex(MTLTextureType3D, C, 32, 32, 16, 1, 1, false));
        p.colorAttachments[0].depthPlane = 5;
        draw(p, white);
    });
    step("the same slice through a texture view", [&] {
        auto t = tex(MTLTextureType2DArray, C, 64, 64, 4, 1, 1, false);
        draw(c0([t newTextureViewWithPixelFormat:C textureType:T2 levels:NSMakeRange(0, 1) slices:NSMakeRange(2, 1)]),
             white);
    });
    step("five colors", [&] {
        auto p = c0(color);
        for (int i = 1; i < 5; ++i) {
            p.colorAttachments[i].texture = tex(T2, C, 64, 64, 1, 1, 1, false);
            p.colorAttachments[i].loadAction = MTLLoadActionClear;
            p.colorAttachments[i].storeAction = MTLStoreActionStore;
        }
        draw(p, make(desc(@"fullv", @"five", {C, C, C, C, C})));
    });
    step("colors 0 and 2, nothing at 1", [&] {
        auto p = c0(color);
        p.colorAttachments[2].texture = tex(T2, C, 64, 64, 1, 1, 1, false);
        p.colorAttachments[2].loadAction = MTLLoadActionClear;
        p.colorAttachments[2].storeAction = MTLStoreActionStore;
        draw(p, make(desc(@"fullv", @"gap", {C, MTLPixelFormatInvalid, C})));
    });
    step("two layers in one pass", [&] {
        auto p = c0(tex(MTLTextureType2DArray, C, 64, 64, 2, 1, 1, false));
        p.renderTargetArrayLength = 2;
        auto r = desc(@"layerv", @"white", {C});
        r.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
        draw(p, make(r), 2);
    });
    step("4 samples, resolved", [&] {
        auto p = c0(tex(MTLTextureType2DMultisample, C, 64, 64, 1, 1, 4, false));
        p.colorAttachments[0].resolveTexture = color;
        p.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        draw(p, make(desc(@"fullv", @"white", {C}, 4)));
    });
    step("4 samples, resolved, memoryless", [&] {
        auto p = c0(tex(MTLTextureType2DMultisample, C, 64, 64, 1, 1, 4, true));
        p.colorAttachments[0].resolveTexture = color;
        p.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        draw(p, make(desc(@"fullv", @"white", {C}, 4)));
    });
    step("memoryless depth", [&] {
        auto p = c0(color);
        p.depthAttachment.texture = tex(T2, D, 64, 64, 1, 1, 1, true);
        p.depthAttachment.loadAction = MTLLoadActionClear;
        draw(p, white);
    });
    step("depth and stencil together", [&] {
        auto p = c0(color);
        auto t = tex(T2, MTLPixelFormatDepth32Float_Stencil8, 64, 64, 1, 1, 1, false);
        p.depthAttachment.texture = t;
        p.stencilAttachment.texture = t;
        p.depthAttachment.loadAction = MTLLoadActionClear;
        p.stencilAttachment.loadAction = MTLLoadActionClear;
        draw(p, white);
    });
    step("reading the pixel below (programmable blending)",
         [&] { draw(c0(color), make(desc(@"fullv", @"fetch", {C}))); });
    puts(" pipelines");
    step("function constants", [&] {
        auto r = desc(@"fullv", nil, {C});
        auto s = [MTL4SpecializedFunctionDescriptor new];
        s.functionDescriptor = fn(@"constf");
        auto c = [MTLFunctionConstantValues new];
        bool y = true;
        [c setConstantValue:&y type:MTLDataTypeBool atIndex:0];
        s.constantValues = c;
        r.fragmentFunctionDescriptor = s;
        draw(c0(color), make(r));
    });
    step("vertex layout (stage_in)", [&] {
        auto r = desc(@"inv", @"white", {C});
        auto v = [MTLVertexDescriptor new];
        v.attributes[0].format = MTLVertexFormatFloat3;
        v.attributes[1].format = MTLVertexFormatFloat2;
        v.attributes[1].offset = 12;
        v.layouts[0].stride = 20;
        r.vertexDescriptor = v;
        auto a = table(1, 0, 0);
        [a setAddress:data.gpuAddress atIndex:0];
        draw(c0(color), make(r), 1, a);
    });
    step("pipeline compiled in the background", [&] {
        auto s = dispatch_semaphore_create(0);
        __block id<MTLRenderPipelineState> p = nil;
        [comp newRenderPipelineStateWithDescriptor:desc(@"fullv", @"white", {C})
                               compilerTaskOptions:nil
                                 completionHandler:^(id<MTLRenderPipelineState> x, NSError *) {
                                     p = x;
                                     dispatch_semaphore_signal(s);
                                 }];
        need(!dispatch_semaphore_wait(s, dispatch_time(DISPATCH_TIME_NOW, 10000000000)) && p, @"no pipeline");
        draw(c0(color), p);
    });
    step("library compiled in the background", [&] {
        auto ld = [MTL4LibraryDescriptor new];
        ld.source = src;
        auto s = dispatch_semaphore_create(0);
        __block id<MTLLibrary> p = nil;
        [comp newLibraryWithDescriptor:ld
                     completionHandler:^(id<MTLLibrary> x, NSError *) {
                         p = x;
                         dispatch_semaphore_signal(s);
                     }];
        need(!dispatch_semaphore_wait(s, dispatch_time(DISPATCH_TIME_NOW, 10000000000)) && p, @"no library");
    });
    step("one pipeline for several color formats (specialization)", [&] {
        auto r = desc(@"fullv", @"white", {MTLPixelFormatUnspecialized});
        r.colorAttachments[0].writeMask = MTLColorWriteMaskUnspecialized;
        r.colorAttachments[0].blendingState = MTL4BlendStateUnspecialized;
        auto base = make(r);
        auto f = desc(@"fullv", @"white", {C});
        NSError *x = nil;
        auto p = [comp newRenderPipelineStateBySpecializationWithDescriptor:f pipeline:base error:&x];
        need(p, x.localizedDescription ?: @"nil");
        draw(c0(color), p);
    });
    puts(" bindings");
    step("materials in a buffer (texture, sampler and pointer inside)", [&] {
        auto m = buf(256);
        struct M {
            MTLResourceID t, s;
            uint64_t c;
        };
        auto x = (M *)m.contents;
        x[1] = {img.gpuResourceID, sm.gpuResourceID, data.gpuAddress};
        auto a = table(1, 0, 0);
        [a setAddress:m.gpuAddress atIndex:0];
        draw(c0(color), make(desc(@"fullv", @"bindless", {C})), 1, a);
    });
    step("address 0 to empty a slot", [&] {
        auto a = table(2, 0, 0);
        [a setAddress:data.gpuAddress atIndex:1];
        [a setAddress:0 atIndex:1];
        draw(c0(color), white, 1, a);
    });
    step("a new buffer for each draw, 200 draws", [&] {
        auto a = table(1, 0, 0);
        auto p = [MTL4RenderPassDescriptor new];
        p.depthAttachment.texture = tex(T2, D, 64, 64, 1, 1, 1, false);
        p.depthAttachment.loadAction = MTLLoadActionClear;
        auto s = make(desc(@"depthv", nil, {}));
        submit([&](id<MTL4CommandBuffer> cb) {
            auto en = [cb renderCommandEncoderWithDescriptor:p];
            need(en, @"no encoder");
            [en setRenderPipelineState:s];
            [en setArgumentTable:a atStages:MTLRenderStageVertex];
            for (int i = 0; i < 200; ++i) {
                [a setAddress:buf(4096).gpuAddress atIndex:0];
                [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }
            [en endEncoding];
        });
    });
    puts(" encoders");
    step("occlusion query", [&] {
        auto p = c0(color);
        p.visibilityResultBuffer = buf(64);
        submit([&](id<MTL4CommandBuffer> cb) {
            auto en = [cb renderCommandEncoderWithDescriptor:p];
            need(en, @"no encoder");
            [en setRenderPipelineState:white];
            [en setVisibilityResultMode:MTLVisibilityResultModeCounting offset:8];
            [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [en setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
            [en endEncoding];
        });
        if (apple) need(((uint64_t *)p.visibilityResultBuffer.contents)[1] == 4096, @"wrong count");
    });
    step("one pass recorded in two parts (suspend and resume)", [&] {
        auto al = [d newCommandAllocator], al2 = [d newCommandAllocator];
        id<MTL4CommandBuffer> cb[2] = {[d newCommandBuffer], [d newCommandBuffer]};
        for (int i = 0; i < 2; ++i) {
            [cb[i] beginCommandBufferWithAllocator:i ? al2 : al];
            auto en = [cb[i] renderCommandEncoderWithDescriptor:c0(color)
                                                        options:i ? MTL4RenderEncoderOptionResuming
                                                                  : MTL4RenderEncoderOptionSuspending];
            [en setRenderPipelineState:white];
            [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [en endEncoding];
            [cb[i] endCommandBuffer];
        }
        [q commit:cb count:2];
        auto ev = [d newSharedEvent];
        [q signalEvent:ev value:1];
        need([ev waitUntilSignaledValue:1 timeoutMS:5000], @"never finished");
    });
    step("store action decided at the end of the pass", [&] {
        auto p = c0(color);
        p.colorAttachments[0].storeAction = MTLStoreActionUnknown;
        submit([&](id<MTL4CommandBuffer> cb) {
            auto en = [cb renderCommandEncoderWithDescriptor:p];
            need(en, @"no encoder");
            [en setRenderPipelineState:white];
            [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [en setColorStoreAction:MTLStoreActionStore atIndex:0];
            [en endEncoding];
        });
    });
    step("names and groups for debugging", [&] {
        submit([&](id<MTL4CommandBuffer> cb) {
            cb.label = @"frame";
            [cb pushDebugGroup:@"scene"];
            auto en = [cb renderCommandEncoderWithDescriptor:c0(color)];
            need(en, @"no encoder");
            en.label = @"main";
            [en pushDebugGroup:@"a"];
            [en insertDebugSignpost:@"b"];
            [en setRenderPipelineState:white];
            [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [en popDebugGroup];
            [en endEncoding];
            [cb popDebugGroup];
        });
    });
    step("barrier that names every stage of both sides", [&] {
        submit([&](id<MTL4CommandBuffer> cb) {
            auto en = [cb renderCommandEncoderWithDescriptor:c0(color)];
            need(en, @"no encoder");
            [en barrierAfterQueueStages:MTLStageDispatch | MTLStageBlit | MTLStageAccelerationStructure | MTLStageTile |
                                        MTLStageMesh
                           beforeStages:MTLStageVertex | MTLStageFragment
                      visibilityOptions:MTL4VisibilityOptionDevice];
            [en setRenderPipelineState:white];
            [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [en endEncoding];
        });
    });
    puts(" compute");
    auto cps = [&](NSString *n) {
        auto c = [MTL4ComputePipelineDescriptor new];
        c.computeFunctionDescriptor = fn(n);
        NSError *x = nil;
        auto p = [comp newComputePipelineStateWithDescriptor:c compilerTaskOptions:nil error:&x];
        need(p, x.localizedDescription ?: @"nil");
        return p;
    };
    step("threadgroup memory", [&] {
        auto p = cps(@"tg");
        auto a = table(1, 0, 0);
        auto o = buf(1024);
        [a setAddress:o.gpuAddress atIndex:0];
        submit([&](id<MTL4CommandBuffer> cb) {
            auto en = [cb computeCommandEncoder];
            [en setComputePipelineState:p];
            [en setArgumentTable:a];
            [en setThreadgroupMemoryLength:256 atIndex:0];
            [en dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [en endEncoding];
        });
        if (apple) need(((float *)o.contents)[3] == 60, @"wrong result");
    });
    step("grid that is no multiple of the group", [&] {
        auto p = cps(@"plain");
        auto a = table(1, 0, 0);
        [a setAddress:buf(1024).gpuAddress atIndex:0];
        submit([&](id<MTL4CommandBuffer> cb) {
            auto en = [cb computeCommandEncoder];
            [en setComputePipelineState:p];
            [en setArgumentTable:a];
            [en dispatchThreads:MTLSizeMake(100, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [en endEncoding];
        });
    });
    step("thread count from a buffer", [&] {
        auto p = cps(@"plain");
        auto a = table(1, 0, 0);
        [a setAddress:buf(1024).gpuAddress atIndex:0];
        auto i = buf(64);
        uint32_t v[6] = {100, 1, 1, 32, 1, 1};
        memcpy(i.contents, v, 24);
        submit([&](id<MTL4CommandBuffer> cb) {
            auto en = [cb computeCommandEncoder];
            [en setComputePipelineState:p];
            [en setArgumentTable:a];
            [en dispatchThreadsWithIndirectBuffer:i.gpuAddress];
            [en endEncoding];
        });
    });
    step("compute, copies, barrier and mipmaps in one encoder", [&] {
        auto p = cps(@"writet");
        auto a = table(0, 1, 0);
        [a setTexture:img.gpuResourceID atIndex:0];
        auto t = tex(T2, C, 64, 64, 1, 3, 1, false);
        submit([&](id<MTL4CommandBuffer> cb) {
            auto en = [cb computeCommandEncoder];
            [en setComputePipelineState:p];
            [en setArgumentTable:a];
            [en dispatchThreads:MTLSizeMake(64, 64, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [en barrierAfterEncoderStages:MTLStageDispatch
                      beforeEncoderStages:MTLStageBlit
                        visibilityOptions:MTL4VisibilityOptionDevice];
            [en copyFromTexture:img
                      sourceSlice:0
                      sourceLevel:0
                     sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(64, 64, 1)
                        toTexture:t
                 destinationSlice:0
                 destinationLevel:0
                destinationOrigin:MTLOriginMake(0, 0, 0)];
            [en barrierAfterEncoderStages:MTLStageBlit
                      beforeEncoderStages:MTLStageBlit
                        visibilityOptions:MTL4VisibilityOptionDevice];
            [en generateMipmapsForTexture:t];
            [en copyFromBuffer:data
                       sourceOffset:0
                  sourceBytesPerRow:256
                sourceBytesPerImage:0
                         sourceSize:MTLSizeMake(64, 64, 1)
                          toTexture:img
                   destinationSlice:0
                   destinationLevel:0
                  destinationOrigin:MTLOriginMake(0, 0, 0)];
            [en fillBuffer:data range:NSMakeRange(0, 256) value:1];
            [en endEncoding];
        });
    });
    step("a refused pass is reported, not silently lost", [&] {
        auto p = c0(tex(T2, C, 64, 64, 1, 3, 1, false));
        p.colorAttachments[0].level = 1;
        bool lost = false;
        submit([&](id<MTL4CommandBuffer> cb) {
            auto en = [cb renderCommandEncoderWithDescriptor:p];
            lost = !en;
            [en setRenderPipelineState:white];
            [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [en endEncoding];
        });
        need(!lost, @"the encoder was nil, the commit still reported success");
    });
    puts(" queue and measuring");
    step("several command buffers in one commit", [&] {
        id<MTL4CommandBuffer> cb[3];
        NSMutableArray *k = [NSMutableArray new];
        for (auto &x : cb) {
            x = [d newCommandBuffer];
            auto al = [d newCommandAllocator];
            [k addObject:al];
            [x beginCommandBufferWithAllocator:al];
            auto en = [x renderCommandEncoderWithDescriptor:c0(color)];
            [en setRenderPipelineState:white];
            [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [en endEncoding];
            [x endCommandBuffer];
        }
        [q commit:cb count:3];
        auto ev = [d newSharedEvent];
        [q signalEvent:ev value:1];
        need([ev waitUntilSignaledValue:1 timeoutMS:5000], @"never finished");
    });
    step("GPU time of a frame from the commit", [&] {
        auto al = [d newCommandAllocator];
        auto cb = [d newCommandBuffer];
        [cb beginCommandBufferWithAllocator:al];
        auto en = [cb renderCommandEncoderWithDescriptor:c0(color)];
        need(en, @"no encoder");
        [en setRenderPipelineState:white];
        [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [en endEncoding];
        [cb endCommandBuffer];
        auto s = dispatch_semaphore_create(0);
        __block bool good = false;
        auto o = [MTL4CommitOptions new];
        [o addFeedbackHandler:^(id<MTL4CommitFeedback> x) {
            good = x.GPUEndTime >= x.GPUStartTime && x.GPUStartTime > 0;
            dispatch_semaphore_signal(s);
        }];
        [q commit:&cb count:1 options:o];
        dispatch_semaphore_wait(s, dispatch_time(DISPATCH_TIME_NOW, 5000000000));
        need(good || !apple, @"no times");
    });
    step("timestamps inside a command buffer", [&] {
        auto h = [MTL4CounterHeapDescriptor new];
        h.type = MTL4CounterHeapTypeTimestamp;
        h.count = 4;
        NSError *x = nil;
        auto heap = [d newCounterHeapWithDescriptor:h error:&x];
        need(heap, x.localizedDescription ?: @"no heap");
        submit([&](id<MTL4CommandBuffer> cb) {
            [cb writeTimestampIntoHeap:heap atIndex:0];
            auto en = [cb renderCommandEncoderWithDescriptor:c0(color)];
            need(en, @"no encoder");
            [en setRenderPipelineState:white];
            [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [en endEncoding];
            [cb writeTimestampIntoHeap:heap atIndex:1];
        });
        need([heap resolveCounterRange:NSMakeRange(0, 2)], @"no values");
    });
    step("recording on two threads", [&] {
        __block NSString *why = nil;
        dispatch_apply(2, dispatch_get_global_queue(0, 0), ^(size_t) {
            @autoreleasepool {
                @try {
                    for (int i = 0; i < 20; ++i) draw(c0(tex(T2, C, 64, 64, 1, 1, 1, false)), white);
                } @catch (NSException *x) {
                    @synchronized(q) {
                        why = x.reason;
                    }
                }
            }
        });
        need(!why, why);
    });
    printf("%d of %d steps are not as expected\n", bad, all);
}
int main() {
    @autoreleasepool {
        setvbuf(stdout, nullptr, _IOLBF, 0);
#if NM_V2_HOST_TEST
        run(nm_v2_create_host_test_device(), false);
#else
        run(MTLCreateSystemDefaultDevice(), true);
#endif
        return bad ? 1 : 0;
    }
}
