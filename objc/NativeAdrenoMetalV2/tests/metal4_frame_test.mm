// SPDX-License-Identifier: BSD-2-Clause-Patent
// What an ordinary Metal 4 program needs for its frames. It tries every step and says which ones the driver refuses.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#import <QuartzCore/QuartzCore.h>
#include <functional>
#include <vector>
#if NM_V2_HOST_TEST
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
#endif
static int bad;
static bool step(const char *name, std::function<void()> f) {
    @try {
        f();
        printf("  ok       %s\n", name);
        return true;
    } @catch (NSException *e) {
        printf("  REFUSED  %s: %s\n", name, [[e.reason componentsSeparatedByString:@"\n"][0] UTF8String]);
        ++bad;
        return false;
    }
}
static void need(bool ok, NSString *why) {
    if (!ok) [NSException raise:@"x" format:@"%@", why];
}
static NSMutableArray *missing(Protocol *p, id obj) {
    auto out = [NSMutableArray new];
    std::function<void(Protocol *)> walk = [&](Protocol *q) {
        if (!strcmp(protocol_getName(q), "NSObject")) return;
        unsigned n = 0;
        auto m = protocol_copyMethodDescriptionList(q, YES, YES, &n);
        for (unsigned i = 0; i < n; ++i)
            if (![obj respondsToSelector:m[i].name]) [out addObject:NSStringFromSelector(m[i].name)];
        free(m);
        unsigned k = 0;
        auto l = protocol_copyProtocolList(q, &k);
        for (unsigned i = 0; i < k; ++i) walk(l[i]);
        free(l);
    };
    walk(p);
    return out;
}
static unsigned total(Protocol *p) {
    unsigned n = 0, t = 0;
    free(protocol_copyMethodDescriptionList(p, YES, YES, &n));
    t = n;
    unsigned k = 0;
    auto l = protocol_copyProtocolList(p, &k);
    for (unsigned i = 0; i < k; ++i)
        if (strcmp(protocol_getName(l[i]), "NSObject")) t += total(l[i]);
    free(l);
    return t;
}
static void methods(const char *what, Protocol *p, id obj) {
    auto m = missing(p, obj);
    printf("  %-28s %u of %u there; missing: %s\n", what, total(p) - (unsigned)m.count, total(p),
           [m componentsJoinedByString:@" "].UTF8String);
}
static void frames(id<MTLDevice> d, bool apple) {
    printf("\n== %s\n", apple ? "Apple's own Metal 4" : "NativeMetal");
    bad = 0;
    NSError *e = nil;
    id<MTL4CommandQueue> q;
    id<MTL4CommandAllocator> al;
    id<MTL4Compiler> comp;
    id<MTLLibrary> lib;
    id<MTL4ArgumentTable> table, full;
    id<MTLRenderPipelineState> shadowPSO, mainPSO, postPSO;
    auto cb = [d newCommandBuffer];
    (void)e;
    step("queue with descriptor", [&] {
        NSError *x = nil;
        auto qd = [MTL4CommandQueueDescriptor new];
        q = [d newMTL4CommandQueueWithDescriptor:qd error:&x];
        need(q, x.localizedDescription ?: @"nil");
    });
    if (!q) q = [d newMTL4CommandQueue];
    step("allocator with descriptor", [&] {
        NSError *x = nil;
        al = [d newCommandAllocatorWithDescriptor:[MTL4CommandAllocatorDescriptor new] error:&x];
        need(al, x.localizedDescription ?: @"nil");
    });
    if (!al) al = [d newCommandAllocator];
    step("compiler", [&] {
        NSError *x = nil;
        comp = [d newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&x];
        need(comp, x.localizedDescription);
    });
    NSString *src = @R"(#include <metal_stdlib>
using namespace metal;
struct V { float4 p [[position]]; float2 uv; };
struct U { float4x4 m; };
vertex float4 shadow_v(uint i [[vertex_id]], device const packed_float3 *pos [[buffer(0)]], constant U &u [[buffer(1)]]) { return u.m * float4(pos[i], 1); }
vertex V main_v(uint i [[vertex_id]], device const packed_float3 *pos [[buffer(0)]], constant U &u [[buffer(1)]]) { return {u.m * float4(pos[i], 1), float2(pos[i].xy) * .5 + .5}; }
struct O { float4 a [[color(0)]]; float4 b [[color(1)]]; };
fragment O main_f(V in [[stage_in]], texture2d<float> t [[texture(0)]], depth2d<float> s [[texture(3)]], sampler sm [[sampler(0)]]) { return {t.sample(sm, in.uv), float4(s.sample(sm, in.uv))}; }
vertex V post_v(uint i [[vertex_id]]) { float2 p = float2(i == 1 ? 3 : -1, i == 2 ? 3 : -1); return {float4(p, 0, 1), p * .5 + .5}; }
fragment float4 solid_f() { return 1; }
fragment float4 post_f(V in [[stage_in]], texture2d<float> a [[texture(0)]], texture2d<float> b [[texture(1)]], sampler sm [[sampler(0)]]) { return a.sample(sm, in.uv) + b.sample(sm, in.uv); }
)";
    step("library from the Metal 4 compiler", [&] {
        auto ld = [MTL4LibraryDescriptor new];
        ld.source = src;
        NSError *x = nil;
        lib = [comp newLibraryWithDescriptor:ld error:&x];
        need(lib, x.localizedDescription);
    });
    if (!lib) {
        NSError *x = nil;
        lib = [d newLibraryWithSource:src options:nil error:&x];
        if (!lib) NSLog(@"%@", x);
    }
    auto fn = [&](NSString *n) {
        auto f = [MTL4LibraryFunctionDescriptor new];
        f.name = n;
        f.library = lib;
        return f;
    };
    auto pso = [&](NSString *v, NSString *f, std::vector<MTLPixelFormat> colors) {
        auto r = [MTL4RenderPipelineDescriptor new];
        r.vertexFunctionDescriptor = fn(v);
        if (f) r.fragmentFunctionDescriptor = fn(f);
        for (unsigned i = 0; i < colors.size(); ++i) r.colorAttachments[i].pixelFormat = colors[i];
        NSError *x = nil;
        auto p = [comp newRenderPipelineStateWithDescriptor:r compilerTaskOptions:nil error:&x];
        need(p, x.localizedDescription ?: @"nil");
        return p;
    };
    step("pipeline without a fragment function (shadows)", [&] { shadowPSO = pso(@"shadow_v", nil, {}); });
    step("pipeline with two colors",
         [&] { mainPSO = pso(@"main_v", @"main_f", {MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA16Float}); });
    step("pipeline with one color", [&] { postPSO = pso(@"post_v", @"post_f", {MTLPixelFormatBGRA8Unorm}); });
    auto tex = [&](MTLPixelFormat f, int s, MTLTextureUsage u) {
        auto t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:s height:s mipmapped:NO];
        t.usage = u;
        t.storageMode = MTLStorageModePrivate;
        return [d newTextureWithDescriptor:t];
    };
    const auto RS = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    auto shadow = tex(MTLPixelFormatDepth32Float, 64, RS),
         z = tex(MTLPixelFormatDepth32Float, 64, MTLTextureUsageRenderTarget),
         c0 = tex(MTLPixelFormatRGBA8Unorm, 64, RS), c1 = tex(MTLPixelFormatRGBA16Float, 64, RS),
         out = tex(MTLPixelFormatBGRA8Unorm, 64, RS), img = tex(MTLPixelFormatRGBA8Unorm, 64, RS);
    auto vb = [d newBufferWithLength:4096 options:0], ub = [d newBufferWithLength:4096 options:0],
         ib = [d newBufferWithLength:64 options:0];
    auto sd = [MTLSamplerDescriptor new];
    sd.supportArgumentBuffers = YES;
    auto sm = [d newSamplerStateWithDescriptor:sd];
    auto dsd = [MTLDepthStencilDescriptor new];
    dsd.depthCompareFunction = MTLCompareFunctionLess;
    dsd.depthWriteEnabled = YES;
    auto ds = [d newDepthStencilStateWithDescriptor:dsd];
    step("argument table for 8 buffers, 8 textures, 4 samplers", [&] {
        NSError *x = nil;
        auto a = [MTL4ArgumentTableDescriptor new];
        a.maxBufferBindCount = 8;
        a.maxTextureBindCount = 8;
        a.maxSamplerStateBindCount = 4;
        table = [d newArgumentTableWithDescriptor:a error:&x];
        need(table, x.localizedDescription);
        [table setAddress:vb.gpuAddress atIndex:0];
        [table setAddress:ub.gpuAddress atIndex:1];
        [table setTexture:img.gpuResourceID atIndex:0];
        [table setTexture:shadow.gpuResourceID atIndex:3];
        [table setSamplerState:sm.gpuResourceID atIndex:0];
    });
    step("residency set on the queue", [&] {
        NSError *x = nil;
        auto r = [d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&x];
        need(r, x.localizedDescription);
        for (id a in @[ shadow, z, c0, c1, out, img, vb, ub, ib ]) [r addAllocation:a];
        [r commit];
        [q addResidencySet:r];
    });
    id<MTL4RenderCommandEncoder> any = nil;
    id<MTL4ComputeCommandEncoder> cany = nil;
    // each pass in a command buffer of its own, so that one refusal does not hide the next
    auto work = [&](const char *name, MTL4RenderPassDescriptor *p,
                    std::function<void(id<MTL4RenderCommandEncoder>)> f) {
        step(name, [&] {
            auto b = [d newCommandBuffer];
            auto a = [d newCommandAllocator];
            [b beginCommandBufferWithAllocator:a];
            auto en = [b renderCommandEncoderWithDescriptor:p];
            need(en, @"no encoder for this pass");
            any = en;
            f(en);
            [en endEncoding];
            [b endCommandBuffer];
            [q commit:&b count:1];
        });
    };
    auto color = [&](std::vector<id<MTLTexture>> t, id<MTLTexture> depth) {
        auto p = [MTL4RenderPassDescriptor new];
        for (unsigned i = 0; i < t.size(); ++i) {
            p.colorAttachments[i].texture = t[i];
            p.colorAttachments[i].loadAction = MTLLoadActionClear;
            p.colorAttachments[i].storeAction = MTLStoreActionStore;
        }
        if (depth) {
            p.depthAttachment.texture = depth;
            p.depthAttachment.loadAction = MTLLoadActionClear;
            p.depthAttachment.storeAction = MTLStoreActionStore;
            p.depthAttachment.clearDepth = 1;
        }
        return p;
    };
    auto tri = [&](id<MTL4RenderCommandEncoder> en) {
        [en drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                       indexCount:3
                        indexType:MTLIndexTypeUInt16
                      indexBuffer:ib.gpuAddress
                indexBufferLength:6];
    };
    work("pass that only clears", color({c0}, nil), [&](auto) {});
    work("pass with depth only (shadows)", color({}, shadow), [&](auto en) {
        if (shadowPSO) [en setRenderPipelineState:shadowPSO];
        [en setArgumentTable:table atStages:MTLRenderStageVertex];
        [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    });
    auto mainp = color({c0, c1}, z);
    work("depth test", mainp, [&](auto en) {
        [en setRenderPipelineState:mainPSO];
        [en setDepthStencilState:ds];
    });
    work("culling and winding", mainp, [&](auto en) {
        [en setCullMode:MTLCullModeBack];
        [en setFrontFacingWinding:MTLWindingCounterClockwise];
    });
    work("depth bias", mainp, [&](auto en) { [en setDepthBias:1 slopeScale:1 clamp:0]; });
    work("blend color", mainp, [&](auto en) { [en setBlendColorRed:1 green:1 blue:1 alpha:1]; });
    work("indexed draw, table with empty places", mainp, [&](auto en) {
        [en setRenderPipelineState:mainPSO];
        [en setArgumentTable:table atStages:MTLRenderStageVertex | MTLRenderStageFragment];
        tri(en);
    });
    work("barrier before the next pass", color({out}, nil), [&](auto en) {
        [en barrierAfterQueueStages:MTLStageFragment
                       beforeStages:MTLStageFragment
                  visibilityOptions:MTL4VisibilityOptionDevice];
    });
    step("same draw, table exactly as large as needed", [&] {
        NSError *x = nil;
        auto a = [MTL4ArgumentTableDescriptor new];
        a.maxTextureBindCount = 2;
        a.maxSamplerStateBindCount = 1;
        full = [d newArgumentTableWithDescriptor:a error:&x];
        [full setTexture:c0.gpuResourceID atIndex:0];
        [full setTexture:c1.gpuResourceID atIndex:1];
        [full setSamplerState:sm.gpuResourceID atIndex:0];
        auto b = [d newCommandBuffer];
        [b beginCommandBufferWithAllocator:[d newCommandAllocator]];
        auto en = [b renderCommandEncoderWithDescriptor:color({out}, nil)];
        [en setRenderPipelineState:postPSO];
        [en setArgumentTable:full atStages:MTLRenderStageFragment];
        [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [en endEncoding];
        [b endCommandBuffer];
        [q commit:&b count:1];
    });
    auto post = [&](const char *name, std::function<void(id<MTL4ArgumentTable>)> t,
                    std::function<void(id<MTL4RenderCommandEncoder>)> f) {
        step(name, [&] {
            NSError *x = nil;
            auto a = [MTL4ArgumentTableDescriptor new];
            a.maxBufferBindCount = 2;
            auto tb = [d newArgumentTableWithDescriptor:a error:&x];
            [tb setAddress:vb.gpuAddress atIndex:0];
            [tb setAddress:ub.gpuAddress atIndex:1];
            t(tb);
            static id<MTLRenderPipelineState> one[2];
            auto &solid = one[apple];
            if (!solid) { solid = pso(@"shadow_v", @"solid_f", {MTLPixelFormatBGRA8Unorm}); }
            auto b = [d newCommandBuffer];
            [b beginCommandBufferWithAllocator:[d newCommandAllocator]];
            auto en = [b renderCommandEncoderWithDescriptor:color({out}, nil)];
            [en setRenderPipelineState:solid];
            [en setArgumentTable:tb atStages:MTLRenderStageVertex];
            f(en);
            [en endEncoding];
            [b endCommandBuffer];
            [q commit:&b count:1];
        });
    };
    auto plain = [&](id<MTL4RenderCommandEncoder> en) {
        [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    };
    post(
        "buffer address that is a multiple of 4 but not of 16",
        [&](auto t) { [t setAddress:vb.gpuAddress + 12 atIndex:0]; }, plain);
    post(
        "viewport larger than the picture", [&](auto) {},
        [&](auto en) {
            [en setViewport:(MTLViewport){-8, -8, 80, 80, 0, 1}];
            plain(en);
        });
    post(
        "indirect indexed draw, indices in the middle of a shared buffer", [&](auto) {},
        [&](auto en) {
            [en drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                            indexType:MTLIndexTypeUInt16
                          indexBuffer:ib.gpuAddress
                    indexBufferLength:6
                       indirectBuffer:ub.gpuAddress + 1024];
        });
    post(
        "vertex buffer changed between two draws", [&](auto) {},
        [&](auto en) {
            plain(en);
            plain(en);
        });
    step("mipmaps", [&] {
        auto t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                    width:64
                                                                   height:64
                                                                mipmapped:YES];
        t.usage = RS;
        auto mt = [d newTextureWithDescriptor:t];
        auto b = [d newCommandBuffer];
        [b beginCommandBufferWithAllocator:[d newCommandAllocator]];
        auto en = [b computeCommandEncoder];
        cany = en;
        [en generateMipmapsForTexture:mt];
        [en endEncoding];
        [b endCommandBuffer];
        [q commit:&b count:1];
    });
    step("present: queue has waitForDrawable and signalDrawable", [&] {
        need([q respondsToSelector:@selector(waitForDrawable:)] && [q respondsToSelector:@selector(signalDrawable:)],
             @"missing");
    });
    step("one command buffer for three frames", [&] {
        for (int i = 0; i < 3; ++i) {
            [cb beginCommandBufferWithAllocator:[d newCommandAllocator]];
            [cb endCommandBuffer];
            [q commit:&cb count:1];
        }
    });
    auto ev = [d newSharedEvent];
    [q signalEvent:ev value:1];
    [ev waitUntilSignaledValue:1 timeoutMS:5000];
    printf("%d steps refused\n", bad);
    if (!apple) {
        methods("queue", @protocol(MTL4CommandQueue), q);
        methods("command buffer", @protocol(MTL4CommandBuffer), cb);
        methods("compiler", @protocol(MTL4Compiler), comp);
        methods("argument table", @protocol(MTL4ArgumentTable), table);
        methods("render encoder", @protocol(MTL4RenderCommandEncoder), any);
        auto b = [d newCommandBuffer];
        [b beginCommandBufferWithAllocator:[d newCommandAllocator]];
        methods("compute encoder", @protocol(MTL4ComputeCommandEncoder), [b computeCommandEncoder]);
    }
}
int main() {
    @autoreleasepool {
        setbuf(stdout, nullptr);
#if NM_V2_HOST_TEST
        frames(nm_v2_create_host_test_device(), false);
#else
        frames(MTLCreateSystemDefaultDevice(), true);
#endif
        return bad ? 1 : 0;
    }
}
