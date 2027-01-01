// Copyright (c) 2026, UniXNU contributors. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../NMMetal4Queue.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#ifdef NDEBUG
#error Test requires assertions
#endif

using namespace nm4;

static void waitFor(dispatch_semaphore_t s) {
    assert(dispatch_semaphore_wait(s, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)) == 0);
}

static id<MTLTexture> makeTex(id<MTLDevice> dev, NSUInteger w, NSUInteger h, MTLPixelFormat fmt, NSUInteger samples = 1,
                              MTLTextureUsage usage = MTLTextureUsageRenderTarget,
                              MTLStorageMode storage = MTLStorageModeShared) {
    auto d = [MTLTextureDescriptor new];
    d.width = w;
    d.height = h;
    d.pixelFormat = fmt;
    d.usage = usage;
    d.storageMode = storage;
    d.sampleCount = samples;
    d.textureType = samples > 1 ? MTLTextureType2DMultisample : MTLTextureType2D;
    d.mipmapLevelCount = 1;
    d.arrayLength = 1;
    d.depth = 1;
    id<MTLTexture> t = [dev newTextureWithDescriptor:d];
    assert(t);
    return t;
}

static NSValue *clearValue(double r, double g, double b, double a) {
    MTLClearColor c = MTLClearColorMake(r, g, b, a);
    return [NSValue valueWithBytes:&c objCType:@encode(MTLClearColor)];
}

static size_t bytesPerPixel(MTLPixelFormat fmt) {
    switch (fmt) {
        case MTLPixelFormatRGBA16Float: return 8;
        case MTLPixelFormatRGBA8Unorm:
        case MTLPixelFormatRGBA8Unorm_sRGB:
        case MTLPixelFormatBGRA8Unorm:
        case MTLPixelFormatBGRA8Unorm_sRGB:
        case MTLPixelFormatRGB10A2Unorm: return 4;
        case MTLPixelFormatRG32Float: return 8;
        default: return 0;
    }
}

static std::vector<uint8_t> readTex(id<MTLTexture> t, MTLPixelFormat fmt) {
    const size_t bpp = bytesPerPixel(fmt);
    assert(bpp);
    std::vector<uint8_t> out(t.width * t.height * bpp);
    [t getBytes:out.data() bytesPerRow:t.width * bpp fromRegion:MTLRegionMake2D(0, 0, t.width, t.height) mipmapLevel:0];
    return out;
}

static void fillTex(id<MTLTexture> t, MTLPixelFormat fmt, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    const size_t bpp = bytesPerPixel(fmt);
    assert(bpp >= 4);
    std::vector<uint8_t> row(t.width * bpp);
    for (NSUInteger x = 0; x < t.width; ++x) {
        row[x * bpp + 0] = r;
        row[x * bpp + 1] = g;
        row[x * bpp + 2] = b;
        row[x * bpp + 3] = a;
    }
    for (NSUInteger y = 0; y < t.height; ++y)
        [t replaceRegion:MTLRegionMake2D(0, y, t.width, 1)
             mipmapLevel:0
               withBytes:row.data()
             bytesPerRow:t.width * bpp];
}

static void sameBytes(const std::vector<uint8_t> &a, const std::vector<uint8_t> &b, const char *what) {
    assert(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) {
            fprintf(stderr, "%s mismatch at byte %zu: bridge=%u other=%u\n", what, i, (unsigned)a[i], (unsigned)b[i]);
            assert(false);
        }
}

static void nearByte(uint8_t got, double want, const char *what) {
    const double d = std::fabs((double)got - want);
    if (d > 1.5) {
        fprintf(stderr, "%s: got %u want %.2f\n", what, (unsigned)got, want);
        assert(false);
    }
}

static id<MTLRenderPipelineState> makePso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *vs, NSString *fs,
                                          NSArray<NSNumber *> *fmts, NSUInteger samples, MTLPixelFormat depthFmt,
                                          void (^configure)(MTLRenderPipelineDescriptor *)) {
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:vs];
    d.fragmentFunction = [lib newFunctionWithName:fs];
    assert(d.vertexFunction && d.fragmentFunction);
    d.rasterSampleCount = samples;
    d.depthAttachmentPixelFormat = depthFmt;
    for (NSUInteger i = 0; i < fmts.count; ++i)
        d.colorAttachments[i].pixelFormat = (MTLPixelFormat)fmts[i].unsignedLongValue;
    if (configure) configure(d);
    NSError *err = nil;
    id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&err];
    if (!p) NSLog(@"PSO error: %@", err);
    assert(p);
    return p;
}

static void renderBridge(id<MTLDevice> dev, MTL4RenderPassDescriptor *pass, NSArray<id<MTLRenderPipelineState>> *psos) {
    RenderPassSnapshot snapshot;
    if (!nm4FreezeRenderPass(pass, dev, snapshot)) {
        fprintf(stderr, "freezeRenderPass failed\n");
        assert(false);
    }
    Queue q([dev newCommandQueue]);
    auto pool = std::make_shared<Queue::Allocator>(q);
    auto b = std::make_shared<Queue::Buffer>(q);
    assert(b->begin(pool) == Error::ok);
    RenderPass recording(dev, snapshot.width, snapshot.height);
    for (id<MTLRenderPipelineState> p in psos) {
        assert(recording.setPipelineState(p) == Error::ok);
        assert(recording.draw(MTLPrimitiveTypeTriangle, 0, 3) == Error::ok);
    }
    Error re = b->replayRender(nm4MakeRenderPassDescriptor(snapshot), recording);
    if (re != Error::ok) fprintf(stderr, "render error %u\n", (unsigned)re);
    assert(re == Error::ok);
    assert(b->end() == Error::ok);
    auto sem = dispatch_semaphore_create(0);
    assert(q.commit(b, ^(Error e, NSError *err) {
        if (e != Error::ok || err) NSLog(@"bridge commit error %u %@", (unsigned)e, err);
        assert(e == Error::ok && !err);
        dispatch_semaphore_signal(sem);
    }) == Error::ok);
    waitFor(sem);
}

static void renderLegacy(id<MTLDevice> dev, MTLRenderPassDescriptor *pass, NSArray<id<MTLRenderPipelineState>> *psos) {
    auto q = [dev newCommandQueue];
    auto cb = [q commandBuffer];
    auto enc = [cb renderCommandEncoderWithDescriptor:pass];
    assert(enc);
    for (id<MTLRenderPipelineState> p in psos) {
        [enc setRenderPipelineState:p];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) NSLog(@"legacy error: %@", cb.error);
    assert(!cb.error && cb.status == MTLCommandBufferStatusCompleted);
}

static void renderNative4(id<MTLDevice> dev, MTL4RenderPassDescriptor *pass, NSArray<id<MTLRenderPipelineState>> *psos,
                          NSArray<id<MTLTexture>> *textures) {
    NSError *err = nil;
    auto q = [dev newMTL4CommandQueue];
    auto alloc = [dev newCommandAllocator];
    auto cb = [dev newCommandBuffer];
    assert(q && alloc && cb);
    auto rsd = [MTLResidencySetDescriptor new];
    auto rs = [dev newResidencySetWithDescriptor:rsd error:&err];
    assert(rs && !err);
    for (id<MTLTexture> t in textures) [rs addAllocation:t];
    [rs commit];
    [cb beginCommandBufferWithAllocator:alloc];
    [cb useResidencySet:rs];
    auto enc = [cb renderCommandEncoderWithDescriptor:pass];
    if (!enc) NSLog(@"native Metal4 render encoder nil");
    assert(enc);
    for (id<MTLRenderPipelineState> p in psos) {
        [enc setRenderPipelineState:p];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    [enc endEncoding];
    [cb endCommandBuffer];
    auto sem = dispatch_semaphore_create(0);
    auto opts = [MTL4CommitOptions new];
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> info) {
        if (info.error) NSLog(@"native Metal4 error: %@", info.error);
        assert(!info.error);
        dispatch_semaphore_signal(sem);
    }];
    id<MTL4CommandBuffer> batch[] = {cb};
    [q commit:batch count:1 options:opts];
    waitFor(sem);
}

static MTL4RenderPassDescriptor *makeColorPass(NSArray<id<MTLTexture>> *textures, NSArray<NSValue *> *clears,
                                               MTLLoadAction load, MTLStoreAction store) {
    auto pass = [MTL4RenderPassDescriptor new];
    for (NSUInteger i = 0; i < textures.count; ++i) {
        auto a = pass.colorAttachments[i];
        a.texture = textures[i];
        a.loadAction = load;
        a.storeAction = store;
        MTLClearColor c = MTLClearColorMake(0, 0, 0, 1);
        if (clears && i < clears.count) [clears[i] getValue:&c size:sizeof(c)];
        if (!clears || i >= clears.count) {
            static const double def[4][4] = {
                {0.25, 0.50, 0.75, 1.0}, {1.0, 0.0, 0.5, 1.0}, {0.5, 0.25, 0.125, 1.0}, {0.2, 0.4, 0.6, 0.8}};
            c = MTLClearColorMake(def[i][0], def[i][1], def[i][2], def[i][3]);
        }
        a.clearColor = c;
    }
    return pass;
}

static MTLRenderPassDescriptor *legacyColorPass(NSArray<id<MTLTexture>> *textures, NSArray<NSValue *> *clears,
                                                MTLLoadAction load, MTLStoreAction store) {
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    for (NSUInteger i = 0; i < textures.count; ++i) {
        auto a = pass.colorAttachments[i];
        a.texture = textures[i];
        a.loadAction = load;
        a.storeAction = store;
        MTLClearColor c = MTLClearColorMake(0, 0, 0, 1);
        if (clears && i < clears.count) [clears[i] getValue:&c size:sizeof(c)];
        if (!clears || i >= clears.count) {
            static const double def[4][4] = {
                {0.25, 0.50, 0.75, 1.0}, {1.0, 0.0, 0.5, 1.0}, {0.5, 0.25, 0.125, 1.0}, {0.2, 0.4, 0.6, 0.8}};
            c = MTLClearColorMake(def[i][0], def[i][1], def[i][2], def[i][3]);
        }
        a.clearColor = c;
    }
    return pass;
}

static void clearColorCaptureAndSnapshot(id<MTLDevice> dev) {
    NSError *error = nil;
    NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                     "vertex float4 v(uint i [[vertex_id]]) { return float4(i==1?3.0:-1.0,i==2?3.0:-1.0,0,1); }\n"
                     "fragment float4 f0(float4 p [[position]]) { return float4(1,0,0,1); }\n";
    auto lib = [dev newLibraryWithSource:src options:nil error:&error];
    assert(lib && !error);
    __strong id<MTLTexture> tex = nil;
    MTLClearColor saved = MTLClearColorMake(0, 0, 0, 1);
    RenderPassSnapshot snapshot;
    @autoreleasepool {
        tex = makeTex(dev, 9, 7, MTLPixelFormatRGBA8Unorm);
        auto pass = [MTL4RenderPassDescriptor new];
        auto a = pass.colorAttachments[0];
        a.texture = tex;
        a.loadAction = MTLLoadActionClear;
        a.storeAction = MTLStoreActionStore;
        a.clearColor = MTLClearColorMake(0.25, 0.5, 0.75, 1.0);
        assert(nm4FreezeRenderPass(pass, dev, snapshot));
        // Mutating or dropping the source descriptor must not affect snapshot.
        a.clearColor = MTLClearColorMake(1, 1, 1, 1);
        a.texture = nil;
        a.loadAction = MTLLoadActionDontCare;
    }
    assert(snapshot.colorCount == 1);
    assert(snapshot.colors[0].texture != nil);
    saved = snapshot.colors[0].clearColor;
    assert(saved.red == 0.25 && saved.green == 0.5 && saved.blue == 0.75 && saved.alpha == 1.0);
    auto legacy = nm4MakeRenderPassDescriptor(snapshot);
    assert(legacy && legacy.colorAttachments[0].texture != nil);
    assert(legacy.colorAttachments[0].loadAction == MTLLoadActionClear);
    assert(legacy.colorAttachments[0].storeAction == MTLStoreActionStore);
    MTLClearColor lc = legacy.colorAttachments[0].clearColor;
    assert(lc.red == 0.25 && lc.green == 0.5 && lc.blue == 0.75 && lc.alpha == 1.0);
    // A PSO with writeMask None leaves only the captured clear color visible.
    auto pso = makePso(dev, lib, @"v", @"f0", @[ @(MTLPixelFormatRGBA8Unorm) ], 1, MTLPixelFormatInvalid,
                       ^(MTLRenderPipelineDescriptor *d) { d.colorAttachments[0].writeMask = MTLColorWriteMaskNone; });
    Queue q([dev newCommandQueue]);
    auto pool = std::make_shared<Queue::Allocator>(q);
    auto b = std::make_shared<Queue::Buffer>(q);
    assert(b->begin(pool) == Error::ok);
    assert(b->draw(pso, snapshot.colors[0].texture, 0, 3, MTLClearColorMake(0.25, 0.5, 0.75, 1.0)) == Error::ok);
    assert(b->end() == Error::ok);
    auto sem = dispatch_semaphore_create(0);
    assert(q.commit(b, ^(Error e, NSError *err) {
        assert(e == Error::ok && !err);
        dispatch_semaphore_signal(sem);
    }) == Error::ok);
    waitFor(sem);
    auto bytes = readTex(snapshot.colors[0].texture, MTLPixelFormatRGBA8Unorm);
    for (NSUInteger i = 0; i < bytes.size(); i += 4) {
        nearByte(bytes[i + 0], 0.25 * 255.0, "captured clear red");
        nearByte(bytes[i + 1], 0.50 * 255.0, "captured clear green");
        nearByte(bytes[i + 2], 0.75 * 255.0, "captured clear blue");
        assert(bytes[i + 3] == 255);
    }
    // Default draw clear remains black for the compatibility path.
    auto blackTex = makeTex(dev, 9, 7, MTLPixelFormatRGBA8Unorm);
    auto b2 = std::make_shared<Queue::Buffer>(q);
    assert(b2->begin(pool) == Error::ok);
    assert(b2->draw(pso, blackTex) == Error::ok);
    assert(b2->end() == Error::ok);
    auto sem2 = dispatch_semaphore_create(0);
    assert(q.commit(b2, ^(Error e, NSError *err) {
        assert(e == Error::ok && !err);
        dispatch_semaphore_signal(sem2);
    }) == Error::ok);
    waitFor(sem2);
    auto black = readTex(blackTex, MTLPixelFormatRGBA8Unorm);
    for (NSUInteger i = 0; i < black.size(); i += 4) {
        assert(black[i] == 0 && black[i + 1] == 0 && black[i + 2] == 0 && black[i + 3] == 255);
    }
    puts("clear color: captured MTL4 clear color applied; default draw stays black PASS");
}

static void mrtFormats(id<MTLDevice> dev) {
    const NSUInteger W = 17, H = 11;
    const MTLPixelFormat fmts[4] = {MTLPixelFormatRGBA8Unorm, MTLPixelFormatBGRA8Unorm, MTLPixelFormatRGBA16Float,
                                    MTLPixelFormatRGBA8Unorm_sRGB};
    NSError *error = nil;
    NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                     "struct Out { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; float4 c2 [[color(2)]]; float4 c3 "
                     "[[color(3)]]; };\n"
                     "vertex float4 v(uint i [[vertex_id]]) { return float4(i==1?3.0:-1.0,i==2?3.0:-1.0,0,1); }\n"
                     "fragment Out fmrt(float4 p [[position]]) {\n"
                     "  Out o;\n"
                     "  o.c0 = float4(0.25, 0.5, 0.75, 1.0);\n"
                     "  o.c1 = float4(p.x < 8.0 ? 1.0 : 0.0, p.y < 5.0 ? 1.0 : 0.0, 0.5, 1.0);\n"
                     "  o.c2 = float4(0.5, 0.25, 0.125, 1.0);\n"
                     "  o.c3 = float4(0.75, 0.5, 0.25, 1.0);\n"
                     "  return o;\n"
                     "}\n";
    auto lib = [dev newLibraryWithSource:src options:nil error:&error];
    assert(lib && !error);
    NSMutableArray<NSNumber *> *formatNums = [NSMutableArray array];
    for (int i = 0; i < 4; ++i) [formatNums addObject:@(fmts[i])];
    auto pso = makePso(dev, lib, @"v", @"fmrt", formatNums, 1, MTLPixelFormatInvalid, nil);

    auto makeSet = [&](NSMutableArray<id<MTLTexture>> *out) {
        for (int i = 0; i < 4; ++i) [out addObject:makeTex(dev, W, H, fmts[i])];
    };
    __strong NSMutableArray<id<MTLTexture>> *bt = [NSMutableArray array];
    makeSet(bt);
    // Freeze a descriptor while the source is still private, then mutate it.
    RenderPassSnapshot retained;
    @autoreleasepool {
        auto pass = [MTL4RenderPassDescriptor new];
        for (int i = 0; i < 4; ++i) {
            auto a = pass.colorAttachments[i];
            a.texture = bt[i];
            a.loadAction = MTLLoadActionClear;
            a.storeAction = MTLStoreActionStore;
            a.clearColor = MTLClearColorMake(0.1 + 0.1 * i, 0.2, 0.3, 1.0);
        }
        assert(nm4FreezeRenderPass(pass, dev, retained));
        pass.colorAttachments[0].clearColor = MTLClearColorMake(1, 1, 1, 1);
        pass.colorAttachments[1].texture = nil;
        pass.colorAttachments[3].loadAction = MTLLoadActionDontCare;
    }
    assert(retained.colorCount == 4 && retained.width == W && retained.height == H);
    for (int i = 0; i < 4; ++i) {
        assert(retained.colors[i].pixelFormat == fmts[i]);
        assert(retained.colors[i].width == W && retained.colors[i].height == H);
        assert(retained.colors[i].loadAction == MTLLoadActionClear);
        assert(retained.colors[i].storeAction == MTLStoreActionStore);
        assert(retained.colors[i].texture == bt[i]);
    }
    // Render bridge using the frozen snapshot; force all pixels from shader.
    Queue q([dev newCommandQueue]);
    auto pool = std::make_shared<Queue::Allocator>(q);
    auto b = std::make_shared<Queue::Buffer>(q);
    assert(b->begin(pool) == Error::ok);
    RenderPass recording(dev, retained.width, retained.height);
    assert(recording.setPipelineState(pso) == Error::ok);
    assert(recording.draw(MTLPrimitiveTypeTriangle, 0, 3) == Error::ok);
    assert(b->replayRender(nm4MakeRenderPassDescriptor(retained), recording) == Error::ok);
    assert(b->end() == Error::ok);
    auto sem = dispatch_semaphore_create(0);
    assert(q.commit(b, ^(Error e, NSError *err) {
        assert(e == Error::ok && !err);
        dispatch_semaphore_signal(sem);
    }) == Error::ok);
    waitFor(sem);
    std::vector<std::vector<uint8_t>> bridgeBytes;
    for (int i = 0; i < 4; ++i) bridgeBytes.push_back(readTex(bt[i], fmts[i]));

    // Legacy direct comparison (fresh textures).
    NSMutableArray<id<MTLTexture>> *lt = [NSMutableArray array];
    makeSet(lt);
    renderLegacy(dev, legacyColorPass(lt, nil, MTLLoadActionClear, MTLStoreActionStore), @[ pso ]);
    for (int i = 0; i < 4; ++i) sameBytes(bridgeBytes[i], readTex(lt[i], fmts[i]), "MRT bridge vs legacy");

    // Apple native Metal4 comparison (fresh textures).
    NSMutableArray<id<MTLTexture>> *nt = [NSMutableArray array];
    makeSet(nt);
    auto nativePass = makeColorPass(nt, nil, MTLLoadActionClear, MTLStoreActionStore);
    renderNative4(dev, nativePass, @[ pso ], nt);
    for (int i = 0; i < 4; ++i) sameBytes(bridgeBytes[i], readTex(nt[i], fmts[i]), "MRT bridge vs native Metal4");
    // Pixel content sanity: c1 encodes coordinate-dependent pattern.
    auto c1 = bridgeBytes[1];
    const size_t bpp1 = bytesPerPixel(fmts[1]);
    for (NSUInteger y = 0; y < H; ++y)
        for (NSUInteger x = 0; x < W; ++x) {
            const uint8_t *p = &c1[(y * W + x) * bpp1];
            // BGRA8: blue, green (y<5), red (x<8), alpha.
            assert(p[0] == 128);
            assert(p[1] == (y < 5 ? 255 : 0));
            assert(p[2] == (x < 8 ? 255 : 0));
            assert(p[3] == 255);
        }
    printf("mrt formats: 4 targets RGBA8/BGRA8/RGBA16F/sRGB8 %lux%lu x 4 atts bridge vs legacy vs native Metal4 %zu "
           "bytes PASS\n",
           (unsigned long)W, (unsigned long)H, bridgeBytes[0].size() * 4);
}

static void loadStoreMaskBlend(id<MTLDevice> dev) {
    const NSUInteger W = 13, H = 9;
    NSError *error = nil;
    NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                     "struct Out { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; float4 c2 [[color(2)]]; float4 c3 "
                     "[[color(3)]]; };\n"
                     "vertex float4 v(uint i [[vertex_id]]) { return float4(i==1?3.0:-1.0,i==2?3.0:-1.0,0,1); }\n"
                     "fragment Out f(float4 p [[position]]) {\n"
                     "  Out o;\n"
                     "  o.c0 = float4(0.25, 0.5, 0.75, 1.0);\n"
                     "  o.c1 = float4(0.5, 0.5, 0.5, 0.5);\n"
                     "  o.c2 = float4(1.0, 0.0, 1.0, 1.0);\n"
                     "  o.c3 = float4(1.0, 0.0, 0.5, 1.0);\n"
                     "  return o;\n"
                     "}\n";
    auto lib = [dev newLibraryWithSource:src options:nil error:&error];
    assert(lib && !error);
    NSArray<NSNumber *> *fmts = @[
        @(MTLPixelFormatRGBA8Unorm), @(MTLPixelFormatRGBA8Unorm), @(MTLPixelFormatRGBA8Unorm),
        @(MTLPixelFormatRGBA8Unorm)
    ];
    auto pso = makePso(dev, lib, @"v", @"f", fmts, 1, MTLPixelFormatInvalid, ^(MTLRenderPipelineDescriptor *d) {
        d.colorAttachments[0].writeMask = MTLColorWriteMaskRed | MTLColorWriteMaskAlpha;
        auto blend = d.colorAttachments[1];
        blend.blendingEnabled = YES;
        blend.sourceRGBBlendFactor = MTLBlendFactorOne;
        blend.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        blend.sourceAlphaBlendFactor = MTLBlendFactorOne;
        blend.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        blend.rgbBlendOperation = MTLBlendOperationAdd;
        blend.alphaBlendOperation = MTLBlendOperationAdd;
        d.colorAttachments[2].writeMask = MTLColorWriteMaskNone;
        d.colorAttachments[3].writeMask = MTLColorWriteMaskAll;
    });
    NSArray<NSValue *> *clears = @[
        clearValue(0.25, 0.5, 0.75, 1.0), clearValue(0.0, 0.0, 0.0, 1.0), clearValue(0.2, 0.4, 0.6, 0.8),
        clearValue(0.0, 0.0, 0.0, 1.0)
    ];
    auto makeTextures = [&](NSMutableArray<id<MTLTexture>> *out) {
        for (int i = 0; i < 4; ++i) [out addObject:makeTex(dev, W, H, MTLPixelFormatRGBA8Unorm)];
    };
    auto prep = [&](NSArray<id<MTLTexture>> *ts) {
        fillTex(ts[0], MTLPixelFormatRGBA8Unorm, 10, 20, 30, 40);
        fillTex(ts[1], MTLPixelFormatRGBA8Unorm, 50, 60, 70, 80);
        fillTex(ts[2], MTLPixelFormatRGBA8Unorm, 90, 100, 110, 120);
        fillTex(ts[3], MTLPixelFormatRGBA8Unorm, 5, 6, 7, 8);
    };
    auto fillPass = [&](MTL4RenderPassDescriptor *p, NSArray<id<MTLTexture>> *ts) {
        const MTLLoadAction loads[4] = {MTLLoadActionLoad, MTLLoadActionLoad, MTLLoadActionClear,
                                        MTLLoadActionDontCare};
        for (int i = 0; i < 4; ++i) {
            auto a = p.colorAttachments[i];
            a.texture = ts[i];
            a.loadAction = loads[i];
            a.storeAction = MTLStoreActionStore;
            MTLClearColor c;
            [clears[i] getValue:&c size:sizeof(c)];
            a.clearColor = c;
        }
    };
    auto fillLegacy = [&](MTLRenderPassDescriptor *p, NSArray<id<MTLTexture>> *ts) {
        const MTLLoadAction loads[4] = {MTLLoadActionLoad, MTLLoadActionLoad, MTLLoadActionClear,
                                        MTLLoadActionDontCare};
        for (int i = 0; i < 4; ++i) {
            auto a = p.colorAttachments[i];
            a.texture = ts[i];
            a.loadAction = loads[i];
            a.storeAction = MTLStoreActionStore;
            MTLClearColor c;
            [clears[i] getValue:&c size:sizeof(c)];
            a.clearColor = c;
        }
    };

    // Bridge
    NSMutableArray<id<MTLTexture>> *bt = [NSMutableArray array];
    makeTextures(bt);
    prep(bt);
    auto bp = [MTL4RenderPassDescriptor new];
    fillPass(bp, bt);
    renderBridge(dev, bp, @[ pso ]);
    std::vector<std::vector<uint8_t>> bridgeBytes;
    for (int i = 0; i < 4; ++i) bridgeBytes.push_back(readTex(bt[i], MTLPixelFormatRGBA8Unorm));

    // Legacy
    NSMutableArray<id<MTLTexture>> *lt = [NSMutableArray array];
    makeTextures(lt);
    prep(lt);
    auto lp = [MTLRenderPassDescriptor renderPassDescriptor];
    fillLegacy(lp, lt);
    renderLegacy(dev, lp, @[ pso ]);
    for (int i = 0; i < 4; ++i)
        sameBytes(bridgeBytes[i], readTex(lt[i], MTLPixelFormatRGBA8Unorm), "mask/blend bridge vs legacy");

    // Native Metal4
    NSMutableArray<id<MTLTexture>> *nt = [NSMutableArray array];
    makeTextures(nt);
    prep(nt);
    auto np = [MTL4RenderPassDescriptor new];
    fillPass(np, nt);
    renderNative4(dev, np, @[ pso ], nt);
    for (int i = 0; i < 4; ++i)
        sameBytes(bridgeBytes[i], readTex(nt[i], MTLPixelFormatRGBA8Unorm), "mask/blend bridge vs native Metal4");

    // Per-attachment CPU/behavior checks.
    for (NSUInteger i = 0; i < bridgeBytes[0].size(); i += 4) {
        // att0: writeMask Red|Alpha; green/blue retain loaded old values 20/30.
        nearByte(bridgeBytes[0][i + 0], 0.25 * 255.0, "att0 red");
        assert(bridgeBytes[0][i + 1] == 20);
        assert(bridgeBytes[0][i + 2] == 30);
        assert(bridgeBytes[0][i + 3] == 255);
        // att1: src=(0.5,0.5,0.5,0.5), dst old=(50,60,70,80), src + dst*(1-srcA)
        nearByte(bridgeBytes[1][i + 0], 127.5 + 0.5 * 50, "att1 blended red");
        nearByte(bridgeBytes[1][i + 1], 127.5 + 0.5 * 60, "att1 blended green");
        nearByte(bridgeBytes[1][i + 2], 127.5 + 0.5 * 70, "att1 blended blue");
        nearByte(bridgeBytes[1][i + 3], 127.5 + 0.5 * 80, "att1 blended alpha");
        // att2: writeMask None -> clear color only.
        nearByte(bridgeBytes[2][i + 0], 0.2 * 255.0, "att2 clear red");
        nearByte(bridgeBytes[2][i + 1], 0.4 * 255.0, "att2 clear green");
        nearByte(bridgeBytes[2][i + 2], 0.6 * 255.0, "att2 clear blue");
        nearByte(bridgeBytes[2][i + 3], 0.8 * 255.0, "att2 clear alpha");
        // att3: load DontCare, full store -> shader result deterministic.
        nearByte(bridgeBytes[3][i + 0], 255.0, "att3 red");
        nearByte(bridgeBytes[3][i + 1], 0.0, "att3 green");
        nearByte(bridgeBytes[3][i + 2], 0.5 * 255.0, "att3 blue");
        assert(bridgeBytes[3][i + 3] == 255);
    }

    // Descriptor action matrix freeze + translate (Load/Clear/DontCare and Store/DontCare).
    for (int li = 0; li < 3; ++li) {
        for (int si = 0; si < 2; ++si) {
            const MTLLoadAction load = (MTLLoadAction)li;  // DontCare, Load, Clear
            const MTLStoreAction store = si ? MTLStoreActionStore : MTLStoreActionDontCare;
            auto d = [MTL4RenderPassDescriptor new];
            auto a = d.colorAttachments[0];
            a.texture = bt[0];
            a.loadAction = load;
            a.storeAction = store;
            a.clearColor = MTLClearColorMake(0.125, 0.25, 0.5, 0.75);
            RenderPassSnapshot snap;
            assert(nm4FreezeRenderPass(d, dev, snap));
            assert(snap.colorCount == 1);
            assert(snap.colors[0].loadAction == load);
            assert(snap.colors[0].storeAction == store);
            assert(snap.colors[0].clearColor.red == 0.125);
            auto ldesc = nm4MakeRenderPassDescriptor(snap);
            assert(ldesc.colorAttachments[0].loadAction == load);
            assert(ldesc.colorAttachments[0].storeAction == store);
            assert(ldesc.colorAttachments[0].clearColor.blue == 0.5);
        }
    }
    printf("mask/load/blend: 4 atts partial-write, Load old, blend, None-mask clear, DontCare load; 6 action combos "
           "bridge=legacy=native %zu pixels/att PASS\n",
           (size_t)W * H);
}

static void multiDrawReplay(id<MTLDevice> dev) {
    const NSUInteger W = 16, H = 10;
    NSError *error = nil;
    NSString *src =
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "struct Out { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; };\n"
         "vertex float4 v(uint i [[vertex_id]]) { return float4(i==1?3.0:-1.0,i==2?3.0:-1.0,0,1); }\n"
         "fragment Out f1(float4 p [[position]]) { Out o; o.c0=float4(1,0,0,1); o.c1=float4(0,1,0,1); return o; }\n"
         "fragment Out f2(float4 p [[position]]) {\n"
         "  if (p.x >= 8.0) discard_fragment();\n"
         "  Out o; o.c0=float4(0,0,1,1); o.c1=float4(1,1,0,1); return o;\n"
         "}\n";
    auto lib = [dev newLibraryWithSource:src options:nil error:&error];
    assert(lib && !error);
    NSArray<NSNumber *> *fmts = @[ @(MTLPixelFormatRGBA8Unorm), @(MTLPixelFormatRGBA8Unorm) ];
    auto pso1 = makePso(dev, lib, @"v", @"f1", fmts, 1, MTLPixelFormatInvalid, nil);
    auto pso2 = makePso(dev, lib, @"v", @"f2", fmts, 1, MTLPixelFormatInvalid, nil);
    auto makeSet = [&](NSMutableArray<id<MTLTexture>> *out) {
        for (int i = 0; i < 2; ++i) [out addObject:makeTex(dev, W, H, MTLPixelFormatRGBA8Unorm)];
    };
    auto fillDesc = [&](MTL4RenderPassDescriptor *p, NSArray<id<MTLTexture>> *ts) {
        for (int i = 0; i < 2; ++i) {
            auto a = p.colorAttachments[i];
            a.texture = ts[i];
            a.loadAction = MTLLoadActionClear;
            a.storeAction = MTLStoreActionStore;
            a.clearColor = MTLClearColorMake(0, 0, 0, 1);
        }
    };
    auto fillLegacy = [&](MTLRenderPassDescriptor *p, NSArray<id<MTLTexture>> *ts) {
        for (int i = 0; i < 2; ++i) {
            auto a = p.colorAttachments[i];
            a.texture = ts[i];
            a.loadAction = MTLLoadActionClear;
            a.storeAction = MTLStoreActionStore;
            a.clearColor = MTLClearColorMake(0, 0, 0, 1);
        }
    };
    NSMutableArray<id<MTLTexture>> *bt = [NSMutableArray array];
    makeSet(bt);
    auto bp = [MTL4RenderPassDescriptor new];
    fillDesc(bp, bt);
    renderBridge(dev, bp, @[ pso1, pso2 ]);
    std::vector<std::vector<uint8_t>> bridgeBytes = {readTex(bt[0], MTLPixelFormatRGBA8Unorm),
                                                     readTex(bt[1], MTLPixelFormatRGBA8Unorm)};
    NSMutableArray<id<MTLTexture>> *lt = [NSMutableArray array];
    makeSet(lt);
    auto lp = [MTLRenderPassDescriptor renderPassDescriptor];
    fillLegacy(lp, lt);
    renderLegacy(dev, lp, @[ pso1, pso2 ]);
    for (int i = 0; i < 2; ++i)
        sameBytes(bridgeBytes[i], readTex(lt[i], MTLPixelFormatRGBA8Unorm), "multi-draw bridge vs legacy");
    NSMutableArray<id<MTLTexture>> *nt = [NSMutableArray array];
    makeSet(nt);
    auto np = [MTL4RenderPassDescriptor new];
    fillDesc(np, nt);
    renderNative4(dev, np, @[ pso1, pso2 ], nt);
    for (int i = 0; i < 2; ++i)
        sameBytes(bridgeBytes[i], readTex(nt[i], MTLPixelFormatRGBA8Unorm), "multi-draw bridge vs native Metal4");
    for (NSUInteger y = 0; y < H; ++y)
        for (NSUInteger x = 0; x < W; ++x) {
            const size_t o = (y * W + x) * 4;
            if (x < 8) {
                assert(bridgeBytes[0][o] == 0 && bridgeBytes[0][o + 1] == 0 && bridgeBytes[0][o + 2] == 255 &&
                       bridgeBytes[0][o + 3] == 255);
                assert(bridgeBytes[1][o] == 255 && bridgeBytes[1][o + 1] == 255 && bridgeBytes[1][o + 2] == 0 &&
                       bridgeBytes[1][o + 3] == 255);
            } else {
                assert(bridgeBytes[0][o] == 255 && bridgeBytes[0][o + 1] == 0 && bridgeBytes[0][o + 2] == 0 &&
                       bridgeBytes[0][o + 3] == 255);
                assert(bridgeBytes[1][o] == 0 && bridgeBytes[1][o + 1] == 255 && bridgeBytes[1][o + 2] == 0 &&
                       bridgeBytes[1][o + 3] == 255);
            }
        }
    puts("multi-draw pass: 2 PSOs/2 draws in one bridge pass = legacy = native Metal4 160x2 pixels PASS");
}

static void storeDontCareRender(id<MTLDevice> dev) {
    const NSUInteger W = 12, H = 8;
    NSError *error = nil;
    NSString *src =
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "struct Out { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; };\n"
         "vertex float4 v(uint i [[vertex_id]]) { return float4(i==1?3.0:-1.0,i==2?3.0:-1.0,0,1); }\n"
         "fragment Out f(float4 p [[position]]) { Out o; o.c0=float4(1,0,0,1); o.c1=float4(0,0.5,1,1); return o; }\n";
    auto lib = [dev newLibraryWithSource:src options:nil error:&error];
    assert(lib && !error);
    NSArray<NSNumber *> *fmts = @[ @(MTLPixelFormatRGBA8Unorm), @(MTLPixelFormatRGBA8Unorm) ];
    auto pso = makePso(dev, lib, @"v", @"f", fmts, 1, MTLPixelFormatInvalid, nil);
    auto t0 = makeTex(dev, W, H, MTLPixelFormatRGBA8Unorm);
    auto t1 = makeTex(dev, W, H, MTLPixelFormatRGBA8Unorm);
    fillTex(t0, MTLPixelFormatRGBA8Unorm, 1, 2, 3, 4);
    fillTex(t1, MTLPixelFormatRGBA8Unorm, 5, 6, 7, 8);
    auto pass = [MTL4RenderPassDescriptor new];
    auto a0 = pass.colorAttachments[0];
    a0.texture = t0;
    a0.loadAction = MTLLoadActionClear;
    a0.storeAction = MTLStoreActionDontCare;
    a0.clearColor = MTLClearColorMake(0.5, 0.5, 0.5, 1.0);
    auto a1 = pass.colorAttachments[1];
    a1.texture = t1;
    a1.loadAction = MTLLoadActionClear;
    a1.storeAction = MTLStoreActionStore;
    a1.clearColor = MTLClearColorMake(0, 0, 0, 1);
    renderBridge(dev, pass, @[ pso ]);
    auto bytes = readTex(t1, MTLPixelFormatRGBA8Unorm);
    for (NSUInteger i = 0; i < bytes.size(); i += 4) {
        assert(bytes[i] == 0);
        nearByte(bytes[i + 1], 0.5 * 255.0, "store DontCare peer green");
        assert(bytes[i + 2] == 255 && bytes[i + 3] == 255);
    }
    puts("store DontCare: per-attachment DontCare store committed; stored peer attachment correct PASS");
}

static void depthAndMsaa(id<MTLDevice> dev) {
    const NSUInteger W = 16, H = 12;
    NSError *error = nil;
    NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                     "vertex float4 vgen(uint i [[vertex_id]]) { return float4(i==1?3.0:-1.0,i==2?3.0:-1.0,0.25,1); }\n"
                     "fragment float4 fd(float4 p [[position]]) { return float4(0.3,0.7,0.9,1.0); }\n"
                     "struct Out { float4 c0 [[color(0)]]; float4 c1 [[color(1)]]; };\n"
                     "fragment Out fms(float4 p [[position]]) { Out o; o.c0=float4(0.5,0.25,0.75,1.0); "
                     "o.c1=float4(0.1,0.2,0.3,1.0); return o; }\n";
    auto lib = [dev newLibraryWithSource:src options:nil error:&error];
    assert(lib && !error);

    // Depth + color
    NSArray<NSNumber *> *oneFmt = @[ @(MTLPixelFormatRGBA8Unorm) ];
    auto dpso = makePso(dev, lib, @"vgen", @"fd", oneFmt, 1, MTLPixelFormatDepth32Float, nil);
    auto makeDepthSet = [&](id<MTLTexture> __strong *color, id<MTLTexture> __strong *depth) {
        *color = makeTex(dev, W, H, MTLPixelFormatRGBA8Unorm);
        *depth = makeTex(dev, W, H, MTLPixelFormatDepth32Float, 1, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
    };
    auto fillDepthDesc = [&](MTL4RenderPassDescriptor *p, id<MTLTexture> c, id<MTLTexture> dtex) {
        auto a = p.colorAttachments[0];
        a.texture = c;
        a.loadAction = MTLLoadActionClear;
        a.storeAction = MTLStoreActionStore;
        a.clearColor = MTLClearColorMake(0, 0, 0, 1);
        auto dep = p.depthAttachment;
        dep.texture = dtex;
        dep.loadAction = MTLLoadActionClear;
        dep.storeAction = MTLStoreActionStore;
        dep.clearDepth = 0.5;
    };
    auto fillDepthLegacy = [&](MTLRenderPassDescriptor *p, id<MTLTexture> c, id<MTLTexture> dtex) {
        auto a = p.colorAttachments[0];
        a.texture = c;
        a.loadAction = MTLLoadActionClear;
        a.storeAction = MTLStoreActionStore;
        a.clearColor = MTLClearColorMake(0, 0, 0, 1);
        auto dep = p.depthAttachment;
        dep.texture = dtex;
        dep.loadAction = MTLLoadActionClear;
        dep.storeAction = MTLStoreActionStore;
        dep.clearDepth = 0.5;
    };
    id<MTLTexture> bc = nil, bd = nil;
    makeDepthSet(&bc, &bd);
    auto bpass = [MTL4RenderPassDescriptor new];
    fillDepthDesc(bpass, bc, bd);
    RenderPassSnapshot dsnap;
    assert(nm4FreezeRenderPass(bpass, dev, dsnap));
    assert(dsnap.depth.active && dsnap.depth.loadAction == MTLLoadActionClear &&
           dsnap.depth.storeAction == MTLStoreActionStore && dsnap.depth.clearDepth == 0.5);
    renderBridge(dev, bpass, @[ dpso ]);
    auto bcb = readTex(bc, MTLPixelFormatRGBA8Unorm);

    id<MTLTexture> lc = nil, ld = nil;
    makeDepthSet(&lc, &ld);
    auto lpass = [MTLRenderPassDescriptor renderPassDescriptor];
    fillDepthLegacy(lpass, lc, ld);
    renderLegacy(dev, lpass, @[ dpso ]);
    sameBytes(bcb, readTex(lc, MTLPixelFormatRGBA8Unorm), "depth bridge vs legacy");

    id<MTLTexture> nc = nil, nd = nil;
    makeDepthSet(&nc, &nd);
    auto npass = [MTL4RenderPassDescriptor new];
    fillDepthDesc(npass, nc, nd);
    renderNative4(dev, npass, @[ dpso ], @[ nc, nd ]);
    sameBytes(bcb, readTex(nc, MTLPixelFormatRGBA8Unorm), "depth bridge vs native Metal4");
    for (NSUInteger i = 0; i < bcb.size(); i += 4) {
        nearByte(bcb[i + 0], 0.3 * 255.0, "depth color red");
        nearByte(bcb[i + 1], 0.7 * 255.0, "depth color green");
        nearByte(bcb[i + 2], 0.9 * 255.0, "depth color blue");
        assert(bcb[i + 3] == 255);
    }
    {  // Depth MSAA resolve translation (snapshot + standard descriptor fields).
        auto cms = makeTex(dev, W, H, MTLPixelFormatRGBA8Unorm, 4, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
        auto cres = makeTex(dev, W, H, MTLPixelFormatRGBA8Unorm);
        auto dms =
            makeTex(dev, W, H, MTLPixelFormatDepth32Float, 4, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
        auto dres =
            makeTex(dev, W, H, MTLPixelFormatDepth32Float, 1, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
        auto p = [MTL4RenderPassDescriptor new];
        auto ca = p.colorAttachments[0];
        ca.texture = cms;
        ca.resolveTexture = cres;
        ca.loadAction = MTLLoadActionClear;
        ca.storeAction = MTLStoreActionMultisampleResolve;
        ca.clearColor = MTLClearColorMake(0.25, 0.5, 0.75, 1.0);
        auto da = p.depthAttachment;
        da.texture = dms;
        da.resolveTexture = dres;
        da.loadAction = MTLLoadActionClear;
        da.storeAction = MTLStoreActionStoreAndMultisampleResolve;
        da.clearDepth = 0.25;
        da.depthResolveFilter = MTLMultisampleDepthResolveFilterMax;
        RenderPassSnapshot snap;
        assert(nm4FreezeRenderPass(p, dev, snap));
        assert(snap.sampleCount == 4 && snap.depth.active);
        assert(snap.depth.resolveTexture == dres && snap.depth.loadAction == MTLLoadActionClear);
        assert(snap.depth.storeAction == MTLStoreActionStoreAndMultisampleResolve);
        assert(snap.depth.resolveFilter == MTLMultisampleDepthResolveFilterMax);
        auto l = nm4MakeRenderPassDescriptor(snap);
        assert(l.colorAttachments[0].resolveTexture == cres);
        assert(l.colorAttachments[0].storeAction == MTLStoreActionMultisampleResolve);
        assert(l.depthAttachment.texture == dms && l.depthAttachment.resolveTexture == dres);
        assert(l.depthAttachment.clearDepth == 0.25);
        assert(l.depthAttachment.depthResolveFilter == MTLMultisampleDepthResolveFilterMax);
    }

    // 4x MSAA + resolve, both resolve store actions.
    NSArray<NSNumber *> *msFmts = @[ @(MTLPixelFormatRGBA8Unorm), @(MTLPixelFormatRGBA8Unorm) ];
    auto mspso = makePso(dev, lib, @"vgen", @"fms", msFmts, 4, MTLPixelFormatInvalid, nil);
    for (int sa = 0; sa < 2; ++sa) {
        const MTLStoreAction store = sa ? MTLStoreActionStoreAndMultisampleResolve : MTLStoreActionMultisampleResolve;
        auto makeMsSet = [&](NSMutableArray<id<MTLTexture>> *out) {
            for (int i = 0; i < 2; ++i) {
                [out addObject:makeTex(dev, W, H, MTLPixelFormatRGBA8Unorm, 4, MTLTextureUsageRenderTarget,
                                       MTLStorageModePrivate)];
                [out addObject:makeTex(dev, W, H, MTLPixelFormatRGBA8Unorm)];
            }
        };
        auto fillMs = [&](MTL4RenderPassDescriptor *p, NSArray<id<MTLTexture>> *ts) {
            for (int i = 0; i < 2; ++i) {
                auto a = p.colorAttachments[i];
                a.texture = ts[i * 2];
                a.resolveTexture = ts[i * 2 + 1];
                a.loadAction = MTLLoadActionClear;
                a.storeAction = store;
                a.clearColor = MTLClearColorMake(0.25, 0.5, 0.75, 1.0);
            }
        };
        auto fillMsLegacy = [&](MTLRenderPassDescriptor *p, NSArray<id<MTLTexture>> *ts) {
            for (int i = 0; i < 2; ++i) {
                auto a = p.colorAttachments[i];
                a.texture = ts[i * 2];
                a.resolveTexture = ts[i * 2 + 1];
                a.loadAction = MTLLoadActionClear;
                a.storeAction = store;
                a.clearColor = MTLClearColorMake(0.25, 0.5, 0.75, 1.0);
            }
        };
        NSMutableArray<id<MTLTexture>> *bt = [NSMutableArray array];
        makeMsSet(bt);
        auto bp = [MTL4RenderPassDescriptor new];
        fillMs(bp, bt);
        RenderPassSnapshot msnap;
        assert(nm4FreezeRenderPass(bp, dev, msnap));
        assert(msnap.sampleCount == 4 && msnap.colorCount == 2);
        assert(msnap.colors[0].storeAction == store && msnap.colors[0].resolveTexture == bt[1]);
        renderBridge(dev, bp, @[ mspso ]);
        std::vector<std::vector<uint8_t>> bres = {readTex(bt[1], MTLPixelFormatRGBA8Unorm),
                                                  readTex(bt[3], MTLPixelFormatRGBA8Unorm)};
        NSMutableArray<id<MTLTexture>> *lt = [NSMutableArray array];
        makeMsSet(lt);
        auto lp = [MTLRenderPassDescriptor renderPassDescriptor];
        fillMsLegacy(lp, lt);
        renderLegacy(dev, lp, @[ mspso ]);
        for (int i = 0; i < 2; ++i)
            sameBytes(bres[i], readTex(lt[i * 2 + 1], MTLPixelFormatRGBA8Unorm), "MSAA bridge vs legacy");
        NSMutableArray<id<MTLTexture>> *nt = [NSMutableArray array];
        makeMsSet(nt);
        auto np = [MTL4RenderPassDescriptor new];
        fillMs(np, nt);
        renderNative4(dev, np, @[ mspso ], nt);
        for (int i = 0; i < 2; ++i)
            sameBytes(bres[i], readTex(nt[i * 2 + 1], MTLPixelFormatRGBA8Unorm), "MSAA bridge vs native Metal4");
        auto &r0 = bres[0];
        for (NSUInteger i = 0; i < r0.size(); i += 4) {
            nearByte(r0[i + 0], 0.5 * 255.0, "MSAA resolve att0 red");
            nearByte(r0[i + 1], 0.25 * 255.0, "MSAA resolve att0 green");
            nearByte(r0[i + 2], 0.75 * 255.0, "MSAA resolve att0 blue");
            assert(r0[i + 3] == 255);
        }
        auto &r1 = bres[1];
        nearByte(r1[0], 0.1 * 255.0, "MSAA resolve att1 red");
        nearByte(r1[1], 0.2 * 255.0, "MSAA resolve att1 green");
        nearByte(r1[2], 0.3 * 255.0, "MSAA resolve att1 blue");
        assert(r1[3] == 255);
    }
    puts("depth + 4x MSAA resolve: depth32 clear/store, 2 targets semi/store-and-resolve bridge=legacy=native PASS");
}

static void rejections(id<MTLDevice> dev) {
    auto t = makeTex(dev, 16, 12, MTLPixelFormatRGBA8Unorm);
    auto t2 = makeTex(dev, 8, 12, MTLPixelFormatRGBA8Unorm);
    auto t4 = makeTex(dev, 16, 12, MTLPixelFormatRGBA8Unorm, 4, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
    auto r4 = makeTex(dev, 16, 12, MTLPixelFormatRGBA8Unorm);
    auto otherFmt = makeTex(dev, 16, 12, MTLPixelFormatBGRA8Unorm);
    auto depth =
        makeTex(dev, 16, 12, MTLPixelFormatDepth32Float, 1, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
    auto depthSmall =
        makeTex(dev, 8, 12, MTLPixelFormatDepth32Float, 1, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
    auto depth4 =
        makeTex(dev, 16, 12, MTLPixelFormatDepth32Float, 4, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
    auto noRt = makeTex(dev, 16, 12, MTLPixelFormatRGBA8Unorm, 1, MTLTextureUsageShaderRead, MTLStorageModeShared);
    auto depthAsColor =
        makeTex(dev, 16, 12, MTLPixelFormatDepth32Float, 1, MTLTextureUsageRenderTarget, MTLStorageModePrivate);
    RenderPassSnapshot snap;

    auto baseColor = ^MTL4RenderPassDescriptor * {
        auto p = [MTL4RenderPassDescriptor new];
        auto a = p.colorAttachments[0];
        a.texture = t;
        a.loadAction = MTLLoadActionClear;
        a.storeAction = MTLStoreActionStore;
        return p;
    };
    assert(!nm4FreezeRenderPass(nil, dev, snap));
    {
        auto p = [MTL4RenderPassDescriptor new];
        assert(!nm4FreezeRenderPass(p, dev, snap));
    }
    {
        auto p = baseColor();
        assert(nm4FreezeRenderPass(p, dev, snap));
    }
    {  // no color, depth only
        auto p = [MTL4RenderPassDescriptor new];
        p.depthAttachment.texture = depth;
        p.depthAttachment.loadAction = MTLLoadActionClear;
        p.depthAttachment.storeAction = MTLStoreActionStore;
        assert(nm4FreezeRenderPass(p, dev, snap) && snap.colorCount == 0 && snap.depth.active);
        p.depthAttachment.texture = nil;
        assert(!nm4FreezeRenderPass(p, dev, snap));
    }
    {  // mismatched color size
        auto p = baseColor();
        p.colorAttachments[1].texture = t2;
        p.colorAttachments[1].loadAction = MTLLoadActionClear;
        p.colorAttachments[1].storeAction = MTLStoreActionStore;
        assert(!nm4FreezeRenderPass(p, dev, snap));
    }
    {  // sparse color target
        auto p = [MTL4RenderPassDescriptor new];
        p.colorAttachments[1].texture = t;
        p.colorAttachments[1].loadAction = MTLLoadActionClear;
        p.colorAttachments[1].storeAction = MTLStoreActionStore;
        assert(nm4FreezeRenderPass(p, dev, snap) && snap.colorCount == 2 && !snap.colors[0].active &&
               snap.colors[1].active);
    }
    {  // duplicate destination subresources must still fail with 5 targets
        auto p = baseColor();
        for (int i = 1; i < 5; ++i) {
            p.colorAttachments[i].texture = t;
            p.colorAttachments[i].loadAction = MTLLoadActionClear;
            p.colorAttachments[i].storeAction = MTLStoreActionStore;
        }
        assert(!nm4FreezeRenderPass(p, dev, snap));
    }
    {  // renderTargetWidth/Height larger than target
        auto p = baseColor();
        p.renderTargetWidth = 17;
        assert(!nm4FreezeRenderPass(p, dev, snap));
        auto q = baseColor();
        q.renderTargetHeight = 13;
        assert(!nm4FreezeRenderPass(q, dev, snap));
        auto ok = baseColor();
        ok.renderTargetWidth = 8;
        ok.renderTargetHeight = 6;
        assert(nm4FreezeRenderPass(ok, dev, snap) && snap.renderTargetWidth == 8);
    }
    {  // unsupported or non-render-target formats
        auto p = baseColor();
        p.colorAttachments[0].texture = noRt;
        assert(!nm4FreezeRenderPass(p, dev, snap));
        auto q = baseColor();
        q.colorAttachments[0].texture = depthAsColor;
        assert(!nm4FreezeRenderPass(q, dev, snap));
    }
    {  // subresource selectors
        auto p = baseColor();
        p.colorAttachments[0].level = 1;
        assert(!nm4FreezeRenderPass(p, dev, snap));
        auto q = baseColor();
        q.colorAttachments[0].slice = 1;
        assert(!nm4FreezeRenderPass(q, dev, snap));
        auto r = baseColor();
        r.colorAttachments[0].depthPlane = 1;
        assert(!nm4FreezeRenderPass(r, dev, snap));
    }
    {  // action validation and NaN clear
        auto p = baseColor();
        p.colorAttachments[0].loadAction = (MTLLoadAction)9;
        assert(!nm4FreezeRenderPass(p, dev, snap));
        auto q = baseColor();
        q.colorAttachments[0].storeAction = MTLStoreActionUnknown;
        assert(nm4FreezeRenderPass(q, dev, snap) && snap.colors[0].storeAction == MTLStoreActionUnknown);
        auto r = baseColor();
        r.colorAttachments[0].storeAction = MTLStoreActionCustomSampleDepthStore;
        assert(!nm4FreezeRenderPass(r, dev, snap));
        auto n = baseColor();
        n.colorAttachments[0].clearColor = MTLClearColorMake(NAN, 0, 0, 1);
        assert(!nm4FreezeRenderPass(n, dev, snap));
    }
    {  // MSAA sample mismatch and resolve validation
        auto p = baseColor();
        p.colorAttachments[1].texture = t4;
        p.colorAttachments[1].loadAction = MTLLoadActionClear;
        p.colorAttachments[1].storeAction = MTLStoreActionStore;
        assert(!nm4FreezeRenderPass(p, dev, snap));
        auto p1 = baseColor();
        p1.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        p1.colorAttachments[0].resolveTexture = r4;
        assert(!nm4FreezeRenderPass(p1, dev, snap));
        auto p2 = baseColor();
        p2.colorAttachments[0].texture = t4;
        p2.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        assert(!nm4FreezeRenderPass(p2, dev, snap));  // missing resolveTexture
        auto p3 = baseColor();
        p3.colorAttachments[0].texture = t4;
        p3.colorAttachments[0].storeAction = MTLStoreActionStore;
        p3.colorAttachments[0].resolveTexture = r4;
        assert(!nm4FreezeRenderPass(p3, dev, snap));  // resolve with Store
        auto p4 = baseColor();
        p4.colorAttachments[0].texture = t4;
        p4.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        p4.colorAttachments[0].resolveTexture = otherFmt;
        assert(!nm4FreezeRenderPass(p4, dev, snap));  // format mismatch
        auto p5 = baseColor();
        p5.colorAttachments[0].texture = t4;
        p5.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        p5.colorAttachments[0].resolveTexture = t2;
        assert(!nm4FreezeRenderPass(p5, dev, snap));  // size mismatch
        auto p6 = baseColor();
        p6.colorAttachments[0].texture = t4;
        p6.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        p6.colorAttachments[0].resolveTexture = r4;
        p6.colorAttachments[0].resolveLevel = 1;
        assert(!nm4FreezeRenderPass(p6, dev, snap));
    }
    {  // depth validation
        auto p = baseColor();
        p.depthAttachment.texture = depthSmall;
        p.depthAttachment.loadAction = MTLLoadActionClear;
        p.depthAttachment.storeAction = MTLStoreActionStore;
        assert(!nm4FreezeRenderPass(p, dev, snap));
        auto q = baseColor();
        q.depthAttachment.texture = t;
        q.depthAttachment.loadAction = MTLLoadActionClear;
        q.depthAttachment.storeAction = MTLStoreActionStore;
        assert(!nm4FreezeRenderPass(q, dev, snap));
        auto r = baseColor();
        r.colorAttachments[0].texture = t4;
        r.depthAttachment.texture = depth;
        r.depthAttachment.loadAction = MTLLoadActionClear;
        r.depthAttachment.storeAction = MTLStoreActionStore;
        assert(!nm4FreezeRenderPass(r, dev, snap));
        auto s = baseColor();
        s.depthAttachment.texture = depth;
        s.depthAttachment.loadAction = MTLLoadActionClear;
        s.depthAttachment.storeAction = MTLStoreActionStore;
        s.depthAttachment.clearDepth = INFINITY;
        assert(!nm4FreezeRenderPass(s, dev, snap));
        auto u = baseColor();
        u.depthAttachment.texture = depth;
        u.depthAttachment.loadAction = MTLLoadActionClear;
        u.depthAttachment.storeAction = MTLStoreActionMultisampleResolve;
        assert(!nm4FreezeRenderPass(u, dev, snap));
        auto ok4 = baseColor();
        ok4.colorAttachments[0].texture = t4;
        ok4.colorAttachments[0].storeAction = MTLStoreActionStore;
        ok4.depthAttachment.texture = depth4;
        ok4.depthAttachment.loadAction = MTLLoadActionClear;
        ok4.depthAttachment.storeAction = MTLStoreActionStore;
        assert(nm4FreezeRenderPass(ok4, dev, snap));
    }
    {  // stencil and unsupported pass features
        auto p = baseColor();
        p.stencilAttachment.texture = depth;
        assert(!nm4FreezeRenderPass(p, dev, snap));
        auto q = baseColor();
        q.visibilityResultBuffer = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        assert(nm4FreezeRenderPass(q, dev, snap) && snap.visibility == q.visibilityResultBuffer);
        auto r = baseColor();
        r.renderTargetArrayLength = 2;
        assert(!nm4FreezeRenderPass(r, dev, snap));
        auto s = baseColor();
        s.tileWidth = 1;
        assert(!nm4FreezeRenderPass(s, dev, snap));
        auto u = baseColor();
        u.tileHeight = 1;
        assert(!nm4FreezeRenderPass(u, dev, snap));
        auto v = baseColor();
        v.imageblockSampleLength = 4;
        assert(!nm4FreezeRenderPass(v, dev, snap));
        auto w = baseColor();
        w.threadgroupMemoryLength = 16;
        assert(!nm4FreezeRenderPass(w, dev, snap));
        auto x = baseColor();
        x.supportColorAttachmentMapping = YES;
        assert(!nm4FreezeRenderPass(x, dev, snap));
        auto y = baseColor();
        y.defaultRasterSampleCount = 4;
        assert(!nm4FreezeRenderPass(y, dev, snap));
        auto z = baseColor();
        MTLSamplePosition pos[2] = {{0.25f, 0.25f}, {0.75f, 0.75f}};
        [z setSamplePositions:pos count:2];
        assert(!nm4FreezeRenderPass(z, dev, snap));
    }
    {  // RenderPass and Queue::Buffer::replayRender argument validation
        Queue q([dev newCommandQueue]);
        auto pool = std::make_shared<Queue::Allocator>(q);
        auto b = std::make_shared<Queue::Buffer>(q);
        assert(b->begin(pool) == Error::ok);
        RenderPassSnapshot empty;
        RenderPass zero(dev, empty.width, empty.height);
        assert(b->replayRender(nm4MakeRenderPassDescriptor(empty), zero) == Error::invalid);
        auto p = baseColor();
        assert(nm4FreezeRenderPass(p, dev, snap));
        RenderPass recording(dev, snap.width, snap.height);
        auto target = nm4MakeRenderPassDescriptor(snap);
        assert(b->replayRender(target, recording) == Error::ok);
        // The combined API validates each pipeline before recording its draw.
        assert(recording.setPipelineState(nil) == Error::invalid);
        assert(recording.setPipelineState((id<MTLRenderPipelineState>)[NSObject new]) == Error::foreign);
        assert(recording.draw(MTLPrimitiveTypeTriangle, 0, 3) == Error::state);
        assert(recording.empty());
        assert(b->end() == Error::ok);
        assert(b->replayRender(target, recording) == Error::state);
        assert(b->discard() == Error::ok);
    }
    puts("rejections: size/sample/format/resolve/depth/stencil/unsupported fields/render args PASS");
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            puts("no Mac GPU");
            return 77;
        }
        printf("GPU: %s\n", dev.name.UTF8String);
        clearColorCaptureAndSnapshot(dev);
        mrtFormats(dev);
        loadStoreMaskBlend(dev);
        multiDrawReplay(dev);
        storeDontCareRender(dev);
        depthAndMsaa(dev);
        rejections(dev);
        puts("metal4_targets_reference PASS");
    }
}
