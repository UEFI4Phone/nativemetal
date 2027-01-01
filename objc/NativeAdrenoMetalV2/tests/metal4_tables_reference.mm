// SPDX-License-Identifier: BSD-2-Clause-Patent
// Metal4 texture/sampler bridge tests. On macOS this compares the opt-in C++
// bridge, legacy Metal encoders and native Metal4 argument tables with a real
// sampling/write shader on the host GPU. The driver-linking build additionally
// exercises NMMetal4Device.inc/NMMetal4.inc against the mock host device.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>
#ifndef NM4_HOST_BRIDGE
#include "../NMMetal4Queue.hpp"
using namespace nm4;
#endif

static void waitSem(dispatch_semaphore_t s) {
    assert(dispatch_semaphore_wait(s, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)) == 0);
}

static const char *kShaderSource = R"(
#include <metal_stdlib>
using namespace metal;
kernel void sample(device float *out [[buffer(0)]],
                     constant float *scale [[buffer(1)]],
                     texture2d<float> src [[texture(0)]],
                     sampler smp [[sampler(0)]],
                     uint i [[thread_position_in_grid]]) {
    uint x = i % 4u, y = i / 4u;
    float2 uv = (float2(x, y) + 0.5f) / float2(4.0f, 4.0f);
    out[i] = src.sample(smp, uv).r * scale[0];
}
kernel void sampleAt(device float *out [[buffer(0)]],
                       constant float2 *uvp [[buffer(1)]],
                       texture2d<float> src [[texture(0)]],
                       sampler smp [[sampler(0)]],
                       uint i [[thread_position_in_grid]]) {
    if (i == 0u) out[0] = src.sample(smp, uvp[0]).r;
}
kernel void write(texture2d<float, access::write> dst [[texture(0)]],
                    constant float *src [[buffer(0)]],
                    uint i [[thread_position_in_grid]]) {
    dst.write(float4(src[i], src[i] * 0.5f, 1.0f - src[i], 1.0f),
              uint2(i % 4u, i / 4u));
}
struct VOut { float4 pos [[position]]; float2 uv; float v; };
vertex VOut vs(uint vid [[vertex_id]],
                   constant float *vb [[buffer(0)]],
                   texture2d<float> vt [[texture(0)]],
                   sampler vsmp [[sampler(0)]]) {
    float2 p = float2(vid == 1u ? 3.0f : -1.0f, vid == 2u ? 3.0f : -1.0f);
    VOut o;
    o.pos = float4(p, 0.0f, 1.0f);
    o.uv = p * 0.5f + 0.5f;
    o.v = vt.sample(vsmp, float2(0.5f, 0.5f)).r + vb[0];
    return o;
}
fragment float4 fs(VOut in [[stage_in]],
                     constant float *fb [[buffer(0)]],
                     texture2d<float> ft [[texture(0)]],
                     sampler fsmp [[sampler(0)]]) {
    float f = ft.sample(fsmp, in.uv).r;
    return float4(in.v, f, fb[0], 1.0f);
}
)";

static id<MTLTexture> makeTex2D(id<MTLDevice> dev, NSUInteger w, NSUInteger h, MTLPixelFormat fmt,
                                MTLTextureUsage usage, const void *bytes, NSUInteger bpr) {
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = usage;
    id<MTLTexture> t = [dev newTextureWithDescriptor:td];
    assert(t);
    if (bytes) [t replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:bytes bytesPerRow:bpr];
    return t;
}

static id<MTLSamplerState> makeSampler(id<MTLDevice> dev, MTLSamplerMinMagFilter filt) {
    auto sd = [MTLSamplerDescriptor new];
    sd.minFilter = filt;
    sd.magFilter = filt;
    sd.sAddressMode = MTLSamplerAddressModeClampToEdge;
    sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    sd.mipFilter = MTLSamplerMipFilterNotMipmapped;
    id<MTLSamplerState> s = [dev newSamplerStateWithDescriptor:sd];
    assert(s);
    return s;
}

static id<MTLTexture> makeRGBA8Tex(id<MTLDevice> dev, NSUInteger w, NSUInteger h, MTLTextureUsage usage,
                                   const uint8_t *data) {
    return makeTex2D(dev, w, h, MTLPixelFormatRGBA8Unorm, usage, data, w * 4);
}

static void waitLegacy(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) NSLog(@"legacy CB error: %@", cb.error);
    assert(cb.status == MTLCommandBufferStatusCompleted && !cb.error);
}

static void readBytes(id<MTLTexture> tex, void *dst, NSUInteger w, NSUInteger h, NSUInteger bpr) {
    [tex getBytes:dst bytesPerRow:bpr fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
}

static void commit4(id<MTL4CommandQueue> q, id<MTL4CommandBuffer> cb) {
    auto opts = [MTL4CommitOptions new];
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block NSError *err = nil;
    [opts addFeedbackHandler:^(id<MTL4CommitFeedback> f) {
        err = f.error;
        dispatch_semaphore_signal(done);
    }];
    id<MTL4CommandBuffer> batch[] = {cb};
    [q commit:batch count:1 options:opts];
    waitSem(done);
    if (err) NSLog(@"native MTL4 error: %@", err);
    assert(!err);
}

static id<MTL4ArgumentTable> nativeTable(id<MTLDevice> dev, NSUInteger buffers, NSUInteger textures,
                                         NSUInteger samplers) {
    auto d = [MTL4ArgumentTableDescriptor new];
    d.maxBufferBindCount = buffers;
    d.maxTextureBindCount = textures;
    d.maxSamplerStateBindCount = samplers;
    NSError *e = nil;
    id<MTL4ArgumentTable> tab = [dev newArgumentTableWithDescriptor:d error:&e];
    assert(tab && !e);
    return tab;
}

static id<MTLRenderPipelineState> makeRenderPSO(id<MTLDevice> dev, id<MTLLibrary> lib) {
    NSError *e = nil;
    Compiler comp(dev);
    id<MTLRenderPipelineState> pso = comp.triangle(lib, @"vs", @"fs", &e);
    if (!pso) NSLog(@"render PSO: %@", e);
    assert(pso && !e);
    return pso;
}

#ifndef NM4_HOST_BRIDGE
static void testComputeSample(id<MTLDevice> dev, id<MTLLibrary> lib, id<MTLComputePipelineState> pso) {
    float pix[16];
    for (int i = 0; i < 16; ++i) pix[i] = i + 0.5f;
    id<MTLTexture> texA =
        makeTex2D(dev, 4, 4, MTLPixelFormatR32Float, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, pix, 16);
    float pixB[16];
    for (int i = 0; i < 16; ++i) pixB[i] = i + 100.5f;
    id<MTLTexture> texB =
        makeTex2D(dev, 4, 4, MTLPixelFormatR32Float, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, pixB, 16);
    id<MTLSamplerState> smp = makeSampler(dev, MTLSamplerMinMagFilterNearest);
    id<MTLBuffer> outLegacy = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    id<MTLBuffer> outBridge = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    id<MTLBuffer> outNative = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    id<MTLBuffer> scale = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    ((float *)scale.contents)[0] = 2.0f;
    memset(outLegacy.contents, 0, 64);
    memset(outBridge.contents, 0, 64);
    memset(outNative.contents, 0, 64);

    auto lq = [dev newCommandQueue];
    id<MTLCommandBuffer> lcb = [lq commandBuffer];
    id<MTLComputeCommandEncoder> le = [lcb computeCommandEncoder];
    [le setComputePipelineState:pso];
    [le setBuffer:outLegacy offset:0 atIndex:0];
    [le setBuffer:scale offset:0 atIndex:1];
    [le setTexture:texA atIndex:0];
    [le setSamplerState:smp atIndex:0];
    [le dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
    [le endEncoding];
    waitLegacy(lcb);

    Queue q([dev newCommandQueue]);
    Queue other([dev newCommandQueue]);
    auto pool = std::make_shared<Queue::Allocator>(q);
    auto b = std::make_shared<Queue::Buffer>(q);
    assert(b->begin(pool) == Error::ok);
    Queue::Arguments args(q, 2, 1, 1);
    Queue::Arguments bad(q, 2, 1, 1);
    Queue::Arguments zero(q, 0, 0, 0);
    Queue::Arguments oversized(q, 1, 129, 0);
    Queue::Arguments otherArgs(other, 2, 1, 1);
    assert(bad.setAddress(0, outBridge, outBridge.gpuAddress, 64) == Error::ok);
    assert(bad.setAddress(1, scale, scale.gpuAddress, 16) == Error::ok);
    assert(b->compute(pso, bad, 1, 16) == Error::invalid);
    assert(b->compute(pso, zero, 1, 16) == Error::invalid);
    assert(b->compute(pso, oversized, 1, 16) == Error::invalid);
    assert(args.setAddress(0, outBridge, outBridge.gpuAddress, 64) == Error::ok);
    assert(args.setAddress(1, scale, scale.gpuAddress, 16) == Error::ok);
    assert(args.setAddress(2, scale, scale.gpuAddress, 16) == Error::invalid);
    assert(args.setTexture(0, texA) == Error::ok);
    assert(args.setTexture(1, texB) == Error::invalid);
    assert(args.setSampler(0, smp) == Error::ok);
    assert(args.setSampler(1, smp) == Error::invalid);
    assert(args.setTexture(0, nil) == Error::foreign);
    assert(args.setTexture(0, texA) == Error::ok);
    assert(args.setSampler(0, nil) == Error::foreign);
    assert(args.setSampler(0, smp) == Error::ok);
    assert(bad.setTexture(1, texA) == Error::invalid);
    assert(bad.setSampler(1, smp) == Error::invalid);
    assert(otherArgs.setAddress(0, outLegacy, outLegacy.gpuAddress, 64) == Error::ok);
    assert(otherArgs.setAddress(1, scale, scale.gpuAddress, 16) == Error::ok);
    assert(otherArgs.setTexture(0, texA) == Error::ok);
    assert(otherArgs.setSampler(0, smp) == Error::ok);
    assert(b->compute(pso, otherArgs, 1, 16) == Error::foreign);

    assert(b->compute(pso, args, 1, 16) == Error::ok);
    // Rebind both texture and scale after recording; the command must snapshot.
    id<MTLBuffer> scaleAlt = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    ((float *)scaleAlt.contents)[0] = 7.0f;
    assert(args.setAddress(1, scaleAlt, scaleAlt.gpuAddress, 16) == Error::ok);
    assert(args.setTexture(0, texB) == Error::ok);
    assert(b->end() == Error::ok);
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    __block Error finish = Error::encoding;
    assert(q.commit(b, ^(Error e, NSError *err) {
        (void)err;
        finish = e;
        dispatch_semaphore_signal(done);
    }) == Error::ok);
    waitSem(done);
    assert(finish == Error::ok);

    assert(!memcmp(outBridge.contents, outLegacy.contents, 64));
    for (int i = 0; i < 16; ++i) assert(((float *)outBridge.contents)[i] == (i + 0.5f) * 2.0f);
    puts("compute sample: bridge snapshot(tex+scale) vs legacy vs CPU 64/64 bytes PASS");

    // Native Metal4 argument table comparison, including setResource and rebinding snapshot.
    if (@available(macOS 26.0, *)) {
        NSError *e = nil;
        auto compiler = [dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&e];
        assert(compiler && !e);
        auto fd = [MTL4LibraryFunctionDescriptor new];
        fd.name = @"sample";
        fd.library = lib;
        auto pd = [MTL4ComputePipelineDescriptor new];
        pd.computeFunctionDescriptor = fd;
        id<MTLComputePipelineState> npso = [compiler newComputePipelineStateWithDescriptor:pd
                                                                       compilerTaskOptions:nil
                                                                                     error:&e];
        assert(npso && !e);
        id<MTL4ArgumentTable> nt = nativeTable(dev, 2, 1, 1);
        [nt setResource:MTLResourceID{outNative.gpuAddress} atBufferIndex:0];
        [nt setAddress:scale.gpuAddress atIndex:1];
        [nt setTexture:texA.gpuResourceID atIndex:0];
        [nt setSamplerState:smp.gpuResourceID atIndex:0];
        auto q4 = [dev newMTL4CommandQueue];
        auto a4 = [dev newCommandAllocator];
        auto cb4 = [dev newCommandBuffer];
        auto rs = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&e];
        assert(q4 && a4 && cb4 && rs && !e);
        [rs addAllocation:outNative];
        [rs addAllocation:scale];
        [rs addAllocation:texA];
        [rs commit];
        [cb4 beginCommandBufferWithAllocator:a4];
        [cb4 useResidencySet:rs];
        auto ne = [cb4 computeCommandEncoder];
        [ne setComputePipelineState:npso];
        [ne setArgumentTable:nt];
        [ne dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
        [ne endEncoding];
        [cb4 endCommandBuffer];
        // Rebind after encoding: Metal4 snapshots at dispatch encode.
        [nt setTexture:texB.gpuResourceID atIndex:0];
        commit4(q4, cb4);
        assert(!memcmp(outNative.contents, outBridge.contents, 64));
        puts("compute sample: native Mac Metal4 vs bridge snapshot 64/64 bytes PASS");
    }

    // Re-record using the rebound table to prove new binding is live.
    memset(outBridge.contents, 0, 64);
    assert(pool->reset() == Error::ok);
    auto b2 = std::make_shared<Queue::Buffer>(q);
    assert(b2->begin(pool) == Error::ok);
    assert(args.setAddress(0, outBridge, outBridge.gpuAddress, 64) == Error::ok);
    assert(b2->compute(pso, args, 1, 16) == Error::ok);
    assert(b2->end() == Error::ok);
    dispatch_semaphore_t d2 = dispatch_semaphore_create(0);
    assert(q.commit(b2, ^(Error e, NSError *) {
        assert(e == Error::ok);
        dispatch_semaphore_signal(d2);
    }) == Error::ok);
    waitSem(d2);
    for (int i = 0; i < 16; ++i) assert(((float *)outBridge.contents)[i] == (i + 100.5f) * 7.0f);
    puts("compute sample: rebound table texture+scale live 16/16 values PASS");
}

static void testComputeWrite(id<MTLDevice> dev, id<MTLLibrary> lib, id<MTLComputePipelineState> pso) {
    float src[16];
    for (int i = 0; i < 16; ++i) src[i] = (i + 0.25f) / 17.0f;
    id<MTLBuffer> in = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    memcpy(in.contents, src, 64);
    id<MTLTexture> dstLegacy = makeRGBA8Tex(dev, 4, 4, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, nullptr);
    id<MTLTexture> dstBridge = makeRGBA8Tex(dev, 4, 4, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, nullptr);
    id<MTLTexture> dstNative = makeRGBA8Tex(dev, 4, 4, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, nullptr);

    auto lq = [dev newCommandQueue];
    id<MTLCommandBuffer> lcb = [lq commandBuffer];
    id<MTLComputeCommandEncoder> le = [lcb computeCommandEncoder];
    [le setComputePipelineState:pso];
    [le setBuffer:in offset:0 atIndex:0];
    [le setTexture:dstLegacy atIndex:0];
    [le dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
    [le endEncoding];
    waitLegacy(lcb);

    Queue q([dev newCommandQueue]);
    auto pool = std::make_shared<Queue::Allocator>(q);
    auto b = std::make_shared<Queue::Buffer>(q);
    assert(b->begin(pool) == Error::ok);
    Queue::Arguments args(q, 1, 1, 0);
    assert(args.setAddress(0, in, in.gpuAddress, 64) == Error::ok);
    assert(args.setTexture(0, dstBridge) == Error::ok);
    assert(args.setSampler(0, makeSampler(dev, MTLSamplerMinMagFilterNearest)) == Error::invalid);
    assert(b->compute(pso, args, 1, 16) == Error::ok);
    assert(b->end() == Error::ok);
    dispatch_semaphore_t s = dispatch_semaphore_create(0);
    assert(q.commit(b, ^(Error e, NSError *) {
        assert(e == Error::ok);
        dispatch_semaphore_signal(s);
    }) == Error::ok);
    waitSem(s);

    uint8_t legacy[64], bridge[64];
    readBytes(dstLegacy, legacy, 4, 4, 16);
    readBytes(dstBridge, bridge, 4, 4, 16);
    assert(!memcmp(legacy, bridge, 64));
    for (int i = 0; i < 16; ++i) {
        auto q8 = [](float x) -> uint8_t {
            float c = x < 0 ? 0 : (x > 1 ? 1 : x);
            return (uint8_t)std::floor(c * 255.0f + 0.5f);
        };
        const float v = src[i];
        assert(bridge[i * 4 + 0] == q8(v));
        assert(bridge[i * 4 + 1] == q8(v * 0.5f));
        assert(bridge[i * 4 + 2] == q8(1.0f - v));
        assert(bridge[i * 4 + 3] == 255);
    }
    puts("compute write: bridge vs legacy vs CPU 64/64 bytes PASS");

    if (@available(macOS 26.0, *)) {
        NSError *e = nil;
        auto compiler = [dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&e];
        assert(compiler && !e);
        auto fd = [MTL4LibraryFunctionDescriptor new];
        fd.name = @"write";
        fd.library = lib;
        auto pd = [MTL4ComputePipelineDescriptor new];
        pd.computeFunctionDescriptor = fd;
        id<MTLComputePipelineState> npso = [compiler newComputePipelineStateWithDescriptor:pd
                                                                       compilerTaskOptions:nil
                                                                                     error:&e];
        assert(npso && !e);
        id<MTL4ArgumentTable> nt = nativeTable(dev, 1, 1, 0);
        [nt setAddress:in.gpuAddress atIndex:0];
        [nt setTexture:dstNative.gpuResourceID atIndex:0];
        auto q4 = [dev newMTL4CommandQueue];
        auto a4 = [dev newCommandAllocator];
        auto cb4 = [dev newCommandBuffer];
        auto rs = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&e];
        assert(q4 && a4 && cb4 && rs && !e);
        [rs addAllocation:in];
        [rs addAllocation:dstNative];
        [rs commit];
        [cb4 beginCommandBufferWithAllocator:a4];
        [cb4 useResidencySet:rs];
        auto ne = [cb4 computeCommandEncoder];
        [ne setComputePipelineState:npso];
        [ne setArgumentTable:nt];
        [ne dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
        [ne endEncoding];
        [cb4 endCommandBuffer];
        commit4(q4, cb4);
        uint8_t native[64];
        readBytes(dstNative, native, 4, 4, 16);
        assert(!memcmp(native, bridge, 64));
        puts("compute write: native Mac Metal4 vs bridge 64/64 bytes PASS");
    }
}

static void testSamplerRebinding(id<MTLDevice> dev, id<MTLLibrary> lib, id<MTLComputePipelineState> pso) {
    (void)lib;
    float aVals[4] = {0, 10, 20, 30};
    float bVals[4] = {100, 110, 120, 130};
    id<MTLTexture> texA =
        makeTex2D(dev, 2, 2, MTLPixelFormatR32Float, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, aVals, 8);
    id<MTLTexture> texB =
        makeTex2D(dev, 2, 2, MTLPixelFormatR32Float, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, bVals, 8);
    id<MTLSamplerState> nearest = makeSampler(dev, MTLSamplerMinMagFilterNearest);
    id<MTLSamplerState> linear = makeSampler(dev, MTLSamplerMinMagFilterLinear);
    float uvv[2] = {0.375f, 0.375f};
    id<MTLBuffer> uv = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    memset(uv.contents, 0, 16);
    memcpy(uv.contents, uvv, 8);

    // Legacy references for (texA, nearest) and (texB, linear).
    auto runLegacy = [&](id<MTLTexture> t, id<MTLSamplerState> smp) {
        id<MTLBuffer> out = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        memset(out.contents, 0, 16);
        auto lq = [dev newCommandQueue];
        id<MTLCommandBuffer> lcb = [lq commandBuffer];
        id<MTLComputeCommandEncoder> le = [lcb computeCommandEncoder];
        [le setComputePipelineState:pso];
        [le setBuffer:out offset:0 atIndex:0];
        [le setBuffer:uv offset:0 atIndex:1];
        [le setTexture:t atIndex:0];
        [le setSamplerState:smp atIndex:0];
        [le dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [le endEncoding];
        waitLegacy(lcb);
        return out;
    };
    id<MTLBuffer> refN = runLegacy(texA, nearest);
    id<MTLBuffer> refL = runLegacy(texB, linear);
    assert(((float *)refN.contents)[0] == 0.0f);
    assert(std::fabs(((float *)refL.contents)[0] - 107.5f) < 1e-4f);

    id<MTLBuffer> outN = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    id<MTLBuffer> outL = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    memset(outN.contents, 0, 16);
    memset(outL.contents, 0, 16);
    Queue q([dev newCommandQueue]);
    auto pool = std::make_shared<Queue::Allocator>(q);
    auto bN = std::make_shared<Queue::Buffer>(q);
    auto bL = std::make_shared<Queue::Buffer>(q);
    Queue::Arguments args(q, 2, 1, 1);
    assert(args.setAddress(0, outN, outN.gpuAddress, 16) == Error::ok);
    assert(args.setAddress(1, uv, uv.gpuAddress, 16) == Error::ok);
    assert(args.setTexture(0, texA) == Error::ok);
    assert(args.setSampler(0, nearest) == Error::ok);
    assert(bN->begin(pool) == Error::ok);
    assert(bN->compute(pso, args, 1, 1) == Error::ok);
    assert(bN->end() == Error::ok);
    // Rebind the same table to texture B and the linear sampler; bN must keep A/nearest.
    assert(args.setAddress(0, outL, outL.gpuAddress, 16) == Error::ok);
    assert(args.setTexture(0, texB) == Error::ok);
    assert(args.setSampler(0, linear) == Error::ok);
    assert(bL->begin(pool) == Error::ok);
    assert(bL->compute(pso, args, 1, 1) == Error::ok);
    assert(bL->end() == Error::ok);
    dispatch_semaphore_t s = dispatch_semaphore_create(0);
    assert(q.commitBatch({bN, bL}, ^(Error e, NSError *) {
        assert(e == Error::ok);
        dispatch_semaphore_signal(s);
    }) == Error::ok);
    waitSem(s);
    assert(!memcmp(outN.contents, refN.contents, 4));
    assert(!memcmp(outL.contents, refL.contents, 4));
    assert(std::fabs(((float *)outN.contents)[0]) < 1e-6f);
    assert(std::fabs(((float *)outL.contents)[0] - 107.5f) < 1e-4f);
    puts("rebind snapshot: texture+sampler A/nearest then B/linear 4/4 bytes PASS");
}

static void testRenderVertexFragment(id<MTLDevice> dev, id<MTLLibrary> lib) {
    id<MTLRenderPipelineState> pso = makeRenderPSO(dev, lib);
    uint8_t vtexBytes[4 * 4 * 4];
    for (int i = 0; i < 64; i += 4) {
        vtexBytes[i] = 51;
        vtexBytes[i + 1] = 0;
        vtexBytes[i + 2] = 0;
        vtexBytes[i + 3] = 255;
    }
    uint8_t ftexBytes[4 * 4 * 4];
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x) {
            int i = (y * 4 + x) * 4;
            ftexBytes[i] = (uint8_t)(20 + y * 60 + x * 5);
            ftexBytes[i + 1] = 0;
            ftexBytes[i + 2] = 0;
            ftexBytes[i + 3] = 255;
        }
    id<MTLTexture> vtex = makeRGBA8Tex(dev, 4, 4, MTLTextureUsageShaderRead, vtexBytes);
    id<MTLTexture> ftex = makeRGBA8Tex(dev, 4, 4, MTLTextureUsageShaderRead, ftexBytes);
    id<MTLTexture> vtexB = makeRGBA8Tex(dev, 4, 4, MTLTextureUsageShaderRead, vtexBytes);
    uint8_t ftexBBytes[64];
    memset(ftexBBytes, 200, 64);
    id<MTLTexture> ftexB = makeRGBA8Tex(dev, 4, 4, MTLTextureUsageShaderRead, ftexBBytes);
    id<MTLSamplerState> nearest = makeSampler(dev, MTLSamplerMinMagFilterNearest);
    id<MTLSamplerState> linear = makeSampler(dev, MTLSamplerMinMagFilterLinear);
    id<MTLBuffer> vb = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    id<MTLBuffer> fb = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    ((float *)vb.contents)[0] = 0.25f;
    ((float *)fb.contents)[0] = 0.20f;
    const NSUInteger W = 20, H = 12;
    id<MTLTexture> tgtLegacy = makeRGBA8Tex(dev, W, H, MTLTextureUsageRenderTarget, nullptr);
    id<MTLTexture> tgtBridge = makeRGBA8Tex(dev, W, H, MTLTextureUsageRenderTarget, nullptr);
    id<MTLTexture> tgtNative = makeRGBA8Tex(dev, W, H, MTLTextureUsageRenderTarget, nullptr);

    // Legacy reference.
    {
        auto lq = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [lq commandBuffer];
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        auto a = pass.colorAttachments[0];
        a.texture = tgtLegacy;
        a.loadAction = MTLLoadActionClear;
        a.storeAction = MTLStoreActionStore;
        a.clearColor = MTLClearColorMake(0, 0, 0, 1);
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
        [e setRenderPipelineState:pso];
        [e setVertexBuffer:vb offset:0 atIndex:0];
        [e setVertexTexture:vtex atIndex:0];
        [e setVertexSamplerState:nearest atIndex:0];
        [e setFragmentBuffer:fb offset:0 atIndex:0];
        [e setFragmentTexture:ftex atIndex:0];
        [e setFragmentSamplerState:nearest atIndex:0];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e endEncoding];
        waitLegacy(cb);
    }

    Queue q([dev newCommandQueue]);
    Queue other([dev newCommandQueue]);
    auto pool = std::make_shared<Queue::Allocator>(q);
    auto b = std::make_shared<Queue::Buffer>(q);
    assert(b->begin(pool) == Error::ok);
    Queue::Arguments vArgs(q, 1, 1, 1), fArgs(q, 1, 1, 1), otherArgs(other, 1, 1, 1);
    assert(vArgs.setAddress(0, vb, vb.gpuAddress, 16) == Error::ok);
    assert(vArgs.setTexture(0, vtex) == Error::ok);
    assert(vArgs.setSampler(0, nearest) == Error::ok);
    assert(fArgs.setAddress(0, fb, fb.gpuAddress, 16) == Error::ok);
    assert(fArgs.setTexture(0, ftex) == Error::ok);
    assert(fArgs.setSampler(0, nearest) == Error::ok);
    assert(otherArgs.setAddress(0, vb, vb.gpuAddress, 16) == Error::ok);
    assert(otherArgs.setTexture(0, vtex) == Error::ok);
    assert(otherArgs.setSampler(0, nearest) == Error::ok);
    assert(b->draw(pso, tgtBridge, 0, 3, MTLClearColorMake(0, 0, 0, 1), &otherArgs, &fArgs) == Error::foreign);
    Queue::Arguments missing(q, 1, 1, 1);
    assert(missing.setAddress(0, vb, vb.gpuAddress, 16) == Error::ok);
    assert(b->draw(pso, tgtBridge, 0, 3, MTLClearColorMake(0, 0, 0, 1), &missing, &fArgs) == Error::invalid);
    assert(b->draw(pso, tgtBridge, 0, 3, MTLClearColorMake(0, 0, 0, 1), &vArgs, &fArgs) == Error::ok);
    // Rebind both argument tables after recording; the draw must keep the snapshot.
    assert(vArgs.setTexture(0, vtexB) == Error::ok);
    assert(vArgs.setSampler(0, linear) == Error::ok);
    assert(fArgs.setTexture(0, ftexB) == Error::ok);
    assert(fArgs.setSampler(0, linear) == Error::ok);
    assert(b->end() == Error::ok);
    dispatch_semaphore_t s = dispatch_semaphore_create(0);
    assert(q.commit(b, ^(Error e, NSError *) {
        assert(e == Error::ok);
        dispatch_semaphore_signal(s);
    }) == Error::ok);
    waitSem(s);

    uint8_t legacy[20 * 12 * 4], bridge[20 * 12 * 4], native[20 * 12 * 4];
    readBytes(tgtLegacy, legacy, W, H, W * 4);
    readBytes(tgtBridge, bridge, W, H, W * 4);
    assert(!memcmp(legacy, bridge, sizeof(bridge)));
    for (NSUInteger y = 0; y < H; ++y)
        for (NSUInteger x = 0; x < W; ++x) {
            const float u = (x + 0.5f) / (float)W;
            const float v = 1.0f - (y + 0.5f) / (float)H;
            const int ix = std::min(3, (int)std::floor(u * 4.0f));
            const int iy = std::min(3, (int)std::floor(v * 4.0f));
            const uint8_t expG = ftexBytes[(iy * 4 + ix) * 4];
            const uint8_t *p = &bridge[(y * W + x) * 4];
            if (!(p[0] == 115 && p[1] == expG && p[2] == 51 && p[3] == 255)) {
                fprintf(stderr,
                        "render mismatch x=%lu y=%lu got=(%u,%u,%u,%u) exp=(115,%u,51,255) ix=%d iy=%d u=%.4f v=%.4f\n",
                        (unsigned long)x, (unsigned long)y, p[0], p[1], p[2], p[3], expG, ix, iy, u, v);
                assert(false);
            }
        }
    puts("render vertex/fragment: bridge snapshot vs legacy vs CPU 240/240 pixels PASS");

    if (@available(macOS 26.0, *)) {
        NSError *e = nil;
        id<MTL4ArgumentTable> nVT = nativeTable(dev, 1, 1, 1);
        id<MTL4ArgumentTable> nFT = nativeTable(dev, 1, 1, 1);
        [nVT setResource:MTLResourceID{vb.gpuAddress} atBufferIndex:0];
        [nVT setTexture:vtex.gpuResourceID atIndex:0];
        [nVT setSamplerState:nearest.gpuResourceID atIndex:0];
        [nFT setAddress:fb.gpuAddress atIndex:0];
        [nFT setTexture:ftex.gpuResourceID atIndex:0];
        [nFT setSamplerState:nearest.gpuResourceID atIndex:0];
        auto q4 = [dev newMTL4CommandQueue];
        auto a4 = [dev newCommandAllocator];
        auto cb4 = [dev newCommandBuffer];
        auto rs = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&e];
        assert(q4 && a4 && cb4 && rs && !e);
        for (id<MTLAllocation> r in @[ tgtNative, vb, fb, vtex, ftex ]) [rs addAllocation:r];
        [rs commit];
        [cb4 beginCommandBufferWithAllocator:a4];
        [cb4 useResidencySet:rs];
        auto pass = [MTL4RenderPassDescriptor new];
        auto a = pass.colorAttachments[0];
        a.texture = tgtNative;
        a.loadAction = MTLLoadActionClear;
        a.storeAction = MTLStoreActionStore;
        a.clearColor = MTLClearColorMake(0, 0, 0, 1);
        auto re = [cb4 renderCommandEncoderWithDescriptor:pass];
        [re setRenderPipelineState:pso];
        [re setArgumentTable:nVT atStages:MTLRenderStageVertex];
        [re setArgumentTable:nFT atStages:MTLRenderStageFragment];
        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [re endEncoding];
        [cb4 endCommandBuffer];
        commit4(q4, cb4);
        readBytes(tgtNative, native, W, H, W * 4);
        assert(!memcmp(native, bridge, sizeof(bridge)));
        puts("render vertex/fragment: native Mac Metal4 vs bridge 240/240 pixels PASS");
    }

    // Re-render using the rebound tables to prove new bindings are live.
    assert(pool->reset() == Error::ok);
    auto b2 = std::make_shared<Queue::Buffer>(q);
    assert(b2->begin(pool) == Error::ok);
    id<MTLTexture> tgt2 = makeRGBA8Tex(dev, W, H, MTLTextureUsageRenderTarget, nullptr);
    assert(b2->draw(pso, tgt2, 0, 3, MTLClearColorMake(0, 0, 0, 1), &vArgs, &fArgs) == Error::ok);
    assert(b2->end() == Error::ok);
    dispatch_semaphore_t s2 = dispatch_semaphore_create(0);
    assert(q.commit(b2, ^(Error e, NSError *) {
        assert(e == Error::ok);
        dispatch_semaphore_signal(s2);
    }) == Error::ok);
    waitSem(s2);
    readBytes(tgt2, bridge, W, H, W * 4);
    for (NSUInteger i = 0; i < W * H; ++i) {
        assert(bridge[i * 4 + 0] == 115);
        assert(bridge[i * 4 + 1] == 200);  // ftexB constant
        assert(bridge[i * 4 + 2] == 51);
        assert(bridge[i * 4 + 3] == 255);
    }
    puts("render rebind: rebound tables live 240/240 pixels PASS");
}

static void testStrongRefs(id<MTLDevice> dev) {
    Queue q([dev newCommandQueue]);
    __weak id<MTLTexture> weakTex = nil;
    __weak id<MTLSamplerState> weakSmp = nil;
    auto args = std::make_unique<Queue::Arguments>(q, 0, 1, 1);
    @autoreleasepool {
        id<MTLTexture> t = makeTex2D(dev, 4, 4, MTLPixelFormatRGBA8Unorm, MTLTextureUsageShaderRead, nullptr, 16);
        id<MTLSamplerState> s = makeSampler(dev, MTLSamplerMinMagFilterNearest);
        weakTex = t;
        weakSmp = s;
        assert(args->setTexture(0, t) == Error::ok);
        assert(args->setSampler(0, s) == Error::ok);
    }
    // Drain the temporary retained references introduced by ARC weak reads.
    @autoreleasepool {
        assert(weakTex != nil && weakSmp != nil);
    }
    @autoreleasepool {
        id<MTLTexture> t2 = makeTex2D(dev, 4, 4, MTLPixelFormatRGBA8Unorm, MTLTextureUsageShaderRead, nullptr, 16);
        id<MTLSamplerState> s2 = makeSampler(dev, MTLSamplerMinMagFilterLinear);
        assert(args->setTexture(0, t2) == Error::ok);
        assert(args->setSampler(0, s2) == Error::ok);
    }
    assert(weakTex == nil && weakSmp == nil);
    args.reset();
    puts("strong refs: arguments retain and release texture/sampler slots PASS");
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            puts("no Mac GPU");
            return 77;
        }
        printf("GPU: %s\n", dev.name.UTF8String);
        NSError *e = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kShaderSource]
                                               options:nil
                                                 error:&e];
        if (!lib) NSLog(@"library: %@", e);
        assert(lib && !e);
        id<MTLComputePipelineState> samplePso =
            [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"sample"] error:&e];
        assert(samplePso && !e);
        id<MTLComputePipelineState> sampleAtPso =
            [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"sampleAt"] error:&e];
        assert(sampleAtPso && !e);
        id<MTLComputePipelineState> writePso =
            [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"write"] error:&e];
        assert(writePso && !e);
        // Check before any identical sampler has been held by native GPU work.
        testStrongRefs(dev);
        testComputeSample(dev, lib, samplePso);
        testComputeWrite(dev, lib, writePso);
        testSamplerRebinding(dev, lib, sampleAtPso);
        testRenderVertexFragment(dev, lib);
        puts("NM4 texture native/bridge suite PASS");
    }
    return 0;
}
#endif
