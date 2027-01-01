// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <QuartzCore/CAMetalLayer.h>
#import <Metal/Metal.h>
#include <vector>
#if !NM_V2_HOST_TEST
#include "../NMMetal4Queue.hpp"
#endif
#include <cassert>
#include <array>
#include <cstdio>
#include <cstring>
#ifdef NDEBUG
#error Tests require assertions
#endif
#if NM_V2_HOST_TEST
#import <IOSurface/IOSurface.h>
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
@interface FrameSurface : NSObject <MTLDrawable>
@property (strong) id<MTLTexture> texture;
@property unsigned count;
@end
@implementation FrameSurface
- (void)present {
    ++_count;
}
- (void)presentAfterMinimumDuration:(CFTimeInterval)t {
    (void)t;
    [self present];
}
- (void)presentAtTime:(CFTimeInterval)t {
    (void)t;
    [self present];
}
- (CFTimeInterval)presentedTime {
    return _count ? 1 : 0;
}
- (NSUInteger)drawableID {
    return (NSUInteger)(__bridge void *)self;
}
- (void)addPresentedHandler:(MTLDrawablePresentedHandler)block {
    if (_count) block(self);
}
@end
#endif
static constexpr unsigned N = 64;
static NSString *msl = @R"(
#include <metal_stdlib>
using namespace metal;
struct V { float4 p [[position]]; float u [[flat]]; };
vertex V v(uint i [[vertex_id]],device const packed_float3* pos [[buffer(0)]],
           constant float& u [[buffer(5)]]) {
 return {float4(pos[i],1),u};
}
struct O { float4 a [[color(0)]], b [[color(1)]]; };
fragment O f(V v [[stage_in]],texture2d<float> x [[texture(0)]],texture2d<float> y [[texture(3)]],sampler s [[sampler(0)]]) {
 float red=x.sample(s,float2(v.u,0.5)).r;
 float blue=y.sample(s,float2(0.5)).b;
 return {float4(red,0,0,1),float4(0,0,blue,0)};
}
vertex float4 pv(uint i [[vertex_id]]) {return float4(i==1?3:-1,i==2?3:-1,0,1);}
fragment float4 pf(float4 p [[position]],texture2d<float>a [[texture(0)]],
                   texture2d<float>b [[texture(3)]],sampler s [[sampler(0)]]) {
 return a.sample(s,p.xy/64.0f)+b.sample(s,p.xy/64.0f);
}
)";
enum Path { Legacy, Bridge, Native };
using Pixels = std::array<uint32_t, N * N>;
static void render(id<MTLDevice> d, Path path, std::vector<Pixels> &reference) {
    NSError *err = nil;
    auto lib = [d newLibraryWithSource:msl options:nil error:&err];
    if (!lib) NSLog(@"%@", err);
    assert(lib);
    auto q = [d newCommandQueue];
    assert(q);
    id<MTL4CommandQueue> q4 = nil;
    id<MTL4CommandBuffer> cb4 = nil;
    id<MTL4CommandAllocator> alloc[3] = {};
    id<MTL4Compiler> compiler = nil;
    if (path == Native) {
        q4 = [d newMTL4CommandQueue];
        cb4 = [d newCommandBuffer];
        assert(q4 && cb4);
        for (auto &x : alloc) {
            x = [d newCommandAllocatorWithDescriptor:[MTL4CommandAllocatorDescriptor new] error:&err];
            assert(x);
        }
        compiler = [d newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
        assert(compiler);
        auto ld = [MTL4LibraryDescriptor new];
        ld.source = msl;
        lib = [compiler newLibraryWithDescriptor:ld error:&err];
        assert(lib);
    }
    auto pipeline = [&](bool post) -> id<MTLRenderPipelineState> {
        NSString *v = post ? @"pv" : @"v", *f = post ? @"pf" : @"f";
        const auto fmt = post ? MTLPixelFormatBGRA8Unorm : MTLPixelFormatRGBA8Unorm;
        NSError *e = nil;
        if (path != Legacy) {
            auto pd = [MTL4RenderPipelineDescriptor new];
            auto vf = [MTL4LibraryFunctionDescriptor new];
            vf.name = v;
            vf.library = lib;
            pd.vertexFunctionDescriptor = vf;
            auto ff = [MTL4LibraryFunctionDescriptor new];
            ff.name = f;
            ff.library = lib;
            pd.fragmentFunctionDescriptor = ff;
            pd.colorAttachments[0].pixelFormat = fmt;
            if (!post) pd.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
            if (path == Native)
                return [compiler newRenderPipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&e];
#if NM_V2_HOST_TEST
            abort();
#else
            return nm4::Compiler(d).renderPipelineWithDepthStencil(
                pd, post ? MTLPixelFormatInvalid : MTLPixelFormatDepth32Float, MTLPixelFormatInvalid, nil, &e);
#endif
        }
        auto desc = [MTLRenderPipelineDescriptor new];
        desc.vertexFunction = [lib newFunctionWithName:v];
        desc.fragmentFunction = [lib newFunctionWithName:f];
        desc.colorAttachments[0].pixelFormat = fmt;
        if (!post) {
            desc.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
            desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        }
        return [d newRenderPipelineStateWithDescriptor:desc error:&e];
    };
    auto first = pipeline(false), second = pipeline(true);
    assert(first && second);
    auto make = [&](MTLPixelFormat f, unsigned w, unsigned h, bool input = false) {
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
        td.storageMode = input ? MTLStorageModeShared : MTLStorageModePrivate;
        td.usage = input ? MTLTextureUsageShaderRead : (MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
        auto t = [d newTextureWithDescriptor:td];
        assert(t);
        return t;
    };
    auto a = make(MTLPixelFormatRGBA8Unorm, N, N), b = make(MTLPixelFormatRGBA16Float, N, N),
         z = make(MTLPixelFormatDepth32Float, N, N);
    auto x = make(MTLPixelFormatRGBA8Unorm, 64, 1, true), y = make(MTLPixelFormatRGBA8Unorm, 1, 1, true);
    uint32_t tex[64], blue = 0xff550000;
    for (unsigned i = 0; i < 64; i++) tex[i] = 0xff000000u + i + 1;
    [x replaceRegion:MTLRegionMake2D(0, 0, 64, 1) mipmapLevel:0 withBytes:tex bytesPerRow:256];
    [y replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&blue bytesPerRow:4];
    auto sd = [MTLSamplerDescriptor new];
    sd.supportArgumentBuffers = YES;
    auto sm = [d newSamplerStateWithDescriptor:sd];
    assert(sm);
    auto dd = [MTLDepthStencilDescriptor new];
    dd.depthCompareFunction = MTLCompareFunctionLess;
    dd.depthWriteEnabled = YES;
    auto ds = [d newDepthStencilStateWithDescriptor:dd];
    assert(ds);
    float pos[] = {0, 0, 0, -1, -1, .2f, 3, -1, .2f, -1, 3, .2f, -1, -1, .8f, 3, -1, .8f, -1, 3, .8f};
    auto vb = [d newBufferWithBytes:pos length:sizeof(pos) options:MTLResourceStorageModeShared];
    uint16_t idx[] = {99, 99, 0, 1, 2, 0};
    auto ib = [d newBufferWithBytes:idx length:sizeof(idx) options:MTLResourceStorageModeShared];
    auto ub = [d newBufferWithLength:64 * 256 options:MTLResourceStorageModeShared];
    for (unsigned i = 0; i < 64; i++) ((float *)ub.contents)[64 * i] = (float(i) + .5f) / 64;
    auto table = [&]() {
        auto td = [MTL4ArgumentTableDescriptor new];
        td.maxBufferBindCount = 8;
        td.maxTextureBindCount = 8;
        td.maxSamplerStateBindCount = 2;
        NSError *e = nil;
        return [d newArgumentTableWithDescriptor:td error:&e];
    };
    auto t = table(), p = table();
    if (path == Native) {
        assert(t && p);
        [t setAddress:vb.gpuAddress + 12 atIndex:0];
        [t setTexture:x.gpuResourceID atIndex:0];
        [t setTexture:y.gpuResourceID atIndex:3];
        [p setTexture:a.gpuResourceID atIndex:0];
        [p setTexture:b.gpuResourceID atIndex:3];
        [t setSamplerState:sm.gpuResourceID atIndex:0];
        [p setSamplerState:sm.gpuResourceID atIndex:0];
    }
#if !NM_V2_HOST_TEST
    auto layer = [CAMetalLayer layer];
    layer.device = d;
    layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    layer.framebufferOnly = NO;
    layer.drawableSize = CGSizeMake(N, N);
    auto read = [d newBufferWithLength:sizeof(Pixels) options:MTLResourceStorageModeShared];
#else
    (void)reference;
#endif

#if !NM_V2_HOST_TEST
    nm4::Queue bridge(q);
    auto pool = std::make_shared<nm4::Queue::Allocator>(bridge);
    auto cmd = std::make_shared<nm4::Queue::Buffer>(bridge);
    auto ok = nm4::Error::ok;
#endif
    auto done = dispatch_semaphore_create(0);
    for (unsigned n = 0; n < 60; n++) @autoreleasepool {
#if NM_V2_HOST_TEST
            auto dr = [FrameSurface new];
            NSDictionary *props = @{
                (__bridge NSString *)kIOSurfaceWidth : @(N),
                (__bridge NSString *)kIOSurfaceHeight : @(N),
                (__bridge NSString *)kIOSurfaceBytesPerRow : @(4 * N),
                (__bridge NSString *)kIOSurfaceBytesPerElement : @4,
                (__bridge NSString *)kIOSurfaceAllocSize : @(4 * N * N),
                (__bridge NSString *)kIOSurfacePixelFormat : @(0x42475241u)
            };
            auto surface = IOSurfaceCreate((__bridge CFDictionaryRef)props);
            assert(surface);
            auto sd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                         width:N
                                                                        height:N
                                                                     mipmapped:NO];
            sd.storageMode = MTLStorageModeShared;
            sd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            dr.texture = [d newTextureWithDescriptor:sd iosurface:surface plane:0];
            CFRelease(surface);
            assert(dr.texture);
#else
            auto dr = [layer nextDrawable];
            assert(dr);
#endif
            auto out = dr.texture;
            auto pass = [&](bool post) {
                auto rp = [MTL4RenderPassDescriptor new];
                auto set = [&](unsigned i, id<MTLTexture> target) {
                    auto att = rp.colorAttachments[i];
                    att.texture = target;
                    att.loadAction = MTLLoadActionClear;
                    att.storeAction = MTLStoreActionStore;
                    att.clearColor = MTLClearColorMake(0, 0, 0, 1);
                };
                set(0, post ? out : a);
                if (!post) {
                    set(1, b);
                    auto dep = rp.depthAttachment;
                    dep.texture = z;
                    dep.loadAction = MTLLoadActionClear;
                    dep.storeAction = MTLStoreActionDontCare;
                    dep.clearDepth = 1;
                }
                return rp;
            };
            if (path == Native) {
                auto rs = [d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
                assert(rs);
                for (id<MTLAllocation> r in @[ a, b, z, x, y, vb, ib, ub, out ]) [rs addAllocation:r];
                [rs commit];
                auto al = alloc[n % 3];
                [al reset];
                [cb4 beginCommandBufferWithAllocator:al];
                [cb4 useResidencySet:rs];
                auto en = [cb4 renderCommandEncoderWithDescriptor:pass(false)];
                assert(en);
                [en setRenderPipelineState:first];
                [en setDepthStencilState:ds];
                [t setAddress:ub.gpuAddress + n * 256 atIndex:5];
                [en setArgumentTable:t atStages:MTLRenderStageVertex | MTLRenderStageFragment];
                for (int j = 0; j < 2; j++) {
                    if (j) [t setAddress:ub.gpuAddress + 63 * 256 atIndex:5];
                    [en drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                   indexCount:3
                                    indexType:MTLIndexTypeUInt16
                                  indexBuffer:ib.gpuAddress + 4
                            indexBufferLength:6
                                instanceCount:1
                                   baseVertex:3 * j
                                 baseInstance:0];
                }
                [en barrierAfterStages:MTLStageFragment
                     beforeQueueStages:MTLStageFragment
                     visibilityOptions:MTL4VisibilityOptionDevice];
                [en endEncoding];
                en = [cb4 renderCommandEncoderWithDescriptor:pass(true)];
                assert(en);
                [en barrierAfterQueueStages:MTLStageFragment
                               beforeStages:MTLStageFragment
                          visibilityOptions:MTL4VisibilityOptionDevice];
                [en setRenderPipelineState:second];
                [en setArgumentTable:p atStages:MTLRenderStageFragment];
                [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [en endEncoding];
                [cb4 endCommandBuffer];
                [q4 waitForDrawable:dr];
                auto opt = [MTL4CommitOptions new];
                [opt addFeedbackHandler:^(id<MTL4CommitFeedback> info) {
                    assert(!info.error);
                    dispatch_semaphore_signal(done);
                }];
                [q4 commit:&cb4 count:1 options:opt];
                [q4 signalDrawable:dr];
                assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5000000000)));
            }
#if !NM_V2_HOST_TEST
            else if (path == Bridge) {
                assert(cmd->begin(pool) == ok);
                for (int j = 0; j < 2; j++) {
                    nm4::RenderPassSnapshot snap;
                    assert(nm4::nm4FreezeRenderPass(pass(j), d, snap));
                    nm4::RenderPass r(d, N, N);
                    assert(r.setPipelineState(j ? second : first) == ok);
                    nm4::Queue::Arguments args(bridge, 8, 8, 2);
                    assert(args.setTexture(0, j ? a : x) == ok && args.setTexture(3, j ? b : y) == ok &&
                           args.setSampler(0, sm) == ok);
                    if (!j) {
                        r.update(^(id<MTLRenderCommandEncoder> enc) { [enc setDepthStencilState:ds]; });
                        assert(args.setAddress(0, vb, vb.gpuAddress + 12, vb.length - 12) == ok);
                        for (int k = 0; k < 2; k++) {
                            const NSUInteger off = (k ? 63 : n) * 256;
                            assert(args.setAddress(5, ub, ub.gpuAddress + off, ub.length - off) == ok);
                            assert(cmd->snapshotTables(r, &args, &args) == ok);
                            assert(r.drawIndexed(MTLPrimitiveTypeTriangle, 3, MTLIndexTypeUInt16, ib, 4, 1, 3 * k, 0) ==
                                   ok);
                        }
                    } else {
                        assert(cmd->snapshotTables(r, nullptr, &args) == ok);
                        assert(r.draw(MTLPrimitiveTypeTriangle, 0, 3) == ok);
                    }
                    assert(cmd->replayRender(nm4::nm4MakeRenderPassDescriptor(snap), r) == ok);
                }
                assert(cmd->end() == ok);
                assert(bridge.commit(cmd, ^(nm4::Error rc, NSError *e) {
                    assert(rc == ok && !e);
                    dispatch_semaphore_signal(done);
                }) == ok);
                assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5000000000)));
            } else {
                auto cb = [q commandBuffer];
                for (int j = 0; j < 2; j++) {
                    auto r = [MTLRenderPassDescriptor renderPassDescriptor];
                    r.colorAttachments[0].texture = j ? out : a;
                    if (!j) {
                        r.colorAttachments[1].texture = b;
                        r.depthAttachment.texture = z;
                        r.depthAttachment.loadAction = MTLLoadActionClear;
                        r.depthAttachment.clearDepth = 1;
                    }
                    for (int i = 0; i < (j ? 1 : 2); i++) {
                        r.colorAttachments[i].loadAction = MTLLoadActionClear;
                        r.colorAttachments[i].storeAction = MTLStoreActionStore;
                    }
                    auto en = [cb renderCommandEncoderWithDescriptor:r];
                    [en setRenderPipelineState:j ? second : first];
                    [en setFragmentTexture:j ? a : x atIndex:0];
                    [en setFragmentTexture:j ? b : y atIndex:3];
                    [en setFragmentSamplerState:sm atIndex:0];
                    if (!j) {
                        [en setDepthStencilState:ds];
                        [en setVertexBuffer:vb offset:12 atIndex:0];
                        for (int k = 0; k < 2; k++) {
                            [en setVertexBuffer:ub offset:256 * (k ? 63 : n)atIndex:5];
                            [en drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                           indexCount:3
                                            indexType:MTLIndexTypeUInt16
                                          indexBuffer:ib
                                    indexBufferOffset:4
                                        instanceCount:1
                                           baseVertex:3 * k
                                         baseInstance:0];
                        }
                    } else
                        [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    [en endEncoding];
                }
                [cb commit];
                [cb waitUntilCompleted];
                assert(!cb.error);
            }
#endif
#if NM_V2_HOST_TEST
            assert(!dr.count);
            [dr present];
            assert(dr.count == 1);
#else
            auto bc = [q commandBuffer];
            auto bl = [bc blitCommandEncoder];
            [bl copyFromTexture:out
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(N, N, 1)
                                toBuffer:read
                       destinationOffset:0
                  destinationBytesPerRow:N * 4
                destinationBytesPerImage:N * N * 4];
            [bl endEncoding];
            [bc commit];
            [bc waitUntilCompleted];
            assert(!bc.error);
            Pixels pixels;
            memcpy(pixels.data(), read.contents, sizeof(pixels));
            for (auto px : pixels) assert(px == (0xff000055u | ((n + 1) << 16)));
            if (path == Legacy)
                reference.push_back(pixels);
            else
                assert(reference.at(n) == pixels);
            [dr present];
#endif
        }
    printf("PASS %s path=%d 60 frames, 2 passes, 3 draws per frame\n", d.name.UTF8String, (int)path);
}
int main() {
    @autoreleasepool {
        std::vector<Pixels> ref;
#if NM_V2_HOST_TEST
        render(nm_v2_create_host_test_device(), Native, ref);
        puts("PASS host submit and drawable protocol only; no Adreno pixels");
#else
        auto dev = MTLCreateSystemDefaultDevice();
        render(dev, Legacy, ref);
        render(dev, Bridge, ref);
        render(dev, Native, ref);
        puts("PASS Metal 3 = bridge = native Metal 4, 245760 BGRA pixels per path, CAMetalLayer present");
#endif
    }
}
