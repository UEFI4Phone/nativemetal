// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Metal/Metal.h>
#include <cassert>
#include <cstdio>
#include <vector>
#include <cstring>
#if NM_V2_HOST_TEST
#include "NativeMetalV2FFI.h"
#include "native_metal/command_batch.h"
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" NmV2Device *nm_v2_host_test_raw_device(id<MTLDevice>);
extern "C" int32_t nm_v2_host_test_copy_last_frozen_batch(NmV2Device *, uint8_t *, size_t, size_t *, uint64_t *);
struct Batch {
    std::vector<std::vector<uint8_t>> cmd, res;
    std::vector<uint8_t> data;
};
static Batch frozen(id<MTLDevice> d) {
    std::vector<uint8_t> x(4 << 20);
    size_t n = 0;
    uint64_t gen = 0;
    assert(nm_v2_host_test_copy_last_frozen_batch(nm_v2_host_test_raw_device(d), x.data(), x.size(), &n, &gen) == 0);
    uint32_t t[10];
    memcpy(t, x.data() + 64, 40);
    Batch b;
    for (uint32_t o = t[0]; o < t[0] + t[1]; o += 64) b.cmd.emplace_back(x.data() + o, x.data() + o + 64);
    for (uint32_t o = t[2]; o < t[2] + t[3]; o += 80) b.res.emplace_back(x.data() + o, x.data() + o + 80);
    b.data.assign(x.data() + t[8], x.data() + t[8] + t[9]);
    assert(b.cmd.size() >= 3);
    return b;
}
static int wrong = 0;
static void compare(int n, const Batch &a, const Batch &b) {
    unsigned words = 0;
    if (a.cmd.size() != b.cmd.size() || a.res.size() != b.res.size() || a.data.size() != b.data.size()) {
        printf("target %d: other counts %zu/%zu commands, %zu/%zu resources, %zu/%zu bytes\n", n, a.cmd.size(),
               b.cmd.size(), a.res.size(), b.res.size(), a.data.size(), b.data.size());
        ++wrong;
        return;
    }
    auto diff = [&](const char *w, size_t i, const std::vector<uint8_t> &p, const std::vector<uint8_t> &q,
                    size_t from) {
        for (size_t k = from; k + 8 <= p.size(); k += 8) {
            uint64_t u, v;
            memcpy(&u, &p[k], 8);
            memcpy(&v, &q[k], 8);
            if (u != v) {
                ++words;
                printf("  target %d %s %zu op %u byte %zu: %llx / %llx\n", n, w, i,
                       w[0] == 'c' ? *(const uint16_t *)p.data() : 0, k, u, v);
            }
        }
    };
    for (size_t i = 0; i < a.cmd.size(); i++) diff("command", i, a.cmd[i], b.cmd[i], 0);
    for (size_t i = 0; i < a.res.size(); i++) diff("resource", i, a.res[i], b.res[i], 8);
    diff("data", 0, a.data, b.data, 0);
    printf("target %d: %zu commands, %zu resources, %zu bytes of data, %u words differ\n", n, a.cmd.size(),
           a.res.size(), a.data.size(), words);
}
#else
#include "NMMetal4Queue.hpp"
#endif
#if NM_V2_HOST_TEST
constexpr bool kDriver = true;
#else
constexpr bool kDriver = false;  // on Apple's GPU
#endif
int main() {
    @autoreleasepool {
#if NM_V2_HOST_TEST
        auto d = nm_v2_create_host_test_device();
#else
        auto d = MTLCreateSystemDefaultDevice();
#endif
        auto q = [d newCommandQueue];
        auto q4 = [d newMTL4CommandQueue];
        assert(q && q4);
        NSError *err = nil;
        auto lib = [d newLibraryWithSource:@R"(
 #include <metal_stdlib>
 using namespace metal;
 vertex float4 v(uint i [[vertex_id]]){return float4(i==1?3:-1,i==2?3:-1,0.5f,1);}
 struct V { float4 p [[position]];uint layer [[render_target_array_index]]; };
 vertex V vl(uint i [[vertex_id]],uint j [[instance_id]]){return {float4(i==1?3:-1,i==2?3:-1,0.5f,1),j};}
 fragment float4 f(){return float4(1,0,0,1);}
 struct G{float4 a[[color(0)]],c[[color(2)]];};
 fragment G gap(){return {float4(1,0,0,1),float4(0,1,0,1)};}
 struct E{float4 a[[color(0)]],b[[color(1)]],c[[color(2)]],d[[color(3)]],e[[color(4)]],f[[color(5)]],g[[color(6)]],h[[color(7)]];};
 fragment E eight(){return {1,1,1,1,1,1,1,1};}
 )" options:nil error:&err];
        if (!lib) NSLog(@"%@", err);
        assert(lib);
        enum Cases { Shadow, Mip, Cube, Plane, Eight, Gap, Memoryless, Query, Late, Layer };
        for (int n = 0; n <= Layer; n++) @autoreleasepool {
                const bool depth = n == Shadow;
                NSUInteger inst = n == Layer ? 2u : 1u;
                NSUInteger w = n == Mip ? 16u : 32u;
                unsigned mask = depth ? 0 : n == Eight ? 255 : n == Gap ? 5 : 1;
                auto typ = depth || n == Layer ? MTLTextureType2DArray
                           : n == Cube         ? MTLTextureTypeCube
                           : n == Plane        ? MTLTextureType3D
                           : n == Memoryless   ? MTLTextureType2DMultisample
                                               : MTLTextureType2D;
                NSUInteger sl = depth ? 2 : n == Cube ? 3 : 0, lv = n == Mip ? 1 : 0, z = n == Plane ? 5 : 0;
                auto td = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:depth ? MTLPixelFormatDepth32Float : MTLPixelFormatRGBA8Unorm
                                                 width:32
                                                height:32
                                             mipmapped:NO];
                td.textureType = typ;
                td.usage = MTLTextureUsageRenderTarget;
                td.storageMode = n == Memoryless ? MTLStorageModeMemoryless : MTLStorageModePrivate;
                td.sampleCount = n == Memoryless ? 4 : 1;
                td.arrayLength = depth ? 4 : n == Layer ? 2 : 1;
                td.depth = n == Plane ? 8 : 1;
                td.mipmapLevelCount = n == Mip ? 3 : 1;
                auto rp = [MTL4RenderPassDescriptor new];
                auto old = [MTLRenderPassDescriptor renderPassDescriptor];
                auto pd = [MTLRenderPipelineDescriptor new];
                pd.rasterSampleCount = td.sampleCount;
                pd.vertexFunction = [lib newFunctionWithName:n == Layer ? @"vl" : @"v"];
                pd.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
                if (!depth)
                    pd.fragmentFunction = [lib newFunctionWithName:n == Gap ? @"gap" : n == Eight ? @"eight" : @"f"];
                auto rs = [d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
                auto vis = [d newBufferWithLength:64 options:MTLResourceStorageModeShared];
                if (n == Query) {
                    old.visibilityResultBuffer = rp.visibilityResultBuffer = vis;
                    [rs addAllocation:vis];
                }
                if (n == Layer) rp.renderTargetArrayLength = old.renderTargetArrayLength = 2;
                auto ds = [MTLDepthStencilDescriptor new];
                ds.depthWriteEnabled = YES;
                ds.depthCompareFunction = MTLCompareFunctionAlways;
                auto state = [d newDepthStencilStateWithDescriptor:ds];
                std::vector<id<MTLTexture>> output;
                for (unsigned i = 0; i < 8; i++)
                    if ((depth && !i) || (mask & (1u << i))) {
                        auto t = [d newTextureWithDescriptor:td];
                        assert(t);
                        [rs addAllocation:t];
                        if (depth)
                            pd.depthAttachmentPixelFormat = td.pixelFormat;
                        else
                            pd.colorAttachments[i].pixelFormat = td.pixelFormat;
                        MTLRenderPassAttachmentDescriptor *target =
                            depth ? (MTLRenderPassAttachmentDescriptor *)rp.depthAttachment : rp.colorAttachments[i];
                        MTLRenderPassAttachmentDescriptor *other =
                            depth ? (MTLRenderPassAttachmentDescriptor *)old.depthAttachment : old.colorAttachments[i];
                        target.texture = other.texture = t;
                        target.level = other.level = lv;
                        target.slice = other.slice = sl;
                        target.depthPlane = other.depthPlane = z;
                        target.loadAction = other.loadAction = MTLLoadActionClear;
                        target.storeAction = other.storeAction = n == Memoryless ? MTLStoreActionMultisampleResolve
                                                                 : n == Late     ? MTLStoreActionUnknown
                                                                                 : MTLStoreActionStore;
                        if (n == Memoryless) {
                            auto r = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:td.pixelFormat
                                                                                        width:w
                                                                                       height:w
                                                                                    mipmapped:NO];
                            r.usage = MTLTextureUsageRenderTarget;
                            r.storageMode = MTLStorageModePrivate;
                            t = [d newTextureWithDescriptor:r];
                            target.resolveTexture = other.resolveTexture = t;
                            [rs addAllocation:t];
                        }
                        output.push_back(t);
                    }
                [rs commit];
                auto ps = [d newRenderPipelineStateWithDescriptor:pd error:&err];
                if (!ps) NSLog(@"case %d %@", n, err);
                assert(ps);
                auto done = dispatch_semaphore_create(0);
#if NM_V2_HOST_TEST
                Batch ref;
#else
                std::vector<uint32_t> ref;
#endif
                // Metal 3, then the recorded pass (Apple) or Metal 3 again (driver), then Metal 4. Twice, because the first
                // use of a texture can clear its compression data, and that has to be done before we compare.
                for (int path = 0; path <= 2; path++) @autoreleasepool {
                        auto encode = [&](auto e) {
                            assert(e);
                            [e setRenderPipelineState:ps];
                            if (depth) [e setDepthStencilState:state];
                            if (n == Query) [e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:8];
                            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:inst];
                            if (n == Query) [e setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
                            if (n == Late) [e setColorStoreAction:MTLStoreActionStore atIndex:0];
                            [e endEncoding];
                        };
                        if (path == 0 || (kDriver && path == 1)) {
                            auto cb = [q commandBuffer];
                            [cb useResidencySet:rs];
                            encode([cb renderCommandEncoderWithDescriptor:old]);
                            [cb commit];
                            [cb waitUntilCompleted];
                            if (cb.error) NSLog(@"M3 case %d %@", n, cb.error);
                            assert(!cb.error);
                        }
#if !NM_V2_HOST_TEST
                        else if (path == 1) {
                            nm4::Queue bridge(q);
                            auto al = std::make_shared<nm4::Queue::Allocator>(bridge);
                            auto cb = std::make_shared<nm4::Queue::Buffer>(bridge);
                            auto ok = nm4::Error::ok;
                            assert(cb->begin(al) == ok);
                            nm4::RenderPassSnapshot snap;
                            assert(nm4::nm4FreezeRenderPass(rp, d, snap));
                            auto desc = nm4::nm4MakeRenderPassDescriptor(snap);
                            nm4::RenderPass r(d, w, w);
                            assert(r.setPipelineState(ps) == ok);
                            if (depth) r.update(^(id<MTLRenderCommandEncoder> e) { [e setDepthStencilState:state]; });
                            if (n == Query)
                                r.update(^(id<MTLRenderCommandEncoder> e) {
                                    [e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:8];
                                });
                            assert(r.draw(MTLPrimitiveTypeTriangle, 0, 3, inst) == ok);
                            if (n == Query)
                                r.update(^(id<MTLRenderCommandEncoder> e) {
                                    [e setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
                                });
                            if (n == Late) desc.colorAttachments[0].storeAction = MTLStoreActionStore;
                            assert(cb->replayRender(desc, r) == ok);
                            assert(cb->end() == ok);
                            assert(bridge.commit(cb, ^(nm4::Error rc, NSError *e) {
                                assert(rc == ok && !e);
                                dispatch_semaphore_signal(done);
                            }) == ok);
                            assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)));
                        }
#endif
                        else {
                            auto cb = [d newCommandBuffer];
                            [cb beginCommandBufferWithAllocator:[d newCommandAllocator]];
                            [cb useResidencySet:rs];
                            encode([cb renderCommandEncoderWithDescriptor:rp]);
                            [cb endCommandBuffer];
                            auto opts = [MTL4CommitOptions new];
                            [opts addFeedbackHandler:^(id<MTL4CommitFeedback> f) {
                                if (f.error) NSLog(@"case %d %@", n, f.error);
                                assert(!f.error);
                                dispatch_semaphore_signal(done);
                            }];
                            [q4 commit:&cb count:1 options:opts];
                            assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)));
                        }
#if NM_V2_HOST_TEST
                        auto ops = frozen(d);
                        if (path < 2)
                            ref = ops;
                        else
                            compare(n, ref, ops);
#else
                        if (n == Query) assert(((uint64_t *)vis.contents)[1] > 0);
                        std::vector<uint32_t> got;
                        for (auto t : output)
                            for (unsigned j = 0; j < inst; j++) {
                                auto buf = [d newBufferWithLength:256 * w options:MTLResourceStorageModeShared];
                                auto cb = [q commandBuffer];
                                auto bl = [cb blitCommandEncoder];
                                [bl copyFromTexture:t
                                                 sourceSlice:sl + j
                                                 sourceLevel:lv
                                                sourceOrigin:MTLOriginMake(0, 0, z)
                                                  sourceSize:MTLSizeMake(w, w, 1)
                                                    toBuffer:buf
                                           destinationOffset:0
                                      destinationBytesPerRow:256
                                    destinationBytesPerImage:256 * w];
                                [bl endEncoding];
                                [cb commit];
                                [cb waitUntilCompleted];
                                assert(!cb.error);
                                for (unsigned y = 0; y < w; y++)
                                    for (unsigned x = 0; x < w; x++) {
                                        uint32_t pixel = ((uint32_t *)buf.contents)[64 * y + x];
                                        assert(pixel == (depth                        ? 0x3f000000u
                                                         : n == Eight                 ? 0xffffffffu
                                                         : n == Gap && t != output[0] ? 0xff00ff00u
                                                                                      : 0xff0000ffu));
                                        got.push_back(pixel);
                                    }
                            }
                        if (!path)
                            ref = got;
                        else
                            assert(got == ref);
                        if (path == 2) printf("target %d: %zu pixels match M3, bridge, M4\n", n, got.size());
#endif
                    }
            }
#if NM_V2_HOST_TEST
        printf("%d wrong\n", wrong);
        return wrong ? 1 : 0;
#endif
    }
}
