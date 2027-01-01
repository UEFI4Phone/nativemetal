// SPDX-License-Identifier: BSD-2-Clause-Patent
// clang++ -std=c++20 -fobjc-arc -framework Foundation -framework Metal sample_positions_reference.mm
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cassert>
#include <cstdio>
#include <utility>
#include "../NMSamplePositions.hpp"

int main() {
    @autoreleasepool {
        setbuf(stdout, nullptr);
        auto dev = MTLCreateSystemDefaultDevice();
        assert(dev);
        printf("Apple reference: %s\n", dev.name.UTF8String);
        auto q = [dev newCommandQueue];
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:@R"(
        #include <metal_stdlib>
        using namespace metal;
        vertex float4 vs(uint i [[vertex_id]], constant float &edge [[buffer(0)]]) {
            float2 p = i==0 ? float2(0) : i==1 ? float2(edge,0) : float2(0,2*edge);
            return float4(p*float2(.25,-.25)+float2(-1,1),.25,1);
        }
        fragment float4 fs() { return float4(1); }
        kernel void inspect(texture2d_ms<float,access::read> c [[texture(0)]],
                            depth2d_ms<float,access::read> d [[texture(1)]],
                            texture2d<float,access::read> r [[texture(2)]],
                            device uint4 *out [[buffer(0)]], uint2 xy [[thread_position_in_grid]]) {
            uint cm=0,dm=0,bad=0;
            for (uint i=0;i<c.get_num_samples();i++) {
                float v=c.read(xy,i).x,z=d.read(xy,i);
                bad += (v!=0 && v!=1) || (z!=.25 && z!=1);
                cm |= uint(v==1)<<i;
                dm |= uint(z==.25)<<i;
            }
            out[xy.y*8+xy.x]=uint4(cm,dm,uint(round(r.read(xy).x*255)),bad);
        }
    )" options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "%s\n", err.description.UTF8String);
            return 2;
        }
        auto inspect = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"inspect"] error:&err];
        auto ds = [MTLDepthStencilDescriptor new];
        ds.depthCompareFunction = MTLCompareFunctionLess;
        ds.depthWriteEnabled = YES;
        auto depth = [dev newDepthStencilStateWithDescriptor:ds];
        auto out = [dev newBufferWithLength:64 * 16 options:MTLResourceStorageModeShared];
        unsigned errors = 0;
        for (unsigned n : {2u, 4u}) {
            assert([dev supportsTextureSampleCount:n]);
            auto pipeline = [MTLRenderPipelineDescriptor new];
            pipeline.vertexFunction = [lib newFunctionWithName:@"vs"];
            pipeline.fragmentFunction = [lib newFunctionWithName:@"fs"];
            pipeline.rasterSampleCount = n;
            pipeline.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            pipeline.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            auto ps = [dev newRenderPipelineStateWithDescriptor:pipeline error:&err];
            assert(ps && inspect);
            auto tex = [&](MTLPixelFormat f, unsigned samples) {
                auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:8 height:8 mipmapped:NO];
                td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                td.storageMode = MTLStorageModePrivate;
                td.sampleCount = samples;
                if (samples > 1) td.textureType = MTLTextureType2DMultisample;
                return [dev newTextureWithDescriptor:td];
            };
            auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
            auto col = rp.colorAttachments[0];
            col.texture = tex(MTLPixelFormatRGBA8Unorm, n);
            col.resolveTexture = tex(MTLPixelFormatRGBA8Unorm, 1);
            col.loadAction = MTLLoadActionClear;
            col.storeAction = MTLStoreActionStoreAndMultisampleResolve;
            rp.depthAttachment.texture = tex(MTLPixelFormatDepth32Float, n);
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.storeAction = MTLStoreActionStore;
            MTLSamplePosition points[] = {
                {1 / 16.f, 2 / 16.f}, {13 / 16.f, 5 / 16.f}, {3 / 16.f, 11 / 16.f}, {6 / 16.f, 14 / 16.f}};
            for (unsigned pass = 0; pass < 3; pass++) {
                if (pass == 1) std::swap(points[0], points[1]);
                if (pass == 2) [dev getDefaultSamplePositions:points count:n];
                if (pass == 2) {
                    auto fresh = [MTLRenderPassDescriptor renderPassDescriptor];
                    fresh.colorAttachments[0] = col;
                    fresh.depthAttachment = rp.depthAttachment;
                    rp = fresh;
                    assert([rp getSamplePositions:nullptr count:0] == 0);
                } else {
                    [rp setSamplePositions:points count:n];
                    assert([rp getSamplePositions:nullptr count:0] == n);
                }
                NMSamplePattern pattern{};
                assert(nm_sample_pattern(points, n, n, pattern));
                unsigned bad = 0, hash = 0;
                for (unsigned t = 0; t < 16; t++) {
                    const float edge = 6.f + float(t) / 16.f + 1.f / 64.f;
                    auto cb = [q commandBuffer];
                    auto enc = [cb renderCommandEncoderWithDescriptor:rp];
                    [enc setRenderPipelineState:ps];
                    [enc setDepthStencilState:depth];
                    [enc setVertexBytes:&edge length:4 atIndex:0];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    [enc endEncoding];
                    auto ce = [cb computeCommandEncoder];
                    [ce setComputePipelineState:inspect];
                    [ce setTexture:col.texture atIndex:0];
                    [ce setTexture:rp.depthAttachment.texture atIndex:1];
                    [ce setTexture:col.resolveTexture atIndex:2];
                    [ce setBuffer:out offset:0 atIndex:0];
                    [ce dispatchThreads:MTLSizeMake(8, 8, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    [ce endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    assert(cb.status == MTLCommandBufferStatusCompleted);
                    for (unsigned i = 0; i < 64; i++) {
                        unsigned mask = 0;
                        for (unsigned j = 0; j < n; j++) {
                            unsigned xy = pattern.xy >> (8 * j);
                            float x = i % 8 + (xy & 15) / 16.f, y = i / 8 + ((xy >> 4) & 15) / 16.f;
                            if (x + .5f * y < edge) mask |= 1u << j;
                        }
                        unsigned resolve = (255 * __builtin_popcount(mask) + n / 2) / n;
                        auto v = (unsigned *)out.contents + 4 * i;
                        hash = hash * 31 + v[0];
                        if (v[0] != mask || v[1] != mask || v[2] != resolve || v[3]) {
                            if (++bad <= 2)
                                printf("t=%u i=%u mask=%u resolve=%u got %u %u %u %u\n", t, i, mask, resolve, v[0],
                                       v[1], v[2], v[3]);
                        }
                    }
                }
                printf("%ux %s packed=%08x 1024 pixels color/depth/resolve hash=%08x errors=%u\n", n,
                       pass == 2 ? "default"
                       : pass    ? "swapped"
                                 : "custom",
                       pattern.xy, hash, bad);
                errors += bad;
            }
        }
        return errors != 0;
    }
}
