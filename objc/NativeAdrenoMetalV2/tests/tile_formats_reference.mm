// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cassert>
#include <vector>

// Same draws on both backends. The host transport can only inspect packets.
static void tile_formats(id<MTLDevice> dev, MTLSize tile, bool mock) {
    @autoreleasepool {
        auto src = @R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Cell { uint word [[raster_order_group(0)]]; };
struct Out {
    float4 a [[color(0)]], b [[color(1)]], c [[color(2)]], d [[color(3)]];
    Cell cell [[imageblock_data]];
};
vertex float4 tri(uint i [[vertex_id]]) { return float4(i==1?3:-1,i==2?3:-1,.25,1); }
fragment Out seed(float4 p [[position]], uint s [[sample_id]]) {
    uint n=(uint(p.x)+64*uint(p.y))*4+s;
    return {float4(n&1,0,0,1),float4(n>>1&1,0,0,1),float4(n>>2&1,0,0,1),float4(n>>3&1,0,0,1),{n}};
}
fragment Out poison(uint s [[sample_id]]) {
    return {float4(1,1,1,1),float4(1,1,1,1),float4(1,1,1,1),float4(1,1,1,1),{0xdead0000u+s}};
}
kernel void snap(imageblock<Cell,imageblock_layout_explicit> b, ushort2 t [[thread_position_in_threadgroup]],
                 uint2 g [[threadgroup_position_in_grid]],device uint *dst [[buffer(0)]]) {
    uint n=((g.y*b.get_height()+t.y)*64+g.x*b.get_width()+t.x)*4;
    for(ushort s=0;s<4;++s) {
        auto c=b.data(t,s,imageblock_data_rate::sample);
        dst[n+s]=c->word;
        c->word+=10000;
    }
}
kernel void readback(texture2d_ms<float> a [[texture(0)]], texture2d_ms<float> b [[texture(1)]],
                     texture2d_ms<float> c [[texture(2)]], texture2d_ms<float> d [[texture(3)]],
                     depth2d_ms<float> z [[texture(4)]], device float *out [[buffer(0)]],
                     uint2 p [[thread_position_in_grid]]) {
    for(uint s=0;s<4;++s) {
        uint i=((p.x+64*p.y)*4+s)*5;
        out[i]=a.read(p,s).r; out[i+1]=b.read(p,s).r;
        out[i+2]=c.read(p,s).r; out[i+3]=d.read(p,s).r; out[i+4]=z.read(p,s);
    }
}
)MSL";
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) NSLog(@"%@", err);
        assert(lib);
        auto rp = [MTLRenderPipelineDescriptor new];
        auto tp = [MTLTileRenderPipelineDescriptor new];
        rp.vertexFunction = [lib newFunctionWithName:@"tri"];
        tp.tileFunction = [lib newFunctionWithName:@"snap"];
        tp.threadgroupSizeMatchesTileSize = YES;
        tp.rasterSampleCount = rp.rasterSampleCount = 4;
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.tileWidth = tile.width;
        pass.tileHeight = tile.height;
        MTLPixelFormat formats[] = {MTLPixelFormatBGRA8Unorm_sRGB, MTLPixelFormatRGB10A2Unorm, MTLPixelFormatRG16Float,
                                    MTLPixelFormatR32Float, MTLPixelFormatDepth32Float};
        for (unsigned i = 0; i < 5; i++) {
            auto f = formats[i];
            if (i < 4)
                rp.colorAttachments[i].pixelFormat = tp.colorAttachments[i].pixelFormat = f;
            else
                rp.depthAttachmentPixelFormat = f;
            auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:64 height:32 mipmapped:NO];
            d.textureType = MTLTextureType2DMultisample;
            d.sampleCount = 4;
            d.storageMode = MTLStorageModePrivate;
            d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            MTLRenderPassAttachmentDescriptor *a = pass.depthAttachment;
            if (i < 4) a = pass.colorAttachments[i];
            a.texture = [dev newTextureWithDescriptor:d];
            assert(a.texture);
            a.loadAction = MTLLoadActionClear;
            a.storeAction = MTLStoreActionStore;
        }
        pass.depthAttachment.clearDepth = 1;
        auto ds = [MTLDepthStencilDescriptor new];
        ds.depthWriteEnabled = YES;
        ds.depthCompareFunction = MTLCompareFunctionLess;
        auto less = [dev newDepthStencilStateWithDescriptor:ds];
        assert(less);
        auto cs = [dev newRenderPipelineStateWithTileDescriptor:tp
                                                        options:MTLPipelineOptionNone
                                                     reflection:nil
                                                          error:&err];
        if (!cs) NSLog(@"%@", err);
        assert(cs);
        pass.imageblockSampleLength = cs.imageblockSampleLength;
        id<MTLRenderPipelineState> pso[2];
        id<MTLBuffer> dst[2];
        constexpr unsigned samples = 64 * 32 * 4;
        for (unsigned k = 0; k < 2; k++) {
            rp.fragmentFunction = [lib newFunctionWithName:k ? @"poison" : @"seed"];
            pso[k] = [dev newRenderPipelineStateWithDescriptor:rp error:&err];
            if (!pso[k]) NSLog(@"%@", err);
            assert(pso[k]);
            pass.imageblockSampleLength = MAX(pass.imageblockSampleLength, pso[k].imageblockSampleLength);
            dst[k] = [dev newBufferWithLength:4 * samples options:MTLResourceStorageModeShared];
            memset(dst[k].contents, 0xff, 4 * samples);
        }
        auto q = [dev newCommandQueue];
        auto cb = [q commandBuffer];
        auto e = [cb renderCommandEncoderWithDescriptor:pass];
        assert(e);
        assert(e.tileWidth == tile.width && e.tileHeight == tile.height);
        [e setDepthStencilState:less];
        for (unsigned k = 0; k < 2; k++) {
            [e setRenderPipelineState:pso[k]];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [e setRenderPipelineState:cs];
            [e setTileBuffer:dst[k] offset:0 atIndex:0];
            [e dispatchThreadsPerTile:tile];
        }
        [e endEncoding];
        id<MTLBuffer> out = nil;
        if (!mock) {
            auto reader = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"readback"] error:&err];
            assert(reader);
            auto ce = [cb computeCommandEncoder];
            [ce setComputePipelineState:reader];
            out = [dev newBufferWithLength:samples * 5 * 4 options:MTLResourceStorageModeShared];
            memset(out.contents, 0xff, out.length);
            [ce setBuffer:out offset:0 atIndex:0];
            for (unsigned i = 0; i < 4; ++i) [ce setTexture:pass.colorAttachments[i].texture atIndex:i];
            [ce setTexture:pass.depthAttachment.texture atIndex:4];
            [ce dispatchThreadgroups:MTLSizeMake(8, 4, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [ce endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) NSLog(@"%@", cb.error);
        assert(!cb.error && cb.status == MTLCommandBufferStatusCompleted);
#ifdef NM_TILE_MOCK
        if (mock) {
            std::vector<uint32_t> words(1 << 18);
            uint32_t count = 0;
            assert(nm_v2_host_test_emit_last_batch_pm4(dev, words.data(), (uint32_t)words.size(), &count));
            unsigned mode = ~0u, depth = 0;
            std::string seq;
            for (unsigned j = 0; j < count;) {
                unsigned h = words[j], tag = h >> 28, n = h & (tag == 4 ? 127u : 16383u), op = (h >> 16) & 127u;
                assert((tag == 4 || tag == 7) && j + n < count);
                if (tag == 4)
                    for (unsigned i = 0; i < n; ++i) {
                        unsigned reg = ((h >> 8) & 0x3ffff) + i;
                        if (reg == 0x8870) mode = words[j + i + 1] & 3;    // RB_DEPTH_PLANE_CNTL
                        if (reg == 0x8871) depth = words[j + i + 1] & 31;  // RB_DEPTH_CNTL
                    }
                if (tag == 7 && op == 0x38) {
                    fprintf(stderr, "tile_formats draw RB mode=%u depth=%u\n", mode, depth);
                    assert(mode == 0 && depth == 7);  // EARLY_Z, test/write enabled, LESS
                    seq += 'D';
                }
                if (tag == 7 && op == 0x33) {
                    assert(n == 4 && words[j + 2] == 64 / tile.width && words[j + 3] == 32 / tile.height &&
                           words[j + 4] == 1);
                    seq += 'C';
                }
                j += 1 + n;
            }
            assert(seq == "DCDC");
            printf("PASS mock A840 %lux%lu DCDC 2x EARLY_Z LESS+write\n", tile.width, tile.height);
            return;
        }
#endif
        for (unsigned n = 0; n < samples; n++) {
            for (unsigned k = 0; k < 2; k++) {
                auto got = ((uint32_t *)dst[k].contents)[n];
                if (got != n + 10000 * k) fprintf(stderr, "cell round=%u n=%u got=%x\n", k, n, got);
                assert(got == n + 10000 * k);
            }
            for (unsigned i = 0; i < 5; i++) {
                float got = ((float *)out.contents)[5 * n + i], want = i == 4 ? .25f : float((n >> i) & 1);
                if (got != want) fprintf(stderr, "attachment=%u n=%u got=%g want=%g\n", i, n, got, want);
                assert(got == want);
            }
        }
        printf("PASS Apple %lux%lu mixed 4x: 32768 red + 8192 D32 + 16384 cells, no poison\n", tile.width, tile.height);
    }
}
#ifndef NM_TILE_MOCK
int main() {
    auto dev = MTLCreateSystemDefaultDevice();
    assert(dev);
    tile_formats(dev, MTLSizeMake(16, 16, 1), false);
}
#else
static void test_baldur_tile_formats() {
    setenv("NM_HOST_R22_A840", "1", 1);
    auto dev = nm_v2_create_host_test_device();
    unsetenv("NM_HOST_R22_A840");
    nm_v2_host_test_set_chip_id(dev, 0x44050a01u);
    tile_formats(dev, MTLSizeMake(16, 16, 1), true);
    for (unsigned w : {16u, 32u}) tile_formats(dev, MTLSizeMake(w, 512 / w, 1), true);
}
#endif
