// SPDX-License-Identifier: BSD-2-Clause-Patent
// Apple GPU reference only, NOT a substitute for comparing on Adreno hardware.
// xcrun clang++ -std=c++20 -fobjc-arc -framework Foundation -framework Metal packed_vertex_reference.mm -o check
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>

struct Pixel {
    float v[4];
};
struct Input {
    uint32_t pad, value;
};

static float uf(unsigned x, unsigned n) {
    const auto e = x >> n, m = x & ((1u << n) - 1u);
    if (e == 31) return m ? NAN : INFINITY;
    return std::ldexp(float(e ? m + (1u << n) : m), int(e ? e : 1u) - 15 - int(n));
}

int main() {
    setbuf(stdout, nullptr);
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        assert(device);
        printf("Apple reference: %s\n", device.name.UTF8String);
        NSError *err = nil;
        auto lib = [device newLibraryWithSource:@R"(
        #include <metal_stdlib>
        using namespace metal;
        struct In {float4 rgb [[attribute(2)]];};
        vertex float4 fetch(In i [[stage_in]],device float4 *out [[buffer(1)]],uint n [[vertex_id]]) {
            out[n]=i.rgb;return float4(0,0,0,1);
        }
        fragment float4 shade() { return float4(1); }
    )" options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "%s\n", err.description.UTF8String);
            return 2;
        }
        auto q = [device newCommandQueue];
        // All unsigned 11-bit and 10-bit exponent/mantissa values in each channel.
        constexpr unsigned count = 32 * 512;
        auto packed = [device newBufferWithLength:sizeof(Input) * count options:MTLResourceStorageModeShared];
        auto decoded = [device newBufferWithLength:sizeof(Pixel) * count options:MTLResourceStorageModeShared];
        auto in = (Input *)packed.contents;

        auto p = [MTLRenderPipelineDescriptor new];
        p.vertexFunction = [lib newFunctionWithName:@"fetch"];
        p.fragmentFunction = [lib newFunctionWithName:@"shade"];
        p.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                     width:8
                                                                    height:8
                                                                 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        auto rt = [device newTextureWithDescriptor:td];
        assert(rt);
        p.inputPrimitiveTopology = MTLPrimitiveTopologyClassPoint;
        auto vd = [MTLVertexDescriptor vertexDescriptor];
        vd.attributes[2].offset = 4;
        vd.attributes[2].bufferIndex = 3;
        vd.layouts[3].stride = 8;
        int status = 0;
        for (auto fmt : {MTLVertexFormatFloatRG11B10, MTLVertexFormatFloatRGB9E5}) {
            // Sweep every (shared exponent, mantissa) pair on each channel, including
            // 0, the least nonzero value and 65408. Permute channels to catch swizzles.
            for (unsigned i = 0; i < count; ++i) {
                const unsigned m = i & 511u;
                in[i] = {0xdeadbeefu, fmt == MTLVertexFormatFloatRGB9E5
                                          ? (i >> 9) << 27 | (((13 * m) & 511u) << 18) | ((511u - m) << 9) | m
                                          : (i & 2047u) | ((2047u - (i & 2047u)) << 11) | (((i * 13u) & 1023u) << 22)};
            }
            vd.attributes[2].format = fmt;
            p.vertexDescriptor = vd;
            err = nil;
            auto ps = [device newRenderPipelineStateWithDescriptor:p error:&err];
            if (!ps) {
                fprintf(stderr, "format %lu: %s\n", (unsigned long)fmt, err.description.UTF8String);
                status = 3;
                continue;
            }
            auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = rt;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            auto cb = [q commandBuffer];
            auto enc = [cb renderCommandEncoderWithDescriptor:rp];
            [enc setRenderPipelineState:ps];
            [enc setVertexBuffer:packed offset:0 atIndex:3];
            [enc setVertexBuffer:decoded offset:0 atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:count];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) {
                fprintf(stderr, "%s\n", cb.error.description.UTF8String);
                return 4;
            }
            unsigned bad = 0;
            for (unsigned i = 0; i < count; ++i) {
                const unsigned bits = in[i].value;
                float expected[4] = {uf(bits & 2047u, 6), uf((bits >> 11) & 2047u, 6), uf(bits >> 22, 5), 1.f};
                if (fmt == MTLVertexFormatFloatRGB9E5)
                    for (unsigned j = 0; j < 3; ++j)
                        expected[j] = std::ldexp(float((bits >> (j * 9)) & 511u), int(bits >> 27) - 24);
                for (unsigned j = 0; j < 4; ++j) {
                    const float got = ((Pixel *)decoded.contents)[i].v[j];
                    if (got == expected[j] || (std::isnan(got) && std::isnan(expected[j]))) continue;
                    if (++bad <= 4) fprintf(stderr, "[%u,%u] %08x got %a expected %a\n", i, j, bits, got, expected[j]);
                }
            }
            printf("Metal format %lu: %u vertices x 4 components; %u mismatches\n", (unsigned long)fmt, count, bad);
            if (bad) status = 1;
        }
        return status;
    }
}
