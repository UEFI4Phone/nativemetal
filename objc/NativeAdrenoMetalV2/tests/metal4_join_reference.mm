// SPDX-License-Identifier: BSD-2-Clause-Patent
// Run against Apple Metal to exercise the integrated pass replay, not the NOP host mock.
#import <Metal/Metal.h>
#include "../NMMetal4Queue.hpp"
#include <cassert>
#include <cstdio>
#ifdef NDEBUG
#error This test requires assertions.
#endif
int main() {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 77;
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:@R"(
        #include <metal_stdlib>
        using namespace metal;
        struct Out { float4 a[[color(0)]], b[[color(1)]], c[[color(2)]], d[[color(3)]]; };
        vertex float4 v(uint i [[vertex_id]]) {
            return float4(i==1 ? 3 : -1, i==2 ? 3 : -1, 0, 1);
        }
        fragment Out f(texture2d<float> t[[texture(0)]], sampler s[[sampler(0)]]) {
            float4 c=t.sample(s,float2(1.25,0.5));
            return {c,c.bgra,c.grba,c.rbga};
        }
    )" options:nil error:&err];
        assert(lib && !err);
        auto pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"v"];
        pd.fragmentFunction = [lib newFunctionWithName:@"f"];
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                     width:32
                                                                    height:16
                                                                 mipmapped:NO];
        td.storageMode = MTLStorageModeShared;
        td.usage = MTLTextureUsageRenderTarget;
        auto d = [MTL4RenderPassDescriptor new];
        id<MTLTexture> out[4];
        for (unsigned i = 0; i < 4; ++i) {
            pd.colorAttachments[i].pixelFormat = td.pixelFormat;
            out[i] = [dev newTextureWithDescriptor:td];
            auto att = d.colorAttachments[i];
            att.texture = out[i];
            att.loadAction = MTLLoadActionClear;
            att.storeAction = MTLStoreActionStore;
            att.clearColor = MTLClearColorMake(0, 0, 0, 1);
        }
        auto p = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
        assert(p && !err);
        nm4::RenderPassSnapshot snap;
        assert(nm4::nm4FreezeRenderPass(d, dev, snap));
        d.colorAttachments[0].texture = nil;
        auto pass = nm4::nm4MakeRenderPassDescriptor(snap);
        assert(pass.colorAttachments[0].texture == out[0]);

        // At u=1.25, repeat returns texel 0 and clamp returns texel 1.
        // All four possible cross-pairings have different colors.
        td.width = 2;
        td.height = 1;
        td.usage = MTLTextureUsageShaderRead;
        auto a = [dev newTextureWithDescriptor:td], b = [dev newTextureWithDescriptor:td];
        uint32_t dataA[] = {0xff0000ff, 0xffffffff}, dataB[] = {0xffff0000, 0xff00ff00};
        [a replaceRegion:MTLRegionMake2D(0, 0, 2, 1) mipmapLevel:0 withBytes:dataA bytesPerRow:8];
        [b replaceRegion:MTLRegionMake2D(0, 0, 2, 1) mipmapLevel:0 withBytes:dataB bytesPerRow:8];
        auto sd = [MTLSamplerDescriptor new];
        sd.sAddressMode = MTLSamplerAddressModeRepeat;
        auto repeat = [dev newSamplerStateWithDescriptor:sd];
        sd.sAddressMode = MTLSamplerAddressModeClampToEdge;
        auto clamp = [dev newSamplerStateWithDescriptor:sd];
        using Q = nm4::Queue;
        Q q([dev newCommandQueue]);
        auto pool = std::make_shared<Q::Allocator>(q);
        auto cb = std::make_shared<Q::Buffer>(q);
        auto ok = nm4::Error::ok;
        assert(cb->begin(pool) == ok);
        Q::Arguments fs(q, 0, 1, 1);
        nm4::RenderPass rp(dev, 32, 16);
        assert(rp.setPipelineState(p) == ok);
        assert(fs.setTexture(0, a) == ok && fs.setSampler(0, repeat) == ok);
        assert(cb->snapshotTables(rp, nullptr, &fs) == ok);
        assert(rp.setScissorRect({0, 0, 16, 16}) == ok);
#ifdef NM4_CHECK_INDIRECT
        uint32_t indirect[] = {0, 3, 1, 0, 0, 3, 1, 0, 0, 0};
        auto arg = [dev newBufferWithBytes:indirect length:sizeof(indirect) options:MTLResourceStorageModeShared];
        assert(rp.drawIndirect(MTLPrimitiveTypeTriangle, arg, 2) == nm4::Error::invalid);
        assert(rp.drawIndirect(MTLPrimitiveTypeTriangle, arg, 28) == nm4::Error::invalid);
        assert(rp.drawIndirect(MTLPrimitiveTypeTriangle, arg, 4) == ok);
#else
        assert(rp.draw(MTLPrimitiveTypeTriangle, 0, 3) == ok);
#endif
        assert(fs.setTexture(0, b) == ok && fs.setSampler(0, clamp) == ok);
        assert(cb->snapshotTables(rp, nullptr, &fs) == ok);
        assert(rp.setScissorRect({16, 0, 16, 16}) == ok);
        uint16_t data[] = {99, 99, 0, 1, 2};
        auto ib = [dev newBufferWithBytes:data length:sizeof(data) options:MTLResourceStorageModeShared];
#ifdef NM4_CHECK_INDIRECT
        nm4::RenderPass slice(dev, 32, 16);
        assert(slice.setPipelineState(p) == ok);
        assert(slice.drawIndirect(MTLPrimitiveTypeTriangle, arg, 20, ib, 4, 4) == ok);
        assert(slice.draws().back().indexBytes == 4);
        assert(rp.drawIndirect(MTLPrimitiveTypeTriangle, arg, 20, ib, 4, 3) == nm4::Error::invalid);
        assert(rp.drawIndirect(MTLPrimitiveTypeTriangle, arg, 20, ib, 4, 8) == nm4::Error::invalid);
        assert(rp.drawIndirect(MTLPrimitiveTypeTriangle, arg, 24, ib, 4, 6) == nm4::Error::invalid);
        assert(rp.drawIndirect(MTLPrimitiveTypeTriangle, arg, 20, ib, 4, 6) == ok);
#else
        assert(rp.drawIndexed(MTLPrimitiveTypeTriangle, 3, MTLIndexTypeUInt16, ib, 6) == nm4::Error::invalid);
        assert(rp.drawIndexed(MTLPrimitiveTypeTriangle, 3, MTLIndexTypeUInt16, ib, 4) == ok);
#endif
        assert(fs.setTexture(0, a) == ok);
        assert(cb->replayRender(pass, rp) == ok);
        assert(cb->end() == ok);
        auto done = dispatch_semaphore_create(0);
        assert(q.commit(cb, ^(nm4::Error rc, NSError *e) {
            assert(!e && rc == nm4::Error::ok);
            dispatch_semaphore_signal(done);
        }) == ok);
        assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)));
        uint32_t left[] = {0xff0000ff, 0xffff0000, 0xff00ff00, 0xff0000ff};
        uint32_t right[] = {0xff00ff00, 0xff00ff00, 0xff0000ff, 0xffff0000};
        for (unsigned i = 0; i < 4; i++) {
            uint32_t px[512];
            [out[i] getBytes:px bytesPerRow:128 fromRegion:MTLRegionMake2D(0, 0, 32, 16) mipmapLevel:0];
            for (unsigned z = 0; z < 512; z++) assert(px[z] == ((z % 32) < 16 ? left[i] : right[i]));
        }
        puts("PASS 2048/2048 pixels: MRT x4 + index offset + sampler/texture rebind between draws");
    }
}
