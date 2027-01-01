// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Metal/Metal.h>
#include "../NMMetal4Queue.hpp"
#include <cassert>
#include <cstdio>
int main() {
    @autoreleasepool {
        auto d = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        auto l = [d newLibraryWithSource:@R"(
 #include <metal_stdlib>
 using namespace metal;
 vertex float4 v(uint i [[vertex_id]]){return float4(i==1?3:-1,i==2?3:-1,0,1);}
 fragment float4 f(texture2d<float> t[[texture(0)]],sampler s[[sampler(0)]]){return t.sample(s,float2(1.25,0.5));}
 kernel void k(texture2d<float> t[[texture(0)]],texture2d<float,access::write> out[[texture(1)]],sampler s[[sampler(0)]],uint x[[thread_position_in_grid]]){out.write(t.sample(s,float2(1.25,0.5),level(0)),uint2(x,0));}
 )" options:nil error:&err];
        if (!l) NSLog(@"%@", err);
        assert(l);
        nm4::Compiler c(d);
        auto p = c.triangle(l, @"v", @"f", &err);
        auto k = c.compute(l, @"k", &err);
        assert(p && k);
        auto make = [&](unsigned w) {
            auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                           width:w
                                                                          height:1
                                                                       mipmapped:NO];
            desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
            desc.storageMode = MTLStorageModeShared;
            return [d newTextureWithDescriptor:desc];
        };
        auto a = make(2), b = make(2), out1 = make(32), out2 = make(32);
        uint32_t redgreen[] = {0xff0000ff, 0xff00ff00}, bluewhite[] = {0xffff0000, 0xffffffff};
        [a replaceRegion:MTLRegionMake2D(0, 0, 2, 1) mipmapLevel:0 withBytes:redgreen bytesPerRow:8];
        [b replaceRegion:MTLRegionMake2D(0, 0, 2, 1) mipmapLevel:0 withBytes:bluewhite bytesPerRow:8];
        auto sd = [MTLSamplerDescriptor new];
        sd.sAddressMode = MTLSamplerAddressModeRepeat;
        auto repeat = [d newSamplerStateWithDescriptor:sd];
        sd.sAddressMode = MTLSamplerAddressModeClampToEdge;
        auto clamp = [d newSamplerStateWithDescriptor:sd];
        using Q = nm4::Queue;
        auto ok = nm4::Error::ok;
        Q q([d newCommandQueue]);
        Q::Arguments fs(q, 0, 1, 1), cs(q, 0, 2, 1);
        auto pool = std::make_shared<Q::Allocator>(q);
        auto cb = std::make_shared<Q::Buffer>(q);
        assert(cb->begin(pool) == ok);
        for (auto arg : {&fs, &cs}) assert(arg->setTexture(0, a) == ok && arg->setSampler(0, repeat) == ok);
        assert(cs.setTexture(1, out2) == ok);
        assert(cb->compute(k, cs, 1, 32) == ok);
        assert(cb->draw(p, out1, 0, 3, MTLClearColorMake(0, 0, 0, 1), nullptr, &fs) == ok);
        for (auto arg : {&fs, &cs}) assert(arg->setTexture(0, b) == ok && arg->setSampler(0, clamp) == ok);
        assert(cb->end() == ok);
        auto done = dispatch_semaphore_create(0);
        assert(q.commit(cb, ^(nm4::Error rc, NSError *e) {
            assert(rc == nm4::Error::ok && !e);
            dispatch_semaphore_signal(done);
        }) == ok);
        assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5000000000)));
        for (auto out : {out1, out2}) {
            uint32_t pixels[32];
            [out getBytes:pixels bytesPerRow:128 fromRegion:MTLRegionMake2D(0, 0, 32, 1) mipmapLevel:0];
            for (auto pixel : pixels) assert(pixel == redgreen[0]);
        }
        puts("PASS texture + sampler frozen before rebind: 32 fragment and 32 compute pixels");
    }
}
