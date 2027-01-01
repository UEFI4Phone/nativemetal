// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../NMMetal4Queue.hpp"
#include <cassert>
#include <cstdio>
int main() {
    @autoreleasepool {
        auto d = MTLCreateSystemDefaultDevice();
        NSError *err = nil;
        auto source = @R"(
 #include <metal_stdlib>
 using namespace metal;
 struct P {float4 p [[position]];uint group [[flat]];};
 vertex P vert(uint i [[vertex_id]]){uint k=i%3;return {float4(k==1?3:-1,k==2?3:-1,0,1),i/3};}
 fragment float4 frag(P p [[stage_in]]){if(p.p.x>=16.0f)discard_fragment();return p.group==1?float4(1,0,0,1):float4(0,1,0,1);}
 )";
        auto lib = [d newLibraryWithSource:source options:nil error:&err];
        assert(lib);
        auto ps = nm4::Compiler(d).triangle(lib, @"vert", @"frag", &err);
        assert(ps);
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                     width:32
                                                                    height:32
                                                                 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModeShared;
        auto t = [d newTextureWithDescriptor:td];
        assert(t);
        nm4::Queue q([d newCommandQueue]);
        auto pool = std::make_shared<nm4::Queue::Allocator>(q);
        for (unsigned r = 0; r < 3; r++) {
            auto cb = std::make_shared<nm4::Queue::Buffer>(q);
            assert(cb->begin(pool) == nm4::Error::ok);
            assert(cb->draw(ps, t, NSUIntegerMax - 1, 3) == nm4::Error::invalid);
            assert(cb->draw(ps, t, r == 1 ? 3 : 0, r == 2 ? 6 : 3, MTLClearColorMake(0, 0, 1, 1)) == nm4::Error::ok);
            assert(cb->end() == nm4::Error::ok);
            auto done = dispatch_semaphore_create(0);
            assert(q.commit(cb, ^(nm4::Error rc, NSError *e) {
                assert(!e && rc == nm4::Error::ok);
                dispatch_semaphore_signal(done);
            }) == nm4::Error::ok);
            assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5000000000)));
            uint8_t data[4096];
            [t getBytes:data bytesPerRow:128 fromRegion:MTLRegionMake2D(0, 0, 32, 32) mipmapLevel:0];
            for (unsigned i = 0; i < 4096; i += 4)
                if ((i / 4) % 32 >= 16)
                    assert(!data[i] && !data[i + 1] && data[i + 2] == 255 && data[i + 3] == 255);
                else
                    assert(data[i] == (r ? 255 : 0) && data[i + 1] == (r ? 0 : 255) && data[i + 2] == 0 &&
                           data[i + 3] == 255);
            printf("start=%u count=%u 512 draw + 512 clear PASS\n", r == 1 ? 3 : 0, r == 2 ? 6 : 3);
        }
    }
}
