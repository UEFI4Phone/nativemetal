// SPDX-License-Identifier: BSD-2-Clause-Patent
// Textures come and go in four threads while a Metal 4 table looks them up by ID. A live texture must always be
// found, and after the last one is gone its ID must be refused.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <atomic>
#include <thread>
#include <vector>
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
int main() {
    @autoreleasepool {
        auto d = nm_v2_create_host_test_device();
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                     width:16
                                                                    height:16
                                                                 mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead;
        auto sd = [MTLSamplerDescriptor new];
        sd.supportArgumentBuffers = YES;
        std::atomic<long> looked{0}, lost{0}, stale{0}, refused{0}, samplers{0}, lostS{0};
        std::vector<std::thread> t;
        const bool one = getenv("ONE") != nullptr;
        for (int k = 0; k < (one ? 1 : 4); ++k)
            t.emplace_back([&, k] {
                @autoreleasepool {
                    auto ad = [MTL4ArgumentTableDescriptor new];
                    ad.maxTextureBindCount = 4;
                    ad.maxSamplerStateBindCount = 4;
                    NSError *e = nil;
                    auto table = [d newArgumentTableWithDescriptor:ad error:&e];
                    if (!table) {
                        lost += 1000000;
                        return;
                    }
                    NSMutableArray *live = [NSMutableArray new];
                    unsigned r = 12345 + k;
                    for (int i = 0; i < 6000; ++i) {
                        @autoreleasepool {
                            r = r * 1103515245 + 12345;
                            unsigned p = r >> 16;
                            if (live.count < 40 || (p & 1)) {
                                id<MTLTexture> x = [d newTextureWithDescriptor:td];
                                if (!x) {
                                    lost += 1000000;
                                    return;
                                }
                                (void)x.gpuResourceID;
                                if ((p & 2) && !getenv("NOVIEW")) {
                                    id<MTLTexture> v = [x newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm];
                                    if (v) {
                                        (void)v.gpuResourceID;
                                        [live addObject:v];
                                    }
                                }
                                [live addObject:x];
                            }
                            if (live.count > 60) {
                                NSUInteger q = (p >> 3) % live.count;
                                MTLResourceID old;
                                @autoreleasepool {
                                    old = ((id<MTLTexture>)live[q]).gpuResourceID;
                                    [live removeObjectAtIndex:q];
                                }
                                if (one) {
                                    bool same = false;
                                    for (id<MTLTexture> y in live)
                                        if (y.gpuResourceID._impl == old._impl) same = true;
                                    if (!same) {
                                        @try {
                                            [table setTexture:old atIndex:1];
                                            ++stale;
                                        } @catch (NSException *) { ++refused; }
                                    }
                                }
                            }
                            id<MTLTexture> y = live[(p >> 5) % live.count];
                            @try {
                                [table setTexture:y.gpuResourceID atIndex:0];
                                ++looked;
                            } @catch (NSException *x) {
                                ++lost;
                                if (lost < 4) printf("%s\n", x.reason.UTF8String);
                            }
                            if (!(i % 8)) {
                                id<MTLSamplerState> s = [d newSamplerStateWithDescriptor:sd];
                                @try {
                                    [table setSamplerState:s.gpuResourceID atIndex:0];
                                    ++samplers;
                                } @catch (NSException *) { ++lostS; }
                            }
                        }
                    }
                }
            });
        for (auto &x : t) x.join();
        printf(
            "textures found %ld, lost %ld; samplers found %ld, lost %ld; freed IDs refused %ld, still accepted %ld\n",
            looked.load(), lost.load(), samplers.load(), lostS.load(), refused.load(), stale.load());
        return lost.load() || lostS.load();
    }
}
