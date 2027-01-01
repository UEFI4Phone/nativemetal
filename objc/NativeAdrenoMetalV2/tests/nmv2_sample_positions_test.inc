// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "../NMSamplePositions.hpp"
@protocol NMTestPositions
- (void)setSamplePositions:(const MTLSamplePosition *)positions count:(NSUInteger)count;
@end
static void test_baldur_sample_positions(id<MTLDevice> dev) {
    const auto orig = nm_v2_host_test_set_chip_id(dev, 0x44050a01);
    auto q = [dev newCommandQueue];
    for (unsigned n : {2u, 4u}) {
        MTLSamplePosition pos[] = {
            {1 / 16.f, 2 / 16.f}, {13 / 16.f, 5 / 16.f}, {3 / 16.f, 11 / 16.f}, {6 / 16.f, 14 / 16.f}};
        NMSamplePattern p{};
        assert(nm_sample_pattern(pos, n, n, p) && p.count == n && p.xy == (n == 2 ? 0x5d21u : 0xe6b35d21u));
        assert(!nm_sample_pattern(nullptr, n, n, p));
        MTLSamplePosition bad[] = {{0, 0}, {0, 0}};
        for (float x : {-1.f, 1.f, 0.03f, NAN, INFINITY}) {
            bad[1].x = x;
            assert(!nm_sample_pattern(bad, 2, 2, p));
        }
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                     width:64
                                                                    height:64
                                                                 mipmapped:NO];
        td.textureType = MTLTextureType2DMultisample;
        td.storageMode = MTLStorageModePrivate;
        td.sampleCount = n;
        td.usage = MTLTextureUsageRenderTarget;
        auto tex = [dev newTextureWithDescriptor:td];
        assert(tex);
        auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = tex;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        [rp setSamplePositions:pos count:n];
        auto cb = [q commandBuffer];
        auto enc = [cb renderCommandEncoderWithDescriptor:rp];
        assert(enc);
        [(id<NMTestPositions>)enc setSamplePositions:nullptr count:0];
        [(id<NMTestPositions>)enc setSamplePositions:pos count:n];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) fprintf(stderr, "%s\n", cb.error.description.UTF8String);
        assert(cb.status == MTLCommandBufferStatusCompleted && !cb.error);
        cb = [q commandBuffer];
        auto parallel = [cb parallelRenderCommandEncoderWithDescriptor:rp];
        auto sub = [parallel renderCommandEncoder];
        MTLSamplePosition local[4]{};
        memcpy(local, pos, sizeof pos);
        local[0].x = 0;
        [(id<NMTestPositions>)sub setSamplePositions:local count:n];
        local[0].x = NAN;  // the deferred setter must snapshot, not borrow
        [sub endEncoding];
        sub = [parallel renderCommandEncoder];
        [(id<NMTestPositions>)sub setSamplePositions:nullptr count:0];
        [sub endEncoding];
        [parallel endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && !cb.error);
        cb = [q commandBuffer];
        enc = [cb renderCommandEncoderWithDescriptor:rp];
        [(id<NMTestPositions>)enc setSamplePositions:local count:n];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && !cb.error);
        [rp setSamplePositions:pos count:6 - n];
        cb = [q commandBuffer];
        enc = [cb renderCommandEncoderWithDescriptor:rp];
        assert(enc && !cb.error);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(cb.status == MTLCommandBufferStatusCompleted && !cb.error);
    }
    nm_v2_host_test_set_chip_id(dev, orig);
    puts("PASS A840 pass, encoder and parallel custom 2x/4x sample positions and validation");
}
