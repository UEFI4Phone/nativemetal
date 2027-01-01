// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Metal/Metal.h>
#include "NativeMetalV2FFI.h"
#include "native_metal/command_batch.h"
#include <vector>
#include <cassert>
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" NmV2Device *nm_v2_host_test_raw_device(id<MTLDevice>);
extern "C" int32_t nm_v2_host_test_copy_last_frozen_batch(NmV2Device *, uint8_t *, size_t, size_t *, uint64_t *);
int main() {
    @autoreleasepool {
        auto d = nm_v2_create_host_test_device();
        auto q = [d newMTL4CommandQueue];
        auto b = [d newCommandBuffer];
        [b beginCommandBufferWithAllocator:[d newCommandAllocator]];
        auto fence = [d newFence];
        auto c = [b computeCommandEncoder];
        bool rejected = false;
        @try {
            [c waitForFence:fence beforeEncoderStages:MTLStageVertex];
        } @catch (NSException *) { rejected = true; }
        assert(rejected);
        [c barrierAfterEncoderStages:MTLStageDispatch
                 beforeEncoderStages:MTLStageBlit
                   visibilityOptions:MTL4VisibilityOptionDevice];
        [c updateFence:fence afterEncoderStages:MTLStageBlit];
        [c endEncoding];
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                     width:32
                                                                    height:32
                                                                 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        auto rp = [MTL4RenderPassDescriptor new];
        auto a = rp.colorAttachments[0];
        a.texture = [d newTextureWithDescriptor:td];
        a.loadAction = MTLLoadActionClear;
        a.storeAction = MTLStoreActionStore;
        auto r = [b renderCommandEncoderWithDescriptor:rp];
        assert(r);
        [r barrierAfterQueueStages:MTLStageDispatch
                      beforeStages:MTLStageFragment
                 visibilityOptions:MTL4VisibilityOptionDevice];
        [r barrierAfterEncoderStages:MTLStageTile
                 beforeEncoderStages:MTLStageMesh
                   visibilityOptions:MTL4VisibilityOptionDevice];
        [r waitForFence:fence beforeEncoderStages:MTLStageFragment];
        [r barrierAfterStages:MTLStageFragment
            beforeQueueStages:MTLStageDispatch
            visibilityOptions:MTL4VisibilityOptionDevice];
        [r endEncoding];
        [b endCommandBuffer];
        auto done = dispatch_semaphore_create(0);
        auto opts = [MTL4CommitOptions new];
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> f) {
            assert(!f.error);
            dispatch_semaphore_signal(done);
        }];
        [q commit:&b count:1 options:opts];
        assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)));
        std::vector<uint8_t> buf(1 << 20);
        size_t len = 0;
        uint64_t gen = 0;
        assert(nm_v2_host_test_copy_last_frozen_batch(nm_v2_host_test_raw_device(d), buf.data(), buf.size(), &len,
                                                      &gen) == NM_V2_OK);
        auto h = (const NmCommandBatchHeader *)buf.data();
        auto cmds = (const NmCommandRecord *)(buf.data() + h->commands_offset);
        unsigned n = 0;
        unsigned want[] = {NM_CMD_BARRIER, NM_CMD_SIGNAL_FENCE, NM_CMD_BARRIER,  NM_CMD_BEGIN_PASS,
                           NM_CMD_BARRIER, NM_CMD_WAIT_FENCE,   NM_CMD_END_PASS, NM_CMD_BARRIER};
        for (unsigned i = 0; i < h->command_count; ++i) {
            fprintf(stderr, "%u ", cmds[i].opcode);
            if (n < 8 && cmds[i].opcode == want[n])
                ++n;
            else
                assert(cmds[i].opcode != NM_CMD_BARRIER);
        }
        assert(n == 8);
        puts("PASS ordered compute/render fences + 4 barriers (no duplicates)");
    }
}
