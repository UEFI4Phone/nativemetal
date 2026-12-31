// SPDX-License-Identifier: BSD-2-Clause-Patent
// Mock GPU: delay the retire callback and publish a sentinel at retirement.
static void test_baldur_readback_wait(id<MTLDevice> dev) {
    for (int round = 0; round < 2; ++round) {
        auto q = [dev newCommandQueue];
        IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef) @{
            (id)kIOSurfaceWidth : @64,
            (id)kIOSurfaceHeight : @64,
            (id)kIOSurfaceBytesPerElement : @4,
            (id)kIOSurfaceBytesPerRow : @256,
            (id)kIOSurfacePixelFormat : @((uint32_t)'BGRA')
        });
        assert(surf);
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                     width:64
                                                                    height:64
                                                                 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        auto tex = [dev newTextureWithDescriptor:td iosurface:surf plane:0];
        assert(tex);
        auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = tex;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        auto cb = [q commandBuffer];
        [[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
        SEL sel = sel_registerName("_completeWithWaitCode:fenceRetired:deviceState:tailShadowSyncs:"
                                   "tailReservationsHeld:tailCommitOk:tailDirectLeaseId:");
        Method m = class_getInstanceMethod(object_getClass(cb), sel);
        assert(m);
        using Retire = void (*)(id, SEL, int32_t, BOOL, id, id, BOOL, BOOL, uint64_t);
        Retire old = (Retire)method_getImplementation(m);
        std::atomic<int> reportState{0};
        auto retired = &reportState;
        IMP hook = imp_implementationWithBlock(
            ^(id obj, int32_t code, BOOL done, id state, id sync, BOOL held, BOOL ok, uint64_t lease) {
                if (obj == cb) {
                    usleep(150000);
                    retired->store(1);
                }
                old(obj, sel, code, done, state, sync, held, ok, lease);
            });
        method_setImplementation(m, hook);
        [cb commit];
        id<MTLCommandBuffer> waited = cb;
        if (round) {
            waited = [q commandBuffer];
            [waited commit];
        }
        [waited waitUntilScheduled];
        assert(IOSurfaceLock(surf, kIOSurfaceLockReadOnly, nullptr) == 0);
        int visible = retired->load();
        IOSurfaceUnlock(surf, kIOSurfaceLockReadOnly, nullptr);
        [cb waitUntilCompleted];
        method_setImplementation(m, (IMP)old);
        imp_removeBlock(hook);
        fprintf(stderr, "readback wait: retired at lock=%d eventual=%d\n", visible, retired->load());
        assert(cb.status == MTLCommandBufferStatusCompleted && retired->load() && visible);
        CFRelease(surf);
    }
}
