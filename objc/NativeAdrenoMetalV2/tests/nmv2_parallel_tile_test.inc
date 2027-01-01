// SPDX-License-Identifier: BSD-2-Clause-Patent
// A parallel encoder replays both children into one pass.
#if !defined(NM_V2_NO_AIR_COMPILER)
static void test_baldur_parallel_tile() {
    setenv("NM_HOST_R22_A840", "1", 1);
    auto dev = nm_v2_create_host_test_device();
    unsetenv("NM_HOST_R22_A840");
    assert(dev);
    nm_v2_host_test_set_chip_id(dev, 0x44050a01);
    auto q = [dev newCommandQueue];
    assert(q);
    NSError *why = nil;
    auto lib = [dev newLibraryWithSource:@R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        vertex float4 parallel_vertex(uint i [[vertex_id]]) {return float4(i==1?3:-1,i==2?3:-1,.5,1);}
        fragment float4 parallel_fragment() {return float4(0,1,0,1);}
    )MSL" options:nil error:&why];
    assert(lib && !why);
    auto p = [MTLRenderPipelineDescriptor new];
    p.vertexFunction = [lib newFunctionWithName:@"parallel_vertex"];
    p.fragmentFunction = [lib newFunctionWithName:@"parallel_fragment"];
    p.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    p.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    auto ps = [dev newRenderPipelineStateWithDescriptor:p error:&why];
    assert(ps && !why);
    auto make = [&](MTLPixelFormat fmt, MTLStorageMode m) {
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:64 height:64 mipmapped:NO];
        d.usage = MTLTextureUsageRenderTarget;
        d.storageMode = m;
        return [dev newTextureWithDescriptor:d];
    };
    auto depth = make(MTLPixelFormatDepth32Float, MTLStorageModeMemoryless);
    assert(depth && !depth.allocatedSize);
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = make(MTLPixelFormatBGRA8Unorm, MTLStorageModePrivate);
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    pass.depthAttachment.texture = depth;
    pass.depthAttachment.loadAction = MTLLoadActionClear;
    pass.depthAttachment.storeAction = MTLStoreActionDontCare;
    auto cb = [q commandBuffer];
    auto parallel = [cb parallelRenderCommandEncoderWithDescriptor:pass];
    assert(parallel);
    auto first = [parallel renderCommandEncoder], second = [parallel renderCommandEncoder];
    assert(first && second && first != second);
    dispatch_apply(2, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
        @autoreleasepool {
            auto sub = i ? second : first;
            [sub setRenderPipelineState:ps];
            [sub setScissorRect:MTLScissorRect{i * 32, 0, 32, 64}];
            [sub drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [sub endEncoding];
        }
    });
    [parallel endEncoding];
    assert(nm_v2_host_memoryless_slot(cb, 8, nullptr));
    [cb commit];
    [cb waitUntilCompleted];
    assert(!cb.error && cb.status == MTLCommandBufferStatusCompleted);
    std::vector<uint8_t> batch(1u << 20);
    size_t len = 0;
    uint64_t gen = 0;
    assert(nm_v2_host_test_copy_last_frozen_batch(nm_v2_host_test_raw_device(dev), batch.data(), batch.size(), &len,
                                                  &gen) == NM_V2_OK);
    const auto *h = (const NmCommandBatchHeader *)batch.data();
    const auto *cmd = (const NmCommandRecord *)(batch.data() + h->commands_offset);
    unsigned passes = 0, draws = 0;
    for (unsigned i = 0; i < h->command_count; i++) {
        if (cmd[i].opcode == NM_CMD_DRAW_PRIMITIVES) ++draws;
        if (cmd[i].opcode != NM_CMD_BEGIN_PASS) continue;
        ++passes;
        const size_t off = h->payload_offset + cmd[i].payload_offset;
        NmRenderPassBeginPayload payload{};
        assert(off + sizeof(payload) <= len);
        memcpy(&payload, batch.data() + off, sizeof(payload));
        assert(payload.has_depth_stencil && payload.depth_stencil.store_action == NM_STORE_ACTION_DONT_CARE);
        assert(payload.colors[0].store_action == NM_STORE_ACTION_STORE);
    }
    assert(passes == 1 && draws == 2);
    assert(!nm_v2_host_memoryless_slot(cb, 8, nullptr));
    puts("PASS parallel: two concurrent subencoders, one pass, two draws, transient depth discarded");
}
#endif
