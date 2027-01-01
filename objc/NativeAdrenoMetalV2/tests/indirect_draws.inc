// SPDX-License-Identifier: BSD-2-Clause-Patent
// Shared by the Apple oracle and the mock driver. Only Apple runs shaders.
{
    auto desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [lib newFunctionWithName:@"vs"];
    desc.fragmentFunction = [lib newFunctionWithName:@"fs"];
    desc.colorAttachments[0].pixelFormat = MTLPixelFormatR32Uint;
    desc.supportIndirectCommandBuffers = YES;
    auto rp = [dev newRenderPipelineStateWithDescriptor:desc error:&err];
    auto fn = [lib newFunctionWithName:@"icb_render"];
    auto wr = [dev newComputePipelineStateWithFunction:fn error:&err];
    auto td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:4 height:1 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModeShared;
    auto target = [dev newTextureWithDescriptor:td];
    CHECK(rp && wr && target);
#ifdef NM_ICB_MOCK
    constexpr unsigned cases = 5;
#else
    constexpr unsigned cases = 2;
#endif
    for (unsigned mode = 0; mode < cases; ++mode) @autoreleasepool {
            auto desc = [MTLIndirectCommandBufferDescriptor new];
            desc.commandTypes = MTLIndirectCommandTypeDraw;
            desc.inheritBuffers = desc.inheritPipelineState = YES;
            auto icb = [dev newIndirectCommandBufferWithDescriptor:desc maxCommandCount:4 options:0];
            auto arg = [fn newArgumentEncoderWithBufferIndex:0];
            auto ab = [dev newBufferWithLength:arg.encodedLength options:0];
            auto range = [dev newBufferWithLength:8 options:0];
            auto input = [dev newBufferWithLength:16 options:0];
            CHECK(icb && arg && ab && range && input);
            [arg setArgumentBuffer:ab offset:0];
            [arg setIndirectCommandBuffer:icb atIndex:0];
            auto cb = [queue commandBuffer];
            auto w = [cb computeCommandEncoder];
            [w setComputePipelineState:wr];
            [w setBuffer:ab offset:0 atIndex:0];
            [w setBuffer:range offset:0 atIndex:1];
            [w useResource:icb usage:MTLResourceUsageWrite];
            [w dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
            [w endEncoding];
            auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
            pass.colorAttachments[0].texture = target;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
#ifdef NM_ICB_MOCK
            unsigned before = nm_icb_test_draws(), submits = nm_icb_test_submits();
#endif
            auto re = [cb renderCommandEncoderWithDescriptor:pass];
            pass.colorAttachments[0].texture = nil;  // encoder must have captured the descriptor
            [re setRenderPipelineState:rp];
            [re setVertexBuffer:input offset:0 atIndex:0];
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:1 baseInstance:0];
            if (mode)
                [re executeCommandsInBuffer:icb indirectBuffer:range indirectBufferOffset:0];
            else
                [re executeCommandsInBuffer:icb withRange:NSMakeRange(1, 2)];
            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:1 baseInstance:3];
            [re endEncoding];
#ifdef NM_ICB_MOCK
            CHECK(nm_icb_test_draws() == before);
            id<MTLBuffer> store = nm_icb_test_store(icb);
            auto c = (NmIcbCommand *)((NmIcbHeader *)store.contents + 1);
            for (unsigned i = 0; i < 4; i++) {
                c[i].op = NM_ICB_OP_DRAW;
                c[i].primitive = MTLPrimitiveTypeTriangle;
                c[i].args[1] = 3;
                c[i].args[2] = 1;
                c[i].args[3] = i;
            }
            if (mode == 2) c[2].pipeline = 1;
            if (mode == 3) c[2].op = NM_ICB_OP_DRAW_INDEXED;
            ((uint32_t *)range.contents)[0] = 1;
            ((uint32_t *)range.contents)[1] = mode == 4 ? UINT32_MAX : 2;
#endif
            [cb commit];
            [cb waitUntilCompleted];
            err = cb.error;
#ifdef NM_ICB_MOCK
            fprintf(stderr, "icb_render %u draws=%u segments=%u err=%s\n", mode, nm_icb_test_draws() - before,
                    nm_icb_test_submits() - submits, err.localizedDescription.UTF8String ?: "ok");
            CHECK(!!err == (mode >= 2));
            CHECK(nm_icb_test_draws() - before == (mode < 2 ? 4u : 0u));
            CHECK(nm_icb_test_submits() - submits == (mode < 2 ? 1u : 0u));
#else
            CHECK(!err);
            uint32_t pixels[4];
            [target getBytes:pixels bytesPerRow:16 fromRegion:MTLRegionMake2D(0, 0, 4, 1) mipmapLevel:0];
            for (auto v : pixels) CHECK(v == 73);
            printf("icb_render %u: 73 73 73 73 OK\n", mode);
#endif
        }
}
