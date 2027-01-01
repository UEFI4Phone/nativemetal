// SPDX-License-Identifier: BSD-2-Clause-Patent
#if !defined(NM_V2_NO_AIR_COMPILER)
static void test_baldur_tile_dispatch(id<MTLDevice> dev) {
    const auto prev = nm_v2_host_test_set_chip_id(dev, 0x44050a01u);
    NSError *err = nil;
    NSString *src = [NSString stringWithContentsOfFile:[nmv2_repository_folder(@"objc/NativeAdrenoMetalV2/tests")
                                                           stringByAppendingPathComponent:@"nmv2_tile_test.metal"]
                                              encoding:NSUTF8StringEncoding
                                                 error:&err];
    assert(src);
    auto lib = [dev newLibraryWithSource:src options:nil error:&err];
    assert(lib);
    MTLTileRenderPipelineDescriptor *td = [MTLTileRenderPipelineDescriptor new];
    td.tileFunction = [lib newFunctionWithName:@"tile"];
    assert(td.tileFunction);
    td.label = @"tile";
    td.rasterSampleCount = 1;
    td.threadgroupSizeMatchesTileSize = YES;
    td.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    auto make = [&] {
        return
            [dev newRenderPipelineStateWithTileDescriptor:td options:MTLPipelineOptionNone reflection:nil error:&err];
    };
    setenv("NM_TILE_SHADERS", "0", 1);
    assert(!make() && err);
    unsetenv("NM_TILE_SHADERS");
    td.rasterSampleCount = 4;
    assert(!make() && err);
    td.rasterSampleCount = 1;
    auto tile = make();
    if (!tile) NSLog(@"tile: %@", err);
    assert(tile && !err && tile.threadgroupSizeMatchesTileSize && !tile.supportIndirectCommandBuffers);
    assert(tile.imageblockSampleLength &&
           [tile imageblockMemoryLengthForDimensions:MTLSizeMake(16, 16, 1)] == 256 * tile.imageblockSampleLength);
    auto sem = dispatch_semaphore_create(0);
    [dev newRenderPipelineStateWithTileDescriptor:td
                                          options:MTLPipelineOptionNone
                                completionHandler:^(id<MTLRenderPipelineState> obj, MTLRenderPipelineReflection *r,
                                                    NSError *e) {
                                    assert(!r && obj && !e && [obj.label isEqualToString:@"tile"]);
                                    dispatch_semaphore_signal(sem);
                                }];
    td.rasterSampleCount = 4;
    td.label = @"mutated";
    assert(dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)) == 0);
    auto tex = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                  width:64
                                                                 height:32
                                                              mipmapped:NO];
    tex.usage = MTLTextureUsageRenderTarget;
    tex.storageMode = MTLStorageModePrivate;
    auto rt = [dev newTextureWithDescriptor:tex];
    assert(rt);
    auto p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.tileWidth = 16;
    p.tileHeight = 16;
    p.imageblockSampleLength = tile.imageblockSampleLength;
    p.colorAttachments[0].texture = rt;
    p.colorAttachments[0].loadAction = MTLLoadActionClear;
    p.colorAttachments[0].storeAction = MTLStoreActionStore;
    auto dst = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    assert(dst);
    auto q = [dev newCommandQueue];
    assert(q);
    auto cb = [q commandBuffer];
    auto enc = [cb renderCommandEncoderWithDescriptor:p];
    assert(enc);
    assert(enc.tileWidth == 16 && enc.tileHeight == 16);
    [enc setRenderPipelineState:tile];
    [enc setTileBuffer:dst offset:0 atIndex:0];
    [enc dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) NSLog(@"tile cb %@", cb.error);
    assert(cb.status == MTLCommandBufferStatusCompleted && !cb.error);
    std::vector<uint32_t> words(1 << 18);
    uint32_t count = 0;
    assert(nm_v2_host_test_emit_last_batch_pm4(dev, words.data(), (uint32_t)words.size(), &count));
    unsigned cs = 0;
    for (unsigned i = 0; i < count;) {
        unsigned h = words[i], k = h >> 28, n = h & (k == 4 ? 127 : 16383);
        assert((k == 4 || k == 7) && i + 1 + n <= count);
        if (k == 7 && ((h >> 16) & 127) == 0x33) {
            assert(n == 4 && words[i + 2] == 4 && words[i + 3] == 2 && words[i + 4] == 1);
            cs++;
        }
        i += 1 + n;
    }
    printf("tile PM4 %u dwords %u dispatches\n", count, cs);
    assert(cs == 1);
    // The final action must not affect the temporary STORE at the split.
    for (bool deferred : {true, false}) {
        MTLRenderPassDescriptor *discard = [p copy];
        discard.colorAttachments[0].storeAction = deferred ? MTLStoreActionUnknown : MTLStoreActionDontCare;
        auto cmd = [q commandBuffer];
        auto e = [cmd renderCommandEncoderWithDescriptor:discard];
        assert(e);
        if (deferred) [e setColorStoreAction:MTLStoreActionDontCare atIndex:0];
        [e setRenderPipelineState:tile];
        [e setTileBuffer:dst offset:0 atIndex:0];
        [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
        [e endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        assert(!cmd.error && cmd.status == MTLCommandBufferStatusCompleted);
        printf("PASS tile discard deferred=%d\n", deferred);
    }

    // The same encoder must accept a normal draw after restarting its physical pass.
    auto drawlib = [dev newLibraryWithSource:@R"(
     #include <metal_stdlib>
     using namespace metal;
     vertex float4 vs(uint i [[vertex_id]]) {return float4(i==1?3:-1,i==2?3:-1,0,1);}
     fragment float4 fs() {return float4(1,0,0,1);}
    )" options:nil error:&err];
    assert(drawlib);
    auto pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [drawlib newFunctionWithName:@"vs"];
    pd.fragmentFunction = [drawlib newFunctionWithName:@"fs"];
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    auto graphics = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
    assert(graphics);
    cb = [q commandBuffer];
    enc = [cb renderCommandEncoderWithDescriptor:p];
    [enc setTileBuffer:dst offset:0 atIndex:0];
    [enc setRenderPipelineState:tile];
    [enc dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    [enc setRenderPipelineState:graphics];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    assert(!cb.error);
    assert(nm_v2_host_test_emit_last_batch_pm4(dev, words.data(), (uint32_t)words.size(), &count));
    unsigned compute = 0, draws = 0;
    for (unsigned i = 0; i < count;) {
        const unsigned h = words[i], k = h >> 28, n = h & (k == 4 ? 127 : 16383), op = (h >> 16) & 127;
        assert((k == 4 || k == 7) && i + 1 + n <= count);
        if (k == 7 && op == 0x33) ++compute;
        if (k == 7 && op == 0x38) {
            assert(compute == 1);
            ++draws;
        }
        i += 1 + n;
    }
    printf("tile resumed compute=%u draw=%u\n", compute, draws);
    assert(compute == 1 && draws > 0);
    cb = [q commandBuffer];
    enc = [cb renderCommandEncoderWithDescriptor:p];
    [enc setRenderPipelineState:graphics];
    [enc setScissorRect:MTLScissorRect{2, 3, 20, 15}];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc setTileBuffer:dst offset:0 atIndex:0];
    [enc setRenderPipelineState:tile];
    [enc dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
    [enc setRenderPipelineState:graphics];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    assert(!cb.error);
    assert(nm_v2_host_test_emit_last_batch_pm4(dev, words.data(), (uint32_t)words.size(), &count));
    std::string order;
    for (unsigned i = 0; i < count;) {
        const unsigned h = words[i], k = h >> 28, n = h & (k == 4 ? 127 : 16383), op = (h >> 16) & 127;
        assert((k == 4 || k == 7) && i + 1 + n <= count);
        if (k == 7 && op == 0x33) order += 'C';
        if (k == 7 && op == 0x38) order += 'D';
        i += 1 + n;
    }
    fprintf(stderr, "tile draw/dispatch order %s\n", order.c_str());
    assert(order == "DCD");
    for (unsigned i = 0; i < 5; ++i) {
        @autoreleasepool {
            auto fail = [q commandBuffer];
            p.imageblockSampleLength = i == 2 ? 1 : tile.imageblockSampleLength;
            auto e = [fail renderCommandEncoderWithDescriptor:p];
            assert(e);
            [e setRenderPipelineState:tile];
            if (i != 0) [e setTileBuffer:dst offset:0 atIndex:0];
            [e dispatchThreadsPerTile:MTLSizeMake(i == 1 ? 8 : 16, 16, i == 3 ? 2 : 1)];
            if (i == 4) [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
            [e endEncoding];
            [fail commit];
            [fail waitUntilCompleted];
            assert(fail.error && fail.status == MTLCommandBufferStatusError);
        }
    }
    printf("PASS tile PSO local stride=%lu\n", (unsigned long)tile.imageblockSampleLength);
    unsetenv("NM_TILE_SHADERS");
    nm_v2_host_test_set_chip_id(dev, prev);
}
#endif
