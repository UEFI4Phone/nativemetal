// SPDX-License-Identifier: BSD-2-Clause-Patent
#if !defined(NM_V2_NO_AIR_COMPILER)
static void test_baldur_raster_order() {
    setenv("NM_HOST_R22_A840", "1", 1);
    id<MTLDevice> dev = nm_v2_create_host_test_device();
    unsetenv("NM_HOST_R22_A840");
    assert(dev);
    const auto prev = nm_v2_host_test_set_chip_id(dev, 0x44050a01u);
    NSError *err = nil;
    auto lib = [dev newLibraryWithSource:@R"MSL(
        #include <metal_stdlib>
        using namespace metal;
        struct V {float4 p [[position]]; uint d [[flat]];};
        vertex V order_vertex(uint i [[vertex_id]]) {
            uint j=i%3;return {float4(j==1?3:-1,j==2?3:-1,0,1),16u<<(i/3)};
        }
        fragment float4 order_plain() {return float4(0,0,1,1);}
        struct Out { float4 c [[color(0),raster_order_group(1)]]; };
        fragment Out rasterOrdered() {return {float4(1,0,0,1)};}
        fragment Out order_fetch(V v [[stage_in]],float4 old [[color(0),raster_order_group(1)]]) {
            return {float4(old.x*0.5f+float(v.d)/255.0f,0,0,1)};
        }
        fragment float4 order_buffer(device uint *v [[buffer(0),raster_order_group(3)]]) { v[0]++; return float4(v[0]); }
        fragment float4 order_texture(texture2d<float,access::read_write> t [[texture(0),raster_order_group(2)]], float4 p [[position]]) {
          uint2 c=uint2(p.xy);float4 v=t.read(c);t.write(v+0.1,c);return v;
        }
    )MSL" options:nil error:&err];
    if (!lib) NSLog(@"%@", err);
    assert(lib);
    auto d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = [lib newFunctionWithName:@"order_vertex"];
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    auto q = [dev newCommandQueue];
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                 width:64
                                                                height:64
                                                             mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModePrivate;
    auto rt = [dev newTextureWithDescriptor:td];
    assert(rt);
    auto make = [&](NSString *name) {
        d.fragmentFunction = [lib newFunctionWithName:name];
        assert(d.fragmentFunction);
        NSError *why = nil;
        auto pso = [dev newRenderPipelineStateWithDescriptor:d error:&why];
        if (!pso) NSLog(@"%@ -> %@", name, why);
        assert(pso && !why);
        return pso;
    };
    auto draw = [&](NSString *name, bool ordered) {
        auto pipe = make(name);
        assert(pipe);
        auto cb = [q commandBuffer];
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = rt;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        if (d.depthAttachmentPixelFormat != MTLPixelFormatInvalid) {
            auto z = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:d.depthAttachmentPixelFormat
                                                                        width:64
                                                                       height:64
                                                                    mipmapped:NO];
            z.usage = MTLTextureUsageRenderTarget;
            z.storageMode = MTLStorageModeMemoryless;
            pass.depthAttachment.texture = [dev newTextureWithDescriptor:z];
            assert(pass.depthAttachment.texture);
            pass.depthAttachment.loadAction = MTLLoadActionClear;
            pass.depthAttachment.storeAction = MTLStoreActionStore;
        }
        auto e = [cb renderCommandEncoderWithDescriptor:pass];
        assert(e);
        [e setRenderPipelineState:pipe];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:6 vertexCount:3];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) NSLog(@"%@", cb.error);
        assert(!cb.error);
        std::vector<uint8_t> buf(1 << 20);
        size_t len = 0;
        uint64_t gen = 0;
        assert(nm_v2_host_test_copy_last_frozen_batch(nm_v2_host_test_raw_device(dev), buf.data(), buf.size(), &len,
                                                      &gen) == NM_V2_OK);
        auto *hdr = (const NmCommandBatchHeader *)buf.data();
        auto *cmds = (const NmCommandRecord *)(buf.data() + hdr->commands_offset);
        unsigned passes = 0;
        for (unsigned i = 0; i < hdr->command_count; i++)
            if (cmds[i].opcode == NM_CMD_BEGIN_PASS) {
                ++passes;
                fprintf(stderr, "ROG %s flag=%llu\n", name.UTF8String, (unsigned long long)cmds[i].inline_args[2]);
                assert(bool(cmds[i].inline_args[2] & NM_BEGIN_PASS_FLAG_RASTER_ORDER_FEEDBACK) == ordered);
            }
        assert(passes == 1);
        unsigned bound = 0;
        for (unsigned i = 0; i < hdr->command_count; i++)
            if (cmds[i].opcode == NM_CMD_BIND_RENDER_PIPELINE) {
                ++bound;
                NmRenderPipelinePayload pl{};
                size_t off = size_t(hdr->payload_offset) + cmds[i].payload_offset;
                assert(cmds[i].payload_bytes >= sizeof pl && off + sizeof pl <= len);
                memcpy(&pl, buf.data() + off, sizeof pl);
                assert(bool(pl.fs_flags & (1u << 29)) == ordered);
                // Ordered output alone must not invent a texture read.
                assert(((pl.fs_flags >> 8) & 0xffu) == ([name isEqualToString:@"order_fetch"] ? 1u : 0u));
            }
        assert(bound >= 1);
        NmPm4EmitConfig cfg{};
        cfg.chip_id = 0x44050a01;
        NmPm4SegmentedResult out{};
        assert(nm_pm4_a740_emit_batch_inprocess(buf.data(), len, gen, &cfg, &out) == NM_EMIT_OK);
        unsigned draws = 0, mode = ~0u;
        for (unsigned i = 0; i < out.word_count;) {
            unsigned h = out.words[i], k = h >> 28, n = h & (k == 4 ? 127u : 16383u);
            assert((k == 4 || k == 7) && i + n < out.word_count);
            unsigned reg = (h >> 8) & 0x3ffffu;
            if (k == 4 && reg <= 0x8230 && reg + n > 0x8230) mode = (out.words[i + 1 + 0x8230 - reg] >> 3) & 3u;
            if (k == 7 && ((h >> 16) & 127u) == 0x38) {
                fprintf(stderr, "ROG %s draw %u primitive mode %u\n", name.UTF8String, ++draws, mode);
                assert(mode == (ordered ? 1u : 0u));
            }
            i += n + 1;
        }
        nm_pm4_a740_result_free(&out);
        if (ordered) assert(draws >= 2);
    };
    unsetenv("NM_RASTER_ORDER");
    draw(@"order_plain", false);
    draw(@"rasterOrdered", true);  // production default (no opt-in)
    draw(@"order_fetch", true);
    setenv("NM_RASTER_ORDER", "0", 1);
    draw(@"rasterOrdered", false);
    setenv("NM_RASTER_ORDER", "1", 1);
    draw(@"order_plain", false);
    draw(@"rasterOrdered", true);
    draw(@"order_fetch", true);
    draw(@"rasterOrdered", true);  // warm PSO still carries the flag
    auto ordinary = [&](NSString *name) {
        auto ps = make(name);
        assert(ps);
        Ivar iv = class_getInstanceVariable(object_getClass(ps), "_descTemplate");
        assert(iv);
        const auto *tpl =
            (const NmV2RenderPipelineDesc *)((const uint8_t *)(__bridge const void *)ps + ivar_getOffset(iv));
        assert(!(tpl->fs_flags & (1u << 29)));
    };
    ordinary(@"order_buffer");
    ordinary(@"order_texture");
    d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    ordinary(@"order_buffer");
    ordinary(@"order_texture");
    draw(@"rasterOrdered", false);
    d.depthAttachmentPixelFormat = MTLPixelFormatInvalid;
    draw(@"rasterOrdered", true);
    d.rasterSampleCount = 4;
    ordinary(@"rasterOrdered");
    d.rasterSampleCount = 1;
    d.colorAttachments[1].pixelFormat = MTLPixelFormatBGRA8Unorm;
    ordinary(@"rasterOrdered");
    d.colorAttachments[1].pixelFormat = MTLPixelFormatInvalid;
    setenv("NM_RASTER_ORDER", "0", 1);
    draw(@"rasterOrdered", false);  // return to a cached unflagged pipeline
    unsetenv("NM_RASTER_ORDER");
    draw(@"rasterOrdered", true);
    nm_v2_host_test_set_chip_id(dev, prev);
    puts("PASS raster_order color path, two overlapping draws, depth/MRT/MSAA/texture/buffer fallback");
}
#endif
