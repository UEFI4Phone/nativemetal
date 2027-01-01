// SPDX-License-Identifier: BSD-2-Clause-Patent
#if !defined(NM_V2_NO_AIR_COMPILER)
extern "C" id<MTLBuffer> nm_test_cells(id e);
static void test_baldur_tile_chain() {
    // No per-feature overrides. The mock transport must identify as A840
    // before the Rust plan is created, just like the actual board.
    setenv("NM_HOST_R22_A840", "1", 1);
    auto adreno = nm_v2_create_host_test_device();
    unsetenv("NM_HOST_R22_A840");
    assert(adreno);
    nm_v2_host_test_set_chip_id(adreno, 0x44050a01u);
    auto apple = MTLCreateSystemDefaultDevice();
    assert(apple);
    const bool orderOn = !getenv("NM_RASTER_ORDER") || strcmp(getenv("NM_RASTER_ORDER"), "0");
    auto src = [NSString stringWithContentsOfFile:[nmv2_repository_folder(@"objc/NativeAdrenoMetalV2/tests")
                                                      stringByAppendingPathComponent:@"nmv2_tile_chain_test.metal"]
                                         encoding:NSUTF8StringEncoding
                                            error:nil];
    assert(src);
    src = [src stringByAppendingString:@R"MSL(
        vertex float4 chain_vertex(uint i [[vertex_id]]) {return float4(i==1?3:-1,i==2?3:-1,0,1);}
        struct ChainOut { half4 color [[color(0)]]; Cell cell [[imageblock_data]]; };
        fragment ChainOut chain_first(float4 p [[position]]) { return {half4(1),{uint(p.x)+1000u*uint(p.y)}}; }
        fragment ChainOut chain_next(Cell old [[imageblock_data]]) {return {half4(0,1,0,1),{old.word+1u}};}
    )MSL"];
    for (id<MTLDevice> dev in @[ apple, adreno ]) @autoreleasepool {
            NSError *err = nil;
            auto lib = [dev newLibraryWithSource:src options:nil error:&err];
            if (!lib) NSLog(@"chain MSL %@", err);
            assert(lib);
            auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
            pass.tileWidth = 16;
            pass.tileHeight = 16;
            auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                         width:64
                                                                        height:32
                                                                     mipmapped:NO];
            td.usage = MTLTextureUsageRenderTarget;
            td.storageMode = MTLStorageModeMemoryless;
            auto att = pass.colorAttachments[0];
            att.texture = [dev newTextureWithDescriptor:td];
            assert(att.texture);
            att.loadAction = MTLLoadActionDontCare;
            att.storeAction = MTLStoreActionDontCare;
            auto rp = [MTLRenderPipelineDescriptor new];
            rp.vertexFunction = [lib newFunctionWithName:@"chain_vertex"];
            rp.colorAttachments[0].pixelFormat = td.pixelFormat;
            auto build = [&](NSString *name) {
                rp.fragmentFunction = [lib newFunctionWithName:name];
                NSError *why = nil;
                auto fs = [dev newRenderPipelineStateWithDescriptor:rp error:&why];
                if (!fs) NSLog(@"%@ -> %@", name, why);
                assert(fs && !why && fs.imageblockSampleLength);
                return fs;
            };
            auto first = build(@"chain_first"), update = build(@"chain_next");
            auto t = [MTLTileRenderPipelineDescriptor new];
            t.rasterSampleCount = 1;
            t.threadgroupSizeMatchesTileSize = YES;
            t.tileFunction = [lib newFunctionWithName:@"consume"];
            t.colorAttachments[0].pixelFormat = td.pixelFormat;
            auto cs = [dev newRenderPipelineStateWithTileDescriptor:t
                                                            options:MTLPipelineOptionNone
                                                         reflection:nil
                                                              error:&err];
            if (!cs) NSLog(@"cs %@", err);
            assert(cs && !err);
            pass.imageblockSampleLength =
                MAX(cs.imageblockSampleLength, MAX(first.imageblockSampleLength, update.imageblockSampleLength));
            auto q = [dev newCommandQueue];
            auto cb = [q commandBuffer];
            auto enc = [cb renderCommandEncoderWithDescriptor:pass];
            assert(enc);
            auto draw = [&](id<MTLRenderPipelineState> pipe) {
                [enc setRenderPipelineState:pipe];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            };
            if (dev == adreno) [enc setColorStoreAction:MTLStoreActionStore atIndex:0];
            draw(first);
            id<MTLBuffer> lease = nil;
            if (dev == adreno) {
                lease = nm_test_cells(enc);
                assert(lease && lease.length >= 16 + 64 * 32 * 4 && lease.gpuAddress);
                auto head = (const uint32_t *)lease.contents;
                assert(head[0] == 64 && head[1] == 32 && head[2] == 64 && !head[3]);
            }
            draw(update);
            id<MTLBuffer> dst[3];
            for (unsigned k = 0; k < 3; ++k) {
                if (k == 2) draw(update);
                dst[k] = [dev newBufferWithLength:64 * 32 * 4 options:MTLResourceStorageModeShared];
                assert(dst[k]);
                memset(dst[k].contents, 0xff, dst[k].length);
                [enc setRenderPipelineState:cs];
                [enc setTileBuffer:dst[k] offset:0 atIndex:0];
                [enc dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
                if (dev == adreno) assert(lease == nm_test_cells(enc));
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) NSLog(@"chain failure %@", cb.error);
            assert(!cb.error && cb.status == MTLCommandBufferStatusCompleted);
            if (dev == apple) {
                for (unsigned k = 0; k < 3; k++)
                    for (unsigned i = 0; i < 2048; i++) {
                        unsigned got = ((unsigned *)dst[k].contents)[i];
                        unsigned want = i % 64 + 1000 * (i / 64) + (k == 2 ? 4 : k + 1);
                        if (got != want) fprintf(stderr, "tile %u i=%u got %u want %u\n", k, i, got, want);
                        assert(got == want);
                    }
                puts("PASS Apple memoryless explicit F->F->C->C->F->C 6144 values");
                continue;
            }
            std::vector<uint8_t> buf(1 << 20);
            size_t len = 0;
            uint64_t gen = 0;
            assert(nm_v2_host_test_copy_last_frozen_batch(nm_v2_host_test_raw_device(dev), buf.data(), buf.size(), &len,
                                                          &gen) == NM_V2_OK);
            auto *hdr = (const NmCommandBatchHeader *)buf.data();
            auto *cmds = (const NmCommandRecord *)(buf.data() + hdr->commands_offset);
            unsigned passes = 0, barriers = 0, ordered = 0;
            unsigned boundF = 0, boundC = 0;
            auto rel = (const NmRelocEntry *)(buf.data() + hdr->relocs_offset);
            for (unsigned i = 0; i < hdr->command_count; i++) {
                auto &r = cmds[i];
                bool csCmd = r.opcode == NM_CMD_SET_COMPUTE_BINDLESS;
                if (!csCmd && r.opcode != NM_CMD_SET_GRAPHICS_BINDLESS) continue;
                uint64_t left = 0;
                auto slot =
                    (const uint32_t *)nm_v2_host_test_transient_ptr(dev, r.inline_args[1] + 30 * 64, nullptr, &left);
                bool same = slot && left >= 64 && (slot[0] | (uint64_t(slot[1] & 0x1ffff) << 32)) == lease.gpuAddress;
                unsigned access = 0;
                for (unsigned k = 0; k < hdr->reloc_count; ++k)
                    if (rel[k].command_index == i && rel[k].expected_va == lease.gpuAddress)
                        access |= rel[k].access_flags;
                fprintf(stderr, "cell binding %u %c set=%llu same=%d access=%u flags=%u\n", i, csCmd ? 'C' : 'G',
                        r.inline_args[0], same, access, r.flags);
                if (same) {
                    assert(access == 3 && r.inline_args[0] == (csCmd ? 0u : 1u));
                    if (csCmd)
                        ++boundC;
                    else
                        ++boundF;
                }
            }
            fprintf(stderr, "slot30 FS=%u CS=%u\n", boundF, boundC);
            assert(boundF == 3 && boundC == 3);
            for (unsigned i = 0; i < hdr->command_count; i++) {
                auto &r = cmds[i];
                if (r.opcode == NM_CMD_BARRIER) ++barriers;
                if (r.opcode != NM_CMD_BEGIN_PASS) continue;
                const size_t off = hdr->payload_offset + r.payload_offset;
                NmRenderPassBeginPayload pl{};
                assert(r.payload_bytes >= sizeof(pl) && off + sizeof(pl) <= len);
                memcpy(&pl, buf.data() + off, sizeof(pl));
                bool rog = (r.inline_args[2] & NM_BEGIN_PASS_FLAG_RASTER_ORDER_FEEDBACK) != 0;
                fprintf(stderr, "pass %u load=%u store=%u ordered=%u\n", passes, pl.colors[0].load_action,
                        pl.colors[0].store_action, rog);
                assert(pl.colors[0].load_action == (passes ? NM_LOAD_ACTION_LOAD : NM_LOAD_ACTION_CLEAR));
                assert(pl.colors[0].store_action == (passes == 4 ? NM_STORE_ACTION_DONT_CARE : NM_STORE_ACTION_STORE));
                assert(rog == (orderOn && (passes == 0 || passes == 1 || passes == 3)));
                ordered += rog;
                ++passes;
            }
            NmPm4EmitConfig cfg{};
            cfg.chip_id = 0x44050a01u;
            NmPm4SegmentedResult out{};
            assert(nm_pm4_a740_emit_batch_inprocess(buf.data(), len, gen, &cfg, &out) == NM_EMIT_OK);
            std::string sequence;
            unsigned mode = ~0u;
            for (unsigned i = 0; i < out.word_count;) {
                unsigned h = out.words[i], tag = h >> 28, n = h & (tag == 4 ? 127u : 16383u), reg = (h >> 8) & 0x3ffffu;
                assert((tag == 4 || tag == 7) && i + n < out.word_count);
                if (tag == 4 && reg <= 0x8230 && reg + n > 0x8230) mode = (out.words[i + 1 + 0x8230 - reg] >> 3) & 3u;
                if (tag == 7 && ((h >> 16) & 127u) == 0x38) {
                    sequence += 'D';
                    assert(mode == (orderOn ? 1u : 0u));
                }
                if (tag == 7 && ((h >> 16) & 127u) == 0x33) {
                    sequence += 'C';
                    assert(n == 4 && out.words[i + 2] == 4 && out.words[i + 3] == 2 && out.words[i + 4] == 1);
                }
                i += 1 + n;
            }
            nm_pm4_a740_result_free(&out);
            fprintf(stderr, "A840 chain %s passes=%u ordered=%u barriers=%u\n", sequence.c_str(), passes, ordered,
                    barriers);
            assert(sequence == "DDCCDC" && passes == 5 && ordered == (orderOn ? 3u : 0u) && barriers >= 4);
            for (unsigned trial = 0; trial < 5; ++trial) @autoreleasepool {
                    auto fail = [q commandBuffer];
                    auto bad = [fail renderCommandEncoderWithDescriptor:pass];
                    assert(bad);
                    if (trial == 3) {
                        [bad setRenderPipelineState:cs];
                        [bad setTileBuffer:dst[0] offset:0 atIndex:30];
                    } else {
                        [bad setRenderPipelineState:trial == 0 ? update : first];
                        if (trial == 1) [bad setFragmentBuffer:dst[0] offset:0 atIndex:30];
                        [bad drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:trial == 2 ? 6 : 3];
                        if (trial == 4) [bad setColorStoreAction:MTLStoreActionStoreAndMultisampleResolve atIndex:0];
                    }
                    [bad endEncoding];
                    [fail commit];
                    [fail waitUntilCompleted];
                    assert(fail.error && fail.status == MTLCommandBufferStatusError);
                }
            // A new logical pass never inherits the previous pass's storage.
            auto cb2 = [q commandBuffer];
            auto second = [cb2 renderCommandEncoderWithDescriptor:pass];
            assert(second);
            [second setRenderPipelineState:first];
            [second drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            auto fresh = nm_test_cells(second);
            assert(fresh && fresh != lease && fresh.gpuAddress != lease.gpuAddress);
            [second endEncoding];
            [cb2 commit];
            [cb2 waitUntilCompleted];
            assert(!cb2.error);
            puts("PASS cell lease isolation, no producer, reserved FS/CS slots, overlap and illegal resolve");
        }
}
#endif
