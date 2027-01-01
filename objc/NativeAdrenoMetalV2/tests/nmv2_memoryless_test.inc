// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "pm4_a740/BaldurPassShadow.h"
extern "C" uint64_t nm_v2_host_memoryless_slot(id<MTLCommandBuffer>, unsigned, uint64_t *);

static void test_baldur_memoryless(id<MTLDevice> dev) {
    auto prev = nm_v2_host_test_set_chip_id(dev, 0x44050a01);
    auto q = [dev newCommandQueue];
    assert(q);
    auto make = [&](MTLPixelFormat fmt, NSUInteger w = 256) {
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:256 mipmapped:NO];
        d.usage = MTLTextureUsageRenderTarget;
        d.storageMode = MTLStorageModeMemoryless;
        return [dev newTextureWithDescriptor:d];
    };
    setenv("NM_MEMORYLESS", "0", 1);
    constexpr unsigned passes = 8;
    uint64_t eagerBytes = 0;
    NSMutableArray *eager = [NSMutableArray array];
    for (unsigned i = 0; i < passes; i++) {
        auto t = make(MTLPixelFormatBGRA8Unorm);
        assert(t && t.allocatedSize);
        eagerBytes += t.allocatedSize;
        [eager addObject:t];
    }
    unsetenv("NM_MEMORYLESS");
    auto depth = make(MTLPixelFormatDepth32Float);
    assert(depth && depth.allocatedSize == 0);
    auto cb = [q commandBuffer];
    uint64_t bytes = 0, token = 0;
    assert(!nm_v2_host_memoryless_slot(cb, 0, &bytes));
    NSMutableArray *logical = [NSMutableArray array];
    for (unsigned i = 0; i < passes; ++i) @autoreleasepool {
            auto t = make(MTLPixelFormatBGRA8Unorm);
            assert(t && !t.allocatedSize && t.storageMode == MTLStorageModeMemoryless);
            [logical addObject:t];
            auto d = [MTLRenderPassDescriptor renderPassDescriptor];
            auto color = d.colorAttachments[0];
            color.texture = t;
            color.loadAction = i ? MTLLoadActionDontCare : MTLLoadActionClear;
            color.clearColor = MTLClearColorMake(1, 0, 0, 1);
            color.storeAction = i ? MTLStoreActionDontCare : MTLStoreActionUnknown;
            d.depthAttachment.texture = depth;
            d.depthAttachment.loadAction = MTLLoadActionDontCare;
            d.depthAttachment.storeAction = MTLStoreActionDontCare;
            auto enc = [cb renderCommandEncoderWithDescriptor:d];
            assert(enc);
            if (!i) [enc setColorStoreAction:MTLStoreActionDontCare atIndex:0];
            [enc endEncoding];
            assert(color.texture == t && color.loadAction == (i ? MTLLoadActionDontCare : MTLLoadActionClear));
            assert(d.depthAttachment.texture == depth && d.depthAttachment.loadAction == MTLLoadActionDontCare);
            uint64_t lease = nm_v2_host_memoryless_slot(cb, 0, &bytes);
            assert(bytes > 0 && lease && (!i || token == lease));
            token = lease;
            assert(!t.allocatedSize);
        }
    assert(bytes < eagerBytes);
    printf("Memoryless: %u live color targets, eager %lu bytes; lazy %llu backing bytes; per-CB token %llu\n", passes,
           (unsigned long)(eagerBytes), (unsigned long long)bytes, (unsigned long long)token);
    auto other = [q commandBuffer];
    auto d = [MTLRenderPassDescriptor renderPassDescriptor];
    d.colorAttachments[0].texture = logical[0];
    d.colorAttachments[1].texture = logical[1];
    for (unsigned i = 0; i < 2; ++i) {
        d.colorAttachments[i].loadAction = MTLLoadActionClear;
        d.colorAttachments[i].storeAction = MTLStoreActionDontCare;
    }
    auto e = [other renderCommandEncoderWithDescriptor:d];
    assert(e);
    [e endEncoding];
    const auto x = nm_v2_host_memoryless_slot(other, 0, nullptr), y = nm_v2_host_memoryless_slot(other, 1, nullptr);
    assert(x && y && x != y && x != token && y != token);
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted && !cb.error);
    assert(!nm_v2_host_memoryless_slot(cb, 0, nullptr) && !nm_v2_host_memoryless_slot(cb, 8, nullptr));
    assert(nm_v2_host_memoryless_slot(other, 0, nullptr) == x);
    std::vector<uint8_t> b(262144);
    size_t len = 0;
    uint64_t generation = 0;
    assert(nm_v2_host_test_copy_last_frozen_batch(nm_v2_host_test_raw_device(dev), b.data(), b.size(), &len,
                                                  &generation) == NM_V2_OK);
    auto h = (const NmCommandBatchHeader *)b.data();
    assert(len >= sizeof(*h));
    auto cmds = (const NmCommandRecord *)(b.data() + h->commands_offset);
    unsigned seen = 0;
    for (unsigned i = 0; i < h->command_count; i++)
        if (cmds[i].opcode == NM_CMD_BEGIN_PASS) {
            const uint64_t off = uint64_t(h->payload_offset) + cmds[i].payload_offset;
            assert(off + sizeof(NmRenderPassBeginPayload) <= len);
            NmRenderPassBeginPayload rp{};
            memcpy(&rp, b.data() + off, sizeof rp);
            assert(rp.has_depth_stencil && rp.color_count == 1);
            assert(rp.depth_stencil.load_action == NM_LOAD_ACTION_CLEAR &&
                   rp.depth_stencil.store_action == NM_STORE_ACTION_DONT_CARE);
            assert(!rp.depth_stencil.clear_value[0]);
            assert(rp.colors[0].load_action == NM_LOAD_ACTION_CLEAR &&
                   rp.colors[0].store_action == NM_STORE_ACTION_DONT_CARE);
            if (seen)
                for (auto c : rp.colors[0].clear_value) assert(!c);
            else
                assert(rp.colors[0].clear_value[0]);
            ++seen;
        }
    assert(seen == passes);
    std::vector<uint32_t> words(1 << 18);
    uint32_t wc = 0;
    assert(nm_v2_host_test_emit_last_batch_pm4(dev, words.data(), words.size(), &wc) && wc);
    [other commit];
    [other waitUntilCompleted];
    assert(!other.error);
    auto dup = [q commandBuffer];
    d.colorAttachments[1].texture = d.colorAttachments[0].texture;
    assert(![dup renderCommandEncoderWithDescriptor:d]);
    [dup commit];
    [dup waitUntilCompleted];
    assert(dup.error);
#if !defined(NM_V2_NO_AIR_COMPILER)
    {
        NSError *err = nil;
        NSString *msl = @R"(
          #include <metal_stdlib>
          using namespace metal;
          vertex float4 ml_vs(uint i [[vertex_id]], constant float &z [[buffer(0)]]) {
              return float4(i==1?3:-1,i==2?3:-1,z,1);
          }
          fragment float4 ml_fs(constant uint &n [[buffer(0)]]) {
              return n ? float4(0,1,0,1) : float4(1,0,0,1);
          }
        )";
        auto lib = [dev newLibraryWithSource:msl options:nil error:&err];
        assert(lib && !err);
        auto pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"ml_vs"];
        pd.fragmentFunction = [lib newFunctionWithName:@"ml_fs"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        auto ps = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
        assert(ps && !err);
        auto dd = [MTLDepthStencilDescriptor new];
        dd.depthWriteEnabled = YES;
        dd.depthCompareFunction = MTLCompareFunctionLess;
        auto ds = [dev newDepthStencilStateWithDescriptor:dd];
        assert(ds);
        auto draw = [q commandBuffer];
        auto persistent = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                             width:256
                                                                            height:256
                                                                         mipmapped:NO];
        persistent.usage = MTLTextureUsageRenderTarget;
        persistent.storageMode = MTLStorageModeShared;
        auto rt = [dev newTextureWithDescriptor:persistent];
        assert(rt);
        for (unsigned i = 0; i < 2; ++i) {
            auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = rt;
            rp.colorAttachments[0].loadAction = i ? MTLLoadActionLoad : MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            rp.depthAttachment.texture = depth;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.clearDepth = 1.0;
            rp.depthAttachment.storeAction = MTLStoreActionDontCare;
            auto enc = [draw renderCommandEncoderWithDescriptor:rp];
            assert(enc);
            [enc setRenderPipelineState:ps];
            [enc setDepthStencilState:ds];
            if (i) [enc setScissorRect:MTLScissorRect{128, 0, 128, 256}];
            float z = i ? 0.75f : 0.25f;
            [enc setVertexBytes:&z length:sizeof z atIndex:0];
            [enc setFragmentBytes:&i length:sizeof i atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc endEncoding];
        }
        [draw commit];
        [draw waitUntilCompleted];
        assert(!draw.error);
        assert(nm_v2_host_test_emit_last_batch_pm4(dev, words.data(), words.size(), &wc) && wc);
        NmShadowStats stats{};
        NmShadowPass rows[NM_SHADOW_ROWS]{};
        assert(nm_pm4_a840_shadow_snapshot(&stats, rows, NM_SHADOW_ROWS) && stats.copied);
        unsigned depthLoad = 0, depthStore = 0, depthClear = 0;
        unsigned draws = 0;
        for (unsigned i = 0; i < wc;) {
            const unsigned h = words[i], tag = h >> 28, n = h & (tag == 4 ? 127u : 16383u);
            assert((tag == 4 || tag == 7) && i + 1 + n <= wc);
            if (tag == 4) {
                unsigned reg = (h >> 8) & 0x3ffffu;
                for (unsigned k = 0; k < n; k++)
                    if (reg + k == REG_A6XX_RB_RESOLVE_OPERATION) {
                        unsigned op = words[i + 1 + k];
                        if ((op & A6XX_RB_RESOLVE_OPERATION_BUFFER_ID__MASK) ==
                            (8u << A6XX_RB_RESOLVE_OPERATION_BUFFER_ID__SHIFT)) {
                            unsigned type = op & A6XX_RB_RESOLVE_OPERATION_TYPE__MASK;
                            depthLoad += type == BLIT_EVENT_LOAD;
                            depthStore += type == BLIT_EVENT_STORE;
                            depthClear += type == BLIT_EVENT_CLEAR;
                        }
                    }
            }
            if (tag == 7 && ((h >> 16) & 127) == 0x38) ++draws;
            i += 1 + n;
        }
        for (unsigned j = stats.copied > 2 ? stats.copied - 2 : 0; j < stats.copied; j++) {
            auto &r = rows[j];
            if (r.width != 256 || r.height != 256 || r.active != 257) continue;
            auto bytes = [&](unsigned mask) { return 256u * 256u * 4u * unsigned(__builtin_popcount(mask)); };
            printf("PASS path=%s tiles=%u active=%u logical-load=%u store=%u clear=%u depth-load=%u depth-store=%u\n",
                   r.tiles ? "GMEM" : "SYSMEM", r.tiles, r.active_tiles, bytes(r.load), bytes(r.store), bytes(r.clear),
                   bytes(r.load & 256u), bytes(r.store & 256u));
            assert(bytes(r.load) + bytes(r.store) == r.logical_bytes);
        }
        printf("D32 PM4 load=%u store=%u clear=%u\n", depthLoad, depthStore, depthClear);
        assert(draws >= 2);
        printf("PASS memoryless depth + persistent color: %u PM4 draws\n", draws);
    }
#endif
    // A Store must succeed without writing the attachment back. Validate
    // the frozen plan, not just the result of encoder creation.
    for (bool ds : {false, true})
        for (unsigned trial = 0; trial < 5; ++trial) @autoreleasepool {
                auto target = [q commandBuffer];
                auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
                MTLRenderPassAttachmentDescriptor *a =
                    ds ? (MTLRenderPassAttachmentDescriptor *)rp.depthAttachment : rp.colorAttachments[0];
                a.texture = ds ? depth : logical[0];
                a.loadAction = trial == 0 ? MTLLoadActionLoad : MTLLoadActionClear;
                const MTLStoreAction requested = trial == 1   ? MTLStoreActionStore
                                                 : trial == 3 ? MTLStoreActionMultisampleResolve
                                                              : MTLStoreActionDontCare;
                a.storeAction = requested;
                auto enc = [target renderCommandEncoderWithDescriptor:rp];
                if (trial == 3)
                    assert(!enc);
                else {
                    assert(enc);
                    if (trial == 2 || trial == 4) {
                        const auto action = trial == 2 ? MTLStoreActionStore : MTLStoreActionStoreAndMultisampleResolve;
                        if (ds)
                            [enc setDepthStoreAction:action];
                        else
                            [enc setColorStoreAction:action atIndex:0];
                    }
                    [enc endEncoding];
                }
                [target commit];
                [target waitUntilCompleted];
                assert(a.storeAction == requested);
                assert(a.loadAction == (trial == 0 ? MTLLoadActionLoad : MTLLoadActionClear));
                if (trial == 3 || trial == 4) {
                    assert(target.error && target.status == MTLCommandBufferStatusError);
                    continue;
                }
                assert(!target.error && target.status == MTLCommandBufferStatusCompleted);
                assert(nm_v2_host_test_copy_last_frozen_batch(nm_v2_host_test_raw_device(dev), b.data(), b.size(), &len,
                                                              &generation) == NM_V2_OK);
                unsigned checked = 0;
                for (unsigned i = 0; i < h->command_count; i++)
                    if (cmds[i].opcode == NM_CMD_BEGIN_PASS) {
                        const size_t off = size_t(h->payload_offset) + cmds[i].payload_offset;
                        NmRenderPassBeginPayload payload{};
                        assert(off + sizeof(payload) <= len);
                        memcpy(&payload, b.data() + off, sizeof(payload));
                        assert(ds ? payload.has_depth_stencil : payload.color_count == 1);
                        const auto &lease = ds ? payload.depth_stencil : payload.colors[0];
                        assert(lease.store_action == NM_STORE_ACTION_DONT_CARE);
                        if (trial == 0) {
                            assert(lease.load_action == NM_LOAD_ACTION_CLEAR);
                            for (auto word : lease.clear_value) assert(!word);
                        }
                        ++checked;
                    }
                assert(checked == 1);
            }
    unsetenv("NM_MEMORYLESS");
    nm_v2_host_test_set_chip_id(dev, prev);
    printf("PASS memorylessDescriptor: %u PM4 words, lease reuse, MRT and CB isolation, 4 Store-to-discard plans, 2 "
           "Load-to-fresh plans, 4 rejected resolves\n",
           wc);
}
