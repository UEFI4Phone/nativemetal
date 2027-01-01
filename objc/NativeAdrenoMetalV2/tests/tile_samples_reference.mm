// SPDX-License-Identifier: BSD-2-Clause-Patent
// Apple pixel oracle. The A840 transport checks the command stream only.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cassert>
static int run_tile_samples(id<MTLDevice> dev, bool mock) {
    @autoreleasepool {
        auto src = @R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Cell {uint word [[raster_order_group(0)]];};
struct Out {Cell c [[imageblock_data]];};
vertex float4 tri(uint i [[vertex_id]]) {return float4(i==1?3:-1,i==2?3:-1,0,1);}
fragment Out seed(float4 p [[position]], uint s [[sample_id]]) {
    return {{(uint(p.x)+32u*uint(p.y))*4+s}};
}
fragment Out update(Cell c [[imageblock_data]], uint s [[sample_id]]) {
    return {{c.word+100u+s}};
}
kernel void inspect(imageblock<Cell,imageblock_layout_explicit> b,ushort2 t [[thread_position_in_threadgroup]],
    uint2 g [[threadgroup_position_in_grid]],device uint *dst [[buffer(0)]]) {
    uint n=((g.y*16+t.y)*32+g.x*16+t.x)*4;
    for(ushort s=0;s<4;++s) {
        dst[n+s]=b.data(t,s,imageblock_data_rate::sample)->word;
        b.data(t,s,imageblock_data_rate::sample)->word+=10000;
    }
}
)MSL";
        NSError *err = nil;
        auto lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            NSLog(@"%@", err);
            return 1;
        }
        auto rp = [MTLRenderPipelineDescriptor new];
        rp.vertexFunction = [lib newFunctionWithName:@"tri"];
        rp.fragmentFunction = [lib newFunctionWithName:@"seed"];
        rp.rasterSampleCount = 4;
        rp.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        for (unsigned i = 1; i < 4; i++) rp.colorAttachments[i].pixelFormat = MTLPixelFormatBGRA8Unorm;
        auto first = [dev newRenderPipelineStateWithDescriptor:rp error:&err];
        if (!first) {
            NSLog(@"%@", err);
            return 2;
        }
        rp.fragmentFunction = [lib newFunctionWithName:@"update"];
        auto update = [dev newRenderPipelineStateWithDescriptor:rp error:&err];
        if (!update) {
            NSLog(@"%@", err);
            return 6;
        }
        auto td = [MTLTileRenderPipelineDescriptor new];
        td.tileFunction = [lib newFunctionWithName:@"inspect"];
        td.rasterSampleCount = 4;
        td.threadgroupSizeMatchesTileSize = YES;
        td.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        for (unsigned i = 1; i < 4; i++) td.colorAttachments[i].pixelFormat = MTLPixelFormatBGRA8Unorm;
        auto cs = [dev newRenderPipelineStateWithTileDescriptor:td
                                                        options:MTLPipelineOptionNone
                                                     reflection:nil
                                                          error:&err];
        if (!cs) {
            NSLog(@"%@", err);
            return 3;
        }
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.tileWidth = 16;
        pass.tileHeight = 16;
        pass.imageblockSampleLength =
            MAX(cs.imageblockSampleLength, MAX(first.imageblockSampleLength, update.imageblockSampleLength));
        auto tex = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                      width:32
                                                                     height:32
                                                                  mipmapped:NO];
        tex.textureType = MTLTextureType2DMultisample;
        tex.sampleCount = 4;
        tex.storageMode = MTLStorageModePrivate;
        tex.usage = MTLTextureUsageRenderTarget;
        pass.colorAttachments[0].texture = [dev newTextureWithDescriptor:tex];
        assert(pass.colorAttachments[0].texture);
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        for (unsigned i = 1; i < 4; i++) {
            auto a = pass.colorAttachments[i];
            a.texture = [dev newTextureWithDescriptor:tex];
            assert(a.texture);
            a.loadAction = MTLLoadActionClear;
            a.storeAction = MTLStoreActionStore;
        }
        auto q = [dev newCommandQueue];
        auto cb = [q commandBuffer];
        auto e = [cb renderCommandEncoderWithDescriptor:pass];
        assert(e);
        [e setRenderPipelineState:first];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
#ifdef NM_TILE_MOCK
        if (mock) {
            auto lease = nm_test_cells(e);
            assert(lease && lease.length >= 16 + 16384 && ((uint32_t *)lease.contents)[3] == 4);
            assert([cs imageblockMemoryLengthForDimensions:MTLSizeMake(16, 16, 1)] == 8192);
        }
#endif
        [e setRenderPipelineState:cs];
        id<MTLBuffer> dst[3];
        for (unsigned k = 0; k < 3; ++k) {
            if (k == 2) {
                [e setRenderPipelineState:update];
                [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [e setRenderPipelineState:cs];
            }
            dst[k] = [dev newBufferWithLength:16384 options:MTLResourceStorageModeShared];
            memset(dst[k].contents, 0xff, 16384);
            [e setTileBuffer:dst[k] offset:0 atIndex:0];
            [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
        }
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            NSLog(@"%@", cb.error);
            return 4;
        }
#ifdef NM_TILE_MOCK
        if (mock) {
            std::vector<uint8_t> bytes(1 << 20);
            size_t len = 0;
            uint64_t gen = 0;
            assert(nm_v2_host_test_copy_last_frozen_batch(nm_v2_host_test_raw_device(dev), bytes.data(), bytes.size(),
                                                          &len, &gen) == NM_V2_OK);
            auto *hdr = (const NmCommandBatchHeader *)bytes.data();
            auto *cmds = (const NmCommandRecord *)(bytes.data() + hdr->commands_offset);
            unsigned passes = 0;
            for (unsigned i = 0; i < hdr->command_count; ++i)
                if (cmds[i].opcode == NM_CMD_BEGIN_PASS) {
                    NmRenderPassBeginPayload pl{};
                    size_t at = hdr->payload_offset + cmds[i].payload_offset;
                    assert(cmds[i].payload_bytes >= sizeof(pl) && at + sizeof(pl) <= len);
                    memcpy(&pl, bytes.data() + at, sizeof(pl));
                    assert(pl.sample_count == 4 && pl.color_count == 4);
                    for (unsigned slot = 0; slot < 4; ++slot) {
                        assert(pl.colors[slot].store_action == NM_STORE_ACTION_STORE);
                        assert(pl.colors[slot].load_action == (passes ? NM_LOAD_ACTION_LOAD : NM_LOAD_ACTION_CLEAR));
                    }
                    ++passes;
                }
            assert(passes == 4);
            NmPm4EmitConfig cfg{};
            cfg.chip_id = 0x44050a01u;
            NmPm4SegmentedResult out{};
            assert(nm_pm4_a740_emit_batch_inprocess(bytes.data(), len, gen, &cfg, &out) == NM_EMIT_OK);
            std::string seq;
            for (unsigned j = 0; j < out.word_count;) {
                unsigned h = out.words[j], tag = h >> 28, n = h & (tag == 4 ? 127u : 16383u), op = (h >> 16) & 127u;
                assert((tag == 4 || tag == 7) && j + n < out.word_count);
                if (tag == 7 && op == 0x38) seq += 'D';
                if (tag == 7 && op == 0x33) seq += 'C';
                j += 1 + n;
            }
            nm_pm4_a740_result_free(&out);
            assert(seq == "DCCDC");
            // One large target suffices: the cell plane is independent of MRT count.
            auto over = [MTLRenderPassDescriptor renderPassDescriptor];
            over.tileWidth = 16;
            over.tileHeight = 16;
            over.imageblockSampleLength = cs.imageblockSampleLength;
            tex.width = 2048;
            tex.height = 2048;
            auto a = over.colorAttachments[0];
            a.texture = [dev newTextureWithDescriptor:tex];
            assert(a.texture);
            a.loadAction = MTLLoadActionClear;
            a.storeAction = MTLStoreActionStore;
            for (unsigned i = 1; i < 4; ++i) td.colorAttachments[i].pixelFormat = MTLPixelFormatInvalid;
            auto single = [dev newRenderPipelineStateWithTileDescriptor:td
                                                                options:MTLPipelineOptionNone
                                                             reflection:nil
                                                                  error:&err];
            assert(single);
            auto fail = [q commandBuffer];
            auto bad = [fail renderCommandEncoderWithDescriptor:over];
            assert(bad);
            [bad setRenderPipelineState:single];
            [bad setTileBuffer:dst[0] offset:0 atIndex:0];
            [bad dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
            assert(!nm_test_cells(bad));
            [bad endEncoding];
            [fail commit];
            [fail waitUntilCompleted];
            assert(fail.error && [fail.error.localizedDescription containsString:@"64 MiB"]);
            puts("PASS A840 reject 4x 2048x2048: 64 MiB + header");
            puts("PASS A840 4x sample-shaded FS -> tile -> tile -> FS -> tile, PM4 DCCDC");
            return 0;
        }
#else
        (void)mock;
#endif
        for (unsigned k = 0; k < 3; ++k)
            for (unsigned n = 0; n < 4096; ++n) {
                auto got = ((unsigned *)dst[k].contents)[n];
                if (got != n + k * 10000 + (k == 2 ? 100 + (n % 4) : 0)) {
                    fprintf(stderr, "k=%u n=%u got=%u\n", k, n, got);
                    return 5;
                }
            }
        printf("PASS Apple 4x 32x32 FS -> tile -> tile -> FS -> tile: 12288 words; sampleLength=%lu\n",
               (unsigned long)pass.imageblockSampleLength);
        return 0;
    }
}
#ifndef NM_TILE_MOCK
int main() { return run_tile_samples(MTLCreateSystemDefaultDevice(), false); }
#else
static void test_baldur_tile_samples() {
    setenv("NM_HOST_R22_A840", "1", 1);
    auto dev = nm_v2_create_host_test_device();
    unsetenv("NM_HOST_R22_A840");
    nm_v2_host_test_set_chip_id(dev, 0x44050a01u);
    assert(!run_tile_samples(MTLCreateSystemDefaultDevice(), false));
    assert(!run_tile_samples(dev, true));
}
#endif
