// SPDX-License-Identifier: BSD-2-Clause-Patent
#if !defined(NM_V2_NO_AIR_COMPILER)
// The host transport does not execute A840 shaders. Check the Apple pixels
// against the analytic result, and the A840 split payload and PM4 separately.
static void test_baldur_tile_targets() {
    setenv("NM_HOST_R22_A840", "1", 1);
    auto mock = nm_v2_create_host_test_device();
    unsetenv("NM_HOST_R22_A840");
    nm_v2_host_test_set_chip_id(mock, 0x44050a01u);
    auto apple = MTLCreateSystemDefaultDevice();
    assert(apple);
    auto src = @R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Cell { uint word [[raster_order_group(0)]]; };
struct Out {
    float4 a [[color(0)]], b [[color(1)]], c [[color(2)]], d [[color(3)]];
    Cell cell [[imageblock_data]];
};
vertex float4 tri(uint i [[vertex_id]]) {return float4(i==1?3:-1,i==2?3:-1,0.25,1);}
fragment Out seed(float4 p [[position]]) {
    uint n=uint(p.x)+32u*uint(p.y);
    return {float4(n&1,0,0,1),float4(n>>1&1,0,0,1),float4(n>>2&1,0,0,1),float4(n>>3&1,0,0,1),{n}};
}
kernel void light(imageblock<Cell,imageblock_layout_explicit> b, ushort2 t [[thread_position_in_threadgroup]],
                  uint2 g [[threadgroup_position_in_grid]],device uint *dst [[buffer(0)]]) {
    // A one-bit grayscale albedo per layer and a shared normal. Compute
    // diffuse lighting in the tile, then add the four lit contributions.
    uint gbuffer=b.data(t)->word;
    float3 N=(gbuffer&16u)?float3(0,0,1):float3(0,1,0);
    float diffuse=max(dot(N,float3(0,0,1)),0.0f);
    uint n=(gbuffer&~15u)|uint(float(gbuffer&15u)*diffuse);
    dst[(g.y*b.get_height()+t.y)*32+g.x*b.get_width()+t.x]=n;
    b.data(t)->word=n;
}
fragment Out mixin(Cell cell [[imageblock_data]]) {
    uint n=cell.word;
    return {float4(0,n&1,0,0),float4(0,n>>1&1,0,0),float4(0,n>>2&1,0,0),float4(0,n>>3&1,0,0),{n}};
}
)MSL";
    auto lit = [](unsigned n) { return n & 16u ? n : n & ~15u; };
    // Endpoint values are exact even in sRGB. Each bit pattern is the
    // expected packed red or green at 1, alpha 1 where present.
    struct Format {
        MTLPixelFormat f;
        unsigned bytes;
        uint64_t red, green, alpha;
    };
    const Format bgra = {MTLPixelFormatBGRA8Unorm, 4, 0xffff0000, 0xff00ff00, 0xff000000};
    const Format cases[][4] = {
        {bgra, bgra, bgra, bgra},
        {{MTLPixelFormatBGRA8Unorm_sRGB, 4, 0xffff0000, 0xff00ff00, 0xff000000},
         {MTLPixelFormatRGBA8Unorm, 4, 0xff0000ff, 0xff00ff00, 0xff000000},
         {MTLPixelFormatRGBA8Unorm_sRGB, 4, 0xff0000ff, 0xff00ff00, 0xff000000},
         {MTLPixelFormatRGB10A2Unorm, 4, 0xc00003ff, 0xc00ffc00, 0xc0000000}},
        {{MTLPixelFormatRG11B10Float, 4, 0x3c0, 0x1e0000},
         {MTLPixelFormatRGBA16Float, 8, 0x3c00000000003c00, 0x3c0000003c000000, 0x3c00000000000000},
         {MTLPixelFormatR32Float, 4, 0x3f800000, 0},
         {MTLPixelFormatRG16Float, 4, 0x3c00, 0x3c000000}},
    };
    for (unsigned width : {16u, 32u})
        for (bool depth : {false, true})
            for (const auto &formats : cases)
                for (id<MTLDevice> dev in @[ apple, mock ]) @autoreleasepool {
                        NSError *err = nil;
                        auto lib = [dev newLibraryWithSource:src options:nil error:&err];
                        if (!lib) NSLog(@"mrt %@", err);
                        assert(lib);
                        auto rp = [MTLRenderPipelineDescriptor new];
                        rp.vertexFunction = [lib newFunctionWithName:@"tri"];
                        rp.fragmentFunction = [lib newFunctionWithName:@"seed"];
                        auto t = [MTLTileRenderPipelineDescriptor new];
                        t.rasterSampleCount = 1;
                        t.threadgroupSizeMatchesTileSize = YES;
                        t.tileFunction = [lib newFunctionWithName:@"light"];
                        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
                        pass.tileWidth = width;
                        pass.tileHeight = 16;
                        for (unsigned i = 0; i < 4; ++i) {
                            auto f = formats[i].f;
                            rp.colorAttachments[i].pixelFormat = f;
                            t.colorAttachments[i].pixelFormat = f;
                            auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f
                                                                                         width:32
                                                                                        height:32
                                                                                     mipmapped:NO];
                            td.usage = MTLTextureUsageRenderTarget;
                            td.storageMode = MTLStorageModeShared;
                            auto a = pass.colorAttachments[i];
                            a.texture = [dev newTextureWithDescriptor:td];
                            assert(a.texture);
                            a.loadAction = MTLLoadActionClear;
                            a.storeAction = MTLStoreActionStore;
                        }
                        id<MTLDepthStencilState> less = nil, equal = nil;
                        if (depth) {
                            rp.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
                            auto z = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                                        width:32
                                                                                       height:32
                                                                                    mipmapped:NO];
                            z.storageMode = MTLStorageModePrivate;
                            z.usage = MTLTextureUsageRenderTarget;
                            pass.depthAttachment.texture = [dev newTextureWithDescriptor:z];
                            assert(pass.depthAttachment.texture);
                            pass.depthAttachment.loadAction = MTLLoadActionClear;
                            pass.depthAttachment.clearDepth = 1.0;
                            pass.depthAttachment.storeAction = MTLStoreActionStore;
                            auto d = [MTLDepthStencilDescriptor new];
                            d.depthWriteEnabled = YES;
                            d.depthCompareFunction = MTLCompareFunctionLess;
                            less = [dev newDepthStencilStateWithDescriptor:d];
                            d.depthWriteEnabled = NO;
                            d.depthCompareFunction = MTLCompareFunctionEqual;
                            equal = [dev newDepthStencilStateWithDescriptor:d];
                            assert(less && equal);
                        }
                        auto first = [dev newRenderPipelineStateWithDescriptor:rp error:&err];
                        if (!first) NSLog(@"first %@", err);
                        assert(first);
                        rp.fragmentFunction = [lib newFunctionWithName:@"mixin"];
                        for (unsigned i = 0; i < 4; ++i) {
                            auto a = rp.colorAttachments[i];
                            a.blendingEnabled = YES;
                            a.destinationRGBBlendFactor = MTLBlendFactorOne;
                            a.destinationAlphaBlendFactor = MTLBlendFactorOne;
                        }
                        auto last = [dev newRenderPipelineStateWithDescriptor:rp error:&err];
                        if (!last) NSLog(@"last %@", err);
                        assert(last);
                        auto cs = [dev newRenderPipelineStateWithTileDescriptor:t
                                                                        options:MTLPipelineOptionNone
                                                                     reflection:nil
                                                                          error:&err];
                        if (!cs) NSLog(@"tile %@", err);
                        assert(cs);
                        pass.imageblockSampleLength = MAX(
                            cs.imageblockSampleLength, MAX(first.imageblockSampleLength, last.imageblockSampleLength));
                        auto dst = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
                        auto q = [dev newCommandQueue];
                        auto cb = [q commandBuffer];
                        auto e = [cb renderCommandEncoderWithDescriptor:pass];
                        assert(e);
                        // Exercise deferred stores on nonzero slots. The intermediate
                        // segments must STORE even though the final one discards slot 3.
                        if (dev == mock && !depth) [e setColorStoreAction:MTLStoreActionDontCare atIndex:3];
                        if (depth) [e setDepthStencilState:less];
                        [e setRenderPipelineState:first];
                        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                        [e setRenderPipelineState:cs];
                        [e setTileBuffer:dst offset:0 atIndex:0];
                        [e dispatchThreadsPerTile:MTLSizeMake(width, 16, 1)];
                        if (depth) {
                            // At z=.25 Less must now fail: any leaked fragment store
                            // replaces the tile result with its original unlit word.
                            [e setRenderPipelineState:first];
                            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                            [e setDepthStencilState:equal];
                        }
                        [e setRenderPipelineState:last];
                        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                        [e endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        if (cb.error) NSLog(@"%@", cb.error);
                        assert(!cb.error && cb.status == MTLCommandBufferStatusCompleted);
                        if (dev == apple) {
                            for (unsigned n = 0; n < 1024; ++n) assert(((uint32_t *)dst.contents)[n] == lit(n));
                            for (unsigned i = 0; i < 4; ++i) {
                                uint8_t pixels[8192];
                                const auto &fmt = formats[i];
                                [pass.colorAttachments[i].texture getBytes:pixels
                                                               bytesPerRow:32 * fmt.bytes
                                                                fromRegion:MTLRegionMake2D(0, 0, 32, 32)
                                                               mipmapLevel:0];
                                for (unsigned n = 0; n < 1024; ++n) {
                                    uint64_t got = 0;
                                    memcpy(&got, pixels + n * fmt.bytes, fmt.bytes);
                                    uint64_t want = fmt.alpha;
                                    if (n >> i & 1) want |= fmt.red;
                                    if (lit(n) >> i & 1) want |= fmt.green;
                                    if (got != want)
                                        fprintf(stderr, "fmt=%lu pixel=%u got=%llx want=%llx\n", (unsigned long)fmt.f,
                                                n, got, want);
                                    assert(got == want);
                                }
                            }
                            printf("PASS Apple MRT %ux16 diffuse: 4096 blended pixels + 1024 tile words\n", width);
                            continue;
                        }
                        std::vector<uint8_t> buf(1 << 20);
                        size_t len = 0;
                        uint64_t gen = 0;
                        assert(nm_v2_host_test_copy_last_frozen_batch(nm_v2_host_test_raw_device(dev), buf.data(),
                                                                      buf.size(), &len, &gen) == NM_V2_OK);
                        auto *hdr = (const NmCommandBatchHeader *)buf.data();
                        auto *cmds = (const NmCommandRecord *)(buf.data() + hdr->commands_offset);
                        unsigned passes = 0;
                        for (unsigned j = 0; j < hdr->command_count; ++j)
                            if (cmds[j].opcode == NM_CMD_BEGIN_PASS) {
                                auto &r = cmds[j];
                                NmRenderPassBeginPayload pl{};
                                size_t off = hdr->payload_offset + r.payload_offset;
                                assert(r.payload_bytes >= sizeof(pl) && off + sizeof(pl) <= len);
                                memcpy(&pl, buf.data() + off, sizeof(pl));
                                assert(pl.color_count == 4 && !!pl.has_depth_stencil == depth);
                                if (depth) {
                                    assert(pl.depth_stencil.load_action ==
                                           (passes ? NM_LOAD_ACTION_LOAD : NM_LOAD_ACTION_CLEAR));
                                    assert(pl.depth_stencil.store_action == NM_STORE_ACTION_STORE);
                                }
                                for (unsigned i = 0; i < 4; ++i) {
                                    assert(pl.colors[i].load_action ==
                                           (passes ? NM_LOAD_ACTION_LOAD : NM_LOAD_ACTION_CLEAR));
                                    bool discard = !depth && passes == 1 && i == 3;
                                    assert(pl.colors[i].store_action ==
                                           (discard ? NM_STORE_ACTION_DONT_CARE : NM_STORE_ACTION_STORE));
                                }
                                ++passes;
                            }
                        assert(passes == (depth ? 3u : 2u));
                        NmPm4EmitConfig cfg{};
                        cfg.chip_id = 0x44050a01u;
                        NmPm4SegmentedResult out{};
                        assert(nm_pm4_a740_emit_batch_inprocess(buf.data(), len, gen, &cfg, &out) == NM_EMIT_OK);
                        std::string seq;
                        for (unsigned j = 0; j < out.word_count;) {
                            unsigned h = out.words[j], tag = h >> 28, n = h & (tag == 4 ? 127u : 16383u),
                                     op = (h >> 16) & 127u;
                            assert((tag == 4 || tag == 7) && j + n < out.word_count);
                            if (tag == 7 && op == 0x38) seq += 'D';
                            if (tag == 7 && op == 0x33) {
                                assert(n == 4 && out.words[j + 2] == 32 / width && out.words[j + 3] == 2 &&
                                       out.words[j + 4] == 1);
                                seq += 'C';
                            }
                            j += 1 + n;
                        }
                        nm_pm4_a740_result_free(&out);
                        assert(seq == (depth ? "DCDD" : "DCD"));
                        for (unsigned i : {1u, 4u}) {
                            MTLTileRenderPipelineDescriptor *bad = [t copy];
                            bad.colorAttachments[i].pixelFormat =
                                i == 4 ? MTLPixelFormatBGRA8Unorm : MTLPixelFormatInvalid;
                            assert(![dev newRenderPipelineStateWithTileDescriptor:bad
                                                                          options:MTLPipelineOptionNone
                                                                       reflection:nil
                                                                            error:&err] &&
                                   err);
                        }
                        MTLTileRenderPipelineDescriptor *wrong = [t copy];
                        wrong.colorAttachments[3].pixelFormat = formats[3].f == MTLPixelFormatRGBA8Unorm
                                                                    ? MTLPixelFormatBGRA8Unorm
                                                                    : MTLPixelFormatRGBA8Unorm;
                        auto mismatch = [dev newRenderPipelineStateWithTileDescriptor:wrong
                                                                              options:MTLPipelineOptionNone
                                                                           reflection:nil
                                                                                error:&err];
                        assert(mismatch);
                        MTLRenderPipelineDescriptor *other = [rp copy];
                        other.depthAttachmentPixelFormat = depth ? MTLPixelFormatInvalid : MTLPixelFormatDepth32Float;
                        auto zMismatch = [dev newRenderPipelineStateWithDescriptor:other error:&err];
                        assert(zMismatch);
                        for (id<MTLRenderPipelineState> pipeline in @[ mismatch, zMismatch ]) {
                            auto fail = [q commandBuffer];
                            auto bad = [fail renderCommandEncoderWithDescriptor:pass];
                            assert(bad);
                            [bad setRenderPipelineState:pipeline];
                            [bad endEncoding];
                            [fail commit];
                            [fail waitUntilCompleted];
                            assert(fail.error && fail.status == MTLCommandBufferStatusError);
                        }
                        wrong.colorAttachments[3].pixelFormat = MTLPixelFormatR32Uint;
                        assert(![dev newRenderPipelineStateWithTileDescriptor:wrong
                                                                      options:MTLPipelineOptionNone
                                                                   reflection:nil
                                                                        error:&err] &&
                               err);
                        printf("PASS A840 MRT: %s depth=%d + split actions + reject gap/5/uint/format/depth mismatch\n",
                               seq.c_str(), depth);
                    }
}
#endif
