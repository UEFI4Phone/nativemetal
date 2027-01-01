// SPDX-License-Identifier: BSD-2-Clause-Patent
#if !defined(NM_V2_NO_AIR_COMPILER)
// A tile dispatch closes the render pass and opens it again. What a program set before the dispatch has to hold for the
// draws behind it: the last pass must carry the same commands as when everything is set after the dispatch.
@protocol NMTileStatePositions
- (void)setSamplePositions:(const MTLSamplePosition *)positions count:(NSUInteger)count;
@end
struct TileStateCommand {
    std::vector<uint8_t> inlined, payload;
    bool operator==(const TileStateCommand &) const = default;
};
static std::map<unsigned, TileStateCommand> tile_state_last_pass(id<MTLDevice> dev) {
    std::vector<uint8_t> buf(1 << 20);
    size_t len = 0;
    uint64_t gen = 0;
    assert(nm_v2_host_test_copy_last_frozen_batch(nm_v2_host_test_raw_device(dev), buf.data(), buf.size(), &len,
                                                  &gen) == NM_V2_OK);
    const auto *header = (const NmCommandBatchHeader *)buf.data();
    const auto *commands = (const NmCommandRecord *)(buf.data() + header->commands_offset);
    std::map<unsigned, TileStateCommand> state, at_draw;
    unsigned passes = 0;
    for (unsigned i = 0; i < header->command_count; ++i) {
        const auto &c = commands[i];
        if (c.opcode == NM_CMD_BEGIN_PASS) {
            state.clear();
            ++passes;
        }
        const auto *args = (const uint8_t *)c.inline_args;
        const auto *payload = buf.data() + header->payload_offset + c.payload_offset;
        state[c.opcode] = {{args, args + sizeof(c.inline_args)}, {payload, payload + c.payload_bytes}};
        if (c.opcode == NM_CMD_DRAW_PRIMITIVES) at_draw = state;
    }
    assert(passes == 2 && at_draw.count(NM_CMD_DRAW_PRIMITIVES));
    return at_draw;
}
static void test_baldur_tile_state() {
    setenv("NM_HOST_R22_A840", "1", 1);
    auto dev = nm_v2_create_host_test_device();
    unsetenv("NM_HOST_R22_A840");
    nm_v2_host_test_set_chip_id(dev, 0x44050a01u);
    NSError *err = nil;
    auto lib = [dev newLibraryWithSource:@R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Cell { uint word [[raster_order_group(0)]]; };
struct Out { float4 color [[color(0)]]; Cell cell [[imageblock_data]]; };
vertex float4 tri(uint i [[vertex_id]]) { return float4(i==1?3:-1,i==2?3:-1,0.25,1); }
fragment Out seed() { return {float4(1),{7}}; }
fragment float4 plain(constant float4 &tint [[buffer(1)]]) { return tint; }
kernel void light(imageblock<Cell,imageblock_layout_explicit> b, ushort2 t [[thread_position_in_threadgroup]]) {
    for (ushort s=0;s<4;++s) b.data(t,s,imageblock_data_rate::sample)->word+=1;
}
)MSL" options:nil error:&err];
    assert(lib);
    auto target = [&](MTLPixelFormat f) {
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:32 height:32 mipmapped:NO];
        d.textureType = MTLTextureType2DMultisample;
        d.sampleCount = 4;
        d.usage = MTLTextureUsageRenderTarget;
        d.storageMode = MTLStorageModePrivate;
        return [dev newTextureWithDescriptor:d];
    };
    auto rp = [MTLRenderPipelineDescriptor new];
    rp.rasterSampleCount = 4;
    rp.vertexFunction = [lib newFunctionWithName:@"tri"];
    rp.fragmentFunction = [lib newFunctionWithName:@"seed"];
    rp.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    rp.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    auto seed = [dev newRenderPipelineStateWithDescriptor:rp error:&err];
    rp.fragmentFunction = [lib newFunctionWithName:@"plain"];
    rp.colorAttachments[0].blendingEnabled = YES;
    rp.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorBlendColor;
    auto plain = [dev newRenderPipelineStateWithDescriptor:rp error:&err];
    auto td = [MTLTileRenderPipelineDescriptor new];
    td.rasterSampleCount = 4;
    td.threadgroupSizeMatchesTileSize = YES;
    td.tileFunction = [lib newFunctionWithName:@"light"];
    td.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    auto tile =
        [dev newRenderPipelineStateWithTileDescriptor:td options:MTLPipelineOptionNone reflection:nil error:&err];
    if (!seed || !plain || !tile) NSLog(@"tile state %@", err);
    assert(seed && plain && tile);
    auto dd = [MTLDepthStencilDescriptor new];
    dd.depthCompareFunction = MTLCompareFunctionGreater;
    dd.depthWriteEnabled = YES;
    auto depth = [dev newDepthStencilStateWithDescriptor:dd];
    auto tint = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    auto color = target(MTLPixelFormatRGBA8Unorm), z = target(MTLPixelFormatDepth32Float);
    auto q = [dev newCommandQueue];
    auto record = [&](bool before) {
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.tileWidth = pass.tileHeight = 16;
        pass.imageblockSampleLength = MAX(tile.imageblockSampleLength, seed.imageblockSampleLength);
        pass.colorAttachments[0].texture = color;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.depthAttachment.texture = z;
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        pass.depthAttachment.storeAction = MTLStoreActionStore;
        auto cb = [q commandBuffer];
        auto e = [cb renderCommandEncoderWithDescriptor:pass];
        auto set = [&] {
            const MTLSamplePosition points[] = {
                {1 / 16.f, 2 / 16.f}, {13 / 16.f, 5 / 16.f}, {3 / 16.f, 11 / 16.f}, {6 / 16.f, 14 / 16.f}};
            [(id<NMTileStatePositions>)e setSamplePositions:points count:4];
            [e setViewport:(MTLViewport){2, 3, 20, 21, 0.25, 0.75}];
            [e setScissorRect:(MTLScissorRect){4, 5, 16, 17}];
            [e setCullMode:MTLCullModeBack];
            [e setFrontFacingWinding:MTLWindingCounterClockwise];
            [e setDepthStencilState:depth];
            [e setDepthBias:3 slopeScale:2 clamp:1];
            [e setDepthClipMode:MTLDepthClipModeClamp];
            [e setBlendColorRed:0.25 green:0.5 blue:0.75 alpha:1];
            [e setFragmentBuffer:tint offset:16 atIndex:1];
        };
        [e setRenderPipelineState:seed];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        if (before) set();
        [e setRenderPipelineState:tile];
        [e dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
        if (!before) set();
        [e setRenderPipelineState:plain];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) NSLog(@"tile state %@", cb.error);
        assert(!cb.error && cb.status == MTLCommandBufferStatusCompleted);
        return tile_state_last_pass(dev);
    };
    const auto kept = record(true), fresh = record(false);
    for (const auto &[op, command] : fresh) {
        const auto found = kept.find(op);
        if (found == kept.end() || !(found->second == command))
            fprintf(stderr, "command %u %s after the tile dispatch\n", op,
                    found == kept.end() ? "is missing" : "differs");
    }
    assert(fresh.count(NM_CMD_SET_SAMPLE_POSITIONS) && kept == fresh);
    printf("PASS tile dispatch keeps the state of the encoder: %zu kinds of commands\n", fresh.size());
}
#endif
