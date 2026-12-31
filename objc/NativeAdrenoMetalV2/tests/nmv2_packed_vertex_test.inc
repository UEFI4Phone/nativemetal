// SPDX-License-Identifier: BSD-2-Clause-Patent
// Exercise the actual ObjC -> FFI -> plan -> A840 PM4 path, not texture descriptors.
static void test_baldur_packed_vertex(id<MTLDevice> dev) {
    const auto original = nm_v2_host_test_set_chip_id(dev, 0x44050a01);
    NSString *src = @R"(
        #include <metal_stdlib>
        using namespace metal;
        struct Input { float3 rgb [[attribute(2)]]; };
        struct V { float4 pos [[position]]; float3 rgb; };
        vertex V decode(Input a [[stage_in]], uint i [[vertex_id]]) {
            return {float4(i==1?3:-1,i==2?3:-1,0,1), a.rgb};
        }
        fragment float4 colour(V v [[stage_in]]) { return float4(v.rgb,1); }
    )";
    NSError *err = nil;
    auto lib = [dev newLibraryWithSource:src options:nil error:&err];
    assert(lib && !err);
    auto desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [lib newFunctionWithName:@"decode"];
    desc.fragmentFunction = [lib newFunctionWithName:@"colour"];
    desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    auto vd = [MTLVertexDescriptor vertexDescriptor];
    vd.attributes[2].format = MTLVertexFormatFloatRG11B10;
    vd.attributes[2].offset = 4;
    vd.attributes[2].bufferIndex = 3;
    vd.layouts[3].stride = 8;
    desc.vertexDescriptor = vd;
    auto ps = [dev newRenderPipelineStateWithDescriptor:desc error:&err];
    assert(ps && !err);
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = make_private_rgba8_64(dev);
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    auto vb = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
    auto cb = [[dev newCommandQueue] commandBuffer];
    auto enc = [cb renderCommandEncoderWithDescriptor:pass];
    [enc setRenderPipelineState:ps];
    [enc setVertexBuffer:vb offset:0 atIndex:3];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    assert(!cb.error);
    std::vector<uint32_t> words(65536);
    uint32_t count = 0, draws = 0;
    assert(nm_v2_host_test_emit_last_batch_pm4(dev, words.data(), (uint32_t)words.size(), &count));
    std::map<uint32_t, uint32_t> reg;
    for (uint32_t i = 0; i < count;) {
        const auto tag = words[i] >> 28;
        const auto n = words[i] & (tag == 4 ? 127u : 16383u);
        assert((tag == 4 || tag == 7) && i + n < count);
        if (tag == 4)
            for (unsigned j = 0; j < n; ++j) reg[((words[i] >> 8) & 0x3ffff) + j] = words[i + j + 1];
        if (tag == 7 && ((words[i] >> 16) & 127u) == 0x38) {
            assert(reg[0xa000] == 0x101u && (reg[0x9b0c] & 63u) == 1);
            assert(reg[0xa013] == 8);
            // One fetch, packed slot 0, offset 4, FMT6_11_11_10_FLOAT=66, swap WZYX=0, FLOAT.
            assert(reg[0xa090] == ((4u << 5) | (66u << 20) | (3u << 30)));
            assert((reg[0xa0d0] & 15u) == 7u);
            ++draws;
        }
        i += 1 + n;
    }
    assert(draws != 0);
    vd.attributes[2].format = MTLVertexFormatFloatRGB9E5;
    desc.vertexDescriptor = vd;
    err = nil;
    assert(![dev newRenderPipelineStateWithDescriptor:desc error:&err] && err);
    nm_v2_host_test_set_chip_id(dev, original);
    printf("PASS: RG11B10 actual draw and VFD packet; RGB9E5 unsupported on VFD\n");
}
