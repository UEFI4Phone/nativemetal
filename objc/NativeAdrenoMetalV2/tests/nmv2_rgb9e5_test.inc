// SPDX-License-Identifier: BSD-2-Clause-Patent
#if !defined(NM_V2_NO_AIR_COMPILER)
static void test_baldur_rgb9e5_numeric(id<MTLDevice> dev) {
    auto old = nm_v2_host_test_set_chip_id(dev, 0x44050a01);
    id<MTLDevice> mac = MTLCreateSystemDefaultDevice();
    assert(mac);
    NmAirCompiler *cc = nullptr;
    assert(nm_air_compiler_create(0x44050a01, &cc) == NM_AIR_OK && cc);
    NSError *err = nil;
    auto source = @R"(
        #include <metal_stdlib>
        using namespace metal;
        struct VertexIn {float4 rgb [[attribute(2)]];};
        vertex float4 rgb9e5_vertex(VertexIn a [[stage_in]]) {return a.rgb;}
        vertex float4 rgb9e5_probe(VertexIn a [[stage_in]], device float4 *dst [[buffer(1)]], uint n [[vertex_id]]) {
            dst[n]=a.rgb;return float4(0,0,0,1);
        }
        fragment float4 rgb9e5_shade(){return float4(1);}
    )";
    auto lib = r40m_library(dev, source);
    auto apple = [mac newLibraryWithSource:source options:nil error:&err];
    assert(apple);
    auto desc = [MTLRenderPipelineDescriptor new];
    auto vd = [MTLVertexDescriptor vertexDescriptor];
    vd.attributes[2].bufferIndex = 3;
    vd.attributes[2].format = MTLVertexFormatFloatRGB9E5;
    vd.layouts[3].stride = 4;
    desc.vertexDescriptor = vd;
    desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    desc.vertexFunction = [lib newFunctionWithName:@"rgb9e5_vertex"];
    desc.fragmentFunction = [lib newFunctionWithName:@"rgb9e5_shade"];
    auto ours = [dev newRenderPipelineStateWithDescriptor:desc error:&err];
    assert(ours && !err);
    auto fc = nm_v2_host_test_fetch_constants(ours);
    assert(fc.length == sizeof(NmAirFuncConstValue));
    R40mNir nir;
    nir.text = r40m_nir(cc, [(NSObject *)lib valueForKey:@"_metallibData"], "rgb9e5_vertex", fc);
    nir.sysvals["load_input"] = {0};
    desc.vertexFunction = [apple newFunctionWithName:@"rgb9e5_probe"];
    desc.fragmentFunction = [apple newFunctionWithName:@"rgb9e5_shade"];
    auto p = [mac newRenderPipelineStateWithDescriptor:desc error:&err];
    assert(p && !err);
    constexpr unsigned count = 32 * 512;
    auto src = [mac newBufferWithLength:count * 4 options:MTLResourceStorageModeShared];
    auto dst = [mac newBufferWithLength:count * 16 options:MTLResourceStorageModeShared];
    auto data = (uint32_t *)src.contents;
    for (unsigned i = 0; i < count; i++)
        data[i] = ((i >> 9) << 27) | ((i * 197u & 511u) << 18) | ((511 - (i & 511)) << 9) | (i & 511);
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                 width:8
                                                                height:8
                                                             mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = [mac newTextureWithDescriptor:td];
    auto q = [mac newCommandQueue];
    auto cb = [q commandBuffer];
    auto e = [cb renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:p];
    [e setVertexBuffer:src offset:0 atIndex:3];
    [e setVertexBuffer:dst offset:0 atIndex:1];
    [e drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:count];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    assert(!cb.error);
    for (unsigned i = 0; i < count; i++) {
        nir.sysvals["load_input"] = {data[i]};
        nir.run();
        const auto &value = nir.outputs.at("VARYING_SLOT_POS");
        for (unsigned c = 0; c < 4; c++) {
            const float expected =
                c == 3 ? 1.f : std::ldexp(float((data[i] >> (9 * c)) & 511u), int(data[i] >> 27) - 24);
            assert(!memcmp(&value[c], &expected, 4));
            assert(value[c] == ((uint32_t *)dst.contents)[4 * i + c]);
        }
    }
    nm_air_compiler_destroy(cc);
    nm_v2_host_test_set_chip_id(dev, old);
    puts("PASS RGB9E5 16384 vectors x 4: A840 NIR interpreter / Apple GPU / formula");
}
#endif
