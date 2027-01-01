// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Metal/Metal.h>
#include <cassert>
#include <cstdio>
#if NM_V2_HOST_TEST
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
#endif
int main() {
    @autoreleasepool {
#if NM_V2_HOST_TEST
        auto d = nm_v2_create_host_test_device();
#else
        auto d = MTLCreateSystemDefaultDevice();
#endif
        auto q = [d newMTL4CommandQueue];
        assert(q);
        NSError *e = nil;
        auto comp = [d newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&e];
        auto ld = [MTL4LibraryDescriptor new];
        ld.source = @R"(
 #include <metal_stdlib>
 using namespace metal;
 struct In { float2 p [[attribute(0)]]; };
 vertex float4 v(In in [[stage_in]]){return float4(in.p,0,1);}
 fragment float4 f(){return float4(1,0,0,1);}
 )";
        auto l = [comp newLibraryWithDescriptor:ld error:&e];
        assert(l);
        auto pd = [MTL4RenderPipelineDescriptor new];
        auto v = [MTL4LibraryFunctionDescriptor new];
        v.name = @"v";
        v.library = l;
        pd.vertexFunctionDescriptor = v;
        auto f = [MTL4LibraryFunctionDescriptor new];
        f.name = @"f";
        f.library = l;
        pd.fragmentFunctionDescriptor = f;
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        auto vd = [MTLVertexDescriptor vertexDescriptor];
        vd.attributes[0].format = MTLVertexFormatFloat2;
        vd.attributes[0].bufferIndex = 2;
        vd.layouts[2].stride = MTLBufferLayoutStrideDynamic;
        pd.vertexDescriptor = vd;
        auto ps = [comp newRenderPipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&e];
        if (!ps) NSLog(@"%@", e);
        assert(ps);
        const float verts[12] = {-1, -1, 0, 0, 3, -1, 0, 0, -1, 3, 0, 0};
        auto buf = [d newBufferWithBytes:verts length:sizeof(verts) options:MTLResourceStorageModeShared];
        auto desc = [MTL4ArgumentTableDescriptor new];
        desc.supportAttributeStrides = YES;
        desc.maxBufferBindCount = 4;
        auto tb = [d newArgumentTableWithDescriptor:desc error:&e];
        assert(tb);
        [tb setAddress:buf.gpuAddress attributeStride:16 atIndex:2];
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                     width:32
                                                                    height:32
                                                                 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModeShared;
        auto out = [d newTextureWithDescriptor:td];
        td.pixelFormat = MTLPixelFormatStencil8;
        td.storageMode = MTLStorageModePrivate;
        auto stencil = [d newTextureWithDescriptor:td];
        assert(out && stencil);
        auto rp = [MTL4RenderPassDescriptor new];
        auto c = rp.colorAttachments[0];
        c.texture = out;
        c.loadAction = MTLLoadActionClear;
        c.storeAction = MTLStoreActionStore;
        c.clearColor = MTLClearColorMake(0, 0, 1, 1);
        rp.stencilAttachment.texture = stencil;
        rp.stencilAttachment.loadAction = MTLLoadActionClear;
        rp.stencilAttachment.clearStencil = 7;
        rp.stencilAttachment.storeAction = MTLStoreActionDontCare;
        auto st = [MTLStencilDescriptor new];
        st.stencilCompareFunction = MTLCompareFunctionEqual;
        auto ds = [MTLDepthStencilDescriptor new];
        ds.frontFaceStencil = ds.backFaceStencil = st;
        ds.depthWriteEnabled = NO;
        auto state = [d newDepthStencilStateWithDescriptor:ds];
        assert(state);
        auto cb = [d newCommandBuffer];
        [cb beginCommandBufferWithAllocator:[d newCommandAllocator]];
        auto rs = [d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&e];
        assert(rs);
        [rs addAllocation:buf];
        [rs addAllocation:out];
        [rs addAllocation:stencil];
        [rs commit];
        [cb useResidencySet:rs];
        auto en = [cb renderCommandEncoderWithDescriptor:rp];
        assert(en);
        [en setArgumentTable:tb atStages:MTLRenderStageVertex];
        [en setRenderPipelineState:ps];
        [en setDepthStencilState:state];
        [en setCullMode:MTLCullModeNone];
        [en setFrontFacingWinding:MTLWindingCounterClockwise];
        [en setDepthClipMode:MTLDepthClipModeClip];
        [en setTriangleFillMode:MTLTriangleFillModeFill];
        for (unsigned i = 0; i < 2; i++) {
            [en setScissorRect:MTLScissorRect{i * 16, 0, 16, 32}];
            if (i)
                [en setStencilFrontReferenceValue:6 backReferenceValue:6];
            else
                [en setStencilReferenceValue:7];
            [en drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
        [en endEncoding];
        [cb endCommandBuffer];
        auto done = dispatch_semaphore_create(0);
        auto opts = [MTL4CommitOptions new];
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> info) {
            if (info.error) NSLog(@"%@", info.error);
            assert(!info.error);
            dispatch_semaphore_signal(done);
        }];
        [q commit:&cb count:1 options:opts];
        assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5000000000)));
#if !NM_V2_HOST_TEST
        uint32_t data[1024];
        [out getBytes:data bytesPerRow:128 fromRegion:MTLRegionMake2D(0, 0, 32, 32) mipmapLevel:0];
        for (unsigned i = 0; i < 1024; i++) assert(data[i] == (i % 32 < 16 ? 0xff0000ff : 0xffff0000));
        puts("PASS Apple stride 16 + stencil 1024/1024");
#else
        puts("PASS NMV2 stride 16 + stencil submit only");
#endif
    }
}
