// SPDX-License-Identifier: BSD-2-Clause-Patent
// Apple GPU oracle: transient depth starts afresh while the color from the
// preceding pass must survive LOAD outside the second pass's scissor.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cassert>
#include <cstdio>

int main() {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        assert(dev);
        NSError *error = nil;
        auto lib = [dev newLibraryWithSource:@R"(
      #include <metal_stdlib>
      using namespace metal;
      vertex float4 vs(uint i [[vertex_id]], constant float &z [[buffer(0)]]) {
          return float4(i==1?3:-1,i==2?3:-1,z,1);
      }
      fragment float4 fs(constant uint &n [[buffer(0)]]) {
          return n ? float4(0,1,0,1) : float4(1,0,0,1);
      }
    )" options:nil error:&error];
        assert(lib && !error);
        auto pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"vs"];
        pd.fragmentFunction = [lib newFunctionWithName:@"fs"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        auto ps = [dev newRenderPipelineStateWithDescriptor:pd error:&error];
        assert(ps && !error);
        auto dd = [MTLDepthStencilDescriptor new];
        dd.depthWriteEnabled = YES;
        dd.depthCompareFunction = MTLCompareFunctionLess;
        auto ds = [dev newDepthStencilStateWithDescriptor:dd];
        assert(ds);
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                                    width:256
                                                                   height:256
                                                                mipmapped:NO];
        d.usage = MTLTextureUsageRenderTarget;
        d.storageMode = MTLStorageModeMemoryless;
        auto depth = [dev newTextureWithDescriptor:d];
        assert(depth && depth.storageMode == MTLStorageModeMemoryless);
        d.pixelFormat = MTLPixelFormatRGBA8Unorm;
        d.storageMode = MTLStorageModeShared;
        auto color = [dev newTextureWithDescriptor:d];
        assert(color);
        auto queue = [dev newCommandQueue];
        auto cb = [queue commandBuffer];
        for (unsigned i = 0; i < 2; ++i) {
            auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = color;
            rp.colorAttachments[0].loadAction = i ? MTLLoadActionLoad : MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            rp.depthAttachment.texture = depth;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.clearDepth = 1.0;
            rp.depthAttachment.storeAction = MTLStoreActionDontCare;
            auto enc = [cb renderCommandEncoderWithDescriptor:rp];
            assert(enc);
            [enc setRenderPipelineState:ps];
            [enc setDepthStencilState:ds];
            if (i) [enc setScissorRect:MTLScissorRect{128, 0, 128, 256}];
            float z = i ? 0.75f : 0.25f;  // only passes the second time if depth was cleared
            [enc setVertexBytes:&z length:sizeof z atIndex:0];
            [enc setFragmentBytes:&i length:sizeof i atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        assert(!cb.error);
        uint32_t pixels[256 * 256];
        [color getBytes:pixels bytesPerRow:1024 fromRegion:MTLRegionMake2D(0, 0, 256, 256) mipmapLevel:0];
        for (unsigned i = 0; i < 256 * 256; ++i) assert(pixels[i] == (i % 256 < 128 ? 0xff0000ffu : 0xff00ff00u));
        printf("PASS %s memoryless D32F + shared RGBA8: 65536 pixels, transient depth reset and scissored color load\n",
               dev.name.UTF8String);
    }
}
