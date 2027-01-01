// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Metal/Metal.h>
#include <cassert>
#include <cstdio>
#include <cstring>
#if NM_V2_HOST_TEST
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
@protocol NMTestCommit
- (void)nm4_commit:(const id<MTL4CommandBuffer> *)buffers count:(NSUInteger)n completion:(void (^)(NSError *))done;
@end
#endif
int main() {
    @autoreleasepool {
#if NM_V2_HOST_TEST
        auto d = nm_v2_create_host_test_device();
#else
        auto d = MTLCreateSystemDefaultDevice();
#endif
        assert(d);
        auto q = [d newMTL4CommandQueue];
#if NM_V2_HOST_TEST
        auto gate = getenv("NM_METAL4");
        if (!gate || strcmp(gate, "1")) {
            assert(!q);
            puts("PASS opt-in disabled");
            return 0;
        }
#endif
        assert(q);
        NSError *e = nil;
        auto l = [d newLibraryWithSource:@R"(
 #include <metal_stdlib>
 using namespace metal;
 struct O { float4 a[[color(0)]],b[[color(1)]],c[[color(2)]],d[[color(3)]]; };
 struct V { float4 p[[position]]; uint group[[flat]]; };
 vertex V vert(uint v[[vertex_id]]){uint j=v%3;return {float4(j==1?3:-1,j==2?3:-1,0,1),v/3};}
 fragment O frag(V v[[stage_in]], texture2d<float> t[[texture(0)]], sampler sm[[sampler(0)]]){
  float g=float(v.group);float4 a=t.sample(sm,float2(0.5));
  return {a,float4(0,g,1,1),float4(g,1,0,1),float4(1,0,g,1)};
 }
 )" options:nil error:&e];
        if (!l) NSLog(@"%@", e);
        assert(l);
        auto comp = [d newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&e];
        assert(comp);
        auto pd = [MTL4RenderPipelineDescriptor new];
        auto v = [MTL4LibraryFunctionDescriptor new];
        v.name = @"vert";
        v.library = l;
        auto f = [MTL4LibraryFunctionDescriptor new];
        f.name = @"frag";
        f.library = l;
        pd.vertexFunctionDescriptor = v;
        pd.fragmentFunctionDescriptor = f;
        auto pass = [MTL4RenderPassDescriptor new];
        id<MTLTexture> outs[4], ins[2];
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                     width:32
                                                                    height:16
                                                                 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModeShared;
        for (unsigned i = 0; i < 4; i++) {
            auto att = pass.colorAttachments[i];
            pd.colorAttachments[i].pixelFormat = td.pixelFormat;
            outs[i] = [d newTextureWithDescriptor:td];
            assert(outs[i]);
            att.texture = outs[i];
            att.loadAction = MTLLoadActionClear;
            att.storeAction = MTLStoreActionStore;
            att.clearColor = MTLClearColorMake(0, 0, 0, 1);
        }
        td.width = td.height = 1;
        td.usage = MTLTextureUsageShaderRead;
        for (unsigned i = 0; i < 2; i++) {
            ins[i] = [d newTextureWithDescriptor:td];
            assert(ins[i]);
            uint32_t val = i ? 0xff00ff00 : 0xff0000ff;
            [ins[i] replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&val bytesPerRow:4];
        }
        auto p = [comp newRenderPipelineStateWithDescriptor:pd compilerTaskOptions:nil error:&e];
        if (!p) NSLog(@"%@", e);
        assert(p);
        auto allocator = [d newCommandAllocator];
        auto cb = [d newCommandBuffer];
        assert(allocator && cb);
        auto tableDesc = [MTL4ArgumentTableDescriptor new];
        tableDesc.maxTextureBindCount = 1;
        tableDesc.maxSamplerStateBindCount = 1;
        auto args = [d newArgumentTableWithDescriptor:tableDesc error:&e];
        assert(args);
        auto sd = [MTLSamplerDescriptor new];
        sd.supportArgumentBuffers = YES;
        auto sm = [d newSamplerStateWithDescriptor:sd];
        assert(sm);
        uint16_t idx[] = {99, 99, 0, 1, 2, 0};
        auto buf = [d newBufferWithBytes:idx length:sizeof(idx) options:MTLResourceStorageModeShared];
        assert(buf);
#ifdef INDIRECT_DRAW
        uint32_t cmds[] = {42, 3, 1, 0, 0, 3, 1, 0, 3, 0};
        auto params = [d newBufferWithBytes:cmds length:sizeof(cmds) options:MTLResourceStorageModeShared];
        assert(params);
#endif
        [cb beginCommandBufferWithAllocator:allocator];
#if !NM_V2_HOST_TEST
        auto rs = [d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&e];
        assert(rs);
        for (auto t : ins) [rs addAllocation:t];
        for (auto t : outs) [rs addAllocation:t];
        [rs addAllocation:buf];
#ifdef INDIRECT_DRAW
        [rs addAllocation:params];
#endif
        [rs commit];
        [cb useResidencySet:rs];
#endif
        auto enc = [cb renderCommandEncoderWithDescriptor:pass];
        assert(enc);
        [enc setRenderPipelineState:p];
        [args setSamplerState:sm.gpuResourceID atIndex:0];
        for (unsigned i = 0; i < 2; i++) {
            [args setTexture:ins[i].gpuResourceID atIndex:0];
            [enc setArgumentTable:args atStages:MTLRenderStageFragment];
            [enc setScissorRect:MTLScissorRect{16 * i, 0, 16, 16}];
#ifdef INDIRECT_DRAW
            if (!i)
                [enc drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:params.gpuAddress + 4];
            else
                [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                 indexType:MTLIndexTypeUInt16
                               indexBuffer:buf.gpuAddress + 4
#if CHECK_SLICE == 1
                         indexBufferLength:6
#else
                         indexBufferLength:8
#endif
                            indirectBuffer:params.gpuAddress + 20];
#else
            if (!i)
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            else
                [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                indexCount:3
                                 indexType:MTLIndexTypeUInt16
                               indexBuffer:buf.gpuAddress + 4
                         indexBufferLength:8
                             instanceCount:1
                                baseVertex:3
                              baseInstance:0];
#endif
        }
        [enc endEncoding];
        [cb endCommandBuffer];
        auto done = dispatch_semaphore_create(0);
#if NM_V2_HOST_TEST
        [(id<NMTestCommit>)q nm4_commit:&cb
                                  count:1
                             completion:^(NSError *err) {
                                 if (err) NSLog(@"%@", err);
                                 assert(!err);
                                 dispatch_semaphore_signal(done);
                             }];
#else
        auto opts = [MTL4CommitOptions new];
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> info) {
            assert(!info.error);
            dispatch_semaphore_signal(done);
        }];
        [q commit:&cb count:1 options:opts];
#endif
        assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)));
#if NM_V2_HOST_TEST
#ifdef CHECK_SLICE
        std::vector<uint8_t> bytes(1 << 20);
        size_t length = 0;
        uint64_t gen = 0;
        assert(nm_v2_host_test_copy_last_frozen_batch(nm_v2_host_test_raw_device(d), bytes.data(), bytes.size(),
                                                      &length, &gen) == NM_V2_OK);
        auto hdr = (const NmCommandBatchHeader *)bytes.data();
        auto ops = (const NmCommandRecord *)(bytes.data() + hdr->commands_offset);
        int matched = 0;
        for (unsigned i = 0; i < hdr->command_count; i++)
            if (ops[i].opcode == NM_CMD_DRAW_INDEXED_PRIMITIVES_INDIRECT) {
                assert((uint32_t)ops[i].inline_args[3] == (CHECK_SLICE == 1 ? 3u : 4u));
                ++matched;
            }
        assert(matched == 1);
        printf("PASS %u byte slice in 12 byte BO limited to %u uint16 indices\n", CHECK_SLICE == 1 ? 6u : 8u,
               CHECK_SLICE == 1 ? 3u : 4u);
#endif
        puts("PASS NMV2 compiler + MRT4 + rebind + indexed scissor submission (host mock, no pixels)");
#else
        uint32_t left[] = {0xff0000ff, 0xffff0000, 0xff00ff00, 0xff0000ff},
                 right[] = {0xff00ff00, 0xffffff00, 0xff00ffff, 0xffff00ff};
        for (unsigned i = 0; i < 4; i++) {
            uint32_t px[512];
            [outs[i] getBytes:px bytesPerRow:128 fromRegion:MTLRegionMake2D(0, 0, 32, 16) mipmapLevel:0];
            for (unsigned j = 0; j < 512; j++) assert(px[j] == (j % 32 < 16 ? left[i] : right[i]));
        }
        puts("PASS Apple native Metal 4: 2048/2048 pixels, MRT4 + texture rebind + indexed scissor");
#endif
    }
}
