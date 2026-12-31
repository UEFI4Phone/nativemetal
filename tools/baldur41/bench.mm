// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cassert>
#include <chrono>
#include <vector>
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" uint32_t nm_v2_host_test_set_chip_id(id<MTLDevice>,uint32_t);
extern "C" BOOL nm_v2_host_test_emit_last_batch_pm4(id<MTLDevice>,uint32_t*,uint32_t,uint32_t*);
static double us(){return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();}
int main(int argc,char **argv){@autoreleasepool{
 int frames=argc>1?atoi(argv[1]):40;
 constexpr unsigned groups=10, draws=200;
 auto d=nm_v2_create_host_test_device();assert(d);nm_v2_host_test_set_chip_id(d,0x44050a01u);
 auto q=[d newCommandQueue];assert(q);NSError *err=nil;
 NSString *src=@R"(
#include <metal_stdlib>
using namespace metal;
struct Out{float4 pos [[position]];float2 uv;};
vertex Out geom(uint i [[vertex_id]], constant float4 &offset [[buffer(0)]]){
 float2 t=float2((i<<1)&2,i&2);return {float4(t*offset.zw+offset.xy,0,1),t};
}
fragment half4 shade(Out in [[stage_in]],texture2d<half> tex [[texture(0)]]) {
 constexpr sampler sm(filter::linear,address::clamp_to_edge);return tex.sample(sm,in.uv);
})";
 auto lib=[d newLibraryWithSource:src options:nil error:&err];assert(lib);
 auto pd=[MTLRenderPipelineDescriptor new];
 pd.vertexFunction=[lib newFunctionWithName:@"geom"];pd.fragmentFunction=[lib newFunctionWithName:@"shade"];
 pd.colorAttachments[0].pixelFormat=MTLPixelFormatBGRA8Unorm;
 auto ps=[d newRenderPipelineStateWithDescriptor:pd error:&err];assert(ps);
 auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:512 height:512 mipmapped:NO];
 td.usage=MTLTextureUsageShaderRead|MTLTextureUsageRenderTarget;td.storageMode=MTLStorageModePrivate;
 id<MTLTexture> rt[groups+1];for(auto &a:rt){a=[d newTextureWithDescriptor:td];assert(a);}
 auto offsets=[d newBufferWithLength:256*draws options:MTLResourceStorageModeShared];assert(offsets);
 for(unsigned i=0;i<draws;++i){
  auto p=(float*)((uint8_t*)offsets.contents+256*i);
  p[0]=-1+(i%20)*.1f;p[1]=-1+(i/20)*.2f;p[2]=.1f;p[3]=.2f;
 }
 puts("frame,encode_us,commit_us,wait_us,total_us");
 for(int f=-5;f<frames;f++)@autoreleasepool{
  double a=us();auto cb=[q commandBuffer];
  for(unsigned j=0;j<groups;j++){
   auto rp=[MTLRenderPassDescriptor renderPassDescriptor];
   rp.colorAttachments[0].texture=rt[j];rp.colorAttachments[0].loadAction=MTLLoadActionClear;
   rp.colorAttachments[0].storeAction=MTLStoreActionStore;
   auto enc=[cb renderCommandEncoderWithDescriptor:rp];assert(enc);
   [enc setRenderPipelineState:ps];[enc setVertexBuffer:offsets offset:0 atIndex:0];
   [enc setFragmentTexture:rt[groups] atIndex:0];
   for(unsigned i=0;i<draws;i++){
    [enc setVertexBufferOffset:256*i atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
   }
   [enc endEncoding];
  }
  double b=us();[cb commit];double c=us();[cb waitUntilCompleted];double e=us();
  if(cb.error)fprintf(stderr,"%s\n",cb.error.localizedDescription.UTF8String);
  assert(!cb.error && cb.status==MTLCommandBufferStatusCompleted);
  if(f>=0)printf("%d,%.3f,%.3f,%.3f,%.3f\n",f,b-a,c-b,e-c,e-a);
  if(f==-1){
   std::vector<uint32_t>w(1<<21);uint32_t n=0,calls=0;
   assert(nm_v2_host_test_emit_last_batch_pm4(d,w.data(),w.size(),&n));
   for(unsigned i=0;i<n;){
    auto v=w[i];auto tp=v>>28;assert(tp==4||tp==7);unsigned cnt=v&(tp==4?127:16383);
    if(tp==7&&((v>>16)&127)==0x38)++calls;
    assert(i+1+cnt<=n);i+=1+cnt;
   }
   fprintf(stderr,"PM4 %u words %u draws\n",n,calls);assert(calls==groups*draws);
  }
 }
}}
