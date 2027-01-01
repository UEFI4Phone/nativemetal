// SPDX-License-Identifier: BSD-2-Clause-Patent
// Real Apple GPU: exercise the same selector bodies used by NM4Encoder.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../NMMetal4Queue.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>
#ifdef NDEBUG
#error Assertions must stay active
#endif
using namespace nm4;
static void nm4_require(bool ok, NSString *why) {
    if (!ok) [NSException raise:NSInvalidArgumentException format:@"%@", why];
}
static void nm4_check(nm4::Error e) { nm4_require(e == Error::ok, @"record failed"); }
@interface QAOwner : NSObject {
@public
    Queue::Handle handle;
}
@property (nonatomic, strong) id<MTLDevice> device;
@end
@implementation QAOwner
@end
@interface QAEncoder : NSObject {
@public
    QAOwner *owner;
    id<MTLTexture> color;
}
@end
@implementation QAEncoder
#include "../NMMetal4Blit.inc"
@end
static void rejects(void (^body)()) {
    bool rejected = false;
    @try {
        body();
    } @catch (NSException *e) { rejected = [e.name isEqualToString:NSInvalidArgumentException]; }
    assert(rejected);
}
static void waitDone(dispatch_semaphore_t s) {
    assert(!dispatch_semaphore_wait(s, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)));
}
int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        assert(dev);
        NSError *err = nil;
        auto lib =
            [dev newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; kernel void add(device uint "
                                      @"*x[[buffer(0)]],uint i[[thread_position_in_grid]]){x[i]+=0x01010101u;}"
                              options:nil
                                error:&err];
        assert(lib && !err);
        auto ps = nm4::Compiler(dev).compute(lib, @"add", &err);
        assert(ps && !err);
        Queue q([dev newCommandQueue]);
        auto pool = std::make_shared<Queue::Allocator>(q);
        auto handle = std::make_shared<Queue::Buffer>(q);
        auto t = [QAEncoder new];
        t->owner = [QAOwner new];
        t->owner->handle = handle;
        t->owner.device = dev;
        id<MTL4ComputeCommandEncoder> e = (id)t;
        auto input = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        auto out = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        auto staging = [dev newBufferWithLength:4096 options:MTLResourceStorageModePrivate];
        assert(input && out && staging);
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                     width:8
                                                                    height:8
                                                                 mipmapped:YES];
        td.storageMode = MTLStorageModePrivate;
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        auto a = [dev newTextureWithDescriptor:td], b = [dev newTextureWithDescriptor:td];
        assert(a && b && a.mipmapLevelCount == 4);
        auto origin = MTLOriginMake(0, 0, 0);
        auto size = MTLSizeMake(8, 8, 1);
        rejects(^{ [e fillBuffer:out range:NSMakeRange(0, 16) value:1]; });
        assert(handle->begin(pool) == Error::ok);
        rejects(^{ [e fillBuffer:out range:NSMakeRange(NSUIntegerMax, 1) value:1]; });
        rejects(^{ [e copyFromBuffer:input sourceOffset:0 toBuffer:input destinationOffset:4 size:8]; });
        rejects(^{ [e copyFromBuffer:input sourceOffset:4092 toBuffer:out destinationOffset:0 size:8]; });
        rejects(^{
            [e copyFromTexture:a
                      sourceSlice:0
                      sourceLevel:0
                     sourceOrigin:origin
                       sourceSize:size
                        toTexture:b
                 destinationSlice:0
                 destinationLevel:0
                destinationOrigin:MTLOriginMake(1, 0, 0)];
        });
        rejects(^{
            [e copyFromTexture:a
                     sourceSlice:0
                     sourceLevel:4
                       toTexture:b
                destinationSlice:0
                destinationLevel:0
                      sliceCount:1
                      levelCount:1];
        });
        rejects(^{
            [e copyFromBuffer:input
                       sourceOffset:0
                  sourceBytesPerRow:16
                sourceBytesPerImage:0
                         sourceSize:size
                          toTexture:b
                   destinationSlice:0
                   destinationLevel:0
                  destinationOrigin:origin];
        });
        rejects(^{
            [e copyFromBuffer:input
                       sourceOffset:0
                  sourceBytesPerRow:256
                sourceBytesPerImage:0
                         sourceSize:size
                          toTexture:b
                   destinationSlice:0
                   destinationLevel:0
                  destinationOrigin:origin
                            options:MTLBlitOptionDepthFromDepthStencil];
        });
        rejects(^{
            [e copyFromTexture:a
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:origin
                              sourceSize:size
                                toBuffer:out
                       destinationOffset:2048
                  destinationBytesPerRow:512
                destinationBytesPerImage:0];
        });
        t->color = a;
        rejects(^{ [e generateMipmapsForTexture:a]; });
        t->color = nil;
        [e fillBuffer:input range:NSMakeRange(0, 4096) value:40];
        [e fillBuffer:out range:NSMakeRange(0, 4096) value:0xA5];
        Queue::Arguments args(q, 1);
        assert(args.setAddress(0, input, input.gpuAddress, 4096) == Error::ok);
        assert(handle->compute(ps, args, 32, 32) == Error::ok);
        [e copyFromBuffer:input sourceOffset:0 toBuffer:staging destinationOffset:0 size:4096];
        [e copyFromBuffer:staging
                   sourceOffset:0
              sourceBytesPerRow:256
            sourceBytesPerImage:0
                     sourceSize:size
                      toTexture:a
               destinationSlice:0
               destinationLevel:0
              destinationOrigin:origin];
        [e generateMipmapsForTexture:a];
        [e copyFromTexture:a toTexture:b];
        [e copyFromTexture:b
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:origin
                          sourceSize:size
                            toBuffer:out
                   destinationOffset:0
              destinationBytesPerRow:256
            destinationBytesPerImage:0];
        // Disturb the smallest mip before restoring it via the slice/level selector.
        [e copyFromBuffer:out
                   sourceOffset:3072
              sourceBytesPerRow:256
            sourceBytesPerImage:0
                     sourceSize:MTLSizeMake(1, 1, 1)
                      toTexture:b
               destinationSlice:0
               destinationLevel:3
              destinationOrigin:origin];
        [e copyFromTexture:a
                 sourceSlice:0
                 sourceLevel:1
                   toTexture:b
            destinationSlice:0
            destinationLevel:1
                  sliceCount:1
                  levelCount:3];
        [e copyFromTexture:b
                         sourceSlice:0
                         sourceLevel:3
                        sourceOrigin:origin
                          sourceSize:MTLSizeMake(1, 1, 1)
                            toBuffer:out
                   destinationOffset:2048
              destinationBytesPerRow:256
            destinationBytesPerImage:0
                             options:MTLBlitOptionNone];
        [e copyFromBuffer:out
                   sourceOffset:3072
              sourceBytesPerRow:256
            sourceBytesPerImage:0
                     sourceSize:MTLSizeMake(2, 2, 1)
                      toTexture:a
               destinationSlice:0
               destinationLevel:0
              destinationOrigin:origin];
        [e copyFromTexture:a
                  sourceSlice:0
                  sourceLevel:0
                 sourceOrigin:origin
                   sourceSize:MTLSizeMake(2, 2, 1)
                    toTexture:b
             destinationSlice:0
             destinationLevel:0
            destinationOrigin:MTLOriginMake(3, 4, 0)];
        [e copyFromTexture:b
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 4, 0)
                          sourceSize:MTLSizeMake(8, 2, 1)
                            toBuffer:out
                   destinationOffset:2560
              destinationBytesPerRow:256
            destinationBytesPerImage:0];
        assert(handle->compute(ps, args, 32, 32) == Error::ok);
        [e copyFromBuffer:input
                   sourceOffset:256
              sourceBytesPerRow:256
            sourceBytesPerImage:0
                     sourceSize:MTLSizeMake(4, 1, 1)
                      toTexture:b
               destinationSlice:0
               destinationLevel:0
              destinationOrigin:origin
                        options:MTLBlitOptionNone];
        [e copyFromTexture:b
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:origin
                          sourceSize:MTLSizeMake(8, 1, 1)
                            toBuffer:out
                   destinationOffset:2304
              destinationBytesPerRow:256
            destinationBytesPerImage:0];
        assert(handle->end() == Error::ok);
        rejects(^{ [e fillBuffer:out range:NSMakeRange(0, 4) value:0]; });
        auto sem = dispatch_semaphore_create(0);
        assert(q.commit(handle, ^(Error rc, NSError *error) {
            if (error) NSLog(@"%@", error);
            assert(rc == Error::ok && !error);
            dispatch_semaphore_signal(sem);
        }) == Error::ok);
        waitDone(sem);
        auto bytes = (uint8_t *)out.contents;
        for (unsigned i = 0; i < 4096; i++) {
            const bool regionRow = i >= 2560 && i < 3072 && i % 256 < 32 && (i % 256 < 12 || i % 256 >= 20);
            const unsigned expected =
                regionRow || (i < 2048 && i % 256 < 32) || (i >= 2048 && i < 2052) || (i >= 2320 && i < 2336) ? 41
                : (i >= 2304 && i < 2320)                                                                     ? 42
                                                                                                              : 0xA5;
            if (bytes[i] != expected) fprintf(stderr, "byte %u got %u expected %u\n", i, bytes[i], expected);
            assert(bytes[i] == expected);
        }
        assert(pool->reset() == Error::ok);
        puts("PASS: 10 Metal4 blit selectors, 4096/4096 bytes, ordered blit-compute-blit-compute-blit, 11 rejections");
    }
}
