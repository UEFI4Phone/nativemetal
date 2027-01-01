// Copyright (c) 2026, UniXNU contributors. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adapted from DinnerABC #168 (24ffe220), with Metal 4 binding,
// invalid-slice and default-off checks. Uses NMV2 host mock, not hardware.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <cassert>
#include <atomic>
#import <objc/runtime.h>
#include <cstdio>
#include <cstring>
#ifdef NDEBUG
#error Assertions must stay active
#endif
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
@protocol TProbe
- (id<MTLTensor>)nm4_tensorAtIndex:(NSUInteger)slot;
- (void)nm4_commit:(const id<MTL4CommandBuffer> *)batch count:(NSUInteger)n completion:(void (^)(NSError *))done;
- (BOOL)supportsTensors;
@end
static MTLTensorExtents *ext(NSInteger x, NSInteger y) {
    NSInteger dims[] = {x, y};
    return [[MTLTensorExtents alloc] initWithRank:2 values:dims];
}
static bool leased(id<MTLBuffer> buf) {
    auto iv = class_getInstanceVariable(object_getClass(buf), "_gpuEverWritten");
    assert(iv);
    auto p = (const char *)(__bridge const void *)buf + ivar_getOffset(iv);
    return reinterpret_cast<const std::atomic<bool> *>(p)->load(std::memory_order_acquire);
}
static void rejects(void (^body)()) {
    bool rejected = false;
    @try {
        body();
    } @catch (NSException *exc) { rejected = [exc.name isEqualToString:NSInvalidArgumentException]; }
    assert(rejected);
}
int main() {
    @autoreleasepool {
        auto d = nm_v2_create_host_test_device();
        assert(d);
        NSError *err = nil;
        auto dim = ext(4, 3), zero = ext(0, 0), dense = ext(1, 4);
        auto desc = [MTLTensorDescriptor new];
        desc.dataType = MTLTensorDataTypeFloat32;
        desc.usage = MTLTensorUsageCompute;
        desc.resourceOptions = MTLResourceStorageModeShared;
        desc.dimensions = dim;
        auto backing = [d newBufferWithLength:256 options:MTLResourceStorageModeShared];
        assert(backing);
        auto a = [d newTensorWithDescriptor:desc error:&err];
        assert(![(id<TProbe>)d supportsTensors]);
        if (!getenv("NM_METAL4") || strcmp(getenv("NM_METAL4"), "1")) {
            assert(!a && err);
            err = nil;
            assert(![backing newTensorWithDescriptor:desc offset:0 error:&err] && err);
            puts("PASS tensor default off");
            return 0;
        }
        if (!a) NSLog(@"tensor: %@", err);
        assert(a && !err && !a.buffer && a.gpuResourceID._impl);
        float in[12], out[12] = {};
        for (int i = 0; i < 12; i++) in[i] = i * 3.0f + 1.0f;
        [a replaceSliceOrigin:zero sliceDimensions:dim withBytes:in strides:dense];
        [a getBytes:out strides:dense fromSliceOrigin:zero sliceDimensions:dim];
        assert(!memcmp(in, out, sizeof(in)));
        auto size = [d tensorSizeAndAlignWithDescriptor:desc];
        assert(size.size == 48 && size.align == 64);
        desc.strides = ext(1, 8);
        auto b = [backing newTensorWithDescriptor:desc offset:16 error:&err];
        auto alias = [backing newTensorWithDescriptor:desc offset:16 error:&err];
        assert(b && alias && b.buffer == backing && b.bufferOffset == 16 &&
               b.gpuResourceID._impl != alias.gpuResourceID._impl);
        memset(backing.contents, 0xab, 256);
        auto sub = ext(2, 2), origin = ext(1, 1), stride = ext(1, 2);
        float vals[] = {1.0f, 3.5f, -4.f, 2.f}, result[4] = {};
        [b replaceSliceOrigin:origin sliceDimensions:sub withBytes:vals strides:stride];
        [b getBytes:result strides:stride fromSliceOrigin:origin sliceDimensions:sub];
        assert(!memcmp(vals, result, sizeof(vals)));
        auto raw = (float *)backing.contents;
        assert(raw[13] == 1 && raw[14] == 3.5f && raw[21] == -4 && raw[22] == 2);
        for (int i = 0; i < 256; i++)
            if (i < 52 || (i >= 60 && i < 84) || i >= 92) assert(((uint8_t *)raw)[i] == 0xab);
        assert(![backing newTensorWithDescriptor:desc offset:2 error:&err] && err);
        assert(![backing newTensorWithDescriptor:desc offset:224 error:&err] && err);
        assert(![d newTensorWithDescriptor:desc error:&err] && err);
        desc.usage = MTLTensorUsageMachineLearning;
        desc.strides = ext(1, 16);
        assert(![backing newTensorWithDescriptor:desc offset:16 error:&err] && err);
        auto ml = [backing newTensorWithDescriptor:desc offset:0 error:&err];
        assert(ml && !err);
        auto atd = [MTL4ArgumentTableDescriptor new];
        atd.maxBufferBindCount = 2;
        auto at = [d newArgumentTableWithDescriptor:atd error:&err];
        assert(at && !err);
        [at setResource:a.gpuResourceID atBufferIndex:0];
        [at setResource:b.gpuResourceID atBufferIndex:1];
        assert([(id<TProbe>)at nm4_tensorAtIndex:0] == a && [(id<TProbe>)at nm4_tensorAtIndex:1] == b);
        [at setAddress:backing.gpuAddress atIndex:1];
        assert(![(id<TProbe>)at nm4_tensorAtIndex:1]);
        auto overflowStride = ext(1, NSIntegerMax);
        rejects(^{
            float scratch[4];
            [b getBytes:scratch strides:overflowStride fromSliceOrigin:zero sliceDimensions:sub];
        });
        auto queue = [d newMTL4CommandQueue];
        auto cb = [d newCommandBuffer];
        auto alloc = [d newCommandAllocator];
        auto leaseBuffer = [d newBufferWithLength:512 options:MTLResourceStorageModeShared];
        auto leaseTensor = [leaseBuffer newTensorWithDescriptor:desc offset:0 error:&err];
        assert(leaseTensor && !err && !leased(leaseBuffer));
        auto rs = [d newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&err];
        [rs addAllocation:leaseTensor];
        [rs commit];
        assert(rs.allocationCount == 1);
        [cb beginCommandBufferWithAllocator:alloc];
        [cb useResidencySet:rs];
        auto ce = [cb computeCommandEncoder];
        assert(ce);
        rejects(^{
            [ce copyFromTensor:b
                         sourceOrigin:zero
                     sourceDimensions:sub
                             toTensor:alias
                    destinationOrigin:zero
                destinationDimensions:sub];
        });
        rejects(^{
            [ce copyFromTensor:a
                         sourceOrigin:ext(3, 2)
                     sourceDimensions:sub
                             toTensor:b
                    destinationOrigin:zero
                destinationDimensions:sub];
        });
        [ce copyFromTensor:a
                     sourceOrigin:origin
                 sourceDimensions:sub
                         toTensor:b
                destinationOrigin:zero
            destinationDimensions:sub];
        [ce endEncoding];
        [cb endCommandBuffer];
        auto done = dispatch_semaphore_create(0);
        [(id<TProbe>)queue nm4_commit:&cb
                                count:1
                           completion:^(NSError *e) {
                               if (e) NSLog(@"%@", e);
                               assert(!e);
                               dispatch_semaphore_signal(done);
                           }];
        assert(!dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)));
        assert(leased(leaseBuffer) && rs.allocationCount == 1);
        puts("PASS residency set expands tensor wrapper into backing-buffer lease");
        puts("PASS standalone 48B, padded 2x2 view + padding, ML alignment, tensor-RID and rebinding, invalid spans, "
             "ordered copy submit");
    }
}
