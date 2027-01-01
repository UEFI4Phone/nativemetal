// SPDX-License-Identifier: BSD-2-Clause-Patent
// Apple Metal executes the Metal 4 deferred copy helper, not an emulated byte loop.
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include "../NMMetal4Queue.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>
#ifdef NDEBUG
#error Assertions must stay active
#endif
@interface NMV2Tensor : NSObject {
@public
    id<MTLBuffer> _backingBuffer;
    NSUInteger _rank, _elemSize, _bufferOffset;
    NSInteger _dims[MTL_TENSOR_MAX_RANK], _strides[MTL_TENSOR_MAX_RANK];
}
@end
@implementation NMV2Tensor
@end
#include "../NMMetal4TensorEncode.inc"

static void probe(id<MTLDevice> d, bool padded) {
    auto a = [NMV2Tensor new], b = [NMV2Tensor new];
    for (auto t : {a, b}) {
        t->_backingBuffer = [d newBufferWithLength:1024 options:MTLResourceStorageModeShared];
        assert(t->_backingBuffer);
        t->_rank = 3;
        t->_elemSize = 4;
        t->_bufferOffset = t == a ? 16 : 64;
        t->_dims[0] = 6;
        t->_dims[1] = 4;
        t->_dims[2] = 3;
        t->_strides[0] = 1;
        t->_strides[1] = padded ? (t == a ? 8 : 12) : 6;
        t->_strides[2] = t->_strides[1] * 4;
    }
    auto src = (uint32_t *)a->_backingBuffer.contents;
    auto dst = (uint32_t *)b->_backingBuffer.contents;
    uint32_t expected[256];
    for (unsigned i = 0; i < 256; ++i) {
        src[i] = i * 97 + 1;
        dst[i] = expected[i] = 0xaabbccdd;
    }
    NSInteger ia[] = {padded ? 2 : 0, padded ? 1 : 0, padded ? 1 : 0};
    NSInteger ib[] = {padded ? 1 : 0, padded ? 2 : 0, 0};
    NSInteger len[] = {padded ? 3 : 6, padded ? 2 : 4, padded ? 2 : 3};
    for (int z = 0; z < len[2]; ++z)
        for (int y = 0; y < len[1]; ++y)
            for (int x = 0; x < len[0]; ++x) {
                int i = 4 + ia[0] + x + (ia[1] + y) * (padded ? 8 : 6) + (ia[2] + z) * (padded ? 32 : 24);
                int j = 16 + ib[0] + x + (ib[1] + y) * (padded ? 12 : 6) + (ib[2] + z) * (padded ? 48 : 24);
                expected[j] = src[i];
            }
    auto originA = [[MTLTensorExtents alloc] initWithRank:3 values:ia];
    auto originB = [[MTLTensorExtents alloc] initWithRank:3 values:ib];
    auto size = [[MTLTensorExtents alloc] initWithRank:3 values:len];
    using Q = nm4::Queue;
    auto ok = nm4::Error::ok;
    Q q([d newCommandQueue]);
    auto pool = std::make_shared<Q::Allocator>(q);
    auto cb = std::make_shared<Q::Buffer>(q);
    assert(cb->begin(pool) == ok);
    assert(cb->recordBlit(^(id<MTLBlitCommandEncoder> be) {
        nm_v2_mtl4_encode_copy_tensor(be, (id)a, originA, size, (id)b, originB, size);
    }) == ok);
    assert(cb->end() == ok);
    auto sem = dispatch_semaphore_create(0);
    assert(q.commit(cb, ^(nm4::Error rc, NSError *err) {
        assert(rc == nm4::Error::ok && !err);
        dispatch_semaphore_signal(sem);
    }) == ok);
    assert(!dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)));
    assert(!memcmp(dst, expected, 1024));
    printf("PASS Apple GPU %s: Metal 4 3D %s copy, data + canaries 1024/1024 bytes\n", d.name.UTF8String,
           padded ? "strided subregion" : "dense");
}
int main() {
    @autoreleasepool {
        auto d = MTLCreateSystemDefaultDevice();
        assert(d);
        probe(d, false);
        probe(d, true);
    }
}
