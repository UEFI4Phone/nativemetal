#include "NMMetal4TensorDevice.inc"
// SPDX-License-Identifier: BSD-2-Clause-Patent
- (id)newMTL4CommandQueue {
    NM4Domain *d = nm4_domain((id<MTLDevice>)self);
    if (!d) {
        NM_V2_NOTE_UNSUPPORTED("");
        return nil;
    }
    auto q = [NM4CommandQueue new];
    q->domain = d;
    return q;
}
- (id)newMTL4CommandQueueWithDescriptor:(MTL4CommandQueueDescriptor *)desc error:(NSError **)err {
    if (!nm_features::metal4() || ![desc isKindOfClass:MTL4CommandQueueDescriptor.class]) {
        if (err) *err = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Metal 4 queue unavailable or invalid descriptor");
        return nil;
    }
    NM4CommandQueue *q = [self newMTL4CommandQueue];
    if (!q) {
        if (err) *err = nm_make_error(NM_V2_ERR_BACKEND, @"Metal 4 legacy queue creation failed");
        return nil;
    }
    q.label = desc.label;
    q->feedbackQueue = desc.feedbackQueue;
    return q;
}
- (id<MTL4CommandAllocator>)newCommandAllocatorWithDescriptor:(MTL4CommandAllocatorDescriptor *)desc
                                                        error:(NSError **)error {
    if (!nm_features::metal4() || ![desc isKindOfClass:MTL4CommandAllocatorDescriptor.class]) {
        if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Metal 4 off or allocator descriptor invalid");
        return nil;
    }
    NM4CommandAllocator *a = (NM4CommandAllocator *)(id)[self newCommandAllocator];
    if (!a) {
        if (error) *error = nm_make_error(NM_V2_ERR_BACKEND, @"allocator unavailable");
        return nil;
    }
    a.label = desc.label;
    return (id<MTL4CommandAllocator>)(id)a;
}
- (id)newCommandAllocator {
    NM4Domain *d = nm4_domain((id<MTLDevice>)self);
    if (!d) {
        NM_V2_NOTE_UNSUPPORTED("");
        return nil;
    }
    auto a = [NM4CommandAllocator new];
    a->domain = d;
    a->pool = std::make_shared<NM4Core::Allocator>(*d->queue);
    return a;
}
- (id)newCommandBuffer {
    NM4Domain *d = nm4_domain((id<MTLDevice>)self);
    if (!d) return nil;
    auto b = [NM4CommandBuffer new];
    b->domain = d;
    b->handle = std::make_shared<NM4Core::Buffer>(*d->queue);
    return b;
}
- (id)newArgumentTableWithDescriptor:(MTL4ArgumentTableDescriptor *)desc error:(NSError **)err {
    NM4Domain *d = nm4_domain((id<MTLDevice>)self);
    if (!d || !desc || desc.maxBufferBindCount > 31 || desc.maxTextureBindCount > 128 ||
        desc.maxSamplerStateBindCount > 16 || desc.initializeBindings ||
        (!desc.maxBufferBindCount && !desc.maxTextureBindCount && !desc.maxSamplerStateBindCount)) {
        if (err) *err = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Metal 4: unsupported Metal4 argument table descriptor");
        return nil;
    }
    auto t = [NM4ArgumentTable new];
    t->domain = d;
    t->supportsStrides = desc.supportAttributeStrides;
    t->args = std::make_unique<NM4Core::Arguments>(*d->queue, desc.maxBufferBindCount, desc.maxTextureBindCount,
                                                   desc.maxSamplerStateBindCount);
    return t;
}
- (id)newCompilerWithDescriptor:(MTL4CompilerDescriptor *)desc error:(NSError **)err {
    NM4Domain *d = nm4_domain((id<MTLDevice>)self);
    if (!d || !desc || ![desc isKindOfClass:MTL4CompilerDescriptor.class] ||
        (desc.pipelineDataSetSerializer && (![(id)desc.pipelineDataSetSerializer isKindOfClass:NM4Serializer.class] ||
                                            ((NM4Serializer *)desc.pipelineDataSetSerializer).device != (id)self))) {
        if (err) *err = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Metal 4 compiler unavailable");
        return nil;
    }
    auto c = [NM4Compiler new];
    c->domain = d;
    c.label = desc.label;
    c.pipelineDataSetSerializer = desc.pipelineDataSetSerializer;
    return c;
}

- (id<MTL4Archive>)newArchiveWithURL:(NSURL *)url error:(NSError **)error {
    if (!nm_features::metal4() || !url.isFileURL || !url.path.length) {
        nm4c::fail(error, @"NMBA: Metal 4 disabled or invalid file URL");
        return nil;
    }
    auto bd = [MTLBinaryArchiveDescriptor new];
    bd.url = url;
    auto ba = [(id<MTLDevice>)self newBinaryArchiveWithDescriptor:bd error:error];
    if (!ba) return nil;
    auto a = [NM4Archive new];
    a.device = (id<MTLDevice>)self;
    a.binary = ba;
    return a;
}
- (id<MTL4PipelineDataSetSerializer>)newPipelineDataSetSerializerWithDescriptor:
    (MTL4PipelineDataSetSerializerDescriptor *)desc {
    if (!nm_features::metal4() || desc.configuration != MTL4PipelineDataSetSerializerConfigurationCaptureBinaries)
        return nil;
    auto ba = [(id<MTLDevice>)self newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:nil];
    if (!ba) return nil;
    auto s = [NM4Serializer new];
    s.device = (id<MTLDevice>)self;
    s.binary = ba;
    return s;
}
