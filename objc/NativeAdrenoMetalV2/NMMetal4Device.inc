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
    if (!d || !desc.maxBufferBindCount || desc.maxBufferBindCount > 31 || desc.maxTextureBindCount ||
        desc.maxSamplerStateBindCount || desc.supportAttributeStrides) {
        if (err)
            *err = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"Metal 4 argument tables hold buffers only, without gaps");
        return nil;
    }
    auto t = [NM4ArgumentTable new];
    t->domain = d;
    t->args = std::make_unique<NM4Core::Arguments>(*d->queue, desc.maxBufferBindCount);
    return t;
}
- (id)newCompilerWithDescriptor:(MTL4CompilerDescriptor *)desc error:(NSError **)err {
    NM4Domain *d = nm4_domain((id<MTLDevice>)self);
    if (!d || !desc || desc.pipelineDataSetSerializer) {
        if (err) *err = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"no Metal 4 compiler with a data set serializer");
        return nil;
    }
    auto c = [NM4Compiler new];
    c->domain = d;
    return c;
}
