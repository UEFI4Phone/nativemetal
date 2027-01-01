// SPDX-License-Identifier: BSD-2-Clause-Patent
// On with NM_INDIRECT_COMMANDS=1. Submission-time collection adapted from
// XiaoDingSiRen, opd2515 NMV2IndirectCommands.inc. No new submission thread.
static NMV2Buffer *nm_icb_store(NMV2IndirectCommandBuffer *b) {
    if (!nm_features::icb()) return nil;
    NMV2_LOCK(b) {
        if (b->_gpuStore) return b->_gpuStore;
        auto d = b->_desc;
        const NSUInteger allowed =
            MTLIndirectCommandTypeConcurrentDispatch | MTLIndirectCommandTypeConcurrentDispatchThreads;
        if (b->_cpuAccess || !d.commandTypes ||
            ((d.commandTypes & ~allowed) && d.commandTypes != MTLIndirectCommandTypeDraw) || !d.inheritPipelineState ||
            !d.inheritBuffers)
            return nil;
        for (const auto &c : b->_commands)
            if (c.kind != NMV2IcbCommand::kNone) return nil;
        uint64_t bytes = 0;
        if (!nm_icb_make_header(b.size, 0, 0, 0, &b->_gpuHeader, &bytes)) return nil;
        auto store = [b->_device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (![store isKindOfClass:[NMV2Buffer class]] || !store.contents) return nil;
        memset(store.contents, 0, bytes);
        memcpy(store.contents, &b->_gpuHeader, sizeof(b->_gpuHeader));
        static std::atomic<uint64_t> next{1};
        auto token = next.fetch_add(1);
        if (token > UINT32_MAX) return nil;
        b->_gpuToken = (uint32_t)token;
        b->_gpuStore = (NMV2Buffer *)store;
        return b->_gpuStore;
    }
}
static id nm_icb_resource(id resource) {
    if (![resource isKindOfClass:[NMV2IndirectCommandBuffer class]]) return resource;
    return nm_icb_store(resource);
}
static uint64_t nm_icb_handle(id resource) {
    if (!resource) return 0;
    if (![resource isKindOfClass:[NMV2IndirectCommandBuffer class]] || !nm_icb_store(resource))
        [NSException raise:NSInvalidArgumentException format:@"unsupported GPU ICB descriptor or mixed CPU encoding"];
    return ((NMV2IndirectCommandBuffer *)resource)->_gpuToken;
}
// Restrict the mock to a shared, CPU-authored first handle at buffer(0).
// The AIR check is still mandatory: the actual argument can differ at execution.
static BOOL nm_icb_make_grant(id target, uint32_t writes, NMV2Buffer *ab, NSUInteger off, NmIcbGrant *out) {
    NMV2IndirectCommandBuffer *b = target;
    if (!b || !ab || ab.device != b->_device || ab.storageMode != MTLStorageModeShared || !ab.contents ||
        ab->_gpuEverWritten.load() || off > ab.length || ab.length - off < 8)
        return NO;
    uint64_t token;
    memcpy(&token, (uint8_t *)ab.contents + off, 8);
    uint32_t allowed = 1;
    auto types = b->_desc.commandTypes;
    if (types == MTLIndirectCommandTypeDraw) allowed |= 1u << NM_ICB_OP_DRAW;
    if (types & MTLIndirectCommandTypeConcurrentDispatch) allowed |= 1u << NM_ICB_OP_DISPATCH_GROUPS;
    if (types & MTLIndirectCommandTypeConcurrentDispatchThreads) allowed |= 1u << NM_ICB_OP_DISPATCH_THREADS;
    if ((writes & ~allowed) || token != b->_gpuToken || !b->_gpuStore.gpuAddress || b->_gpuStore.gpuAddress % 16)
        return NO;
    *out = {b->_gpuStore.gpuAddress, b->_gpuToken, b->_gpuHeader.command_count};
    return YES;
}
#ifdef NM_V2_HOST_TEST
static std::atomic<unsigned> nm_icb_runs{};
extern "C" unsigned nm_icb_test_runs(void) { return nm_icb_runs.load(); }
extern "C" id nm_icb_test_store(id b) { return nm_icb_resource(b); }
#endif
static NMV2CommandBuffer *nm_icb_child(NMV2CommandBuffer *owner, NMV2DeviceState *st) {
    auto into = [NMV2CommandBuffer new];
    into->_device = owner->_device;
    into->_deviceState = st;
    into->_backendBox = st->_backendBox;
    into->_queue = owner->_queue;
    into->_retainedReferences = YES;
    into->_retainedObjects = [NSMutableArray array];
    into->_waitCond = [NSCondition new];
    for (auto &x : into->_lastDirectAccIdx) x = SIZE_MAX;
    if (nm_v2_batch_create(st->_dev, &into->_batch) != NM_V2_OK) return nil;
    return into;
}
static BOOL nm_icb_finish(NMV2CommandBuffer *into, NMV2CommandBuffer *owner, NMV2CmdSegment *segment,
                          NMV2DeviceState *st, NSError **error, NSError *invalid) {
    auto fail = [&](NSError *why) -> BOOL {
        if (error) *error = why;
        return NO;
    };
    if (into->_hasGpuCommands && ![into _sealCurrentBatchSegment]) return fail(invalid);
    [into _runCommitTimeUboCopies];
    if (into->_error) return fail(into->_error);
    for (NSArray *allocs in owner->_residencySnapshots)
        for (NMV2CmdSegment *s in into->_segments)
            if (s->_batch) nm_v2_apply_residency_allocs_to_batch(s->_batch, allocs);
    if (!into->_sharedArenaDirtyBos.empty())
        nm_v2_resources_mark_cpu_written_batch(st->_dev, into->_sharedArenaDirtyBos.data(),
                                               into->_sharedArenaDirtyBos.size());
    segment->_icbReplay = [into->_segments copy];
    NMV2_LOCK(owner) {
        [owner->_retainedObjects addObject:into];
        owner->_diagDrawCount += into->_diagDrawCount;
        owner->_diagDispatchCount += into->_diagDispatchCount;
    }
    return YES;
}

static void nm_icb_dispatch(NMV2ComputeCommandEncoder *enc, NMV2IndirectCommandBuffer *b, NSRange span,
                            id<MTLBuffer> range, NSUInteger offset) {
    NMV2CommandBuffer *cb = enc->_cmdBuf;
    NMV2Buffer *store = b->_gpuStore;
    auto pipeline = enc->_unspecializedPipeline;
    NSError *invalid = nm_make_error(NM_V2_ERR_INVALID_ARG, @"invalid GPU ICB data or unsupported inherited state");
    if (!cb || cb->_device != b->_device || !pipeline || b->_desc.commandTypes == MTLIndirectCommandTypeDraw ||
        !store->_gpuEverWritten.load(std::memory_order_acquire) || enc->_csTexMaskLo || enc->_csTexMaskHi ||
        enc->_csSampMask || enc->_csVftMask || enc->_stageInRegion || enc->_stageInRegionBuffer ||
        enc->_declaredResources.count || enc->_declaredHeaps.count || enc->_counterStop || enc->_imageblockWidth ||
        enc->_imageblockHeight ||
        (range && (![range isKindOfClass:[NMV2Buffer class]] || range.device != b->_device ||
                   range.storageMode != MTLStorageModeShared || offset % 4 || offset > range.length ||
                   range.length - offset < sizeof(MTLIndirectCommandBufferExecutionRange)))) {
        nm_v2_icb_error(cb, invalid);
        return;
    }
    NSMutableArray *bindings = [NSMutableArray array];
    for (unsigned i = 0; i < kNMV2MaxComputeBufferSlots; i++) {
        if (enc->_boundTransientBuffers[i] || enc->_boundInlineBytes[i] || enc->_threadgroupMemLengths[i]) {
            nm_v2_icb_error(cb, invalid);
            return;
        }
        if (enc->_boundBuffers[i]) [bindings addObject:@[ enc->_boundBuffers[i], @(enc->_boundOffsets[i]), @(i) ]];
    }
    MTLDispatchType type = enc->_dispatchType;
    __weak NMV2CommandBuffer *weakOwner = cb;
    __block __weak NMV2CmdSegment *weakSegment;
    BOOL ok = [cb _appendDeferredCpuBlit:^BOOL(NMV2DeviceState *st, uint64_t, NSError **error) {
    // The deferred CPU segment runs only after the preceding GPU work retires.
#ifdef NM_V2_HOST_TEST
        nm_icb_runs.fetch_add(1);
#endif
        NMV2CommandBuffer *owner = weakOwner;
        NMV2CmdSegment *segment = weakSegment;
        auto fail = [&](NSError *why) -> BOOL {
            if (error) *error = why;
            return NO;
        };
        if (!owner || !segment || !store->_res.cpu_ptr) return fail(invalid);
        NSRange r = span;
        if (range) {
            auto rb = (NMV2Buffer *)range;
            if (!rb->_res.cpu_ptr) return fail(invalid);
            MTLIndirectCommandBufferExecutionRange gpu{};
            memcpy(&gpu, (uint8_t *)rb->_res.cpu_ptr + offset, sizeof(gpu));
            r = NSMakeRange(gpu.location, gpu.length);
        }
        if (!nm_icb_valid_range(r.location, r.length, b->_gpuHeader.command_count)) return fail(invalid);
        NmIcbHeader h;
        memcpy(&h, store->_res.cpu_ptr, sizeof(h));
        if (!nm_icb_valid_header(&h, store.length, b->_gpuHeader)) return fail(invalid);
        std::vector<NmIcbCommand> records(r.length);
        if (r.length)
            memcpy(records.data(), (uint8_t *)store->_res.cpu_ptr + nm_icb_command_offset(h, r.location),
                   r.length * sizeof(NmIcbCommand));
        for (const auto &c : records) {
            NmIcbCommand expected{};
            expected.op = c.op;
            if (c.op) memcpy(expected.args, c.args, 6 * sizeof(uint32_t));
            if (memcmp(&expected, &c, sizeof(c))) return fail(invalid);
            if (!c.op) continue;
            const auto *a = c.args;
            const bool groups = c.op == NM_ICB_OP_DISPATCH_GROUPS;
            if ((!groups && c.op != NM_ICB_OP_DISPATCH_THREADS) ||
                !(b->_desc.commandTypes & (groups ? MTLIndirectCommandTypeConcurrentDispatch
                                                  : MTLIndirectCommandTypeConcurrentDispatchThreads)) ||
                c.pipeline || c.index_buffer || c.depth_stencil || c.state_mask || c.barrier > 1)
                return fail(invalid);
            uint64_t threads = 1;
            for (int j = 0; j < 3; ++j) {
                if (!a[j] || a[j] > 65535 || !a[3 + j] || a[3 + j] > 1024) return fail(invalid);
                threads *= a[3 + j];
            }
            if (threads > pipeline.maxTotalThreadsPerThreadgroup) return fail(invalid);
        }
        auto into = nm_icb_child(owner, st);
        if (!into) return fail(invalid);
        auto e = [into computeCommandEncoderWithDispatchType:type];
        if (!e) return fail(invalid);
        [e setComputePipelineState:pipeline];
        for (NSArray *slot in bindings)
            [e setBuffer:slot[0] offset:[slot[1] unsignedLongLongValue] atIndex:[slot[2] unsignedIntValue]];
        for (const auto &c : records) {
            if (!c.op) continue;
            const auto *a = c.args;
            MTLSize grid = MTLSizeMake(a[0], a[1], a[2]), group = MTLSizeMake(a[3], a[4], a[5]);
            if (c.op == NM_ICB_OP_DISPATCH_THREADS)
                [e dispatchThreads:grid threadsPerThreadgroup:group];
            else
                [e dispatchThreadgroups:grid threadsPerThreadgroup:group];
        }
        [e endEncoding];
        return nm_icb_finish(into, owner, segment, st, error, invalid);
    }];
    if (!ok) {
        nm_v2_icb_error(cb, invalid);
        return;
    }
    weakSegment = cb->_segments.lastObject;
    [enc _resetComputeBatchStateOnSplit];
}

// Ordered CPU operations, never mutate a record while a preceding GPU producer is running.
// Use trusted strides even after validation; never copy an untrusted header into another ICB.
static void nm_icb_copy(NMV2CommandBuffer *cb, NMV2IndirectCommandBuffer *src, NSRange span,
                        NMV2IndirectCommandBuffer *dst, NSUInteger index) {
    NSError *invalid = nm_make_error(NM_V2_ERR_INVALID_ARG, @"bad GPU ICB blit descriptor, header or range");
    if (!cb || !dst || dst->_device != cb->_device || !nm_v2_icb_check_range(dst, NSMakeRange(index, span.length)) ||
        (src && (!src->_gpuStore || src->_device != dst->_device ||
                 src->_desc.commandTypes != dst->_desc.commandTypes || !nm_v2_icb_check_range(src, span))) ||
        !nm_icb_store(dst)) {
        nm_v2_icb_error(cb, invalid);
        return;
    }
    if (!span.length) return;
    nm_v2_latch_buffer_gpu_written(dst->_gpuStore);
    if (dst->_desc.commandTypes == MTLIndirectCommandTypeDraw) cb->_recordIcbRender = YES;
    if (![cb _appendDeferredCpuBlit:^BOOL(NMV2DeviceState *st, uint64_t, NSError **err) {
            auto out = dst->_gpuStore;
            auto in = src ? src->_gpuStore : nil;
            if (!nm_icb_valid_header(out->_res.cpu_ptr, out.length, dst->_gpuHeader) ||
                (src && (!nm_icb_valid_header(in->_res.cpu_ptr, in.length, src->_gpuHeader) ||
                         src->_gpuHeader.stride != dst->_gpuHeader.stride))) {
                if (err) *err = invalid;
                return NO;
            }
            size_t n = span.length * dst->_gpuHeader.stride;
            auto offset = nm_icb_command_offset(dst->_gpuHeader, index);
            auto p = (uint8_t *)out->_res.cpu_ptr + offset;
            if (!src)
                memset(p, 0, n);
            else
                memmove(p, (uint8_t *)in->_res.cpu_ptr + nm_icb_command_offset(src->_gpuHeader, span.location), n);
            // This store is always an owned shared buffer. Use the same
            // coherence notification as NMV2Buffer's owned path on macOS.
            const auto &r = out->_res;
            if (!st || !st->_dev ||
                nm_v2_resource_mark_cpu_written(st->_dev, r.token_id, r.token_generation, r.token_kind,
                                                r.token_flags) != NM_V2_OK) {
                if (err) *err = invalid;
                return NO;
            }
            return YES;
        }])
        nm_v2_icb_error(cb, invalid);
}
