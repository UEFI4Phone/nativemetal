// SPDX-License-Identifier: BSD-2-Clause-Patent
// Record from pass begin, not the first ICB: load/clear, ordinary draws on
// both sides and resolve/store must reach a single real render encoder.
static std::atomic<unsigned> nm_icb_draws{};
#if NM_V2_HOST_TEST
extern "C" unsigned nm_icb_test_draws(void) { return nm_icb_draws.load(); }
#endif

@interface NMV2IcbPass : NMV2DeferredRenderCommandEncoder {
@public
    NMV2CommandBuffer *_owner;
    MTLRenderPassDescriptor *_pass;
}
@end

static id<MTLRenderCommandEncoder> nm_icb_record(NMV2CommandBuffer *owner, MTLRenderPassDescriptor *desc) {
    auto e = [NMV2IcbPass new];
    e->_owner = owner;
    e->_device = owner->_device;
    e->_pass = [desc copy];
    e->_ops = [NSMutableArray new];
    return e;
}

@implementation NMV2IcbPass
- (void)setColorStoreAction:(MTLStoreAction)a atIndex:(NSUInteger)i {
    _pass.colorAttachments[i].storeAction = a;
}
- (void)setColorStoreActionOptions:(MTLStoreActionOptions)a atIndex:(NSUInteger)i {
    _pass.colorAttachments[i].storeActionOptions = a;
}
- (void)setDepthStoreAction:(MTLStoreAction)a {
    _pass.depthAttachment.storeAction = a;
}
- (void)setDepthStoreActionOptions:(MTLStoreActionOptions)a {
    _pass.depthAttachment.storeActionOptions = a;
}
- (void)setStencilStoreAction:(MTLStoreAction)a {
    _pass.stencilAttachment.storeAction = a;
}
- (void)setStencilStoreActionOptions:(MTLStoreActionOptions)a {
    _pass.stencilAttachment.storeActionOptions = a;
}
- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    auto cb = _owner;
    _owner = nil;
    MTLRenderPassDescriptor *pass = [_pass copy];
    NSArray *ops = [_ops copy];
    [_ops removeAllObjects];
    __weak NMV2CommandBuffer *weakOwner = cb;
    __block __weak NMV2CmdSegment *weakSegment;
    NSError *invalid = nm_make_error(NM_V2_ERR_INVALID_ARG, @"invalid GPU ICB render pass");
    BOOL ok = [cb _appendDeferredCpuBlit:^BOOL(NMV2DeviceState *st, uint64_t, NSError **error) {
        auto owner = weakOwner;
        auto segment = weakSegment;
        auto into = owner && segment ? nm_icb_child(owner, st) : nil;
        if (!into) {
            if (error) *error = invalid;
            return NO;
        }
        into->_replayingIcb = YES;
        auto e = (NMV2RenderCommandEncoder *)[into renderCommandEncoderWithDescriptor:pass];
        if (!e) {
            if (error) *error = into->_error ?: invalid;
            return NO;
        }
        for (void (^op)(NMV2RenderCommandEncoder *) in ops) {
            op(e);
            if (into->_error) break;
        }
        [e endEncoding];
        if (!nm_icb_finish(into, owner, segment, st, error, invalid)) return NO;
        nm_icb_draws.fetch_add(into->_diagDrawCount);
        return YES;
    }];
    if (!ok)
        nm_v2_icb_error(cb, invalid);
    else
        weakSegment = cb->_segments.lastObject;
}
@end

static void nm_icb_draw(NMV2RenderCommandEncoder *e, NMV2IndirectCommandBuffer *b, NSRange span, id<MTLBuffer> range,
                        NSUInteger offset) {
    auto fail = [&] { [e _recordError:NM_V2_ERR_INVALID_ARG message:@"invalid render ICB, pass or range"]; };
    auto cb = e->_cmdBuf;
    auto store = b->_gpuStore;
    if (!cb || !cb->_replayingIcb || !e->_pipeline || b->_device != cb->_device ||
        b->_desc.commandTypes != MTLIndirectCommandTypeDraw || !store->_gpuEverWritten.load() ||
        !nm_icb_valid_header(store.contents, store.length, b->_gpuHeader))
        return fail();
    if (range) {
        if (![range isKindOfClass:[NMV2Buffer class]] || range.device != b->_device ||
            range.storageMode != MTLStorageModeShared || !range.contents || offset % 4 || offset > range.length ||
            range.length - offset < sizeof(MTLIndirectCommandBufferExecutionRange))
            return fail();
        MTLIndirectCommandBufferExecutionRange r;
        memcpy(&r, (uint8_t *)range.contents + offset, sizeof(r));
        span = NSMakeRange(r.location, r.length);
    }
    if (!nm_v2_icb_check_range(b, span)) return fail();
    std::vector<NmIcbCommand> records(span.length);
    if (span.length)
        memcpy(records.data(), (uint8_t *)store.contents + nm_icb_command_offset(b->_gpuHeader, span.location),
               span.length * sizeof(NmIcbCommand));
    for (const auto &c : records) {
        NmIcbCommand expected{};
        if (c.op) {
            expected.op = NM_ICB_OP_DRAW;
            expected.primitive = c.primitive;
            memcpy(expected.args, c.args, 4 * sizeof(uint32_t));
            auto a = c.args;
            if (c.primitive > MTLPrimitiveTypeTriangleStrip || !a[1] || !a[2] || a[1] > UINT32_MAX - a[0] ||
                a[2] > UINT32_MAX - a[3])
                return fail();
        }
        if (memcmp(&c, &expected, sizeof(c))) return fail();
    }
    for (const auto &c : records)
        if (c.op) {
            [e drawPrimitives:(MTLPrimitiveType)c.primitive
                  vertexStart:c.args[0]
                  vertexCount:c.args[1]
                instanceCount:c.args[2]
                 baseInstance:c.args[3]];
        }
}
