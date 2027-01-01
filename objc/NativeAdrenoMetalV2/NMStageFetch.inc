// SPDX-License-Identifier: BSD-2-Clause-Patent
// [[stage_in]] that the shader reads itself: compute kernels (MTLStageInputOutputDescriptor,
// setStageInRegion:) and, for NMTessellation.inc, post-tessellation vertex functions. The layout goes to the
// compiler as reserved function constants of a clone of the function; see air_stage_fetch.inc.
// Included by NativeAdrenoMetalV2.mm before NMV2DeviceMethods' implementation.

static NMV2Function *nm_v2_clone_function_for_compile(NMV2Function *src);

static void nm_v2_fetch_constant(NSMutableData *out, uint32_t index, const void *data, size_t size) {
    NmAirFuncConstValue v{};
    static_assert(sizeof(v.data) >= sizeof(NmAirFetchAttribute));
    v.index = index;
    v.type = NM_AIR_FC_UINT32;
    v.size = (uint32_t)size;
    memcpy(v.data, data, size);
    [out appendBytes:&v length:sizeof(v)];
}

// The buffer slots a function and its descriptor leave free, highest first.
struct NMV2FreeSlots {
    uint32_t used = 0;
    explicit NMV2FreeSlots(NMV2Function *fn) {
        for (NMV2Argument *a in [fn _airReflectionArguments]) {
            if (a->_type != MTLArgumentTypeBuffer && a->_type != MTLArgumentTypeVisibleFunctionTable) continue;
            const NSUInteger n = std::max<NSUInteger>(a->_arrayLength, 1u);
            for (NSUInteger i = 0; i < n && a->_index + i < 31u; ++i) used |= 1u << (a->_index + i);
        }
    }
    uint8_t take() {
        const uint32_t left = ~used & 0x7fffffffu;
        if (!left) return 0xffu;
        const uint8_t s = (uint8_t)(31 - __builtin_clz(left));
        used |= 1u << s;
        return s;
    }
};

// Attributes of `fn` with the layout of a vertex or stage input descriptor; both kinds have the same properties.
static BOOL nm_v2_fetch_attributes(id descriptor, NSMutableData *out, uint32_t &buffers, NSError **error) {
    MTLVertexDescriptor *d = (MTLVertexDescriptor *)descriptor;
    for (NSUInteger i = 0; i < 31u; ++i) {
        MTLVertexAttributeDescriptor *a = d.attributes[i];
        if (a.format == MTLVertexFormatInvalid) continue;
        if (a.bufferIndex >= 31u) {
            if (error) *error = nm_make_error(NM_V2_ERR_INVALID_ARG, @"stage input attribute with a bad buffer index");
            return NO;
        }
        MTLVertexBufferLayoutDescriptor *l = d.layouts[a.bufferIndex];
        if (l.stride > UINT32_MAX) {
            if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"a dynamic stride is not supported for stage input fetched by the shader");
            return NO;
        }
        NmAirFetchAttribute f{};
        f.format = (uint8_t)a.format;
        f.buffer = (uint8_t)a.bufferIndex;
        f.step = (uint8_t)l.stepFunction;
        f.offset = (uint32_t)a.offset;
        f.stride = (uint32_t)l.stride;
        f.step_rate = (uint32_t)std::max<NSUInteger>(l.stepRate, 1u);
        buffers |= 1u << f.buffer;
        nm_v2_fetch_constant(out, NM_AIR_FC_FETCH_ATTRIBUTE + (uint32_t)i, &f, sizeof(f));
    }
    return YES;
}

// `fn` with the layout of `descriptor` compiled in, or `fn` itself when there is nothing to fetch.
static NMV2Function *nm_v2_stage_input_function(id<MTLFunction> function, MTLStageInputOutputDescriptor *descriptor, NSError **error) {
    NMV2Function *fn = [(id)function isKindOfClass:[NMV2Function class]] ? (NMV2Function *)function : nil;
    if (!fn || !descriptor) return (NMV2Function *)function;
    NSMutableData *constants = [NSMutableData data];
    uint32_t buffers = 0;
    if (!nm_v2_fetch_attributes(descriptor, constants, buffers, error)) return nil;
    if (constants.length == 0u) return fn;
    NMV2FreeSlots slots(fn);
    slots.used |= buffers;
    NmAirFetchSetup setup{0xffu, 0u, 0xffu, 0xffu};
    for (NSUInteger i = 0; i < 31u; ++i) {
        if ((buffers >> i & 1u) == 0u) continue;
        const MTLStepFunction step = descriptor.layouts[i].stepFunction;
        if (step != MTLStepFunctionThreadPositionInGridXIndexed && step != MTLStepFunctionThreadPositionInGridYIndexed) continue;
        setup.index_buffer = (uint8_t)std::min<NSUInteger>(descriptor.indexBufferIndex, 0xffu);
        setup.index_type = descriptor.indexType == MTLIndexTypeUInt32 ? 2u : 1u;
        if (setup.index_buffer < 31u) slots.used |= 1u << setup.index_buffer;
    }
    setup.region_buffer = slots.take();
    if (setup.region_buffer == 0xffu) {
        if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"stage input needs one free buffer index");
        return nil;
    }
    nm_v2_fetch_constant(constants, NM_AIR_FC_FETCH_SETUP, &setup, sizeof(setup));
    NMV2Function *clone = nm_v2_clone_function_for_compile(fn);
    clone->_fetchConstants = constants;
    clone->_fetchRegionSlot = setup.region_buffer + 1u;
    return clone;
}

#if defined(NM_V2_HOST_TEST)
// The hidden function constants of a pipeline's kernel or vertex function.
extern "C" NSData *nm_v2_host_test_fetch_constants(id pipeline);
NSData *nm_v2_host_test_fetch_constants(id pipeline) {
    return [pipeline isKindOfClass:[NMV2ComputePipelineState class]] ? ((NMV2ComputePipelineState *)pipeline)->_function->_fetchConstants
                                                                     : ((NMV2RenderPipelineState *)pipeline)->_vertexFunction->_fetchConstants;
}
#endif

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wobjc-protocol-method-implementation"
@implementation NMV2ComputeCommandEncoder (NMStageFetch)
- (void)setStageInRegion:(MTLRegion)region {
    const uint32_t r[6] = {(uint32_t)region.origin.x, (uint32_t)region.origin.y, (uint32_t)region.origin.z,
                           (uint32_t)region.size.width, (uint32_t)region.size.height, (uint32_t)region.size.depth};
    _stageInRegion = [NSData dataWithBytes:r length:sizeof(r)];
    _stageInRegionBuffer = nil;
}
- (void)setStageInRegionWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer indirectBufferOffset:(NSUInteger)offset {
    // MTLStageInRegionIndirectArguments has the layout the shader reads.
    _stageInRegionBuffer = indirectBuffer;
    _stageInRegionOffset = offset;
}
// Dispatches with the region in the slot that the kernel leaves free, and gives the slot back.
- (void)_dispatchWithStageInRegion:(void (^)(void))dispatch slot:(uint32_t)slot {
    __unsafe_unretained NMV2Buffer *const buffer = _boundBuffers[slot];
    __unsafe_unretained NMV2TransientBO *const transient = _boundTransientBuffers[slot];
    NSData *const bytes = _boundInlineBytes[slot];
    const uint64_t offset = _boundOffsets[slot], size = _boundSizes[slot];
    const uint32_t bit = 1u << slot, mask = _csBufMask & bit;
    if (_stageInRegionBuffer) {
        [self setBuffer:_stageInRegionBuffer offset:_stageInRegionOffset atIndex:slot];
    } else {
        static const uint32_t none[6] = {};
        [self setBytes:_stageInRegion ? _stageInRegion.bytes : none length:sizeof(none) atIndex:slot];
    }
    dispatch();
    _boundBuffers[slot] = buffer;
    _boundTransientBuffers[slot] = transient;
    _boundInlineBytes[slot] = bytes;
    _boundOffsets[slot] = offset;
    _boundSizes[slot] = size;
    _csBufMask = (_csBufMask & ~bit) | mask;
    _csDirtyBufMask |= bit;
}
- (void)_strideUnsupported {
    if (!_cmdBuf) return;
    NMV2_LOCK(_cmdBuf) {
        if (!_cmdBuf->_error) _cmdBuf->_error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"dynamic attribute strides of compute encoders are not supported");
    }
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    if (stride != MTLAttributeStrideStatic) [self _strideUnsupported];
    [self setBuffer:buffer offset:offset atIndex:index];
}
- (void)setBuffers:(const id<MTLBuffer>[])buffers offsets:(const NSUInteger[])offsets
    attributeStrides:(const NSUInteger[])strides withRange:(NSRange)range {
    for (NSUInteger i = 0; i < range.length; ++i) {
        [self setBuffer:buffers[i] offset:offsets[i] attributeStride:strides[i] atIndex:range.location + i];
    }
}
- (void)setBufferOffset:(NSUInteger)offset attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    if (stride != MTLAttributeStrideStatic) [self _strideUnsupported];
    [self setBufferOffset:offset atIndex:index];
}
- (void)setBytes:(const void *)bytes length:(NSUInteger)length attributeStride:(NSUInteger)stride atIndex:(NSUInteger)index {
    if (stride != MTLAttributeStrideStatic) [self _strideUnsupported];
    [self setBytes:bytes length:length atIndex:index];
}
@end
#pragma clang diagnostic pop

// RGB9E5 has no VFD format on Gen8. Fetch one uint and specialize only
// the matching vertex locations. Normal and archived PSOs call this before
// building their keys. Never mutate the application's library or descriptor.
static MTLRenderPipelineDescriptor *nm_rgb9e5_descriptor(NMV2DeviceState *st, MTLRenderPipelineDescriptor *original,
                                                         NSError **error) {
    auto layout = original.vertexDescriptor;
    if (!layout || ![original.vertexFunction isKindOfClass:[NMV2Function class]]) return original;
    auto source = (NMV2Function *)original.vertexFunction;
    if (source->_patch) return original;  // post-tessellation has a separate fetch path
    uint32_t mask = 0;
    for (NSUInteger i = 0; i < 31; ++i)
        if (layout.attributes[i].format == MTLVertexFormatFloatRGB9E5) mask |= 1u << i;
    if (!mask) return original;
    if (!nm_v2_is_generation_8(nm_v2_state_chip_id(st)) || !nm_v2_fn_has_air_source(source) ||
        source->_fetchConstants.length || source->_functionType != MTLFunctionTypeVertex) {
        if (error) *error = nm_make_error(NM_V2_ERR_UNSUPPORTED, @"RGB9E5 requires A840 AIR vertex specialization");
        return nil;
    }
    auto fn = nm_v2_clone_function_for_compile(source);
    NSMutableData *fc = [NSMutableData data];
    nm_v2_fetch_constant(fc, NM_AIR_FC_RGB9E5_ATTRS, &mask, sizeof(mask));
    fn->_fetchConstants = [fc copy];
    fn->_hasAirCacheKey = NO;
    memset(fn->_airCacheKey, 0, sizeof(fn->_airCacheKey));
    MTLVertexDescriptor *physical = [layout copy];
    for (NSUInteger i = 0; i < 31; ++i)
        if (mask & (1u << i)) physical.attributes[i].format = MTLVertexFormatUInt;
    MTLRenderPipelineDescriptor *d = [original copy];
    d.vertexDescriptor = physical;
    d.vertexFunction = fn;
    return d;
}
