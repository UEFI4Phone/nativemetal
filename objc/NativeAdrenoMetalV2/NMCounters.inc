// SPDX-License-Identifier: BSD-2-Clause-Patent
// Counter sampling: the `timestamp` counter set, sampled at stage, dispatch and blit boundaries.
// A sample is the GPU's always-on counter (19.2 MHz) read by the CP once everything before it is finished.
// Results are nanoseconds of the uptime clock, the clock sampleTimestamps:gpuTimestamp: reports.
// Not offered: sampling at draw boundaries, and the utilisation and statistics sets.
// Included by NativeAdrenoMetalV2.mm before NMV2CommandBuffer's implementation.
#include "NMCounterResolveMetallib.h"

// Set with the first sample buffer; until then no pass descriptor is asked for its sample attachments.
static std::atomic<bool> gNmV2CountersUsed{false};

struct NMV2GpuClock {
    uint64_t ticks0, ns0;  // one instant in both clocks
    uint64_t ns(uint64_t t) const {
        if (t == ~0ull) return ~0ull;  // MTLCounterErrorValue: never written
        return t < ticks0 ? ns0 - (ticks0 - t) * 625u / 12u : ns0 + (t - ticks0) * 625u / 12u;
    }
};

@interface NMV2Counter : NSObject <MTLCounter, MTLCounterSet> {
@public
    NSString *_name;
    NSArray *_counters;
}
@end
@implementation NMV2Counter
- (NSString *)name { return _name; }
- (NSArray *)counters { return _counters; }
@end

@interface NMV2CounterSampleBuffer : NMV2Object <MTLCounterSampleBuffer> {
@public
    id<MTLDevice> _device;
    NSString *_label;
    NMV2Buffer *_samples;
    NSUInteger _count;
    MTLStorageMode _storageMode;
    NMV2GpuClock _clock;
}
@end
@implementation NMV2CounterSampleBuffer
+ (const char *)nmV2ReferenceIOGPUClassName { return "IOGPUMetalCounterSampleBuffer"; }
- (id<MTLDevice>)device { return _device; }
- (NSString *)label { return _label; }
- (NSUInteger)sampleCount { return _count; }
- (NSData *)resolveCounterRange:(NSRange)range {
    if (_storageMode == MTLStorageModePrivate || range.location > _count || range.length > _count - range.location) return nil;
    NSMutableData *out = [NSMutableData dataWithLength:range.length * sizeof(MTLCounterResultTimestamp)];
    const uint64_t *raw = (const uint64_t *)_samples.contents + range.location;
    uint64_t *ns = (uint64_t *)out.mutableBytes;
    for (NSUInteger i = 0; i < range.length; ++i) ns[i] = _clock.ns(raw[i]);
    return out;
}
@end

static NSArray<id<MTLCounterSet>> *nm_v2_counter_sets(void) {
    static NSArray *sets;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NMV2Counter *ts = [NMV2Counter new], *set = [NMV2Counter new];
        ts->_name = MTLCommonCounterTimestamp;
        set->_name = MTLCommonCounterSetTimestamp;
        set->_counters = @[ts];
        sets = @[set];
    });
    return sets;
}

// Samples go in at the encoder's boundaries, outside of render passes.
static void nm_v2_counter_sample(NMV2CommandBuffer *cb, id<MTLCounterSampleBuffer> buffer, NSUInteger index) {
    if (!cb || !cb->_batch || index == MTLCounterDontSample || ![(id)buffer isKindOfClass:[NMV2CounterSampleBuffer class]]) return;
    NMV2CounterSampleBuffer *sb = (NMV2CounterSampleBuffer *)buffer;
    int32_t rc = NM_V2_ERR_INVALID_ARG;
    if (index < sb->_count) {
        NMV2Buffer *b = sb->_samples;
        [cb->_retainedObjects addObject:sb];
        [cb->_retainedObjects addObject:b];
        nm_v2_latch_buffer_gpu_written(b);
        rc = nm_v2_batch_write_timestamp(cb->_batch, b->_res.token_id, b->_res.token_generation, b->_res.token_kind,
                                         b->_res.token_flags, index * 8u);
        cb->_hasGpuCommands = YES;
    }
    if (rc != NM_V2_OK) {
        NMV2_LOCK(cb) {
            if (!cb->_error) cb->_error = nm_make_error(rc, @"counter sample index outside the sample buffer");
        }
    }
}

// The samples due when an encoder ends: pairs of sample buffer and index.
static void nm_v2_counter_stop(NMV2CommandBuffer *cb, NSArray *stop) {
    for (NSUInteger i = 0; i + 1u < stop.count; i += 2u) nm_v2_counter_sample(cb, stop[i], [stop[i + 1u] unsignedIntegerValue]);
}
static void nm_v2_counter_add(NSMutableArray *__strong *stop, id<MTLCounterSampleBuffer> buffer, NSUInteger index) {
    if (index == MTLCounterDontSample) return;
    if (!*stop) *stop = [NSMutableArray array];
    [*stop addObject:buffer];
    [*stop addObject:@(index)];
}
static NSArray *nm_v2_counter_start_render(NMV2CommandBuffer *cb, MTLRenderPassDescriptor *desc) {
    NSMutableArray *stop = nil;
    for (NSUInteger i = 0; desc && i < 4u; ++i) {
        MTLRenderPassSampleBufferAttachmentDescriptor *a = desc.sampleBufferAttachments[i];
        if (!a.sampleBuffer) continue;
        // The pass is one piece of work here: both stages begin with it and are over when it is.
        nm_v2_counter_sample(cb, a.sampleBuffer, a.startOfVertexSampleIndex);
        nm_v2_counter_sample(cb, a.sampleBuffer, a.startOfFragmentSampleIndex);
        nm_v2_counter_add(&stop, a.sampleBuffer, a.endOfVertexSampleIndex);
        nm_v2_counter_add(&stop, a.sampleBuffer, a.endOfFragmentSampleIndex);
    }
    return stop;
}
static NSArray *nm_v2_counter_start_compute(NMV2CommandBuffer *cb, MTLComputePassDescriptor *desc) {
    NSMutableArray *stop = nil;
    for (NSUInteger i = 0; desc && i < 4u; ++i) {
        MTLComputePassSampleBufferAttachmentDescriptor *a = desc.sampleBufferAttachments[i];
        if (!a.sampleBuffer) continue;
        nm_v2_counter_sample(cb, a.sampleBuffer, a.startOfEncoderSampleIndex);
        nm_v2_counter_add(&stop, a.sampleBuffer, a.endOfEncoderSampleIndex);
    }
    return stop;
}
static NSArray *nm_v2_counter_start_blit(NMV2CommandBuffer *cb, MTLBlitPassDescriptor *desc) {
    NSMutableArray *stop = nil;
    for (NSUInteger i = 0; desc && i < 4u; ++i) {
        MTLBlitPassSampleBufferAttachmentDescriptor *a = desc.sampleBufferAttachments[i];
        if (!a.sampleBuffer) continue;
        nm_v2_counter_sample(cb, a.sampleBuffer, a.startOfEncoderSampleIndex);
        nm_v2_counter_add(&stop, a.sampleBuffer, a.endOfEncoderSampleIndex);
    }
    return stop;
}

// Reads the GPU counter between two readings of the CPU clock, three times, and keeps the tightest one.
// Kept per device until the CPU slept: the GPU counter goes on then, the uptime clock does not.
static NMV2GpuClock nm_v2_gpu_clock(id<MTLDevice> dev) {
    static os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;
    static const char kKey = 0;
    const auto slept = [] { return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - clock_gettime_nsec_np(CLOCK_UPTIME_RAW); };
    const uint64_t asleep = slept();
    os_unfair_lock_lock(&lock);
    NSData *known = objc_getAssociatedObject(dev, &kKey);
    os_unfair_lock_unlock(&lock);
    uint64_t v[3];
    if (known.length == sizeof(v)) {
        memcpy(v, known.bytes, sizeof(v));
        if (asleep - v[2] < 1000000ull || v[2] - asleep < 1000000ull) return {v[0], v[1]};
    }
    NMV2GpuClock best = {0, 0};
    uint64_t bestSpan = ~0ull;
    id<MTLCommandQueue> q = [dev newCommandQueue];
    NMV2CounterSampleBuffer *sb = [[NMV2CounterSampleBuffer alloc] init];
    sb->_device = dev;
    sb->_samples = (NMV2Buffer *)[dev newBufferWithLength:24 options:MTLResourceStorageModeShared];
    sb->_count = sb->_samples ? 3u : 0u;
    if (sb->_count) memset(sb->_samples.contents, 0xff, 24);
    for (NSUInteger i = 0; q && i < sb->_count; ++i) @autoreleasepool {
        NMV2CommandBuffer *cb = (NMV2CommandBuffer *)[q commandBuffer];
        nm_v2_counter_sample(cb, sb, i);
        const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        [cb commit];
        [cb waitUntilCompleted];
        const uint64_t t1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        const uint64_t ticks = ((const uint64_t *)sb->_samples.contents)[i];
        if (cb.error || ticks == ~0ull || t1 - t0 >= bestSpan) continue;
        bestSpan = t1 - t0;
        best = {ticks, t0 + (t1 - t0) / 2u};
    }
    if (bestSpan != ~0ull) {
        v[0] = best.ticks0;
        v[1] = best.ns0;
        v[2] = asleep;
        os_unfair_lock_lock(&lock);
        objc_setAssociatedObject(dev, &kKey, [NSData dataWithBytes:v length:sizeof(v)], OBJC_ASSOCIATION_RETAIN);
        os_unfair_lock_unlock(&lock);
    }
    return best;
}

#if defined(NM_V2_HOST_TEST)
// The raw ticks (which the host never writes) and the clock of a sample buffer.
extern "C" uint64_t *nm_v2_host_test_counter_ticks(id sampleBuffer, uint64_t *outVa, uint64_t **outClock);
uint64_t *nm_v2_host_test_counter_ticks(id sampleBuffer, uint64_t *outVa, uint64_t **outClock) {
    NMV2CounterSampleBuffer *sb = (NMV2CounterSampleBuffer *)sampleBuffer;
    if (outVa) *outVa = sb->_samples->_res.gpu_va;
    if (outClock) *outClock = &sb->_clock.ticks0;
    return (uint64_t *)sb->_samples.contents;
}
#endif

static id<MTLCounterSampleBuffer> nm_v2_new_counter_sample_buffer(id<MTLDevice> dev, MTLCounterSampleBufferDescriptor *desc, NSError **error) {
    const auto fail = [&](NSInteger code, NSString *why) -> id<MTLCounterSampleBuffer> {
        if (error) *error = [NSError errorWithDomain:@"MTLCounterErrorDomain" code:code userInfo:@{NSLocalizedDescriptionKey : why}];
        return nil;
    };
    // 32 KB is the limit of every Apple family.
    if (!desc || desc.sampleCount == 0u || desc.sampleCount > 32768u / sizeof(MTLCounterResultTimestamp)) {
        return fail(MTLCounterSampleBufferErrorInvalid, @"sampleCount must be between 1 and 4096");
    }
    if (![nm_v2_counter_sets() containsObject:desc.counterSet]) {
        return fail(MTLCounterSampleBufferErrorInvalid, @"only the timestamp counter set is supported");
    }
    NMV2CounterSampleBuffer *sb = [[NMV2CounterSampleBuffer alloc] init];
    sb->_device = dev;
    sb->_label = [desc.label copy];
    sb->_count = desc.sampleCount;
    sb->_storageMode = desc.storageMode;
    sb->_samples = (NMV2Buffer *)[dev newBufferWithLength:sb->_count * 8u options:MTLResourceStorageModeShared];
    if (!sb->_samples) return fail(MTLCounterSampleBufferErrorOutOfMemory, @"out of memory");
    memset(sb->_samples.contents, 0xff, sb->_count * 8u);  // MTLCounterErrorValue
    sb->_clock = nm_v2_gpu_clock(dev);
    gNmV2CountersUsed.store(true, std::memory_order_relaxed);
    return sb;
}

static id<MTLComputePipelineState> nm_v2_counter_resolve_pso(id<MTLDevice> dev) {
    static os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;
    static const char kKey = 0;
    os_unfair_lock_lock(&lock);
    id<MTLComputePipelineState> pso = objc_getAssociatedObject(dev, &kKey);
    os_unfair_lock_unlock(&lock);
    NSError *err = nil;
    for (int fromSource = 0; fromSource < 2 && !pso; ++fromSource) {
        id<MTLLibrary> lib = nil;
        if (fromSource) {
            lib = [dev newLibraryWithSource:@(kNmCounterResolveSource) options:nil error:&err];
        } else if ([(id)dev respondsToSelector:@selector(_newLibraryFromMetallibNSData:error:)]) {
            lib = [(id<NMDsMetallibLoader>)dev _newLibraryFromMetallibNSData:[NSData dataWithBytes:kNmCounterResolveMetallib
                                                                                            length:sizeof(kNmCounterResolveMetallib)]
                                                                       error:&err];
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"nm_counter_resolve"];
        if (fn) pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    }
    if (!pso) {
        nm_v2_oslog_err("counter resolve pipeline failed: %s", err ? err.localizedDescription.UTF8String : "unknown");
        return nil;
    }
    os_unfair_lock_lock(&lock);
    objc_setAssociatedObject(dev, &kKey, pso, OBJC_ASSOCIATION_RETAIN);
    os_unfair_lock_unlock(&lock);
    return pso;
}

static void nm_v2_counter_resolve(NMV2CommandBuffer *cb, id<MTLCounterSampleBuffer> buffer, NSRange range, id<MTLBuffer> dst, NSUInteger offset) {
    NMV2CounterSampleBuffer *sb = [(id)buffer isKindOfClass:[NMV2CounterSampleBuffer class]] ? (NMV2CounterSampleBuffer *)buffer : nil;
    if (!cb || !cb->_batch || range.length == 0u) return;
    NSError *err = nil;
    if (!sb || !dst || range.location > sb->_count || range.length > sb->_count - range.location || (offset & 7u) != 0u ||
        offset > dst.length || range.length * 8u > dst.length - offset) {
        err = nm_make_error(NM_V2_ERR_INVALID_ARG, @"resolveCounters: range outside a buffer");
    } else if (id<MTLComputePipelineState> pso = nm_v2_counter_resolve_pso(cb.device)) {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:sb->_samples offset:range.location * 8u atIndex:0];
        [enc setBuffer:dst offset:offset atIndex:1];
        [enc setBytes:&sb->_clock length:sizeof(sb->_clock) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(range.length, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
    } else {
        err = nm_make_error(NM_V2_ERR_BACKEND, @"resolveCounters: pipeline creation failed");
    }
    if (err) {
        NMV2_LOCK(cb) {
            if (!cb->_error) cb->_error = err;
        }
    }
}

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wobjc-protocol-method-implementation"
@interface NMV2ComputeCommandEncoder (NMCounters)
@end
@implementation NMV2ComputeCommandEncoder (NMCounters)
- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)buffer atSampleIndex:(NSUInteger)index withBarrier:(BOOL)barrier {
    (void)barrier;  // a sample always waits for the work before it
    nm_v2_counter_sample(_cmdBuf, buffer, index);
}
@end
@interface NMV2BlitCommandEncoder (NMCounters)
@end
@implementation NMV2BlitCommandEncoder (NMCounters)
- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)buffer atSampleIndex:(NSUInteger)index withBarrier:(BOOL)barrier {
    (void)barrier;
    nm_v2_counter_sample(_cmdBuf, buffer, index);
}
- (void)resolveCounters:(id<MTLCounterSampleBuffer>)buffer inRange:(NSRange)range
      destinationBuffer:(id<MTLBuffer>)dst destinationOffset:(NSUInteger)offset {
    nm_v2_counter_resolve(_cmdBuf, buffer, range, dst, offset);
}
@end
#pragma clang diagnostic pop
