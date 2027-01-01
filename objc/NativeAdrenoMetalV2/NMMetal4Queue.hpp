// Copyright (c) 2026, UniXNU contributors. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Reference: sm8750/objc/NativeAdrenoMetalV2/NMV2Metal4CommandQueue.mm.
// Explicit opt-in ObjC++ bridge, not an implementation of the public protocols.
// A queue owns a domain. Recording operations serialize only within that domain.
#pragma once
#import <Metal/Metal.h>
#include <algorithm>
#include <memory>
#include <mutex>
#include <vector>

namespace nm4 {
enum class Error { ok, state, foreign, unavailable, invalid, encoding, execution };
enum class Phase { idle, recording, sealed, submitted, complete, failed };
using Feedback = void (^)(Error, NSError *);
using Operation = bool (^)(id<MTLCommandBuffer>);

// Reuse the device's full pipeline keys (including library contents) and
// existing PSO cache. Never introduce a second cache keyed by function name.
class Compiler {
    id<MTLDevice> device;
    static void reject(NSError **error) {
        if (error)
            *error = [NSError
                errorWithDomain:@"nm4.compiler"
                           code:static_cast<NSInteger>(Error::invalid)
                       userInfo:@{NSLocalizedDescriptionKey : @"Missing, foreign or incompatible library function"}];
    }

public:
    explicit Compiler(id<MTLDevice> dev) : device(dev) {}
    id<MTLComputePipelineState> compute(id<MTLLibrary> lib, NSString *kernel, NSError **error) const {
        id<MTLFunction> fn = device && lib.device == device && kernel.length ? [lib newFunctionWithName:kernel] : nil;
        if (!fn || fn.functionType != MTLFunctionTypeKernel) {
            reject(error);
            return nil;
        }
        return [device newComputePipelineStateWithFunction:fn error:error];
    }
    id<MTLRenderPipelineState> triangle(id<MTLLibrary> lib, NSString *vertex, NSString *fragment,
                                        NSError **error) const {
        if (!device || lib.device != device || !vertex.length || !fragment.length) {
            reject(error);
            return nil;
        }
        auto vs = [lib newFunctionWithName:vertex];
        auto fs = [lib newFunctionWithName:fragment];
        if (!vs || !fs || vs.functionType != MTLFunctionTypeVertex || fs.functionType != MTLFunctionTypeFragment) {
            reject(error);
            return nil;
        }
        auto desc = [MTLRenderPipelineDescriptor new];
        desc.vertexFunction = vs;
        desc.fragmentFunction = fs;
        desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        return [device newRenderPipelineStateWithDescriptor:desc error:error];
    }
};

class Queue {
    struct Domain {
        std::mutex state, submit;
        id<MTLCommandQueue> queue;
        dispatch_queue_t feedback = dispatch_queue_create("nm4.feedback", DISPATCH_QUEUE_SERIAL);
        explicit Domain(id<MTLCommandQueue> q) : queue(q) {}
    };
    std::shared_ptr<Domain> d;
    using Lock = std::lock_guard<std::mutex>;

public:
    explicit Queue(id<MTLCommandQueue> q) : d(std::make_shared<Domain>(q)) {}
    Queue(const Queue &) = delete;
    bool valid() const { return d->queue && d->queue.device; }

    class Allocator {
        friend class Queue;
        std::shared_ptr<Domain> domain;
        uint64_t epoch = 1;
        size_t live = 0, running = 0;

    public:
        explicit Allocator(Queue &owner) : domain(owner.d) {}
        Allocator(const Allocator &) = delete;
        Error reset() {
            Lock lock(domain->state);
            if (live || epoch == UINT64_MAX) return Error::state;
            ++epoch;
            return Error::ok;
        }
        uint64_t generation() const {
            Lock lock(domain->state);
            return epoch;
        }
        // Everything recorded with it was committed, and the last of it has not reported its end yet.
        bool onlyRunning() const {
            Lock lock(domain->state);
            return live && live == running;
        }
    };

    // A retained resource is required as proof of the address, rather than
    // accepting arbitrary VA values. Legacy direct bindings make it resident.
    class Buffer;
    struct Binding {
        id<MTLBuffer> resource = nil;
        NSUInteger offset = 0;
    };
    class Arguments {
        friend class Queue;
        friend class Buffer;
        std::shared_ptr<Domain> domain;
        std::vector<Binding> table;

    public:
        explicit Arguments(Queue &owner, size_t count) : domain(owner.d), table(count <= 31 ? count : 0) {}
        Arguments(const Arguments &) = delete;
        Error setAddress(size_t index, id<MTLBuffer> buffer, uint64_t address, NSUInteger bytes) {
            Lock lock(domain->state);
            if (index >= table.size()) return Error::invalid;
            table[index] = {};
            if (!buffer || buffer.device != domain->queue.device) return Error::foreign;
            uint64_t base = buffer.gpuAddress;
            if (!base || address < base || (address & 15) || !bytes || address - base >= buffer.length ||
                bytes != buffer.length - (address - base))
                return Error::invalid;  // legacy setBuffer exposes the entire tail
            table[index] = {buffer, static_cast<NSUInteger>(address - base)};
            return Error::ok;
        }
    };
    class Buffer {
        friend class Queue;
        std::shared_ptr<Domain> domain;
        std::shared_ptr<Allocator> pool;
        Phase phase = Phase::idle;
        uint64_t epoch = 0;
        std::vector<Operation> ops;
        void release(Phase next) {
            ops.clear();
            if (pool && phase == Phase::submitted) --pool->running;
            if (pool) --pool->live;
            pool.reset();
            phase = next;
        }

    public:
        explicit Buffer(Queue &owner) : domain(owner.d) {}
        Buffer(const Buffer &) = delete;
        ~Buffer() {
            // Only abandoned recordings can still have a lease: submitted
            // buffers are retained through the completion handler.
            if (pool) {
                Lock lock(domain->state);
                release(Phase::idle);
            }
        }
        Phase status() const {
            Lock lock(domain->state);
            return phase;
        }
        Error begin(const std::shared_ptr<Allocator> &a) {
            Lock lock(domain->state);
            if (!domain->queue) return Error::unavailable;
            if (!a || a->domain != domain) return Error::foreign;
            if (pool) return Error::state;
            pool = a;
            epoch = a->epoch;
            ++a->live;
            phase = Phase::recording;
            return Error::ok;
        }

        // Internal one-dimensional, direct-buffer-only dispatch. The caller
        // supplies a matching dense signature; no indirect pointer resources.
        Error compute(id<MTLComputePipelineState> pso, const Arguments &args, NSUInteger groups, NSUInteger width) {
            Lock lock(domain->state);
            if (phase != Phase::recording) return Error::state;
            if (args.domain != domain || !pso || pso.device != domain->queue.device) return Error::foreign;
            if (!groups || !width || width > pso.maxTotalThreadsPerThreadgroup ||
                width > domain->queue.device.maxThreadsPerThreadgroup.width || groups > UINT32_MAX / width ||
                std::none_of(args.table.begin(), args.table.end(), [](const Binding &b) { return b.resource != nil; }))
                return Error::invalid;
            auto frozen = args.table;
            ops.push_back(^bool(id<MTLCommandBuffer> cb) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (!enc) return false;
                [enc setComputePipelineState:pso];
                // A table is as large as the program's largest need, so slots that this kernel does not use are empty.
                for (size_t i = 0; i < frozen.size(); ++i)
                    if (frozen[i].resource) [enc setBuffer:frozen[i].resource offset:frozen[i].offset atIndex:i];
                [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
                [enc endEncoding];
                return true;
            });
            return Error::ok;
        }
        Error event(id<MTLEvent> ev, uint64_t value, bool signal) {
            Lock lock(domain->state);
            if (phase != Phase::recording) return Error::state;
            // Metal shared events may have no associated device (MTLEvent.h).
            if (!ev || (ev.device != domain->queue.device &&
                        (ev.device || ![ev conformsToProtocol:@protocol(MTLSharedEvent)])))
                return Error::foreign;
            ops.push_back(^bool(id<MTLCommandBuffer> cb) {
                if (signal)
                    [cb encodeSignalEvent:ev value:value];
                else
                    [cb encodeWaitForEvent:ev value:value];
                return true;
            });
            return Error::ok;
        }
        // Single full-surface procedural triangle, no depth or attributes.
        // Route it through the ordinary encoder for attachment tracking.
        Error draw(id<MTLRenderPipelineState> pso, id<MTLTexture> target) {
            Lock lock(domain->state);
            if (phase != Phase::recording) return Error::state;
            if (!target || !pso || target.device != domain->queue.device || pso.device != domain->queue.device)
                return Error::foreign;
            if (target.textureType != MTLTextureType2D || target.sampleCount != 1 ||
                target.pixelFormat != MTLPixelFormatRGBA8Unorm || !(target.usage & MTLTextureUsageRenderTarget) ||
                target.storageMode == MTLStorageModeMemoryless)
                return Error::invalid;
            ops.push_back(^bool(id<MTLCommandBuffer> cb) {
                auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
                auto c = pass.colorAttachments[0];
                c.texture = target;
                c.loadAction = MTLLoadActionClear;
                c.clearColor = MTLClearColorMake(0, 0, 0, 1);
                c.storeAction = MTLStoreActionStore;
                auto enc = [cb renderCommandEncoderWithDescriptor:pass];
                if (!enc) return false;
                [enc setRenderPipelineState:pso];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [enc endEncoding];
                return true;
            });
            return Error::ok;
        }
        Error end() {
            Lock lock(domain->state);
            if (phase != Phase::recording) return Error::state;
            phase = Phase::sealed;
            return Error::ok;
        }
        Error discard() {
            Lock lock(domain->state);
            if (!pool || phase == Phase::submitted) return Error::state;
            release(Phase::idle);
            return Error::ok;
        }
    };
    using Handle = std::shared_ptr<Buffer>;

    // Rejection is synchronous, without callback. Accepted work has one
    // asynchronous feedback per commit, never one wait per encoder.
    Error commit(Handle b, Feedback done) { return commitBatch({b}, done); }
    // One legacy command buffer makes encoding failures atomic. No timeline
    // dependency may require a later command in the same batch to progress.
    Error commitBatch(std::vector<Handle> batch, Feedback done) {
        if (batch.empty() || batch.size() > 256) return Error::invalid;
        Lock order(d->submit);
        {
            Lock lock(d->state);
            for (size_t i = 0; i < batch.size(); ++i) {
                const Handle &b = batch[i];
                if (!b || b->domain != d) return Error::foreign;
                if (b->phase != Phase::sealed || b->epoch != b->pool->epoch) return Error::state;
                for (size_t j = 0; j < i; ++j)
                    if (batch[j] == b) return Error::invalid;
            }
            for (const auto &b : batch) {
                b->phase = Phase::submitted;
                ++b->pool->running;
            }
        }
        id<MTLCommandBuffer> legacy = [d->queue commandBuffer];
        Error result = legacy ? Error::ok : Error::unavailable;
        for (const auto &b : batch) {
            if (result != Error::ok) break;
            for (Operation op : b->ops) {
                if (!op(legacy)) {
                    result = Error::encoding;
                    break;
                }
            }
        }
        if (result != Error::ok) {
            Lock lock(d->state);
            for (const auto &b : batch) b->release(Phase::failed);
            return result;
        }
        auto ctx = d;
        [legacy addCompletedHandler:^(id<MTLCommandBuffer> finished) {
            NSError *error = finished.error;
            bool ok = !error && finished.status == MTLCommandBufferStatusCompleted;
            {
                Lock lock(ctx->state);
                for (const auto &b : batch) b->release(ok ? Phase::complete : Phase::failed);
            }
            if (done) dispatch_async(ctx->feedback, ^{ done(ok ? Error::ok : Error::execution, error); });
        }];
        [legacy commit];
        return Error::ok;
    }
};
}  // namespace nm4
