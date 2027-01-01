// Copyright (c) 2026, UniXNU contributors. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Reference: sm8750/objc/NativeAdrenoMetalV2/NMV2Metal4CommandQueue.mm.
// Explicit opt-in ObjC++ bridge, not an implementation of the public protocols.
// A queue owns a domain. Recording operations serialize only within that domain.
#pragma once
#import <Metal/Metal.h>
#include "NMMetal4Render.hpp"
#include "NMMetal4RenderPass.hpp"
#include <memory>
#include <array>
#include "NMMetal4Blit.hpp"
#include <mutex>
#include <atomic>
#include <vector>

namespace nm4 {
enum class Phase { idle, recording, sealed, submitted, complete, failed };
using Feedback = void (^)(Error, NSError *);
using BatchFeedback = void (^)(Error, NSError *, CFTimeInterval, CFTimeInterval);
using Operation = bool (^)(id<MTLCommandBuffer>);

// Reuse the device's full pipeline keys (including library contents) and
// existing PSO cache. Never introduce a second cache keyed by function name.
class Compiler {
    id<MTL4PipelineDataSetSerializer> serializer;
    id<MTLDevice> device;
    static void reject(NSError **error) {
        if (error)
            *error = [NSError
                errorWithDomain:@"nm4.compiler"
                           code:static_cast<NSInteger>(Error::invalid)
                       userInfo:@{NSLocalizedDescriptionKey : @"Missing, foreign or incompatible library function"}];
    }
public:
    explicit Compiler(id<MTLDevice> dev, id<MTL4PipelineDataSetSerializer> capture = nil)
        : serializer(capture), device(dev) {}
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
    id<MTLComputePipelineState> computePipeline(MTL4ComputePipelineDescriptor *descriptor,
                                                MTL4CompilerTaskOptions *taskOptions, NSError **error) const;
    id<MTLRenderPipelineState> renderPipeline(MTL4PipelineDescriptor *descriptor, MTL4CompilerTaskOptions *taskOptions,
                                              NSError **error) const;
    id<MTLRenderPipelineState> renderPipelineWithDepthStencil(MTL4PipelineDescriptor *descriptor,
                                                              MTLPixelFormat depthFormat, MTLPixelFormat stencilFormat,
                                                              MTL4CompilerTaskOptions *taskOptions,
                                                              NSError **error) const;
    id<MTL4CompilerTask> renderPipelineAsync(MTL4PipelineDescriptor *descriptor, MTL4CompilerTaskOptions *taskOptions,
                                             id<MTL4Compiler> owner,
                                             MTLNewRenderPipelineStateCompletionHandler completion) const;
    id<MTL4CompilerTask> computePipelineAsync(MTL4ComputePipelineDescriptor *descriptor,
                                              MTL4CompilerTaskOptions *taskOptions, id<MTL4Compiler> owner,
                                              MTLNewComputePipelineStateCompletionHandler completion) const;
};

// Never attach specialization constraints to the shared legacy PSO: its
// compiler cache may return the same object for several Metal 4 descriptors.
inline id<MTLComputePipelineState> legacyDispatchPipeline(id<MTLComputePipelineState>, MTLSize);

class Queue {
    struct Domain {
        std::mutex state, submit;
        id<MTLCommandQueue> queue;
        dispatch_queue_t feedback = dispatch_queue_create("nm4.feedback", DISPATCH_QUEUE_SERIAL);
        id<MTLDevice> device;
        explicit Domain(id<MTLCommandQueue> q)
            : queue(q), device([q respondsToSelector:@selector(device)] ? q.device : nil) {}
    };
    std::shared_ptr<Domain> d;
    using Lock = std::lock_guard<std::mutex>;
public:
    explicit Queue(id<MTLCommandQueue> q) : d(std::make_shared<Domain>(q)) {}
    Queue(const Queue &) = delete;
    dispatch_queue_t feedbackQueue() const { return d->feedback; }
    bool valid() const { return d->queue && d->queue.device; }

    class Allocator {
        friend class Queue;
        std::shared_ptr<Domain> domain;
        uint64_t epoch = 1;
        size_t live = 0, running = 0;
    public:
        explicit Allocator(Queue &owner) : domain(owner.d) {}
        Allocator(const Allocator &) = delete;
        // Everything recorded with it was committed, and the last of it has not reported its end yet.
        bool onlyRunning() const {
            Lock lock(domain->state);
            return live && live == running;
        }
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
    };

    // A retained resource is required as proof of the address, rather than
    // accepting arbitrary VA values. Legacy direct bindings make it resident.
    class Buffer;
    struct Binding {
        id<MTLBuffer> resource = nil;
        NSUInteger offset = 0;
        id<MTLTensor> tensor = nil;
        NSUInteger stride = NSUIntegerMax;
    };
    struct TextureBinding {
        id<MTLTexture> resource = nil;
    };
    struct SamplerBinding {
        id<MTLSamplerState> resource = nil;
    };
    class Arguments {
        friend class Queue;
        friend class Buffer;
        std::shared_ptr<Domain> domain;
        static inline std::atomic<uint64_t> ids{1};
        uint64_t identity = ids.fetch_add(1, std::memory_order_relaxed), version = 1;
        size_t lastBuffer = SIZE_MAX;
        std::vector<Binding> table;
        std::vector<TextureBinding> textures;
        std::vector<SamplerBinding> samplers;
        static constexpr size_t kMaxBuffers = 31;
        static constexpr size_t kMaxTextures = 128;
        static constexpr size_t kMaxSamplers = 16;

    public:
        explicit Arguments(Queue &owner, size_t count) : Arguments(owner, count, 0, 0) {}
        Arguments(Queue &owner, size_t buffers, size_t textureCount, size_t samplerCount) : domain(owner.d) {
            if (buffers > kMaxBuffers || textureCount > kMaxTextures || samplerCount > kMaxSamplers) return;
            table.resize(buffers);
            textures.resize(textureCount);
            samplers.resize(samplerCount);
        }
        Arguments(const Arguments &) = delete;
        // The legacy convenience APIs specify a dense layout, unlike Metal 4 tables.
        bool denseLocked() const {
            for (auto &b : table)
                if (!b.resource) return false;
            for (auto &t : textures)
                if (!t.resource) return false;
            for (auto &s : samplers)
                if (!s.resource) return false;
            return true;
        }
        // A strong live binding identifies its own buffer; no VA-map scan for
        // subsequent offsets into the same buffer. Recheck current VA and size.
        bool changeOffset(size_t i, uint64_t address) {
            Lock lock(domain->state);
            if (i >= table.size() || !address || (address & 3)) return false;
            auto &b = table[i];
            __unsafe_unretained id<MTLBuffer> buf = b.resource;
            if (!buf) return false;
            const uint64_t base = buf.gpuAddress;
            if (!base || address < base || address - base >= buf.length) return false;
            if (b.offset != address - base || b.stride != NSUIntegerMax) {
                b.offset = address - base;
                b.stride = NSUIntegerMax;
                ++version;
                lastBuffer = i;
            }
            return true;
        }
        Error clearBuffer(size_t index) {
            Lock lock(domain->state);
            if (index >= table.size()) return Error::invalid;
            table[index] = {};
            ++version;
            lastBuffer = index;
            return Error::ok;
        }
        Error setAddress(size_t index, id<MTLBuffer> buffer, uint64_t address, NSUInteger bytes,
                         NSUInteger stride = NSUIntegerMax) {
            Lock lock(domain->state);
            if (index >= table.size()) return Error::invalid;
            ++version;
            lastBuffer = index;
            table[index] = {};
            if (!buffer || buffer.device != domain->queue.device) return Error::foreign;
            uint64_t base = buffer.gpuAddress;
            if (!base || address < base || (address & 3) || !bytes || address - base >= buffer.length ||
                bytes != buffer.length - (address - base))
                return Error::invalid;  // legacy setBuffer exposes the entire tail
            table[index] = {buffer, static_cast<NSUInteger>(address - base), nil, stride};
            return Error::ok;
        }
        // Tensor bindings are consumed by ML only. Keep resource nil so an
        // ordinary shader cannot silently interpret a tensor as a buffer.
        Error setTensor(size_t index, id<MTLTensor> tensor) {
            Lock lock(domain->state);
            if (index >= table.size()) return Error::invalid;
            if (!tensor || tensor.device != domain->queue.device) return Error::foreign;
            ++version;
            lastBuffer = index;
            table[index] = {nil, 0, tensor};
            return Error::ok;
        }
        std::vector<id<MTLTensor>> tensorSnapshot(size_t count) const {
            Lock lock(domain->state);
            if (count > table.size()) return {};
            std::vector<id<MTLTensor>> out;
            out.reserve(count);
            for (size_t i = 0; i < count; ++i) out.push_back(table[i].tensor);
            return out;
        }
        id<MTLTensor> tensorAt(size_t index) const {
            Lock lock(domain->state);
            return index < table.size() ? table[index].tensor : nil;
        }
        Error setTexture(size_t index, id<MTLTexture> texture) {
            Lock lock(domain->state);
            if (index >= textures.size()) return Error::invalid;
            ++version;
            lastBuffer = SIZE_MAX;
            textures[index] = {};
            if (!texture || ![texture conformsToProtocol:@protocol(MTLTexture)] ||
                texture.device != domain->queue.device)
                return Error::foreign;
            textures[index] = {texture};
            return Error::ok;
        }
        Error setSampler(size_t index, id<MTLSamplerState> sampler) {
            Lock lock(domain->state);
            if (index >= samplers.size()) return Error::invalid;
            ++version;
            lastBuffer = SIZE_MAX;
            samplers[index] = {};
            if (!sampler || ![sampler conformsToProtocol:@protocol(MTLSamplerState)] ||
                sampler.device != domain->queue.device)
                return Error::foreign;
            samplers[index] = {sampler};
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
        NSMutableOrderedSet<id<MTLResidencySet>> *resident = nil;
        // Coalesce consecutive blits only. Compute, render and events each
        // append an op and therefore force the next blit into a new segment.
        using Blits = std::vector<blit::Command>;
        std::shared_ptr<Blits> tailBlits;
        size_t blitEnd = 0;
        void release(Phase next) {
            resident = nil;
            ops.clear();
            tailBlits.reset();
            blitEnd = 0;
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

        // Queue-owned snapshots preserve binding lifetime on all grid shapes.
        Error compute(id<MTLComputePipelineState> pso, const Arguments &args, NSUInteger groups, NSUInteger width) {
            return computeGrid(pso, args, {groups, 1, 1}, {width, 1, 1}, false, nil, 0, true);
        }
        Error computeGrid(id<MTLComputePipelineState> pso, const Arguments &args, MTLSize grid, MTLSize group,
                          bool exact, id<MTLBuffer> indirect = nil, NSUInteger offset = 0, bool dense = false,
                          std::array<NSUInteger, 31> localBytes = {}) {
            Lock lock(domain->state);
            if (phase != Phase::recording) return Error::state;
            if (args.domain != domain || !pso || pso.device != domain->queue.device) return Error::foreign;
            if (indirect) {
                if (indirect.device != domain->queue.device) return Error::foreign;
                if (exact || (offset & 3u) || offset > indirect.length ||
                    sizeof(MTLDispatchThreadgroupsIndirectArguments) > indirect.length - offset)
                    return Error::invalid;
            } else if (offset)
                return Error::invalid;
            const MTLSize lim = domain->queue.device.maxThreadsPerThreadgroup;
            const auto axis = [exact](NSUInteger n, NSUInteger t, NSUInteger m) {
                if (!n || !t || t > m || t > UINT32_MAX) return false;
                // Both the API extent and PM4's rounded-up extent must fit.
                const NSUInteger count = exact ? 1 + (n - 1) / t : n;
                return count <= UINT32_MAX / t;
            };
            if (!axis(grid.width, group.width, lim.width) || !axis(grid.height, group.height, lim.height) ||
                !axis(grid.depth, group.depth, lim.depth) ||
                group.width > pso.maxTotalThreadsPerThreadgroup / group.height / group.depth ||
                (args.table.empty() && args.textures.empty() && args.samplers.empty()))
                return Error::invalid;
            if (dense && !args.denseLocked()) return Error::invalid;
            bool any = false;
            // A table is as large as the program's largest need, so slots that this kernel does not use are empty.
            for (auto &b : args.table) {
                if (b.tensor) return Error::invalid;
                if (b.resource) any = true;
            }
            for (auto &t : args.textures)
                if (t.resource) any = true;
            for (auto &s : args.samplers)
                if (s.resource) any = true;
            if (!any) return Error::invalid;
            id<MTLComputePipelineState> encodedPSO = legacyDispatchPipeline(pso, group);
            if (!encodedPSO) return Error::invalid;
            auto frozen = args.table;
            auto frozenTextures = args.textures;
            auto frozenSamplers = args.samplers;
            ops.push_back(^bool(id<MTLCommandBuffer> cb) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                if (!enc) return false;
                [enc setComputePipelineState:encodedPSO];
                for (size_t i = 0; i < localBytes.size(); ++i)
                    if (localBytes[i]) [enc setThreadgroupMemoryLength:localBytes[i] atIndex:i];
                for (size_t i = 0; i < frozen.size(); ++i)
                    if (frozen[i].resource) [enc setBuffer:frozen[i].resource offset:frozen[i].offset atIndex:i];
                for (size_t i = 0; i < frozenTextures.size(); ++i)
                    if (frozenTextures[i].resource) [enc setTexture:frozenTextures[i].resource atIndex:i];
                for (size_t i = 0; i < frozenSamplers.size(); ++i)
                    if (frozenSamplers[i].resource) [enc setSamplerState:frozenSamplers[i].resource atIndex:i];
                // DinnerABC #167 17aedcc2; SM8750 53715fa: deferred encoder
                // replay. Keep a strong buffer reference; never read the grid on
                // the host, as preceding GPU work may still be generating it.
                if (indirect)
                    [enc dispatchThreadgroupsWithIndirectBuffer:indirect
                                           indirectBufferOffset:offset
                                          threadsPerThreadgroup:group];
                else if (exact)
                    [enc dispatchThreads:grid threadsPerThreadgroup:group];
                else
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:group];
                [enc endEncoding];
                return true;
            });
            return Error::ok;
        }
        Error recordOrderedSegment(Operation op) {
            Lock lock(domain->state);
            if (phase != Phase::recording) return Error::state;
            if (!op) return Error::invalid;
            ops.push_back([op copy]);
            return Error::ok;
        }
        Error recordBlit(blit::Command command) {
            Lock lock(domain->state);
            if (phase != Phase::recording) return Error::state;
            if (!command) return Error::invalid;
            if (!tailBlits || blitEnd != ops.size()) {
                auto segment = std::make_shared<Blits>();
                ops.push_back(^bool(id<MTLCommandBuffer> cb) {
                    id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
                    if (!enc) return false;
                    for (auto fn : *segment) fn(enc);
                    [enc endEncoding];
                    return true;
                });
                tailBlits = segment;
                blitEnd = ops.size();
            }
            tailBlits->push_back([command copy]);
            return Error::ok;
        }
        Error useResidencySets(NSArray<id<MTLResidencySet>> *sets) {
            Lock lock(domain->state);
            if (phase != Phase::recording) return Error::state;
            if (!sets.count) return Error::ok;
            for (id<MTLResidencySet> set in sets)
                if (set.device != domain->queue.device) return Error::foreign;
            if (!resident) resident = [NSMutableOrderedSet orderedSet];
            [resident addObjectsFromArray:sets];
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

    private:
        Error snapshotLocked(RenderPass &pass, const Arguments *vs, const Arguments *fs) {
            if (phase != Phase::recording) return Error::state;
            if (pass.dev != domain->device) return Error::foreign;
            auto freeze = [&](const Arguments *a, RenderStageBindings &stage, bool vertex) -> Error {
                if (a && a->domain != domain) return Error::foreign;
                if (stage.identity == (a ? a->identity : 0) && (!a || stage.version == a->version)) return Error::ok;
                if (a && a->table.empty() && a->textures.empty() && a->samplers.empty()) return Error::invalid;
                auto apply = [&](size_t i) -> Error {
                    auto &prior = stage.buffers[i];
                    const auto &direct = vertex ? pass.vertex_[i] : pass.fragment_[i];
                    if (a && i < a->table.size()) {
                        const auto &b = a->table[i];
                        if (b.tensor) return Error::invalid;
                        if (b.resource) {
                            if (prior.buffer == b.resource && prior.stride == b.stride) {
                                if (prior.offset != b.offset)
                                    pass.writeStream().offsets.push_back({b.offset, (uint32_t)i, vertex});
                                prior.offset = b.offset;
                            } else
                                pass.changeBuffer(vertex, i, {b.resource, b.offset, true, b.stride}, prior);
                            return Error::ok;
                        }
                    }
                    if (prior.bound) pass.changeBuffer(vertex, i, direct, prior);
                    prior = {};
                    return Error::ok;
                };
                // Only the last slot can differ if there has been one write
                // since this particular pass/stage last observed this table.
                if (a && a->identity == stage.identity && a->version == stage.version + 1 &&
                    a->lastBuffer < a->table.size()) {
                    auto rc = apply(a->lastBuffer);
                    if (rc == Error::ok) stage.version = a->version;
                    return rc;
                }
                const size_t nb = a ? a->table.size() : 0, nt = a ? a->textures.size() : 0,
                             ns = a ? a->samplers.size() : 0;
                stage.buffers.resize(std::max(nb, stage.buffers.size()));
                for (size_t i = 0; i < stage.buffers.size(); ++i)
                    if (apply(i) != Error::ok) return Error::invalid;
                stage.buffers.resize(nb);
                stage.textures.resize(std::max(nt, stage.textures.size()));
                for (size_t i = 0; i < stage.textures.size(); ++i) {
                    id<MTLTexture> t = i < nt ? a->textures[i].resource : nil;
                    if (t != stage.textures[i]) {
                        pass.update(^(id<MTLRenderCommandEncoder> e) {
                            if (vertex)
                                [e setVertexTexture:t atIndex:i];
                            else
                                [e setFragmentTexture:t atIndex:i];
                        });
                        stage.textures[i] = t;
                    }
                }
                stage.textures.resize(nt);
                stage.samplers.resize(std::max(ns, stage.samplers.size()));
                for (size_t i = 0; i < stage.samplers.size(); ++i) {
                    id<MTLSamplerState> sm = i < ns ? a->samplers[i].resource : nil;
                    if (sm != stage.samplers[i]) {
                        pass.update(^(id<MTLRenderCommandEncoder> e) {
                            if (vertex)
                                [e setVertexSamplerState:sm atIndex:i];
                            else
                                [e setFragmentSamplerState:sm atIndex:i];
                        });
                        stage.samplers[i] = sm;
                    }
                }
                stage.samplers.resize(ns);
                stage.identity = a ? a->identity : 0;
                stage.version = a ? a->version : 0;
                return Error::ok;
            };
            auto rc = freeze(vs, pass.vertexTable_, true);
            if (rc != Error::ok) return rc;
            rc = freeze(fs, pass.fragmentTable_, false);
            if (rc != Error::ok) return rc;
            return Error::ok;
        }
        Error replayLocked(MTLRenderPassDescriptor *frozen, const RenderPass &recording) {
            if (!frozen || !recording.valid() || recording.targetDevice() != domain->queue.device)
                return !frozen ? Error::invalid
                               : (recording.targetDevice() != domain->queue.device ? Error::foreign : Error::invalid);
            // Load/clear/store still run when there are no draws.
            bool attachment = false;
            auto check = [&](id<MTLTexture> texture, NSUInteger level = 0) -> Error {
                if (!texture) return Error::ok;
                if (texture.device != domain->queue.device) return Error::foreign;
                if (mipSize(texture.width, level) != recording.width() ||
                    mipSize(texture.height, level) != recording.height())
                    return Error::invalid;
                attachment = true;
                return Error::ok;
            };
            for (NSUInteger i = 0; i < 8; ++i) {
                Error e = check(frozen.colorAttachments[i].texture, frozen.colorAttachments[i].level);
                if (e != Error::ok) return e;
            }
            Error e = check(frozen.depthAttachment.texture, frozen.depthAttachment.level);
            if (e != Error::ok) return e;
            e = check(frozen.stencilAttachment.texture);
            if (e != Error::ok) return e;
            if (!attachment) return Error::invalid;
            if ((frozen.renderTargetWidth && frozen.renderTargetWidth > recording.width()) ||
                (frozen.renderTargetHeight && frozen.renderTargetHeight > recording.height()))
                return Error::invalid;
            MTLRenderPassDescriptor *pass = [frozen copy];
            if (!pass) return Error::unavailable;
            auto commands = recording.stream;
            auto updates = recording.updates_;
            ops.push_back(^bool(id<MTLCommandBuffer> cb) {
                id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
                if (!enc) return false;
                size_t offsetAt = 0;
                size_t pos = 0, at = 0;
                const auto *state = updates.data();
                const auto count = updates.size();
                const auto *changes = commands->offsets.data();
                const auto *items = commands->draws.data();
                const auto n = commands->draws.size();
                while (pos < n) {
                    const auto &draw = items[pos];
                    while (at < count && state[at].first == pos) state[at++].second(enc);
                    ++pos;
                    while (offsetAt < draw.offsetEnd) {
                        const auto &delta = changes[offsetAt++];
                        if (delta.vertex)
                            [enc setVertexBufferOffset:delta.offset atIndex:delta.slot];
                        else
                            [enc setFragmentBufferOffset:delta.offset atIndex:delta.slot];
                    }
                    if (!draw.indirectRef && draw.kind == RenderDraw::Kind::primitives) {
                        [enc drawPrimitives:draw.primitive
                                vertexStart:draw.vertexStart
                                vertexCount:draw.vertexCount
                              instanceCount:draw.instanceCount
                               baseInstance:draw.baseInstance];
                    } else if (!replayRenderDraw(enc, draw, commands->retained)) {
                        [enc endEncoding];
                        return false;
                    }
                }
                while (at < updates.size()) updates[at++].second(enc);
                [enc endEncoding];
                return true;
            });
            return Error::ok;
        }

    public:
        // The two stages share a domain lock. Freeze at draw, not at setArgumentTable or endEncoding.
        Error snapshotTables(RenderPass &pass, const Arguments *vs, const Arguments *fs) {
            Lock lock(domain->state);
            return snapshotLocked(pass, vs, fs);
        }
        // Replay a recorded command list into one legacy render pass. The
        // descriptor is copied on acceptance; attachment parsing stays with
        // the caller so MRT can supply its own frozen pass descriptor.
        Error replayRender(MTLRenderPassDescriptor *frozen, const RenderPass &recording) {
            Lock lock(domain->state);
            if (phase != Phase::recording) return Error::state;
            return replayLocked(frozen, recording);
        }
        // Single full-surface procedural triangle, no depth or attributes.
        // Route it through the ordinary encoder for attachment tracking.
        Error draw(id<MTLRenderPipelineState> pso, id<MTLTexture> target, NSUInteger vertexStart = 0,
                   NSUInteger vertexCount = 3, MTLClearColor clear = MTLClearColorMake(0, 0, 0, 1),
                   const Arguments *vertexArgs = nullptr, const Arguments *fragmentArgs = nullptr) {
            Lock lock(domain->state);
            if (phase != Phase::recording) return Error::state;
            if (!target || !pso || target.device != domain->queue.device || pso.device != domain->queue.device)
                return Error::foreign;
            if (!vertexCount || vertexStart > NSUIntegerMax - vertexCount || vertexCount % 3) return Error::invalid;
            if (target.textureType != MTLTextureType2D || target.sampleCount != 1 ||
                target.pixelFormat != MTLPixelFormatRGBA8Unorm || !(target.usage & MTLTextureUsageRenderTarget) ||
                target.storageMode == MTLStorageModeMemoryless)
                return Error::invalid;
            RenderPass recording(domain->queue.device, target.width, target.height);
            Error e = recording.setPipelineState(pso);
            if (e != Error::ok) return e;
            if ((vertexArgs && !vertexArgs->denseLocked()) || (fragmentArgs && !fragmentArgs->denseLocked()))
                return Error::invalid;
            e = snapshotLocked(recording, vertexArgs, fragmentArgs);
            if (e != Error::ok) return e;
            e = recording.draw(MTLPrimitiveTypeTriangle, vertexStart, vertexCount);
            if (e != Error::ok) return e;
            auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
            auto c = pass.colorAttachments[0];
            c.texture = target;
            c.loadAction = MTLLoadActionClear;
            c.clearColor = clear;
            c.storeAction = MTLStoreActionStore;
            return replayLocked(pass, recording);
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
    Error commitBatch(std::vector<Handle> batch, Feedback done, BatchFeedback detail = nil) {
        return commitBatchWithResidency(nil, std::move(batch), done, detail);
    }
    Error commitBatchWithResidency(NSArray<id<MTLResidencySet>> *queueSets, std::vector<Handle> batch, Feedback done,
                                   BatchFeedback detail = nil) {
        for (id<MTLResidencySet> set in queueSets)
            if (set.device != d->queue.device) return Error::foreign;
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
        // All handles merge into one legacy CB. Bind the union after encoding
        // so NMV2 can lease every sealed segment as well as the current batch.
        // The first handle retains all sets until completion even when the
        // originating queue is released or membership changes immediately.
        if (result == Error::ok) {
            auto &sets = batch.front()->resident;
            if (queueSets.count) {
                if (!sets) sets = [NSMutableOrderedSet orderedSet];
                [sets addObjectsFromArray:queueSets];
            }
            for (size_t i = 1; i < batch.size(); ++i) {
                auto more = batch[i]->resident;
                if (!more.count) continue;
                if (!sets) sets = [NSMutableOrderedSet orderedSet];
                [sets unionOrderedSet:more];
            }
            if (sets.count && ![legacy respondsToSelector:@selector(useResidencySet:)])
                result = Error::unavailable;
            else
                for (id<MTLResidencySet> set in sets) [legacy useResidencySet:set];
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
            if (done || detail) {
                const Error code = ok ? Error::ok : Error::execution;
                const CFTimeInterval start = detail ? finished.GPUStartTime : 0;
                const CFTimeInterval end = detail ? finished.GPUEndTime : 0;
                dispatch_async(ctx->feedback, ^{
                    if (done) done(code, error);
                    if (detail) detail(code, error, start, end);
                });
            }
        }];
        [legacy commit];
        return Error::ok;
    }
};
}  // namespace nm4

#include "NMMetal4Compiler.hpp"
