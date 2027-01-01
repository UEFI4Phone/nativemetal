// Copyright (c) 2026, UniXNU contributors. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Restricted Metal 4 render recording state. Each draw owns a frozen snapshot;
// replay happens on a legacy MTLRenderCommandEncoder for one render pass.
#pragma once
#import <Metal/Metal.h>
#include <cmath>
#include <cstdint>
#include <vector>
#include <utility>
#include <memory>
#include <cstring>

@protocol NMIndirectRange
- (void)nmDrawIndexed:(MTLPrimitiveType)primitiveType
               indexType:(MTLIndexType)indexType
             indexBuffer:(id<MTLBuffer>)indexBuffer
       indexBufferOffset:(NSUInteger)indexBufferOffset
          indirectBuffer:(id<MTLBuffer>)indirectBuffer
    indirectBufferOffset:(NSUInteger)indirectBufferOffset
              indexBytes:(NSUInteger)indexBytes;
@end
namespace nm4 {
enum class Error { ok, state, foreign, unavailable, invalid, encoding, execution };
static constexpr NSUInteger kRenderMaxBufferBindings = 31;

struct RenderBinding {
    id<MTLBuffer> buffer = nil;
    NSUInteger offset = 0;
    bool bound = false;
    NSUInteger stride = NSUIntegerMax;
};

struct RenderStageBindings {
    uint64_t identity = 0, version = 0;
    std::vector<RenderBinding> buffers;
    std::vector<id<MTLTexture>> textures;
    std::vector<id<MTLSamplerState>> samplers;
};

struct RenderDraw {
    enum class Kind { primitives, indexed };
    size_t offsetEnd = 0;
    Kind kind = Kind::primitives;
    MTLPrimitiveType primitive = MTLPrimitiveTypeTriangle;
    NSUInteger vertexStart = 0;
    NSUInteger vertexCount = 0;
    NSUInteger indexCount = 0;
    MTLIndexType indexType = MTLIndexTypeUInt16;
    size_t indexRef = 0;
    NSUInteger indexBufferOffset = 0, indexBytes = 0;
    size_t indirectRef = 0;
    NSUInteger indirectOffset = 0;
    NSUInteger instanceCount = 1;
    NSInteger baseVertex = 0;
    NSUInteger baseInstance = 0;
};

using RenderUpdate = void (^)(id<MTLRenderCommandEncoder>);
class RenderPass {
    std::vector<std::pair<size_t, RenderUpdate>> updates_;

    id<MTLDevice> dev = nil;
    NSUInteger targetWidth = 0;
    NSUInteger targetHeight = 0;
    RenderBinding vertex_[kRenderMaxBufferBindings] = {};
    RenderBinding fragment_[kRenderMaxBufferBindings] = {};
    id<MTLRenderPipelineState> pipeline_ = nil;
    bool hasViewport_ = false;
    MTLViewport viewport_ = {};
    bool hasScissor_ = false;
    MTLScissorRect scissor_ = {};
    struct Offset {
        NSUInteger offset;
        uint32_t slot;
        bool vertex;
    };
    struct Stream {
        // Only indirect/indexed draws carry resource references. Keep them
        // out of the hot vector so normal draws are trivially relocatable.
        std::vector<id<MTLBuffer>> retained;
        std::vector<RenderDraw> draws;
        std::vector<Offset> offsets;
    };
    std::shared_ptr<Stream> stream = std::make_shared<Stream>();
    RenderStageBindings vertexTable_, fragmentTable_;

    Stream &writeStream() {
        if (stream.use_count() != 1) stream = std::make_shared<Stream>(*stream);
        return *stream;
    }
    void changeBuffer(bool vertex, NSUInteger index, const RenderBinding &next, RenderBinding &old) {
        if (old.buffer == next.buffer && old.stride == next.stride) {
            if (old.offset != next.offset && next.buffer)
                writeStream().offsets.push_back({next.offset, (uint32_t)index, vertex});
            old.offset = next.offset;
            return;
        }
        id<MTLBuffer> buf = next.buffer;
        NSUInteger off = next.offset, stride = next.stride;
        update(^(id<MTLRenderCommandEncoder> e) {
            if (vertex)
                [e setVertexBuffer:buf offset:off attributeStride:stride atIndex:index];
            else
                [e setFragmentBuffer:buf offset:off atIndex:index];
        });
        old = next;
    }
    static bool validPrimitive(MTLPrimitiveType p) {
        return p == MTLPrimitiveTypePoint || p == MTLPrimitiveTypeLine || p == MTLPrimitiveTypeLineStrip ||
               p == MTLPrimitiveTypeTriangle || p == MTLPrimitiveTypeTriangleStrip;
    }
    static Error checkPrimitiveCount(MTLPrimitiveType p, NSUInteger count) {
        if (!validPrimitive(p) || !count) return Error::invalid;
        switch (p) {
            case MTLPrimitiveTypePoint: return Error::ok;
            case MTLPrimitiveTypeLine: return (count >= 2 && !(count % 2)) ? Error::ok : Error::invalid;
            case MTLPrimitiveTypeLineStrip: return count >= 2 ? Error::ok : Error::invalid;
            case MTLPrimitiveTypeTriangle: return (count >= 3 && !(count % 3)) ? Error::ok : Error::invalid;
            case MTLPrimitiveTypeTriangleStrip: return count >= 3 ? Error::ok : Error::invalid;
            default: return Error::invalid;
        }
    }
    Error checkBinding(id<MTLBuffer> buffer, NSUInteger offset, NSUInteger index) const {
        if (!valid() || index >= kRenderMaxBufferBindings) return Error::invalid;
        if (!buffer) return offset == 0 ? Error::ok : Error::invalid;
        if (buffer.device != dev) return Error::foreign;
        if (!buffer.length || offset >= buffer.length || (offset & 3u)) return Error::invalid;
        return Error::ok;
    }
    Error checkDrawState(MTLPrimitiveType primitive, NSUInteger count, NSUInteger instanceCount,
                         NSUInteger baseInstance) const {
        if (!valid()) return Error::unavailable;
        if (!pipeline_) return Error::state;
        Error e = checkPrimitiveCount(primitive, count);
        if (e != Error::ok) return e;
        if (!instanceCount || count > UINT32_MAX || instanceCount > UINT32_MAX ||
            baseInstance > UINT32_MAX - (instanceCount - 1))
            return Error::invalid;
        return Error::ok;
    }
    RenderDraw &snapshot() {
        auto &s = writeStream();
        auto &draw = s.draws.emplace_back();
        draw.offsetEnd = s.offsets.size();
        return draw;
    }

public:
    RenderPass(id<MTLDevice> device, NSUInteger width, NSUInteger height)
        : dev(device), targetWidth(width), targetHeight(height) {}
    // Only Queue can populate these after device and size checks.
private:
    friend class Queue;

public:
    void update(RenderUpdate op) { updates_.emplace_back(stream->draws.size(), [op copy]); }
    bool valid() const { return dev && targetWidth && targetHeight; }
    id<MTLDevice> targetDevice() const { return dev; }
    NSUInteger width() const { return targetWidth; }
    NSUInteger height() const { return targetHeight; }
    bool empty() const { return stream->draws.empty(); }
    const std::vector<RenderDraw> &draws() const { return stream->draws; }

    // Same single-color target contract used by the original Queue::draw path.
    static Error checkColorTarget(id<MTLDevice> device, id<MTLTexture> target) {
        if (!device || !target) return Error::invalid;
        if (target.device != device) return Error::foreign;
        if (target.textureType != MTLTextureType2D || target.sampleCount != 1 ||
            target.pixelFormat != MTLPixelFormatRGBA8Unorm || !(target.usage & MTLTextureUsageRenderTarget) ||
            target.storageMode == MTLStorageModeMemoryless)
            return Error::invalid;
        return Error::ok;
    }
    Error setPipelineState(id<MTLRenderPipelineState> p) {
        if (!valid()) return Error::unavailable;
        if (!p) return Error::invalid;
        if (![p conformsToProtocol:@protocol(MTLRenderPipelineState)] || p.device != dev) return Error::foreign;
        if (pipeline_ != p) update(^(id<MTLRenderCommandEncoder> e) { [e setRenderPipelineState:p]; });
        pipeline_ = p;
        return Error::ok;
    }
    Error setVertexBuffer(id<MTLBuffer> buffer, NSUInteger offset, NSUInteger index) {
        Error e = checkBinding(buffer, offset, index);
        if (e != Error::ok) return e;
        vertex_[index] = {buffer, offset, true};
        if (vertexTable_.buffers.size() <= index || !vertexTable_.buffers[index].bound)
            update(^(id<MTLRenderCommandEncoder> enc) { [enc setVertexBuffer:buffer offset:offset atIndex:index]; });
        return Error::ok;
    }
    Error setFragmentBuffer(id<MTLBuffer> buffer, NSUInteger offset, NSUInteger index) {
        Error e = checkBinding(buffer, offset, index);
        if (e != Error::ok) return e;
        fragment_[index] = {buffer, offset, true};
        if (fragmentTable_.buffers.size() <= index || !fragmentTable_.buffers[index].bound)
            update(^(id<MTLRenderCommandEncoder> enc) { [enc setFragmentBuffer:buffer offset:offset atIndex:index]; });
        return Error::ok;
    }
    Error setViewport(MTLViewport vp) {
        if (!valid()) return Error::unavailable;
        if (!std::isfinite(vp.originX) || !std::isfinite(vp.originY) || !std::isfinite(vp.width) ||
            !std::isfinite(vp.height) || !std::isfinite(vp.znear) || !std::isfinite(vp.zfar))
            return Error::invalid;
        if (!(vp.width > 0.0) || !(vp.height > 0.0)) return Error::invalid;
        if (!std::isfinite(vp.originX + vp.width) || !std::isfinite(vp.originY + vp.height)) return Error::invalid;
        if (vp.znear < 0.0 || vp.zfar > 1.0 || vp.znear > vp.zfar) return Error::invalid;
        if (!hasViewport_ || memcmp(&viewport_, &vp, sizeof(vp)))
            update(^(id<MTLRenderCommandEncoder> enc) { [enc setViewport:vp]; });
        hasViewport_ = true;
        viewport_ = vp;
        return Error::ok;
    }
    Error setScissorRect(MTLScissorRect r) {
        if (!valid()) return Error::unavailable;
        if (!r.width || !r.height) return Error::invalid;
        if (r.x > targetWidth || r.y > targetHeight) return Error::invalid;
        if (r.width > targetWidth - r.x || r.height > targetHeight - r.y) return Error::invalid;
        if (!hasScissor_ || memcmp(&scissor_, &r, sizeof(r)))
            update(^(id<MTLRenderCommandEncoder> enc) { [enc setScissorRect:r]; });
        hasScissor_ = true;
        scissor_ = r;
        return Error::ok;
    }
    Error draw(MTLPrimitiveType primitive, NSUInteger vertexStart, NSUInteger vertexCount, NSUInteger instanceCount = 1,
               NSUInteger baseInstance = 0) {
        Error e = checkDrawState(primitive, vertexCount, instanceCount, baseInstance);
        if (e != Error::ok) return e;
        if (vertexStart > UINT32_MAX - (vertexCount - 1)) return Error::invalid;
        auto &d = snapshot();
        d.kind = RenderDraw::Kind::primitives;
        d.primitive = primitive;
        d.vertexStart = vertexStart;
        d.vertexCount = vertexCount;
        d.instanceCount = instanceCount;
        d.baseInstance = baseInstance;
        return Error::ok;
    }
    // Adapted from DinnerABC #167 17aedcc2 (BSD-2-Clause-Patent).
    // Preserve the caller's index slice through the bounded NMV2 entry point.
    Error drawIndirect(MTLPrimitiveType primitive, id<MTLBuffer> args, NSUInteger off, id<MTLBuffer> indices = nil,
                       NSUInteger start = 0, NSUInteger bytes = 0, MTLIndexType type = MTLIndexTypeUInt16) {
        if (!valid() || !pipeline_) return Error::state;
        if (!validPrimitive(primitive) || !args || (off & 3u)) return Error::invalid;
        if (args.device != dev || (indices && indices.device != dev)) return Error::foreign;
        const NSUInteger required =
            indices ? sizeof(MTLDrawIndexedPrimitivesIndirectArguments) : sizeof(MTLDrawPrimitivesIndirectArguments);
        if (off > args.length || required > args.length - off) return Error::invalid;
        if (indices) {
            NSUInteger stride = type == MTLIndexTypeUInt16 ? 2 : type == MTLIndexTypeUInt32 ? 4 : 0;
            if (!stride || !bytes || start % stride || bytes % stride || start >= indices.length ||
                bytes > indices.length - start)
                return Error::invalid;
        } else if (start || bytes)
            return Error::invalid;
        auto &d = snapshot();
        d.kind = indices ? RenderDraw::Kind::indexed : RenderDraw::Kind::primitives;
        d.primitive = primitive;
        d.indexType = type;
        if (indices) {
            stream->retained.push_back(indices);
            d.indexRef = stream->retained.size();
        }
        d.indexBufferOffset = start;
        d.indexBytes = bytes;
        stream->retained.push_back(args);
        d.indirectRef = stream->retained.size();
        d.indirectOffset = off;
        return Error::ok;
    }
    Error drawIndexed(MTLPrimitiveType primitive, NSUInteger indexCount, MTLIndexType indexType,
                      id<MTLBuffer> indexBuffer, NSUInteger indexBufferOffset, NSUInteger instanceCount = 1,
                      NSInteger baseVertex = 0, NSUInteger baseInstance = 0) {
        Error e = checkDrawState(primitive, indexCount, instanceCount, baseInstance);
        if (e != Error::ok) return e;
        const NSUInteger elem = indexType == MTLIndexTypeUInt16 ? 2 : indexType == MTLIndexTypeUInt32 ? 4 : 0;
        if (!elem || !indexBuffer || baseVertex < INT32_MIN || baseVertex > INT32_MAX) return Error::invalid;
        if (indexBuffer.device != dev) return Error::foreign;
        if (indexBufferOffset % elem) return Error::invalid;
        if (indexCount > NSUIntegerMax / elem) return Error::invalid;
        const NSUInteger bytes = indexCount * elem;
        if (!indexBuffer.length || indexBufferOffset > indexBuffer.length ||
            bytes > indexBuffer.length - indexBufferOffset)
            return Error::invalid;
        auto &d = snapshot();
        d.kind = RenderDraw::Kind::indexed;
        d.primitive = primitive;
        d.indexCount = indexCount;
        d.indexType = indexType;
        stream->retained.push_back(indexBuffer);
        d.indexRef = stream->retained.size();
        d.indexBufferOffset = indexBufferOffset;
        d.instanceCount = instanceCount;
        d.baseVertex = baseVertex;
        d.baseInstance = baseInstance;
        return Error::ok;
    }
};

inline bool replayRenderDraw(id<MTLRenderCommandEncoder> enc, const RenderDraw &d,
                             const std::vector<id<MTLBuffer>> &retained) {
    __unsafe_unretained id<MTLBuffer> indexBuffer = d.indexRef ? retained[d.indexRef - 1] : nil;
    __unsafe_unretained id<MTLBuffer> indirect = d.indirectRef ? retained[d.indirectRef - 1] : nil;
    if (indirect) {
        if (d.kind == RenderDraw::Kind::indexed) {
            // NMV2's allocation can be larger than MTLBuffer.length even when
            // the caller's slice covers the logical tail. Always apply its cap.
            if ([enc respondsToSelector:@selector
                     (nmDrawIndexed:
                          indexType:indexBuffer:indexBufferOffset:indirectBuffer:indirectBufferOffset:indexBytes:)]) {
                [(id<NMIndirectRange>)enc nmDrawIndexed:d.primitive
                                              indexType:d.indexType
                                            indexBuffer:indexBuffer
                                      indexBufferOffset:d.indexBufferOffset
                                         indirectBuffer:indirect
                                   indirectBufferOffset:d.indirectOffset
                                             indexBytes:d.indexBytes];
                return true;
            }
            if (d.indexBytes != indexBuffer.length - d.indexBufferOffset) return false;
            [enc drawIndexedPrimitives:d.primitive
                             indexType:d.indexType
                           indexBuffer:indexBuffer
                     indexBufferOffset:d.indexBufferOffset
                        indirectBuffer:indirect
                  indirectBufferOffset:d.indirectOffset];
        } else {
            [enc drawPrimitives:d.primitive indirectBuffer:indirect indirectBufferOffset:d.indirectOffset];
        }
    } else if (d.kind == RenderDraw::Kind::indexed) {
        if (!indexBuffer) return false;
        [enc drawIndexedPrimitives:d.primitive
                        indexCount:d.indexCount
                         indexType:d.indexType
                       indexBuffer:indexBuffer
                 indexBufferOffset:d.indexBufferOffset
                     instanceCount:d.instanceCount
                        baseVertex:d.baseVertex
                      baseInstance:d.baseInstance];
    } else {
        [enc drawPrimitives:d.primitive
                vertexStart:d.vertexStart
                vertexCount:d.vertexCount
              instanceCount:d.instanceCount
               baseInstance:d.baseInstance];
    }
    return true;
}
}  // namespace nm4
