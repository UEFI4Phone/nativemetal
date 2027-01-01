// Copyright (c) 2026, UniXNU contributors. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#import <Metal/Metal.h>
#include <cstring>

// Input is an already lowered, trusted single-lane
// mesh program, NOT arbitrary AIR. Encode before opening a fresh pass,
// never hoist over earlier draws. Requires tracked buffers on one queue.
namespace nm_mesh {
constexpr NSUInteger budget = 8u << 20;
inline NSError *failure(NSString *reason);
struct Expansion {
    id<MTLBuffer> stream, scratch;
    uint32_t groups;
    id<MTLBuffer> payload;
    id<MTLComputePipelineState> object;
    id<MTLComputePipelineState> pack;
    id<MTLComputePipelineState> generate;
    id<MTLRenderPipelineState> raster;

    // Read once in the completion handler, before reusing this expansion.
    // Never block a render thread on scratch or on the indirect arguments.
    NSError *validateCompleted(id<MTLCommandBuffer> cb) const {
        if (cb.status != MTLCommandBufferStatusCompleted)
            return cb.error ?: failure(@"mesh command buffer not completed");
        uint32_t code;
        std::memcpy(&code, static_cast<const char *>(stream.contents) + 16, sizeof(code));
        switch (code) {
            case 0: return nil;
            case 1: return failure(@"primitive count exceeds two");
            case 2: return failure(@"invalid mesh vertex index");
            case 3: return failure(@"object grid exceeds capacity");
            default: return failure(@"invalid mesh status");
        }
    }

    // Separate serial encoders so tracked scratch writes precede pack reads.
    // If any encoder fails, discard this command buffer rather than drawing.
    NSError *encode(id<MTLCommandBuffer> cb, uint32_t param) const {
        // One object group produces a private payload + active grid size.
        // Children beyond that count emit empty records before any user code.
        if (object) {
            auto o = [cb computeCommandEncoder];
            if (!o) return failure(@"object encoder unavailable");
            [o setComputePipelineState:object];
            [o setBuffer:payload offset:0 atIndex:0];
            [o setBytes:&param length:sizeof(param) atIndex:1];
            [o dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [o endEncoding];
        }
        auto enc = [cb computeCommandEncoder];
        if (!enc) return failure(@"generate encoder unavailable");
        [enc setComputePipelineState:generate];
        [enc setBuffer:scratch offset:0 atIndex:0];
        [enc setBytes:&param length:sizeof(param) atIndex:1];
        if (object) [enc setBuffer:payload offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [enc endEncoding];

        auto compact = [cb computeCommandEncoder];
        if (!compact) return failure(@"pack encoder unavailable");
        [compact setComputePipelineState:pack];
        [compact setBuffer:scratch offset:0 atIndex:0];
        [compact setBuffer:stream offset:0 atIndex:1];
        [compact setBytes:&groups length:sizeof(groups) atIndex:2];
        const uint32_t direct[4] = {groups, 0, 0, 0};
        if (object)
            [compact setBuffer:payload offset:0 atIndex:3];
        else
            [compact setBytes:direct length:sizeof(direct) atIndex:3];
        [compact dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [compact endEncoding];
        return nil;
    }

    void draw(id<MTLRenderCommandEncoder> enc) const {
        [enc setRenderPipelineState:raster];
        [enc setVertexBuffer:stream offset:0 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:stream indirectBufferOffset:0];
    }
};

inline NSString *source() { return @R"(
#include <metal_stdlib>
using namespace metal;
struct MeshGroup { float4 pos[4]; float4 rgba[2]; uchar indices[6]; uint count; };
static_assert(sizeof(MeshGroup)==112,"scratch ABI");
// Avoid atomic append: inter-group completion order is not draw order.
// This favors deterministic results over parallel prefix speed.
kernel void nm_mesh_pack(device const MeshGroup *g [[buffer(0)]],
                    device uint4 *output [[buffer(1)]], constant uint &groups [[buffer(2)]],
                    device const uint4 &grid [[buffer(3)]]) {
    // Invalid records produce an explicit asynchronous failure and cannot
    // dispatch an out-of-bounds indirect read, even after a previous draw.
    output[0]=uint4(0,1,0,0);
    if (grid.x>groups) { output[1]=uint4(3); return; }
    output[1]=uint4(0);
    uint written=0;
    for (uint i=0;i<grid.x;++i) {
        if (g[i].count>2) { output[1]=uint4(1); return; }
        // Duplicate primitive values, never overwrite a shared vertex.
        for (uint p=0;p<g[i].count;++p) {
            for (uint v=0;v<3;++v) {
                uint idx=g[i].indices[p*3+v];
                if (idx>=4) { output[1]=uint4(2); return; }
                output[2+written*2]=as_type<uint4>(g[i].pos[idx]);
                output[3+written*2]=as_type<uint4>(g[i].rgba[p]);
                ++written;
            }
        }
    }
    output[0]=uint4(written,1,0,0);
}
struct MeshVertex { float4 pos [[position]]; float4 rgba [[flat]]; };
vertex MeshVertex nm_mesh_vertex(uint i [[vertex_id]], device const float4 *s [[buffer(0)]]) {
    return {s[2+2*i],s[3+2*i]};
}
)"; }

inline NSError *failure(NSString *reason) {
    return [NSError errorWithDomain:@"NMMeshExpansion" code:1 userInfo:@{NSLocalizedDescriptionKey : reason}];
}

// Two or three allocations per expansion; callers must also debit their aggregate
// in-flight allowance. The first 32 bytes hold indirect arguments + error status.
inline NSError *prepare(id<MTLDevice> device, id<MTLLibrary> library, MTLRenderPipelineColorAttachmentDescriptor *color,
                        NSUInteger groups, NSUInteger available, Expansion &result, bool withObject = false) {
    constexpr NSUInteger stride = 112, expanded = 6 * 32;
    // Bound before multiplying, including the indirect argument header.
    const auto limit = available < budget ? available : budget;
    const NSUInteger fixed = 32 + (withObject ? 16 : 0);
    if (!groups || limit < fixed || groups > (limit - fixed) / (stride + expanded))
        return failure(@"invalid group count or transient budget exceeded");
    const auto bytes = 32 + expanded * groups;
    auto pack = [library newFunctionWithName:@"nm_mesh_pack"];
    auto gen = [library newFunctionWithName:withObject ? @"nm_mesh_child" : @"nm_mesh_generate"];
    auto rd = [MTLRenderPipelineDescriptor new];
    rd.vertexFunction = [library newFunctionWithName:@"nm_mesh_vertex"];
    rd.fragmentFunction = [library newFunctionWithName:@"nm_mesh_fragment"];
    if (!pack || !gen || !rd.vertexFunction || !rd.fragmentFunction || !color)
        return failure(@"incomplete lowered pipeline");
    rd.colorAttachments[0] = color;
    Expansion e{};
    NSError *err = nil;
    if (withObject) {
        auto obj = [library newFunctionWithName:@"nm_mesh_object"];
        if (!obj) return failure(@"missing object kernel");
        e.object = [device newComputePipelineStateWithFunction:obj error:&err];
        if (!e.object) return err ?: failure(@"object pipeline failed");
        e.payload = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
        if (!e.payload) return failure(@"payload allocation failed");
    }
    e.groups = uint32_t(groups);
    e.pack = [device newComputePipelineStateWithFunction:pack error:&err];
    if (!e.pack) return err ?: failure(@"pack pipeline failed");
    e.generate = [device newComputePipelineStateWithFunction:gen error:&err];
    if (!e.generate) return err ?: failure(@"generate pipeline failed");
    e.raster = [device newRenderPipelineStateWithDescriptor:rd error:&err];
    if (!e.raster) return err ?: failure(@"raster pipeline failed");
    e.stream = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    e.scratch = [device newBufferWithLength:stride * groups options:MTLResourceStorageModeShared];
    if (!e.scratch || !e.stream) return failure(@"transient allocation failed");
    result = e;
    return nil;
}
}  // namespace nm_mesh
