// Copyright (c) 2026, UniXNU contributors. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Foundation/Foundation.h>
#include "../NMMeshExpansion.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>
using namespace nm_mesh;

static void check(NSError *err) {
    if (err) {
        fprintf(stderr, "%s\n", err.description.UTF8String);
        exit(1);
    }
}

int main() {
    @autoreleasepool {
        auto d = MTLCreateSystemDefaultDevice();
        auto q = [d newCommandQueue];
        assert(q);
        printf("Mac GPU: %s\n", d.name.UTF8String);
        NSError *err = nil;
        auto src = [source() stringByAppendingString:@R"(
struct V { float4 pos [[position]]; };
struct P { float4 rgba [[flat]]; };
using Tri = metal::mesh<V,P,4,2,topology::triangle>;
inline void emitMesh(Tri out,uint i,uint n) {
    float dx=float(i)*.125;
    out.set_vertex(0,V{float4(-.75+dx,-.75,0,1)});
    out.set_vertex(1,V{float4(.75+dx,-.75,0,1)});
    out.set_vertex(2,V{float4(-.75+dx,.75,0,1)});
    out.set_vertex(3,V{float4(.75+dx,.75,0,1)});
    out.set_primitive(0,P{float4(1,.25*i,0,.5)});
    out.set_primitive(1,P{float4(0,.25*i,1,.5)});
    out.set_index(0,0); out.set_index(1,1); out.set_index(2,2);
    out.set_index(3,2); out.set_index(4,1); out.set_index(5,3);
    out.set_primitive_count(i!=1 ? n : 0);
}
[[mesh]] void nativeMesh(Tri out,uint i [[threadgroup_position_in_grid]],constant uint &n [[buffer(0)]]) {
    emitMesh(out,i,n);
}
struct Payload { uint primitives; };
[[object]] void parentObject(object_data Payload &payload [[payload]],
                         mesh_grid_properties grid, constant uint &n [[buffer(0)]]) {
    payload.primitives=2;
    grid.set_threadgroups_per_grid(uint3(n,1,1));
}
[[mesh]] void meshChild(Tri out,uint i [[threadgroup_position_in_grid]],
                           const object_data Payload &payload [[payload]]) {
    emitMesh(out,i,payload.primitives);
}
inline void generate(uint i,device MeshGroup *buf,uint n) {
    float dx=float(i)*.125;
    device MeshGroup &s=buf[i];
    s.count=i==1 ? 0 : n;
    s.indices[0]=0; s.indices[1]=1; s.indices[2]=2;
    s.indices[3]=2; s.indices[4]=1; s.indices[5]=3;
    s.rgba[0]=float4(1,.25*i,0,.5);
    s.rgba[1]=float4(0,.25*i,1,.5);
    s.pos[3]=float4(.75+dx,.75,0,1);
    s.pos[0]=float4(-.75+dx,-.75,0,1);
    s.pos[1]=float4(.75+dx,-.75,0,1);
    s.pos[2]=float4(-.75+dx,.75,0,1);
}
kernel void nm_mesh_generate(uint i [[threadgroup_position_in_grid]],device MeshGroup *buf [[buffer(0)]],
                        constant uint &n [[buffer(1)]]) {
    generate(i,buf,n);
    if (n==99) { buf[i].count=1; buf[i].indices[1]=4; } // inject malformed output
}
kernel void nm_mesh_object(device uint4 &payload [[buffer(0)]],constant uint &n [[buffer(1)]]) {
    payload=uint4(n,2,0,0);
}
kernel void nm_mesh_child(uint i [[threadgroup_position_in_grid]],device MeshGroup *buf [[buffer(0)]],
                     device const uint4 &payload [[buffer(2)]]) {
    if (i>=payload.x) { buf[i].count=0; return; }
    generate(i,buf,payload.y);
}
fragment float4 nm_mesh_fragment(MeshVertex in [[stage_in]]) { return in.rgba; }
)"];
        auto lib = [d newLibraryWithSource:src options:nil error:&err];
        if (!lib) check(err);
        auto desc = [MTLMeshRenderPipelineDescriptor new];
        desc.meshFunction = [lib newFunctionWithName:@"nativeMesh"];
        desc.fragmentFunction = [lib newFunctionWithName:@"nm_mesh_fragment"];
        auto col = desc.colorAttachments[0];
        col.pixelFormat = MTLPixelFormatRGBA8Unorm;
        col.blendingEnabled = YES;
        col.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
        col.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        auto native = [d newRenderPipelineStateWithMeshDescriptor:desc
                                                          options:MTLPipelineOptionNone
                                                       reflection:nil
                                                            error:&err];
        if (!native) check(err);
        desc.objectFunction = [lib newFunctionWithName:@"parentObject"];
        desc.meshFunction = [lib newFunctionWithName:@"meshChild"];
        desc.maxTotalThreadgroupsPerMeshGrid = 4;
        auto parent = [d newRenderPipelineStateWithMeshDescriptor:desc
                                                          options:MTLPipelineOptionNone
                                                       reflection:nil
                                                            error:&err];
        if (!parent) check(err);
        Expansion e{};
        assert(prepare(d, lib, col, 4, 1263, e, true) && !e.payload);
        assert(prepare(d, lib, col, 1, 335, e) && !e.stream);
        assert(prepare(d, lib, col, NSUIntegerMax, budget, e) && !e.stream);
        check(prepare(d, lib, col, 1, 336, e));
        assert(prepare(d, lib, col, 0, budget, e));
        assert(prepare(d, lib, col, budget / 304 + 1, NSUIntegerMax, e));
        auto reject = [&](uint32_t param, NSString *expected) {
            auto cb = [q commandBuffer];
            check(e.encode(cb, param));
            [cb commit];
            [cb waitUntilCompleted];
            auto error = e.validateCompleted(cb);
            assert([error.localizedDescription isEqualToString:expected]);
            const uint32_t empty[] = {0, 1, 0, 0};
            assert(!memcmp(empty, e.stream.contents, sizeof(empty)));
            printf("rejected: %s\n", expected.UTF8String);
        };
        reject(3, @"primitive count exceeds two");
        reject(99, @"invalid mesh vertex index");
        constexpr NSUInteger W = 64, H = 64;
        auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:col.pixelFormat
                                                                     width:W
                                                                    height:H
                                                                 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModeShared;
        auto ref = [d newTextureWithDescriptor:td];
        auto got = [d newTextureWithDescriptor:td];
        assert(ref && got);
        for (unsigned k = 0; k < 8; ++k) {
            uint32_t n = k < 3 ? k != 0 : 2;
            bool object = k >= 5;
            if (object) n = k == 5 ? 0 : k == 6 ? 1 : 4;
            auto cb = [q commandBuffer];
            unsigned groups = k < 4 ? 1 : 4;
            if (k == 4 || k == 5) check(prepare(d, lib, col, groups, budget, e, object));
            check(e.encode(cb, n));
            for (int impl = 0; impl < 2; ++impl) {
                auto rp = [MTLRenderPassDescriptor renderPassDescriptor];
                auto a = rp.colorAttachments[0];
                a.texture = impl ? got : ref;
                a.loadAction = MTLLoadActionClear;
                a.clearColor = MTLClearColorMake(0, 0, 0, 0);
                a.storeAction = MTLStoreActionStore;
                auto re = [cb renderCommandEncoderWithDescriptor:rp];
                [re setFrontFacingWinding:MTLWindingClockwise];
                [re setCullMode:k == 2 ? MTLCullModeBack : MTLCullModeNone];
                if (impl)
                    e.draw(re);
                else {
                    [re setRenderPipelineState:object ? parent : native];
                    if (object)
                        [re setObjectBytes:&n length:sizeof(n) atIndex:0];
                    else
                        [re setMeshBytes:&n length:sizeof(n) atIndex:0];
                    [re drawMeshThreadgroups:MTLSizeMake(object ? 1 : groups, 1, 1)
                        threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                          threadsPerMeshThreadgroup:MTLSizeMake(1, 1, 1)];
                }
                [re endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            check(e.validateCompleted(cb));
            uint32_t x[W * H], y[W * H];
            [ref getBytes:x bytesPerRow:4 * W fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
            [got getBytes:y bytesPerRow:4 * W fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
            unsigned diff = 0, lit = 0;
            for (unsigned i = 0; i < W * H; ++i) {
                diff += x[i] != y[i];
                lit += x[i] != 0;
            }
            unsigned active = object ? n : groups;
            unsigned live = active > 1 ? active - 1 : active;
            const uint32_t args[] = {live * 3 * (object ? 2 : n), 1, 0, 0};
            // Check positions, palette, order and indexing even for culled triangles.
            const auto *bytes = static_cast<const char *>(e.stream.contents) + 32;
            unsigned written = 0;
            for (unsigned group = 0; group < active; ++group) {
                if (group == 1) continue;
                for (unsigned corner = 0; corner < 3 * (object ? 2 : n); ++corner) {
                    const unsigned indices[] = {0, 1, 2, 2, 1, 3};
                    const auto idx = indices[corner];
                    const float record[] = {(idx & 1 ? .75f : -.75f) + .125f * group,
                                            idx & 2 ? .75f : -.75f,
                                            0,
                                            1,
                                            corner < 3 ? 1.f : 0.f,
                                            .25f * group,
                                            corner < 3 ? 0.f : 1.f,
                                            .5f};
                    assert(!memcmp(bytes + 32 * written, record, sizeof(record)));
                    ++written;
                }
            }
            assert(written == args[0]);
            printf("object=%d groups=%u n=%u backCull=%d lit=%u diff=%u/4096\n", object, groups, n, k == 2, lit, diff);
            assert(!memcmp(args, e.stream.contents, sizeof(args)) && !diff &&
                   ((k == 1 || (k >= 3 && k != 5)) == bool(lit)));
        }
        reject(5, @"object grid exceeds capacity");
        assert(e.payload.length + e.scratch.length + e.stream.length == 1264);
        printf("max tested allocation request: 1264 B; zero, underbudget, oversize, overflow rejected\n");
    }
}
