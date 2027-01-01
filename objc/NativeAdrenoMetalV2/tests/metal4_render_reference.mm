// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "../NMMetal4Queue.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

using namespace nm4;

static void waitFor(dispatch_semaphore_t s) {
    assert(dispatch_semaphore_wait(s, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) == 0);
}

static id<MTLTexture> makeTarget(id<MTLDevice> dev, NSUInteger w, NSUInteger h) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                 width:w
                                                                                height:h
                                                                             mipmapped:NO];
    d.storageMode = MTLStorageModeShared;
    d.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> t = [dev newTextureWithDescriptor:d];
    assert(t);
    return t;
}

static MTLRenderPassDescriptor *makePass(id<MTLTexture> tex, MTLLoadAction load) {
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    MTLRenderPassColorAttachmentDescriptor *c = pass.colorAttachments[0];
    c.texture = tex;
    c.loadAction = load;
    c.clearColor = MTLClearColorMake(0, 0, 0, 1);
    c.storeAction = MTLStoreActionStore;
    return pass;
}

static std::vector<uint8_t> readPixels(id<MTLTexture> tex) {
    NSUInteger w = tex.width, h = tex.height;
    std::vector<uint8_t> out(w * h * 4);
    [tex getBytes:out.data() bytesPerRow:w * 4 fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
    return out;
}

static void expectPixel(const std::vector<uint8_t> &p, NSUInteger w, NSUInteger x, NSUInteger y, uint8_t r, uint8_t g,
                        uint8_t b) {
    const uint8_t *q = &p[(y * w + x) * 4];
    if (!(q[0] == r && q[1] == g && q[2] == b && q[3] == 255)) {
        fprintf(stderr, "pixel (%lu,%lu) got %u,%u,%u,%u expected %u,%u,%u,255\n", (unsigned long)x, (unsigned long)y,
                q[0], q[1], q[2], q[3], r, g, b);
        assert(false);
    }
}

static void commitDraw(Queue &q, Queue::Handle b, id<MTLTexture> target) {
    auto s = dispatch_semaphore_create(0);
    assert(q.commit(b, ^(Error e, NSError *err) {
        assert(e == Error::ok && !err);
        dispatch_semaphore_signal(s);
    }) == Error::ok);
    waitFor(s);
    assert(b->status() == Phase::complete);
    (void)target;
}

static void commitReplay(Queue &q, Queue::Handle b, const RenderPass &rec, MTLRenderPassDescriptor *pass,
                         id<MTLTexture> target) {
    assert(b->replayRender(pass, rec) == Error::ok);
    assert(b->end() == Error::ok);
    commitDraw(q, b, target);
}

struct Fixture {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLRenderPipelineState> solid;
    id<MTLRenderPipelineState> blue;
    id<MTLRenderPipelineState> draw;
    id<MTLRenderPipelineState> indexed;
    id<MTLRenderPipelineState> plain;
    id<MTLBuffer> fragColors;  // leading 16B + red, green, blue, magenta
    id<MTLBuffer> instColors;  // leading 16B + magenta, yellow, red, blue
    id<MTLBuffer> tint;        // leading 16B + white
    id<MTLBuffer> triVerts;    // leading 16B + 4 vec4 positions
    id<MTLBuffer> quadVerts;   // leading 16B + 4 vec4 strip positions
    id<MTLBuffer> index16;     // 2 dummy u16 + [0,1,2]
    id<MTLBuffer> index32;     // 2 dummy u32 + [0,1,2]
};

static Fixture makeFixture(id<MTLDevice> dev) {
    NSError *error = nil;
    NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                     "struct VOut { float4 pos [[position]]; float4 col; };\n"
                     "vertex float4 v_full(uint vid [[vertex_id]]) {\n"
                     "  float2 p = float2(vid==1?3.0:-1.0, vid==2?3.0:-1.0); return float4(p,0,1);\n"
                     "}\n"
                     "fragment float4 f_solid(constant float4 &c [[buffer(0)]]) { return c; }\n"
                     "fragment float4 f_blue(float4 p [[position]]) { return float4(0,0,1,1); }\n"
                     "fragment float4 f_white() { return float4(1,1,1,1); }\n"
                     "vertex VOut v_draw(uint vid [[vertex_id]], uint iid [[instance_id]],\n"
                     "  constant float4 *verts [[buffer(0)]], constant float4 *inst [[buffer(1)]]) {\n"
                     "  VOut o; float4 p = verts[vid]; p.x += (float(iid) - 2.0) * 1.0;\n"
                     "  o.pos = p; o.col = inst[iid]; return o;\n"
                     "}\n"
                     "vertex VOut v_indexed(uint vid [[vertex_id]], uint iid [[instance_id]],\n"
                     "  constant float4 *verts [[buffer(0)]], constant float4 *inst [[buffer(1)]]) {\n"
                     "  VOut o; o.pos = verts[vid]; o.col = inst[iid]; return o;\n"
                     "}\n"
                     "fragment float4 f_tint(VOut in [[stage_in]], constant float4 &t [[buffer(0)]]) {\n"
                     "  return float4(in.col.rgb * t.rgb, 1.0);\n"
                     "}\n";
    Fixture f{};
    f.dev = dev;
    f.lib = [dev newLibraryWithSource:src options:nil error:&error];
    assert(f.lib && !error);
    auto pso = [&](NSString *v, NSString *fr) {
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [f.lib newFunctionWithName:v];
        d.fragmentFunction = [f.lib newFunctionWithName:fr];
        d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        NSError *e = nil;
        id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&e];
        assert(p && !e);
        return p;
    };
    f.solid = pso(@"v_full", @"f_solid");
    f.blue = pso(@"v_full", @"f_blue");
    f.draw = pso(@"v_draw", @"f_tint");
    f.indexed = pso(@"v_indexed", @"f_tint");
    f.plain = pso(@"v_full", @"f_white");

    auto makeBuf = [&](NSUInteger length, const void *fill, size_t fillLen) {
        id<MTLBuffer> b = [dev newBufferWithLength:length options:MTLResourceStorageModeShared];
        assert(b && b.contents);
        memset(b.contents, 0, length);
        if (fill) memcpy(b.contents, fill, fillLen);
        return b;
    };
    const float colors[4][4] = {{1, 0, 0, 1}, {0, 1, 0, 1}, {0, 0, 1, 1}, {1, 0, 1, 1}};
    const float inst[4][4] = {{1, 0, 1, 1}, {1, 1, 0, 1}, {1, 0, 0, 1}, {0, 0, 1, 1}};
    const float white[4] = {1, 1, 1, 1};
    struct Packed {
        uint8_t pad[16];
        float c[4][4];
    } frag{}, ic{};
    memcpy(frag.pad, "\0", 16);
    memcpy(ic.pad, "\0", 16);
    memcpy(frag.c, colors, sizeof(colors));
    memcpy(ic.c, inst, sizeof(inst));
    f.fragColors = makeBuf(sizeof(frag), &frag, sizeof(frag));
    f.instColors = makeBuf(sizeof(ic), &ic, sizeof(ic));
    struct TintPack {
        uint8_t pad[16];
        float c[4];
    } tint{};
    memcpy(tint.pad, "\0", 16);
    memcpy(tint.c, white, sizeof(white));
    f.tint = makeBuf(sizeof(tint), &tint, sizeof(tint));

    struct VertPack {
        uint8_t pad[16];
        float p[4][4];
    };
    VertPack tri{};
    memcpy(tri.pad, "\0", 16);
    const float triPos[4][4] = {{100, 100, 0, 1}, {-1, -1, 0, 1}, {3, -1, 0, 1}, {-1, 3, 0, 1}};
    memcpy(tri.p, triPos, sizeof(triPos));
    f.triVerts = makeBuf(sizeof(tri), &tri, sizeof(tri));
    VertPack quad{};
    memcpy(quad.pad, "\0", 16);
    const float quadPos[4][4] = {{-1, -1, 0, 1}, {-1, 1, 0, 1}, {0, -1, 0, 1}, {0, 1, 0, 1}};
    memcpy(quad.p, quadPos, sizeof(quadPos));
    f.quadVerts = makeBuf(sizeof(quad), &quad, sizeof(quad));

    struct Index16 {
        uint16_t dummy[2];
        uint16_t idx[3];
        uint8_t tail[2];
    } i16{};
    i16.dummy[0] = 99;
    i16.dummy[1] = 99;
    i16.idx[0] = 0;
    i16.idx[1] = 1;
    i16.idx[2] = 2;
    f.index16 = makeBuf(sizeof(i16), &i16, sizeof(i16));
    struct Index32 {
        uint32_t dummy[2];
        uint32_t idx[3];
    } i32{};
    i32.dummy[0] = 77;
    i32.dummy[1] = 77;
    i32.idx[0] = 0;
    i32.idx[1] = 1;
    i32.idx[2] = 2;
    f.index32 = makeBuf(sizeof(i32), &i32, sizeof(i32));
    return f;
}

static void testMultiDrawOverlay(const Fixture &f) {
    auto bridge = makeTarget(f.dev, 32, 24);
    auto legacyTex = makeTarget(f.dev, 32, 24);

    RenderPass rec(f.dev, 32, 24);
    assert(rec.setPipelineState(f.solid) == Error::ok);
    assert(rec.setFragmentBuffer(f.fragColors, 16, 0) == Error::ok);
    assert(rec.setViewport(MTLViewport{0, 0, 32, 24, 0, 1}) == Error::ok);
    assert(rec.setScissorRect(MTLScissorRect{0, 0, 16, 24}) == Error::ok);
    assert(rec.draw(MTLPrimitiveTypeTriangle, 0, 3) == Error::ok);

    assert(rec.setPipelineState(f.blue) == Error::ok);
    assert(rec.setViewport(MTLViewport{16, 0, 16, 24, 0, 1}) == Error::ok);
    assert(rec.setScissorRect(MTLScissorRect{16, 0, 16, 24}) == Error::ok);
    assert(rec.draw(MTLPrimitiveTypeTriangle, 0, 3, 1, 0) == Error::ok);

    assert(rec.setPipelineState(f.solid) == Error::ok);
    assert(rec.setFragmentBuffer(f.fragColors, 32, 0) == Error::ok);
    assert(rec.setViewport(MTLViewport{0, 0, 32, 24, 0, 1}) == Error::ok);
    assert(rec.setScissorRect(MTLScissorRect{0, 0, 32, 8}) == Error::ok);
    assert(rec.draw(MTLPrimitiveTypeTriangle, 0, 3, 1, 0) == Error::ok);
    assert(rec.draws().size() == 3);

    Queue q([f.dev newCommandQueue]);
    auto pool = std::make_shared<Queue::Allocator>(q);
    auto b = std::make_shared<Queue::Buffer>(q);
    assert(b->begin(pool) == Error::ok);
    commitReplay(q, b, rec, makePass(bridge, MTLLoadActionClear), bridge);

    // Same sequence on the public legacy encoder for an independent reference.
    auto legacyQ = [f.dev newCommandQueue];
    id<MTLCommandBuffer> cb = [legacyQ commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:makePass(legacyTex, MTLLoadActionClear)];
    [enc setRenderPipelineState:f.solid];
    [enc setFragmentBuffer:f.fragColors offset:16 atIndex:0];
    [enc setViewport:MTLViewport{0, 0, 32, 24, 0, 1}];
    [enc setScissorRect:MTLScissorRect{0, 0, 16, 24}];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc setRenderPipelineState:f.blue];
    [enc setViewport:MTLViewport{16, 0, 16, 24, 0, 1}];
    [enc setScissorRect:MTLScissorRect{16, 0, 16, 24}];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:1 baseInstance:0];
    [enc setRenderPipelineState:f.solid];
    [enc setFragmentBuffer:f.fragColors offset:32 atIndex:0];
    [enc setViewport:MTLViewport{0, 0, 32, 24, 0, 1}];
    [enc setScissorRect:MTLScissorRect{0, 0, 32, 8}];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:1 baseInstance:0];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted && !cb.error);

    auto bp = readPixels(bridge), lp = readPixels(legacyTex);
    assert(bp == lp);
    for (NSUInteger y = 0; y < 24; ++y)
        for (NSUInteger x = 0; x < 32; ++x) {
            if (y < 8)
                expectPixel(bp, 32, x, y, 0, 255, 0);
            else if (x < 16)
                expectPixel(bp, 32, x, y, 255, 0, 0);
            else
                expectPixel(bp, 32, x, y, 0, 0, 255);
        }
    puts("render overlay: 3 draws one pass, pipeline/buffer/viewport/scissor snapshots, 768/768 pixels vs legacy PASS");
}

static void testBuffersIndexedInstanced(const Fixture &f) {
    auto target = makeTarget(f.dev, 32, 24);
    auto legacyTex = makeTarget(f.dev, 32, 24);

    RenderPass rec(f.dev, 32, 24);
    assert(rec.setPipelineState(f.indexed) == Error::ok);
    assert(rec.setVertexBuffer(f.triVerts, 16, 0) == Error::ok);
    assert(rec.setVertexBuffer(f.instColors, 16, 1) == Error::ok);
    assert(rec.setFragmentBuffer(f.tint, 16, 0) == Error::ok);
    assert(rec.setViewport(MTLViewport{0, 0, 32, 24, 0, 1}) == Error::ok);
    assert(rec.setScissorRect(MTLScissorRect{0, 0, 32, 24}) == Error::ok);
    assert(rec.drawIndexed(MTLPrimitiveTypeTriangle, 3, MTLIndexTypeUInt16, f.index16, 4, 1, 1, 2) == Error::ok);
    assert(rec.setScissorRect(MTLScissorRect{0, 12, 32, 12}) == Error::ok);
    assert(rec.drawIndexed(MTLPrimitiveTypeTriangle, 3, MTLIndexTypeUInt32, f.index32, 8, 1, 1, 3) == Error::ok);
    assert(rec.draws().size() == 2);

    Queue q([f.dev newCommandQueue]);
    auto pool = std::make_shared<Queue::Allocator>(q);
    auto b = std::make_shared<Queue::Buffer>(q);
    assert(b->begin(pool) == Error::ok);
    commitReplay(q, b, rec, makePass(target, MTLLoadActionClear), target);

    auto legacyQ = [f.dev newCommandQueue];
    id<MTLCommandBuffer> cb = [legacyQ commandBuffer];
    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:makePass(legacyTex, MTLLoadActionClear)];
    [enc setRenderPipelineState:f.indexed];
    [enc setVertexBuffer:f.triVerts offset:16 atIndex:0];
    [enc setVertexBuffer:f.instColors offset:16 atIndex:1];
    [enc setFragmentBuffer:f.tint offset:16 atIndex:0];
    [enc setViewport:MTLViewport{0, 0, 32, 24, 0, 1}];
    [enc setScissorRect:MTLScissorRect{0, 0, 32, 24}];
    [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                    indexCount:3
                     indexType:MTLIndexTypeUInt16
                   indexBuffer:f.index16
             indexBufferOffset:4
                 instanceCount:1
                    baseVertex:1
                  baseInstance:2];
    [enc setScissorRect:MTLScissorRect{0, 12, 32, 12}];
    [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                    indexCount:3
                     indexType:MTLIndexTypeUInt32
                   indexBuffer:f.index32
             indexBufferOffset:8
                 instanceCount:1
                    baseVertex:1
                  baseInstance:3];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted && !cb.error);

    auto bp = readPixels(target), lp = readPixels(legacyTex);
    assert(bp == lp);
    for (NSUInteger y = 0; y < 24; ++y)
        for (NSUInteger x = 0; x < 32; ++x) {
            if (y < 12)
                expectPixel(bp, 32, x, y, 255, 0, 0);
            else
                expectPixel(bp, 32, x, y, 0, 0, 255);
        }

    // Non-indexed instancing: baseInstance=2, instanceCount=2 and triangle strip.
    auto instTarget = makeTarget(f.dev, 32, 24);
    auto instLegacyTex = makeTarget(f.dev, 32, 24);
    RenderPass ir(f.dev, 32, 24);
    assert(ir.setPipelineState(f.draw) == Error::ok);
    assert(ir.setVertexBuffer(f.quadVerts, 16, 0) == Error::ok);
    assert(ir.setVertexBuffer(f.instColors, 16, 1) == Error::ok);
    assert(ir.setFragmentBuffer(f.tint, 16, 0) == Error::ok);
    assert(ir.setViewport(MTLViewport{0, 0, 32, 24, 0, 1}) == Error::ok);
    assert(ir.setScissorRect(MTLScissorRect{0, 0, 32, 24}) == Error::ok);
    assert(ir.draw(MTLPrimitiveTypeTriangleStrip, 0, 4, 2, 2) == Error::ok);
    auto ib = std::make_shared<Queue::Buffer>(q);
    assert(ib->begin(pool) == Error::ok);
    commitReplay(q, ib, ir, makePass(instTarget, MTLLoadActionClear), instTarget);

    id<MTLCommandBuffer> cb2 = [legacyQ commandBuffer];
    id<MTLRenderCommandEncoder> enc2 =
        [cb2 renderCommandEncoderWithDescriptor:makePass(instLegacyTex, MTLLoadActionClear)];
    [enc2 setRenderPipelineState:f.draw];
    [enc2 setVertexBuffer:f.quadVerts offset:16 atIndex:0];
    [enc2 setVertexBuffer:f.instColors offset:16 atIndex:1];
    [enc2 setFragmentBuffer:f.tint offset:16 atIndex:0];
    [enc2 setViewport:MTLViewport{0, 0, 32, 24, 0, 1}];
    [enc2 setScissorRect:MTLScissorRect{0, 0, 32, 24}];
    [enc2 drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:2 baseInstance:2];
    [enc2 endEncoding];
    [cb2 commit];
    [cb2 waitUntilCompleted];
    assert(cb2.status == MTLCommandBufferStatusCompleted && !cb2.error);

    auto ip = readPixels(instTarget), ilp = readPixels(instLegacyTex);
    assert(ip == ilp);
    for (NSUInteger y = 0; y < 24; ++y)
        for (NSUInteger x = 0; x < 32; ++x) {
            if (x < 16)
                expectPixel(ip, 32, x, y, 255, 0, 0);
            else
                expectPixel(ip, 32, x, y, 0, 0, 255);
        }
    puts("render buffers: vertex+fragment direct buffers, u16/u32 index offsets, baseVertex/baseInstance, strip "
         "instances, 1536/1536 pixels vs legacy PASS");
}

static void testFrozenReplayLoadStore(const Fixture &f) {
    auto bridge = makeTarget(f.dev, 32, 24);
    auto legacyTex = makeTarget(f.dev, 32, 24);

    RenderPass r1(f.dev, 32, 24);
    assert(r1.setPipelineState(f.solid) == Error::ok);
    assert(r1.setFragmentBuffer(f.fragColors, 16, 0) == Error::ok);
    assert(r1.setScissorRect(MTLScissorRect{0, 0, 16, 24}) == Error::ok);
    assert(r1.draw(MTLPrimitiveTypeTriangle, 0, 3) == Error::ok);
    RenderPass r2(f.dev, 32, 24);
    assert(r2.setPipelineState(f.blue) == Error::ok);
    assert(r2.setScissorRect(MTLScissorRect{16, 0, 16, 24}) == Error::ok);
    assert(r2.draw(MTLPrimitiveTypeTriangle, 0, 3) == Error::ok);

    Queue q([f.dev newCommandQueue]);
    auto pool = std::make_shared<Queue::Allocator>(q);
    auto b = std::make_shared<Queue::Buffer>(q);
    assert(b->begin(pool) == Error::ok);
    MTLRenderPassDescriptor *p1 = makePass(bridge, MTLLoadActionClear);
    MTLRenderPassDescriptor *p2 = makePass(bridge, MTLLoadActionLoad);
    assert(b->replayRender(p1, r1) == Error::ok);
    assert(b->replayRender(p2, r2) == Error::ok);
    // Mutating the caller descriptor after acceptance must not affect replay.
    p2.colorAttachments[0].loadAction = MTLLoadActionClear;
    p2.colorAttachments[0].clearColor = MTLClearColorMake(1, 1, 0, 1);
    assert(b->end() == Error::ok);
    commitDraw(q, b, bridge);

    id<MTLCommandBuffer> cb = [[f.dev newCommandQueue] commandBuffer];
    id<MTLRenderCommandEncoder> e1 = [cb renderCommandEncoderWithDescriptor:makePass(legacyTex, MTLLoadActionClear)];
    [e1 setRenderPipelineState:f.solid];
    [e1 setFragmentBuffer:f.fragColors offset:16 atIndex:0];
    [e1 setScissorRect:MTLScissorRect{0, 0, 16, 24}];
    [e1 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e1 endEncoding];
    id<MTLRenderCommandEncoder> e2 = [cb renderCommandEncoderWithDescriptor:makePass(legacyTex, MTLLoadActionLoad)];
    [e2 setRenderPipelineState:f.blue];
    [e2 setScissorRect:MTLScissorRect{16, 0, 16, 24}];
    [e2 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [e2 endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.status == MTLCommandBufferStatusCompleted && !cb.error);

    auto bp = readPixels(bridge), lp = readPixels(legacyTex);
    assert(bp == lp);
    for (NSUInteger y = 0; y < 24; ++y)
        for (NSUInteger x = 0; x < 32; ++x) {
            if (x < 16)
                expectPixel(bp, 32, x, y, 255, 0, 0);
            else
                expectPixel(bp, 32, x, y, 0, 0, 255);
        }
    puts("render replay: frozen MTLRenderPassDescriptor, clear/load/store order, 768/768 pixels vs legacy PASS");
}

static void testValidationAtomic(const Fixture &f) {
    auto target = makeTarget(f.dev, 32, 24);
    RenderPass r(f.dev, 32, 24);
    assert(r.draw(MTLPrimitiveTypeTriangle, 0, 3) == Error::state);
    assert(r.draws().empty());
    assert(r.setPipelineState(nil) == Error::invalid);
    assert(r.setVertexBuffer(f.fragColors, 4, 31) == Error::invalid);
    assert(r.setVertexBuffer(f.fragColors, 1, 0) == Error::invalid);  // offset unaligned
    assert(r.setVertexBuffer(f.fragColors, (NSUInteger)f.fragColors.length, 0) == Error::invalid);
    assert(r.setVertexBuffer(f.fragColors, 0, 31) == Error::invalid);
    assert(r.setVertexBuffer(nil, 4, 0) == Error::invalid);
    assert(r.setFragmentBuffer(f.fragColors, 2, 0) == Error::invalid);
    assert(r.setPipelineState(f.solid) == Error::ok);
    assert(r.setViewport(MTLViewport{0, 0, 0, 24, 0, 1}) == Error::invalid);
    assert(r.setViewport(MTLViewport{NAN, 0, 32, 24, 0, 1}) == Error::invalid);
    assert(r.setViewport(MTLViewport{-1, 0, 32, 24, 0, 1}) == Error::ok);
    assert(r.setViewport(MTLViewport{16, 0, 17, 24, 0, 1}) == Error::ok);
    assert(r.setViewport(MTLViewport{0, 0, 32, 24, -0.1, 1}) == Error::invalid);
    assert(r.setViewport(MTLViewport{0, 0, 32, 24, 0.5, 0.4}) == Error::invalid);
    assert(r.setScissorRect(MTLScissorRect{0, 0, 0, 24}) == Error::invalid);
    assert(r.setScissorRect(MTLScissorRect{0, 0, 33, 24}) == Error::invalid);
    assert(r.setScissorRect(MTLScissorRect{32, 0, 1, 24}) == Error::invalid);
    assert(r.setScissorRect(MTLScissorRect{0, 23, 32, 2}) == Error::invalid);
    assert(r.draw(static_cast<MTLPrimitiveType>(99), 0, 3) == Error::invalid);
    assert(r.draw(MTLPrimitiveTypeTriangle, 0, 0) == Error::invalid);
    assert(r.draw(MTLPrimitiveTypeTriangle, 0, 2) == Error::invalid);
    assert(r.draw(MTLPrimitiveTypeTriangle, 0, 4) == Error::invalid);
    assert(r.draw(MTLPrimitiveTypeLine, 0, 3) == Error::invalid);
    assert(r.draw(MTLPrimitiveTypeLineStrip, 0, 1) == Error::invalid);
    assert(r.draw(MTLPrimitiveTypeTriangleStrip, 0, 2) == Error::invalid);
    assert(r.draw(MTLPrimitiveTypeTriangle, NSUIntegerMax, 3) == Error::invalid);
    assert(r.draw(MTLPrimitiveTypeTriangle, 0, 3, 0, 0) == Error::invalid);
    assert(r.draw(MTLPrimitiveTypeTriangle, 0, 3, 2, NSUIntegerMax) == Error::invalid);
    assert(r.draws().empty());
    assert(r.drawIndexed(MTLPrimitiveTypeTriangle, 3, static_cast<MTLIndexType>(7), f.index16, 4) == Error::invalid);
    assert(r.drawIndexed(MTLPrimitiveTypeTriangle, 3, MTLIndexTypeUInt16, nil, 4) == Error::invalid);
    assert(r.drawIndexed(MTLPrimitiveTypeTriangle, 3, MTLIndexTypeUInt16, f.index16, 1) == Error::invalid);
    assert(r.draws().empty());
    RenderPass v(f.dev, 32, 24);
    assert(v.setPipelineState(f.solid) == Error::ok);
    assert(v.drawIndexed(MTLPrimitiveTypeTriangle, 3, MTLIndexTypeUInt16, f.index16, 1) == Error::invalid);
    assert(v.drawIndexed(MTLPrimitiveTypeTriangle, 3, MTLIndexTypeUInt16, f.index16, 8) ==
           Error::invalid);  // 4+6 > 12-8
    assert(v.drawIndexed(MTLPrimitiveTypeTriangle, 3, MTLIndexTypeUInt16, f.index16, (NSUInteger)f.index16.length) ==
           Error::invalid);
    assert(v.drawIndexed(MTLPrimitiveTypeTriangle, 4, MTLIndexTypeUInt16, f.index16, 0) == Error::invalid);
    assert(v.drawIndexed(MTLPrimitiveTypeTriangle, 2, MTLIndexTypeUInt16, f.index16, 0) == Error::invalid);
    assert(v.drawIndexed(MTLPrimitiveTypeTriangle, NSUIntegerMax, MTLIndexTypeUInt32, f.index32, 0) == Error::invalid);
    assert(v.drawIndexed(MTLPrimitiveTypeTriangle, 3, MTLIndexTypeUInt32, f.index32, 2) == Error::invalid);
    assert(v.drawIndexed(MTLPrimitiveTypeTriangle, 3, MTLIndexTypeUInt32, f.index32, 12) ==
           Error::invalid);  // 12+12 > 20
    assert(v.drawIndexed(MTLPrimitiveTypeTriangle, 0, MTLIndexTypeUInt32, f.index32, 0) == Error::invalid);
    assert(v.drawIndexed(MTLPrimitiveTypeTriangle, 3, MTLIndexTypeUInt32, f.index32, 0, 0, 0, 0) == Error::invalid);
    assert(v.drawIndexed(MTLPrimitiveTypeTriangle, 3, MTLIndexTypeUInt32, f.index32, 0, 2, 0, NSUIntegerMax) ==
           Error::invalid);
    assert(v.draws().empty());

    // Atomic rejection then valid replay: only accepted commands execute.
    RenderPass good(f.dev, 32, 24);
    assert(good.setPipelineState(f.solid) == Error::ok);
    assert(good.setFragmentBuffer(f.fragColors, 16, 0) == Error::ok);
    assert(good.setScissorRect(MTLScissorRect{0, 0, 16, 24}) == Error::ok);
    assert(good.draw(MTLPrimitiveTypeTriangle, 0, 3) == Error::ok);
    assert(good.setScissorRect(MTLScissorRect{0, 0, 64, 24}) == Error::invalid);
    assert(good.setViewport(MTLViewport{NAN, 0, 32, 24, 0, 1}) == Error::invalid);
    assert(good.setFragmentBuffer(f.fragColors, 1, 0) == Error::invalid);
    assert(good.draw(MTLPrimitiveTypeTriangle, 0, 2) == Error::invalid);
    assert(good.drawIndexed(MTLPrimitiveTypeTriangle, 3, MTLIndexTypeUInt16, f.index16, 1) == Error::invalid);
    assert(good.draws().size() == 1);
    assert(good.setPipelineState(f.solid) == Error::ok);
    assert(good.setFragmentBuffer(f.fragColors, 32, 0) == Error::ok);
    assert(good.setScissorRect(MTLScissorRect{16, 0, 16, 24}) == Error::ok);
    assert(good.draw(MTLPrimitiveTypeTriangle, 0, 3) == Error::ok);
    assert(good.draws().size() == 2);

    Queue q([f.dev newCommandQueue]);
    auto pool = std::make_shared<Queue::Allocator>(q);
    auto b = std::make_shared<Queue::Buffer>(q);
    assert(b->begin(pool) == Error::ok);
    RenderPass empty(f.dev, 32, 24);
    assert(b->replayRender(nil, good) == Error::invalid);
    assert(b->replayRender(makePass(target, MTLLoadActionClear), empty) == Error::ok);
    auto wrong = makeTarget(f.dev, 16, 16);
    assert(b->replayRender(makePass(wrong, MTLLoadActionClear), good) == Error::invalid);
    MTLRenderPassDescriptor *noAttach = [MTLRenderPassDescriptor renderPassDescriptor];
    assert(b->replayRender(noAttach, good) == Error::invalid);
    assert(b->replayRender(makePass(target, MTLLoadActionClear), good) == Error::ok);
    assert(b->end() == Error::ok);
    commitDraw(q, b, target);
    auto p = readPixels(target);
    for (NSUInteger y = 0; y < 24; ++y)
        for (NSUInteger x = 0; x < 32; ++x) {
            if (x < 16)
                expectPixel(p, 32, x, y, 255, 0, 0);
            else
                expectPixel(p, 32, x, y, 0, 255, 0);
        }
    puts("render validation: state/bounds/offsets/viewport/scissor/atomic rejection PASS");
}

static void testDrawCompatibility(const Fixture &f) {
    auto target = makeTarget(f.dev, 17, 11);
    Queue q([f.dev newCommandQueue]);
    auto pool = std::make_shared<Queue::Allocator>(q);
    auto b = std::make_shared<Queue::Buffer>(q);
    assert(b->begin(pool) == Error::ok);
    assert(b->draw(f.plain, target, 0, 2) == Error::invalid);
    assert(b->draw(f.plain, target, NSUIntegerMax, 3) == Error::invalid);
    assert(b->draw(f.plain, target, 0, 3) == Error::ok);
    assert(b->draw(f.plain, target, 0, 3) == Error::ok);  // separate implicit passes remain compatible
    assert(b->end() == Error::ok);
    commitDraw(q, b, target);
    auto p = readPixels(target);
    for (NSUInteger y = 0; y < 11; ++y)
        for (NSUInteger x = 0; x < 17; ++x) expectPixel(p, 17, x, y, 255, 255, 255);
    puts("render draw compatibility: legacy 3-arg draw path still valid PASS");
}

static void testObjectLifetime(const Fixture &f) {
    auto target = makeTarget(f.dev, 32, 24);
    __weak id<MTLBuffer> weakVertex, weakFrag, weakIndex;
    std::unique_ptr<RenderPass> rec;
    @autoreleasepool {
        id<MTLBuffer> vb = f.triVerts;
        id<MTLBuffer> fb = f.fragColors;
        id<MTLBuffer> ib = f.index16;
        weakVertex = vb;
        weakFrag = fb;
        weakIndex = ib;
        rec = std::make_unique<RenderPass>(f.dev, 32, 24);
        assert(rec->setPipelineState(f.indexed) == Error::ok);
        assert(rec->setVertexBuffer(vb, 16, 0) == Error::ok);
        assert(rec->setVertexBuffer(f.instColors, 16, 1) == Error::ok);
        assert(rec->setFragmentBuffer(fb, 16, 0) == Error::ok);
        assert(rec->drawIndexed(MTLPrimitiveTypeTriangle, 3, MTLIndexTypeUInt16, ib, 4, 1, 1, 2) == Error::ok);
    }
    assert(weakVertex != nil && weakFrag != nil && weakIndex != nil);
    Queue q([f.dev newCommandQueue]);
    auto pool = std::make_shared<Queue::Allocator>(q);
    auto b = std::make_shared<Queue::Buffer>(q);
    assert(b->begin(pool) == Error::ok);
    MTLRenderPassDescriptor *pass = nil;
    @autoreleasepool {
        id<MTLTexture> localTarget = target;
        pass = makePass(localTarget, MTLLoadActionClear);
        assert(b->replayRender(pass, *rec) == Error::ok);
        pass = nil;
    }
    assert(b->end() == Error::ok);
    commitDraw(q, b, target);
    auto p = readPixels(target);
    for (NSUInteger y = 0; y < 24; ++y)
        for (NSUInteger x = 0; x < 32; ++x) expectPixel(p, 32, x, y, 255, 0, 0);
    rec.reset();
    puts("render lifetime: snapshots and frozen pass retain resources through completion PASS");
}

static void testNativeMetal4(const Fixture &f) {
    if (@available(macOS 26.0, *)) {
        id<MTL4CommandQueue> q4 = [f.dev newMTL4CommandQueue];
        if (!q4) {
            puts("render native Metal4: unavailable on this Mac");
            return;
        }
        NSError *error = nil;
        auto target = makeTarget(f.dev, 32, 24);
        auto red = [f.dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        auto green = [f.dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
        assert(red && green);
        const float r[4] = {1, 0, 0, 1}, g[4] = {0, 1, 0, 1};
        memcpy(red.contents, r, 16);
        memcpy(green.contents, g, 16);
        auto resident = [f.dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
        assert(resident && !error);
        [resident addAllocation:target];
        [resident addAllocation:red];
        [resident addAllocation:green];
        [resident commit];
        id<MTL4CommandAllocator> alloc4 = [f.dev newCommandAllocator];
        id<MTL4CommandBuffer> cb4 = [f.dev newCommandBuffer];
        auto td = [MTL4ArgumentTableDescriptor new];
        td.maxBufferBindCount = 1;
        id<MTL4ArgumentTable> aRed = [f.dev newArgumentTableWithDescriptor:td error:&error];
        id<MTL4ArgumentTable> aGreen = [f.dev newArgumentTableWithDescriptor:td error:&error];
        assert(alloc4 && cb4 && aRed && aGreen && !error);
        [aRed setAddress:red.gpuAddress atIndex:0];
        [aGreen setAddress:green.gpuAddress atIndex:0];
        [cb4 beginCommandBufferWithAllocator:alloc4];
        [cb4 useResidencySet:resident];
        auto rp = [MTL4RenderPassDescriptor new];
        auto ca = rp.colorAttachments[0];
        ca.texture = target;
        ca.loadAction = MTLLoadActionClear;
        ca.storeAction = MTLStoreActionStore;
        ca.clearColor = MTLClearColorMake(0, 0, 0, 1);
        id<MTL4RenderCommandEncoder> enc = [cb4 renderCommandEncoderWithDescriptor:rp];
        assert(enc);
        [enc setRenderPipelineState:f.solid];
        [enc setViewport:MTLViewport{0, 0, 32, 24, 0, 1}];
        [enc setScissorRect:MTLScissorRect{0, 0, 16, 24}];
        [enc setArgumentTable:aRed atStages:MTLRenderStageFragment];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc setArgumentTable:aGreen atStages:MTLRenderStageFragment];
        [enc setScissorRect:MTLScissorRect{16, 0, 16, 24}];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
        [cb4 endCommandBuffer];
        auto opts = [MTL4CommitOptions new];
        auto done = dispatch_semaphore_create(0);
        [opts addFeedbackHandler:^(id<MTL4CommitFeedback> info) {
            assert(!info.error);
            dispatch_semaphore_signal(done);
        }];
        [q4 commit:&cb4 count:1 options:opts];
        waitFor(done);
        auto p = readPixels(target);
        for (NSUInteger y = 0; y < 24; ++y)
            for (NSUInteger x = 0; x < 32; ++x) {
                if (x < 16)
                    expectPixel(p, 32, x, y, 255, 0, 0);
                else
                    expectPixel(p, 32, x, y, 0, 255, 0);
            }
        puts("render native Metal4: 2 draws one pass, argument-table snapshot, 768/768 pixels PASS");
    }
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            puts("no Mac GPU");
            return 77;
        }
        printf("GPU: %s\n", dev.name.UTF8String);
        Fixture f = makeFixture(dev);
        testMultiDrawOverlay(f);
        testBuffersIndexedInstanced(f);
        testFrozenReplayLoadStore(f);
        testValidationAtomic(f);
        testDrawCompatibility(f);
        testObjectLifetime(f);
        testNativeMetal4(f);
    }
}
