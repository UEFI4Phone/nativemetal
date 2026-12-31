// SPDX-License-Identifier: BSD-2-Clause-Patent
// Host tests for the r40m Metal feature work, included by nmv2_objc_runtime_test.mm before main().


extern "C" BOOL nm_v2_host_test_inline_pso_state;

// Registers as they stand at every draw or dispatch of the last batch, in stream order.
struct R40mDraw {
    uint32_t op;                       // PM4 opcode
    std::vector<uint32_t> body;        // its payload
    std::map<uint32_t, uint32_t> regs; // everything written so far
    uint32_t reg(uint32_t r) const { const auto it = regs.find(r); return it == regs.end() ? 0xdeadbeefu : it->second; }
};
static std::vector<R40mDraw> r40m_draws(id<MTLDevice> dev) {
    std::vector<uint32_t> w(1u << 18);
    uint32_t n = 0;
    assert(nm_v2_host_test_emit_last_batch_pm4(dev, w.data(), (uint32_t)w.size(), &n));
    std::vector<R40mDraw> out;
    std::map<uint32_t, uint32_t> regs;
    const auto walk = [&](const uint32_t *p, uint32_t len) {
        for (uint32_t i = 0; i < len;) {
            const uint32_t hd = p[i], type = hd >> 28, cnt = hd & (type == 4 ? 127u : 16383u), op = hd >> 16 & 127;
            assert(type == 4 || type == 7);
            assert(i + cnt < len);
            const uint32_t *b = p + i + 1;
            if (type == 4) {
                for (uint32_t k = 0; k < cnt; ++k) regs[(hd >> 8 & 0x3ffffu) + k] = b[k];
            } else if (op == 0x5c) {  // CP_CONTEXT_REG_BUNCH: register/value pairs
                for (uint32_t k = 0; k + 1 < cnt; k += 2) regs[b[k] & 0x3ffffu] = b[k + 1];
            } else if (op == 0x3e && (b[0] & 0x3ffffu) == 0x8e7u) {  // CP_REG_TO_MEM of A8xx's CP_ALWAYS_ON_COUNTER
                out.push_back({op, {b, b + cnt}, regs});
            } else if (op == 0x38 || op == 0x28 || op == 0x29 || op == 0x2a || op == 0x33 || op == 0x41) {
                // CP_DRAW_INDX_OFFSET, CP_DRAW_INDIRECT, CP_DRAW_INDX_INDIRECT, CP_DRAW_INDIRECT_MULTI, CP_EXEC_CS, CP_EXEC_CS_INDIRECT
                out.push_back({op, {b, b + cnt}, regs});
            }
            i += cnt + 1;
        }
    };
    walk(w.data(), n);
    return out;
}
static uint64_t r40m_texture_va(id<MTLTexture> t) {
    uint32_t d[16] = {};
    assert(nm_v2_test_pack_tex_descriptor(t, d));
    return ((uint64_t)(d[1] & 0x1ffffu) << 32) | (d[0] & ~63u);  // A8xx layout
}

#if !defined(NM_V2_NO_AIR_COMPILER)
static id<MTLLibrary> r40m_library(id<MTLDevice> dev, NSString *src) {
    NSError *err = nil;
    NSString *full = [@"#include <metal_stdlib>\nusing namespace metal;\n" stringByAppendingString:src];
    id<MTLLibrary> lib = [dev newLibraryWithSource:full options:nil error:&err];
    if (!lib) fprintf(stderr, "%s\n", err.description.UTF8String);
    assert(lib);
    return lib;
}

static id<MTLComputePipelineState> r40m_compute(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
    if (!p) fprintf(stderr, "%s: %s\n", name.UTF8String, err.description.UTF8String);
    return p;
}

// Compiles `fn` with ulong function constants 0..n-1 and returns the constant its one 64-bit store folds to.
static bool r40m_folded_store(NmAirCompiler *cc, NSData *lib, const char *fn, std::initializer_list<uint64_t> k, uint64_t &out) {
    std::vector<NmAirFuncConstValue> fcs;
    for (uint64_t v : k) {
        NmAirFuncConstValue fc{};
        fc.index = (uint32_t)fcs.size();
        fc.type = NM_AIR_FC_MAKE_TYPE(NM_AIR_FC_UINT64, 1);
        fc.size = 8;
        memcpy(fc.data, &v, 8);
        fcs.push_back(fc);
    }
    NmAirCompileRequest rq{};
    rq.metallib_bytes = (const uint8_t *)lib.bytes;
    rq.metallib_size = lib.length;
    rq.function_name = fn;
    rq.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_CAPTURE_NIR;
    rq.func_constants = fcs.data();
    rq.func_constant_count = (uint32_t)fcs.size();
    NmAirCompiledShader sh{};
    const NmAirStatus st = nm_air_compile(cc, &rq, &sh);
    bool ok = false;
    if (st == NM_AIR_OK && sh.nir_utf8) {
        const std::string t(sh.nir_utf8);
        // "@store_ssbo... (%N, ...": N is a vec2 of 32-bit words (or two scalars feeding a vec2).
        const auto def = [&](const std::string &id) {
            const size_t p = t.find(id + " = ");
            return p == std::string::npos ? std::string() : t.substr(p, t.find('\n', p) - p);
        };
        const auto words = [&](const std::string &line) {
            std::vector<uint32_t> w;
            for (size_t p = line.find("0x"); p != std::string::npos; p = line.find("0x", p + 2))
                w.push_back((uint32_t)strtoul(line.c_str() + p, nullptr, 16));
            return w;
        };
        const size_t s = t.find("@store_ssbo");
        if (s != std::string::npos) {
            const size_t p = t.find('%', s), e = t.find_first_of(" ,.()", p);
            const std::string d = def(t.substr(p, e - p));
            std::vector<uint32_t> w;
            if (d.find("load_const") != std::string::npos) w = words(d);
            if (w.size() == 2) {
                out = w[0] | (uint64_t)w[1] << 32;
                ok = true;
            }
        }
        if (!ok) fprintf(stderr, "%s\n", t.c_str());
    } else {
        fprintf(stderr, "compile %s: %d %s\n", fn, (int)st, sh.error_detail_utf8 ? sh.error_detail_utf8 : "");
    }
    nm_air_shader_free(&sh);
    return ok;
}

// The standard-library calls Apple's compiler leaves to the driver: every one must build, and the ones
// that fold to a constant must give the right number.
static void test_baldur_r40m_stdlib_values(id<MTLDevice> dev) {
    static const char *const F1[] = {"asinh", "acosh", "atanh", "ilogb", "frexp_m", "frexp_e"};
    static const char *const I3[] = {"addsat", "subsat", "mulhi", "madhi", "madsat"};
    static const char *const T[] = {"int", "uint", "short", "ushort", "char", "uchar", "long", "ulong"};
    NSMutableString *src = [NSMutableString stringWithString:
        @"constant ulong A [[function_constant(0)]]; constant ulong B [[function_constant(1)]]; constant ulong C [[function_constant(2)]];\n"
         "template<typename T> T frexp_m(T x) { int e; return frexp(x, e); }\n"
         "template<typename T> float frexp_e(T x) { int e; frexp(x, e); return e; }\n"];
    for (const char *f : F1) {
        [src appendFormat:@"kernel void f_%s(device ulong *o [[buffer(0)]]) { *o = as_type<uint>(float(%s(as_type<float>(uint(A))))); }\n", f, f];
        [src appendFormat:@"kernel void h_%s(device ulong *o [[buffer(0)]]) { *o = as_type<uint>(float(%s(as_type<half>(ushort(A))))); }\n", f, f];
    }
    [src appendString:@"kernel void f_nextafter(device ulong *o [[buffer(0)]]) { *o = as_type<uint>(nextafter(as_type<float>(uint(A)), as_type<float>(uint(B)))); }\n"
                       "kernel void h_nextafter(device ulong *o [[buffer(0)]]) { *o = as_type<ushort>(nextafter(as_type<half>(ushort(A)), as_type<half>(ushort(B)))); }\n"];
    for (const char *t : T)
        for (int i = 0; i < 5; ++i)
            [src appendFormat:@"kernel void %s_%s(device ulong *o [[buffer(0)]]) { *o = ulong(%s(%s(A), %s(B)%s)); }\n",
                              t, I3[i], I3[i], t, t, i >= 3 ? [NSString stringWithFormat:@", %s(C)", t].UTF8String : ""];
    id<MTLLibrary> lib = r40m_library(dev, src);
    NSData *data = [(NSObject *)lib valueForKey:@"_metallibData"];
    assert(data.length);
    NmAirCompiler *cc = nullptr;
    assert(nm_air_compiler_create(0x44050a01u, &cc) == NM_AIR_OK && cc);
    int bad = 0, n = 0;
    const auto bits = [](float f) { uint32_t u; memcpy(&u, &f, 4); return u; };
    const auto flt = [](uint32_t u) { float f; memcpy(&f, &u, 4); return f; };
    const auto hbits = [](float f) { _Float16 h = (_Float16)f; uint16_t u; memcpy(&u, &h, 2); return u; };
    const auto check_f = [&](const char *fn, uint32_t in, float want, float rel) {
        uint64_t r = 0;
        ++n;
        if (!r40m_folded_store(cc, data, fn, {in, 0, 0}, r)) { ++bad; return; }
        const float got = flt((uint32_t)r);
        const bool ok = std::isnan(want) ? std::isnan(got)
                      : std::isinf(want) ? got == want
                      : fabsf(got - want) <= rel * fabsf(want) && std::signbit(got) == std::signbit(want);
        if (!ok) { fprintf(stderr, "R40M %s(%08x) = %.9g, want %.9g\n", fn, in, got, want); ++bad; }
    };
    for (float x : {0.0f, -0.0f, 1e-6f, -1e-3f, 0.2f, -0.24f, 0.26f, 0.5f, 1.0f, -3.0f, 100.0f, -1e8f, 1e20f, INFINITY, NAN}) {
        check_f("f_asinh", bits(x), asinhf(x), 5e-7f);
        check_f("f_atanh", bits(x), atanhf(x), 5e-7f);
        check_f("f_acosh", bits(x), acoshf(x), 5e-7f);
        check_f("h_asinh", hbits(x), (float)(_Float16)asinhf((float)(_Float16)x), 2e-3f);
        check_f("h_atanh", hbits(x), (float)(_Float16)atanhf((float)(_Float16)x), 2e-3f);
        check_f("h_acosh", hbits(x), (float)(_Float16)acoshf((float)(_Float16)x), 2e-3f);
    }
    for (float x : {1.0001f, 1.1f, 2.0f, 1e10f}) check_f("f_acosh", bits(x), acoshf(x), 2e-4f);
    for (float x : {0.0f, -0.0f, 1.0f, -1.0f, 0.75f, 3e38f, 1.2e-38f, 1024.0f, -0.1f, INFINITY, 1e-40f}) {
        int e = 0;
        const float m = frexpf(x, &e);
        check_f("f_frexp_m", bits(x), m, 0);
        check_f("f_frexp_e", bits(x), std::isinf(x) ? 0.0f : (float)e, 0);
        check_f("f_ilogb", bits(x), x == 0 ? (float)INT32_MIN : std::isinf(x) ? (float)INT32_MAX : (float)ilogbf(x), 0);
        const float hx = (float)(_Float16)x;
        const float hm = frexpf(hx, &e);
        check_f("h_frexp_m", hbits(x), hm, 0);
        check_f("h_frexp_e", hbits(x), std::isinf(hx) ? 0.0f : (float)e, 0);
    }
    check_f("h_frexp_m", 0x0001, 0.5f, 0);  // smallest half subnormal, 2^-24
    check_f("h_frexp_e", 0x0001, -23.0f, 0);
    for (auto p : {std::pair<float, float>{1.0f, 2.0f}, {1.0f, 0.0f}, {-1.0f, 0.0f}, {-1.0f, -2.0f}, {0.0f, 1.0f},
                   {-0.0f, -1.0f}, {3.0f, 3.0f}, {FLT_MAX, INFINITY}, {INFINITY, 0.0f}}) {
        uint64_t r = 0;
        ++n;
        const uint32_t want = bits(nextafterf(p.first, p.second));
        if (!r40m_folded_store(cc, data, "f_nextafter", {bits(p.first), bits(p.second), 0}, r) || (uint32_t)r != want) {
            fprintf(stderr, "R40M nextafter(%g,%g) = %08x, want %08x\n", p.first, p.second, (uint32_t)r, want);
            ++bad;
        }
    }
    {
        uint64_t r = 0;
        ++n;
        if (!r40m_folded_store(cc, data, "h_nextafter", {0x3c00, 0x4000, 0}, r) || r != 0x3c01) ++bad;
    }
    // Integers against 128-bit arithmetic
    const uint64_t V[] = {0, 1, 2, 0x7f, 0x80, 0xff, 0x7fff, 0x8000, 0xffff, 0x7fffffff, 0x80000000, 0xffffffff,
                          0x7fffffffffffffffull, 0x8000000000000000ull, ~0ull, 0x123456789abcdef1ull};
    uint32_t seed = 1;
    const auto rnd = [&]() { seed = seed * 1103515245u + 12345u; return V[(seed >> 16) % (sizeof V / sizeof *V)]; };
    for (int ti = 0; ti < 8; ++ti) {
        const int bw = (const int[]){32, 32, 16, 16, 8, 8, 64, 64}[ti];
        const bool s = !(ti & 1);
        const __int128 lo = s ? -((__int128)1 << (bw - 1)) : 0;
        const __int128 hi = s ? ((__int128)1 << (bw - 1)) - 1 : ((__int128)1 << bw) - 1;
        const auto cvt = [&](uint64_t v) -> __int128 {
            const int sh = 64 - bw;
            return s ? (__int128)((int64_t)(v << sh) >> sh) : (__int128)((v << sh) >> sh);
        };
        for (int f = 0; f < 5; ++f) for (int it = 0; it < 14; ++it) {
            const uint64_t a = rnd(), b = rnd(), c = rnd();
            const __int128 x = cvt(a), y = cvt(b), z = cvt(c);
            const auto sat = [&](__int128 v) { return v < lo ? lo : v > hi ? hi : v; };
            __int128 w = 0;
            if (f == 0) w = sat(x + y);
            else if (f == 1) w = sat(x - y);
            else if (f == 4) {
                // unsigned 64x64 does not fit a signed 128-bit value once doubled, but the product itself does not wrap
                if (!s && bw == 64) {
                    const unsigned __int128 p = (unsigned __int128)a * b;
                    const unsigned __int128 q = p + c;
                    w = q > (unsigned __int128)hi ? hi : (__int128)q;
                } else {
                    w = sat(x * y + z);
                }
            } else {
                const __int128 h = (!s && bw == 64) ? (__int128)(((unsigned __int128)a * b) >> 64) : (x * y) >> bw;
                w = cvt((uint64_t)(h + (f == 3 ? z : 0)));
            }
            const uint64_t want = (uint64_t)w;
            uint64_t r = 0;
            ++n;
            char fn[64];
            snprintf(fn, sizeof fn, "%s_%s", T[ti], I3[f]);
            if (!r40m_folded_store(cc, data, fn, {a, b, c}, r) || r != want) {
                fprintf(stderr, "R40M %s(%llx,%llx,%llx) = %llx, want %llx\n", fn, a, b, c, r, want);
                ++bad;
            }
        }
    }
    nm_air_compiler_destroy(cc);
    fprintf(stderr, "R40M stdlib: %d values, %d wrong\n", n, bad);
    assert(!bad);
    printf("PASS: test_baldur_r40m_stdlib_values\n");
}

// A real 2x/4x depth or stencil attachment with a resolve texture: the app's pass must store its samples and a
// full-screen pass must write the resolve texture through depth/stencil export, for every format and filter,
// with the action given in the descriptor or later on the encoder.
// The resolve shader itself, run by the Mac's GPU on an attachment with known samples.
static void r40m_depth_resolve_on_mac(id<MTLDevice> mac) {
    NSError *err = nil;
    id<MTLLibrary> lib = [mac newLibraryWithSource:@(kNmDepthResolveSource) options:nil error:&err];
    id<MTLLibrary> fill = [mac newLibraryWithSource:@R"(
        #include <metal_stdlib>
        using namespace metal;
        struct O { float d [[depth(any)]]; uint s [[stencil]]; };
        vertex float4 v(uint i [[vertex_id]]) { return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); }
        // Sample k of pixel (x, y): the depths are a permutation that moves with x.
        fragment O f(float4 p [[position]], uint k [[sample_id]]) {
            const uint x = uint(p.x);
            O o;
            o.d = float((k + x) % 4 + 1) / 8;
            o.s = 10 * k + x;
            return o;
        }
    )" options:nil error:&err];
    assert(lib && fill);
    id<MTLCommandQueue> q = [mac newCommandQueue];
    MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
    dd.depthCompareFunction = MTLCompareFunctionAlways;
    dd.depthWriteEnabled = YES;
    MTLStencilDescriptor *st = [MTLStencilDescriptor new];
    st.depthStencilPassOperation = MTLStencilOperationReplace;
    dd.frontFaceStencil = dd.backFaceStencil = st;
    id<MTLDepthStencilState> dss = [mac newDepthStencilStateWithDescriptor:dd];
    const auto texture = [&](NSUInteger samples) {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float_Stencil8 width:4 height:1 mipmapped:NO];
        if (samples > 1) td.textureType = MTLTextureType2DMultisample;
        td.sampleCount = samples;
        td.storageMode = MTLStorageModePrivate;
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
        return [mac newTextureWithDescriptor:td];
    };
    const auto draw = [&](id<MTLCommandBuffer> cb, id<MTLLibrary> l, NSString *vs, id<MTLFunction> fs, id<MTLTexture> dst, id<MTLTexture> depth, id<MTLTexture> stencil) {
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [l newFunctionWithName:vs];
        pd.fragmentFunction = fs;
        pd.rasterSampleCount = dst.sampleCount;
        pd.depthAttachmentPixelFormat = pd.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
        id<MTLRenderPipelineState> pso = [mac newRenderPipelineStateWithDescriptor:pd error:&err];
        if (!pso) fprintf(stderr, "%s\n", err.description.UTF8String);
        assert(pso);
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.depthAttachment.texture = rp.stencilAttachment.texture = dst;
        rp.depthAttachment.loadAction = rp.stencilAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = rp.stencilAttachment.storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
        [e setRenderPipelineState:pso];
        [e setDepthStencilState:dss];
        [e setFragmentTexture:depth atIndex:0];
        [e setFragmentTexture:stencil atIndex:1];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e endEncoding];
    };
    for (NSUInteger samples : {2, 4})
    for (uint32_t kind = 0; kind < 3; ++kind)
    for (BOOL follow : {NO, YES}) {
        id<MTLTexture> ms = texture(samples), one = texture(1);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        draw(cb, fill, @"v", [fill newFunctionWithName:@"f"], ms, nil, nil);
        MTLFunctionConstantValues *fc = [MTLFunctionConstantValues new];
        [fc setConstantValue:&kind type:MTLDataTypeUInt atIndex:0];
        [fc setConstantValue:&follow type:MTLDataTypeBool atIndex:1];
        draw(cb, lib, @"nm_ds_resolve_vs", [lib newFunctionWithName:@"nm_ds_resolve_ds" constantValues:fc error:&err], one, ms,
             [ms newTextureViewWithPixelFormat:MTLPixelFormatX32_Stencil8]);
        id<MTLBuffer> out = [mac newBufferWithLength:512 options:MTLResourceStorageModeShared];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        for (int plane = 0; plane < 2; ++plane) {
            [bl copyFromTexture:one sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(4, 1, 1)
                       toBuffer:out destinationOffset:(NSUInteger)plane * 256 destinationBytesPerRow:256 destinationBytesPerImage:256
                        options:plane ? MTLBlitOptionStencilFromDepthStencil : MTLBlitOptionDepthFromDepthStencil];
        }
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(!cb.error);
        for (uint32_t x = 0; x < 4; ++x) {
            uint32_t pick = 0;
            for (uint32_t k = 1; k < samples; ++k) {
                const uint32_t a = (k + x) % 4, b = (pick + x) % 4;
                if ((kind == 1 && a < b) || (kind == 2 && a > b)) pick = k;
            }
            const float depth = ((const float *)out.contents)[x];
            const uint8_t stencil = ((const uint8_t *)out.contents)[256 + x];
            if (depth != (float)((pick + x) % 4 + 1) / 8 || stencil != (follow ? 10 * pick : 0) + x) {
                fprintf(stderr, "samples %lu kind %u follow %d x %u: depth %f stencil %u, sample %u\n", (unsigned long)samples, kind, follow, x, depth, stencil, pick);
                assert(!"wrong resolve");
            }
        }
    }
}
static void test_baldur_r40m_depth_resolve(id<MTLDevice> dev) {
    assert([(id)dev performSelector:@selector(supportsMSAADepthResolve)]);
    id<MTLLibrary> lib = r40m_library(dev, @"vertex float4 v(uint i [[vertex_id]]) { return float4(i); }");
    const uint32_t prev = nm_v2_host_test_set_chip_id(dev, 0x44050a01u);
    nm_v2_host_test_inline_pso_state = YES;
    const auto tex = [&](MTLPixelFormat f, NSUInteger samples, MTLStorageMode sm) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor new];
        d.textureType = samples > 1 ? MTLTextureType2DMultisample : MTLTextureType2D;
        d.pixelFormat = f;
        d.width = 96;
        d.height = 64;
        d.sampleCount = samples;
        d.storageMode = sm;
        d.usage = MTLTextureUsageRenderTarget | (sm == MTLStorageModeMemoryless ? 0 : MTLTextureUsageShaderRead);
        id<MTLTexture> t = [dev newTextureWithDescriptor:d];
        assert(t);
        return t;
    };
    int cases = 0;
    for (MTLPixelFormat fmt : {MTLPixelFormatDepth16Unorm, MTLPixelFormatDepth32Float, MTLPixelFormatStencil8, MTLPixelFormatDepth32Float_Stencil8})
    for (NSUInteger samples : {2, 4})
    for (int filter = 0; filter < 3; ++filter)
    for (int planes = 1; planes < 4; ++planes)
    for (int how = 0; how < 4; ++how) @autoreleasepool {  // resolve, store+resolve, deferred resolve, deferred store only
        const BOOL hasD = fmt != MTLPixelFormatStencil8, hasS = fmt == MTLPixelFormatStencil8 || fmt == MTLPixelFormatDepth32Float_Stencil8;
        const BOOL rd = planes & 1, rs = planes & 2;
        if ((rd && !hasD) || (rs && !hasS)) continue;
        id<MTLTexture> ms = tex(fmt, samples, how == 0 ? MTLStorageModeMemoryless : MTLStorageModePrivate);
        id<MTLTexture> one = tex(fmt, 1, MTLStorageModePrivate);
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        const MTLStoreAction act = how == 0 ? MTLStoreActionMultisampleResolve
                                 : how == 1 ? MTLStoreActionStoreAndMultisampleResolve : MTLStoreActionUnknown;
        if (hasD) {
            rp.depthAttachment.texture = ms;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.storeAction = rd ? act : MTLStoreActionDontCare;
            rp.depthAttachment.resolveTexture = rd ? one : nil;
            rp.depthAttachment.depthResolveFilter = (MTLMultisampleDepthResolveFilter)filter;
        }
        if (hasS) {
            rp.stencilAttachment.texture = ms;
            rp.stencilAttachment.loadAction = MTLLoadActionClear;
            rp.stencilAttachment.storeAction = rs ? act : MTLStoreActionDontCare;
            rp.stencilAttachment.resolveTexture = rs ? one : nil;
            rp.stencilAttachment.stencilResolveFilter = filter ? MTLMultisampleStencilResolveFilterDepthResolvedSample
                                                               : MTLMultisampleStencilResolveFilterSample0;
        }
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"v"];
        pd.rasterSampleCount = samples;
        if (hasD) pd.depthAttachmentPixelFormat = fmt;
        if (hasS) pd.stencilAttachmentPixelFormat = fmt;
        NSError *err = nil;
        id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
        assert(pso);
        id<MTLCommandBuffer> cb = [[dev newCommandQueue] commandBuffer];
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        assert(enc);
        [enc setRenderPipelineState:pso];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        if (how >= 2) {
            const MTLStoreAction later = how == 2 ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
            if (rd) [enc setDepthStoreAction:later];
            if (rs) [enc setStencilStoreAction:later];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) fprintf(stderr, "%s\n", cb.error.description.UTF8String);
        assert(!cb.error);
        const auto draws = r40m_draws(dev);
        assert(!draws.empty());
        const R40mDraw &last = draws.back();
        if (getenv("R40M_DUMP")) for (const auto &d : draws)
            fprintf(stderr, "draw op=%x n=%u msaa=%x/%x depth=%x base=%x%08x sten=%x sbase=%x%08x out=%x rbout=%x\n", d.op, d.body[2], d.reg(0x8802), d.reg(0x8803), d.reg(0x8871), d.reg(0x8876), d.reg(0x8875), d.reg(0x8880), d.reg(0x8885), d.reg(0x8884), d.reg(0xa98c), d.reg(0x880b));
        const uint32_t depthCntl = last.reg(0x8871), stencilCntl = last.reg(0x8880), out = last.reg(0xa98c);
        if (how == 3) {
            assert(last.body[2] == 6u && last.reg(0xa98c) != 0xdeadbeefu);  // only the app's own draw
        } else {
            assert(last.body[2] == 3u);
            assert((last.reg(0x8802) & 3u) == 0u);  // the resolve pass is single-sampled
            assert(((out >> 8 & 0xffu) != 0xfcu) == !!rd);       // depth export
            assert(((out >> 24 & 0xffu) != 0xfcu) == !!rs);      // stencil export
            assert(((depthCntl & 3u) == 3u) == !!rd);            // depth test and write
            assert(rs ? (stencilCntl & 1u) && (stencilCntl >> 14 & 7u) == 2u : (stencilCntl & 0xff800u) == 0u);  // replace / keep
            const uint32_t base = rd ? 0x8875u : 0x8884u;
            const uint64_t va = last.reg(base) | (uint64_t)last.reg(base + 1) << 32;
            if (rd || fmt == MTLPixelFormatStencil8) assert(va == r40m_texture_va(one));
            // The app's draw rendered the MSAA surface
            const R40mDraw *app = nullptr;
            for (const auto &d : draws) if (d.body[2] == 6u) app = &d;
            assert(app && (app->reg(0x8802) & 3u) == (samples == 2 ? 1u : 2u));
        }
        ++cases;
    }
    nm_v2_host_test_set_chip_id(dev, prev);
    nm_v2_host_test_inline_pso_state = NO;
    if (id<MTLDevice> mac = MTLCreateSystemDefaultDevice()) r40m_depth_resolve_on_mac(mac);
    else fprintf(stderr, "R40M depth/stencil resolve: no Mac GPU, shader not run\n");
    fprintf(stderr, "R40M depth/stencil resolve: %d cases\n", cases);
    printf("PASS: test_baldur_r40m_depth_resolve\n");
}

// Indirect command buffers encoded on the CPU: the command stream of executeCommandsInBuffer: must be the one of
// the same commands encoded by hand, and the encoder's own state must be back afterwards.
extern "C" const uint8_t *nm_v2_host_test_transient_ptr(id<MTLDevice> device, uint64_t va, uint64_t *outBaseVa, uint64_t *outLeft);
// The last batch's words, then what its transient slices hold. Transient addresses are given relative to the
// batch's first slice, so that two command buffers with the same work compare equal.
static std::vector<uint32_t> r40m_stream(id<MTLDevice> dev) {
    std::vector<uint32_t> w(1u << 18);
    uint32_t n = 0;
    assert(nm_v2_host_test_emit_last_batch_pm4(dev, w.data(), (uint32_t)w.size(), &n));
    w.resize(n);
    std::map<uint64_t, std::pair<uint64_t, uint64_t>> used;  // chunk -> first and last slice address
    const auto transient = [&](uint32_t lo, uint32_t hi, uint64_t *base) {
        const uint64_t va = (uint64_t)(hi & 0x1ffffu) << 32 | (lo & ~63u);
        return (hi & 0x1ffffu) != 0u && nm_v2_host_test_transient_ptr(dev, va, base, nullptr) != nullptr ? va : 0ull;
    };
    // Twice: the slices the stream points to, then those that their contents (descriptors) point to.
    size_t from = 0;
    for (int level = 0; level < 2; ++level) {
        const size_t to = w.size();
        std::map<uint64_t, std::pair<uint64_t, uint64_t>> fresh;
        for (size_t i = from; i + 1 < to; ++i) {
            uint64_t base = 0;
            const uint64_t va = transient(w[i], w[i + 1], &base);
            if (!va || (level && used.count(base))) continue;
            auto it = fresh.emplace(base, std::make_pair(va, va)).first;
            it->second.first = std::min(it->second.first, va);
            it->second.second = std::max(it->second.second, va);
        }
        from = to;
        for (const auto &u : fresh) {
            uint64_t left = 0;
            const uint8_t *p = nm_v2_host_test_transient_ptr(dev, u.second.first, nullptr, &left);
            // a descriptor set holds 31 buffers of 64 bytes
            const size_t bytes = (size_t)std::min<uint64_t>(left, u.second.second - u.second.first + (level ? 64u : 2048u));
            const size_t at = w.size();
            w.resize(at + bytes / 4);
            memcpy(w.data() + at, p, bytes / 4 * 4);
            used.insert(u);
        }
    }
    for (size_t i = 0; i + 1 < w.size(); ++i) {
        uint64_t base = 0;
        // A chunk met for the first time here counts from that address.
        if (const uint64_t va = transient(w[i], w[i + 1], &base)) w[i] -= (uint32_t)used.emplace(base, std::make_pair(va, va)).first->second.first;
    }
    return w;
}
// Equal streams; prints the first differences otherwise.
static bool r40m_same(const std::vector<uint32_t> &a, const std::vector<uint32_t> &b) {
    if (a == b) return true;
    fprintf(stderr, "streams differ: %zu and %zu words\n", a.size(), b.size());
    for (size_t i = 3, shown = 0; i < a.size() && i < b.size() && shown < 12; ++i) {
        if (a[i] == b[i]) continue;
        fprintf(stderr, "  word %zu: %08x %08x (after %08x %08x %08x)\n", i, a[i], b[i], a[i - 3], a[i - 2], a[i - 1]);
        ++shown;
    }
    return false;
}
static void test_baldur_r40m_indirect_commands(id<MTLDevice> dev) {
    const uint32_t prev = nm_v2_host_test_set_chip_id(dev, 0x44050a01u);
    id<MTLLibrary> lib = r40m_library(dev, @R"(
        #include <metal_stdlib>
        using namespace metal;
        vertex float4 v(uint i [[vertex_id]], uint n [[instance_id]], device const float4 *a [[buffer(0)]], constant float4 &b [[buffer(3)]]) { return a[i] + b * n; }
        struct In { float4 p [[attribute(0)]]; };
        vertex float4 s(In i [[stage_in]]) { return i.p; }
        fragment float4 f(constant float4 &c [[buffer(1)]]) { return c; }
        fragment float4 g(constant float4 &c [[buffer(1)]], device const float4 *d [[buffer(2)]]) { return c * d[1]; }
        kernel void k1(device float4 *a [[buffer(0)]], constant float4 &b [[buffer(4)]], threadgroup float4 *t [[threadgroup(0)]], uint i [[thread_position_in_grid]], uint l [[thread_position_in_threadgroup]]) { t[l] = b; a[i] = t[l ^ 1]; }
        kernel void k2(device float4 *a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] *= 2; }
    )");
    NSError *err = nil;
    const auto fn = [&](NSString *name) { return [lib newFunctionWithName:name]; };
    const auto rpso = [&](NSString *fs) {
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = fn(@"v");
        pd.fragmentFunction = fn(fs);
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        pd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        pd.supportIndirectCommandBuffers = YES;
        id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
        assert(p && p.supportIndirectCommandBuffers);
        return p;
    };
    id<MTLRenderPipelineState> pf = rpso(@"f"), pg = rpso(@"g");
    id<MTLComputePipelineState> k1 = [dev newComputePipelineStateWithFunction:fn(@"k1") error:&err];
    id<MTLComputePipelineState> k2 = [dev newComputePipelineStateWithFunction:fn(@"k2") error:&err];
    assert(k1 && k2);
    NSMutableArray<id<MTLBuffer>> *bufs = [NSMutableArray array];
    for (int i = 0; i < 6; ++i) [bufs addObject:[dev newBufferWithLength:4096 options:MTLResourceStorageModeShared]];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> color = [dev newTextureWithDescriptor:td];
    td.pixelFormat = MTLPixelFormatDepth32Float;
    id<MTLTexture> depth = [dev newTextureWithDescriptor:td];
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = color;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.depthAttachment.texture = depth;
    rp.depthAttachment.loadAction = MTLLoadActionClear;
    id<MTLCommandQueue> q = [dev newCommandQueue];
    typedef void (^RenderBody)(id<MTLRenderCommandEncoder>);
    const auto render = [&](BOOL parallel, RenderBody body) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        if (parallel) {
            id<MTLParallelRenderCommandEncoder> pe = [cb parallelRenderCommandEncoderWithDescriptor:rp];
            id<MTLRenderCommandEncoder> e = [pe renderCommandEncoder];
            body(e);
            [e endEncoding];
            [pe endEncoding];
        } else {
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
            body(e);
            [e endEncoding];
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) fprintf(stderr, "%s\n", cb.error.description.UTF8String);
        assert(!cb.error);
        return r40m_stream(dev);
    };
    typedef void (^ComputeBody)(id<MTLComputeCommandEncoder>);
    const auto compute = [&](MTLDispatchType type, ComputeBody body) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:type];
        body(e);
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) fprintf(stderr, "%s\n", cb.error.description.UTF8String);
        assert(!cb.error);
        return r40m_stream(dev);
    };
    const auto icbFor = [&](MTLIndirectCommandType types, BOOL inheritPso, BOOL inheritBufs, NSUInteger count) {
        MTLIndirectCommandBufferDescriptor *d = [MTLIndirectCommandBufferDescriptor new];
        d.commandTypes = types;
        d.inheritPipelineState = inheritPso;
        d.inheritBuffers = inheritBufs;
        d.maxVertexBufferBindCount = d.maxFragmentBufferBindCount = d.maxKernelBufferBindCount = 8;
        id<MTLIndirectCommandBuffer> b = [dev newIndirectCommandBufferWithDescriptor:d maxCommandCount:count options:0];
        assert(b && b.size == count && b.gpuResourceID._impl != 0 && b.device == dev);
        [d setInheritBuffers:!inheritBufs];  // the descriptor is copied
        return b;
    };
    const MTLIndirectCommandType draws = MTLIndirectCommandTypeDraw | MTLIndirectCommandTypeDrawIndexed;
    const float white[4] = {1, 1, 1, 1};
    // The state the encoder has before and must have after an ICB that sets everything itself.
    static BOOL inlineBytes;
    const auto own = [&](id<MTLRenderCommandEncoder> e) {
        [e setRenderPipelineState:pf];
        [e setVertexBuffer:bufs[0] offset:256 atIndex:0];
        if (inlineBytes) [e setVertexBytes:white length:16 atIndex:3];
        else [e setVertexBuffer:bufs[4] offset:48 atIndex:3];
        [e setFragmentBuffer:bufs[1] offset:512 atIndex:1];
    };
    RenderBody byHand = ^(id<MTLRenderCommandEncoder> e) {
        own(e);
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        // command 1
        [e setRenderPipelineState:pg];
        [e setVertexBuffer:bufs[2] offset:16 atIndex:0];
        [e setVertexBuffer:bufs[3] offset:0 atIndex:3];
        [e setFragmentBuffer:bufs[4] offset:256 atIndex:1];
        [e setFragmentBuffer:bufs[5] offset:64 atIndex:2];
        [e drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:5 vertexCount:7 instanceCount:3 baseInstance:2];
        // command 3: same pipeline, and what it leaves out is unbound
        [e setVertexBuffer:bufs[3] offset:32 atIndex:0];
        [e setVertexBuffer:nil offset:0 atIndex:3];
        [e setFragmentBuffer:bufs[5] offset:0 atIndex:1];
        [e setFragmentBuffer:nil offset:0 atIndex:2];
        [e drawIndexedPrimitives:MTLPrimitiveTypeLine indexCount:12 indexType:MTLIndexTypeUInt16 indexBuffer:bufs[1]
               indexBufferOffset:8 instanceCount:2 baseVertex:-3 baseInstance:9];
        own(e);
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:3 vertexCount:3];
    };
    const auto fill = [&](id<MTLIndirectCommandBuffer> b, NSUInteger at) {
        id<MTLIndirectRenderCommand> c = [b indirectRenderCommandAtIndex:at];
        [c setRenderPipelineState:pf];
        [c setRenderPipelineState:pg];
        [c setVertexBuffer:bufs[1] offset:16 atIndex:0];
        [c setVertexBuffer:bufs[2] offset:16 atIndex:0];
        [c setVertexBuffer:bufs[3] offset:0 atIndex:3];
        [c setFragmentBuffer:bufs[4] offset:256 atIndex:1];
        [c setFragmentBuffer:bufs[5] offset:64 atIndex:2];
        [c drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:5 vertexCount:7 instanceCount:3 baseInstance:2];
        c = [b indirectRenderCommandAtIndex:at + 1];  // reset: draws nothing
        [c setRenderPipelineState:pg];
        [c drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:99 instanceCount:1 baseInstance:0];
        [c reset];
        c = [b indirectRenderCommandAtIndex:at + 2];
        [c setRenderPipelineState:pg];
        [c setVertexBuffer:bufs[3] offset:32 atIndex:0];
        [c setFragmentBuffer:bufs[5] offset:0 atIndex:1];
        [c drawIndexedPrimitives:MTLPrimitiveTypeLine indexCount:12 indexType:MTLIndexTypeUInt16 indexBuffer:bufs[1]
               indexBufferOffset:8 instanceCount:2 baseVertex:-3 baseInstance:9];
        c = [b indirectRenderCommandAtIndex:at + 3];  // outside the executed range
        [c setRenderPipelineState:pf];
        [c drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:77 instanceCount:1 baseInstance:0];
    };
    id<MTLIndirectCommandBuffer> a = icbFor(draws, NO, NO, 8);
    assert([a indirectRenderCommandAtIndex:8] == nil);
    fill(a, 1);
    id<MTLBuffer> rangeBuf = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    const uint32_t cpuRange[2] = {1, 3};
    memcpy((uint8_t *)rangeBuf.contents + 8, cpuRange, 8);
    for (BOOL parallel : {NO, YES}) {
        render(parallel, byHand);  // fills the caches
        const auto want = render(parallel, byHand);
        assert(r40m_same(want, render(parallel, byHand)));  // the comparison itself is stable
        assert(r40m_draws(dev).size() == 4u);
        const auto run = [&](id<MTLIndirectCommandBuffer> b, NSRange r, BOOL indirect) {
            return render(parallel, ^(id<MTLRenderCommandEncoder> e) {
                own(e);
                [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [e useResource:b usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
                if (indirect) [e executeCommandsInBuffer:b indirectBuffer:rangeBuf indirectBufferOffset:8];
                else [e executeCommandsInBuffer:b withRange:r];
                [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:3 vertexCount:3];
            });
        };
        assert(r40m_same(want, run(a, NSMakeRange(1, 3), NO)));
        assert(r40m_same(want, run(a, NSMakeRange(1, 3), YES)));
        assert(run(a, NSMakeRange(1, 4), NO) != want);
        // Inline bytes come back too: the last draw reads the slice of the only upload there was.
        inlineBytes = YES;
        const auto hand = render(parallel, byHand), replay = run(a, NSMakeRange(1, 3), NO);
        inlineBytes = NO;
        size_t diff = 0;
        uint32_t replayed = ~0u;
        for (size_t i = 0; i < want.size() && i < replay.size(); ++i) {
            if (hand[i] == replay[i]) continue;
            if (diff++ == 0) replayed = replay[i];
        }
        assert(replay.size() < hand.size() && replayed == 0u);
        // Copied with the blit encoder, and the copy survives a reset of the source.
        id<MTLIndirectCommandBuffer> copy = icbFor(draws, NO, NO, 6), src = icbFor(draws, NO, NO, 6);
        fill(src, 0);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyIndirectCommandBuffer:src sourceRange:NSMakeRange(0, 4) destination:copy destinationIndex:2];
        [bl optimizeIndirectCommandBuffer:copy withRange:NSMakeRange(0, 6)];
        [bl resetCommandsInBuffer:src withRange:NSMakeRange(0, 6)];
        [bl resetCommandsInBuffer:copy withRange:NSMakeRange(5, 1)];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(!cb.error);
        assert(r40m_same(want, run(copy, NSMakeRange(0, 6), NO)));
        run(src, NSMakeRange(0, 6), NO);
        assert(r40m_draws(dev).size() == 2u);
    }

    // Inherited pipeline and buffers.
    id<MTLIndirectCommandBuffer> inh = icbFor(draws, YES, YES, 2);
    [[inh indirectRenderCommandAtIndex:0] drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:1 vertexCount:6 instanceCount:2 baseInstance:1];
    [[inh indirectRenderCommandAtIndex:1] drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:2 vertexCount:9 instanceCount:1 baseInstance:0];
    assert(r40m_same(render(NO, ^(id<MTLRenderCommandEncoder> e) {
               own(e);
               [e executeCommandsInBuffer:inh withRange:NSMakeRange(0, 2)];
           }), render(NO, ^(id<MTLRenderCommandEncoder> e) {
               own(e);
               [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:1 vertexCount:6 instanceCount:2 baseInstance:1];
               [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:2 vertexCount:9 instanceCount:1 baseInstance:0];
           })));

    // A vertex stride given with the buffer belongs to the command too.
    MTLRenderPipelineDescriptor *sd = [MTLRenderPipelineDescriptor new];
    sd.vertexFunction = fn(@"s");
    sd.fragmentFunction = fn(@"f");
    sd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    sd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    MTLVertexDescriptor *vd = [MTLVertexDescriptor vertexDescriptor];
    vd.attributes[0].format = MTLVertexFormatFloat4;
    vd.attributes[0].bufferIndex = 5;
    vd.layouts[5].stride = MTLBufferLayoutStrideDynamic;
    sd.vertexDescriptor = vd;
    id<MTLRenderPipelineState> ps = [dev newRenderPipelineStateWithDescriptor:sd error:&err];
    assert(ps);
    id<MTLIndirectCommandBuffer> stride = icbFor(draws, YES, NO, 1);
    [[stride indirectRenderCommandAtIndex:0] setVertexBuffer:bufs[2] offset:16 attributeStride:48 atIndex:5];
    [[stride indirectRenderCommandAtIndex:0] setFragmentBuffer:bufs[1] offset:512 atIndex:1];
    [[stride indirectRenderCommandAtIndex:0] drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:1 vertexCount:6 instanceCount:2 baseInstance:1];
    assert(r40m_same(render(NO, ^(id<MTLRenderCommandEncoder> e) {
               [e setRenderPipelineState:ps];
               [e setVertexBuffer:bufs[2] offset:16 attributeStride:32 atIndex:5];
               [e setFragmentBuffer:bufs[1] offset:512 atIndex:1];
               [e executeCommandsInBuffer:stride withRange:NSMakeRange(0, 1)];
               [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
           }), render(NO, ^(id<MTLRenderCommandEncoder> e) {
               [e setRenderPipelineState:ps];
               [e setFragmentBuffer:bufs[1] offset:512 atIndex:1];
               [e setVertexBuffer:bufs[2] offset:16 attributeStride:48 atIndex:5];
               [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:1 vertexCount:6 instanceCount:2 baseInstance:1];
               [e setVertexBuffer:bufs[2] offset:16 attributeStride:32 atIndex:5];
               [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
           })));

    // Raster state of iOS 26 that the commands may own.
    if (@available(macOS 26.0, *)) {
        MTLIndirectCommandBufferDescriptor *d = [MTLIndirectCommandBufferDescriptor new];
        d.commandTypes = MTLIndirectCommandTypeDraw;
        d.inheritPipelineState = d.inheritBuffers = YES;
        d.inheritDepthStencilState = d.inheritDepthBias = d.inheritDepthClipMode = NO;
        d.inheritCullMode = d.inheritFrontFacingWinding = d.inheritTriangleFillMode = NO;
        id<MTLIndirectCommandBuffer> st = [dev newIndirectCommandBufferWithDescriptor:d maxCommandCount:1 options:0];
        MTLDepthStencilDescriptor *dd = [MTLDepthStencilDescriptor new];
        dd.depthCompareFunction = MTLCompareFunctionLess;
        dd.depthWriteEnabled = YES;
        id<MTLDepthStencilState> less = [dev newDepthStencilStateWithDescriptor:dd];
        dd.depthCompareFunction = MTLCompareFunctionGreater;
        id<MTLDepthStencilState> greater = [dev newDepthStencilStateWithDescriptor:dd];
        id<MTLIndirectRenderCommand> c = [st indirectRenderCommandAtIndex:0];
        [c setDepthStencilState:greater];
        [c setDepthBias:1 slopeScale:2 clamp:3];
        [c setDepthClipMode:MTLDepthClipModeClamp];
        [c setCullMode:MTLCullModeFront];
        [c setFrontFacingWinding:MTLWindingCounterClockwise];
        [c setTriangleFillMode:MTLTriangleFillModeLines];
        [c drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:1 vertexCount:6 instanceCount:1 baseInstance:0];
        const auto base = [&](id<MTLRenderCommandEncoder> e) {
            [e setDepthStencilState:less];
            [e setDepthBias:0 slopeScale:0 clamp:0];
            [e setDepthClipMode:MTLDepthClipModeClip];
            [e setCullMode:MTLCullModeBack];
            [e setFrontFacingWinding:MTLWindingClockwise];
            [e setTriangleFillMode:MTLTriangleFillModeFill];
        };
        assert(r40m_same(render(NO, ^(id<MTLRenderCommandEncoder> e) {
                   own(e);
                   base(e);
                   [e executeCommandsInBuffer:st withRange:NSMakeRange(0, 1)];
                   [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
               }), render(NO, ^(id<MTLRenderCommandEncoder> e) {
                   own(e);
                   base(e);
                   [e setDepthStencilState:greater];
                   [e setDepthBias:1 slopeScale:2 clamp:3];
                   [e setDepthClipMode:MTLDepthClipModeClamp];
                   [e setCullMode:MTLCullModeFront];
                   [e setFrontFacingWinding:MTLWindingCounterClockwise];
                   [e setTriangleFillMode:MTLTriangleFillModeLines];
                   [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:1 vertexCount:6];
                   base(e);
                   [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
               })));
    }

    // Compute, serial and concurrent, with threadgroup memory, a barrier and state restored afterwards.
    const auto ownCs = [&](id<MTLComputeCommandEncoder> e) {
        [e setComputePipelineState:k2];
        [e setBuffer:bufs[0] offset:64 atIndex:0];
        [e setBytes:white length:16 atIndex:4];
        [e setThreadgroupMemoryLength:32 atIndex:0];
    };
    const MTLSize g8 = MTLSizeMake(8, 1, 1);
    id<MTLIndirectCommandBuffer> ci = icbFor(MTLIndirectCommandTypeConcurrentDispatch | MTLIndirectCommandTypeConcurrentDispatchThreads, NO, NO, 3);
    id<MTLIndirectComputeCommand> cc = [ci indirectComputeCommandAtIndex:0];
    [cc setComputePipelineState:k1];
    [cc setKernelBuffer:bufs[1] offset:0 atIndex:0];
    [cc setKernelBuffer:bufs[2] offset:16 atIndex:4];
    [cc setThreadgroupMemoryLength:128 atIndex:0];
    [cc concurrentDispatchThreadgroups:MTLSizeMake(3, 2, 1) threadsPerThreadgroup:g8];
    cc = [ci indirectComputeCommandAtIndex:2];
    [cc setComputePipelineState:k2];
    [cc setKernelBuffer:bufs[1] offset:32 atIndex:0];
    [cc setBarrier];
    [cc concurrentDispatchThreads:MTLSizeMake(21, 1, 1) threadsPerThreadgroup:g8];
    for (MTLDispatchType type : {MTLDispatchTypeSerial, MTLDispatchTypeConcurrent}) {
        const auto want = compute(type, ^(id<MTLComputeCommandEncoder> e) {
            ownCs(e);
            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:g8];
            [e setComputePipelineState:k1];
            [e setBuffer:bufs[1] offset:0 atIndex:0];
            [e setBuffer:bufs[2] offset:16 atIndex:4];
            [e setThreadgroupMemoryLength:128 atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake(3, 2, 1) threadsPerThreadgroup:g8];
            [e setComputePipelineState:k2];
            [e setBuffer:bufs[1] offset:32 atIndex:0];
            [e setBuffer:nil offset:0 atIndex:4];
            [e memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
            [e dispatchThreads:MTLSizeMake(21, 1, 1) threadsPerThreadgroup:g8];
            ownCs(e);
            [e dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:g8];
        });
        assert(r40m_draws(dev).size() == 4u);
        assert(r40m_same(want, compute(type, ^(id<MTLComputeCommandEncoder> e) {
                   ownCs(e);
                   [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:g8];
                   [e executeCommandsInBuffer:ci withRange:NSMakeRange(0, 3)];
                   [e dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:g8];
               })));
    }

    // Bad ranges and ranges that only the GPU knows are errors, not wrong work.
    const auto fails = [&](ComputeBody body) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        body(e);
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return cb.error != nil;
    };
    assert(fails(^(id<MTLComputeCommandEncoder> e) { [e executeCommandsInBuffer:ci withRange:NSMakeRange(2, 2)]; }));
    id<MTLBuffer> priv = [dev newBufferWithLength:16 options:MTLResourceStorageModePrivate];
    assert(fails(^(id<MTLComputeCommandEncoder> e) { [e executeCommandsInBuffer:ci indirectBuffer:priv indirectBufferOffset:0]; }));
    nm_v2_host_test_set_chip_id(dev, prev);
    printf("PASS: test_baldur_r40m_indirect_commands\n");
}

extern "C" uint64_t *nm_v2_host_test_counter_ticks(id sampleBuffer, uint64_t *outVa, uint64_t **outClock);
// Timestamps at encoder boundaries: where the samples go in the stream, and the conversion to nanoseconds on the
// CPU and, with the Mac's own GPU, in the kernel that resolveCounters: runs.
static void test_baldur_r40m_counters(id<MTLDevice> dev) {
    const uint32_t prev = nm_v2_host_test_set_chip_id(dev, 0x44050a01u);
    assert([dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]);
    assert([dev supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary]);
    assert([dev supportsCounterSampling:MTLCounterSamplingPointAtBlitBoundary]);
    assert(![dev supportsCounterSampling:MTLCounterSamplingPointAtDrawBoundary]);
    assert(![dev supportsCounterSampling:MTLCounterSamplingPointAtTileDispatchBoundary]);
    assert(dev.counterSets.count == 1u);
    id<MTLCounterSet> set = dev.counterSets[0];
    assert([set.name isEqualToString:MTLCommonCounterSetTimestamp] && set.counters.count == 1u &&
           [set.counters[0].name isEqualToString:MTLCommonCounterTimestamp]);
    NSError *err = nil;
    MTLCounterSampleBufferDescriptor *sd = [MTLCounterSampleBufferDescriptor new];
    sd.sampleCount = 8;
    assert(![dev newCounterSampleBufferWithDescriptor:sd error:&err] && [err.domain isEqualToString:MTLCounterErrorDomain]);
    sd.counterSet = set;
    sd.sampleCount = 4097;
    assert(![dev newCounterSampleBufferWithDescriptor:sd error:&err] && err.code == MTLCounterSampleBufferErrorInvalid);
    sd.sampleCount = 8;
    sd.label = @"t";
    id<MTLCounterSampleBuffer> sb = [dev newCounterSampleBufferWithDescriptor:sd error:&err];
    assert(sb && sb.sampleCount == 8u && sb.device == dev && [sb.label isEqualToString:@"t"]);
    uint64_t va = 0, *clock = nullptr;
    uint64_t *ticks = nm_v2_host_test_counter_ticks(sb, &va, &clock);

    id<MTLLibrary> lib = r40m_library(dev, @"vertex float4 v(uint i [[vertex_id]]) { return float4(i); } fragment float4 f() { return 1; }"
                                            "kernel void k(device uint *a [[buffer(0)]]) { a[0] = 1; }");
    MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [lib newFunctionWithName:@"v"];
    pd.fragmentFunction = [lib newFunctionWithName:@"f"];
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    pd.rasterSampleCount = 4;
    id<MTLRenderPipelineState> rs = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
    id<MTLComputePipelineState> cs = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"k"] error:&err];
    id<MTLBuffer> buf = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> one = [dev newTextureWithDescriptor:td];
    td.textureType = MTLTextureType2DMultisample;
    td.sampleCount = 4;
    id<MTLTexture> ms = [dev newTextureWithDescriptor:td];
    id<MTLCommandQueue> q = [dev newCommandQueue];
    // What the stream holds: a sample as its index, a draw as 100 and a dispatch as 200.
    const auto order = [&](void (^body)(id<MTLCommandBuffer>)) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        body(cb);
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) fprintf(stderr, "%s\n", cb.error.description.UTF8String);
        assert(!cb.error);
        std::vector<int> out;
        for (const R40mDraw &d : r40m_draws(dev)) {
            if (d.op == 0x38) out.push_back(100);
            else if (d.op != 0x3e) out.push_back(200);
            else out.push_back((int)(((d.body[1] | (uint64_t)d.body[2] << 32) - va) / 8));
        }
        return out;
    };
    const std::vector<int> render = {0, 2, 100, 1, 3}, compute = {4, 200, 6, 200, 5}, blit = {1, 7, 2};
    for (BOOL parallel : {NO, YES}) {
        assert(order(^(id<MTLCommandBuffer> cb) {
                   MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                   rp.colorAttachments[0].texture = ms;
                   rp.colorAttachments[0].resolveTexture = one;
                   rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                   rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
                   rp.sampleBufferAttachments[0].sampleBuffer = sb;
                   rp.sampleBufferAttachments[0].startOfVertexSampleIndex = 0;
                   rp.sampleBufferAttachments[0].endOfVertexSampleIndex = 1;
                   rp.sampleBufferAttachments[0].startOfFragmentSampleIndex = 2;
                   rp.sampleBufferAttachments[0].endOfFragmentSampleIndex = 3;
                   id<MTLParallelRenderCommandEncoder> pe = parallel ? [cb parallelRenderCommandEncoderWithDescriptor:rp] : nil;
                   id<MTLRenderCommandEncoder> e = parallel ? [pe renderCommandEncoder] : [cb renderCommandEncoderWithDescriptor:rp];
                   [e setRenderPipelineState:rs];
                   [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                   [e endEncoding];
                   [pe endEncoding];
               }) == render);
    }
    assert(order(^(id<MTLCommandBuffer> cb) {
               MTLComputePassDescriptor *cp = [MTLComputePassDescriptor computePassDescriptor];
               cp.sampleBufferAttachments[1].sampleBuffer = sb;
               cp.sampleBufferAttachments[1].startOfEncoderSampleIndex = 4;
               cp.sampleBufferAttachments[1].endOfEncoderSampleIndex = 5;
               id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDescriptor:cp];
               [e setComputePipelineState:cs];
               [e setBuffer:buf offset:0 atIndex:0];
               [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
               [e sampleCountersInBuffer:sb atSampleIndex:6 withBarrier:YES];
               [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
               [e endEncoding];
           }) == compute);
    assert(order(^(id<MTLCommandBuffer> cb) {
               MTLBlitPassDescriptor *bp = [MTLBlitPassDescriptor blitPassDescriptor];
               bp.sampleBufferAttachments[0].sampleBuffer = sb;
               bp.sampleBufferAttachments[0].startOfEncoderSampleIndex = 1;
               bp.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2;
               id<MTLBlitCommandEncoder> e = [cb blitCommandEncoderWithDescriptor:bp];
               [e sampleCountersInBuffer:sb atSampleIndex:7 withBarrier:NO];
               [e endEncoding];
           }) == blit);

    // Unwritten samples are errors; the others are nanoseconds around the common instant.
    const uint64_t kErr = MTLCounterErrorValue;
    for (int i = 0; i < 8; ++i) assert(ticks[i] == kErr);
    clock[0] = 19200000ull * 1000;
    clock[1] = 5000000000ull;
    const uint64_t raw[8] = {clock[0], clock[0] + 19200000, clock[0] - 19200000, kErr, clock[0] + 12, clock[0] - 1, clock[0] + 192, clock[0] + 19200000ull * 3600};
    const uint64_t ns[8] = {5000000000ull, 6000000000ull, 4000000000ull, kErr, 5000000625ull, 4999999948ull, 5000010000ull, 3605000000000ull};
    memcpy(ticks, raw, sizeof(raw));
    NSData *got = [sb resolveCounterRange:NSMakeRange(0, 8)];
    assert(got.length == sizeof(ns) && memcmp(got.bytes, ns, sizeof(ns)) == 0);
    got = [sb resolveCounterRange:NSMakeRange(6, 1)];
    assert(got.length == 8u && memcmp(got.bytes, ns + 6, 8) == 0);
    assert(![sb resolveCounterRange:NSMakeRange(7, 2)]);

    // resolveCounters: dispatches the kernel over the range.
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    [be resolveCounters:sb inRange:NSMakeRange(2, 5) destinationBuffer:buf destinationOffset:256];
    [be endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    assert(!cb.error);
    const auto d = r40m_draws(dev);
    assert(d.size() == 1u && d[0].op == 0x33);
    cb = [q commandBuffer];
    be = [cb blitCommandEncoder];
    [be resolveCounters:sb inRange:NSMakeRange(2, 5) destinationBuffer:buf destinationOffset:4096 - 32];
    [be endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    assert(cb.error);
    if (id<MTLDevice> mac = MTLCreateSystemDefaultDevice()) {
        id<MTLLibrary> ml = [mac newLibraryWithSource:@(kNmCounterResolveSource) options:nil error:&err];
        id<MTLComputePipelineState> mp = [mac newComputePipelineStateWithFunction:[ml newFunctionWithName:@"nm_counter_resolve"] error:&err];
        assert(mp);
        id<MTLBuffer> in = [mac newBufferWithBytes:raw length:sizeof(raw) options:0], out = [mac newBufferWithLength:sizeof(raw) options:0];
        cb = [[mac newCommandQueue] commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:mp];
        [e setBuffer:in offset:0 atIndex:0];
        [e setBuffer:out offset:0 atIndex:1];
        [e setBytes:clock length:16 atIndex:2];
        [e dispatchThreads:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(!cb.error && memcmp(out.contents, ns, sizeof(ns)) == 0);
    } else {
        fprintf(stderr, "R40M counters: no Mac GPU, kernel not run\n");
    }
    nm_v2_host_test_set_chip_id(dev, prev);
    printf("PASS: test_baldur_r40m_counters\n");
}

#include "nmv2_nir_run.inc"
extern "C" NSData *nm_v2_host_test_fetch_constants(id pipeline);
// Compute kernels with [[stage_in]]: every attribute format and step function, against the Mac's GPU.
static void test_baldur_r40m_compute_stage_in(id<MTLDevice> dev) {
    const uint32_t prev = nm_v2_host_test_set_chip_id(dev, 0x44050a01u);
    NmAirCompiler *cc = nullptr;
    assert(nm_air_compiler_create(0x44050a01u, &cc) == NM_AIR_OK && cc);
    id<MTLDevice> mac = MTLCreateSystemDefaultDevice();
    if (!mac) fprintf(stderr, "R40M compute stage_in: no Mac GPU, results not compared\n");
    NSError *err = nil;
    NSString *src = @R"(
        #include <metal_stdlib>
        using namespace metal;
        struct O { float4 a; uint4 b; uint4 r; };
        #define K(name, A, B) \
        struct I##name { A a [[attribute(3)]]; B b [[attribute(30)]]; }; \
        kernel void name(I##name in [[stage_in]], device O *o [[buffer(0)]], uint2 g [[thread_position_in_grid]], \
                         uint2 org [[grid_origin]], uint2 size [[grid_size]]) { \
            o[g.x + 4 * g.y] = {float4(in.a), uint4(int4(in.b)), uint4(org, size)}; }
        K(kff, float4, float4) K(kuu, uint4, uint4) K(kii, int4, int4)
        #define K1(name, A, W) \
        struct I##name { A a [[attribute(3)]]; }; \
        kernel void name(I##name in [[stage_in]], device O *o [[buffer(0)]], uint2 g [[thread_position_in_grid]]) { \
            o[g.x + 4 * g.y] = {float4(W), uint4(0), uint4(0)}; }
        K1(kh4, half4, in.a) K1(kf2, float2, in.a.xyxy) K1(kf1, float, in.a) K1(kus2, ushort2, in.a.xyxy) K1(ks4, short4, in.a) K1(kuc4, uchar4, in.a)
    )";
    id<MTLLibrary> lib = r40m_library(dev, src), macLib = [mac newLibraryWithSource:src options:nil error:&err];
    NSData *bytes = [(NSObject *)lib valueForKey:@"_metallibData"];
    NSMutableData *data = [NSMutableData dataWithLength:4096], *index = [NSMutableData dataWithLength:256];
    for (NSUInteger i = 0; i < 4096; ++i) ((uint8_t *)data.mutableBytes)[i] = (uint8_t)(i * 167 + i / 7);
    for (NSUInteger i = 0; i < 4096; i += 24) ((uint8_t *)data.mutableBytes)[i + 3] = 0x3f;  // some ordinary floats
    for (NSUInteger i = 0; i < 64; ++i) ((uint32_t *)index.mutableBytes)[i] = (uint32_t)(i * 7 % 16);
    int cases = 0, bad = 0;
    struct Case { const char *fn; int format; NSUInteger offset, stride, rate; MTLStepFunction step; BOOL region; MTLIndexType type; };
    const auto run = [&](const Case &c) {
        MTLComputePipelineDescriptor *pd = [MTLComputePipelineDescriptor new];
        MTLStageInputOutputDescriptor *sd = [MTLStageInputOutputDescriptor new];
        sd.attributes[3].format = (MTLAttributeFormat)c.format;
        sd.attributes[3].bufferIndex = 2;
        sd.attributes[3].offset = c.offset;
        sd.layouts[2].stride = c.stride;
        sd.layouts[2].stepFunction = c.step;
        sd.layouts[2].stepRate = c.step == MTLStepFunctionConstant ? 0 : c.rate;
        const BOOL two = strlen(c.fn) == 3 && c.fn[1] == c.fn[2];
        if (two) {
            sd.attributes[30].format = (MTLAttributeFormat)c.format;
            sd.attributes[30].bufferIndex = 30;  // the slot the region would take
            sd.layouts[30].stride = 32;
            sd.layouts[30].stepFunction = MTLStepFunctionThreadPositionInGridY;
        }
        if (c.step >= MTLStepFunctionThreadPositionInGridXIndexed) {
            sd.indexBufferIndex = 5;
            sd.indexType = c.type;
        }
        pd.stageInputDescriptor = sd;
        pd.computeFunction = [lib newFunctionWithName:@(c.fn)];
        assert(pd.computeFunction);
        assert(![dev newComputePipelineStateWithFunction:pd.computeFunction error:&err]);  // needs the layout
        id<MTLComputePipelineState> ours = [dev newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionNone reflection:nil error:&err];
        if (!ours) fprintf(stderr, "%s\n", err.description.UTF8String);
        assert(ours);
        ++cases;
        // ours, thread by thread
        const uint32_t region[6] = {c.region ? 2u : 0u, c.region ? 1u : 0u, 0, c.region ? 4u : 0u, c.region ? 2u : 0u, c.region ? 1u : 0u};
        NSData *constants = nm_v2_host_test_fetch_constants(ours);
        NmAirFetchSetup setup{};
        for (const auto *v = (const NmAirFuncConstValue *)constants.bytes; (const uint8_t *)v < (const uint8_t *)constants.bytes + constants.length; ++v) {
            if (v->index == NM_AIR_FC_FETCH_SETUP) memcpy(&setup, v->data, sizeof(setup));
        }
        assert(setup.region_buffer < 31u && setup.region_buffer != 0u && setup.region_buffer != 2u && !(two && setup.region_buffer == 30u));
        R40mNir nir;
        nir.text = r40m_nir(cc, bytes, c.fn, constants);
        NSMutableData *out = [NSMutableData dataWithLength:8 * 48];
        nir.buffers[0] = out;
        nir.buffers[2] = nir.buffers[30] = data;
        nir.buffers[5] = index;
        nir.buffers[setup.region_buffer] = [NSMutableData dataWithBytes:region length:24];
        nir.sysvals["load_workgroup_size"] = {2, 2, 1};
        for (uint32_t t = 0; t < 8; ++t) {
            nir.sysvals["load_workgroup_id"] = {t % 4 / 2, 0, 0};
            nir.sysvals["load_local_invocation_id"] = {t % 2, t / 4, 0};
            nir.run();
        }
        if (!mac) return;
        pd.computeFunction = [macLib newFunctionWithName:@(c.fn)];
        id<MTLComputePipelineState> ps = [mac newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionNone reflection:nil error:&err];
        if (!ps) fprintf(stderr, "Mac: %s\n", err.description.UTF8String);
        assert(ps);
        id<MTLBuffer> mo = [mac newBufferWithLength:out.length options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [[mac newCommandQueue] commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:ps];
        [e setBuffer:mo offset:0 atIndex:0];
        [e setBytes:data.bytes length:data.length atIndex:2];
        [e setBytes:data.bytes length:data.length atIndex:30];
        [e setBytes:index.bytes length:index.length atIndex:5];
        if (c.region) [e setStageInRegion:MTLRegionMake2D(2, 1, 4, 2)];
        [e dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(2, 2, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(!cb.error);
        const uint32_t *w = (const uint32_t *)mo.contents, *g = (const uint32_t *)out.bytes;
        for (NSUInteger i = 0; i < out.length / 4; ++i) {
            const float fw = R40mNir::f(w[i]), fg = R40mNir::f(g[i]);
            const bool isFloat = i % 12 < 4;
            const float tiny = c.fn[1] == 'h' ? 6.2e-5f : 1.2e-38f;
            // normalized values may differ in the last bits, half4 may stay a float4, and a flushed denormal is a zero
            if (isFloat ? !(fw == fg || (std::isnan(fw) && std::isnan(fg)) || fabsf(fw - fg) <= (c.fn[1] == 'h' ? 5e-4f : 3e-7f) * fabsf(fw) || (fabsf(fw) < tiny && fabsf(fg) < tiny))
                        : w[i] != g[i]) {
                if (++bad < 20) fprintf(stderr, "R40M stage_in %s format %d offset %lu stride %lu step %lu thread %lu word %lu: %08x (%g), Mac %08x (%g)\n", c.fn, c.format,
                                        (unsigned long)c.offset, (unsigned long)c.stride, (unsigned long)c.step, (unsigned long)i / 12, (unsigned long)i % 12, g[i], fg, w[i], fw);
                break;
            }
        }
    };
    const auto kind = [](int f) {  // u, i or f: what the format gives the shader
        if (f <= 3 || (f >= 13 && f <= 15) || (f >= 36 && f <= 39) || f == 45 || f == 49) return 'u';
        if (f <= 6 || (f >= 16 && f <= 18) || (f >= 32 && f <= 35) || f == 46 || f == 50) return 'i';
        return 'f';
    };
    for (int f = 1; f <= 55; ++f) {
        if (f == 43 || f == 44) continue;
        const char k = kind(f);
        const char *fn = k == 'u' ? "kuu" : k == 'i' ? "kii" : "kff";
        run({fn, f, 0, 16, 1, MTLStepFunctionThreadPositionInGridX, NO, MTLIndexTypeUInt16});
        run({fn, f, 4, 20, 1, MTLStepFunctionThreadPositionInGridX, YES, MTLIndexTypeUInt16});
        if (k == 'f') {
            run({"kh4", f, 4, 16, 1, MTLStepFunctionThreadPositionInGridX, NO, MTLIndexTypeUInt16});
            run({"kf2", f, 0, 16, 1, MTLStepFunctionThreadPositionInGridX, NO, MTLIndexTypeUInt16});
            run({"kf1", f, 8, 24, 1, MTLStepFunctionThreadPositionInGridY, NO, MTLIndexTypeUInt16});
        }
        const bool bytes1 = f <= 12 || (f >= 45 && f <= 48), bytes2 = (f >= 13 && f <= 27) || (f >= 49 && f <= 53);
        if (bytes1 || bytes2) run({fn, f, bytes1 ? 3u : 2u, 12, 1, MTLStepFunctionThreadPositionInGridX, NO, MTLIndexTypeUInt16});
    }
    run({"kus2", 14, 0, 8, 1, MTLStepFunctionThreadPositionInGridX, NO, MTLIndexTypeUInt16});
    run({"ks4", 17, 0, 8, 1, MTLStepFunctionThreadPositionInGridX, NO, MTLIndexTypeUInt16});
    run({"kuc4", 2, 0, 8, 1, MTLStepFunctionThreadPositionInGridX, NO, MTLIndexTypeUInt16});
    for (NSUInteger rate : {1, 2, 3}) for (BOOL region : {NO, YES})
    for (MTLStepFunction step : {MTLStepFunctionConstant, MTLStepFunctionThreadPositionInGridX, MTLStepFunctionThreadPositionInGridY,
                                 MTLStepFunctionThreadPositionInGridXIndexed, MTLStepFunctionThreadPositionInGridYIndexed})
    for (MTLIndexType type : {MTLIndexTypeUInt16, MTLIndexTypeUInt32}) {
        run({"kff", 31, 0, 16, rate, step, region, type});
    }
    fprintf(stderr, "R40M compute stage_in: %d cases, %d wrong\n", cases, bad);
    assert(!bad);

    // The region takes a buffer index for the dispatch only: what the app has there is back afterwards.
    id<MTLLibrary> l2 = r40m_library(dev, @"struct I { float4 a [[attribute(0)]]; };"
                                           "kernel void a(I in [[stage_in]], device float4 *o [[buffer(0)]]) { o[0] = in.a; }"
                                           "kernel void b(device float4 *o [[buffer(0)]], device float4 *p [[buffer(30)]]) { o[1] = p[0]; }");
    MTLComputePipelineDescriptor *pd = [MTLComputePipelineDescriptor new];
    pd.computeFunction = [l2 newFunctionWithName:@"a"];
    MTLStageInputOutputDescriptor *sd = [MTLStageInputOutputDescriptor new];
    sd.attributes[0].format = MTLAttributeFormatFloat4;
    sd.attributes[0].bufferIndex = 1;
    sd.layouts[1].stride = 16;
    sd.layouts[1].stepFunction = MTLStepFunctionThreadPositionInGridX;
    pd.stageInputDescriptor = sd;
    id<MTLComputePipelineState> pa = [dev newComputePipelineStateWithDescriptor:pd options:MTLPipelineOptionNone reflection:nil error:&err];
    id<MTLComputePipelineState> pb = [dev newComputePipelineStateWithFunction:[l2 newFunctionWithName:@"b"] error:&err];
    assert(pa && pb);
    id<MTLBuffer> x = [dev newBufferWithLength:256 options:0], y = [dev newBufferWithLength:256 options:0];
    id<MTLCommandQueue> q = [dev newCommandQueue];
    const auto stream = [&](int how) {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setBuffer:x offset:0 atIndex:0];
        [e setBuffer:y offset:0 atIndex:1];
        [e setBuffer:y offset:how == 2 ? 32 : 16 atIndex:30];
        [e setComputePipelineState:pa];
        [e setStageInRegion:MTLRegionMake2D(how == 3 ? 3 : 1, 0, 4, 1)];
        [e dispatchThreads:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
        if (how == 1) {
            [e setBuffer:nil offset:0 atIndex:30];
            [e setBuffer:y offset:16 atIndex:30];
        }
        [e setComputePipelineState:pb];
        [e dispatchThreads:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(4, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(!cb.error);
        return r40m_stream(dev);
    };
    const auto plain = stream(0);
    assert(r40m_same(plain, stream(0)));
    assert(r40m_same(plain, stream(1)) && plain != stream(2) && plain != stream(3));
    nm_air_compiler_destroy(cc);
    nm_v2_host_test_set_chip_id(dev, prev);
    printf("PASS: test_baldur_r40m_compute_stage_in\n");
}
extern "C" void nm_v2_host_test_swap_frozen_batches(NmV2Device *dev);
// Tessellated draws, compared with the Mac's GPU. The command stream is carried out here: each dispatch in front
// of the render pass with the buffers it binds, then the vertex function for every index of the indirect draw.
#include "../NMTessellateMetallib.h"
#include <random>
#include <set>
struct R40mTess {
    id<MTLDevice> dev;
    NmAirCompiler *cc = nullptr;
    std::map<std::string, R40mNir> kernels;
    std::vector<id<MTLBuffer>> known;            // the test's own buffers
    std::map<uint64_t, NSMutableData *> memory;  // of the driver's private buffers, by address
    uint32_t heapBytes = 0;                      // pretend the heap is this large
    std::vector<std::array<uint32_t, 18>> params;  // of each draw
    struct Header { uint32_t controlPoints, baseInstance, indexed, first; };

    R40mNir::Memory at(uint64_t va) {
        for (id<MTLBuffer> b : known) {
            if (va >= b.gpuAddress && va < b.gpuAddress + b.length) return {(uint8_t *)b.contents + (va - b.gpuAddress), (size_t)(b.gpuAddress + b.length - va)};
        }
        uint64_t left = 0;
        if (const uint8_t *p = nm_v2_host_test_transient_ptr(dev, va, nullptr, &left)) return {p, (size_t)left};
        auto m = memory.upper_bound(va);
        assert(m != memory.begin());
        --m;
        assert(va < m->first + m->second.length);
        return {(uint8_t *)m->second.mutableBytes + (va - m->first), (size_t)(m->first + m->second.length - va)};
    }
    static uint64_t address(const std::vector<uint32_t> &w, size_t i) { return (uint64_t)(w[i + 1] & 0x1ffffu) << 32 | w[i]; }
    uint64_t bound(const R40mDraw &d, uint32_t base, uint32_t slot) {
        uint64_t left = 0;
        const uint64_t set = ((uint64_t)(d.reg(base + 1) & 0x1ffffu) << 32 | d.reg(base)) & ~63ull;
        const uint32_t *x = (const uint32_t *)nm_v2_host_test_transient_ptr(dev, set, nullptr, &left);
        assert(x && left >= (slot + 1u) * 64u);
        return (uint64_t)(x[slot * 16u + 1u] & 0x1ffffu) << 32 | x[slot * 16u];
    }
    void bind(R40mNir &nir, const R40mDraw &d, uint32_t base) {
        nir.buffers.clear();
        for (uint32_t s = 0; s < 31u; ++s) if (const uint64_t va = bound(d, base, s)) nir.buffers[s] = at(va);
    }
    // Carries out the dispatches of the last batch but one: those of `quads.size()` draws.
    void prepass(const std::vector<BOOL> &quads, BOOL indirect) {
        NmV2Device *d = nm_v2_test_device_ffi(dev);
        nm_v2_host_test_swap_frozen_batches(d);
        const auto all = r40m_draws(dev);
        std::vector<uint32_t> w(1u << 18);
        uint32_t n = 0;
        assert(nm_v2_host_test_emit_last_batch_pm4(dev, w.data(), (uint32_t)w.size(), &n));
        nm_v2_host_test_swap_frozen_batches(d);
        // Between two of them: the first one has ended and shaders see what it wrote (CP_CCHE_INVALIDATE or a clean);
        // before an indirect one, the command processor does too, which reads memory.
        bool cleaned = true, idle = true, visible = true, waited = true;
        for (uint32_t i = 0; i < n;) {
            const uint32_t hd = w[i], type = hd >> 28, cnt = hd & (type == 4 ? 127u : 16383u), op = type == 7 ? hd >> 16 & 127 : 0;
            if (op == 0x46 && (w[i + 1] & 0xffu) == 0x31u) cleaned = true;   // CACHE_CLEAN
            if (op == 0x26) idle = true;                                     // CP_WAIT_FOR_IDLE
            if (op == 0x3a && idle) visible = true;                          // CP_CCHE_INVALIDATE
            if (op == 0x13 && idle && cleaned) waited = true;                // CP_WAIT_FOR_ME
            if (op == 0x33) assert(idle && (visible || cleaned));
            if (op == 0x41) assert(waited);
            if (op == 0x33 || op == 0x41) cleaned = idle = visible = waited = false;
            i += cnt + 1;
        }
        const size_t each = indirect ? 5u : 4u;
        params.clear();
        if (all.size() != each * quads.size()) { fprintf(stderr, "prepass has %zu:", all.size()); for (const auto &x : all) fprintf(stderr, " %x", x.op); fprintf(stderr, ", pass"); for (const auto &x : r40m_draws(dev)) fprintf(stderr, " %x", x.op); fprintf(stderr, "\n"); }
        assert(all.size() == each * quads.size());
        for (size_t k = 0; k < all.size(); ++k) {
            const BOOL quad = quads[k / each];
            const char *order[] = {"nm_tess_indirect", quad ? "nm_tess_count_quad" : "nm_tess_count", "nm_tess_sum", "nm_tess_place", quad ? "nm_tess_write_quad" : "nm_tess_write"};
            const char *name = order[k % each + (indirect ? 0u : 1u)];
            if (k == 0) {
                const uint64_t room = bound(all[each - 1u], 0xa9e8, 6), heap = bound(all[each - 2u], 0xa9e8, 7);
                if (!memory.count(room)) memory[room] = [NSMutableData dataWithLength:32u << 20];
                memory[heap] = [NSMutableData dataWithLength:16];
            }
            R40mNir &nir = kernels.at(name);
            bind(nir, all[k], 0xa9e8);
            uint32_t groups = 0;
            if (all[k].op == 0x33) groups = all[k].body[1];
            else memcpy(&groups, at(address(all[k].body, 1)).p, 4);
            const bool wide = strstr(name, "place") == nullptr && strstr(name, "indirect") == nullptr;
            uint32_t params[18];  // Params, last the heap's start and end
            memcpy(params, nir.buffers.at(0).p, sizeof(params));
            if (heapBytes) params[17] = params[16] + heapBytes;
            nir.buffers[0] = {params, sizeof(params)};
            if (k % each == each - 1u) {
                this->params.emplace_back();
                memcpy(this->params.back().data(), params, sizeof(params));
            }
            nir.sysvals["load_workgroup_size"] = {wide ? 64u : 1u, 1, 1};
            for (uint32_t t = 0; t < groups * (wide ? 64u : 1u); ++t) {
                nir.sysvals["load_workgroup_id"] = {wide ? t / 64u : t, 0, 0};
                nir.sysvals["load_local_invocation_id"] = {wide ? t % 64u : 0u, 0, 0};
                nir.run();
            }
        }
    }
    // The vertex function for all indices of a draw. Returns them.
    std::vector<uint32_t> draw(const R40mDraw &d, R40mNir &vs) {
        assert(d.op == 0x2a);
        const uint32_t *args = (const uint32_t *)at(address(d.body, 6)).p;
        assert(d.body[2] == 1u && args[1] == (args[0] ? 1u : args[1]) && args[3] == 0u && args[4] == 0u);
        std::vector<uint32_t> index(args[0]);
        assert(args[2] + args[0] <= d.body[5]);
        if (args[0]) memcpy(index.data(), at(address(d.body, 3)).p + args[2] * 4ull, args[0] * 4ull);
        bind(vs, d, 0xab0a);
        for (uint32_t i : std::set<uint32_t>(index.begin(), index.end())) {
            vs.sysvals["load_vertex_id"] = {i};
            vs.run();
        }
        return index;
    }
};
typedef std::map<std::array<uint32_t, 6>, float> R40mTessPoints;  // u, v, ids -> w
static R40mTessPoints r40m_tess_points(id<MTLBuffer> rec) {
    R40mTessPoints out;
    const uint32_t *p = (const uint32_t *)rec.contents, n = p[0];
    assert(32ull * n + 16u <= rec.length);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t *r = p + 4 + 8 * i;
        out[{r[0] == 0x80000000u ? 0u : r[0], r[1] == 0x80000000u ? 0u : r[1], r[4], r[5], r[6], r[7]}] = R40mNir::f(r[2]);
    }
    return out;
}
extern "C" bool nm_r41_tess_state(id<MTLRenderCommandEncoder> e, unsigned mask);
static void test_baldur_r40m_tessellation(id<MTLDevice> dev) {
    const uint32_t prev = nm_v2_host_test_set_chip_id(dev, 0x44050a01u);
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsTessellation")));
    NSError *err = nil;
    id<MTLDevice> mac = MTLCreateSystemDefaultDevice();
    if (!mac) fprintf(stderr, "R40M tessellation: no Mac GPU, results not compared\n");
    NSString *src = @R"(
        #include <metal_stdlib>
        using namespace metal;
        struct R { atomic_uint n; uint pad[3]; struct { packed_float3 l; uint pad; uint4 i; } r[1]; };
        struct V { float4 p [[position]]; };
        struct CP { uint a [[attribute(0)]]; uint b [[attribute(1)]]; };
        struct PI { patch_control_point<CP> cp; uint pp [[attribute(2)]]; uint pi [[attribute(3)]]; };
        #define F(name, kind, T, L) \
        [[patch(kind)]] vertex V name(PI in [[stage_in]], T l [[position_in_patch]], uint p [[patch_id]], uint i [[instance_id]], \
                                      uint b [[base_instance]], device R &r [[buffer(0)]]) { \
            const uint k = atomic_fetch_add_explicit(&r.n, 1, memory_order_relaxed); \
            r.r[k].l = L; \
            r.r[k].i = uint4(p | b << 16, i | in.cp.size() << 16, in.cp[0].a | in.cp[in.cp.size() - 1].b << 16, in.pp | in.pi << 16); \
            return {float4(0)}; }
        F(vq, quad, float2, float3(l, 0)) F(vt, triangle, float3, l)
        [[patch(quad, 7)]] vertex V v7(PI in [[stage_in]], float2 l [[position_in_patch]]) { return {float4(l, in.pp, in.cp[6].a)}; }
        vertex V plain(uint i [[vertex_id]], device const float4 *a [[buffer(30)]], device const float4 *b [[buffer(29)]]) { return {a[i] + b[i]}; }
        fragment float4 f() { return 1; }
        kernel void k(device float4 *a [[buffer(3)]]) { a[0] = 1; }
    )";
    id<MTLLibrary> lib = r40m_library(dev, src), macLib = [mac newLibraryWithSource:src options:nil error:&err];
    NSData *bytes = [(NSObject *)lib valueForKey:@"_metallibData"];
    if (mac) {
        for (NSString *name in @[@"vq", @"vt", @"v7", @"plain"]) {
            id<MTLFunction> a = [lib newFunctionWithName:name], b = [macLib newFunctionWithName:name];
            assert(a.patchType == b.patchType && a.patchControlPointCount == b.patchControlPointCount);
            assert(a.vertexAttributes.count == b.vertexAttributes.count && a.stageInputAttributes.count == b.stageInputAttributes.count);
            for (NSUInteger i = 0; i < a.vertexAttributes.count; ++i) {
                MTLVertexAttribute *x = a.vertexAttributes[i], *y = b.vertexAttributes[i];
                assert(x.attributeIndex == y.attributeIndex && x.patchData == y.patchData && x.patchControlPointData == y.patchControlPointData);
                if (![x.name isEqual:y.name] || x.attributeType != y.attributeType || x.active != y.active) fprintf(stderr, "%s %s %lu %d, Mac %s %lu %d\n", name.UTF8String, x.name.UTF8String, (unsigned long)x.attributeType, x.active, y.name.UTF8String, (unsigned long)y.attributeType, y.active);
                assert([x.name isEqual:y.name] && x.attributeType == y.attributeType && x.active == y.active);
            }
        }
    }
    R40mTess sim;
    sim.dev = dev;
    assert(nm_air_compiler_create(0x44050a01u, &sim.cc) == NM_AIR_OK && sim.cc);
    NSData *kernelLib = [NSData dataWithBytes:kNmTessellateMetallib length:sizeof(kNmTessellateMetallib)];
    for (const char *k : {"nm_tess_indirect", "nm_tess_count", "nm_tess_count_quad", "nm_tess_sum", "nm_tess_place", "nm_tess_write", "nm_tess_write_quad"}) {
        for (const char *v : {"load_workgroup_size", "load_workgroup_id", "load_local_invocation_id"}) sim.kernels[k].sysvals[v] = {};
        sim.kernels[k].text = r40m_nir(sim.cc, kernelLib, k, nil);
    }

    std::mt19937 rng(11);
    const auto R = [&](int lo, int hi) { return lo + (int)(rng() % (uint32_t)(hi - lo + 1)); };
    std::vector<uint32_t> ids(4096), patchIndex(256), cp32(4096);
    std::vector<uint16_t> cp16(8192);
    for (uint32_t i = 0; i < 4096; ++i) ids[i] = i;
    for (uint32_t &x : patchIndex) x = (uint32_t)R(0, 60);
    for (uint32_t i = 0; i < 4096; ++i) cp16[i] = (uint16_t)(cp32[i] = (uint32_t)R(0, 4000));
    const auto pair = [&](const void *p, size_t n) { return std::array<id<MTLBuffer>, 2>{[dev newBufferWithBytes:p length:n options:0], [mac newBufferWithBytes:p length:n options:0]}; };
    std::vector<uint8_t> zero(2u << 20);
    const auto idb = pair(ids.data(), 16384), pib = pair(patchIndex.data(), 1024), c32 = pair(cp32.data(), 16384), c16 = pair(cp16.data(), 16384), rec = pair(zero.data(), zero.size());
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModePrivate;
    id<MTLDevice> devices[2] = {dev, mac};
    id<MTLLibrary> libs[2] = {lib, macLib};
    id<MTLCommandQueue> queues[2] = {[dev newCommandQueue], [mac newCommandQueue]};
    MTLRenderPassDescriptor *passes[2] = {[MTLRenderPassDescriptor renderPassDescriptor], [MTLRenderPassDescriptor renderPassDescriptor]};
    for (int s = 0; s < 2; ++s) {
        passes[s].colorAttachments[0].texture = [devices[s] newTextureWithDescriptor:td];
        passes[s].colorAttachments[0].loadAction = MTLLoadActionClear;
    }
    struct Draw {
        BOOL quad, patchIndexed, controlPointIndexed, wide;
        NSUInteger n, instances, start, base, controlPoints, step, stride, mode, maxFactor, factorOffset, indexOffset, divisor;
        float scale;
        bool ccw = false, checkOrientation = false;
        int scaleCase = 0; // 1=ignore non-unit value, 2=enabled but never set, 3=round half, 4=even tie
    };
    const auto pipeline = [&](int s, const Draw &d, BOOL icb) -> id<MTLRenderPipelineState> {
        MTLRenderPipelineDescriptor *p = [MTLRenderPipelineDescriptor new];
        p.vertexFunction = [libs[s] newFunctionWithName:d.quad ? @"vq" : @"vt"];
        p.fragmentFunction = [libs[s] newFunctionWithName:@"f"];
        p.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        p.maxTessellationFactor = d.maxFactor;
        p.tessellationPartitionMode = (MTLTessellationPartitionMode)d.mode;
        p.tessellationFactorStepFunction = (MTLTessellationFactorStepFunction)d.step;
        p.tessellationFactorScaleEnabled = d.scaleCase ? d.scaleCase != 1 : d.scale != 1.0f;
        p.tessellationOutputWindingOrder = d.ccw ? MTLWindingCounterClockwise : MTLWindingClockwise;
        p.tessellationControlPointIndexType = !d.controlPointIndexed ? MTLTessellationControlPointIndexTypeNone
                                              : d.wide ? MTLTessellationControlPointIndexTypeUInt32 : MTLTessellationControlPointIndexTypeUInt16;
        p.supportIndirectCommandBuffers = icb;
        MTLVertexDescriptor *vd = [MTLVertexDescriptor new];
        for (NSUInteger a = 0; a < 4; ++a) {
            vd.attributes[a].format = MTLVertexFormatUInt;
            vd.attributes[a].bufferIndex = 1 + a;
            vd.layouts[1 + a].stride = 4;
            vd.layouts[1 + a].stepFunction = a < 2 ? MTLVertexStepFunctionPerPatchControlPoint : a == 2 ? MTLVertexStepFunctionPerPatch : MTLVertexStepFunctionPerInstance;
            vd.layouts[1 + a].stepRate = a == 3 ? d.divisor : 1;
        }
        p.vertexDescriptor = vd;
        NSError *e = nil;
        id<MTLRenderPipelineState> r = [devices[s] newRenderPipelineStateWithDescriptor:p error:&e];
        if (!r) fprintf(stderr, "R40M tessellation %d: %s\n", s, e.description.UTF8String);
        assert(r);
        return r;
    };
    enum { Direct, Indirect, Parallel, Icb };
    const auto encode = [&](id<MTLRenderCommandEncoder> e, int s, const Draw &d, BOOL indirect, id<MTLBuffer> factors, id<MTLBuffer> args) {
        id<MTLBuffer> pi = d.patchIndexed ? pib[(size_t)s] : nil, ci = d.wide ? c32[(size_t)s] : c16[(size_t)s];
        const NSUInteger po = d.patchIndexed ? 4 : 0;
        [e setTessellationFactorBuffer:factors offset:d.factorOffset instanceStride:d.stride];
        if (d.scaleCase != 2) [e setTessellationFactorScale:d.scale];
        if (d.controlPointIndexed && indirect) {
            [e drawIndexedPatches:d.controlPoints patchIndexBuffer:pi patchIndexBufferOffset:po controlPointIndexBuffer:ci
                controlPointIndexBufferOffset:d.indexOffset indirectBuffer:args indirectBufferOffset:4];
        } else if (d.controlPointIndexed) {
            [e drawIndexedPatches:d.controlPoints patchStart:d.start patchCount:d.n patchIndexBuffer:pi patchIndexBufferOffset:po
                controlPointIndexBuffer:ci controlPointIndexBufferOffset:d.indexOffset instanceCount:d.instances baseInstance:d.base];
        } else if (indirect) {
            [e drawPatches:d.controlPoints patchIndexBuffer:pi patchIndexBufferOffset:po indirectBuffer:args indirectBufferOffset:4];
        } else {
            [e drawPatches:d.controlPoints patchStart:d.start patchCount:d.n patchIndexBuffer:pi patchIndexBufferOffset:po
                instanceCount:d.instances baseInstance:d.base];
        }
    };
    int cases = 0, bad = 0;
    size_t points = 0, triangles = 0;
    std::map<std::string, id<MTLComputePipelineState>> macKernels;
    if (mac) {
        dispatch_data_t data = dispatch_data_create(kNmTessellateMetallib, sizeof(kNmTessellateMetallib), nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
        id<MTLLibrary> l = [mac newLibraryWithData:data error:&err];
        for (const auto &k : sim.kernels) {
            macKernels[k.first] = [mac newComputePipelineStateWithFunction:[l newFunctionWithName:@(k.first.c_str())] error:&err];
            assert(macKernels[k.first]);
        }
    }
    const auto runCase = [&](std::vector<Draw> draws, int how, uint32_t heapBytes) {
        ++cases;
        if (how == Icb) for (Draw &d : draws) d.scale = 1.0f;  // Metal does not allow others
        const size_t words = 6, count = 40 * 4;
        std::vector<_Float16> h(count * words * 2 + 64);
        for (auto &x : h) x = R(0, 40) == 0 ? (_Float16)R(-1, 0) : (_Float16)(1 + R(0, 80) / 16.0f);
        if (draws[0].scaleCase == 4) {
            const _Float16 tie[] = {39.09375f, 12.6171875f, 28.078125f, 13.921875f, 1, 38.15625f};
            memcpy(h.data(), tie, sizeof(tie));
        }
        std::array<id<MTLBuffer>, 2> fb = pair(h.data(), h.size() * 2);
        id<MTLBuffer> sameFactors = fb[1];
        if (heapBytes) {  // what the smallest factors would give
            for (auto &x : h) if (x > 0) x = 1;
            fb[1] = [mac newBufferWithBytes:h.data() length:h.size() * 2 options:0];
        }
        std::vector<std::array<id<MTLBuffer>, 2>> args;
        for (const Draw &d : draws) {
            const uint32_t a[5] = {0, (uint32_t)d.n, (uint32_t)d.instances, (uint32_t)d.start, (uint32_t)d.base};
            args.push_back(pair(a, 20));
        }
        std::vector<id<MTLRenderPipelineState>> ours;
        for (int s = 0; s < (mac ? 2 : 1); ++s) {
            ((uint32_t *)rec[(size_t)s].contents)[0] = 0;
            std::vector<id<MTLRenderPipelineState>> ps;
            for (Draw d : draws) {
                if (heapBytes && s == 1) d.scale = 1.0f, d.maxFactor = 64;
                ps.push_back(pipeline(s, d, how == Icb));
            }
            if (s == 0) ours = ps;
            id<MTLCommandBuffer> cb = [queues[s] commandBuffer];
            if (cases & 1) {  // commands in front of the pass stay out of its batches
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:[devices[s] newComputePipelineStateWithFunction:[libs[s] newFunctionWithName:@"k"] error:&err]];
                [ce setBuffer:idb[(size_t)s] offset:16000 atIndex:3];
                [ce dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                [ce endEncoding];
            }
            id<MTLParallelRenderCommandEncoder> pe = how == Parallel ? [cb parallelRenderCommandEncoderWithDescriptor:passes[s]] : nil;
            id<MTLRenderCommandEncoder> e = pe ? [pe renderCommandEncoder] : [cb renderCommandEncoderWithDescriptor:passes[s]];
            [e setVertexBuffer:rec[(size_t)s] offset:0 atIndex:0];
            for (NSUInteger a = 0; a < 4; ++a) [e setVertexBuffer:idb[(size_t)s] offset:0 atIndex:1 + a];
            for (size_t i = 0; i < draws.size(); ++i) {
                const Draw &d = draws[i];
                [e setRenderPipelineState:ps[i]];
                if (how == Icb && s == 0) {
                    MTLIndirectCommandBufferDescriptor *id_ = [MTLIndirectCommandBufferDescriptor new];
                    id_.commandTypes = d.controlPointIndexed ? MTLIndirectCommandTypeDrawIndexedPatches : MTLIndirectCommandTypeDrawPatches;
                    id_.inheritPipelineState = id_.inheritBuffers = YES;
                    id<MTLIndirectCommandBuffer> icb = [dev newIndirectCommandBufferWithDescriptor:id_ maxCommandCount:1 options:0];
                    id<MTLIndirectRenderCommand> c = [icb indirectRenderCommandAtIndex:0];
                    [e setTessellationFactorScale:d.scale];
                    id<MTLBuffer> pi = d.patchIndexed ? pib[0] : nil;
                    if (d.controlPointIndexed) {
                        [c drawIndexedPatches:d.controlPoints patchStart:d.start patchCount:d.n patchIndexBuffer:pi patchIndexBufferOffset:pi ? 4 : 0
                            controlPointIndexBuffer:d.wide ? c32[0] : c16[0] controlPointIndexBufferOffset:d.indexOffset instanceCount:d.instances
                            baseInstance:d.base tessellationFactorBuffer:fb[0] tessellationFactorBufferOffset:d.factorOffset
                            tessellationFactorBufferInstanceStride:d.stride];
                    } else {
                        [c drawPatches:d.controlPoints patchStart:d.start patchCount:d.n patchIndexBuffer:pi patchIndexBufferOffset:pi ? 4 : 0
                            instanceCount:d.instances baseInstance:d.base tessellationFactorBuffer:fb[0] tessellationFactorBufferOffset:d.factorOffset
                            tessellationFactorBufferInstanceStride:d.stride];
                    }
                    [e executeCommandsInBuffer:icb withRange:NSMakeRange(0, 1)];
                } else {
                    Draw m = d;
                    if (heapBytes && s == 1) m.scale = 1.0f;
                    encode(e, s, m, how == Indirect, fb[(size_t)s], args[i][(size_t)s]);
                }
            }
            [e endEncoding];
            [pe endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) fprintf(stderr, "R40M tessellation %d: %s\n", s, cb.error.description.UTF8String);
            assert(!cb.error);
        }
        // ours
        sim.known = {idb[0], pib[0], c32[0], c16[0], rec[0], fb[0]};
        for (const auto &a : args) sim.known.push_back(a[0]);
        sim.heapBytes = heapBytes;
        std::vector<BOOL> quads;
        for (const Draw &d : draws) quads.push_back(d.quad);
        sim.prepass(quads, how == Indirect);
        const auto list = r40m_draws(dev);
        assert(list.size() == draws.size());
        std::vector<uint32_t> index;
        for (size_t i = 0; i < draws.size(); ++i) {
            R40mNir vs;
            vs.sysvals["load_vertex_id"] = {};
            vs.text = r40m_nir(sim.cc, bytes, draws[i].quad ? "vq" : "vt", nm_v2_host_test_fetch_constants(ours[i]));
            index = sim.draw(list[i], vs);
            if (draws[i].scaleCase) {
                const auto &x = draws[i];
                float want = x.scaleCase == 1 ? 1.f : x.scaleCase == 2 ? 0.f : float((_Float16)x.scale);
                assert(sim.params[i][12] == R40mNir::u(want));
                assert(index.empty() == (x.scaleCase == 2));
            }
            if (draws[i].checkOrientation) {
                // Comparing unordered points misses reversal, as does comparing two
                // implementations compiled from the very same MSL. Inspect signed
                // area in the actual emitted vertex stream with v increasing up.
                assert(sim.params[i][9] == unsigned(draws[i].ccw));
                assert(index.size() % 3 == 0);
                const uint64_t base = sim.bound(list[i], 0xab0a, 30) + 16;
                auto uv = [&](uint32_t k) {
                    std::array<float, 2> point{};
                    const auto m = sim.at(base + uint64_t(k) * 16);
                    memcpy(point.data(), m.p, sizeof(point));
                    return point;
                };
                size_t nonzero = 0;
                for (size_t j = 0; j < index.size(); j += 3) {
                    const auto a = uv(index[j]), b = uv(index[j+1]), c = uv(index[j+2]);
                    const double area = (double(b[0])-a[0])*(double(c[1])-a[1])
                                      - (double(b[1])-a[1])*(double(c[0])-a[0]);
                    assert(std::isfinite(area));
                    if (area == 0) continue; // Degenerate padding has no orientation.
                    ++nonzero;
                    assert((area > 0) == draws[i].ccw);
                }
                assert(nonzero);
            }
        }
        if (!mac) return;
        // The same triangles as the Mac's build of the kernels makes of these parameters, whose triangles are Apple's.
        if (draws.size() == 1) {
            const auto &p = sim.params[0];
            id<MTLBuffer> room = [mac newBufferWithLength:p[17] options:0], heap = [mac newBufferWithBytes:zero.data() length:16 options:0];
            const NSUInteger n = p[0] * p[1], scratch = p[15] + 64u;  // in front of the heap, after the header
            id<MTLCommandBuffer> cb = [queues[1] commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setBytes:p.data() length:sizeof(p) atIndex:0];
            [e setBuffer:fb[0].length == fb[1].length ? sameFactors : nil offset:draws[0].factorOffset atIndex:1];
            [e setBuffer:pib[1] offset:4 atIndex:2];
            [e setBuffer:room offset:scratch atIndex:3];
            [e setBuffer:room offset:scratch + 65536 atIndex:4];
            [e setBuffer:room offset:scratch + 131072 atIndex:5];
            [e setBuffer:room offset:p[15] atIndex:6];
            [e setBuffer:heap offset:0 atIndex:7];
            const auto go = [&](const char *k, NSUInteger threads) {
                [e setComputePipelineState:macKernels.at(k)];
                [e dispatchThreadgroups:MTLSizeMake((threads + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads > 1 ? 64 : 1, 1, 1)];
            };
            const BOOL quad = draws[0].quad;
            [e setComputePipelineState:macKernels.at("nm_tess_place")];
            go(quad ? "nm_tess_count_quad" : "nm_tess_count", n + 1);
            go("nm_tess_sum", n / 64 + 2);
            go("nm_tess_place", 1);
            [e setBuffer:room offset:p[15] + 16 atIndex:5];
            [e setBuffer:room offset:0 atIndex:6];
            go(quad ? "nm_tess_write_quad" : "nm_tess_write", n + 1);
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(!cb.error);
            const uint32_t *args = (const uint32_t *)((const uint8_t *)room.contents + scratch + 131072);
            assert(args[0] == index.size() && args[1] == 1u && args[0] % 3u == 0u);
            assert(!args[0] || memcmp(index.data(), (const uint32_t *)room.contents + args[2], args[0] * 4ull) == 0);
            triangles += args[0] / 3u;
        }
        const R40mTessPoints a = r40m_tess_points(rec[0]), b = r40m_tess_points(rec[1]);
        points += b.size();
        bool same = a.size() == b.size();
        for (auto i = a.begin(), j = b.begin(); same && i != a.end(); ++i, ++j) same = i->first == j->first && fabsf(i->second - j->second) <= 1e-6f;
        if (!same && ++bad <= 10) {
            const Draw &d = draws[0];
            fprintf(stderr, "R40M tessellation case %d how %d draws %zu quad %d n %lu instances %lu start %lu base %lu cps %lu step %lu mode %lu max %lu scale %g cp index %d/%d patch index %d: %zu points, Mac %zu\n",
                    cases, how, draws.size(), d.quad, (unsigned long)d.n, (unsigned long)d.instances, (unsigned long)d.start, (unsigned long)d.base, (unsigned long)d.controlPoints,
                    (unsigned long)d.step, (unsigned long)d.mode, (unsigned long)d.maxFactor, d.scale, d.controlPointIndexed, d.wide, d.patchIndexed, a.size(), b.size());
            int shown = 0;
            for (const auto &x : a) if (!b.count(x.first) && shown++ < 3) fprintf(stderr, "   ours %g %g %08x %08x %08x %08x\n", R40mNir::f(x.first[0]), R40mNir::f(x.first[1]), x.first[2], x.first[3], x.first[4], x.first[5]);
            for (const auto &x : b) if (!a.count(x.first) && shown++ < 6) fprintf(stderr, "   Mac  %g %g %08x %08x %08x %08x\n", R40mNir::f(x.first[0]), R40mNir::f(x.first[1]), x.first[2], x.first[3], x.first[4], x.first[5]);
        }
    };
    // Retire temporary buffers between independent frames, as in the actual UI.
    const auto run = [&](std::vector<Draw> ds, int how, uint32_t capacity) {
        @autoreleasepool { runCase(std::move(ds), how, capacity); }
    };
    const auto random = [&] {
        Draw d{};
        d.quad = R(0, 1), d.patchIndexed = R(0, 1), d.controlPointIndexed = R(0, 1), d.wide = R(0, 1);
        d.n = (NSUInteger)(R(0, 5) ? R(1, 9) : 70), d.instances = d.n > 9 ? 1 : (NSUInteger)R(1, 3), d.start = (NSUInteger)R(0, 4), d.base = (NSUInteger)R(0, 2);
        d.controlPoints = (NSUInteger)R(1, 32), d.step = (NSUInteger)R(0, 3), d.mode = (NSUInteger)R(0, 3), d.divisor = (NSUInteger)R(1, 3);
        d.maxFactor = d.mode == 0 ? 1u << R(0, 6) : d.mode == 1 ? (NSUInteger)R(1, 64) : (NSUInteger)R(1, 32) * 2u;
        d.stride = d.step < 2 ? 0u : (d.step == 3 ? 40u : 1u) * (d.quad ? 12u : 8u);
        d.factorOffset = (NSUInteger)R(0, 3) * 4u;
        d.indexOffset = (NSUInteger)R(0, 3) * (d.wide ? 4u : 2u);
        d.scale = R(0, 1) ? 1.0f : 0.5f * (float)R(1, 4);
        return d;
    };
    for (int i = 0; i < 60; ++i) run({random()}, i % 4, 0);
    for (int i = 0; i < 8; ++i) run({random(), random(), random()}, i % 3, 0);
    for (auto &k : sim.kernels) k.second.reciprocalError = -1;  // the hardware's reciprocal is not exact
    for (int i = 0; i < 12; ++i) run({random()}, i % 2, 0);
    for (auto &k : sim.kernels) k.second.reciprocalError = 1;
    for (int i = 0; i < 12; ++i) run({random()}, i % 2, 0);
    for (auto &k : sim.kernels) k.second.reciprocalError = 0;
    for (int i = 0; i < 12; ++i) {  // too little room: the smallest factors
        Draw d = random();
        d.n = 9, d.instances = 2, d.maxFactor = 64, d.step = 0;
        run({d}, i % 2, 18 * 15 * 16);
    }
    for (unsigned k = 0; k < 16; ++k) {
        Draw x{};
        x.quad = k & 1u; x.ccw = (k & 2u) != 0; x.mode = k / 4;
        x.checkOrientation = true;
        x.controlPoints = x.quad ? 4 : 3;
        x.n = 8; x.instances = x.divisor = 1; x.step = 1; x.maxFactor = 8; x.scale = 1;
        run({x}, Direct, 0);
    }
    for (int k = 1; k <= 4; ++k) {
        Draw x{};
        x.quad = YES; x.n = k == 4 ? 1 : 8;
        x.instances = x.divisor = 1; x.step = 1; x.controlPoints = 4;
        x.mode = 3; x.maxFactor = 50; x.scaleCase = k;
        x.scale = k == 4 ? 1.f / 3 : k == 3 ? 1.0004f : 2.f;
        run({x}, Direct, 0);
    }
    fprintf(stderr, "R40M tessellation: %d cases, %zu points, %zu triangles, %d wrong\n", cases, points, triangles, bad);
    assert(!bad);

    // The hidden buffers are in slots 30 and 29 for the draw only; `how` binds what the app had there again.
    Draw d{};
    d.quad = d.controlPointIndexed = d.wide = YES;
    d.n = d.instances = d.divisor = 1, d.controlPoints = 4, d.maxFactor = 8, d.scale = 1.0f;
    id<MTLRenderPipelineState> patches = pipeline(0, d, NO);
    MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [lib newFunctionWithName:@"plain"];
    pd.fragmentFunction = [lib newFunctionWithName:@"f"];
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    id<MTLRenderPipelineState> plain = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
    const auto stream = [&](int how) {
        id<MTLCommandBuffer> cb = [queues[0] commandBuffer];
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:passes[0]];
        [e setVertexBuffer:rec[0] offset:0 atIndex:0];
        for (NSUInteger a = 0; a < 4; ++a) [e setVertexBuffer:idb[0] offset:0 atIndex:1 + a];
        const float white[4] = {1, 1, 1, 1};
        [e setVertexBuffer:idb[0] offset:256 atIndex:30];
        [e setVertexBytes:white length:16 atIndex:29];
        [e setRenderPipelineState:patches];
        encode(e, 0, d, NO, idb[0], nil);
        // Inspect before the next setRenderPipelineState can hide a stale dirty mask.
        assert(nm_r41_tess_state(e, (1u << 30) | (1u << 29)));
        if (how == 1) {
            [e setVertexBuffer:nil offset:0 atIndex:30];
            [e setVertexBuffer:idb[0] offset:256 atIndex:30];
        } else if (how == 2) {
            [e setVertexBufferOffset:512 atIndex:30];
        }
        [e setRenderPipelineState:plain];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        assert(!cb.error);
        const auto list = r40m_draws(dev);
        assert(list.size() == 2u && list[0].op == 0x2a && list[1].op == 0x38);
        assert(sim.bound(list[1], 0xab0a, 30) == idb[0].gpuAddress + (how == 2 ? 512u : 256u));
        assert(memcmp(sim.at(sim.bound(list[1], 0xab0a, 29)).p, white, 16) == 0);
        assert(sim.bound(list[0], 0xab0a, 29) == c32[0].gpuAddress && sim.bound(list[0], 0xab0a, 30) != sim.bound(list[1], 0xab0a, 30));
        return r40m_stream(dev);
    };
    const auto kept = stream(0);
    assert(kept.size() == stream(1).size() && kept.size() == stream(2).size());

    // Many indirect draws fill the CPU's part of one buffer and go on in another; later command buffers reuse them.
    const uint32_t some[5] = {0, 1, 1, 0, 0};
    id<MTLBuffer> args = [dev newBufferWithBytes:some length:20 options:0];
    std::set<uint64_t> rooms;
    int full = 0;
    for (int round = 0; round < 6; ++round) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queues[0] commandBuffer];
            id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:passes[0]];
            [e setRenderPipelineState:patches];
            [e setVertexBuffer:rec[0] offset:0 atIndex:0];
            for (NSUInteger a = 0; a < 4; ++a) [e setVertexBuffer:idb[0] offset:0 atIndex:1 + a];
            for (int i = 0; i < 40; ++i) encode(e, 0, d, YES, idb[0], args);
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(!cb.error);
        }
        nm_v2_host_test_swap_frozen_batches(nm_v2_test_device_ffi(dev));
        const auto list = r40m_draws(dev);
        assert(list.size() == 200u);
        std::set<uint64_t> here;
        std::set<uint64_t> headers;
        size_t readable = 0;
        for (size_t i = 4; i < 200; i += 5) {
            const uint64_t set = ((uint64_t)(list[i].reg(0xa9e9) & 0x1ffffu) << 32 | list[i].reg(0xa9e8)) & ~63ull;
            if (!nm_v2_host_test_transient_ptr(dev, set, nullptr, nullptr)) continue;  // in a full arena chunk
            ++readable;
            here.insert(sim.bound(list[i], 0xa9e8, 6));
            headers.insert(sim.bound(list[i], 0xa9e8, 5));
        }
        assert(readable && here.size() <= 2u && headers.size() == readable && (readable < 40u || here.size() == 2u));
        full += readable == 40u;
        rooms.insert(here.begin(), here.end());
    }
    assert(full && rooms.size() <= 6u);

    // What cannot work is an error, not a wrong picture.
    const auto fails = [&](void (^body)(id<MTLRenderCommandEncoder>)) {
        id<MTLCommandBuffer> cb = [queues[0] commandBuffer];
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:passes[0]];
        body(e);
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return cb.error != nil;
    };
    assert(fails(^(id<MTLRenderCommandEncoder> e) {  // no factors
        [e setRenderPipelineState:patches];
        [e drawIndexedPatches:4 patchStart:0 patchCount:1 patchIndexBuffer:nil patchIndexBufferOffset:0 controlPointIndexBuffer:c32[0]
            controlPointIndexBufferOffset:0 instanceCount:1 baseInstance:0];
    }));
    assert(fails(^(id<MTLRenderCommandEncoder> e) {  // an ordinary pipeline
        [e setRenderPipelineState:plain];
        [e setTessellationFactorBuffer:idb[0] offset:0 instanceStride:0];
        [e drawPatches:4 patchStart:0 patchCount:1 patchIndexBuffer:nil patchIndexBufferOffset:0 instanceCount:1 baseInstance:0];
    }));
    assert(fails(^(id<MTLRenderCommandEncoder> e) {  // the pipeline has control point indices
        [e setRenderPipelineState:patches];
        [e setTessellationFactorBuffer:idb[0] offset:0 instanceStride:0];
        [e drawPatches:4 patchStart:0 patchCount:1 patchIndexBuffer:nil patchIndexBufferOffset:0 instanceCount:1 baseInstance:0];
    }));
    assert(!fails(^(id<MTLRenderCommandEncoder> e) {  // nothing to draw
        [e setRenderPipelineState:patches];
        [e setTessellationFactorBuffer:idb[0] offset:0 instanceStride:0];
        [e drawIndexedPatches:4 patchStart:0 patchCount:0 patchIndexBuffer:nil patchIndexBufferOffset:0 controlPointIndexBuffer:c32[0]
            controlPointIndexBufferOffset:0 instanceCount:1 baseInstance:0];
    }));
    pd.vertexFunction = [lib newFunctionWithName:@"vq"];
    assert(![dev newRenderPipelineStateWithDescriptor:pd error:&err] && err);  // attributes without a vertex descriptor
    nm_air_compiler_destroy(sim.cc);
    nm_v2_host_test_set_chip_id(dev, prev);
    printf("PASS: test_baldur_r40m_tessellation\n");
}
// END TESS
#endif
