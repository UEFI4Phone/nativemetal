// SPDX-License-Identifier: BSD-2-Clause-Patent
// Two tests that are driven by .metal files, included by nmv2_objc_runtime_test.mm after nmv2_nir_run.inc.
//
// tests/compare/*.metal: every kernel runs on the Mac's GPU and in the interpreter of nmv2_nir_run.inc, which executes
// what our compiler made of it. Both must write the same numbers, so the expected values are Apple's and not ours.
// tools/website/shaders/*.metal: whether our compiler accepts them. tools/run_objc_tests.py compares the answers with
// tools/website/shader-results.json.

static NSString *nmv2_repository_folder(NSString *name) {
    NSString *root = @(__FILE__);
    for (int i = 0; i < 4; ++i)
        root = root.stringByDeletingLastPathComponent;  // objc/NativeAdrenoMetalV2/tests/this file
    return [root stringByAppendingPathComponent:name];
}

static NSArray<NSString *> *nmv2_metal_files(NSString *folder) {
    NSArray *all = [NSFileManager.defaultManager contentsOfDirectoryAtPath:folder error:nil];
    all = [all filteredArrayUsingPredicate:[NSPredicate predicateWithFormat:@"pathExtension == 'metal'"]];
    assert(all.count);
    return [all sortedArrayUsingSelector:@selector(compare:)];
}

constexpr uint32_t kCompareThreads = 64;
constexpr uint32_t kCompareWords = kCompareThreads * 4;

// One uint4 for each thread: any bits, a float from -10 to 10, a number below 64, and a float with a corner case.
static std::vector<uint32_t> nmv2_compare_input() {
    static const float corners[] = {0.0f,     -0.0f,     1.0f, -1.0f, 0.5f,          65504.0f, -2.5f,  1e-3f,
                                    INFINITY, -INFINITY, NAN,  3e38f, 2147483648.0f, 1.5f,     -0.75f, 255.0f};
    std::vector<uint32_t> words(kCompareWords);
    uint32_t random = 0x9e3779b9u;
    for (uint32_t i = 0; i < kCompareWords; ++i) {
        random = random * 1664525u + 1013904223u;
        const uint32_t bits = random ^ random >> 15;
        words[i] = i % 4 == 0   ? bits
                   : i % 4 == 1 ? R40mNir::u((float)(bits % 20001u) / 1000.0f - 10.0f)
                   : i % 4 == 2 ? bits >> 26
                                : R40mNir::u(corners[i / 4 % 16]);
    }
    return words;
}

static std::vector<uint32_t> nmv2_compare_on_mac(id<MTLDevice> mac, id<MTLFunction> fn,
                                                 const std::vector<uint32_t> &in) {
    NSError *err = nil;
    id<MTLComputePipelineState> pipeline = [mac newComputePipelineStateWithFunction:fn error:&err];
    if (!pipeline) fprintf(stderr, "Mac: %s\n", err.description.UTF8String);
    assert(pipeline);
    id<MTLBuffer> source = [mac newBufferWithBytes:in.data() length:in.size() * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> target = [mac newBufferWithLength:kCompareWords * 4 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> commands = [[mac newCommandQueue] commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:source offset:0 atIndex:0];
    [encoder setBuffer:target offset:0 atIndex:1];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(kCompareThreads, 1, 1)];
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    assert(!commands.error);
    const uint32_t *words = (const uint32_t *)target.contents;
    return {words, words + kCompareWords};
}

static std::vector<uint32_t> nmv2_compare_ours(NmAirCompiler *compiler, NSData *library, const char *name,
                                               std::vector<uint32_t> in) {
    std::vector<uint32_t> out(kCompareWords);
    R40mNir nir;
    nir.text = r40m_nir(compiler, library, name, nil);
    nir.buffers[0] = R40mNir::Memory(in.data(), in.size() * 4);
    nir.buffers[1] = R40mNir::Memory(out.data(), out.size() * 4);
    nir.sysvals["load_workgroup_size"] = {kCompareThreads, 1, 1};
    nir.sysvals["load_num_workgroups"] = {1, 1, 1};
    nir.sysvals["load_workgroup_id"] = {};
    for (uint32_t thread = 0; thread < kCompareThreads; ++thread) {
        nir.sysvals["load_local_invocation_id"] = nir.sysvals["load_global_invocation_id"] = {thread, 0, 0};
        nir.sysvals["load_local_invocation_index"] = {thread};
        nir.run();
    }
    return out;
}

// A file that starts with "// float: 1e-6" writes floats, which may differ by that part of the value.
static float nmv2_compare_tolerance(NSString *source) {
    NSString *mark = @"// float: ";
    if (![source hasPrefix:mark]) return 0.0f;
    const float tolerance = [source substringFromIndex:mark.length].floatValue;
    assert(tolerance > 0.0f && tolerance <= 1e-3f);
    return tolerance;
}

static bool nmv2_compare_equal(uint32_t ours, uint32_t mac, float tolerance) {
    if (ours == mac) return true;
    if (tolerance == 0.0f) return false;
    const float a = R40mNir::f(ours), b = R40mNir::f(mac);
    if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
    return a == b || fabsf(a - b) <= tolerance * fabsf(b) || (fabsf(a) < FLT_MIN && fabsf(b) < FLT_MIN);
}

static void test_kernels_match_the_mac(id<MTLDevice> dev) {
    id<MTLDevice> mac = MTLCreateSystemDefaultDevice();
    if (!mac) {
        fprintf(stderr, "no Mac GPU, kernels not compared\n");
        return;
    }
    NmAirCompiler *compiler = nullptr;
    assert(nm_air_compiler_create(0x44050a01u, &compiler) == NM_AIR_OK && compiler);
    const std::vector<uint32_t> in = nmv2_compare_input();
    NSString *folder = nmv2_repository_folder(@"objc/NativeAdrenoMetalV2/tests/compare");
    int kernels = 0, wrong = 0;
    for (NSString *file in nmv2_metal_files(folder)) {
        NSString *source = [NSString stringWithContentsOfFile:[folder stringByAppendingPathComponent:file]
                                                     encoding:NSUTF8StringEncoding
                                                        error:nil];
        const float tolerance = nmv2_compare_tolerance(source);
        NSError *err = nil;
        id<MTLLibrary> ours = [dev newLibraryWithSource:source options:nil error:&err],
                       theirs = [mac newLibraryWithSource:source options:nil error:&err];
        if (!ours || !theirs) fprintf(stderr, "%s: %s\n", file.UTF8String, err.description.UTF8String);
        assert(ours && theirs);
        NSData *bytes = [(NSObject *)ours valueForKey:@"_metallibData"];
        for (NSString *name in theirs.functionNames) {
            const auto want = nmv2_compare_on_mac(mac, [theirs newFunctionWithName:name], in);
            const auto got = nmv2_compare_ours(compiler, bytes, name.UTF8String, in);
            ++kernels;
            for (uint32_t i = 0; i < kCompareWords; ++i) {
                if (nmv2_compare_equal(got[i], want[i], tolerance)) continue;
                fprintf(stderr,
                        "%s %s, thread %u, word %u: %08x (%g), the Mac has %08x (%g); input %08x %08x %08x %08x\n",
                        file.UTF8String, name.UTF8String, i / 4, i % 4, got[i], R40mNir::f(got[i]), want[i],
                        R40mNir::f(want[i]), in[i / 4 * 4], in[i / 4 * 4 + 1], in[i / 4 * 4 + 2], in[i / 4 * 4 + 3]);
                NSString *path = [NSTemporaryDirectory() stringByAppendingFormat:@"%@.nir", name];
                const std::string nir = r40m_nir(compiler, bytes, name.UTF8String, nil);
                [[NSData dataWithBytes:nir.data() length:nir.size()] writeToFile:path atomically:YES];
                fprintf(stderr, "what our compiler made of it: %s\n", path.fileSystemRepresentation);
                ++wrong;
                break;
            }
        }
    }
    printf("%d kernels compared with %s, %d different\n", kernels, mac.name.UTF8String, wrong);
    assert(!wrong);
}

// Some of the shaders need the newest language, others use what only the older ones allow.
static id<MTLLibrary> nmv2_example_library(id<MTLDevice> dev, NSString *source, NSError **err) {
    for (NSUInteger version : {(3ul << 16) + 1ul, 4ul << 16, (4ul << 16) + 1ul}) {  // 3.1, 4.0, 4.1
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.languageVersion = (MTLLanguageVersion)version;
        if (id<MTLLibrary> library = [dev newLibraryWithSource:source options:options error:err]) return library;
    }
    return nil;
}

static void test_example_shaders(id<MTLDevice> dev) {
    NmAirCompiler *compiler = nullptr;
    assert(nm_air_compiler_create(0x44050a01u, &compiler) == NM_AIR_OK && compiler);
    NSString *folder = nmv2_repository_folder(@"tools/website/shaders");
    for (NSString *file in nmv2_metal_files(folder)) {
        NSString *source = [NSString stringWithContentsOfFile:[folder stringByAppendingPathComponent:file]
                                                     encoding:NSUTF8StringEncoding
                                                        error:nil];
        NSError *err = nil;
        id<MTLLibrary> library = nmv2_example_library(dev, source, &err);
        if (!library) fprintf(stderr, "%s: %s\n", file.UTF8String, err.description.UTF8String);
        assert(library);
        NSData *bytes = [(NSObject *)library valueForKey:@"_metallibData"];
        std::string problem;
        for (NSString *name in library.functionNames) {
            NmAirCompileRequest request{};
            request.metallib_bytes = (const uint8_t *)bytes.bytes;
            request.metallib_size = bytes.length;
            request.function_name = name.UTF8String;
            request.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS;
            NmAirCompiledShader shader{};
            if (nm_air_compile(compiler, &request, &shader) != NM_AIR_OK)
                problem = shader.error_detail_utf8 ?: "no reason given";
            nm_air_shader_free(&shader);
        }
        printf("SHADER\t%s\t%s\n", file.stringByDeletingPathExtension.UTF8String, problem.c_str());
    }
}
