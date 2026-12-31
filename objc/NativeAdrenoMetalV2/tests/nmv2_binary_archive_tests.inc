// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adapted from UniXNU/NativeMetal PR #119, snwct, 9f3d40b6ab0047b8c856cc2458bfae4d778839c9.
extern "C" void nm_v2_binary_archive_diag_stats(uint64_t *outCompileCount,
                                                uint64_t *outArchiveHits,
                                                uint64_t *outArchiveMisses,
                                                uint64_t *outFailOnMissCount);
extern "C" BOOL nm_v2_host_test_vsc_binning_vs_eligible(id<MTLFunction> fullVs, id<MTLFunction> binVs);
extern "C" id<MTLFunction> nm_v2_host_test_make_binning_probe_vs(id<MTLDevice> device,
                                                                 uint32_t ir3Bytes,
                                                                 uint32_t immBytes,
                                                                 uint32_t constantDataSize,
                                                                 int32_t constsUboIdx,
                                                                 uint32_t constlenVec4s,
                                                                 BOOL usesBufferVaTable);
extern "C" BOOL nm_v2_host_test_validate_fc_declared_type(id<MTLDevice> device,
                                                          uint32_t idx,
                                                          MTLDataType declaredType,
                                                          MTLDataType providedType,
                                                          NSError **error);
extern "C" id<MTLFunction> nm_v2_host_test_make_lazy_synthetic_function(id<MTLDevice> device,
                                                                        NSString *name,
                                                                        MTLFunctionType fnType,
                                                                        NSData *sourcePayload,
                                                                        MTLFunctionConstantValues *fcv);
extern "C" BOOL nm_v2_host_test_merge_binary_archives(id<MTLBinaryArchive> arcA,
                                                      id<MTLBinaryArchive> arcB,
                                                      NSURL *outUrl);
extern "C" BOOL nm_v2_host_test_corrupt_archive_stage_blobs(id<MTLBinaryArchive> arcObj);
extern "C" void nm_v2_host_test_set_archive_target(id<MTLBinaryArchive> arcObj,
                                                   uint32_t chipId,
                                                   uint32_t abiVer,
                                                   const char *rev);
extern "C" uint64_t nm_v2_host_test_archive_hit_count(id<MTLBinaryArchive> arcObj);
extern "C" BOOL nm_v2_host_test_mip_table_range_valid(uint32_t descSlot, uint32_t slotCount);
#if !defined(NM_V2_NO_AIR_COMPILER)
extern "C" BOOL nm_v2_host_test_populate_wrapped_mip_table_rejected(id<MTLDevice> device);
#endif
static void test_binary_archives_arc01_to_arc06(id<MTLDevice> dev) {
    NSString *tmpRoot = [NSTemporaryDirectory()
        stringByAppendingPathComponent:[NSString stringWithFormat:@"nmv2-arc-test-%d-%llu",
                                                                  (int)getpid(),
                                                                  (unsigned long long)nmv2_now_ns()]];
    NSFileManager *fm = [NSFileManager defaultManager];
    assert(![fm fileExistsAtPath:tmpRoot]);
    assert([fm createDirectoryAtPath:tmpRoot withIntermediateDirectories:NO attributes:nil error:nil]);

    auto makeFc = [](uint32_t val) -> MTLFunctionConstantValues * {
        MTLFunctionConstantValues *cv = [[MTLFunctionConstantValues alloc] init];
        [cv setConstantValue:&val type:MTLDataTypeUInt atIndex:0];
        return cv;
    };
    auto readDiag = [](uint64_t &c, uint64_t &h, uint64_t &m, uint64_t &f) {
        nm_v2_binary_archive_diag_stats(&c, &h, &m, &f);
    };

    // Capability & unsupported protocol methods return explicit MTLBinaryArchiveDomain NSError.
    assert(((BOOL (*)(id, SEL))objc_msgSend)(dev, sel_registerName("supportsBinaryArchives")) == YES);
    MTLBinaryArchiveDescriptor *emptyDesc = [[MTLBinaryArchiveDescriptor alloc] init];
    NSError *err = nil;
    id<MTLBinaryArchive> arc = [dev newBinaryArchiveWithDescriptor:emptyDesc error:&err];
    assert(arc != nil && err == nil);
    assert(arc.device == dev);
    arc.label = @"arc-unit-test";
    assert([arc.label isEqualToString:@"arc-unit-test"]);
    {
        NSError *uErr = nil;
        MTLTileRenderPipelineDescriptor *tileDesc = [[MTLTileRenderPipelineDescriptor alloc] init];
        assert(![arc addTileRenderPipelineFunctionsWithDescriptor:tileDesc error:&uErr]);
        assert(uErr != nil && [uErr.domain isEqualToString:MTLBinaryArchiveDomain]);
        uErr = nil;
        MTLFunctionDescriptor *fnDesc = [MTLFunctionDescriptor functionDescriptor];
        fnDesc.name = @"unsupported_fn";
        id<MTLLibrary> dummyLib = (id<MTLLibrary>)[[objc_getClass("NMV2Library") alloc] init];
        assert(![arc addFunctionWithDescriptor:fnDesc library:dummyLib error:&uErr]);
        assert(uErr != nil && [uErr.domain isEqualToString:MTLBinaryArchiveDomain]);
    }

    // Audit F-01: Adreno 750 VSC BinningVS eligibility enforces all 5 safety constraints (both no-Mesa & Mesa builds).
    {
        id<MTLFunction> fullVs = nm_v2_host_test_make_binning_probe_vs(dev, 128u, 0u, 0u, -1, 16u, YES);
        id<MTLFunction> goodBin = nm_v2_host_test_make_binning_probe_vs(dev, 64u, 0u, 0u, -1, 16u, YES);
        assert(nm_v2_host_test_vsc_binning_vs_eligible(fullVs, goodBin) == YES);
        id<MTLFunction> badImm = nm_v2_host_test_make_binning_probe_vs(dev, 64u, 16u, 0u, -1, 16u, YES);
        assert(nm_v2_host_test_vsc_binning_vs_eligible(fullVs, badImm) == NO);
        id<MTLFunction> badCdata = nm_v2_host_test_make_binning_probe_vs(dev, 64u, 0u, 32u, -1, 16u, YES);
        assert(nm_v2_host_test_vsc_binning_vs_eligible(fullVs, badCdata) == NO);
        id<MTLFunction> badCubo = nm_v2_host_test_make_binning_probe_vs(dev, 64u, 0u, 0u, 0, 16u, YES);
        assert(nm_v2_host_test_vsc_binning_vs_eligible(fullVs, badCubo) == NO);
        id<MTLFunction> badConstlen = nm_v2_host_test_make_binning_probe_vs(dev, 64u, 0u, 0u, -1, 20u, YES);
        assert(nm_v2_host_test_vsc_binning_vs_eligible(fullVs, badConstlen) == NO);
        id<MTLFunction> badVaTbl = nm_v2_host_test_make_binning_probe_vs(dev, 64u, 0u, 0u, -1, 16u, NO);
        assert(nm_v2_host_test_vsc_binning_vs_eligible(fullVs, badVaTbl) == NO);
    }

    // Audit F-04: Function Constant declared type validation rejects mismatched MTLDataType.
    {
        NSError *fcErr = nil;
        assert(nm_v2_host_test_validate_fc_declared_type(dev, 0u, MTLDataTypeBool, MTLDataTypeBool, &fcErr) == YES);
        assert(fcErr == nil);
        assert(nm_v2_host_test_validate_fc_declared_type(dev, 0u, MTLDataTypeBool, MTLDataTypeFloat, &fcErr) == NO);
        assert(fcErr != nil && [fcErr.domain isEqualToString:MTLLibraryErrorDomain]);
        assert(fcErr.code == MTLLibraryErrorCompileFailure);
    }

#if defined(NM_V2_NO_AIR_COMPILER)
    auto makeSrc = [](const char *tag) -> NSData * {
        return [NSData dataWithBytes:tag length:strlen(tag)];
    };
    auto makeVertexDesc = [](MTLVertexFormat fmt, NSUInteger offset, NSUInteger stride,
                             MTLVertexStepFunction stepFn) -> MTLVertexDescriptor * {
        MTLVertexDescriptor *vd = [MTLVertexDescriptor vertexDescriptor];
        vd.attributes[0].format = fmt;
        vd.attributes[0].offset = offset;
        vd.attributes[0].bufferIndex = 0;
        vd.layouts[0].stride = stride;
        vd.layouts[0].stepFunction = stepFn;
        vd.layouts[0].stepRate = (stepFn == MTLVertexStepFunctionConstant) ? 0 : 1;
        return vd;
    };

    // ARC-01: Cold compile + addRenderPipelineFunctions + addComputePipelineFunctions + serializeToURL.
    NSData *vsSrc = makeSrc("nmba-vs-shader-v1");
    NSData *fsSrc = makeSrc("nmba-fs-shader-v1");
    NSData *csSrc = makeSrc("nmba-cs-shader-v1");
    id<MTLFunction> vs1 = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_vs", MTLFunctionTypeVertex, vsSrc, makeFc(1u));
    id<MTLFunction> fs1 = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_fs", MTLFunctionTypeFragment, fsSrc, makeFc(7u));
    id<MTLFunction> cs1 = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_cs", MTLFunctionTypeKernel, csSrc, makeFc(3u));

    MTLRenderPipelineDescriptor *rpd = [[MTLRenderPipelineDescriptor alloc] init];
    rpd.label = @"arc01-render";
    rpd.vertexFunction = vs1;
    rpd.fragmentFunction = fs1;
    rpd.vertexDescriptor = makeVertexDesc(MTLVertexFormatFloat4, 0, 16, MTLVertexStepFunctionPerVertex);
    rpd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    rpd.rasterSampleCount = 1;

    MTLRenderPipelineDescriptor *rpdDepthOnly = [[MTLRenderPipelineDescriptor alloc] init];
    rpdDepthOnly.vertexFunction = vs1;
    rpdDepthOnly.fragmentFunction = nil;
    rpdDepthOnly.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;

    MTLComputePipelineDescriptor *cpd = [[MTLComputePipelineDescriptor alloc] init];
    cpd.label = @"arc01-compute";
    cpd.computeFunction = cs1;

    uint64_t c0 = 0, h0 = 0, m0 = 0, f0 = 0;
    uint64_t c1 = 0, h1 = 0, m1 = 0, f1 = 0;
    readDiag(c0, h0, m0, f0);
    assert([arc addRenderPipelineFunctionsWithDescriptor:rpd error:&err] && err == nil);
    assert([arc addRenderPipelineFunctionsWithDescriptor:rpdDepthOnly error:&err] && err == nil);
    assert([arc addComputePipelineFunctionsWithDescriptor:cpd error:&err] && err == nil);
    readDiag(c1, h1, m1, f1);
    assert(c1 > c0); // cold compiles occurred
    // Duplicate insertion is silently accepted with 0 additional compiles.
    assert([arc addRenderPipelineFunctionsWithDescriptor:rpd error:&err] && err == nil);
    assert([arc addComputePipelineFunctionsWithDescriptor:cpd error:&err] && err == nil);
    uint64_t cDup = 0, hDup = 0, mDup = 0, fDup = 0;
    readDiag(cDup, hDup, mDup, fDup);
    assert(cDup == c1);

    NSURL *arcUrl = [NSURL fileURLWithPath:[tmpRoot stringByAppendingPathComponent:@"arc01.nmba"]];
    assert([arc serializeToURL:arcUrl error:&err] && err == nil);
    assert([fm fileExistsAtPath:arcUrl.path]);
    for (NSString *entry in [fm contentsOfDirectoryAtPath:tmpRoot error:nil]) {
        assert(![entry hasSuffix:@".tmp"]);
    }

    // ARC-02: Reload archive from URL, build fresh uncompiled functions, assert hit with 0 compiles.
    MTLBinaryArchiveDescriptor *loadDesc = [[MTLBinaryArchiveDescriptor alloc] init];
    loadDesc.url = arcUrl;
    id<MTLBinaryArchive> loadedArc = [dev newBinaryArchiveWithDescriptor:loadDesc error:&err];
    assert(loadedArc != nil && err == nil);

    MTLRenderPipelineDescriptor *rpdWarm = [rpd copy];
    rpdWarm.vertexFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_vs", MTLFunctionTypeVertex, vsSrc, makeFc(1u));
    rpdWarm.fragmentFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_fs", MTLFunctionTypeFragment, fsSrc, makeFc(7u));
    rpdWarm.binaryArchives = @[loadedArc];

    MTLComputePipelineDescriptor *cpdWarm = [cpd copy];
    cpdWarm.computeFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_cs", MTLFunctionTypeKernel, csSrc, makeFc(3u));
    cpdWarm.binaryArchives = @[loadedArc];

    readDiag(c0, h0, m0, f0);
    id<MTLRenderPipelineState> rpso = [dev newRenderPipelineStateWithDescriptor:rpdWarm
                                                                        options:MTLPipelineOptionNone
                                                                     reflection:nil
                                                                          error:&err];
    assert(rpso != nil && err == nil);
    id<MTLComputePipelineState> cpso = [dev newComputePipelineStateWithDescriptor:cpdWarm
                                                                          options:MTLPipelineOptionNone
                                                                       reflection:nil
                                                                            error:&err];
    assert(cpso != nil && err == nil);
    readDiag(c1, h1, m1, f1);
    assert(c1 == c0);
    assert(h1 == h0 + 2u);

    // ARC-03: MTLPipelineOptionFailOnBinaryArchiveMiss strict miss vs hit.
    id<MTLBinaryArchive> emptyArc = [dev newBinaryArchiveWithDescriptor:emptyDesc error:&err];
    assert(emptyArc != nil && err == nil);
    MTLRenderPipelineDescriptor *rpdMiss = [rpdWarm copy];
    rpdMiss.binaryArchives = @[emptyArc];
    MTLComputePipelineDescriptor *cpdMiss = [cpdWarm copy];
    cpdMiss.binaryArchives = @[emptyArc];

    readDiag(c0, h0, m0, f0);
    err = nil;
    assert([dev newRenderPipelineStateWithDescriptor:rpdMiss
                                             options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                          reflection:nil
                                               error:&err] == nil);
    assert(err != nil && [err.domain isEqualToString:MTLBinaryArchiveDomain]);
    err = nil;
    assert([dev newComputePipelineStateWithDescriptor:cpdMiss
                                              options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                           reflection:nil
                                                error:&err] == nil);
    assert(err != nil && [err.domain isEqualToString:MTLBinaryArchiveDomain]);
    err = nil;
    assert([dev newComputePipelineStateWithFunction:cpdMiss.computeFunction
                                            options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                         reflection:nil
                                              error:&err] == nil);
    assert(err != nil && [err.domain isEqualToString:MTLBinaryArchiveDomain]);
    readDiag(c1, h1, m1, f1);
    assert(c1 == c0);
    assert(f1 == f0 + 3u);

    // Hit with MTLPipelineOptionFailOnBinaryArchiveMiss succeeds with 0 compiles (including depth-only!).
    MTLRenderPipelineDescriptor *rpdDepthWarm = [rpdDepthOnly copy];
    rpdDepthWarm.vertexFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_vs", MTLFunctionTypeVertex, vsSrc, makeFc(1u));
    rpdDepthWarm.binaryArchives = @[loadedArc];
    readDiag(c0, h0, m0, f0);
    err = nil;
    assert([dev newRenderPipelineStateWithDescriptor:rpdWarm
                                             options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                          reflection:nil
                                               error:&err] != nil && err == nil);
    assert([dev newRenderPipelineStateWithDescriptor:rpdDepthWarm
                                             options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                          reflection:nil
                                               error:&err] != nil && err == nil);
    assert([dev newComputePipelineStateWithDescriptor:cpdWarm
                                              options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                           reflection:nil
                                                error:&err] != nil && err == nil);
    readDiag(c1, h1, m1, f1);
    assert(c1 == c0);
    assert(h1 == h0 + 3u);

    // ARC-04: Corrupt / truncated / Apple MTLB / wrong ABI / cross-chip rejection + multi-chip isolation.
    // (Low-level byte-aliasing F-02, NMSB0001 fnType F-05, and 240B long-name F-06 are covered in nmv2_binary_archive_codec_test.)
    NSData *goodBytes = [NSData dataWithContentsOfURL:arcUrl];
    assert(goodBytes.length >= 64u);
    auto assertRejectFile = [&](NSData *badData, NSString *fname) {
        NSURL *u = [NSURL fileURLWithPath:[tmpRoot stringByAppendingPathComponent:fname]];
        assert([badData writeToURL:u atomically:YES]);
        MTLBinaryArchiveDescriptor *bd = [[MTLBinaryArchiveDescriptor alloc] init];
        bd.url = u;
        NSError *bErr = nil;
        id<MTLBinaryArchive> badArc = [dev newBinaryArchiveWithDescriptor:bd error:&bErr];
        assert(badArc == nil && bErr != nil && [bErr.domain isEqualToString:MTLBinaryArchiveDomain]);
        assert(bErr.code == MTLBinaryArchiveErrorInvalidFile);
    };
    assertRejectFile([goodBytes subdataWithRange:NSMakeRange(0, 32)], @"trunc32.nmba");
    assertRejectFile([goodBytes subdataWithRange:NSMakeRange(0, goodBytes.length - 1)], @"trunc_last.nmba");
    assertRejectFile(makeSrc("MTLB\x01\x00\x00\x00not-a-nativemetal-binary-archive-payload-padding-0000000000000000"), @"apple_mtlb.nmba");
    assertRejectFile(makeSrc("random-garbage-bytes"), @"garbage.nmba");
    {
        NSMutableData *flipped = [goodBytes mutableCopy];
        ((uint8_t *)flipped.mutableBytes)[flipped.length - 5] ^= 0x5Au;
        assertRejectFile(flipped, @"bitflip.nmba");
    }
    {
        NSMutableData *badVer = [goodBytes mutableCopy];
        uint32_t v99 = 99u;
        memcpy((uint8_t *)badVer.mutableBytes + 8, &v99, 4);
        assertRejectFile(badVer, @"badver.nmba");
    }
    {
        NSMutableData *badAbi = [goodBytes mutableCopy];
        uint8_t *raw = (uint8_t *)badAbi.mutableBytes;
        const uint32_t fakeAbi = 0xDEADBEEFu;
        memcpy(raw + 20, &fakeAbi, 4);
        uint32_t entryCnt = 0u, metaBytes = 0u;
        memcpy(&entryCnt, raw + 24, 4);
        memcpy(&metaBytes, raw + 28, 4);
        const size_t idxStart = 64u + metaBytes;
        for (uint32_t ei = 0u; ei < entryCnt; ++ei) {
            memcpy(raw + idxStart + ei * 96u + 36u, &fakeAbi, 4);
        }
        CC_SHA256_CTX ctx;
        CC_SHA256_Init(&ctx);
        CC_SHA256_Update(&ctx, raw, 32);
        CC_SHA256_Update(&ctx, raw + 64, (CC_LONG)(badAbi.length - 64));
        CC_SHA256_Final(raw + 32, &ctx);
        assertRejectFile(badAbi, @"badabi.nmba");
    }
    const uint32_t origChip = nm_v2_host_test_set_chip_id(dev, NM_ADRENO750_CHIP_ID);
    {
        NSError *cErr = nil;
        assert([dev newBinaryArchiveWithDescriptor:loadDesc error:&cErr] == nil);
        assert(cErr != nil && [cErr.domain isEqualToString:MTLBinaryArchiveDomain]);
    }
    nm_v2_host_test_set_chip_id(dev, 0x44050001u /* Adreno 830 */);
    {
        NSError *cErr = nil;
        assert([dev newBinaryArchiveWithDescriptor:loadDesc error:&cErr] == nil);
        assert(cErr != nil && [cErr.domain isEqualToString:MTLBinaryArchiveDomain]);
    }
    nm_v2_host_test_set_chip_id(dev, NM_ADRENO750_CHIP_ID);
    id<MTLBinaryArchive> arc750 = [dev newBinaryArchiveWithDescriptor:emptyDesc error:&err];
    assert(arc750 != nil && err == nil);
    NSData *cs750Src = makeSrc("nmba-cs-a750-only-v1");
    MTLComputePipelineDescriptor *cpd750 = [[MTLComputePipelineDescriptor alloc] init];
    cpd750.computeFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_cs_750", MTLFunctionTypeKernel, cs750Src, nil);
    assert([arc750 addComputePipelineFunctionsWithDescriptor:cpd750 error:&err] && err == nil);

    NSURL *multiUrl = [NSURL fileURLWithPath:[tmpRoot stringByAppendingPathComponent:@"multi_740_750.nmba"]];
    assert(nm_v2_host_test_merge_binary_archives(arc, arc750, multiUrl));

    MTLBinaryArchiveDescriptor *multiDesc = [[MTLBinaryArchiveDescriptor alloc] init];
    multiDesc.url = multiUrl;
    id<MTLBinaryArchive> multiOn750 = [dev newBinaryArchiveWithDescriptor:multiDesc error:&err];
    assert(multiOn750 != nil && err == nil);
    MTLComputePipelineDescriptor *cpd750Warm = [[MTLComputePipelineDescriptor alloc] init];
    cpd750Warm.computeFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_cs_750", MTLFunctionTypeKernel, cs750Src, nil);
    cpd750Warm.binaryArchives = @[multiOn750];
    readDiag(c0, h0, m0, f0);
    assert([dev newComputePipelineStateWithDescriptor:cpd750Warm
                                              options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                           reflection:nil
                                                error:&err] != nil && err == nil);
    readDiag(c1, h1, m1, f1);
    assert(c1 == c0 && h1 == h0 + 1u);
    MTLComputePipelineDescriptor *cpd740On750 = [cpdWarm copy];
    cpd740On750.binaryArchives = @[multiOn750];
    err = nil;
    assert([dev newComputePipelineStateWithDescriptor:cpd740On750
                                              options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                           reflection:nil
                                                error:&err] == nil && err != nil);
    nm_v2_host_test_set_chip_id(dev, 0x44050001u);
    err = nil;
    assert([dev newBinaryArchiveWithDescriptor:multiDesc error:&err] == nil && err != nil);
    nm_v2_host_test_set_chip_id(dev, origChip);

    // ARC-05: Key sensitivity — FC, VertexDescriptor, PixelFormat, SampleCount each produce distinct keys;
    // changing label only still hits!
    {
        MTLRenderPipelineDescriptor *sameLabelDiff = [rpdWarm copy];
        sameLabelDiff.label = @"different-debug-label-still-hits";
        readDiag(c0, h0, m0, f0);
        err = nil;
        assert([dev newRenderPipelineStateWithDescriptor:sameLabelDiff
                                                 options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                              reflection:nil
                                                   error:&err] != nil && err == nil);
        readDiag(c1, h1, m1, f1);
        assert(c1 == c0 && h1 == h0 + 1u);
    }
    auto assertMissRender = [&](MTLRenderPipelineDescriptor *d) {
        NSError *mErr = nil;
        uint64_t bc = 0, bh = 0, bm = 0, bf = 0;
        uint64_t ac = 0, ah = 0, am = 0, af = 0;
        readDiag(bc, bh, bm, bf);
        id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d
                                                                         options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                                      reflection:nil
                                                                           error:&mErr];
        readDiag(ac, ah, am, af);
        assert(p == nil && mErr != nil && ac == bc && af == bf + 1u);
    };
    {
        MTLRenderPipelineDescriptor *d = [rpdWarm copy];
        d.fragmentFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_fs", MTLFunctionTypeFragment, fsSrc, makeFc(99u));
        assertMissRender(d);
    }
    {
        MTLRenderPipelineDescriptor *d = [rpdWarm copy];
        d.vertexDescriptor = makeVertexDesc(MTLVertexFormatFloat2, 0, 8, MTLVertexStepFunctionPerVertex);
        assertMissRender(d);
        MTLRenderPipelineDescriptor *d2 = [rpdWarm copy];
        d2.vertexDescriptor = makeVertexDesc(MTLVertexFormatFloat4, 0, 16, MTLVertexStepFunctionPerInstance);
        assertMissRender(d2);
    }
    {
        MTLRenderPipelineDescriptor *d = [rpdWarm copy];
        d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
        assertMissRender(d);
        MTLRenderPipelineDescriptor *d2 = [rpdWarm copy];
        d2.colorAttachments[0].blendingEnabled = YES;
        assertMissRender(d2);
        MTLRenderPipelineDescriptor *d3 = [rpdWarm copy];
        d3.depthAttachmentPixelFormat = MTLPixelFormatInvalid;
        assertMissRender(d3);
    }
    {
        MTLRenderPipelineDescriptor *d = [rpdWarm copy];
        d.rasterSampleCount = 4;
        assertMissRender(d);
    }

    // ARC-06: Multi-threaded concurrent add* + serializeToURL: + concurrent reload/lookup (ASan/UBSan clean).
    id<MTLBinaryArchive> concArc = [dev newBinaryArchiveWithDescriptor:emptyDesc error:&err];
    assert(concArc != nil && err == nil);
    NSURL *concUrl = [NSURL fileURLWithPath:[tmpRoot stringByAppendingPathComponent:@"concurrent.nmba"]];
    assert([concArc addComputePipelineFunctionsWithDescriptor:cpd error:&err] && err == nil);
    assert([concArc serializeToURL:concUrl error:&err] && err == nil);

    dispatch_group_t grp = dispatch_group_create();
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    std::atomic<uint32_t> concFailures{0};
    std::atomic<uint32_t> *concFailuresPtr = &concFailures;
    for (int t = 0; t < 8; ++t) {
        dispatch_group_async(grp, q, ^{
            @autoreleasepool {
                for (int i = 0; i < 6; ++i) {
                    NSString *cname = [NSString stringWithFormat:@"conc_cs_t%d_i%d", t, i];
                    NSData *csrc = makeSrc(cname.UTF8String);
                    MTLComputePipelineDescriptor *cd = [[MTLComputePipelineDescriptor alloc] init];
                    cd.computeFunction = nm_v2_host_test_make_lazy_synthetic_function(
                        dev, cname, MTLFunctionTypeKernel, csrc, makeFc((uint32_t)(t * 100 + i)));
                    NSError *tErr = nil;
                    if (![concArc addComputePipelineFunctionsWithDescriptor:cd error:&tErr]) {
                        concFailuresPtr->fetch_add(1u, std::memory_order_relaxed);
                        continue;
                    }
                    if (![concArc serializeToURL:concUrl error:&tErr]) {
                        concFailuresPtr->fetch_add(1u, std::memory_order_relaxed);
                        continue;
                    }
                    MTLBinaryArchiveDescriptor *rd = [[MTLBinaryArchiveDescriptor alloc] init];
                    rd.url = concUrl;
                    id<MTLBinaryArchive> reloaded = [dev newBinaryArchiveWithDescriptor:rd error:&tErr];
                    if (!reloaded) {
                        concFailuresPtr->fetch_add(1u, std::memory_order_relaxed);
                        continue;
                    }
                    MTLComputePipelineDescriptor *seedCheck = [cpdWarm copy];
                    seedCheck.binaryArchives = @[reloaded];
                    if (![dev newComputePipelineStateWithDescriptor:seedCheck
                                                            options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                         reflection:nil
                                                              error:&tErr]) {
                        concFailuresPtr->fetch_add(1u, std::memory_order_relaxed);
                    }
                }
            }
        });
    }
    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
    assert(concFailures.load() == 0u);
    for (NSString *entry in [fm contentsOfDirectoryAtPath:tmpRoot error:nil]) {
        assert(![entry hasSuffix:@".tmp"]);
    }

    // Multi-archive fallback matrix (6 cases x Render & Compute = 12 checks):
    // Verify Archive A failure/mismatch continues scanning Archive B with accurate hit/miss counts.
    {
        auto reloadArc = [&]() -> id<MTLBinaryArchive> {
            NSError *lErr = nil;
            id<MTLBinaryArchive> a = [dev newBinaryArchiveWithDescriptor:loadDesc error:&lErr];
            assert(a != nil && lErr == nil);
            return a;
        };
        auto makeFreshRenderDesc = [&](NSArray<id<MTLBinaryArchive>> *arcs, NSData *vsB, NSData *fsB) {
            MTLRenderPipelineDescriptor *d = [rpd copy];
            d.vertexFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_vs", MTLFunctionTypeVertex, vsB, makeFc(1u));
            d.fragmentFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_fs", MTLFunctionTypeFragment, fsB, makeFc(7u));
            d.binaryArchives = arcs;
            return d;
        };
        auto makeFreshComputeDesc = [&](NSArray<id<MTLBinaryArchive>> *arcs, NSData *csB) {
            MTLComputePipelineDescriptor *d = [cpd copy];
            d.computeFunction = nm_v2_host_test_make_lazy_synthetic_function(dev, @"arc_cs", MTLFunctionTypeKernel, csB, makeFc(3u));
            d.binaryArchives = arcs;
            return d;
        };

        // 1. Archive A valid + Archive B valid -> hit A (0 compiles, B untouched).
        {
            id<MTLBinaryArchive> arcA = reloadArc();
            id<MTLBinaryArchive> arcB = reloadArc();
            readDiag(c0, h0, m0, f0);
            err = nil;
            assert([dev newRenderPipelineStateWithDescriptor:makeFreshRenderDesc(@[arcA, arcB], vsSrc, fsSrc)
                                                     options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                  reflection:nil error:&err] != nil && err == nil);
            assert([dev newComputePipelineStateWithDescriptor:makeFreshComputeDesc(@[arcA, arcB], csSrc)
                                                      options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                   reflection:nil error:&err] != nil && err == nil);
            readDiag(c1, h1, m1, f1);
            assert(c1 == c0 && h1 == h0 + 2u && m1 == m0 && f1 == f0);
            assert(nm_v2_host_test_archive_hit_count(arcA) == 2u);
            assert(nm_v2_host_test_archive_hit_count(arcB) == 0u);
        }

        // 2. Archive A key miss + Archive B valid -> hit B (0 compiles).
        {
            id<MTLBinaryArchive> arcMiss = [dev newBinaryArchiveWithDescriptor:emptyDesc error:&err];
            assert(arcMiss != nil && err == nil);
            MTLComputePipelineDescriptor *otherCpd = [[MTLComputePipelineDescriptor alloc] init];
            otherCpd.computeFunction = nm_v2_host_test_make_lazy_synthetic_function(
                dev, @"other_cs", MTLFunctionTypeKernel, makeSrc("nmba-other-cs"), makeFc(55u));
            assert([arcMiss addComputePipelineFunctionsWithDescriptor:otherCpd error:&err] && err == nil);
            id<MTLBinaryArchive> arcB = reloadArc();
            readDiag(c0, h0, m0, f0);
            err = nil;
            assert([dev newRenderPipelineStateWithDescriptor:makeFreshRenderDesc(@[arcMiss, arcB], vsSrc, fsSrc)
                                                     options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                  reflection:nil error:&err] != nil && err == nil);
            assert([dev newComputePipelineStateWithDescriptor:makeFreshComputeDesc(@[arcMiss, arcB], csSrc)
                                                      options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                   reflection:nil error:&err] != nil && err == nil);
            readDiag(c1, h1, m1, f1);
            assert(c1 == c0 && h1 == h0 + 2u && m1 == m0 && f1 == f0);
            assert(nm_v2_host_test_archive_hit_count(arcMiss) == 0u);
            assert(nm_v2_host_test_archive_hit_count(arcB) == 2u);
        }

        // 3. Archive A key match but stage decode fails + Archive B valid -> continue and hit B (0 compiles).
        {
            id<MTLBinaryArchive> arcCorrupt = reloadArc();
            assert(nm_v2_host_test_corrupt_archive_stage_blobs(arcCorrupt));
            id<MTLBinaryArchive> arcB = reloadArc();
            readDiag(c0, h0, m0, f0);
            err = nil;
            assert([dev newRenderPipelineStateWithDescriptor:makeFreshRenderDesc(@[arcCorrupt, arcB], vsSrc, fsSrc)
                                                     options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                  reflection:nil error:&err] != nil && err == nil);
            assert([dev newComputePipelineStateWithDescriptor:makeFreshComputeDesc(@[arcCorrupt, arcB], csSrc)
                                                      options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                   reflection:nil error:&err] != nil && err == nil);
            readDiag(c1, h1, m1, f1);
            assert(c1 == c0 && h1 == h0 + 2u && m1 == m0 && f1 == f0);
            assert(nm_v2_host_test_archive_hit_count(arcCorrupt) == 0u);
            assert(nm_v2_host_test_archive_hit_count(arcB) == 2u);
        }

        // 4. Archive A incompatible (wrong chip / ABI / compiler rev) + Archive B valid -> hit B (0 compiles).
        {
            id<MTLBinaryArchive> arcWrongChip = reloadArc();
            nm_v2_host_test_set_archive_target(arcWrongChip, NM_ADRENO750_CHIP_ID, 0u, nullptr);
            id<MTLBinaryArchive> arcWrongAbi = reloadArc();
            nm_v2_host_test_set_archive_target(arcWrongAbi, 0u, 0xDEADBEEFu, nullptr);
            id<MTLBinaryArchive> arcWrongRev = reloadArc();
            nm_v2_host_test_set_archive_target(arcWrongRev, 0u, 0u, "stale-compiler-rev");
            id<MTLBinaryArchive> arcB = reloadArc();
            NSArray<id<MTLBinaryArchive>> *chain = @[arcWrongChip, arcWrongAbi, arcWrongRev, arcB];
            readDiag(c0, h0, m0, f0);
            err = nil;
            assert([dev newRenderPipelineStateWithDescriptor:makeFreshRenderDesc(chain, vsSrc, fsSrc)
                                                     options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                  reflection:nil error:&err] != nil && err == nil);
            assert([dev newComputePipelineStateWithDescriptor:makeFreshComputeDesc(chain, csSrc)
                                                      options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                   reflection:nil error:&err] != nil && err == nil);
            readDiag(c1, h1, m1, f1);
            assert(c1 == c0 && h1 == h0 + 2u && m1 == m0 && f1 == f0);
            assert(nm_v2_host_test_archive_hit_count(arcWrongChip) == 0u);
            assert(nm_v2_host_test_archive_hit_count(arcWrongAbi) == 0u);
            assert(nm_v2_host_test_archive_hit_count(arcWrongRev) == 0u);
            assert(nm_v2_host_test_archive_hit_count(arcB) == 2u);
        }

        // 5. Archive A/B both invalid + FailOnBinaryArchiveMiss -> fail cleanly (0 compiles, +2 misses/failOnMiss).
        {
            id<MTLBinaryArchive> arcCorrupt = reloadArc();
            assert(nm_v2_host_test_corrupt_archive_stage_blobs(arcCorrupt));
            id<MTLBinaryArchive> arcWrongChip = reloadArc();
            nm_v2_host_test_set_archive_target(arcWrongChip, NM_ADRENO750_CHIP_ID, 0u, nullptr);
            NSArray<id<MTLBinaryArchive>> *badChain = @[arcCorrupt, arcWrongChip];
            readDiag(c0, h0, m0, f0);
            err = nil;
            assert([dev newRenderPipelineStateWithDescriptor:makeFreshRenderDesc(badChain, vsSrc, fsSrc)
                                                     options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                  reflection:nil error:&err] == nil);
            assert(err != nil && [err.domain isEqualToString:MTLBinaryArchiveDomain]);
            err = nil;
            assert([dev newComputePipelineStateWithDescriptor:makeFreshComputeDesc(badChain, csSrc)
                                                      options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                   reflection:nil error:&err] == nil);
            assert(err != nil && [err.domain isEqualToString:MTLBinaryArchiveDomain]);
            readDiag(c1, h1, m1, f1);
            assert(c1 == c0 && h1 == h0 && m1 == m0 + 2u && f1 == f0 + 2u);
        }

        // 6. Archive A/B both invalid + without FailOnBinaryArchiveMiss -> fallback compile succeeds (+2 misses).
        {
            id<MTLBinaryArchive> arcCorrupt = reloadArc();
            assert(nm_v2_host_test_corrupt_archive_stage_blobs(arcCorrupt));
            id<MTLBinaryArchive> arcWrongChip = reloadArc();
            nm_v2_host_test_set_archive_target(arcWrongChip, NM_ADRENO750_CHIP_ID, 0u, nullptr);
            NSArray<id<MTLBinaryArchive>> *badChain = @[arcCorrupt, arcWrongChip];
            readDiag(c0, h0, m0, f0);
            err = nil;
            assert([dev newRenderPipelineStateWithDescriptor:makeFreshRenderDesc(badChain, vsSrc, fsSrc)
                                                     options:MTLPipelineOptionNone
                                                  reflection:nil error:&err] != nil && err == nil);
            err = nil;
            assert([dev newComputePipelineStateWithDescriptor:makeFreshComputeDesc(badChain, csSrc)
                                                      options:MTLPipelineOptionNone
                                                   reflection:nil error:&err] != nil && err == nil);
            readDiag(c1, h1, m1, f1);
            assert(c1 >= c0 + 3u && h1 == h0 && m1 == m0 + 2u && f1 == f0);
        }
    }
#else
    // Real AIR/NMAC end-to-end MTLBinaryArchive test (active when built with --mesa-src/--mesa-build).
    NSString *msl =
        @"#include <metal_stdlib>\nusing namespace metal;\n"
        @"constant uint kScale [[function_constant(0)]];\n"
        @"struct VOut { float4 pos [[position]]; float4 col; };\n"
        @"vertex VOut nmba_vs(uint vid [[vertex_id]]) {\n"
        @"  const float2 p[3] = { {-1,-1}, {3,-1}, {-1,3} };\n"
        @"  return { float4(p[vid], 0.0f, 1.0f), float4(0.25f, 0.5f, 0.75f, 1.0f) };\n"
        @"}\n"
        @"fragment float4 nmba_fs(VOut in [[stage_in]]) {\n"
        @"  return in.col * float(kScale);\n"
        @"}\n"
        @"kernel void nmba_cs(device uint *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {\n"
        @"  out[tid] = tid * kScale + 1u;\n"
        @"}\n";
    id<MTLLibrary> lib1 = [dev newLibraryWithSource:msl options:nil error:&err];
    if (!lib1) {
        fprintf(stderr,"FAIL: real AIR MTLBinaryArchive end-to-end (no MSL compiler: %s)\n",
               err.localizedDescription.UTF8String ?: "-");
        assert(lib1);
    } else {
        // Real Audit F-04: wrong FC MTLDataType rejected at specialization time.
        {
            MTLFunctionConstantValues *badCv = [[MTLFunctionConstantValues alloc] init];
            float fval = 1.5f;
            [badCv setConstantValue:&fval type:MTLDataTypeFloat atIndex:0];
            NSError *fcErr = nil;
            assert([lib1 newFunctionWithName:@"nmba_fs" constantValues:badCv error:&fcErr] == nil);
            assert(fcErr != nil && [fcErr.domain isEqualToString:MTLLibraryErrorDomain]);
        }

        id<MTLFunction> vs1 = [lib1 newFunctionWithName:@"nmba_vs"];
        id<MTLFunction> fs1 = [lib1 newFunctionWithName:@"nmba_fs" constantValues:makeFc(2u) error:&err];
        id<MTLFunction> cs1 = [lib1 newFunctionWithName:@"nmba_cs" constantValues:makeFc(3u) error:&err];
        assert(vs1 != nil && fs1 != nil && cs1 != nil && err == nil);

        MTLRenderPipelineDescriptor *rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction = vs1;
        rpd.fragmentFunction = fs1;
        rpd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;

        MTLComputePipelineDescriptor *cpd = [[MTLComputePipelineDescriptor alloc] init];
        cpd.computeFunction = cs1;

        assert([arc addRenderPipelineFunctionsWithDescriptor:rpd error:&err] && err == nil);
        assert([arc addComputePipelineFunctionsWithDescriptor:cpd error:&err] && err == nil);
        NSURL *arcUrl = [NSURL fileURLWithPath:[tmpRoot stringByAppendingPathComponent:@"real_air.nmba"]];
        assert([arc serializeToURL:arcUrl error:&err] && err == nil);

        // Reload archive and build PSOs from a fresh uncompiled library with FailOnBinaryArchiveMiss (0 compiles!).
        MTLBinaryArchiveDescriptor *ld = [[MTLBinaryArchiveDescriptor alloc] init];
        ld.url = arcUrl;
        id<MTLBinaryArchive> loadedArc = [dev newBinaryArchiveWithDescriptor:ld error:&err];
        assert(loadedArc != nil && err == nil);

        id<MTLLibrary> lib2 = [dev newLibraryWithSource:msl options:nil error:&err];
        assert(lib2 != nil && err == nil);
        MTLRenderPipelineDescriptor *rpdWarm = [rpd copy];
        rpdWarm.vertexFunction = [lib2 newFunctionWithName:@"nmba_vs"];
        rpdWarm.fragmentFunction = [lib2 newFunctionWithName:@"nmba_fs" constantValues:makeFc(2u) error:&err];
        rpdWarm.binaryArchives = @[loadedArc];
        MTLComputePipelineDescriptor *cpdWarm = [cpd copy];
        cpdWarm.computeFunction = [lib2 newFunctionWithName:@"nmba_cs" constantValues:makeFc(3u) error:&err];
        cpdWarm.binaryArchives = @[loadedArc];

        uint64_t c0 = 0, h0 = 0, m0 = 0, f0 = 0, c1 = 0, h1 = 0, m1 = 0, f1 = 0;
        readDiag(c0, h0, m0, f0);
        assert([dev newRenderPipelineStateWithDescriptor:rpdWarm
                                                 options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                              reflection:nil
                                                   error:&err] != nil && err == nil);
        assert([dev newComputePipelineStateWithDescriptor:cpdWarm
                                                  options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                               reflection:nil
                                                    error:&err] != nil && err == nil);
        readDiag(c1, h1, m1, f1);
        assert(c1 == c0 && h1 == h0 + 2u);

        // Match the exact stepping: opening this file as the other A840 is
        // invalid even though both advertise the same instruction family.
        {
            const uint32_t prev = nm_v2_host_test_set_chip_id(dev, 0x44050a31u);
            NSError *other = nil;
            assert([dev newBinaryArchiveWithDescriptor:ld error:&other] == nil);
            assert(other && [other.domain isEqualToString:MTLBinaryArchiveDomain]);
            nm_v2_host_test_set_chip_id(dev, prev);
        }
        // Miss with mismatched FC or pixel format strictly fails with 0 compiles.
        MTLRenderPipelineDescriptor *rpdMiss = [rpdWarm copy];
        rpdMiss.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
        readDiag(c0, h0, m0, f0);
        err = nil;
        assert([dev newRenderPipelineStateWithDescriptor:rpdMiss
                                                 options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                              reflection:nil
                                                   error:&err] == nil && err != nil);
        readDiag(c1, h1, m1, f1);
        assert(c1 == c0 && f1 == f0 + 1u);

        // Real Audit F-03: non-archive specialization populates library specialized-function cache.
        err = nil;
        id<MTLFunction> fsSpecA = [lib2 newFunctionWithName:@"nmba_fs" constantValues:makeFc(42u) error:&err];
        assert(fsSpecA != nil && err == nil);
        MTLRenderPipelineDescriptor *rpdSpec = [[MTLRenderPipelineDescriptor alloc] init];
        rpdSpec.vertexFunction = [lib2 newFunctionWithName:@"nmba_vs"];
        rpdSpec.fragmentFunction = fsSpecA;
        rpdSpec.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        err = nil;
        assert([dev newRenderPipelineStateWithDescriptor:rpdSpec error:&err] != nil && err == nil);
        err = nil;
        id<MTLFunction> fsSpecB = [lib2 newFunctionWithName:@"nmba_fs" constantValues:makeFc(42u) error:&err];
        assert(fsSpecB != nil && fsSpecB != fsSpecA && err == nil);

        // Regression: wrapped NM_AIR_BIND_TEX_MIP_TABLE range (desc_slot=1, buffer_size=UINT32_MAX)
        // must be rejected without entering a 2^32 loop.
        assert(nm_v2_host_test_populate_wrapped_mip_table_rejected(dev));
    }
#endif

    // Cross-mode regression: non-wrapping NM_AIR_BIND_TEX_MIP_TABLE bounds check.
    assert(!nm_v2_host_test_mip_table_range_valid(1u, UINT32_MAX));
    assert(!nm_v2_host_test_mip_table_range_valid(248u, 1u));
    assert(!nm_v2_host_test_mip_table_range_valid(240u, 9u));
    assert(!nm_v2_host_test_mip_table_range_valid(240u, 0u));
    assert(nm_v2_host_test_mip_table_range_valid(232u, 16u));

    [fm removeItemAtPath:tmpRoot error:nil];
    printf("PASS: MTLBinaryArchive ARC-01..ARC-06 + Audit F-01/F-03/F-04 (roundtrip, 0-compile hit, FailOnBinaryArchiveMiss, cross-chip/multi-chip, VSC BinningVS gate, FC type check)\n");
}


static void test_r41_binary_archive_a840(id<MTLDevice>) {
    id<MTLDevice> dev = nm_v2_create_host_test_device();
    assert(dev);
    const uint32_t previous = nm_v2_host_test_set_chip_id(dev, 0x44050a01u);
    test_binary_archives_arc01_to_arc06(dev);
    nm_v2_host_test_set_chip_id(dev, previous);
    std::puts("PASS: R41 A840 0x44050a01 archive roundtrip and incompatible stepping checks");
}
