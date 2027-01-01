// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adapted from UniXNU/NativeMetal PR #119, snwct, 9f3d40b6ab0047b8c856cc2458bfae4d778839c9.
// ============================================================================
// MTLBinaryArchive runtime glue (codec & key packing live in NMV2BinaryArchiveCodec/Key)
// ============================================================================
static const char *nm_v2_compiler_rev_str(void);

static BOOL nmba_enabled() {
#if (NM_V2_HAS_AIR_COMPILER && NM_V2_HAS_AIR_CACHE) || defined(NM_V2_HOST_TEST)
    static const BOOL enabled = []() {
        const char *dis = std::getenv("NATIVE_METAL_DISABLE_BINARY_ARCHIVES");
        return !dis || std::strcmp(dis, "1") != 0;
    }();
    return enabled;
#else
    return NO;
#endif
}

static NMV2Function *nm_v2_clone_function_for_compile(NMV2Function *src);

namespace {

inline uint32_t nmba_compiler_abi_version(void) {
#if NM_V2_HAS_AIR_COMPILER && NM_V2_HAS_AIR_CACHE
    return ((uint32_t)NM_AIR_CABI_VERSION & 0xFFFFu) |
           (((uint32_t)NM_AIR_CACHE_FORMAT_VERSION & 0xFFFFu) << 16u);
#elif NM_V2_HAS_AIR_COMPILER
    return ((uint32_t)NM_AIR_CABI_VERSION & 0xFFFFu);
#else
    return 0x80000001u;
#endif
}

#if NM_V2_ENABLE_SYNTHETIC_ARCHIVE_CODEC
static BOOL nmba_encode_synthetic_stage(NMV2Function *fn, uint32_t chipId, std::vector<uint8_t> &outBlob) {
    if (!fn || !fn->_ir3Bytecode || fn->_ir3Bytecode.length == 0u) return NO;
    NmbaSyntheticStageData s{};
    s.function_type = (uint32_t)fn->_functionType;
    memcpy(s.bitcode_hash, fn->_bitCodeHash, 32u);
    memcpy(s.fc_hash, fn->_fcHash, 32u);
    const auto *ir3p = static_cast<const uint8_t *>(fn->_ir3Bytecode.bytes);
    s.ir3_bytecode.assign(ir3p, ir3p + fn->_ir3Bytecode.length);
    if (fn->_immWordsData && fn->_immWordsData.length > 0u) {
        const auto *immp = static_cast<const uint8_t *>(fn->_immWordsData.bytes);
        s.imm_words.assign(immp, immp + fn->_immWordsData.length);
    }
    s.consts_ubo_idx = fn->_constsUboIdx;
    s.constlen_vec4s = fn->_constlenVec4s;
    s.instrlen_blocks = fn->_instrlenBlocks;
    return nmba_encode_synthetic_blob(s, chipId, outBlob) ? YES : NO;
}

static BOOL nmba_decode_synthetic_stage(const std::vector<uint8_t> &blob, uint32_t expectedChipId, NMV2Function *fn) {
    if (!fn) return NO;
    NmbaSyntheticStageData s{};
    if (!nmba_decode_synthetic_blob(blob, expectedChipId, (uint32_t)fn->_functionType, s)) return NO;
    memcpy(fn->_bitCodeHash, s.bitcode_hash, 32u);
    memcpy(fn->_fcHash, s.fc_hash, 32u);
    fn->_ir3Bytecode = [NSData dataWithBytes:s.ir3_bytecode.data() length:s.ir3_bytecode.size()];
    fn->_immWordsData = s.imm_words.empty()
        ? nil
        : [NSData dataWithBytes:s.imm_words.data() length:s.imm_words.size()];
    fn->_constsUboIdx = s.consts_ubo_idx;
    fn->_constlenVec4s = s.constlen_vec4s;
    fn->_instrlenBlocks = s.instrlen_blocks;
    return YES;
}
#endif

#if NM_V2_HAS_AIR_COMPILER && NM_V2_HAS_AIR_CACHE
static void nmba_init_air_cache_key(const uint8_t stageKey[32], NmAirCacheKey &ck) {
    ck = {};
    memcpy(ck.bytes, stageKey, 32u);
    static constexpr char kHex[] = "0123456789abcdef";
    for (size_t i = 0u; i < 32u; ++i) {
        ck.hex[i * 2u] = kHex[(stageKey[i] >> 4u) & 0xFu];
        ck.hex[i * 2u + 1u] = kHex[stageKey[i] & 0xFu];
    }
    ck.hex[64] = '\0';
}
#endif

static BOOL nmba_store_has_compat(const std::shared_ptr<NMV2BinaryArchiveStore> &store,
                                  uint32_t chipId,
                                  uint32_t abiVer,
                                  const std::string &rev,
                                  const std::array<uint8_t, 32> &pipeKey) {
    std::lock_guard<std::mutex> lk(store->mu);
    return (store->device_chip_id == chipId &&
            store->compiler_abi_version == abiVer &&
            store->compiler_rev == rev &&
            store->compat_index.find(pipeKey) != store->compat_index.end()) ? YES : NO;
}

// Archives are durable user-selected sets, not LRU caches. Refuse an
// append over budget rather than silently losing a prior accepted PSO.
static BOOL nmba_store_add(const std::shared_ptr<NMV2BinaryArchiveStore> &store,
                           NMV2BinaryArchiveEntry &&entry, NSError **error) {
    std::lock_guard<std::mutex> guard(store->mu);
    if (store->device_chip_id != entry.chip_id || store->compiler_abi_version != entry.compiler_abi_version ||
        store->compiler_rev != entry.compiler_rev) {
        if (error) *error = nm_make_binary_archive_error(MTLBinaryArchiveErrorCompilationFailure,
                                                         @"archive target changed while adding pipeline");
        return NO;
    }
    if (store->compat_index.count(entry.pipeline_key)) return YES;
    const size_t count = store->all_entries.size();
    size_t total = 8u + entry.compiler_rev.size();
    for (const auto &stage : entry.stages) total += 44u + stage.blob.size();
    if (count >= kNmbaMaxEntries || store->payload_bytes + total + kNmbaHeaderBytes +
        4u + store->compiler_rev.size() + (count + 1u) * kNmbaIndexEntryBytes > kNmbaMaxFileBytes) {
        if (error) *error = nm_make_binary_archive_error(MTLBinaryArchiveErrorInternalError, @"archive memory budget exhausted");
        return NO;
    }
    store->payload_bytes += total;
    store->compat_index.emplace(entry.pipeline_key, count);
    store->all_entries.push_back(std::move(entry));
    return YES;
}

static void nmba_record_fail_on_miss(NSError *keyErr, NSString *fallbackMsg, NSError **error) {
    g_nm_v2_binary_archive_misses.fetch_add(1u, std::memory_order_relaxed);
    g_nm_v2_binary_archive_fail_on_miss.fetch_add(1u, std::memory_order_relaxed);
    if (error) {
        *error = keyErr ?: nm_make_binary_archive_error(MTLBinaryArchiveErrorCompilationFailure, fallbackMsg);
    }
}

#if defined(NM_V2_HOST_TEST) && !NM_V2_HAS_AIR_COMPILER
static BOOL nmba_host_test_compile_synthetic_if_needed(NMV2DeviceState *st,
                                                       NMV2Function *fn,
                                                       uint32_t compileFlags) {
    if (!st || !fn) return NO;
    NMV2_LOCK(fn) {
        if (fn->_ir3Bytecode && fn->_ir3Bytecode.length > 0u) return YES;
        if (!fn->_metallibData || fn->_metallibData.length == 0u) return NO;
        g_nm_v2_air_compile_invocations.fetch_add(1u, std::memory_order_relaxed);
        const uint32_t chipId = nm_v2_state_chip_id(st);
        uint8_t fcHash[32]{};
        if (fn->_constantValuesSnapshot) {
            nmba_hash_mtl_fc_values(fn->_constantValuesSnapshot, fcHash);
        } else {
            memcpy(fcHash, fn->_fcHash, 32u);
        }
        memcpy(fn->_fcHash, fcHash, 32u);
        std::vector<uint8_t> hbuf;
        nm::le::put_u32(hbuf, chipId);
        nm::le::put_u32(hbuf, (uint32_t)fn->_functionType);
        nm::le::put_u32(hbuf, compileFlags);
        nm::le::put_lstr(hbuf, std::string(fn->_name.UTF8String ?: ""));
        nm::le::put_bytes(hbuf, fn->_metallibData.bytes, fn->_metallibData.length);
        nm::le::put_bytes(hbuf, fcHash, 32u);
        nmba_sha256_bytes(hbuf.data(), hbuf.size(), fn->_bitCodeHash);

        uint32_t stub[32]{};
        stub[1] = 0x03000000u; // A740 IR3 cat0 OPC_END
        memcpy(&stub[2], fn->_bitCodeHash, 32u);
        fn->_ir3Bytecode = [NSData dataWithBytes:stub length:sizeof(stub)];
        fn->_instrlenBlocks = 1u;
        fn->_constlenVec4s = 4u;
        return YES;
    }
}
#endif

static BOOL nmba_compute_stage_key(NMV2DeviceState *st,
                                   NMV2Function *fn,
                                   MTLLinkedFunctions *linkedFunctions,
                                   NSArray *preloadedLibraries,
                                   BOOL forceFsDescSet1,
                                   uint32_t rasterSampleCount,
                                   BOOL binningPass,
                                   uint8_t outStageKey[32],
                                   uint8_t outFcHash[32],
                                   uint32_t *outCompileFlags,
                                   NSError **error) {
    memset(outStageKey, 0, 32u);
    memset(outFcHash, 0, 32u);
    if (!st || !fn || !fn->_name || fn->_name.length == 0u) {
        if (error) *error = nm_make_binary_archive_error(MTLBinaryArchiveErrorUnexpectedElement, @"invalid shader function");
        return NO;
    }
    const uint32_t chipId = nm_v2_state_chip_id(st);
    const BOOL isFrag = (fn->_functionType == MTLFunctionTypeFragment || forceFsDescSet1);
#if NM_V2_HAS_AIR_COMPILER
    if (![fn _ensureGlirCompiled:error]) {
        return NO;
    }
    const uint32_t flags = nm_v2_air_compile_flags(chipId, fn->_device, isFrag, rasterSampleCount) |
                           (binningPass ? NM_AIR_FLAG_BINNING_PASS : 0u);
    if (outCompileFlags) *outCompileFlags = flags;
    BOOL hasBitcode = NO;
    BOOL hasStitch = NO;
    MTLFunctionConstantValues *effectiveCV = nil;
    NMV2_LOCK(fn) {
        hasBitcode = (fn->_metallibData && fn->_metallibData.length > 0u);
        hasStitch = (fn->_isStitched && fn->_stitchData != nil && !fn->_stitchData->_nodes.empty());
        effectiveCV = fn->_constantValuesSnapshot;
    }
#if NM_V2_HAS_AIR_CACHE
    if (hasBitcode || hasStitch) {
        uint32_t missingLinked = 0u;
        NSArray<NMV2Function *> *resolvedLinked = nm_v2_collect_linked_functions(
            linkedFunctions, nullptr, &missingLinked, nm_v2_effective_preloaded_libraries(preloadedLibraries, fn));
        if (missingLinked > 0u) {
            if (error) {
                *error = nm_make_binary_archive_error(
                    MTLBinaryArchiveErrorCompilationFailure,
                    @"MTLLinkedFunctions contains function without AIR metallib bitcode");
            }
            return NO;
        }
        std::vector<NmAirFuncConstValue> fcBuf;
        AirLinkedCompileBundle bundle;
        NmAirCompileRequest req{};
        BOOL reqOk = NO;
        NMV2_LOCK(fn) {
            reqOk = nm_v2_build_air_compile_request(
                st, fn, hasBitcode, hasStitch, effectiveCV, resolvedLinked,
                forceFsDescSet1, rasterSampleCount, nullptr, binningPass,
                0u, 0u, nullptr, nullptr, nullptr,
                fcBuf, outFcHash, bundle, req, nullptr, error);
        }
        if (!reqOk) {
            return NO;
        }
        if (outCompileFlags) *outCompileFlags = req.flags;

        NmAirCacheKey ck{};
        const NmAirStatus kst = nm_air_cache_compute_key(chipId, &req, &ck);
        if (kst != NM_AIR_OK) {
            if (error) {
                *error = nm_make_binary_archive_error(
                    MTLBinaryArchiveErrorCompilationFailure,
                    [NSString stringWithFormat:@"failed to compute AIR stage key for '%@' (status=%d)",
                                               fn->_name ?: @"", (int)kst]);
            }
            return NO;
        }
        memcpy(outStageKey, ck.bytes, 32u);
        return YES;
    }
#endif
#else
    const uint32_t flags = (isFrag ? (1u << 5) : 0u) |
                           ((isFrag && rasterSampleCount == 2u) ? (1u << 6) : 0u) |
                           ((isFrag && rasterSampleCount == 4u) ? (1u << 7) : 0u) |
                           (binningPass ? (1u << 10) : 0u);
    if (outCompileFlags) *outCompileFlags = flags;
#endif
    // Synthetic / precompiled IR3 fallback (host tests without AIR compiler or precompiled stubs).
    std::vector<uint8_t> linkedHashes;
    uint32_t missingLinked = 0u;
    (void)nm_v2_collect_linked_functions(
        linkedFunctions, &linkedHashes, &missingLinked, nm_v2_effective_preloaded_libraries(preloadedLibraries, fn));
    if (missingLinked > 0u) {
        if (error) {
            *error = nm_make_binary_archive_error(
                MTLBinaryArchiveErrorCompilationFailure,
                @"unresolved linked functions in binary archive descriptor");
        }
        return NO;
    }
    std::vector<uint8_t> buf;
    static constexpr char kSynthDom[] = "NMBA-SYNTH-STAGE-V1";
    nm::le::put_bytes(buf, kSynthDom, sizeof(kSynthDom));
    nm::le::put_u32(buf, chipId);
    nm::le::put_u32(buf, nmba_compiler_abi_version());
    nm::le::put_lstr(buf, std::string(nm_v2_compiler_rev_str()));
    nm::le::put_u32(buf, flags);
    nm::le::put_u32(buf, (uint32_t)fn->_functionType);
    nm::le::put_lstr(buf, std::string(fn->_name.UTF8String ?: ""));
    NSData *srcData = nil;
    MTLFunctionConstantValues *cvSnap = nil;
    uint8_t fnBcHash[32]{};
    uint8_t fnFcHash[32]{};
    NMV2_LOCK(fn) {
        srcData = fn->_metallibData;
        cvSnap = fn->_constantValuesSnapshot;
        memcpy(fnBcHash, fn->_bitCodeHash, 32u);
        memcpy(fnFcHash, fn->_fcHash, 32u);
    }
    if (srcData && srcData.length > 0u) {
        uint8_t srcSha[32]{};
        nmba_sha256_bytes(srcData.bytes, srcData.length, srcSha);
        nm::le::put_u8(buf, 1u);
        nm::le::put_bytes(buf, srcSha, 32u);
    } else {
        nm::le::put_u8(buf, 0u);
        nm::le::put_bytes(buf, fnBcHash, 32u);
    }
    if (cvSnap) {
        nmba_hash_mtl_fc_values(cvSnap, outFcHash);
    } else {
        memcpy(outFcHash, fnFcHash, 32u);
    }
    nm::le::put_bytes(buf, outFcHash, 32u);
    nm::le::put_u32(buf, (uint32_t)linkedHashes.size());
    if (!linkedHashes.empty()) nm::le::put_bytes(buf, linkedHashes.data(), linkedHashes.size());
    nmba_sha256_bytes(buf.data(), buf.size(), outStageKey);
    return YES;
}

static BOOL nmba_compute_compute_pipeline_key(NMV2DeviceState *st,
                                              MTLComputePipelineDescriptor *descriptor,
                                              std::array<uint8_t, 32> &outPipeKey,
                                              uint8_t outCsStageKey[32],
                                              uint8_t outCsFcHash[32],
                                              uint32_t *outCompileFlags,
                                              NSError **error) {
    if (!st || !descriptor || ![descriptor.computeFunction isKindOfClass:[NMV2Function class]]) {
        if (error) {
            *error = nm_make_binary_archive_error(
                MTLBinaryArchiveErrorUnexpectedElement,
                @"compute pipeline descriptor requires valid NativeAdrenoMetalV2 compute function");
        }
        return NO;
    }
    NMV2Function *fn = (NMV2Function *)descriptor.computeFunction;
    if (fn->_functionType != MTLFunctionTypeKernel) {
        if (error) {
            *error = nm_make_binary_archive_error(
                MTLBinaryArchiveErrorUnexpectedElement,
                @"compute pipeline function must have MTLFunctionTypeKernel");
        }
        return NO;
    }
    if (!nmba_compute_stage_key(st, fn, descriptor.linkedFunctions, descriptor.preloadedLibraries,
                                NO, 1u, NO, outCsStageKey, outCsFcHash, outCompileFlags, error)) {
        return NO;
    }
    nmba_finalize_compute_pipeline_key(
        nm_v2_state_chip_id(st), nmba_compiler_abi_version(), nm_v2_compiler_rev_str(),
        outCsStageKey, descriptor, outPipeKey);
    return YES;
}

static BOOL nmba_compute_render_pipeline_key(NMV2DeviceState *st,
                                             MTLRenderPipelineDescriptor *descriptor,
                                             std::array<uint8_t, 32> &outPipeKey,
                                             uint8_t outVsStageKey[32],
                                             uint8_t outVsFcHash[32],
                                             uint32_t *outVsCompileFlags,
                                             BOOL *outHasFs,
                                             uint8_t outFsStageKey[32],
                                             uint8_t outFsFcHash[32],
                                             uint32_t *outFsCompileFlags,
                                             uint32_t *outEffSampleCount,
                                             NSError **error) {
    if (outHasFs) *outHasFs = NO;
    memset(outFsStageKey, 0, 32u);
    memset(outFsFcHash, 0, 32u);
    if (outFsCompileFlags) *outFsCompileFlags = 0u;
    if (!st || !descriptor || ![descriptor.vertexFunction isKindOfClass:[NMV2Function class]]) {
        if (error) {
            *error = nm_make_binary_archive_error(
                MTLBinaryArchiveErrorUnexpectedElement,
                @"render pipeline descriptor requires valid NativeAdrenoMetalV2 vertex function");
        }
        return NO;
    }
    NMV2Function *vsFn = (NMV2Function *)descriptor.vertexFunction;
    if (vsFn->_functionType != MTLFunctionTypeVertex) {
        if (error) {
            *error = nm_make_binary_archive_error(
                MTLBinaryArchiveErrorUnexpectedElement,
                @"render pipeline vertexFunction must have MTLFunctionTypeVertex");
        }
        return NO;
    }
    NMV2Function *fsFn = nil;
    if (descriptor.fragmentFunction) {
        if (![descriptor.fragmentFunction isKindOfClass:[NMV2Function class]]) {
            if (error) {
                *error = nm_make_binary_archive_error(
                    MTLBinaryArchiveErrorUnexpectedElement,
                    @"render pipeline fragmentFunction must be a NativeAdrenoMetalV2 function");
            }
            return NO;
        }
        fsFn = (NMV2Function *)descriptor.fragmentFunction;
        if (fsFn->_functionType != MTLFunctionTypeFragment) {
            if (error) {
                *error = nm_make_binary_archive_error(
                    MTLBinaryArchiveErrorUnexpectedElement,
                    @"render pipeline fragmentFunction must have MTLFunctionTypeFragment");
            }
            return NO;
        }
    }
    const uint32_t reqSamples = descriptor.rasterSampleCount ? (uint32_t)descriptor.rasterSampleCount : 1u;
    if (reqSamples != 1u && reqSamples != 2u && reqSamples != 4u) {
        if (error) {
            *error = nm_make_binary_archive_error(
                MTLBinaryArchiveErrorCompilationFailure,
                @"unsupported rasterSampleCount (only 1, 2, or 4 supported)");
        }
        return NO;
    }
    const uint32_t chipId = nm_v2_state_chip_id(st);
    const uint32_t effSamples = (uint32_t)nm_v2_effective_sample_count(reqSamples, chipId);
    if (outEffSampleCount) *outEffSampleCount = effSamples;

    if (!nmba_compute_stage_key(st, vsFn, descriptor.vertexLinkedFunctions, descriptor.vertexPreloadedLibraries,
                                NO, 1u, NO, outVsStageKey, outVsFcHash, outVsCompileFlags, error)) {
        return NO;
    }
    if (fsFn) {
        if (outHasFs) *outHasFs = YES;
        if (!nmba_compute_stage_key(st, fsFn, descriptor.fragmentLinkedFunctions, descriptor.fragmentPreloadedLibraries,
                                    YES, effSamples, NO, outFsStageKey, outFsFcHash, outFsCompileFlags, error)) {
            return NO;
        }
    }
    nmba_finalize_render_pipeline_key(
        chipId, nmba_compiler_abi_version(), nm_v2_compiler_rev_str(),
        outVsStageKey, fsFn != nil, outFsStageKey, reqSamples, effSamples, descriptor, outPipeKey);
    return YES;
}

static BOOL nmba_encode_compiled_stage(NMV2Function *fn,
                                       uint32_t role,
                                       const uint8_t stageKey[32],
                                       uint32_t chipId,
                                       NMV2BinaryArchiveStageRecord &outRec,
                                       NSError **error) {
    outRec = {};
    outRec.role = role;
    memcpy(outRec.stage_key.data(), stageKey, 32u);
#if NM_V2_HAS_AIR_COMPILER && NM_V2_HAS_AIR_CACHE
    BOOL hasAir = NO;
    NMV2_LOCK(fn) {
        hasAir = (fn->_hasAirCompiled && fn->_airCompiled.ir3_bytes != nullptr && fn->_airCompiled.ir3_byte_count > 0u);
    }
    if (hasAir) {
        NmAirCacheKey ck{};
        nmba_init_air_cache_key(stageKey, ck);
        uint8_t *blobPtr = nullptr;
        size_t blobLen = 0u;
        NmAirCacheStatus est = NM_AIR_CACHE_ERR_INVALID;
        NMV2_LOCK(fn) {
            est = nm_air_cache_encode_blob(&ck, &fn->_airCompiled, &blobPtr, &blobLen);
        }
        if (est != NM_AIR_CACHE_STORED || !blobPtr || blobLen == 0u) {
            if (blobPtr) nm_air_cache_free_blob(blobPtr);
            if (error) {
                *error = nm_make_binary_archive_error(
                    MTLBinaryArchiveErrorInternalError,
                    [NSString stringWithFormat:@"failed to serialize AIR shader blob (status=%d)", (int)est]);
            }
            return NO;
        }
        outRec.codec = kNMV2ArchiveCodecAirCacheNmac;
        outRec.blob.assign(blobPtr, blobPtr + blobLen);
        nm_air_cache_free_blob(blobPtr);
        return YES;
    }
#endif
#if NM_V2_ENABLE_SYNTHETIC_ARCHIVE_CODEC
    BOOL synthOk = NO;
    NMV2_LOCK(fn) {
        synthOk = nmba_encode_synthetic_stage(fn, chipId, outRec.blob);
    }
    if (synthOk) {
        outRec.codec = kNMV2ArchiveCodecSynthetic;
        return YES;
    }
#else
    (void)chipId;
#endif
    if (error) {
        *error = nm_make_binary_archive_error(
            MTLBinaryArchiveErrorCompilationFailure,
            @"shader function has no compiled IR3 bytecode to store in binary archive");
    }
    return NO;
}

static NMV2Function *nmba_decode_compiled_stage(NMV2Function *templateFn,
                                                const NMV2BinaryArchiveStageRecord &rec,
                                                uint32_t chipId,
                                                uint32_t compileFlags,
                                                const uint8_t expectedStageKey[32],
                                                const uint8_t localFcHash[32]) {
    if (!templateFn || memcmp(rec.stage_key.data(), expectedStageKey, 32u) != 0) return nil;
    NMV2Function *outFn = nm_v2_clone_function_for_compile(templateFn);
    if (!outFn) return nil;
    if (rec.codec == kNMV2ArchiveCodecAirCacheNmac) {
#if NM_V2_HAS_AIR_COMPILER && NM_V2_HAS_AIR_CACHE
        NmAirCacheKey ck{};
        nmba_init_air_cache_key(expectedStageKey, ck);
        NmAirCompiledShader decoded{};
        if (nm_air_cache_decode_blob(rec.blob.data(), rec.blob.size(), chipId, &ck, &decoded) != NM_AIR_CACHE_HIT) {
            nm_air_shader_free(&decoded);
            return nil;
        }
        const uint32_t expectedStage = rec.role == kNMV2ArchiveStageCompute ? NM_AIR_STAGE_COMPUTE :
                                       rec.role == kNMV2ArchiveStageFragment ? NM_AIR_STAGE_FRAGMENT :
                                                                              NM_AIR_STAGE_VERTEX;
        if (decoded.reflection.stage != expectedStage || !decoded.ir3_byte_count ||
            decoded.reflection.chip_id != chipId) {
            nm_air_shader_free(&decoded);
            return nil;
        }
        nm_v2_populate_function_from_air_compiled(
            outFn, decoded, localFcHash, templateFn->_constantValuesSnapshot, compileFlags,
            0u, nullptr, nullptr, nullptr, expectedStageKey);
        return outFn;
#else
        (void)compileFlags;
        (void)localFcHash;
        return nil;
#endif
    }
#if NM_V2_ENABLE_SYNTHETIC_ARCHIVE_CODEC
    if (rec.codec == kNMV2ArchiveCodecSynthetic) {
#if NM_V2_HAS_AIR_COMPILER && NM_V2_HAS_AIR_CACHE
        // Reject synthetic stage payloads for AIR/stitched/GLIR-backed functions even in host tests.
        if (nm_v2_fn_has_air_source(templateFn)) {
            return nil;
        }
#endif
        if (!nmba_decode_synthetic_stage(rec.blob, chipId, outFn)) return nil;
        return outFn;
    }
#endif
    return nil;
}

template <typename TryDecodeFn>
static BOOL nmba_find_usable_entry_in_archives(NSArray<id<MTLBinaryArchive>> *archives,
                                               id<MTLDevice> device,
                                               uint32_t chipId,
                                               uint32_t entryKind,
                                               const std::array<uint8_t, 32> &pipelineKey,
                                               TryDecodeFn &&tryDecode) {
    if (!archives || archives.count == 0u) return NO;
    const uint32_t curAbi = nmba_compiler_abi_version();
    const std::string curRev(nm_v2_compiler_rev_str());
    for (id obj in archives) {
        if (![obj isKindOfClass:[NMV2BinaryArchive class]]) continue;
        NMV2BinaryArchive *arc = (NMV2BinaryArchive *)obj;
        if (arc->_device != device || !arc->_store) continue;
        NMV2BinaryArchiveEntry ent{};
        BOOL matched = NO;
        {
            std::lock_guard<std::mutex> lk(arc->_store->mu);
            if (arc->_store->device_chip_id == chipId &&
                arc->_store->compiler_abi_version == curAbi &&
                arc->_store->compiler_rev == curRev) {
                auto it = arc->_store->compat_index.find(pipelineKey);
                if (it != arc->_store->compat_index.end() && it->second < arc->_store->all_entries.size()) {
                    const auto &cand = arc->_store->all_entries[it->second];
                    if (cand.entry_kind == entryKind &&
                        cand.chip_id == chipId &&
                        cand.compiler_abi_version == curAbi &&
                        cand.compiler_rev == curRev) {
                        ent = cand;
                        matched = YES;
                    }
                }
            }
        }
        // Decode & validate outside arc->_store->mu (leaf-lock invariant); on failure, continue
        // scanning subsequent archives rather than aborting on the first key match.
        if (matched && tryDecode(ent)) {
#if defined(NM_V2_HOST_TEST)
            arc->_hostTestHitCount.fetch_add(1u, std::memory_order_relaxed);
#endif
            return YES;
        }
    }
    return NO;
}

static NMV2BinaryArchive *nmba_create_archive(id<MTLDevice> device,
                                              MTLBinaryArchiveDescriptor *descriptor,
                                              NSError **error) {
    NMV2DeviceState *st = nm_v2_state(device);
    if (!st || !st->_dev) {
        if (error) *error = nm_make_binary_archive_error(MTLBinaryArchiveErrorInternalError, @"device unavailable");
        return nil;
    }
    if (!descriptor) {
        if (error) *error = nm_make_binary_archive_error(MTLBinaryArchiveErrorInvalidFile, @"MTLBinaryArchiveDescriptor is nil");
        return nil;
    }
    const uint32_t chipId = nm_v2_state_chip_id(st);
    const uint32_t abiVer = nmba_compiler_abi_version();
    const std::string rev(nm_v2_compiler_rev_str());

    auto store = std::make_shared<NMV2BinaryArchiveStore>();
    store->device_chip_id = chipId;
    store->compiler_abi_version = abiVer;
    store->compiler_rev = rev;

    if (descriptor.url != nil) {
        NSURL *url = descriptor.url;
        if (!url.isFileURL || url.path.length == 0u) {
            if (error) {
                *error = nm_make_binary_archive_error(
                    MTLBinaryArchiveErrorInvalidFile,
                    @"binary archive descriptor URL must be a valid file URL");
            }
            return nil;
        }
        std::vector<uint8_t> raw;
        std::string errStr;
        if (!nmba_read_archive_file_bounded(url.fileSystemRepresentation, raw, &errStr) ||
            !nmba_deserialize_archive_bytes(raw.data(), raw.size(), chipId, abiVer, rev, *store, &errStr)) {
            if (error) {
                *error = nm_make_binary_archive_error(
                    MTLBinaryArchiveErrorInvalidFile,
                    errStr.empty() ? @"invalid binary archive file" : [NSString stringWithUTF8String:errStr.c_str()]);
            }
            return nil;
        }
    }

    NMV2BinaryArchive *arc = [[NMV2BinaryArchive alloc] init];
    arc->_device = device;
    arc->_store = std::move(store);
    return arc;
}

} // namespace

@implementation NMV2BinaryArchive
+ (const char *)nmV2ReferenceIOGPUClassName { return "_MTLBinaryArchive"; }
- (id<MTLDevice>)device { return _device; }
- (NSUInteger)options { return 0; }

- (BOOL)addComputePipelineFunctionsWithDescriptor:(MTLComputePipelineDescriptor *)descriptor
                                            error:(NSError **)error {
    id<MTLDevice> dev = _device;
    NMV2DeviceState *st = nm_v2_state(dev);
    if (!st || !st->_dev || !_store) {
        if (error) *error = nm_make_binary_archive_error(MTLBinaryArchiveErrorInternalError, @"binary archive device unavailable");
        return NO;
    }
    if (!descriptor) {
        if (error) *error = nm_make_binary_archive_error(MTLBinaryArchiveErrorUnexpectedElement, @"compute pipeline descriptor is nil");
        return NO;
    }
#if NM_V2_HAS_AIR_COMPILER
    if (descriptor.stageInputDescriptor && [descriptor.computeFunction isKindOfClass:[NMV2Function class]]) {
        NSError *why = nil;
        NMV2Function *lowered = nm_v2_stage_input_function(descriptor.computeFunction, descriptor.stageInputDescriptor, &why);
        if (!lowered) {
            if (error) *error = nm_make_binary_archive_error(MTLBinaryArchiveErrorCompilationFailure,
                why.localizedDescription ?: @"failed lowering compute stage-in");
            return NO;
        }
        descriptor = [descriptor copy];
        descriptor.computeFunction = lowered;
    }
#endif
    std::array<uint8_t, 32> pipeKey{};
    uint8_t csStageKey[32]{};
    uint8_t csFcHash[32]{};
    uint32_t csFlags = 0u;
    if (!nmba_compute_compute_pipeline_key(st, descriptor, pipeKey, csStageKey, csFcHash, &csFlags, error)) {
        return NO;
    }
    const uint32_t chipId = nm_v2_state_chip_id(st);
    const uint32_t abiVer = nmba_compiler_abi_version();
    const std::string rev(nm_v2_compiler_rev_str());

    if (nmba_store_has_compat(_store, chipId, abiVer, rev, pipeKey)) {
        return YES;
    }

    NMV2Function *origFn = (NMV2Function *)descriptor.computeFunction;
    NMV2Function *compiledFn = origFn;
#if NM_V2_HAS_AIR_COMPILER
    if (nm_v2_fn_has_air_source(origFn)) {
        uint32_t missingLinked = 0u;
        NSArray<NMV2Function *> *resolvedLinked = nm_v2_collect_linked_functions(
            descriptor.linkedFunctions, nullptr, &missingLinked,
            nm_v2_effective_preloaded_libraries(descriptor.preloadedLibraries, origFn));
        if (missingLinked > 0u) {
            if (error) {
                *error = nm_make_binary_archive_error(
                    MTLBinaryArchiveErrorCompilationFailure,
                    @"compute pipeline references unresolved linked functions");
            }
            return NO;
        }
        if (resolvedLinked.count > 0u) {
            compiledFn = nm_v2_clone_function_for_compile(origFn);
        }
        NSError *compErr = nil;
        if (!nm_v2_compile_air_function(st, compiledFn, nil, descriptor.linkedFunctions, &compErr, descriptor.preloadedLibraries)) {
            if (error) {
                *error = nm_make_binary_archive_error(
                    MTLBinaryArchiveErrorCompilationFailure,
                    compErr ? compErr.localizedDescription : @"failed to compile compute function for binary archive");
            }
            return NO;
        }
    }
#elif defined(NM_V2_HOST_TEST)
    if (!nmba_host_test_compile_synthetic_if_needed(st, compiledFn, csFlags)) {
        if (error) {
            *error = nm_make_binary_archive_error(
                MTLBinaryArchiveErrorCompilationFailure,
                @"compute function has no compiled IR3 bytecode");
        }
        return NO;
    }
#endif

    NMV2BinaryArchiveStageRecord stageRec{};
    if (!nmba_encode_compiled_stage(compiledFn, kNMV2ArchiveStageCompute, csStageKey, chipId, stageRec, error)) {
        return NO;
    }

    NMV2BinaryArchiveEntry entry{};
    entry.pipeline_key = pipeKey;
    entry.chip_id = chipId;
    entry.compiler_abi_version = abiVer;
    entry.entry_kind = kNMV2ArchiveEntryCompute;
    entry.compiler_rev = rev;
    entry.stages.push_back(std::move(stageRec));

    return nmba_store_add(_store, std::move(entry), error);
}

- (BOOL)addRenderPipelineFunctionsWithDescriptor:(MTLRenderPipelineDescriptor *)descriptor
                                           error:(NSError **)error {
    id<MTLDevice> dev = _device;
    NMV2DeviceState *st = nm_v2_state(dev);
    if (!st || !st->_dev || !_store) {
        if (error) *error = nm_make_binary_archive_error(MTLBinaryArchiveErrorInternalError, @"binary archive device unavailable");
        return NO;
    }
    if (!descriptor) {
        if (error) *error = nm_make_binary_archive_error(MTLBinaryArchiveErrorUnexpectedElement, @"render pipeline descriptor is nil");
        return NO;
    }

#if NM_V2_HAS_AIR_COMPILER
    descriptor = nm_rgb9e5_descriptor(st, descriptor, error);
    if (!descriptor) return NO;
#endif
    // Validate color attachment pixel formats and vertex descriptor up front.
    for (NSUInteger i = 0u; i < 8u; ++i) {
        MTLRenderPipelineColorAttachmentDescriptor *ca = descriptor.colorAttachments[i];
        if (!ca || ca.pixelFormat == MTLPixelFormatInvalid) continue;
        const MTLPixelFormat physical = nm_v2_xr10::usesFP16(ca.pixelFormat)
            ? MTLPixelFormatRGBA16Float : ca.pixelFormat;
        if (nm_v2_map_mtl_pixel_format((uint64_t)physical) == NM_FMT_NONE) {
            if (error) {
                *error = nm_make_binary_archive_error(
                    MTLBinaryArchiveErrorCompilationFailure,
                    [NSString stringWithFormat:@"unsupported colorAttachments[%lu] pixelFormat %lu",
                                               (unsigned long)i, (unsigned long)ca.pixelFormat]);
            }
            return NO;
        }
    }
    if ([descriptor.vertexFunction isKindOfClass:[NMV2Function class]] &&
        ((NMV2Function *)descriptor.vertexFunction)->_patch) {
        NMV2TessState *state = nil;
        NSError *why = nil;
        NMV2Function *lowered = nm_v2_post_tessellation_function(
            (NMV2Function *)descriptor.vertexFunction, descriptor, &state, &why);
        if (!lowered) {
            if (error) *error = nm_make_binary_archive_error(MTLBinaryArchiveErrorCompilationFailure,
                why.localizedDescription ?: @"failed lowering tessellated vertex fetch");
            return NO;
        }
        descriptor = [descriptor copy];
        descriptor.vertexFunction = lowered;
    } else if (MTLVertexDescriptor *vd = descriptor.vertexDescriptor) {
        for (NSUInteger a = 0u; a < 31u; ++a) {
            MTLVertexAttributeDescriptor *ad = vd.attributes[a];
            if (!ad || ad.format == MTLVertexFormatInvalid) continue;
            if (nm_v2_map_vertex_format(ad.format) == NM_VTX_FMT_NONE) {
                if (error) {
                    *error = nm_make_binary_archive_error(MTLBinaryArchiveErrorCompilationFailure, @"unsupported MTLVertexFormat");
                }
                return NO;
            }
            if (ad.bufferIndex >= kNMV2MaxComputeBufferSlots) {
                if (error) {
                    *error = nm_make_binary_archive_error(MTLBinaryArchiveErrorUnexpectedElement, @"vertex attribute bufferIndex out of range");
                }
                return NO;
            }
            MTLVertexBufferLayoutDescriptor *ld = vd.layouts[ad.bufferIndex];
            if (ld) {
                if ((ld.stepFunction != MTLVertexStepFunctionPerVertex &&
                     ld.stepFunction != MTLVertexStepFunctionPerInstance &&
                     ld.stepFunction != MTLVertexStepFunctionConstant) ||
                    (ld.stepFunction == MTLVertexStepFunctionConstant && ld.stepRate != 0) ||
                    (ld.stepFunction == MTLVertexStepFunctionPerInstance && ld.stepRate != 1)) {
                    if (error) {
                        *error = nm_make_binary_archive_error(
                            MTLBinaryArchiveErrorCompilationFailure,
                            @"unsupported MTLVertexStepFunction or stepRate");
                    }
                    return NO;
                }
            }
        }
    }

    std::array<uint8_t, 32> pipeKey{};
    uint8_t vsStageKey[32]{}, vsFcHash[32]{};
    uint8_t fsStageKey[32]{}, fsFcHash[32]{};
    uint32_t vsFlags = 0u, fsFlags = 0u, effSamples = 1u;
    BOOL hasFs = NO;
    if (!nmba_compute_render_pipeline_key(st, descriptor, pipeKey,
                                          vsStageKey, vsFcHash, &vsFlags,
                                          &hasFs, fsStageKey, fsFcHash, &fsFlags,
                                          &effSamples, error)) {
        return NO;
    }

    const uint32_t chipId = nm_v2_state_chip_id(st);
    const uint32_t abiVer = nmba_compiler_abi_version();
    const std::string rev(nm_v2_compiler_rev_str());

    if (nmba_store_has_compat(_store, chipId, abiVer, rev, pipeKey)) {
        return YES;
    }

    NMV2Function *origVs = (NMV2Function *)descriptor.vertexFunction;
    NMV2Function *compiledVs = origVs;
    NMV2Function *origFs = hasFs ? (NMV2Function *)descriptor.fragmentFunction : nil;
    NMV2Function *compiledFs = origFs;
    NMV2Function *compiledBinVs = nil;
    uint8_t binVsStageKey[32]{};

#if NM_V2_HAS_AIR_COMPILER
    const BOOL vsHasAir = nm_v2_fn_has_air_source(origVs);
    if (vsHasAir) {
        uint32_t vsMissing = 0u;
        NSArray<NMV2Function *> *vsLinked = nm_v2_collect_linked_functions(
            descriptor.vertexLinkedFunctions, nullptr, &vsMissing,
            nm_v2_effective_preloaded_libraries(descriptor.vertexPreloadedLibraries, origVs));
        if (vsMissing > 0u) {
            if (error) {
                *error = nm_make_binary_archive_error(
                    MTLBinaryArchiveErrorCompilationFailure,
                    @"render pipeline vertex stage references unresolved linked functions");
            }
            return NO;
        }
        if (vsLinked.count > 0u) {
            compiledVs = nm_v2_clone_function_for_compile(origVs);
        }
        NSError *vsErr = nil;
        if (!nm_v2_compile_air_function(st, compiledVs, nil, descriptor.vertexLinkedFunctions, &vsErr, descriptor.vertexPreloadedLibraries)) {
            if (error) {
                *error = nm_make_binary_archive_error(
                    MTLBinaryArchiveErrorCompilationFailure,
                    vsErr ? vsErr.localizedDescription : @"failed to compile vertex function for binary archive");
            }
            return NO;
        }
    }
    if (hasFs && nm_v2_fn_has_air_source(origFs)) {
        uint32_t fsMissing = 0u;
        NSArray<NMV2Function *> *fsLinked = nm_v2_collect_linked_functions(
            descriptor.fragmentLinkedFunctions, nullptr, &fsMissing,
            nm_v2_effective_preloaded_libraries(descriptor.fragmentPreloadedLibraries, origFs));
        if (fsMissing > 0u) {
            if (error) {
                *error = nm_make_binary_archive_error(
                    MTLBinaryArchiveErrorCompilationFailure,
                    @"render pipeline fragment stage references unresolved linked functions");
            }
            return NO;
        }
        const BOOL needFsClone = (fsLinked.count > 0u || effSamples == 2u || effSamples == 4u);
        if (needFsClone) {
            compiledFs = nm_v2_clone_function_for_compile(origFs);
        }
        NSError *fsErr = nil;
        if (!nm_v2_compile_air_function_ex(st, compiledFs, nil, descriptor.fragmentLinkedFunctions,
                                           NO, YES, nullptr, &fsErr, effSamples, nullptr, descriptor.fragmentPreloadedLibraries)) {
            if (error) {
                *error = nm_make_binary_archive_error(
                    MTLBinaryArchiveErrorCompilationFailure,
                    fsErr ? fsErr.localizedDescription : @"failed to compile fragment function for binary archive");
            }
            return NO;
        }
    }
    // Validate VS->FS AIR linkage at archive insertion time so broken pipelines are rejected honestly.
    if (compiledVs->_hasAirCompiled && (!hasFs || (compiledFs && compiledFs->_hasAirCompiled))) {
        const NmAirReflection emptyFsRefl = nm_v2_make_empty_fs_reflection();
        const NmAirReflection *fsReflPtr = (hasFs && compiledFs->_hasAirCompiled)
            ? &compiledFs->_airCompiled.reflection : &emptyFsRefl;
        NmAirVsFsLinkage linkCheck{};
        const NmAirStatus lSt = nm_air_link_vs_fs(&compiledVs->_airCompiled.reflection, fsReflPtr, &linkCheck);
        if (lSt != NM_AIR_OK) {
            if (error) {
                *error = nm_make_binary_archive_error(
                    MTLBinaryArchiveErrorCompilationFailure,
                    [NSString stringWithFormat:@"VS/FS AIR linkage failed (status=%d)", (int)lSt]);
            }
            return NO;
        }
    }
    // Also archive optional position-only binning VS when applicable (depth-only or A750 VSC binning)
    // so warm archive hits never invoke a cold binning VS compile.
    if (vsHasAir && compiledVs->_hasAirCompiled && compiledVs->_airCompiled.reflection.output_count > 1u &&
        (!hasFs || chipId == NM_ADRENO750_CHIP_ID || nm_v2_is_adreno840(chipId))) {
        uint8_t binFcHash[32]{};
        uint32_t binFlags = 0u;
        if (nmba_compute_stage_key(st, origVs, descriptor.vertexLinkedFunctions, descriptor.vertexPreloadedLibraries,
                                   NO, 1u, YES, binVsStageKey, binFcHash, &binFlags, nullptr)) {
            NMV2Function *cand = nm_v2_clone_function_for_compile(origVs);
            NSError *binErr = nil;
            if (nm_v2_compile_air_function_ex(st, cand, nil, descriptor.vertexLinkedFunctions,
                                              NO, NO, nullptr, &binErr, 1u, nullptr, descriptor.vertexPreloadedLibraries, YES)) {
                const BOOL binEligible = hasFs
                    ? nm_v2_vsc_binning_vs_eligible(compiledVs, cand)
                    : (cand->_hasAirCompiled && cand->_ir3Bytecode.length > 0u &&
                       cand->_ir3Bytecode.length < compiledVs->_ir3Bytecode.length &&
                       cand->_pvtmemSizeBytes == 0u &&
                       cand->_airCompiled.reflection.vs_pos_regid != NM_AIR_INVALID_REGID);
                if (binEligible) {
                    compiledBinVs = cand;
                }
            }
        }
    }
#elif defined(NM_V2_HOST_TEST)
    if (!nmba_host_test_compile_synthetic_if_needed(st, compiledVs, vsFlags)) {
        if (error) {
            *error = nm_make_binary_archive_error(MTLBinaryArchiveErrorCompilationFailure, @"vertex function has no IR3 bytecode");
        }
        return NO;
    }
    if (hasFs && !nmba_host_test_compile_synthetic_if_needed(st, compiledFs, fsFlags)) {
        if (error) {
            *error = nm_make_binary_archive_error(MTLBinaryArchiveErrorCompilationFailure, @"fragment function has no IR3 bytecode");
        }
        return NO;
    }
#endif

    NMV2BinaryArchiveEntry entry{};
    entry.pipeline_key = pipeKey;
    entry.chip_id = chipId;
    entry.compiler_abi_version = abiVer;
    entry.entry_kind = kNMV2ArchiveEntryRender;
    entry.compiler_rev = rev;

    NMV2BinaryArchiveStageRecord vsRec{};
    if (!nmba_encode_compiled_stage(compiledVs, kNMV2ArchiveStageVertex, vsStageKey, chipId, vsRec, error)) {
        return NO;
    }
    entry.stages.push_back(std::move(vsRec));

    if (hasFs && compiledFs) {
        NMV2BinaryArchiveStageRecord fsRec{};
        if (!nmba_encode_compiled_stage(compiledFs, kNMV2ArchiveStageFragment, fsStageKey, chipId, fsRec, error)) {
            return NO;
        }
        entry.stages.push_back(std::move(fsRec));
    }
    if (compiledBinVs) {
        NMV2BinaryArchiveStageRecord binRec{};
        if (nmba_encode_compiled_stage(compiledBinVs, kNMV2ArchiveStageBinningVs, binVsStageKey, chipId, binRec, nullptr)) {
            entry.stages.push_back(std::move(binRec));
        }
    }

    return nmba_store_add(_store, std::move(entry), error);
}

- (BOOL)addTileRenderPipelineFunctionsWithDescriptor:(MTLTileRenderPipelineDescriptor *)descriptor
                                               error:(NSError **)error {
    (void)descriptor;
    if (error) {
        *error = nm_make_binary_archive_error(
            MTLBinaryArchiveErrorUnexpectedElement,
            @"tile render pipelines are unsupported in NativeAdrenoMetalV2 MTLBinaryArchive");
    }
    return NO;
}

- (BOOL)addMeshRenderPipelineFunctionsWithDescriptor:(MTLMeshRenderPipelineDescriptor *)descriptor
                                               error:(NSError **)error {
    (void)descriptor;
    if (error) {
        *error = nm_make_binary_archive_error(
            MTLBinaryArchiveErrorUnexpectedElement,
            @"mesh render pipelines are unsupported in NativeAdrenoMetalV2 MTLBinaryArchive");
    }
    return NO;
}

- (BOOL)addLibraryWithDescriptor:(MTLStitchedLibraryDescriptor *)descriptor
                           error:(NSError **)error {
    (void)descriptor;
    if (error) {
        *error = nm_make_binary_archive_error(
            MTLBinaryArchiveErrorUnexpectedElement,
            @"stitched library insertion is unsupported in NativeAdrenoMetalV2 MTLBinaryArchive");
    }
    return NO;
}

- (BOOL)addFunctionWithDescriptor:(MTLFunctionDescriptor *)descriptor
                          library:(id<MTLLibrary>)library
                            error:(NSError **)error {
    (void)descriptor; (void)library;
    if (error) {
        *error = nm_make_binary_archive_error(
            MTLBinaryArchiveErrorUnexpectedElement,
            @"standalone function insertion is unsupported in NativeAdrenoMetalV2 MTLBinaryArchive");
    }
    return NO;
}

- (BOOL)serializeToURL:(NSURL *)url error:(NSError **)error {
    if (!_store) {
        if (error) *error = nm_make_binary_archive_error(MTLBinaryArchiveErrorInternalError, @"binary archive store unavailable");
        return NO;
    }
    if (!url || !url.isFileURL || url.path.length == 0u) {
        if (error) *error = nm_make_binary_archive_error(MTLBinaryArchiveErrorInvalidFile, @"serializeToURL: requires a valid file URL");
        return NO;
    }

    // Snapshot & encode under mutex, then perform all disk I/O lock-free via atomic same-dir temp+fsync+rename.
    std::vector<uint8_t> fileBytes;
    {
        std::lock_guard<std::mutex> lk(_store->mu);
        if (!nmba_serialize_archive_bytes(*_store, _store->all_entries, fileBytes)) {
            if (error) {
                *error = nm_make_binary_archive_error(
                    MTLBinaryArchiveErrorInternalError,
                    @"failed to encode binary archive container");
            }
            return NO;
        }
    }

    std::string errStr;
    bool isInternal = false;
    if (!nmba_write_archive_file_atomic(url.fileSystemRepresentation, fileBytes.data(), fileBytes.size(),
                                         &errStr, &isInternal)) {
        if (error) {
            *error = nm_make_binary_archive_error(
                isInternal ? MTLBinaryArchiveErrorInternalError : MTLBinaryArchiveErrorInvalidFile,
                errStr.empty() ? @"failed serializing binary archive" : [NSString stringWithUTF8String:errStr.c_str()]);
        }
        return NO;
    }
    return YES;
}
@end
