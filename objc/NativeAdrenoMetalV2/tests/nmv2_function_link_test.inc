// SPDX-License-Identifier: BSD-2-Clause-Patent
// Two functions with the same name in different libraries, and the same functions in another order, are four shaders:
// four keys, four programs, and each comes back from the cache.
#if !defined(NM_V2_NO_AIR_COMPILER)
#include "air_to_nir/air_cache_cabi.h"
#include <set>
static void test_baldur_linked_function_keys(id<MTLDevice> dev) {
    NSString *sources[4] = {
        @"kernel void probe(device uint *out [[buffer(0)]], visible_function_table<uint(uint)> table [[buffer(1)]],"
         " uint i [[thread_position_in_grid]]) { out[i] = table[i & 1](i); }",
        @"[[visible]] uint same(uint i) { return i + 7u; }",
        @"[[visible]] uint same(uint i) { return i + 31u; }",
        @"[[visible]] uint other(uint i) { return i + 101u; }",
    };
    NSData *data[4];
    for (int i = 0; i < 4; ++i) {
        data[i] = [(NSObject *)r40m_library(dev, sources[i]) valueForKey:@"_metallibData"];
        assert(data[i].length);
    }
    NSString *folder = [NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString];
    assert([NSFileManager.defaultManager createDirectoryAtPath:folder
                                   withIntermediateDirectories:YES
                                                    attributes:nil
                                                         error:nil]);
    auto target = [&](int n) {
        NmAirLinkedFunction f{};
        f.symbol_name = f.entry_name = n == 3 ? "other" : "same";
        f.metallib_bytes = (const uint8_t *)data[n].bytes;
        f.metallib_size = data[n].length;
        return f;
    };
    constexpr uint32_t chip = NM_AIR_CHIP_ADRENO_840;
    NmAirCompiler *compiler = nullptr;
    assert(nm_air_compiler_create(chip, &compiler) == NM_AIR_OK);
    NmAirCompileRequest r{};
    r.metallib_bytes = (const uint8_t *)data[0].bytes;
    r.metallib_size = data[0].length;
    r.function_name = "probe";
    r.flags = NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_SINGLE_SAMPLE;
    NmAirLinkedFunction entries[2]{};
    NmAirVisibleFunctionTable table{1, entries, 2};
    r.visible_function_tables = &table;
    r.visible_function_table_count = 1;
    std::set<std::string> keys, binaries;
    std::string initial[2];
    for (int pass = 0; pass < 3; ++pass) {
        for (int flip = 0; flip < 2; ++flip) {
            entries[flip] = target(pass == 1 ? 2 : 1);
            entries[1 - flip] = target(3);
            NmAirCacheKey k{};
            assert(nm_air_cache_compute_key(chip, &r, &k) == NM_AIR_OK);
            NmAirCompiledShader s{};
            auto status = nm_air_cache_load(folder.fileSystemRepresentation, chip, &k, &s);
            assert(status == (pass == 2 ? NM_AIR_CACHE_HIT : NM_AIR_CACHE_MISS));
            if (status == NM_AIR_CACHE_MISS) {
                assert(keys.insert(k.hex).second);
                const auto rc = nm_air_compile(compiler, &r, &s);
                if (rc != NM_AIR_OK) fprintf(stderr, "%s\n", s.error_detail_utf8 ?: "compile failed");
                assert(rc == NM_AIR_OK);
                assert(nm_air_cache_store(folder.fileSystemRepresentation, &k, &s) == NM_AIR_CACHE_STORED);
            }
            std::string binary((char *)s.ir3_bytes, s.ir3_byte_count);
            if (pass == 0) initial[flip] = binary;
            if (pass == 2) assert(initial[flip] == binary);
            binaries.insert(binary);
            nm_air_shader_free(&s);
        }
    }
    assert(keys.size() == 4 && binaries.size() == 4);
    nm_air_compiler_destroy(compiler);
    [NSFileManager.defaultManager removeItemAtPath:folder error:nil];
    printf("PASS linked functions: four keys, four programs, four hits\n");
}
#endif
