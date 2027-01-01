// SPDX-License-Identifier: BSD-2-Clause-Patent
// What the shader compiler makes of fragment functions that read and write imageblock data, and what one thread of each
// computes in the interpreter of nmv2_nir_run.inc.
#if !defined(NM_V2_NO_AIR_COMPILER)
#include "air_to_nir/air_cache_cabi.h"
static void test_baldur_fragment_cell(id<MTLDevice> dev) {
    id<MTLLibrary> lib = r40m_library(dev, @R"MSL(
struct Cell { uint word [[raster_order_group(0)]]; };
struct CellOut { Cell p [[imageblock_data]]; };
struct CellAndColor { half4 color [[color(0)]]; Cell p [[imageblock_data]]; };
fragment CellOut cell_write(float4 pos [[position]]) {
    return {{uint(pos.x) + 1000u*uint(pos.y)}};
}
fragment CellAndColor cell_mix(float4 pos [[position]]) {
    return {half4(1,0,0,1), {uint(pos.x)+1000u*uint(pos.y)}};
}
fragment float4 cell_read(Cell old [[imageblock_data]]) {
    return float4(float(old.word),0,0,1);
}
fragment CellOut cell_update(Cell old [[imageblock_data]]) {
    return {{old.word+1u}};
}
)MSL");
    NSData *data = [(NSObject *)lib valueForKey:@"_metallibData"];
    assert(data.length);
    std::map<std::string, std::string> nirs;
    constexpr uint32_t chip = NM_AIR_CHIP_ADRENO_840;
    NmAirCompiler *cc = nullptr;
    assert(nm_air_compiler_create(chip, &cc) == NM_AIR_OK && cc);
    NmAirFuncConstValue fc{};
    fc.index = NM_AIR_FC_FRAGMENT_CELL;
    fc.size = 4;
    fc.type = NM_AIR_FC_UINT32;
    fc.data[0] = 1;
    unsigned accepts = 0, rejects = 0;
    for (const char *name : {"cell_write", "cell_mix", "cell_read", "cell_update"}) {
        for (unsigned tier : {0u, unsigned(NM_AIR_FLAG_TIER2_ARGBUF)}) {
            NmAirCompileRequest rq{};
            rq.metallib_bytes = (const uint8_t *)data.bytes;
            rq.metallib_size = data.length;
            rq.function_name = name;
            rq.flags = NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_FS_DESC_SET_1 | NM_AIR_FLAG_ALLOW_FP16 |
                       NM_AIR_FLAG_CAPTURE_NIR | NM_AIR_FLAG_CAPTURE_DISASM | tier;
            NmAirCacheKey before{}, after{};
            assert(nm_air_cache_compute_key(chip, &rq, &before) == NM_AIR_OK);
            auto reject = [&] {
                NmAirCompiledShader s{};
                assert(nm_air_compile(cc, &rq, &s) != NM_AIR_OK);
                assert(!s.ir3_byte_count);
                nm_air_shader_free(&s);
                ++rejects;
            };
            reject();
            rq.func_constants = &fc;
            rq.func_constant_count = 1;
            assert(nm_air_cache_compute_key(chip, &rq, &after) == NM_AIR_OK);
            assert(memcmp(before.bytes, after.bytes, sizeof before.bytes));
            fc.data[0] = 2;
            reject();
            fc.data[0] = 1;
            fc.size = 2;
            reject();
            fc.size = 4;
            fc.type = NM_AIR_FC_FLOAT;
            reject();
            fc.type = NM_AIR_FC_UINT32;
            const unsigned flags = rq.flags;
            rq.flags = flags | NM_AIR_FLAG_RASTER_SAMPLES_4;
            reject();
            rq.flags = flags & ~NM_AIR_FLAG_BINDLESS;
            reject();
            rq.flags = flags & ~NM_AIR_FLAG_FS_DESC_SET_1;
            reject();
            rq.flags = flags;
            NmAirCompiledShader s{};
            auto rc = nm_air_compile(cc, &rq, &s);
            if (rc != NM_AIR_OK) fprintf(stderr, "%s: %s\n", name, s.error_detail_utf8 ?: "");
            assert(rc == NM_AIR_OK && s.ir3_byte_count && s.disasm_utf8 && s.nir_utf8);
            std::string nir = s.nir_utf8, dis = s.disasm_utf8;
            nirs[name] = nir;
            const bool writes = strcmp(name, "cell_read") != 0;
            assert(s.reflection.binding_count == 1);
            const auto &b = s.reflection.bindings[0];
            assert(b.kind == NM_AIR_BIND_BUFFER_DEVICE && b.desc_slot == 30 && b.metal_index == 30 && b.desc_set == 1 &&
                   b.access == (writes ? 3u : 1u) && !strcmp(b.name, "__nm_fragment_cell"));
            assert(nir.find("get_ssbo_size") < nir.find("if "));
            assert(nir.find("if ") < nir.find("@load_ssbo"));
            assert(nir.find("0x00004001") != std::string::npos);
            assert(nir.find("0xfffffff0") != std::string::npos);
            assert(dis.find("resinfo.b") != std::string::npos);
            assert(dis.find("ldib.") != std::string::npos);
            assert(dis.find("isam.v") == std::string::npos);
            assert(nir.find("load_frag_coord") != std::string::npos);
            assert(nir.find("if ") != std::string::npos);
            assert(nir.find("load_ssbo") != std::string::npos);
            assert((nir.find("store_ssbo") != std::string::npos) == writes);
            assert((dis.find("stib.") != std::string::npos) == writes);
            if (writes) assert(!(s.reflection.flags & (NM_AIR_REFL_FS_EMPTY | NM_AIR_REFL_FS_NO_SIDE_EFFECTS)));
            nm_air_shader_free(&s);
            ++accepts;
        }
    }
    nm_air_compiler_destroy(cc);
    printf("PASS fragment imageblock: %u compiled, %u rejected\n", accepts, rejects);

    constexpr uint32_t width = 67, height = 33, pitch = 72, guard = 0xdeadbeef;
    constexpr uint32_t bytes = 16 + 4 * height * pitch;
    std::vector<uint32_t> mem(bytes / 4 + 128, guard);
    auto header = [&](uint32_t w, uint32_t h, uint32_t p, uint32_t reserved) {
        mem[0] = w;
        mem[1] = h;
        mem[2] = p;
        mem[3] = reserved;
    };
    header(width, height, pitch, 0);
    R40mNir writer, mixed, reader, update;
    auto load = [&](R40mNir &n, const char *fn) {
        n.text = nirs.at(fn);
        n.buffers[30] = {mem.data(), bytes};
        n.sysvals["get_ssbo_size"] = {bytes};
    };
    load(writer, "cell_write");
    load(mixed, "cell_mix");
    load(reader, "cell_read");
    load(update, "cell_update");
    auto run = [&](R40mNir &n, unsigned x, unsigned y) {
        n.sysvals["load_frag_coord"] = {n.u(x + 0.5f), n.u(y + 0.5f)};
        n.run();
    };
    for (unsigned y = 0; y < height + 1; ++y)
        for (unsigned x = 0; x < pitch; ++x) {
            run(x & 1 ? writer : mixed, x, y);
            run(update, x, y);
            run(update, x, y);
            if (x < width && y < height) {
                const auto expected = 1000 * y + x + 2;
                assert(mem[4 + pitch * y + x] == expected);
                run(reader, x, y);
                assert(reader.f(reader.outputs.at("FRAG_RESULT_DATA0")[0]) == float(expected));
            } else
                assert(mem[4 + pitch * y + x] == guard);
        }
    assert(mem[0] == width && mem[1] == height && mem[2] == pitch && !mem[3]);
    for (int c = 0; c < 7; c++) {
        header(width, height, pitch, 0);
        writer.sysvals["get_ssbo_size"] = {bytes};
        if (c == 0) mem[3] = 1;
        if (c == 1) mem[0] = pitch + 1;
        if (c == 2) mem[1] = 0;
        if (c == 3) mem[1] = 0xffffffff;
        if (c == 4) mem[2] = 0x80000000;
        if (c == 5) writer.sysvals["get_ssbo_size"] = {bytes - 4};
        if (c == 6) writer.sysvals["get_ssbo_size"] = {0};
        auto before = mem;
        run(writer, 1, 1);
        assert(mem == before);
    }
    puts("PASS fragment imageblock in the interpreter: 2211 cells, two updates, readback, 237 guards and seven invalid "
         "headers");
}
#endif
