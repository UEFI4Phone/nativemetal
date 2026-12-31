// SPDX-License-Identifier: BSD-2-Clause-Patent
// Real AIR compiler, mock XNU transport. No GPU or network required.
#if !defined(NM_V2_NO_AIR_COMPILER)
#include "../NMAirMemoryCache.hpp"
#include <thread>
#include <set>

static void test_baldur_r41_air_lru(id<MTLDevice> dev) {
    using namespace nm::air_lru;
    NmAirCompileRequest req{};
    req.metallib_bytes=kNmCounterResolveMetallib;
    req.metallib_size=sizeof(kNmCounterResolveMetallib);
    req.function_name="nm_counter_resolve";
    req.flags=NM_AIR_FLAG_BINDLESS;
    constexpr uint32_t chip=0x44050a01u;
    auto keyFor = [](uint32_t id, const NmAirCompileRequest &r) {
        NmAirCacheKey k{};
        assert(nm_air_cache_compute_key(id,&r,&k)==NM_AIR_OK);
        return k;
    };
    const auto a=keyFor(chip,req);
    const auto b=keyFor(0x44050a31u,req);
    auto other=req;
    other.flags|=NM_AIR_FLAG_ALLOW_FP16;
    const auto c=keyFor(chip,other);
    NmAirFuncConstValue fc{};
    fc.index=3; fc.type=NM_AIR_FC_UINT32; fc.size=4;
    other.func_constants=&fc;
    other.func_constant_count=1;
    const auto d=keyFor(chip,other);
    fc.data[0]=1u;
    const auto e=keyFor(chip,other);
    NmAirLinkedFunction linked{};
    linked.symbol_name="test_link";
    linked.metallib_bytes=req.metallib_bytes;
    linked.metallib_size=req.metallib_size;
    linked.entry_name=req.function_name;
    other.linked_functions=&linked;
    other.linked_function_count=1;
    const auto f=keyFor(chip,other);
    std::set<std::string> keys={a.hex,b.hex,c.hex,d.hex,e.hex,f.hex};
    assert(keys.size()==6);
    NmAirCompiler *compiler=nullptr;
    assert(nm_air_compiler_create(chip,&compiler)==NM_AIR_OK);
    NmAirCompiledShader src{};
    assert(nm_air_compile(compiler,&req,&src)==NM_AIR_OK);
    auto value=nm::air_lru::clone(src);
    const uint8_t original=src.ir3_bytes[0];
    assert(value && value->bytes>=sizeof(Value)+src.ir3_byte_count);
    assert(src.reflection.binding_count>0u);
    assert(value->shader.reflection.bindings!=src.reflection.bindings);
    nm_air_shader_free(&src);
    nm_air_compiler_destroy(compiler);
    Cache cache(2,value->bytes*3);
    auto hit = [&](const NmAirCacheKey &k) {
        NmAirCompiledShader out{};
        if(!cache.lookup(k,&out))return false;
        assert(out.ir3_bytes!=value->shader.ir3_bytes && out.ir3_bytes[0]==original);
        assert(out.reflection.bindings!=value->shader.reflection.bindings);
        out.ir3_bytes[0]^=1u;
        nm_air_shader_free(&out);
        return true;
    };
    cache.store(a,value);
    assert(!hit(b)&&!hit(c)&&!hit(d)&&!hit(e)&&!hit(f));
    cache.store(b,value);
    assert(hit(a)&&hit(a));
    cache.store(c,value);
    assert(!hit(b)&&hit(a)&&hit(c));
    cache.store(c,value);
    assert(cache.size()==2u && cache.charged()==2*value->bytes);
    Cache byteLimited(512,value->bytes);
    byteLimited.store(a,value);
    byteLimited.store(b,value);
    assert(byteLimited.size()==1 && byteLimited.charged()==value->bytes);
    Cache reject(512,value->bytes-1u);
    reject.store(a,value);
    assert(!reject.size() && !reject.charged());
    NmAirCompiledShader broken=value->shader;
    broken.reflection.binding_count=UINT32_MAX;
    assert(!nm::air_lru::clone(broken));
    std::vector<std::thread> workers;
    for (unsigned t=0;t<6;++t) workers.emplace_back([&] {
        for (unsigned i=0;i<250;++i) {
            cache.store(a,value); (void)hit(a);
            if (!(i%7)) cache.clear();
            else cache.store(c,value);
        }
    });
    for(auto &w:workers)w.join();
    cache.clear();
    assert(!hit(c)&&!hit(a)&&!cache.charged()&&!cache.size());
    nm::air_lru::cache().store(a,value);
    ((void(*)(id,SEL))objc_msgSend)(dev,sel_registerName("unloadShaderCaches"));
    assert(!nm::air_lru::cache().size());
    printf("PASS: R41 AIR clone, A840 keys, LRU count/bytes, concurrent clear/store, unload\n");
}
#endif
