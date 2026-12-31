// SPDX-License-Identifier: BSD-2-Clause-Patent
// Real AIR compiler, mock XNU transport. No GPU or network required.
extern "C" void nm_r41_wait_cache_writes();
extern "C" bool nm_r41_queue_stress(const char *dir);
static void test_baldur_r41_queue_limits(void) {
    NSFileManager *fm=[NSFileManager defaultManager];
    NSString *dir=[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString];
    NSString *shard=[dir stringByAppendingPathComponent:@"aa/7c"];
    assert([fm createDirectoryAtPath:shard withIntermediateDirectories:YES attributes:nil error:nil]);
    NSString *limit=[shard stringByAppendingPathComponent:@"quota.nmir3"];
    assert([fm createFileAtPath:limit contents:nil attributes:nil]);
    NSFileHandle *handle=[NSFileHandle fileHandleForWritingAtPath:limit];
    assert(handle);
    [handle truncateFileAtOffset:128ULL<<20];
    [handle closeFile];
    assert(nm_r41_queue_stress(dir.fileSystemRepresentation));
    assert([[fm attributesOfItemAtPath:limit error:nil] fileSize]==(128ULL<<20));
    assert([fm removeItemAtPath:dir error:nil]);
    puts("PASS: R41 disk queue byte/count saturation, existing-file cap, no deletion");
}
#if !defined(NM_V2_NO_AIR_COMPILER)
#include "../NMAirMemoryCache.hpp"
#include <thread>
#include <set>
extern "C" void nm_r41_enqueue_air(const char *, NmAirCacheKey, bool, const NmAirCompiledShader *);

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
    NSFileManager *fm=[NSFileManager defaultManager];
    NSString *dir=[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString];
    assert([fm createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil]);
    std::string path(dir.fileSystemRepresentation);
    nm_r41_enqueue_air(path.c_str(),a,false,&src);
    nm_r41_enqueue_air(path.c_str(),a,true,&src);
    path.assign("no-longer-the-right-directory");
    nm_air_shader_free(&src);
    nm_air_compiler_destroy(compiler);
    nm_r41_wait_cache_writes();
    for (int flat=0;flat<=1;++flat) {
        NmAirCompiledShader disk{};
        assert(nm_air_cache_load_ex(dir.fileSystemRepresentation,chip,&a,flat,&disk)==NM_AIR_CACHE_HIT);
        assert(disk.ir3_byte_count==value->shader.ir3_byte_count);
        assert(memcmp(disk.ir3_bytes,value->shader.ir3_bytes,disk.ir3_byte_count)==0);
        nm_air_shader_free(&disk);
    }
    assert([fm removeItemAtPath:dir error:nil]);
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

#if !defined(NM_V2_NO_AIR_COMPILER)
// Multiple independent Metal libraries must not need multiple IR3 compilations.
// Isolate the cold/writable/restored checks in a new process with a fresh cache directory.
static void test_baldur_r41_cache_chain(id<MTLDevice> dev) {
    const uint32_t prev=nm_v2_host_test_set_chip_id(dev,0x44050a01u);
    auto stat = [&](NSString *key) -> uint64_t {
        NSDictionary *d=((NSDictionary *(*)(id,SEL))objc_msgSend)(dev,sel_registerName("nmTelemetrySnapshot"));
        assert(d[key]);
        return [d[key] unsignedLongLongValue];
    };
    auto compile=[&] {
        @autoreleasepool {
            dispatch_data_t dd=dispatch_data_create(kNmCounterResolveMetallib,sizeof(kNmCounterResolveMetallib),nil,DISPATCH_DATA_DESTRUCTOR_DEFAULT);
            NSError *err=nil;
            id<MTLLibrary> lib=[dev newLibraryWithData:dd error:&err];
            assert(lib && !err);
            assert(r40m_compute(dev,lib,@"nm_counter_resolve"));
        }
    };
    const auto ram=stat(@"air_ram_hits"),disk=stat(@"air_disk_hits"),calls=stat(@"air_compile_calls");
    const auto elapsed=stat(@"air_compile_ns");
    compile();
    const auto after=stat(@"air_compile_calls"),afterRam=stat(@"air_ram_hits");
    compile();
    nm_r41_wait_cache_writes();
    if (nm::air_lru::enabled()) {
        assert(stat(@"air_ram_hits")>afterRam && stat(@"air_compile_calls")==after);
    }
    if (getenv("NM_R41_REQUIRE_COLD_RUN")) {
        assert(after==calls+1 && stat(@"air_compile_ns")>elapsed);
        assert(stat(@"cache_air_stores") && stat(@"air_disk_hits")==disk);
        ((void(*)(id,SEL))objc_msgSend)(dev,sel_registerName("unloadShaderCaches"));
        compile();
        assert(stat(@"air_disk_hits")==disk+1 && stat(@"air_compile_calls")==after);
    }
    printf("PASS: R41 AIR cache chain ram=%llu disk=%llu compiles=%llu compile_ns=%llu\n",
        (unsigned long long)(stat(@"air_ram_hits")-ram),(unsigned long long)(stat(@"air_disk_hits")-disk),
        (unsigned long long)(stat(@"air_compile_calls")-calls),(unsigned long long)(stat(@"air_compile_ns")-elapsed));
    nm_v2_host_test_set_chip_id(dev,prev);
}
#endif
