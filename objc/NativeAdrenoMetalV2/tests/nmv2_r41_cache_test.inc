// SPDX-License-Identifier: BSD-2-Clause-Patent
// Real AIR compiler, mock XNU transport. No GPU or network required.
extern "C" void nm_r41_wait_cache_writes();
extern "C" bool nm_r41_queue_stress(const char *dir);
#include "../NMShaderCacheFolder.hpp"
#include <sys/time.h>
static void test_baldur_r41_queue_limits(void) {
    NSFileManager *fm=[NSFileManager defaultManager];
    NSString *dir=[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString];
    assert([fm createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil]);
    assert(nm_r41_queue_stress(dir.fileSystemRepresentation));
    assert([fm removeItemAtPath:dir error:nil]);
    puts("PASS: full disk queue writes on the calling thread, nothing dropped");
}
// The size limit: least recently used first, only our own names, room left afterwards.
static void test_baldur_r41_cache_folder(void) {
    using nm::cache_io::Folder;
    using nm::cache_io::FolderLimits;
    NSFileManager *fm=[NSFileManager defaultManager];
    const time_t now=time(nullptr);
    for (int flat=0;flat<=1;++flat) {
        NSString *dir=[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString];
        assert([fm createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil]);
        auto put=[&](NSString *rel, size_t bytes, long age) {
            NSString *full=[dir stringByAppendingPathComponent:rel];
            assert([fm createDirectoryAtPath:full.stringByDeletingLastPathComponent withIntermediateDirectories:YES attributes:nil error:nil]);
            assert([[NSMutableData dataWithLength:bytes] writeToFile:full atomically:NO]);
            const struct timeval tv[2]={{now-age,0},{now-age,0}};
            assert(!utimes(full.fileSystemRepresentation,tv));
        };
        auto exists=[&](NSString *rel){ return [fm fileExistsAtPath:[dir stringByAppendingPathComponent:rel]]; };
        auto entry=[&](unsigned i) -> NSString * {
            if (flat) return [NSString stringWithFormat:@"functions%u.data",i];
            return [NSString stringWithFormat:@"%02x/%02x/%02x%02x%060x.%s",i%7,i%5,i%7,i%5,i,i%2?"nmir3":"nmpso"];
        };
        NSString *freshTmp=flat?@"functions900.data.tmp":@"00/00/.0123456789abcdef.7.1.tmp";
        NSString *staleTmp=flat?@"functions901.data.tmp":@"00/00/.0123456789abcdef.7.2.tmp";
        NSArray *foreign=flat?@[@"functions.data",@"functions1.list",@"libraries.data",@"aa/functions1.data"]
                             :@[@"notes.nmir3",@"00/00/short.nmir3",@"00/other.nmpso",@"zz/00/x.nmir3"];
        auto fill=[&](unsigned from, unsigned to){ for(unsigned i=from;i<to;++i) put(entry(i),100,100000-i); };
        fill(0,40);
        for (NSString *name in foreign) put(name,5000,900000);
        put(freshTmp,10,5); put(staleTmp,10,7200);
        [fm createSymbolicLinkAtPath:[dir stringByAppendingPathComponent:@"bb"] withDestinationPath:@"/usr/lib" error:nil];

        auto *f=new Folder(dir.fileSystemRepresentation,FolderLimits{40,1u<<20});
        auto r=f->check(); // exactly at the limit: nothing happens
        assert(r.readable && r.files==40 && r.bytes==4000 && !r.removed && exists(staleTmp));
        put(entry(0),100,0); // the oldest entry has just been used
        fill(40,41);
        r=f->check(); // one more than allowed: back to three quarters
        assert(r.readable && r.files==30 && r.bytes==3000 && r.removed==11);
        assert(exists(entry(0)) && exists(entry(12)) && exists(entry(40)));
        for (unsigned i=1;i<12;++i) assert(!exists(entry(i)));
        assert(exists(freshTmp) && !exists(staleTmp));
        for (NSString *name in foreign) assert(exists(name));
        assert([fm attributesOfItemAtPath:[dir stringByAppendingPathComponent:@"bb"] error:nil]);

        auto *b=new Folder(dir.fileSystemRepresentation,FolderLimits{1000,2500}); // now the bytes decide
        r=b->check();
        assert(r.readable && r.files==18 && r.bytes==1800 && r.removed==12 && exists(entry(0)) && exists(entry(40)));

        // A folder that cannot be listed: each process may add an eighth, then stops until a check goes well.
        if (geteuid()) {
            assert(!chmod(dir.fileSystemRepresentation,0300));
            auto *u=new Folder(dir.fileSystemRepresentation,FolderLimits{80,1u<<20,3600*NSEC_PER_SEC});
            assert(!u->check().readable);
            for (int i=0;i<10;++i) { assert(u->mayWrite()); u->wrote(1); }
            assert(!u->mayWrite());
            assert(!chmod(dir.fileSystemRepresentation,0700));
            assert(u->check().readable && u->mayWrite());
        }
        assert([fm removeItemAtPath:dir error:nil]);
    }
    // The check that a write starts by itself, and one while other threads keep writing.
    NSString *dir=[NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString];
    assert([fm createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:nil]);
    auto *f=new Folder(dir.fileSystemRepresentation,FolderLimits{64,1u<<20,NSEC_PER_MSEC,0});
    dispatch_apply(4000,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t i){
        NSString *file=[dir stringByAppendingPathComponent:[NSString stringWithFormat:@"functions%zu.data",i]];
        assert(f->mayWrite());
        assert([[NSData dataWithBytes:"x" length:1] writeToFile:file atomically:NO]);
        f->wrote(1);
    });
    NSUInteger left=0;
    for (int i = 0;; ++i) {
        NSError *err = nil;
        NSArray *files = [fm contentsOfDirectoryAtPath:dir error:&err];
        left = files.count;
        if (!files || !left || (left > 64 && i == 1200)) {
            fprintf(stderr, "cache folder %s left=%lu checks=%llu evicted=%llu polls=%d error=%ld\n",
                    !files  ? "unreadable"
                    : !left ? "empty"
                            : "timeout",
                    (unsigned long)left, (unsigned long long)f->checks.load(), (unsigned long long)f->evicted.load(),
                    i + 1, (long)err.code);
            fflush(stderr);
        }
        if (left <= 64 || i == 1200) break;
        usleep(50000);
        f->wrote(0);
    }
    assert(left && left<=64);
    usleep(200000);
    assert([fm removeItemAtPath:dir error:nil]);
    printf("PASS: cache folder limit: oldest first, own names only, unreadable folder, 4000 parallel writes -> %lu files\n",(unsigned long)left);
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
    // Never replay a v15 entry which may have silently ignored a fragment output.
    uint8_t *record = nullptr;
    size_t length = 0;
    assert(nm_air_cache_encode_blob(&a, &src, &record, &length) == NM_AIR_CACHE_STORED);
    assert(length > 128 && record[4] == 16 && !record[5] && !record[6] && !record[7]);
    NmAirCompiledShader restored{};
    assert(nm_air_cache_decode_blob(record, length, chip, &a, &restored) == NM_AIR_CACHE_HIT);
    nm_air_shader_free(&restored);
    record[4] = 15;
    assert(nm_air_cache_decode_blob(record, length, chip, &a, &restored) == NM_AIR_CACHE_ERR_MISMATCH);
    nm_air_cache_free_blob(record);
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
    // A hit refreshes the time of a file that is older than a day, and leaves a newer one alone.
    for (NSString *rel in [fm enumeratorAtPath:dir]) {
        NSString *full=[dir stringByAppendingPathComponent:rel];
        if (![rel hasSuffix:@".nmir3"] && ![rel hasSuffix:@".data"]) continue;
        for (long age : {3600L,200000L,-200000L}) {
            const time_t now=time(nullptr);
            const struct timeval tv[2]={{now-age,0},{now-age,0}};
            assert(!utimes(full.fileSystemRepresentation,tv));
            NmAirCompiledShader disk{};
            assert(nm_air_cache_load_ex(dir.fileSystemRepresentation,chip,&a,[rel hasSuffix:@".data"],&disk)==NM_AIR_CACHE_HIT);
            nm_air_shader_free(&disk);
            struct stat st{};
            assert(!stat(full.fileSystemRepresentation,&st));
            assert(age==3600L ? st.st_mtime==now-age : labs(st.st_mtime-now)<=5);
        }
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

// Many pipelines at once, as when a game loads: every result must be on the disk afterwards.
static void test_baldur_r41_cache_burst(id<MTLDevice> dev) {
    if (!getenv("NATIVE_METAL_CACHE_DIR")) { puts("SKIP: cache burst needs its own NATIVE_METAL_CACHE_DIR"); return; }
    const char *t=getenv("NM_BURST_THREADS");
    const unsigned n=600, threads=t?(unsigned)atoi(t):8u;
    const uint32_t prev=nm_v2_host_test_set_chip_id(dev,0x44050a01u);
    NSMutableString *src=[NSMutableString stringWithString:@"#include <metal_stdlib>\nusing namespace metal;\n"];
    for (unsigned i=0;i<n;++i) [src appendFormat:@"kernel void k%u(device float4*o [[buffer(0)]], constant float4*u [[buffer(1)]], texture2d<float> t [[texture(0)]], uint2 g [[thread_position_in_grid]]){"
        "constexpr sampler s(filter::linear); float4 c=t.sample(s,float2(g)*u[0].xy,level(0)); float3 n=normalize(c.xyz*2-1); for(uint j=0;j<4;++j){float3 l=normalize(u[1+j].xyz-c.xyz); float d=saturate(dot(n,l)); float h=pow(saturate(dot(n,normalize(l+u[5].xyz))),%u.5f); c.xyz+=d*u[6+j].xyz+h*%u.25f; c+=t.sample(s,c.xy,level(float(j)))*0.25f;} o[g.x]=mix(c,u[11],exp2(-c.w*%u.0f));}\n",i,i+1,i+3,i%9+1];
    id<MTLLibrary> lib=r40m_library(dev,src);
    assert(lib);
    NSArray *keys=@[@"air_compile_calls",@"air_disk_hits",@"cache_disk_queued",@"cache_disk_queue_full",@"cache_disk_quota_skip",@"cache_disk_errors",@"cache_air_stores"];
    auto stats=[&]{ return ((NSDictionary *(*)(id,SEL))objc_msgSend)(dev,sel_registerName("nmTelemetrySnapshot")); };
    // With NM_BURST_LINGER the process stays until the size limit has been checked, then starts a third time.
    const char *linger=getenv("NM_BURST_LINGER");
    for (int launch=1;launch<=(linger?3:2);++launch) {
        if (launch==3) {
            const CFTimeInterval t0=CFAbsoluteTimeGetCurrent();
            while (![stats()[@"cache_disk_checks"] unsignedLongLongValue]) {
                assert(CFAbsoluteTimeGetCurrent()-t0<atof(linger));
                usleep(20000);
            }
            printf("CHECKED after %.1f s, removed %llu\n",CFAbsoluteTimeGetCurrent()-t0,[stats()[@"cache_disk_evicted"] unsignedLongLongValue]);
        }
        ((void(*)(id,SEL))objc_msgSend)(dev,sel_registerName("unloadShaderCaches"));
        NSDictionary *before=stats();
        std::atomic<unsigned> next{0}, bad{0};
        const CFTimeInterval t0=CFAbsoluteTimeGetCurrent();
        std::vector<std::thread> w;
        for (unsigned k=0;k<threads;++k) w.emplace_back([&]{ for(unsigned i;(i=next++)<n;) @autoreleasepool {
            NSError *e=nil;
            id<MTLFunction> f=[lib newFunctionWithName:[NSString stringWithFormat:@"k%u",i]];
            if (!f || ![dev newComputePipelineStateWithFunction:f error:&e]) ++bad;
        }});
        for (auto &x:w) x.join();
        const double seconds=CFAbsoluteTimeGetCurrent()-t0;
        nm_r41_wait_cache_writes();
        NSDictionary *after=stats();
        printf("BURST threads=%u launch=%d seconds=%.2f",threads,launch,seconds);
        for (NSString *k in keys) printf(" %s=%llu",k.UTF8String,[after[k] unsignedLongLongValue]-[before[k] unsignedLongLongValue]);
        puts("");
        fflush(stdout);
        assert(!bad);
        if (launch>1) assert([after[@"air_compile_calls"] isEqual:before[@"air_compile_calls"]] &&
                              [after[@"air_disk_hits"] unsignedLongLongValue]==[before[@"air_disk_hits"] unsignedLongLongValue]+n);
    }
    nm_v2_host_test_set_chip_id(dev,prev);
    puts("PASS: 600 pipelines at once are all found on the disk at the next start");
}
#endif
