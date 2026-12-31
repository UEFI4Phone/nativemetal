// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adapted from UniXNU/NativeMetal #154 (ye3912, 8558ee13), async writes only.
// Never enqueue a borrowed pointer, incomplete AIR object or a live device.
// Keep the existing validated formats, temp file + fsync + atomic rename.
#include "NMShaderCacheFolder.hpp"

namespace nm::cache_io {
// As many entries as the AIR memory cache keeps, so most waiting values are shared with it.
static constexpr size_t MaxPending = 512, MaxPendingBytes = 16u << 20;

struct Counters {
    std::atomic<uint64_t> queued{0}, full{0}, quota{0}, failed{0}, stored{0}, airStored{0};
};
static Counters stats;
struct QueueBudget {
    std::mutex mu;
    size_t count = 0, bytes = 0;
    bool enter(size_t size) {
        std::lock_guard<std::mutex> g(mu);
        if (count >= MaxPending || size > MaxPendingBytes - bytes) return false;
        ++count; bytes += size;
        return true;
    }
    void leave(size_t size) {
        std::lock_guard<std::mutex> g(mu);
        --count; bytes -= size;
    }
};
static QueueBudget &budget() {
    static auto *state = new QueueBudget;
    return *state;
}
static dispatch_queue_t queue() {
    static dispatch_queue_t q = dispatch_queue_create(
        "org.unixnu.nativemetal.cache-io",
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0));
    return q;
}

static bool writeNow(const std::string &dir, size_t size, bool (^write)(const char *)) {
    Folder &folder = Folder::at(dir);
    if (!folder.mayWrite()) stats.quota.fetch_add(1, std::memory_order_relaxed);
    else if (!write(dir.c_str())) stats.failed.fetch_add(1, std::memory_order_relaxed);
    else {
        folder.wrote(size);
        stats.stored.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    return false;
}
// A compiled shader is never dropped because the queue is full: the thread that
// compiled it writes it, as every thread did before R41. That also slows the
// compilers down to the speed of the disk until the queue has room again.
static void enqueue(const char *path, size_t size, bool (^write)(const char *)) {
    if (!path || !*path || !size) return;
    const std::string dir(path);
    const size_t held = size + dir.size() + 512u; // key, revision and block
    if (!budget().enter(held)) {
        stats.full.fetch_add(1, std::memory_order_relaxed);
        writeNow(dir, size, write);
        return;
    }
    stats.queued.fetch_add(1, std::memory_order_relaxed);
    dispatch_async(queue(), ^{
        @autoreleasepool { writeNow(dir, size, write); }
        budget().leave(held);
    });
}

#if NM_V2_HAS_AIR_CACHE
static void air(const char *path, NmAirCacheKey key, bool metalNaming, nm::air_lru::Pinned value) {
    if (!value) { stats.failed.fetch_add(1, std::memory_order_relaxed); return; }
    enqueue(path, value->bytes, ^bool(const char *dir) {
        const auto rc = nm_air_cache_store_ex(dir,&key,metalNaming ? 1 : 0,&value->shader);
        if (rc != NM_AIR_CACHE_STORED) return false;
        stats.airStored.fetch_add(1, std::memory_order_relaxed);
        return true;
    });
}
#endif

static void pso(const char *path, bool metalNaming, nm::pso_cache::Key key,
                const char *revision, const nm::pso_cache::Record &source) {
    const std::string rev(revision);
    // Blocks capture a reference parameter by reference. Copy the record
    // (including both relocation tables) before the render method returns.
    const auto record = std::make_shared<const nm::pso_cache::Record>(source);
    enqueue(path, sizeof(*record)+rev.size(), ^bool(const char *dir) {
        if (nm::pso_cache::store(dir,metalNaming,key,rev.c_str(),*record) != nm::pso_cache::Status::Stored)
            return false;
        sPsoCacheStores.fetch_add(1u, std::memory_order_relaxed);
        return true;
    });
}
#ifdef NM_V2_HOST_TEST
static void drain() {
    dispatch_sync(queue(), ^{});
}
#endif
} // namespace nm::cache_io

#ifdef NM_V2_HOST_TEST
extern "C" void nm_r41_wait_cache_writes() { nm::cache_io::drain(); }
extern "C" bool nm_r41_queue_stress(const char *dir) {
    using namespace nm::cache_io;
    drain();
    QueueBudget q;
    if (!q.enter(MaxPendingBytes) || q.enter(1)) return false;
    q.leave(MaxPendingBytes);
    dispatch_semaphore_t start = dispatch_semaphore_create(0);
    dispatch_async(queue(), ^{dispatch_semaphore_wait(start,DISPATCH_TIME_FOREVER);});
    const auto full = stats.full.load(), stored = stats.stored.load();
    constexpr unsigned extra = 5;
    static std::atomic<unsigned> written; // static: the blocks must not copy it
    written = 0;
    unsigned direct = 0;
    for (size_t i=0; i<MaxPending+extra; ++i) {
        const unsigned before = written.load();
        enqueue(dir, 1, ^bool(const char *){ written.fetch_add(1); return true; });
        direct += written.load()-before;
    }
    dispatch_semaphore_signal(start);
    drain();
    return direct == extra && written.load() == MaxPending+extra && stats.full.load()==full+extra &&
        stats.stored.load()==stored+MaxPending+extra && budget().count==0 && budget().bytes==0;
}
#if NM_V2_HAS_AIR_CACHE
extern "C" void nm_r41_enqueue_air(const char *path, NmAirCacheKey key, bool flat, const NmAirCompiledShader *src) {
    nm::cache_io::air(path,key,flat,nm::air_lru::clone(*src));
}
#endif
#endif
