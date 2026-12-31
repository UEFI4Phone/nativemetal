// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adapted from UniXNU/NativeMetal #154 (ye3912, 8558ee13), async writes only.
// Never enqueue a borrowed pointer, incomplete AIR object or a live device.
// Keep the existing validated formats, temp file + fsync + atomic rename.
#include <dirent.h>
#include <sys/file.h>

namespace nm::cache_io {
static constexpr size_t MaxPending = 64, MaxPendingBytes = 16u << 20;
static constexpr size_t FileLimit = 16384, ByteLimit = 128u << 20; // per cache root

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

// Work only on the utility queue. Do not follow links or remove prior cache
// files. Count existing entries in the flat layout and both sharding levels.
// Holding a nonblocking advisory lock through a burst serializes cooperating
// writers. Release it on a timer, so the next burst rechecks actual usage.
struct Directory {
    std::string path;
    int fd = -1;
    size_t files = 0, bytes = 0, visited = 0;
    bool scanned = false;
    void release() {
        if (fd >= 0) close(fd);
        fd = -1; path.clear(); files = bytes = visited = 0; scanned = false;
    }
    ~Directory() { release(); }
    static constexpr int flags = O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW;
    bool scan(int input, unsigned depth) {
        if (input < 0) return false;
        DIR *d = fdopendir(input);
        if (!d) { close(input); return false; }
        bool ok = false;
        for (;;) {
            errno = 0;
            const dirent *e = readdir(d);
            if (!e) { ok = !errno; break; }
            const char *name = e->d_name;
            if (!strcmp(name, ".") || !strcmp(name, "..")) continue;
            if (++visited > FileLimit * 3) break;
            struct stat st{};
            if (fstatat(dirfd(d), name, &st, AT_SYMLINK_NOFOLLOW)) break;
            if (S_ISDIR(st.st_mode)) {
                if (depth < 2 && strlen(name) == 2 && strspn(name, "0123456789abcdef") == 2 &&
                    !scan(openat(dirfd(d), name, flags), depth+1)) break;
            } else if (S_ISREG(st.st_mode)) {
                if (++files > FileLimit || st.st_size < 0 || uint64_t(st.st_size) > ByteLimit - bytes) break;
                bytes += size_t(st.st_size);
            }
        }
        closedir(d);
        return ok;
    }
    bool begin(const std::string &dir) {
        if (fd >= 0) return path == dir;
        fd = open(dir.c_str(), flags);
        if (fd < 0 || flock(fd, LOCK_EX | LOCK_NB)) { release(); return false; }
        path = dir;
        scanned = scan(dup(fd), 0);
        return true;
    }
    bool admit(size_t size) {
        if (!scanned || files >= FileLimit || size > ByteLimit - bytes) return false;
        ++files; bytes += size; // Over-charge overwrites until the next scan.
        return true;
    }
};
static Directory *roots() {
    // One AIR root and one PSO root. Tests can change these between calls.
    static auto *r = new Directory[2];
    return r;
}
static bool admitDisk(const std::string &dir, size_t upperBound) {
    auto *r = roots();
    for (unsigned i=0; i<2; ++i) {
        if (r[i].fd >= 0 && r[i].path==dir) return r[i].admit(upperBound);
    }
    unsigned i = r[0].fd < 0 ? 0 : 1;
    if (r[i].fd >= 0) return false;
    if (!r[i].begin(dir)) return false;
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 500 * NSEC_PER_MSEC), queue(), ^{
        r[i].release();
    });
    return r[i].admit(upperBound);
}

static bool enqueue(const char *path, size_t size, bool (^write)(const char *)) {
    // Include a conservative allowance for path, header, revision, key and
    // block captures. The underlying cache formats encode no larger tables
    // than the in-memory objects and bound individual records independently.
    if (!path || !*path || !size || size > MaxPendingBytes - 8192u ||
        !budget().enter(size+8192u)) {
        stats.full.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    stats.queued.fetch_add(1, std::memory_order_relaxed);
    const std::string dir(path);
    dispatch_async(queue(), ^{
        @autoreleasepool {
            if (!admitDisk(dir,size+8192u)) stats.quota.fetch_add(1, std::memory_order_relaxed);
            else if (!write(dir.c_str())) stats.failed.fetch_add(1, std::memory_order_relaxed);
            else stats.stored.fetch_add(1, std::memory_order_relaxed);
        }
        budget().leave(size+8192u);
    });
    return true;
}

#if NM_V2_HAS_AIR_CACHE
static void air(const char *path, NmAirCacheKey key, bool metalNaming, nm::air_lru::Pinned value) {
    if (!value) { stats.full.fetch_add(1, std::memory_order_relaxed); return; }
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
    dispatch_sync(queue(), ^{
        for (unsigned i=0;i<2;++i) roots()[i].release();
    });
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
    const auto full = stats.full.load(), skipped = stats.quota.load();
    unsigned accepted = 0;
    for (size_t i=0; i<=MaxPending; ++i) {
        if (enqueue(dir, 1, ^bool(const char *){ return true; })) ++accepted;
    }
    dispatch_semaphore_signal(start);
    drain();
    return accepted == MaxPending && stats.full.load()==full+1 &&
        stats.quota.load()==skipped+MaxPending && budget().count==0 && budget().bytes==0;
}
#if NM_V2_HAS_AIR_CACHE
extern "C" void nm_r41_enqueue_air(const char *path, NmAirCacheKey key, bool flat, const NmAirCompiledShader *src) {
    nm::cache_io::air(path,key,flat,nm::air_lru::clone(*src));
}
#endif
#endif
