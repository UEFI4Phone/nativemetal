// SPDX-License-Identifier: BSD-2-Clause-Patent
// Keeps one folder of compiled shaders (AIR or PSO) below a size limit.
// Writers only add to two counters. A few seconds later a background queue
// counts the files and, over the limit, removes the least recently used ones.
// A hit refreshes the file time (at most once a day), and an entry of an older
// format is never hit again, so old formats leave first.
// Without a lock between processes the limit can be passed for a short while.
// Two processes that clean up together choose the same oldest files.
#pragma once
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace nm::cache_io {
struct FolderLimits {
    size_t files = 16384, bytes = 128u << 20;
    uint64_t delayNs = 5 * NSEC_PER_SEC, repeatNs = 600 * NSEC_PER_SEC;
};

class Folder {
    enum class Kind { Other, Entry, Temporary };
    static bool isHex(const char *s, size_t n) { return strspn(s, "0123456789abcdef") >= n; }
    // Only names that our two cache formats produce. Anything else is left alone.
    static Kind kindOf(const char *name, unsigned depth) {
        const size_t n = strlen(name);
        if (depth == 0) { // functions<number>.data[.tmp]
            if (strncmp(name, "functions", 9)) return Kind::Other;
            const char *rest = name + 9 + strspn(name + 9, "0123456789");
            if (rest == name + 9) return Kind::Other;
            return !strcmp(rest, ".data") ? Kind::Entry : !strcmp(rest, ".data.tmp") ? Kind::Temporary : Kind::Other;
        }
        if (depth != 2) return Kind::Other;
        if (n == 70 && isHex(name, 64) && (!strcmp(name + 64, ".nmir3") || !strcmp(name + 64, ".nmpso"))) return Kind::Entry;
        if (n > 21 && name[0] == '.' && isHex(name + 1, 16) && name[17] == '.' && !strcmp(name + n - 4, ".tmp")) return Kind::Temporary;
        return Kind::Other;
    }
    // Does not follow links. False: the folder could not be read completely.
    template <class F> static bool walk(int fd, unsigned depth, const std::string &prefix, F &&visit) {
        if (fd < 0) return false;
        DIR *d = fdopendir(fd);
        if (!d) { close(fd); return false; }
        bool ok = true;
        for (;;) {
            errno = 0;
            const dirent *e = readdir(d);
            if (!e) { ok = ok && !errno; break; }
            const char *name = e->d_name;
            struct stat st{};
            if (depth < 2 && strlen(name) == 2 && isHex(name, 2)) {
                const int sub = openat(dirfd(d), name, Flags);
                if (sub >= 0) ok = walk(sub, depth + 1, prefix + name + "/", visit) && ok;
                else if (errno != ENOENT && errno != ENOTDIR && errno != ELOOP) ok = false;
            } else if (const Kind kind = kindOf(name, depth); kind != Kind::Other) {
                if (!fstatat(dirfd(d), name, &st, AT_SYMLINK_NOFOLLOW)) {
                    if (S_ISREG(st.st_mode)) visit(prefix, name, kind, st);
                } else if (errno != ENOENT) ok = false; // another process may remove it meanwhile
            }
        }
        closedir(d);
        return ok;
    }
    static constexpr int Flags = O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW;
    static uint64_t now() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
    static dispatch_queue_t queue() {
        static dispatch_queue_t q = dispatch_queue_create("org.unixnu.nativemetal.cache-limit",
            dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_BACKGROUND, 0));
        return q;
    }

    const std::string path;
    const FolderLimits limit;
    std::atomic<size_t> newFiles{0}, newBytes{0}; // since the last check that went well
    std::atomic<bool> stuck{false}, waiting{false};
    std::atomic<uint64_t> next{0};

    bool manyNew() const { return newFiles.load() >= limit.files / 8 || newBytes.load() >= limit.bytes / 8; }
    void schedule(bool soon) {
        if ((!soon && now() < next.load()) || waiting.exchange(true)) return;
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, soon ? 0 : int64_t(limit.delayNs)), queue(), ^{ check(); waiting.store(false); });
    }

public:
    struct Result { bool readable = false; size_t files = 0, bytes = 0, removed = 0; };
    static inline std::atomic<uint64_t> checks{0}, evicted{0};

    explicit Folder(std::string dir, FolderLimits l = {}) : path(std::move(dir)), limit(l) {}
    // Folders are never freed: a check may still be waiting.
    static Folder &at(const std::string &dir) {
        static auto *mu = new std::mutex;
        static auto *all = new std::vector<Folder *>;
        std::lock_guard<std::mutex> g(*mu);
        for (Folder *f : *all) if (f->path == dir) return *f;
        all->push_back(new Folder(dir));
        return *all->back();
    }
    // Any thread. If the folder can't be read or cleaned, one process may still
    // add an eighth of the limit; after that only a later successful check helps.
    bool mayWrite() {
        if (!stuck.load() || !manyNew()) return true;
        schedule(false);
        return false;
    }
    void wrote(size_t bytes) {
        newFiles.fetch_add(1); newBytes.fetch_add(bytes);
        schedule(!stuck.load() && manyNew());
    }
    Result check() {
        Result r;
        const size_t files = newFiles.load(), bytes = newBytes.load();
        const time_t clock = time(nullptr);
        r.readable = walk(open(path.c_str(), Flags), 0, "", [&](const std::string &, const char *, Kind kind, const struct stat &st) {
            if (kind == Kind::Entry) { ++r.files; r.bytes += size_t(st.st_size); }
        });
        if (r.files > limit.files || r.bytes > limit.bytes) {
            struct Item { int64_t used; size_t bytes; bool counted; std::string name; };
            std::vector<Item> items;
            (void)walk(open(path.c_str(), Flags), 0, "", [&](const std::string &prefix, const char *name, Kind kind, const struct stat &st) {
                const int64_t used = int64_t(st.st_mtimespec.tv_sec) * int64_t(NSEC_PER_SEC) + st.st_mtimespec.tv_nsec;
                if (kind == Kind::Entry) items.push_back({used, size_t(st.st_size), true, prefix + name});
                else if (clock - st.st_mtime > 3600) items.push_back({INT64_MIN, 0, false, prefix + name}); // left by a crash
            });
            std::sort(items.begin(), items.end(), [](const Item &a, const Item &b) { return a.used != b.used ? a.used < b.used : a.name < b.name; });
            // Leave room, so that the next clean-up is not due at once.
            const size_t keepFiles = limit.files / 4 * 3, keepBytes = limit.bytes / 4 * 3;
            for (const Item &i : items) {
                if (i.counted && r.files <= keepFiles && r.bytes <= keepBytes) break;
                if (unlink((path + "/" + i.name).c_str()) && errno != ENOENT) continue;
                if (!i.counted) continue;
                --r.files; r.bytes -= std::min(r.bytes, i.bytes); ++r.removed;
            }
            evicted.fetch_add(r.removed, std::memory_order_relaxed);
        }
        checks.fetch_add(1, std::memory_order_relaxed);
        const bool good = r.readable && r.files <= limit.files && r.bytes <= limit.bytes;
        if (good) { newFiles.fetch_sub(files); newBytes.fetch_sub(bytes); }
        stuck.store(!good);
        next.store(now() + limit.repeatNs);
        return r;
    }
};
} // namespace nm::cache_io
