// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adapted from UniXNU/NativeMetal #152 (Kerfand, a8456bee).
// Per-process LRU, keyed by the *same* 256-bit semantic key as the disk cache.
// R41: include reflection in the charge, never retain debug output, and pin
// immutable values only while cloning/writing; do not serialize malloc on hits.
#pragma once
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include "../../cpp/air-to-nir/include/air_to_nir/air_cache_cabi.h"

namespace nm::air_lru {
struct Counters {
    std::atomic<uint64_t> ram{0}, disk{0}, seed{0}, coalesced{0}, evicted{0};
    std::atomic<uint64_t> calls{0}, elapsedNs{0}, errors{0};
};
inline Counters stats;
inline bool enabled() {
    static const bool on = [] {
        const char *v = std::getenv("NATIVE_METAL_DISABLE_AIR_LRU");
        return !(v && v[0] == '1');
    }();
    return on;
}
struct Value {
    NmAirCompiledShader shader{};
    size_t bytes = 0;
    Value() = default;
    Value(const Value &) = delete;
    ~Value() { nm_air_shader_free(&shader); }
};
using Pinned = std::shared_ptr<const Value>;
inline constexpr size_t MaxBytes = 16u << 20;
inline constexpr size_t MaxEntries = 512;
inline size_t charge(const NmAirCompiledShader &s) {
    // Limit binary bytes as #152 does, plus a hard cap on total cloned
    // payload. Container overhead is separately bounded by MaxEntries.
    if (!s.ir3_bytes || !s.ir3_byte_count || s.ir3_byte_count > (2u << 20) ||
        s.error_detail_utf8 || s.disasm_utf8 || s.nir_utf8) return 0;
    size_t n = sizeof(Value) + s.ir3_byte_count;
    auto add = [&](const auto *ptr, size_t count) {
        if ((count && !ptr) || count > (MaxBytes - n)/sizeof(*ptr)) return false;
        n += count*sizeof(*ptr);
        return true;
    };
    const auto &r = s.reflection;
    if (!add(r.bindings, r.binding_count) || !add(r.inputs, r.input_count) ||
        !add(r.outputs, r.output_count) || !add(r.func_constants, r.func_constant_count) ||
        !add(r.ubo_ranges, r.ubo_range_count) || !add(r.inline_samplers, r.inline_sampler_count) ||
        !add(r.imm_words, r.imm_word_count)) return 0;
    return n;
}
inline Pinned clone(const NmAirCompiledShader &s) {
    const size_t bytes = charge(s);
    if (!bytes) return {};
    auto value = std::make_shared<Value>();
    if (nm_air_shader_clone(&s, &value->shader) != NM_AIR_OK) return {};
    value->bytes = bytes;
    return value;
}
class Cache {
    using Key = std::array<uint8_t, NM_AIR_CACHE_KEY_BYTES>;
    struct Hash {
        size_t operator()(const Key &key) const noexcept {
            size_t h;
            std::memcpy(&h, key.data(), sizeof(h));
            return h;
        }
    };
    struct Entry { Key key; Pinned value; };
    std::mutex mu;
    std::list<Entry> lru;
    std::unordered_map<Key, std::list<Entry>::iterator, Hash> index;
    size_t bytes = 0;
    const size_t maxEntries, maxBytes;
    static Key keyOf(const NmAirCacheKey &ck) {
        Key k;
        std::memcpy(k.data(), ck.bytes, k.size());
        return k;
    }
public:
    explicit Cache(size_t entries=MaxEntries, size_t limit=MaxBytes)
        : maxEntries(entries), maxBytes(limit) {}
    size_t charged() { std::lock_guard<std::mutex> g(mu); return bytes; }
    size_t size() { std::lock_guard<std::mutex> g(mu); return index.size(); }
    bool lookup(const NmAirCacheKey &ck, NmAirCompiledShader *out) {
        if (!out) return false;
        Pinned hit;
        {
            std::lock_guard<std::mutex> g(mu);
            auto it = index.find(keyOf(ck));
            if (it == index.end()) return false;
            lru.splice(lru.begin(), lru, it->second);
            hit = it->second->value;
        }
        if (nm_air_shader_clone(&hit->shader, out) != NM_AIR_OK) return false;
        stats.ram.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }
    void store(const NmAirCacheKey &ck, const Pinned &value) {
        if (!value || value->bytes > maxBytes || !maxEntries) return;
        Key key = keyOf(ck);
        std::list<Entry> drop;
        std::lock_guard<std::mutex> g(mu);
        auto it = index.find(key);
        if (it != index.end()) {
            bytes -= it->second->value->bytes;
            drop.splice(drop.begin(), lru, it->second);
            index.erase(it);
        }
        while (!lru.empty() && (lru.size() >= maxEntries || value->bytes > maxBytes - bytes)) {
            auto back = std::prev(lru.end());
            bytes -= back->value->bytes;
            index.erase(back->key);
            drop.splice(drop.begin(), lru, back);
            stats.evicted.fetch_add(1u, std::memory_order_relaxed);
        }
        lru.push_front(Entry{key, value});
        index.emplace(key, lru.begin());
        bytes += value->bytes;
    }
    void clear() {
        std::list<Entry> drop;
        std::lock_guard<std::mutex> g(mu);
        bytes = 0;
        index.clear();
        drop.swap(lru);
    }
};
inline Cache &cache() {
    static auto *c = new Cache();
    return *c;
}
} // namespace nm::air_lru
