// SPDX-License-Identifier: BSD-2-Clause-Patent
// Indirect command buffers: the parts that need no Metal. Laying one out, finding a command in it, checking a range that a
// shader wrote, and finding the buffer behind a GPU address. The memory itself is described in native_metal/icb_layout.h.
// Pure functions, shared by the front end and its host test.
#ifndef NM_ICB_H
#define NM_ICB_H

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#include "native_metal/icb_layout.h"

static constexpr uint64_t kNmIcbMaxCommands = 16384u;  // NMIndirectCommands.inc
static constexpr uint64_t kNmIcbMaxBytes = 1u << 30;

// Header for `commands` commands with room for so many buffers each. False: too many of something.
static inline bool nm_icb_make_header(uint64_t commands, uint64_t vertexOrKernelSlots, uint64_t fragmentSlots,
                                      uint64_t threadgroupSlots, NmIcbHeader *out, uint64_t *outBytes) {
    if (commands == 0 || commands > kNmIcbMaxCommands || vertexOrKernelSlots > NM_ICB_MAX_BUFFER_SLOTS ||
        fragmentSlots > NM_ICB_MAX_BUFFER_SLOTS || threadgroupSlots > NM_ICB_MAX_BUFFER_SLOTS)
        return false;
    NmIcbHeader h{};
    h.magic = NM_ICB_MAGIC;
    h.command_count = (uint32_t)commands;
    h.vertex_slots = (uint32_t)vertexOrKernelSlots;
    h.fragment_slots = (uint32_t)fragmentSlots;
    h.threadgroup_slots = (uint32_t)threadgroupSlots;
    h.fragment_offset = (uint32_t)(sizeof(NmIcbCommand) + sizeof(NmIcbBinding) * vertexOrKernelSlots);
    h.threadgroup_offset = (uint32_t)(h.fragment_offset + sizeof(NmIcbBinding) * fragmentSlots);
    h.stride = (h.threadgroup_offset + 4u * h.threadgroup_slots + 15u) & ~15u;
    const uint64_t bytes = sizeof(NmIcbHeader) + commands * h.stride;
    if (bytes > kNmIcbMaxBytes) return false;
    *out = h;
    *outBytes = bytes;
    return true;
}

static inline uint64_t nm_icb_command_offset(const NmIcbHeader &h, uint64_t index) {
    return sizeof(NmIcbHeader) + index * h.stride;
}

// Check against the trusted CPU descriptor; never trust stride or a count from GPU memory.
static inline bool nm_icb_valid_header(const void *memory, uint64_t available, const NmIcbHeader &expected) {
    const uint64_t need = nm_icb_command_offset(expected, expected.command_count);
    return memory && available >= need && std::memcmp(memory, &expected, sizeof(expected)) == 0;
}

static inline bool nm_icb_valid_range(uint64_t location, uint64_t length, uint32_t count) {
    return location <= count && length <= count - location;
}

// One command in memory. The caller has checked the index.
struct NmIcbView {
    uint8_t *base;
    const NmIcbHeader *h;
    NmIcbCommand *command() const { return (NmIcbCommand *)base; }
    NmIcbBinding *vertex(uint32_t slot) const { return (NmIcbBinding *)(base + sizeof(NmIcbCommand)) + slot; }
    NmIcbBinding *fragment(uint32_t slot) const { return (NmIcbBinding *)(base + h->fragment_offset) + slot; }
    uint32_t *threadgroupLength(uint32_t slot) const { return (uint32_t *)(base + h->threadgroup_offset) + slot; }
};
static inline NmIcbView nm_icb_view(void *memory, const NmIcbHeader &h, uint64_t index) {
    return {(uint8_t *)memory + nm_icb_command_offset(h, index), &h};
}

// Which buffer a GPU address belongs to. Buffers may overlap (aliased heaps, a buffer over a texture's memory); then the one
// that reaches furthest behind the address is taken, so that nothing a shader could read is cut off.
struct NmVaRange {
    uint64_t start, bytes;
    uint32_t id;
};
class NmVaIndex {
public:
    void assign(std::vector<NmVaRange> &&ranges) {
        ranges.erase(
            std::remove_if(ranges.begin(), ranges.end(),
                           [](const NmVaRange &r) { return !r.start || !r.bytes || r.bytes > UINT64_MAX - r.start; }),
            ranges.end());
        r_ = std::move(ranges);
        std::sort(r_.begin(), r_.end(), [](const NmVaRange &a, const NmVaRange &b) { return a.start < b.start; });
        reach_.resize(r_.size());
        uint64_t reach = 0;
        for (size_t i = 0; i < r_.size(); ++i) reach_[i] = reach = std::max(reach, r_[i].start + r_[i].bytes);
    }
    const NmVaRange *find(uint64_t address, uint64_t bytes = 1) const {
        if (!bytes || bytes > UINT64_MAX - address) return nullptr;
        const auto after =
            std::upper_bound(r_.begin(), r_.end(), address, [](uint64_t a, const NmVaRange &b) { return a < b.start; });
        const NmVaRange *best = nullptr;
        for (size_t i = (size_t)(after - r_.begin()); i-- > 0 && reach_[i] > address;) {
            const uint64_t end = r_[i].start + r_[i].bytes;
            if (end >= address + bytes && (!best || end > best->start + best->bytes)) best = &r_[i];
        }
        return best;
    }

private:
    std::vector<NmVaRange> r_;
    std::vector<uint64_t> reach_;  // the furthest end of this range and all before it
};

#endif  // NM_ICB_H
