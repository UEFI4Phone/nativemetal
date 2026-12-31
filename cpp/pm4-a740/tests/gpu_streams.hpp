// SPDX-License-Identifier: BSD-2-Clause-Patent
// Shows which GPUs a change touches. Every batch that the tests emit is kept and, at the end, emitted once more for
// each GPU of schema/gpus.json. gpu-streams.txt holds one hash of the commands per GPU and test, as they are on `main`.
//
// A pull request for one GPU changes the lines of that GPU only. When the change is meant, write the file again with
//   python3 tools/run_cpp_tests.py --update-streams
#pragma once

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "native_metal/gpus.h"
#include "pm4_a740/pm4_a740_cabi.h"

namespace gpu_streams {

struct Batch {
    std::string test;
    std::vector<uint8_t> bytes;
    uint64_t generation;
    NmPm4EmitConfig config;
};

struct Total {
    uint32_t batches = 0;
    uint32_t refused = 0;
    uint64_t hash = 0xcbf29ce484222325ull;  // FNV-1a

    void add(const uint32_t *words, uint32_t count) {
        for (uint32_t i = 0; i < count; ++i) hash = (hash ^ words[i]) * 0x100000001b3ull;
    }
};

inline std::vector<Batch> &batches() {
    static std::vector<Batch> kept;
    return kept;
}

// Stands in for nm_pm4_a740_emit_batch in the tests.
inline NmEmitStatus emit(const char *test, const uint8_t *batch, size_t size, uint64_t generation,
                         const NmPm4EmitConfig *config, NmPm4SegmentedResult *result) {
    // The tracker belongs to the test and remembers its earlier passes; such a batch cannot be repeated later.
    if (batch && !(config && config->lrz_tracker)) {
        batches().push_back({test, {batch, batch + size}, generation, config ? *config : NmPm4EmitConfig{}});
    }
    return nm_pm4_a740_emit_batch(batch, size, generation, config, result);
}

// Called at the end of main. Does nothing unless GPU_STREAMS_OUT names a file.
inline void write() {
    const char *path = std::getenv("GPU_STREAMS_OUT");
    if (!path) return;
    std::map<std::pair<std::string, std::string>, Total> totals;
    for (const NmGpuInfo &gpu : NM_GPUS) {
        for (Batch &batch : batches()) {
            batch.config.chip_id = gpu.chip_id;
            NmPm4SegmentedResult commands{};
            Total &total = totals[{gpu.name, batch.test}];
            ++total.batches;
            if (nm_pm4_a740_emit_batch(batch.bytes.data(), batch.bytes.size(), batch.generation, &batch.config,
                                       &commands) != NM_EMIT_OK) {
                ++total.refused;
                continue;
            }
            total.add(commands.words, commands.word_count);
            total.add(commands.ib2_words, commands.ib2_word_count);
            nm_pm4_a740_result_free(&commands);
        }
    }
    std::FILE *file = std::fopen(path, "w");
    if (!file) {
        std::perror(path);
        std::exit(1);
    }
    std::fprintf(file, "# GPU, test, batches, refused, hash of the commands. Written by tools/run_cpp_tests.py.\n");
    for (const auto &[key, total] : totals) {
        std::fprintf(file, "%s %s %u %u %016" PRIx64 "\n", key.first.c_str(), key.second.c_str(), total.batches,
                     total.refused, total.hash);
    }
    std::fclose(file);
}

}  // namespace gpu_streams

// The tests below call the emitter by its own name. Calls inside a lambda are counted under "operator()".
#define nm_pm4_a740_emit_batch(...) gpu_streams::emit(__func__, __VA_ARGS__)
