// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <cstdlib>
// Exact process-local opt-in. Never change a backend during a process lifetime.
namespace nm_features {
inline bool opt(const char *name) {
    const char *p = std::getenv(name);
    return p && p[0] == '1' && !p[1];
}
inline bool icb() {
    static const bool value = opt("NM_INDIRECT_COMMANDS");
    return value;
}
inline bool mesh() {
    static const bool value = opt("NM_MESH_SHADERS");
    return value;
}
inline bool metal4() {
    static const bool value = opt("NM_METAL4");
    return value;
}
}  // namespace nm_features
