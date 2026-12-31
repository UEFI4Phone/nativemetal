// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
#include <cstring>
#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif
// Select the iPad capability contract in the host mock without redefining SDK macros.
#if (defined(TARGET_OS_IOS) && TARGET_OS_IOS) || (defined(NM_V2_HOST_TEST) && defined(NM_V2_TEST_IPAD_CAPS))
#define NM_BALDUR_IPAD_CAPS 1
#else
#define NM_BALDUR_IPAD_CAPS 0
#endif

// The GPU client table truncates names. Match the actual executable, never a prefix.
// Do not restrict poster extensions, MapKit in applications, or the compositor.
static inline bool nm_baldur_snapshot_client(const char *name) {
    return NM_BALDUR_IPAD_CAPS && name &&
        (std::strcmp(name, "PosterBoard") == 0 ||
         std::strcmp(name, "com.apple.MapKit.SnapshotService") == 0 ||
         std::strcmp(name, "MapKit.SnapshotService") == 0);
}

// Draws the Home Screen icons. It keeps its 1x samples, renders in SYSMEM like the desktop (its GMEM
// passes hung the A840 at boot) and takes no part in the A840 tests. It is not a desktop process otherwise.
static inline bool nm_baldur_icon_service(const char *p) {
    return NM_BALDUR_IPAD_CAPS && p && std::strcmp(p, "iconservicesagent") == 0;
}

// Apps that start on the fastest tiled route (NM_A840_ROUTE_LRZ). Only those that were measured on the tablet:
// the picture must be right and the frame rate higher. Genshin Impact: 14-16 -> 20-25 fps at the same clock.
// Minecraft was right but not faster, so it stays on the direct route. YuanShen is the same game's other edition.
static inline bool nm_baldur_tiled_app(const char *p) {
    return NM_BALDUR_IPAD_CAPS && p &&
           (std::strcmp(p, "GenshinImpact") == 0 || std::strcmp(p, "YuanShen") == 0);
}

// Same allow-list for render-mode selection and the optional heap layout.
static inline bool nm_baldur_desktop(const char *p) {
    return NM_BALDUR_IPAD_CAPS && p &&
           (std::strcmp(p, "backboardd") == 0 ||
            std::strcmp(p, "SpringBoard") == 0 ||
            std::strcmp(p, "PosterBoard") == 0 ||
            std::strcmp(p, "MercuryPosterExtension") == 0 ||
            std::strcmp(p, "MercuryPosterExtens") == 0);
}
