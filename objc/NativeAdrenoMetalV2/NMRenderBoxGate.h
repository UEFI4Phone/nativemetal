#pragma once
#include <string.h>

static inline bool nmRenderBoxWithholdsFamily(unsigned long family, const char *image) {
    return family >= 1003 && family < 2000 && image &&
           strstr(image, "/RenderBox.framework/") != nullptr;
}
