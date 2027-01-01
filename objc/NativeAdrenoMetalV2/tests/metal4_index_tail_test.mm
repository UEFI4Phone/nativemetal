// SPDX-License-Identifier: BSD-2-Clause-Patent
#import <Metal/Metal.h>
#include "NativeMetalV2FFI.h"
#include "native_metal/command_batch.h"
#include <vector>
extern "C" NmV2Device *nm_v2_host_test_raw_device(id<MTLDevice>);
extern "C" int32_t nm_v2_host_test_copy_last_frozen_batch(NmV2Device *, uint8_t *, size_t, size_t *, uint64_t *);
#define CHECK_SLICE 2
#define INDIRECT_DRAW 1
#include "metal4_scene_test.mm"
