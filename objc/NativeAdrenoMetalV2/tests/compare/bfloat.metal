// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <metal_stdlib>
using namespace metal;

// Every kernel here gets one uint4 for each thread (see nmv2_compare_input) and writes one uint4.
#define KERNEL(name, value) \
    kernel void name(device const uint4 *in [[buffer(0)]], device uint4 *out [[buffer(1)]], uint i [[thread_position_in_grid]]) { \
        const uint4 x = in[i]; \
        out[i] = value; \
    }

KERNEL(bfloat_from_int, uint4(as_type<ushort4>(bfloat4(int4(x)))))
KERNEL(bfloat_from_uint, uint4(as_type<ushort4>(bfloat4(x))))
KERNEL(bfloat_from_short, uint4(as_type<ushort4>(bfloat4(short4(x)))))
KERNEL(bfloat_from_uchar, uint4(as_type<ushort4>(bfloat4(uchar4(x)))))
KERNEL(bfloat_from_float, uint4(as_type<ushort4>(bfloat4(float4(int4(x)) * 0.37f))))
KERNEL(float_from_bfloat, as_type<uint4>(float4(as_type<bfloat4>(ushort4(x & 0x7f7fu)))))
KERNEL(int_from_bfloat, uint4(int4(bfloat4(int4(x) >> 8))))
KERNEL(bfloat3_and_2, uint4(uint3(as_type<ushort3>(bfloat3(x.xyz))).xy, uint2(as_type<ushort2>(bfloat2(int2(x.zw))))))
