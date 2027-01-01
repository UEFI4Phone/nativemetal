// SPDX-License-Identifier: BSD-2-Clause-Patent
// Run the same #169 fixture against Apple's independent MPSGraph API.
// This does not route Core ML through the driver or claim native MIL support.
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
static void referenceCheck(const float *a, const float *b, const float *actual);
#define NM_TEST_MPS_REFERENCE 1
#include "metal4_ml_test.mm"
static void referenceCheck(const float *a, const float *b, const float *actual) {
    auto d = MTLCreateSystemDefaultDevice();
    assert(d);
    auto device = [MPSGraphDevice deviceWithMTLDevice:d];
    assert(device);
    auto graph = [MPSGraph new];
    auto x = [graph placeholderWithShape:@[ @3, @4 ] dataType:MPSDataTypeFloat32 name:@"a"];
    auto y = [graph placeholderWithShape:@[ @4, @2 ] dataType:MPSDataTypeFloat32 name:@"b"];
    auto z = [graph matrixMultiplicationWithPrimaryTensor:x secondaryTensor:y name:@"product"];
    auto data = [&](MPSGraphTensor *v, const float *base, size_t length) {
        return [[MPSGraphTensorData alloc] initWithDevice:device
                                                     data:[NSData dataWithBytes:base length:length * sizeof(float)]
                                                    shape:v.shape
                                                 dataType:MPSDataTypeFloat32];
    };
    auto out = [graph runWithFeeds:@{x : data(x, a, 12), y : data(y, b, 8)} targetTensors:@[ z ] targetOperations:nil];
    assert((out[z] && [out[z].shape isEqual:@[ @3, @2 ]]));
    float values[6] = {};
    [[out[z] mpsndarray] readBytes:values strideBytes:nil];
    for (unsigned i = 0; i < 6; ++i) assert(fabsf(values[i] - actual[i]) < 1e-5f);
    printf("PASS: ordered NMV2 CPU matmul vs Apple MPSGraph (%s) 6/6 values\n", d.name.UTF8String);
}
