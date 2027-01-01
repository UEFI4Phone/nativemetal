// Copyright (c) 2026, UniXNU contributors. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adapted from DinnerABC #169 8c22e5834a7dfeba2d8d31b69ead5f2182fb3ea0
#import <Metal/Metal.h>
#include <cassert>
#include <cstring>
#include <cstdio>
#include <cmath>
#ifdef NDEBUG
#error Tests require assertions
#endif
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
@protocol NM4MLFeedback
- (void)nm4_commit:(const id<MTL4CommandBuffer> *)buffers count:(NSUInteger)n completion:(void (^)(NSError *))done;
@end
static void test_metal4_ml_pipeline_and_encoder_e2e(id<MTLDevice> dev) {
    NSFileManager *fm = [NSFileManager defaultManager];
    NSString *tmpRoot = [NSTemporaryDirectory()
        stringByAppendingPathComponent:[NSString stringWithFormat:@"nmv2-ml-pkg-%u.mtlpackage", arc4random()]];
    NSString *mpsDir = [tmpRoot stringByAppendingPathComponent:@"library.mpsgraphpackage"];
    NSError *err = nil;
    assert([fm createDirectoryAtPath:mpsDir withIntermediateDirectories:YES attributes:nil error:&err]);

    NSString *manifestJson = @"{\"mtlpackage\":{\"version\":{\"major\":1,\"minor\":0,\"patch\":0},\"pkgtype\":"
                             @"\"MLLibrary\",\"content\":{\"mpspkgname\":\"library.mpsgraphpackage\"}}}";
    assert([manifestJson writeToFile:[tmpRoot stringByAppendingPathComponent:@"manifest.json"]
                          atomically:YES
                            encoding:NSUTF8StringEncoding
                               error:&err]);
    NSString *plist = @"<?xml version=\"1.0\" encoding=\"UTF-8\"?><plist version=\"1.0\"><dict><key>Package "
                      @"Version</key><dict><key>6.0.10</key><dict><key>Original</key><string>model_0.mpsgraph</"
                      @"string></dict></dict></dict></plist>";
    assert([plist writeToFile:[mpsDir stringByAppendingPathComponent:@"manifest.plist"]
                   atomically:YES
                     encoding:NSUTF8StringEncoding
                        error:&err]);
    NSString *mpsBody =
        @"MLIR20.0.0git mps builtin module func matmul return mps.arg0 inputA mps.arg1 inputB mps.output0 output main";
    for (NSString *invalid in @[
             @"func matmul matmul return", @"func matmul add return", @"nmv2_chain_f32 add",
             @"nmv2_chain_f32 nope emit", @"nmv2_f32 matmul add", @"nmv2_f32 mystery", @"func my_address return",
             @"func matmul_bias return"
         ]) {
        assert([invalid writeToFile:[mpsDir stringByAppendingPathComponent:@"model_0.mpsgraph"]
                         atomically:YES
                           encoding:NSUTF8StringEncoding
                              error:&err]);
        NSError *bad = nil;
        assert(![dev newLibraryWithURL:[NSURL fileURLWithPath:tmpRoot] error:&bad] && bad);
    }
    assert([mpsBody writeToFile:[mpsDir stringByAppendingPathComponent:@"model_0.mpsgraph"]
                     atomically:YES
                       encoding:NSUTF8StringEncoding
                          error:&err]);

    id<MTLLibrary> mlLib = [dev newLibraryWithURL:[NSURL fileURLWithPath:tmpRoot] error:&err];
    assert(mlLib != nil && err == nil);
    MTLFunctionReflection *fRefl = [mlLib reflectionForFunctionWithName:@"main"];
    assert(fRefl != nil && fRefl.bindings.count == 3u);

    MTL4LibraryFunctionDescriptor *lfd = [MTL4LibraryFunctionDescriptor new];
    lfd.library = mlLib;
    lfd.name = @"main";

    MTL4MachineLearningPipelineDescriptor *mlDesc = [MTL4MachineLearningPipelineDescriptor new];
    mlDesc.machineLearningFunctionDescriptor = lfd;
    NSInteger dimsA[2] = {4, 3};  // K=4 cols, M=3 rows
    NSInteger dimsB[2] = {2, 4};  // N=2 cols, K=4 rows
    [mlDesc setInputDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:dimsA] atBufferIndex:0];
    [mlDesc setInputDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:dimsB] atBufferIndex:1];

    id<MTL4Compiler> comp = [dev newCompilerWithDescriptor:[MTL4CompilerDescriptor new] error:&err];
    assert(comp != nil && err == nil);
    id<MTL4MachineLearningPipelineState> pso = [comp newMachineLearningPipelineStateWithDescriptor:mlDesc error:&err];
    assert(pso != nil && err == nil);
    assert(pso.intermediatesHeapSize >= 4096u);
    assert(pso.reflection != nil && pso.reflection.bindings.count == 3u);

    id<MTLTensorBinding> outB = (id<MTLTensorBinding>)pso.reflection.bindings[2];
    assert(outB.type == MTLBindingTypeTensor && [outB.name isEqualToString:@"output"]);
    assert([outB.dimensions extentAtDimensionIndex:0] == 2 && [outB.dimensions extentAtDimensionIndex:1] == 3);

    // Mismatched inner dimension must fail cleanly
    NSInteger badB[2] = {2, 5};
    [mlDesc setInputDimensions:[[MTLTensorExtents alloc] initWithRank:2 values:badB] atBufferIndex:1];
    err = nil;
    assert([comp newMachineLearningPipelineStateWithDescriptor:mlDesc error:&err] == nil && err != nil);

    // Allocate tensors and run matrix multiply: A(3x4) * B(4x2) = Y(3x2)
    MTLTensorDescriptor *td = [MTLTensorDescriptor new];
    td.dataType = MTLTensorDataTypeFloat32;
    td.usage = MTLTensorUsageMachineLearning;
    td.resourceOptions = MTLResourceStorageModeShared;

    err = nil;
    td.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:dimsA];
    id<MTLTensor> tA = [dev newTensorWithDescriptor:td error:&err];
    id<MTLTensor> input = [dev newTensorWithDescriptor:td error:&err];
    td.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:dimsB];
    id<MTLTensor> tB = [dev newTensorWithDescriptor:td error:&err];
    NSInteger dimsY[2] = {2, 3};
    td.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:dimsY];
    id<MTLTensor> tY = [dev newTensorWithDescriptor:td error:&err];
    id<MTLTensor> result = [dev newTensorWithDescriptor:td error:&err];
    assert(input && result && tA && tB && tY);

    const float matA[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const float matB[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    NSInteger orig0[2] = {0, 0}, strA[2] = {1, 4}, strB[2] = {1, 2}, strY[2] = {1, 2};
    MTLTensorExtents *eOrig0 = [[MTLTensorExtents alloc] initWithRank:2 values:orig0];
    [tA replaceSliceOrigin:eOrig0
           sliceDimensions:tA.dimensions
                 withBytes:matA
                   strides:[[MTLTensorExtents alloc] initWithRank:2 values:strA]];
    // The host backend records GPU copies without executing PM4. Exercise
    // CPU ML numerics and binding snapshots here, GPU copies on hardware.
    [input replaceSliceOrigin:eOrig0
              sliceDimensions:input.dimensions
                    withBytes:matA
                      strides:[[MTLTensorExtents alloc] initWithRank:2 values:strA]];
    [tB replaceSliceOrigin:eOrig0
           sliceDimensions:tB.dimensions
                 withBytes:matB
                   strides:[[MTLTensorExtents alloc] initWithRank:2 values:strB]];

    MTL4ArgumentTableDescriptor *atd = [MTL4ArgumentTableDescriptor new];
    atd.maxBufferBindCount = 4u;
    id<MTL4ArgumentTable> at = [dev newArgumentTableWithDescriptor:atd error:&err];
    [at setResource:input.gpuResourceID atBufferIndex:0];
    [at setResource:tB.gpuResourceID atBufferIndex:1];
    [at setResource:tY.gpuResourceID atBufferIndex:2];

    MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
    hd.size = pso.intermediatesHeapSize;
    hd.storageMode = MTLStorageModePrivate;
    id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];
    assert(heap);

    id<MTL4CommandQueue> q4 = [dev newMTL4CommandQueue];
    id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
    id<MTL4CommandBuffer> cb4 = [dev newCommandBuffer];
    [cb4 beginCommandBufferWithAllocator:alloc];
    id<MTL4ComputeCommandEncoder> pre = [cb4 computeCommandEncoder];
    auto marker = [dev newBufferWithLength:8192 options:MTLResourceStorageModeShared];
    [pre fillBuffer:marker range:NSMakeRange(0, 8192) value:1];
    [pre copyFromTensor:tA
                 sourceOrigin:eOrig0
             sourceDimensions:tA.dimensions
                     toTensor:input
            destinationOrigin:eOrig0
        destinationDimensions:input.dimensions];
    [pre endEncoding];
    id<MTL4MachineLearningCommandEncoder> mlEnc = [cb4 machineLearningCommandEncoder];
    assert(mlEnc != nil);
    [mlEnc setPipelineState:pso];
    [mlEnc setArgumentTable:at];
    [mlEnc dispatchNetworkWithIntermediatesHeap:heap];
    [mlEnc endEncoding];
    [at setResource:tY.gpuResourceID atBufferIndex:0];  // The recorded dispatch owns its bindings.
    id<MTL4ComputeCommandEncoder> post = [cb4 computeCommandEncoder];
    [post fillBuffer:marker range:NSMakeRange(0, 8192) value:2];
    [post copyFromTensor:tY
                 sourceOrigin:eOrig0
             sourceDimensions:tY.dimensions
                     toTensor:result
            destinationOrigin:eOrig0
        destinationDimensions:result.dimensions];
    [post endEncoding];

    // Compile a second package and feed it the first dispatch output on the
    // same command buffer. Do not pass an output buffer through the host.
    auto model = [mpsDir stringByAppendingPathComponent:@"model_0.mpsgraph"];
    NSString *chain = @"nmv2_chain_f32 add emit relu emit";
    err = nil;
    assert([chain writeToFile:model atomically:YES encoding:NSUTF8StringEncoding error:&err]);
    id<MTLLibrary> clib = [dev newLibraryWithURL:[NSURL fileURLWithPath:tmpRoot] error:&err];
    assert(clib && !err);
    lfd.library = clib;
    auto chainDesc = [MTL4MachineLearningPipelineDescriptor new];
    chainDesc.machineLearningFunctionDescriptor = lfd;
    for (int i = 0; i < 2; ++i) [chainDesc setInputDimensions:tY.dimensions atBufferIndex:i];
    __block id<MTL4MachineLearningPipelineState> chainPSO = nil;
    __block unsigned count = 0;
    auto task = [comp
        newMachineLearningPipelineStateWithDescriptor:chainDesc
                                    completionHandler:^(id<MTL4MachineLearningPipelineState> value, NSError *why) {
                                        assert(value && !why);
                                        chainPSO = value;
                                        ++count;
                                    }];
    [chainDesc reset];
    [task waitUntilCompleted];
    assert(task.compiler == comp && task.status == MTL4CompilerTaskStatusFinished && count == 1 &&
           chainPSO.reflection.bindings.count == 4);
    auto failTask = [comp
        newMachineLearningPipelineStateWithDescriptor:chainDesc
                                    completionHandler:^(id<MTL4MachineLearningPipelineState> value, NSError *why) {
                                        assert(!value && why);
                                        ++count;
                                    }];
    [failTask waitUntilCompleted];
    assert(count == 2 && failTask.status == MTL4CompilerTaskStatusFinished);
    auto rhs = [dev newTensorWithDescriptor:td error:&err];
    auto relu = [dev newTensorWithDescriptor:td error:&err];
    assert(rhs && relu && !err);
    const float offsets[6] = {-51, 2, -100, -150, 0, 1};
    auto strides = [[MTLTensorExtents alloc] initWithRank:2 values:strY];
    [rhs replaceSliceOrigin:eOrig0 sliceDimensions:rhs.dimensions withBytes:offsets strides:strides];
    auto chainTable = [dev newArgumentTableWithDescriptor:atd error:&err];
    assert(chainTable && !err);
    [chainTable setResource:tY.gpuResourceID atBufferIndex:0];
    [chainTable setResource:rhs.gpuResourceID atBufferIndex:1];
    [chainTable setResource:result.gpuResourceID atBufferIndex:2];
    [chainTable setResource:relu.gpuResourceID atBufferIndex:3];
    auto hd2 = [MTLHeapDescriptor new];
    hd2.size = chainPSO.intermediatesHeapSize;
    hd2.storageMode = MTLStorageModePrivate;
    auto heap2 = [dev newHeapWithDescriptor:hd2];
    assert(heap2);
    // Incomplete, wrong-shape and overlapping dispatches poison only their own encoder.
    for (int bad = 0; bad < 3; ++bad) {
        @autoreleasepool {
            auto badCB = [dev newCommandBuffer];
            auto badAlloc = [dev newCommandAllocator];
            [badCB beginCommandBufferWithAllocator:badAlloc];
            auto enc = [badCB machineLearningCommandEncoder];
            [enc setPipelineState:chainPSO];
            auto partial = [dev newArgumentTableWithDescriptor:atd error:&err];
            [partial setResource:tY.gpuResourceID atBufferIndex:0];
            [partial setResource:rhs.gpuResourceID atBufferIndex:1];
            [partial setResource:result.gpuResourceID atBufferIndex:2];
            if (bad == 1) [partial setResource:tB.gpuResourceID atBufferIndex:3];
            if (bad == 2) [partial setResource:tY.gpuResourceID atBufferIndex:3];
            [enc setArgumentTable:partial];
            bool rejected = false;
            @try {
                [enc dispatchNetworkWithIntermediatesHeap:heap2];
            } @catch (NSException *ex) { rejected = [ex.name isEqual:NSInvalidArgumentException]; }
            assert(rejected);
            rejected = false;
            @try {
                [enc endEncoding];
            } @catch (NSException *ex) { rejected = [ex.name isEqual:NSInvalidArgumentException]; }
            assert(rejected);
        }
    }
    auto ml2 = [cb4 machineLearningCommandEncoder];
    [ml2 setPipelineState:chainPSO];
    [ml2 setArgumentTable:chainTable];
    [ml2 dispatchNetworkWithIntermediatesHeap:heap2];
    [ml2 endEncoding];
    [chainTable setResource:rhs.gpuResourceID atBufferIndex:0];
    // No dispatch may execute at encode time.
    const float sentinel[6] = {33, 33, 33, 33, 33, 33};
    [tY replaceSliceOrigin:eOrig0 sliceDimensions:tY.dimensions withBytes:sentinel strides:strides];
    [cb4 endCommandBuffer];

    auto sem = dispatch_semaphore_create(0);
#ifdef NM_TEST_ML_FIXTURE
    const bool requireFailure = getenv("NM_METAL4_NPU_ONLY") != nullptr;
#endif
    [(id<NM4MLFeedback>)q4 nm4_commit:&cb4
                                count:1
                           completion:^(NSError *e) {
#ifdef NM_TEST_ML_FIXTURE
                               if (requireFailure) {
                                   assert(e);
                                   dispatch_semaphore_signal(sem);
                                   return;
                               }
#endif
                               if (e) NSLog(@"dispatch failure %@", e);
                               assert(!e);
                               dispatch_semaphore_signal(sem);
                           }];
    assert(!dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)));
#ifdef NM_TEST_ML_FIXTURE
    if (requireFailure) return;
#endif
    float outY[6] = {0};
    [tY getBytes:outY
                strides:[[MTLTensorExtents alloc] initWithRank:2 values:strY]
        fromSliceOrigin:eOrig0
        sliceDimensions:tY.dimensions];
#if NM_TEST_MPS_REFERENCE
    referenceCheck(matA, matB, outY);
#endif
    // Expected: [50, 60; 114, 140; 178, 220]
    const float expected[6] = {50, 60, 114, 140, 178, 220};
    for (int i = 0; i < 6; ++i) { assert(fabsf(outY[i] - expected[i]) < 1e-3f); }

    float sums[6] = {}, clipped[6] = {};
    [result getBytes:sums strides:strides fromSliceOrigin:eOrig0 sliceDimensions:result.dimensions];
    [relu getBytes:clipped strides:strides fromSliceOrigin:eOrig0 sliceDimensions:relu.dimensions];
    for (unsigned i = 0; i < 6; ++i) {
        assert(sums[i] == expected[i] + offsets[i]);
        assert(clipped[i] == fmaxf(expected[i] + offsets[i], 0));
    }
    puts("PASS matrix -> fill -> add/emit/relu/emit: 18/18 floats; async success/error; alias/shape/missing binding "
         "rejection");
    printf("PASS: Metal 4 MLLibrary (.mtlpackage), MTL4MachineLearningPipelineState, and "
           "MTL4MachineLearningCommandEncoder E2E\n");
}

#ifndef NM_TEST_ML_FIXTURE
int main() {
    @autoreleasepool {
        auto d = nm_v2_create_host_test_device();
        assert(d);
        if (!getenv("NM_METAL4") || strcmp(getenv("NM_METAL4"), "1")) {
            assert(![d newMTL4CommandQueue]);
            puts("PASS ML frontend off");
            return 0;
        }
        test_metal4_ml_pipeline_and_encoder_e2e(d);
    }
}
#endif
