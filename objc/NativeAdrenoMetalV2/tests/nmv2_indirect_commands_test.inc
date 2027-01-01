// SPDX-License-Identifier: BSD-2-Clause-Patent
#if !defined(NM_V2_NO_AIR_COMPILER)
#include "native_metal/icb_layout.h"
#include "air_to_nir/feature_switches.hpp"
extern "C" unsigned nm_icb_test_draws(void);
extern "C" unsigned nm_icb_test_runs(void);
extern "C" unsigned nm_icb_test_submits(void);
extern "C" id nm_icb_test_store(id);
static void test_baldur_gpu_indirect_commands(id<MTLDevice> dev) {
    NSError *err = nil;
    NSString *dir = [@(__FILE__) stringByDeletingLastPathComponent];
    NSString *path = [dir stringByAppendingPathComponent:@"indirect_commands.metal"];
    NSString *source = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&err];
    assert(source);
    auto lib = r40m_library(dev, source);
    NSData *data = [(NSObject *)lib valueForKey:@"_metallibData"];
    NmAirCompiler *cc = nullptr;
    assert(data.length && nm_air_compiler_create(0x44050a01u, &cc) == NM_AIR_OK && cc);
    NmAirCompileRequest rq{};
    rq.metallib_bytes = (const uint8_t *)data.bytes;
    rq.metallib_size = data.length;
    rq.function_name = "encode";
    rq.flags = NM_AIR_FLAG_ALLOW_FP16 | NM_AIR_FLAG_BINDLESS | NM_AIR_FLAG_CAPTURE_NIR | NM_AIR_FLAG_TIER2_ARGBUF;
    for (bool enable : {false, true}) {
        if (enable) rq.flags |= NM_AIR_FLAG_INDIRECT_COMMANDS;
        NmAirCompiledShader sh{};
        const auto status = nm_air_compile(cc, &rq, &sh);
        fprintf(stderr, "ICB opt-in=%d status=%d IR3=%zu: %s\n", enable, status, (size_t)sh.ir3_byte_count,
                sh.error_detail_utf8 ?: "");
        assert(status == NM_AIR_ERR_UNSUPPORTED_INTRINSIC);  // mixed shader includes unsupported state writes
        nm_air_shader_free(&sh);
    }
    rq.function_name = "icb_render";
    NmAirCompiledShader draw{};
    auto drawStatus = nm_air_compile(cc, &rq, &draw);
    if (nm_features::icb()) {
        assert(drawStatus == NM_AIR_OK && draw.ir3_byte_count && draw.nir_utf8 &&
               strstr(draw.nir_utf8, "store_global"));
        unsigned grants = 0;
        for (uint32_t j = 0; j < draw.reflection.binding_count; ++j) {
            const auto &bind = draw.reflection.bindings[j];
            if (bind.desc_slot == 31 && bind.buffer_size == NM_ICB_GRANT_END &&
                bind.type_size == (1u << NM_ICB_OP_DRAW))
                ++grants;
        }
        assert(grants == 1);
        fprintf(stderr, "icb_render IR3=%zu grant UBO31 bytes=%u\n", draw.ir3_byte_count, NM_ICB_GRANT_END);
    } else {
        assert(drawStatus == NM_AIR_ERR_UNSUPPORTED_INTRINSIC);
    }
    nm_air_shader_free(&draw);
    nm_air_compiler_destroy(cc);
    if (nm_features::icb()) {
        auto d = [MTLIndirectCommandBufferDescriptor new];
        d.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
        d.inheritBuffers = d.inheritPipelineState = YES;
        auto queue = [dev newCommandQueue];
#define CHECK(x) assert(x)
#define NM_ICB_MOCK 1
#include "indirect_draws.inc"
#undef NM_ICB_MOCK
#undef CHECK
        auto work = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"work"] error:&err];
        auto output = [dev newBufferWithLength:256 options:0];
        auto producer = r40m_library(dev, @R"(
        struct Arg { command_buffer b [[id(0)]]; };
        kernel void icb_writer(constant Arg &a [[buffer(0)]],device uint2 *r [[buffer(1)]]) {
            compute_command command(a.b,1);
            command.concurrent_dispatch_threadgroups(uint3(1),uint3(1));
            *r = uint2(1,1);
        }
    )");
        auto writer = r40m_compute(dev, producer, @"icb_writer");
        auto ae = [[producer newFunctionWithName:@"icb_writer"] newArgumentEncoderWithBufferIndex:0];
        assert(work && output && writer && ae && ae.encodedLength >= 8);
        {
            auto src = [dev newIndirectCommandBufferWithDescriptor:d maxCommandCount:2 options:0];
            auto dst = [dev newIndirectCommandBufferWithDescriptor:d maxCommandCount:2 options:0];
            id<MTLBuffer> source = nm_icb_test_store(src);
            auto from = (NmIcbCommand *)((NmIcbHeader *)source.contents + 1);
            from[1].op = NM_ICB_OP_DISPATCH_GROUPS;
            for (int j = 0; j < 6; ++j) from[1].args[j] = 1;
            auto cb = [queue commandBuffer];
            auto bl = [cb blitCommandEncoder];
            [bl copyIndirectCommandBuffer:src sourceRange:NSMakeRange(1, 1) destination:dst destinationIndex:0];
            [bl resetCommandsInBuffer:src withRange:NSMakeRange(1, 1)];
            [bl endEncoding];
            id<MTLBuffer> destination = nm_icb_test_store(dst);
            auto to = (NmIcbCommand *)((NmIcbHeader *)destination.contents + 1);
            assert(!to[0].op && from[1].op);
            [cb commit];
            [cb waitUntilCompleted];
            assert(!cb.error && !from[1].op && to[0].op == NM_ICB_OP_DISPATCH_GROUPS && to[0].args[5] == 1 &&
                   !to[1].op);
            puts("PASS: ordered ICB copy then reset");
        }
        {
            auto unsupported = [MTLIndirectCommandBufferDescriptor new];
            unsupported.commandTypes = MTLIndirectCommandTypeDrawIndexed;
            unsupported.inheritPipelineState = unsupported.inheritBuffers = YES;
            auto b = [dev newIndirectCommandBufferWithDescriptor:unsupported maxCommandCount:2 options:0];
            auto args = [dev newBufferWithLength:ae.encodedLength options:0];
            [ae setArgumentBuffer:args offset:0];
            BOOL rejected = NO;
            @try {
                [ae setIndirectCommandBuffer:b atIndex:0];
            } @catch (NSException *ex) { rejected = [ex.name isEqualToString:NSInvalidArgumentException]; }
            assert(b && rejected);
            puts("PASS: refused unsupported ICB descriptor");
        }
        for (unsigned bad = 0; bad < 4; ++bad) @autoreleasepool {
                auto b = [dev newIndirectCommandBufferWithDescriptor:d maxCommandCount:2 options:0];
                auto args = [dev newBufferWithLength:ae.encodedLength options:0];
                [ae setArgumentBuffer:args offset:0];
                [ae setIndirectCommandBuffer:b atIndex:0];
                if (bad == 0) *(uint64_t *)args.contents ^= 1ull << 32;
                auto cb = [queue commandBuffer];
                auto w = [cb computeCommandEncoder];
                [w setComputePipelineState:writer];
                [w setBuffer:args offset:0 atIndex:0];
                [w setBuffer:output offset:0 atIndex:1];
                if (bad != 1) [w useResource:b usage:bad == 2 ? MTLResourceUsageRead : MTLResourceUsageWrite];
                if (bad == 3)
                    [w useResource:[dev newIndirectCommandBufferWithDescriptor:d maxCommandCount:2 options:0]
                             usage:MTLResourceUsageWrite];
                [w dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                [w endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                assert(cb.error);
                fprintf(stderr, "grant rejected %u: %s\n", bad, cb.error.localizedDescription.UTF8String);
            }
        for (unsigned mode = 0; mode < 6; ++mode) @autoreleasepool {
                auto b = [dev newIndirectCommandBufferWithDescriptor:d maxCommandCount:2 options:0];
                auto cb = [queue commandBuffer];
                auto count = nm_icb_test_runs();
                auto submits = nm_icb_test_submits();
                const auto one = MTLSizeMake(1, 1, 1);
                auto range = [dev newBufferWithLength:8 options:0];
                id<MTLBuffer> store = nil;
                if (!mode)
                    [[b indirectComputeCommandAtIndex:0] concurrentDispatchThreadgroups:one threadsPerThreadgroup:one];
                else {
                    auto args = [dev newBufferWithLength:ae.encodedLength options:0];
                    [ae setArgumentBuffer:args offset:0];
                    [ae setIndirectCommandBuffer:b atIndex:0];
                    store = nm_icb_test_store(b);
                    assert(store.gpuAddress && *(uint64_t *)args.contents != store.gpuAddress &&
                           *(uint64_t *)args.contents != 0);
                    assert(store);
                    auto w = [cb computeCommandEncoder];
                    [w setComputePipelineState:writer];
                    [w setBuffer:args offset:0 atIndex:0];
                    [w setBuffer:range offset:0 atIndex:1];
                    [w useResource:b usage:MTLResourceUsageWrite];
                    [w dispatchThreadgroups:one threadsPerThreadgroup:one];
                    [w endEncoding];
                }
                auto e = [cb computeCommandEncoder];
                [e setComputePipelineState:work];
                [e setBuffer:output offset:0 atIndex:0];
                if (mode >= 4)
                    [e executeCommandsInBuffer:b indirectBuffer:range indirectBufferOffset:0];
                else
                    [e executeCommandsInBuffer:b withRange:NSMakeRange(0, 2)];
                [e endEncoding];
                assert(nm_icb_test_runs() == count);
                if (mode) {
                    // Host mock executes no shaders. Populate bytes AFTER executeCommands, before commit.
                    auto h = (NmIcbHeader *)store.contents;
                    auto c = (NmIcbCommand *)(h + 1);
                    c[1].op = NM_ICB_OP_DISPATCH_GROUPS;
                    for (int j = 0; j < 6; ++j) c[1].args[j] = 1;
                    if (mode == 2) c[1].args[4] = 1025;
                    if (mode == 3) h->stride = 16;
                    uint32_t *r = (uint32_t *)range.contents;
                    r[0] = 1;
                    r[1] = mode == 5 ? UINT32_MAX : 1;
                }
                [cb commit];
                [cb waitUntilCompleted];
                fprintf(stderr, "mode %u late %u err %s\n", mode, nm_icb_test_runs() - count,
                        cb.error.localizedDescription.UTF8String ?: "ok");
                assert(nm_icb_test_runs() == count + (mode != 0));
                assert(nm_icb_test_submits() == submits + (mode == 1 || mode == 4));
                assert(!!cb.error == (mode == 2 || mode == 3 || mode == 5));
            }
    }
    puts("PASS: test_baldur_gpu_indirect_commands");
}
#endif
