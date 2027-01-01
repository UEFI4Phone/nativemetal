// SPDX-License-Identifier: BSD-2-Clause-Patent
// Metal 4 descriptor translation onto the existing legacy pipeline compiler.
// No second cache is introduced here: every successful translation calls the
// device's existing legacy entry points, which own the PSO/AIR cache keys.
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>

@interface NM4CompilerTask : NSObject <MTL4CompilerTask> {
@private
    id<MTL4Compiler> _compiler;
    std::atomic<int> _status;
    std::mutex _mu;
    std::condition_variable _cv;
    bool _completed;
    std::thread::id _notifyingThread;
}
- (instancetype)initWithCompiler:(id<MTL4Compiler>)compiler;
- (void)nm4_setStatus:(MTL4CompilerTaskStatus)status;
- (void)nm4_markCompleted;
@end

@implementation NM4CompilerTask
- (instancetype)initWithCompiler:(id<MTL4Compiler>)compiler {
    if ((self = [super init])) {
        _compiler = compiler;
        _status.store((int)MTL4CompilerTaskStatusNone, std::memory_order_relaxed);
        _completed = false;
    }
    return self;
}
- (id<MTL4Compiler>)compiler {
    return _compiler;
}
- (MTL4CompilerTaskStatus)status {
    return (MTL4CompilerTaskStatus)_status.load(std::memory_order_acquire);
}
- (void)nm4_setStatus:(MTL4CompilerTaskStatus)status {
    if (status == MTL4CompilerTaskStatusFinished) {
        std::lock_guard<std::mutex> lock(_mu);
        _notifyingThread = std::this_thread::get_id();
    }
    _status.store((int)status, std::memory_order_release);
}
- (void)nm4_markCompleted {
    {
        std::lock_guard<std::mutex> lock(_mu);
        _status.store((int)MTL4CompilerTaskStatusFinished, std::memory_order_release);
        _completed = true;
    }
    _cv.notify_all();
}
- (void)waitUntilCompleted {
    std::unique_lock<std::mutex> lock(_mu);
    // Completion may itself wait for this task. Other threads must not
    // observe a completed wait until the handler has returned.
    if (_notifyingThread == std::this_thread::get_id()) return;
    while (!_completed) _cv.wait(lock);
}
@end

// Preserve threadgroup constraints which the original NMV2 compute
// descriptor entry does not put in its PSO key. Only non-default requests
// require a wrapper. All ordinary pipeline queries forward to the real PSO.
@interface NM4ConstrainedCompute : NSObject {
@public
    id<MTLComputePipelineState> _base;
    NSUInteger _limit;
    MTLSize _required;
    BOOL _multiple;
}
@end
@implementation NM4ConstrainedCompute
- (id<MTLDevice>)device {
    return _base.device;
}
- (NSUInteger)maxTotalThreadsPerThreadgroup {
    return _limit;
}
- (MTLSize)requiredThreadsPerThreadgroup {
    return _required;
}
- (NSUInteger)threadExecutionWidth {
    return _base.threadExecutionWidth;
}
- (BOOL)respondsToSelector:(SEL)s {
    return [super respondsToSelector:s] || [_base respondsToSelector:s];
}
- (id)forwardingTargetForSelector:(SEL)s {
    return [_base respondsToSelector:s] ? _base : [super forwardingTargetForSelector:s];
}
@end

namespace nm4c {

inline NSError *error(NSString *why) {
    return [NSError errorWithDomain:@"nm4.compiler"
                               code:static_cast<NSInteger>(nm4::Error::invalid)
                           userInfo:@{NSLocalizedDescriptionKey : why ?: @"invalid Metal 4 pipeline descriptor"}];
}

inline bool fail(NSError **out, NSString *why) {
    if (out) *out = error(why);
    return false;
}

}  // namespace nm4c
#include "NMMetal4Archive.hpp"
namespace nm4c {

inline bool pipelineOptionsValid(MTL4PipelineOptions *options, NSError **out) {
    if (!options) return true;
    if (options.shaderReflection != MTL4ShaderReflectionNone)
        return fail(out, @"Metal 4: MTL4PipelineOptions shaderReflection is unsupported");
    if (options.shaderValidation != MTLShaderValidationDefault)
        return fail(out, @"Metal 4: MTL4PipelineOptions shaderValidation is unsupported");
    return true;
}

inline id<MTLFunction> resolveFunction(id<MTLDevice> device, MTL4FunctionDescriptor *desc, MTLFunctionType expected,
                                       NSError **out) {
    if (!device) {
        fail(out, @"Metal 4: device unavailable");
        return nil;
    }
    if (!desc) {
        fail(out, @"Metal 4: missing function descriptor");
        return nil;
    }
    MTL4LibraryFunctionDescriptor *libDesc = nil;
    MTLFunctionConstantValues *constants = nil;
    NSString *specializedName = nil;
    if ([desc isKindOfClass:[MTL4LibraryFunctionDescriptor class]]) {
        libDesc = (MTL4LibraryFunctionDescriptor *)desc;
    } else if ([desc isKindOfClass:[MTL4SpecializedFunctionDescriptor class]]) {
        MTL4SpecializedFunctionDescriptor *spec = (MTL4SpecializedFunctionDescriptor *)desc;
        if (![spec.functionDescriptor isKindOfClass:[MTL4LibraryFunctionDescriptor class]]) {
            fail(out, @"Metal 4: specialized functions must wrap a library function descriptor");
            return nil;
        }
        libDesc = (MTL4LibraryFunctionDescriptor *)spec.functionDescriptor;
        constants = spec.constantValues;
        specializedName = spec.specializedName;
    } else if ([desc isKindOfClass:[MTL4StitchedFunctionDescriptor class]]) {
        fail(out, @"Metal 4: stitched function descriptors are unsupported");
        return nil;
    } else {
        fail(out, @"Metal 4: unsupported function descriptor type");
        return nil;
    }
    if (!libDesc.name.length || !libDesc.library) {
        fail(out, @"Metal 4: library function descriptor requires a library and name");
        return nil;
    }
    if (libDesc.library.device != device) {
        fail(out, @"Metal 4: function library belongs to a different device");
        return nil;
    }
    id<MTLFunction> fn = nil;
    NSError *localError = nil;
    if (constants || specializedName.length) {
        MTLFunctionDescriptor *fd = [MTLFunctionDescriptor functionDescriptor];
        fd.name = libDesc.name;
        fd.constantValues = constants;
        if (specializedName.length) fd.specializedName = specializedName;
        fn = [libDesc.library newFunctionWithDescriptor:fd error:&localError];
    } else {
        fn = [libDesc.library newFunctionWithName:libDesc.name];
    }
    if (!fn) {
        if (out)
            *out = localError ?: error([NSString stringWithFormat:@"Metal 4: function '%@' unavailable", libDesc.name]);
        return nil;
    }
    if (fn.functionType != expected) {
        fail(out, [NSString stringWithFormat:@"Metal 4: function '%@' has the wrong stage type", libDesc.name]);
        return nil;
    }
    return fn;
}

inline bool staticLinkingEmpty(MTL4StaticLinkingDescriptor *linking) {
    return !linking ||
           (!linking.functionDescriptors.count && !linking.privateFunctionDescriptors.count && !linking.groups.count);
}

inline bool validBlendFactor(MTLBlendFactor factor) {
    return (NSInteger)factor >= 0 && (NSInteger)factor < (NSInteger)MTLBlendFactorUnspecialized;
}

inline bool validBlendOperation(MTLBlendOperation op) {
    return (NSInteger)op >= 0 && (NSInteger)op < (NSInteger)MTLBlendOperationUnspecialized;
}

inline MTLRenderPipelineDescriptor *translateRender(id<MTLDevice> device, MTL4PipelineDescriptor *descriptor,
                                                    MTL4CompilerTaskOptions *taskOptions, MTLPixelFormat depthFormat,
                                                    MTLPixelFormat stencilFormat, NSError **out) {
    if (!device) {
        fail(out, @"Metal 4: device unavailable");
        return nil;
    }
    if (!descriptor || ![descriptor isKindOfClass:[MTL4RenderPipelineDescriptor class]]) {
        fail(out, @"Metal 4: expected MTL4RenderPipelineDescriptor");
        return nil;
    }
    MTL4RenderPipelineDescriptor *r = (MTL4RenderPipelineDescriptor *)descriptor;
    if (!pipelineOptionsValid(r.options, out)) return nil;
    if (!r.vertexFunctionDescriptor) {
        fail(out, @"Metal 4: render pipeline requires a vertex function");
        return nil;
    }
    // NMV2 already lowers a missing fragment function to its depth-only path.
    id<MTLFunction> vs = resolveFunction(device, r.vertexFunctionDescriptor, MTLFunctionTypeVertex, out);
    if (!vs) return nil;
    id<MTLFunction> fs = nil;
    if (r.fragmentFunctionDescriptor) {
        fs = resolveFunction(device, r.fragmentFunctionDescriptor, MTLFunctionTypeFragment, out);
        if (!fs) return nil;
    }
    if (r.supportVertexBinaryLinking || r.supportFragmentBinaryLinking) {
        fail(out, @"Metal 4: render binary linking is unsupported");
        return nil;
    }
    if (!staticLinkingEmpty(r.vertexStaticLinkingDescriptor) ||
        !staticLinkingEmpty(r.fragmentStaticLinkingDescriptor)) {
        fail(out, @"Metal 4: render static linking descriptors are unsupported");
        return nil;
    }
    if (r.colorAttachmentMappingState != MTL4LogicalToPhysicalColorAttachmentMappingStateIdentity) {
        fail(out, @"Metal 4: non-identity color attachment mapping is unsupported");
        return nil;
    }
    if (r.supportIndirectCommandBuffers != MTL4IndirectCommandBufferSupportStateDisabled &&
        r.supportIndirectCommandBuffers != MTL4IndirectCommandBufferSupportStateEnabled) {
        fail(out, @"Metal 4: invalid indirect command buffer support state");
        return nil;
    }
    const NSUInteger samples = r.rasterSampleCount;
    if (samples != 1 && samples != 2 && samples != 4) {
        fail(out, [NSString stringWithFormat:@"Metal 4: unsupported rasterSampleCount %lu", (unsigned long)samples]);
        return nil;
    }
    if ((r.alphaToCoverageState != MTL4AlphaToCoverageStateDisabled &&
         r.alphaToCoverageState != MTL4AlphaToCoverageStateEnabled) ||
        (r.alphaToOneState != MTL4AlphaToOneStateDisabled && r.alphaToOneState != MTL4AlphaToOneStateEnabled)) {
        fail(out, @"Metal 4: invalid alpha-to-coverage/alpha-to-one state");
        return nil;
    }
    if (r.maxVertexAmplificationCount > 4) {
        fail(out, @"Metal 4: maxVertexAmplificationCount exceeds 4");
        return nil;
    }
    if (r.inputPrimitiveTopology != MTLPrimitiveTopologyClassUnspecified &&
        r.inputPrimitiveTopology != MTLPrimitiveTopologyClassPoint &&
        r.inputPrimitiveTopology != MTLPrimitiveTopologyClassLine &&
        r.inputPrimitiveTopology != MTLPrimitiveTopologyClassTriangle) {
        fail(out, @"Metal 4: invalid inputPrimitiveTopology");
        return nil;
    }
    if (r.vertexDescriptor && ![r.vertexDescriptor isKindOfClass:[MTLVertexDescriptor class]]) {
        fail(out, @"Metal 4: invalid vertex descriptor type");
        return nil;
    }
    // The SDK allocates an empty descriptor for procedural vertex_id draws.
    // Validate only used attributes, before passing them to the backend.
    for (NSUInteger i = 0; i < 31; ++i) {
        MTLVertexAttributeDescriptor *attr = r.vertexDescriptor.attributes[i];
        if (attr.format == MTLVertexFormatInvalid) continue;
        if (attr.bufferIndex >= 31 || !r.vertexDescriptor.layouts[attr.bufferIndex].stride) {
            fail(out, @"Metal 4: vertex attribute has invalid buffer index or empty layout");
            return nil;
        }
    }
    MTLRenderPipelineDescriptor *legacy = [MTLRenderPipelineDescriptor new];
    if (r.label) legacy.label = r.label;
    legacy.vertexFunction = vs;
    legacy.fragmentFunction = fs;
    legacy.vertexDescriptor = [r.vertexDescriptor copy];
    legacy.rasterSampleCount = samples;
    legacy.alphaToCoverageEnabled = (r.alphaToCoverageState == MTL4AlphaToCoverageStateEnabled);
    legacy.alphaToOneEnabled = (r.alphaToOneState == MTL4AlphaToOneStateEnabled);
    legacy.rasterizationEnabled = r.isRasterizationEnabled;
    legacy.maxVertexAmplificationCount = r.maxVertexAmplificationCount;
    legacy.inputPrimitiveTopology = r.inputPrimitiveTopology;
    legacy.supportIndirectCommandBuffers =
        (r.supportIndirectCommandBuffers == MTL4IndirectCommandBufferSupportStateEnabled);
    legacy.depthAttachmentPixelFormat = depthFormat;
    legacy.stencilAttachmentPixelFormat = stencilFormat;
    for (NSUInteger i = 0; i < 8; ++i) {
        MTL4RenderPipelineColorAttachmentDescriptor *src = r.colorAttachments[i];
        if (!src) continue;
        BOOL blending = NO;
        if (src.blendingState == MTL4BlendStateDisabled)
            blending = NO;
        else if (src.blendingState == MTL4BlendStateEnabled)
            blending = YES;
        else {
            fail(out, [NSString stringWithFormat:@"Metal 4: colorAttachments[%lu] blendingState is unsupported",
                                                 (unsigned long)i]);
            return nil;
        }
        if (!validBlendFactor(src.sourceRGBBlendFactor) || !validBlendFactor(src.destinationRGBBlendFactor) ||
            !validBlendFactor(src.sourceAlphaBlendFactor) || !validBlendFactor(src.destinationAlphaBlendFactor) ||
            !validBlendOperation(src.rgbBlendOperation) || !validBlendOperation(src.alphaBlendOperation)) {
            fail(out, [NSString stringWithFormat:@"Metal 4: colorAttachments[%lu] blend state is unsupported",
                                                 (unsigned long)i]);
            return nil;
        }
        if (((NSUInteger)src.writeMask & ~(NSUInteger)MTLColorWriteMaskAll) != 0) {
            fail(out, [NSString stringWithFormat:@"Metal 4: colorAttachments[%lu] writeMask is unsupported",
                                                 (unsigned long)i]);
            return nil;
        }
        MTLRenderPipelineColorAttachmentDescriptor *dst = legacy.colorAttachments[i];
        dst.pixelFormat = src.pixelFormat;
        dst.blendingEnabled = blending;
        dst.sourceRGBBlendFactor = src.sourceRGBBlendFactor;
        dst.destinationRGBBlendFactor = src.destinationRGBBlendFactor;
        dst.rgbBlendOperation = src.rgbBlendOperation;
        dst.sourceAlphaBlendFactor = src.sourceAlphaBlendFactor;
        dst.destinationAlphaBlendFactor = src.destinationAlphaBlendFactor;
        dst.alphaBlendOperation = src.alphaBlendOperation;
        dst.writeMask = src.writeMask;
    }
    if (!lookup(legacy, device, taskOptions, out)) return nil;
    return legacy;
}

inline MTLComputePipelineDescriptor *translateCompute(id<MTLDevice> device, MTL4ComputePipelineDescriptor *descriptor,
                                                      MTL4CompilerTaskOptions *taskOptions, NSError **out) {
    if (!device) {
        fail(out, @"Metal 4: device unavailable");
        return nil;
    }
    if (!descriptor || ![descriptor isKindOfClass:[MTL4ComputePipelineDescriptor class]]) {
        fail(out, @"Metal 4: expected MTL4ComputePipelineDescriptor");
        return nil;
    }
    if (!pipelineOptionsValid(descriptor.options, out)) return nil;
    if (!descriptor.computeFunctionDescriptor) {
        fail(out, @"Metal 4: compute pipeline requires a compute function");
        return nil;
    }
    id<MTLFunction> fn = resolveFunction(device, descriptor.computeFunctionDescriptor, MTLFunctionTypeKernel, out);
    if (!fn) return nil;
    if (descriptor.supportBinaryLinking) {
        fail(out, @"Metal 4: compute binary linking is unsupported");
        return nil;
    }
    if (!staticLinkingEmpty(descriptor.staticLinkingDescriptor)) {
        fail(out, @"Metal 4: compute static linking descriptor is unsupported");
        return nil;
    }
    if (descriptor.supportIndirectCommandBuffers != MTL4IndirectCommandBufferSupportStateDisabled &&
        descriptor.supportIndirectCommandBuffers != MTL4IndirectCommandBufferSupportStateEnabled) {
        fail(out, @"Metal 4: invalid indirect command buffer support state");
        return nil;
    }
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 270000 || __IPHONE_OS_VERSION_MAX_ALLOWED >= 270000  // new in these SDKs
    if (descriptor.forwardProgressUsage != MTLForwardProgressUsageAutomatic ||
        descriptor.contentionRelief != MTLContentionReliefAutomatic || descriptor.optimizeForPersistentKernel) {
        fail(out, @"Metal 4: advanced compute scheduling options are unsupported");
        return nil;
    }
#endif
    const MTLSize required = descriptor.requiredThreadsPerThreadgroup;
    const NSUInteger maximum = descriptor.maxTotalThreadsPerThreadgroup;
    const MTLSize deviceLimit = device.maxThreadsPerThreadgroup;
    if ((required.width || required.height || required.depth) &&
        (!required.width || !required.height || !required.depth || required.width > deviceLimit.width ||
         required.height > deviceLimit.height || required.depth > deviceLimit.depth ||
         required.width > (maximum ?: NSUIntegerMax) / required.height / required.depth)) {
        fail(out, @"Metal 4: invalid required threadgroup shape or thread count");
        return nil;
    }
    MTLComputePipelineDescriptor *legacy = [MTLComputePipelineDescriptor new];
    if (descriptor.label) legacy.label = descriptor.label;
    legacy.computeFunction = fn;
    legacy.threadGroupSizeIsMultipleOfThreadExecutionWidth = descriptor.threadGroupSizeIsMultipleOfThreadExecutionWidth;
    legacy.maxTotalThreadsPerThreadgroup = descriptor.maxTotalThreadsPerThreadgroup;
    legacy.requiredThreadsPerThreadgroup = descriptor.requiredThreadsPerThreadgroup;
    legacy.supportIndirectCommandBuffers =
        (descriptor.supportIndirectCommandBuffers == MTL4IndirectCommandBufferSupportStateEnabled);
    if (!lookup(legacy, device, taskOptions, out)) return nil;
    return legacy;
}

inline id<MTLComputePipelineState> compileCompute(id<MTLDevice> device, MTLComputePipelineDescriptor *legacy,
                                                  NSError **out, MTLPipelineOption options = MTLPipelineOptionNone) {
    id<MTLComputePipelineState> pso =
        [device newComputePipelineStateWithDescriptor:legacy options:options reflection:nil error:out];
    if (!pso) return nil;
    const MTLSize required = legacy.requiredThreadsPerThreadgroup;
    const NSUInteger max = legacy.maxTotalThreadsPerThreadgroup;
    const BOOL multiple = legacy.threadGroupSizeIsMultipleOfThreadExecutionWidth;
    if (!required.width && !max && !multiple) return pso;
    const NSUInteger cap = pso.maxTotalThreadsPerThreadgroup;
    const NSUInteger limit = max && max < cap ? max : cap;
    const NSUInteger wave = pso.threadExecutionWidth;
    if ((multiple && (!wave || limit < wave)) ||
        (required.width && (required.width > limit / required.height / required.depth ||
                            (multiple && (required.width * required.height * required.depth) % wave)))) {
        fail(out, @"Metal 4: requested threadgroup violates the compiled kernel limits");
        return nil;
    }
    auto constrained = [NM4ConstrainedCompute new];
    constrained->_base = pso;
    constrained->_required = required;
    constrained->_multiple = multiple;
    constrained->_limit = limit;
    return (id<MTLComputePipelineState>)(id)constrained;
}

}  // namespace nm4c

namespace nm4 {

inline id<MTLComputePipelineState> legacyDispatchPipeline(id<MTLComputePipelineState> state, MTLSize group) {
    if (![state isKindOfClass:NM4ConstrainedCompute.class]) return state;
    auto constrained = (NM4ConstrainedCompute *)(id)state;
    const MTLSize required = constrained->_required;
    if (!group.width || !group.height || !group.depth ||
        group.width > constrained->_limit / group.height / group.depth ||
        (required.width &&
         (group.width != required.width || group.height != required.height || group.depth != required.depth)) ||
        (constrained->_multiple &&
         ((group.width * group.height * group.depth) % constrained->_base.threadExecutionWidth)))
        return nil;
    return constrained->_base;
}

inline id<MTLRenderPipelineState> Compiler::renderPipeline(MTL4PipelineDescriptor *descriptor,
                                                           MTL4CompilerTaskOptions *taskOptions,
                                                           NSError **error) const {
    return renderPipelineWithDepthStencil(descriptor, MTLPixelFormatInvalid, MTLPixelFormatInvalid, taskOptions, error);
}

inline id<MTLRenderPipelineState> Compiler::renderPipelineWithDepthStencil(MTL4PipelineDescriptor *descriptor,
                                                                           MTLPixelFormat depthFormat,
                                                                           MTLPixelFormat stencilFormat,
                                                                           MTL4CompilerTaskOptions *taskOptions,
                                                                           NSError **error) const {
    MTLRenderPipelineDescriptor *legacy =
        nm4c::translateRender(device, descriptor, taskOptions, depthFormat, stencilFormat, error);
    if (!legacy) return nil;
    auto pso = [device newRenderPipelineStateWithDescriptor:legacy error:error];
    if (pso && serializer && ![(NM4Serializer *)serializer captureRender:legacy error:error]) return nil;
    return pso;
}

inline id<MTLComputePipelineState> Compiler::computePipeline(MTL4ComputePipelineDescriptor *descriptor,
                                                             MTL4CompilerTaskOptions *taskOptions,
                                                             NSError **error) const {
    MTLComputePipelineDescriptor *legacy = nm4c::translateCompute(device, descriptor, taskOptions, error);
    if (!legacy) return nil;
    auto pso = nm4c::compileCompute(device, legacy, error);
    if (pso && serializer && ![(NM4Serializer *)serializer captureCompute:legacy error:error]) return nil;
    return pso;
}

inline id<MTL4CompilerTask> Compiler::renderPipelineAsync(MTL4PipelineDescriptor *descriptor,
                                                          MTL4CompilerTaskOptions *taskOptions, id<MTL4Compiler> owner,
                                                          MTLNewRenderPipelineStateCompletionHandler completion) const {
    NSError *translationError = nil;
    MTLRenderPipelineDescriptor *legacy = nm4c::translateRender(device, descriptor, taskOptions, MTLPixelFormatInvalid,
                                                                MTLPixelFormatInvalid, &translationError);
    NM4CompilerTask *task = [[NM4CompilerTask alloc] initWithCompiler:owner];
    [task nm4_setStatus:MTL4CompilerTaskStatusScheduled];
    id<MTLDevice> dev = device;
    NM4Serializer *capture = (NM4Serializer *)serializer;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        [task nm4_setStatus:MTL4CompilerTaskStatusCompiling];
        id<MTLRenderPipelineState> pso = nil;
        NSError *error = translationError;
        if (legacy) {
            NSError *compileError = nil;
            pso = [dev newRenderPipelineStateWithDescriptor:legacy error:&compileError];
            if (pso && capture && ![capture captureRender:legacy error:&compileError]) pso = nil;
            error = compileError;
            if (!pso && !error) error = nm4c::error(@"Metal 4: render pipeline compilation failed");
        }
        [task nm4_setStatus:MTL4CompilerTaskStatusFinished];
        if (completion) completion(pso, error);
        [task nm4_markCompleted];
    });
    return task;
}

inline id<MTL4CompilerTask> Compiler::computePipelineAsync(
    MTL4ComputePipelineDescriptor *descriptor, MTL4CompilerTaskOptions *taskOptions, id<MTL4Compiler> owner,
    MTLNewComputePipelineStateCompletionHandler completion) const {
    NSError *translationError = nil;
    MTLComputePipelineDescriptor *legacy = nm4c::translateCompute(device, descriptor, taskOptions, &translationError);
    NM4CompilerTask *task = [[NM4CompilerTask alloc] initWithCompiler:owner];
    [task nm4_setStatus:MTL4CompilerTaskStatusScheduled];
    id<MTLDevice> dev = device;
    NM4Serializer *capture = (NM4Serializer *)serializer;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        [task nm4_setStatus:MTL4CompilerTaskStatusCompiling];
        id<MTLComputePipelineState> pso = nil;
        NSError *error = translationError;
        if (legacy) {
            NSError *compileError = nil;
            pso = nm4c::compileCompute(dev, legacy, &compileError);
            if (pso && capture && ![capture captureCompute:legacy error:&compileError]) pso = nil;
            error = compileError;
            if (!pso && !error) error = nm4c::error(@"Metal 4: compute pipeline compilation failed");
        }
        [task nm4_setStatus:MTL4CompilerTaskStatusFinished];
        if (completion) completion(pso, error);
        [task nm4_markCompleted];
    });
    return task;
}

}  // namespace nm4

#include "NMMetal4Archive.inc"
