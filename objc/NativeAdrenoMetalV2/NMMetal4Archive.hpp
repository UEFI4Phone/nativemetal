// Copyright (c) 2026, UniXNU contributors. All rights reserved.
// SPDX-License-Identifier: BSD-2-Clause-Patent
// Adapted from snwct/NativeMetal_SM8750 0789c12 NMV2Metal4Compiler.mm,
// archive facade, task lookup and serializer. See repository LICENSE.
// Only NativeMetal NMBA0001 is accepted. Apple binary archives and Apple
// pipeline scripts are distinct formats and are never emitted here.
#pragma once

@interface NM4Archive : NSObject <MTL4Archive>
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTLBinaryArchive> binary;
@property (atomic, copy) NSString *label;
@end

@interface NM4Serializer : NSObject <MTL4PipelineDataSetSerializer> {
    std::mutex _lock;
}
@property (nonatomic, strong) id<MTLDevice> device;
@property (nonatomic, strong) id<MTLBinaryArchive> binary;
- (BOOL)captureRender:(MTLRenderPipelineDescriptor *)desc error:(NSError **)error;
- (BOOL)captureCompute:(MTLComputePipelineDescriptor *)desc error:(NSError **)error;
@end

@implementation NM4Serializer
- (BOOL)captureRender:(MTLRenderPipelineDescriptor *)desc error:(NSError **)error {
    std::lock_guard<std::mutex> guard(_lock);
    return [_binary addRenderPipelineFunctionsWithDescriptor:desc error:error];
}
- (BOOL)captureCompute:(MTLComputePipelineDescriptor *)desc error:(NSError **)error {
    std::lock_guard<std::mutex> guard(_lock);
    return [_binary addComputePipelineFunctionsWithDescriptor:desc error:error];
}
- (BOOL)serializeAsArchiveAndFlushToURL:(NSURL *)url error:(NSError **)error {
    if (!url.isFileURL || !url.path.length) return nm4c::fail(error, @"NMBA: a local file URL is required");
    std::lock_guard<std::mutex> guard(_lock);
    // Do not drop captured entries unless the write succeeds.
    auto fresh = [_device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:error];
    if (!fresh || ![_binary serializeToURL:url error:error]) return NO;
    _binary = fresh;
    return YES;
}
- (NSData *)serializeAsPipelinesScriptWithError:(NSError **)error {
    nm4c::fail(error, @"NMBA: Apple pipeline scripts are unsupported");
    return nil;
}
@end

namespace nm4c {
template <typename Desc>
inline bool lookup(Desc *desc, id<MTLDevice> device, MTL4CompilerTaskOptions *opts, NSError **out) {
    NSArray *archives = opts.lookupArchives;
    if (!archives.count) return true;
    NSMutableArray<id<MTLBinaryArchive>> *binary = [NSMutableArray arrayWithCapacity:archives.count];
    for (id candidate in archives) {
        if (![candidate isKindOfClass:NM4Archive.class]) return fail(out, @"NMBA: incompatible lookup archive type");
        NM4Archive *archive = candidate;
        if (!archive.binary || archive.device != device)
            return fail(out, @"NMBA: lookup archive belongs to a different device");
        [binary addObject:archive.binary];
    }
    desc.binaryArchives = [binary copy];
    return true;
}
}  // namespace nm4c
