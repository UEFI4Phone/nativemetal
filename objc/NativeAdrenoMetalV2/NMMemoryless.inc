// SPDX-License-Identifier: BSD-2-Clause-Patent
// A840 single-sample pass leases. AetherMetal Texture.mm / Device.mm: materialize on use.
// Unlike its Vulkan pool, keep a weak index of the command buffer's own
// live attachment leases. Never reuse one command buffer's unretired token
// in another. The existing retain/recycle/quarantine flow owns the leases.
static inline bool nm_memoryless_candidate(MTLTextureDescriptor *d, uint32_t chip) {
    if (!nm_v2_is_generation_8(chip) || d.storageMode != MTLStorageModeMemoryless) return false;
#if defined(NM_V2_HOST_TEST)
    const bool enabled = nm_switch_on("NM_MEMORYLESS");
#else
    static const bool enabled = nm_switch_on("NM_MEMORYLESS");
#endif
    return enabled && d.textureType == MTLTextureType2D && d.arrayLength == 1 && d.depth == 1 && d.sampleCount == 1 &&
           d.mipmapLevelCount == 1 && d.usage == MTLTextureUsageRenderTarget && d.width && d.height &&
           d.width <= 16384 && d.height <= 16384 && d.allowGPUOptimizedContents &&
           (d.pixelFormat == MTLPixelFormatRGBA8Unorm || d.pixelFormat == MTLPixelFormatBGRA8Unorm ||
            d.pixelFormat == MTLPixelFormatDepth32Float);
}

// Without API validation Apple accepts Store on transient attachments.
// It does not turn a pass-local lease into a persistent texture. Normalize
// both the initial and late action; internal tile splits still store privately.
static inline MTLStoreAction nm_memoryless_store(MTLStoreAction action) {
    return action == MTLStoreActionStore ? MTLStoreActionDontCare : action;
}

// A transient lease has no previous logical contents. Accept Load for
// compatibility, but use the same fresh backing policy as DontCare.
static inline MTLLoadAction nm_memoryless_load(MTLLoadAction action) {
    return action == MTLLoadActionLoad ? MTLLoadActionDontCare : action;
}

static NMV2Texture *nm_memoryless_acquire(NMV2CommandBuffer *cb, NMV2Texture *logical,
                                          MTLRenderPassAttachmentDescriptor *att, unsigned slot, NSUInteger layers) {
    MTLTextureDescriptor *d = logical->_desc;
    // Parallel children replay serially into one physical render pass.
    if (cb->_inRenderPass || cb->_committedFlag || slot > 8 || layers > 1 || !cb->_device ||
        logical->_device != cb->_device || att.level || att.slice || att.depthPlane || att.resolveTexture ||
        ((d.pixelFormat == MTLPixelFormatDepth32Float) != (slot == 8)) ||
        (att.loadAction != MTLLoadActionClear && nm_memoryless_load(att.loadAction) != MTLLoadActionDontCare) ||
        (nm_memoryless_store(att.storeAction) != MTLStoreActionDontCare && att.storeAction != MTLStoreActionUnknown)) {
        NMV2_LOCK(cb) {
            if (!cb->_error)
                cb->_error = nm_make_error(NM_V2_ERR_INVALID_ARG,
                                           @"invalid load, store, resolve or scope on memoryless attachment");
        }
        return nil;
    }
    NMV2Texture *lease = cb->_memorylessSlots[slot];
    if (!lease || lease.pixelFormat != d.pixelFormat || lease.width != d.width || lease.height != d.height ||
        lease->_desc.resourceOptions != d.resourceOptions) {
        MTLTextureDescriptor *copy = [d copy];
        copy.storageMode = MTLStorageModePrivate;
        lease = (NMV2Texture *)[cb->_device newTextureWithDescriptor:copy];
        if (!lease || !lease->_res.token_id) {
            NMV2_LOCK(cb) {
                if (!cb->_error)
                    cb->_error = nm_make_error(NM_V2_ERR_BACKEND, @"memoryless attachment allocation failed");
            }
            return nil;
        }
        // Keep the attachment's storage contract (incl. deferred Unknown
        // -> DontCare) even though its physical backing is a private BO.
        lease->_desc.storageMode = MTLStorageModeMemoryless;
        lease->_descPodValid = 0;
        nm_v2_tex_ensure_pod(lease);
        cb->_memorylessSlots[slot] = lease;
    }
    // Normal pass assembly will record/retain this lease, never the proxy.
    return lease;
}

#if defined(NM_V2_HOST_TEST)
extern "C" uint64_t nm_v2_host_memoryless_slot(id<MTLCommandBuffer> cb, unsigned slot, uint64_t *bytes) {
    if (!cb || slot > 8) return 0;
    NMV2Texture *lease = ((NMV2CommandBuffer *)cb)->_memorylessSlots[slot];
    if (bytes) *bytes = lease.allocatedSize;
    return lease ? lease->_res.token_id : 0;
}
#endif
