// SPDX-License-Identifier: BSD-2-Clause-Patent
// Device-scoped, weak Metal4 resource-ID lookup for the opt-in Metal 4 bridge.
// Populated only from live wrapper gpuResourceID getters; never from integers
// into pointers. Entries are invalidated on slot retirement, purge and dealloc.
#include <mutex>
#include <unordered_map>

namespace nm4res {
struct Registry {
    std::mutex lock;
    std::unordered_map<uint64_t, __weak id> textures;
    std::unordered_map<uint64_t, __weak id> samplers;
};
}  // namespace nm4res

@interface NM4ResourceRegistryBox : NSObject {
@public
    nm4res::Registry _registry;
}
@end
@implementation NM4ResourceRegistryBox
@end

static char kNM4ResourceRegistryKey;
static NM4ResourceRegistryBox *nm4res_box(id device, bool create) {
    if (!device) return nil;
    static std::mutex &sBoxLock = *new std::mutex;  // textures are still freed while the program exits
    std::lock_guard<std::mutex> g(sBoxLock);
    id box = objc_getAssociatedObject(device, &kNM4ResourceRegistryKey);
    if (box) return (NM4ResourceRegistryBox *)box;
    if (!create) return nil;
    box = [NM4ResourceRegistryBox new];
    objc_setAssociatedObject(device, &kNM4ResourceRegistryKey, box, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    return (NM4ResourceRegistryBox *)box;
}

static void nm4res_register_texture(id device, id texture, uint64_t rid) {
    if (!device || !texture || !rid) return;
    NM4ResourceRegistryBox *box = nm4res_box(device, true);
    if (!box) return;
    std::lock_guard<std::mutex> g(box->_registry.lock);
    box->_registry.textures[rid] = texture;
}

static void nm4res_register_sampler(id device, id sampler, uint64_t rid) {
    if (!device || !sampler || !rid) return;
    NM4ResourceRegistryBox *box = nm4res_box(device, true);
    if (!box) return;
    std::lock_guard<std::mutex> g(box->_registry.lock);
    box->_registry.samplers[rid] = sampler;
}

static void nm4res_forget_texture(id device, id texture) {
    if (!device || !texture) return;
    NM4ResourceRegistryBox *box = nm4res_box(device, false);
    if (!box) return;
    std::lock_guard<std::mutex> g(box->_registry.lock);
    auto &m = box->_registry.textures;
    for (auto it = m.begin(); it != m.end();) {
        id cur = it->second;
        if (!cur || cur == texture)
            it = m.erase(it);
        else
            ++it;
    }
}

static void nm4res_forget_sampler(id device, id sampler) {
    if (!device || !sampler) return;
    NM4ResourceRegistryBox *box = nm4res_box(device, false);
    if (!box) return;
    std::lock_guard<std::mutex> g(box->_registry.lock);
    auto &m = box->_registry.samplers;
    for (auto it = m.begin(); it != m.end();) {
        id cur = it->second;
        if (!cur || cur == sampler)
            it = m.erase(it);
        else
            ++it;
    }
}

static id nm4res_lookup_texture(id device, uint64_t rid) {
    if (!device || !rid) return nil;
    NM4ResourceRegistryBox *box = nm4res_box(device, false);
    if (!box) return nil;
    std::lock_guard<std::mutex> g(box->_registry.lock);
    auto it = box->_registry.textures.find(rid);
    if (it == box->_registry.textures.end()) return nil;
    id obj = it->second;
    if (!obj) {
        box->_registry.textures.erase(it);
        return nil;
    }
    if (((id<MTLTexture>)obj).device != device) return nil;
    return obj;
}

static id nm4res_lookup_sampler(id device, uint64_t rid) {
    if (!device || !rid) return nil;
    NM4ResourceRegistryBox *box = nm4res_box(device, false);
    if (!box) return nil;
    std::lock_guard<std::mutex> g(box->_registry.lock);
    auto it = box->_registry.samplers.find(rid);
    if (it == box->_registry.samplers.end()) return nil;
    id obj = it->second;
    if (!obj) {
        box->_registry.samplers.erase(it);
        return nil;
    }
    if (((id<MTLSamplerState>)obj).device != device) return nil;
    return obj;
}

static BOOL nm4res_texture_current(NMV2Texture *tex, uint64_t rid) {
    if (!tex || !rid) return NO;
    const uint32_t slot = __atomic_load_n(&tex->_tier2TexSlot, __ATOMIC_ACQUIRE);
    if (slot != 0u) return rid == (uint64_t)slot;
    BOOL purged = NO;
    uint64_t fallback = 0ULL;
    NMV2_LOCK_RAW(tex->_purgeLock) {
        purged = tex->_backingPurged;
        fallback = tex->_res.token_id;
    }
    if (purged) return NO;
    if (fallback == 0ULL) fallback = tex->_globalTraceObjectID;
    return fallback != 0ULL && rid == fallback;
}

static BOOL nm4res_sampler_current(NMV2SamplerState *smp, uint64_t rid) {
    if (!smp || !rid) return NO;
    const uint32_t slot = __atomic_load_n(&smp->_tier2SmpSlot, __ATOMIC_ACQUIRE);
    if (slot != 0u) return rid == (uint64_t)slot;
    return rid == smp->_globalTraceObjectID;
}
