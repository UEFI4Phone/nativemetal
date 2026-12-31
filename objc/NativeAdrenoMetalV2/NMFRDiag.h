#pragma once
#include <stdint.h>

// Independent snapshot; never append to existing FRLINK/FRJOB/FRP records.
// Client identity is not supplied by the payload.
typedef struct NMFRDiagV1 {
    uint32_t version, size;
    uint32_t air_fail;
    int32_t last_air_status;
    char last_air_fn[32];
    uint32_t pso_nil, import_nil, cb_begin, cb_commit, cb_drop, unresolved;
    char last_unres_sel[32];
    uint32_t xr_w_vis, xr_w_zero, xr_r_vis, xr_r_zero, xr17_hit, xr17_miss;
} NMFRDiagV1;

#ifdef __cplusplus
static_assert(sizeof(NMFRDiagV1) == 128, "FRDIAG v1 ABI");
#else
_Static_assert(sizeof(NMFRDiagV1) == 128, "FRDIAG v1 ABI");
#endif

static inline void nmFRDiagCleanName(char name[32]) {
    unsigned i = 0;
    for (; i < 31 && name[i]; ++i) {
        unsigned char c = (unsigned char)name[i];
        if (c < 33 || c > 126) name[i] = '_';
    }
    for (; i < 32; ++i) name[i] = 0;
}

static inline int nmFRDiagValidate(NMFRDiagV1 *snapshot, unsigned long length) {
    if (!snapshot || length != sizeof(*snapshot) || snapshot->version != 1 ||
        snapshot->size != sizeof(*snapshot)) return 0;
    nmFRDiagCleanName(snapshot->last_air_fn);
    nmFRDiagCleanName(snapshot->last_unres_sel);
    return 1;
}

#ifdef __cplusplus
// Userspace only. Never send sizeof(NMFRDiagState) to selector 17.
struct NMFRDiagState : NMFRDiagV1 {
    uint32_t cb_err_skip, cb_coalesced, cb_empty_elide;
    uint32_t rp_total, rp_clear, rp_load, rp_dontcare, cs_total, blit_total;
    uint32_t surf_vis, surf_zero, busy_retry, busy_timeout, batch_enter;
    int32_t last_err_code;
    char last_err_msg[32];

    NMFRDiagV1 wire() const {
        NMFRDiagV1 v = *this;
        v.version = 1;
        v.size = sizeof v;
        if (!v.air_fail) {
            v.last_air_status = last_err_code;
            __builtin_memcpy(v.last_air_fn,last_err_msg,sizeof v.last_air_fn);
        }
        v.xr_w_vis = cb_err_skip; v.xr_w_zero = cb_coalesced;
        v.xr_r_vis = busy_retry; v.xr_r_zero = busy_timeout;
        v.xr17_hit = surf_vis; v.xr17_miss = surf_zero;
        nmFRDiagValidate(&v,sizeof v);
        return v;
    }
};
#endif
