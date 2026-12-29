// SPDX-License-Identifier: MIT
// Open DSP compute resource manager declarations.
// Source: oxstack/oxe npu/oxn/dsp/open_abi/resources.h @ fd0f0088 (MIT);
// call order also documented in Google XNNPACK (BSD-3) and qualcomm/hexagon-mlir (BSD-3).
// Verified on Galaxy S24 Ultra (SM8650, Hexagon v75, unsigned PD) in roar-hmx-gate Step 1:
// unsigned processes export compute_resource_* (not HAP_compute_res_*), and
// compute_resource_attr_init_v2 is not exported on that firmware (must be weak).
#ifndef ROAR_DSP_HAP_COMPUTE_RES_H
#define ROAR_DSP_HAP_COMPUTE_RES_H

#include <AEEStdErr.h>
#include <stdint.h>

// Opaque layouts from oxe open_abi/resources.h (MIT): 72 B and 160 B.
typedef struct { uint64_t opaque[9]; } compute_res_vtcm_page_t;
typedef struct { uint64_t opaque[20]; } compute_res_attr_t;
_Static_assert(sizeof(compute_res_vtcm_page_t) == 72, "compute_res_vtcm_page_t size");
_Static_assert(sizeof(compute_res_attr_t) == 160, "compute_res_attr_t size");

// Optional v2 initializer (absent on S24 Ultra unsigned PD in Step 1); falls back to v1.
extern int compute_resource_attr_init_v2(compute_res_attr_t *attr, unsigned size, unsigned version)
    __attribute__((weak, visibility("default")));
extern int compute_resource_attr_init(compute_res_attr_t *attr)
    __attribute__((visibility("default")));

static inline int HAP_compute_res_attr_init(compute_res_attr_t *attr) {
    if (compute_resource_attr_init_v2 && !compute_resource_attr_init_v2(attr, (unsigned)sizeof(*attr), 0x300u)) {
        return 0;
    }
    return compute_resource_attr_init(attr);
}

// Core compute_resource_* symbols (oxe open_abi/resources.h + Step 1 verified).
#define ROAR_CRES(ret, name, ...) \
    extern ret HAP_compute_res_##name(__VA_ARGS__) \
        __asm__("compute_resource_" #name) __attribute__((visibility("default")))

ROAR_CRES(int, query_VTCM, unsigned, unsigned *, compute_res_vtcm_page_t *, unsigned *, compute_res_vtcm_page_t *);
ROAR_CRES(int, attr_set_serialize, compute_res_attr_t *, int);
ROAR_CRES(int, attr_set_cache_mode, compute_res_attr_t *, int);
ROAR_CRES(int, attr_set_vtcm_param_v2, compute_res_attr_t *, unsigned, unsigned, unsigned);
ROAR_CRES(int, attr_set_hmx_param, compute_res_attr_t *, int);
ROAR_CRES(int, attr_get_vtcm_ptr_v2, compute_res_attr_t *, void **, unsigned *);
ROAR_CRES(unsigned, acquire, compute_res_attr_t *, unsigned);
ROAR_CRES(int, acquire_cached, unsigned, unsigned);
ROAR_CRES(int, release_cached, unsigned);
ROAR_CRES(int, release, unsigned);
ROAR_CRES(int, hmx_lock, unsigned);
ROAR_CRES(int, hmx_unlock, unsigned);

#undef ROAR_CRES

// Optional (weak) calls: return AEE_EUNSUPPORTED when absent rather than pretending success.
// ggml main.c ignores their return values because preemption callback and priority update are hints.
typedef int (*compute_res_release_cb_t)(unsigned int rctx, void *state);

extern int roar_weak_compute_res_attr_set_release_callback(
    compute_res_attr_t *attr, compute_res_release_cb_t cb, void *state)
    __asm__("compute_resource_attr_set_release_callback") __attribute__((weak, visibility("default")));

static inline int HAP_compute_res_attr_set_release_callback(
    compute_res_attr_t *attr, compute_res_release_cb_t cb, void *state) {
    if (roar_weak_compute_res_attr_set_release_callback) {
        return roar_weak_compute_res_attr_set_release_callback(attr, cb, state);
    }
    return AEE_EUNSUPPORTED;
}

extern int roar_weak_compute_res_update_priority(unsigned rctx, int prio)
    __asm__("compute_resource_update_priority") __attribute__((weak, visibility("default")));

static inline int HAP_compute_res_update_priority(unsigned rctx, int prio) {
    if (roar_weak_compute_res_update_priority) {
        return roar_weak_compute_res_update_priority(rctx, prio);
    }
    return AEE_EUNSUPPORTED;
}

#endif /* ROAR_DSP_HAP_COMPUTE_RES_H */
