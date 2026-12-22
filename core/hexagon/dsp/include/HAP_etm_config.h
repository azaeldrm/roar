// SPDX-License-Identifier: MIT
// Optional (weak) DSP ETM trace control declarations.
// Firmware may not export HAP_user_etm_enable / HAP_user_etm_disable in unsigned PDs;
// fall back to AEE_EVERSIONNOTSUPPORT (handled explicitly in ggml htp/main.c).
#ifndef ROAR_DSP_HAP_ETM_CONFIG_H
#define ROAR_DSP_HAP_ETM_CONFIG_H

#include <AEEStdErr.h>

extern int roar_weak_HAP_user_etm_enable(void)
    __asm__("HAP_user_etm_enable") __attribute__((weak, visibility("default")));
extern int roar_weak_HAP_user_etm_disable(void)
    __asm__("HAP_user_etm_disable") __attribute__((weak, visibility("default")));

static inline int roar_HAP_user_etm_enable(void) {
    if (roar_weak_HAP_user_etm_enable) {
        return roar_weak_HAP_user_etm_enable();
    }
    return AEE_EVERSIONNOTSUPPORT;
}

static inline int roar_HAP_user_etm_disable(void) {
    if (roar_weak_HAP_user_etm_disable) {
        return roar_weak_HAP_user_etm_disable();
    }
    return AEE_EVERSIONNOTSUPPORT;
}

#define HAP_user_etm_enable  roar_HAP_user_etm_enable
#define HAP_user_etm_disable roar_HAP_user_etm_disable

#endif /* ROAR_DSP_HAP_ETM_CONFIG_H */
