// SPDX-License-Identifier: MIT
// Open DSP power/clock vote declarations.
// Source: oxstack/oxe npu/oxn/dsp/open_abi/resources.h @ fd0f0088 (MIT).
// Type 2 (HVX), type 3 (apptype), type 13 (HMX power_up) also verified on
// Galaxy S24 Ultra (Hexagon v75 unsigned PD) in roar-hmx-gate Step 1.
#ifndef ROAR_DSP_HAP_POWER_H
#define ROAR_DSP_HAP_POWER_H

#include <AEEStdErr.h>
#include <stddef.h>
#include <stdint.h>

enum {
    // Verified in oxe open_abi/resources.h (MIT); types 2, 3, 13 also proven in Step 1.
    HAP_power_set_HVX       = 2,
    HAP_power_set_apptype   = 3,
    HAP_power_set_DCVS_v3   = 12,
    HAP_power_set_HMX       = 13,
    HAP_power_set_HMX_v2    = 14,

    // Verified in oxe open_abi/resources.h (MIT).
    HAP_POWER_COMPUTE_CLIENT_CLASS = 4,
    HAP_CLK_PERF_HIGH              = 0,

    // Verified voltage corners (oxe open_abi/resources.h, MIT).
    HAP_DCVS_VCORNER_DISABLE     = 0,
    HAP_DCVS_VCORNER_TURBO       = 6,
    HAP_DCVS_VCORNER_TURBO_PLUS  = 7,
    HAP_DCVS_VCORNER_MAX         = 255,
    HAP_DCVS_EXP_VCORNER_DISABLE = 0,
    HAP_DCVS_EXP_VCORNER_MAX     = 65535,
};

// UNPROVEN (needs probing on the phone): vcorner numbers below TURBO and expanded
// HMX vcorner numbers below MAX have no public source. Do NOT alias them to TURBO/MAX
// silently; mark them with distinct sentinels and reject any power profile using them
// in htp_iface_start() with AEE_EUNSUPPORTED.
#define HAP_DCVS_VCORNER_UNVERIFIED     0xdead0001u
#define HAP_DCVS_EXP_VCORNER_UNVERIFIED 0xdead0002u

#define HAP_DCVS_VCORNER_SVS2           HAP_DCVS_VCORNER_UNVERIFIED
#define HAP_DCVS_VCORNER_SVS            HAP_DCVS_VCORNER_UNVERIFIED
#define HAP_DCVS_VCORNER_SVS_PLUS       HAP_DCVS_VCORNER_UNVERIFIED
#define HAP_DCVS_VCORNER_NOM            HAP_DCVS_VCORNER_UNVERIFIED
#define HAP_DCVS_VCORNER_NOM_PLUS       HAP_DCVS_VCORNER_UNVERIFIED

#define HAP_DCVS_EXP_VCORNER_MIN_SVS    HAP_DCVS_EXP_VCORNER_UNVERIFIED
#define HAP_DCVS_EXP_VCORNER_SVS        HAP_DCVS_EXP_VCORNER_UNVERIFIED
#define HAP_DCVS_EXP_VCORNER_SVS_L2     HAP_DCVS_EXP_VCORNER_UNVERIFIED
#define HAP_DCVS_EXP_VCORNER_NOM        HAP_DCVS_EXP_VCORNER_UNVERIFIED
#define HAP_DCVS_EXP_VCORNER_NOM_L1     HAP_DCVS_EXP_VCORNER_UNVERIFIED
#define HAP_DCVS_EXP_VCORNER_TUR_L2     HAP_DCVS_EXP_VCORNER_UNVERIFIED

// Layout from oxe open_abi/resources.h (MIT).
typedef struct {
    uint8_t target_corner;
    uint8_t min_corner;
    uint8_t max_corner;
} roar_hap_corners_t;

typedef struct {
    uint64_t type;
    union {
        uint8_t apptype;
        struct { uint8_t power_up; } hvx, hmx;
        struct {
            uint8_t  set_power;
            uint8_t  power_up;
            uint8_t  set_clock;
            uint8_t  reserved;
            uint16_t target_corner;
            uint16_t min_corner;
            uint16_t max_corner;
            uint16_t perf_mode;
        } hmx_v2;
        struct {
            uint8_t set_dcvs_enable;
            uint8_t dcvs_enable;
            uint8_t reserved0[6];
            uint8_t set_bus_params;
            uint8_t reserved1[3];
            roar_hap_corners_t bus_params;
            uint8_t reserved2[13];
            uint8_t set_core_params;
            uint8_t reserved3[3];
            roar_hap_corners_t core_params;
            uint8_t reserved4[41];
            uint8_t set_sleep_disable;
            uint8_t sleep_disable;
        } dcvs_v3;
        uint8_t storage[112];
    };
} HAP_power_request_t;

_Static_assert(sizeof(HAP_power_request_t) == 120, "HAP_power_request_t size");
_Static_assert(offsetof(HAP_power_request_t, dcvs_v3.bus_params) == 20, "dcvs_v3.bus_params offset");
_Static_assert(offsetof(HAP_power_request_t, dcvs_v3.core_params) == 40, "dcvs_v3.core_params offset");
_Static_assert(offsetof(HAP_power_request_t, dcvs_v3.set_sleep_disable) == 84, "dcvs_v3.set_sleep_disable offset");

extern int HAP_power_set(void *context, HAP_power_request_t *request)
    __attribute__((visibility("default")));

// Optional (weak): Step 1 proved HAP_power_destroy is NOT exported on S24 Ultra unsigned PD.
// Returns AEE_EUNSUPPORTED when absent rather than pretending success.
extern int roar_weak_HAP_power_destroy(void *context)
    __asm__("HAP_power_destroy") __attribute__((weak, visibility("default")));

static inline int roar_HAP_power_destroy(void *context) {
    if (roar_weak_HAP_power_destroy) {
        return roar_weak_HAP_power_destroy(context);
    }
    return AEE_EUNSUPPORTED;
}

#define HAP_power_destroy roar_HAP_power_destroy

#endif /* ROAR_DSP_HAP_POWER_H */
