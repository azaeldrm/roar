// SPDX-License-Identifier: MIT
// Open QuRT umbrella header.
// Base sync/thread/HVX declarations: oxstack/oxe open_abi/threads.h @ fd0f0088 (MIT).
// PMU calls are optional (weak, safe fallback); unverified PMU config register IDs
// are never passed to firmware unless ROAR_QURT_PMU_ENUMS_VERIFIED is defined.
// qurt_sleep is implemented with hardware qtimer + pause(#255) to avoid an unproven
// firmware qurt_sleep ABI (32-bit vs 64-bit duration parameter).
#ifndef ROAR_DSP_QURT_H
#define ROAR_DSP_QURT_H

#include <AEEStdErr.h>
#include <HAP_perf.h>
#include <qurt_futex.h>
#include <qurt_hvx.h>
#include <qurt_memory.h>
#include <qurt_thread.h>
#include <stdint.h>

// Opaque sync primitives from oxe open_abi/threads.h (MIT).
typedef struct { uint64_t storage[2]; } qurt_anysignal_t;
typedef struct { uint64_t storage[4]; } qurt_mutex_t;

extern void qurt_mutex_init(qurt_mutex_t *lock) __attribute__((visibility("default")));
extern void qurt_mutex_destroy(qurt_mutex_t *lock) __attribute__((visibility("default")));
extern void qurt_mutex_lock(qurt_mutex_t *lock) __attribute__((visibility("default")));
extern void qurt_mutex_unlock(qurt_mutex_t *lock) __attribute__((visibility("default")));

extern void qurt_anysignal_init(qurt_anysignal_t *sig) __asm__("qurt_signal_init") __attribute__((visibility("default")));
extern void qurt_anysignal_destroy(qurt_anysignal_t *sig) __asm__("qurt_signal_destroy") __attribute__((visibility("default")));
extern unsigned qurt_anysignal_clear(qurt_anysignal_t *sig, unsigned mask) __attribute__((visibility("default")));
extern unsigned qurt_anysignal_set(qurt_anysignal_t *sig, unsigned mask) __attribute__((visibility("default")));
extern unsigned qurt_signal_wait(qurt_anysignal_t *sig, unsigned mask, unsigned attr) __attribute__((visibility("default")));

static inline unsigned qurt_anysignal_wait(qurt_anysignal_t *sig, unsigned mask) {
    return qurt_signal_wait(sig, mask, 0);
}

// UNPROVEN (needs probing on phone): QuRT timeout error code has no public source.
// Alias to AEE_EEXPIRED (the documented timeout return of dspqueue_peek in BSD-3 dspqueue.h).
#ifndef QURT_ETIMEDOUT
#define QURT_ETIMEDOUT AEE_EEXPIRED
#endif

// Safe qtimer-based delay avoiding unproven qurt_sleep symbol/parameter width.
// Uses hardware c31:30 (19.2 MHz) + HAP_perf_qtimer_count_to_us (in oxe imports.txt).
static inline void qurt_sleep(uint64_t duration_us) {
    if (duration_us == 0) {
        return;
    }
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    while (HAP_perf_qtimer_count_to_us(HAP_perf_get_qtimer_count() - t0) < duration_us) {
        __asm__ volatile("pause(#255)" ::: "memory");
    }
}

// PMU counter IDs from oxe open_abi/threads.h (MIT; unused in oxe, unproven on phone).
enum {
    QURT_PMUCNT0 = 0,
    QURT_PMUCNT1 = 1,
    QURT_PMUCNT2 = 2,
    QURT_PMUCNT3 = 3,
    QURT_PMUCNT4 = 4,
    QURT_PMUCNT5 = 5,
    QURT_PMUCNT6 = 6,
    QURT_PMUCNT7 = 7,

    // UNPROVEN (needs probing on phone): PMU config register IDs have no public source.
    // Sentinel values >= 0x10000 prevent passing unverified IDs to firmware.
    QURT_PMU_REG_UNPROVEN_BASE = 0x10000,
    QURT_PMUCFG                = 0x10000,
    QURT_PMUEVTCFG             = 0x10001,
    QURT_PMUEVTCFG1            = 0x10002,
};

extern unsigned roar_weak_qurt_pmu_get(int id)
    __asm__("qurt_pmu_get") __attribute__((weak, visibility("default")));
extern void roar_weak_qurt_pmu_set(int id, unsigned value)
    __asm__("qurt_pmu_set") __attribute__((weak, visibility("default")));
extern void roar_weak_qurt_pmu_enable(int enable)
    __asm__("qurt_pmu_enable") __attribute__((weak, visibility("default")));

static inline unsigned roar_qurt_pmu_get(int id) {
    if (roar_weak_qurt_pmu_get && id >= QURT_PMUCNT0 && id <= QURT_PMUCNT7) {
        return roar_weak_qurt_pmu_get(id);
    }
    return 0;
}

static inline void roar_qurt_pmu_set(int id, unsigned value) {
#if defined(ROAR_QURT_PMU_ENUMS_VERIFIED)
    if (roar_weak_qurt_pmu_set) {
        roar_weak_qurt_pmu_set(id, value);
    }
#else
    if (roar_weak_qurt_pmu_set && id >= QURT_PMUCNT0 && id <= QURT_PMUCNT7) {
        roar_weak_qurt_pmu_set(id, value);
    }
#endif
}

static inline void roar_qurt_pmu_enable(int enable) {
    if (roar_weak_qurt_pmu_enable) {
        roar_weak_qurt_pmu_enable(enable);
    }
}

#define qurt_pmu_get    roar_qurt_pmu_get
#define qurt_pmu_set    roar_qurt_pmu_set
#define qurt_pmu_enable roar_qurt_pmu_enable

#endif /* ROAR_DSP_QURT_H */
