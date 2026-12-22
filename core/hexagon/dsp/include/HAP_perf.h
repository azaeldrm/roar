// SPDX-License-Identifier: MIT
// Open DSP performance timer declarations.
// Source: oxstack/oxe open_abi/runtime.h @ fd0f0088 (MIT).
// Hardware registers c31:30 (utimer, 19.2 MHz) and c15:14 (upcycle) also verified
// on Galaxy S24 Ultra (Hexagon v75) in roar-hmx-gate Step 1.
#ifndef ROAR_DSP_HAP_PERF_H
#define ROAR_DSP_HAP_PERF_H

#include <stdint.h>

extern uint64_t HAP_perf_qtimer_count_to_us(uint64_t count);

static inline uint64_t HAP_perf_get_qtimer_count(void) {
    uint64_t ticks;
    __asm__ volatile("%0 = c31:30" : "=r"(ticks));
    return ticks;
}

static inline uint64_t HAP_perf_get_pcycles(void) {
    uint64_t cycles;
    __asm__ volatile("%0 = c15:14" : "=r"(cycles));
    return cycles;
}

#endif /* ROAR_DSP_HAP_PERF_H */
