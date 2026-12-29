// SPDX-License-Identifier: MIT
// Open DSP DCVS header.
// On Hexagon v75, main.c only uses HAP_power.h types (DCVS v3 / HMX v2).
// v79+ helpers (HAP_set_dcvs_v3_protected_bus_corners, HAP_set_ddr_perf_mode)
// have no public open layout and are only compiled under __HEXAGON_ARCH__ >= 79.
#ifndef ROAR_DSP_HAP_DCVS_H
#define ROAR_DSP_HAP_DCVS_H

#include <HAP_power.h>

#endif /* ROAR_DSP_HAP_DCVS_H */
