// SPDX-License-Identifier: MIT
// Exact IEEE-754 FP16 GELU_ERF(x) = 0.5 * x * (1 + erf(x / sqrt(2))) via a single
// 64 KiB VTCM vgather LUT (32,768 x uint16_t) plus exact branchless HVX range handling.
//
// Coverage across all 65,536 IEEE-754 binary16 bit patterns:
//   - |x| < 2^-13 (abs_u < 0x0800): exact bit-shift formula (0 ULP, incl. subnormals & +-0)
//   - 2^-13 <= |x| <= 5.996 (0x0800 <= abs_u <= 0x45FF): single 64 KiB LUT via Q6_vgather_ARMVh
//     * Positive [0x0800..0x45FF] at indices 0..15871     (byte offsets 0x0000..0x7BFE)
//     * Negative [0x8800..0xC5FF] at indices 16384..32255 (byte offsets 0x8000..0xFBFE)
//     * Note: byte offset = (u & 0x8000) | ((clamped_abs - 0x0800) << 1) <= 64510 < 65535.
//   - x <= -6.0 and -inf: clamped_abs = 0x45FF looks up lut[32255] = 0x8000 (-0.0) directly.
//   - x >= +6.0, +inf, +NaN, -NaN: pass-through x (0 ULP; NaN preserved).
//
// The 64 KiB LUT is generated once at DSP session start using pure float32 double-float
// (Dekker/Knuth error-free transforms, ~48-bit precision, zero FP64 library calls) with
// direct sticky-bit binary16 rounding (0 ULP / bit-exact over all 65,536 FP16 values).
#ifndef ROAR_GELU_LUT_H
#define ROAR_GELU_LUT_H

#include <stddef.h>
#include <stdint.h>

#define ROAR_GELU_ERF_LUT_LO      0x0800u
#define ROAR_GELU_ERF_LUT_HI      0x45FFu
#define ROAR_GELU_ERF_LUT_HALF    16384u
#define ROAR_GELU_ERF_LUT_ENTRIES 32768u
#define ROAR_GELU_ERF_LUT_BYTES   (ROAR_GELU_ERF_LUT_ENTRIES * sizeof(uint16_t)) // 65536 B
#define ROAR_GELU_ERF_LUT_MU      65535u
#define ROAR_GELU_ERF_SCR_PER_HVX 512u // 4 x 128 B HVX vectors per thread

// Plain-C host-testable LUT builder and scalar reference matching the HVX kernel bit-for-bit.
void     roar_gelu_erf_f16_lut_init(uint16_t lut[ROAR_GELU_ERF_LUT_ENTRIES]);
uint16_t roar_gelu_erf_f16_eval_lut(const uint16_t lut[ROAR_GELU_ERF_LUT_ENTRIES], uint16_t u);

#if defined(__hexagon__)
// Allocates (once, 128 B aligned in DDR), builds, and cache-flushes the 64 KiB LUT.
// Safe to call at every htp_iface_start(); subsequent calls reuse the immutable table.
void             roar_gelu_erf_f16_lut_prepare(void);
const uint16_t * roar_gelu_erf_f16_lut_get(void);

// HVX vgather FP16 GELU_ERF kernel operating on 128 B aligned VTCM src/dst buffers.
// lut_vtcm must be 64 KiB in VTCM; scr_vtcm must be 512 B (4 HVX vectors) per thread in VTCM.
void roar_hvx_gelu_erf_f16_lut_aa(uint8_t * restrict dst,
                                  const uint8_t * restrict src,
                                  uint32_t n,
                                  const uint16_t * restrict lut_vtcm,
                                  uint8_t * restrict scr_vtcm);
#endif

#endif /* ROAR_GELU_LUT_H */
