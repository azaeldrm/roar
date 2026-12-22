// SPDX-License-Identifier: MIT
// Exhaustive PC unit test for core/hexagon/htp/roar-gelu-lut.{h,c}.
// Verifies ALL 65,536 IEEE-754 binary16 inputs (normals, subnormals, +-0, +-inf, +-NaN)
// against double-precision 0.5 * x * (1.0 + erf(x / sqrt(2.0))) with 0 ULP tolerance.
#include "roar-gelu-lut.h"

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double f16_bits_to_f64(uint16_t h) {
    uint32_t sign = (h >> 15) & 1u;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    double val;
    if (exp == 0) {
        val = ldexp((double)mant, -24);
    } else if (exp == 31u) {
        val = (mant == 0) ? INFINITY : NAN;
    } else {
        val = ldexp((double)(1024u + mant), (int)exp - 25);
    }
    return sign ? -val : val;
}

static uint16_t f64_to_f16_bits_exact(double d) {
    uint64_t bits;
    memcpy(&bits, &d, sizeof(bits));
    uint16_t sign = (uint16_t)((bits >> 48) & 0x8000u);
    uint32_t exp  = (uint32_t)((bits >> 52) & 0x7FFu);
    uint64_t mant = bits & 0x000FFFFFFFFFFFFFull;

    if (exp == 0x7FFu) {
        return (mant != 0) ? (uint16_t)(sign | 0x7E00u) : (uint16_t)(sign | 0x7C00u);
    }
    // Normal binary16: biased f64 exp >= 1023 - 14 = 1009
    if (exp >= 1009u) {
        uint32_t h_exp = exp - 1008u;
        if (h_exp >= 31u) {
            return (uint16_t)(sign | 0x7C00u);
        }
        uint32_t h_mant = (uint32_t)(mant >> 42);
        uint64_t rem    = mant & ((1ull << 42) - 1ull);
        uint64_t half   = 1ull << 41;
        int round_up = (rem > half) || (rem == half && (h_mant & 1u));
        uint32_t res = (h_exp << 10) + h_mant + (uint32_t)round_up;
        if (res >= 0x7C00u) {
            return (uint16_t)(sign | 0x7C00u);
        }
        return (uint16_t)(sign | (uint16_t)res);
    }
    // Subnormal binary16: biased f64 exp in [998..1008] (2^-25 <= |d| < 2^-14)
    if (exp >= 998u) {
        uint64_t sig   = (1ull << 52) | mant;
        uint32_t shift = 1051u - exp; // 43..53
        uint32_t h_mant = (uint32_t)(sig >> shift);
        uint64_t half   = 1ull << (shift - 1u);
        uint64_t rem    = sig & ((1ull << shift) - 1ull);
        int round_up = (rem > half) || (rem == half && (h_mant & 1u));
        return (uint16_t)(sign | (uint16_t)(h_mant + (uint32_t)round_up));
    }
    return sign;
}

int main(void) {
    uint16_t *lut = (uint16_t *)malloc(ROAR_GELU_ERF_LUT_BYTES);
    assert(lut != NULL);

    roar_gelu_erf_f16_lut_init(lut);

    const double inv_sqrt2 = 0.70710678118654752440084436210484903928;
    uint32_t n_finite = 0, n_subnormal = 0, n_inf = 0, n_nan = 0;

    for (uint32_t u = 0; u < 65536u; u++) {
        uint16_t h = (uint16_t)u;
        uint16_t got = roar_gelu_erf_f16_eval_lut(lut, h);
        uint16_t abs_h = (uint16_t)(h & 0x7FFFu);

        if (abs_h > 0x7C00u) {
            // NaN: must remain NaN (payload preserved).
            n_nan++;
            if ((got & 0x7FFFu) <= 0x7C00u) {
                fprintf(stderr, "FAIL NaN u=0x%04x -> got=0x%04x (not NaN)\n", u, got);
                return 1;
            }
            continue;
        }
        if (abs_h == 0x7C00u) {
            // +inf -> +inf; -inf -> 0.0 (-0.0 or +0.0).
            n_inf++;
            if (h == 0x7C00u) {
                if (got != 0x7C00u) {
                    fprintf(stderr, "FAIL +inf -> got=0x%04x\n", got);
                    return 1;
                }
            } else {
                if ((got & 0x7FFFu) != 0) {
                    fprintf(stderr, "FAIL -inf -> got=0x%04x (expected +-0.0)\n", got);
                    return 1;
                }
            }
            continue;
        }

        double x = f16_bits_to_f64(h);
        double y = 0.5 * x * (1.0 + erf(x * inv_sqrt2));
        uint16_t ref = f64_to_f16_bits_exact(y);

        if (abs_h != 0 && abs_h < 0x0400u) {
            n_subnormal++;
        }
        n_finite++;

        // Exact bit match (0 ULP), treating +0.0 and -0.0 as equal if ref is zero
        // (our table and small formula also preserve sign of zero!).
        if (got != ref) {
            if ((got & 0x7FFFu) == 0 && (ref & 0x7FFFu) == 0) {
                continue;
            }
            fprintf(stderr, "FAIL u=0x%04x (x=%.10g): got=0x%04x (%.10g) ref=0x%04x (%.10g) exact=%.17g\n",
                    u, x, got, f16_bits_to_f64(got), ref, f16_bits_to_f64(ref), y);
            return 1;
        }
    }

    assert(n_finite == 63488u);
    assert(n_subnormal == 2046u);
    assert(n_inf == 2u);
    assert(n_nan == 2046u);

    free(lut);
    printf("PASS roar-gelu-lut exhaustive 65536/65536 FP16 (0 ULP exact: %u finite incl %u subnormals, %u inf, %u NaN)\n",
           n_finite, n_subnormal, n_inf, n_nan);
    return 0;
}
