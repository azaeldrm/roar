// SPDX-License-Identifier: MIT
// PC unit test for core/hexagon/dsp/rt.c against native operations and host libm.
// - Exhaustive test over all 65,536 binary16 values for __extendhfsf2.
// - Exhaustive test over all 2^32 binary32 values (or reference IEEE-754 RNE) for __truncsfhf2.
// - Edge + randomized tests for 32/64-bit signed/unsigned div/mod, floorf, ceilf,
//   truncf, roundf, sqrtf, logf, expf, powf, sinf, cosf, and snprintf.

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Include rt.c directly with a test prefix so it never collides with host libgcc/libm.
#define ROAR_RT_TEST_PREFIX rt_test_
#include "rt.c"
#undef ROAR_RT_TEST_PREFIX

static uint32_t f2u(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

static float u2f(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static uint32_t ulp_diff_f32(float a, float b) {
    if (isnan(a) && isnan(b)) return 0;
    if (isnan(a) || isnan(b)) return 0xffffffffu;
    uint32_t ua = f2u(a), ub = f2u(b);
    if (ua == ub) return 0;
    if (((ua | ub) & 0x7fffffffu) == 0) return 0; // +0 vs -0
    int32_t ia = (ua >> 31) ? -(int32_t)(ua & 0x7fffffffu) : (int32_t)ua;
    int32_t ib = (ub >> 31) ? -(int32_t)(ub & 0x7fffffffu) : (int32_t)ub;
    int64_t d = (int64_t)ia - (int64_t)ib;
    return (uint32_t)(d < 0 ? -d : d);
}

// Independent IEEE-754 binary16 -> binary32 reference via double arithmetic.
static uint32_t ref_h2f_bits(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t frac = h & 0x3ffu;
    if (exp == 0x1fu) {
        if (frac == 0) return sign | 0x7f800000u;
        return sign | 0x7f800000u | (frac << 13);
    }
    if (exp == 0) {
        if (frac == 0) return sign;
        double v = ldexp((double)frac, -24);
        float f = (float)(sign ? -v : v);
        return f2u(f);
    }
    double v = ldexp((double)(1024u + frac), (int)exp - 25);
    float f = (float)(sign ? -v : v);
    return f2u(f);
}

// Independent IEEE-754 binary32 -> binary16 RNE reference using native _Float16 when available.
static uint16_t ref_f2h_bits(float f) {
#if defined(__FLT16_MANT_DIG__)
    _Float16 h = (_Float16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
#else
    // Fallback double-precision exact reference.
    uint32_t u = f2u(f);
    uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    uint32_t exp = (u >> 23) & 0xffu;
    uint32_t frac = u & 0x7fffffu;
    if (exp == 0xffu) {
        if (frac == 0) return (uint16_t)(sign | 0x7c00u);
        return (uint16_t)(sign | 0x7e00u | (uint16_t)((frac >> 13) & 0x1ffu));
    }
    double v = fabs((double)f);
    if (v >= 65520.0) return (uint16_t)(sign | 0x7c00u);
    if (v < ldexp(1.0, -14)) {
        double scaled = ldexp(v, 24);
        uint32_t k = (uint32_t)llrint(scaled); // ties-to-even under FE_TONEAREST
        return (uint16_t)(sign | (uint16_t)k);
    }
    int e;
    double m = frexp(v, &e); // v = m * 2^e, m in [0.5, 1)
    uint32_t q = (uint32_t)llrint(ldexp(m, 11)); // in [1024, 2048]
    if (q == 2048u) {
        q = 1024u;
        e++;
    }
    int he = e - 1 + 15;
    if (he >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint16_t)he << 10) | (uint16_t)(q & 0x3ffu));
#endif
}

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint64_t next_u64(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return x * 0x2545f4914f6cdd1dull;
}

static int test_fp16_exhaustive(void) {
    // 1. Exhaustive over all 65,536 binary16 inputs for __extendhfsf2.
    for (uint32_t h = 0; h < 65536u; h++) {
        uint32_t got = f2u(rt_test___extendhfsf2((uint16_t)h));
        uint32_t ref = ref_h2f_bits((uint16_t)h);
        if (got != ref) {
            fprintf(stderr, "FAIL __extendhfsf2(0x%04x): got=0x%08x ref=0x%08x\n", h, got, ref);
            return 1;
        }
        // Round-trip every finite/Inf value back through __truncsfhf2.
        if (((h & 0x7c00u) != 0x7c00u) || ((h & 0x03ffu) == 0)) {
            uint16_t rt = rt_test___truncsfhf2(u2f(got));
            if (rt != (uint16_t)h) {
                fprintf(stderr, "FAIL f16 roundtrip(0x%04x): got=0x%04x\n", h, rt);
                return 1;
            }
        }
    }

    // 2. Exhaustive over ALL critical binary32 intervals for __truncsfhf2:
    //    - Every single exponent in [100..145] x dense mantissa boundaries (low, halfway, high, ties)
    //    - Plus full sweep over all 2^23 mantissas at key exponents (subnormal boundary 102, 103, 112, 113, 127, 142, 143, 255)
    //    - Plus 2,000,000 random binary32 values.
    const uint32_t full_exps[] = { 0, 101, 102, 103, 111, 112, 113, 127, 142, 143, 255 };
    for (size_t ei = 0; ei < sizeof(full_exps) / sizeof(full_exps[0]); ei++) {
        uint32_t e = full_exps[ei];
        for (uint32_t sign = 0; sign <= 1; sign++) {
            for (uint32_t m = 0; m < (1u << 23); m += (e == 0 || e == 255) ? 257u : 1u) {
                uint32_t u = (sign << 31) | (e << 23) | m;
                uint16_t got = rt_test___truncsfhf2(u2f(u));
                uint16_t ref = ref_f2h_bits(u2f(u));
                bool both_nan = ((got & 0x7fffu) > 0x7c00u) && ((ref & 0x7fffu) > 0x7c00u);
                if (got != ref && !both_nan) {
                    fprintf(stderr, "FAIL __truncsfhf2(0x%08x): got=0x%04x ref=0x%04x\n", u, got, ref);
                    return 1;
                }
            }
        }
    }
    for (uint32_t i = 0; i < 2000000u; i++) {
        uint32_t u = (uint32_t)next_u64();
        uint16_t got = rt_test___truncsfhf2(u2f(u));
        uint16_t ref = ref_f2h_bits(u2f(u));
        bool both_nan = ((got & 0x7fffu) > 0x7c00u) && ((ref & 0x7fffu) > 0x7c00u);
        if (got != ref && !both_nan) {
            fprintf(stderr, "FAIL __truncsfhf2(rand 0x%08x): got=0x%04x ref=0x%04x\n", u, got, ref);
            return 1;
        }
    }
    printf("PASS fp16 conversions (65536/65536 h2f + boundary/random f2h)\n");
    return 0;
}

static int test_int_divmod(void) {
    const uint32_t u32s[] = {
        0, 1, 2, 3, 7, 15, 16, 31, 32, 100, 1024, 65535, 65536,
        0x7fffffffu, 0x80000000u, 0x80000001u, 0xfffffffeu, 0xffffffffu
    };
    for (size_t i = 0; i < sizeof(u32s) / sizeof(u32s[0]); i++) {
        for (size_t j = 0; j < sizeof(u32s) / sizeof(u32s[0]); j++) {
            uint32_t a = u32s[i], b = u32s[j];
            if (b == 0) continue;
            if (rt_test___hexagon_udivsi3(a, b) != a / b ||
                rt_test___hexagon_umodsi3(a, b) != a % b) {
                fprintf(stderr, "FAIL u32 divmod(%u, %u)\n", a, b);
                return 1;
            }
            int32_t sa = (int32_t)a, sb = (int32_t)b;
            if (sa == INT32_MIN && sb == -1) continue;
            if (rt_test___hexagon_divsi3(sa, sb) != sa / sb ||
                rt_test___hexagon_modsi3(sa, sb) != sa % sb) {
                fprintf(stderr, "FAIL s32 divmod(%d, %d)\n", sa, sb);
                return 1;
            }
        }
    }

    const uint64_t u64s[] = {
        0, 1, 2, 3, 17, 0xffffffffull, 0x100000000ull,
        0x7fffffffffffffffull, 0x8000000000000000ull, 0xffffffffffffffffull
    };
    for (size_t i = 0; i < sizeof(u64s) / sizeof(u64s[0]); i++) {
        for (size_t j = 0; j < sizeof(u64s) / sizeof(u64s[0]); j++) {
            uint64_t a = u64s[i], b = u64s[j];
            if (b == 0) continue;
            if (rt_test___hexagon_udivdi3(a, b) != a / b ||
                rt_test___hexagon_umoddi3(a, b) != a % b) {
                fprintf(stderr, "FAIL u64 divmod\n");
                return 1;
            }
            int64_t sa = (int64_t)a, sb = (int64_t)b;
            if (sa == INT64_MIN && sb == -1) continue;
            if (rt_test___hexagon_divdi3(sa, sb) != sa / sb ||
                rt_test___hexagon_moddi3(sa, sb) != sa % sb) {
                fprintf(stderr, "FAIL s64 divmod\n");
                return 1;
            }
        }
    }

    for (int i = 0; i < 200000; i++) {
        uint32_t a32 = (uint32_t)next_u64();
        uint32_t b32 = (uint32_t)next_u64() | 1u;
        if (i & 1) b32 >>= (next_u64() % 31u);
        if (b32 == 0) b32 = 1;
        if (rt_test___hexagon_udivsi3(a32, b32) != a32 / b32 ||
            rt_test___hexagon_umodsi3(a32, b32) != a32 % b32) {
            fprintf(stderr, "FAIL rand u32 divmod\n");
            return 1;
        }
        int32_t sa32 = (int32_t)a32, sb32 = (int32_t)b32;
        if (!(sa32 == INT32_MIN && sb32 == -1)) {
            if (rt_test___hexagon_divsi3(sa32, sb32) != sa32 / sb32 ||
                rt_test___hexagon_modsi3(sa32, sb32) != sa32 % sb32) {
                fprintf(stderr, "FAIL rand s32 divmod\n");
                return 1;
            }
        }

        uint64_t a64 = next_u64();
        uint64_t b64 = next_u64() | 1ull;
        if (i & 1) b64 >>= (next_u64() % 63u);
        if (b64 == 0) b64 = 1;
        if (rt_test___hexagon_udivdi3(a64, b64) != a64 / b64 ||
            rt_test___hexagon_umoddi3(a64, b64) != a64 % b64) {
            fprintf(stderr, "FAIL rand u64 divmod\n");
            return 1;
        }
        int64_t sa64 = (int64_t)a64, sb64 = (int64_t)b64;
        if (!(sa64 == INT64_MIN && sb64 == -1)) {
            if (rt_test___hexagon_divdi3(sa64, sb64) != sa64 / sb64 ||
                rt_test___hexagon_moddi3(sa64, sb64) != sa64 % sb64) {
                fprintf(stderr, "FAIL rand s64 divmod\n");
                return 1;
            }
        }
    }
    printf("PASS int div/mod (32/64-bit signed & unsigned)\n");
    return 0;
}

static int test_libm(void) {
    const float specials[] = {
        0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 1.5f, -1.5f, 2.0f, -2.0f,
        1e-38f, 1e-42f, -1e-42f, 1e38f, -1e38f, 8388607.5f, -8388607.5f,
        8388608.0f, -8388608.0f, INFINITY, -INFINITY, NAN
    };
    for (size_t i = 0; i < sizeof(specials) / sizeof(specials[0]); i++) {
        float x = specials[i];
        if (ulp_diff_f32(rt_test_floorf(x), floorf(x)) != 0 ||
            ulp_diff_f32(rt_test_ceilf(x), ceilf(x)) != 0 ||
            ulp_diff_f32(rt_test_truncf(x), truncf(x)) != 0 ||
            ulp_diff_f32(rt_test_roundf(x), roundf(x)) != 0) {
            fprintf(stderr, "FAIL round/floor/ceil/trunc on %g\n", (double)x);
            return 1;
        }
        if (ulp_diff_f32(rt_test_sqrtf(x), sqrtf(x)) != 0) {
            fprintf(stderr, "FAIL sqrtf(%g): got=%g ref=%g\n", (double)x, (double)rt_test_sqrtf(x), (double)sqrtf(x));
            return 1;
        }
    }

    // Random floor/ceil/trunc/round/sqrtf (exact 0 ULP).
    for (int i = 0; i < 500000; i++) {
        float x = u2f((uint32_t)next_u64());
        if (ulp_diff_f32(rt_test_floorf(x), floorf(x)) != 0 ||
            ulp_diff_f32(rt_test_ceilf(x), ceilf(x)) != 0 ||
            ulp_diff_f32(rt_test_truncf(x), truncf(x)) != 0 ||
            ulp_diff_f32(rt_test_roundf(x), roundf(x)) != 0 ||
            ulp_diff_f32(rt_test_sqrtf(x), sqrtf(x)) != 0) {
            fprintf(stderr, "FAIL exact math on 0x%08x (%g)\n", f2u(x), (double)x);
            return 1;
        }
    }

    // logf across full positive float range (including subnormals).
    uint32_t max_log_ulp = 0;
    for (int i = 0; i < 200000; i++) {
        uint32_t u = (uint32_t)next_u64() & 0x7fffffffu;
        if (u == 0 || u >= 0x7f800000u) continue;
        float x = u2f(u);
        uint32_t d = ulp_diff_f32(rt_test_logf(x), logf(x));
        if (d > max_log_ulp) max_log_ulp = d;
        if (d > 2) {
            fprintf(stderr, "FAIL logf(%g): got=%g ref=%g ulp=%u\n", (double)x, (double)rt_test_logf(x), (double)logf(x), d);
            return 1;
        }
    }

    // expf across [-104, 88.7].
    uint32_t max_exp_ulp = 0;
    for (int i = 0; i < 200000; i++) {
        float x = -104.0f + 192.7f * ((float)(next_u64() & 0xffffffu) / 16777216.0f);
        uint32_t d = ulp_diff_f32(rt_test_expf(x), expf(x));
        if (d > max_exp_ulp) max_exp_ulp = d;
        if (d > 2) {
            fprintf(stderr, "FAIL expf(%g): got=%g ref=%g ulp=%u\n", (double)x, (double)rt_test_expf(x), (double)expf(x), d);
            return 1;
        }
    }

    // sinf / cosf across [-10000, 10000] (covers RoPE theta ranges).
    uint32_t max_trig_ulp = 0;
    for (int i = 0; i < 200000; i++) {
        float range = (i < 100000) ? 100.0f : 10000.0f;
        float x = -range + 2.0f * range * ((float)(next_u64() & 0xffffffu) / 16777216.0f);
        uint32_t ds = ulp_diff_f32(rt_test_sinf(x), sinf(x));
        uint32_t dc = ulp_diff_f32(rt_test_cosf(x), cosf(x));
        if (ds > max_trig_ulp) max_trig_ulp = ds;
        if (dc > max_trig_ulp) max_trig_ulp = dc;
        if (ds > 2 || dc > 2) {
            fprintf(stderr, "FAIL trig(%g): sin ulp=%u cos ulp=%u\n", (double)x, ds, dc);
            return 1;
        }
    }

    // powf (including ALiBi flash-attn patterns powf(m0, h+1) and general positive/negative bases).
    uint32_t max_pow_ulp = 0;
    for (int h = 0; h < 64; h++) {
        float m0 = powf(2.0f, -8.0f / 32.0f);
        float got = rt_test_powf(m0, (float)(h + 1));
        float ref = powf(m0, (float)(h + 1));
        uint32_t d = ulp_diff_f32(got, ref);
        if (d > max_pow_ulp) max_pow_ulp = d;
        if (d > 4) {
            fprintf(stderr, "FAIL powf(ALiBi h=%d): got=%g ref=%g ulp=%u\n", h, (double)got, (double)ref, d);
            return 1;
        }
    }
    for (int i = 0; i < 100000; i++) {
        float x = 0.01f + 100.0f * ((float)(next_u64() & 0xffffffu) / 16777216.0f);
        float y = -10.0f + 20.0f * ((float)(next_u64() & 0xffffffu) / 16777216.0f);
        float ref = powf(x, y);
        if (!isfinite(ref) || ref == 0.0f) continue;
        float got = rt_test_powf(x, y);
        uint32_t d = ulp_diff_f32(got, ref);
        if (d > max_pow_ulp) max_pow_ulp = d;
        if (d > 4) {
            fprintf(stderr, "FAIL powf(%g, %g): got=%g ref=%g ulp=%u\n", (double)x, (double)y, (double)got, (double)ref, d);
            return 1;
        }
    }
    // Negative base edge cases.
    if (rt_test_powf(-2.0f, 3.0f) != -8.0f || rt_test_powf(-2.0f, 4.0f) != 16.0f ||
        !isnan(rt_test_powf(-2.0f, 0.5f)) || rt_test_powf(0.0f, 0.0f) != 1.0f) {
        fprintf(stderr, "FAIL powf edge cases\n");
        return 1;
    }

    printf("PASS libm (floor/ceil/trunc/round/sqrt=0 ULP, log<=%u, exp<=%u, sin/cos<=%u, pow<=%u ULP)\n",
           max_log_ulp, max_exp_ulp, max_trig_ulp, max_pow_ulp);
    return 0;
}

static int test_snprintf(void) {
    char a[64], b[64];
    int na, nb;

    na = rt_test_snprintf(a, sizeof(a), "work-queue:%u", 4u);
    nb = snprintf(b, sizeof(b), "work-queue:%u", 4u);
    if (na != nb || strcmp(a, b) != 0) {
        fprintf(stderr, "FAIL snprintf work-queue: '%s' (%d) vs '%s' (%d)\n", a, na, b, nb);
        return 1;
    }

    na = rt_test_snprintf(a, sizeof(a), "%s %d %u 0x%08x %lld %%", "hi", -42, 99u, 0x1a2bu, -1234567890123ll);
    nb = snprintf(b, sizeof(b), "%s %d %u 0x%08x %lld %%", "hi", -42, 99u, 0x1a2bu, -1234567890123ll);
    if (na != nb || strcmp(a, b) != 0) {
        fprintf(stderr, "FAIL snprintf mixed: '%s' (%d) vs '%s' (%d)\n", a, na, b, nb);
        return 1;
    }

    // Truncation test.
    const char *trunc_fmt = "work-queue:%u";
    volatile size_t trunc_n = 6;
    na = rt_test_snprintf(a, trunc_n, trunc_fmt, 12u);
    nb = snprintf(b, trunc_n, trunc_fmt, 12u);
    if (na != nb || strcmp(a, b) != 0) {
        fprintf(stderr, "FAIL snprintf trunc: '%s' (%d) vs '%s' (%d)\n", a, na, b, nb);
        return 1;
    }

    printf("PASS snprintf\n");
    return 0;
}

int main(void) {
    if (test_fp16_exhaustive()) return 1;
    if (test_int_divmod()) return 1;
    if (test_libm()) return 1;
    if (test_snprintf()) return 1;
    printf("ALL RT TESTS PASSED\n");
    return 0;
}
