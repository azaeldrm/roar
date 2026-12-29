/* SPDX-License-Identifier: MIT
 * Freestanding single-precision math, IEEE-754 FP16 <-> FP32 conversion, and
 * unrolled copy/zero helpers for Roar Hexagon DSP.
 * Safe under -nostdlib -ffreestanding -ffinite-math-only with zero libm imports.
 */
#ifndef ROAR_DSP_MATH_INC
#define ROAR_DSP_MATH_INC

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

static inline uint32_t rt_f32_to_u32(float x) {
    uint32_t u;
    __builtin_memcpy(&u, &x, sizeof(u));
    return u;
}

static inline float rt_u32_to_f32(uint32_t u) {
    float x;
    __builtin_memcpy(&x, &u, sizeof(x));
    return x;
}

#ifdef __hexagon__
/* Emit compiler-rt integer division and half conversion locally (hidden visibility)
 * so the DSP .so imports zero libgcc/libm math helpers. */
#define RT_SYM(name) name
#include "rt_div.inc"
#include "rt_half.inc"
#undef RT_SYM
#endif

/* Exact IEEE-754 FP16 -> FP32 including all 2,046 subnormals (critical for Cohere's
 * 41% < 2^-14 Q8_0 scales). */
static inline float roar_f16_to_f32_ieee(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1fu);
    uint32_t frac = (uint32_t)(h & 0x3ffu);
    if (exp == 0u) {
        if (frac == 0u) {
            return rt_u32_to_f32(sign);
        }
        uint32_t e = 127u - 15u + 1u; /* 113 */
        while ((frac & 0x400u) == 0u) {
            frac <<= 1;
            e--;
        }
        frac &= 0x3ffu;
        return rt_u32_to_f32(sign | (e << 23) | (frac << 13));
    }
    if (exp == 0x1fu) {
        return rt_u32_to_f32(sign | 0x7f800000u | (frac << 13));
    }
    return rt_u32_to_f32(sign | ((exp + 112u) << 23) | (frac << 13));
}

/* Round-to-nearest-even FP32 -> FP16 clamping overflow to +-65504.0f (0x7bff/0xfbff)
 * and mapping NaN to 0, with zero NaN traps under -ffinite-math-only. */
static inline uint16_t roar_f32_to_f16_rne(float x) {
    uint32_t a = rt_f32_to_u32(x);
    uint16_t sign = (uint16_t)((a >> 16) & 0x8000u);
    uint32_t abs_a = a & 0x7fffffffu;
    uint32_t exp = abs_a >> 23;
    uint32_t frac = abs_a & 0x7fffffu;

    /* NaN -> +0 (avoid NaN traps) */
    if (exp == 0xffu && frac != 0u) {
        return 0u;
    }
    /* Clamp >= 65504.0 (0x477fe000) to 0x7bff (65504.0) */
    if (abs_a >= 0x477fe000u) {
        return (uint16_t)(sign | 0x7bffu);
    }
    if (exp == 0u) {
        return sign;
    }
    int32_t he = (int32_t)exp - 112;
    if (he >= 1) {
        uint32_t mant = frac >> 13;
        uint32_t rem  = frac & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
            mant++;
            if (mant >= 0x400u) {
                mant = 0u;
                he++;
                if (he >= 31) {
                    return (uint16_t)(sign | 0x7bffu);
                }
            }
        }
        return (uint16_t)(sign | ((uint32_t)he << 10) | mant);
    }
    /* Subnormal or underflow */
    int32_t shift = 1 - he; /* >= 1 */
    if (shift > 24) {
        return sign;
    }
    uint32_t sig = frac | 0x800000u; /* 24-bit significand */
    int32_t rshift = shift + 13;     /* >= 14 */
    if (rshift > 31) {
        return sign;
    }
    uint32_t mant = sig >> rshift;
    uint32_t mask = (1u << rshift) - 1u;
    uint32_t rem  = sig & mask;
    uint32_t half = 1u << (rshift - 1);
    if (rem > half || (rem == half && (mant & 1u))) {
        mant++;
        if (mant >= 0x400u) {
            return (uint16_t)(sign | 0x0400u); /* smallest normal */
        }
    }
    return (uint16_t)(sign | mant);
}

static inline float roar_fabsf(float x) {
    return rt_u32_to_f32(rt_f32_to_u32(x) & 0x7fffffffu);
}

static inline float roar_roundf(float x) {
    uint32_t u = rt_f32_to_u32(x);
    int32_t e = (int32_t)((u >> 23) & 0xffu) - 127;
    if (e >= 23) return x;
    if (e < -1)  return rt_u32_to_f32(u & 0x80000000u);
    if (e == -1) return (u >> 31) ? -1.0f : 1.0f;
    uint32_t half = 1u << (22 - e);
    uint32_t mask = (1u << (23 - e)) - 1u;
    return rt_u32_to_f32((u + half) & ~mask);
}

static inline float roar_truncf(float x) {
    uint32_t u = rt_f32_to_u32(x);
    int32_t e = (int32_t)((u >> 23) & 0xffu) - 127;
    if (e >= 23) return x;
    if (e < 0)   return rt_u32_to_f32(u & 0x80000000u);
    uint32_t mask = (1u << (23 - e)) - 1u;
    return rt_u32_to_f32(u & ~mask);
}

static inline float roar_ldexpf_pow2(float x, int32_t k) {
    if (k > 127) {
        x *= rt_u32_to_f32(0x7f000000u);
        k -= 127;
        if (k > 127) return rt_u32_to_f32(0x7f7fffffu);
    } else if (k < -126) {
        x *= rt_u32_to_f32(0x00800000u);
        k += 126;
        if (k < -126) return 0.0f;
    }
    return x * rt_u32_to_f32((uint32_t)(k + 127) << 23);
}

/* Exact IEEE-754 finite round-to-nearest-even sqrtf (pure integer, zero libm). */
static inline float roar_sqrtf(float x) {
    uint32_t u = rt_f32_to_u32(x);
    uint32_t sign = u >> 31;
    uint32_t exp  = (u >> 23) & 0xffu;
    uint32_t frac = u & 0x7fffffu;
    if ((exp == 0u && frac == 0u) || sign != 0u) {
        return 0.0f;
    }
    int32_t e;
    uint32_t m;
    if (exp == 0u) {
        int lz = __builtin_clz(frac) - 8;
        m = frac << lz;
        e = 1 - 127 - lz;
    } else {
        m = frac | 0x800000u;
        e = (int32_t)exp - 127;
    }
    if (e & 1) {
        m <<= 1;
        e -= 1;
    }
    int32_t out_exp = (e >> 1) + 127;
    uint64_t rem = (uint64_t)m << 27;
    uint64_t q = 0u;
    uint64_t bit = 1ull << 50;
    while (bit != 0u) {
        uint64_t trial = q + bit;
        if (rem >= trial) {
            rem -= trial;
            q = trial + bit;
        }
        q >>= 1;
        bit >>= 2;
    }
    uint32_t q32 = (uint32_t)q;
    uint32_t lsb = (q32 >> 2) & 1u;
    uint32_t grs = ((q32 & 3u) << 1) | (rem != 0u ? 1u : 0u);
    uint32_t mant = q32 >> 2;
    if (grs > 4u || (grs == 4u && lsb)) {
        mant++;
        if (mant == 0x1000000u) {
            mant >>= 1;
            out_exp++;
        }
    }
    return rt_u32_to_f32(((uint32_t)out_exp << 23) | (mant & 0x7fffffu));
}

static inline float roar_rsqrtf(float x) {
    if (x <= 0.0f) return 0.0f;
    return 1.0f / roar_sqrtf(x);
}

/* Accurate single-precision expf (< 1e-6 rel error, clamps safely under -ffinite-math-only). */
static inline float roar_expf(float x) {
    if (x >= 88.0f)  return rt_u32_to_f32(0x7f7fffffu); /* FLT_MAX (safe finite) */
    if (x <= -103.0f) return 0.0f;
    const float INV_LN2 = 1.4426950408889634f;
    const float LN2_HI  = 0.693145751953125f;
    const float LN2_LO  = 1.428606765330187e-6f;
    float kf = roar_roundf(x * INV_LN2);
    int32_t k = (int32_t)kf;
    float r = (x - kf * LN2_HI) - kf * LN2_LO;
    float r2 = r * r;
    float p = 1.0f + r + r2 * (0.5f + r * (0.1666666716337204f +
              r * (0.0416666679084301f + r * (0.008333333767950535f +
              r * (0.0013888889225199819f + r * 0.00019841270113829523f)))));
    return roar_ldexpf_pow2(p, k);
}

static inline float roar_sigmoidf(float x) {
    if (x >= 0.0f) {
        float e = roar_expf(-x);
        return 1.0f / (1.0f + e);
    }
    float e = roar_expf(x);
    return e / (1.0f + e);
}

static inline float roar_siluf(float x) {
    return x * roar_sigmoidf(x);
}

/* Dekker split/two_sum helpers for accurate Cody-Waite trig without doubles. */
static inline void roar_split_f32(float a, float *hi, float *lo) {
    *hi = rt_u32_to_f32(rt_f32_to_u32(a) & 0xfffff000u);
    *lo = a - *hi;
}

static inline void roar_two_sum(float a, float b, float *s, float *e) {
    float t = a + b;
    float v = t - a;
    *s = t;
    *e = (a - (t - v)) + (b - v);
}

static inline int32_t roar_trig_reduce(float x, float *r_hi, float *r_lo) {
    const float INV_PI2 = 0.6366197723675814f;
    const float PI2_1   = 0x1.920000p+0f;
    const float PI2_2   = 0x1.fb0000p-12f;
    const float PI2_3   = 0x1.510000p-22f;
    const float PI2_4   = 0x1.0b4612p-34f;
    while (roar_fabsf(x) > 16384.0f) {
        float n2pi = roar_truncf(x * 0.15915494309189535f);
        float nh, nl;
        roar_split_f32(n2pi, &nh, &nl);
        x = (((((x - nh * (4.0f * PI2_1)) - nl * (4.0f * PI2_1))
               - nh * (4.0f * PI2_2)) - nl * (4.0f * PI2_2))
               - nh * (4.0f * PI2_3)) - nl * (4.0f * PI2_3)
               - n2pi * (4.0f * PI2_4);
    }
    float kf = roar_roundf(x * INV_PI2);
    int32_t k = (int32_t)kf;
    float t1 = x - kf * PI2_1;
    float t2 = t1 - kf * PI2_2;
    float s, e;
    roar_two_sum(t2, -(kf * PI2_3), &s, &e);
    roar_two_sum(s, e - kf * PI2_4, r_hi, r_lo);
    return k;
}

static inline float roar_sin_poly(float r, float r_lo) {
    float r2 = r * r;
    float poly = r * r2 * (-0.1666666716337204f +
                 r2 * (0.008333333767950535f +
                 r2 * (-0.00019841270113829523f +
                 r2 * 2.7557318844628753e-6f)));
    return r + (r_lo + poly);
}

static inline float roar_cos_poly(float r, float r_lo) {
    float r2 = r * r;
    float poly = r2 * (-0.5f +
                 r2 * (0.0416666679084301f +
                 r2 * (-0.0013888889225199819f +
                 r2 * (2.4801587642286904e-5f -
                 r2 * 2.7557318844628753e-7f))));
    return 1.0f + (poly - r * r_lo);
}

static inline float roar_sinf(float x) {
    uint32_t ax = rt_f32_to_u32(x) & 0x7fffffffu;
    if (ax == 0u) return x;
    float r, r_lo;
    int32_t k = roar_trig_reduce(x, &r, &r_lo);
    switch (k & 3) {
        case 0:  return  roar_sin_poly(r, r_lo);
        case 1:  return  roar_cos_poly(r, r_lo);
        case 2:  return -roar_sin_poly(r, r_lo);
        default: return -roar_cos_poly(r, r_lo);
    }
}

static inline float roar_cosf(float x) {
    float r, r_lo;
    int32_t k = roar_trig_reduce(x, &r, &r_lo);
    switch (k & 3) {
        case 0:  return  roar_cos_poly(r, r_lo);
        case 1:  return -roar_sin_poly(r, r_lo);
        case 2:  return -roar_cos_poly(r, r_lo);
        default: return  roar_sin_poly(r, r_lo);
    }
}

/* Freestanding natural logf for positive finite x (zero libm imports, rel err < 2e-7). */
static inline float roar_logf(float x) {
    if (x <= 0.0f) return -88.0f;
    uint32_t u = rt_f32_to_u32(x);
    int32_t e = (int32_t)((u >> 23) & 0xffu) - 127;
    if ((u >> 23) == 0u) {
        float norm = x * 16777216.0f;
        u = rt_f32_to_u32(norm);
        e = (int32_t)((u >> 23) & 0xffu) - 127 - 24;
    }
    uint32_t mant = (u & 0x7fffffu) | 0x3f800000u; /* [1.0, 2.0) */
    float m = rt_u32_to_f32(mant);
    if (m > 1.41421356f) {
        m *= 0.5f;
        e += 1;
    }
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float p = 0.11111111f;
    p = p * t2 + 0.14285714f;
    p = p * t2 + 0.20000000f;
    p = p * t2 + 0.33333334f;
    p = p * t2 + 1.0f;
    return 2.0f * t * p + (float)e * 0.69314718056f;
}

static inline float roar_powf(float base, float exp_v) {
    if (exp_v == 0.0f) return 1.0f;
    if (base <= 0.0f) return 0.0f;
    return roar_expf(exp_v * roar_logf(base));
}

/* Exact power-of-2 scale s = 2^e so amax / s in [1.0, 2.0) (s=1, inv=1 if amax==0).
 * Clamps e to [-120, 120] so both s and inv_s are exact normal FP32 floats. */
static inline void roar_pow2_scale_for_max(float amax, float *scale_out, float *inv_scale_out) {
    uint32_t u = rt_f32_to_u32(amax) & 0x7fffffffu;
    if (u == 0u) {
        *scale_out = 1.0f;
        *inv_scale_out = 1.0f;
        return;
    }
    int32_t e = (int32_t)(u >> 23) - 127;
    if (u < 0x00800000u) {
        /* Subnormal amax: normalize */
        float norm = amax * 16777216.0f;
        e = (int32_t)((rt_f32_to_u32(norm) >> 23) & 0xffu) - 127 - 24;
    }
    if (e < -120) e = -120;
    if (e > 120)  e = 120;
    *scale_out     = rt_u32_to_f32((uint32_t)(e + 127) << 23);
    *inv_scale_out = rt_u32_to_f32((uint32_t)(-e + 127) << 23);
}

/* Unrolled copy/zero helpers preventing LLVM LoopIdiomRecognize from emitting
 * unexpected memcpy@plt / memset@plt calls in hot loops. */
static inline void roar_memcpy_u8(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    while (n >= 32u) {
        uint64_t a0, a1, a2, a3;
        __builtin_memcpy(&a0, s +  0, 8);
        __builtin_memcpy(&a1, s +  8, 8);
        __builtin_memcpy(&a2, s + 16, 8);
        __builtin_memcpy(&a3, s + 24, 8);
        __builtin_memcpy(d +  0, &a0, 8);
        __builtin_memcpy(d +  8, &a1, 8);
        __builtin_memcpy(d + 16, &a2, 8);
        __builtin_memcpy(d + 24, &a3, 8);
        d += 32u;
        s += 32u;
        n -= 32u;
        __asm__ volatile("" : "+r"(d), "+r"(s) :: "memory");
    }
    while (n >= 8u) {
        uint64_t a0;
        __builtin_memcpy(&a0, s, 8);
        __builtin_memcpy(d, &a0, 8);
        d += 8u;
        s += 8u;
        n -= 8u;
    }
    while (n > 0u) {
        *d++ = *s++;
        n--;
    }
}

static inline void roar_memset_zero(void *dst, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint64_t z = 0u;
    while (n >= 32u) {
        __builtin_memcpy(d +  0, &z, 8);
        __builtin_memcpy(d +  8, &z, 8);
        __builtin_memcpy(d + 16, &z, 8);
        __builtin_memcpy(d + 24, &z, 8);
        d += 32u;
        n -= 32u;
        __asm__ volatile("" : "+r"(d) :: "memory");
    }
    while (n >= 8u) {
        __builtin_memcpy(d, &z, 8);
        d += 8u;
        n -= 8u;
    }
    while (n > 0u) {
        *d++ = 0u;
        n--;
    }
}

/* Prefetch helpers (real Hexagon l2fetch on DSP, no-op on host-sim).
 *
 * Hexagon ISA encodings:
 *  - 32-bit l2fetch(Rs, Rt): Rt = (width_bytes << 16) | (stride_bytes << 8) | height
 *    (for 1D fetch: width = 128, stride = 128, height = ceil(bytes/128) clamped to 1..255).
 *  - 64-bit Q6_l2fetch_AP(addr, Rtt): Rtt = (stride << 32) | (width << 16) | height
 *    (NOTE: height is in bits [15:0], NOT << 8!).
 */
static inline void roar_l2fetch_1d(const void *addr, uint32_t bytes) {
#ifdef __hexagon__
    uint32_t h = (bytes + 127u) >> 7;
    if (h == 0u) return;
    if (h > 255u) h = 255u;
    uint32_t cfg = (128u << 16) | (128u << 8) | h;
    __asm__ volatile("l2fetch(%0, %1)" :: "r"(addr), "r"(cfg));
#else
    (void)addr; (void)bytes;
#endif
}

static inline void roar_l2fetch_2d(const void *addr, uint32_t width, uint32_t stride, uint32_t height) {
#ifdef __hexagon__
    if (width == 0u || height == 0u || stride > 65535u) return;
    if (width > 65535u) width = 65535u;
    if (height > 65535u) height = 65535u;
    uint64_t cfg = ((uint64_t)stride << 32) | ((uint64_t)width << 16) | (uint64_t)height;
    __asm__ volatile("l2fetch(%0, %1)" :: "r"(addr), "r"(cfg));
#else
    (void)addr; (void)width; (void)stride; (void)height;
#endif
}

static inline void roar_l2fetch(const void *addr, uint32_t width, uint32_t height, uint32_t stride) {
    roar_l2fetch_2d(addr, width, stride, height);
}

#endif /* ROAR_DSP_MATH_INC */
