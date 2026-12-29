// Part of rt.c.

// ---------------------------------------------------------------------------
// Single-precision libm helpers (pure float + integer arithmetic, no double)
// ---------------------------------------------------------------------------

float RT_SYM(fabsf)(float x) {
    return rt_u32_to_f32(rt_f32_to_u32(x) & 0x7fffffffu);
}

float RT_SYM(copysignf)(float x, float y) {
    return rt_u32_to_f32((rt_f32_to_u32(x) & 0x7fffffffu) | (rt_f32_to_u32(y) & 0x80000000u));
}

float RT_SYM(truncf)(float x) {
    uint32_t u = rt_f32_to_u32(x);
    int e = (int)((u >> 23) & 0xffu) - 127;
    if (e >= 23) {
        return x;
    }
    if (e < 0) {
        return rt_u32_to_f32(u & 0x80000000u);
    }
    uint32_t mask = (1u << (23 - e)) - 1u;
    return rt_u32_to_f32(u & ~mask);
}

float RT_SYM(floorf)(float x) {
    uint32_t u = rt_f32_to_u32(x);
    int e = (int)((u >> 23) & 0xffu) - 127;
    if (e >= 23) {
        return x;
    }
    if (e < 0) {
        if ((u & 0x7fffffffu) == 0) {
            return x; // preserve +0.0 and -0.0
        }
        return (u >> 31) ? -1.0f : 0.0f;
    }
    uint32_t mask = (1u << (23 - e)) - 1u;
    if ((u & mask) == 0) {
        return x;
    }
    if (u >> 31) {
        u += (1u << (23 - e));
    }
    return rt_u32_to_f32(u & ~mask);
}

float RT_SYM(ceilf)(float x) {
    uint32_t u = rt_f32_to_u32(x);
    int e = (int)((u >> 23) & 0xffu) - 127;
    if (e >= 23) {
        return x;
    }
    if (e < 0) {
        if ((u & 0x7fffffffu) == 0) {
            return x;
        }
        return (u >> 31) ? -0.0f : 1.0f;
    }
    uint32_t mask = (1u << (23 - e)) - 1u;
    if ((u & mask) == 0) {
        return x;
    }
    if (!(u >> 31)) {
        u += (1u << (23 - e));
    }
    return rt_u32_to_f32(u & ~mask);
}

float RT_SYM(roundf)(float x) {
    uint32_t u = rt_f32_to_u32(x);
    int e = (int)((u >> 23) & 0xffu) - 127;
    if (e >= 23) {
        return x;
    }
    if (e < -1) {
        return rt_u32_to_f32(u & 0x80000000u);
    }
    if (e == -1) {
        return (u >> 31) ? -1.0f : 1.0f;
    }
    uint32_t half = 1u << (22 - e);
    uint32_t mask = (1u << (23 - e)) - 1u;
    u += half;
    return rt_u32_to_f32(u & ~mask);
}

float RT_SYM(fmaxf)(float x, float y) {
    if (x != x) return y;
    if (y != y) return x;
    if (x == 0.0f && y == 0.0f) {
        return (rt_f32_to_u32(x) & 0x80000000u) ? y : x;
    }
    return x > y ? x : y;
}

float RT_SYM(fminf)(float x, float y) {
    if (x != x) return y;
    if (y != y) return x;
    if (x == 0.0f && y == 0.0f) {
        return (rt_f32_to_u32(x) & 0x80000000u) ? x : y;
    }
    return x < y ? x : y;
}

// Exact IEEE-754 round-to-nearest-even binary32 sqrt using integer digit-by-digit root.
float RT_SYM(sqrtf)(float x) {
    uint32_t u = rt_f32_to_u32(x);
    uint32_t sign = u >> 31;
    int32_t exp = (int32_t)((u >> 23) & 0xffu);
    uint32_t frac = u & 0x7fffffu;

    if (exp == 0xff) {
        if (frac != 0) {
            return x + x; // quiet NaN
        }
        return sign ? __builtin_nanf("") : x; // -Inf -> NaN, +Inf -> +Inf
    }
    if (exp == 0 && frac == 0) {
        return x; // +0.0 -> +0.0, -0.0 -> -0.0
    }
    if (sign) {
        return __builtin_nanf("");
    }

    int32_t e;
    uint32_t m;
    if (exp == 0) {
        int lz = __builtin_clz(frac) - 8;
        m = frac << lz;
        e = 1 - 127 - lz;
    } else {
        m = frac | 0x800000u;
        e = exp - 127;
    }

    // Make exponent even: m in [2^23, 2^25).
    if (e & 1) {
        m <<= 1;
        e -= 1;
    }
    int32_t out_exp = (e >> 1) + 127;

    // Shift m by 27 bits so radicand is in [2^50, 2^52) and integer sqrt q is in [2^25, 2^26).
    // Bit 25 is implicit 1, bits 24..2 are 23 fraction bits, bit 1 is guard, bit 0 is round.
    uint64_t rem = (uint64_t)m << 27;
    uint64_t q = 0;
    uint64_t bit = 1ull << 50;
    while (bit != 0) {
        uint64_t trial = q + bit;
        if (rem >= trial) {
            rem -= trial;
            q = trial + bit;
        }
        q >>= 1;
        bit >>= 2;
    }

    // q is 26-bit root (1.23 + 2 extra bits). Round to nearest, ties to even.
    // Exactness: sticky = (rem != 0).
    uint32_t q32 = (uint32_t)q;
    uint32_t lsb = (q32 >> 2) & 1u;
    uint32_t grs = ((q32 & 3u) << 1) | (rem != 0 ? 1u : 0u);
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

// Helper: split float into exact 12-bit hi + lo for double-free float-pair arithmetic (Dekker).
static inline void rt_split_f32(float a, float *hi, float *lo) {
    uint32_t u = rt_f32_to_u32(a) & 0xfffff000u;
    *hi = rt_u32_to_f32(u);
    *lo = a - *hi;
}

static inline void rt_two_sum(float a, float b, float *s, float *e) {
    float t = a + b;
    float v = t - a;
    *s = t;
    *e = (a - (t - v)) + (b - v);
}

static inline void rt_two_prod(float a, float b, float *p, float *e) {
    float ah, al, bh, bl;
    rt_split_f32(a, &ah, &al);
    rt_split_f32(b, &bh, &bl);
    float prod = a * b;
    *p = prod;
    *e = ((ah * bh - prod) + ah * bl + al * bh) + al * bl;
}

// Compute log(m) for m in [sqrt(0.5), sqrt(2)] with high precision as float-pair (hi, lo).
static inline void rt_log_reduced(float m, float *hi_out, float *lo_out) {
    // t = (m - 1) / (m + 1), |t| < 0.171573.
    // ln(m) = 2*t + (2/3)*t^3 + (2/5)*t^5 + ...
    float num = m - 1.0f; // exact by Sterbenz lemma for m in [0.5, 2]
    float den_hi, den_lo;
    rt_two_sum(1.0f, m, &den_hi, &den_lo);
    float t = num / den_hi;
    float td_hi, td_lo;
    rt_two_prod(t, den_hi, &td_hi, &td_lo);
    float t_lo = (((num - td_hi) - td_lo) - t * den_lo) / den_hi;

    float t2_hi, t2_lo;
    rt_two_prod(t, t, &t2_hi, &t2_lo);
    float t3_hi, t3_lo;
    rt_two_prod(t, t2_hi, &t3_hi, &t3_lo);
    t3_lo += t * t2_lo + 3.0f * t2_hi * t_lo;

    // 2/3 split: 0.6666666865348816 + (-1.9868214925130208e-8).
    float c3_hi, c3_lo;
    rt_two_prod(t3_hi, 0.6666666865348816f, &c3_hi, &c3_lo);
    c3_lo += t3_hi * (-1.9868214925130208e-8f) + t3_lo * 0.6666666865348816f;

    float tail = c3_lo + t3_hi * t2_hi * (0.4000000059604645f +
                 t2_hi * (0.2857142984867096f + t2_hi * (0.2222222238779068f +
                 t2_hi * 0.1818181872367859f)));

    float s1, e1, s2, e2;
    rt_two_sum(2.0f * t, c3_hi, &s1, &e1);
    rt_two_sum(s1, e1 + 2.0f * t_lo + tail, &s2, &e2);
    *hi_out = s2;
    *lo_out = e2;
}

float RT_SYM(logf)(float x) {
    uint32_t u = rt_f32_to_u32(x);
    if ((u & 0x7fffffffu) == 0) {
        return -__builtin_inff();
    }
    if (u >> 31) {
        return (u & 0x7fffffffu) > 0x7f800000u ? x : __builtin_nanf("");
    }
    if (u >= 0x7f800000u) {
        return x; // +Inf or +NaN
    }
    if (u == 0x3f800000u) {
        return 0.0f;
    }

    int32_t e;
    if ((u >> 23) == 0) {
        // Subnormal: multiply by 2^24 to normalize.
        u = rt_f32_to_u32(x * 16777216.0f);
        e = (int32_t)(u >> 23) - 127 - 24;
    } else {
        e = (int32_t)(u >> 23) - 127;
    }

    uint32_t m_bits = (u & 0x7fffffu) | 0x3f800000u;
    if (m_bits >= 0x3fb504f3u) { // sqrt(2)
        m_bits -= 0x00800000u;   // divide by 2 -> [sqrt(0.5), 1)
        e += 1;
    }
    float m = rt_u32_to_f32(m_bits);

    float lm_hi, lm_lo;
    rt_log_reduced(m, &lm_hi, &lm_lo);

    // ln(2) = 0.693145751953125 + 1.428606765330187e-6 (hi has 15 significant bits -> e*hi exact).
    const float LN2_HI = 0.693145751953125f;
    const float LN2_LO = 1.428606765330187e-6f;
    float ef = (float)e;
    float s, err;
    rt_two_sum(ef * LN2_HI, lm_hi, &s, &err);
    return s + (err + lm_lo + ef * LN2_LO);
}

static inline float rt_ldexpf_int(float x, int32_t k) {
    // Scale normal x by 2^k safely across the entire binary32 range including subnormals.
    if (k > 127) {
        x *= rt_u32_to_f32(0x7f000000u); // 2^127
        k -= 127;
        if (k > 127) {
            return __builtin_inff();
        }
    } else if (k < -126) {
        x *= rt_u32_to_f32(0x00800000u); // 2^-126
        k += 126;
        if (k < -126) {
            return 0.0f;
        }
    }
    return x * rt_u32_to_f32((uint32_t)(k + 127) << 23);
}

float RT_SYM(expf)(float x) {
    if (x != x) {
        return x;
    }
    if (x >= 88.72283935546875f) {
        return __builtin_inff();
    }
    if (x <= -103.972076416015625f) {
        return 0.0f;
    }

    // Range reduction: x = k * ln(2) + r, |r| <= ln(2)/2.
    const float INV_LN2 = 1.4426950408889634f;
    const float LN2_HI  = 0.693145751953125f;
    const float LN2_LO  = 1.428606765330187e-6f;

    float kf = RT_SYM(roundf)(x * INV_LN2);
    int32_t k = (int32_t)kf;
    float r = (x - kf * LN2_HI) - kf * LN2_LO;

    float r2 = r * r;
    float p = 1.0f + r + r2 * (0.5f + r * (0.1666666716337204f +
              r * (0.0416666679084301f + r * (0.008333333767950535f +
              r * (0.0013888889225199819f + r * 0.00019841270113829523f)))));
    return rt_ldexpf_int(p, k);
}

static inline float rt_exp2_pair(float hi, float lo) {
    // Compute 2^(hi + lo) with float-pair input for accurate powf.
    float total = hi + lo;
    if (total >= 128.0f) {
        return __builtin_inff();
    }
    if (total <= -150.0f) {
        return 0.0f;
    }
    float kf = RT_SYM(roundf)(hi);
    int32_t k = (int32_t)kf;
    float f_hi, f_lo;
    rt_two_sum(hi - kf, lo, &f_hi, &f_lo);

    // r = (f_hi + f_lo) * ln(2), |r| <= ln(2)/2.
    const float LN2_HI = 0.693145751953125f;
    const float LN2_LO = 1.428606765330187e-6f;
    float p1, e1;
    rt_two_prod(f_hi, LN2_HI, &p1, &e1);
    float r_hi, r_lo;
    rt_two_sum(p1, e1 + f_hi * LN2_LO + f_lo * LN2_HI, &r_hi, &r_lo);

    float r = r_hi;
    float r2 = r * r;
    float poly = r + r_lo + r2 * (0.5f + r * (0.1666666716337204f +
                 r * (0.0416666679084301f + r * (0.008333333767950535f +
                 r * (0.0013888889225199819f + r * 0.00019841270113829523f)))));
    return rt_ldexpf_int(1.0f + poly, k);
}

static inline bool rt_is_int_f32(float y, bool *is_odd) {
    uint32_t u = rt_f32_to_u32(y) & 0x7fffffffu;
    int32_t e = (int32_t)(u >> 23) - 127;
    if (e < 0) {
        if (u == 0) {
            *is_odd = false;
            return true;
        }
        return false;
    }
    if (e >= 24) {
        *is_odd = false;
        return e < 128; // Inf/NaN are not integers
    }
    uint32_t frac_mask = (e == 23) ? 0u : ((1u << (23 - e)) - 1u);
    if ((u & frac_mask) != 0) {
        return false;
    }
    uint32_t lsb_bit = (e == 23) ? 1u : (1u << (23 - e));
    uint32_t sig = (u & 0x7fffffu) | 0x800000u;
    *is_odd = (sig & lsb_bit) != 0;
    return true;
}

float RT_SYM(powf)(float x, float y) {
    uint32_t ux = rt_f32_to_u32(x);
    uint32_t uy = rt_f32_to_u32(y);
    uint32_t ax = ux & 0x7fffffffu;
    uint32_t ay = uy & 0x7fffffffu;

    if (ay == 0) {
        return 1.0f; // pow(x, +-0) = 1 even for NaN
    }
    if (ux == 0x3f800000u) {
        return 1.0f; // pow(+1, y) = 1 even for NaN
    }
    if (ax > 0x7f800000u || ay > 0x7f800000u) {
        return __builtin_nanf("");
    }

    bool y_odd = false;
    bool y_int = rt_is_int_f32(y, &y_odd);

    if (ax == 0) {
        if (uy >> 31) {
            return (ux >> 31) && y_odd ? -__builtin_inff() : __builtin_inff();
        }
        return (ux >> 31) && y_odd ? -0.0f : 0.0f;
    }
    if (ay == 0x7f800000u) {
        if (ax == 0x3f800000u) {
            return 1.0f; // pow(-1, +-Inf) = 1 (C99)
        }
        bool gt1 = ax > 0x3f800000u;
        bool y_neg = (uy >> 31) != 0;
        return (gt1 != y_neg) ? __builtin_inff() : 0.0f;
    }
    if (ax == 0x7f800000u) {
        bool y_neg = (uy >> 31) != 0;
        float mag = y_neg ? 0.0f : __builtin_inff();
        return ((ux >> 31) && y_odd) ? -mag : mag;
    }

    bool neg_out = false;
    if (ux >> 31) {
        if (!y_int) {
            return __builtin_nanf("");
        }
        neg_out = y_odd;
        x = -x;
        ux = ax;
    }

    int32_t e;
    if ((ux >> 23) == 0) {
        ux = rt_f32_to_u32(x * 16777216.0f);
        e = (int32_t)(ux >> 23) - 127 - 24;
    } else {
        e = (int32_t)(ux >> 23) - 127;
    }
    uint32_t m_bits = (ux & 0x7fffffu) | 0x3f800000u;
    if (m_bits >= 0x3fb504f3u) {
        m_bits -= 0x00800000u;
        e += 1;
    }
    float m = rt_u32_to_f32(m_bits);

    // log2(x) = e + log(m) * (1 / ln(2)), in float-pair precision.
    float lm_hi, lm_lo;
    rt_log_reduced(m, &lm_hi, &lm_lo);

    const float INV_LN2_HI = 1.4426950216293335f;      // exact float
    const float INV_LN2_LO = 1.9259629911266175e-8f;   // 1/ln(2) - INV_LN2_HI
    float p_hi, p_lo;
    rt_two_prod(lm_hi, INV_LN2_HI, &p_hi, &p_lo);
    float lg2_m_hi, lg2_m_lo;
    rt_two_sum(p_hi, p_lo + lm_hi * INV_LN2_LO + lm_lo * INV_LN2_HI, &lg2_m_hi, &lg2_m_lo);

    float lg2_hi, lg2_lo;
    rt_two_sum((float)e, lg2_m_hi, &lg2_hi, &lg2_lo);
    lg2_lo += lg2_m_lo;

    // Multiply y * (lg2_hi + lg2_lo) in float-pair precision.
    float prod_hi, prod_lo;
    rt_two_prod(y, lg2_hi, &prod_hi, &prod_lo);
    float exp_hi, exp_lo;
    rt_two_sum(prod_hi, prod_lo + y * lg2_lo, &exp_hi, &exp_lo);

    float res = rt_exp2_pair(exp_hi, exp_lo);
    return neg_out ? -res : res;
}

// 4-part Cody-Waite range reduction by pi/2 for sinf/cosf (no double ops).
// PI2_1, PI2_2, PI2_3 each have <= 10 significant bits so k * PI2_i is exact in
// float32 for |k| < 2^14 (|x| < ~25,735); residual of pi/2 is < 2e-18.
static inline int32_t rt_trig_reduce(float x, float *r_hi, float *r_lo) {
    const float INV_PI2 = 0.6366197723675814f;
    const float PI2_1   = 0x1.920000p+0f;   // 10 bits
    const float PI2_2   = 0x1.fb0000p-12f;  // 10 bits
    const float PI2_3   = 0x1.510000p-22f;  // 10 bits
    const float PI2_4   = 0x1.0b4612p-34f;  // 24 bits

    while (RT_SYM(fabsf)(x) > 16384.0f) {
        float n2pi = RT_SYM(truncf)(x * 0.15915494309189535f);
        float nh, nl;
        rt_split_f32(n2pi, &nh, &nl);
        x = (((((x - nh * (4.0f * PI2_1)) - nl * (4.0f * PI2_1))
               - nh * (4.0f * PI2_2)) - nl * (4.0f * PI2_2))
               - nh * (4.0f * PI2_3)) - nl * (4.0f * PI2_3)
               - n2pi * (4.0f * PI2_4);
    }

    float kf = RT_SYM(roundf)(x * INV_PI2);
    int32_t k = (int32_t)kf;
    float t1 = x - kf * PI2_1;
    float t2 = t1 - kf * PI2_2;
    float s, e;
    rt_two_sum(t2, -(kf * PI2_3), &s, &e);
    rt_two_sum(s, e - kf * PI2_4, r_hi, r_lo);
    return k;
}

static inline float rt_sin_poly(float r, float r_lo) {
    float r2 = r * r;
    float poly = r * r2 * (-0.1666666716337204f +
                 r2 * (0.008333333767950535f +
                 r2 * (-0.00019841270113829523f +
                 r2 * 2.7557318844628753e-6f)));
    return r + (r_lo + poly);
}

static inline float rt_cos_poly(float r, float r_lo) {
    float r2 = r * r;
    float poly = r2 * (-0.5f +
                 r2 * (0.0416666679084301f +
                 r2 * (-0.0013888889225199819f +
                 r2 * (2.4801587642286904e-5f -
                 r2 * 2.7557318844628753e-7f))));
    return 1.0f + (poly - r * r_lo);
}

float RT_SYM(sinf)(float x) {
    uint32_t ax = rt_f32_to_u32(x) & 0x7fffffffu;
    if (ax >= 0x7f800000u) {
        return __builtin_nanf("");
    }
    if (ax == 0) {
        return x; // preserve +-0.0f
    }
    float r, r_lo;
    int32_t k = rt_trig_reduce(x, &r, &r_lo);
    switch (k & 3) {
        case 0:  return  rt_sin_poly(r, r_lo);
        case 1:  return  rt_cos_poly(r, r_lo);
        case 2:  return -rt_sin_poly(r, r_lo);
        default: return -rt_cos_poly(r, r_lo);
    }
}

float RT_SYM(cosf)(float x) {
    uint32_t ax = rt_f32_to_u32(x) & 0x7fffffffu;
    if (ax >= 0x7f800000u) {
        return __builtin_nanf("");
    }
    float r, r_lo;
    int32_t k = rt_trig_reduce(x, &r, &r_lo);
    switch (k & 3) {
        case 0:  return  rt_cos_poly(r, r_lo);
        case 1:  return -rt_sin_poly(r, r_lo);
        case 2:  return -rt_cos_poly(r, r_lo);
        default: return  rt_sin_poly(r, r_lo);
    }
}
