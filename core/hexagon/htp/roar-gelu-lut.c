// SPDX-License-Identifier: MIT
// Exact IEEE-754 FP16 GELU_ERF LUT generator (pure float32 double-float) + HVX vgather kernel.
// Clean-room implementation using standard Dekker/Knuth double-float transforms,
// Abramowitz-Stegun / Laplace erf series & continued fraction, and Hexagon HVX vgather.
#include "roar-gelu-lut.h"

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#include <string.h>

// ---------------------------------------------------------------------------
// Pure float32 double-float (hi, lo) arithmetic (~48-bit precision, zero FP64)
// ---------------------------------------------------------------------------

typedef struct {
    float hi;
    float lo;
} roar_df_t;

static inline uint32_t roar_f32_to_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float roar_u32_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float roar_f16_bits_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) {
            return roar_u32_to_f32(sign);
        }
        // Subnormal binary16 -> normalize to binary32
        exp = 113u;
        while ((mant & 0x0400u) == 0) {
            mant <<= 1;
            exp--;
        }
        mant &= 0x03FFu;
        return roar_u32_to_f32(sign | (exp << 23) | (mant << 13));
    }
    if (exp == 31u) {
        return roar_u32_to_f32(sign | 0x7F800000u | (mant << 13));
    }
    return roar_u32_to_f32(sign | ((exp + 112u) << 23) | (mant << 13));
}

// Convert normalized double-float (hi, lo) directly to IEEE-754 binary16 round-to-nearest-even
// with zero double rounding (using lo's sign to resolve exact binary16 halfway ties).
static inline uint16_t roar_df_to_f16_bits(roar_df_t y) {
    uint32_t bits = roar_f32_to_u32(y.hi);
    uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    uint32_t exp  = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;

    int lo_dir = 0;
    if (y.lo != 0.0f) {
        int lo_neg = (y.lo < 0.0f);
        int hi_neg = (sign != 0);
        lo_dir = (lo_neg == hi_neg) ? 1 : -1;
    }

    if (exp == 0xFFu) {
        if (mant != 0) {
            return (uint16_t)(sign | 0x7E00u);
        }
        return (uint16_t)(sign | 0x7C00u);
    }

    // Normal binary16 range: |y| >= 2^-14 (f32 biased exp >= 113)
    if (exp >= 113u) {
        uint32_t h_exp = exp - 112u;
        if (h_exp >= 31u) {
            return (uint16_t)(sign | 0x7C00u);
        }
        uint32_t h_mant = mant >> 13;
        uint32_t rem    = mant & 0x1FFFu;
        int round_up = (rem > 0x1000u) ||
                       (rem == 0x1000u && (lo_dir > 0 || (lo_dir == 0 && (h_mant & 1u))));
        uint32_t res = (h_exp << 10) + h_mant + (uint32_t)round_up;
        if (res >= 0x7C00u) {
            return (uint16_t)(sign | 0x7C00u);
        }
        return (uint16_t)(sign | (uint16_t)res);
    }

    // Subnormal binary16 range: 2^-25 <= |y| < 2^-14 (f32 biased exp in [102..112])
    if (exp >= 102u) {
        uint32_t sig   = 0x00800000u | mant;
        uint32_t shift = 126u - exp; // 14..24
        uint32_t h_mant = sig >> shift;
        uint32_t half   = 1u << (shift - 1u);
        uint32_t mask   = (1u << shift) - 1u;
        uint32_t rem    = sig & mask;
        int round_up = (rem > half) ||
                       (rem == half && (lo_dir > 0 || (lo_dir == 0 && (h_mant & 1u))));
        return (uint16_t)(sign | (uint16_t)(h_mant + (uint32_t)round_up));
    }

    // Underflow (< 2^-25, strictly below half of smallest subnormal 2^-24)
    return sign;
}

static inline roar_df_t df_two_sum(float a, float b) {
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    roar_df_t r = { s, e };
    return r;
}

static inline roar_df_t df_two_prod(float a, float b) {
    // Veltkamp split (2^12 + 1 = 4097) — exact without FMA.
    float p  = a * b;
    float ca = 4097.0f * a;
    float ah = ca - (ca - a);
    float al = a - ah;
    float cb = 4097.0f * b;
    float bh = cb - (cb - b);
    float bl = b - bh;
    float e  = (((ah * bh - p) + ah * bl) + al * bh) + al * bl;
    roar_df_t r = { p, e };
    return r;
}

static inline roar_df_t df_add(roar_df_t a, roar_df_t b) {
    roar_df_t s = df_two_sum(a.hi, b.hi);
    return df_two_sum(s.hi, s.lo + (a.lo + b.lo));
}

static inline roar_df_t df_sub(roar_df_t a, roar_df_t b) {
    roar_df_t nb = { -b.hi, -b.lo };
    return df_add(a, nb);
}

static inline roar_df_t df_mul(roar_df_t a, roar_df_t b) {
    roar_df_t p = df_two_prod(a.hi, b.hi);
    return df_two_sum(p.hi, p.lo + (a.hi * b.lo + a.lo * b.hi));
}

static inline roar_df_t df_div(roar_df_t a, roar_df_t b) {
    float q1 = a.hi / b.hi;
    roar_df_t r = df_sub(a, df_mul((roar_df_t){ q1, 0.0f }, b));
    float q2 = r.hi / b.hi;
    r = df_sub(r, df_mul((roar_df_t){ q2, 0.0f }, b));
    float q3 = r.hi / b.hi;
    roar_df_t s = df_two_sum(q1, q2);
    return df_add(s, (roar_df_t){ q3, 0.0f });
}

static inline roar_df_t df_ldexp(roar_df_t a, int k) {
    // Exact power-of-2 scaling in float32 (valid for k in [-126, 127]; here k in [-30, 0]).
    uint32_t scale_bits = (uint32_t)(k + 127) << 23;
    float scale = roar_u32_to_f32(scale_bits);
    roar_df_t r = { a.hi * scale, a.lo * scale };
    return r;
}

static roar_df_t df_exp(roar_df_t x) {
    // ln(2) = 0.69314718055994530942 split into float32 (hi, lo)
    static const roar_df_t LN2_DF = { 0.693147182464599609375f, -1.90465429995776804525e-09f };
    const float inv_ln2 = 1.4426950408889634f;

    float kf = x.hi * inv_ln2;
    int k = (kf >= 0.0f) ? (int)(kf + 0.5f) : (int)(kf - 0.5f);
    roar_df_t r = df_sub(x, df_mul((roar_df_t){ (float)k, 0.0f }, LN2_DF));

    // Taylor series sum_{n=0..12} r^n / n! on |r| <= ln(2)/2 < 0.347 (error < 1e-15).
    roar_df_t term = { 1.0f, 0.0f };
    roar_df_t sum  = term;
    for (int n = 1; n <= 12; n++) {
        term = df_div(df_mul(term, r), (roar_df_t){ (float)n, 0.0f });
        sum  = df_add(sum, term);
    }
    return df_ldexp(sum, k);
}

static uint16_t roar_gelu_erf_f16_exact_entry(uint16_t u) {
    // Exact mathematical constants split into float32 (hi, lo):
    // 1 / sqrt(2)  = 0.70710678118654752440
    static const roar_df_t INV_SQRT2_DF      = { 0.707106769084930419922f,  1.21016171044792277313e-08f };
    // 2 / sqrt(pi) = 1.12837916709551257390
    static const roar_df_t TWO_OVER_SQRTPI   = { 1.12837922573089599609f,  -5.86353834222014830370e-08f };
    // 1 / sqrt(pi) = 0.56418958354775628695
    static const roar_df_t ONE_OVER_SQRTPI   = { 0.564189612865447998047f, -2.93176917111007415185e-08f };

    float xf = roar_f16_bits_to_f32(u);
    float af = (xf < 0.0f) ? -xf : xf;

    roar_df_t z    = df_mul((roar_df_t){ af, 0.0f }, INV_SQRT2_DF);
    roar_df_t zz   = df_mul(z, z);
    roar_df_t emzz = df_exp((roar_df_t){ -zz.hi, -zz.lo });

    roar_df_t y;
    if (z.hi < 1.6f) {
        // Positive-term confluent series: erf(z) = (2/sqrt(pi)) * exp(-z^2) * sum_{k>=0} (2*z^2)^k * z / (2k+1)!!
        roar_df_t two_zz = { 2.0f * zz.hi, 2.0f * zz.lo };
        roar_df_t term   = z;
        roar_df_t sum    = term;
        for (int k = 1; k <= 24; k++) {
            term = df_div(df_mul(term, two_zz), (roar_df_t){ (float)(2 * k + 1), 0.0f });
            sum  = df_add(sum, term);
        }
        roar_df_t erf_z  = df_mul(TWO_OVER_SQRTPI, df_mul(emzz, sum));
        roar_df_t one    = { 1.0f, 0.0f };
        roar_df_t factor = (xf >= 0.0f) ? df_add(one, erf_z) : df_sub(one, erf_z);
        y = df_mul((roar_df_t){ 0.5f * xf, 0.0f }, factor);
    } else {
        // Laplace continued fraction for erfc(z) (all positive terms, zero cancellation):
        // erfc(z) = (1/sqrt(pi)) * exp(-z^2) / (z + 0.5/(z + 1.0/(z + 1.5/(z + ...))))
        roar_df_t cf = { 0.0f, 0.0f };
        for (int k = 36; k >= 1; k--) {
            cf = df_div((roar_df_t){ 0.5f * (float)k, 0.0f }, df_add(z, cf));
        }
        roar_df_t erfc_z    = df_mul(ONE_OVER_SQRTPI, df_div(emzz, df_add(z, cf)));
        roar_df_t half_erfc = { 0.5f * erfc_z.hi, 0.5f * erfc_z.lo };
        roar_df_t factor    = (xf >= 0.0f) ? df_sub((roar_df_t){ 1.0f, 0.0f }, half_erfc) : half_erfc;
        y = df_mul((roar_df_t){ xf, 0.0f }, factor);
    }
    return roar_df_to_f16_bits(y);
}

void roar_gelu_erf_f16_lut_init(uint16_t lut[ROAR_GELU_ERF_LUT_ENTRIES]) {
    memset(lut, 0, ROAR_GELU_ERF_LUT_BYTES);
    const uint32_t count = (ROAR_GELU_ERF_LUT_HI - ROAR_GELU_ERF_LUT_LO) + 1u;
    for (uint32_t i = 0; i < count; i++) {
        uint16_t up = (uint16_t)(ROAR_GELU_ERF_LUT_LO + i);
        uint16_t un = (uint16_t)(0x8000u | up);
        lut[i]                          = roar_gelu_erf_f16_exact_entry(up);
        lut[ROAR_GELU_ERF_LUT_HALF + i] = roar_gelu_erf_f16_exact_entry(un);
    }
}

uint16_t roar_gelu_erf_f16_eval_lut(const uint16_t lut[ROAR_GELU_ERF_LUT_ENTRIES], uint16_t u) {
    uint16_t vabs = (uint16_t)(u & 0x7FFFu);
    uint16_t vsgn = (uint16_t)(u & 0x8000u);

    uint16_t vcl = vabs;
    if (vcl < ROAR_GELU_ERF_LUT_LO) vcl = ROAR_GELU_ERF_LUT_LO;
    if (vcl > ROAR_GELU_ERF_LUT_HI) vcl = ROAR_GELU_ERF_LUT_HI;
    uint16_t voff = (uint16_t)(vsgn | (uint16_t)((vcl - ROAR_GELU_ERF_LUT_LO) << 1));
    uint16_t vlut = lut[voff >> 1];

    uint16_t vispos = (uint16_t)((uint16_t)(~u) >> 15);
    uint16_t vsmall = (uint16_t)(vsgn | (uint16_t)((vabs + vispos) >> 1));

    uint16_t res = (vabs < ROAR_GELU_ERF_LUT_LO) ? vsmall : vlut;
    if ((int16_t)u > (int16_t)ROAR_GELU_ERF_LUT_HI || vabs > 0x7C00u) {
        res = u;
    }
    return res;
}

// ---------------------------------------------------------------------------
// Hexagon DSP storage + HVX vgather kernel
// ---------------------------------------------------------------------------

#if defined(__hexagon__)

#include <malloc.h>
#include <stdatomic.h>

#include "hex-utils.h"
#include "hvx-base.h"

static uint16_t * g_roar_gelu_erf_f16_lut = NULL;
static atomic_int g_roar_gelu_erf_f16_ready = 0;

void roar_gelu_erf_f16_lut_prepare(void) {
    if (atomic_load_explicit(&g_roar_gelu_erf_f16_ready, memory_order_acquire) == 2) {
        return;
    }
    int expected = 0;
    if (atomic_compare_exchange_strong_explicit(
            &g_roar_gelu_erf_f16_ready, &expected, 1,
            memory_order_acq_rel, memory_order_acquire)) {
        uint16_t * tbl = (uint16_t *)memalign(128, ROAR_GELU_ERF_LUT_BYTES);
        if (tbl) {
            roar_gelu_erf_f16_lut_init(tbl);
            hex_l2flush(tbl, ROAR_GELU_ERF_LUT_BYTES);
            g_roar_gelu_erf_f16_lut = tbl;
            atomic_store_explicit(&g_roar_gelu_erf_f16_ready, 2, memory_order_release);
        } else {
            atomic_store_explicit(&g_roar_gelu_erf_f16_ready, 0, memory_order_release);
        }
    } else {
        while (atomic_load_explicit(&g_roar_gelu_erf_f16_ready, memory_order_acquire) == 1) {
            __asm__ volatile("pause(#255)" ::: "memory");
        }
    }
}

const uint16_t * roar_gelu_erf_f16_lut_get(void) {
    if (atomic_load_explicit(&g_roar_gelu_erf_f16_ready, memory_order_acquire) != 2) {
        return NULL;
    }
    return g_roar_gelu_erf_f16_lut;
}

static inline HVX_Vector roar_gelu_make_voff(HVX_Vector x,
                                             HVX_Vector v_7fff, HVX_Vector v_8000,
                                             HVX_Vector v_lo,   HVX_Vector v_hi) {
    HVX_Vector vabs = Q6_V_vand_VV(x, v_7fff);
    HVX_Vector vsgn = Q6_V_vand_VV(x, v_8000);
    HVX_Vector vcl  = Q6_Vuh_vmin_VuhVuh(Q6_Vuh_vmax_VuhVuh(vabs, v_lo), v_hi);
    return Q6_V_vor_VV(vsgn, Q6_Vh_vasl_VhR(Q6_Vh_vsub_VhVh(vcl, v_lo), 1));
}

static inline HVX_Vector roar_gelu_finalize(HVX_Vector x, HVX_Vector vlut,
                                            HVX_Vector v_7fff, HVX_Vector v_8000,
                                            HVX_Vector v_lo,   HVX_Vector v_hi,
                                            HVX_Vector v_7c00) {
    HVX_Vector vabs   = Q6_V_vand_VV(x, v_7fff);
    HVX_Vector vsgn   = Q6_V_vand_VV(x, v_8000);
    HVX_Vector vispos = Q6_Vuh_vlsr_VuhR(Q6_V_vnot_V(x), 15);
    HVX_Vector vsmall = Q6_V_vor_VV(vsgn, Q6_Vuh_vlsr_VuhR(Q6_Vh_vadd_VhVh(vabs, vispos), 1));
    HVX_VectorPred q_small = Q6_Q_vcmp_gt_VuhVuh(v_lo, vabs);
    HVX_VectorPred q_pass  = Q6_Q_or_QQ(Q6_Q_vcmp_gt_VhVh(x, v_hi), Q6_Q_vcmp_gt_VuhVuh(vabs, v_7c00));
    HVX_Vector res = Q6_V_vmux_QVV(q_small, vsmall, vlut);
    return Q6_V_vmux_QVV(q_pass, x, res);
}

void roar_hvx_gelu_erf_f16_lut_aa(uint8_t * restrict dst,
                                  const uint8_t * restrict src,
                                  uint32_t n,
                                  const uint16_t * restrict lut_vtcm,
                                  uint8_t * restrict scr_vtcm) {
    const HVX_Vector * restrict vsrc = (const HVX_Vector *)src;
    HVX_Vector * restrict       vdst = (HVX_Vector *)dst;
    HVX_Vector * restrict       scr  = (HVX_Vector *)scr_vtcm;

    const size_t lut_addr = (size_t)lut_vtcm;
    const HVX_Vector v_7fff = Q6_Vh_vsplat_R(0x7FFFu);
    const HVX_Vector v_8000 = Q6_Vh_vsplat_R(0x8000u);
    const HVX_Vector v_lo   = Q6_Vh_vsplat_R(ROAR_GELU_ERF_LUT_LO);
    const HVX_Vector v_hi   = Q6_Vh_vsplat_R(ROAR_GELU_ERF_LUT_HI);
    const HVX_Vector v_7c00 = Q6_Vh_vsplat_R(0x7C00u);

    const uint32_t nvec = n / 64u;
    const uint32_t nloe = n % 64u;
    uint32_t i = 0;

    // 4-vector batched loop: issue 4 back-to-back vgather instructions, compute masks/small
    // fallbacks in the gather shadow, then 1 single hvx_gather_sync per 256 FP16 elements.
    for (; i + 4u <= nvec; i += 4u) {
        HVX_Vector x0 = vsrc[i + 0];
        HVX_Vector x1 = vsrc[i + 1];
        HVX_Vector x2 = vsrc[i + 2];
        HVX_Vector x3 = vsrc[i + 3];

        HVX_Vector o0 = roar_gelu_make_voff(x0, v_7fff, v_8000, v_lo, v_hi);
        HVX_Vector o1 = roar_gelu_make_voff(x1, v_7fff, v_8000, v_lo, v_hi);
        HVX_Vector o2 = roar_gelu_make_voff(x2, v_7fff, v_8000, v_lo, v_hi);
        HVX_Vector o3 = roar_gelu_make_voff(x3, v_7fff, v_8000, v_lo, v_hi);

        Q6_vgather_ARMVh(&scr[0], lut_addr, ROAR_GELU_ERF_LUT_MU, o0);
        Q6_vgather_ARMVh(&scr[1], lut_addr, ROAR_GELU_ERF_LUT_MU, o1);
        Q6_vgather_ARMVh(&scr[2], lut_addr, ROAR_GELU_ERF_LUT_MU, o2);
        Q6_vgather_ARMVh(&scr[3], lut_addr, ROAR_GELU_ERF_LUT_MU, o3);

        // Precompute small values and qs0..qs3 (4 predicate regs -> zero predicate spills)
        // while the 4 gathers are in flight. Compute qp0..qp3 after sync as each qs_k frees.
        HVX_Vector a0 = Q6_V_vand_VV(x0, v_7fff), s0 = Q6_V_vand_VV(x0, v_8000);
        HVX_Vector a1 = Q6_V_vand_VV(x1, v_7fff), s1 = Q6_V_vand_VV(x1, v_8000);
        HVX_Vector a2 = Q6_V_vand_VV(x2, v_7fff), s2 = Q6_V_vand_VV(x2, v_8000);
        HVX_Vector a3 = Q6_V_vand_VV(x3, v_7fff), s3 = Q6_V_vand_VV(x3, v_8000);

        HVX_Vector sm0 = Q6_V_vor_VV(s0, Q6_Vuh_vlsr_VuhR(Q6_Vh_vadd_VhVh(a0, Q6_Vuh_vlsr_VuhR(Q6_V_vnot_V(x0), 15)), 1));
        HVX_Vector sm1 = Q6_V_vor_VV(s1, Q6_Vuh_vlsr_VuhR(Q6_Vh_vadd_VhVh(a1, Q6_Vuh_vlsr_VuhR(Q6_V_vnot_V(x1), 15)), 1));
        HVX_Vector sm2 = Q6_V_vor_VV(s2, Q6_Vuh_vlsr_VuhR(Q6_Vh_vadd_VhVh(a2, Q6_Vuh_vlsr_VuhR(Q6_V_vnot_V(x2), 15)), 1));
        HVX_Vector sm3 = Q6_V_vor_VV(s3, Q6_Vuh_vlsr_VuhR(Q6_Vh_vadd_VhVh(a3, Q6_Vuh_vlsr_VuhR(Q6_V_vnot_V(x3), 15)), 1));

        HVX_VectorPred qs0 = Q6_Q_vcmp_gt_VuhVuh(v_lo, a0);
        HVX_VectorPred qs1 = Q6_Q_vcmp_gt_VuhVuh(v_lo, a1);
        HVX_VectorPred qs2 = Q6_Q_vcmp_gt_VuhVuh(v_lo, a2);
        HVX_VectorPred qs3 = Q6_Q_vcmp_gt_VuhVuh(v_lo, a3);

        hvx_gather_sync(&scr[3]);

        HVX_Vector r0 = Q6_V_vmux_QVV(qs0, sm0, scr[0]);
        HVX_Vector r1 = Q6_V_vmux_QVV(qs1, sm1, scr[1]);
        HVX_Vector r2 = Q6_V_vmux_QVV(qs2, sm2, scr[2]);
        HVX_Vector r3 = Q6_V_vmux_QVV(qs3, sm3, scr[3]);

        HVX_VectorPred qp0 = Q6_Q_or_QQ(Q6_Q_vcmp_gt_VhVh(x0, v_hi), Q6_Q_vcmp_gt_VuhVuh(a0, v_7c00));
        vdst[i + 0] = Q6_V_vmux_QVV(qp0, x0, r0);
        HVX_VectorPred qp1 = Q6_Q_or_QQ(Q6_Q_vcmp_gt_VhVh(x1, v_hi), Q6_Q_vcmp_gt_VuhVuh(a1, v_7c00));
        vdst[i + 1] = Q6_V_vmux_QVV(qp1, x1, r1);
        HVX_VectorPred qp2 = Q6_Q_or_QQ(Q6_Q_vcmp_gt_VhVh(x2, v_hi), Q6_Q_vcmp_gt_VuhVuh(a2, v_7c00));
        vdst[i + 2] = Q6_V_vmux_QVV(qp2, x2, r2);
        HVX_VectorPred qp3 = Q6_Q_or_QQ(Q6_Q_vcmp_gt_VhVh(x3, v_hi), Q6_Q_vcmp_gt_VuhVuh(a3, v_7c00));
        vdst[i + 3] = Q6_V_vmux_QVV(qp3, x3, r3);
    }

    for (; i < nvec; i++) {
        HVX_Vector x = vsrc[i];
        HVX_Vector o = roar_gelu_make_voff(x, v_7fff, v_8000, v_lo, v_hi);
        Q6_vgather_ARMVh(&scr[0], lut_addr, ROAR_GELU_ERF_LUT_MU, o);
        hvx_gather_sync(&scr[0]);
        vdst[i] = roar_gelu_finalize(x, scr[0], v_7fff, v_8000, v_lo, v_hi, v_7c00);
    }

    if (nloe) {
        HVX_Vector x = vsrc[nvec];
        HVX_Vector o = roar_gelu_make_voff(x, v_7fff, v_8000, v_lo, v_hi);
        Q6_vgather_ARMVh(&scr[0], lut_addr, ROAR_GELU_ERF_LUT_MU, o);
        hvx_gather_sync(&scr[0]);
        HVX_Vector r = roar_gelu_finalize(x, scr[0], v_7fff, v_8000, v_lo, v_hi, v_7c00);
        hvx_vec_store_a(&vdst[nvec], nloe * sizeof(uint16_t), r);
    }
}

#endif /* __hexagon__ */
