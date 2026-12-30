/* SPDX-License-Identifier: MIT
 * Pure-C x86_64/aarch64 host emulation of Hexagon HVX (128 B) intrinsics
 * used by engine/dsp/roar_dsp/.
 * Allows compiling and testing the exact DSP *.inc sources on PC before
 * deploying to Hexagon hardware.
 */
#ifndef ROAR_HVX_HOST_EMU_H
#define ROAR_HVX_HOST_EMU_H

#include <math.h>
#include <stdint.h>
#include <string.h>

typedef union __attribute__((aligned(128))) {
    uint8_t  b[128];
    int8_t   sb[128];
    uint16_t h[64];
    int16_t  sh[64];
    uint32_t w[32];
    int32_t  sw[32];
    float    sf[32];
} HVX_Vector;

typedef HVX_Vector HVX_UVector __attribute__((aligned(1)));

typedef struct __attribute__((aligned(128))) {
    HVX_Vector v[2];
} HVX_VectorPair;

typedef struct __attribute__((aligned(128))) {
    uint8_t b[128];
} HVX_VectorPred;

static inline uint32_t roar_emu_f32_to_u32(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static inline float roar_emu_u32_to_f32(uint32_t u) {
    float x;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static inline float roar_emu_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1fu);
    uint32_t frac = (uint32_t)(h & 0x3ffu);
    if (exp == 0u) {
        if (frac == 0u) return roar_emu_u32_to_f32(sign);
        uint32_t e = 127u - 15u + 1u;
        while ((frac & 0x400u) == 0u) {
            frac <<= 1;
            e--;
        }
        frac &= 0x3ffu;
        return roar_emu_u32_to_f32(sign | (e << 23) | (frac << 13));
    }
    if (exp == 0x1fu) {
        return roar_emu_u32_to_f32(sign | 0x7f800000u | (frac << 13));
    }
    return roar_emu_u32_to_f32(sign | ((exp + 112u) << 23) | (frac << 13));
}

static inline uint16_t roar_emu_f32_to_f16_rne(float x) {
    uint32_t a = roar_emu_f32_to_u32(x);
    uint16_t sign = (uint16_t)((a >> 16) & 0x8000u);
    uint32_t abs_a = a & 0x7fffffffu;
    uint32_t exp = abs_a >> 23;
    uint32_t frac = abs_a & 0x7fffffu;
    if (exp == 0xffu && frac != 0u) return 0u;
    if (abs_a >= 0x477fe000u) return (uint16_t)(sign | 0x7bffu);
    if (exp == 0u) return sign;
    int32_t he = (int32_t)exp - 112;
    if (he >= 1) {
        uint32_t mant = frac >> 13;
        uint32_t rem  = frac & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
            mant++;
            if (mant >= 0x400u) {
                mant = 0u;
                he++;
                if (he >= 31) return (uint16_t)(sign | 0x7bffu);
            }
        }
        return (uint16_t)(sign | ((uint32_t)he << 10) | mant);
    }
    int32_t shift = 1 - he;
    if (shift > 24) return sign;
    uint32_t sig = frac | 0x800000u;
    int32_t rshift = shift + 13;
    if (rshift > 31) return sign;
    uint32_t mant = sig >> rshift;
    uint32_t mask = (1u << rshift) - 1u;
    uint32_t rem  = sig & mask;
    uint32_t half = 1u << (rshift - 1);
    if (rem > half || (rem == half && (mant & 1u))) {
        mant++;
        if (mant >= 0x400u) return (uint16_t)(sign | 0x0400u);
    }
    return (uint16_t)(sign | mant);
}

static inline HVX_Vector Q6_V_vzero(void) {
    HVX_Vector v;
    memset(&v, 0, sizeof(v));
    return v;
}

static inline HVX_Vector Q6_V_vsplat_R(int32_t rt) {
    HVX_Vector v;
    for (int i = 0; i < 32; i++) v.sw[i] = rt;
    return v;
}

static inline HVX_Vector Q6_Vb_vsplat_R(int32_t rt) {
    HVX_Vector v;
    memset(v.b, (uint8_t)(rt & 0xff), 128);
    return v;
}

static inline HVX_Vector Q6_Vh_vsplat_R(int32_t rt) {
    HVX_Vector v;
    uint16_t h = (uint16_t)(rt & 0xffff);
    for (int i = 0; i < 64; i++) v.h[i] = h;
    return v;
}

static inline HVX_Vector Q6_V_lo_W(HVX_VectorPair p) { return p.v[0]; }
static inline HVX_Vector Q6_V_hi_W(HVX_VectorPair p) { return p.v[1]; }

static inline HVX_VectorPair Q6_W_vcombine_VV(HVX_Vector hi, HVX_Vector lo) {
    HVX_VectorPair p;
    p.v[0] = lo;
    p.v[1] = hi;
    return p;
}

static inline HVX_VectorPred Q6_Q_vsetq_R(int32_t rt) {
    HVX_VectorPred q;
    int n = rt & 127;
    if (rt >= 128) n = 128;
    for (int i = 0; i < 128; i++) q.b[i] = (i < n) ? 0xffu : 0x00u;
    return q;
}

static inline HVX_VectorPred Q6_Q_vsetq2_R(int32_t rt) {
    HVX_VectorPred q;
    int n = rt & 127;
    if (n == 0) n = (rt > 0) ? 128 : 0;
    for (int i = 0; i < 128; i++) q.b[i] = (i < n) ? 0xffu : 0x00u;
    return q;
}

static inline HVX_VectorPred Q6_Q_not_Q(HVX_VectorPred a) {
    HVX_VectorPred q;
    for (int i = 0; i < 128; i++) q.b[i] = (uint8_t)~a.b[i];
    return q;
}

static inline HVX_VectorPred Q6_Q_and_QQ(HVX_VectorPred a, HVX_VectorPred b) {
    HVX_VectorPred q;
    for (int i = 0; i < 128; i++) q.b[i] = (uint8_t)(a.b[i] & b.b[i]);
    return q;
}

static inline HVX_VectorPred Q6_Q_or_QQ(HVX_VectorPred a, HVX_VectorPred b) {
    HVX_VectorPred q;
    for (int i = 0; i < 128; i++) q.b[i] = (uint8_t)(a.b[i] | b.b[i]);
    return q;
}

static inline HVX_Vector Q6_V_vand_VV(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.w[i] = a.w[i] & b.w[i];
    return r;
}

static inline HVX_Vector Q6_V_vor_VV(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.w[i] = a.w[i] | b.w[i];
    return r;
}

static inline HVX_Vector Q6_V_vxor_VV(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.w[i] = a.w[i] ^ b.w[i];
    return r;
}

static inline HVX_Vector Q6_V_vmux_QVV(HVX_VectorPred q, HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 128; i++) r.b[i] = (q.b[i] & 1u) ? a.b[i] : b.b[i];
    return r;
}

static inline HVX_Vector Q6_V_valign_VVR(HVX_Vector vu, HVX_Vector vv, int32_t rt) {
    HVX_Vector r;
    uint32_t s = (uint32_t)rt & 127u;
    for (uint32_t i = 0; i < 128u; i++) {
        uint32_t idx = i + s;
        r.b[i] = (idx < 128u) ? vv.b[idx] : vu.b[idx - 128u];
    }
    return r;
}

static inline HVX_Vector Q6_V_vlalign_VVR(HVX_Vector vu, HVX_Vector vv, int32_t rt) {
    HVX_Vector r;
    uint32_t s = (uint32_t)rt & 127u;
    uint32_t split = 128u - s;
    for (uint32_t i = 0; i < 128u; i++) {
        uint32_t idx = i + split;
        r.b[i] = (idx < 128u) ? vv.b[idx] : vu.b[idx - 128u];
    }
    return r;
}

static inline HVX_Vector Q6_V_vror_VR(HVX_Vector vu, int32_t rt) {
    HVX_Vector r;
    uint32_t s = (uint32_t)rt & 127u;
    for (uint32_t i = 0; i < 128u; i++) {
        r.b[i] = vu.b[(i + s) & 127u];
    }
    return r;
}

static inline HVX_Vector Q6_Vw_vadd_VwVw(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.sw[i] = (int32_t)((uint32_t)a.sw[i] + (uint32_t)b.sw[i]);
    return r;
}

static inline HVX_Vector Q6_Vw_vsub_VwVw(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.sw[i] = (int32_t)((uint32_t)a.sw[i] - (uint32_t)b.sw[i]);
    return r;
}

static inline HVX_Vector Q6_Vh_vadd_VhVh(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 64; i++) r.sh[i] = (int16_t)((uint16_t)a.sh[i] + (uint16_t)b.sh[i]);
    return r;
}

static inline HVX_Vector Q6_Vb_vadd_VbVb(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 128; i++) r.b[i] = (uint8_t)(a.b[i] + b.b[i]);
    return r;
}

static inline HVX_Vector Q6_Vw_vasr_VwR(HVX_Vector a, int32_t rt) {
    HVX_Vector r;
    int s = rt & 31;
    for (int i = 0; i < 32; i++) r.sw[i] = a.sw[i] >> s;
    return r;
}

static inline HVX_Vector Q6_Vw_vasl_VwR(HVX_Vector a, int32_t rt) {
    HVX_Vector r;
    int s = rt & 31;
    for (int i = 0; i < 32; i++) r.w[i] = a.w[i] << s;
    return r;
}

static inline HVX_Vector Q6_Vh_vasl_VhR(HVX_Vector a, int32_t rt) {
    HVX_Vector r;
    int s = rt & 15;
    for (int i = 0; i < 64; i++) r.h[i] = (uint16_t)(a.h[i] << s);
    return r;
}

static inline HVX_Vector Q6_Vw_vasl_VwVw(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.w[i] = a.w[i] << (b.w[i] & 31u);
    return r;
}

static inline HVX_Vector Q6_Vw_vlsr_VwR(HVX_Vector a, int32_t rt) {
    HVX_Vector r;
    int s = rt & 31;
    for (int i = 0; i < 32; i++) r.w[i] = a.w[i] >> s;
    return r;
}

static inline HVX_Vector Q6_Vw_vmax_VwVw(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.sw[i] = a.sw[i] > b.sw[i] ? a.sw[i] : b.sw[i];
    return r;
}

static inline HVX_Vector Q6_Vw_vmin_VwVw(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.sw[i] = a.sw[i] < b.sw[i] ? a.sw[i] : b.sw[i];
    return r;
}

static inline HVX_Vector Q6_Vh_vmax_VhVh(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 64; i++) r.sh[i] = a.sh[i] > b.sh[i] ? a.sh[i] : b.sh[i];
    return r;
}

static inline HVX_Vector Q6_Vh_vmin_VhVh(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 64; i++) r.sh[i] = a.sh[i] < b.sh[i] ? a.sh[i] : b.sh[i];
    return r;
}

static inline HVX_Vector Q6_Vb_vmax_VbVb(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 128; i++) r.sb[i] = a.sb[i] > b.sb[i] ? a.sb[i] : b.sb[i];
    return r;
}

static inline HVX_Vector Q6_Vb_vmin_VbVb(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 128; i++) r.sb[i] = a.sb[i] < b.sb[i] ? a.sb[i] : b.sb[i];
    return r;
}

/* Signed 16x16 multiply -> ((prod + 0x4000) >> 15) with signed int16 saturation (V6_vmpyhvsrs). */
static inline HVX_Vector Q6_Vh_vmpy_VhVh_s1_rnd_sat(HVX_Vector vu, HVX_Vector vv) {
    HVX_Vector r;
    for (int i = 0; i < 64; i++) {
        int32_t prod = (int32_t)vu.sh[i] * (int32_t)vv.sh[i];
        int32_t val = (prod + 0x4000) >> 15;
        if (val > 32767) val = 32767;
        else if (val < -32768) val = -32768;
        r.sh[i] = (int16_t)val;
    }
    return r;
}

static inline HVX_Vector Q6_Vb_vabs_Vb(HVX_Vector a) {
    HVX_Vector r;
    for (int i = 0; i < 128; i++) {
        int32_t v = (int32_t)a.sb[i];
        r.b[i] = (uint8_t)(v < 0 ? -v : v);
    }
    return r;
}

static inline HVX_Vector Q6_Vuw_vcl0_Vuw(HVX_Vector a) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        r.w[i] = (a.w[i] == 0u) ? 32u : (uint32_t)__builtin_clz(a.w[i]);
    }
    return r;
}

/* HVX byte multiply into even/odd int16 pair:
 *   lo (v[0].sh[i]) = vu.sb[2*i]   * vv.sb[2*i]
 *   hi (v[1].sh[i]) = vu.sb[2*i+1] * vv.sb[2*i+1] */
static inline HVX_VectorPair Q6_Wh_vmpy_VbVb(HVX_Vector vu, HVX_Vector vv) {
    HVX_VectorPair p;
    for (int i = 0; i < 64; i++) {
        p.v[0].sh[i] = (int16_t)((int32_t)vu.sb[2 * i] * (int32_t)vv.sb[2 * i]);
        p.v[1].sh[i] = (int16_t)((int32_t)vu.sb[2 * i + 1] * (int32_t)vv.sb[2 * i + 1]);
    }
    return p;
}

/* HVX convergent round-to-nearest-even of int16 / 256 with signed int8 saturation:
 *   vv holds even lanes (0, 2, ..., 126), vu holds odd lanes (1, 3, ..., 127). */
static inline HVX_Vector Q6_Vb_vround_VhVh_sat(HVX_Vector vu, HVX_Vector vv) {
    HVX_Vector r;
    for (int i = 0; i < 64; i++) {
        int32_t te = (int32_t)vv.sh[i] + 128;
        if ((te & 0xff) == 0) te &= ~0x100;
        te >>= 8;
        if (te > 127) te = 127; else if (te < -128) te = -128;
        r.sb[2 * i] = (int8_t)te;

        int32_t to = (int32_t)vu.sh[i] + 128;
        if ((to & 0xff) == 0) to &= ~0x100;
        to >>= 8;
        if (to > 127) to = 127; else if (to < -128) to = -128;
        r.sb[2 * i + 1] = (int8_t)to;
    }
    return r;
}

static inline HVX_Vector Q6_Vuh_vmax_VuhVuh(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 64; i++) r.h[i] = a.h[i] > b.h[i] ? a.h[i] : b.h[i];
    return r;
}

static inline HVX_Vector Q6_Vsf_vmax_VsfVsf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.sf[i] = a.sf[i] > b.sf[i] ? a.sf[i] : b.sf[i];
    return r;
}

/* Signed x Signed 4-way byte dot product into int32 word lane */
static inline HVX_Vector Q6_Vw_vrmpy_VbVb(HVX_Vector vu, HVX_Vector vv) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        int32_t s = 0;
        for (int j = 0; j < 4; j++) {
            s += (int32_t)vu.sb[4 * i + j] * (int32_t)vv.sb[4 * i + j];
        }
        r.sw[i] = s;
    }
    return r;
}

static inline HVX_Vector Q6_Vw_vrmpyacc_VwVbVb(HVX_Vector vx, HVX_Vector vu, HVX_Vector vv) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        int32_t s = vx.sw[i];
        for (int j = 0; j < 4; j++) {
            s += (int32_t)vu.sb[4 * i + j] * (int32_t)vv.sb[4 * i + j];
        }
        r.sw[i] = s;
    }
    return r;
}

/* Unsigned x Signed 4-way byte dot product into int32 word lane */
static inline HVX_Vector Q6_Vw_vrmpy_VubVb(HVX_Vector vu, HVX_Vector vv) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        int32_t s = 0;
        for (int j = 0; j < 4; j++) {
            s += (int32_t)(uint32_t)vu.b[4 * i + j] * (int32_t)vv.sb[4 * i + j];
        }
        r.sw[i] = s;
    }
    return r;
}

static inline HVX_Vector Q6_Vw_vrmpyacc_VwVubVb(HVX_Vector vx, HVX_Vector vu, HVX_Vector vv) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        int32_t s = vx.sw[i];
        for (int j = 0; j < 4; j++) {
            s += (int32_t)(uint32_t)vu.b[4 * i + j] * (int32_t)vv.sb[4 * i + j];
        }
        r.sw[i] = s;
    }
    return r;
}

/* Exact Hexagon PRM V6_vshuffvdd(Vu, Vv, Rt):
 *   offset = -Rt (power of 2 in 1..64)
 *   For chunks of size s = offset (N = 128 / s chunks per vector):
 *     dst_256[(2*c + 0) * s .. +s] = vv[c * s .. +s]
 *     dst_256[(2*c + 1) * s .. +s] = vu[c * s .. +s]
 *   For Rt = -2: lo = [vv.h[0], vu.h[0], ..., vv.h[31], vu.h[31]],
 *                hi = [vv.h[32], vu.h[32], ..., vv.h[63], vu.h[63]].
 *   Matches hmx-utils.h & XNNPACK transfer_lhs_to_vtcm. */
static inline HVX_VectorPair Q6_W_vshuff_VVR(HVX_Vector vu, HVX_Vector vv, int32_t rt) {
    HVX_VectorPair r;
    uint32_t s = (uint32_t)(-rt);
    if (s == 0u || s > 64u || (s & (s - 1u)) != 0u) {
        r.v[0] = vv;
        r.v[1] = vu;
        return r;
    }
    uint8_t dst[256];
    uint32_t n_chunks = 128u / s;
    for (uint32_t c = 0; c < n_chunks; c++) {
        memcpy(dst + (2u * c + 0u) * s, vv.b + c * s, s);
        memcpy(dst + (2u * c + 1u) * s, vu.b + c * s, s);
    }
    memcpy(r.v[0].b, dst, 128);
    memcpy(r.v[1].b, dst + 128, 128);
    return r;
}

static inline HVX_VectorPair Q6_W_vdeal_VVR(HVX_Vector vu, HVX_Vector vv, int32_t rt) {
    /* Exact inverse of vshuffvdd for Rt = -s */
    HVX_VectorPair r;
    uint32_t s = (uint32_t)(-rt);
    if (s == 0u || s > 64u || (s & (s - 1u)) != 0u) {
        r.v[0] = vv;
        r.v[1] = vu;
        return r;
    }
    uint8_t src[256];
    memcpy(src, vv.b, 128);
    memcpy(src + 128, vu.b, 128);
    uint32_t n_chunks = 128u / s;
    for (uint32_t c = 0; c < n_chunks; c++) {
        memcpy(r.v[0].b + c * s, src + (2u * c + 0u) * s, s);
        memcpy(r.v[1].b + c * s, src + (2u * c + 1u) * s, s);
    }
    return r;
}

static inline HVX_Vector Q6_V_vdeal_V(HVX_Vector v) {
    HVX_Vector r;
    for (int i = 0; i < 64; i++) {
        r.b[i] = v.b[2 * i];
        r.b[64 + i] = v.b[2 * i + 1];
    }
    return r;
}

static inline HVX_Vector Q6_V_vshuff_V(HVX_Vector v) {
    HVX_Vector r;
    for (int i = 0; i < 64; i++) {
        r.b[2 * i] = v.b[i];
        r.b[2 * i + 1] = v.b[64 + i];
    }
    return r;
}

static inline HVX_Vector Q6_Vh_vdeal_Vh(HVX_Vector v) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        r.h[i]      = v.h[2 * i];
        r.h[32 + i] = v.h[2 * i + 1];
    }
    return r;
}

static inline HVX_Vector Q6_Vh_vshuff_Vh(HVX_Vector v) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        r.h[2 * i]     = v.h[i];
        r.h[2 * i + 1] = v.h[32 + i];
    }
    return r;
}

static inline HVX_VectorPair Q6_Wh_vunpack_Vb(HVX_Vector v) {
    HVX_VectorPair r;
    for (int i = 0; i < 64; i++) {
        r.v[0].sh[i] = (int16_t)v.sb[i];
        r.v[1].sh[i] = (int16_t)v.sb[64 + i];
    }
    return r;
}

static inline HVX_VectorPair Q6_Ww_vunpack_Vh(HVX_Vector v) {
    HVX_VectorPair r;
    for (int i = 0; i < 32; i++) {
        r.v[0].sw[i] = (int32_t)v.sh[i];
        r.v[1].sw[i] = (int32_t)v.sh[32 + i];
    }
    return r;
}

static inline HVX_VectorPair Q6_Wuw_vunpack_Vuh(HVX_Vector v) {
    HVX_VectorPair r;
    for (int i = 0; i < 32; i++) {
        r.v[0].w[i] = (uint32_t)v.h[i];
        r.v[1].w[i] = (uint32_t)v.h[32 + i];
    }
    return r;
}

static inline HVX_Vector Q6_Vh_vpacke_VwVw(HVX_Vector vu, HVX_Vector vv) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        r.h[i]      = (uint16_t)(vv.w[i] & 0xffffu);
        r.h[32 + i] = (uint16_t)(vu.w[i] & 0xffffu);
    }
    return r;
}

static inline HVX_Vector Q6_Vh_vpack_VwVw_sat(HVX_Vector vu, HVX_Vector vv) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        int32_t a = vv.sw[i];
        int32_t b = vu.sw[i];
        if (a > 32767) a = 32767; else if (a < -32768) a = -32768;
        if (b > 32767) b = 32767; else if (b < -32768) b = -32768;
        r.sh[i]      = (int16_t)a;
        r.sh[32 + i] = (int16_t)b;
    }
    return r;
}

static inline HVX_Vector Q6_Vb_vpacke_VhVh(HVX_Vector vu, HVX_Vector vv) {
    HVX_Vector r;
    for (int i = 0; i < 64; i++) {
        r.b[i]      = (uint8_t)(vv.h[i] & 0xffu);
        r.b[64 + i] = (uint8_t)(vu.h[i] & 0xffu);
    }
    return r;
}

static inline HVX_Vector Q6_Vb_vpack_VhVh_sat(HVX_Vector vu, HVX_Vector vv) {
    HVX_Vector r;
    for (int i = 0; i < 64; i++) {
        int16_t a = vv.sh[i];
        int16_t b = vu.sh[i];
        if (a > 127) a = 127; else if (a < -128) a = -128;
        if (b > 127) b = 127; else if (b < -128) b = -128;
        r.sb[i]      = (int8_t)a;
        r.sb[64 + i] = (int8_t)b;
    }
    return r;
}

static inline HVX_VectorPred Q6_Q_vcmp_gt_VwVw(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPred q;
    for (int i = 0; i < 32; i++) {
        uint8_t m = a.sw[i] > b.sw[i] ? 0xffu : 0x00u;
        memset(q.b + 4 * i, m, 4);
    }
    return q;
}

static inline HVX_VectorPred Q6_Q_vcmp_gt_VuwVuw(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPred q;
    for (int i = 0; i < 32; i++) {
        uint8_t m = a.w[i] > b.w[i] ? 0xffu : 0x00u;
        memset(q.b + 4 * i, m, 4);
    }
    return q;
}

static inline HVX_VectorPred Q6_Q_vcmp_gt_VubVub(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPred q;
    for (int i = 0; i < 128; i++) q.b[i] = a.b[i] > b.b[i] ? 0xffu : 0x00u;
    return q;
}

static inline HVX_VectorPred Q6_Q_vcmp_eq_VwVw(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPred q;
    for (int i = 0; i < 32; i++) {
        uint8_t m = a.w[i] == b.w[i] ? 0xffu : 0x00u;
        memset(q.b + 4 * i, m, 4);
    }
    return q;
}

static inline HVX_Vector Q6_Vsf_equals_Vw(HVX_Vector a) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.sf[i] = (float)a.sw[i];
    return r;
}

static inline HVX_Vector Q6_Vw_equals_Vsf(HVX_Vector a) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.sw[i] = (int32_t)a.sf[i];
    return r;
}

static inline HVX_Vector Q6_Vqf32_equals_Vsf(HVX_Vector a) { return a; }
static inline HVX_Vector Q6_Vsf_equals_Vqf32(HVX_Vector a) { return a; }

static inline HVX_Vector Q6_Vqf32_vadd_Vqf32Vqf32(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.sf[i] = a.sf[i] + b.sf[i];
    return r;
}

static inline HVX_Vector Q6_Vqf32_vsub_Vqf32Vqf32(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.sf[i] = a.sf[i] - b.sf[i];
    return r;
}

static inline HVX_Vector Q6_Vqf32_vadd_VsfVsf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.sf[i] = a.sf[i] + b.sf[i];
    return r;
}

static inline HVX_Vector Q6_Vqf32_vsub_VsfVsf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.sf[i] = a.sf[i] - b.sf[i];
    return r;
}

static inline HVX_Vector Q6_Vqf32_vmpy_VsfVsf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.sf[i] = a.sf[i] * b.sf[i];
    return r;
}

static inline HVX_Vector Q6_Vqf32_vmpy_Vqf32Vqf32(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.sf[i] = a.sf[i] * b.sf[i];
    return r;
}

static inline HVX_Vector Q6_Vhf_equals_Wqf32(HVX_VectorPair p) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) {
        r.h[2 * i]     = roar_emu_f32_to_f16_rne(p.v[0].sf[i]);
        r.h[2 * i + 1] = roar_emu_f32_to_f16_rne(p.v[1].sf[i]);
    }
    return r;
}

static inline HVX_Vector Q6_Vqf32_vadd_Vqf32Vsf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 32; i++) r.sf[i] = a.sf[i] + b.sf[i];
    return r;
}

static inline HVX_VectorPair Q6_Wqf32_vmpy_VhfVhf(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPair r;
    for (int i = 0; i < 32; i++) {
        r.v[0].sf[i] = roar_emu_f16_to_f32(a.h[2 * i]) * roar_emu_f16_to_f32(b.h[2 * i]);
        r.v[1].sf[i] = roar_emu_f16_to_f32(a.h[2 * i + 1]) * roar_emu_f16_to_f32(b.h[2 * i + 1]);
    }
    return r;
}

static inline HVX_Vector Q6_Vhf_vmax_VhfVhf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 64; i++) {
        float fa = roar_emu_f16_to_f32(a.h[i]);
        float fb = roar_emu_f16_to_f32(b.h[i]);
        r.h[i] = (fa >= fb) ? a.h[i] : b.h[i];
    }
    return r;
}

static inline HVX_Vector Q6_Vhf_vmin_VhfVhf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 64; i++) {
        float fa = roar_emu_f16_to_f32(a.h[i]);
        float fb = roar_emu_f16_to_f32(b.h[i]);
        r.h[i] = (fa <= fb) ? a.h[i] : b.h[i];
    }
    return r;
}

static inline HVX_Vector Q6_Vqf16_vadd_VhfVhf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 64; i++) {
        r.h[i] = roar_emu_f32_to_f16_rne(roar_emu_f16_to_f32(a.h[i]) + roar_emu_f16_to_f32(b.h[i]));
    }
    return r;
}

static inline HVX_Vector Q6_Vqf16_vsub_VhfVhf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 64; i++) {
        r.h[i] = roar_emu_f32_to_f16_rne(roar_emu_f16_to_f32(a.h[i]) - roar_emu_f16_to_f32(b.h[i]));
    }
    return r;
}

static inline HVX_Vector Q6_Vqf16_vmpy_VhfVhf(HVX_Vector a, HVX_Vector b) {
    HVX_Vector r;
    for (int i = 0; i < 64; i++) {
        r.h[i] = roar_emu_f32_to_f16_rne(roar_emu_f16_to_f32(a.h[i]) * roar_emu_f16_to_f32(b.h[i]));
    }
    return r;
}

static inline HVX_Vector Q6_Vqf16_vmpy_Vqf16Vhf(HVX_Vector a, HVX_Vector b) {
    return Q6_Vqf16_vmpy_VhfVhf(a, b);
}

static inline HVX_Vector Q6_Vqf16_vmpy_Vqf16Vqf16(HVX_Vector a, HVX_Vector b) {
    return Q6_Vqf16_vmpy_VhfVhf(a, b);
}

static inline HVX_Vector Q6_Vqf16_vadd_Vqf16Vhf(HVX_Vector a, HVX_Vector b) {
    return Q6_Vqf16_vadd_VhfVhf(a, b);
}

static inline HVX_Vector Q6_Vqf16_vadd_Vqf16Vqf16(HVX_Vector a, HVX_Vector b) {
    return Q6_Vqf16_vadd_VhfVhf(a, b);
}

static inline HVX_Vector Q6_Vhf_equals_Vqf16(HVX_Vector a) {
    return a;
}

static inline HVX_Vector Q6_Vh_equals_Vhf(HVX_Vector a) {
    HVX_Vector r;
    for (int i = 0; i < 64; i++) {
        float f = roar_emu_f16_to_f32(a.h[i]);
        if (f >= 32767.0f) r.sh[i] = 32767;
        else if (f <= -32768.0f) r.sh[i] = -32768;
        else r.sh[i] = (int16_t)f;
    }
    return r;
}

static inline HVX_Vector Q6_Vhf_equals_Vh(HVX_Vector a) {
    HVX_Vector r;
    for (int i = 0; i < 64; i++) {
        r.h[i] = roar_emu_f32_to_f16_rne((float)a.sh[i]);
    }
    return r;
}

static inline HVX_VectorPred Q6_Q_vcmp_gt_VhfVhf(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPred q;
    for (int i = 0; i < 64; i++) {
        uint8_t m = (roar_emu_f16_to_f32(a.h[i]) > roar_emu_f16_to_f32(b.h[i])) ? 0xffu : 0x00u;
        q.b[2 * i]     = m;
        q.b[2 * i + 1] = m;
    }
    return q;
}

static inline void Q6_vscatter_RMVwV(uintptr_t base, uint32_t mu, HVX_Vector voff, HVX_Vector vw) {
    uint8_t *dst = (uint8_t *)base;
    uint32_t max_off = mu;
    for (int i = 0; i < 32; i++) {
        uint32_t off = voff.w[i];
        if (off + 3u <= max_off) {
            memcpy(dst + off, &vw.w[i], 4);
        }
    }
}

static inline void Q6_vscatter_QRMVwV(HVX_VectorPred q, uintptr_t base, uint32_t mu, HVX_Vector voff, HVX_Vector vw) {
    uint8_t *dst = (uint8_t *)base;
    uint32_t max_off = mu;
    for (int i = 0; i < 32; i++) {
        if ((q.b[4 * i] & 1u) != 0u) {
            uint32_t off = voff.w[i];
            if (off + 3u <= max_off) {
                memcpy(dst + off, &vw.w[i], 4);
            }
        }
    }
}

#endif /* ROAR_HVX_HOST_EMU_H */
