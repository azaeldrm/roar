/* SPDX-License-Identifier: MIT
 * High-throughput HVX Q8_0 SoA GEMV/GEMM, embedding lookup, and FP16-KV decode attention.
 *
 * Weight format (ROAR_DTYPE_Q8_0):
 *   qs: [rows, row_stride] int8_t  (row_stride multiple of 128, >= cols)
 *   sc: [rows, sc_stride]  uint16_t (sc_stride in BYTES, multiple of 128; (cols/32)*2 bytes/row)
 *   element(r, c) = qs[r * row_stride + c] * VTCM_F16_LUT[sc_row[c / 32]]
 *
 * Key invariants:
 *  - Uses IEEE-exact VTCM_F16_LUT for Q8_0 scales (handles Cohere's 41% < 2^-14 subnormals!).
 *  - Keeps FP32 activation scales in DDR (g_act_sc_ddr), NEVER VTCM.
 *  - Double-buffered UDMA ping-pong when rows*cols >= ROAR_UDMA_MIN_GEMV_ELEMS.
 *  - Wide HVX helpers marked ROAR_NOINLINE for 16 KB FastRPC stack discipline.
 */
#ifndef ROAR_DSP_Q8_HVX_INC
#define ROAR_DSP_Q8_HVX_INC

#ifndef ROAR_HVX_HELPERS_DEFINED
#define ROAR_HVX_HELPERS_DEFINED

static inline HVX_Vector roar_hvx_vsplat_f32(float x) {
    uint32_t u;
    __builtin_memcpy(&u, &x, sizeof(u));
    return Q6_V_vsplat_R((int32_t)u);
}

/* Exact IEEE-754 FP16 -> FP32 for all normals, subnormals, +/-0 (zero scalar VTCM LUT reads!). */
static inline HVX_Vector roar_hvx_f16u32_to_sf(HVX_Vector v_u32) {
    HVX_Vector v_sign     = Q6_Vw_vasl_VwR(Q6_V_vand_VV(v_u32, Q6_V_vsplat_R(0x8000)), 16);
    HVX_Vector v_abs      = Q6_V_vand_VV(v_u32, Q6_V_vsplat_R(0x7fff));
    HVX_VectorPred is_sub = Q6_Q_vcmp_gt_VuwVuw(Q6_V_vsplat_R(0x0400), v_abs);
    HVX_Vector v_norm     = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(v_abs, 13), Q6_V_vsplat_R(0x38000000));
    /* Exact subnormal value: abs_u16 * 2^-24 (0x33800000 = 2^-24 in FP32) */
    HVX_Vector v_sub      = Q6_Vsf_equals_Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_abs), Q6_V_vsplat_R(0x33800000)));
    return Q6_V_vor_VV(v_sign, Q6_V_vmux_QVV(is_sub, v_sub, v_norm));
}

/* Unpack 64 contiguous FP16 elements into 2 x 32 exact IEEE FP32 vectors (lo: 0..31, hi: 32..63). */
static inline HVX_VectorPair roar_hvx_f16_to_f32_pair(HVX_Vector v_hf) {
    HVX_VectorPair p_u32 = Q6_Wuw_vunpack_Vuh(v_hf);
    HVX_Vector f0 = roar_hvx_f16u32_to_sf(Q6_V_lo_W(p_u32));
    HVX_Vector f1 = roar_hvx_f16u32_to_sf(Q6_V_hi_W(p_u32));
    return Q6_W_vcombine_VV(f1, f0);
}

/* Deinterleave + convert HMX FP16 output vector [r0[0], r1[0], r0[1], r1[1], ...]
 * directly into qf32 pair (lo = r0[0..31], hi = r1[0..31]) in ONE HVX instruction!
 * Note: FTZ on FP16 subnormals (<6e-5) — ONLY for HMX FP16 matmul outputs, NEVER Q8_0 scales! */
static inline HVX_VectorPair roar_hvx_hmx_f16_to_qf32_pair(HVX_Vector v_hf) {
#if defined(__hexagon__)
    return Q6_Wqf32_vmpy_VhfVhf(v_hf, Q6_Vh_vsplat_R(0x3c00));
#else
    HVX_Vector v_dealt = Q6_Vh_vdeal_Vh(v_hf);
    HVX_VectorPair p = roar_hvx_f16_to_f32_pair(v_dealt);
    HVX_Vector z = Q6_V_vzero();
    return Q6_W_vcombine_VV(
        Q6_Vqf32_vadd_VsfVsf(Q6_V_hi_W(p), z),
        Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(p), z));
#endif
}

/* Convert 2 x 32 qf32 vectors (q0, q1) to 1 x 64 contiguous FP16 vector [q0[0..31], q1[0..31]]. */
static inline HVX_Vector roar_hvx_qf32_to_f16(HVX_Vector q0, HVX_Vector q1) {
    return Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0)));
}

/* Convert 2 x 32 IEEE FP32 vectors (v0, v1) to 1 x 64 contiguous FP16 vector [v0[0..31], v1[0..31]]. */
static inline HVX_Vector roar_hvx_f32_to_f16(HVX_Vector v0, HVX_Vector v1) {
    HVX_Vector z = Q6_V_vzero();
    HVX_Vector q0 = Q6_Vqf32_vadd_VsfVsf(v0, z);
    HVX_Vector q1 = Q6_Vqf32_vadd_VsfVsf(v1, z);
    return roar_hvx_qf32_to_f16(q0, q1);
}

/* Pairwise deal-and-add on int32 words:
 * out[0..15]  = lo[0]+lo[1], lo[2]+lo[3], ..., lo[30]+lo[31]
 * out[16..31] = hi[0]+hi[1], hi[2]+hi[3], ..., hi[30]+hi[31] */
static inline HVX_Vector roar_hvx_deal_add_w(HVX_Vector hi, HVX_Vector lo) {
    HVX_VectorPair pair = Q6_W_vdeal_VVR(hi, lo, -4);
    return Q6_Vw_vadd_VwVw(Q6_V_lo_W(pair), Q6_V_hi_W(pair));
}

/* Horizontal sum of 32 qf32 lanes (called ONCE after full row/dot completes). */
static inline float roar_hvx_hsum_qf32(HVX_Vector v_acc) {
    v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_V_vror_VR(v_acc, 64));
    v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_V_vror_VR(v_acc, 32));
    v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_V_vror_VR(v_acc, 16));
    v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_V_vror_VR(v_acc, 8));
    v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_V_vror_VR(v_acc, 4));
    HVX_Vector v_sf = Q6_Vsf_equals_Vqf32(v_acc);
    float out[32] __attribute__((aligned(128)));
    *((HVX_Vector *)(void *)out) = v_sf;
    return out[0];
}

/* Load 32 uint16_t Q8_0 scales starting at block g (multiple of 32) without ever
 * reading past the 128 B-aligned sc_stride, and convert to exact IEEE FP32. */
static inline HVX_Vector roar_hvx_load_wsc32_sf(const uint16_t *w_sc_row, uint32_t g) {
    uint32_t g_al = g & ~63u;
    HVX_Vector v_raw = *(const HVX_UVector *)(const void *)(w_sc_row + g_al);
    HVX_VectorPair p_u32 = Q6_Wuw_vunpack_Vuh(v_raw);
    HVX_Vector v_u32 = (g & 32u) ? Q6_V_hi_W(p_u32) : Q6_V_lo_W(p_u32);
    return roar_hvx_f16u32_to_sf(v_u32);
}

/* Pure-HVX IEEE FP32 exp(x) for x <= 0 (clamps x < -80 to exp(-80) ~ 1.8e-35 -> 0).
 * < 3e-7 rel error, zero divides, zero branches. */
static inline HVX_Vector roar_hvx_expf_le0_sf(HVX_Vector v_neg_in) {
    const HVX_Vector v_zero       = Q6_V_vzero();
    const HVX_Vector v_one        = roar_hvx_vsplat_f32(1.0f);
    const HVX_Vector v_inv_ln2    = roar_hvx_vsplat_f32(1.4426950408889634f);
    const HVX_Vector v_neg_ln2_hi = roar_hvx_vsplat_f32(-0.693145751953125f);
    const HVX_Vector v_neg_ln2_lo = roar_hvx_vsplat_f32(-1.428606765330187e-6f);
    const HVX_Vector v_nhalf      = roar_hvx_vsplat_f32(-0.5f);

    /* Clamp |x| <= 80.0f while forcing sign negative (caller guarantees x <= 0) */
    HVX_Vector v_abs = Q6_V_vand_VV(v_neg_in, Q6_V_vsplat_R(0x7fffffff));
    HVX_VectorPred q_tiny = Q6_Q_vcmp_gt_VwVw(v_abs, Q6_V_vsplat_R(0x42a00000)); /* |x| > 80 */
    v_abs = Q6_Vw_vmin_VwVw(v_abs, Q6_V_vsplat_R(0x42a00000));
    HVX_Vector v_neg = Q6_V_vor_VV(v_abs, Q6_V_vsplat_R((int32_t)0x80000000u));

    HVX_Vector v_z  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
        Q6_Vqf32_vmpy_VsfVsf(v_neg, v_inv_ln2), v_nhalf));
    HVX_Vector v_k  = Q6_Vw_equals_Vsf(v_z);
    HVX_Vector v_kf = Q6_Vsf_equals_Vw(v_k);

    HVX_Vector v_r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
        Q6_Vqf32_vmpy_VsfVsf(v_kf, v_neg_ln2_hi), v_neg));
    v_r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
        Q6_Vqf32_vmpy_VsfVsf(v_kf, v_neg_ln2_lo), v_r));

    HVX_Vector v_p = roar_hvx_vsplat_f32(0.008333333767950535f);
    v_p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p, v_r), roar_hvx_vsplat_f32(0.0416666679084301f)));
    v_p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p, v_r), roar_hvx_vsplat_f32(0.1666666716337204f)));
    v_p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p, v_r), roar_hvx_vsplat_f32(0.5f)));
    v_p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p, v_r), v_one));
    v_p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p, v_r), v_one));

    HVX_Vector v_pow2 = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(v_k, Q6_V_vsplat_R(127)), 23);
    HVX_Vector v_e    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_p, v_pow2));
    return Q6_V_vmux_QVV(q_tiny, v_zero, v_e);
}

/* Interleaved 2-row pure-HVX IEEE FP32 exp(x) for x <= 0.
 * Bit-for-bit identical to two calls to roar_hvx_expf_le0_sf, while keeping
 * both HVX vector pipes busy concurrently across the Horner latency chain. */
static inline void roar_hvx_expf_le0_sf_pair(
    HVX_Vector  v_in0,
    HVX_Vector  v_in1,
    HVX_Vector *v_out0,
    HVX_Vector *v_out1) {
    const HVX_Vector v_zero       = Q6_V_vzero();
    const HVX_Vector v_one        = roar_hvx_vsplat_f32(1.0f);
    const HVX_Vector v_inv_ln2    = roar_hvx_vsplat_f32(1.4426950408889634f);
    const HVX_Vector v_neg_ln2_hi = roar_hvx_vsplat_f32(-0.693145751953125f);
    const HVX_Vector v_neg_ln2_lo = roar_hvx_vsplat_f32(-1.428606765330187e-6f);
    const HVX_Vector v_nhalf      = roar_hvx_vsplat_f32(-0.5f);
    const HVX_Vector v_abs_m      = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_sgn_m      = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_80         = Q6_V_vsplat_R(0x42a00000);
    const HVX_Vector v_127        = Q6_V_vsplat_R(127);
    const HVX_Vector v_c5         = roar_hvx_vsplat_f32(0.008333333767950535f);
    const HVX_Vector v_c4         = roar_hvx_vsplat_f32(0.0416666679084301f);
    const HVX_Vector v_c3         = roar_hvx_vsplat_f32(0.1666666716337204f);
    const HVX_Vector v_c2         = roar_hvx_vsplat_f32(0.5f);

    /* Clamp |x| <= 80.0f while forcing sign negative (caller guarantees x <= 0) */
    HVX_Vector v_abs0     = Q6_V_vand_VV(v_in0, v_abs_m);
    HVX_Vector v_abs1     = Q6_V_vand_VV(v_in1, v_abs_m);
    HVX_VectorPred q_t0   = Q6_Q_vcmp_gt_VwVw(v_abs0, v_80);
    HVX_VectorPred q_t1   = Q6_Q_vcmp_gt_VwVw(v_abs1, v_80);
    v_abs0                = Q6_Vw_vmin_VwVw(v_abs0, v_80);
    v_abs1                = Q6_Vw_vmin_VwVw(v_abs1, v_80);
    HVX_Vector v_neg0     = Q6_V_vor_VV(v_abs0, v_sgn_m);
    HVX_Vector v_neg1     = Q6_V_vor_VV(v_abs1, v_sgn_m);

    /* Range reduction: k = trunc(x / ln2 - 0.5) */
    HVX_Vector v_z0  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
        Q6_Vqf32_vmpy_VsfVsf(v_neg0, v_inv_ln2), v_nhalf));
    HVX_Vector v_z1  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
        Q6_Vqf32_vmpy_VsfVsf(v_neg1, v_inv_ln2), v_nhalf));
    HVX_Vector v_k0  = Q6_Vw_equals_Vsf(v_z0);
    HVX_Vector v_k1  = Q6_Vw_equals_Vsf(v_z1);
    HVX_Vector v_kf0 = Q6_Vsf_equals_Vw(v_k0);
    HVX_Vector v_kf1 = Q6_Vsf_equals_Vw(v_k1);

    HVX_Vector v_r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
        Q6_Vqf32_vmpy_VsfVsf(v_kf0, v_neg_ln2_hi), v_neg0));
    HVX_Vector v_r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
        Q6_Vqf32_vmpy_VsfVsf(v_kf1, v_neg_ln2_hi), v_neg1));
    v_r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
        Q6_Vqf32_vmpy_VsfVsf(v_kf0, v_neg_ln2_lo), v_r0));
    v_r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
        Q6_Vqf32_vmpy_VsfVsf(v_kf1, v_neg_ln2_lo), v_r1));

    /* Compute 2^k concurrently with Horner chain */
    HVX_Vector v_pow2_0 = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(v_k0, v_127), 23);
    HVX_Vector v_pow2_1 = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(v_k1, v_127), 23);

    /* Interleaved 5th-order Horner evaluation */
    HVX_Vector v_p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_c5, v_r0), v_c4));
    HVX_Vector v_p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_c5, v_r1), v_c4));
    v_p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p0, v_r0), v_c3));
    v_p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p1, v_r1), v_c3));
    v_p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p0, v_r0), v_c2));
    v_p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p1, v_r1), v_c2));
    v_p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p0, v_r0), v_one));
    v_p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p1, v_r1), v_one));
    v_p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p0, v_r0), v_one));
    v_p1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_p1, v_r1), v_one));

    HVX_Vector v_e0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_p0, v_pow2_0));
    HVX_Vector v_e1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_p1, v_pow2_1));
    *v_out0 = Q6_V_vmux_QVV(q_t0, v_zero, v_e0);
    *v_out1 = Q6_V_vmux_QVV(q_t1, v_zero, v_e1);
}

/* Pure-HVX IEEE FP32 sigmoid(x) (< 3e-7 rel error across all finite x including +/-30k,
 * zero hardware divides, zero scalar VTCM stalls). */
static inline HVX_Vector roar_hvx_sigmoid_sf(HVX_Vector v_x) {
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_one  = roar_hvx_vsplat_f32(1.0f);
    const HVX_Vector v_two  = roar_hvx_vsplat_f32(2.0f);

    HVX_Vector v_e = roar_hvx_expf_le0_sf(v_x);

    /* d = 1 + e in [1.0, 2.0]; 3 Newton-Raphson steps give exact 24-bit 1/d */
    HVX_Vector v_d     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_one, v_e));
    HVX_Vector v_y     = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7ef311c3), v_d);
    HVX_Vector v_neg_d = Q6_V_vor_VV(v_d, Q6_V_vsplat_R((int32_t)0x80000000u));
    for (int it = 0; it < 3; it++) {
        HVX_Vector v_ndy = Q6_Vqf32_vmpy_VsfVsf(v_neg_d, v_y);
        HVX_Vector v_t   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_ndy, v_two));
        v_y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_y, v_t));
    }

    HVX_VectorPred q_neg = Q6_Q_vcmp_gt_VwVw(v_zero, v_x);
    HVX_Vector v_neg_sig = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_e, v_y));
    return Q6_V_vmux_QVV(q_neg, v_neg_sig, v_y);
}

static inline HVX_Vector roar_hvx_silu_sf(HVX_Vector v_x) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_x, roar_hvx_sigmoid_sf(v_x)));
}

/* Pure-HVX max(|x[0..n)|) without scalar VTCM stalls (positive FP32 bit patterns are int32-ordered!). */
static inline float roar_hvx_row_amax_f32(const float *x, uint32_t n) {
    HVX_Vector v_mask = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector v_max  = Q6_V_vzero();
    uint32_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        HVX_Vector v = Q6_V_vand_VV(*(const HVX_UVector *)(const void *)(x + i), v_mask);
        v_max = Q6_Vw_vmax_VwVw(v_max, v);
    }
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 64));
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 32));
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 16));
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 8));
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 4));
    float tmp[32] __attribute__((aligned(128)));
    *((HVX_Vector *)(void *)tmp) = v_max;
    float amax = tmp[0];
    for (; i < n; i++) {
        float a = roar_fabsf(x[i]);
        if (a > amax) amax = a;
    }
    return amax;
}

/* Pure-HVX sum(x[0..n]^2) without scalar VTCM stalls. */
static inline float roar_hvx_row_sum_sq_f32(const float *x, uint32_t n) {
    HVX_Vector v_acc = Q6_V_vzero();
    uint32_t i = 0u;
    for (; i + 32u <= n; i += 32u) {
        HVX_Vector v = *(const HVX_UVector *)(const void *)(x + i);
        v_acc = Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_Vqf32_vmpy_VsfVsf(v, v));
    }
    float sum = (i > 0u) ? roar_hvx_hsum_qf32(v_acc) : 0.0f;
    for (; i < n; i++) {
        float v = x[i];
        sum += v * v;
    }
    return sum;
}

#endif /* ROAR_HVX_HELPERS_DEFINED */

static inline int8_t roar_clamp_i8(int32_t v) {
    if (v > 127) return 127;
    if (v < -127) return -127;
    return (int8_t)v;
}

static void roar_quant_x_q8_row(const float *x, uint32_t cols, int8_t *xq, float *x_sc) {
    uint32_t n_grp = (cols + 31u) / 32u;
    for (uint32_t g = 0u; g < n_grp; g++) {
        uint32_t c0 = g * 32u;
        uint32_t cnt = (c0 + 32u <= cols) ? 32u : (cols - c0);
        float amax = 0.0f;
        for (uint32_t i = 0u; i < cnt; i++) {
            float a = roar_fabsf(x[c0 + i]);
            if (a > amax) amax = a;
        }
        if (amax == 0.0f) {
            x_sc[g] = 0.0f;
            for (uint32_t i = 0u; i < 32u; i++) xq[c0 + i] = 0;
        } else {
            float sc = amax * (1.0f / 127.0f);
            float inv = 127.0f / amax;
            x_sc[g] = sc;
            for (uint32_t i = 0u; i < cnt; i++) {
                float qf = roar_roundf(x[c0 + i] * inv);
                xq[c0 + i] = roar_clamp_i8((int32_t)qf);
            }
            for (uint32_t i = cnt; i < 32u; i++) xq[c0 + i] = 0;
        }
    }
    /* Zero-pad xq up to 128-byte multiple and x_sc up to 32-group (128-byte) multiple. */
    uint32_t pad_end = (cols + 127u) & ~127u;
    for (uint32_t c = n_grp * 32u; c < pad_end; c++) xq[c] = 0;
    uint32_t sc_pad_end = (n_grp + 31u) & ~31u;
    if (sc_pad_end > ROAR_MAX_Q8_GROUPS) sc_pad_end = ROAR_MAX_Q8_GROUPS;
    for (uint32_t g = n_grp; g < sc_pad_end; g++) x_sc[g] = 0.0f;
}

/* Accumulate 32 exact int32 block dot products (1024 elems) into qf32 accumulator. */
static inline HVX_Vector roar_q8_acc_32blocks(
    HVX_Vector v_acc,
    HVX_Vector v_dots,
    HVX_Vector v_wsc_sf,
    HVX_Vector v_xsc_sf) {
    HVX_Vector v_dots_sf = Q6_Vsf_equals_Vw(v_dots);
    HVX_Vector v_sc_sf   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_wsc_sf, v_xsc_sf));
    return Q6_Vqf32_vadd_Vqf32Vqf32(v_acc, Q6_Vqf32_vmpy_VsfVsf(v_dots_sf, v_sc_sf));
}

/* Pure-HVX single-row Q8_0 dot product: 1024 elements (32 blocks) per loop iteration,
 * zero inner-loop stack spills, zero scalar VTCM LUT reads. */
ROAR_NOINLINE static float roar_q8_dot_1row_aligned(
    const uint8_t *w_qs,
    const uint16_t *w_sc,
    const int8_t *xq,
    const float *x_sc,
    uint32_t cols,
    const float *lut) {
    HVX_Vector v_acc = Q6_V_vzero();
    uint32_t c = 0u;

    for (; c + 1024u <= cols; c += 1024u) {
        const uint8_t *wp = w_qs + c;
        const int8_t  *xp = xq + c;
        HVX_Vector p0 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp +   0u),
                                         *(const HVX_Vector *)(const void *)(xp +   0u));
        HVX_Vector p1 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 128u),
                                         *(const HVX_Vector *)(const void *)(xp + 128u));
        HVX_Vector s0 = roar_hvx_deal_add_w(p1, p0);

        HVX_Vector p2 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 256u),
                                         *(const HVX_Vector *)(const void *)(xp + 256u));
        HVX_Vector p3 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 384u),
                                         *(const HVX_Vector *)(const void *)(xp + 384u));
        HVX_Vector t0 = roar_hvx_deal_add_w(roar_hvx_deal_add_w(p3, p2), s0);

        HVX_Vector p4 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 512u),
                                         *(const HVX_Vector *)(const void *)(xp + 512u));
        HVX_Vector p5 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 640u),
                                         *(const HVX_Vector *)(const void *)(xp + 640u));
        HVX_Vector s2 = roar_hvx_deal_add_w(p5, p4);

        HVX_Vector p6 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 768u),
                                         *(const HVX_Vector *)(const void *)(xp + 768u));
        HVX_Vector p7 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 896u),
                                         *(const HVX_Vector *)(const void *)(xp + 896u));
        HVX_Vector t1 = roar_hvx_deal_add_w(roar_hvx_deal_add_w(p7, p6), s2);

        HVX_Vector v_dots = roar_hvx_deal_add_w(t1, t0);
        uint32_t g = c >> 5;
        HVX_Vector v_wsc = roar_hvx_load_wsc32_sf(w_sc, g);
        HVX_Vector v_xsc = *(const HVX_UVector *)(const void *)(x_sc + g);
        v_acc = roar_q8_acc_32blocks(v_acc, v_dots, v_wsc, v_xsc);
    }

    /* Masked HVX tail for remaining 1..7 full 128-byte vectors (4..28 Q8_0 blocks). */
    uint32_t rem_vecs = (cols - c) >> 7;
    if (rem_vecs > 0u) {
        const uint8_t *wp = w_qs + c;
        const int8_t  *xp = xq + c;
        HVX_Vector z = Q6_V_vzero();
        HVX_Vector p0 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 0u),
                                         *(const HVX_Vector *)(const void *)(xp + 0u));
        HVX_Vector p1 = (rem_vecs > 1u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 128u),
                                                           *(const HVX_Vector *)(const void *)(xp + 128u)) : z;
        HVX_Vector p2 = (rem_vecs > 2u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 256u),
                                                           *(const HVX_Vector *)(const void *)(xp + 256u)) : z;
        HVX_Vector p3 = (rem_vecs > 3u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 384u),
                                                           *(const HVX_Vector *)(const void *)(xp + 384u)) : z;
        HVX_Vector p4 = (rem_vecs > 4u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 512u),
                                                           *(const HVX_Vector *)(const void *)(xp + 512u)) : z;
        HVX_Vector p5 = (rem_vecs > 5u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 640u),
                                                           *(const HVX_Vector *)(const void *)(xp + 640u)) : z;
        HVX_Vector p6 = (rem_vecs > 6u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 768u),
                                                           *(const HVX_Vector *)(const void *)(xp + 768u)) : z;
        HVX_Vector s0 = roar_hvx_deal_add_w(p1, p0);
        HVX_Vector s1 = roar_hvx_deal_add_w(p3, p2);
        HVX_Vector s2 = roar_hvx_deal_add_w(p5, p4);
        HVX_Vector s3 = roar_hvx_deal_add_w(z,  p6);
        HVX_Vector v_dots = roar_hvx_deal_add_w(
            roar_hvx_deal_add_w(s3, s2),
            roar_hvx_deal_add_w(s1, s0));
        uint32_t g = c >> 5;
        HVX_VectorPred q_valid = Q6_Q_vsetq_R((int32_t)(rem_vecs * 16u)); /* 4 blocks * 4 bytes per vec */
        HVX_Vector v_wsc = Q6_V_vmux_QVV(q_valid, roar_hvx_load_wsc32_sf(w_sc, g), z);
        HVX_Vector v_xsc = Q6_V_vmux_QVV(q_valid, *(const HVX_UVector *)(const void *)(x_sc + g), z);
        v_acc = roar_q8_acc_32blocks(v_acc, v_dots, v_wsc, v_xsc);
        c += rem_vecs << 7;
    }

    float acc = roar_hvx_hsum_qf32(v_acc);

    /* Scalar tail only for cols % 128 != 0 */
    uint32_t n_grp = cols >> 5;
    for (uint32_t g = c >> 5; g < n_grp; g++) {
        const int8_t *wr = (const int8_t *)w_qs + g * 32u;
        const int8_t *xr = xq + g * 32u;
        int32_t isum = 0;
        for (uint32_t i = 0u; i < 32u; i++) isum += (int32_t)wr[i] * (int32_t)xr[i];
        acc += (float)isum * (x_sc[g] * lut[w_sc[g]]);
    }
    uint32_t rem = cols & 31u;
    if (rem > 0u) {
        uint32_t g = n_grp;
        const int8_t *wr = (const int8_t *)w_qs + g * 32u;
        const int8_t *xr = xq + g * 32u;
        int32_t isum = 0;
        for (uint32_t i = 0u; i < rem; i++) isum += (int32_t)wr[i] * (int32_t)xr[i];
        acc += (float)isum * (x_sc[g] * lut[w_sc[g]]);
    }
    return acc;
}

/* Load x once and dot against 4 aligned Q8_0 rows simultaneously.
 * Pure-HVX 1024-elem (32-block) loop: zero inner-loop stack spills, zero scalar VTCM LUT reads. */
ROAR_NOINLINE static void roar_q8_dot_4row_aligned(
    const uint8_t *w_qs0, const uint16_t *w_sc0,
    const uint8_t *w_qs1, const uint16_t *w_sc1,
    const uint8_t *w_qs2, const uint16_t *w_sc2,
    const uint8_t *w_qs3, const uint16_t *w_sc3,
    const int8_t *xq,
    const float *x_sc,
    uint32_t cols,
    const float *lut,
    float out[4]) {
    HVX_Vector a0 = Q6_V_vzero();
    HVX_Vector a1 = Q6_V_vzero();
    HVX_Vector a2 = Q6_V_vzero();
    HVX_Vector a3 = Q6_V_vzero();
    uint32_t c = 0u;

    for (; c + 1024u <= cols; c += 1024u) {
        const int8_t *xp = xq + c;

        /* Chunk 0 (bytes 0..255) */
        HVX_Vector xv0 = *(const HVX_Vector *)(const void *)(xp +   0u);
        HVX_Vector xv1 = *(const HVX_Vector *)(const void *)(xp + 128u);
        HVX_Vector t0 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs0 + c + 128u), xv1),
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs0 + c +   0u), xv0));
        HVX_Vector t1 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs1 + c + 128u), xv1),
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs1 + c +   0u), xv0));
        HVX_Vector t2 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs2 + c + 128u), xv1),
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs2 + c +   0u), xv0));
        HVX_Vector t3 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs3 + c + 128u), xv1),
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs3 + c +   0u), xv0));

        /* Chunk 1 (bytes 256..511) -> fold into t0..t3 (4 sums per block -> 2 sums per block) */
        xv0 = *(const HVX_Vector *)(const void *)(xp + 256u);
        xv1 = *(const HVX_Vector *)(const void *)(xp + 384u);
        t0 = roar_hvx_deal_add_w(roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs0 + c + 384u), xv1),
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs0 + c + 256u), xv0)), t0);
        t1 = roar_hvx_deal_add_w(roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs1 + c + 384u), xv1),
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs1 + c + 256u), xv0)), t1);
        t2 = roar_hvx_deal_add_w(roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs2 + c + 384u), xv1),
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs2 + c + 256u), xv0)), t2);
        t3 = roar_hvx_deal_add_w(roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs3 + c + 384u), xv1),
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs3 + c + 256u), xv0)), t3);

        /* Chunk 2 (bytes 512..767) */
        xv0 = *(const HVX_Vector *)(const void *)(xp + 512u);
        xv1 = *(const HVX_Vector *)(const void *)(xp + 640u);
        HVX_Vector u0 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs0 + c + 640u), xv1),
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs0 + c + 512u), xv0));
        HVX_Vector u1 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs1 + c + 640u), xv1),
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs1 + c + 512u), xv0));
        HVX_Vector u2 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs2 + c + 640u), xv1),
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs2 + c + 512u), xv0));
        HVX_Vector u3 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs3 + c + 640u), xv1),
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs3 + c + 512u), xv0));

        /* Chunk 3 (bytes 768..1023) -> fold to 1 exact int32 block dot per lane, scale & acc */
        xv0 = *(const HVX_Vector *)(const void *)(xp + 768u);
        xv1 = *(const HVX_Vector *)(const void *)(xp + 896u);
        uint32_t g = c >> 5;
        HVX_Vector v_xsc = *(const HVX_UVector *)(const void *)(x_sc + g);

        HVX_Vector s0 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs0 + c + 896u), xv1),
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs0 + c + 768u), xv0));
        a0 = roar_q8_acc_32blocks(a0, roar_hvx_deal_add_w(roar_hvx_deal_add_w(s0, u0), t0),
                                  roar_hvx_load_wsc32_sf(w_sc0, g), v_xsc);

        HVX_Vector s1 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs1 + c + 896u), xv1),
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs1 + c + 768u), xv0));
        a1 = roar_q8_acc_32blocks(a1, roar_hvx_deal_add_w(roar_hvx_deal_add_w(s1, u1), t1),
                                  roar_hvx_load_wsc32_sf(w_sc1, g), v_xsc);

        HVX_Vector s2 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs2 + c + 896u), xv1),
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs2 + c + 768u), xv0));
        a2 = roar_q8_acc_32blocks(a2, roar_hvx_deal_add_w(roar_hvx_deal_add_w(s2, u2), t2),
                                  roar_hvx_load_wsc32_sf(w_sc2, g), v_xsc);

        HVX_Vector s3 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs3 + c + 896u), xv1),
            Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(w_qs3 + c + 768u), xv0));
        a3 = roar_q8_acc_32blocks(a3, roar_hvx_deal_add_w(roar_hvx_deal_add_w(s3, u3), t3),
                                  roar_hvx_load_wsc32_sf(w_sc3, g), v_xsc);
    }

    /* Masked HVX tail for remaining 1..7 full 128-byte vectors (4..28 Q8_0 blocks). */
    uint32_t rem_vecs = (cols - c) >> 7;
    if (rem_vecs > 0u) {
        const int8_t *xp = xq + c;
        HVX_Vector z = Q6_V_vzero();
        HVX_VectorPred q_valid = Q6_Q_vsetq_R((int32_t)(rem_vecs * 16u));
        uint32_t g = c >> 5;
        HVX_Vector v_xsc = Q6_V_vmux_QVV(q_valid, *(const HVX_UVector *)(const void *)(x_sc + g), z);

        const uint8_t  *rows_q[4] = { w_qs0 + c, w_qs1 + c, w_qs2 + c, w_qs3 + c };
        const uint16_t *rows_s[4] = { w_sc0, w_sc1, w_sc2, w_sc3 };
        HVX_Vector *accs[4]       = { &a0, &a1, &a2, &a3 };
        for (uint32_t r = 0u; r < 4u; r++) {
            const uint8_t *wp = rows_q[r];
            HVX_Vector p0 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 0u),
                                             *(const HVX_Vector *)(const void *)(xp + 0u));
            HVX_Vector p1 = (rem_vecs > 1u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 128u),
                                                               *(const HVX_Vector *)(const void *)(xp + 128u)) : z;
            HVX_Vector p2 = (rem_vecs > 2u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 256u),
                                                               *(const HVX_Vector *)(const void *)(xp + 256u)) : z;
            HVX_Vector p3 = (rem_vecs > 3u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 384u),
                                                               *(const HVX_Vector *)(const void *)(xp + 384u)) : z;
            HVX_Vector p4 = (rem_vecs > 4u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 512u),
                                                               *(const HVX_Vector *)(const void *)(xp + 512u)) : z;
            HVX_Vector p5 = (rem_vecs > 5u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 640u),
                                                               *(const HVX_Vector *)(const void *)(xp + 640u)) : z;
            HVX_Vector p6 = (rem_vecs > 6u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 768u),
                                                               *(const HVX_Vector *)(const void *)(xp + 768u)) : z;
            HVX_Vector s0 = roar_hvx_deal_add_w(p1, p0);
            HVX_Vector s1 = roar_hvx_deal_add_w(p3, p2);
            HVX_Vector s2 = roar_hvx_deal_add_w(p5, p4);
            HVX_Vector s3 = roar_hvx_deal_add_w(z,  p6);
            HVX_Vector v_dots = roar_hvx_deal_add_w(
                roar_hvx_deal_add_w(s3, s2),
                roar_hvx_deal_add_w(s1, s0));
            HVX_Vector v_wsc = Q6_V_vmux_QVV(q_valid, roar_hvx_load_wsc32_sf(rows_s[r], g), z);
            *accs[r] = roar_q8_acc_32blocks(*accs[r], v_dots, v_wsc, v_xsc);
        }
        c += rem_vecs << 7;
    }

    float r0_out = roar_hvx_hsum_qf32(a0);
    float r1_out = roar_hvx_hsum_qf32(a1);
    float r2_out = roar_hvx_hsum_qf32(a2);
    float r3_out = roar_hvx_hsum_qf32(a3);

    /* Scalar tail only for cols % 128 != 0 */
    uint32_t n_grp = (cols + 31u) >> 5;
    for (uint32_t g = c >> 5; g < n_grp; g++) {
        uint32_t c0 = g * 32u;
        uint32_t cnt = (c0 + 32u <= cols) ? 32u : (cols - c0);
        int32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
        const int8_t *xr = xq + c0;
        const int8_t *r0 = (const int8_t *)w_qs0 + c0;
        const int8_t *r1 = (const int8_t *)w_qs1 + c0;
        const int8_t *r2 = (const int8_t *)w_qs2 + c0;
        const int8_t *r3 = (const int8_t *)w_qs3 + c0;
        for (uint32_t i = 0u; i < cnt; i++) {
            int32_t xv = (int32_t)xr[i];
            i0 += (int32_t)r0[i] * xv;
            i1 += (int32_t)r1[i] * xv;
            i2 += (int32_t)r2[i] * xv;
            i3 += (int32_t)r3[i] * xv;
        }
        float xs = x_sc[g];
        r0_out += (float)i0 * (xs * lut[w_sc0[g]]);
        r1_out += (float)i1 * (xs * lut[w_sc1[g]]);
        r2_out += (float)i2 * (xs * lut[w_sc2[g]]);
        r3_out += (float)i3 * (xs * lut[w_sc3[g]]);
    }
    out[0] = r0_out; out[1] = r1_out; out[2] = r2_out; out[3] = r3_out;
}

/* Load 1 weight row once and dot against 4 aligned activation rows simultaneously.
 * Exact symmetric twin of roar_q8_dot_4row_aligned: 4x DDR & VTCM weight-load +
 * FP16-scale-conversion amortization, bit-for-bit identical to roar_q8_dot_1row_aligned. */
ROAR_NOINLINE static void roar_q8_dot_1w_4x_aligned(
    const uint8_t *w_qs,
    const uint16_t *w_sc,
    const int8_t *xq0, const float *x_sc0,
    const int8_t *xq1, const float *x_sc1,
    const int8_t *xq2, const float *x_sc2,
    const int8_t *xq3, const float *x_sc3,
    uint32_t cols,
    const float *lut,
    float out[4]) {
    HVX_Vector a0 = Q6_V_vzero();
    HVX_Vector a1 = Q6_V_vzero();
    HVX_Vector a2 = Q6_V_vzero();
    HVX_Vector a3 = Q6_V_vzero();
    uint32_t c = 0u;

    for (; c + 1024u <= cols; c += 1024u) {
        const uint8_t *wp = w_qs + c;

        /* Chunk 0 (bytes 0..255) */
        HVX_Vector wv0 = *(const HVX_Vector *)(const void *)(wp +   0u);
        HVX_Vector wv1 = *(const HVX_Vector *)(const void *)(wp + 128u);
        HVX_Vector t0 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq0 + c + 128u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq0 + c +   0u)));
        HVX_Vector t1 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq1 + c + 128u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq1 + c +   0u)));
        HVX_Vector t2 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq2 + c + 128u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq2 + c +   0u)));
        HVX_Vector t3 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq3 + c + 128u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq3 + c +   0u)));

        /* Chunk 1 (bytes 256..511) -> fold into t0..t3 */
        wv0 = *(const HVX_Vector *)(const void *)(wp + 256u);
        wv1 = *(const HVX_Vector *)(const void *)(wp + 384u);
        t0 = roar_hvx_deal_add_w(roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq0 + c + 384u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq0 + c + 256u))), t0);
        t1 = roar_hvx_deal_add_w(roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq1 + c + 384u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq1 + c + 256u))), t1);
        t2 = roar_hvx_deal_add_w(roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq2 + c + 384u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq2 + c + 256u))), t2);
        t3 = roar_hvx_deal_add_w(roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq3 + c + 384u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq3 + c + 256u))), t3);

        /* Chunk 2 (bytes 512..767) */
        wv0 = *(const HVX_Vector *)(const void *)(wp + 512u);
        wv1 = *(const HVX_Vector *)(const void *)(wp + 640u);
        HVX_Vector u0 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq0 + c + 640u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq0 + c + 512u)));
        HVX_Vector u1 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq1 + c + 640u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq1 + c + 512u)));
        HVX_Vector u2 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq2 + c + 640u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq2 + c + 512u)));
        HVX_Vector u3 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq3 + c + 640u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq3 + c + 512u)));

        /* Chunk 3 (bytes 768..1023) -> fold to 32 block dots per lane, scale & acc */
        wv0 = *(const HVX_Vector *)(const void *)(wp + 768u);
        wv1 = *(const HVX_Vector *)(const void *)(wp + 896u);
        uint32_t g = c >> 5;
        HVX_Vector v_wsc = roar_hvx_load_wsc32_sf(w_sc, g);

        HVX_Vector s0 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq0 + c + 896u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq0 + c + 768u)));
        a0 = roar_q8_acc_32blocks(a0, roar_hvx_deal_add_w(roar_hvx_deal_add_w(s0, u0), t0),
                                  v_wsc, *(const HVX_UVector *)(const void *)(x_sc0 + g));

        HVX_Vector s1 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq1 + c + 896u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq1 + c + 768u)));
        a1 = roar_q8_acc_32blocks(a1, roar_hvx_deal_add_w(roar_hvx_deal_add_w(s1, u1), t1),
                                  v_wsc, *(const HVX_UVector *)(const void *)(x_sc1 + g));

        HVX_Vector s2 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq2 + c + 896u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq2 + c + 768u)));
        a2 = roar_q8_acc_32blocks(a2, roar_hvx_deal_add_w(roar_hvx_deal_add_w(s2, u2), t2),
                                  v_wsc, *(const HVX_UVector *)(const void *)(x_sc2 + g));

        HVX_Vector s3 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq3 + c + 896u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq3 + c + 768u)));
        a3 = roar_q8_acc_32blocks(a3, roar_hvx_deal_add_w(roar_hvx_deal_add_w(s3, u3), t3),
                                  v_wsc, *(const HVX_UVector *)(const void *)(x_sc3 + g));
    }

    /* Masked HVX tail for remaining 1..7 full 128-byte vectors (rem_vecs*16 <= 112 < 128). */
    uint32_t rem_vecs = (cols - c) >> 7;
    if (rem_vecs > 0u) {
        const uint8_t *wp = w_qs + c;
        HVX_Vector z = Q6_V_vzero();
        HVX_VectorPred q_valid = Q6_Q_vsetq_R((int32_t)(rem_vecs * 16u));
        uint32_t g = c >> 5;
        HVX_Vector v_wsc = Q6_V_vmux_QVV(q_valid, roar_hvx_load_wsc32_sf(w_sc, g), z);

        const int8_t *rows_x[4] = { xq0 + c, xq1 + c, xq2 + c, xq3 + c };
        const float  *rows_s[4] = { x_sc0, x_sc1, x_sc2, x_sc3 };
        HVX_Vector *accs[4]     = { &a0, &a1, &a2, &a3 };
        for (uint32_t b = 0u; b < 4u; b++) {
            const int8_t *xp = rows_x[b];
            HVX_Vector p0 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 0u),
                                             *(const HVX_Vector *)(const void *)(xp + 0u));
            HVX_Vector p1 = (rem_vecs > 1u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 128u),
                                                               *(const HVX_Vector *)(const void *)(xp + 128u)) : z;
            HVX_Vector p2 = (rem_vecs > 2u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 256u),
                                                               *(const HVX_Vector *)(const void *)(xp + 256u)) : z;
            HVX_Vector p3 = (rem_vecs > 3u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 384u),
                                                               *(const HVX_Vector *)(const void *)(xp + 384u)) : z;
            HVX_Vector p4 = (rem_vecs > 4u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 512u),
                                                               *(const HVX_Vector *)(const void *)(xp + 512u)) : z;
            HVX_Vector p5 = (rem_vecs > 5u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 640u),
                                                               *(const HVX_Vector *)(const void *)(xp + 640u)) : z;
            HVX_Vector p6 = (rem_vecs > 6u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 768u),
                                                               *(const HVX_Vector *)(const void *)(xp + 768u)) : z;
            HVX_Vector s0 = roar_hvx_deal_add_w(p1, p0);
            HVX_Vector s1 = roar_hvx_deal_add_w(p3, p2);
            HVX_Vector s2 = roar_hvx_deal_add_w(p5, p4);
            HVX_Vector s3 = roar_hvx_deal_add_w(z,  p6);
            HVX_Vector v_dots = roar_hvx_deal_add_w(
                roar_hvx_deal_add_w(s3, s2),
                roar_hvx_deal_add_w(s1, s0));
            HVX_Vector v_xsc = Q6_V_vmux_QVV(q_valid, *(const HVX_UVector *)(const void *)(rows_s[b] + g), z);
            *accs[b] = roar_q8_acc_32blocks(*accs[b], v_dots, v_wsc, v_xsc);
        }
        c += rem_vecs << 7;
    }

    float r0_out = roar_hvx_hsum_qf32(a0);
    float r1_out = roar_hvx_hsum_qf32(a1);
    float r2_out = roar_hvx_hsum_qf32(a2);
    float r3_out = roar_hvx_hsum_qf32(a3);

    /* Scalar tail only for cols % 128 != 0 */
    uint32_t n_grp = (cols + 31u) >> 5;
    for (uint32_t g = c >> 5; g < n_grp; g++) {
        uint32_t c0 = g * 32u;
        uint32_t cnt = (c0 + 32u <= cols) ? 32u : (cols - c0);
        int32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
        const int8_t *wr = (const int8_t *)w_qs + c0;
        const int8_t *r0 = xq0 + c0;
        const int8_t *r1 = xq1 + c0;
        const int8_t *r2 = xq2 + c0;
        const int8_t *r3 = xq3 + c0;
        for (uint32_t i = 0u; i < cnt; i++) {
            int32_t wv = (int32_t)wr[i];
            i0 += wv * (int32_t)r0[i];
            i1 += wv * (int32_t)r1[i];
            i2 += wv * (int32_t)r2[i];
            i3 += wv * (int32_t)r3[i];
        }
        float ws = lut[w_sc[g]];
        r0_out += (float)i0 * (x_sc0[g] * ws);
        r1_out += (float)i1 * (x_sc1[g] * ws);
        r2_out += (float)i2 * (x_sc2[g] * ws);
        r3_out += (float)i3 * (x_sc3[g] * ws);
    }
    out[0] = r0_out; out[1] = r1_out; out[2] = r2_out; out[3] = r3_out;
}

/* Load 1 weight row once and dot against 2 aligned activation rows simultaneously. */
ROAR_NOINLINE static void roar_q8_dot_1w_2x_aligned(
    const uint8_t *w_qs,
    const uint16_t *w_sc,
    const int8_t *xq0, const float *x_sc0,
    const int8_t *xq1, const float *x_sc1,
    uint32_t cols,
    const float *lut,
    float out[2]) {
    HVX_Vector a0 = Q6_V_vzero();
    HVX_Vector a1 = Q6_V_vzero();
    uint32_t c = 0u;

    for (; c + 1024u <= cols; c += 1024u) {
        const uint8_t *wp = w_qs + c;

        HVX_Vector wv0 = *(const HVX_Vector *)(const void *)(wp +   0u);
        HVX_Vector wv1 = *(const HVX_Vector *)(const void *)(wp + 128u);
        HVX_Vector t0 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq0 + c + 128u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq0 + c +   0u)));
        HVX_Vector t1 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq1 + c + 128u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq1 + c +   0u)));

        wv0 = *(const HVX_Vector *)(const void *)(wp + 256u);
        wv1 = *(const HVX_Vector *)(const void *)(wp + 384u);
        t0 = roar_hvx_deal_add_w(roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq0 + c + 384u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq0 + c + 256u))), t0);
        t1 = roar_hvx_deal_add_w(roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq1 + c + 384u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq1 + c + 256u))), t1);

        wv0 = *(const HVX_Vector *)(const void *)(wp + 512u);
        wv1 = *(const HVX_Vector *)(const void *)(wp + 640u);
        HVX_Vector u0 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq0 + c + 640u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq0 + c + 512u)));
        HVX_Vector u1 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq1 + c + 640u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq1 + c + 512u)));

        wv0 = *(const HVX_Vector *)(const void *)(wp + 768u);
        wv1 = *(const HVX_Vector *)(const void *)(wp + 896u);
        uint32_t g = c >> 5;
        HVX_Vector v_wsc = roar_hvx_load_wsc32_sf(w_sc, g);

        HVX_Vector s0 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq0 + c + 896u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq0 + c + 768u)));
        a0 = roar_q8_acc_32blocks(a0, roar_hvx_deal_add_w(roar_hvx_deal_add_w(s0, u0), t0),
                                  v_wsc, *(const HVX_UVector *)(const void *)(x_sc0 + g));

        HVX_Vector s1 = roar_hvx_deal_add_w(
            Q6_Vw_vrmpy_VbVb(wv1, *(const HVX_Vector *)(const void *)(xq1 + c + 896u)),
            Q6_Vw_vrmpy_VbVb(wv0, *(const HVX_Vector *)(const void *)(xq1 + c + 768u)));
        a1 = roar_q8_acc_32blocks(a1, roar_hvx_deal_add_w(roar_hvx_deal_add_w(s1, u1), t1),
                                  v_wsc, *(const HVX_UVector *)(const void *)(x_sc1 + g));
    }

    uint32_t rem_vecs = (cols - c) >> 7;
    if (rem_vecs > 0u) {
        const uint8_t *wp = w_qs + c;
        HVX_Vector z = Q6_V_vzero();
        HVX_VectorPred q_valid = Q6_Q_vsetq_R((int32_t)(rem_vecs * 16u));
        uint32_t g = c >> 5;
        HVX_Vector v_wsc = Q6_V_vmux_QVV(q_valid, roar_hvx_load_wsc32_sf(w_sc, g), z);

        const int8_t *rows_x[2] = { xq0 + c, xq1 + c };
        const float  *rows_s[2] = { x_sc0, x_sc1 };
        HVX_Vector *accs[2]     = { &a0, &a1 };
        for (uint32_t b = 0u; b < 2u; b++) {
            const int8_t *xp = rows_x[b];
            HVX_Vector p0 = Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 0u),
                                             *(const HVX_Vector *)(const void *)(xp + 0u));
            HVX_Vector p1 = (rem_vecs > 1u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 128u),
                                                               *(const HVX_Vector *)(const void *)(xp + 128u)) : z;
            HVX_Vector p2 = (rem_vecs > 2u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 256u),
                                                               *(const HVX_Vector *)(const void *)(xp + 256u)) : z;
            HVX_Vector p3 = (rem_vecs > 3u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 384u),
                                                               *(const HVX_Vector *)(const void *)(xp + 384u)) : z;
            HVX_Vector p4 = (rem_vecs > 4u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 512u),
                                                               *(const HVX_Vector *)(const void *)(xp + 512u)) : z;
            HVX_Vector p5 = (rem_vecs > 5u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 640u),
                                                               *(const HVX_Vector *)(const void *)(xp + 640u)) : z;
            HVX_Vector p6 = (rem_vecs > 6u) ? Q6_Vw_vrmpy_VbVb(*(const HVX_Vector *)(const void *)(wp + 768u),
                                                               *(const HVX_Vector *)(const void *)(xp + 768u)) : z;
            HVX_Vector s0 = roar_hvx_deal_add_w(p1, p0);
            HVX_Vector s1 = roar_hvx_deal_add_w(p3, p2);
            HVX_Vector s2 = roar_hvx_deal_add_w(p5, p4);
            HVX_Vector s3 = roar_hvx_deal_add_w(z,  p6);
            HVX_Vector v_dots = roar_hvx_deal_add_w(
                roar_hvx_deal_add_w(s3, s2),
                roar_hvx_deal_add_w(s1, s0));
            HVX_Vector v_xsc = Q6_V_vmux_QVV(q_valid, *(const HVX_UVector *)(const void *)(rows_s[b] + g), z);
            *accs[b] = roar_q8_acc_32blocks(*accs[b], v_dots, v_wsc, v_xsc);
        }
        c += rem_vecs << 7;
    }

    float r0_out = roar_hvx_hsum_qf32(a0);
    float r1_out = roar_hvx_hsum_qf32(a1);

    uint32_t n_grp = (cols + 31u) >> 5;
    for (uint32_t g = c >> 5; g < n_grp; g++) {
        uint32_t c0 = g * 32u;
        uint32_t cnt = (c0 + 32u <= cols) ? 32u : (cols - c0);
        int32_t i0 = 0, i1 = 0;
        const int8_t *wr = (const int8_t *)w_qs + c0;
        const int8_t *r0 = xq0 + c0;
        const int8_t *r1 = xq1 + c0;
        for (uint32_t i = 0u; i < cnt; i++) {
            int32_t wv = (int32_t)wr[i];
            i0 += wv * (int32_t)r0[i];
            i1 += wv * (int32_t)r1[i];
        }
        float ws = lut[w_sc[g]];
        r0_out += (float)i0 * (x_sc0[g] * ws);
        r1_out += (float)i1 * (x_sc1[g] * ws);
    }
    out[0] = r0_out; out[1] = r1_out;
}

typedef struct {
    const uint8_t  *qs_base;
    const uint16_t *sc_base;
    uint32_t        cols;
    uint32_t        row_stride;
    uint32_t        sc_stride; /* bytes */
    const int8_t   *xq_base;
    uint32_t        xq_row_stride;
    uint32_t        batch;
    const float    *bias;
    float          *y;
    uint32_t        rows;
    int             use_udma;
} roar_q8_gemm_job_t;

static void roar_q8_compute_strip(
    const roar_q8_gemm_job_t *j,
    const uint8_t *qs_ptr,
    uint32_t qs_str,
    const uint8_t *sc_ptr,
    uint32_t sc_str,
    uint32_t r_start,
    uint32_t n_rows,
    const float *lut) {
    uint32_t B = j->batch;
    uint32_t cols = j->cols;
    const float *bias = j->bias;

    if (B == 1u) {
        const int8_t *xq = j->xq_base;
        const float *x_sc = g_act_sc_ddr[0];
        uint32_t r = 0u;
        for (; r + 4u <= n_rows; r += 4u) {
            float acc4[4];
            const uint8_t *q0 = qs_ptr + (size_t)(r + 0u) * qs_str;
            const uint8_t *q1 = qs_ptr + (size_t)(r + 1u) * qs_str;
            const uint8_t *q2 = qs_ptr + (size_t)(r + 2u) * qs_str;
            const uint8_t *q3 = qs_ptr + (size_t)(r + 3u) * qs_str;
            const uint16_t *s0 = (const uint16_t *)(sc_ptr + (size_t)(r + 0u) * sc_str);
            const uint16_t *s1 = (const uint16_t *)(sc_ptr + (size_t)(r + 1u) * sc_str);
            const uint16_t *s2 = (const uint16_t *)(sc_ptr + (size_t)(r + 2u) * sc_str);
            const uint16_t *s3 = (const uint16_t *)(sc_ptr + (size_t)(r + 3u) * sc_str);
            if (!j->use_udma && r + 8u <= n_rows) {
                uint32_t pf_rows = (r + 12u <= n_rows) ? 4u : (n_rows - (r + 4u));
                roar_l2fetch_1d(qs_ptr + (size_t)(r + 4u) * qs_str, pf_rows * qs_str);
                roar_l2fetch_1d(sc_ptr + (size_t)(r + 4u) * sc_str, pf_rows * sc_str);
            }
            roar_q8_dot_4row_aligned(q0, s0, q1, s1, q2, s2, q3, s3, xq, x_sc, cols, lut, acc4);
            uint32_t gr = r_start + r;
            if (bias) {
                j->y[gr + 0u] = acc4[0] + bias[gr + 0u];
                j->y[gr + 1u] = acc4[1] + bias[gr + 1u];
                j->y[gr + 2u] = acc4[2] + bias[gr + 2u];
                j->y[gr + 3u] = acc4[3] + bias[gr + 3u];
            } else {
                j->y[gr + 0u] = acc4[0];
                j->y[gr + 1u] = acc4[1];
                j->y[gr + 2u] = acc4[2];
                j->y[gr + 3u] = acc4[3];
            }
        }
        for (; r < n_rows; r++) {
            uint32_t gr = r_start + r;
            float v = roar_q8_dot_1row_aligned(
                qs_ptr + (size_t)r * qs_str,
                (const uint16_t *)(sc_ptr + (size_t)r * sc_str),
                xq, x_sc, cols, lut);
            j->y[gr] = bias ? (v + bias[gr]) : v;
        }
        return;
    }

    /* Batched HVX path: reuse each weight row across up to 4 activation rows */
    for (uint32_t r = 0u; r < n_rows; r++) {
        uint32_t gr = r_start + r;
        const uint8_t *wr = qs_ptr + (size_t)r * qs_str;
        const uint16_t *sr = (const uint16_t *)(sc_ptr + (size_t)r * sc_str);
        if (!j->use_udma && r + 1u < n_rows) {
            roar_l2fetch_1d(qs_ptr + (size_t)(r + 1u) * qs_str, qs_str);
            roar_l2fetch_1d(sc_ptr + (size_t)(r + 1u) * sc_str, sc_str);
        }
        float bv = bias ? bias[gr] : 0.0f;
        uint32_t t = 0u;
        while (t < B) {
            uint32_t rem = B - t;
            if (rem >= 3u) {
                float acc4[4];
                uint32_t t0 = t;
                uint32_t t1 = t + 1u;
                uint32_t t2 = t + 2u;
                uint32_t t3 = (rem >= 4u) ? (t + 3u) : t;
                roar_q8_dot_1w_4x_aligned(
                    wr, sr,
                    j->xq_base + (size_t)t0 * j->xq_row_stride, g_act_sc_ddr[t0],
                    j->xq_base + (size_t)t1 * j->xq_row_stride, g_act_sc_ddr[t1],
                    j->xq_base + (size_t)t2 * j->xq_row_stride, g_act_sc_ddr[t2],
                    j->xq_base + (size_t)t3 * j->xq_row_stride, g_act_sc_ddr[t3],
                    cols, lut, acc4);
                uint32_t cnt = (rem >= 4u) ? 4u : rem;
                for (uint32_t k = 0u; k < cnt; k++) {
                    j->y[(size_t)(t + k) * j->rows + gr] = acc4[k] + bv;
                }
                t += cnt;
            } else if (rem == 2u) {
                float acc2[2];
                uint32_t t0 = t;
                uint32_t t1 = t + 1u;
                roar_q8_dot_1w_2x_aligned(
                    wr, sr,
                    j->xq_base + (size_t)t0 * j->xq_row_stride, g_act_sc_ddr[t0],
                    j->xq_base + (size_t)t1 * j->xq_row_stride, g_act_sc_ddr[t1],
                    cols, lut, acc2);
                j->y[(size_t)t0 * j->rows + gr] = acc2[0] + bv;
                j->y[(size_t)t1 * j->rows + gr] = acc2[1] + bv;
                t += 2u;
            } else {
                const int8_t *xq = j->xq_base + (size_t)t * j->xq_row_stride;
                float v = roar_q8_dot_1row_aligned(wr, sr, xq, g_act_sc_ddr[t], cols, lut);
                j->y[(size_t)t * j->rows + gr] = v + bv;
                t += 1u;
            }
        }
    }
}

static void roar_q8_gemm_worker(uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)n_threads;
    const roar_q8_gemm_job_t *j = (const roar_q8_gemm_job_t *)arg;
    const float *lut = roar_f16_lut();
    uint32_t n_rows = end - start;
    uint32_t row_bytes = j->row_stride;
    uint32_t sc_bytes  = j->sc_stride;
    const uint8_t *qs_base = j->qs_base + (size_t)start * row_bytes;
    const uint8_t *sc_base = (const uint8_t *)j->sc_base + (size_t)start * sc_bytes;

    /* Check alignment for HVX aligned vmem + UDMA eligibility */
    uint32_t per_row_udma = (row_bytes + sc_bytes + 127u) & ~127u;
    int can_udma = j->use_udma &&
                   (per_row_udma > 0u) &&
                   (per_row_udma * 4u <= ROAR_UDMA_SLOT_BYTES) &&
                   (row_bytes <= ROAR_UDMA_MAX_2D_ROW) &&
                   (sc_bytes <= ROAR_UDMA_MAX_2D_ROW);

    if (can_udma) {
        uint32_t max_strip = ROAR_UDMA_SLOT_BYTES / per_row_udma;
        if (max_strip > 4u) max_strip &= ~3u;
        if (max_strip == 0u) max_strip = 1u;

        /* Double-buffered UDMA ping-pong into thread's 2 x 128 KiB VTCM slots */
        uint32_t cur = 0u;
        uint32_t off = 0u;
        uint32_t n0 = (n_rows < max_strip) ? n_rows : max_strip;
        uint32_t qs_off0 = 0u;
        uint32_t sc_off0 = (n0 * row_bytes + 127u) & ~127u;
        uint8_t *slot0 = roar_udma_slot_ptr(tid, cur);
        uint32_t st = 0u;

        if (roar_udma_start_1d_pair_bank(
                tid, cur,
                qs_base, slot0 + qs_off0, n0 * row_bytes,
                sc_base, slot0 + sc_off0, n0 * sc_bytes) != 0 ||
            roar_udma_wait_bounded(ROAR_UDMA_DEFAULT_TIMEOUT, &st) != 0) {
            /* Graceful fallback to direct DDR read */
            roar_q8_compute_strip(j, qs_base, row_bytes, sc_base, sc_bytes, start, n_rows, lut);
            return;
        }

        while (off < n_rows) {
            uint32_t n_cur = n_rows - off;
            if (n_cur > max_strip) n_cur = max_strip;
            uint32_t next_off = off + n_cur;
            uint32_t next_n = 0u;
            uint32_t next_slot = cur ^ 1u;
            uint8_t *s_cur  = roar_udma_slot_ptr(tid, cur);
            uint8_t *s_next = roar_udma_slot_ptr(tid, next_slot);
            uint32_t sc_off_cur  = (n_cur * row_bytes + 127u) & ~127u;
            int kicked = 0;

            if (next_off < n_rows) {
                next_n = n_rows - next_off;
                if (next_n > max_strip) next_n = max_strip;
                uint32_t sc_off_next = (next_n * row_bytes + 127u) & ~127u;
                if (roar_udma_start_1d_pair_bank(
                        tid, next_slot,
                        qs_base + (size_t)next_off * row_bytes, s_next, next_n * row_bytes,
                        sc_base + (size_t)next_off * sc_bytes, s_next + sc_off_next, next_n * sc_bytes) == 0) {
                    kicked = 1;
                }
            }

            roar_q8_compute_strip(j, s_cur, row_bytes, s_cur + sc_off_cur, sc_bytes, start + off, n_cur, lut);

            if (kicked) {
                if (roar_udma_wait_bounded(ROAR_UDMA_DEFAULT_TIMEOUT, &st) != 0) {
                    roar_q8_compute_strip(
                        j,
                        qs_base + (size_t)next_off * row_bytes, row_bytes,
                        sc_base + (size_t)next_off * sc_bytes, sc_bytes,
                        start + next_off, n_rows - next_off, lut);
                    return;
                }
            } else if (next_off < n_rows) {
                roar_q8_compute_strip(
                    j,
                    qs_base + (size_t)next_off * row_bytes, row_bytes,
                    sc_base + (size_t)next_off * sc_bytes, sc_bytes,
                    start + next_off, n_rows - next_off, lut);
                return;
            }

            off = next_off;
            cur = next_slot;
        }
        return;
    }

    roar_q8_compute_strip(j, qs_base, row_bytes, sc_base, sc_bytes, start, n_rows, lut);
}

static void roar_q8_gemm_hvx_chunk(
    const uint8_t *qs_base,
    const uint16_t *sc_base,
    uint32_t rows,
    uint32_t cols,
    uint32_t row_stride,
    uint32_t sc_stride,
    const float *x,
    uint32_t batch,
    const float *bias,
    float *y,
    int use_udma) {
    uint32_t xq_row_stride = (cols + 127u) & ~127u;
    uint32_t max_b = VTCM_ACT_BATCH_BYTES / (xq_row_stride ? xq_row_stride : 128u);
    if (max_b > ROAR_ACT_BATCH_MAX_ROWS) max_b = ROAR_ACT_BATCH_MAX_ROWS;
    if (max_b == 0u) return;

    int eff_udma = use_udma &&
                   roar_udma_is_ready() &&
                   (((uint64_t)rows * (uint64_t)cols) >= ROAR_UDMA_MIN_GEMV_ELEMS);

    uint8_t *xq_vtcm = roar_vtcm_ptr(VTCM_ACT_BATCH_OFF);

    for (uint32_t b0 = 0u; b0 < batch; b0 += max_b) {
        uint32_t b_cur = batch - b0;
        if (b_cur > max_b) b_cur = max_b;
        for (uint32_t t = 0u; t < b_cur; t++) {
            roar_quant_x_q8_row(
                x + (size_t)(b0 + t) * cols,
                cols,
                (int8_t *)(xq_vtcm + (size_t)t * xq_row_stride),
                g_act_sc_ddr[t]);
        }

        roar_q8_gemm_job_t job;
        job.qs_base       = qs_base;
        job.sc_base       = sc_base;
        job.cols          = cols;
        job.row_stride    = row_stride;
        job.sc_stride     = sc_stride;
        job.xq_base       = (const int8_t *)xq_vtcm;
        job.xq_row_stride = xq_row_stride;
        job.batch         = b_cur;
        job.bias          = bias;
        job.y             = y + (size_t)b0 * rows;
        job.rows          = rows;
        job.use_udma      = eff_udma;

        roar_parallel_for(rows, roar_q8_gemm_worker, &job);
    }
}

static void roar_q8_gemv_f32(
    const uint8_t *qs_base,
    const uint16_t *sc_base,
    uint32_t rows,
    uint32_t cols,
    uint32_t row_stride,
    uint32_t sc_stride,
    const float *x,
    const float *bias,
    float *y,
    int use_udma) {
    if (rows == 0u || cols == 0u) return;
    roar_q8_gemm_hvx_chunk(qs_base, sc_base, rows, cols, row_stride, sc_stride, x, 1u, bias, y, use_udma);
}

/* Shared activation quantization + single parallel_for for self-attn Q, K, V.
 * Saves 2/3 of QKV activation quantizations and 2/3 of QKV spin-barriers. */
typedef struct {
    roar_q8_gemm_job_t q;
    roar_q8_gemm_job_t k;
    roar_q8_gemm_job_t v;
} roar_q8_qkv_job_t;

static void roar_q8_qkv_worker(uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    const roar_q8_qkv_job_t *qj = (const roar_q8_qkv_job_t *)arg;
    roar_q8_gemm_worker(tid, n_threads, start, end, (void *)&qj->q);
    roar_q8_gemm_worker(tid, n_threads, start, end, (void *)&qj->k);
    roar_q8_gemm_worker(tid, n_threads, start, end, (void *)&qj->v);
}

static int roar_q8_qkv_hvx_f32(
    const uint64_t *slab_va,
    uint32_t n_slabs,
    const RoarMatDesc *w_q, const float *b_q, float *y_q,
    const RoarMatDesc *w_k, const float *b_k, float *y_k,
    const RoarMatDesc *w_v, const float *b_v, float *y_v,
    const float *x,
    uint32_t batch,
    int use_udma) {
    if (!w_q || !w_k || !w_v || !y_q || !y_k || !y_v || !x || batch == 0u) return 0;
    if (w_q->dtype != ROAR_DTYPE_Q8_0 || w_k->dtype != ROAR_DTYPE_Q8_0 || w_v->dtype != ROAR_DTYPE_Q8_0) {
        return 0;
    }
    uint32_t rows = w_q->rows;
    uint32_t cols = w_q->cols;
    if (rows == 0u || cols == 0u) return 0;
    if (w_k->rows != rows || w_v->rows != rows || w_k->cols != cols || w_v->cols != cols) {
        return 0;
    }

    uint32_t xq_row_stride = (cols + 127u) & ~127u;
    uint32_t max_b = VTCM_ACT_BATCH_BYTES / (xq_row_stride ? xq_row_stride : 128u);
    if (max_b > ROAR_ACT_BATCH_MAX_ROWS) max_b = ROAR_ACT_BATCH_MAX_ROWS;
    if (max_b == 0u || batch > max_b) return 0;

    const uint8_t *qs_q = roar_slab_ptr(slab_va, n_slabs, w_q->slab_id, w_q->qs_off);
    const uint16_t *sc_q = (const uint16_t *)roar_slab_ptr(slab_va, n_slabs, w_q->slab_id, w_q->sc_off);
    const uint8_t *qs_k = roar_slab_ptr(slab_va, n_slabs, w_k->slab_id, w_k->qs_off);
    const uint16_t *sc_k = (const uint16_t *)roar_slab_ptr(slab_va, n_slabs, w_k->slab_id, w_k->sc_off);
    const uint8_t *qs_v = roar_slab_ptr(slab_va, n_slabs, w_v->slab_id, w_v->qs_off);
    const uint16_t *sc_v = (const uint16_t *)roar_slab_ptr(slab_va, n_slabs, w_v->slab_id, w_v->sc_off);
    if (!qs_q || !sc_q || !qs_k || !sc_k || !qs_v || !sc_v) return 0;

    int eff_udma = use_udma &&
                   roar_udma_is_ready() &&
                   (((uint64_t)rows * (uint64_t)cols) >= ROAR_UDMA_MIN_GEMV_ELEMS);

    uint8_t *xq_vtcm = roar_vtcm_ptr(VTCM_ACT_BATCH_OFF);
    for (uint32_t t = 0u; t < batch; t++) {
        roar_quant_x_q8_row(
            x + (size_t)t * cols,
            cols,
            (int8_t *)(xq_vtcm + (size_t)t * xq_row_stride),
            g_act_sc_ddr[t]);
    }

    roar_q8_qkv_job_t job;
    job.q.qs_base       = qs_q;
    job.q.sc_base       = sc_q;
    job.q.cols          = cols;
    job.q.row_stride    = w_q->row_stride;
    job.q.sc_stride     = w_q->sc_stride;
    job.q.xq_base       = (const int8_t *)xq_vtcm;
    job.q.xq_row_stride = xq_row_stride;
    job.q.batch         = batch;
    job.q.bias          = b_q;
    job.q.y             = y_q;
    job.q.rows          = rows;
    job.q.use_udma      = eff_udma;

    job.k.qs_base       = qs_k;
    job.k.sc_base       = sc_k;
    job.k.cols          = cols;
    job.k.row_stride    = w_k->row_stride;
    job.k.sc_stride     = w_k->sc_stride;
    job.k.xq_base       = (const int8_t *)xq_vtcm;
    job.k.xq_row_stride = xq_row_stride;
    job.k.batch         = batch;
    job.k.bias          = b_k;
    job.k.y             = y_k;
    job.k.rows          = rows;
    job.k.use_udma      = eff_udma;

    job.v.qs_base       = qs_v;
    job.v.sc_base       = sc_v;
    job.v.cols          = cols;
    job.v.row_stride    = w_v->row_stride;
    job.v.sc_stride     = w_v->sc_stride;
    job.v.xq_base       = (const int8_t *)xq_vtcm;
    job.v.xq_row_stride = xq_row_stride;
    job.v.batch         = batch;
    job.v.bias          = b_v;
    job.v.y             = y_v;
    job.v.rows          = rows;
    job.v.use_udma      = eff_udma;

    roar_parallel_for(rows, roar_q8_qkv_worker, &job);
    return 1;
}

static void roar_q8_embed_lookup_f32(
    const RoarMatDesc *embed,
    const uint64_t *slab_va,
    uint32_t n_slabs,
    uint32_t tok_id,
    float *out) {
    if (!embed || tok_id >= embed->rows) return;
    const float *lut = roar_f16_lut();
    const uint8_t *qs_base = roar_slab_ptr(slab_va, n_slabs, embed->slab_id, embed->qs_off);
    const uint8_t *sc_base = roar_slab_ptr(slab_va, n_slabs, embed->slab_id, embed->sc_off);
    if (!qs_base || !sc_base) return;
    const int8_t *qr = (const int8_t *)(qs_base + (size_t)tok_id * embed->row_stride);
    const uint16_t *sr = (const uint16_t *)(sc_base + (size_t)tok_id * embed->sc_stride);
    uint32_t cols = embed->cols;
    for (uint32_t c = 0u; c < cols; c++) {
        out[c] = (float)qr[c] * lut[sr[c >> 5]];
    }
}

/* Head-major FP16 KV cache layout: [head, pos, head_dim] (HVX-vectorized + parallel for Cross-KV). */
typedef struct {
    const float *src_f32;
    uint16_t    *kv_head_major;
    uint32_t     n_heads;
    uint32_t     head_dim;
    uint32_t     max_pos;
    uint32_t     pos_start;
    uint32_t     n_tok;
} roar_kv_store_job_t;

ROAR_NOINLINE static void roar_dec_kv_store_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_kv_store_job_t *j = (const roar_kv_store_job_t *)arg;
    uint32_t hd = j->head_dim;
    uint32_t nh = j->n_heads;
    uint32_t mp = j->max_pos;
    for (uint32_t t = start; t < end; t++) {
        uint32_t pos = j->pos_start + t;
        if (pos >= mp) break;
        const float *st = j->src_f32 + (size_t)t * nh * hd;
        for (uint32_t h = 0u; h < nh; h++) {
            const float *sh = st + (size_t)h * hd;
            uint16_t *dh = j->kv_head_major + ((size_t)h * mp + pos) * hd;
            uint32_t d = 0u;
            for (; d + 64u <= hd; d += 64u) {
                HVX_Vector v0 = *(const HVX_UVector *)(const void *)(sh + d +  0u);
                HVX_Vector v1 = *(const HVX_UVector *)(const void *)(sh + d + 32u);
                *((HVX_UVector *)(void *)(dh + d)) = roar_hvx_f32_to_f16(v0, v1);
            }
            for (; d < hd; d++) {
                dh[d] = roar_f32_to_f16_rne(sh[d]);
            }
        }
    }
}

static void roar_dec_kv_store_f16(
    const float *src_f32,
    uint16_t *kv_head_major,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t max_pos,
    uint32_t pos_start,
    uint32_t n_tok) {
    if (n_tok == 0u || n_heads == 0u || head_dim == 0u) return;
    roar_kv_store_job_t job = { src_f32, kv_head_major, n_heads, head_dim, max_pos, pos_start, n_tok };
    if (n_tok >= 16u) {
        roar_parallel_for(n_tok, roar_dec_kv_store_worker, &job);
    } else {
        roar_dec_kv_store_worker(0u, 1u, 0u, n_tok, &job);
    }
}

typedef struct {
    const float    *q_f32;
    const uint16_t *k_cache;
    const uint16_t *v_cache;
    uint32_t        n_tok;
    uint32_t        past_len;
    uint32_t        max_pos;
    uint32_t        n_q_heads;
    uint32_t        n_kv_heads;
    uint32_t        head_dim;
    int             is_causal;
    uint32_t        kv_len;
    float           scale;
    float          *out_f32;
} roar_dec_attn_job_t;

ROAR_NOINLINE static void roar_dec_gqa_attn_worker_hd128(
    const roar_dec_attn_job_t *j, uint32_t start, uint32_t end) {
    uint32_t group = (j->n_kv_heads > 0u) ? (j->n_q_heads / j->n_kv_heads) : 1u;
    if (group == 0u) group = 1u;
    float scale = j->scale;
    const HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t qh = start; qh < end; qh++) {
        uint32_t kvh = j->is_causal ? (qh / group) : qh;
        if (kvh >= j->n_kv_heads) kvh = j->n_kv_heads - 1u;
        const uint16_t *kh_base = j->k_cache + (size_t)kvh * j->max_pos * 128u;
        const uint16_t *vh_base = j->v_cache + (size_t)kvh * j->max_pos * 128u;

        for (uint32_t t = 0u; t < j->n_tok; t++) {
            uint32_t len = j->is_causal ? (j->past_len + t + 1u) : j->kv_len;
            if (len > j->max_pos) len = j->max_pos;
            const float *q = j->q_f32 + ((size_t)t * j->n_q_heads + qh) * 128u;
            float *out = j->out_f32 + ((size_t)t * j->n_q_heads + qh) * 128u;

            if (len == 0u) {
                *((HVX_UVector *)(void *)(out +  0u)) = v_zero;
                *((HVX_UVector *)(void *)(out + 32u)) = v_zero;
                *((HVX_UVector *)(void *)(out + 64u)) = v_zero;
                *((HVX_UVector *)(void *)(out + 96u)) = v_zero;
                continue;
            }

            HVX_Vector q0 = *(const HVX_UVector *)(const void *)(q +  0u);
            HVX_Vector q1 = *(const HVX_UVector *)(const void *)(q + 32u);
            HVX_Vector q2 = *(const HVX_UVector *)(const void *)(q + 64u);
            HVX_Vector q3 = *(const HVX_UVector *)(const void *)(q + 96u);

            HVX_Vector acc0 = v_zero;
            HVX_Vector acc1 = v_zero;
            HVX_Vector acc2 = v_zero;
            HVX_Vector acc3 = v_zero;
            float m = -1e30f;
            float l = 0.0f;

            for (uint32_t p = 0u; p < len; p++) {
                const uint16_t *kp = kh_base + (size_t)p * 128u;
                const uint16_t *vp = vh_base + (size_t)p * 128u;

                HVX_Vector kh0 = *(const HVX_UVector *)(const void *)(kp +  0u);
                HVX_Vector kh1 = *(const HVX_UVector *)(const void *)(kp + 64u);
                HVX_VectorPair kp01 = roar_hvx_f16_to_f32_pair(kh0);
                HVX_VectorPair kp23 = roar_hvx_f16_to_f32_pair(kh1);

                HVX_Vector d01 = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(q0, Q6_V_lo_W(kp01)),
                    Q6_Vqf32_vmpy_VsfVsf(q1, Q6_V_hi_W(kp01)));
                HVX_Vector d23 = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(q2, Q6_V_lo_W(kp23)),
                    Q6_Vqf32_vmpy_VsfVsf(q3, Q6_V_hi_W(kp23)));
                float dot = roar_hvx_hsum_qf32(Q6_Vqf32_vadd_Vqf32Vqf32(d01, d23));

                float s = dot * scale;
                float m_new = (s > m) ? s : m;
                float alpha = (l == 0.0f) ? 0.0f : roar_expf(m - m_new);
                float beta  = roar_expf(s - m_new);
                l = l * alpha + beta;
                m = m_new;

                HVX_Vector v_alpha = roar_hvx_vsplat_f32(alpha);
                HVX_Vector v_beta  = roar_hvx_vsplat_f32(beta);
                HVX_Vector vh0 = *(const HVX_UVector *)(const void *)(vp +  0u);
                HVX_Vector vh1 = *(const HVX_UVector *)(const void *)(vp + 64u);
                HVX_VectorPair vp01 = roar_hvx_f16_to_f32_pair(vh0);
                HVX_VectorPair vp23 = roar_hvx_f16_to_f32_pair(vh1);

                acc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(acc0, v_alpha),
                    Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vp01), v_beta)));
                acc1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(acc1, v_alpha),
                    Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vp01), v_beta)));
                acc2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(acc2, v_alpha),
                    Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vp23), v_beta)));
                acc3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(acc3, v_alpha),
                    Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vp23), v_beta)));
            }

            float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            HVX_Vector v_inv = roar_hvx_vsplat_f32(inv_l);
            *((HVX_UVector *)(void *)(out +  0u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc0, v_inv));
            *((HVX_UVector *)(void *)(out + 32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc1, v_inv));
            *((HVX_UVector *)(void *)(out + 64u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc2, v_inv));
            *((HVX_UVector *)(void *)(out + 96u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(acc3, v_inv));
        }
    }
}

/* Pure-HVX horizontal max of 32 finite FP32 lanes using order-preserving bijection. */
static inline float roar_q8_hvx_max32_sf(HVX_Vector v) {
    HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector flip = Q6_V_vand_VV(Q6_Vw_vasr_VwR(v, 31), v_abs_mask);
    HVX_Vector s = Q6_V_vxor_VV(v, flip);
    s = Q6_Vw_vmax_VwVw(s, Q6_V_vror_VR(s, 64));
    s = Q6_Vw_vmax_VwVw(s, Q6_V_vror_VR(s, 32));
    s = Q6_Vw_vmax_VwVw(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vw_vmax_VwVw(s, Q6_V_vror_VR(s, 8));
    s = Q6_Vw_vmax_VwVw(s, Q6_V_vror_VR(s, 4));
    int32_t tmp[32] __attribute__((aligned(128)));
    *((HVX_Vector *)(void *)tmp) = s;
    uint32_t u = (uint32_t)tmp[0];
    if (u & 0x80000000u) u ^= 0x7fffffffu;
    return rt_u32_to_f32(u);
}

/* Pure-HVX 32-key online-softmax FlashAttention for head_dim == 64 (Whisper Small & Turbo).
 * Each FP16 K/V row is exactly 128 B = 1 single HVX_Vector (ZERO scalar VTCM LUT reads!).
 * Prefetches next 32 K/V rows (4 KiB each) via roar_l2fetch_1d and runs 1 HVX expf per 32 keys. */
ROAR_NOINLINE static void roar_dec_gqa_attn_worker_hd64(
    const roar_dec_attn_job_t *j, uint32_t start, uint32_t end) {
    uint32_t group = (j->n_kv_heads > 0u) ? (j->n_q_heads / j->n_kv_heads) : 1u;
    if (group == 0u) group = 1u;
    float scale = j->scale;
    const HVX_Vector v_zero = Q6_V_vzero();
    float sbuf[32] __attribute__((aligned(128)));
    float pbuf[32] __attribute__((aligned(128)));

    for (uint32_t qh = start; qh < end; qh++) {
        uint32_t kvh = j->is_causal ? (qh / group) : qh;
        if (kvh >= j->n_kv_heads) kvh = j->n_kv_heads - 1u;
        const uint16_t *kh_base = j->k_cache + (size_t)kvh * j->max_pos * 64u;
        const uint16_t *vh_base = j->v_cache + (size_t)kvh * j->max_pos * 64u;

        /* Fast multi-query reuse for non-causal cross-attention prefill (e.g. prompt_len=4). */
        uint32_t t = 0u;
        if (!j->is_causal && j->n_tok >= 2u) {
            uint32_t len = j->kv_len;
            if (len > j->max_pos) len = j->max_pos;
            float sbuf2[2][32] __attribute__((aligned(128)));
            float pbuf2[2][32] __attribute__((aligned(128)));
            for (; t + 1u < j->n_tok; t += 2u) {
                const float *q0p = j->q_f32 + ((size_t)(t + 0u) * j->n_q_heads + qh) * 64u;
                const float *q1p = j->q_f32 + ((size_t)(t + 1u) * j->n_q_heads + qh) * 64u;
                float *o0p = j->out_f32 + ((size_t)(t + 0u) * j->n_q_heads + qh) * 64u;
                float *o1p = j->out_f32 + ((size_t)(t + 1u) * j->n_q_heads + qh) * 64u;
                if (len == 0u) {
                    *((HVX_UVector *)(void *)(o0p +  0u)) = v_zero;
                    *((HVX_UVector *)(void *)(o0p + 32u)) = v_zero;
                    *((HVX_UVector *)(void *)(o1p +  0u)) = v_zero;
                    *((HVX_UVector *)(void *)(o1p + 32u)) = v_zero;
                    continue;
                }
                HVX_Vector q0_0 = *(const HVX_UVector *)(const void *)(q0p +  0u);
                HVX_Vector q0_1 = *(const HVX_UVector *)(const void *)(q0p + 32u);
                HVX_Vector q1_0 = *(const HVX_UVector *)(const void *)(q1p +  0u);
                HVX_Vector q1_1 = *(const HVX_UVector *)(const void *)(q1p + 32u);
                HVX_Vector a0_0 = v_zero, a0_1 = v_zero;
                HVX_Vector a1_0 = v_zero, a1_1 = v_zero;
                float m0 = -1e30f, l0 = 0.0f;
                float m1 = -1e30f, l1 = 0.0f;
                for (uint32_t p0 = 0u; p0 < len; p0 += 32u) {
                    uint32_t k_cnt = len - p0;
                    if (k_cnt > 32u) k_cnt = 32u;
                    if (p0 + 32u < len) {
                        uint32_t pf = len - (p0 + 32u);
                        if (pf > 32u) pf = 32u;
                        roar_l2fetch_1d(kh_base + (size_t)(p0 + 32u) * 64u, pf * 128u);
                        roar_l2fetch_1d(vh_base + (size_t)(p0 + 32u) * 64u, pf * 128u);
                    }
                    for (uint32_t kl = 0u; kl < k_cnt; kl++) {
                        HVX_Vector kh = *(const HVX_UVector *)(const void *)(kh_base + (size_t)(p0 + kl) * 64u);
                        HVX_VectorPair kp = roar_hvx_f16_to_f32_pair(kh);
                        HVX_Vector k0 = Q6_V_lo_W(kp);
                        HVX_Vector k1 = Q6_V_hi_W(kp);
                        sbuf2[0][kl] = roar_hvx_hsum_qf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                            Q6_Vqf32_vmpy_VsfVsf(q0_0, k0), Q6_Vqf32_vmpy_VsfVsf(q0_1, k1))) * scale;
                        sbuf2[1][kl] = roar_hvx_hsum_qf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                            Q6_Vqf32_vmpy_VsfVsf(q1_0, k0), Q6_Vqf32_vmpy_VsfVsf(q1_1, k1))) * scale;
                    }
                    for (uint32_t kl = k_cnt; kl < 32u; kl++) {
                        sbuf2[0][kl] = -1e30f;
                        sbuf2[1][kl] = -1e30f;
                    }
                    HVX_VectorPred q_k = Q6_Q_vsetq_R((int32_t)(k_cnt * 4u));
                    /* Row 0 softmax */
                    {
                        HVX_Vector vs = *(const HVX_Vector *)(const void *)sbuf2[0];
                        float m_blk = roar_q8_hvx_max32_sf(vs);
                        float m_new = (m_blk > m0) ? m_blk : m0;
                        float alpha = (l0 == 0.0f) ? 0.0f : roar_expf(m0 - m_new);
                        HVX_Vector vd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                            Q6_Vqf32_vadd_VsfVsf(vs, v_zero),
                            Q6_Vqf32_vadd_VsfVsf(roar_hvx_vsplat_f32(m_new), v_zero)));
                        HVX_Vector vp = roar_hvx_expf_le0_sf(vd);
                        if (k_cnt < 32u) vp = Q6_V_vmux_QVV(q_k, vp, v_zero);
                        *((HVX_Vector *)(void *)pbuf2[0]) = vp;
                        l0 = l0 * alpha + roar_hvx_hsum_qf32(Q6_Vqf32_vadd_Vqf32Vsf(v_zero, vp));
                        m0 = m_new;
                        if (alpha != 1.0f) {
                            HVX_Vector va = roar_hvx_vsplat_f32(alpha);
                            a0_0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a0_0), va);
                            a0_1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a0_1), va);
                        }
                    }
                    /* Row 1 softmax */
                    {
                        HVX_Vector vs = *(const HVX_Vector *)(const void *)sbuf2[1];
                        float m_blk = roar_q8_hvx_max32_sf(vs);
                        float m_new = (m_blk > m1) ? m_blk : m1;
                        float alpha = (l1 == 0.0f) ? 0.0f : roar_expf(m1 - m_new);
                        HVX_Vector vd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                            Q6_Vqf32_vadd_VsfVsf(vs, v_zero),
                            Q6_Vqf32_vadd_VsfVsf(roar_hvx_vsplat_f32(m_new), v_zero)));
                        HVX_Vector vp = roar_hvx_expf_le0_sf(vd);
                        if (k_cnt < 32u) vp = Q6_V_vmux_QVV(q_k, vp, v_zero);
                        *((HVX_Vector *)(void *)pbuf2[1]) = vp;
                        l1 = l1 * alpha + roar_hvx_hsum_qf32(Q6_Vqf32_vadd_Vqf32Vsf(v_zero, vp));
                        m1 = m_new;
                        if (alpha != 1.0f) {
                            HVX_Vector va = roar_hvx_vsplat_f32(alpha);
                            a1_0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a1_0), va);
                            a1_1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a1_1), va);
                        }
                    }
                    for (uint32_t kl = 0u; kl < k_cnt; kl++) {
                        HVX_Vector vh = *(const HVX_UVector *)(const void *)(vh_base + (size_t)(p0 + kl) * 64u);
                        HVX_VectorPair vp = roar_hvx_f16_to_f32_pair(vh);
                        HVX_Vector v0 = Q6_V_lo_W(vp);
                        HVX_Vector v1 = Q6_V_hi_W(vp);
                        HVX_Vector w0 = roar_hvx_vsplat_f32(pbuf2[0][kl]);
                        HVX_Vector w1 = roar_hvx_vsplat_f32(pbuf2[1][kl]);
                        a0_0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0_0, Q6_Vqf32_vmpy_VsfVsf(w0, v0));
                        a0_1 = Q6_Vqf32_vadd_Vqf32Vqf32(a0_1, Q6_Vqf32_vmpy_VsfVsf(w0, v1));
                        a1_0 = Q6_Vqf32_vadd_Vqf32Vqf32(a1_0, Q6_Vqf32_vmpy_VsfVsf(w1, v0));
                        a1_1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1_1, Q6_Vqf32_vmpy_VsfVsf(w1, v1));
                    }
                }
                HVX_Vector vi0 = roar_hvx_vsplat_f32((l0 > 0.0f) ? (1.0f / l0) : 0.0f);
                HVX_Vector vi1 = roar_hvx_vsplat_f32((l1 > 0.0f) ? (1.0f / l1) : 0.0f);
                *((HVX_UVector *)(void *)(o0p +  0u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a0_0), vi0));
                *((HVX_UVector *)(void *)(o0p + 32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a0_1), vi0));
                *((HVX_UVector *)(void *)(o1p +  0u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a1_0), vi1));
                *((HVX_UVector *)(void *)(o1p + 32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(a1_1), vi1));
            }
        }

        for (; t < j->n_tok; t++) {
            uint32_t len = j->is_causal ? (j->past_len + t + 1u) : j->kv_len;
            if (len > j->max_pos) len = j->max_pos;
            const float *q = j->q_f32 + ((size_t)t * j->n_q_heads + qh) * 64u;
            float *out = j->out_f32 + ((size_t)t * j->n_q_heads + qh) * 64u;

            if (len == 0u) {
                *((HVX_UVector *)(void *)(out +  0u)) = v_zero;
                *((HVX_UVector *)(void *)(out + 32u)) = v_zero;
                continue;
            }

            HVX_Vector q0 = *(const HVX_UVector *)(const void *)(q +  0u);
            HVX_Vector q1 = *(const HVX_UVector *)(const void *)(q + 32u);
            HVX_Vector acc0 = v_zero;
            HVX_Vector acc1 = v_zero;
            float m = -1e30f;
            float l = 0.0f;

            if (len >= 32u) {
                roar_l2fetch_1d(kh_base, 32u * 128u);
                roar_l2fetch_1d(vh_base, 32u * 128u);
            }

            for (uint32_t p0 = 0u; p0 < len; p0 += 32u) {
                uint32_t k_cnt = len - p0;
                if (k_cnt > 32u) k_cnt = 32u;
                if (p0 + 32u < len) {
                    uint32_t pf = len - (p0 + 32u);
                    if (pf > 32u) pf = 32u;
                    roar_l2fetch_1d(kh_base + (size_t)(p0 + 32u) * 64u, pf * 128u);
                    roar_l2fetch_1d(vh_base + (size_t)(p0 + 32u) * 64u, pf * 128u);
                }

                for (uint32_t kl = 0u; kl < k_cnt; kl++) {
                    HVX_Vector kh = *(const HVX_UVector *)(const void *)(kh_base + (size_t)(p0 + kl) * 64u);
                    HVX_VectorPair kp = roar_hvx_f16_to_f32_pair(kh);
                    HVX_Vector d01 = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vmpy_VsfVsf(q0, Q6_V_lo_W(kp)),
                        Q6_Vqf32_vmpy_VsfVsf(q1, Q6_V_hi_W(kp)));
                    sbuf[kl] = roar_hvx_hsum_qf32(d01) * scale;
                }
                for (uint32_t kl = k_cnt; kl < 32u; kl++) sbuf[kl] = -1e30f;

                HVX_Vector vs = *(const HVX_Vector *)(const void *)sbuf;
                float m_blk = roar_q8_hvx_max32_sf(vs);
                float m_new = (m_blk > m) ? m_blk : m;
                float alpha = (l == 0.0f) ? 0.0f : roar_expf(m - m_new);
                HVX_Vector vd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                    Q6_Vqf32_vadd_VsfVsf(vs, v_zero),
                    Q6_Vqf32_vadd_VsfVsf(roar_hvx_vsplat_f32(m_new), v_zero)));
                HVX_Vector vp = roar_hvx_expf_le0_sf(vd);
                if (k_cnt < 32u) {
                    HVX_VectorPred q_k = Q6_Q_vsetq_R((int32_t)(k_cnt * 4u));
                    vp = Q6_V_vmux_QVV(q_k, vp, v_zero);
                }
                *((HVX_Vector *)(void *)pbuf) = vp;
                float l_blk = roar_hvx_hsum_qf32(Q6_Vqf32_vadd_Vqf32Vsf(v_zero, vp));
                l = l * alpha + l_blk;
                m = m_new;

                if (alpha != 1.0f) {
                    HVX_Vector v_alpha = roar_hvx_vsplat_f32(alpha);
                    acc0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(acc0), v_alpha);
                    acc1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(acc1), v_alpha);
                }

                for (uint32_t kl = 0u; kl < k_cnt; kl++) {
                    HVX_Vector vh = *(const HVX_UVector *)(const void *)(vh_base + (size_t)(p0 + kl) * 64u);
                    HVX_VectorPair vp_f = roar_hvx_f16_to_f32_pair(vh);
                    HVX_Vector v_beta = roar_hvx_vsplat_f32(pbuf[kl]);
                    acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vp_f), v_beta));
                    acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vp_f), v_beta));
                }
            }

            float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            HVX_Vector v_inv = roar_hvx_vsplat_f32(inv_l);
            *((HVX_UVector *)(void *)(out +  0u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(acc0), v_inv));
            *((HVX_UVector *)(void *)(out + 32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(acc1), v_inv));
        }
    }
}

ROAR_NOINLINE static void roar_dec_gqa_attn_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_dec_attn_job_t *j = (const roar_dec_attn_job_t *)arg;
    if (j->head_dim == 128u) {
        roar_dec_gqa_attn_worker_hd128(j, start, end);
        return;
    }
    if (j->head_dim == 64u) {
        roar_dec_gqa_attn_worker_hd64(j, start, end);
        return;
    }
    const float *lut = roar_f16_lut();
    uint32_t hd = j->head_dim;
    uint32_t group = (j->n_kv_heads > 0u) ? (j->n_q_heads / j->n_kv_heads) : 1u;
    if (group == 0u) group = 1u;
    float scale = j->scale;

    float acc[256];
    if (hd > 256u) return;

    for (uint32_t qh = start; qh < end; qh++) {
        uint32_t kvh = j->is_causal ? (qh / group) : qh;
        if (kvh >= j->n_kv_heads) kvh = j->n_kv_heads - 1u;
        const uint16_t *kh_base = j->k_cache + (size_t)kvh * j->max_pos * hd;
        const uint16_t *vh_base = j->v_cache + (size_t)kvh * j->max_pos * hd;

        for (uint32_t t = 0u; t < j->n_tok; t++) {
            uint32_t len = j->is_causal ? (j->past_len + t + 1u) : j->kv_len;
            if (len > j->max_pos) len = j->max_pos;
            const float *q = j->q_f32 + ((size_t)t * j->n_q_heads + qh) * hd;
            float *out = j->out_f32 + ((size_t)t * j->n_q_heads + qh) * hd;

            if (len == 0u) {
                for (uint32_t d = 0u; d < hd; d++) out[d] = 0.0f;
                continue;
            }

            float m = -1e30f;
            float l = 0.0f;
            for (uint32_t d = 0u; d < hd; d++) acc[d] = 0.0f;

            for (uint32_t p = 0u; p < len; p++) {
                const uint16_t *kp = kh_base + (size_t)p * hd;
                const uint16_t *vp = vh_base + (size_t)p * hd;
                float dot = 0.0f;
                for (uint32_t d = 0u; d < hd; d++) {
                    dot += q[d] * lut[kp[d]];
                }
                float s = dot * scale;
                float m_new = (s > m) ? s : m;
                float alpha = (l == 0.0f) ? 0.0f : roar_expf(m - m_new);
                float beta  = roar_expf(s - m_new);
                l = l * alpha + beta;
                for (uint32_t d = 0u; d < hd; d++) {
                    acc[d] = acc[d] * alpha + beta * lut[vp[d]];
                }
                m = m_new;
            }

            float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            for (uint32_t d = 0u; d < hd; d++) {
                out[d] = acc[d] * inv_l;
            }
        }
    }
}

static void roar_dec_gqa_attn_f16(
    const float *q_f32,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    uint32_t n_tok,
    uint32_t past_len,
    uint32_t max_pos,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    int is_causal,
    uint32_t kv_len,
    float *out_f32) {
    if (n_tok == 0u || n_q_heads == 0u || head_dim == 0u) return;
    roar_dec_attn_job_t job;
    job.q_f32      = q_f32;
    job.k_cache    = k_cache;
    job.v_cache    = v_cache;
    job.n_tok      = n_tok;
    job.past_len   = past_len;
    job.max_pos    = max_pos;
    job.n_q_heads  = n_q_heads;
    job.n_kv_heads = n_kv_heads;
    job.head_dim   = head_dim;
    job.is_causal  = is_causal;
    job.kv_len     = kv_len;
    job.scale      = 1.0f / roar_sqrtf((float)head_dim);
    job.out_f32    = out_f32;
    roar_parallel_for(n_q_heads, roar_dec_gqa_attn_worker, &job);
}

/* Multi-lane FP16 KV store: writes src_f32[b] ([nh, hd]) to kv_ptrs[b] at [h, pos_arr[b], 0..hd). */
static void roar_dec_batch_kv_store_f16(
    const float *src_f32,
    uint16_t *const *kv_ptrs,
    const uint32_t *pos_arr,
    uint32_t n_lanes,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t max_pos) {
    if (!src_f32 || !kv_ptrs || !pos_arr || n_lanes == 0u || n_heads == 0u || head_dim == 0u) return;
    for (uint32_t b = 0u; b < n_lanes; b++) {
        uint32_t pos = pos_arr[b];
        if (pos >= max_pos) continue;
        uint16_t *kv = kv_ptrs[b];
        if (!kv) continue;
        const float *sb = src_f32 + (size_t)b * n_heads * head_dim;
        for (uint32_t h = 0u; h < n_heads; h++) {
            const float *sh = sb + (size_t)h * head_dim;
            uint16_t *dh = kv + ((size_t)h * max_pos + pos) * head_dim;
            uint32_t d = 0u;
            for (; d + 64u <= head_dim; d += 64u) {
                HVX_Vector v0 = *(const HVX_UVector *)(const void *)(sh + d +  0u);
                HVX_Vector v1 = *(const HVX_UVector *)(const void *)(sh + d + 32u);
                *((HVX_UVector *)(void *)(dh + d)) = roar_hvx_f32_to_f16(v0, v1);
            }
            for (; d < head_dim; d++) {
                dh[d] = roar_f32_to_f16_rne(sh[d]);
            }
        }
    }
}

typedef struct {
    const float            *q_f32;
    const uint16_t *const  *k_ptrs;
    const uint16_t *const  *v_ptrs;
    const uint32_t         *kv_lens;
    uint32_t                n_lanes;
    uint32_t                max_pos;
    uint32_t                n_q_heads;
    uint32_t                n_kv_heads;
    uint32_t                head_dim;
    float                   scale;
    float                  *out_f32;
} roar_dec_batch_attn_job_t;

ROAR_NOINLINE static void roar_dec_batch_gqa_attn_worker_hd64(
    const roar_dec_batch_attn_job_t *j, uint32_t start, uint32_t end) {
    uint32_t group = (j->n_kv_heads > 0u) ? (j->n_q_heads / j->n_kv_heads) : 1u;
    if (group == 0u) group = 1u;
    float scale = j->scale;
    const HVX_Vector v_zero = Q6_V_vzero();
    float sbuf[32] __attribute__((aligned(128)));
    float pbuf[32] __attribute__((aligned(128)));

    uint32_t b = start / j->n_q_heads;
    uint32_t qh = start - b * j->n_q_heads;

    for (uint32_t idx = start; idx < end; idx++) {
        uint32_t kvh = qh / group;
        if (kvh >= j->n_kv_heads) kvh = j->n_kv_heads - 1u;
        uint32_t len = j->kv_lens[b];
        if (len > j->max_pos) len = j->max_pos;
        const float *q = j->q_f32 + ((size_t)b * j->n_q_heads + qh) * 64u;
        float *out = j->out_f32 + ((size_t)b * j->n_q_heads + qh) * 64u;
        const uint16_t *k_cache = j->k_ptrs[b];
        const uint16_t *v_cache = j->v_ptrs[b];

        if (len == 0u || !k_cache || !v_cache) {
            *((HVX_UVector *)(void *)(out +  0u)) = v_zero;
            *((HVX_UVector *)(void *)(out + 32u)) = v_zero;
        } else {
            const uint16_t *kh_base = k_cache + (size_t)kvh * j->max_pos * 64u;
            const uint16_t *vh_base = v_cache + (size_t)kvh * j->max_pos * 64u;
            HVX_Vector q0 = *(const HVX_UVector *)(const void *)(q +  0u);
            HVX_Vector q1 = *(const HVX_UVector *)(const void *)(q + 32u);
            HVX_Vector acc0 = v_zero;
            HVX_Vector acc1 = v_zero;
            float m = -1e30f;
            float l = 0.0f;

            if (len >= 32u) {
                roar_l2fetch_1d(kh_base, 32u * 128u);
                roar_l2fetch_1d(vh_base, 32u * 128u);
            }

            for (uint32_t p0 = 0u; p0 < len; p0 += 32u) {
                uint32_t k_cnt = len - p0;
                if (k_cnt > 32u) k_cnt = 32u;
                if (p0 + 32u < len) {
                    uint32_t pf = len - (p0 + 32u);
                    if (pf > 32u) pf = 32u;
                    roar_l2fetch_1d(kh_base + (size_t)(p0 + 32u) * 64u, pf * 128u);
                    roar_l2fetch_1d(vh_base + (size_t)(p0 + 32u) * 64u, pf * 128u);
                }

                for (uint32_t kl = 0u; kl < k_cnt; kl++) {
                    HVX_Vector kh = *(const HVX_UVector *)(const void *)(kh_base + (size_t)(p0 + kl) * 64u);
                    HVX_VectorPair kp = roar_hvx_f16_to_f32_pair(kh);
                    HVX_Vector d01 = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vmpy_VsfVsf(q0, Q6_V_lo_W(kp)),
                        Q6_Vqf32_vmpy_VsfVsf(q1, Q6_V_hi_W(kp)));
                    sbuf[kl] = roar_hvx_hsum_qf32(d01) * scale;
                }
                for (uint32_t kl = k_cnt; kl < 32u; kl++) sbuf[kl] = -1e30f;

                HVX_Vector vs = *(const HVX_Vector *)(const void *)sbuf;
                float m_blk = roar_q8_hvx_max32_sf(vs);
                float m_new = (m_blk > m) ? m_blk : m;
                float alpha = (l == 0.0f) ? 0.0f : roar_expf(m - m_new);
                HVX_Vector vd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                    Q6_Vqf32_vadd_VsfVsf(vs, v_zero),
                    Q6_Vqf32_vadd_VsfVsf(roar_hvx_vsplat_f32(m_new), v_zero)));
                HVX_Vector vp = roar_hvx_expf_le0_sf(vd);
                if (k_cnt < 32u) {
                    HVX_VectorPred q_k = Q6_Q_vsetq_R((int32_t)(k_cnt * 4u));
                    vp = Q6_V_vmux_QVV(q_k, vp, v_zero);
                }
                *((HVX_Vector *)(void *)pbuf) = vp;
                float l_blk = roar_hvx_hsum_qf32(Q6_Vqf32_vadd_Vqf32Vsf(v_zero, vp));
                l = l * alpha + l_blk;
                m = m_new;

                if (alpha != 1.0f) {
                    HVX_Vector v_alpha = roar_hvx_vsplat_f32(alpha);
                    acc0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(acc0), v_alpha);
                    acc1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(acc1), v_alpha);
                }

                for (uint32_t kl = 0u; kl < k_cnt; kl++) {
                    HVX_Vector vh = *(const HVX_UVector *)(const void *)(vh_base + (size_t)(p0 + kl) * 64u);
                    HVX_VectorPair vp_f = roar_hvx_f16_to_f32_pair(vh);
                    HVX_Vector v_beta = roar_hvx_vsplat_f32(pbuf[kl]);
                    acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vp_f), v_beta));
                    acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vp_f), v_beta));
                }
            }

            float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            HVX_Vector v_inv = roar_hvx_vsplat_f32(inv_l);
            *((HVX_UVector *)(void *)(out +  0u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(acc0), v_inv));
            *((HVX_UVector *)(void *)(out + 32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(acc1), v_inv));
        }

        if (++qh == j->n_q_heads) {
            qh = 0u;
            b++;
        }
    }
}

ROAR_NOINLINE static void roar_dec_batch_gqa_attn_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_dec_batch_attn_job_t *j = (const roar_dec_batch_attn_job_t *)arg;
    if (j->head_dim == 64u) {
        roar_dec_batch_gqa_attn_worker_hd64(j, start, end);
        return;
    }
    const float *lut = roar_f16_lut();
    uint32_t hd = j->head_dim;
    if (hd > 256u) return;
    uint32_t group = (j->n_kv_heads > 0u) ? (j->n_q_heads / j->n_kv_heads) : 1u;
    if (group == 0u) group = 1u;
    float scale = j->scale;
    float acc[256];

    uint32_t b = start / j->n_q_heads;
    uint32_t qh = start - b * j->n_q_heads;

    for (uint32_t idx = start; idx < end; idx++) {
        uint32_t kvh = qh / group;
        if (kvh >= j->n_kv_heads) kvh = j->n_kv_heads - 1u;
        uint32_t len = j->kv_lens[b];
        if (len > j->max_pos) len = j->max_pos;
        const float *q = j->q_f32 + ((size_t)b * j->n_q_heads + qh) * hd;
        float *out = j->out_f32 + ((size_t)b * j->n_q_heads + qh) * hd;
        const uint16_t *k_cache = j->k_ptrs[b];
        const uint16_t *v_cache = j->v_ptrs[b];

        if (len == 0u || !k_cache || !v_cache) {
            for (uint32_t d = 0u; d < hd; d++) out[d] = 0.0f;
        } else {
            const uint16_t *kh_base = k_cache + (size_t)kvh * j->max_pos * hd;
            const uint16_t *vh_base = v_cache + (size_t)kvh * j->max_pos * hd;
            float m = -1e30f;
            float l = 0.0f;
            for (uint32_t d = 0u; d < hd; d++) acc[d] = 0.0f;

            for (uint32_t p = 0u; p < len; p++) {
                const uint16_t *kp = kh_base + (size_t)p * hd;
                const uint16_t *vp = vh_base + (size_t)p * hd;
                float dot = 0.0f;
                for (uint32_t d = 0u; d < hd; d++) dot += q[d] * lut[kp[d]];
                float s = dot * scale;
                float m_new = (s > m) ? s : m;
                float alpha = (l == 0.0f) ? 0.0f : roar_expf(m - m_new);
                float beta  = roar_expf(s - m_new);
                l = l * alpha + beta;
                for (uint32_t d = 0u; d < hd; d++) acc[d] = acc[d] * alpha + beta * lut[vp[d]];
                m = m_new;
            }
            float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            for (uint32_t d = 0u; d < hd; d++) out[d] = acc[d] * inv_l;
        }

        if (++qh == j->n_q_heads) {
            qh = 0u;
            b++;
        }
    }
}

/* Single parallel_for across all (lane, head) pairs for multi-lane FP16 attention. */
static void roar_dec_batch_gqa_attn_f16(
    const float *q_f32,
    const uint16_t *const *k_ptrs,
    const uint16_t *const *v_ptrs,
    const uint32_t *kv_lens,
    uint32_t n_lanes,
    uint32_t max_pos,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    float *out_f32) {
    if (!q_f32 || !k_ptrs || !v_ptrs || !kv_lens || !out_f32) return;
    if (n_lanes == 0u || n_q_heads == 0u || head_dim == 0u) return;
    roar_dec_batch_attn_job_t job;
    job.q_f32      = q_f32;
    job.k_ptrs     = k_ptrs;
    job.v_ptrs     = v_ptrs;
    job.kv_lens    = kv_lens;
    job.n_lanes    = n_lanes;
    job.max_pos    = max_pos;
    job.n_q_heads  = n_q_heads;
    job.n_kv_heads = n_kv_heads;
    job.head_dim   = head_dim;
    job.scale      = 1.0f / roar_sqrtf((float)head_dim);
    job.out_f32    = out_f32;
    roar_parallel_for(n_lanes * n_q_heads, roar_dec_batch_gqa_attn_worker, &job);
}

#endif /* ROAR_DSP_Q8_HVX_INC */
