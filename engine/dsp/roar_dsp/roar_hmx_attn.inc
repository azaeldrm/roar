/* SPDX-License-Identifier: MIT
 * Bidirectional Encoder FlashAttention:
 *  - Primary fast path: 4-thread VTCM-staged pure-HVX FlashAttention (full FP32 precision,
 *    2 queries per pass for head_dim <= 160, 32-key online softmax blocks in HVX,
 *    ~1.0 MiB VTCM slice per thread inside VTCM_HMX_POOL preserving the 4 KiB bias tile).
 *  - Extended-T fallback: HMX FP16 32x32 tile FlashAttention when 2*T*hd*4 > slice bytes.
 *  - General fallback: multi-threaded scalar attention for odd head_dim.
 *
 * Input / output layout: [t_valid, n_heads * head_dim] FP32
 *   (head_dim = 96 for Cohere Nano, 160 for Cohere 2B — both exact multiples of 32!)
 */
#ifndef ROAR_DSP_HMX_ATTN_INC
#define ROAR_DSP_HMX_ATTN_INC

#define ROAR_ATTN_BQ 32u
#define ROAR_ATTN_BK 64u
#define ROAR_ATTN_MAX_HD 256u
#define ROAR_ATTN_VTCM_SLICE_BYTES (((VTCM_HMX_POOL_BYTES - ROAR_HMX_BIAS_BYTES) / ROAR_MAX_WORKERS) & ~127u)

typedef struct {
    const float *q;
    const float *k;
    const float *v;
    uint32_t     t_valid;
    uint32_t     n_heads;
    uint32_t     head_dim;
    float        scale;
    float       *out;
} roar_bidir_attn_job_t;

/* Pure-HVX horizontal max of 32 finite FP32 lanes using order-preserving sign-magnitude
 * -> two's-complement bijection (avoids Q6_Vsf_vmax_VsfVsf host-emu bug; exact on v73/v75/v79). */
static inline float roar_hvx_max32_sf(HVX_Vector v) {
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

/* Compute online softmax update for one 32-key score block in pure HVX (full FP32 precision).
 * Returns alpha = exp(m_old - m_new) so caller can rescale o_acc. */
static inline float roar_attn_hvx_softmax32(
    const float *sbuf,
    uint32_t k_cnt,
    float *m_run,
    float *l_run,
    float *pbuf) {
    HVX_Vector vs = *(const HVX_Vector *)(const void *)sbuf;
    float m_blk = roar_hvx_max32_sf(vs);
    float m_old = *m_run;
    float m_new = (m_blk > m_old) ? m_blk : m_old;
    float alpha = (*l_run == 0.0f) ? 0.0f : roar_expf(m_old - m_new);

    HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_mnew = roar_hvx_vsplat_f32(m_new);
    HVX_Vector vd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
        Q6_Vqf32_vadd_VsfVsf(vs, v_zero),
        Q6_Vqf32_vadd_VsfVsf(v_mnew, v_zero)));
    HVX_Vector vp = roar_hvx_expf_le0_sf(vd);
    if (k_cnt < 32u) {
        HVX_VectorPred q_k = Q6_Q_vsetq_R((int32_t)(k_cnt * 4u));
        vp = Q6_V_vmux_QVV(q_k, vp, v_zero);
    }
    *((HVX_Vector *)(void *)pbuf) = vp;
    float l_blk = roar_hvx_hsum_qf32(Q6_Vqf32_vadd_Vqf32Vsf(v_zero, vp));
    *l_run = (*l_run) * alpha + l_blk;
    *m_run = m_new;
    return alpha;
}

/* 4-thread VTCM-staged pure-HVX Bidirectional FlashAttention worker.
 * Each thread gathers its head's K[T, hd] and V[T, hd] contiguously into its private
 * ~1.0 MiB VTCM slice (preserving the 4 KiB HMX bias tile at pool+0), then runs tiled
 * 32-key online-softmax FlashAttention in full FP32 precision with ZERO scalar VTCM reads. */
ROAR_NOINLINE static void roar_enc_bidir_attn_hvx_vtcm_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)n_threads;
    const roar_bidir_attn_job_t *j = (const roar_bidir_attn_job_t *)arg;
    uint8_t *pool = roar_vtcm_ptr(VTCM_HMX_POOL_OFF);
    if (!pool) return;

    const uint32_t T = j->t_valid;
    const uint32_t D = j->n_heads * j->head_dim;
    const uint32_t hd = j->head_dim;
    const uint32_t n_vec = hd >> 5;
    const float scale = j->scale;

    uint8_t *slice = pool + ROAR_HMX_BIAS_BYTES + (size_t)tid * ROAR_ATTN_VTCM_SLICE_BYTES;
    uint32_t kv_bytes = (T * hd * 4u + 127u) & ~127u;
    float *k_vtcm = (float *)(void *)slice;
    float *v_vtcm = (float *)(void *)(slice + kv_bytes);

    float sbuf[2][32] __attribute__((aligned(128)));
    float pbuf[2][32] __attribute__((aligned(128)));
    const HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t h = start; h < end; h++) {
        uint32_t hoff = h * hd;

        /* 1. Gather contiguous K[T, hd] and V[T, hd] into thread-private VTCM slice (HVX + l2fetch). */
        for (uint32_t t = 0u; t < T; t++) {
            if (t + 2u < T) {
                roar_l2fetch_1d(j->k + (size_t)(t + 2u) * D + hoff, hd * (uint32_t)sizeof(float));
                roar_l2fetch_1d(j->v + (size_t)(t + 2u) * D + hoff, hd * (uint32_t)sizeof(float));
            }
            const float *kr = j->k + (size_t)t * D + hoff;
            const float *vr = j->v + (size_t)t * D + hoff;
            float *kd = k_vtcm + (size_t)t * hd;
            float *vd = v_vtcm + (size_t)t * hd;
            for (uint32_t vi = 0u; vi < n_vec; vi++) {
                uint32_t d = vi * 32u;
                *((HVX_Vector *)(void *)(kd + d)) = *(const HVX_UVector *)(const void *)(kr + d);
                *((HVX_Vector *)(void *)(vd + d)) = *(const HVX_UVector *)(const void *)(vr + d);
            }
        }

        /* 2. Two-query-row FlashAttention for head_dim <= 160 (Nano hd=96 -> 3 vecs, 2B hd=160 -> 5 vecs). */
        if (hd == 96u) {
            for (uint32_t q0 = 0u; q0 < T; q0 += 2u) {
                int has_q1 = (q0 + 1u < T);
                const float *qr0 = j->q + (size_t)q0 * D + hoff;
                const float *qr1 = has_q1 ? (qr0 + D) : qr0;
                HVX_Vector q0_0 = *(const HVX_UVector *)(const void *)(qr0 +  0u);
                HVX_Vector q0_1 = *(const HVX_UVector *)(const void *)(qr0 + 32u);
                HVX_Vector q0_2 = *(const HVX_UVector *)(const void *)(qr0 + 64u);
                HVX_Vector q1_0 = has_q1 ? *(const HVX_UVector *)(const void *)(qr1 +  0u) : v_zero;
                HVX_Vector q1_1 = has_q1 ? *(const HVX_UVector *)(const void *)(qr1 + 32u) : v_zero;
                HVX_Vector q1_2 = has_q1 ? *(const HVX_UVector *)(const void *)(qr1 + 64u) : v_zero;

                HVX_Vector o0_0 = v_zero, o0_1 = v_zero, o0_2 = v_zero;
                HVX_Vector o1_0 = v_zero, o1_1 = v_zero, o1_2 = v_zero;
                float m_run[2] = { -1e30f, -1e30f };
                float l_run[2] = { 0.0f, 0.0f };

                for (uint32_t k0 = 0u; k0 < T; k0 += 32u) {
                    uint32_t k_cnt = T - k0;
                    if (k_cnt > 32u) k_cnt = 32u;

                    for (uint32_t kl = 0u; kl < k_cnt; kl++) {
                        const float *kr = k_vtcm + (size_t)(k0 + kl) * 96u;
                        HVX_Vector kv0 = *(const HVX_Vector *)(const void *)(kr +  0u);
                        HVX_Vector kv1 = *(const HVX_Vector *)(const void *)(kr + 32u);
                        HVX_Vector kv2 = *(const HVX_Vector *)(const void *)(kr + 64u);
                        HVX_Vector d0 = Q6_Vqf32_vadd_Vqf32Vqf32(
                            Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(q0_0, kv0),
                                                     Q6_Vqf32_vmpy_VsfVsf(q0_1, kv1)),
                            Q6_Vqf32_vmpy_VsfVsf(q0_2, kv2));
                        sbuf[0][kl] = roar_hvx_hsum_qf32(d0) * scale;
                        if (has_q1) {
                            HVX_Vector d1 = Q6_Vqf32_vadd_Vqf32Vqf32(
                                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(q1_0, kv0),
                                                         Q6_Vqf32_vmpy_VsfVsf(q1_1, kv1)),
                                Q6_Vqf32_vmpy_VsfVsf(q1_2, kv2));
                            sbuf[1][kl] = roar_hvx_hsum_qf32(d1) * scale;
                        }
                    }
                    for (uint32_t kl = k_cnt; kl < 32u; kl++) {
                        sbuf[0][kl] = -1e30f;
                        sbuf[1][kl] = -1e30f;
                    }

                    float a0 = roar_attn_hvx_softmax32(sbuf[0], k_cnt, &m_run[0], &l_run[0], pbuf[0]);
                    if (a0 != 1.0f) {
                        HVX_Vector va0 = roar_hvx_vsplat_f32(a0);
                        o0_0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0_0), va0);
                        o0_1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0_1), va0);
                        o0_2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0_2), va0);
                    }
                    if (has_q1) {
                        float a1 = roar_attn_hvx_softmax32(sbuf[1], k_cnt, &m_run[1], &l_run[1], pbuf[1]);
                        if (a1 != 1.0f) {
                            HVX_Vector va1 = roar_hvx_vsplat_f32(a1);
                            o1_0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o1_0), va1);
                            o1_1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o1_1), va1);
                            o1_2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o1_2), va1);
                        }
                    }

                    for (uint32_t kl = 0u; kl < k_cnt; kl++) {
                        const float *vr = v_vtcm + (size_t)(k0 + kl) * 96u;
                        HVX_Vector vv0 = *(const HVX_Vector *)(const void *)(vr +  0u);
                        HVX_Vector vv1 = *(const HVX_Vector *)(const void *)(vr + 32u);
                        HVX_Vector vv2 = *(const HVX_Vector *)(const void *)(vr + 64u);
                        HVX_Vector vp0 = roar_hvx_vsplat_f32(pbuf[0][kl]);
                        o0_0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_0, Q6_Vqf32_vmpy_VsfVsf(vp0, vv0));
                        o0_1 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_1, Q6_Vqf32_vmpy_VsfVsf(vp0, vv1));
                        o0_2 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_2, Q6_Vqf32_vmpy_VsfVsf(vp0, vv2));
                        if (has_q1) {
                            HVX_Vector vp1 = roar_hvx_vsplat_f32(pbuf[1][kl]);
                            o1_0 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_0, Q6_Vqf32_vmpy_VsfVsf(vp1, vv0));
                            o1_1 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_1, Q6_Vqf32_vmpy_VsfVsf(vp1, vv1));
                            o1_2 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_2, Q6_Vqf32_vmpy_VsfVsf(vp1, vv2));
                        }
                    }
                }

                float inv0 = (l_run[0] > 0.0f) ? (1.0f / l_run[0]) : 0.0f;
                HVX_Vector vi0 = roar_hvx_vsplat_f32(inv0);
                float *or0 = j->out + (size_t)q0 * D + hoff;
                *((HVX_UVector *)(void *)(or0 +  0u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0_0), vi0));
                *((HVX_UVector *)(void *)(or0 + 32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0_1), vi0));
                *((HVX_UVector *)(void *)(or0 + 64u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0_2), vi0));
                if (has_q1) {
                    float inv1 = (l_run[1] > 0.0f) ? (1.0f / l_run[1]) : 0.0f;
                    HVX_Vector vi1 = roar_hvx_vsplat_f32(inv1);
                    float *or1 = or0 + D;
                    *((HVX_UVector *)(void *)(or1 +  0u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o1_0), vi1));
                    *((HVX_UVector *)(void *)(or1 + 32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o1_1), vi1));
                    *((HVX_UVector *)(void *)(or1 + 64u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o1_2), vi1));
                }
            }
            continue;
        }

        if (hd == 160u) {
            for (uint32_t q0 = 0u; q0 < T; q0 += 2u) {
                int has_q1 = (q0 + 1u < T);
                const float *qr0 = j->q + (size_t)q0 * D + hoff;
                const float *qr1 = has_q1 ? (qr0 + D) : qr0;
                HVX_Vector o0_0 = v_zero, o0_1 = v_zero, o0_2 = v_zero, o0_3 = v_zero, o0_4 = v_zero;
                HVX_Vector o1_0 = v_zero, o1_1 = v_zero, o1_2 = v_zero, o1_3 = v_zero, o1_4 = v_zero;
                float m_run[2] = { -1e30f, -1e30f };
                float l_run[2] = { 0.0f, 0.0f };

                /* Copy Q pair into L1D-aligned local buffer to keep HVX regs free (0 spills!) */
                float qb0[160] __attribute__((aligned(128)));
                float qb1[160] __attribute__((aligned(128)));
                for (uint32_t vi = 0u; vi < 5u; vi++) {
                    uint32_t d = vi * 32u;
                    *((HVX_Vector *)(void *)(qb0 + d)) = *(const HVX_UVector *)(const void *)(qr0 + d);
                    if (has_q1) {
                        *((HVX_Vector *)(void *)(qb1 + d)) = *(const HVX_UVector *)(const void *)(qr1 + d);
                    }
                }

                for (uint32_t k0 = 0u; k0 < T; k0 += 32u) {
                    uint32_t k_cnt = T - k0;
                    if (k_cnt > 32u) k_cnt = 32u;

                    for (uint32_t kl = 0u; kl < k_cnt; kl++) {
                        const float *kr = k_vtcm + (size_t)(k0 + kl) * 160u;
                        HVX_Vector d0 = v_zero, d1 = v_zero;
                        for (uint32_t vi = 0u; vi < 5u; vi++) {
                            uint32_t d = vi * 32u;
                            HVX_Vector kv = *(const HVX_Vector *)(const void *)(kr + d);
                            d0 = Q6_Vqf32_vadd_Vqf32Vqf32(d0,
                                Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(qb0 + d), kv));
                            if (has_q1) {
                                d1 = Q6_Vqf32_vadd_Vqf32Vqf32(d1,
                                    Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(qb1 + d), kv));
                            }
                        }
                        sbuf[0][kl] = roar_hvx_hsum_qf32(d0) * scale;
                        if (has_q1) sbuf[1][kl] = roar_hvx_hsum_qf32(d1) * scale;
                    }
                    for (uint32_t kl = k_cnt; kl < 32u; kl++) {
                        sbuf[0][kl] = -1e30f;
                        sbuf[1][kl] = -1e30f;
                    }

                    float a0 = roar_attn_hvx_softmax32(sbuf[0], k_cnt, &m_run[0], &l_run[0], pbuf[0]);
                    if (a0 != 1.0f) {
                        HVX_Vector va0 = roar_hvx_vsplat_f32(a0);
                        o0_0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0_0), va0);
                        o0_1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0_1), va0);
                        o0_2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0_2), va0);
                        o0_3 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0_3), va0);
                        o0_4 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0_4), va0);
                    }
                    if (has_q1) {
                        float a1 = roar_attn_hvx_softmax32(sbuf[1], k_cnt, &m_run[1], &l_run[1], pbuf[1]);
                        if (a1 != 1.0f) {
                            HVX_Vector va1 = roar_hvx_vsplat_f32(a1);
                            o1_0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o1_0), va1);
                            o1_1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o1_1), va1);
                            o1_2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o1_2), va1);
                            o1_3 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o1_3), va1);
                            o1_4 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o1_4), va1);
                        }
                    }

                    for (uint32_t kl = 0u; kl < k_cnt; kl++) {
                        const float *vr = v_vtcm + (size_t)(k0 + kl) * 160u;
                        HVX_Vector vp0 = roar_hvx_vsplat_f32(pbuf[0][kl]);
                        HVX_Vector vp1 = has_q1 ? roar_hvx_vsplat_f32(pbuf[1][kl]) : v_zero;
                        HVX_Vector vv0 = *(const HVX_Vector *)(const void *)(vr +   0u);
                        HVX_Vector vv1 = *(const HVX_Vector *)(const void *)(vr +  32u);
                        HVX_Vector vv2 = *(const HVX_Vector *)(const void *)(vr +  64u);
                        HVX_Vector vv3 = *(const HVX_Vector *)(const void *)(vr +  96u);
                        HVX_Vector vv4 = *(const HVX_Vector *)(const void *)(vr + 128u);
                        o0_0 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_0, Q6_Vqf32_vmpy_VsfVsf(vp0, vv0));
                        o0_1 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_1, Q6_Vqf32_vmpy_VsfVsf(vp0, vv1));
                        o0_2 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_2, Q6_Vqf32_vmpy_VsfVsf(vp0, vv2));
                        o0_3 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_3, Q6_Vqf32_vmpy_VsfVsf(vp0, vv3));
                        o0_4 = Q6_Vqf32_vadd_Vqf32Vqf32(o0_4, Q6_Vqf32_vmpy_VsfVsf(vp0, vv4));
                        if (has_q1) {
                            o1_0 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_0, Q6_Vqf32_vmpy_VsfVsf(vp1, vv0));
                            o1_1 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_1, Q6_Vqf32_vmpy_VsfVsf(vp1, vv1));
                            o1_2 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_2, Q6_Vqf32_vmpy_VsfVsf(vp1, vv2));
                            o1_3 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_3, Q6_Vqf32_vmpy_VsfVsf(vp1, vv3));
                            o1_4 = Q6_Vqf32_vadd_Vqf32Vqf32(o1_4, Q6_Vqf32_vmpy_VsfVsf(vp1, vv4));
                        }
                    }
                }

                float inv0 = (l_run[0] > 0.0f) ? (1.0f / l_run[0]) : 0.0f;
                HVX_Vector vi0 = roar_hvx_vsplat_f32(inv0);
                float *or0 = j->out + (size_t)q0 * D + hoff;
                *((HVX_UVector *)(void *)(or0 +   0u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0_0), vi0));
                *((HVX_UVector *)(void *)(or0 +  32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0_1), vi0));
                *((HVX_UVector *)(void *)(or0 +  64u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0_2), vi0));
                *((HVX_UVector *)(void *)(or0 +  96u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0_3), vi0));
                *((HVX_UVector *)(void *)(or0 + 128u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0_4), vi0));
                if (has_q1) {
                    float inv1 = (l_run[1] > 0.0f) ? (1.0f / l_run[1]) : 0.0f;
                    HVX_Vector vi1 = roar_hvx_vsplat_f32(inv1);
                    float *or1 = or0 + D;
                    *((HVX_UVector *)(void *)(or1 +   0u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o1_0), vi1));
                    *((HVX_UVector *)(void *)(or1 +  32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o1_1), vi1));
                    *((HVX_UVector *)(void *)(or1 +  64u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o1_2), vi1));
                    *((HVX_UVector *)(void *)(or1 +  96u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o1_3), vi1));
                    *((HVX_UVector *)(void *)(or1 + 128u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o1_4), vi1));
                }
            }
            continue;
        }

        /* 3. General multiple-of-32 head_dim <= 256 (1 query row per pass, L1D-buffered o_acc). */
        float o_l1d[ROAR_ATTN_MAX_HD] __attribute__((aligned(128)));
        for (uint32_t q0 = 0u; q0 < T; q0++) {
            const float *qr0 = j->q + (size_t)q0 * D + hoff;
            float m_run = -1e30f;
            float l_run = 0.0f;
            for (uint32_t vi = 0u; vi < n_vec; vi++) {
                *((HVX_Vector *)(void *)(o_l1d + vi * 32u)) = v_zero;
            }

            for (uint32_t k0 = 0u; k0 < T; k0 += 32u) {
                uint32_t k_cnt = T - k0;
                if (k_cnt > 32u) k_cnt = 32u;

                for (uint32_t kl = 0u; kl < k_cnt; kl++) {
                    const float *kr = k_vtcm + (size_t)(k0 + kl) * hd;
                    HVX_Vector d0 = v_zero;
                    for (uint32_t vi = 0u; vi < n_vec; vi++) {
                        uint32_t d = vi * 32u;
                        d0 = Q6_Vqf32_vadd_Vqf32Vqf32(d0,
                            Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(qr0 + d),
                                                 *(const HVX_Vector *)(const void *)(kr + d)));
                    }
                    sbuf[0][kl] = roar_hvx_hsum_qf32(d0) * scale;
                }
                for (uint32_t kl = k_cnt; kl < 32u; kl++) sbuf[0][kl] = -1e30f;

                float a0 = roar_attn_hvx_softmax32(sbuf[0], k_cnt, &m_run, &l_run, pbuf[0]);
                if (a0 != 1.0f) {
                    HVX_Vector va0 = roar_hvx_vsplat_f32(a0);
                    for (uint32_t vi = 0u; vi < n_vec; vi++) {
                        uint32_t d = vi * 32u;
                        HVX_Vector ov = *(const HVX_Vector *)(const void *)(o_l1d + d);
                        *((HVX_Vector *)(void *)(o_l1d + d)) =
                            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ov, va0));
                    }
                }

                for (uint32_t kl = 0u; kl < k_cnt; kl++) {
                    const float *vr = v_vtcm + (size_t)(k0 + kl) * hd;
                    HVX_Vector vp0 = roar_hvx_vsplat_f32(pbuf[0][kl]);
                    for (uint32_t vi = 0u; vi < n_vec; vi++) {
                        uint32_t d = vi * 32u;
                        HVX_Vector ov = *(const HVX_Vector *)(const void *)(o_l1d + d);
                        HVX_Vector vv = *(const HVX_Vector *)(const void *)(vr + d);
                        *((HVX_Vector *)(void *)(o_l1d + d)) =
                            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vp0, vv), ov));
                    }
                }
            }

            float inv0 = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
            HVX_Vector vi0 = roar_hvx_vsplat_f32(inv0);
            float *or0 = j->out + (size_t)q0 * D + hoff;
            for (uint32_t vi = 0u; vi < n_vec; vi++) {
                uint32_t d = vi * 32u;
                HVX_Vector ov = *(const HVX_Vector *)(const void *)(o_l1d + d);
                *((HVX_UVector *)(void *)(or0 + d)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ov, vi0));
            }
        }
    }
}

ROAR_NOINLINE static void roar_enc_bidir_attn_fallback_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_bidir_attn_job_t *j = (const roar_bidir_attn_job_t *)arg;
    uint32_t T = j->t_valid;
    uint32_t D = j->n_heads * j->head_dim;
    uint32_t hd = j->head_dim;
    float scale = j->scale;
    float acc[ROAR_ATTN_MAX_HD];
    if (hd > ROAR_ATTN_MAX_HD) return;

    for (uint32_t h = start; h < end; h++) {
        uint32_t hoff = h * hd;
        for (uint32_t qi = 0u; qi < T; qi++) {
            const float *qr = j->q + (size_t)qi * D + hoff;
            float *orow = j->out + (size_t)qi * D + hoff;
            float m = -1e30f;
            float l = 0.0f;
            for (uint32_t d = 0u; d < hd; d++) acc[d] = 0.0f;

            for (uint32_t kj = 0u; kj < T; kj++) {
                const float *kr = j->k + (size_t)kj * D + hoff;
                const float *vr = j->v + (size_t)kj * D + hoff;
                float dot = 0.0f;
                for (uint32_t d = 0u; d < hd; d++) dot += qr[d] * kr[d];
                float s = dot * scale;
                float m_new = (s > m) ? s : m;
                float alpha = (l == 0.0f) ? 0.0f : roar_expf(m - m_new);
                float beta  = roar_expf(s - m_new);
                l = l * alpha + beta;
                for (uint32_t d = 0u; d < hd; d++) {
                    acc[d] = acc[d] * alpha + beta * vr[d];
                }
                m = m_new;
            }
            float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            for (uint32_t d = 0u; d < hd; d++) orow[d] = acc[d] * inv_l;
        }
    }
}

/* Pack Q block [32, hd] (hd multiple of 32) with per-row power-of-2 scaling into
 * [nk_hd] HMX activation tiles using HVX Q6_W_vshuff_VVR(..., -2). */
ROAR_NOINLINE static void roar_attn_pack_q_tile(
    const float *q,
    uint32_t stride_d,
    uint32_t q_off,
    uint32_t q0,
    uint32_t t_valid,
    uint32_t hd,
    uint16_t *q_tiles,
    float *sq,
    float *inv_sq) {
    uint32_t nk = hd >> 5;
    roar_hmx_zero_tiles(q_tiles, (size_t)nk * ROAR_HMX_TILE_BYTES);

    for (uint32_t lm = 0u; lm < 32u; lm++) {
        uint32_t qi = q0 + lm;
        if (qi >= t_valid) {
            sq[lm] = 1.0f;
            inv_sq[lm] = 0.0f;
            continue;
        }
        const float *qr = q + (size_t)qi * stride_d + q_off;
        float amax = roar_hvx_row_amax_f32(qr, hd);
        roar_pow2_scale_for_max(amax, &sq[lm], &inv_sq[lm]);
    }

    const HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t r1_half = 0u; r1_half < 16u; r1_half++) {
        uint32_t lm0 = r1_half * 2u;
        uint32_t qi0 = q0 + lm0;
        uint32_t qi1 = qi0 + 1u;
        if (qi0 >= t_valid) break;
        const float *q0_ptr = q + (size_t)qi0 * stride_d + q_off;
        const float *q1_ptr = (qi1 < t_valid) ? (q + (size_t)qi1 * stride_d + q_off) : NULL;
        HVX_Vector v_inv0 = roar_hvx_vsplat_f32(inv_sq[lm0]);
        HVX_Vector v_inv1 = roar_hvx_vsplat_f32(q1_ptr ? inv_sq[lm0 + 1u] : 0.0f);

        uint32_t kt = 0u;
        for (; kt + 1u < nk; kt += 2u) {
            uint32_t dc = kt * 32u;
            HVX_Vector a0 = *(const HVX_UVector *)(const void *)(q0_ptr + dc +  0u);
            HVX_Vector a1 = *(const HVX_UVector *)(const void *)(q0_ptr + dc + 32u);
            HVX_Vector v0_hf = roar_hvx_qf32_to_f16(
                Q6_Vqf32_vmpy_VsfVsf(a0, v_inv0),
                Q6_Vqf32_vmpy_VsfVsf(a1, v_inv0));
            HVX_Vector v1_hf = v_zero;
            if (q1_ptr) {
                HVX_Vector b0 = *(const HVX_UVector *)(const void *)(q1_ptr + dc +  0u);
                HVX_Vector b1 = *(const HVX_UVector *)(const void *)(q1_ptr + dc + 32u);
                v1_hf = roar_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(b0, v_inv1),
                    Q6_Vqf32_vmpy_VsfVsf(b1, v_inv1));
            }
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
            ((HVX_Vector *)(void *)(q_tiles + (size_t)(kt + 0u) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
            ((HVX_Vector *)(void *)(q_tiles + (size_t)(kt + 1u) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_hi_W(vp);
        }
        if (kt < nk) {
            uint32_t dc = kt * 32u;
            HVX_Vector a0 = *(const HVX_UVector *)(const void *)(q0_ptr + dc);
            HVX_Vector v0_hf = roar_hvx_qf32_to_f16(Q6_Vqf32_vmpy_VsfVsf(a0, v_inv0), v_zero);
            HVX_Vector v1_hf = v_zero;
            if (q1_ptr) {
                HVX_Vector b0 = *(const HVX_UVector *)(const void *)(q1_ptr + dc);
                v1_hf = roar_hvx_qf32_to_f16(Q6_Vqf32_vmpy_VsfVsf(b0, v_inv1), v_zero);
            }
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
            ((HVX_Vector *)(void *)(q_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
        }
    }
}

/* Pack K block [32, hd] as HMX weight tiles with per-key power-of-2 scaling
 * using HVX Q6_vscatter_RMVwV + roar_hmx_scatter_sync. */
ROAR_NOINLINE static void roar_attn_pack_k_tile(
    const float *k,
    uint32_t stride_d,
    uint32_t k_off,
    uint32_t k0,
    uint32_t t_valid,
    uint32_t hd,
    uint16_t *k_tiles,
    float *sk,
    float *inv_sk) {
    uint32_t nk = hd >> 5;
    roar_hmx_zero_tiles(k_tiles, (size_t)nk * ROAR_HMX_TILE_BYTES);

    const HVX_Vector     v_scat_base = *(const HVX_Vector *)(const void *)roar_hmx_scat_offsets;
    const HVX_VectorPred q_mask64    = Q6_Q_vsetq_R(64);
    const HVX_Vector     v_zero      = Q6_V_vzero();
    uint32_t any_written = 0u;

    for (uint32_t ln = 0u; ln < 32u; ln++) {
        uint32_t kj = k0 + ln;
        if (kj >= t_valid) {
            sk[ln] = 1.0f;
            inv_sk[ln] = 0.0f;
            continue;
        }
        any_written = 1u;
        const float *kr = k + (size_t)kj * stride_d + k_off;
        float amax = roar_hvx_row_amax_f32(kr, hd);
        roar_pow2_scale_for_max(amax, &sk[ln], &inv_sk[ln]);
        HVX_Vector v_inv = roar_hvx_vsplat_f32(inv_sk[ln]);
        HVX_Vector v_off = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t)(ln * 4u)));

        uint32_t kt = 0u;
        for (; kt + 1u < nk; kt += 2u) {
            uint32_t dc = kt * 32u;
            HVX_Vector a0 = *(const HVX_UVector *)(const void *)(kr + dc +  0u);
            HVX_Vector a1 = *(const HVX_UVector *)(const void *)(kr + dc + 32u);
            HVX_Vector v_hf = roar_hvx_qf32_to_f16(
                Q6_Vqf32_vmpy_VsfVsf(a0, v_inv),
                Q6_Vqf32_vmpy_VsfVsf(a1, v_inv));
            uint16_t *pair_dst = k_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS;
            Q6_vscatter_RMVwV((uintptr_t)pair_dst, 2u * ROAR_HMX_TILE_BYTES - 1u, v_off, v_hf);
        }
        if (kt < nk) {
            uint32_t dc = kt * 32u;
            HVX_Vector a0 = *(const HVX_UVector *)(const void *)(kr + dc);
            HVX_Vector v_hf = roar_hvx_qf32_to_f16(Q6_Vqf32_vmpy_VsfVsf(a0, v_inv), v_zero);
            uint16_t *tile = k_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS;
            Q6_vscatter_QRMVwV(q_mask64, (uintptr_t)tile, ROAR_HMX_TILE_BYTES - 1u, v_off, v_hf);
        }
    }
    if (any_written) {
        roar_hmx_scatter_sync(k_tiles);
    }
}

/* Pack V block [k_len<=64, hd] transposed into [nk_d][nk_kv] HMX weight tiles
 * where output channel = head dim d, input channel = key index lk.
 * Per-dim power-of-2 scaling s_v[d] guarantees |V/s_v| <= 2.0 and |sum P*V/s_v| <= 2.0 << 65,504.
 * HVX-vectorized over key-row pairs (lk, lk+1) via Q6_W_vshuff_VVR(..., -2). */
ROAR_NOINLINE static void roar_attn_pack_v_tiles(
    const float *v,
    uint32_t stride_d,
    uint32_t v_off,
    uint32_t k0,
    uint32_t k_blk, /* multiple of 32 (32 or 64) */
    uint32_t t_valid,
    uint32_t hd,
    uint16_t *v_tiles, /* [hd/32][k_blk/32] tiles */
    float *sv,
    float *inv_sv) {
    uint32_t nd = hd >> 5;
    uint32_t nkt = k_blk >> 5;
    roar_hmx_zero_tiles(v_tiles, (size_t)nd * nkt * ROAR_HMX_TILE_BYTES);

    uint32_t k_end = (k0 + k_blk <= t_valid) ? (k0 + k_blk) : t_valid;
    for (uint32_t dt = 0u; dt < nd; dt++) {
        uint32_t d_base = dt * 32u;
        HVX_Vector v_mask = Q6_V_vsplat_R(0x7fffffff);
        HVX_Vector v_max = Q6_V_vzero();
        for (uint32_t kj = k0; kj < k_end; kj++) {
            HVX_Vector vv = *(const HVX_UVector *)(const void *)(v + (size_t)kj * stride_d + v_off + d_base);
            v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vand_VV(vv, v_mask));
        }
        float amax_v[32] __attribute__((aligned(128)));
        *((HVX_Vector *)(void *)amax_v) = v_max;
        for (uint32_t ln = 0u; ln < 32u; ln++) {
            roar_pow2_scale_for_max(amax_v[ln], &sv[d_base + ln], &inv_sv[d_base + ln]);
        }
    }

    const HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t kt = 0u; kt < nkt; kt++) {
        for (uint32_t r1_half = 0u; r1_half < 16u; r1_half++) {
            uint32_t lk0 = r1_half * 2u;
            uint32_t kj0 = k0 + kt * 32u + lk0;
            uint32_t kj1 = kj0 + 1u;
            if (kj0 >= t_valid) break;
            const float *v0_row = v + (size_t)kj0 * stride_d + v_off;
            const float *v1_row = (kj1 < t_valid) ? (v + (size_t)kj1 * stride_d + v_off) : NULL;

            uint32_t dt = 0u;
            for (; dt + 1u < nd; dt += 2u) {
                uint32_t dc = dt * 32u;
                HVX_Vector is0 = *(const HVX_UVector *)(const void *)(inv_sv + dc +  0u);
                HVX_Vector is1 = *(const HVX_UVector *)(const void *)(inv_sv + dc + 32u);
                HVX_Vector a0 = *(const HVX_UVector *)(const void *)(v0_row + dc +  0u);
                HVX_Vector a1 = *(const HVX_UVector *)(const void *)(v0_row + dc + 32u);
                HVX_Vector v0_hf = roar_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(a0, is0),
                    Q6_Vqf32_vmpy_VsfVsf(a1, is1));
                HVX_Vector v1_hf = v_zero;
                if (v1_row) {
                    HVX_Vector b0 = *(const HVX_UVector *)(const void *)(v1_row + dc +  0u);
                    HVX_Vector b1 = *(const HVX_UVector *)(const void *)(v1_row + dc + 32u);
                    v1_hf = roar_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(b0, is0),
                        Q6_Vqf32_vmpy_VsfVsf(b1, is1));
                }
                HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
                ((HVX_Vector *)(void *)(v_tiles + ((size_t)(dt + 0u) * nkt + kt) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
                ((HVX_Vector *)(void *)(v_tiles + ((size_t)(dt + 1u) * nkt + kt) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_hi_W(vp);
            }
            if (dt < nd) {
                uint32_t dc = dt * 32u;
                HVX_Vector is0 = *(const HVX_UVector *)(const void *)(inv_sv + dc);
                HVX_Vector a0 = *(const HVX_UVector *)(const void *)(v0_row + dc);
                HVX_Vector v0_hf = roar_hvx_qf32_to_f16(Q6_Vqf32_vmpy_VsfVsf(a0, is0), v_zero);
                HVX_Vector v1_hf = v_zero;
                if (v1_row) {
                    HVX_Vector b0 = *(const HVX_UVector *)(const void *)(v1_row + dc);
                    v1_hf = roar_hvx_qf32_to_f16(Q6_Vqf32_vmpy_VsfVsf(b0, is0), v_zero);
                }
                HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
                ((HVX_Vector *)(void *)(v_tiles + ((size_t)dt * nkt + kt) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
            }
        }
    }
}

/* Pack P block [32, k_blk] (0 <= P <= 1) into [k_blk/32] HMX activation tiles via HVX. */
ROAR_NOINLINE static void roar_attn_pack_p_tiles(
    const float *p_buf, /* [32, k_blk] row-major */
    uint32_t k_blk,
    uint16_t *p_tiles) {
    uint32_t nkt = k_blk >> 5;
    const HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t r1_half = 0u; r1_half < 16u; r1_half++) {
        uint32_t lm0 = r1_half * 2u;
        const float *p0 = p_buf + (size_t)lm0 * k_blk;
        const float *p1 = p0 + k_blk;
        uint32_t kt = 0u;
        for (; kt + 1u < nkt; kt += 2u) {
            uint32_t dc = kt * 32u;
            HVX_Vector v0_hf = roar_hvx_f32_to_f16(
                *(const HVX_UVector *)(const void *)(p0 + dc +  0u),
                *(const HVX_UVector *)(const void *)(p0 + dc + 32u));
            HVX_Vector v1_hf = roar_hvx_f32_to_f16(
                *(const HVX_UVector *)(const void *)(p1 + dc +  0u),
                *(const HVX_UVector *)(const void *)(p1 + dc + 32u));
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
            ((HVX_Vector *)(void *)(p_tiles + (size_t)(kt + 0u) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
            ((HVX_Vector *)(void *)(p_tiles + (size_t)(kt + 1u) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_hi_W(vp);
        }
        if (kt < nkt) {
            uint32_t dc = kt * 32u;
            HVX_Vector v0_hf = roar_hvx_f32_to_f16(
                *(const HVX_UVector *)(const void *)(p0 + dc), v_zero);
            HVX_Vector v1_hf = roar_hvx_f32_to_f16(
                *(const HVX_UVector *)(const void *)(p1 + dc), v_zero);
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
            ((HVX_Vector *)(void *)(p_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
        }
    }
}

/* DDR scratch for HMX attention thread 0 (keeps FastRPC stack frame << 16 KB!) */
static float g_attn_scores[32 * ROAR_ATTN_BK]          __attribute__((aligned(64)));
static float g_attn_o_acc[32][ROAR_ATTN_MAX_HD]        __attribute__((aligned(64)));

ROAR_NOINLINE static int roar_enc_bidir_attn_hmx_impl(
    const float *q,
    const float *k,
    const float *v,
    uint32_t t_valid,
    uint32_t n_heads,
    uint32_t head_dim,
    float *out) {
    if (!roar_hmx_attn_enabled()) return -1;
    if ((head_dim & 31u) != 0u || head_dim > ROAR_ATTN_MAX_HD) return -2;

    uint8_t *pool = roar_vtcm_ptr(VTCM_HMX_POOL_OFF);
    if (!pool || roar_vtcm_bytes() < VTCM_HMX_POOL_OFF + VTCM_HMX_POOL_BYTES) return -3;
    const void *bias_tile = pool;
    uint8_t *arena = pool + ROAR_HMX_BIAS_BYTES;

    uint32_t D = n_heads * head_dim;
    uint32_t nk_hd = head_dim >> 5;
    uint32_t nkt_max = ROAR_ATTN_BK >> 5; /* 2 tiles = 64 keys per K/V block */
    float scale = 1.0f / roar_sqrtf((float)head_dim);

    uint32_t nk_hd_al = (nk_hd + 1u) & ~1u; /* 4096 B alignment for pair vscatter */
    uint16_t *q_tiles = (uint16_t *)(void *)arena;
    uint16_t *k_tiles = q_tiles + (size_t)nk_hd_al * ROAR_HMX_TILE_ELMS;
    uint16_t *p_tiles = k_tiles + (size_t)nk_hd_al * ROAR_HMX_TILE_ELMS;
    uint16_t *v_tiles = p_tiles + (size_t)((nkt_max + 1u) & ~1u) * ROAR_HMX_TILE_ELMS;
    uint16_t *out_t   = v_tiles + (size_t)nk_hd * nkt_max * ROAR_HMX_TILE_ELMS;

    float sq[32], inv_sq[32];
    float sk[64], inv_sk[64];
    float sv[ROAR_ATTN_MAX_HD], inv_sv[ROAR_ATTN_MAX_HD];
    float *scores = g_attn_scores;
    float m_run[32], l_run[32];
    float (*o_acc)[ROAR_ATTN_MAX_HD] = g_attn_o_acc;

    for (uint32_t h = 0u; h < n_heads; h++) {
        uint32_t hoff = h * head_dim;
        for (uint32_t q0 = 0u; q0 < t_valid; q0 += ROAR_ATTN_BQ) {
            uint32_t q_cnt = t_valid - q0;
            if (q_cnt > ROAR_ATTN_BQ) q_cnt = ROAR_ATTN_BQ;

            roar_attn_pack_q_tile(q, D, hoff, q0, t_valid, head_dim, q_tiles, sq, inv_sq);

            for (uint32_t lm = 0u; lm < q_cnt; lm++) {
                m_run[lm] = -1e30f;
                l_run[lm] = 0.0f;
                for (uint32_t d = 0u; d < head_dim; d++) o_acc[lm][d] = 0.0f;
            }

            for (uint32_t k0 = 0u; k0 < t_valid; k0 += ROAR_ATTN_BK) {
                uint32_t k_valid = t_valid - k0;
                if (k_valid > ROAR_ATTN_BK) k_valid = ROAR_ATTN_BK;
                uint32_t k_blk = (k_valid + 31u) & ~31u;
                uint32_t nkt = k_blk >> 5;

                /* 1. Compute S = Q_blk @ K_blk^T via HMX 32x32 FP16 tiles */
                for (uint32_t kt = 0u; kt < nkt; kt++) {
                    roar_attn_pack_k_tile(k, D, hoff, k0 + kt * 32u, t_valid, head_dim,
                                          k_tiles, sk + kt * 32u, inv_sk + kt * 32u);
                    roar_hmx_matmul_tile_f16(bias_tile, q_tiles, k_tiles, out_t, nk_hd);

                    const HVX_Vector *out_vecs = (const HVX_Vector *)(const void *)out_t;
                    uint32_t k_base = kt * 32u;
                    uint32_t k_tile_valid = (k_valid > k_base) ? (k_valid - k_base) : 0u;
                    if (k_tile_valid > 32u) k_tile_valid = 32u;
                    HVX_Vector v_sk = *(const HVX_UVector *)(const void *)(sk + k_base);

                    if (k_tile_valid == 32u) {
                        for (uint32_t lm = 0u; lm < q_cnt; lm += 2u) {
                            HVX_Vector v_dealt = Q6_Vh_vdeal_Vh(out_vecs[lm >> 1]);
                            HVX_VectorPair p_f32 = roar_hvx_f16_to_f32_pair(v_dealt);
                            HVX_Vector v_s0 = Q6_Vsf_equals_Vqf32(
                                Q6_Vqf32_vmpy_VsfVsf(v_sk, roar_hvx_vsplat_f32(sq[lm] * scale)));
                            *((HVX_UVector *)(void *)(scores + lm * k_blk + k_base)) =
                                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p_f32), v_s0));
                            if (lm + 1u < q_cnt) {
                                HVX_Vector v_s1 = Q6_Vsf_equals_Vqf32(
                                    Q6_Vqf32_vmpy_VsfVsf(v_sk, roar_hvx_vsplat_f32(sq[lm + 1u] * scale)));
                                *((HVX_UVector *)(void *)(scores + (lm + 1u) * k_blk + k_base)) =
                                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p_f32), v_s1));
                            }
                        }
                    } else {
                        float tmp0[32] __attribute__((aligned(128)));
                        float tmp1[32] __attribute__((aligned(128)));
                        for (uint32_t lm = 0u; lm < q_cnt; lm += 2u) {
                            HVX_Vector v_dealt = Q6_Vh_vdeal_Vh(out_vecs[lm >> 1]);
                            HVX_VectorPair p_f32 = roar_hvx_f16_to_f32_pair(v_dealt);
                            *((HVX_Vector *)(void *)tmp0) = Q6_V_lo_W(p_f32);
                            *((HVX_Vector *)(void *)tmp1) = Q6_V_hi_W(p_f32);
                            float sm0 = sq[lm] * scale;
                            for (uint32_t ln = 0u; ln < 32u; ln++) {
                                uint32_t kl = k_base + ln;
                                scores[lm * k_blk + kl] = (ln < k_tile_valid) ? (tmp0[ln] * (sm0 * sk[kl])) : -1e30f;
                            }
                            if (lm + 1u < q_cnt) {
                                float sm1 = sq[lm + 1u] * scale;
                                for (uint32_t ln = 0u; ln < 32u; ln++) {
                                    uint32_t kl = k_base + ln;
                                    scores[(lm + 1u) * k_blk + kl] = (ln < k_tile_valid) ? (tmp1[ln] * (sm1 * sk[kl])) : -1e30f;
                                }
                            }
                        }
                    }
                }

                /* 2. Online softmax row update -> P_blk in [0, 1] (HVX-vectorized!) */
                for (uint32_t lm = 0u; lm < q_cnt; lm++) {
                    float *srow = scores + lm * k_blk;
                    float m_blk = -1e30f;
                    for (uint32_t kl = 0u; kl < k_valid; kl++) {
                        float s = srow[kl];
                        if (s > m_blk) m_blk = s;
                    }
                    float m_new = (m_blk > m_run[lm]) ? m_blk : m_run[lm];
                    float alpha = (l_run[lm] == 0.0f) ? 0.0f : roar_expf(m_run[lm] - m_new);
                    float l_blk = 0.0f;
                    HVX_Vector v_mnew = roar_hvx_vsplat_f32(m_new);
                    HVX_Vector v_lacc = Q6_V_vzero();
                    uint32_t kl = 0u;
                    for (; kl + 32u <= k_valid; kl += 32u) {
                        HVX_Vector vs = *(const HVX_UVector *)(const void *)(srow + kl);
                        HVX_Vector vd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                            Q6_Vqf32_vadd_VsfVsf(vs, Q6_V_vzero()),
                            Q6_Vqf32_vadd_VsfVsf(v_mnew, Q6_V_vzero())));
                        HVX_Vector vp = roar_hvx_expf_le0_sf(vd);
                        *((HVX_UVector *)(void *)(srow + kl)) = vp;
                        v_lacc = Q6_Vqf32_vadd_Vqf32Vsf(v_lacc, vp);
                    }
                    if (kl > 0u) l_blk = roar_hvx_hsum_qf32(v_lacc);
                    for (; kl < k_valid; kl++) {
                        float pv = roar_expf(srow[kl] - m_new);
                        srow[kl] = pv;
                        l_blk += pv;
                    }
                    for (uint32_t kz = k_valid; kz < k_blk; kz++) {
                        srow[kz] = 0.0f;
                    }
                    if (alpha != 1.0f) {
                        HVX_Vector v_a = roar_hvx_vsplat_f32(alpha);
                        for (uint32_t d = 0u; d < head_dim; d += 32u) {
                            HVX_Vector vo = *(const HVX_UVector *)(const void *)(o_acc[lm] + d);
                            *((HVX_UVector *)(void *)(o_acc[lm] + d)) =
                                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vo, v_a));
                        }
                    }
                    l_run[lm] = l_run[lm] * alpha + l_blk;
                    m_run[lm] = m_new;
                }
                for (uint32_t lm = q_cnt; lm < 32u; lm++) {
                    for (uint32_t kl = 0u; kl < k_blk; kl++) scores[lm * k_blk + kl] = 0.0f;
                }

                /* 3. Compute O_acc += P_blk @ V_blk via HMX 32x32 FP16 tiles */
                roar_attn_pack_p_tiles(scores, k_blk, p_tiles);
                roar_attn_pack_v_tiles(v, D, hoff, k0, k_blk, t_valid, head_dim, v_tiles, sv, inv_sv);

                for (uint32_t dt = 0u; dt < nk_hd; dt++) {
                    const uint16_t *vt = v_tiles + (size_t)dt * nkt * ROAR_HMX_TILE_ELMS;
                    roar_hmx_matmul_tile_f16(bias_tile, p_tiles, vt, out_t, nkt);
                    const HVX_Vector *out_vecs = (const HVX_Vector *)(const void *)out_t;
                    uint32_t d_base = dt * 32u;
                    HVX_Vector v_sv = *(const HVX_UVector *)(const void *)(sv + d_base);
                    for (uint32_t lm = 0u; lm < q_cnt; lm += 2u) {
                        HVX_Vector v_dealt = Q6_Vh_vdeal_Vh(out_vecs[lm >> 1]);
                        HVX_VectorPair p_f32 = roar_hvx_f16_to_f32_pair(v_dealt);
                        HVX_Vector v_acc0 = *(const HVX_UVector *)(const void *)(o_acc[lm] + d_base);
                        *((HVX_UVector *)(void *)(o_acc[lm] + d_base)) = Q6_Vsf_equals_Vqf32(
                            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p_f32), v_sv), v_acc0));
                        if (lm + 1u < q_cnt) {
                            HVX_Vector v_acc1 = *(const HVX_UVector *)(const void *)(o_acc[lm + 1u] + d_base);
                            *((HVX_UVector *)(void *)(o_acc[lm + 1u] + d_base)) = Q6_Vsf_equals_Vqf32(
                                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p_f32), v_sv), v_acc1));
                        }
                    }
                }
            }

            /* 4. Normalize by 1/l and store to out */
            for (uint32_t lm = 0u; lm < q_cnt; lm++) {
                float inv_l = (l_run[lm] > 0.0f) ? (1.0f / l_run[lm]) : 0.0f;
                float *orow = out + (size_t)(q0 + lm) * D + hoff;
                for (uint32_t d = 0u; d < head_dim; d++) {
                    orow[d] = o_acc[lm][d] * inv_l;
                }
            }
        }
    }
    return 0;
}

/* ============================================================================
 * Batched Multi-Head FP16 HMX Bidirectional FlashAttention
 *
 * Fits ALL 8 heads of Cohere Nano (1.17 MiB) and Cohere 2B (1.64 MiB) in
 * VTCM_HMX_POOL simultaneously — ONLY 4 thread-pool barriers per layer:
 *   1. Parallel pack Q, K (4096 B-aligned vscatter), and V (transposed)
 *   2. Thread 0 queues ALL S = Q @ K^T tiles via nowait + ONE wait
 *   3. Parallel 2-row HVX softmax using hmx_f16_to_qf32_pair + expf_le0_sf_pair
 *      -> direct in-place FP16 P tile packing (zero vshuff, zero vdeal!)
 *   4. Thread 0 queues ALL O = P @ V tiles (reusing Q buffer) via nowait + ONE wait
 *   5. Parallel unpack O using hmx_f16_to_qf32_pair
 * ============================================================================ */
#define ROAR_ATTN_MAX_WAVE_HEADS 8u
#define ROAR_ATTN_MAX_NM_WAVE    16u /* T <= 512 in batched wave; larger T uses tiled HMX */

static float g_attn_wave_sq[ROAR_ATTN_MAX_WAVE_HEADS][ROAR_ATTN_MAX_NM_WAVE * 32u] __attribute__((aligned(64)));
static float g_attn_wave_sk[ROAR_ATTN_MAX_WAVE_HEADS][ROAR_ATTN_MAX_NM_WAVE * 32u] __attribute__((aligned(64)));
static float g_attn_wave_sv[ROAR_ATTN_MAX_WAVE_HEADS][ROAR_ATTN_MAX_HD]            __attribute__((aligned(64)));

typedef struct {
    const float *q;
    const float *k;
    const float *v;
    float       *out;
    uint16_t    *q_base;    /* [h_wave][nm][nk_hd] (reused for O in Phases 4-5) */
    uint16_t    *k_base;    /* [h_wave][nm][nk_hd_al] (4096 B aligned per block) */
    uint16_t    *v_base;    /* [h_wave][nk_hd][nm] */
    uint16_t    *sp_base;   /* [h_wave][nm][nm] (S overwritten in-place by P) */
    uint32_t     t_valid;
    uint32_t     n_heads;
    uint32_t     head_dim;
    uint32_t     h0;
    uint32_t     h_wave;
    uint32_t     nm;
    uint32_t     nk_hd;
    uint32_t     nk_hd_al;
    float        scale;
} roar_attn_wave_job_t;

ROAR_NOINLINE static void roar_attn_pack_v_all_tiles(
    const float *v,
    uint32_t stride_d,
    uint32_t v_off,
    uint32_t nm,
    uint32_t t_valid,
    uint32_t hd,
    uint16_t *v_tiles, /* [hd/32][nm] tiles */
    float *sv,
    float *inv_sv) {
    uint32_t nd = hd >> 5;
    const HVX_Vector v_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_zero = Q6_V_vzero();
    float amax_v[32] __attribute__((aligned(128)));

    for (uint32_t dt = 0u; dt < nd; dt++) {
        uint32_t d_base = dt * 32u;
        HVX_Vector v_max = v_zero;
        for (uint32_t kj = 0u; kj < t_valid; kj++) {
            HVX_Vector vv = *(const HVX_UVector *)(const void *)(v + (size_t)kj * stride_d + v_off + d_base);
            v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vand_VV(vv, v_mask));
        }
        *((HVX_Vector *)(void *)amax_v) = v_max;
        for (uint32_t ln = 0u; ln < 32u; ln++) {
            roar_pow2_scale_for_max(amax_v[ln], &sv[d_base + ln], &inv_sv[d_base + ln]);
        }
    }

    for (uint32_t kt = 0u; kt < nm; kt++) {
        for (uint32_t r1_half = 0u; r1_half < 16u; r1_half++) {
            uint32_t kj0 = kt * 32u + r1_half * 2u;
            uint32_t kj1 = kj0 + 1u;
            if (kj0 >= t_valid) {
                for (uint32_t dt = 0u; dt < nd; dt++) {
                    ((HVX_Vector *)(void *)(v_tiles + ((size_t)dt * nm + kt) * ROAR_HMX_TILE_ELMS))[r1_half] = v_zero;
                }
                continue;
            }
            const float *v0_row = v + (size_t)kj0 * stride_d + v_off;
            const float *v1_row = (kj1 < t_valid) ? (v + (size_t)kj1 * stride_d + v_off) : NULL;

            uint32_t dt = 0u;
            for (; dt + 1u < nd; dt += 2u) {
                uint32_t dc = dt * 32u;
                HVX_Vector is0 = *(const HVX_UVector *)(const void *)(inv_sv + dc +  0u);
                HVX_Vector is1 = *(const HVX_UVector *)(const void *)(inv_sv + dc + 32u);
                HVX_Vector a0 = *(const HVX_UVector *)(const void *)(v0_row + dc +  0u);
                HVX_Vector a1 = *(const HVX_UVector *)(const void *)(v0_row + dc + 32u);
                HVX_Vector v0_hf = roar_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(a0, is0),
                    Q6_Vqf32_vmpy_VsfVsf(a1, is1));
                HVX_Vector v1_hf = v_zero;
                if (v1_row) {
                    HVX_Vector b0 = *(const HVX_UVector *)(const void *)(v1_row + dc +  0u);
                    HVX_Vector b1 = *(const HVX_UVector *)(const void *)(v1_row + dc + 32u);
                    v1_hf = roar_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(b0, is0),
                        Q6_Vqf32_vmpy_VsfVsf(b1, is1));
                }
                HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
                ((HVX_Vector *)(void *)(v_tiles + ((size_t)(dt + 0u) * nm + kt) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
                ((HVX_Vector *)(void *)(v_tiles + ((size_t)(dt + 1u) * nm + kt) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_hi_W(vp);
            }
            if (dt < nd) {
                uint32_t dc = dt * 32u;
                HVX_Vector is0 = *(const HVX_UVector *)(const void *)(inv_sv + dc);
                HVX_Vector a0 = *(const HVX_UVector *)(const void *)(v0_row + dc);
                HVX_Vector v0_hf = roar_hvx_qf32_to_f16(Q6_Vqf32_vmpy_VsfVsf(a0, is0), v_zero);
                HVX_Vector v1_hf = v_zero;
                if (v1_row) {
                    HVX_Vector b0 = *(const HVX_UVector *)(const void *)(v1_row + dc);
                    v1_hf = roar_hvx_qf32_to_f16(Q6_Vqf32_vmpy_VsfVsf(b0, is0), v_zero);
                }
                HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
                ((HVX_Vector *)(void *)(v_tiles + ((size_t)dt * nm + kt) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
            }
        }
    }
}

ROAR_NOINLINE static void roar_attn_wave_pack_qkv_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_attn_wave_job_t *j = (const roar_attn_wave_job_t *)arg;
    const uint32_t D = j->n_heads * j->head_dim;
    const uint32_t hd = j->head_dim;
    const uint32_t nm = j->nm;
    const uint32_t nk_hd = j->nk_hd;
    const uint32_t nk_hd_al = j->nk_hd_al;
    const size_t q_h_elms = (size_t)nm * nk_hd * ROAR_HMX_TILE_ELMS;
    const size_t k_h_elms = (size_t)nm * nk_hd_al * ROAR_HMX_TILE_ELMS;
    const size_t v_h_elms = (size_t)nk_hd * nm * ROAR_HMX_TILE_ELMS;
    float inv_tmp[ROAR_ATTN_MAX_NM_WAVE * 32u] __attribute__((aligned(64)));

    for (uint32_t lh = start; lh < end; lh++) {
        uint32_t hoff = (j->h0 + lh) * hd;
        uint16_t *qh = j->q_base + (size_t)lh * q_h_elms;
        uint16_t *kh = j->k_base + (size_t)lh * k_h_elms;
        uint16_t *vh = j->v_base + (size_t)lh * v_h_elms;
        float *sq_h = g_attn_wave_sq[lh];
        float *sk_h = g_attn_wave_sk[lh];
        float *sv_h = g_attn_wave_sv[lh];

        for (uint32_t qt = 0u; qt < nm; qt++) {
            roar_attn_pack_q_tile(j->q, D, hoff, qt * 32u, j->t_valid, hd,
                                  qh + (size_t)qt * nk_hd * ROAR_HMX_TILE_ELMS,
                                  sq_h + qt * 32u, inv_tmp + qt * 32u);
        }
        for (uint32_t kt = 0u; kt < nm; kt++) {
            roar_attn_pack_k_tile(j->k, D, hoff, kt * 32u, j->t_valid, hd,
                                  kh + (size_t)kt * nk_hd_al * ROAR_HMX_TILE_ELMS,
                                  sk_h + kt * 32u, inv_tmp + kt * 32u);
        }
        roar_attn_pack_v_all_tiles(j->v, D, hoff, nm, j->t_valid, hd, vh, sv_h, inv_tmp);
    }
}

ROAR_NOINLINE static void roar_attn_wave_softmax_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_attn_wave_job_t *j = (const roar_attn_wave_job_t *)arg;
    const uint32_t nm = j->nm;
    const uint32_t T = j->t_valid;
    const float scale = j->scale;
    const size_t sp_h_elms = (size_t)nm * nm * ROAR_HMX_TILE_ELMS;
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_ninf = roar_hvx_vsplat_f32(-1e30f);

    float s0_buf[ROAR_ATTN_MAX_NM_WAVE][32] __attribute__((aligned(128)));
    float s1_buf[ROAR_ATTN_MAX_NM_WAVE][32] __attribute__((aligned(128)));

    for (uint32_t idx = start; idx < end; idx++) {
        uint32_t lh = idx / nm;
        uint32_t qt = idx - lh * nm;
        uint32_t q_base_t = qt * 32u;
        const float *sq_q = g_attn_wave_sq[lh] + q_base_t;
        const float *sk_h = g_attn_wave_sk[lh];
        uint16_t *sp_qt = j->sp_base + (size_t)lh * sp_h_elms + (size_t)qt * nm * ROAR_HMX_TILE_ELMS;

        for (uint32_t r = 0u; r < 16u; r++) {
            uint32_t lm0 = r * 2u;
            uint32_t lm1 = lm0 + 1u;
            uint32_t qi0 = q_base_t + lm0;
            if (qi0 >= T) {
                for (uint32_t kt = 0u; kt < nm; kt++) {
                    ((HVX_Vector *)(void *)(sp_qt + (size_t)kt * ROAR_HMX_TILE_ELMS))[r] = v_zero;
                }
                continue;
            }
            int has_q1 = (qi0 + 1u < T);
            HVX_Vector v_sq0 = roar_hvx_vsplat_f32(sq_q[lm0] * scale);
            HVX_Vector v_sq1 = has_q1 ? roar_hvx_vsplat_f32(sq_q[lm1] * scale) : v_zero;
            float m0 = -1e30f;
            float m1 = -1e30f;

            /* 1. Unpack S[lh, qt, kt][r] via 1-instruction hmx_f16_to_qf32_pair + find row max */
            for (uint32_t kt = 0u; kt < nm; kt++) {
                uint32_t k0 = kt * 32u;
                uint32_t k_cnt = (k0 < T) ? (T - k0) : 0u;
                if (k_cnt > 32u) k_cnt = 32u;
                HVX_Vector v_hf = ((const HVX_Vector *)(const void *)(sp_qt + (size_t)kt * ROAR_HMX_TILE_ELMS))[r];
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(v_hf);
                HVX_Vector v_sk = *(const HVX_UVector *)(const void *)(sk_h + k0);
                HVX_Vector v_sc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sk, v_sq0));
                HVX_Vector vs0 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p_qf)), v_sc0));
                if (k_cnt < 32u) {
                    vs0 = Q6_V_vmux_QVV(Q6_Q_vsetq_R((int32_t)(k_cnt * 4u)), vs0, v_ninf);
                }
                *((HVX_Vector *)(void *)s0_buf[kt]) = vs0;
                float mt0 = roar_hvx_max32_sf(vs0);
                if (mt0 > m0) m0 = mt0;

                if (has_q1) {
                    HVX_Vector v_sc1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sk, v_sq1));
                    HVX_Vector vs1 = Q6_Vsf_equals_Vqf32(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p_qf)), v_sc1));
                    if (k_cnt < 32u) {
                        vs1 = Q6_V_vmux_QVV(Q6_Q_vsetq_R((int32_t)(k_cnt * 4u)), vs1, v_ninf);
                    }
                    *((HVX_Vector *)(void *)s1_buf[kt]) = vs1;
                    float mt1 = roar_hvx_max32_sf(vs1);
                    if (mt1 > m1) m1 = mt1;
                }
            }

            /* 2. Dual-row interleaved exp(s - m) + accumulate l0, l1 */
            HVX_Vector v_m0 = roar_hvx_vsplat_f32(m0);
            HVX_Vector v_m1 = roar_hvx_vsplat_f32(m1);
            HVX_Vector v_lacc0 = v_zero;
            HVX_Vector v_lacc1 = v_zero;
            for (uint32_t kt = 0u; kt < nm; kt++) {
                uint32_t k0 = kt * 32u;
                uint32_t k_cnt = (k0 < T) ? (T - k0) : 0u;
                if (k_cnt > 32u) k_cnt = 32u;
                HVX_Vector vs0 = *(const HVX_Vector *)(const void *)s0_buf[kt];
                HVX_Vector vd0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vs0, v_m0));
                if (has_q1) {
                    HVX_Vector vs1 = *(const HVX_Vector *)(const void *)s1_buf[kt];
                    HVX_Vector vd1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vs1, v_m1));
                    HVX_Vector vp0, vp1;
                    roar_hvx_expf_le0_sf_pair(vd0, vd1, &vp0, &vp1);
                    if (k_cnt < 32u) {
                        HVX_VectorPred q_k = Q6_Q_vsetq_R((int32_t)(k_cnt * 4u));
                        vp0 = Q6_V_vmux_QVV(q_k, vp0, v_zero);
                        vp1 = Q6_V_vmux_QVV(q_k, vp1, v_zero);
                    }
                    *((HVX_Vector *)(void *)s0_buf[kt]) = vp0;
                    *((HVX_Vector *)(void *)s1_buf[kt]) = vp1;
                    v_lacc0 = Q6_Vqf32_vadd_Vqf32Vsf(v_lacc0, vp0);
                    v_lacc1 = Q6_Vqf32_vadd_Vqf32Vsf(v_lacc1, vp1);
                } else {
                    HVX_Vector vp0 = roar_hvx_expf_le0_sf(vd0);
                    if (k_cnt < 32u) {
                        vp0 = Q6_V_vmux_QVV(Q6_Q_vsetq_R((int32_t)(k_cnt * 4u)), vp0, v_zero);
                    }
                    *((HVX_Vector *)(void *)s0_buf[kt]) = vp0;
                    v_lacc0 = Q6_Vqf32_vadd_Vqf32Vsf(v_lacc0, vp0);
                }
            }

            float l0 = roar_hvx_hsum_qf32(v_lacc0);
            float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float inv_l1 = 0.0f;
            if (has_q1) {
                float l1 = roar_hvx_hsum_qf32(v_lacc1);
                inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            }
            HVX_Vector v_il0 = roar_hvx_vsplat_f32(inv_l0);
            HVX_Vector v_il1 = roar_hvx_vsplat_f32(inv_l1);

            /* 3. Normalize & store P directly back in-place in HMX activation tile layout! */
            for (uint32_t kt = 0u; kt < nm; kt++) {
                HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)s0_buf[kt], v_il0);
                HVX_Vector q1 = has_q1
                    ? Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)s1_buf[kt], v_il1)
                    : v_zero;
                ((HVX_Vector *)(void *)(sp_qt + (size_t)kt * ROAR_HMX_TILE_ELMS))[r] =
                    Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
            }
        }
    }
}

ROAR_NOINLINE static void roar_attn_wave_unpack_o_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_attn_wave_job_t *j = (const roar_attn_wave_job_t *)arg;
    const uint32_t D = j->n_heads * j->head_dim;
    const uint32_t hd = j->head_dim;
    const uint32_t nm = j->nm;
    const uint32_t nk_hd = j->nk_hd;
    const uint32_t T = j->t_valid;
    const size_t q_h_elms = (size_t)nm * nk_hd * ROAR_HMX_TILE_ELMS;

    for (uint32_t idx = start; idx < end; idx++) {
        uint32_t lh = idx / nm;
        uint32_t qt = idx - lh * nm;
        uint32_t q0 = qt * 32u;
        uint32_t lm_end = (q0 + 32u <= T) ? 32u : (T - q0);
        uint32_t hoff = (j->h0 + lh) * hd;
        const float *sv_h = g_attn_wave_sv[lh];
        const uint16_t *o_qt = j->q_base + (size_t)lh * q_h_elms + (size_t)qt * nk_hd * ROAR_HMX_TILE_ELMS;
        uint32_t n_pairs = lm_end >> 1;
        uint32_t odd = lm_end & 1u;

        for (uint32_t dt = 0u; dt < nk_hd; dt++) {
            uint32_t d_base = dt * 32u;
            HVX_Vector v_sv = *(const HVX_UVector *)(const void *)(sv_h + d_base);
            const HVX_Vector *ov = (const HVX_Vector *)(const void *)(o_qt + (size_t)dt * ROAR_HMX_TILE_ELMS);
            for (uint32_t r = 0u; r < n_pairs; r++) {
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(ov[r]);
                float *or0 = j->out + (size_t)(q0 + r * 2u) * D + hoff + d_base;
                float *or1 = or0 + D;
                *((HVX_UVector *)(void *)or0) = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p_qf)), v_sv));
                *((HVX_UVector *)(void *)or1) = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p_qf)), v_sv));
            }
            if (odd) {
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(ov[n_pairs]);
                float *or0 = j->out + (size_t)(q0 + n_pairs * 2u) * D + hoff + d_base;
                *((HVX_UVector *)(void *)or0) = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p_qf)), v_sv));
            }
        }
    }
}

ROAR_NOINLINE static int roar_enc_bidir_attn_hmx_batched(
    const float *q,
    const float *k,
    const float *v,
    uint32_t t_valid,
    uint32_t n_heads,
    uint32_t head_dim,
    float *out) {
    if (!roar_hmx_attn_enabled() || !roar_hmx_is_ready()) return -1;
    if ((head_dim & 31u) != 0u || head_dim > ROAR_ATTN_MAX_HD) return -2;

    uint32_t nm = (t_valid + 31u) >> 5;
    if (nm == 0u || nm > ROAR_ATTN_MAX_NM_WAVE) return -3;

    uint8_t *pool = roar_vtcm_ptr(VTCM_HMX_POOL_OFF);
    if (!pool || roar_vtcm_bytes() < VTCM_HMX_POOL_OFF + VTCM_HMX_POOL_BYTES) return -4;
    const void *bias_tile = pool;
    uint8_t *arena = pool + ROAR_HMX_BIAS_BYTES;
    uint64_t avail = VTCM_HMX_POOL_BYTES - ROAR_HMX_BIAS_BYTES;

    uint32_t nk_hd = head_dim >> 5;
    uint32_t nk_hd_al = (nk_hd + 1u) & ~1u; /* 4096 B alignment per K block for vscatter */
    uint64_t q_h_b  = (uint64_t)nm * nk_hd * ROAR_HMX_TILE_BYTES;
    uint64_t k_h_b  = (uint64_t)nm * nk_hd_al * ROAR_HMX_TILE_BYTES;
    uint64_t v_h_b  = (uint64_t)nk_hd * nm * ROAR_HMX_TILE_BYTES;
    uint64_t sp_h_b = (uint64_t)nm * nm * ROAR_HMX_TILE_BYTES;
    uint64_t per_head_b = q_h_b + k_h_b + v_h_b + sp_h_b;
    /* Reserve 4096 B slack per region alignment (max 4 * 4095) */
    if (per_head_b + 16384ull > avail) return -5;

    uint32_t max_wave = (uint32_t)((avail - 16384ull) / per_head_b);
    if (max_wave > ROAR_ATTN_MAX_WAVE_HEADS) max_wave = ROAR_ATTN_MAX_WAVE_HEADS;
    if (max_wave > n_heads) max_wave = n_heads;
    if (max_wave == 0u) return -5;

    float scale = 1.0f / roar_sqrtf((float)head_dim);
    size_t q_h_elms  = (size_t)nm * nk_hd * ROAR_HMX_TILE_ELMS;
    size_t k_h_elms  = (size_t)nm * nk_hd_al * ROAR_HMX_TILE_ELMS;
    size_t v_h_elms  = (size_t)nk_hd * nm * ROAR_HMX_TILE_ELMS;
    size_t sp_h_elms = (size_t)nm * nm * ROAR_HMX_TILE_ELMS;

    for (uint32_t h0 = 0u; h0 < n_heads; h0 += max_wave) {
        uint32_t h_wave = n_heads - h0;
        if (h_wave > max_wave) h_wave = max_wave;

        uint64_t q_bytes = ((uint64_t)h_wave * q_h_b + 4095ull) & ~4095ull;
        uint64_t k_bytes = ((uint64_t)h_wave * k_h_b + 4095ull) & ~4095ull;
        uint64_t v_bytes = ((uint64_t)h_wave * v_h_b + 4095ull) & ~4095ull;

        uint16_t *q_base  = (uint16_t *)(void *)arena;
        uint16_t *k_base  = (uint16_t *)(void *)(arena + q_bytes);
        uint16_t *v_base  = (uint16_t *)(void *)(arena + q_bytes + k_bytes);
        uint16_t *sp_base = (uint16_t *)(void *)(arena + q_bytes + k_bytes + v_bytes);

        roar_attn_wave_job_t j;
        j.q        = q;
        j.k        = k;
        j.v        = v;
        j.out      = out;
        j.q_base   = q_base;
        j.k_base   = k_base;
        j.v_base   = v_base;
        j.sp_base  = sp_base;
        j.t_valid  = t_valid;
        j.n_heads  = n_heads;
        j.head_dim = head_dim;
        j.h0       = h0;
        j.h_wave   = h_wave;
        j.nm       = nm;
        j.nk_hd    = nk_hd;
        j.nk_hd_al = nk_hd_al;
        j.scale    = scale;

        /* Phase 1: Parallel pack Q, K, V for all heads in wave */
        roar_parallel_for(h_wave, roar_attn_wave_pack_qkv_worker, &j);

        /* Phase 2: Thread 0 queues ALL S = Q @ K^T tiles via nowait + ONE wait */
        uint16_t *last_out = NULL;
        for (uint32_t lh = 0u; lh < h_wave; lh++) {
            const uint16_t *qh = q_base + (size_t)lh * q_h_elms;
            const uint16_t *kh = k_base + (size_t)lh * k_h_elms;
            uint16_t *sph = sp_base + (size_t)lh * sp_h_elms;
            for (uint32_t qt = 0u; qt < nm; qt++) {
                const uint16_t *q_act = qh + (size_t)qt * nk_hd * ROAR_HMX_TILE_ELMS;
                for (uint32_t kt = 0u; kt < nm; kt++) {
                    const uint16_t *k_wgt = kh + (size_t)kt * nk_hd_al * ROAR_HMX_TILE_ELMS;
                    uint16_t *s_out = sph + ((size_t)qt * nm + kt) * ROAR_HMX_TILE_ELMS;
                    roar_hmx_matmul_tile_f16_nowait(bias_tile, q_act, k_wgt, s_out, nk_hd);
                    last_out = s_out;
                }
            }
        }
        if (last_out) {
            roar_hmx_wait_tile(last_out);
        }

        /* Phase 3: Parallel 2-row HVX softmax -> P written in-place over S */
        roar_parallel_for(h_wave * nm, roar_attn_wave_softmax_worker, &j);

        /* Phase 4: Thread 0 queues ALL O = P @ V tiles (reusing dead Q buffer) + ONE wait */
        last_out = NULL;
        for (uint32_t lh = 0u; lh < h_wave; lh++) {
            const uint16_t *sph = sp_base + (size_t)lh * sp_h_elms;
            const uint16_t *vh  = v_base  + (size_t)lh * v_h_elms;
            uint16_t *oh        = q_base  + (size_t)lh * q_h_elms;
            for (uint32_t qt = 0u; qt < nm; qt++) {
                const uint16_t *p_act = sph + (size_t)qt * nm * ROAR_HMX_TILE_ELMS;
                for (uint32_t dt = 0u; dt < nk_hd; dt++) {
                    const uint16_t *v_wgt = vh + (size_t)dt * nm * ROAR_HMX_TILE_ELMS;
                    uint16_t *o_out = oh + ((size_t)qt * nk_hd + dt) * ROAR_HMX_TILE_ELMS;
                    roar_hmx_matmul_tile_f16_nowait(bias_tile, p_act, v_wgt, o_out, nm);
                    last_out = o_out;
                }
            }
        }
        if (last_out) {
            roar_hmx_wait_tile(last_out);
        }

        /* Phase 5: Parallel unpack O -> DDR out */
        roar_parallel_for(h_wave * nm, roar_attn_wave_unpack_o_worker, &j);
    }
    return 0;
}

static void roar_enc_bidir_attn_f32(
    const float *q,
    const float *k,
    const float *v,
    uint32_t t_valid,
    uint32_t n_heads,
    uint32_t head_dim,
    float *out,
    int allow_hmx) {
    if (t_valid == 0u || n_heads == 0u || head_dim == 0u) return;

    /* Primary fast path when HMX attention is enabled: multi-head batched FP16 HMX FlashAttention */
    if (t_valid >= 16u && allow_hmx && roar_hmx_attn_enabled() && roar_hmx_is_ready() &&
        ((head_dim & 31u) == 0u) && head_dim <= ROAR_ATTN_MAX_HD) {
        if (roar_enc_bidir_attn_hmx_batched(q, k, v, t_valid, n_heads, head_dim, out) == 0) {
            return;
        }
        if (roar_enc_bidir_attn_hmx_impl(q, k, v, t_valid, n_heads, head_dim, out) == 0) {
            return;
        }
    }

    /* Exact FP32 path: 4-thread VTCM-staged pure-HVX FlashAttention (used when allow_hmx == 0!) */
    uint8_t *pool = roar_vtcm_ptr(VTCM_HMX_POOL_OFF);
    uint64_t need_slice = (uint64_t)(((uint64_t)t_valid * head_dim * 4ull + 127ull) & ~127ull) * 2ull;
    if ((head_dim & 31u) == 0u && head_dim <= ROAR_ATTN_MAX_HD &&
        pool != NULL && roar_vtcm_bytes() >= VTCM_HMX_POOL_OFF + VTCM_HMX_POOL_BYTES &&
        need_slice <= ROAR_ATTN_VTCM_SLICE_BYTES) {
        roar_bidir_attn_job_t job;
        job.q        = q;
        job.k        = k;
        job.v        = v;
        job.t_valid  = t_valid;
        job.n_heads  = n_heads;
        job.head_dim = head_dim;
        job.scale    = 1.0f / roar_sqrtf((float)head_dim);
        job.out      = out;
        roar_parallel_for(n_heads, roar_enc_bidir_attn_hvx_vtcm_worker, &job);
        return;
    }

    roar_bidir_attn_job_t job;
    job.q        = q;
    job.k        = k;
    job.v        = v;
    job.t_valid  = t_valid;
    job.n_heads  = n_heads;
    job.head_dim = head_dim;
    job.scale    = 1.0f / roar_sqrtf((float)head_dim);
    job.out      = out;
    roar_parallel_for(n_heads, roar_enc_bidir_attn_fallback_worker, &job);
}

#endif /* ROAR_DSP_HMX_ATTN_INC */
