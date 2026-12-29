/* SPDX-License-Identifier: MIT
 * Parakeet FastConformer Encoder (parakeet110m & parakeetUltra) for Hexagon DSP.
 * Included inside roar_dsp_skel.c after roar_cohere_dec.inc.
 * All math matches engine/crates/roar-cpu/src/parakeet/encoder.rs 1:1.
 *
 * Pipeline:
 *   1. 8x DwStriding Conv2d ReLU stem (optional kestrel length masking) + pre_out + optional xscaling
 *   2. Sinusoidal relative positional embedding (full 2*T-1 or local window wl+wr+1)
 *   3. FastConformer blocks (0..enc_n_layers-1):
 *        - LN -> Macaron FF1 (2-linear SiLU, *0.5)
 *        - LN -> RelPosMHSA (Q,K,V,P + pos_bias_u/v, HVX online softmax, Out)
 *        - LN -> Conv module (PW1 -> GLU -> DW Conv1d -> BN/LN -> SiLU -> PW2)
 *        - LN -> Macaron FF2 (2-linear SiLU, *0.5)
 *        - Block norm_out LN
 *   4. Copy valid [t_valid, d_model] rows to enc_out for CPU LSTM/TDT decode.
 */
#ifndef ROAR_PARAKEET_ENC_INC
#define ROAR_PARAKEET_ENC_INC

#include <stddef.h>
#include <stdint.h>

#define ROAR_PK_MAX_HD      256u
#define ROAR_PK_NEG_FLT_MAX (-3.402823466e+38f)

static inline const float *roar_pk_vec_ptr(
    const RoarParakeetModelDesc *m,
    const RoarVecDesc *v) {
    return roar_vec_f32_raw(m->slab_va, m->n_slabs, v);
}

static inline void roar_pk_linear_f32(
    const RoarParakeetModelDesc *m,
    const RoarMatDesc *w,
    const RoarVecDesc *b,
    const float *x,
    uint32_t batch,
    float *y,
    int allow_hmx,
    int use_udma) {
    roar_mat_linear_raw_f32(
        m->slab_va, m->n_slabs, w, roar_pk_vec_ptr(m, b), x, batch, y, allow_hmx, use_udma);
}

static inline void roar_pk_maybe_dump_f32(
    const RoarParakeetEncodeIn *in,
    RoarParakeetEncodeOut *out,
    const float *src,
    uint32_t n_elems) {
    if (!in || !out || !src || n_elems == 0u) return;
    if (!(in->flags & ROAR_ENC_FLAG_DUMP_LAYERS) || in->dump_va == 0u) return;
    uint64_t bytes = (uint64_t)n_elems * sizeof(float);
    if (out->dump_written_bytes + bytes <= in->dump_cap_bytes) {
        float *dst = (float *)(uintptr_t)(in->dump_va + out->dump_written_bytes);
        roar_copy_f32(dst, src, n_elems);
        out->dump_written_bytes += bytes;
    }
}

/* Safe ReLU for finite IEEE FP32 (maps -0.0 and negatives to +0.0 without Q6_Vsf_vmax). */
#ifdef ROAR_HVX_HELPERS_DEFINED
static inline HVX_Vector roar_pk_hvx_relu_sf(HVX_Vector v) {
    HVX_Vector v_mask = Q6_V_vxor_VV(Q6_Vw_vasr_VwR(v, 31), Q6_V_vsplat_R(-1));
    return Q6_V_vand_VV(v, v_mask);
}
#endif

static inline float roar_pk_relu_f32(float x) {
    return (x > 0.0f) ? x : 0.0f;
}

/* ============================================================================
 * Deterministic Parakeet Session Slab Layout (128 B-aligned)
 * ============================================================================ */

typedef struct {
    float *x;          /* [max_enc, d_model] */
    float *h;          /* [max_enc, d_model] */
    float *ff_mid;     /* [max_enc, d_ff] */
    float *ff_out;     /* [max_enc, d_model] (reused as proj_out & conv_pw2) */
    float *q;          /* [max_enc, d_model] */
    float *k;          /* [max_enc, d_model] */
    float *v;          /* [max_enc, d_model] */
    float *pos_emb;    /* [max_pos_len, d_model] */
    float *p_proj;     /* [max_pos_len, d_model] */
    float *attn_out;   /* [max_enc, d_model] */
    float *conv_pw1;   /* [max_enc, 2 * d_model] */
    float *conv_glu;   /* [max_enc, d_model] */
    float *conv_dw;    /* [max_enc, d_model] */
    float *stem_flat;  /* [max_enc, flat_dim] */
    float *stem_a;     /* DDR fallback ping-pong for non-32/64 stem widths */
    float *stem_b;     /* DDR fallback ping-pong for non-32/64 stem widths */

    uint32_t f_final;
    uint32_t flat_dim;
    uint32_t max_pos_len;
    uint32_t stem_plane_elems;
    uint64_t total_bytes;
} roar_parakeet_session_ptrs_t;

static int32_t roar_parakeet_session_layout(
    const RoarParakeetModelDesc *m,
    uint32_t max_mel_frames,
    roar_parakeet_session_ptrs_t *p) {
    if (!m || !p) return -1;
    roar_zero_bytes((uint8_t *)p, (uint32_t)sizeof(*p));

    if (m->session_slab_va == 0u || m->session_slab_bytes == 0u) return -1;
    if (m->enc_d_model == 0u || m->enc_d_ff == 0u || m->enc_head_dim == 0u) return -1;
    if (m->enc_n_heads == 0u || m->enc_n_layers == 0u || m->enc_n_layers > ROAR_DSP_MAX_PARAKEET_LAYERS) return -1;
    if (m->max_enc_frames == 0u || m->sub_channels == 0u || m->n_mels == 0u) return -1;

    uint32_t f_final = roar_subsample_length(m->n_mels, 3u, 3u, 2u);
    if (f_final == 0u) return -1;
    uint32_t flat_dim = m->sub_channels * f_final;

    uint64_t max_enc = (uint64_t)m->max_enc_frames;
    uint64_t mpl = (max_enc > 0u) ? (2u * max_enc - 1u) : 1u;
    if (m->att_context_left >= 0 && m->att_context_right >= 0) {
        uint64_t local_len = (uint64_t)m->att_context_left + (uint64_t)m->att_context_right + 1u;
        if (local_len > mpl) mpl = local_len;
    }

    uint64_t d = (uint64_t)m->enc_d_model;
    uint64_t d_ff = (uint64_t)m->enc_d_ff;

    /* For non-32/64 frequency stems (e.g. 110M n_mels=80 -> 40->20->10), keep DDR ping-pong
     * buffers sized for one tile of t_out_tile=8 (or mel_t_len <= 144). */
    uint32_t f0 = roar_subsample_stage(m->n_mels, 3u, 2u);
    uint32_t t0_tile = 8u * 4u + 8u; /* generous upper bound for halo of t_out_tile=8 */
    uint64_t stem_plane_elems = (uint64_t)m->sub_channels * (uint64_t)t0_tile * (uint64_t)f0;
    uint64_t mel_t_elems = (uint64_t)(max_mel_frames > 0u ? max_mel_frames : 144u) * (uint64_t)(m->n_mels + 4u);
    if (mel_t_elems > stem_plane_elems && (f0 != 64u)) {
        stem_plane_elems = mel_t_elems;
    }

    uint8_t *base = (uint8_t *)(uintptr_t)m->session_slab_va;
    uint64_t cap = (uint64_t)m->session_slab_bytes;
    uint64_t off = 0u;
    void *ptr = NULL;

#define ROAR_PK_CARVE(field, type, count)                                        \
    do {                                                                         \
        uint64_t _cnt = (uint64_t)(count);                                       \
        if (_cnt > UINT64_MAX / sizeof(type)) return -1;                         \
        if (roar_slab_carve(base, cap, &off, _cnt * sizeof(type), &ptr) != 0)    \
            return -1;                                                           \
        p->field = (type *)ptr;                                                  \
    } while (0)

    ROAR_PK_CARVE(x,         float, max_enc * d);
    ROAR_PK_CARVE(h,         float, max_enc * d);
    ROAR_PK_CARVE(ff_mid,    float, max_enc * d_ff);
    ROAR_PK_CARVE(ff_out,    float, max_enc * d);
    ROAR_PK_CARVE(q,         float, max_enc * d);
    ROAR_PK_CARVE(k,         float, max_enc * d);
    ROAR_PK_CARVE(v,         float, max_enc * d);
    ROAR_PK_CARVE(pos_emb,   float, mpl * d);
    ROAR_PK_CARVE(p_proj,    float, mpl * d);
    ROAR_PK_CARVE(attn_out,  float, max_enc * d);
    ROAR_PK_CARVE(conv_pw1,  float, max_enc * 2u * d);
    ROAR_PK_CARVE(conv_glu,  float, max_enc * d);
    ROAR_PK_CARVE(conv_dw,   float, max_enc * d);
    ROAR_PK_CARVE(stem_flat, float, max_enc * (uint64_t)flat_dim);
    ROAR_PK_CARVE(stem_a,    float, stem_plane_elems);
    ROAR_PK_CARVE(stem_b,    float, stem_plane_elems);
#undef ROAR_PK_CARVE

    p->f_final = f_final;
    p->flat_dim = flat_dim;
    p->max_pos_len = (uint32_t)mpl;
    p->stem_plane_elems = (uint32_t)stem_plane_elems;
    p->total_bytes = ROAR_ALIGN_UP(off, 128u);
    if (p->total_bytes > cap) return -1;
    return 0;
}

/* ============================================================================
 * FP32 LayerNorm (multi-threaded HVX, two-pass mean/var for accuracy)
 * ============================================================================ */

typedef struct {
    const float *x;
    const float *gamma;
    const float *beta;
    float *out;
    float eps;
    uint32_t dim;
    float inv_dim;
} roar_pk_ln_arg_t;

static void roar_pk_ln_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_pk_ln_arg_t *a = (const roar_pk_ln_arg_t *)arg;
    uint32_t dim = a->dim;
    float inv_dim = a->inv_dim;
    float eps = a->eps;
    const float *g = a->gamma;
    const float *b = a->beta;

    for (uint32_t r = start; r < end; r++) {
        const float *xr = a->x + (size_t)r * dim;
        float *orow = a->out + (size_t)r * dim;

        float sum = 0.0f;
        uint32_t i = 0u;
#ifdef ROAR_HVX_HELPERS_DEFINED
#ifdef ROAR_DSP_MATH_INC
        if (r + 2u < end && dim >= 256u) {
            roar_l2fetch_1d(a->x + (size_t)(r + 2u) * dim, dim * 4u);
        }
#endif
        HVX_Vector v_sum = Q6_V_vzero();
        for (; i + 32u <= dim; i += 32u) {
            HVX_Vector vx = *(const HVX_UVector *)(const void *)(xr + i);
            v_sum = Q6_Vqf32_vadd_Vqf32Vsf(v_sum, vx);
        }
        if (i > 0u) sum = roar_hvx_hsum_qf32(v_sum);
#endif
        for (; i < dim; i++) sum += xr[i];
        float mean = sum * inv_dim;

        float var_sum = 0.0f;
        i = 0u;
#ifdef ROAR_HVX_HELPERS_DEFINED
        HVX_Vector v_neg_mean = roar_hvx_vsplat_f32(-mean);
        HVX_Vector v_var = Q6_V_vzero();
        for (; i + 32u <= dim; i += 32u) {
            HVX_Vector vx = *(const HVX_UVector *)(const void *)(xr + i);
            HVX_Vector vd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vx, v_neg_mean));
            v_var = Q6_Vqf32_vadd_Vqf32Vqf32(v_var, Q6_Vqf32_vmpy_VsfVsf(vd, vd));
        }
        if (i > 0u) var_sum = roar_hvx_hsum_qf32(v_var);
#endif
        for (; i < dim; i++) {
            float d = xr[i] - mean;
            var_sum += d * d;
        }
        float inv_std = 1.0f / ROAR_SP_SQRTF(var_sum * inv_dim + eps);

        i = 0u;
#ifdef ROAR_HVX_HELPERS_DEFINED
        HVX_Vector v_inv = roar_hvx_vsplat_f32(inv_std);
        for (; i + 32u <= dim; i += 32u) {
            HVX_Vector vx = *(const HVX_UVector *)(const void *)(xr + i);
            HVX_Vector vg = *(const HVX_UVector *)(const void *)(g + i);
            HVX_Vector vb = *(const HVX_UVector *)(const void *)(b + i);
            HVX_Vector vd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vx, v_neg_mean));
            HVX_Vector vn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vd, v_inv));
            *((HVX_UVector *)(void *)(orow + i)) =
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vn, vg), vb));
        }
#endif
        for (; i < dim; i++) {
            orow[i] = ((xr[i] - mean) * inv_std) * g[i] + b[i];
        }
    }
}

static ROAR_NOINLINE void roar_pk_layer_norm_rows_f32(
    const float *x,
    const float *gamma,
    const float *beta,
    float eps,
    uint32_t rows,
    uint32_t dim,
    float *out) {
    if (rows == 0u || dim == 0u) return;
    roar_pk_ln_arg_t a;
    a.x = x;
    a.gamma = gamma;
    a.beta = beta;
    a.out = out;
    a.eps = eps;
    a.dim = dim;
    a.inv_dim = 1.0f / (float)dim;
    if (rows >= 8u && (uint64_t)rows * dim >= 4096u) {
        roar_parallel_for(rows, roar_pk_ln_worker, &a);
    } else {
        roar_pk_ln_worker(0u, 1u, 0u, rows, &a);
    }
}

/* ============================================================================
 * Multi-threaded HVX SiLU & Scale in-place
 * ============================================================================ */

typedef struct {
    float *x;
    uint32_t n;
} roar_pk_silu_arg_t;

static void roar_pk_silu_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_pk_silu_arg_t *a = (const roar_pk_silu_arg_t *)arg;
    uint32_t i0 = start * 256u;
    uint32_t i1 = end * 256u;
    if (i1 > a->n) i1 = a->n;
    float *x = a->x;
    uint32_t i = i0;
#ifdef ROAR_HVX_HELPERS_DEFINED
    for (; i + 32u <= i1; i += 32u) {
        HVX_Vector vx = *(const HVX_UVector *)(const void *)(x + i);
        *((HVX_UVector *)(void *)(x + i)) = roar_hvx_silu_sf(vx);
    }
#endif
    for (; i < i1; i++) {
        x[i] = roar_silu_f32(x[i]);
    }
}

static ROAR_NOINLINE void roar_pk_silu_inplace_f32(float *x, uint32_t n) {
    if (n == 0u) return;
    roar_pk_silu_arg_t a;
    a.x = x;
    a.n = n;
    uint32_t chunks = (n + 255u) / 256u;
    if (n >= 4096u && chunks >= 2u) {
        roar_parallel_for(chunks, roar_pk_silu_worker, &a);
    } else {
        roar_pk_silu_worker(0u, 1u, 0u, chunks, &a);
    }
}

static ROAR_NOINLINE void roar_pk_scale_inplace_f32(float *x, float scale, uint32_t n) {
    uint32_t i = 0u;
#ifdef ROAR_HVX_HELPERS_DEFINED
    HVX_Vector vs = roar_hvx_vsplat_f32(scale);
    for (; i + 32u <= n; i += 32u) {
        HVX_Vector vx = *(const HVX_UVector *)(const void *)(x + i);
        *((HVX_UVector *)(void *)(x + i)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx, vs));
    }
#endif
    for (; i < n; i++) x[i] *= scale;
}

/* ============================================================================
 * Sinusoidal Relative Positional Embedding (1:1 with roar-cpu/src/parakeet/encoder.rs)
 * ============================================================================ */

static ROAR_NOINLINE void roar_pk_fill_rel_pos_emb(
    uint32_t d_model,
    uint32_t pos_len,
    uint32_t zero_index,
    float *out) {
    uint32_t half = d_model / 2u;
#ifdef ROAR_DSP_MATH_INC
    const float ln_10000 = roar_logf(10000.0f);
#else
    const float ln_10000 = logf(10000.0f);
#endif
    float inv_step = -ln_10000 / (float)d_model;
    for (uint32_t k = 0u; k < half; k++) {
        float div = ROAR_SP_EXPF((float)(2u * k) * inv_step);
        for (uint32_t i = 0u; i < pos_len; i++) {
            float pos = (float)((int32_t)zero_index - (int32_t)i);
            float ang = pos * div;
            float *row = out + (size_t)i * d_model;
            row[2u * k]      = ROAR_SP_SINF(ang);
            row[2u * k + 1u] = ROAR_SP_COSF(ang);
        }
    }
}

/* ============================================================================
 * 8x DwStriding Conv2d ReLU Stem (HVX, zero scalar VTCM reads, optional kestrel)
 * ============================================================================ */

typedef struct {
    const float *mel;         /* [n_mels, n_mel_frames] */
    const float *mel_t;       /* [mlen, mel_t_stride] padded transpose */
    uint32_t     mel_ih0;
    uint32_t     mel_t_stride;
    const float *conv0_w;     /* [sc, 9] */
    const float *conv0_b;     /* [sc] */
    float       *out_nchw;    /* [sc, t_len, f_out] */
    uint32_t     n_mels;
    uint32_t     n_mel_frames;
    uint32_t     t_valid;
    uint32_t     t_lo;
    uint32_t     t_hi;
    uint32_t     f_out;
    int          kestrel;
} roar_pk_conv0_arg_t;

static void roar_pk_conv0_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_pk_conv0_arg_t *a = (const roar_pk_conv0_arg_t *)arg;
    uint32_t t_len = a->t_hi - a->t_lo;
    uint32_t hw_out = t_len * a->f_out;
    int32_t h_in = (int32_t)a->n_mel_frames;
    int32_t w_in = (int32_t)a->n_mels;

#ifdef ROAR_HVX_HELPERS_DEFINED
    if (a->mel_t && (a->f_out & 31u) == 0u) {
        const HVX_Vector v_zero = Q6_V_vzero();
        for (uint32_t oc = start; oc < end; oc++) {
            HVX_Vector v_bv = roar_hvx_vsplat_f32(a->conv0_b ? a->conv0_b[oc] : 0.0f);
            const float *w_oc = a->conv0_w + (size_t)oc * 9u;
            HVX_Vector vw[9];
            for (uint32_t k = 0u; k < 9u; k++) vw[k] = roar_hvx_vsplat_f32(w_oc[k]);
            float *o_base = a->out_nchw + (size_t)oc * hw_out;
            for (uint32_t lt = 0u; lt < t_len; lt++) {
                uint32_t gt = a->t_lo + lt;
                float *o_row = o_base + (size_t)lt * a->f_out;
                if (a->kestrel && gt >= a->t_valid) {
                    for (uint32_t ow = 0u; ow < a->f_out; ow += 32u) {
                        *((HVX_UVector *)(void *)(o_row + ow)) = v_zero;
                    }
                    continue;
                }
                int32_t ih0 = (int32_t)gt * 2 - 1;
                for (uint32_t ow = 0u; ow < a->f_out; ow += 32u) {
                    HVX_Vector acc = Q6_Vqf32_vadd_VsfVsf(v_bv, v_zero);
                    uint32_t base_col = ow * 2u;
                    for (uint32_t ky = 0u; ky < 3u; ky++) {
                        int32_t ih = ih0 + (int32_t)ky;
                        if (ih < 0 || ih >= h_in) continue;
                        const float *mr = a->mel_t + (size_t)((uint32_t)ih - a->mel_ih0) * a->mel_t_stride + base_col;
                        HVX_Vector m0 = *(const HVX_UVector *)(const void *)(mr +  0u);
                        HVX_Vector m1 = *(const HVX_UVector *)(const void *)(mr + 32u);
                        HVX_VectorPair d01 = Q6_W_vdeal_VVR(m1, m0, -4);
                        HVX_Vector m2 = *(const HVX_UVector *)(const void *)(mr +  2u);
                        HVX_Vector m3 = *(const HVX_UVector *)(const void *)(mr + 34u);
                        HVX_VectorPair d23 = Q6_W_vdeal_VVR(m3, m2, -4);
                        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(d01), vw[ky * 3u + 0u]));
                        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(d01), vw[ky * 3u + 1u]));
                        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(d23), vw[ky * 3u + 2u]));
                    }
                    *((HVX_UVector *)(void *)(o_row + ow)) = roar_pk_hvx_relu_sf(Q6_Vsf_equals_Vqf32(acc));
                }
            }
        }
        return;
    }
#endif

    for (uint32_t oc = start; oc < end; oc++) {
        float bv = a->conv0_b ? a->conv0_b[oc] : 0.0f;
        const float *w_oc = a->conv0_w + (size_t)oc * 9u;
        float *o_base = a->out_nchw + (size_t)oc * hw_out;
        for (uint32_t lt = 0u; lt < t_len; lt++) {
            uint32_t gt = a->t_lo + lt;
            float *o_row = o_base + (size_t)lt * a->f_out;
            if (a->kestrel && gt >= a->t_valid) {
                for (uint32_t ow = 0u; ow < a->f_out; ow++) o_row[ow] = 0.0f;
                continue;
            }
            int32_t ih0 = (int32_t)gt * 2 - 1;
            for (uint32_t ow = 0u; ow < a->f_out; ow++) {
                int32_t iw0 = (int32_t)ow * 2 - 1;
                float acc = bv;
                for (uint32_t ky = 0u; ky < 3u; ky++) {
                    int32_t ih = ih0 + (int32_t)ky;
                    if (ih < 0 || ih >= h_in) continue;
                    const float *w_row = w_oc + ky * 3u;
                    for (uint32_t kx = 0u; kx < 3u; kx++) {
                        int32_t iw = iw0 + (int32_t)kx;
                        if (iw < 0 || iw >= w_in) continue;
                        acc += a->mel[(size_t)iw * a->n_mel_frames + (uint32_t)ih] * w_row[kx];
                    }
                }
                o_row[ow] = roar_pk_relu_f32(acc);
            }
        }
    }
}

typedef struct {
    const float *in_nchw;
    const float *dw_w;
    const float *dw_b;
    float       *out_nchw;
    uint32_t     in_lo;
    uint32_t     in_len;
    uint32_t     out_lo;
    uint32_t     out_len;
    uint32_t     t_full_in;
    uint32_t     t_valid_out;
    uint32_t     f_in;
    uint32_t     f_out;
    int          do_mask;
} roar_pk_dw_arg_t;

static void roar_pk_dw_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_pk_dw_arg_t *a = (const roar_pk_dw_arg_t *)arg;
    uint32_t hw_in = a->in_len * a->f_in;
    uint32_t hw_out = a->out_len * a->f_out;
    int32_t t_full_in = (int32_t)a->t_full_in;
    int32_t w_in = (int32_t)a->f_in;

#ifdef ROAR_HVX_HELPERS_DEFINED
    /* Pure-HVX fast paths for k=3, s=2, p=1 with ZERO scalar VTCM reads/writes. */
    if (a->f_in == 64u && a->f_out == 32u) {
        const HVX_Vector v_zero = Q6_V_vzero();
        for (uint32_t c = start; c < end; c++) {
            HVX_Vector v_bv = roar_hvx_vsplat_f32(a->dw_b ? a->dw_b[c] : 0.0f);
            const float *w_c = a->dw_w + (size_t)c * 9u;
            HVX_Vector vw[9];
            for (uint32_t k = 0u; k < 9u; k++) vw[k] = roar_hvx_vsplat_f32(w_c[k]);
            const float *i_base = a->in_nchw + (size_t)c * hw_in;
            float *o_base = a->out_nchw + (size_t)c * hw_out;
            for (uint32_t lt = 0u; lt < a->out_len; lt++) {
                uint32_t gt = a->out_lo + lt;
                float *o_row = o_base + (size_t)lt * 32u;
                if (a->do_mask && gt >= a->t_valid_out) {
                    *((HVX_UVector *)(void *)o_row) = v_zero;
                    continue;
                }
                int32_t ih0 = (int32_t)gt * 2 - 1;
                HVX_Vector acc = Q6_Vqf32_vadd_VsfVsf(v_bv, v_zero);
                for (uint32_t ky = 0u; ky < 3u; ky++) {
                    int32_t gih = ih0 + (int32_t)ky;
                    if (gih < 0 || gih >= t_full_in) continue;
                    uint32_t lih = (uint32_t)gih - a->in_lo;
                    const float *i_row = i_base + (size_t)lih * 64u;
                    HVX_Vector m0 = *(const HVX_UVector *)(const void *)(i_row +  0u);
                    HVX_Vector m1 = *(const HVX_UVector *)(const void *)(i_row + 32u);
                    HVX_VectorPair d01 = Q6_W_vdeal_VVR(m1, m0, -4);
                    HVX_Vector v_kx1 = Q6_V_lo_W(d01);
                    HVX_Vector v_kx2 = Q6_V_hi_W(d01);
                    HVX_Vector v_kx0 = Q6_V_vlalign_VVR(v_kx2, v_zero, 4);
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(v_kx0, vw[ky * 3u + 0u]));
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(v_kx1, vw[ky * 3u + 1u]));
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(v_kx2, vw[ky * 3u + 2u]));
                }
                *((HVX_UVector *)(void *)o_row) = Q6_Vsf_equals_Vqf32(acc);
            }
        }
        return;
    }

    if (a->f_in == 32u && a->f_out == 16u) {
        const HVX_Vector v_zero = Q6_V_vzero();
        const HVX_VectorPred q_lo64 = Q6_Q_vsetq_R(64);
        for (uint32_t c = start; c < end; c++) {
            HVX_Vector v_bv = roar_hvx_vsplat_f32(a->dw_b ? a->dw_b[c] : 0.0f);
            const float *w_c = a->dw_w + (size_t)c * 9u;
            HVX_Vector vw[9];
            for (uint32_t k = 0u; k < 9u; k++) vw[k] = roar_hvx_vsplat_f32(w_c[k]);
            const float *i_base = a->in_nchw + (size_t)c * hw_in;
            float *o_base = a->out_nchw + (size_t)c * hw_out;
            uint32_t lt = 0u;
            for (; lt + 2u <= a->out_len; lt += 2u) {
                HVX_Vector v_out0 = v_zero;
                uint32_t gt0 = a->out_lo + lt;
                if (!a->do_mask || gt0 < a->t_valid_out) {
                    int32_t ih0 = (int32_t)gt0 * 2 - 1;
                    HVX_Vector acc0 = Q6_Vqf32_vadd_VsfVsf(v_bv, v_zero);
                    for (uint32_t ky = 0u; ky < 3u; ky++) {
                        int32_t gih = ih0 + (int32_t)ky;
                        if (gih < 0 || gih >= t_full_in) continue;
                        uint32_t lih = (uint32_t)gih - a->in_lo;
                        HVX_Vector m0 = *(const HVX_UVector *)(const void *)(i_base + (size_t)lih * 32u);
                        HVX_VectorPair d = Q6_W_vdeal_VVR(v_zero, m0, -4);
                        HVX_Vector v_kx1 = Q6_V_lo_W(d);
                        HVX_Vector v_kx2 = Q6_V_hi_W(d);
                        HVX_Vector v_kx0 = Q6_V_vlalign_VVR(v_kx2, v_zero, 4);
                        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(v_kx0, vw[ky * 3u + 0u]));
                        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(v_kx1, vw[ky * 3u + 1u]));
                        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(v_kx2, vw[ky * 3u + 2u]));
                    }
                    v_out0 = Q6_Vsf_equals_Vqf32(acc0);
                }

                HVX_Vector v_out1 = v_zero;
                uint32_t gt1 = a->out_lo + lt + 1u;
                if (!a->do_mask || gt1 < a->t_valid_out) {
                    int32_t ih1 = (int32_t)gt1 * 2 - 1;
                    HVX_Vector acc1 = Q6_Vqf32_vadd_VsfVsf(v_bv, v_zero);
                    for (uint32_t ky = 0u; ky < 3u; ky++) {
                        int32_t gih = ih1 + (int32_t)ky;
                        if (gih < 0 || gih >= t_full_in) continue;
                        uint32_t lih = (uint32_t)gih - a->in_lo;
                        HVX_Vector m0 = *(const HVX_UVector *)(const void *)(i_base + (size_t)lih * 32u);
                        HVX_VectorPair d = Q6_W_vdeal_VVR(v_zero, m0, -4);
                        HVX_Vector v_kx1 = Q6_V_lo_W(d);
                        HVX_Vector v_kx2 = Q6_V_hi_W(d);
                        HVX_Vector v_kx0 = Q6_V_vlalign_VVR(v_kx2, v_zero, 4);
                        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(v_kx0, vw[ky * 3u + 0u]));
                        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(v_kx1, vw[ky * 3u + 1u]));
                        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(v_kx2, vw[ky * 3u + 2u]));
                    }
                    v_out1 = Q6_Vsf_equals_Vqf32(acc1);
                }

                *((HVX_UVector *)(void *)(o_base + (size_t)lt * 16u)) =
                    Q6_V_vmux_QVV(q_lo64, v_out0, Q6_V_vror_VR(v_out1, 64));
            }
            if (lt < a->out_len) {
                HVX_Vector v_out0 = v_zero;
                uint32_t gt0 = a->out_lo + lt;
                if (!a->do_mask || gt0 < a->t_valid_out) {
                    int32_t ih0 = (int32_t)gt0 * 2 - 1;
                    HVX_Vector acc0 = Q6_Vqf32_vadd_VsfVsf(v_bv, v_zero);
                    for (uint32_t ky = 0u; ky < 3u; ky++) {
                        int32_t gih = ih0 + (int32_t)ky;
                        if (gih < 0 || gih >= t_full_in) continue;
                        uint32_t lih = (uint32_t)gih - a->in_lo;
                        HVX_Vector m0 = *(const HVX_UVector *)(const void *)(i_base + (size_t)lih * 32u);
                        HVX_VectorPair d = Q6_W_vdeal_VVR(v_zero, m0, -4);
                        HVX_Vector v_kx1 = Q6_V_lo_W(d);
                        HVX_Vector v_kx2 = Q6_V_hi_W(d);
                        HVX_Vector v_kx0 = Q6_V_vlalign_VVR(v_kx2, v_zero, 4);
                        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(v_kx0, vw[ky * 3u + 0u]));
                        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(v_kx1, vw[ky * 3u + 1u]));
                        acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(v_kx2, vw[ky * 3u + 2u]));
                    }
                    v_out0 = Q6_Vsf_equals_Vqf32(acc0);
                }
                float tmp[32] __attribute__((aligned(128)));
                *((HVX_Vector *)(void *)tmp) = v_out0;
                roar_copy_f32(o_base + (size_t)lt * 16u, tmp, 16u);
            }
        }
        return;
    }
#endif

    /* DDR-backed general fallback (e.g. parakeet110m f_in=40->20, 20->10). */
    for (uint32_t c = start; c < end; c++) {
        float bv = a->dw_b ? a->dw_b[c] : 0.0f;
        const float *i_base = a->in_nchw + (size_t)c * hw_in;
        const float *w_c = a->dw_w + (size_t)c * 9u;
        float *o_base = a->out_nchw + (size_t)c * hw_out;
        for (uint32_t lt = 0u; lt < a->out_len; lt++) {
            uint32_t gt = a->out_lo + lt;
            float *o_row = o_base + (size_t)lt * a->f_out;
            if (a->do_mask && gt >= a->t_valid_out) {
                for (uint32_t ow = 0u; ow < a->f_out; ow++) o_row[ow] = 0.0f;
                continue;
            }
            int32_t ih0 = (int32_t)gt * 2 - 1;
            for (uint32_t ow = 0u; ow < a->f_out; ow++) {
                int32_t iw0 = (int32_t)ow * 2 - 1;
                float acc = bv;
                for (uint32_t ky = 0u; ky < 3u; ky++) {
                    int32_t gih = ih0 + (int32_t)ky;
                    if (gih < 0 || gih >= t_full_in) continue;
                    uint32_t lih = (uint32_t)gih - a->in_lo;
                    const float *i_row = i_base + (size_t)lih * a->f_in;
                    const float *w_row = w_c + ky * 3u;
                    for (uint32_t kx = 0u; kx < 3u; kx++) {
                        int32_t iw = iw0 + (int32_t)kx;
                        if (iw < 0 || iw >= w_in) continue;
                        acc += i_row[iw] * w_row[kx];
                    }
                }
                o_row[ow] = acc;
            }
        }
    }
}

typedef struct {
    const float *in_nchw;
    const float *pw_w;
    const float *pw_b;
    float       *out_nchw;
    uint32_t     t_lo;
    uint32_t     t_len;
    uint32_t     t_valid_out;
    uint32_t     f_dim;
    uint32_t     sc;
    int          do_mask;
} roar_pk_pw_arg_t;

static void roar_pk_pw_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_pk_pw_arg_t *a = (const roar_pk_pw_arg_t *)arg;
    uint32_t hw = a->t_len * a->f_dim;
    uint32_t sc = a->sc;
    uint32_t valid_hw = hw;
    if (a->do_mask) {
        uint32_t vr = (a->t_lo < a->t_valid_out) ? (a->t_valid_out - a->t_lo) : 0u;
        if (vr > a->t_len) vr = a->t_len;
        valid_hw = vr * a->f_dim;
    }

#ifdef ROAR_HVX_HELPERS_DEFINED
    const HVX_Vector v_zero = Q6_V_vzero();
    uint32_t oc = start;
    for (; oc + 4u <= end; oc += 4u) {
        float bv0 = a->pw_b ? a->pw_b[oc + 0u] : 0.0f;
        float bv1 = a->pw_b ? a->pw_b[oc + 1u] : 0.0f;
        float bv2 = a->pw_b ? a->pw_b[oc + 2u] : 0.0f;
        float bv3 = a->pw_b ? a->pw_b[oc + 3u] : 0.0f;
        const float *w0 = a->pw_w + (size_t)(oc + 0u) * sc;
        const float *w1 = a->pw_w + (size_t)(oc + 1u) * sc;
        const float *w2 = a->pw_w + (size_t)(oc + 2u) * sc;
        const float *w3 = a->pw_w + (size_t)(oc + 3u) * sc;
        float *o0 = a->out_nchw + (size_t)(oc + 0u) * hw;
        float *o1 = a->out_nchw + (size_t)(oc + 1u) * hw;
        float *o2 = a->out_nchw + (size_t)(oc + 2u) * hw;
        float *o3 = a->out_nchw + (size_t)(oc + 3u) * hw;

        uint32_t p = 0u;
        for (; p + 32u <= valid_hw; p += 32u) {
            HVX_Vector acc0 = Q6_Vqf32_vadd_VsfVsf(roar_hvx_vsplat_f32(bv0), v_zero);
            HVX_Vector acc1 = Q6_Vqf32_vadd_VsfVsf(roar_hvx_vsplat_f32(bv1), v_zero);
            HVX_Vector acc2 = Q6_Vqf32_vadd_VsfVsf(roar_hvx_vsplat_f32(bv2), v_zero);
            HVX_Vector acc3 = Q6_Vqf32_vadd_VsfVsf(roar_hvx_vsplat_f32(bv3), v_zero);
            for (uint32_t ic = 0u; ic < sc; ic++) {
                HVX_Vector vin = *(const HVX_UVector *)(const void *)(a->in_nchw + (size_t)ic * hw + p);
                acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(vin, roar_hvx_vsplat_f32(w0[ic])));
                acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(vin, roar_hvx_vsplat_f32(w1[ic])));
                acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vmpy_VsfVsf(vin, roar_hvx_vsplat_f32(w2[ic])));
                acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vmpy_VsfVsf(vin, roar_hvx_vsplat_f32(w3[ic])));
            }
            *((HVX_UVector *)(void *)(o0 + p)) = roar_pk_hvx_relu_sf(Q6_Vsf_equals_Vqf32(acc0));
            *((HVX_UVector *)(void *)(o1 + p)) = roar_pk_hvx_relu_sf(Q6_Vsf_equals_Vqf32(acc1));
            *((HVX_UVector *)(void *)(o2 + p)) = roar_pk_hvx_relu_sf(Q6_Vsf_equals_Vqf32(acc2));
            *((HVX_UVector *)(void *)(o3 + p)) = roar_pk_hvx_relu_sf(Q6_Vsf_equals_Vqf32(acc3));
        }
        for (; p < valid_hw; p++) {
            float a0 = bv0, a1 = bv1, a2 = bv2, a3 = bv3;
            for (uint32_t ic = 0u; ic < sc; ic++) {
                float iv = a->in_nchw[(size_t)ic * hw + p];
                a0 += iv * w0[ic];
                a1 += iv * w1[ic];
                a2 += iv * w2[ic];
                a3 += iv * w3[ic];
            }
            o0[p] = roar_pk_relu_f32(a0);
            o1[p] = roar_pk_relu_f32(a1);
            o2[p] = roar_pk_relu_f32(a2);
            o3[p] = roar_pk_relu_f32(a3);
        }
        for (uint32_t q = valid_hw; q < hw; q++) {
            o0[q] = 0.0f; o1[q] = 0.0f; o2[q] = 0.0f; o3[q] = 0.0f;
        }
    }
    for (; oc < end; oc++) {
        float bv = a->pw_b ? a->pw_b[oc] : 0.0f;
        const float *w_oc = a->pw_w + (size_t)oc * sc;
        float *o_row = a->out_nchw + (size_t)oc * hw;
        uint32_t p = 0u;
        for (; p + 32u <= valid_hw; p += 32u) {
            HVX_Vector acc = Q6_Vqf32_vadd_VsfVsf(roar_hvx_vsplat_f32(bv), v_zero);
            for (uint32_t ic = 0u; ic < sc; ic++) {
                HVX_Vector vin = *(const HVX_UVector *)(const void *)(a->in_nchw + (size_t)ic * hw + p);
                acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(vin, roar_hvx_vsplat_f32(w_oc[ic])));
            }
            *((HVX_UVector *)(void *)(o_row + p)) = roar_pk_hvx_relu_sf(Q6_Vsf_equals_Vqf32(acc));
        }
        for (; p < valid_hw; p++) {
            float acc = bv;
            for (uint32_t ic = 0u; ic < sc; ic++) acc += a->in_nchw[(size_t)ic * hw + p] * w_oc[ic];
            o_row[p] = roar_pk_relu_f32(acc);
        }
        for (uint32_t q = valid_hw; q < hw; q++) o_row[q] = 0.0f;
    }
#else
    for (uint32_t oc = start; oc < end; oc++) {
        float bv = a->pw_b ? a->pw_b[oc] : 0.0f;
        const float *w_oc = a->pw_w + (size_t)oc * sc;
        float *o_row = a->out_nchw + (size_t)oc * hw;
        for (uint32_t p = 0u; p < valid_hw; p++) {
            float acc = bv;
            for (uint32_t ic = 0u; ic < sc; ic++) {
                acc += a->in_nchw[(size_t)ic * hw + p] * w_oc[ic];
            }
            o_row[p] = roar_pk_relu_f32(acc);
        }
        for (uint32_t p = valid_hw; p < hw; p++) o_row[p] = 0.0f;
    }
#endif
}

static ROAR_NOINLINE int32_t roar_parakeet_stem_f32(
    const RoarParakeetModelDesc *m,
    const RoarParakeetEncodeIn *in,
    const float *mel,
    roar_parakeet_session_ptrs_t *s,
    uint32_t *t_full_out,
    uint32_t *t_valid_out,
    int allow_hmx,
    int use_udma) {
    uint32_t n_mel_frames = in->n_mel_frames;
    uint32_t sc = m->sub_channels;
    uint32_t sk = 3u, stride = 2u, pad = 1u;
    int kestrel = (m->flags & ROAR_PARAKEET_FLAG_KESTREL_MASKING) != 0u;
    int mask_after_pw = (m->flags & ROAR_PARAKEET_FLAG_MASK_AFTER_POINTWISE) != 0u;
    int mask_after_stride = kestrel && !mask_after_pw;

    const float *conv0_w = roar_pk_vec_ptr(m, &m->conv0_w);
    const float *conv0_b = roar_pk_vec_ptr(m, &m->conv0_b);
    const float *conv2_w = roar_pk_vec_ptr(m, &m->conv2_w);
    const float *conv2_b = roar_pk_vec_ptr(m, &m->conv2_b);
    const float *conv3_w = roar_pk_vec_ptr(m, &m->conv3_w);
    const float *conv3_b = roar_pk_vec_ptr(m, &m->conv3_b);
    const float *conv5_w = roar_pk_vec_ptr(m, &m->conv5_w);
    const float *conv5_b = roar_pk_vec_ptr(m, &m->conv5_b);
    const float *conv6_w = roar_pk_vec_ptr(m, &m->conv6_w);
    const float *conv6_b = roar_pk_vec_ptr(m, &m->conv6_b);
    if (!conv0_w || !conv2_w || !conv3_w || !conv5_w || !conv6_w) return -1;

    uint32_t t_full[3], f_dim[3], stage_valid[3];
    for (uint32_t st = 0u; st < 3u; st++) {
        uint32_t tin = (st == 0u) ? n_mel_frames : t_full[st - 1u];
        uint32_t fin = (st == 0u) ? m->n_mels : f_dim[st - 1u];
        t_full[st] = roar_subsample_stage(tin, sk, stride);
        f_dim[st] = roar_subsample_stage(fin, sk, stride);
        stage_valid[st] = in->stage_valid_len[st + 1u];
        if (t_full[st] == 0u || f_dim[st] == 0u) return -2;
    }
    uint32_t t_enc = t_full[2];
    uint32_t f_final = f_dim[2];
    uint32_t flat_dim = sc * f_final;
    if (t_enc > m->max_enc_frames) return -3;
    uint32_t t_valid = kestrel
        ? ((stage_valid[2] < t_enc) ? stage_valid[2] : t_enc)
        : t_enc;
    if (t_valid == 0u) return -2;

    /* Choose VTCM_HMX_POOL for Ultra (64->32->16 pure HVX, ZERO scalar VTCM reads),
     * or DDR session slab ping-pong for non-32/64 widths (e.g. 110M n_mels=80 -> 40->20->10). */
    int use_vtcm = (f_dim[0] == 64u && f_dim[1] == 32u && f_dim[2] == 16u);
    float *sub_a = NULL;
    float *sub_b = NULL;
    uint32_t t_out_tile = 8u;
    uint64_t buf_a_bytes = 0u;
    uint64_t buf_b_bytes = 0u;

    if (use_vtcm) {
        uint32_t vtcm_total = roar_vtcm_bytes();
        uint32_t stem_off = ROAR_HMX_POOL_OFFSET + 4096u;
        uint32_t pool_off = (vtcm_total > stem_off) ? stem_off : 0u;
        uint32_t pool_bytes = (vtcm_total > pool_off) ? (vtcm_total - pool_off) : 0u;
        uint8_t *pool_base = pool_bytes ? roar_vtcm_ptr(pool_off) : NULL;
        if (!pool_base || pool_bytes < 4096u) {
            use_vtcm = 0;
        } else {
            for (;;) {
                uint64_t max_even = 0u, max_odd = 0u;
                uint32_t cur_len = t_out_tile;
                for (int32_t st = 2; st >= 0; st--) {
                    uint64_t elems = (uint64_t)sc * (uint64_t)cur_len * (uint64_t)f_dim[st];
                    uint64_t b = ROAR_ALIGN_UP(elems * sizeof(float), 128u);
                    if (b > max_even) max_even = b;
                    if (st >= 1 && b > max_odd) max_odd = b;
                    cur_len = (cur_len > 0u) ? ((cur_len - 1u) * stride + sk) : 0u;
                }
                buf_a_bytes = max_even;
                buf_b_bytes = max_odd;
                if (buf_a_bytes + buf_b_bytes <= (uint64_t)pool_bytes) break;
                if (t_out_tile == 1u) {
                    use_vtcm = 0;
                    break;
                }
                t_out_tile >>= 1u;
            }
            if (use_vtcm) {
                sub_a = (float *)pool_base;
                sub_b = (float *)(pool_base + buf_a_bytes);
            }
        }
    }

    if (!use_vtcm) {
        sub_a = s->stem_a;
        sub_b = s->stem_b;
        buf_a_bytes = (uint64_t)s->stem_plane_elems * sizeof(float);
        buf_b_bytes = buf_a_bytes;
        t_out_tile = 8u;
        for (;;) {
            uint64_t max_elems = 0u;
            uint32_t cur_len = t_out_tile;
            for (int32_t st = 2; st >= 0; st--) {
                uint64_t elems = (uint64_t)sc * (uint64_t)cur_len * (uint64_t)f_dim[st];
                if (elems > max_elems) max_elems = elems;
                cur_len = (cur_len > 0u) ? ((cur_len - 1u) * stride + sk) : 0u;
            }
            if (max_elems <= (uint64_t)s->stem_plane_elems) break;
            if (t_out_tile == 1u) return -5;
            t_out_tile >>= 1u;
        }
    }

    const float *dw_ws[2] = { conv2_w, conv5_w };
    const float *dw_bs[2] = { conv2_b, conv5_b };
    const float *pw_ws[2] = { conv3_w, conv6_w };
    const float *pw_bs[2] = { conv3_b, conv6_b };

    for (uint32_t t0 = 0u; t0 < t_enc; t0 += t_out_tile) {
        uint32_t t1 = t0 + t_out_tile;
        if (t1 > t_enc) t1 = t_enc;

        uint32_t lo[3], hi[3];
        lo[2] = t0;
        hi[2] = t1;
        for (int32_t st = 2; st >= 1; st--) {
            roar_stem_backprop_range(lo[st], hi[st], t_full[st - 1u], sk, stride, pad,
                                     &lo[st - 1u], &hi[st - 1u]);
        }

        const float *mel_t_ptr = NULL;
        uint32_t mel_ih0 = 0u, mel_t_stride = m->n_mels + 4u;
        if ((f_dim[0] & 31u) == 0u && hi[0] > lo[0]) {
            uint32_t ih_lo = 0u, ih_hi = 0u;
            roar_stem_backprop_range(lo[0], hi[0], n_mel_frames, sk, stride, pad, &ih_lo, &ih_hi);
            uint32_t mlen = (ih_hi > ih_lo) ? (ih_hi - ih_lo) : 0u;
            uint64_t need_b = (uint64_t)mlen * (uint64_t)mel_t_stride * sizeof(float);
            float *mt = NULL;
            if (mlen > 0u && mlen <= 144u && mel_t_stride <= 136u) {
                mt = g_stem_mel_t_ddr;
            } else if (mlen > 0u && need_b <= buf_b_bytes) {
                mt = sub_b;
            }
            if (mt) {
                roar_stem_mel_t_arg_t mta;
                mta.mel = mel;
                mta.mel_t = mt;
                mta.ih_lo = ih_lo;
                mta.n_mels = m->n_mels;
                mta.n_mel_frames = n_mel_frames;
                mta.mel_t_stride = mel_t_stride;
                if (mlen >= 16u) {
                    roar_parallel_for(mlen, roar_stem_mel_t_worker, &mta);
                } else {
                    roar_stem_mel_t_worker(0u, 1u, 0u, mlen, &mta);
                }
                mel_t_ptr = mt;
                mel_ih0 = ih_lo;
            }
        }

        roar_pk_conv0_arg_t c0;
        c0.mel = mel;
        c0.mel_t = mel_t_ptr;
        c0.mel_ih0 = mel_ih0;
        c0.mel_t_stride = mel_t_stride;
        c0.conv0_w = conv0_w;
        c0.conv0_b = conv0_b;
        c0.out_nchw = sub_a;
        c0.n_mels = m->n_mels;
        c0.n_mel_frames = n_mel_frames;
        c0.t_valid = stage_valid[0];
        c0.t_lo = lo[0];
        c0.t_hi = hi[0];
        c0.f_out = f_dim[0];
        c0.kestrel = kestrel;
        roar_parallel_for(sc, roar_pk_conv0_worker, &c0);

        for (uint32_t st = 1u; st < 3u; st++) {
            roar_pk_dw_arg_t dw;
            dw.in_nchw = sub_a;
            dw.dw_w = dw_ws[st - 1u];
            dw.dw_b = dw_bs[st - 1u];
            dw.out_nchw = sub_b;
            dw.in_lo = lo[st - 1u];
            dw.in_len = hi[st - 1u] - lo[st - 1u];
            dw.out_lo = lo[st];
            dw.out_len = hi[st] - lo[st];
            dw.t_full_in = t_full[st - 1u];
            dw.t_valid_out = stage_valid[st];
            dw.f_in = f_dim[st - 1u];
            dw.f_out = f_dim[st];
            dw.do_mask = mask_after_stride;
            roar_parallel_for(sc, roar_pk_dw_worker, &dw);

            roar_pk_pw_arg_t pw;
            pw.in_nchw = sub_b;
            pw.pw_w = pw_ws[st - 1u];
            pw.pw_b = pw_bs[st - 1u];
            pw.out_nchw = sub_a;
            pw.t_lo = lo[st];
            pw.t_len = hi[st] - lo[st];
            pw.t_valid_out = stage_valid[st];
            pw.f_dim = f_dim[st];
            pw.sc = sc;
            pw.do_mask = (kestrel && !mask_after_stride) ? 1 : 0;
            roar_parallel_for(sc, roar_pk_pw_worker, &pw);
        }

        roar_stem_flatten_arg_t fl;
        fl.sub_a = sub_a;
        fl.stem_flat_out = s->stem_flat;
        fl.t0 = t0;
        fl.out_len = t1 - t0;
        fl.f_final = f_final;
        fl.sc = sc;
        fl.flat_dim = flat_dim;
        roar_parallel_for(sc, roar_stem_flatten_worker, &fl);
    }

    roar_pk_linear_f32(m, &m->pre_out_w, &m->pre_out_b,
                       s->stem_flat, t_enc, s->x, allow_hmx, use_udma);
    if (m->flags & ROAR_PARAKEET_FLAG_XSCALING) {
        roar_pk_scale_inplace_f32(s->x, ROAR_SP_SQRTF((float)m->enc_d_model), t_enc * m->enc_d_model);
    }

    *t_full_out = t_enc;
    *t_valid_out = t_valid;
    return 0;
}

/* ============================================================================
 * Relative-Positional MHSA (4-thread HVX FP32, online 32-key softmax)
 * ============================================================================ */

typedef struct {
    const float *q;
    const float *k;
    const float *v;
    const float *p;
    const float *pos_u;
    const float *pos_v;
    float       *out;
    uint32_t     t_enc;
    uint32_t     t_valid;
    uint32_t     n_heads;
    uint32_t     head_dim;
    uint32_t     d_model;
    uint32_t     w_left;
    uint32_t     w_right;
    uint32_t     p_base;
    int          is_local;
    float        scale;
} roar_pk_attn_arg_t;

static void roar_pk_attn_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_pk_attn_arg_t *a = (const roar_pk_attn_arg_t *)arg;
    uint32_t t_enc = a->t_enc;
    uint32_t tv = (a->t_valid < t_enc) ? a->t_valid : t_enc;
    uint32_t hd = a->head_dim;
    uint32_t dm = a->d_model;
    float scale = a->scale;

#ifdef ROAR_HVX_HELPERS_DEFINED
    if (hd > 0u && hd <= ROAR_PK_MAX_HD && (hd & 31u) == 0u) {
        const uint32_t nvec = hd / 32u;
        const HVX_Vector v_zero = Q6_V_vzero();
        float sbuf[32] __attribute__((aligned(128)));
        float pbuf[32] __attribute__((aligned(128)));
        HVX_Vector qu_v[ROAR_PK_MAX_HD / 32u];
        HVX_Vector qv_v[ROAR_PK_MAX_HD / 32u];
        HVX_Vector o_acc[ROAR_PK_MAX_HD / 32u];

        for (uint32_t idx = start; idx < end; idx++) {
            uint32_t head = idx / t_enc;
            uint32_t qi   = idx % t_enc;
            uint32_t h_off = head * hd;

            uint32_t k_start = 0u;
            uint32_t k_end = tv;
            if (a->is_local) {
                k_start = (qi > a->w_left) ? (qi - a->w_left) : 0u;
                uint32_t ke = qi + a->w_right + 1u;
                if (ke < k_end) k_end = ke;
            }

            float *out_row = a->out + (size_t)qi * dm + h_off;
            if (tv == 0u || k_start >= k_end) {
                for (uint32_t dv = 0u; dv < nvec; dv++) {
                    *((HVX_UVector *)(void *)(out_row + dv * 32u)) = v_zero;
                }
                continue;
            }

            const float *q_row = a->q + (size_t)qi * dm + h_off;
            const float *u_row = a->pos_u + h_off;
            const float *pv_row = a->pos_v + h_off;
            for (uint32_t dv = 0u; dv < nvec; dv++) {
                uint32_t c = dv * 32u;
                HVX_Vector vq = *(const HVX_UVector *)(const void *)(q_row + c);
                HVX_Vector vu = *(const HVX_UVector *)(const void *)(u_row + c);
                HVX_Vector vv = *(const HVX_UVector *)(const void *)(pv_row + c);
                qu_v[dv] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vq, vu));
                qv_v[dv] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vq, vv));
                o_acc[dv] = v_zero;
            }

            float m_run = ROAR_PK_NEG_FLT_MAX;
            float l_run = 0.0f;
            uint32_t p_base = a->p_base;

            for (uint32_t kb = k_start; kb < k_end; kb += 32u) {
                uint32_t k_cnt = k_end - kb;
                if (k_cnt > 32u) k_cnt = 32u;

                for (uint32_t j = 0u; j < k_cnt; j++) {
                    uint32_t ki = kb + j;
                    uint32_t pi = p_base + ki - qi;
                    const float *k_row = a->k + (size_t)ki * dm + h_off;
                    const float *p_row = a->p + (size_t)pi * dm + h_off;
                    HVX_Vector vacc = v_zero;
                    for (uint32_t dv = 0u; dv < nvec; dv++) {
                        uint32_t c = dv * 32u;
                        HVX_Vector vk = *(const HVX_UVector *)(const void *)(k_row + c);
                        HVX_Vector vp = *(const HVX_UVector *)(const void *)(p_row + c);
                        vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, Q6_Vqf32_vmpy_VsfVsf(qu_v[dv], vk));
                        vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, Q6_Vqf32_vmpy_VsfVsf(qv_v[dv], vp));
                    }
                    sbuf[j] = roar_hvx_hsum_qf32(vacc) * scale;
                }
                for (uint32_t j = k_cnt; j < 32u; j++) {
                    sbuf[j] = ROAR_PK_NEG_FLT_MAX;
                }

                float alpha = roar_attn_hvx_softmax32(sbuf, k_cnt, &m_run, &l_run, pbuf);
                HVX_Vector v_alpha = roar_hvx_vsplat_f32(alpha);
                for (uint32_t dv = 0u; dv < nvec; dv++) {
                    o_acc[dv] = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o_acc[dv]), v_alpha);
                }
                for (uint32_t j = 0u; j < k_cnt; j++) {
                    float w = pbuf[j];
                    if (w == 0.0f) continue;
                    HVX_Vector vw = roar_hvx_vsplat_f32(w);
                    const float *v_row = a->v + (size_t)(kb + j) * dm + h_off;
                    for (uint32_t dv = 0u; dv < nvec; dv++) {
                        HVX_Vector vv = *(const HVX_UVector *)(const void *)(v_row + dv * 32u);
                        o_acc[dv] = Q6_Vqf32_vadd_Vqf32Vqf32(o_acc[dv], Q6_Vqf32_vmpy_VsfVsf(vv, vw));
                    }
                }
            }

            float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
            HVX_Vector v_inv = roar_hvx_vsplat_f32(inv_l);
            for (uint32_t dv = 0u; dv < nvec; dv++) {
                *((HVX_UVector *)(void *)(out_row + dv * 32u)) =
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o_acc[dv]), v_inv));
            }
        }
        return;
    }
#endif

    /* General scalar fallback for non-multiple-of-32 head_dim. */
    uint32_t cap_hd = (hd <= ROAR_PK_MAX_HD) ? hd : ROAR_PK_MAX_HD;
    float qu[ROAR_PK_MAX_HD];
    float qv[ROAR_PK_MAX_HD];
    float acc[ROAR_PK_MAX_HD];
    for (uint32_t idx = start; idx < end; idx++) {
        uint32_t head = idx / t_enc;
        uint32_t qi   = idx % t_enc;
        uint32_t h_off = head * hd;
        uint32_t k_start = 0u;
        uint32_t k_end = tv;
        if (a->is_local) {
            k_start = (qi > a->w_left) ? (qi - a->w_left) : 0u;
            uint32_t ke = qi + a->w_right + 1u;
            if (ke < k_end) k_end = ke;
        }
        float *out_row = a->out + (size_t)qi * dm + h_off;
        if (tv == 0u || k_start >= k_end) {
            roar_zero_f32(out_row, hd);
            continue;
        }
        const float *q_row = a->q + (size_t)qi * dm + h_off;
        const float *u_row = a->pos_u + h_off;
        const float *pv_row = a->pos_v + h_off;
        for (uint32_t c = 0u; c < cap_hd; c++) {
            qu[c] = q_row[c] + u_row[c];
            qv[c] = q_row[c] + pv_row[c];
            acc[c] = 0.0f;
        }
        float m_run = ROAR_PK_NEG_FLT_MAX;
        float l_run = 0.0f;
        uint32_t p_base = a->p_base;
        for (uint32_t ki = k_start; ki < k_end; ki++) {
            uint32_t pi = p_base + ki - qi;
            const float *k_row = a->k + (size_t)ki * dm + h_off;
            const float *p_row = a->p + (size_t)pi * dm + h_off;
            float s = 0.0f;
            for (uint32_t c = 0u; c < cap_hd; c++) {
                s += qu[c] * k_row[c] + qv[c] * p_row[c];
            }
            s *= scale;
            float m_new = (s > m_run) ? s : m_run;
            float alpha = (l_run == 0.0f) ? 0.0f : ROAR_SP_EXPF(m_run - m_new);
            float w = ROAR_SP_EXPF(s - m_new);
            l_run = l_run * alpha + w;
            m_run = m_new;
            const float *v_row = a->v + (size_t)ki * dm + h_off;
            for (uint32_t c = 0u; c < cap_hd; c++) {
                acc[c] = acc[c] * alpha + w * v_row[c];
            }
        }
        float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        for (uint32_t c = 0u; c < cap_hd; c++) out_row[c] = acc[c] * inv_l;
    }
}

/* ============================================================================
 * Depthwise Conv1d + BN (with configurable pad_left) or LN + SiLU
 * ============================================================================ */

typedef struct {
    const float *x;
    const float *dw_w;
    const float *dw_b;
    const float *bn_alpha;
    const float *bn_beta;
    float *out;
    uint32_t t_valid;
    uint32_t channels;
    uint32_t kernel;
    uint32_t pad_left;
} roar_pk_dw_bn_arg_t;

static void roar_pk_dw_bn_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_pk_dw_bn_arg_t *a = (const roar_pk_dw_bn_arg_t *)arg;
    const float *x = a->x;
    const float *w = a->dw_w;
    const float *b = a->dw_b;
    const float *alpha = a->bn_alpha;
    const float *beta = a->bn_beta;
    float *out = a->out;
    uint32_t tv = a->t_valid;
    uint32_t C = a->channels;
    uint32_t K = a->kernel;
    uint32_t pad = a->pad_left;

    uint32_t c0 = start * 32u;
    uint32_t c1 = end * 32u;
    if (c1 > C) c1 = C;

#ifdef ROAR_HVX_HELPERS_DEFINED
    if (K <= 32u) {
        const HVX_Vector v_zero = Q6_V_vzero();
        const HVX_Vector v_one  = roar_hvx_vsplat_f32(1.0f);
        for (uint32_t cb = c0; cb + 32u <= c1; cb += 32u) {
            float w_trans[32][32] __attribute__((aligned(128)));
            for (uint32_t j = 0u; j < K; j++) {
                for (uint32_t l = 0u; l < 32u; l++) {
                    w_trans[j][l] = w[(size_t)(cb + l) * K + j];
                }
            }
            HVX_Vector vb    = b     ? *(const HVX_UVector *)(const void *)(b + cb)     : v_zero;
            HVX_Vector valph = alpha ? *(const HVX_UVector *)(const void *)(alpha + cb) : v_one;
            HVX_Vector vbeta = beta  ? *(const HVX_UVector *)(const void *)(beta + cb)  : v_zero;
            for (uint32_t t = 0u; t < tv; t++) {
                uint32_t k_start = (pad > t) ? (pad - t) : 0u;
                uint32_t k_end = K;
                if (tv + pad > t) {
                    uint32_t rem = tv + pad - t;
                    if (rem < k_end) k_end = rem;
                } else {
                    k_end = 0u;
                }
                HVX_Vector vacc = Q6_Vqf32_vadd_VsfVsf(vb, v_zero);
                for (uint32_t j = k_start; j < k_end; j++) {
                    uint32_t ti = t + j - pad;
                    HVX_Vector vx = *(const HVX_UVector *)(const void *)(x + (size_t)ti * C + cb);
                    HVX_Vector vw = *(const HVX_Vector *)(const void *)w_trans[j];
                    vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, Q6_Vqf32_vmpy_VsfVsf(vx, vw));
                }
                HVX_Vector vy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(vacc), valph), vbeta));
                *((HVX_UVector *)(void *)(out + (size_t)t * C + cb)) = roar_hvx_silu_sf(vy);
            }
        }
        c0 = c0 + ((c1 - c0) & ~31u);
    }
#endif
    for (uint32_t c = c0; c < c1; c++) {
        float bv = b ? b[c] : 0.0f;
        float av = alpha ? alpha[c] : 1.0f;
        float betav = beta ? beta[c] : 0.0f;
        const float *wc = w + (size_t)c * K;
        for (uint32_t t = 0u; t < tv; t++) {
            uint32_t k_start = (pad > t) ? (pad - t) : 0u;
            uint32_t k_end = K;
            if (tv + pad > t) {
                uint32_t rem = tv + pad - t;
                if (rem < k_end) k_end = rem;
            } else {
                k_end = 0u;
            }
            float acc = bv;
            for (uint32_t j = k_start; j < k_end; j++) {
                uint32_t ti = t + j - pad;
                acc += wc[j] * x[(size_t)ti * C + c];
            }
            out[(size_t)t * C + c] = roar_silu_f32(acc * av + betav);
        }
    }
}

static ROAR_NOINLINE void roar_pk_dw_conv1d_bn_silu_f32(
    const float *x,
    const float *dw_w,
    const float *dw_b,
    const float *bn_alpha,
    const float *bn_beta,
    uint32_t t_len,
    uint32_t t_valid,
    uint32_t channels,
    uint32_t kernel,
    uint32_t pad_left,
    float *out) {
    uint32_t sym_pad = (kernel > 0u) ? ((kernel - 1u) / 2u) : 0u;
    if (pad_left == sym_pad) {
        roar_dw_conv1d_bn_silu_f32(x, dw_w, dw_b, bn_alpha, bn_beta,
                                   t_len, t_valid, channels, kernel, out);
        return;
    }
    uint32_t tv = (t_valid < t_len) ? t_valid : t_len;
    if (tv < t_len) {
        roar_zero_f32(out + (size_t)tv * channels, (t_len - tv) * channels);
    }
    if (tv == 0u || channels == 0u || kernel == 0u) return;
    roar_pk_dw_bn_arg_t a;
    a.x = x; a.dw_w = dw_w; a.dw_b = dw_b; a.bn_alpha = bn_alpha; a.bn_beta = bn_beta;
    a.out = out; a.t_valid = tv; a.channels = channels; a.kernel = kernel; a.pad_left = pad_left;
    uint32_t c_blocks = (channels + 31u) / 32u;
    if (c_blocks >= 2u && (uint64_t)tv * channels * kernel >= 32768u) {
        roar_parallel_for(c_blocks, roar_pk_dw_bn_worker, &a);
    } else {
        roar_pk_dw_bn_worker(0u, 1u, 0u, c_blocks, &a);
    }
}

static ROAR_NOINLINE void roar_pk_dw_conv1d_ln_silu_f32(
    const float *x,
    const float *dw_w,
    const float *dw_b,
    const float *ln_w,
    const float *ln_b,
    float eps,
    uint32_t t_len,
    uint32_t t_valid,
    uint32_t channels,
    uint32_t kernel,
    uint32_t pad_left,
    float *out) {
    uint32_t tv = (t_valid < t_len) ? t_valid : t_len;
    if (tv < t_len) {
        roar_zero_f32(out + (size_t)tv * channels, (t_len - tv) * channels);
    }
    if (tv == 0u || channels == 0u || kernel == 0u) return;

    float inv_c = 1.0f / (float)channels;
    for (uint32_t t = 0u; t < tv; t++) {
        float *row = out + (size_t)t * channels;
        uint32_t k_start = (pad_left > t) ? (pad_left - t) : 0u;
        uint32_t k_end = kernel;
        if (tv + pad_left > t) {
            uint32_t rem = tv + pad_left - t;
            if (rem < k_end) k_end = rem;
        } else {
            k_end = 0u;
        }
        for (uint32_t c = 0u; c < channels; c++) {
            float acc = dw_b ? dw_b[c] : 0.0f;
            const float *wc = dw_w + (size_t)c * kernel;
            for (uint32_t j = k_start; j < k_end; j++) {
                uint32_t ti = t + j - pad_left;
                acc += x[(size_t)ti * channels + c] * wc[j];
            }
            row[c] = acc;
        }
        float sum = 0.0f;
        for (uint32_t c = 0u; c < channels; c++) sum += row[c];
        float mean = sum * inv_c;
        float var = 0.0f;
        for (uint32_t c = 0u; c < channels; c++) {
            float d = row[c] - mean;
            var += d * d;
        }
        float inv_std = 1.0f / ROAR_SP_SQRTF(var * inv_c + eps);
        for (uint32_t c = 0u; c < channels; c++) {
            float y = ((row[c] - mean) * inv_std) * ln_w[c] + ln_b[c];
            row[c] = roar_silu_f32(y);
        }
    }
}

/* ============================================================================
 * Method 8 Entry Point: roar_op_parakeet_encode
 * ============================================================================ */

static int32_t roar_op_parakeet_encode(
    const RoarParakeetEncodeIn *in,
    const RoarParakeetModelDesc *m,
    const float *mel,
    float *enc_out,
    uint32_t enc_out_cap_elems,
    RoarParakeetEncodeOut *out) {
    if (!in || !m || !mel || !enc_out || !out) return -1;
    roar_zero_bytes((uint8_t *)out, (uint32_t)sizeof(*out));

    if (m->enc_n_layers == 0u || m->enc_n_layers > ROAR_DSP_MAX_PARAKEET_LAYERS) {
        out->status = -1;
        return -1;
    }

    roar_parakeet_session_ptrs_t s;
    if (roar_parakeet_session_layout(m, in->n_mel_frames, &s) != 0) {
        out->status = -2;
        return -2;
    }

    int hmx_ready = roar_hmx_is_ready();
    int allow_hmx = roar_hmx_mode_from_enc_flags(hmx_ready, in->flags);
    int use_udma = roar_udma_is_ready() ? 1 : 0;

    uint32_t d = m->enc_d_model;
    uint32_t d_ff = m->enc_d_ff;
    uint32_t nh = m->enc_n_heads;
    uint32_t hd = m->enc_head_dim;
    float eps = (m->norm_eps > 0.0f) ? m->norm_eps : 1e-5f;

    /* 1. 8x DwStriding Conv2d ReLU stem + pre_out + optional xscaling */
    uint64_t t0 = roar_qtimer_now();
    uint32_t t_enc = 0u, t_valid = 0u;
    int32_t rc = roar_parakeet_stem_f32(m, in, mel, &s, &t_enc, &t_valid, allow_hmx, use_udma);
    uint64_t t1 = roar_qtimer_now();
    out->stem_us = roar_qtimer_us(t1 - t0);
    if (rc != 0 || t_enc == 0u || t_valid == 0u || t_enc > m->max_enc_frames) {
        out->status = (rc != 0) ? rc : -3;
        return out->status;
    }
    if ((uint64_t)t_valid * d > (uint64_t)enc_out_cap_elems) {
        out->status = -4;
        return -4;
    }

    roar_pk_maybe_dump_f32(in, out, s.x, t_enc * d);

    /* 2. Sinusoidal relative positional embedding (full vs local window) */
    int has_ctx = (m->att_context_left >= 0 && m->att_context_right >= 0);
    int32_t min_ctx = (m->att_context_left < m->att_context_right)
                          ? m->att_context_left : m->att_context_right;
    int is_local = has_ctx && ((int32_t)(t_enc - 1u) > min_ctx);
    uint32_t w_left  = is_local ? (uint32_t)m->att_context_left  : 0u;
    uint32_t w_right = is_local ? (uint32_t)m->att_context_right : 0u;
    uint32_t pos_len = is_local ? (w_left + w_right + 1u) : (2u * t_enc - 1u);
    uint32_t zero_idx = is_local ? w_left : (t_enc - 1u);
    if (pos_len > s.max_pos_len) {
        out->status = -5;
        return -5;
    }
    roar_pk_fill_rel_pos_emb(d, pos_len, zero_idx, s.pos_emb);

    /* Conv module causal vs symmetric padding */
    uint32_t k_conv = m->enc_conv_kernel;
    uint32_t conv_pad_left = (k_conv > 0u) ? ((k_conv - 1u) / 2u) : 0u;
    if (m->conv_context_left >= 0 && m->conv_context_right >= 0 &&
        (uint32_t)(m->conv_context_left + m->conv_context_right + 1) == k_conv) {
        conv_pad_left = (uint32_t)m->conv_context_left;
    }
    int conv_ln = (m->flags & ROAR_PARAKEET_FLAG_CONV_NORM_LN) != 0u;

    /* 3. FastConformer blocks */
    float attn_scale = 1.0f / ROAR_SP_SQRTF((float)hd);
    for (uint32_t il = 0u; il < m->enc_n_layers; il++) {
        const RoarParakeetEncLayerDesc *b = &m->layers[il];

        /* 3a. Macaron FF1: x += 0.5 * lin2(SiLU(lin1(LN(x)))) */
        roar_pk_layer_norm_rows_f32(
            s.x, roar_pk_vec_ptr(m, &b->norm_ff1_w), roar_pk_vec_ptr(m, &b->norm_ff1_b),
            eps, t_enc, d, s.h);
        roar_pk_linear_f32(m, &b->ff1_lin1_w, &b->ff1_lin1_b, s.h, t_enc, s.ff_mid, allow_hmx, use_udma);
        roar_pk_silu_inplace_f32(s.ff_mid, t_enc * d_ff);
        roar_pk_linear_f32(m, &b->ff1_lin2_w, &b->ff1_lin2_b, s.ff_mid, t_enc, s.ff_out, allow_hmx, use_udma);
        roar_add_scaled_inplace_f32(s.x, s.ff_out, 0.5f, t_enc * d);

        /* 3b. RelPosMHSA */
        roar_pk_layer_norm_rows_f32(
            s.x, roar_pk_vec_ptr(m, &b->norm_attn_w), roar_pk_vec_ptr(m, &b->norm_attn_b),
            eps, t_enc, d, s.h);
        roar_pk_linear_f32(m, &b->attn_q_w, &b->attn_q_b, s.h, t_enc, s.q, allow_hmx, use_udma);
        roar_pk_linear_f32(m, &b->attn_k_w, &b->attn_k_b, s.h, t_enc, s.k, allow_hmx, use_udma);
        roar_pk_linear_f32(m, &b->attn_v_w, &b->attn_v_b, s.h, t_enc, s.v, allow_hmx, use_udma);
        roar_pk_linear_f32(m, &b->attn_pos_w, NULL, s.pos_emb, pos_len, s.p_proj, allow_hmx, use_udma);

        roar_pk_attn_arg_t aa;
        aa.q = s.q;
        aa.k = s.k;
        aa.v = s.v;
        aa.p = s.p_proj;
        aa.pos_u = roar_pk_vec_ptr(m, &b->pos_bias_u);
        aa.pos_v = roar_pk_vec_ptr(m, &b->pos_bias_v);
        aa.out = s.attn_out;
        aa.t_enc = t_enc;
        aa.t_valid = t_valid;
        aa.n_heads = nh;
        aa.head_dim = hd;
        aa.d_model = d;
        aa.w_left = w_left;
        aa.w_right = w_right;
        aa.p_base = zero_idx;
        aa.is_local = is_local;
        aa.scale = attn_scale;
        roar_parallel_for(nh * t_enc, roar_pk_attn_worker, &aa);

        roar_pk_linear_f32(m, &b->attn_out_w, &b->attn_out_b, s.attn_out, t_enc, s.ff_out, allow_hmx, use_udma);
        roar_add_scaled_inplace_f32(s.x, s.ff_out, 1.0f, t_enc * d);

        /* 3c. Conv module: LN -> PW1 -> GLU -> DW -> BN/LN -> SiLU -> PW2 -> residual */
        roar_pk_layer_norm_rows_f32(
            s.x, roar_pk_vec_ptr(m, &b->norm_conv_w), roar_pk_vec_ptr(m, &b->norm_conv_b),
            eps, t_enc, d, s.h);
        roar_pk_linear_f32(m, &b->conv_pw1_w, &b->conv_pw1_b, s.h, t_enc, s.conv_pw1, allow_hmx, use_udma);
        roar_glu_rows_f32(s.conv_pw1, t_enc, d, s.conv_glu);
        if (conv_ln) {
            roar_pk_dw_conv1d_ln_silu_f32(
                s.conv_glu,
                roar_pk_vec_ptr(m, &b->conv_dw_w),
                roar_pk_vec_ptr(m, &b->conv_dw_b),
                roar_pk_vec_ptr(m, &b->conv_norm_a),
                roar_pk_vec_ptr(m, &b->conv_norm_b),
                eps, t_enc, t_valid, d, k_conv, conv_pad_left, s.conv_dw);
        } else {
            roar_pk_dw_conv1d_bn_silu_f32(
                s.conv_glu,
                roar_pk_vec_ptr(m, &b->conv_dw_w),
                roar_pk_vec_ptr(m, &b->conv_dw_b),
                roar_pk_vec_ptr(m, &b->conv_norm_a),
                roar_pk_vec_ptr(m, &b->conv_norm_b),
                t_enc, t_valid, d, k_conv, conv_pad_left, s.conv_dw);
        }
        roar_pk_linear_f32(m, &b->conv_pw2_w, &b->conv_pw2_b, s.conv_dw, t_enc, s.ff_out, allow_hmx, use_udma);
        roar_add_scaled_inplace_f32(s.x, s.ff_out, 1.0f, t_enc * d);

        /* 3d. Macaron FF2: x += 0.5 * lin2(SiLU(lin1(LN(x)))) */
        roar_pk_layer_norm_rows_f32(
            s.x, roar_pk_vec_ptr(m, &b->norm_ff2_w), roar_pk_vec_ptr(m, &b->norm_ff2_b),
            eps, t_enc, d, s.h);
        roar_pk_linear_f32(m, &b->ff2_lin1_w, &b->ff2_lin1_b, s.h, t_enc, s.ff_mid, allow_hmx, use_udma);
        roar_pk_silu_inplace_f32(s.ff_mid, t_enc * d_ff);
        roar_pk_linear_f32(m, &b->ff2_lin2_w, &b->ff2_lin2_b, s.ff_mid, t_enc, s.ff_out, allow_hmx, use_udma);
        roar_add_scaled_inplace_f32(s.x, s.ff_out, 0.5f, t_enc * d);

        /* 3e. Block norm_out LayerNorm */
        roar_copy_f32(s.h, s.x, t_enc * d);
        roar_pk_layer_norm_rows_f32(
            s.h, roar_pk_vec_ptr(m, &b->norm_out_w), roar_pk_vec_ptr(m, &b->norm_out_b),
            eps, t_enc, d, s.x);

        roar_pk_maybe_dump_f32(in, out, s.x, t_enc * d);
    }

    uint64_t t2 = roar_qtimer_now();
    out->enc_us = roar_qtimer_us(t2 - t1);

    /* 4. Copy valid [t_valid, d_model] rows to enc_out */
    roar_copy_f32(enc_out, s.x, t_valid * d);
    roar_pk_maybe_dump_f32(in, out, enc_out, t_valid * d);

    out->t_full = t_enc;
    out->t_valid = t_valid;
    out->hmx_used = (uint32_t)allow_hmx;
    out->status = 0;
    return 0;
}

#endif /* ROAR_PARAKEET_ENC_INC */
