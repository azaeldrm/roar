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
        HVX_Vector v_sum0 = Q6_V_vzero();
        HVX_Vector v_sum1 = Q6_V_vzero();
        for (; i + 64u <= dim; i += 64u) {
            HVX_Vector vx0 = *(const HVX_UVector *)(const void *)(xr + i);
            HVX_Vector vx1 = *(const HVX_UVector *)(const void *)(xr + i + 32u);
            v_sum0 = Q6_Vqf32_vadd_Vqf32Vsf(v_sum0, vx0);
            v_sum1 = Q6_Vqf32_vadd_Vqf32Vsf(v_sum1, vx1);
        }
        for (; i + 32u <= dim; i += 32u) {
            HVX_Vector vx = *(const HVX_UVector *)(const void *)(xr + i);
            v_sum0 = Q6_Vqf32_vadd_Vqf32Vsf(v_sum0, vx);
        }
        if (i > 0u) sum = roar_hvx_hsum_qf32(Q6_Vqf32_vadd_Vqf32Vqf32(v_sum0, v_sum1));
#endif
        for (; i < dim; i++) sum += xr[i];
        float mean = sum * inv_dim;

        float var_sum = 0.0f;
        i = 0u;
#ifdef ROAR_HVX_HELPERS_DEFINED
        HVX_Vector v_mean = roar_hvx_vsplat_f32(mean);
        HVX_Vector v_var0 = Q6_V_vzero();
        HVX_Vector v_var1 = Q6_V_vzero();
        for (; i + 64u <= dim; i += 64u) {
            HVX_Vector vx0 = *(const HVX_UVector *)(const void *)(xr + i);
            HVX_Vector vx1 = *(const HVX_UVector *)(const void *)(xr + i + 32u);
            HVX_Vector vd0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vx0, v_mean));
            HVX_Vector vd1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vx1, v_mean));
            v_var0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_var0, Q6_Vqf32_vmpy_VsfVsf(vd0, vd0));
            v_var1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_var1, Q6_Vqf32_vmpy_VsfVsf(vd1, vd1));
        }
        for (; i + 32u <= dim; i += 32u) {
            HVX_Vector vx = *(const HVX_UVector *)(const void *)(xr + i);
            HVX_Vector vd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vx, v_mean));
            v_var0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_var0, Q6_Vqf32_vmpy_VsfVsf(vd, vd));
        }
        if (i > 0u) var_sum = roar_hvx_hsum_qf32(Q6_Vqf32_vadd_Vqf32Vqf32(v_var0, v_var1));
#endif
        for (; i < dim; i++) {
            float d = xr[i] - mean;
            var_sum += d * d;
        }
        float inv_std = 1.0f / ROAR_SP_SQRTF(var_sum * inv_dim + eps);

        i = 0u;
#ifdef ROAR_HVX_HELPERS_DEFINED
        HVX_Vector v_inv = roar_hvx_vsplat_f32(inv_std);
        for (; i + 64u <= dim; i += 64u) {
            HVX_Vector vx0 = *(const HVX_UVector *)(const void *)(xr + i);
            HVX_Vector vx1 = *(const HVX_UVector *)(const void *)(xr + i + 32u);
            HVX_Vector vg0 = *(const HVX_UVector *)(const void *)(g + i);
            HVX_Vector vg1 = *(const HVX_UVector *)(const void *)(g + i + 32u);
            HVX_Vector vb0 = *(const HVX_UVector *)(const void *)(b + i);
            HVX_Vector vb1 = *(const HVX_UVector *)(const void *)(b + i + 32u);
            HVX_Vector vn0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(
                Q6_Vqf32_vsub_VsfVsf(vx0, v_mean),
                Q6_Vqf32_vadd_VsfVsf(v_inv, Q6_V_vzero())));
            HVX_Vector vn1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(
                Q6_Vqf32_vsub_VsfVsf(vx1, v_mean),
                Q6_Vqf32_vadd_VsfVsf(v_inv, Q6_V_vzero())));
            *((HVX_UVector *)(void *)(orow + i)) =
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vn0, vg0), vb0));
            *((HVX_UVector *)(void *)(orow + i + 32u)) =
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vn1, vg1), vb1));
        }
        for (; i + 32u <= dim; i += 32u) {
            HVX_Vector vx = *(const HVX_UVector *)(const void *)(xr + i);
            HVX_Vector vg = *(const HVX_UVector *)(const void *)(g + i);
            HVX_Vector vb = *(const HVX_UVector *)(const void *)(b + i);
            HVX_Vector vd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vx, v_mean));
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
 * Multi-threaded 2-vector interleaved HVX SiLU, GLU & Scale
 * ============================================================================ */

#ifdef ROAR_HVX_HELPERS_DEFINED
static inline void roar_pk_hvx_sigmoid_sf_pair(
    HVX_Vector  v_x0,
    HVX_Vector  v_x1,
    HVX_Vector *v_out0,
    HVX_Vector *v_out1) {
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_one   = roar_hvx_vsplat_f32(1.0f);
    const HVX_Vector v_two   = roar_hvx_vsplat_f32(2.0f);
    const HVX_Vector v_magic = Q6_V_vsplat_R(0x7ef311c3);
    const HVX_Vector v_sgn   = Q6_V_vsplat_R((int32_t)0x80000000u);

    HVX_Vector v_e0, v_e1;
    roar_hvx_expf_le0_sf_pair(v_x0, v_x1, &v_e0, &v_e1);

    HVX_Vector v_d0     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_one, v_e0));
    HVX_Vector v_d1     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_one, v_e1));
    HVX_Vector v_y0     = Q6_Vw_vsub_VwVw(v_magic, v_d0);
    HVX_Vector v_y1     = Q6_Vw_vsub_VwVw(v_magic, v_d1);
    HVX_Vector v_neg_d0 = Q6_V_vor_VV(v_d0, v_sgn);
    HVX_Vector v_neg_d1 = Q6_V_vor_VV(v_d1, v_sgn);
    for (int it = 0; it < 3; it++) {
        HVX_Vector v_t0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(v_neg_d0, v_y0), v_two));
        HVX_Vector v_t1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(v_neg_d1, v_y1), v_two));
        v_y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_y0, v_t0));
        v_y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_y1, v_t1));
    }
    HVX_VectorPred q_neg0 = Q6_Q_vcmp_gt_VwVw(v_zero, v_x0);
    HVX_VectorPred q_neg1 = Q6_Q_vcmp_gt_VwVw(v_zero, v_x1);
    *v_out0 = Q6_V_vmux_QVV(q_neg0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_e0, v_y0)), v_y0);
    *v_out1 = Q6_V_vmux_QVV(q_neg1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_e1, v_y1)), v_y1);
}

static inline void roar_pk_hvx_silu_sf_pair(
    HVX_Vector  v_x0,
    HVX_Vector  v_x1,
    HVX_Vector *v_out0,
    HVX_Vector *v_out1) {
    HVX_Vector v_s0, v_s1;
    roar_pk_hvx_sigmoid_sf_pair(v_x0, v_x1, &v_s0, &v_s1);
    *v_out0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_x0, v_s0));
    *v_out1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_x1, v_s1));
}
#endif

typedef struct {
    float *x;
    uint32_t n;
} roar_pk_silu_arg_t;

static void roar_pk_silu_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_pk_silu_arg_t *a = (const roar_pk_silu_arg_t *)arg;
    uint32_t i0 = start * 512u;
    uint32_t i1 = end * 512u;
    if (i1 > a->n) i1 = a->n;
    float *x = a->x;
    uint32_t i = i0;
#ifdef ROAR_HVX_HELPERS_DEFINED
#ifdef ROAR_DSP_MATH_INC
    if (i0 + 512u < i1) {
        roar_l2fetch_1d(x + i0 + 512u, 2048u);
    }
#endif
    for (; i + 64u <= i1; i += 64u) {
        HVX_Vector vx0 = *(const HVX_UVector *)(const void *)(x + i);
        HVX_Vector vx1 = *(const HVX_UVector *)(const void *)(x + i + 32u);
        HVX_Vector vo0, vo1;
        roar_pk_hvx_silu_sf_pair(vx0, vx1, &vo0, &vo1);
        *((HVX_UVector *)(void *)(x + i))       = vo0;
        *((HVX_UVector *)(void *)(x + i + 32u)) = vo1;
    }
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
    uint32_t chunks = (n + 511u) / 512u;
    if (n >= 4096u && chunks >= 2u) {
        roar_parallel_for(chunks, roar_pk_silu_worker, &a);
    } else {
        roar_pk_silu_worker(0u, 1u, 0u, chunks, &a);
    }
}

typedef struct {
    const float *x;
    float *out;
    uint32_t dim;
} roar_pk_glu_arg_t;

static void roar_pk_glu_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_pk_glu_arg_t *a = (const roar_pk_glu_arg_t *)arg;
    uint32_t d = a->dim;
    for (uint32_t r = start; r < end; r++) {
#ifdef ROAR_DSP_MATH_INC
        if (r + 2u < end && d >= 256u) {
            roar_l2fetch_1d(a->x + (size_t)(r + 2u) * 2u * d, 2u * d * 4u);
        }
#endif
        const float *src = a->x + (size_t)r * 2u * d;
        const float *b = src + d;
        float *dst = a->out + (size_t)r * d;
        uint32_t c = 0u;
#ifdef ROAR_HVX_HELPERS_DEFINED
        for (; c + 64u <= d; c += 64u) {
            HVX_Vector va0 = *(const HVX_UVector *)(const void *)(src + c);
            HVX_Vector va1 = *(const HVX_UVector *)(const void *)(src + c + 32u);
            HVX_Vector vb0 = *(const HVX_UVector *)(const void *)(b + c);
            HVX_Vector vb1 = *(const HVX_UVector *)(const void *)(b + c + 32u);
            HVX_Vector vs0, vs1;
            roar_pk_hvx_sigmoid_sf_pair(vb0, vb1, &vs0, &vs1);
            *((HVX_UVector *)(void *)(dst + c))       = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(va0, vs0));
            *((HVX_UVector *)(void *)(dst + c + 32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(va1, vs1));
        }
        for (; c + 32u <= d; c += 32u) {
            HVX_Vector va = *(const HVX_UVector *)(const void *)(src + c);
            HVX_Vector vb = *(const HVX_UVector *)(const void *)(b + c);
            HVX_Vector vs = roar_hvx_sigmoid_sf(vb);
            *((HVX_UVector *)(void *)(dst + c)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(va, vs));
        }
#endif
        for (; c < d; c++) {
            dst[c] = src[c] * roar_sigmoid_f32(b[c]);
        }
    }
}

static ROAR_NOINLINE void roar_pk_glu_rows_f32(
    const float *x, uint32_t rows, uint32_t dim, float *out) {
    if (rows == 0u || dim == 0u) return;
    roar_pk_glu_arg_t a;
    a.x = x;
    a.out = out;
    a.dim = dim;
    if (rows >= 8u && (uint64_t)rows * dim >= 4096u) {
        roar_parallel_for(rows, roar_pk_glu_worker, &a);
    } else {
        roar_pk_glu_worker(0u, 1u, 0u, rows, &a);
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

typedef struct {
    float   *out;
    uint32_t d_model;
    uint32_t pos_len;
    uint32_t zero_index;
    float    inv_step;
} roar_pk_rel_pos_arg_t;

static void roar_pk_rel_pos_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_pk_rel_pos_arg_t *a = (const roar_pk_rel_pos_arg_t *)arg;
    uint32_t d_model = a->d_model;
    uint32_t pos_len = a->pos_len;
    uint32_t zero_index = a->zero_index;
    float inv_step = a->inv_step;
    float *out = a->out;

    for (uint32_t k = start; k < end; k++) {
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
    roar_pk_rel_pos_arg_t a;
    a.out = out;
    a.d_model = d_model;
    a.pos_len = pos_len;
    a.zero_index = zero_index;
    a.inv_step = -ln_10000 / (float)d_model;
    if (half >= 16u && pos_len >= 16u) {
        roar_parallel_for(half, roar_pk_rel_pos_worker, &a);
    } else {
        roar_pk_rel_pos_worker(0u, 1u, 0u, half, &a);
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

static void roar_pk_mel_t_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_stem_mel_t_arg_t *a = (const roar_stem_mel_t_arg_t *)arg;
    uint32_t n_mels = a->n_mels;
    uint32_t n_frames = a->n_mel_frames;
    uint32_t stride = a->mel_t_stride;
    for (uint32_t r = start; r < end; r++) {
        uint32_t ih = a->ih_lo + r;
        float *dst_r = a->mel_t + (size_t)r * stride;
        dst_r[0] = 0.0f;
        for (uint32_t iw = 0u; iw < n_mels; iw++) {
            dst_r[iw + 1u] = a->mel[(size_t)iw * n_frames + ih];
        }
        for (uint32_t iw = n_mels + 1u; iw < stride; iw++) {
            dst_r[iw] = 0.0f;
        }
    }
}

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

    /* Parakeet 110M DDR-backed HVX path: n_mels=80 -> f_out=40 (32-lane head + 8-lane tail). */
    if (a->mel_t && a->f_out == 40u && a->mel_t_stride >= 96u) {
        const HVX_Vector v_zero = Q6_V_vzero();
        float tail_tmp[32] __attribute__((aligned(128)));
        for (uint32_t oc = start; oc < end; oc++) {
            HVX_Vector v_bv = roar_hvx_vsplat_f32(a->conv0_b ? a->conv0_b[oc] : 0.0f);
            const float *w_oc = a->conv0_w + (size_t)oc * 9u;
            HVX_Vector vw[9];
            for (uint32_t k = 0u; k < 9u; k++) vw[k] = roar_hvx_vsplat_f32(w_oc[k]);
            float *o_base = a->out_nchw + (size_t)oc * hw_out;
            for (uint32_t lt = 0u; lt < t_len; lt++) {
                uint32_t gt = a->t_lo + lt;
                float *o_row = o_base + (size_t)lt * 40u;
                if (a->kestrel && gt >= a->t_valid) {
                    *((HVX_UVector *)(void *)o_row) = v_zero;
                    for (uint32_t ow = 32u; ow < 40u; ow++) o_row[ow] = 0.0f;
                    continue;
                }
                int32_t ih0 = (int32_t)gt * 2 - 1;
                HVX_Vector acc0 = Q6_Vqf32_vadd_VsfVsf(v_bv, v_zero);
                HVX_Vector acc1 = Q6_Vqf32_vadd_VsfVsf(v_bv, v_zero);
                for (uint32_t ky = 0u; ky < 3u; ky++) {
                    int32_t ih = ih0 + (int32_t)ky;
                    if (ih < 0 || ih >= h_in) continue;
                    const float *mr = a->mel_t + (size_t)((uint32_t)ih - a->mel_ih0) * a->mel_t_stride;
                    HVX_Vector m0 = *(const HVX_UVector *)(const void *)(mr +  0u);
                    HVX_Vector m1 = *(const HVX_UVector *)(const void *)(mr + 32u);
                    HVX_VectorPair d01 = Q6_W_vdeal_VVR(m1, m0, -4);
                    HVX_Vector m2 = *(const HVX_UVector *)(const void *)(mr +  2u);
                    HVX_Vector m3 = *(const HVX_UVector *)(const void *)(mr + 34u);
                    HVX_VectorPair d23 = Q6_W_vdeal_VVR(m3, m2, -4);
                    acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(d01), vw[ky * 3u + 0u]));
                    acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(d01), vw[ky * 3u + 1u]));
                    acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(d23), vw[ky * 3u + 2u]));

                    HVX_Vector mt = *(const HVX_UVector *)(const void *)(mr + 64u);
                    HVX_VectorPair dt = Q6_W_vdeal_VVR(v_zero, mt, -4);
                    HVX_Vector v_kx0 = Q6_V_lo_W(dt);
                    HVX_Vector v_kx1 = Q6_V_hi_W(dt);
                    HVX_Vector v_kx2 = Q6_V_valign_VVR(v_zero, v_kx0, 4);
                    acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(v_kx0, vw[ky * 3u + 0u]));
                    acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(v_kx1, vw[ky * 3u + 1u]));
                    acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(v_kx2, vw[ky * 3u + 2u]));
                }
                *((HVX_UVector *)(void *)o_row) = roar_pk_hvx_relu_sf(Q6_Vsf_equals_Vqf32(acc0));
                *((HVX_Vector *)(void *)tail_tmp) = roar_pk_hvx_relu_sf(Q6_Vsf_equals_Vqf32(acc1));
                roar_copy_f32(o_row + 32u, tail_tmp, 8u);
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
    /* Parakeet 110M DDR-backed HVX fast paths: 40->20 and 20->10.
     * Note: roar_parakeet_stem_f32 uses DDR ping-pong whenever f_dim != 64->32->16,
     * so writing <32-float tails from an aligned stack tmp[32] to DDR is safe. */
    if (a->f_in == 40u && a->f_out == 20u) {
        const HVX_Vector v_zero = Q6_V_vzero();
        float tmp[32] __attribute__((aligned(128)));
        for (uint32_t c = start; c < end; c++) {
            HVX_Vector v_bv = roar_hvx_vsplat_f32(a->dw_b ? a->dw_b[c] : 0.0f);
            const float *w_c = a->dw_w + (size_t)c * 9u;
            HVX_Vector vw[9];
            for (uint32_t k = 0u; k < 9u; k++) vw[k] = roar_hvx_vsplat_f32(w_c[k]);
            const float *i_base = a->in_nchw + (size_t)c * hw_in;
            float *o_base = a->out_nchw + (size_t)c * hw_out;
            for (uint32_t lt = 0u; lt < a->out_len; lt++) {
                uint32_t gt = a->out_lo + lt;
                float *o_row = o_base + (size_t)lt * 20u;
                if (a->do_mask && gt >= a->t_valid_out) {
                    roar_zero_f32(o_row, 20u);
                    continue;
                }
                int32_t ih0 = (int32_t)gt * 2 - 1;
                HVX_Vector acc = Q6_Vqf32_vadd_VsfVsf(v_bv, v_zero);
                for (uint32_t ky = 0u; ky < 3u; ky++) {
                    int32_t gih = ih0 + (int32_t)ky;
                    if (gih < 0 || gih >= t_full_in) continue;
                    uint32_t lih = (uint32_t)gih - a->in_lo;
                    const float *i_row = i_base + (size_t)lih * 40u;
                    HVX_Vector m0 = *(const HVX_UVector *)(const void *)(i_row + 0u);
                    HVX_Vector m1 = *(const HVX_UVector *)(const void *)(i_row + 8u);
                    HVX_Vector m_hi = Q6_V_valign_VVR(v_zero, m1, 96);
                    HVX_VectorPair d01 = Q6_W_vdeal_VVR(m_hi, m0, -4);
                    HVX_Vector v_kx1 = Q6_V_lo_W(d01);
                    HVX_Vector v_kx2 = Q6_V_hi_W(d01);
                    HVX_Vector v_kx0 = Q6_V_vlalign_VVR(v_kx2, v_zero, 4);
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(v_kx0, vw[ky * 3u + 0u]));
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(v_kx1, vw[ky * 3u + 1u]));
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(v_kx2, vw[ky * 3u + 2u]));
                }
                *((HVX_Vector *)(void *)tmp) = Q6_Vsf_equals_Vqf32(acc);
                roar_copy_f32(o_row, tmp, 20u);
            }
        }
        return;
    }

    if (a->f_in == 20u && a->f_out == 10u) {
        const HVX_Vector v_zero = Q6_V_vzero();
        float in_tmp[32] __attribute__((aligned(128)));
        float tmp[32] __attribute__((aligned(128)));
        roar_zero_f32(in_tmp, 32u);
        for (uint32_t c = start; c < end; c++) {
            HVX_Vector v_bv = roar_hvx_vsplat_f32(a->dw_b ? a->dw_b[c] : 0.0f);
            const float *w_c = a->dw_w + (size_t)c * 9u;
            HVX_Vector vw[9];
            for (uint32_t k = 0u; k < 9u; k++) vw[k] = roar_hvx_vsplat_f32(w_c[k]);
            const float *i_base = a->in_nchw + (size_t)c * hw_in;
            float *o_base = a->out_nchw + (size_t)c * hw_out;
            for (uint32_t lt = 0u; lt < a->out_len; lt++) {
                uint32_t gt = a->out_lo + lt;
                float *o_row = o_base + (size_t)lt * 10u;
                if (a->do_mask && gt >= a->t_valid_out) {
                    roar_zero_f32(o_row, 10u);
                    continue;
                }
                int32_t ih0 = (int32_t)gt * 2 - 1;
                HVX_Vector acc = Q6_Vqf32_vadd_VsfVsf(v_bv, v_zero);
                for (uint32_t ky = 0u; ky < 3u; ky++) {
                    int32_t gih = ih0 + (int32_t)ky;
                    if (gih < 0 || gih >= t_full_in) continue;
                    uint32_t lih = (uint32_t)gih - a->in_lo;
                    const float *i_row = i_base + (size_t)lih * 20u;
                    roar_copy_f32(in_tmp, i_row, 20u);
                    HVX_Vector m0 = *(const HVX_Vector *)(const void *)in_tmp;
                    HVX_VectorPair d = Q6_W_vdeal_VVR(v_zero, m0, -4);
                    HVX_Vector v_kx1 = Q6_V_lo_W(d);
                    HVX_Vector v_kx2 = Q6_V_hi_W(d);
                    HVX_Vector v_kx0 = Q6_V_vlalign_VVR(v_kx2, v_zero, 4);
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(v_kx0, vw[ky * 3u + 0u]));
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(v_kx1, vw[ky * 3u + 1u]));
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(v_kx2, vw[ky * 3u + 2u]));
                }
                *((HVX_Vector *)(void *)tmp) = Q6_Vsf_equals_Vqf32(acc);
                roar_copy_f32(o_row, tmp, 10u);
            }
        }
        return;
    }
#endif

    /* DDR-backed general fallback. */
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

/* ============================================================================
 * FP16 HMX Stem Pointwise Conv (256x256, zero-transpose via Y = W @ X)
 *   A (act_tiles) = W[256, 256] pre-packed ONCE per encode (8x8 = 128 KiB each)
 *   B (wgt_tiles) = X = in_nchw[256, hw] packed contiguously (ZERO vscatter!)
 *   O (out_tiles) = Y = out_nchw[256, hw] unpacked contiguously (ZERO transpose!)
 * ============================================================================ */

#define ROAR_PK_PW_HMX_SC      256u
#define ROAR_PK_PW_HMX_NM      8u
#define ROAR_PK_PW_HMX_NK      8u
#define ROAR_PK_PW_HMX_RESERVE (1024u * 1024u) /* 1 MiB at VTCM_HMX_POOL + 0 */
#define ROAR_PK_PW_HMX_W0_OFF  4096u
#define ROAR_PK_PW_HMX_W1_OFF  (4096u + 64u * ROAR_HMX_TILE_BYTES)
#define ROAR_PK_PW_HMX_X_OFF   (264u * 1024u)
#define ROAR_PK_PW_HMX_MAX_NT  23u
#define ROAR_PK_PW_HMX_O_OFF   (ROAR_PK_PW_HMX_X_OFF + ROAR_PK_PW_HMX_MAX_NT * ROAR_PK_PW_HMX_NK * ROAR_HMX_TILE_BYTES)

_Static_assert((ROAR_PK_PW_HMX_W0_OFF % 4096u) == 0u, "PW HMX W0 4K align");
_Static_assert((ROAR_PK_PW_HMX_W1_OFF % 4096u) == 0u, "PW HMX W1 4K align");
_Static_assert((ROAR_PK_PW_HMX_X_OFF  % 4096u) == 0u, "PW HMX X 4K align");
_Static_assert((ROAR_PK_PW_HMX_O_OFF  % 4096u) == 0u, "PW HMX O 4K align");
_Static_assert(ROAR_PK_PW_HMX_O_OFF + ROAR_PK_PW_HMX_MAX_NT * ROAR_PK_PW_HMX_NM * ROAR_HMX_TILE_BYTES <= ROAR_PK_PW_HMX_RESERVE,
               "PW HMX reserve overflow");

static float g_pk_pw_sw[2][ROAR_PK_PW_HMX_SC]     __attribute__((aligned(64)));
static float g_pk_pw_inv_sw[2][ROAR_PK_PW_HMX_SC] __attribute__((aligned(64)));
static float g_pk_pw_sx[1024]                     __attribute__((aligned(64)));
static float g_pk_pw_inv_sx[1024]                 __attribute__((aligned(64)));

#ifdef ROAR_HVX_HELPERS_DEFINED
static inline void roar_pk_ensure_f16_bias(void *bias_tile) {
    HVX_Vector *bv = (HVX_Vector *)bias_tile;
    bv[0] = Q6_V_vsplat_R(0x3c00);
    for (uint32_t i = 1u; i < 16u; i++) {
        bv[i] = Q6_V_vzero();
    }
    roar_hmx_scatter_sync(bias_tile);
}

static inline HVX_Vector roar_pk_pw_load_x32(
    const float *row, uint32_t p0, uint32_t valid_hw, int io_is_vtcm, HVX_Vector v_zero) {
    if (p0 >= valid_hw) return v_zero;
    uint32_t rem = valid_hw - p0;
    if (rem >= 32u) {
        return *(const HVX_UVector *)(const void *)(row + p0);
    }
    if (io_is_vtcm) {
        /* Caller guarantees (hw & 31u) == 0u whenever io_is_vtcm != 0. */
        HVX_Vector v = *(const HVX_UVector *)(const void *)(row + p0);
        return Q6_V_vmux_QVV(Q6_Q_vsetq_R((int32_t)(rem * 4u)), v, v_zero);
    }
    float tmp[32] __attribute__((aligned(128)));
    roar_zero_f32(tmp, 32u);
    roar_copy_f32(tmp, row + p0, rem);
    return *(const HVX_Vector *)(const void *)tmp;
}

typedef struct {
    const float *in_nchw;
    float       *out_nchw;
    const float *pw_b;
    const float *sw;
    float       *sx;
    float       *inv_sx;
    uint16_t    *x_tiles;
    uint16_t    *o_tiles;
    uint32_t     hw;
    uint32_t     valid_hw;
    uint32_t     nt0;
    uint32_t     nn_chunk;
    int          io_is_vtcm;
} roar_pk_pw_hmx_job_t;

static void roar_pk_pw_hmx_scale_x_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_pk_pw_hmx_job_t *j = (const roar_pk_pw_hmx_job_t *)arg;
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_absmask = Q6_V_vsplat_R(0x7fffffff);
    uint32_t max_bits[32] __attribute__((aligned(128)));
    uint32_t hw = j->hw;
    uint32_t valid_hw = j->valid_hw;

    for (uint32_t nt_l = start; nt_l < end; nt_l++) {
        uint32_t p0 = (j->nt0 + nt_l) * 32u;
        uint32_t rem = (p0 < valid_hw) ? (valid_hw - p0) : 0u;
        if (rem > 32u) rem = 32u;
        if (rem == 0u) {
            roar_zero_f32(j->sx + nt_l * 32u, 32u);
            roar_zero_f32(j->inv_sx + nt_l * 32u, 32u);
            continue;
        }
        HVX_Vector v_max = v_zero;
        for (uint32_t ic = 0u; ic < ROAR_PK_PW_HMX_SC; ic++) {
            HVX_Vector vx = roar_pk_pw_load_x32(
                j->in_nchw + (size_t)ic * hw, p0, valid_hw, j->io_is_vtcm, v_zero);
            v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vand_VV(vx, v_absmask));
        }
        *((HVX_Vector *)(void *)max_bits) = v_max;
        for (uint32_t l = 0u; l < rem; l++) {
            float amax;
            uint32_t b = max_bits[l];
            __builtin_memcpy(&amax, &b, sizeof(amax));
            roar_pow2_scale_for_max(amax, &j->sx[nt_l * 32u + l], &j->inv_sx[nt_l * 32u + l]);
        }
        for (uint32_t l = rem; l < 32u; l++) {
            j->sx[nt_l * 32u + l] = 0.0f;
            j->inv_sx[nt_l * 32u + l] = 0.0f;
        }
    }
}

static void roar_pk_pw_hmx_pack_x_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_pk_pw_hmx_job_t *j = (const roar_pk_pw_hmx_job_t *)arg;
    const HVX_Vector v_zero = Q6_V_vzero();
    uint32_t hw = j->hw;
    uint32_t valid_hw = j->valid_hw;
    const uint32_t nk = ROAR_PK_PW_HMX_NK;

    for (uint32_t pair = start; pair < end; pair++) {
        uint32_t nt_l = pair * 2u;
        uint32_t p0 = (j->nt0 + nt_l) * 32u;
        int has_t1 = (nt_l + 1u < j->nn_chunk);
        uint32_t p1 = p0 + 32u;
        HVX_Vector v_inv0 = *(const HVX_UVector *)(const void *)(j->inv_sx + nt_l * 32u);
        HVX_Vector v_inv1 = has_t1 ? *(const HVX_UVector *)(const void *)(j->inv_sx + (nt_l + 1u) * 32u) : v_zero;
        uint16_t *wgt0_base = j->x_tiles + (size_t)nt_l * nk * ROAR_HMX_TILE_ELMS;
        uint16_t *wgt1_base = has_t1 ? (wgt0_base + (size_t)nk * ROAR_HMX_TILE_ELMS) : NULL;

        if (has_t1 && p1 + 32u <= valid_hw) {
            for (uint32_t kt = 0u; kt < nk; kt++) {
                uint32_t k_base = kt * 32u;
                HVX_Vector *dst0 = (HVX_Vector *)(void *)(wgt0_base + (size_t)kt * ROAR_HMX_TILE_ELMS);
                HVX_Vector *dst1 = (HVX_Vector *)(void *)(wgt1_base + (size_t)kt * ROAR_HMX_TILE_ELMS);
                for (uint32_t r = 0u; r < 16u; r++) {
                    const float *r0 = j->in_nchw + (size_t)(k_base + 2u * r) * hw + p0;
                    const float *r1 = r0 + hw;
                    HVX_Vector x0_a = *(const HVX_UVector *)(const void *)(r0 +  0u);
                    HVX_Vector x0_b = *(const HVX_UVector *)(const void *)(r0 + 32u);
                    HVX_Vector x1_a = *(const HVX_UVector *)(const void *)(r1 +  0u);
                    HVX_Vector x1_b = *(const HVX_UVector *)(const void *)(r1 + 32u);
                    HVX_Vector v0_hf = roar_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(x0_a, v_inv0),
                        Q6_Vqf32_vmpy_VsfVsf(x0_b, v_inv1));
                    HVX_Vector v1_hf = roar_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(x1_a, v_inv0),
                        Q6_Vqf32_vmpy_VsfVsf(x1_b, v_inv1));
                    HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
                    dst0[r] = Q6_V_lo_W(vp);
                    dst1[r] = Q6_V_hi_W(vp);
                }
            }
        } else {
            for (uint32_t kt = 0u; kt < nk; kt++) {
                uint32_t k_base = kt * 32u;
                HVX_Vector *dst0 = (HVX_Vector *)(void *)(wgt0_base + (size_t)kt * ROAR_HMX_TILE_ELMS);
                HVX_Vector *dst1 = has_t1 ? (HVX_Vector *)(void *)(wgt1_base + (size_t)kt * ROAR_HMX_TILE_ELMS) : NULL;
                for (uint32_t r = 0u; r < 16u; r++) {
                    const float *r0 = j->in_nchw + (size_t)(k_base + 2u * r) * hw;
                    const float *r1 = r0 + hw;
                    HVX_Vector x0_a = roar_pk_pw_load_x32(r0, p0, valid_hw, j->io_is_vtcm, v_zero);
                    HVX_Vector x1_a = roar_pk_pw_load_x32(r1, p0, valid_hw, j->io_is_vtcm, v_zero);
                    HVX_Vector x0_b = has_t1 ? roar_pk_pw_load_x32(r0, p1, valid_hw, j->io_is_vtcm, v_zero) : v_zero;
                    HVX_Vector x1_b = has_t1 ? roar_pk_pw_load_x32(r1, p1, valid_hw, j->io_is_vtcm, v_zero) : v_zero;
                    HVX_Vector v0_hf = roar_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(x0_a, v_inv0),
                        Q6_Vqf32_vmpy_VsfVsf(x0_b, v_inv1));
                    HVX_Vector v1_hf = roar_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(x1_a, v_inv0),
                        Q6_Vqf32_vmpy_VsfVsf(x1_b, v_inv1));
                    HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
                    dst0[r] = Q6_V_lo_W(vp);
                    if (dst1) dst1[r] = Q6_V_hi_W(vp);
                }
            }
        }
    }
}

static void roar_pk_pw_hmx_unpack_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_pk_pw_hmx_job_t *j = (const roar_pk_pw_hmx_job_t *)arg;
    const HVX_Vector v_zero = Q6_V_vzero();
    uint32_t hw = j->hw;
    uint32_t valid_hw = j->valid_hw;
    uint32_t nn_chunk = j->nn_chunk;
    float tmp0[32] __attribute__((aligned(128)));
    float tmp1[32] __attribute__((aligned(128)));

    for (uint32_t mt = start; mt < end; mt++) {
        uint32_t oc0 = mt * 32u;
        const float *sw_mt = j->sw + oc0;
        const float *b_mt = j->pw_b ? (j->pw_b + oc0) : NULL;
        for (uint32_t nt_l = 0u; nt_l < nn_chunk; nt_l++) {
            uint32_t p0 = (j->nt0 + nt_l) * 32u;
            if (p0 >= hw) break;
            const HVX_Vector *tile_vecs = (const HVX_Vector *)(const void *)(
                j->o_tiles + ((size_t)mt * nn_chunk + nt_l) * ROAR_HMX_TILE_ELMS);
            HVX_Vector v_sx = *(const HVX_UVector *)(const void *)(j->sx + nt_l * 32u);

            if (p0 + 32u <= valid_hw) {
                for (uint32_t r = 0u; r < 16u; r++) {
                    HVX_VectorPair pf = roar_hvx_f16_to_f32_pair(Q6_Vh_vdeal_Vh(tile_vecs[r]));
                    uint32_t c0 = oc0 + 2u * r;
                    uint32_t c1 = c0 + 1u;
                    HVX_Vector v_s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sx, roar_hvx_vsplat_f32(sw_mt[2u * r])));
                    HVX_Vector v_s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sx, roar_hvx_vsplat_f32(sw_mt[2u * r + 1u])));
                    HVX_Vector y0 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(pf), v_s0);
                    HVX_Vector y1 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(pf), v_s1);
                    if (b_mt) {
                        y0 = Q6_Vqf32_vadd_Vqf32Vsf(y0, roar_hvx_vsplat_f32(b_mt[2u * r]));
                        y1 = Q6_Vqf32_vadd_Vqf32Vsf(y1, roar_hvx_vsplat_f32(b_mt[2u * r + 1u]));
                    }
                    *((HVX_UVector *)(void *)(j->out_nchw + (size_t)c0 * hw + p0)) = roar_pk_hvx_relu_sf(Q6_Vsf_equals_Vqf32(y0));
                    *((HVX_UVector *)(void *)(j->out_nchw + (size_t)c1 * hw + p0)) = roar_pk_hvx_relu_sf(Q6_Vsf_equals_Vqf32(y1));
                }
            } else if (j->io_is_vtcm) {
                /* Caller guarantees (hw & 31u) == 0u for VTCM out_nchw, so p0 + 32 <= hw. */
                if (p0 >= valid_hw) {
                    for (uint32_t c = oc0; c < oc0 + 32u; c++) {
                        *((HVX_UVector *)(void *)(j->out_nchw + (size_t)c * hw + p0)) = v_zero;
                    }
                } else {
                    HVX_VectorPred q_v = Q6_Q_vsetq_R((int32_t)((valid_hw - p0) * 4u));
                    for (uint32_t r = 0u; r < 16u; r++) {
                        HVX_VectorPair pf = roar_hvx_f16_to_f32_pair(Q6_Vh_vdeal_Vh(tile_vecs[r]));
                        uint32_t c0 = oc0 + 2u * r;
                        uint32_t c1 = c0 + 1u;
                        HVX_Vector v_s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sx, roar_hvx_vsplat_f32(sw_mt[2u * r])));
                        HVX_Vector v_s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sx, roar_hvx_vsplat_f32(sw_mt[2u * r + 1u])));
                        HVX_Vector y0 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(pf), v_s0);
                        HVX_Vector y1 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(pf), v_s1);
                        if (b_mt) {
                            y0 = Q6_Vqf32_vadd_Vqf32Vsf(y0, roar_hvx_vsplat_f32(b_mt[2u * r]));
                            y1 = Q6_Vqf32_vadd_Vqf32Vsf(y1, roar_hvx_vsplat_f32(b_mt[2u * r + 1u]));
                        }
                        *((HVX_UVector *)(void *)(j->out_nchw + (size_t)c0 * hw + p0)) =
                            Q6_V_vmux_QVV(q_v, roar_pk_hvx_relu_sf(Q6_Vsf_equals_Vqf32(y0)), v_zero);
                        *((HVX_UVector *)(void *)(j->out_nchw + (size_t)c1 * hw + p0)) =
                            Q6_V_vmux_QVV(q_v, roar_pk_hvx_relu_sf(Q6_Vsf_equals_Vqf32(y1)), v_zero);
                    }
                }
            } else {
                uint32_t out_rem = hw - p0;
                if (out_rem > 32u) out_rem = 32u;
                uint32_t val_rem = (p0 < valid_hw) ? (valid_hw - p0) : 0u;
                if (val_rem > out_rem) val_rem = out_rem;
                for (uint32_t r = 0u; r < 16u; r++) {
                    uint32_t c0 = oc0 + 2u * r;
                    uint32_t c1 = c0 + 1u;
                    float *o0 = j->out_nchw + (size_t)c0 * hw + p0;
                    float *o1 = j->out_nchw + (size_t)c1 * hw + p0;
                    if (val_rem > 0u) {
                        HVX_VectorPair pf = roar_hvx_f16_to_f32_pair(Q6_Vh_vdeal_Vh(tile_vecs[r]));
                        HVX_Vector v_s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sx, roar_hvx_vsplat_f32(sw_mt[2u * r])));
                        HVX_Vector v_s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sx, roar_hvx_vsplat_f32(sw_mt[2u * r + 1u])));
                        HVX_Vector y0 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(pf), v_s0);
                        HVX_Vector y1 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(pf), v_s1);
                        if (b_mt) {
                            y0 = Q6_Vqf32_vadd_Vqf32Vsf(y0, roar_hvx_vsplat_f32(b_mt[2u * r]));
                            y1 = Q6_Vqf32_vadd_Vqf32Vsf(y1, roar_hvx_vsplat_f32(b_mt[2u * r + 1u]));
                        }
                        *((HVX_Vector *)(void *)tmp0) = roar_pk_hvx_relu_sf(Q6_Vsf_equals_Vqf32(y0));
                        *((HVX_Vector *)(void *)tmp1) = roar_pk_hvx_relu_sf(Q6_Vsf_equals_Vqf32(y1));
                        roar_copy_f32(o0, tmp0, val_rem);
                        roar_copy_f32(o1, tmp1, val_rem);
                    }
                    if (val_rem < out_rem) {
                        roar_zero_f32(o0 + val_rem, out_rem - val_rem);
                        roar_zero_f32(o1 + val_rem, out_rem - val_rem);
                    }
                }
            }
        }
    }
}

static ROAR_NOINLINE void roar_pk_pw_hmx_run(
    const void  *bias_tile,
    const uint16_t *w_tiles,
    const float *sw,
    const float *pw_b,
    const float *in_nchw,
    float       *out_nchw,
    uint16_t    *x_tiles,
    uint16_t    *o_tiles,
    uint32_t     t_lo,
    uint32_t     t_len,
    uint32_t     t_valid_out,
    uint32_t     f_dim,
    int          do_mask,
    int          io_is_vtcm) {
    uint32_t hw = t_len * f_dim;
    if (hw == 0u) return;
    uint32_t valid_hw = hw;
    if (do_mask) {
        uint32_t vr = (t_lo < t_valid_out) ? (t_valid_out - t_lo) : 0u;
        if (vr > t_len) vr = t_len;
        valid_hw = vr * f_dim;
    }
    uint32_t nn_total = (hw + 31u) >> 5;
    uint32_t nn_valid = (valid_hw + 31u) >> 5;

    for (uint32_t nt0 = 0u; nt0 < nn_total; nt0 += ROAR_PK_PW_HMX_MAX_NT) {
        uint32_t nn_chunk = nn_total - nt0;
        if (nn_chunk > ROAR_PK_PW_HMX_MAX_NT) nn_chunk = ROAR_PK_PW_HMX_MAX_NT;

        roar_pk_pw_hmx_job_t j;
        j.in_nchw = in_nchw;
        j.out_nchw = out_nchw;
        j.pw_b = pw_b;
        j.sw = sw;
        j.sx = g_pk_pw_sx;
        j.inv_sx = g_pk_pw_inv_sx;
        j.x_tiles = x_tiles;
        j.o_tiles = o_tiles;
        j.hw = hw;
        j.valid_hw = valid_hw;
        j.nt0 = nt0;
        j.nn_chunk = nn_chunk;
        j.io_is_vtcm = io_is_vtcm;

        if (nt0 < nn_valid) {
            uint32_t valid_nt = nn_valid - nt0;
            if (valid_nt > nn_chunk) valid_nt = nn_chunk;

            if (valid_nt >= 2u) {
                roar_parallel_for(valid_nt, roar_pk_pw_hmx_scale_x_worker, &j);
            } else {
                roar_pk_pw_hmx_scale_x_worker(0u, 1u, 0u, valid_nt, &j);
            }

            uint32_t n_pairs = (valid_nt + 1u) >> 1;
            if (n_pairs >= 2u) {
                roar_parallel_for(n_pairs, roar_pk_pw_hmx_pack_x_worker, &j);
            } else {
                roar_pk_pw_hmx_pack_x_worker(0u, 1u, 0u, n_pairs, &j);
            }

            /* HMX matmul strictly on Thread 0 (owner of hmx_lock); batch all tiles with one wait. */
            uint16_t *last_out = NULL;
            for (uint32_t mt = 0u; mt < ROAR_PK_PW_HMX_NM; mt++) {
                const uint16_t *act_mt = w_tiles + (size_t)mt * ROAR_PK_PW_HMX_NK * ROAR_HMX_TILE_ELMS;
                for (uint32_t nt_l = 0u; nt_l < valid_nt; nt_l++) {
                    const uint16_t *wgt_nt = x_tiles + (size_t)nt_l * ROAR_PK_PW_HMX_NK * ROAR_HMX_TILE_ELMS;
                    uint16_t *out_mn = o_tiles + ((size_t)mt * nn_chunk + nt_l) * ROAR_HMX_TILE_ELMS;
                    roar_hmx_matmul_tile_f16_nowait(bias_tile, act_mt, wgt_nt, out_mn, ROAR_PK_PW_HMX_NK);
                    last_out = out_mn;
                }
            }
            if (last_out) {
                roar_hmx_wait_tile(last_out);
            }
        }

        roar_parallel_for(ROAR_PK_PW_HMX_NM, roar_pk_pw_hmx_unpack_worker, &j);
    }
}

#endif /* ROAR_HVX_HELPERS_DEFINED */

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

    /* Check if FP16 HMX pointwise conv (conv3/conv6, 256x256) can use the first 1 MiB of VTCM_HMX_POOL. */
    int use_hmx_pw = 0;
    uint8_t *hmx_pool = NULL;
    void *pw_bias_tile = NULL;
    uint16_t *pw_w_tiles[2] = { NULL, NULL };
    uint16_t *pw_x_tiles = NULL;
    uint16_t *pw_o_tiles = NULL;
#ifdef ROAR_HVX_HELPERS_DEFINED
    if (allow_hmx && roar_hmx_is_ready() && sc == ROAR_PK_PW_HMX_SC) {
        uint32_t vtcm_total = roar_vtcm_bytes();
        if (vtcm_total >= VTCM_HMX_POOL_OFF + ROAR_PK_PW_HMX_RESERVE) {
            hmx_pool = roar_vtcm_ptr(VTCM_HMX_POOL_OFF);
            if (hmx_pool) {
                pw_bias_tile = hmx_pool;
                pw_w_tiles[0] = (uint16_t *)(void *)(hmx_pool + ROAR_PK_PW_HMX_W0_OFF);
                pw_w_tiles[1] = (uint16_t *)(void *)(hmx_pool + ROAR_PK_PW_HMX_W1_OFF);
                pw_x_tiles = (uint16_t *)(void *)(hmx_pool + ROAR_PK_PW_HMX_X_OFF);
                pw_o_tiles = (uint16_t *)(void *)(hmx_pool + ROAR_PK_PW_HMX_O_OFF);
                use_hmx_pw = 1;
            }
        }
    }
#endif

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
        uint32_t stem_off = ROAR_HMX_POOL_OFFSET + (use_hmx_pw ? ROAR_PK_PW_HMX_RESERVE : 4096u);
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

#ifdef ROAR_HVX_HELPERS_DEFINED
    if (use_hmx_pw) {
        roar_pk_ensure_f16_bias(pw_bias_tile);
        for (uint32_t i = 0u; i < 2u; i++) {
            roar_hmx_compute_act_scales(
                pw_ws[i], ROAR_PK_PW_HMX_SC, ROAR_PK_PW_HMX_SC,
                g_pk_pw_sw[i], g_pk_pw_inv_sw[i]);
            roar_hmx_pack_act_f32_to_tiles(
                pw_ws[i], ROAR_PK_PW_HMX_SC, ROAR_PK_PW_HMX_SC, ROAR_PK_PW_HMX_SC,
                0u, ROAR_PK_PW_HMX_SC, pw_w_tiles[i], g_pk_pw_inv_sw[i]);
        }
    }
#endif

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
        uint32_t mel_ih0 = 0u;
        uint32_t mel_t_stride = ((f_dim[0] & 31u) == 0u)
                                    ? (m->n_mels + 4u)
                                    : (uint32_t)ROAR_ALIGN_UP(m->n_mels + 4u, 32u);
        if (((f_dim[0] & 31u) == 0u || f_dim[0] == 40u) && hi[0] > lo[0]) {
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
                    roar_parallel_for(mlen, roar_pk_mel_t_worker, &mta);
                } else {
                    roar_pk_mel_t_worker(0u, 1u, 0u, mlen, &mta);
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

            uint32_t pw_t_len = hi[st] - lo[st];
            int pw_do_mask = (kestrel && !mask_after_stride) ? 1 : 0;
#ifdef ROAR_HVX_HELPERS_DEFINED
            if (use_hmx_pw && (!use_vtcm || ((pw_t_len * f_dim[st]) & 31u) == 0u)) {
                roar_pk_pw_hmx_run(
                    pw_bias_tile, pw_w_tiles[st - 1u], g_pk_pw_sw[st - 1u], pw_bs[st - 1u],
                    sub_b, sub_a, pw_x_tiles, pw_o_tiles,
                    lo[st], pw_t_len, stage_valid[st], f_dim[st], pw_do_mask, use_vtcm);
                continue;
            }
#endif
            roar_pk_pw_arg_t pw;
            pw.in_nchw = sub_b;
            pw.pw_w = pw_ws[st - 1u];
            pw.pw_b = pw_bs[st - 1u];
            pw.out_nchw = sub_a;
            pw.t_lo = lo[st];
            pw.t_len = pw_t_len;
            pw.t_valid_out = stage_valid[st];
            pw.f_dim = f_dim[st];
            pw.sc = sc;
            pw.do_mask = pw_do_mask;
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
    uint32_t     pos_len;
    uint32_t     n_heads;
    uint32_t     head_dim;
    uint32_t     d_model;
    uint32_t     w_left;
    uint32_t     w_right;
    uint32_t     p_base;
    uint32_t     slice_bytes;
    int          is_local;
    float        scale;
} roar_pk_attn_arg_t;

#ifdef ROAR_HVX_HELPERS_DEFINED
static inline void roar_pk_attn_window(
    const roar_pk_attn_arg_t *a, uint32_t qi, uint32_t tv, uint32_t *ks_out, uint32_t *ke_out) {
    uint32_t ks = 0u;
    uint32_t ke = tv;
    if (a->is_local) {
        ks = (qi > a->w_left) ? (qi - a->w_left) : 0u;
        uint32_t wke = qi + a->w_right + 1u;
        if (wke < ke) ke = wke;
    }
    *ks_out = ks;
    *ke_out = ke;
}

static ROAR_NOINLINE void roar_pk_attn_head_vtcm_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)n_threads;
    const roar_pk_attn_arg_t *a = (const roar_pk_attn_arg_t *)arg;
    uint8_t *pool = roar_vtcm_ptr(VTCM_HMX_POOL_OFF);
    if (!pool) return;

    const uint32_t t_enc = a->t_enc;
    const uint32_t tv = (a->t_valid < t_enc) ? a->t_valid : t_enc;
    const uint32_t pos_len = a->pos_len;
    const uint32_t hd = a->head_dim;
    const uint32_t dm = a->d_model;
    const uint32_t nvec = hd >> 5;
    const uint32_t p_base = a->p_base;
    const float scale = a->scale;

    uint32_t k_b = (uint32_t)ROAR_ALIGN_UP((uint64_t)tv * hd * 4u, 128u);
    uint32_t v_b = k_b;
    uint8_t *slice = pool + ROAR_HMX_BIAS_BYTES + (size_t)tid * a->slice_bytes;
    float *k_vtcm = (float *)(void *)slice;
    float *v_vtcm = (float *)(void *)(slice + k_b);
    float *p_vtcm = (float *)(void *)(slice + k_b + v_b);

    const HVX_Vector v_zero = Q6_V_vzero();
    float sbuf[2][32] __attribute__((aligned(128)));
    float pbuf[2][32] __attribute__((aligned(128)));
    HVX_Vector qu0[ROAR_PK_MAX_HD / 32u];
    HVX_Vector qv0[ROAR_PK_MAX_HD / 32u];
    HVX_Vector o0[ROAR_PK_MAX_HD / 32u];

    for (uint32_t head = start; head < end; head++) {
        uint32_t h_off = head * hd;

        /* 1. Stage K_h[tv, hd], V_h[tv, hd], and P_h[pos_len, hd] into thread-private VTCM slice
         *    using pure 128 B HVX vector loads/stores + l2fetch ahead (ZERO scalar VTCM accesses!). */
        for (uint32_t t = 0u; t < tv; t++) {
#ifdef ROAR_DSP_MATH_INC
            if (t + 2u < tv) {
                roar_l2fetch_1d(a->k + (size_t)(t + 2u) * dm + h_off, hd * 4u);
                roar_l2fetch_1d(a->v + (size_t)(t + 2u) * dm + h_off, hd * 4u);
            }
#endif
            const float *kr = a->k + (size_t)t * dm + h_off;
            const float *vr = a->v + (size_t)t * dm + h_off;
            float *kd = k_vtcm + (size_t)t * hd;
            float *vd = v_vtcm + (size_t)t * hd;
            for (uint32_t dv = 0u; dv < nvec; dv++) {
                uint32_t c = dv * 32u;
                *((HVX_Vector *)(void *)(kd + c)) = *(const HVX_UVector *)(const void *)(kr + c);
                *((HVX_Vector *)(void *)(vd + c)) = *(const HVX_UVector *)(const void *)(vr + c);
            }
        }
        for (uint32_t pi = 0u; pi < pos_len; pi++) {
#ifdef ROAR_DSP_MATH_INC
            if (pi + 2u < pos_len) {
                roar_l2fetch_1d(a->p + (size_t)(pi + 2u) * dm + h_off, hd * 4u);
            }
#endif
            const float *pr = a->p + (size_t)pi * dm + h_off;
            float *pd = p_vtcm + (size_t)pi * hd;
            for (uint32_t dv = 0u; dv < nvec; dv++) {
                uint32_t c = dv * 32u;
                *((HVX_Vector *)(void *)(pd + c)) = *(const HVX_UVector *)(const void *)(pr + c);
            }
        }

        const float *u_row = a->pos_u + h_off;
        const float *pv_row = a->pos_v + h_off;

        /* 2. Specialized 2-query-tiled VTCM FlashAttention for hd == 64 (110M: 12 HVX regs) and
         *    hd == 128 (Ultra: 24 HVX regs, 0 spills verified by objdump). */
        if (hd == 64u) {
            HVX_Vector u0 = *(const HVX_UVector *)(const void *)(u_row +  0u);
            HVX_Vector u1 = *(const HVX_UVector *)(const void *)(u_row + 32u);
            HVX_Vector pv0 = *(const HVX_UVector *)(const void *)(pv_row +  0u);
            HVX_Vector pv1 = *(const HVX_UVector *)(const void *)(pv_row + 32u);

            uint32_t qi = 0u;
            while (qi < t_enc) {
                uint32_t ks0, ke0;
                roar_pk_attn_window(a, qi, tv, &ks0, &ke0);
                if (tv == 0u || ks0 >= ke0) {
                    float *out0 = a->out + (size_t)qi * dm + h_off;
                    *((HVX_UVector *)(void *)(out0 +  0u)) = v_zero;
                    *((HVX_UVector *)(void *)(out0 + 32u)) = v_zero;
                    qi++;
                    continue;
                }
                int pair = 0;
                if (qi + 1u < t_enc) {
                    uint32_t ks1, ke1;
                    roar_pk_attn_window(a, qi + 1u, tv, &ks1, &ke1);
                    pair = (ks1 == ks0 && ke1 == ke0);
                }
                if (pair) {
                    const float *qr0 = a->q + (size_t)qi * dm + h_off;
                    const float *qr1 = qr0 + dm;
                    HVX_Vector vq0_0 = *(const HVX_UVector *)(const void *)(qr0 +  0u);
                    HVX_Vector vq0_1 = *(const HVX_UVector *)(const void *)(qr0 + 32u);
                    HVX_Vector vq1_0 = *(const HVX_UVector *)(const void *)(qr1 +  0u);
                    HVX_Vector vq1_1 = *(const HVX_UVector *)(const void *)(qr1 + 32u);
                    HVX_Vector a_qu0_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vq0_0, u0));
                    HVX_Vector a_qu0_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vq0_1, u1));
                    HVX_Vector a_qv0_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vq0_0, pv0));
                    HVX_Vector a_qv0_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vq0_1, pv1));
                    HVX_Vector a_qu1_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vq1_0, u0));
                    HVX_Vector a_qu1_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vq1_1, u1));
                    HVX_Vector a_qv1_0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vq1_0, pv0));
                    HVX_Vector a_qv1_1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vq1_1, pv1));
                    HVX_Vector oa0_0 = v_zero, oa0_1 = v_zero;
                    HVX_Vector oa1_0 = v_zero, oa1_1 = v_zero;
                    float m0 = ROAR_PK_NEG_FLT_MAX, l0 = 0.0f;
                    float m1 = ROAR_PK_NEG_FLT_MAX, l1 = 0.0f;

                    for (uint32_t kb = ks0; kb < ke0; kb += 32u) {
                        uint32_t k_cnt = ke0 - kb;
                        if (k_cnt > 32u) k_cnt = 32u;
                        for (uint32_t j = 0u; j < k_cnt; j++) {
                            uint32_t ki = kb + j;
                            const float *kr = k_vtcm + (size_t)ki * 64u;
                            const float *pr0 = p_vtcm + (size_t)(p_base + ki - qi) * 64u;
                            const float *pr1 = pr0 - 64u;
                            HVX_Vector kv0 = *(const HVX_Vector *)(const void *)(kr +  0u);
                            HVX_Vector kv1 = *(const HVX_Vector *)(const void *)(kr + 32u);
                            HVX_Vector d0 = Q6_Vqf32_vadd_Vqf32Vqf32(
                                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(a_qu0_0, kv0),
                                                         Q6_Vqf32_vmpy_VsfVsf(a_qu0_1, kv1)),
                                Q6_Vqf32_vadd_Vqf32Vqf32(
                                    Q6_Vqf32_vmpy_VsfVsf(a_qv0_0, *(const HVX_Vector *)(const void *)(pr0 +  0u)),
                                    Q6_Vqf32_vmpy_VsfVsf(a_qv0_1, *(const HVX_Vector *)(const void *)(pr0 + 32u))));
                            HVX_Vector d1 = Q6_Vqf32_vadd_Vqf32Vqf32(
                                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(a_qu1_0, kv0),
                                                         Q6_Vqf32_vmpy_VsfVsf(a_qu1_1, kv1)),
                                Q6_Vqf32_vadd_Vqf32Vqf32(
                                    Q6_Vqf32_vmpy_VsfVsf(a_qv1_0, *(const HVX_Vector *)(const void *)(pr1 +  0u)),
                                    Q6_Vqf32_vmpy_VsfVsf(a_qv1_1, *(const HVX_Vector *)(const void *)(pr1 + 32u))));
                            sbuf[0][j] = roar_hvx_hsum_qf32(d0) * scale;
                            sbuf[1][j] = roar_hvx_hsum_qf32(d1) * scale;
                        }
                        for (uint32_t j = k_cnt; j < 32u; j++) {
                            sbuf[0][j] = ROAR_PK_NEG_FLT_MAX;
                            sbuf[1][j] = ROAR_PK_NEG_FLT_MAX;
                        }
                        float al0 = roar_attn_hvx_softmax32(sbuf[0], k_cnt, &m0, &l0, pbuf[0]);
                        float al1 = roar_attn_hvx_softmax32(sbuf[1], k_cnt, &m1, &l1, pbuf[1]);
                        HVX_Vector va0 = roar_hvx_vsplat_f32(al0);
                        HVX_Vector va1 = roar_hvx_vsplat_f32(al1);
                        oa0_0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oa0_0), va0);
                        oa0_1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oa0_1), va0);
                        oa1_0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oa1_0), va1);
                        oa1_1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oa1_1), va1);
                        for (uint32_t j = 0u; j < k_cnt; j++) {
                            float w0 = pbuf[0][j];
                            float w1 = pbuf[1][j];
                            if (w0 == 0.0f && w1 == 0.0f) continue;
                            const float *vr = v_vtcm + (size_t)(kb + j) * 64u;
                            HVX_Vector vv0 = *(const HVX_Vector *)(const void *)(vr +  0u);
                            HVX_Vector vv1 = *(const HVX_Vector *)(const void *)(vr + 32u);
                            if (w0 != 0.0f) {
                                HVX_Vector vw0 = roar_hvx_vsplat_f32(w0);
                                oa0_0 = Q6_Vqf32_vadd_Vqf32Vqf32(oa0_0, Q6_Vqf32_vmpy_VsfVsf(vv0, vw0));
                                oa0_1 = Q6_Vqf32_vadd_Vqf32Vqf32(oa0_1, Q6_Vqf32_vmpy_VsfVsf(vv1, vw0));
                            }
                            if (w1 != 0.0f) {
                                HVX_Vector vw1 = roar_hvx_vsplat_f32(w1);
                                oa1_0 = Q6_Vqf32_vadd_Vqf32Vqf32(oa1_0, Q6_Vqf32_vmpy_VsfVsf(vv0, vw1));
                                oa1_1 = Q6_Vqf32_vadd_Vqf32Vqf32(oa1_1, Q6_Vqf32_vmpy_VsfVsf(vv1, vw1));
                            }
                        }
                    }
                    HVX_Vector vi0 = roar_hvx_vsplat_f32((l0 > 0.0f) ? (1.0f / l0) : 0.0f);
                    HVX_Vector vi1 = roar_hvx_vsplat_f32((l1 > 0.0f) ? (1.0f / l1) : 0.0f);
                    float *out0 = a->out + (size_t)qi * dm + h_off;
                    float *out1 = out0 + dm;
                    *((HVX_UVector *)(void *)(out0 +  0u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oa0_0), vi0));
                    *((HVX_UVector *)(void *)(out0 + 32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oa0_1), vi0));
                    *((HVX_UVector *)(void *)(out1 +  0u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oa1_0), vi1));
                    *((HVX_UVector *)(void *)(out1 + 32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oa1_1), vi1));
                    qi += 2u;
                } else {
                    const float *qr0 = a->q + (size_t)qi * dm + h_off;
                    HVX_Vector vq0 = *(const HVX_UVector *)(const void *)(qr0 +  0u);
                    HVX_Vector vq1 = *(const HVX_UVector *)(const void *)(qr0 + 32u);
                    HVX_Vector a_qu0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vq0, u0));
                    HVX_Vector a_qu1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vq1, u1));
                    HVX_Vector a_qv0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vq0, pv0));
                    HVX_Vector a_qv1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vq1, pv1));
                    HVX_Vector oa0 = v_zero, oa1 = v_zero;
                    float m0 = ROAR_PK_NEG_FLT_MAX, l0 = 0.0f;

                    for (uint32_t kb = ks0; kb < ke0; kb += 32u) {
                        uint32_t k_cnt = ke0 - kb;
                        if (k_cnt > 32u) k_cnt = 32u;
                        for (uint32_t j = 0u; j < k_cnt; j++) {
                            uint32_t ki = kb + j;
                            const float *kr = k_vtcm + (size_t)ki * 64u;
                            const float *pr = p_vtcm + (size_t)(p_base + ki - qi) * 64u;
                            HVX_Vector d0 = Q6_Vqf32_vadd_Vqf32Vqf32(
                                Q6_Vqf32_vadd_Vqf32Vqf32(
                                    Q6_Vqf32_vmpy_VsfVsf(a_qu0, *(const HVX_Vector *)(const void *)(kr +  0u)),
                                    Q6_Vqf32_vmpy_VsfVsf(a_qu1, *(const HVX_Vector *)(const void *)(kr + 32u))),
                                Q6_Vqf32_vadd_Vqf32Vqf32(
                                    Q6_Vqf32_vmpy_VsfVsf(a_qv0, *(const HVX_Vector *)(const void *)(pr +  0u)),
                                    Q6_Vqf32_vmpy_VsfVsf(a_qv1, *(const HVX_Vector *)(const void *)(pr + 32u))));
                            sbuf[0][j] = roar_hvx_hsum_qf32(d0) * scale;
                        }
                        for (uint32_t j = k_cnt; j < 32u; j++) sbuf[0][j] = ROAR_PK_NEG_FLT_MAX;
                        float al0 = roar_attn_hvx_softmax32(sbuf[0], k_cnt, &m0, &l0, pbuf[0]);
                        HVX_Vector va0 = roar_hvx_vsplat_f32(al0);
                        oa0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oa0), va0);
                        oa1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oa1), va0);
                        for (uint32_t j = 0u; j < k_cnt; j++) {
                            float w0 = pbuf[0][j];
                            if (w0 == 0.0f) continue;
                            HVX_Vector vw0 = roar_hvx_vsplat_f32(w0);
                            const float *vr = v_vtcm + (size_t)(kb + j) * 64u;
                            oa0 = Q6_Vqf32_vadd_Vqf32Vqf32(oa0, Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(vr +  0u), vw0));
                            oa1 = Q6_Vqf32_vadd_Vqf32Vqf32(oa1, Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(vr + 32u), vw0));
                        }
                    }
                    HVX_Vector vi0 = roar_hvx_vsplat_f32((l0 > 0.0f) ? (1.0f / l0) : 0.0f);
                    float *out0 = a->out + (size_t)qi * dm + h_off;
                    *((HVX_UVector *)(void *)(out0 +  0u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oa0), vi0));
                    *((HVX_UVector *)(void *)(out0 + 32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(oa1), vi0));
                    qi++;
                }
            }
            continue;
        }

        if (hd == 128u) {
            HVX_Vector qu1[4], qv1[4], o1[4];
            uint32_t qi = 0u;
            while (qi < t_enc) {
                uint32_t ks0, ke0;
                roar_pk_attn_window(a, qi, tv, &ks0, &ke0);
                if (tv == 0u || ks0 >= ke0) {
                    float *out0 = a->out + (size_t)qi * dm + h_off;
                    for (uint32_t dv = 0u; dv < 4u; dv++) {
                        *((HVX_UVector *)(void *)(out0 + dv * 32u)) = v_zero;
                    }
                    qi++;
                    continue;
                }
                int pair = 0;
                if (qi + 1u < t_enc) {
                    uint32_t ks1, ke1;
                    roar_pk_attn_window(a, qi + 1u, tv, &ks1, &ke1);
                    pair = (ks1 == ks0 && ke1 == ke0);
                }
                const float *qr0 = a->q + (size_t)qi * dm + h_off;
                for (uint32_t dv = 0u; dv < 4u; dv++) {
                    uint32_t c = dv * 32u;
                    HVX_Vector vq = *(const HVX_UVector *)(const void *)(qr0 + c);
                    qu0[dv] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vq, *(const HVX_UVector *)(const void *)(u_row + c)));
                    qv0[dv] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vq, *(const HVX_UVector *)(const void *)(pv_row + c)));
                    o0[dv] = v_zero;
                }
                if (pair) {
                    const float *qr1 = qr0 + dm;
                    for (uint32_t dv = 0u; dv < 4u; dv++) {
                        uint32_t c = dv * 32u;
                        HVX_Vector vq = *(const HVX_UVector *)(const void *)(qr1 + c);
                        qu1[dv] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vq, *(const HVX_UVector *)(const void *)(u_row + c)));
                        qv1[dv] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vq, *(const HVX_UVector *)(const void *)(pv_row + c)));
                        o1[dv] = v_zero;
                    }
                    float m0 = ROAR_PK_NEG_FLT_MAX, l0 = 0.0f;
                    float m1 = ROAR_PK_NEG_FLT_MAX, l1 = 0.0f;
                    for (uint32_t kb = ks0; kb < ke0; kb += 32u) {
                        uint32_t k_cnt = ke0 - kb;
                        if (k_cnt > 32u) k_cnt = 32u;
                        for (uint32_t j = 0u; j < k_cnt; j++) {
                            uint32_t ki = kb + j;
                            const float *kr = k_vtcm + (size_t)ki * 128u;
                            const float *pr0 = p_vtcm + (size_t)(p_base + ki - qi) * 128u;
                            const float *pr1 = pr0 - 128u;
                            HVX_Vector d0 = v_zero;
                            HVX_Vector d1 = v_zero;
                            for (uint32_t dv = 0u; dv < 4u; dv++) {
                                uint32_t c = dv * 32u;
                                HVX_Vector vk = *(const HVX_Vector *)(const void *)(kr + c);
                                d0 = Q6_Vqf32_vadd_Vqf32Vqf32(d0, Q6_Vqf32_vmpy_VsfVsf(qu0[dv], vk));
                                d0 = Q6_Vqf32_vadd_Vqf32Vqf32(d0, Q6_Vqf32_vmpy_VsfVsf(qv0[dv], *(const HVX_Vector *)(const void *)(pr0 + c)));
                                d1 = Q6_Vqf32_vadd_Vqf32Vqf32(d1, Q6_Vqf32_vmpy_VsfVsf(qu1[dv], vk));
                                d1 = Q6_Vqf32_vadd_Vqf32Vqf32(d1, Q6_Vqf32_vmpy_VsfVsf(qv1[dv], *(const HVX_Vector *)(const void *)(pr1 + c)));
                            }
                            sbuf[0][j] = roar_hvx_hsum_qf32(d0) * scale;
                            sbuf[1][j] = roar_hvx_hsum_qf32(d1) * scale;
                        }
                        for (uint32_t j = k_cnt; j < 32u; j++) {
                            sbuf[0][j] = ROAR_PK_NEG_FLT_MAX;
                            sbuf[1][j] = ROAR_PK_NEG_FLT_MAX;
                        }
                        float al0 = roar_attn_hvx_softmax32(sbuf[0], k_cnt, &m0, &l0, pbuf[0]);
                        float al1 = roar_attn_hvx_softmax32(sbuf[1], k_cnt, &m1, &l1, pbuf[1]);
                        HVX_Vector va0 = roar_hvx_vsplat_f32(al0);
                        HVX_Vector va1 = roar_hvx_vsplat_f32(al1);
                        for (uint32_t dv = 0u; dv < 4u; dv++) {
                            o0[dv] = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0[dv]), va0);
                            o1[dv] = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o1[dv]), va1);
                        }
                        for (uint32_t j = 0u; j < k_cnt; j++) {
                            float w0 = pbuf[0][j];
                            float w1 = pbuf[1][j];
                            if (w0 == 0.0f && w1 == 0.0f) continue;
                            HVX_Vector vw0 = roar_hvx_vsplat_f32(w0);
                            HVX_Vector vw1 = roar_hvx_vsplat_f32(w1);
                            const float *vr = v_vtcm + (size_t)(kb + j) * 128u;
                            for (uint32_t dv = 0u; dv < 4u; dv++) {
                                HVX_Vector vv = *(const HVX_Vector *)(const void *)(vr + dv * 32u);
                                o0[dv] = Q6_Vqf32_vadd_Vqf32Vqf32(o0[dv], Q6_Vqf32_vmpy_VsfVsf(vv, vw0));
                                o1[dv] = Q6_Vqf32_vadd_Vqf32Vqf32(o1[dv], Q6_Vqf32_vmpy_VsfVsf(vv, vw1));
                            }
                        }
                    }
                    HVX_Vector vi0 = roar_hvx_vsplat_f32((l0 > 0.0f) ? (1.0f / l0) : 0.0f);
                    HVX_Vector vi1 = roar_hvx_vsplat_f32((l1 > 0.0f) ? (1.0f / l1) : 0.0f);
                    float *out0 = a->out + (size_t)qi * dm + h_off;
                    float *out1 = out0 + dm;
                    for (uint32_t dv = 0u; dv < 4u; dv++) {
                        *((HVX_UVector *)(void *)(out0 + dv * 32u)) =
                            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0[dv]), vi0));
                        *((HVX_UVector *)(void *)(out1 + dv * 32u)) =
                            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o1[dv]), vi1));
                    }
                    qi += 2u;
                } else {
                    float m0 = ROAR_PK_NEG_FLT_MAX, l0 = 0.0f;
                    for (uint32_t kb = ks0; kb < ke0; kb += 32u) {
                        uint32_t k_cnt = ke0 - kb;
                        if (k_cnt > 32u) k_cnt = 32u;
                        for (uint32_t j = 0u; j < k_cnt; j++) {
                            uint32_t ki = kb + j;
                            const float *kr = k_vtcm + (size_t)ki * 128u;
                            const float *pr = p_vtcm + (size_t)(p_base + ki - qi) * 128u;
                            HVX_Vector d0 = v_zero;
                            for (uint32_t dv = 0u; dv < 4u; dv++) {
                                uint32_t c = dv * 32u;
                                d0 = Q6_Vqf32_vadd_Vqf32Vqf32(d0, Q6_Vqf32_vmpy_VsfVsf(qu0[dv], *(const HVX_Vector *)(const void *)(kr + c)));
                                d0 = Q6_Vqf32_vadd_Vqf32Vqf32(d0, Q6_Vqf32_vmpy_VsfVsf(qv0[dv], *(const HVX_Vector *)(const void *)(pr + c)));
                            }
                            sbuf[0][j] = roar_hvx_hsum_qf32(d0) * scale;
                        }
                        for (uint32_t j = k_cnt; j < 32u; j++) sbuf[0][j] = ROAR_PK_NEG_FLT_MAX;
                        float al0 = roar_attn_hvx_softmax32(sbuf[0], k_cnt, &m0, &l0, pbuf[0]);
                        HVX_Vector va0 = roar_hvx_vsplat_f32(al0);
                        for (uint32_t dv = 0u; dv < 4u; dv++) {
                            o0[dv] = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0[dv]), va0);
                        }
                        for (uint32_t j = 0u; j < k_cnt; j++) {
                            float w0 = pbuf[0][j];
                            if (w0 == 0.0f) continue;
                            HVX_Vector vw0 = roar_hvx_vsplat_f32(w0);
                            const float *vr = v_vtcm + (size_t)(kb + j) * 128u;
                            for (uint32_t dv = 0u; dv < 4u; dv++) {
                                o0[dv] = Q6_Vqf32_vadd_Vqf32Vqf32(o0[dv], Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(vr + dv * 32u), vw0));
                            }
                        }
                    }
                    HVX_Vector vi0 = roar_hvx_vsplat_f32((l0 > 0.0f) ? (1.0f / l0) : 0.0f);
                    float *out0 = a->out + (size_t)qi * dm + h_off;
                    for (uint32_t dv = 0u; dv < 4u; dv++) {
                        *((HVX_UVector *)(void *)(out0 + dv * 32u)) =
                            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0[dv]), vi0));
                    }
                    qi++;
                }
            }
            continue;
        }

        /* 3. General multiple-of-32 head_dim VTCM 1-query fallback. */
        for (uint32_t qi = 0u; qi < t_enc; qi++) {
            uint32_t ks0, ke0;
            roar_pk_attn_window(a, qi, tv, &ks0, &ke0);
            float *out_row = a->out + (size_t)qi * dm + h_off;
            if (tv == 0u || ks0 >= ke0) {
                for (uint32_t dv = 0u; dv < nvec; dv++) {
                    *((HVX_UVector *)(void *)(out_row + dv * 32u)) = v_zero;
                }
                continue;
            }
            const float *q_row = a->q + (size_t)qi * dm + h_off;
            for (uint32_t dv = 0u; dv < nvec; dv++) {
                uint32_t c = dv * 32u;
                HVX_Vector vq = *(const HVX_UVector *)(const void *)(q_row + c);
                qu0[dv] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vq, *(const HVX_UVector *)(const void *)(u_row + c)));
                qv0[dv] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vq, *(const HVX_UVector *)(const void *)(pv_row + c)));
                o0[dv] = v_zero;
            }
            float m_run = ROAR_PK_NEG_FLT_MAX, l_run = 0.0f;
            for (uint32_t kb = ks0; kb < ke0; kb += 32u) {
                uint32_t k_cnt = ke0 - kb;
                if (k_cnt > 32u) k_cnt = 32u;
                for (uint32_t j = 0u; j < k_cnt; j++) {
                    uint32_t ki = kb + j;
                    const float *kr = k_vtcm + (size_t)ki * hd;
                    const float *pr = p_vtcm + (size_t)(p_base + ki - qi) * hd;
                    HVX_Vector vacc = v_zero;
                    for (uint32_t dv = 0u; dv < nvec; dv++) {
                        uint32_t c = dv * 32u;
                        vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, Q6_Vqf32_vmpy_VsfVsf(qu0[dv], *(const HVX_Vector *)(const void *)(kr + c)));
                        vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, Q6_Vqf32_vmpy_VsfVsf(qv0[dv], *(const HVX_Vector *)(const void *)(pr + c)));
                    }
                    sbuf[0][j] = roar_hvx_hsum_qf32(vacc) * scale;
                }
                for (uint32_t j = k_cnt; j < 32u; j++) sbuf[0][j] = ROAR_PK_NEG_FLT_MAX;
                float alpha = roar_attn_hvx_softmax32(sbuf[0], k_cnt, &m_run, &l_run, pbuf[0]);
                HVX_Vector v_alpha = roar_hvx_vsplat_f32(alpha);
                for (uint32_t dv = 0u; dv < nvec; dv++) {
                    o0[dv] = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0[dv]), v_alpha);
                }
                for (uint32_t j = 0u; j < k_cnt; j++) {
                    float w = pbuf[0][j];
                    if (w == 0.0f) continue;
                    HVX_Vector vw = roar_hvx_vsplat_f32(w);
                    const float *vr = v_vtcm + (size_t)(kb + j) * hd;
                    for (uint32_t dv = 0u; dv < nvec; dv++) {
                        o0[dv] = Q6_Vqf32_vadd_Vqf32Vqf32(o0[dv], Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(vr + dv * 32u), vw));
                    }
                }
            }
            HVX_Vector v_inv = roar_hvx_vsplat_f32((l_run > 0.0f) ? (1.0f / l_run) : 0.0f);
            for (uint32_t dv = 0u; dv < nvec; dv++) {
                *((HVX_UVector *)(void *)(out_row + dv * 32u)) =
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(o0[dv]), v_inv));
            }
        }
    }
}

/* ============================================================================
 * Batched FP16 HMX RelPosMHSA (all heads resident in VTCM_HMX_POOL when possible)
 *   Phase 1 (4 threads):  Pack Q_u, Q_v (act), K, P (wgt via vscatter), V (wgt via vshuff)
 *   Phase 2 (Thread 0):   Batch ALL AC = Q_u @ K^T and BD = Q_v @ P^T (nowait + 1 wait)
 *   Phase 3 (4 threads):  Unpack AC & BD to DDR row scratch, combine shifted scores,
 *                         2-row interleaved HVX softmax, pack P_attn to VTCM
 *   Phase 4 (Thread 0):   Batch ALL O = P_attn @ V (nowait + 1 wait)
 *   Phase 5 (4 threads):  Unpack O via 1-insn roar_hvx_hmx_f16_to_qf32_pair to s.attn_out
 * ============================================================================ */

#define ROAR_PK_HMX_MAX_T_PAD  256u
#define ROAR_PK_HMX_MAX_P_PAD  512u
#define ROAR_PK_HMX_MAX_HEADS  16u
#define ROAR_PK_HMX_MAX_HD     128u
#define ROAR_PK_HMX_BD_GUARD   32u

static float g_pk_attn_squ[ROAR_PK_HMX_MAX_HEADS][ROAR_PK_HMX_MAX_T_PAD]     __attribute__((aligned(128)));
static float g_pk_attn_inv_squ[ROAR_PK_HMX_MAX_HEADS][ROAR_PK_HMX_MAX_T_PAD] __attribute__((aligned(128)));
static float g_pk_attn_sqv[ROAR_PK_HMX_MAX_HEADS][ROAR_PK_HMX_MAX_T_PAD]     __attribute__((aligned(128)));
static float g_pk_attn_inv_sqv[ROAR_PK_HMX_MAX_HEADS][ROAR_PK_HMX_MAX_T_PAD] __attribute__((aligned(128)));
static float g_pk_attn_sk[ROAR_PK_HMX_MAX_HEADS][ROAR_PK_HMX_MAX_T_PAD]      __attribute__((aligned(128)));
static float g_pk_attn_inv_sk[ROAR_PK_HMX_MAX_HEADS][ROAR_PK_HMX_MAX_T_PAD]  __attribute__((aligned(128)));
static float g_pk_attn_sp[ROAR_PK_HMX_MAX_HEADS][ROAR_PK_HMX_MAX_P_PAD]      __attribute__((aligned(128)));
static float g_pk_attn_inv_sp[ROAR_PK_HMX_MAX_HEADS][ROAR_PK_HMX_MAX_P_PAD]  __attribute__((aligned(128)));
static float g_pk_attn_sv[ROAR_PK_HMX_MAX_HEADS][ROAR_PK_HMX_MAX_HD]         __attribute__((aligned(128)));
static float g_pk_attn_inv_sv[ROAR_PK_HMX_MAX_HEADS][ROAR_PK_HMX_MAX_HD]     __attribute__((aligned(128)));

/* Thread-private DDR row scratch for Phase 3 (ZERO scalar VTCM reads, tiny stack frame). */
static float g_pk_attn_ac_row[ROAR_MAX_WORKERS][2][ROAR_PK_HMX_MAX_T_PAD] __attribute__((aligned(128)));
static float g_pk_attn_bd_row[ROAR_MAX_WORKERS][2][ROAR_PK_HMX_BD_GUARD + ROAR_PK_HMX_MAX_P_PAD + ROAR_PK_HMX_BD_GUARD] __attribute__((aligned(128)));
static float g_pk_attn_s_row[ROAR_MAX_WORKERS][2][ROAR_PK_HMX_MAX_T_PAD]  __attribute__((aligned(128)));

static inline float roar_pk_hmx_max_abs_vecs(const HVX_Vector *vs, uint32_t nvec) {
    HVX_Vector v_mask = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector v_max = Q6_V_vzero();
    for (uint32_t i = 0u; i < nvec; i++) {
        v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vand_VV(vs[i], v_mask));
    }
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 64));
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 32));
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 16));
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 8));
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 4));
    float tmp[32] __attribute__((aligned(128)));
    *((HVX_Vector *)(void *)tmp) = v_max;
    return tmp[0];
}

/* Predicate selecting FP32 lanes [lo_cnt, hi_cnt) inside a 32-lane vector.
 * Caller guarantees 0 <= lo_cnt < hi_cnt <= 32 (never passes 128 to Q6_Q_vsetq_R). */
static inline HVX_VectorPred roar_pk_q_range32(uint32_t lo_cnt, uint32_t hi_cnt) {
    HVX_VectorPred q = Q6_Q_not_Q(Q6_Q_vsetq_R(0));
    if (lo_cnt > 0u) {
        q = Q6_Q_and_QQ(q, Q6_Q_not_Q(Q6_Q_vsetq_R((int32_t)(lo_cnt * 4u))));
    }
    if (hi_cnt < 32u) {
        q = Q6_Q_and_QQ(q, Q6_Q_vsetq_R((int32_t)(hi_cnt * 4u)));
    }
    return q;
}

static inline void roar_pk_hmx_pack_act_pair(
    const HVX_Vector *r0,
    const HVX_Vector *r1,
    HVX_Vector        v_inv0,
    HVX_Vector        v_inv1,
    uint32_t          nk,
    uint32_t          r1_half,
    uint16_t         *mt_base) {
    const HVX_Vector v_zero = Q6_V_vzero();
    uint32_t kt = 0u;
    for (; kt + 1u < nk; kt += 2u) {
        HVX_Vector v0_hf = roar_hvx_qf32_to_f16(
            Q6_Vqf32_vmpy_VsfVsf(r0[kt + 0u], v_inv0),
            Q6_Vqf32_vmpy_VsfVsf(r0[kt + 1u], v_inv0));
        HVX_Vector v1_hf = roar_hvx_qf32_to_f16(
            Q6_Vqf32_vmpy_VsfVsf(r1[kt + 0u], v_inv1),
            Q6_Vqf32_vmpy_VsfVsf(r1[kt + 1u], v_inv1));
        HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
        ((HVX_Vector *)(void *)(mt_base + (size_t)(kt + 0u) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
        ((HVX_Vector *)(void *)(mt_base + (size_t)(kt + 1u) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_hi_W(vp);
    }
    if (kt < nk) {
        HVX_Vector v0_hf = roar_hvx_qf32_to_f16(Q6_Vqf32_vmpy_VsfVsf(r0[kt], v_inv0), v_zero);
        HVX_Vector v1_hf = roar_hvx_qf32_to_f16(Q6_Vqf32_vmpy_VsfVsf(r1[kt], v_inv1), v_zero);
        HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
        ((HVX_Vector *)(void *)(mt_base + (size_t)kt * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
    }
}

typedef struct {
    const roar_pk_attn_arg_t *aa;
    uint16_t *qu_base;
    uint16_t *qv_base;
    uint16_t *k_base;
    uint16_t *p_base;
    uint16_t *v_base;
    uint16_t *ac_base;
    uint16_t *bd_base;
    uint16_t *pa_base;
    uint16_t *o_base;
    uint32_t  h0;
    uint32_t  h_chunk;
    uint32_t  tv;
    uint32_t  nm;
    uint32_t  np;
    uint32_t  nk;
    uint32_t  nk_al;
    uint32_t  m_pad;
    uint32_t  p_pad;
} roar_pk_hmx_attn_job_t;

static ROAR_NOINLINE void roar_pk_hmx_attn_phase1_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_pk_hmx_attn_job_t *j = (const roar_pk_hmx_attn_job_t *)arg;
    const roar_pk_attn_arg_t *a = j->aa;
    const uint32_t t_enc = a->t_enc;
    const uint32_t tv = j->tv;
    const uint32_t pos_len = a->pos_len;
    const uint32_t dm = a->d_model;
    const uint32_t hd = a->head_dim;
    const uint32_t nm = j->nm;
    const uint32_t np = j->np;
    const uint32_t nk = j->nk;
    const uint32_t nk_al = j->nk_al;
    const uint32_t m_pad = j->m_pad;
    const uint32_t p_pad = j->p_pad;

    const HVX_Vector     v_zero      = Q6_V_vzero();
    const HVX_Vector     v_scat_base = *(const HVX_Vector *)(const void *)roar_hmx_scat_offsets;
    const HVX_VectorPred q_mask64    = Q6_Q_vsetq_R(64);
    const HVX_Vector     v_abs_mask  = Q6_V_vsplat_R(0x7fffffff);

    HVX_Vector q0[4], q1[4];
    HVX_Vector tmp0[4], tmp1[4];
    HVX_Vector vmax_v[4];

    for (uint32_t lh = start; lh < end; lh++) {
        uint32_t h = j->h0 + lh;
        uint32_t h_off = h * hd;
        const float *u_ptr = a->pos_u + h_off;
        const float *pv_ptr = a->pos_v + h_off;

        uint16_t *qu_h = j->qu_base + (size_t)lh * nm * nk_al * ROAR_HMX_TILE_ELMS;
        uint16_t *qv_h = j->qv_base + (size_t)lh * nm * nk_al * ROAR_HMX_TILE_ELMS;
        uint16_t *k_h  = j->k_base  + (size_t)lh * nm * nk_al * ROAR_HMX_TILE_ELMS;
        uint16_t *p_h  = j->p_base  + (size_t)lh * np * nk_al * ROAR_HMX_TILE_ELMS;
        uint16_t *v_h  = j->v_base  + (size_t)lh * nk * nm * ROAR_HMX_TILE_ELMS;

        /* 1a. Pack Q_u = Q + pos_u and Q_v = Q + pos_v in one single DDR pass over Q. */
        for (uint32_t mt = 0u; mt < nm; mt++) {
            uint16_t *qu_mt = qu_h + (size_t)mt * nk_al * ROAR_HMX_TILE_ELMS;
            uint16_t *qv_mt = qv_h + (size_t)mt * nk_al * ROAR_HMX_TILE_ELMS;
            for (uint32_t r1_half = 0u; r1_half < 16u; r1_half++) {
                uint32_t r0 = mt * 32u + r1_half * 2u;
                uint32_t r1 = r0 + 1u;
                if (r0 >= t_enc) {
                    g_pk_attn_squ[lh][r0] = 1.0f; g_pk_attn_inv_squ[lh][r0] = 0.0f;
                    g_pk_attn_sqv[lh][r0] = 1.0f; g_pk_attn_inv_sqv[lh][r0] = 0.0f;
                    g_pk_attn_squ[lh][r1] = 1.0f; g_pk_attn_inv_squ[lh][r1] = 0.0f;
                    g_pk_attn_sqv[lh][r1] = 1.0f; g_pk_attn_inv_sqv[lh][r1] = 0.0f;
                    for (uint32_t kt = 0u; kt < nk; kt++) {
                        ((HVX_Vector *)(void *)(qu_mt + (size_t)kt * ROAR_HMX_TILE_ELMS))[r1_half] = v_zero;
                        ((HVX_Vector *)(void *)(qv_mt + (size_t)kt * ROAR_HMX_TILE_ELMS))[r1_half] = v_zero;
                    }
                    continue;
                }
#ifdef ROAR_DSP_MATH_INC
                if (r0 + 2u < t_enc) {
                    roar_l2fetch_1d(a->q + (size_t)(r0 + 2u) * dm + h_off, hd * 4u);
                    if (r0 + 3u < t_enc) {
                        roar_l2fetch_1d(a->q + (size_t)(r0 + 3u) * dm + h_off, hd * 4u);
                    }
                }
#endif
                int has_r1 = (r1 < t_enc);
                const float *qr0 = a->q + (size_t)r0 * dm + h_off;
                const float *qr1 = has_r1 ? (qr0 + dm) : NULL;
                for (uint32_t dv = 0u; dv < nk; dv++) {
                    q0[dv] = *(const HVX_UVector *)(const void *)(qr0 + dv * 32u);
                    q1[dv] = has_r1 ? *(const HVX_UVector *)(const void *)(qr1 + dv * 32u) : v_zero;
                }

                /* Q_u */
                for (uint32_t dv = 0u; dv < nk; dv++) {
                    HVX_Vector vu = *(const HVX_UVector *)(const void *)(u_ptr + dv * 32u);
                    tmp0[dv] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(q0[dv], vu));
                    tmp1[dv] = has_r1 ? Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(q1[dv], vu)) : v_zero;
                }
                roar_pow2_scale_for_max(roar_pk_hmx_max_abs_vecs(tmp0, nk),
                                        &g_pk_attn_squ[lh][r0], &g_pk_attn_inv_squ[lh][r0]);
                if (has_r1) {
                    roar_pow2_scale_for_max(roar_pk_hmx_max_abs_vecs(tmp1, nk),
                                            &g_pk_attn_squ[lh][r1], &g_pk_attn_inv_squ[lh][r1]);
                } else {
                    g_pk_attn_squ[lh][r1] = 1.0f; g_pk_attn_inv_squ[lh][r1] = 0.0f;
                }
                roar_pk_hmx_pack_act_pair(
                    tmp0, tmp1,
                    roar_hvx_vsplat_f32(g_pk_attn_inv_squ[lh][r0]),
                    roar_hvx_vsplat_f32(g_pk_attn_inv_squ[lh][r1]),
                    nk, r1_half, qu_mt);

                /* Q_v */
                for (uint32_t dv = 0u; dv < nk; dv++) {
                    HVX_Vector vpv = *(const HVX_UVector *)(const void *)(pv_ptr + dv * 32u);
                    tmp0[dv] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(q0[dv], vpv));
                    tmp1[dv] = has_r1 ? Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(q1[dv], vpv)) : v_zero;
                }
                roar_pow2_scale_for_max(roar_pk_hmx_max_abs_vecs(tmp0, nk),
                                        &g_pk_attn_sqv[lh][r0], &g_pk_attn_inv_sqv[lh][r0]);
                if (has_r1) {
                    roar_pow2_scale_for_max(roar_pk_hmx_max_abs_vecs(tmp1, nk),
                                            &g_pk_attn_sqv[lh][r1], &g_pk_attn_inv_sqv[lh][r1]);
                } else {
                    g_pk_attn_sqv[lh][r1] = 1.0f; g_pk_attn_inv_sqv[lh][r1] = 0.0f;
                }
                roar_pk_hmx_pack_act_pair(
                    tmp0, tmp1,
                    roar_hvx_vsplat_f32(g_pk_attn_inv_sqv[lh][r0]),
                    roar_hvx_vsplat_f32(g_pk_attn_inv_sqv[lh][r1]),
                    nk, r1_half, qv_mt);
            }
        }

        /* 1b. Pack K[0..tv) via vscatter (zero partial and full out-of-range tail N-tiles). */
        if (tv < m_pad) {
            uint32_t tail_nt = tv >> 5;
            roar_hmx_zero_tiles(k_h + (size_t)tail_nt * nk_al * ROAR_HMX_TILE_ELMS,
                                (size_t)(nm - tail_nt) * nk_al * ROAR_HMX_TILE_BYTES);
        }
        for (uint32_t ki = tv; ki < m_pad; ki++) {
            g_pk_attn_sk[lh][ki] = 1.0f; g_pk_attn_inv_sk[lh][ki] = 0.0f;
        }
        for (uint32_t ki = 0u; ki < tv; ki++) {
#ifdef ROAR_DSP_MATH_INC
            if (ki + 2u < tv) {
                roar_l2fetch_1d(a->k + (size_t)(ki + 2u) * dm + h_off, hd * 4u);
            }
#endif
            const float *kr = a->k + (size_t)ki * dm + h_off;
            for (uint32_t dv = 0u; dv < nk; dv++) {
                tmp0[dv] = *(const HVX_UVector *)(const void *)(kr + dv * 32u);
            }
            roar_pow2_scale_for_max(roar_pk_hmx_max_abs_vecs(tmp0, nk),
                                    &g_pk_attn_sk[lh][ki], &g_pk_attn_inv_sk[lh][ki]);
            HVX_Vector v_inv = roar_hvx_vsplat_f32(g_pk_attn_inv_sk[lh][ki]);
            uint32_t nt = ki >> 5;
            uint32_t ln = ki & 31u;
            uint16_t *k_nt = k_h + (size_t)nt * nk_al * ROAR_HMX_TILE_ELMS;
            HVX_Vector v_off = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t)(ln * 4u)));
            uint32_t kt = 0u;
            for (; kt + 1u < nk; kt += 2u) {
                HVX_Vector v_hf = roar_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(tmp0[kt + 0u], v_inv),
                    Q6_Vqf32_vmpy_VsfVsf(tmp0[kt + 1u], v_inv));
                uint16_t *pair_dst = k_nt + (size_t)kt * ROAR_HMX_TILE_ELMS;
                Q6_vscatter_RMVwV((uintptr_t)pair_dst, 2u * ROAR_HMX_TILE_BYTES - 1u, v_off, v_hf);
            }
            if (kt < nk) {
                HVX_Vector v_hf = roar_hvx_qf32_to_f16(Q6_Vqf32_vmpy_VsfVsf(tmp0[kt], v_inv), v_zero);
                uint16_t *tile = k_nt + (size_t)kt * ROAR_HMX_TILE_ELMS;
                Q6_vscatter_QRMVwV(q_mask64, (uintptr_t)tile, ROAR_HMX_TILE_BYTES - 1u, v_off, v_hf);
            }
        }
        roar_hmx_scatter_sync(k_h);

        /* 1c. Pack P[0..pos_len) via vscatter. */
        if ((pos_len & 31u) != 0u) {
            uint32_t tail_nt = pos_len >> 5;
            roar_hmx_zero_tiles(p_h + (size_t)tail_nt * nk_al * ROAR_HMX_TILE_ELMS,
                                (size_t)nk_al * ROAR_HMX_TILE_BYTES);
        }
        for (uint32_t pi = pos_len; pi < p_pad; pi++) {
            g_pk_attn_sp[lh][pi] = 1.0f; g_pk_attn_inv_sp[lh][pi] = 0.0f;
        }
        for (uint32_t pi = 0u; pi < pos_len; pi++) {
#ifdef ROAR_DSP_MATH_INC
            if (pi + 2u < pos_len) {
                roar_l2fetch_1d(a->p + (size_t)(pi + 2u) * dm + h_off, hd * 4u);
            }
#endif
            const float *pr = a->p + (size_t)pi * dm + h_off;
            for (uint32_t dv = 0u; dv < nk; dv++) {
                tmp0[dv] = *(const HVX_UVector *)(const void *)(pr + dv * 32u);
            }
            roar_pow2_scale_for_max(roar_pk_hmx_max_abs_vecs(tmp0, nk),
                                    &g_pk_attn_sp[lh][pi], &g_pk_attn_inv_sp[lh][pi]);
            HVX_Vector v_inv = roar_hvx_vsplat_f32(g_pk_attn_inv_sp[lh][pi]);
            uint32_t nt = pi >> 5;
            uint32_t ln = pi & 31u;
            uint16_t *p_nt = p_h + (size_t)nt * nk_al * ROAR_HMX_TILE_ELMS;
            HVX_Vector v_off = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t)(ln * 4u)));
            uint32_t kt = 0u;
            for (; kt + 1u < nk; kt += 2u) {
                HVX_Vector v_hf = roar_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(tmp0[kt + 0u], v_inv),
                    Q6_Vqf32_vmpy_VsfVsf(tmp0[kt + 1u], v_inv));
                uint16_t *pair_dst = p_nt + (size_t)kt * ROAR_HMX_TILE_ELMS;
                Q6_vscatter_RMVwV((uintptr_t)pair_dst, 2u * ROAR_HMX_TILE_BYTES - 1u, v_off, v_hf);
            }
            if (kt < nk) {
                HVX_Vector v_hf = roar_hvx_qf32_to_f16(Q6_Vqf32_vmpy_VsfVsf(tmp0[kt], v_inv), v_zero);
                uint16_t *tile = p_nt + (size_t)kt * ROAR_HMX_TILE_ELMS;
                Q6_vscatter_QRMVwV(q_mask64, (uintptr_t)tile, ROAR_HMX_TILE_BYTES - 1u, v_off, v_hf);
            }
        }
        roar_hmx_scatter_sync(p_h);

        /* 1d. Pack V[0..tv) directly as HMX weight tiles [nt=d_tile][kt=k_tile] via vshuff (ZERO vscatter!). */
        for (uint32_t dv = 0u; dv < nk; dv++) vmax_v[dv] = v_zero;
        for (uint32_t ki = 0u; ki < tv; ki++) {
#ifdef ROAR_DSP_MATH_INC
            if (ki + 2u < tv) {
                roar_l2fetch_1d(a->v + (size_t)(ki + 2u) * dm + h_off, hd * 4u);
            }
#endif
            const float *vr = a->v + (size_t)ki * dm + h_off;
            for (uint32_t dv = 0u; dv < nk; dv++) {
                HVX_Vector vv = *(const HVX_UVector *)(const void *)(vr + dv * 32u);
                vmax_v[dv] = Q6_Vw_vmax_VwVw(vmax_v[dv], Q6_V_vand_VV(vv, v_abs_mask));
            }
        }
        float amax_tmp[32] __attribute__((aligned(128)));
        for (uint32_t dv = 0u; dv < nk; dv++) {
            *((HVX_Vector *)(void *)amax_tmp) = vmax_v[dv];
            for (uint32_t l = 0u; l < 32u; l++) {
                roar_pow2_scale_for_max(amax_tmp[l],
                                        &g_pk_attn_sv[lh][dv * 32u + l],
                                        &g_pk_attn_inv_sv[lh][dv * 32u + l]);
            }
        }
        for (uint32_t kt = 0u; kt < nm; kt++) {
            for (uint32_t r1_half = 0u; r1_half < 16u; r1_half++) {
                uint32_t ki0 = kt * 32u + r1_half * 2u;
                uint32_t ki1 = ki0 + 1u;
                if (ki0 >= tv) {
                    for (uint32_t dt = 0u; dt < nk; dt++) {
                        ((HVX_Vector *)(void *)(v_h + ((size_t)dt * nm + kt) * ROAR_HMX_TILE_ELMS))[r1_half] = v_zero;
                    }
                    continue;
                }
                const float *v0r = a->v + (size_t)ki0 * dm + h_off;
                const float *v1r = (ki1 < tv) ? (v0r + dm) : NULL;
                uint32_t dt = 0u;
                for (; dt + 1u < nk; dt += 2u) {
                    uint32_t dc = dt * 32u;
                    HVX_Vector is0 = *(const HVX_Vector *)(const void *)(g_pk_attn_inv_sv[lh] + dc);
                    HVX_Vector is1 = *(const HVX_Vector *)(const void *)(g_pk_attn_inv_sv[lh] + dc + 32u);
                    HVX_Vector v0_hf = roar_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(v0r + dc), is0),
                        Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(v0r + dc + 32u), is1));
                    HVX_Vector v1_hf = v_zero;
                    if (v1r) {
                        v1_hf = roar_hvx_qf32_to_f16(
                            Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(v1r + dc), is0),
                            Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(v1r + dc + 32u), is1));
                    }
                    HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
                    ((HVX_Vector *)(void *)(v_h + ((size_t)(dt + 0u) * nm + kt) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
                    ((HVX_Vector *)(void *)(v_h + ((size_t)(dt + 1u) * nm + kt) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_hi_W(vp);
                }
                if (dt < nk) {
                    uint32_t dc = dt * 32u;
                    HVX_Vector is0 = *(const HVX_Vector *)(const void *)(g_pk_attn_inv_sv[lh] + dc);
                    HVX_Vector v0_hf = roar_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(v0r + dc), is0), v_zero);
                    HVX_Vector v1_hf = v_zero;
                    if (v1r) {
                        v1_hf = roar_hvx_qf32_to_f16(
                            Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(v1r + dc), is0), v_zero);
                    }
                    HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
                    ((HVX_Vector *)(void *)(v_h + ((size_t)dt * nm + kt) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
                }
            }
        }
    }
}

static ROAR_NOINLINE void roar_pk_hmx_attn_phase3_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)n_threads;
    const roar_pk_hmx_attn_job_t *j = (const roar_pk_hmx_attn_job_t *)arg;
    const roar_pk_attn_arg_t *a = j->aa;
    const uint32_t t_enc = a->t_enc;
    const uint32_t tv = j->tv;
    const uint32_t pos_len = a->pos_len;
    const uint32_t p_base = a->p_base;
    const uint32_t nm = j->nm;
    const uint32_t np = j->np;
    const uint32_t p_pad = j->p_pad;
    const float scale = a->scale;

    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_neg_inf = roar_hvx_vsplat_f32(-1e30f);

    float *ac0 = g_pk_attn_ac_row[tid][0];
    float *ac1 = g_pk_attn_ac_row[tid][1];
    float *bd0 = g_pk_attn_bd_row[tid][0] + ROAR_PK_HMX_BD_GUARD;
    float *bd1 = g_pk_attn_bd_row[tid][1] + ROAR_PK_HMX_BD_GUARD;
    float *sr0 = g_pk_attn_s_row[tid][0];
    float *sr1 = g_pk_attn_s_row[tid][1];

    /* Zero left/right guard bands once per thread so unaligned BD loads are always in-bounds. */
    *((HVX_Vector *)(void *)(bd0 - ROAR_PK_HMX_BD_GUARD)) = v_zero;
    *((HVX_Vector *)(void *)(bd1 - ROAR_PK_HMX_BD_GUARD)) = v_zero;
    *((HVX_Vector *)(void *)(bd0 + p_pad)) = v_zero;
    *((HVX_Vector *)(void *)(bd1 + p_pad)) = v_zero;

    const uint32_t pairs_per_head = nm * 16u;
    for (uint32_t idx = start; idx < end; idx++) {
        uint32_t lh = idx / pairs_per_head;
        uint32_t rem = idx - lh * pairs_per_head;
        uint32_t mt = rem >> 4;
        uint32_t r1_half = rem & 15u;
        uint32_t q0 = mt * 32u + r1_half * 2u;
        uint32_t q1 = q0 + 1u;

        uint16_t *pa_mt = j->pa_base + ((size_t)lh * nm + mt) * nm * ROAR_HMX_TILE_ELMS;
        if (q0 >= t_enc) {
            for (uint32_t kt = 0u; kt < nm; kt++) {
                ((HVX_Vector *)(void *)(pa_mt + (size_t)kt * ROAR_HMX_TILE_ELMS))[r1_half] = v_zero;
            }
            continue;
        }

        int has_q1 = (q1 < t_enc);
        uint32_t ks0 = 0u, ke0 = 0u, ks1 = 0u, ke1 = 0u;
        roar_pk_attn_window(a, q0, tv, &ks0, &ke0);
        int valid_q0 = (tv > 0u && ks0 < ke0);
        int valid_q1 = 0;
        if (has_q1) {
            roar_pk_attn_window(a, q1, tv, &ks1, &ke1);
            valid_q1 = (tv > 0u && ks1 < ke1);
        }
        if (!valid_q0 && !valid_q1) {
            for (uint32_t kt = 0u; kt < nm; kt++) {
                ((HVX_Vector *)(void *)(pa_mt + (size_t)kt * ROAR_HMX_TILE_ELMS))[r1_half] = v_zero;
            }
            continue;
        }

        /* 3a. Unpack AC row pair (q0, q1) via 1-insn roar_hvx_hmx_f16_to_qf32_pair into DDR. */
        const uint16_t *ac_mt = j->ac_base + ((size_t)lh * nm + mt) * nm * ROAR_HMX_TILE_ELMS;
        HVX_Vector v_squ0 = roar_hvx_vsplat_f32(g_pk_attn_squ[lh][q0] * scale);
        HVX_Vector v_squ1 = roar_hvx_vsplat_f32(has_q1 ? (g_pk_attn_squ[lh][q1] * scale) : 0.0f);
        for (uint32_t nt = 0u; nt < nm; nt++) {
            const HVX_Vector *tile = (const HVX_Vector *)(const void *)(ac_mt + (size_t)nt * ROAR_HMX_TILE_ELMS);
            HVX_VectorPair pq = roar_hvx_hmx_f16_to_qf32_pair(tile[r1_half]);
            HVX_Vector v_sk = *(const HVX_Vector *)(const void *)(g_pk_attn_sk[lh] + nt * 32u);
            HVX_Vector s0 = Q6_Vqf32_vmpy_VsfVsf(v_sk, v_squ0);
            HVX_Vector s1 = Q6_Vqf32_vmpy_VsfVsf(v_sk, v_squ1);
            *((HVX_Vector *)(void *)(ac0 + nt * 32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(pq), s0));
            *((HVX_Vector *)(void *)(ac1 + nt * 32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(pq), s1));
        }

        /* 3b. Unpack BD row pair (q0, q1) via 1-insn roar_hvx_hmx_f16_to_qf32_pair into DDR. */
        const uint16_t *bd_mt = j->bd_base + ((size_t)lh * nm + mt) * np * ROAR_HMX_TILE_ELMS;
        HVX_Vector v_sqv0 = roar_hvx_vsplat_f32(g_pk_attn_sqv[lh][q0] * scale);
        HVX_Vector v_sqv1 = roar_hvx_vsplat_f32(has_q1 ? (g_pk_attn_sqv[lh][q1] * scale) : 0.0f);
        for (uint32_t nt = 0u; nt < np; nt++) {
            const HVX_Vector *tile = (const HVX_Vector *)(const void *)(bd_mt + (size_t)nt * ROAR_HMX_TILE_ELMS);
            HVX_VectorPair pq = roar_hvx_hmx_f16_to_qf32_pair(tile[r1_half]);
            HVX_Vector v_sp = *(const HVX_Vector *)(const void *)(g_pk_attn_sp[lh] + nt * 32u);
            HVX_Vector s0 = Q6_Vqf32_vmpy_VsfVsf(v_sp, v_sqv0);
            HVX_Vector s1 = Q6_Vqf32_vmpy_VsfVsf(v_sp, v_sqv1);
            *((HVX_Vector *)(void *)(bd0 + nt * 32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(pq), s0));
            *((HVX_Vector *)(void *)(bd1 + nt * 32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(pq), s1));
        }

        /* 3c. Combine shifted scores S[q, k] = AC[q, k] + BD[q, p_base + k - q] and find max. */
        float m0 = -1e30f;
        float m1 = -1e30f;
        for (uint32_t kt = 0u; kt < nm; kt++) {
            uint32_t kb = kt * 32u;
            HVX_Vector v_s0 = v_neg_inf;
            if (valid_q0) {
                uint32_t lo0 = (kb < ks0) ? (ks0 - kb) : 0u;
                uint32_t hi0 = (ke0 > kb) ? (ke0 - kb) : 0u;
                if (lo0 < 32u && hi0 > 0u && lo0 < hi0) {
                    int32_t off0 = (int32_t)p_base + (int32_t)kb - (int32_t)q0;
                    HVX_Vector vb0 = (off0 >= -(int32_t)ROAR_PK_HMX_BD_GUARD && off0 < (int32_t)pos_len)
                                         ? *(const HVX_UVector *)(const void *)(bd0 + off0)
                                         : v_zero;
                    HVX_Vector va0 = *(const HVX_Vector *)(const void *)(ac0 + kb);
                    v_s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(va0, vb0));
                    if (lo0 > 0u || hi0 < 32u) {
                        v_s0 = Q6_V_vmux_QVV(roar_pk_q_range32(lo0, hi0), v_s0, v_neg_inf);
                    }
                    float mb0 = roar_hvx_max32_sf(v_s0);
                    if (mb0 > m0) m0 = mb0;
                }
            }
            *((HVX_Vector *)(void *)(sr0 + kb)) = v_s0;

            HVX_Vector v_s1 = v_neg_inf;
            if (valid_q1) {
                uint32_t lo1 = (kb < ks1) ? (ks1 - kb) : 0u;
                uint32_t hi1 = (ke1 > kb) ? (ke1 - kb) : 0u;
                if (lo1 < 32u && hi1 > 0u && lo1 < hi1) {
                    int32_t off1 = (int32_t)p_base + (int32_t)kb - (int32_t)q1;
                    HVX_Vector vb1 = (off1 >= -(int32_t)ROAR_PK_HMX_BD_GUARD && off1 < (int32_t)pos_len)
                                         ? *(const HVX_UVector *)(const void *)(bd1 + off1)
                                         : v_zero;
                    HVX_Vector va1 = *(const HVX_Vector *)(const void *)(ac1 + kb);
                    v_s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(va1, vb1));
                    if (lo1 > 0u || hi1 < 32u) {
                        v_s1 = Q6_V_vmux_QVV(roar_pk_q_range32(lo1, hi1), v_s1, v_neg_inf);
                    }
                    float mb1 = roar_hvx_max32_sf(v_s1);
                    if (mb1 > m1) m1 = mb1;
                }
            }
            *((HVX_Vector *)(void *)(sr1 + kb)) = v_s1;
        }

        /* 3d. 2-row interleaved HVX expf(s - m) across all key tiles. */
        HVX_Vector v_m0 = roar_hvx_vsplat_f32(m0);
        HVX_Vector v_m1 = roar_hvx_vsplat_f32(m1);
        HVX_Vector v_sum0 = v_zero;
        HVX_Vector v_sum1 = v_zero;
        for (uint32_t kt = 0u; kt < nm; kt++) {
            uint32_t kb = kt * 32u;
            HVX_Vector d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(*(const HVX_Vector *)(const void *)(sr0 + kb), v_m0));
            HVX_Vector d1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(*(const HVX_Vector *)(const void *)(sr1 + kb), v_m1));
            HVX_Vector e0, e1;
            roar_hvx_expf_le0_sf_pair(d0, d1, &e0, &e1);
            if (!valid_q0) {
                e0 = v_zero;
            } else {
                uint32_t lo0 = (kb < ks0) ? (ks0 - kb) : 0u;
                uint32_t hi0 = (ke0 > kb) ? (ke0 - kb) : 0u;
                if (lo0 >= 32u || hi0 == 0u || lo0 >= hi0) {
                    e0 = v_zero;
                } else if (lo0 > 0u || hi0 < 32u) {
                    e0 = Q6_V_vmux_QVV(roar_pk_q_range32(lo0, hi0), e0, v_zero);
                }
            }
            if (!valid_q1) {
                e1 = v_zero;
            } else {
                uint32_t lo1 = (kb < ks1) ? (ks1 - kb) : 0u;
                uint32_t hi1 = (ke1 > kb) ? (ke1 - kb) : 0u;
                if (lo1 >= 32u || hi1 == 0u || lo1 >= hi1) {
                    e1 = v_zero;
                } else if (lo1 > 0u || hi1 < 32u) {
                    e1 = Q6_V_vmux_QVV(roar_pk_q_range32(lo1, hi1), e1, v_zero);
                }
            }
            v_sum0 = Q6_Vqf32_vadd_Vqf32Vsf(v_sum0, e0);
            v_sum1 = Q6_Vqf32_vadd_Vqf32Vsf(v_sum1, e1);
            *((HVX_Vector *)(void *)(sr0 + kb)) = e0;
            *((HVX_Vector *)(void *)(sr1 + kb)) = e1;
        }

        float sum0 = valid_q0 ? roar_hvx_hsum_qf32(v_sum0) : 0.0f;
        float sum1 = valid_q1 ? roar_hvx_hsum_qf32(v_sum1) : 0.0f;
        HVX_Vector v_inv0 = roar_hvx_vsplat_f32((valid_q0 && sum0 > 0.0f) ? (1.0f / sum0) : 0.0f);
        HVX_Vector v_inv1 = roar_hvx_vsplat_f32((valid_q1 && sum1 > 0.0f) ? (1.0f / sum1) : 0.0f);

        /* 3e. Normalize & pack P_attn directly into FP16 HMX activation tiles in VTCM. */
        uint32_t kt = 0u;
        for (; kt + 1u < nm; kt += 2u) {
            uint32_t kb0 = kt * 32u;
            uint32_t kb1 = kb0 + 32u;
            HVX_Vector v0_hf = roar_hvx_qf32_to_f16(
                Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(sr0 + kb0), v_inv0),
                Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(sr0 + kb1), v_inv0));
            HVX_Vector v1_hf = roar_hvx_qf32_to_f16(
                Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(sr1 + kb0), v_inv1),
                Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(sr1 + kb1), v_inv1));
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
            ((HVX_Vector *)(void *)(pa_mt + (size_t)(kt + 0u) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
            ((HVX_Vector *)(void *)(pa_mt + (size_t)(kt + 1u) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_hi_W(vp);
        }
        if (kt < nm) {
            uint32_t kb0 = kt * 32u;
            HVX_Vector v0_hf = roar_hvx_qf32_to_f16(
                Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(sr0 + kb0), v_inv0), v_zero);
            HVX_Vector v1_hf = roar_hvx_qf32_to_f16(
                Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(sr1 + kb0), v_inv1), v_zero);
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
            ((HVX_Vector *)(void *)(pa_mt + (size_t)kt * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
        }
    }
}

static ROAR_NOINLINE void roar_pk_hmx_attn_phase5_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_pk_hmx_attn_job_t *j = (const roar_pk_hmx_attn_job_t *)arg;
    const roar_pk_attn_arg_t *a = j->aa;
    const uint32_t t_enc = a->t_enc;
    const uint32_t dm = a->d_model;
    const uint32_t hd = a->head_dim;
    const uint32_t nm = j->nm;
    const uint32_t nk = j->nk;

    for (uint32_t idx = start; idx < end; idx++) {
        uint32_t lh = idx / nm;
        uint32_t mt = idx - lh * nm;
        uint32_t h = j->h0 + lh;
        uint32_t h_off = h * hd;
        uint32_t q_base = mt * 32u;
        uint32_t q_rem = (q_base < t_enc) ? (t_enc - q_base) : 0u;
        if (q_rem > 32u) q_rem = 32u;
        if (q_rem == 0u) continue;
        uint32_t q_full = q_rem & ~1u;

        const uint16_t *o_mt = j->o_base + ((size_t)lh * nm + mt) * nk * ROAR_HMX_TILE_ELMS;
        for (uint32_t nt = 0u; nt < nk; nt++) {
            const HVX_Vector *tile = (const HVX_Vector *)(const void *)(o_mt + (size_t)nt * ROAR_HMX_TILE_ELMS);
            HVX_Vector v_sv = *(const HVX_Vector *)(const void *)(g_pk_attn_sv[lh] + nt * 32u);
            HVX_Vector v_sv_q = Q6_Vqf32_vadd_VsfVsf(v_sv, Q6_V_vzero());
            uint32_t d_off = h_off + nt * 32u;

            for (uint32_t lm = 0u; lm < q_full; lm += 2u) {
                HVX_VectorPair pq = roar_hvx_hmx_f16_to_qf32_pair(tile[lm >> 1]);
                float *yr0 = a->out + (size_t)(q_base + lm) * dm + d_off;
                float *yr1 = yr0 + dm;
                *((HVX_UVector *)(void *)yr0) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(pq), v_sv_q));
                *((HVX_UVector *)(void *)yr1) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(pq), v_sv_q));
            }
            if (q_rem & 1u) {
                HVX_VectorPair pq = roar_hvx_hmx_f16_to_qf32_pair(tile[q_full >> 1]);
                float *yr0 = a->out + (size_t)(q_base + q_full) * dm + d_off;
                *((HVX_UVector *)(void *)yr0) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(pq), v_sv_q));
            }
        }
    }
}

static ROAR_NOINLINE int roar_pk_hmx_attn_f32(const roar_pk_attn_arg_t *a) {
    if (!a || !roar_hmx_attn_enabled()) return 0;
    const uint32_t nh = a->n_heads;
    const uint32_t hd = a->head_dim;
    const uint32_t t_enc = a->t_enc;
    const uint32_t tv = (a->t_valid < t_enc) ? a->t_valid : t_enc;
    const uint32_t pos_len = a->pos_len;
    if (nh == 0u || hd == 0u || hd > ROAR_PK_HMX_MAX_HD || (hd & 31u) != 0u) return 0;
    if (t_enc == 0u || tv == 0u || pos_len == 0u) return 0;

    const uint32_t nm = (t_enc + 31u) >> 5;
    const uint32_t np = (pos_len + 31u) >> 5;
    const uint32_t m_pad = nm << 5;
    const uint32_t p_pad = np << 5;
    if (m_pad > ROAR_PK_HMX_MAX_T_PAD || p_pad > ROAR_PK_HMX_MAX_P_PAD) return 0;

    const uint32_t nk = hd >> 5;
    const uint32_t nk_al = (nk + 1u) & ~1u; /* even for 4096 B-aligned pair vscatter */

    uint8_t *pool = roar_vtcm_ptr(VTCM_HMX_POOL_OFF);
    if (!pool || roar_vtcm_bytes() < VTCM_HMX_POOL_OFF + VTCM_HMX_POOL_BYTES) return 0;
    const void *bias_tile = pool;
    uint8_t *arena = pool + ROAR_HMX_BIAS_BYTES;
    const uint64_t avail = (uint64_t)(VTCM_HMX_POOL_BYTES - ROAR_HMX_BIAS_BYTES);

    const uint64_t qu_1h = (uint64_t)nm * nk_al * ROAR_HMX_TILE_BYTES;
    const uint64_t p_1h  = (uint64_t)np * nk_al * ROAR_HMX_TILE_BYTES;
    const uint64_t v_1h  = (uint64_t)nm * nk    * ROAR_HMX_TILE_BYTES;
    const uint64_t ac_1h = (uint64_t)nm * nm    * ROAR_HMX_TILE_BYTES;
    const uint64_t bd_1h = (uint64_t)nm * np    * ROAR_HMX_TILE_BYTES;

    /* Find largest head batch size that fits all 7 buffers (4096 B-aligned starts) in VTCM pool. */
    uint32_t max_hc = (nh < ROAR_PK_HMX_MAX_HEADS) ? nh : ROAR_PK_HMX_MAX_HEADS;
    uint32_t h_chunk = 0u;
    uint64_t qu_b = 0u, qv_b = 0u, k_b = 0u, p_b = 0u, v_b = 0u, ac_b = 0u, bd_b = 0u;
    uint64_t off_qv = 0u, off_k = 0u, off_p = 0u, off_v = 0u, off_ac = 0u, off_bd = 0u;
    for (uint32_t hc = max_hc; hc >= 1u; hc--) {
        uint64_t _qu = ROAR_ALIGN_UP((uint64_t)hc * qu_1h, 4096u);
        uint64_t _qv = _qu;
        uint64_t _k  = _qu;
        uint64_t _p  = ROAR_ALIGN_UP((uint64_t)hc * p_1h,  4096u);
        uint64_t _v  = ROAR_ALIGN_UP((uint64_t)hc * v_1h,  4096u);
        uint64_t _ac = ROAR_ALIGN_UP((uint64_t)hc * ac_1h, 4096u);
        uint64_t _bd = ROAR_ALIGN_UP((uint64_t)hc * bd_1h, 4096u);
        uint64_t _o_qv = _qu;
        uint64_t _o_k  = _o_qv + _qv;
        uint64_t _o_p  = _o_k + _k;
        uint64_t _o_v  = _o_p + _p;
        uint64_t _o_ac = _o_v + _v;
        uint64_t _o_bd = _o_ac + _ac;
        uint64_t total = _o_bd + _bd;
        uint64_t pa_need = (uint64_t)hc * ac_1h;
        uint64_t o_need  = (uint64_t)hc * v_1h;
        if (total <= avail && pa_need <= _o_v && o_need <= (_ac + _bd)) {
            h_chunk = hc;
            qu_b = _qu; qv_b = _qv; k_b = _k; p_b = _p; v_b = _v; ac_b = _ac; bd_b = _bd;
            off_qv = _o_qv; off_k = _o_k; off_p = _o_p; off_v = _o_v; off_ac = _o_ac; off_bd = _o_bd;
            break;
        }
    }
    (void)qu_b; (void)qv_b; (void)k_b; (void)p_b; (void)v_b; (void)ac_b; (void)bd_b;
    if (h_chunk == 0u) return 0;

    uint16_t *qu_base = (uint16_t *)(void *)arena;
    uint16_t *qv_base = (uint16_t *)(void *)(arena + off_qv);
    uint16_t *k_base  = (uint16_t *)(void *)(arena + off_k);
    uint16_t *p_base  = (uint16_t *)(void *)(arena + off_p);
    uint16_t *v_base  = (uint16_t *)(void *)(arena + off_v);
    uint16_t *ac_base = (uint16_t *)(void *)(arena + off_ac);
    uint16_t *bd_base = (uint16_t *)(void *)(arena + off_bd);
    /* Safe buffer reuse across barriers:
     *   Phase 3 writes P_attn into [qu_base..v_base) after Q_u, Q_v, K, P are dead.
     *   Phase 4 writes O into [ac_base..end) after AC and BD are dead. */
    uint16_t *pa_base = qu_base;
    uint16_t *o_base  = ac_base;

    for (uint32_t h0 = 0u; h0 < nh; h0 += h_chunk) {
        uint32_t hc = nh - h0;
        if (hc > h_chunk) hc = h_chunk;

        roar_pk_hmx_attn_job_t j;
        j.aa = a;
        j.qu_base = qu_base; j.qv_base = qv_base;
        j.k_base = k_base;   j.p_base = p_base;   j.v_base = v_base;
        j.ac_base = ac_base; j.bd_base = bd_base;
        j.pa_base = pa_base; j.o_base = o_base;
        j.h0 = h0; j.h_chunk = hc;
        j.tv = tv; j.nm = nm; j.np = np; j.nk = nk; j.nk_al = nk_al;
        j.m_pad = m_pad; j.p_pad = p_pad;

        /* Phase 1 (4 threads parallel): pack Q_u, Q_v, K, P, V. */
        if (hc >= 2u) {
            roar_parallel_for(hc, roar_pk_hmx_attn_phase1_worker, &j);
        } else {
            roar_pk_hmx_attn_phase1_worker(0u, 1u, 0u, hc, &j);
        }

        /* Phase 2 (Thread 0 ONLY): batched HMX AC = Q_u @ K^T and BD = Q_v @ P^T. */
        uint16_t *last_out = NULL;
        for (uint32_t lh = 0u; lh < hc; lh++) {
            const uint16_t *qu_h = qu_base + (size_t)lh * nm * nk_al * ROAR_HMX_TILE_ELMS;
            const uint16_t *k_h  = k_base  + (size_t)lh * nm * nk_al * ROAR_HMX_TILE_ELMS;
            uint16_t       *ac_h = ac_base + (size_t)lh * nm * nm    * ROAR_HMX_TILE_ELMS;
            for (uint32_t mt = 0u; mt < nm; mt++) {
                const uint16_t *act_mt = qu_h + (size_t)mt * nk_al * ROAR_HMX_TILE_ELMS;
                for (uint32_t nt = 0u; nt < nm; nt++) {
                    const uint16_t *wgt_nt = k_h + (size_t)nt * nk_al * ROAR_HMX_TILE_ELMS;
                    uint16_t *out_mn = ac_h + ((size_t)mt * nm + nt) * ROAR_HMX_TILE_ELMS;
                    roar_hmx_matmul_tile_f16_nowait(bias_tile, act_mt, wgt_nt, out_mn, nk);
                    last_out = out_mn;
                }
            }
            const uint16_t *qv_h = qv_base + (size_t)lh * nm * nk_al * ROAR_HMX_TILE_ELMS;
            const uint16_t *p_h  = p_base  + (size_t)lh * np * nk_al * ROAR_HMX_TILE_ELMS;
            uint16_t       *bd_h = bd_base + (size_t)lh * nm * np    * ROAR_HMX_TILE_ELMS;
            for (uint32_t mt = 0u; mt < nm; mt++) {
                const uint16_t *act_mt = qv_h + (size_t)mt * nk_al * ROAR_HMX_TILE_ELMS;
                for (uint32_t nt = 0u; nt < np; nt++) {
                    const uint16_t *wgt_nt = p_h + (size_t)nt * nk_al * ROAR_HMX_TILE_ELMS;
                    uint16_t *out_mn = bd_h + ((size_t)mt * np + nt) * ROAR_HMX_TILE_ELMS;
                    roar_hmx_matmul_tile_f16_nowait(bias_tile, act_mt, wgt_nt, out_mn, nk);
                    last_out = out_mn;
                }
            }
        }
        if (last_out) roar_hmx_wait_tile(last_out);

        /* Phase 3 (4 threads parallel): combine AC + shifted BD, HVX softmax, pack P_attn. */
        uint32_t total_pairs = hc * nm * 16u;
        roar_parallel_for(total_pairs, roar_pk_hmx_attn_phase3_worker, &j);

        /* Phase 4 (Thread 0 ONLY): batched HMX O = P_attn @ V. */
        last_out = NULL;
        for (uint32_t lh = 0u; lh < hc; lh++) {
            const uint16_t *pa_h = pa_base + (size_t)lh * nm * nm * ROAR_HMX_TILE_ELMS;
            const uint16_t *v_h  = v_base  + (size_t)lh * nk * nm * ROAR_HMX_TILE_ELMS;
            uint16_t       *o_h  = o_base  + (size_t)lh * nm * nk * ROAR_HMX_TILE_ELMS;
            for (uint32_t mt = 0u; mt < nm; mt++) {
                const uint16_t *act_mt = pa_h + (size_t)mt * nm * ROAR_HMX_TILE_ELMS;
                for (uint32_t nt = 0u; nt < nk; nt++) {
                    const uint16_t *wgt_nt = v_h + (size_t)nt * nm * ROAR_HMX_TILE_ELMS;
                    uint16_t *out_mn = o_h + ((size_t)mt * nk + nt) * ROAR_HMX_TILE_ELMS;
                    roar_hmx_matmul_tile_f16_nowait(bias_tile, act_mt, wgt_nt, out_mn, nm);
                    last_out = out_mn;
                }
            }
        }
        if (last_out) roar_hmx_wait_tile(last_out);

        /* Phase 5 (4 threads parallel): unpack O to s.attn_out. */
        uint32_t total_mt = hc * nm;
        roar_parallel_for(total_mt, roar_pk_hmx_attn_phase5_worker, &j);
    }

    return 1;
}
#endif /* ROAR_HVX_HELPERS_DEFINED */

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

static float g_pk_dw_wt[32u * 2048u] __attribute__((aligned(128)));

typedef struct {
    const float *x;
    const float *w_t;
    const float *dw_b;
    const float *ln_w;
    const float *ln_b;
    float       *out;
    float        eps;
    float        inv_c;
    uint32_t     t_valid;
    uint32_t     channels;
    uint32_t     kernel;
    uint32_t     pad_left;
} roar_pk_dw_ln_silu_arg_t;

#ifdef ROAR_HVX_HELPERS_DEFINED
static void roar_pk_dw_ln_silu_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_pk_dw_ln_silu_arg_t *a = (const roar_pk_dw_ln_silu_arg_t *)arg;
    const float *x = a->x;
    const float *w_t = a->w_t;
    const float *dw_b = a->dw_b;
    const float *ln_w = a->ln_w;
    const float *ln_b = a->ln_b;
    uint32_t tv = a->t_valid;
    uint32_t C = a->channels;
    uint32_t K = a->kernel;
    uint32_t pad = a->pad_left;
    float eps = a->eps;
    float inv_c = a->inv_c;
    const HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t t = start; t < end; t++) {
#ifdef ROAR_DSP_MATH_INC
        if (t + 2u < end && C >= 256u) {
            roar_l2fetch_1d(x + (size_t)(t + 2u) * C, C * 4u);
        }
#endif
        float *row = a->out + (size_t)t * C;
        uint32_t k_start = (pad > t) ? (pad - t) : 0u;
        uint32_t k_end = K;
        if (tv + pad > t) {
            uint32_t rem = tv + pad - t;
            if (rem < k_end) k_end = rem;
        } else {
            k_end = 0u;
        }

        /* Pass 1: fused DW Conv1d + mean sum */
        HVX_Vector v_sum = v_zero;
        for (uint32_t c = 0u; c < C; c += 32u) {
            HVX_Vector vacc = dw_b
                ? Q6_Vqf32_vadd_VsfVsf(*(const HVX_UVector *)(const void *)(dw_b + c), v_zero)
                : v_zero;
            for (uint32_t j = k_start; j < k_end; j++) {
                uint32_t ti = t + j - pad;
                HVX_Vector vx = *(const HVX_UVector *)(const void *)(x + (size_t)ti * C + c);
                HVX_Vector vw = *(const HVX_Vector *)(const void *)(w_t + (size_t)j * C + c);
                vacc = Q6_Vqf32_vadd_Vqf32Vqf32(vacc, Q6_Vqf32_vmpy_VsfVsf(vx, vw));
            }
            HVX_Vector vy = Q6_Vsf_equals_Vqf32(vacc);
            *((HVX_UVector *)(void *)(row + c)) = vy;
            v_sum = Q6_Vqf32_vadd_Vqf32Vsf(v_sum, vy);
        }
        float mean = roar_hvx_hsum_qf32(v_sum) * inv_c;

        /* Pass 2: variance */
        HVX_Vector v_mean = roar_hvx_vsplat_f32(mean);
        HVX_Vector v_var = v_zero;
        for (uint32_t c = 0u; c < C; c += 32u) {
            HVX_Vector vy = *(const HVX_UVector *)(const void *)(row + c);
            HVX_Vector vd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vy, v_mean));
            v_var = Q6_Vqf32_vadd_Vqf32Vqf32(v_var, Q6_Vqf32_vmpy_VsfVsf(vd, vd));
        }
        float inv_std = 1.0f / ROAR_SP_SQRTF(roar_hvx_hsum_qf32(v_var) * inv_c + eps);

        /* Pass 3: affine LayerNorm + 2-vector interleaved SiLU */
        HVX_Vector v_inv = roar_hvx_vsplat_f32(inv_std);
        uint32_t c = 0u;
        for (; c + 64u <= C; c += 64u) {
            HVX_Vector vy0 = *(const HVX_UVector *)(const void *)(row + c);
            HVX_Vector vy1 = *(const HVX_UVector *)(const void *)(row + c + 32u);
            HVX_Vector vg0 = *(const HVX_UVector *)(const void *)(ln_w + c);
            HVX_Vector vg1 = *(const HVX_UVector *)(const void *)(ln_w + c + 32u);
            HVX_Vector vb0 = *(const HVX_UVector *)(const void *)(ln_b + c);
            HVX_Vector vb1 = *(const HVX_UVector *)(const void *)(ln_b + c + 32u);
            HVX_Vector vn0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vy0, v_mean)), v_inv));
            HVX_Vector vn1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vy1, v_mean)), v_inv));
            HVX_Vector vl0 = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vn0, vg0), vb0));
            HVX_Vector vl1 = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vn1, vg1), vb1));
            HVX_Vector vo0, vo1;
            roar_pk_hvx_silu_sf_pair(vl0, vl1, &vo0, &vo1);
            *((HVX_UVector *)(void *)(row + c))       = vo0;
            *((HVX_UVector *)(void *)(row + c + 32u)) = vo1;
        }
        for (; c < C; c += 32u) {
            HVX_Vector vy = *(const HVX_UVector *)(const void *)(row + c);
            HVX_Vector vg = *(const HVX_UVector *)(const void *)(ln_w + c);
            HVX_Vector vb = *(const HVX_UVector *)(const void *)(ln_b + c);
            HVX_Vector vd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vy, v_mean));
            HVX_Vector vn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vd, v_inv));
            HVX_Vector vy_ln = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vn, vg), vb));
            *((HVX_UVector *)(void *)(row + c)) = roar_hvx_silu_sf(vy_ln);
        }
    }
}
#endif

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

#ifdef ROAR_HVX_HELPERS_DEFINED
    if ((channels & 31u) == 0u && kernel <= 32u && channels <= 2048u && ln_w && ln_b) {
        for (uint32_t j = 0u; j < kernel; j++) {
            float *wt_row = g_pk_dw_wt + (size_t)j * channels;
            for (uint32_t c = 0u; c < channels; c++) {
                wt_row[c] = dw_w[(size_t)c * kernel + j];
            }
        }
        roar_pk_dw_ln_silu_arg_t a;
        a.x = x;
        a.w_t = g_pk_dw_wt;
        a.dw_b = dw_b;
        a.ln_w = ln_w;
        a.ln_b = ln_b;
        a.out = out;
        a.eps = eps;
        a.inv_c = 1.0f / (float)channels;
        a.t_valid = tv;
        a.channels = channels;
        a.kernel = kernel;
        a.pad_left = pad_left;
        if (tv >= 4u) {
            roar_parallel_for(tv, roar_pk_dw_ln_silu_worker, &a);
        } else {
            roar_pk_dw_ln_silu_worker(0u, 1u, 0u, tv, &a);
        }
        return;
    }
#endif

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
    uint64_t tk_qkv = 0u, tk_attn = 0u, tk_conv = 0u, tk_ffn = 0u, tk_norm = 0u, tk_other = 0u;
    uint64_t ts0 = roar_qtimer_now();
    roar_pk_fill_rel_pos_emb(d, pos_len, zero_idx, s.pos_emb);
    tk_other += roar_qtimer_now() - ts0;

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
        uint64_t ta = roar_qtimer_now();
        roar_pk_layer_norm_rows_f32(
            s.x, roar_pk_vec_ptr(m, &b->norm_ff1_w), roar_pk_vec_ptr(m, &b->norm_ff1_b),
            eps, t_enc, d, s.h);
        uint64_t tb = roar_qtimer_now();
        tk_norm += tb - ta;
        roar_pk_linear_f32(m, &b->ff1_lin1_w, &b->ff1_lin1_b, s.h, t_enc, s.ff_mid, allow_hmx, use_udma);
        roar_pk_silu_inplace_f32(s.ff_mid, t_enc * d_ff);
        roar_pk_linear_f32(m, &b->ff1_lin2_w, &b->ff1_lin2_b, s.ff_mid, t_enc, s.ff_out, allow_hmx, use_udma);
        roar_add_scaled_inplace_f32(s.x, s.ff_out, 0.5f, t_enc * d);
        uint64_t tc = roar_qtimer_now();
        tk_ffn += tc - tb;

        /* 3b. RelPosMHSA */
        roar_pk_layer_norm_rows_f32(
            s.x, roar_pk_vec_ptr(m, &b->norm_attn_w), roar_pk_vec_ptr(m, &b->norm_attn_b),
            eps, t_enc, d, s.h);
        ta = roar_qtimer_now();
        tk_norm += ta - tc;
        roar_pk_linear_f32(m, &b->attn_q_w, &b->attn_q_b, s.h, t_enc, s.q, allow_hmx, use_udma);
        roar_pk_linear_f32(m, &b->attn_k_w, &b->attn_k_b, s.h, t_enc, s.k, allow_hmx, use_udma);
        roar_pk_linear_f32(m, &b->attn_v_w, &b->attn_v_b, s.h, t_enc, s.v, allow_hmx, use_udma);
        roar_pk_linear_f32(m, &b->attn_pos_w, NULL, s.pos_emb, pos_len, s.p_proj, allow_hmx, use_udma);
        tb = roar_qtimer_now();
        tk_qkv += tb - ta;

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
        aa.pos_len = pos_len;
        aa.n_heads = nh;
        aa.head_dim = hd;
        aa.d_model = d;
        aa.w_left = w_left;
        aa.w_right = w_right;
        aa.p_base = zero_idx;
        aa.slice_bytes = 0u;
        aa.is_local = is_local;
        aa.scale = attn_scale;
#ifdef ROAR_HVX_HELPERS_DEFINED
        int used_vtcm_attn = 0;
        if (allow_hmx) {
            used_vtcm_attn = roar_pk_hmx_attn_f32(&aa);
        }
        if (!used_vtcm_attn && hd > 0u && hd <= ROAR_PK_MAX_HD && (hd & 31u) == 0u && nh >= 2u && pos_len > 0u && t_valid > 0u) {
            uint8_t *pool = roar_vtcm_ptr(VTCM_HMX_POOL_OFF);
            if (pool && roar_vtcm_bytes() >= VTCM_HMX_POOL_OFF + VTCM_HMX_POOL_BYTES) {
                uint32_t n_thr = g_ctx.n_threads;
                if (n_thr == 0u) n_thr = 1u;
                if (n_thr > ROAR_MAX_WORKERS) n_thr = ROAR_MAX_WORKERS;
                uint32_t pool_avail = VTCM_HMX_POOL_BYTES - ROAR_HMX_BIAS_BYTES;
                uint32_t slice_bytes = (pool_avail / n_thr) & ~4095u;
                uint32_t tv_cl = (t_valid < t_enc) ? t_valid : t_enc;
                uint64_t k_b = ROAR_ALIGN_UP((uint64_t)tv_cl * hd * 4u, 128u);
                uint64_t v_b = k_b;
                uint64_t p_b = ROAR_ALIGN_UP((uint64_t)pos_len * hd * 4u, 128u);
                if (k_b + v_b + p_b <= (uint64_t)slice_bytes) {
                    aa.slice_bytes = slice_bytes;
                    roar_parallel_for(nh, roar_pk_attn_head_vtcm_worker, &aa);
                    used_vtcm_attn = 1;
                }
            }
        }
        if (!used_vtcm_attn) {
            roar_parallel_for(nh * t_enc, roar_pk_attn_worker, &aa);
        }
#else
        roar_parallel_for(nh * t_enc, roar_pk_attn_worker, &aa);
#endif
        tc = roar_qtimer_now();
        tk_attn += tc - tb;

        roar_pk_linear_f32(m, &b->attn_out_w, &b->attn_out_b, s.attn_out, t_enc, s.ff_out, allow_hmx, use_udma);
        roar_add_scaled_inplace_f32(s.x, s.ff_out, 1.0f, t_enc * d);
        ta = roar_qtimer_now();
        tk_qkv += ta - tc;

        /* 3c. Conv module: LN -> PW1 -> GLU -> DW -> BN/LN -> SiLU -> PW2 -> residual */
        roar_pk_layer_norm_rows_f32(
            s.x, roar_pk_vec_ptr(m, &b->norm_conv_w), roar_pk_vec_ptr(m, &b->norm_conv_b),
            eps, t_enc, d, s.h);
        tb = roar_qtimer_now();
        tk_norm += tb - ta;
        roar_pk_linear_f32(m, &b->conv_pw1_w, &b->conv_pw1_b, s.h, t_enc, s.conv_pw1, allow_hmx, use_udma);
        roar_pk_glu_rows_f32(s.conv_pw1, t_enc, d, s.conv_glu);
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
        tc = roar_qtimer_now();
        tk_conv += tc - tb;

        /* 3d. Macaron FF2: x += 0.5 * lin2(SiLU(lin1(LN(x)))) */
        roar_pk_layer_norm_rows_f32(
            s.x, roar_pk_vec_ptr(m, &b->norm_ff2_w), roar_pk_vec_ptr(m, &b->norm_ff2_b),
            eps, t_enc, d, s.h);
        ta = roar_qtimer_now();
        tk_norm += ta - tc;
        roar_pk_linear_f32(m, &b->ff2_lin1_w, &b->ff2_lin1_b, s.h, t_enc, s.ff_mid, allow_hmx, use_udma);
        roar_pk_silu_inplace_f32(s.ff_mid, t_enc * d_ff);
        roar_pk_linear_f32(m, &b->ff2_lin2_w, &b->ff2_lin2_b, s.ff_mid, t_enc, s.ff_out, allow_hmx, use_udma);
        roar_add_scaled_inplace_f32(s.x, s.ff_out, 0.5f, t_enc * d);
        tb = roar_qtimer_now();
        tk_ffn += tb - ta;

        /* 3e. Block norm_out LayerNorm (in-place) */
        roar_pk_layer_norm_rows_f32(
            s.x, roar_pk_vec_ptr(m, &b->norm_out_w), roar_pk_vec_ptr(m, &b->norm_out_b),
            eps, t_enc, d, s.x);
        tc = roar_qtimer_now();
        tk_norm += tc - tb;

        roar_pk_maybe_dump_f32(in, out, s.x, t_enc * d);
    }

    uint64_t t2 = roar_qtimer_now();
    out->enc_us = roar_qtimer_us(t2 - t1);

    /* 4. Copy valid [t_valid, d_model] rows to enc_out */
    roar_copy_f32(enc_out, s.x, t_valid * d);
    tk_other += roar_qtimer_now() - t2;
    roar_pk_maybe_dump_f32(in, out, enc_out, t_valid * d);

    out->qkv_us = roar_qtimer_us(tk_qkv);
    out->attn_us = roar_qtimer_us(tk_attn);
    out->conv_us = roar_qtimer_us(tk_conv);
    out->ffn_us = roar_qtimer_us(tk_ffn);
    out->norm_us = roar_qtimer_us(tk_norm);
    out->other_us = roar_qtimer_us(tk_other);

    out->t_full = t_enc;
    out->t_valid = t_valid;
    out->hmx_used = (uint32_t)allow_hmx;
    out->status = 0;
    return 0;
}

#endif /* ROAR_PARAKEET_ENC_INC */
