/* SPDX-License-Identifier: MIT
 * OpenAI Whisper Encoder + One-Shot Cross-KV Precompute on Hexagon DSP.
 * Included inside roar_dsp_skel.c after roar_cohere_dec.inc (and roar_parakeet_enc.inc).
 * Supports both whisperSmall (12L enc/12L dec, d=768, 80 mels, vocab=51865) and
 * whisper Large-v3-Turbo (32L enc/4L dec, d=1280, 128 mels, vocab=51866).
 * Matches engine/crates/roar-cpu/src/whisper/encoder.rs & decoder.rs::precompute_cross_kv 1:1.
 *
 * Zero libm imports; safe under -nostdlib -ffreestanding -ffinite-math-only.
 */
#ifndef ROAR_WHISPER_ENC_INC
#define ROAR_WHISPER_ENC_INC

#include <stddef.h>
#include <stdint.h>

#define ROAR_WHISPER_STEM_CHUNK 128u
#define ROAR_WHISPER_ENC_BATCH  160u
#define ROAR_WHISPER_DEC_CHUNK  64u

/* ============================================================================
 * Deterministic Whisper Session Slab Layout (128 B-aligned sub-buffers)
 * Shared by roar_whisper_enc.inc and roar_whisper_dec.inc.
 * ============================================================================ */

typedef struct {
    /* Encoder FP32 scratch */
    float *enc_x;        /* [enc_max_pos, d] */
    float *enc_h;        /* [enc_max_pos, d] */
    float *enc_q;        /* [enc_max_pos, d] */
    float *conv0_out;    /* [enc_max_pos * 2, d]; aliased as enc_k (first half) + enc_v (second half) */
    float *enc_k;        /* -> conv0_out */
    float *enc_v;        /* -> conv0_out + enc_max_pos * d */
    float *enc_attn;     /* [enc_max_pos, d] */
    float *enc_proj;     /* [enc_max_pos, d] */
    float *stem_im2col;  /* [ROAR_WHISPER_STEM_CHUNK, n_mels * 3] */
    float *stem_pad_in;  /* [3 * d] for t_out=0 left-padded conv1 input */
    float *enc_ff;       /* [ROAR_WHISPER_ENC_BATCH, enc_ffn_dim] */

    /* Persistent FP16 head-major KV caches (persist across encode -> lang-detect -> all chunks & retries) */
    uint16_t *cross_k;   /* [dec_n_layers, dec_n_heads, enc_max_pos, dec_head_dim] */
    uint16_t *cross_v;   /* [dec_n_layers, dec_n_heads, enc_max_pos, dec_head_dim] */
    uint16_t *self_k;    /* [dec_n_layers, dec_n_heads, dec_max_ctx, dec_head_dim] */
    uint16_t *self_v;    /* [dec_n_layers, dec_n_heads, dec_max_ctx, dec_head_dim] */

    /* Decoder FP32 scratch (sized for ROAR_WHISPER_DEC_CHUNK prompt/decode tokens) */
    float *dec_x;        /* [ROAR_WHISPER_DEC_CHUNK, dec_d_model] */
    float *dec_h;        /* [ROAR_WHISPER_DEC_CHUNK, dec_d_model] */
    float *dec_q;        /* [ROAR_WHISPER_DEC_CHUNK, dec_d_model] */
    float *dec_k;        /* [ROAR_WHISPER_DEC_CHUNK, dec_d_model] */
    float *dec_v;        /* [ROAR_WHISPER_DEC_CHUNK, dec_d_model] */
    float *dec_attn;     /* [ROAR_WHISPER_DEC_CHUNK, dec_d_model] */
    float *dec_proj;     /* [ROAR_WHISPER_DEC_CHUNK, dec_d_model] */
    float *dec_ff;       /* [ROAR_WHISPER_DEC_CHUNK, dec_ffn_dim] */
    float *dec_logits;   /* [vocab_size] */

    uint64_t total_bytes;
} roar_whisper_session_ptrs_t;

static int32_t roar_whisper_session_layout(
    const RoarWhisperModelDesc *m,
    roar_whisper_session_ptrs_t *p) {
    if (!m || !p) return -1;
    roar_zero_bytes((uint8_t *)p, (uint32_t)sizeof(*p));

    if (m->session_slab_va == 0u || m->session_slab_bytes == 0u) return -1;
    if (m->enc_n_layers == 0u || m->enc_n_layers > ROAR_DSP_MAX_WHISPER_ENC_LAYERS) return -1;
    if (m->dec_n_layers == 0u || m->dec_n_layers > ROAR_DSP_MAX_WHISPER_DEC_LAYERS) return -1;
    if (m->enc_d_model == 0u || m->enc_n_heads == 0u || m->enc_head_dim == 0u) return -1;
    if (m->enc_ffn_dim == 0u || m->n_mels == 0u || m->enc_max_pos == 0u) return -1;
    if (m->dec_d_model == 0u || m->dec_n_heads == 0u || m->dec_head_dim == 0u) return -1;
    if (m->dec_ffn_dim == 0u || m->dec_max_ctx == 0u || m->vocab_size == 0u) return -1;
    if (m->enc_d_model != m->dec_d_model) return -1;

    uint8_t *base = (uint8_t *)(uintptr_t)m->session_slab_va;
    uint64_t cap = (uint64_t)m->session_slab_bytes;
    uint64_t off = 0u;

    uint64_t te = (uint64_t)m->enc_max_pos;
    uint64_t ed = (uint64_t)m->enc_d_model;
    uint64_t eff = (uint64_t)m->enc_ffn_dim;
    uint64_t nmels = (uint64_t)m->n_mels;
    uint64_t dd = (uint64_t)m->dec_d_model;
    uint64_t dff = (uint64_t)m->dec_ffn_dim;
    uint64_t dc = (uint64_t)ROAR_WHISPER_DEC_CHUNK;

    void *ptr = NULL;
#define ROAR_W_CARVE(field, type, count)                                         \
    do {                                                                         \
        uint64_t _cnt = (uint64_t)(count);                                       \
        if (_cnt > UINT64_MAX / sizeof(type)) return -1;                         \
        if (roar_slab_carve(base, cap, &off, _cnt * sizeof(type), &ptr) != 0)    \
            return -1;                                                           \
        p->field = (type *)ptr;                                                  \
    } while (0)

    /* Encoder FP32 scratch */
    ROAR_W_CARVE(enc_x,       float, te * ed);
    ROAR_W_CARVE(enc_h,       float, te * ed);
    ROAR_W_CARVE(enc_q,       float, te * ed);
    ROAR_W_CARVE(conv0_out,   float, te * 2u * ed);
    ROAR_W_CARVE(enc_attn,    float, te * ed);
    ROAR_W_CARVE(enc_proj,    float, te * ed);
    ROAR_W_CARVE(stem_im2col, float, (uint64_t)ROAR_WHISPER_STEM_CHUNK * nmels * 3u);
    ROAR_W_CARVE(stem_pad_in, float, 3u * ed);
    ROAR_W_CARVE(enc_ff,      float, (uint64_t)ROAR_WHISPER_ENC_BATCH * eff);

    p->enc_k = p->conv0_out;
    p->enc_v = p->conv0_out + (size_t)m->enc_max_pos * m->enc_d_model;

    /* Persistent FP16 head-major KV caches */
    uint64_t cross_elems = (uint64_t)m->dec_n_layers * (uint64_t)m->dec_n_heads * te * (uint64_t)m->dec_head_dim;
    uint64_t self_elems  = (uint64_t)m->dec_n_layers * (uint64_t)m->dec_n_heads * (uint64_t)m->dec_max_ctx * (uint64_t)m->dec_head_dim;
    ROAR_W_CARVE(cross_k, uint16_t, cross_elems);
    ROAR_W_CARVE(cross_v, uint16_t, cross_elems);
    ROAR_W_CARVE(self_k,  uint16_t, self_elems);
    ROAR_W_CARVE(self_v,  uint16_t, self_elems);

    /* Decoder FP32 scratch */
    ROAR_W_CARVE(dec_x,      float, dc * dd);
    ROAR_W_CARVE(dec_h,      float, dc * dd);
    ROAR_W_CARVE(dec_q,      float, dc * dd);
    ROAR_W_CARVE(dec_k,      float, dc * dd);
    ROAR_W_CARVE(dec_v,      float, dc * dd);
    ROAR_W_CARVE(dec_attn,   float, dc * dd);
    ROAR_W_CARVE(dec_proj,   float, dc * dd);
    ROAR_W_CARVE(dec_ff,     float, dc * dff);
    ROAR_W_CARVE(dec_logits, float, (uint64_t)m->vocab_size);
#undef ROAR_W_CARVE

    p->total_bytes = ROAR_ALIGN_UP(off, 128u);
    if (p->total_bytes > cap) return -1;
    return 0;
}

static inline const float *roar_whisper_vec_ptr(
    const RoarWhisperModelDesc *m,
    const RoarVecDesc *v) {
    return roar_vec_f32_raw(m->slab_va, m->n_slabs, v);
}

static inline void roar_whisper_maybe_dump_f32(
    const RoarWhisperEncodeIn *in,
    RoarWhisperEncodeOut *out,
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

/* ============================================================================
 * Freestanding Exact-erf GELU (A&S 7.1.26, |err| <= 1.5e-7, zero libm imports)
 * ============================================================================ */

static inline float roar_whisper_erf_f32(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = (x < 0.0f) ? -x : x;
    if (ax > 6.0f) return sign;
    const float a1 =  0.254829592f;
    const float a2 = -0.284496736f;
    const float a3 =  1.421413741f;
    const float a4 = -1.453152027f;
    const float a5 =  1.061405429f;
    const float p  =  0.3275911f;
    float t = 1.0f / (1.0f + p * ax);
    float poly = ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t;
    float y = 1.0f - poly * roar_expf(-ax * ax);
    return sign * y;
}

static inline float roar_whisper_gelu_erf_f32(float x) {
    return 0.5f * x * (1.0f + roar_whisper_erf_f32(x * 0.70710678118654752440f));
}

#if defined(__hexagon__) && defined(ROAR_HVX_HELPERS_DEFINED)
static inline HVX_Vector roar_whisper_hvx_gelu_erf_sf(HVX_Vector v_x) {
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_half  = roar_hvx_vsplat_f32(0.5f);
    const HVX_Vector v_one   = roar_hvx_vsplat_f32(1.0f);
    const HVX_Vector v_two   = roar_hvx_vsplat_f32(2.0f);
    const HVX_Vector v_isqt2 = roar_hvx_vsplat_f32(0.70710678118654752440f);
    const HVX_Vector v_p     = roar_hvx_vsplat_f32(0.3275911f);
    const HVX_Vector v_a1    = roar_hvx_vsplat_f32( 0.254829592f);
    const HVX_Vector v_a2    = roar_hvx_vsplat_f32(-0.284496736f);
    const HVX_Vector v_a3    = roar_hvx_vsplat_f32( 1.421413741f);
    const HVX_Vector v_a4    = roar_hvx_vsplat_f32(-1.453152027f);
    const HVX_Vector v_a5    = roar_hvx_vsplat_f32( 1.061405429f);
    const HVX_Vector v_abs_m = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_sgn_m = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_six   = roar_hvx_vsplat_f32(6.0f);

    HVX_Vector v_u  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_x, v_isqt2));
    HVX_Vector v_ax = Q6_V_vand_VV(v_u, v_abs_m);
    HVX_Vector v_sg = Q6_V_vand_VV(v_u, v_sgn_m);
    HVX_VectorPred q_big = Q6_Q_vcmp_gt_VwVw(v_ax, v_six);
    HVX_Vector v_ax_c = Q6_Vw_vmin_VwVw(v_ax, v_six);

    /* d = 1 + p * ax in [1.0, 2.966]; 3 Newton-Raphson steps for exact 24-bit 1/d */
    HVX_Vector v_d = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
        Q6_Vqf32_vmpy_VsfVsf(v_p, v_ax_c), v_one));
    HVX_Vector v_t = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7ef311c3), v_d);
    for (int it = 0; it < 3; it++) {
        HVX_Vector v_dt = Q6_Vqf32_vmpy_VsfVsf(v_d, v_t);
        HVX_Vector v_r  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
            Q6_Vqf32_vadd_VsfVsf(v_two, v_zero), v_dt));
        v_t = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_t, v_r));
    }

    HVX_Vector v_poly = v_a5;
    v_poly = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_poly, v_t), v_a4));
    v_poly = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_poly, v_t), v_a3));
    v_poly = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_poly, v_t), v_a2));
    v_poly = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_poly, v_t), v_a1));
    v_poly = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_poly, v_t));

    HVX_Vector v_neg_sq = Q6_V_vor_VV(
        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_ax_c, v_ax_c)), v_sgn_m);
    HVX_Vector v_e = roar_hvx_expf_le0_sf(v_neg_sq);
    HVX_Vector v_mag = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
        Q6_Vqf32_vadd_VsfVsf(v_one, v_zero),
        Q6_Vqf32_vmpy_VsfVsf(v_poly, v_e)));
    v_mag = Q6_V_vmux_QVV(q_big, v_one, v_mag);
    HVX_Vector v_erf = Q6_V_vor_VV(v_mag, v_sg);

    HVX_Vector v_scale = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_one, v_erf));
    HVX_Vector v_hx = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_half, v_x));
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_hx, v_scale));
}
#endif

typedef struct {
    float *x;
    uint32_t n;
} roar_whisper_gelu_arg_t;

static void roar_whisper_gelu_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_whisper_gelu_arg_t *a = (const roar_whisper_gelu_arg_t *)arg;
    uint32_t i0 = start * 256u;
    uint32_t i1 = end * 256u;
    if (i1 > a->n) i1 = a->n;
    float *x = a->x;
    uint32_t i = i0;
#if defined(__hexagon__) && defined(ROAR_HVX_HELPERS_DEFINED)
    if (i + 256u <= i1) {
        roar_l2fetch_1d(x + i + 256u, 256u * 4u);
    }
    for (; i + 32u <= i1; i += 32u) {
        HVX_Vector vx = *(const HVX_UVector *)(const void *)(x + i);
        *((HVX_UVector *)(void *)(x + i)) = roar_whisper_hvx_gelu_erf_sf(vx);
    }
#endif
    for (; i < i1; i++) {
        x[i] = roar_whisper_gelu_erf_f32(x[i]);
    }
}

static ROAR_NOINLINE void roar_whisper_gelu_erf_inplace_f32(float *x, uint32_t n) {
    if (!x || n == 0u) return;
    roar_whisper_gelu_arg_t a;
    a.x = x;
    a.n = n;
    uint32_t chunks = (n + 255u) / 256u;
    if (chunks >= 4u && n >= 4096u) {
        roar_parallel_for(chunks, roar_whisper_gelu_worker, &a);
    } else {
        roar_whisper_gelu_worker(0u, 1u, 0u, chunks, &a);
    }
}

/* ============================================================================
 * Two-Pass Numerically Stable FP32 LayerNorm with Affine Weight & Bias
 * ============================================================================ */

typedef struct {
    const float *x;
    const float *w;
    const float *b;
    float *out;
    float eps;
    uint32_t dim;
    float inv_dim;
} roar_whisper_ln_arg_t;

static void roar_whisper_ln_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_whisper_ln_arg_t *a = (const roar_whisper_ln_arg_t *)arg;
    uint32_t dim = a->dim;
#if !(defined(__hexagon__) && defined(ROAR_HVX_HELPERS_DEFINED))
    double inv_dim_d = 1.0 / (double)dim;
    double eps_d = (double)a->eps;
#endif
    const float *w = a->w;
    const float *b = a->b;

    for (uint32_t r = start; r < end; r++) {
        const float *xr = a->x + (size_t)r * dim;
        float *orow = a->out + (size_t)r * dim;
#if defined(__hexagon__) && defined(ROAR_HVX_HELPERS_DEFINED)
        if (r + 2u < end && dim >= 256u) {
            roar_l2fetch_1d(a->x + (size_t)(r + 2u) * dim, dim * 4u);
        }
        const HVX_Vector v_zero = Q6_V_vzero();
        HVX_Vector v_sum = v_zero;
        uint32_t i = 0u;
        for (; i + 32u <= dim; i += 32u) {
            v_sum = Q6_Vqf32_vadd_Vqf32Vsf(v_sum, *(const HVX_UVector *)(const void *)(xr + i));
        }
        float sum = (i > 0u) ? roar_hvx_hsum_qf32(v_sum) : 0.0f;
        for (; i < dim; i++) sum += xr[i];
        float mean = sum * a->inv_dim;

        HVX_Vector v_mean = roar_hvx_vsplat_f32(mean);
        HVX_Vector v_var = v_zero;
        i = 0u;
        for (; i + 32u <= dim; i += 32u) {
            HVX_Vector vx = *(const HVX_UVector *)(const void *)(xr + i);
            HVX_Vector vd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                Q6_Vqf32_vadd_VsfVsf(vx, v_zero),
                Q6_Vqf32_vadd_VsfVsf(v_mean, v_zero)));
            v_var = Q6_Vqf32_vadd_Vqf32Vqf32(v_var, Q6_Vqf32_vmpy_VsfVsf(vd, vd));
        }
        float var_sum = (i > 0u) ? roar_hvx_hsum_qf32(v_var) : 0.0f;
        for (; i < dim; i++) {
            float d = xr[i] - mean;
            var_sum += d * d;
        }
        float inv_std = 1.0f / roar_sqrtf(var_sum * a->inv_dim + a->eps);
        HVX_Vector v_inv = roar_hvx_vsplat_f32(inv_std);
        i = 0u;
        for (; i + 32u <= dim; i += 32u) {
            HVX_Vector vx = *(const HVX_UVector *)(const void *)(xr + i);
            HVX_Vector vw = *(const HVX_UVector *)(const void *)(w + i);
            HVX_Vector vb = *(const HVX_UVector *)(const void *)(b + i);
            HVX_Vector vd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                Q6_Vqf32_vadd_VsfVsf(vx, v_zero),
                Q6_Vqf32_vadd_VsfVsf(v_mean, v_zero)));
            HVX_Vector vn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vd, v_inv));
            *((HVX_UVector *)(void *)(orow + i)) = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vn, vw), vb));
        }
        for (; i < dim; i++) {
            orow[i] = (xr[i] - mean) * inv_std * w[i] + b[i];
        }
#else
        (void)a->inv_dim;
        double sum = 0.0;
        for (uint32_t i = 0u; i < dim; i++) sum += (double)xr[i];
        double mean = sum * inv_dim_d;
        double var_sum = 0.0;
        for (uint32_t i = 0u; i < dim; i++) {
            double d = (double)xr[i] - mean;
            var_sum += d * d;
        }
        float inv_std = 1.0f / roar_sqrtf((float)(var_sum * inv_dim_d + eps_d));
        for (uint32_t i = 0u; i < dim; i++) {
            float n = (float)(((double)xr[i] - mean) * (double)inv_std);
            orow[i] = n * w[i] + b[i];
        }
#endif
    }
}

static ROAR_NOINLINE void roar_whisper_layernorm_rows_f32(
    const float *x,
    const float *weight,
    const float *bias,
    float eps,
    uint32_t rows,
    uint32_t dim,
    float *out) {
    if (!x || !weight || !bias || !out || rows == 0u || dim == 0u) return;
    roar_whisper_ln_arg_t a;
    a.x = x;
    a.w = weight;
    a.b = bias;
    a.out = out;
    a.eps = eps;
    a.dim = dim;
    a.inv_dim = 1.0f / (float)dim;
    if (rows >= 8u && (uint64_t)rows * dim >= 4096u) {
        roar_parallel_for(rows, roar_whisper_ln_worker, &a);
    } else {
        roar_whisper_ln_worker(0u, 1u, 0u, rows, &a);
    }
}

/* ============================================================================
 * Parallel HVX F32 GEMM (used for exact FP32 Whisper Conv1d stem)
 * Supports strided input rows so conv1 reads [t-1, t, t+1] directly with zero copy!
 * ============================================================================ */

typedef struct {
    const float *w;            /* [rows, cols] row-major */
    const float *bias;         /* [rows] or NULL */
    const float *x;            /* [batch, x_row_stride] */
    uint32_t     rows;
    uint32_t     cols;
    uint32_t     x_row_stride;
    uint32_t     batch;
    float       *y;            /* [batch, rows] row-major */
} roar_whisper_f32_gemm_arg_t;

static void roar_whisper_f32_gemm_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_whisper_f32_gemm_arg_t *a = (const roar_whisper_f32_gemm_arg_t *)arg;
    uint32_t rows = a->rows;
    uint32_t cols = a->cols;
    uint32_t x_str = a->x_row_stride;
    uint32_t B = a->batch;

    for (uint32_t r = start; r < end; r++) {
        const float *wr = a->w + (size_t)r * cols;
        float bv = a->bias ? a->bias[r] : 0.0f;
#if defined(__hexagon__) && defined(ROAR_HVX_HELPERS_DEFINED)
        if (r + 1u < end && cols >= 256u) {
            roar_l2fetch_1d(a->w + (size_t)(r + 1u) * cols, cols * 4u);
        }
        uint32_t t = 0u;
        for (; t + 4u <= B; t += 4u) {
            const float *x0 = a->x + (size_t)(t + 0u) * x_str;
            const float *x1 = a->x + (size_t)(t + 1u) * x_str;
            const float *x2 = a->x + (size_t)(t + 2u) * x_str;
            const float *x3 = a->x + (size_t)(t + 3u) * x_str;
            HVX_Vector a0 = Q6_V_vzero();
            HVX_Vector a1 = Q6_V_vzero();
            HVX_Vector a2 = Q6_V_vzero();
            HVX_Vector a3 = Q6_V_vzero();
            uint32_t c = 0u;
            for (; c + 32u <= cols; c += 32u) {
                HVX_Vector vw = *(const HVX_UVector *)(const void *)(wr + c);
                a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(vw, *(const HVX_UVector *)(const void *)(x0 + c)));
                a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(vw, *(const HVX_UVector *)(const void *)(x1 + c)));
                a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(vw, *(const HVX_UVector *)(const void *)(x2 + c)));
                a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(vw, *(const HVX_UVector *)(const void *)(x3 + c)));
            }
            float s0 = (c > 0u ? roar_hvx_hsum_qf32(a0) : 0.0f) + bv;
            float s1 = (c > 0u ? roar_hvx_hsum_qf32(a1) : 0.0f) + bv;
            float s2 = (c > 0u ? roar_hvx_hsum_qf32(a2) : 0.0f) + bv;
            float s3 = (c > 0u ? roar_hvx_hsum_qf32(a3) : 0.0f) + bv;
            for (; c < cols; c++) {
                float wv = wr[c];
                s0 += wv * x0[c];
                s1 += wv * x1[c];
                s2 += wv * x2[c];
                s3 += wv * x3[c];
            }
            a->y[(size_t)(t + 0u) * rows + r] = s0;
            a->y[(size_t)(t + 1u) * rows + r] = s1;
            a->y[(size_t)(t + 2u) * rows + r] = s2;
            a->y[(size_t)(t + 3u) * rows + r] = s3;
        }
        for (; t < B; t++) {
            const float *xt = a->x + (size_t)t * x_str;
            HVX_Vector acc = Q6_V_vzero();
            uint32_t c = 0u;
            for (; c + 32u <= cols; c += 32u) {
                acc = Q6_Vqf32_vadd_Vqf32Vqf32(
                    acc, Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(wr + c),
                                              *(const HVX_UVector *)(const void *)(xt + c)));
            }
            float s = (c > 0u ? roar_hvx_hsum_qf32(acc) : 0.0f) + bv;
            for (; c < cols; c++) s += wr[c] * xt[c];
            a->y[(size_t)t * rows + r] = s;
        }
#else
        uint32_t t = 0u;
        for (; t + 4u <= B; t += 4u) {
            const float *x0 = a->x + (size_t)(t + 0u) * x_str;
            const float *x1 = a->x + (size_t)(t + 1u) * x_str;
            const float *x2 = a->x + (size_t)(t + 2u) * x_str;
            const float *x3 = a->x + (size_t)(t + 3u) * x_str;
            float s0 = bv, s1 = bv, s2 = bv, s3 = bv;
            for (uint32_t c = 0u; c < cols; c++) {
                float wv = wr[c];
                s0 += wv * x0[c];
                s1 += wv * x1[c];
                s2 += wv * x2[c];
                s3 += wv * x3[c];
            }
            a->y[(size_t)(t + 0u) * rows + r] = s0;
            a->y[(size_t)(t + 1u) * rows + r] = s1;
            a->y[(size_t)(t + 2u) * rows + r] = s2;
            a->y[(size_t)(t + 3u) * rows + r] = s3;
        }
        for (; t < B; t++) {
            const float *xt = a->x + (size_t)t * x_str;
            float s = bv;
            for (uint32_t c = 0u; c < cols; c++) s += wr[c] * xt[c];
            a->y[(size_t)t * rows + r] = s;
        }
#endif
    }
}

static ROAR_NOINLINE void roar_whisper_f32_gemm(
    const float *w,
    const float *bias,
    const float *x,
    uint32_t rows,
    uint32_t cols,
    uint32_t x_row_stride,
    uint32_t batch,
    float *y) {
    if (!w || !x || !y || rows == 0u || cols == 0u || batch == 0u) return;
    roar_whisper_f32_gemm_arg_t a;
    a.w = w;
    a.bias = bias;
    a.x = x;
    a.rows = rows;
    a.cols = cols;
    a.x_row_stride = x_row_stride;
    a.batch = batch;
    a.y = y;
    roar_parallel_for(rows, roar_whisper_f32_gemm_worker, &a);
}

/* ============================================================================
 * Whisper W-Outer / M-Inner HMX FP16 Overlapped 4-Thread UDMA Ring Engines
 *
 * Real-silicon v75 invariants (verified 1:1 against working roar_hmx_f16.inc):
 *  - ALWAYS initialize bias_tile (pool+0) with FP16 identity (scale=1.0 0x3c00,
 *    bias=0.0) + roar_hmx_scatter_sync()! NEVER zero bias_tile (scale=0.0!).
 *  - ALL HMX instructions execute strictly on Thread 0 (owner of hmx_lock).
 *  - Every vscatter destination base is 4096 B-aligned inside VTCM_HMX_POOL
 *    (Page 1) and never crosses a 4 MiB boundary; scatter_sync before HMX reads.
 *  - 4-thread double-buffered 1D/2D UDMA ping-pong overlaps DDR reads, HVX
 *    weight packing, HMX compute (Thread 0), and HVX output unpacking.
 *  - Reusable pre-packed act_tiles eliminate redundant repacking across Q/K/V,
 *    fc1 d_ff slices, and all decoder cross_K/cross_V projections!
 * ============================================================================ */

#define ROAR_W_HMX_MAX_BATCH 1536u
#define ROAR_W_HMX_MAX_ROWS  8192u
#define ROAR_W_RING_MAX_SLOTS 4u
#define ROAR_W_RING_MIN_SLOTS 2u

enum {
    ROAR_W_SLOT_FREE       = 0u,
    ROAR_W_SLOT_WGT_READY  = 1u,
    ROAR_W_SLOT_OUT_READY  = 2u,
    ROAR_W_SLOT_CONVERTING = 3u,
};

enum {
    ROAR_WA_SLOT_FREE    = 0u,
    ROAR_WA_SLOT_S_READY = 1u,
    ROAR_WA_SLOT_P_READY = 2u,
    ROAR_WA_SLOT_O_READY = 3u,
    ROAR_WA_SLOT_BUSY    = 4u,
};

static float g_w_act_sa[ROAR_W_HMX_MAX_BATCH]     __attribute__((aligned(64)));
static float g_w_act_inv_sa[ROAR_W_HMX_MAX_BATCH] __attribute__((aligned(64)));
static float g_w_wgt_sw[ROAR_W_HMX_MAX_ROWS]      __attribute__((aligned(64)));
static float g_w_wgt_inv_sw[ROAR_W_HMX_MAX_ROWS]  __attribute__((aligned(64)));

/* Initialize FP16 HMX identity bias tile at pool+0:
 *   bias[0..31] = 0x00003c00u (FP16 scale=1.0, bias=0.0), bias[32..511] = 0.
 * Zero scalar VTCM writes; scatter_sync guarantees visibility to mxmem2. */
static inline void roar_whisper_ensure_f16_bias(void *bias_tile) {
    HVX_Vector *bv = (HVX_Vector *)bias_tile;
    bv[0] = Q6_V_vsplat_R(0x3c00);
    for (uint32_t i = 1u; i < 16u; i++) {
        bv[i] = Q6_V_vzero();
    }
    roar_hmx_scatter_sync(bias_tile);
}

/* Queue one HMX FP16 matmul without draining/syncht; caller MUST call
 * roar_hmx_wait_tile(last_out_tile) after a batch targeting distinct output tiles. */
static inline void roar_w_hmx_matmul_f16_nowait(
    const void *bias_tile,
    const void *act_tiles,
    const void *wgt_tiles,
    void       *out_tile,
    uint32_t    n_k_tiles) {
#if defined(__hexagon__) && defined(__HMX__)
    __asm__ volatile("bias = mxmem2(%0)" :: "r"(bias_tile) : "memory");
    __asm__ volatile("mxclracc.hf" ::: "memory");

    const uint8_t *ap = (const uint8_t *)act_tiles;
    const uint8_t *wp = (const uint8_t *)wgt_tiles;
    uint32_t rem = n_k_tiles;
    while (rem > 0u) {
        uint32_t chunk = (rem > ROAR_HMX_MAX_DEEP) ? ROAR_HMX_MAX_DEEP : rem;
        uint32_t art = ((chunk - 1u) << 11) | 0x77cu;
        uint32_t wrt = chunk * ROAR_HMX_TILE_BYTES - 1u;
        __asm__ volatile(
            "{ activation.hf = mxmem(%0, %1):deep\n"
            "  weight.hf = mxmem(%2, %3) }"
            :: "r"(ap), "r"(art), "r"(wp), "r"(wrt)
            : "memory");
        ap += chunk * ROAR_HMX_TILE_BYTES;
        wp += chunk * ROAR_HMX_TILE_BYTES;
        rem -= chunk;
    }
    __asm__ volatile("mxmem(%0, %1):after.hf = acc" :: "r"(out_tile), "r"(0u) : "memory");
#else
    roar_hmx_matmul_tile_f16(bias_tile, act_tiles, wgt_tiles, out_tile, n_k_tiles);
#endif
}

/* Plan k_chunk (multiple of 32) and n_slots in [2..4] for act + n_slots*(wgt+out) <= pool. */
static uint32_t roar_whisper_plan_ring(
    uint32_t nm, uint32_t k_len, uint32_t *k_chunk_out, uint32_t *n_slots_out) {
    uint32_t avail = VTCM_HMX_POOL_BYTES - ROAR_HMX_BIAS_BYTES;
    uint32_t k_max = (k_len + 31u) & ~31u;
    if (k_max > 1280u) k_max = 1280u;
    while (k_max >= 32u) {
        uint32_t nk = k_max >> 5;
        uint32_t nk_al = (nk + 1u) & ~1u; /* 4096 B alignment for pair vscatter */
        uint32_t act_b = (nm * nk * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
        uint32_t slot_b = ((nk_al + nm) * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
        if (act_b + ROAR_W_RING_MIN_SLOTS * slot_b <= avail) {
            uint32_t ns = (avail - act_b) / slot_b;
            if (ns > ROAR_W_RING_MAX_SLOTS) ns = ROAR_W_RING_MAX_SLOTS;
            *k_chunk_out = k_max;
            *n_slots_out = ns;
            return 1u;
        }
        if (k_max > 128u) {
            k_max -= 64u;
        } else {
            k_max -= 32u;
        }
    }
    return 0u;
}

/* Compute per-row power-of-2 scales for strided F32 matrix [rows, cols] with row stride x_str. */
typedef struct {
    const float *x;
    uint32_t     rows;
    uint32_t     cols;
    uint32_t     x_str;
    float       *s;
    float       *inv_s;
} roar_w_f32_sc_job_t;

ROAR_NOINLINE static void roar_w_f32_sc_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_w_f32_sc_job_t *j = (const roar_w_f32_sc_job_t *)arg;
    for (uint32_t r = start; r < end; r++) {
        float amax = roar_hvx_row_amax_f32(j->x + (size_t)r * j->x_str, j->cols);
        roar_pow2_scale_for_max(amax, &j->s[r], &j->inv_s[r]);
    }
}

static void roar_w_compute_f32_scales(
    const float *x, uint32_t rows, uint32_t cols, uint32_t x_str, float *s, float *inv_s) {
    if (rows == 0u) return;
    roar_w_f32_sc_job_t j = { x, rows, cols, x_str, s, inv_s };
    if (rows >= 16u) {
        roar_parallel_for(rows, roar_w_f32_sc_worker, &j);
    } else {
        roar_w_f32_sc_worker(0u, 1u, 0u, rows, &j);
    }
}

/* Parallel pack strided F32 activation [m_valid, k_chunk] -> HMX activation tiles [nm, nk]. */
typedef struct {
    const float *x;
    uint32_t     m_valid;
    uint32_t     x_str;
    uint32_t     k_valid_total;
    uint32_t     k0;
    uint32_t     nk;
    uint16_t    *act_tiles;
    const float *inv_sa;
} roar_w_pack_act_job_t;

ROAR_NOINLINE static void roar_w_pack_act_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_w_pack_act_job_t *j = (const roar_w_pack_act_job_t *)arg;
    const uint32_t nk = j->nk;
    const HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t pair = start; pair < end; pair++) {
        uint32_t mt = pair >> 4;
        uint32_t r1_half = pair & 15u;
        uint32_t m_r0 = mt * 32u + r1_half * 2u;
        uint32_t m_r1 = m_r0 + 1u;
        uint16_t *mt_base = j->act_tiles + (size_t)mt * nk * ROAR_HMX_TILE_ELMS;

        const float *x0 = (m_r0 < j->m_valid) ? (j->x + (size_t)m_r0 * j->x_str + j->k0) : NULL;
        const float *x1 = (m_r1 < j->m_valid) ? (j->x + (size_t)m_r1 * j->x_str + j->k0) : NULL;
        HVX_Vector v_inv0 = roar_hvx_vsplat_f32(x0 ? j->inv_sa[m_r0] : 0.0f);
        HVX_Vector v_inv1 = roar_hvx_vsplat_f32(x1 ? j->inv_sa[m_r1] : 0.0f);

        uint32_t kt = 0u;
        for (; kt + 1u < nk; kt += 2u) {
            uint32_t kc = kt * 32u;
            HVX_Vector v0_hf = v_zero, v1_hf = v_zero;
            if (kc + 64u <= j->k_valid_total) {
                if (x0) {
                    HVX_Vector a0 = *(const HVX_UVector *)(const void *)(x0 + kc +  0u);
                    HVX_Vector a1 = *(const HVX_UVector *)(const void *)(x0 + kc + 32u);
                    v0_hf = roar_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(a0, v_inv0),
                        Q6_Vqf32_vmpy_VsfVsf(a1, v_inv0));
                }
                if (x1) {
                    HVX_Vector b0 = *(const HVX_UVector *)(const void *)(x1 + kc +  0u);
                    HVX_Vector b1 = *(const HVX_UVector *)(const void *)(x1 + kc + 32u);
                    v1_hf = roar_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(b0, v_inv1),
                        Q6_Vqf32_vmpy_VsfVsf(b1, v_inv1));
                }
            } else {
                uint32_t rem = (kc < j->k_valid_total) ? (j->k_valid_total - kc) : 0u;
                if (rem > 64u) rem = 64u;
                if (x0 && rem > 0u) {
                    HVX_Vector a0, a1;
                    roar_hmx_load_f32x64_partial(x0 + kc, rem, &a0, &a1);
                    v0_hf = roar_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(a0, v_inv0),
                        Q6_Vqf32_vmpy_VsfVsf(a1, v_inv0));
                }
                if (x1 && rem > 0u) {
                    HVX_Vector b0, b1;
                    roar_hmx_load_f32x64_partial(x1 + kc, rem, &b0, &b1);
                    v1_hf = roar_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(b0, v_inv1),
                        Q6_Vqf32_vmpy_VsfVsf(b1, v_inv1));
                }
            }
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
            ((HVX_Vector *)(void *)(mt_base + (size_t)(kt + 0u) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
            ((HVX_Vector *)(void *)(mt_base + (size_t)(kt + 1u) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_hi_W(vp);
        }
        if (kt < nk) {
            uint32_t kc = kt * 32u;
            uint32_t rem = (kc < j->k_valid_total) ? (j->k_valid_total - kc) : 0u;
            if (rem > 32u) rem = 32u;
            HVX_Vector v0_hf = v_zero, v1_hf = v_zero;
            if (x0 && rem > 0u) {
                HVX_Vector a0, a1;
                roar_hmx_load_f32x64_partial(x0 + kc, rem, &a0, &a1);
                v0_hf = roar_hvx_qf32_to_f16(Q6_Vqf32_vmpy_VsfVsf(a0, v_inv0), v_zero);
            }
            if (x1 && rem > 0u) {
                HVX_Vector b0, b1;
                roar_hmx_load_f32x64_partial(x1 + kc, rem, &b0, &b1);
                v1_hf = roar_hvx_qf32_to_f16(Q6_Vqf32_vmpy_VsfVsf(b0, v_inv1), v_zero);
            }
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
            ((HVX_Vector *)(void *)(mt_base + (size_t)kt * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
        }
    }
}

/* Pack 1 N-tile (<= 32 rows) of F32 weights (row stride w_str floats) -> HMX weight tiles. */
ROAR_NOINLINE static void roar_w_pack_f32_wgt_ntile(
    const float *w,
    uint32_t     w_str,
    uint32_t     n_end,
    uint32_t     k_valid,
    uint32_t     kc,
    const float *inv_sw,
    uint16_t    *wgt_tiles) {
    uint32_t nk = (kc + 31u) >> 5;
    if (n_end == 0u || nk == 0u) return;
    if (n_end < 32u || k_valid < nk * 32u) {
        roar_hmx_zero_tiles(wgt_tiles, (size_t)nk * ROAR_HMX_TILE_BYTES);
    }

    const HVX_Vector     v_scat_base = *(const HVX_Vector *)(const void *)roar_hmx_scat_offsets;
    const HVX_VectorPred q_mask64    = Q6_Q_vsetq_R(64);
    const HVX_Vector     v_zero      = Q6_V_vzero();

    for (uint32_t ln = 0u; ln < n_end; ln++) {
        const float *wr = w + (size_t)ln * w_str;
        HVX_Vector v_inv = roar_hvx_vsplat_f32(inv_sw[ln]);
        HVX_Vector v_off = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t)(ln * 4u)));

        uint32_t kt = 0u;
        for (; kt + 1u < nk; kt += 2u) {
            uint32_t off = kt * 32u;
            HVX_Vector a0, a1;
            if (off + 64u <= k_valid) {
                a0 = *(const HVX_UVector *)(const void *)(wr + off +  0u);
                a1 = *(const HVX_UVector *)(const void *)(wr + off + 32u);
            } else {
                uint32_t rem = (off < k_valid) ? (k_valid - off) : 0u;
                roar_hmx_load_f32x64_partial(wr + off, rem, &a0, &a1);
            }
            HVX_Vector v_hf = roar_hvx_qf32_to_f16(
                Q6_Vqf32_vmpy_VsfVsf(a0, v_inv),
                Q6_Vqf32_vmpy_VsfVsf(a1, v_inv));
            uint16_t *pair_dst = wgt_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS;
            Q6_vscatter_RMVwV((uintptr_t)pair_dst, 2u * ROAR_HMX_TILE_BYTES - 1u, v_off, v_hf);
        }
        if (kt < nk) {
            uint32_t off = kt * 32u;
            uint32_t rem = (off < k_valid) ? (k_valid - off) : 0u;
            if (rem > 32u) rem = 32u;
            HVX_Vector a0, a1;
            roar_hmx_load_f32x64_partial(wr + off, rem, &a0, &a1);
            HVX_Vector v_hf = roar_hvx_qf32_to_f16(Q6_Vqf32_vmpy_VsfVsf(a0, v_inv), v_zero);
            uint16_t *tile = wgt_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS;
            Q6_vscatter_QRMVwV(q_mask64, (uintptr_t)tile, ROAR_HMX_TILE_BYTES - 1u, v_off, v_hf);
        }
    }
    roar_hmx_scatter_sync(wgt_tiles);
}

/* Unified 4-thread overlapped UDMA ring for both Q8_0 and F32 W-outer / M-inner GEMMs! */
typedef struct {
    volatile uint32_t state;
    uint32_t          expected_nt;
} roar_w_ring_slot_t;

typedef struct {
    roar_w_ring_slot_t slots[ROAR_W_RING_MAX_SLOTS] __attribute__((aligned(64)));
    volatile uint32_t  next_nt  __attribute__((aligned(64)));
    volatile uint32_t  hmx_done __attribute__((aligned(64)));

    int             is_f32;
    uint32_t        n_tiles;
    uint32_t        n_slots;
    uint32_t        m_valid;
    uint32_t        nm;
    uint32_t        rows;
    uint32_t        total_cols;
    uint32_t        k_off;         /* start col in weight matrix */
    uint32_t        k_chunk;       /* cols processed in this pass (<= 1280) */
    uint32_t        k_valid;       /* valid cols in this pass (<= k_chunk) */
    uint32_t        nk;
    uint32_t        slot_stride;
    uint32_t        slot_out_off;
    uint32_t        k_chunk_al;    /* 128 B-aligned byte width for UDMA qs row */
    uint32_t        sc_chunk_bytes;
    uint32_t        sc_chunk_al;   /* 128 B-aligned byte width for UDMA sc row */
    uint32_t        out_stride;
    int             accumulate;
    int             can_udma_1d;
    int             can_udma_2d;

    const uint8_t  *qs_base;
    const uint16_t *sc_base;
    uint32_t        row_stride;    /* bytes (Q8_0) or bytes (F32 = total_cols * 4) */
    uint32_t        sc_stride;     /* bytes (Q8_0) */
    const float    *f32_w;
    const float    *bias;
    const float    *sa;
    const float    *sw;
    const float    *inv_sw;
    const float    *lut;

    const uint16_t *act_base;
    uint8_t        *ring_base;
    const void     *bias_tile;
    float          *dst_f32;
} roar_w_ring_t;

static roar_w_ring_t g_w_ring __attribute__((aligned(64)));

static inline int roar_w_ring_udma_kick(
    const roar_w_ring_t *r, uint32_t tid, uint32_t bank, uint32_t nt) {
    uint32_t n0 = nt * 32u;
    uint32_t n_end = (n0 + 32u <= r->rows) ? 32u : (r->rows - n0);
    if (n_end == 0u) return -1;
    uint8_t *slot = roar_udma_slot_ptr(tid, bank);
    if (!slot) return -1;

    if (r->is_f32) {
        const uint8_t *src = (const uint8_t *)(r->f32_w + (size_t)n0 * r->total_cols + r->k_off);
        if (r->can_udma_1d) {
            uint32_t bytes = n_end * r->row_stride;
            return roar_udma_start_1d_bank(tid, bank, src, slot, bytes);
        }
        if (r->can_udma_2d) {
            return roar_udma_start_2d_pair_bank(
                tid, bank,
                src, slot, r->k_valid * 4u, n_end, r->row_stride, r->k_chunk_al,
                NULL, NULL, 0u, 0u, 0u, 0u);
        }
        return -1;
    }

    if (r->can_udma_1d) {
        const uint8_t *qs_src = r->qs_base + (size_t)n0 * r->row_stride;
        const uint8_t *sc_src = (const uint8_t *)r->sc_base + (size_t)n0 * r->sc_stride;
        uint32_t qs_b = n_end * r->row_stride;
        uint32_t sc_o = (qs_b + 127u) & ~127u;
        uint32_t sc_b = n_end * r->sc_stride;
        return roar_udma_start_1d_pair_bank(tid, bank, qs_src, slot, qs_b, sc_src, slot + sc_o, sc_b);
    }
    if (r->can_udma_2d) {
        const uint8_t *qs_src = r->qs_base + (size_t)n0 * r->row_stride + r->k_off;
        const uint8_t *sc_src = (const uint8_t *)r->sc_base + (size_t)n0 * r->sc_stride + ((r->k_off >> 5) * 2u);
        uint32_t sc_o = (n_end * r->k_chunk_al + 127u) & ~127u;
        return roar_udma_start_2d_pair_bank(
            tid, bank,
            qs_src, slot, r->k_valid, n_end, r->row_stride, r->k_chunk_al,
            sc_src, slot + sc_o, r->sc_chunk_bytes, n_end, r->sc_stride, r->sc_chunk_al);
    }
    return -1;
}

static inline void roar_w_ring_pack_slot(
    const roar_w_ring_t *r, uint32_t tid, uint32_t bank, int udma_ok, uint32_t nt, uint8_t *slot_vtcm) {
    uint32_t n0 = nt * 32u;
    uint32_t n_end = (n0 + 32u <= r->rows) ? 32u : (r->rows - n0);
    uint16_t *wgt_tiles = (uint16_t *)(void *)slot_vtcm;

    if (r->is_f32) {
        if (udma_ok) {
            const float *ws = (const float *)(const void *)roar_udma_slot_ptr(tid, bank);
            uint32_t w_str_f = (r->can_udma_1d ? r->row_stride : r->k_chunk_al) >> 2;
            roar_w_pack_f32_wgt_ntile(ws, w_str_f, n_end, r->k_valid, r->k_chunk,
                                      r->inv_sw + n0, wgt_tiles);
        } else {
            roar_w_pack_f32_wgt_ntile(r->f32_w + (size_t)n0 * r->total_cols + r->k_off,
                                      r->total_cols, n_end, r->k_valid, r->k_chunk,
                                      r->inv_sw + n0, wgt_tiles);
        }
        return;
    }

    if (udma_ok && r->can_udma_1d) {
        const uint8_t *su = roar_udma_slot_ptr(tid, bank);
        uint32_t sc_o = (n_end * r->row_stride + 127u) & ~127u;
        roar_hmx_pack_q8_wgt_ntile(
            su, (const uint16_t *)(const void *)(su + sc_o),
            n_end, r->k_valid, r->row_stride, r->sc_stride,
            0u, 0u, r->k_chunk, r->inv_sw + n0, wgt_tiles, r->lut);
    } else if (udma_ok && r->can_udma_2d) {
        const uint8_t *su = roar_udma_slot_ptr(tid, bank);
        uint32_t sc_o = (n_end * r->k_chunk_al + 127u) & ~127u;
        roar_hmx_pack_q8_wgt_ntile(
            su, (const uint16_t *)(const void *)(su + sc_o),
            n_end, r->k_valid, r->k_chunk_al, r->sc_chunk_al,
            0u, 0u, r->k_chunk, r->inv_sw + n0, wgt_tiles, r->lut);
    } else {
        roar_hmx_pack_q8_wgt_ntile(
            r->qs_base, r->sc_base, r->rows, r->k_off + r->k_valid, r->row_stride, r->sc_stride,
            n0, r->k_off, r->k_chunk, r->inv_sw, wgt_tiles, r->lut);
    }
}

static inline void roar_w_ring_compute_slot(const roar_w_ring_t *r, uint8_t *slot_vtcm) {
    const uint16_t *wgt_tiles = (const uint16_t *)(const void *)slot_vtcm;
    uint16_t *out_tiles = (uint16_t *)(void *)(slot_vtcm + r->slot_out_off);
    uint32_t nk = r->nk;
    uint32_t nm = r->nm;
    for (uint32_t mt = 0u; mt < nm; mt++) {
        roar_w_hmx_matmul_f16_nowait(
            r->bias_tile,
            r->act_base + (size_t)mt * nk * ROAR_HMX_TILE_ELMS,
            wgt_tiles,
            out_tiles + (size_t)mt * ROAR_HMX_TILE_ELMS,
            nk);
    }
    if (nm > 0u) {
        roar_hmx_wait_tile(out_tiles + (size_t)(nm - 1u) * ROAR_HMX_TILE_ELMS);
    }
}

static inline void roar_w_ring_unpack_slot(const roar_w_ring_t *r, uint32_t nt, const uint8_t *slot_vtcm) {
    uint32_t n0 = nt * 32u;
    const uint16_t *out_tiles = (const uint16_t *)(const void *)(slot_vtcm + r->slot_out_off);
    const float *bias = r->accumulate ? NULL : r->bias;
    for (uint32_t mt = 0u; mt < r->nm; mt++) {
        roar_hmx_unpack_out_tile(
            out_tiles + (size_t)mt * ROAR_HMX_TILE_ELMS,
            mt * 32u, r->m_valid, n0, r->rows, r->out_stride,
            r->sa, r->sw, bias, r->accumulate, r->dst_f32);
    }
}

static inline int roar_w_try_unpack_one(roar_w_ring_t *r) {
    uint32_t n_slots = r->n_slots;
    for (uint32_t h = 0u; h < n_slots; h++) {
        if (__atomic_load_n(&r->slots[h].state, __ATOMIC_ACQUIRE) == ROAR_W_SLOT_OUT_READY) {
            uint32_t exp = ROAR_W_SLOT_OUT_READY;
            if (__atomic_compare_exchange_n(&r->slots[h].state, &exp, ROAR_W_SLOT_CONVERTING,
                                            0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                uint32_t nt_u = __atomic_load_n(&r->slots[h].expected_nt, __ATOMIC_RELAXED);
                roar_w_ring_unpack_slot(r, nt_u, r->ring_base + (size_t)h * r->slot_stride);
                __atomic_store_n(&r->slots[h].expected_nt, nt_u + n_slots, __ATOMIC_RELAXED);
                __atomic_store_n(&r->slots[h].state, ROAR_W_SLOT_FREE, __ATOMIC_RELEASE);
                return 1;
            }
        }
    }
    return 0;
}

static inline int roar_w_all_slots_free(const roar_w_ring_t *r) {
    for (uint32_t h = 0u; h < r->n_slots; h++) {
        if (__atomic_load_n(&r->slots[h].state, __ATOMIC_ACQUIRE) != ROAR_W_SLOT_FREE) return 0;
    }
    return 1;
}

ROAR_NOINLINE static void roar_w_ring_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)start; (void)end;
    roar_w_ring_t *r = (roar_w_ring_t *)arg;
    const uint32_t n_tiles = r->n_tiles;
    const uint32_t n_slots = r->n_slots;
    int can_udma = r->can_udma_1d || r->can_udma_2d;

    if (n_threads <= 1u) {
        for (uint32_t nt = 0u; nt < n_tiles; nt++) {
            uint8_t *sv = r->ring_base;
            int uok = 0;
            if (can_udma && roar_w_ring_udma_kick(r, 0u, 0u, nt) == 0) {
                uint32_t st = 0u;
                uok = (roar_udma_wait_bounded(ROAR_UDMA_DEFAULT_TIMEOUT, &st) == 0);
            }
            roar_w_ring_pack_slot(r, 0u, 0u, uok, nt, sv);
            roar_w_ring_compute_slot(r, sv);
            roar_w_ring_unpack_slot(r, nt, sv);
        }
        return;
    }

    if (tid == 0u) {
        /* Dedicated HMX Consumer (holds hmx_lock!) */
        for (uint32_t nt = 0u; nt < n_tiles; nt++) {
            uint32_t s = nt % n_slots;
            while (__atomic_load_n(&r->slots[s].state, __ATOMIC_ACQUIRE) != ROAR_W_SLOT_WGT_READY ||
                   __atomic_load_n(&r->slots[s].expected_nt, __ATOMIC_RELAXED) != nt) {
                if (!roar_w_try_unpack_one(r)) {
                    roar_hmx_spin_pause();
                }
            }
            uint8_t *sv = r->ring_base + (size_t)s * r->slot_stride;
            roar_w_ring_compute_slot(r, sv);
            __atomic_store_n(&r->slots[s].state, ROAR_W_SLOT_OUT_READY, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&r->hmx_done, 1u, __ATOMIC_RELEASE);
        while (!roar_w_all_slots_free(r)) {
            if (!roar_w_try_unpack_one(r)) {
                roar_hmx_spin_pause();
            }
        }
        return;
    }

    /* Workers tid >= 1: double-buffered UDMA ping-pong producers + opportunistic unpackers */
    uint32_t cur = 0u;
    uint32_t nt_cur = __atomic_fetch_add(&r->next_nt, 1u, __ATOMIC_RELAXED);
    int udma_in_flight = 0;
    if (nt_cur < n_tiles && can_udma) {
        udma_in_flight = (roar_w_ring_udma_kick(r, tid, cur, nt_cur) == 0);
    }

    while (nt_cur < n_tiles) {
        int uok = 0;
        if (udma_in_flight) {
            uint32_t st = 0u;
            uok = (roar_udma_wait_bounded(ROAR_UDMA_DEFAULT_TIMEOUT, &st) == 0);
            udma_in_flight = 0;
        }
        uint32_t nt_next = __atomic_fetch_add(&r->next_nt, 1u, __ATOMIC_RELAXED);
        if (nt_next < n_tiles && can_udma) {
            udma_in_flight = (roar_w_ring_udma_kick(r, tid, cur ^ 1u, nt_next) == 0);
        }
        uint32_t s = nt_cur % n_slots;
        while (__atomic_load_n(&r->slots[s].state, __ATOMIC_ACQUIRE) != ROAR_W_SLOT_FREE ||
               __atomic_load_n(&r->slots[s].expected_nt, __ATOMIC_RELAXED) != nt_cur) {
            if (!roar_w_try_unpack_one(r)) {
                roar_hmx_spin_pause();
            }
        }
        uint8_t *sv = r->ring_base + (size_t)s * r->slot_stride;
        roar_w_ring_pack_slot(r, tid, cur, uok, nt_cur, sv);
        __atomic_store_n(&r->slots[s].state, ROAR_W_SLOT_WGT_READY, __ATOMIC_RELEASE);
        nt_cur = nt_next;
        cur ^= 1u;
    }

    while (__atomic_load_n(&r->hmx_done, __ATOMIC_ACQUIRE) == 0u || !roar_w_all_slots_free(r)) {
        if (!roar_w_try_unpack_one(r)) {
            roar_hmx_spin_pause();
        }
    }
}

static void roar_w_ring_init_and_run(roar_w_ring_t *r) {
    for (uint32_t s = 0u; s < r->n_slots; s++) {
        r->slots[s].state = ROAR_W_SLOT_FREE;
        r->slots[s].expected_nt = s;
    }
    r->next_nt = 0u;
    r->hmx_done = 0u;
    uint32_t n_thr = g_ctx.n_threads;
    if (n_thr == 0u) n_thr = 1u;
    if (n_thr > ROAR_MAX_WORKERS) n_thr = ROAR_MAX_WORKERS;
    roar_parallel_for(n_thr, roar_w_ring_worker, r);
}

/* W-outer / M-inner HMX FP16 overlapped UDMA ring for F32 weights (conv0 & conv1 stem). */
static ROAR_NOINLINE int roar_whisper_f32_gemm_hmx(
    const float *w,
    const float *bias,
    const float *x,
    uint32_t     rows,
    uint32_t     cols,
    uint32_t     x_row_stride,
    uint32_t     batch,
    int          reuse_w_scales,
    float       *y) {
    if (!roar_hmx_is_ready() || batch < 4u || rows == 0u || cols == 0u) return 0;
    if (rows > ROAR_W_HMX_MAX_ROWS) return 0;

    uint8_t *pool = roar_vtcm_ptr(VTCM_HMX_POOL_OFF);
    if (!pool || roar_vtcm_bytes() < VTCM_HMX_POOL_OFF + VTCM_HMX_POOL_BYTES) return 0;
    void *bias_tile = pool;
    roar_whisper_ensure_f16_bias(bias_tile);
    uint8_t *arena = pool + ROAR_HMX_BIAS_BYTES;

    if (!reuse_w_scales) {
        roar_w_compute_f32_scales(w, rows, cols, cols, g_w_wgt_sw, g_w_wgt_inv_sw);
    }

    int udma_ready = roar_udma_is_ready();
    uint32_t n_tiles = (rows + 31u) >> 5;
    uint32_t w_row_bytes = cols * 4u;

    for (uint32_t b0 = 0u; b0 < batch; b0 += ROAR_W_HMX_MAX_BATCH) {
        uint32_t m_valid = batch - b0;
        if (m_valid > ROAR_W_HMX_MAX_BATCH) m_valid = ROAR_W_HMX_MAX_BATCH;
        uint32_t nm = (m_valid + 31u) >> 5;
        uint32_t k_chunk = 0u, n_slots = 0u;
        if (!roar_whisper_plan_ring(nm, cols, &k_chunk, &n_slots)) return 0;

        const float *xb = x + (size_t)b0 * x_row_stride;
        float *yb = y + (size_t)b0 * rows;
        roar_w_compute_f32_scales(xb, m_valid, cols, x_row_stride, g_w_act_sa, g_w_act_inv_sa);

        uint32_t nk_max = k_chunk >> 5;
        uint32_t act_bytes = (nm * nk_max * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
        uint16_t *act_base = (uint16_t *)(void *)arena;
        uint8_t *ring_base = arena + act_bytes;

        for (uint32_t k0 = 0u; k0 < cols; k0 += k_chunk) {
            uint32_t kc = cols - k0;
            if (kc > k_chunk) kc = k_chunk;
            uint32_t nk = (kc + 31u) >> 5;
            uint32_t nk_al = (nk + 1u) & ~1u;
            uint32_t k_pad = nk * 32u;
            uint32_t slot_wgt_b = nk_al * ROAR_HMX_TILE_BYTES;
            uint32_t slot_stride = (slot_wgt_b + nm * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;

            roar_w_pack_act_job_t pj = {
                xb, m_valid, x_row_stride, kc, k0, nk, act_base, g_w_act_inv_sa
            };
            roar_parallel_for(nm * 16u, roar_w_pack_act_worker, &pj);

            uint32_t k_chunk_al = (kc * 4u + 127u) & ~127u;
            int can_u1d = udma_ready && (k0 == 0u) && (kc >= cols) &&
                          (32u * w_row_bytes <= ROAR_UDMA_SLOT_BYTES);
            int can_u2d = udma_ready && !can_u1d &&
                          (w_row_bytes <= ROAR_UDMA_MAX_2D_STR) &&
                          (kc * 4u <= ROAR_UDMA_MAX_2D_ROW) &&
                          (32u * k_chunk_al <= ROAR_UDMA_SLOT_BYTES);

            roar_w_ring_t *r = &g_w_ring;
            r->is_f32         = 1;
            r->n_tiles        = n_tiles;
            r->n_slots        = n_slots;
            r->m_valid        = m_valid;
            r->nm             = nm;
            r->rows           = rows;
            r->total_cols     = cols;
            r->k_off          = k0;
            r->k_chunk        = k_pad;
            r->k_valid        = kc;
            r->nk             = nk;
            r->slot_stride    = slot_stride;
            r->slot_out_off   = slot_wgt_b;
            r->k_chunk_al     = k_chunk_al;
            r->sc_chunk_bytes = 0u;
            r->sc_chunk_al    = 0u;
            r->out_stride     = rows;
            r->accumulate     = (k0 > 0u) ? 1 : 0;
            r->can_udma_1d    = can_u1d;
            r->can_udma_2d    = can_u2d;
            r->qs_base        = NULL;
            r->sc_base        = NULL;
            r->row_stride     = w_row_bytes;
            r->sc_stride      = 0u;
            r->f32_w          = w;
            r->bias           = bias;
            r->sa             = g_w_act_sa;
            r->sw             = g_w_wgt_sw;
            r->inv_sw         = g_w_wgt_inv_sw;
            r->lut            = NULL;
            r->act_base       = act_base;
            r->ring_base      = ring_base;
            r->bias_tile      = bias_tile;
            r->dst_f32        = yb;
            roar_w_ring_init_and_run(r);
        }
    }
    return 1;
}

/* Pre-pack FP32 activation [batch, k_len] into act_base for single-pass reuse across
 * multiple Q8_0 projections (Q/K/V, fc1 d_ff slices, cross_K/cross_V across all layers!). */
static ROAR_NOINLINE int roar_whisper_q8_ring_run_prepacked_act(
    const uint64_t    *slab_va,
    uint32_t           n_slabs,
    const RoarMatDesc *w,
    uint32_t           row_off,
    uint32_t           rows_sub,
    uint32_t           k_off,
    uint32_t           k_len,
    uint32_t           k_sub_off,    /* offset within k_len matching act_base */
    uint32_t           k_sub_len,    /* <= k_chunk */
    uint32_t           n_slots,
    uint16_t          *act_base,
    uint8_t           *ring_base,
    void              *bias_tile,
    const float       *bias_sub,
    uint32_t           m_valid,
    uint32_t           nm,
    uint32_t           out_stride,
    int                accumulate,
    float             *y) {
    (void)k_len;
    const uint8_t *qs_base = roar_slab_ptr(slab_va, n_slabs, w->slab_id, w->qs_off)
                             + (size_t)row_off * w->row_stride;
    const uint16_t *sc_base = (const uint16_t *)(
        roar_slab_ptr(slab_va, n_slabs, w->slab_id, w->sc_off)
        + (size_t)row_off * w->sc_stride);
    if (!qs_base || !sc_base) return 0;

    roar_hmx_compute_wgt_scales(sc_base, rows_sub, w->cols, w->sc_stride, g_w_wgt_sw, g_w_wgt_inv_sw);

    uint32_t abs_k_off = k_off + k_sub_off;
    uint32_t nk = (k_sub_len + 31u) >> 5;
    uint32_t nk_al = (nk + 1u) & ~1u;
    uint32_t slot_wgt_b = nk_al * ROAR_HMX_TILE_BYTES;
    uint32_t slot_stride = (slot_wgt_b + nm * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
    uint32_t k_chunk_al = (k_sub_len + 127u) & ~127u;
    uint32_t sc_chunk_b = nk * 2u;
    uint32_t sc_chunk_al = (sc_chunk_b + 127u) & ~127u;
    int udma_ready = roar_udma_is_ready();

    int can_u1d = udma_ready && (abs_k_off == 0u) && (k_sub_len >= w->cols) &&
                  (roar_hmx_udma_1d_pair_bytes(32u, w->row_stride, w->sc_stride) <= ROAR_UDMA_SLOT_BYTES);
    int can_u2d = udma_ready && !can_u1d &&
                  (w->row_stride <= ROAR_UDMA_MAX_2D_STR) &&
                  (w->sc_stride <= ROAR_UDMA_MAX_2D_STR) &&
                  (k_sub_len <= ROAR_UDMA_MAX_2D_ROW) &&
                  (sc_chunk_b <= ROAR_UDMA_MAX_2D_ROW) &&
                  (roar_hmx_udma_1d_pair_bytes(32u, k_chunk_al, sc_chunk_al) <= ROAR_UDMA_SLOT_BYTES);

    roar_w_ring_t *r = &g_w_ring;
    r->is_f32         = 0;
    r->n_tiles        = (rows_sub + 31u) >> 5;
    r->n_slots        = n_slots;
    r->m_valid        = m_valid;
    r->nm             = nm;
    r->rows           = rows_sub;
    r->total_cols     = w->cols;
    r->k_off          = abs_k_off;
    r->k_chunk        = nk * 32u;
    r->k_valid        = k_sub_len;
    r->nk             = nk;
    r->slot_stride    = slot_stride;
    r->slot_out_off   = slot_wgt_b;
    r->k_chunk_al     = k_chunk_al;
    r->sc_chunk_bytes = sc_chunk_b;
    r->sc_chunk_al    = sc_chunk_al;
    r->out_stride     = out_stride;
    r->accumulate     = accumulate;
    r->can_udma_1d    = can_u1d;
    r->can_udma_2d    = can_u2d;
    r->qs_base        = qs_base;
    r->sc_base        = sc_base;
    r->row_stride     = w->row_stride;
    r->sc_stride      = w->sc_stride;
    r->f32_w          = NULL;
    r->bias           = bias_sub;
    r->sa             = g_w_act_sa;
    r->sw             = g_w_wgt_sw;
    r->inv_sw         = g_w_wgt_inv_sw;
    r->lut            = roar_f16_lut();
    r->act_base       = act_base;
    r->ring_base      = ring_base;
    r->bias_tile      = bias_tile;
    r->dst_f32        = y;
    roar_w_ring_init_and_run(r);
    return 1;
}

/* Multi-projection helper: shares 1 single activation scale+pack across n_proj Q8_0 matrices
 * (e.g. Q/K/V, or ALL 2*dec_n_layers cross_K/cross_V!) that share the exact same input x. */
typedef struct {
    const RoarMatDesc *w;
    const float       *bias;
    float             *y;
    uint32_t           row_off;
    uint32_t           rows_sub;
    uint32_t           out_stride;
    int                acc_in;
} roar_w_q8_proj_t;

static ROAR_NOINLINE int roar_whisper_q8_multi_gemm_hmx(
    const uint64_t         *slab_va,
    uint32_t                n_slabs,
    const float            *x,
    uint32_t                x_row_stride,
    uint32_t                batch,
    uint32_t                k_off,
    uint32_t                k_len,
    const roar_w_q8_proj_t *projs,
    uint32_t                n_proj) {
    if (!roar_hmx_is_ready() || !projs || n_proj == 0u || batch < 4u || k_len == 0u) return 0;
    if ((k_off & 31u) != 0u) return 0;
    for (uint32_t p = 0u; p < n_proj; p++) {
        const RoarMatDesc *w = projs[p].w;
        if (!w || w->dtype != ROAR_DTYPE_Q8_0) return 0;
        if (projs[p].rows_sub == 0u || projs[p].rows_sub > ROAR_W_HMX_MAX_ROWS) return 0;
        if (k_off + k_len > w->cols || projs[p].row_off + projs[p].rows_sub > w->rows) return 0;
    }

    uint8_t *pool = roar_vtcm_ptr(VTCM_HMX_POOL_OFF);
    if (!pool || roar_vtcm_bytes() < VTCM_HMX_POOL_OFF + VTCM_HMX_POOL_BYTES) return 0;
    void *bias_tile = pool;
    roar_whisper_ensure_f16_bias(bias_tile);
    uint8_t *arena = pool + ROAR_HMX_BIAS_BYTES;

    for (uint32_t b0 = 0u; b0 < batch; b0 += ROAR_W_HMX_MAX_BATCH) {
        uint32_t m_valid = batch - b0;
        if (m_valid > ROAR_W_HMX_MAX_BATCH) m_valid = ROAR_W_HMX_MAX_BATCH;
        uint32_t nm = (m_valid + 31u) >> 5;
        uint32_t k_chunk = 0u, n_slots = 0u;
        if (!roar_whisper_plan_ring(nm, k_len, &k_chunk, &n_slots)) return 0;

        const float *xb = x + (size_t)b0 * x_row_stride;
        roar_w_compute_f32_scales(xb, m_valid, k_len, x_row_stride, g_w_act_sa, g_w_act_inv_sa);

        uint32_t nk_max = k_chunk >> 5;
        uint32_t act_bytes = (nm * nk_max * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
        uint16_t *act_base = (uint16_t *)(void *)arena;
        uint8_t *ring_base = arena + act_bytes;

        for (uint32_t kc0 = 0u; kc0 < k_len; kc0 += k_chunk) {
            uint32_t kc = k_len - kc0;
            if (kc > k_chunk) kc = k_chunk;
            uint32_t nk = (kc + 31u) >> 5;

            roar_w_pack_act_job_t pj = {
                xb, m_valid, x_row_stride, kc, kc0, nk, act_base, g_w_act_inv_sa
            };
            roar_parallel_for(nm * 16u, roar_w_pack_act_worker, &pj);

            for (uint32_t p = 0u; p < n_proj; p++) {
                int acc = (projs[p].acc_in || kc0 > 0u) ? 1 : 0;
                if (!roar_whisper_q8_ring_run_prepacked_act(
                        slab_va, n_slabs, projs[p].w,
                        projs[p].row_off, projs[p].rows_sub,
                        k_off, k_len, kc0, kc,
                        n_slots, act_base, ring_base, bias_tile,
                        acc ? NULL : projs[p].bias,
                        m_valid, nm, projs[p].out_stride, acc,
                        projs[p].y + (size_t)b0 * projs[p].out_stride)) {
                    return 0;
                }
            }
        }
    }
    return 1;
}

static inline void roar_whisper_linear_f32(
    const RoarWhisperModelDesc *m,
    const RoarMatDesc *w,
    const float *bias,
    const float *x,
    uint32_t batch,
    float *y,
    int allow_hmx,
    int use_udma) {
    if (allow_hmx != ROAR_HMX_MODE_OFF) {
        roar_w_q8_proj_t pr = { w, bias, y, 0u, w->rows, w->rows, 0 };
        if (roar_whisper_q8_multi_gemm_hmx(m->slab_va, m->n_slabs, x, w->cols, batch, 0u, w->cols, &pr, 1u)) {
            return;
        }
    }
    roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, w, bias, x, batch, y, allow_hmx, use_udma);
}

/* ============================================================================
 * Pre-Packed Head-at-a-Time 4-Thread HMX FP16 Bidirectional FlashAttention Ring
 *  - Only 2 roar_parallel_for calls per head (25x fewer barriers than before!).
 *  - Packs Q[T, hd], K[T, hd], V[T, hd] ONCE per head across 4 threads.
 *  - Thread 0 (owner of hmx_lock) runs S=Q@K^T & O=P@V back-to-back with a
 *    single wait/syncht per Q-tile (47x fewer syncht drains!).
 *  - Workers 1..3 run exact HVX softmax + pack P + unpack O concurrently!
 *  - k_tiles uses nd_al = (nd+1)&~1 for guaranteed 4096 B vscatter alignment.
 * ============================================================================ */

#define ROAR_WA_MAX_T 1536u
#define ROAR_WA_MAX_SLOTS 4u
static float g_wa_sq[ROAR_WA_MAX_T]     __attribute__((aligned(64)));
static float g_wa_inv_sq[ROAR_WA_MAX_T] __attribute__((aligned(64)));
static float g_wa_sk[ROAR_WA_MAX_T]     __attribute__((aligned(64)));
static float g_wa_inv_sk[ROAR_WA_MAX_T] __attribute__((aligned(64)));
static float g_wa_sv[ROAR_ATTN_MAX_HD]  __attribute__((aligned(64)));
static float g_wa_inv_sv[ROAR_ATTN_MAX_HD] __attribute__((aligned(64)));

typedef struct {
    const float *q;
    const float *k;
    const float *v;
    uint32_t     stride_d;
    uint32_t     hoff;
    uint32_t     t_valid;
    uint32_t     hd;
    uint32_t     nt;
    uint32_t     nd_al;
    uint16_t    *q_tiles;
    uint16_t    *k_tiles;
    uint16_t    *v_tiles;
} roar_wa_pack_head_job_t;

ROAR_NOINLINE static void roar_wa_pack_qkv_tile_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_wa_pack_head_job_t *j = (const roar_wa_pack_head_job_t *)arg;
    const uint32_t hd = j->hd;
    const uint32_t nd = hd >> 5;
    const uint32_t nd_al = j->nd_al;
    const uint32_t nt = j->nt;
    const HVX_Vector v_zero = Q6_V_vzero();

    for (uint32_t kt = start; kt < end; kt++) {
        uint32_t k0 = kt * 32u;
        roar_attn_pack_q_tile(
            j->q, j->stride_d, j->hoff, k0, j->t_valid, hd,
            j->q_tiles + (size_t)kt * nd * ROAR_HMX_TILE_ELMS,
            g_wa_sq + k0, g_wa_inv_sq + k0);
        roar_attn_pack_k_tile(
            j->k, j->stride_d, j->hoff, k0, j->t_valid, hd,
            j->k_tiles + (size_t)kt * nd_al * ROAR_HMX_TILE_ELMS,
            g_wa_sk + k0, g_wa_inv_sk + k0);

        for (uint32_t dt = 0u; dt < nd; dt++) {
            roar_hmx_zero_tiles(
                j->v_tiles + ((size_t)dt * nt + kt) * ROAR_HMX_TILE_ELMS,
                ROAR_HMX_TILE_BYTES);
        }
        for (uint32_t r1_half = 0u; r1_half < 16u; r1_half++) {
            uint32_t kj0 = k0 + r1_half * 2u;
            uint32_t kj1 = kj0 + 1u;
            if (kj0 >= j->t_valid) break;
            const float *v0_row = j->v + (size_t)kj0 * j->stride_d + j->hoff;
            const float *v1_row = (kj1 < j->t_valid)
                                      ? (j->v + (size_t)kj1 * j->stride_d + j->hoff)
                                      : NULL;
            uint32_t dt = 0u;
            for (; dt + 1u < nd; dt += 2u) {
                uint32_t dc = dt * 32u;
                HVX_Vector is0 = *(const HVX_UVector *)(const void *)(g_wa_inv_sv + dc +  0u);
                HVX_Vector is1 = *(const HVX_UVector *)(const void *)(g_wa_inv_sv + dc + 32u);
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
                ((HVX_Vector *)(void *)(j->v_tiles + ((size_t)(dt + 0u) * nt + kt) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
                ((HVX_Vector *)(void *)(j->v_tiles + ((size_t)(dt + 1u) * nt + kt) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_hi_W(vp);
            }
            if (dt < nd) {
                uint32_t dc = dt * 32u;
                HVX_Vector is0 = *(const HVX_UVector *)(const void *)(g_wa_inv_sv + dc);
                HVX_Vector a0 = *(const HVX_UVector *)(const void *)(v0_row + dc);
                HVX_Vector v0_hf = roar_hvx_qf32_to_f16(Q6_Vqf32_vmpy_VsfVsf(a0, is0), v_zero);
                HVX_Vector v1_hf = v_zero;
                if (v1_row) {
                    HVX_Vector b0 = *(const HVX_UVector *)(const void *)(v1_row + dc);
                    v1_hf = roar_hvx_qf32_to_f16(Q6_Vqf32_vmpy_VsfVsf(b0, is0), v_zero);
                }
                HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
                ((HVX_Vector *)(void *)(j->v_tiles + ((size_t)dt * nt + kt) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
            }
        }
    }
}

typedef struct {
    volatile uint32_t state;
    uint32_t          qt;
} roar_wa_slot_t;

typedef struct {
    roar_wa_slot_t    slots[ROAR_WA_MAX_SLOTS] __attribute__((aligned(64)));
    volatile uint32_t q_done_count             __attribute__((aligned(64)));
    uint32_t          n_slots;
    uint32_t          nt;
    uint32_t          nd;
    uint32_t          nd_al;
    uint32_t          t_valid;
    uint32_t          t_pad;
    uint32_t          stride_d;
    uint32_t          hoff;
    float             scale;
    const void       *bias_tile;
    const uint16_t   *q_tiles;
    const uint16_t   *k_tiles;
    const uint16_t   *v_tiles;
    uint8_t          *slots_base;
    uint32_t          slot_stride;
    uint32_t          slot_p_off;
    uint32_t          slot_o_off;
    uint32_t          slot_sc_off;
    float            *out;
} roar_wa_ring_t;

static roar_wa_ring_t g_wa_ring __attribute__((aligned(64)));

ROAR_NOINLINE static void roar_wa_softmax_and_pack_slot(
    const roar_wa_ring_t *r, uint32_t qt, uint8_t *slot_vtcm) {
    const uint32_t nt = r->nt;
    const uint32_t t_pad = r->t_pad;
    const uint32_t t_valid = r->t_valid;
    const uint32_t q0 = qt * 32u;
    uint32_t q_cnt = t_valid - q0;
    if (q_cnt > 32u) q_cnt = 32u;

    const uint16_t *s_tiles = (const uint16_t *)(const void *)slot_vtcm;
    uint16_t       *p_tiles = (uint16_t       *)(void *)(slot_vtcm + r->slot_p_off);
    float          *scores  = (float          *)(void *)(slot_vtcm + r->slot_sc_off);

    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_ninf     = roar_hvx_vsplat_f32(-1.0e30f);
    const HVX_Vector v_ninf_key = Q6_V_vxor_VV(v_ninf, Q6_V_vand_VV(Q6_Vw_vasr_VwR(v_ninf, 31), v_abs_mask));

    for (uint32_t r1_half = 0u; r1_half < 16u; r1_half++) {
        uint32_t lm0 = r1_half * 2u;
        uint32_t lm1 = lm0 + 1u;
        int valid0 = (lm0 < q_cnt);
        int valid1 = (lm1 < q_cnt);
        if (!valid0) {
            for (uint32_t kt = 0u; kt < nt; kt++) {
                ((HVX_Vector *)(void *)(p_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS))[r1_half] = v_zero;
            }
            continue;
        }

        HVX_Vector v_sm0 = roar_hvx_vsplat_f32(g_wa_sq[q0 + lm0] * r->scale);
        HVX_Vector v_sm1 = roar_hvx_vsplat_f32(valid1 ? (g_wa_sq[q0 + lm1] * r->scale) : 0.0f);
        float *s0 = scores + (size_t)lm0 * t_pad;
        float *s1 = scores + (size_t)lm1 * t_pad;
        HVX_Vector vmax0 = v_ninf_key;
        HVX_Vector vmax1 = v_ninf_key;

        for (uint32_t kt = 0u; kt < nt; kt++) {
            uint32_t k_base = kt * 32u;
            const HVX_Vector *ov = (const HVX_Vector *)(const void *)(s_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS);
            HVX_Vector v_dealt = Q6_Vh_vdeal_Vh(ov[r1_half]);
            HVX_VectorPair p_f32 = roar_hvx_f16_to_f32_pair(v_dealt);
            HVX_Vector v_sk = *(const HVX_UVector *)(const void *)(g_wa_sk + k_base);
            HVX_Vector row0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                Q6_V_lo_W(p_f32), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sk, v_sm0))));
            HVX_Vector row1 = valid1
                ? Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                    Q6_V_hi_W(p_f32), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sk, v_sm1))))
                : v_ninf;
            if (k_base + 32u > t_valid) {
                uint32_t rem = (k_base < t_valid) ? (t_valid - k_base) : 0u;
                HVX_VectorPred q_k = Q6_Q_vsetq_R((int32_t)(rem * 4u));
                row0 = Q6_V_vmux_QVV(q_k, row0, v_ninf);
                row1 = Q6_V_vmux_QVV(q_k, row1, v_ninf);
            }
            *((HVX_Vector *)(void *)(s0 + k_base)) = row0;
            if (valid1) *((HVX_Vector *)(void *)(s1 + k_base)) = row1;

            vmax0 = Q6_Vw_vmax_VwVw(vmax0, Q6_V_vxor_VV(row0, Q6_V_vand_VV(Q6_Vw_vasr_VwR(row0, 31), v_abs_mask)));
            if (valid1) {
                vmax1 = Q6_Vw_vmax_VwVw(vmax1, Q6_V_vxor_VV(row1, Q6_V_vand_VV(Q6_Vw_vasr_VwR(row1, 31), v_abs_mask)));
            }
        }

        float m0, m1 = -1.0e30f;
        {
            vmax0 = Q6_Vw_vmax_VwVw(vmax0, Q6_V_vror_VR(vmax0, 64));
            vmax0 = Q6_Vw_vmax_VwVw(vmax0, Q6_V_vror_VR(vmax0, 32));
            vmax0 = Q6_Vw_vmax_VwVw(vmax0, Q6_V_vror_VR(vmax0, 16));
            vmax0 = Q6_Vw_vmax_VwVw(vmax0, Q6_V_vror_VR(vmax0, 8));
            vmax0 = Q6_Vw_vmax_VwVw(vmax0, Q6_V_vror_VR(vmax0, 4));
            int32_t tmp[32] __attribute__((aligned(128)));
            *((HVX_Vector *)(void *)tmp) = vmax0;
            uint32_t u = (uint32_t)tmp[0];
            if (u & 0x80000000u) u ^= 0x7fffffffu;
            m0 = rt_u32_to_f32(u);
        }
        if (valid1) {
            vmax1 = Q6_Vw_vmax_VwVw(vmax1, Q6_V_vror_VR(vmax1, 64));
            vmax1 = Q6_Vw_vmax_VwVw(vmax1, Q6_V_vror_VR(vmax1, 32));
            vmax1 = Q6_Vw_vmax_VwVw(vmax1, Q6_V_vror_VR(vmax1, 16));
            vmax1 = Q6_Vw_vmax_VwVw(vmax1, Q6_V_vror_VR(vmax1, 8));
            vmax1 = Q6_Vw_vmax_VwVw(vmax1, Q6_V_vror_VR(vmax1, 4));
            int32_t tmp[32] __attribute__((aligned(128)));
            *((HVX_Vector *)(void *)tmp) = vmax1;
            uint32_t u = (uint32_t)tmp[0];
            if (u & 0x80000000u) u ^= 0x7fffffffu;
            m1 = rt_u32_to_f32(u);
        }

        HVX_Vector v_m0 = roar_hvx_vsplat_f32(m0);
        HVX_Vector v_m1 = roar_hvx_vsplat_f32(m1);
        HVX_Vector v_l0 = v_zero, v_l1 = v_zero;
        for (uint32_t kt = 0u; kt < nt; kt++) {
            uint32_t k_base = kt * 32u;
            HVX_Vector x0 = *(const HVX_Vector *)(const void *)(s0 + k_base);
            HVX_Vector e0 = roar_hvx_expf_le0_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                Q6_Vqf32_vadd_VsfVsf(x0, v_zero), Q6_Vqf32_vadd_VsfVsf(v_m0, v_zero))));
            if (k_base + 32u > t_valid) {
                uint32_t rem = (k_base < t_valid) ? (t_valid - k_base) : 0u;
                e0 = Q6_V_vmux_QVV(Q6_Q_vsetq_R((int32_t)(rem * 4u)), e0, v_zero);
            }
            *((HVX_Vector *)(void *)(s0 + k_base)) = e0;
            v_l0 = Q6_Vqf32_vadd_Vqf32Vsf(v_l0, e0);

            if (valid1) {
                HVX_Vector x1 = *(const HVX_Vector *)(const void *)(s1 + k_base);
                HVX_Vector e1 = roar_hvx_expf_le0_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                    Q6_Vqf32_vadd_VsfVsf(x1, v_zero), Q6_Vqf32_vadd_VsfVsf(v_m1, v_zero))));
                if (k_base + 32u > t_valid) {
                    uint32_t rem = (k_base < t_valid) ? (t_valid - k_base) : 0u;
                    e1 = Q6_V_vmux_QVV(Q6_Q_vsetq_R((int32_t)(rem * 4u)), e1, v_zero);
                }
                *((HVX_Vector *)(void *)(s1 + k_base)) = e1;
                v_l1 = Q6_Vqf32_vadd_Vqf32Vsf(v_l1, e1);
            }
        }

        float l0 = roar_hvx_hsum_qf32(v_l0);
        float l1 = valid1 ? roar_hvx_hsum_qf32(v_l1) : 0.0f;
        HVX_Vector v_il0 = roar_hvx_vsplat_f32((l0 > 0.0f) ? (1.0f / l0) : 0.0f);
        HVX_Vector v_il1 = roar_hvx_vsplat_f32((l1 > 0.0f) ? (1.0f / l1) : 0.0f);

        uint32_t kt = 0u;
        for (; kt + 1u < nt; kt += 2u) {
            uint32_t dc = kt * 32u;
            HVX_Vector v0_hf = roar_hvx_qf32_to_f16(
                Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(s0 + dc +  0u), v_il0),
                Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(s0 + dc + 32u), v_il0));
            HVX_Vector v1_hf = valid1
                ? roar_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(s1 + dc +  0u), v_il1),
                    Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(s1 + dc + 32u), v_il1))
                : v_zero;
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
            ((HVX_Vector *)(void *)(p_tiles + (size_t)(kt + 0u) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
            ((HVX_Vector *)(void *)(p_tiles + (size_t)(kt + 1u) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_hi_W(vp);
        }
        if (kt < nt) {
            uint32_t dc = kt * 32u;
            HVX_Vector v0_hf = roar_hvx_qf32_to_f16(
                Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(s0 + dc), v_il0), v_zero);
            HVX_Vector v1_hf = valid1
                ? roar_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(s1 + dc), v_il1), v_zero)
                : v_zero;
            HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
            ((HVX_Vector *)(void *)(p_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
        }
    }
}

ROAR_NOINLINE static void roar_wa_unpack_o_slot(
    const roar_wa_ring_t *r, uint32_t qt, const uint8_t *slot_vtcm) {
    uint32_t q0 = qt * 32u;
    uint32_t q_cnt = r->t_valid - q0;
    if (q_cnt > 32u) q_cnt = 32u;
    const uint16_t *o_tiles = (const uint16_t *)(const void *)(slot_vtcm + r->slot_o_off);
    uint32_t D = r->stride_d;
    uint32_t hoff = r->hoff;
    for (uint32_t dt = 0u; dt < r->nd; dt++) {
        const HVX_Vector *ov = (const HVX_Vector *)(const void *)(o_tiles + (size_t)dt * ROAR_HMX_TILE_ELMS);
        uint32_t d_base = dt * 32u;
        HVX_Vector v_sv = *(const HVX_UVector *)(const void *)(g_wa_sv + d_base);
        for (uint32_t lm = 0u; lm < q_cnt; lm += 2u) {
            HVX_Vector v_dealt = Q6_Vh_vdeal_Vh(ov[lm >> 1]);
            HVX_VectorPair p_f32 = roar_hvx_f16_to_f32_pair(v_dealt);
            float *or0 = r->out + (size_t)(q0 + lm) * D + hoff + d_base;
            *((HVX_UVector *)(void *)or0) = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p_f32), v_sv));
            if (lm + 1u < q_cnt) {
                *((HVX_UVector *)(void *)(or0 + D)) = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p_f32), v_sv));
            }
        }
    }
}

static inline int roar_wa_try_worker_step(roar_wa_ring_t *r) {
    for (uint32_t s = 0u; s < r->n_slots; s++) {
        if (__atomic_load_n(&r->slots[s].state, __ATOMIC_ACQUIRE) == ROAR_WA_SLOT_O_READY) {
            uint32_t exp = ROAR_WA_SLOT_O_READY;
            if (__atomic_compare_exchange_n(&r->slots[s].state, &exp, ROAR_WA_SLOT_BUSY,
                                            0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                uint32_t qt = r->slots[s].qt;
                roar_wa_unpack_o_slot(r, qt, r->slots_base + (size_t)s * r->slot_stride);
                __atomic_store_n(&r->slots[s].state, ROAR_WA_SLOT_FREE, __ATOMIC_RELEASE);
                __atomic_fetch_add(&r->q_done_count, 1u, __ATOMIC_RELEASE);
                return 1;
            }
        }
    }
    for (uint32_t s = 0u; s < r->n_slots; s++) {
        if (__atomic_load_n(&r->slots[s].state, __ATOMIC_ACQUIRE) == ROAR_WA_SLOT_S_READY) {
            uint32_t exp = ROAR_WA_SLOT_S_READY;
            if (__atomic_compare_exchange_n(&r->slots[s].state, &exp, ROAR_WA_SLOT_BUSY,
                                            0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                uint32_t qt = r->slots[s].qt;
                roar_wa_softmax_and_pack_slot(r, qt, r->slots_base + (size_t)s * r->slot_stride);
                __atomic_store_n(&r->slots[s].state, ROAR_WA_SLOT_P_READY, __ATOMIC_RELEASE);
                return 1;
            }
        }
    }
    return 0;
}

ROAR_NOINLINE static void roar_wa_head_ring_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)start; (void)end;
    roar_wa_ring_t *r = (roar_wa_ring_t *)arg;
    const uint32_t nt = r->nt;
    const uint32_t nd = r->nd;
    const uint32_t nd_al = r->nd_al;
    const uint32_t n_slots = r->n_slots;

    if (n_threads <= 1u) {
        uint8_t *sv = r->slots_base;
        uint16_t *s_tiles = (uint16_t *)(void *)sv;
        uint16_t *p_tiles = (uint16_t *)(void *)(sv + r->slot_p_off);
        uint16_t *o_tiles = (uint16_t *)(void *)(sv + r->slot_o_off);
        for (uint32_t qt = 0u; qt < nt; qt++) {
            const uint16_t *qt_ptr = r->q_tiles + (size_t)qt * nd * ROAR_HMX_TILE_ELMS;
            for (uint32_t kt = 0u; kt < nt; kt++) {
                roar_w_hmx_matmul_f16_nowait(
                    r->bias_tile, qt_ptr,
                    r->k_tiles + (size_t)kt * nd_al * ROAR_HMX_TILE_ELMS,
                    s_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS, nd);
            }
            roar_hmx_wait_tile(s_tiles + (size_t)(nt - 1u) * ROAR_HMX_TILE_ELMS);
            roar_wa_softmax_and_pack_slot(r, qt, sv);
            for (uint32_t dt = 0u; dt < nd; dt++) {
                roar_w_hmx_matmul_f16_nowait(
                    r->bias_tile, p_tiles,
                    r->v_tiles + (size_t)dt * nt * ROAR_HMX_TILE_ELMS,
                    o_tiles + (size_t)dt * ROAR_HMX_TILE_ELMS, nt);
            }
            roar_hmx_wait_tile(o_tiles + (size_t)(nd - 1u) * ROAR_HMX_TILE_ELMS);
            roar_wa_unpack_o_slot(r, qt, sv);
        }
        return;
    }

    if (tid == 0u) {
        /* Dedicated HMX Consumer (holds hmx_lock!) */
        uint32_t next_qt = 0u;
        while (__atomic_load_n(&r->q_done_count, __ATOMIC_ACQUIRE) < nt) {
            int did = 0;
            /* Priority 1: execute any P_READY O = P @ V */
            for (uint32_t s = 0u; s < n_slots; s++) {
                if (__atomic_load_n(&r->slots[s].state, __ATOMIC_ACQUIRE) == ROAR_WA_SLOT_P_READY) {
                    uint8_t *sv = r->slots_base + (size_t)s * r->slot_stride;
                    uint16_t *p_tiles = (uint16_t *)(void *)(sv + r->slot_p_off);
                    uint16_t *o_tiles = (uint16_t *)(void *)(sv + r->slot_o_off);
                    for (uint32_t dt = 0u; dt < nd; dt++) {
                        roar_w_hmx_matmul_f16_nowait(
                            r->bias_tile, p_tiles,
                            r->v_tiles + (size_t)dt * nt * ROAR_HMX_TILE_ELMS,
                            o_tiles + (size_t)dt * ROAR_HMX_TILE_ELMS, nt);
                    }
                    roar_hmx_wait_tile(o_tiles + (size_t)(nd - 1u) * ROAR_HMX_TILE_ELMS);
                    __atomic_store_n(&r->slots[s].state, ROAR_WA_SLOT_O_READY, __ATOMIC_RELEASE);
                    did = 1;
                    break;
                }
            }
            if (did) continue;

            /* Priority 2: grab a FREE slot and launch S = Q[qt] @ K^T */
            if (next_qt < nt) {
                for (uint32_t s = 0u; s < n_slots; s++) {
                    if (__atomic_load_n(&r->slots[s].state, __ATOMIC_ACQUIRE) == ROAR_WA_SLOT_FREE) {
                        uint8_t *sv = r->slots_base + (size_t)s * r->slot_stride;
                        uint16_t *s_tiles = (uint16_t *)(void *)sv;
                        const uint16_t *qt_ptr = r->q_tiles + (size_t)next_qt * nd * ROAR_HMX_TILE_ELMS;
                        for (uint32_t kt = 0u; kt < nt; kt++) {
                            roar_w_hmx_matmul_f16_nowait(
                                r->bias_tile, qt_ptr,
                                r->k_tiles + (size_t)kt * nd_al * ROAR_HMX_TILE_ELMS,
                                s_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS, nd);
                        }
                        roar_hmx_wait_tile(s_tiles + (size_t)(nt - 1u) * ROAR_HMX_TILE_ELMS);
                        r->slots[s].qt = next_qt;
                        __atomic_store_n(&r->slots[s].state, ROAR_WA_SLOT_S_READY, __ATOMIC_RELEASE);
                        next_qt++;
                        did = 1;
                        break;
                    }
                }
            }
            if (did) continue;

            /* Priority 3: help HVX workers while waiting for slots */
            if (!roar_wa_try_worker_step(r)) {
                roar_hmx_spin_pause();
            }
        }
        return;
    }

    /* Workers tid >= 1: run HVX softmax + pack P and unpack O until all Q-tiles complete */
    while (__atomic_load_n(&r->q_done_count, __ATOMIC_ACQUIRE) < nt) {
        if (!roar_wa_try_worker_step(r)) {
            roar_hmx_spin_pause();
        }
    }
}

static ROAR_NOINLINE int roar_whisper_bidir_attn_hmx_prepack(
    const float *q,
    const float *k,
    const float *v,
    uint32_t     t_valid,
    uint32_t     n_heads,
    uint32_t     head_dim,
    float       *out) {
    if (!roar_hmx_is_ready() || !roar_hmx_attn_enabled()) return 0;
    if (t_valid == 0u || t_valid > ROAR_WA_MAX_T) return 0;
    if ((head_dim & 31u) != 0u || head_dim > ROAR_ATTN_MAX_HD) return 0;

    uint32_t nt = (t_valid + 31u) >> 5;
    uint32_t t_pad = nt * 32u;
    uint32_t nd = head_dim >> 5;
    uint32_t nd_al = (nd + 1u) & ~1u; /* 4096 B alignment per K tile for pair vscatter */

    uint64_t qv_b     = (uint64_t)ROAR_ALIGN_UP((uint64_t)nt * nd * ROAR_HMX_TILE_BYTES, 4096u);
    uint64_t k_b      = (uint64_t)ROAR_ALIGN_UP((uint64_t)nt * nd_al * ROAR_HMX_TILE_BYTES, 4096u);
    uint64_t s_b      = (uint64_t)ROAR_ALIGN_UP((uint64_t)nt * ROAR_HMX_TILE_BYTES, 4096u);
    uint64_t p_b      = s_b;
    uint64_t o_b      = (uint64_t)ROAR_ALIGN_UP((uint64_t)nd * ROAR_HMX_TILE_BYTES, 4096u);
    uint64_t sc_b     = (uint64_t)ROAR_ALIGN_UP((uint64_t)32u * t_pad * sizeof(float), 4096u);
    uint64_t slot_b   = s_b + p_b + o_b + sc_b;
    uint64_t avail    = (uint64_t)(VTCM_HMX_POOL_BYTES - ROAR_HMX_BIAS_BYTES);
    uint64_t base_b   = 2u * qv_b + k_b;
    if (base_b + slot_b > avail) return 0;
    uint32_t n_slots = (uint32_t)((avail - base_b) / slot_b);
    if (n_slots > ROAR_WA_MAX_SLOTS) n_slots = ROAR_WA_MAX_SLOTS;
    if (n_slots == 0u) return 0;

    uint8_t *pool = roar_vtcm_ptr(VTCM_HMX_POOL_OFF);
    if (!pool || roar_vtcm_bytes() < VTCM_HMX_POOL_OFF + VTCM_HMX_POOL_BYTES) return 0;
    void *bias_tile = pool;
    roar_whisper_ensure_f16_bias(bias_tile);
    uint8_t *arena = pool + ROAR_HMX_BIAS_BYTES;

    uint16_t *q_tiles    = (uint16_t *)(void *)arena;
    uint16_t *k_tiles    = (uint16_t *)(void *)(arena + qv_b);
    uint16_t *v_tiles    = (uint16_t *)(void *)(arena + qv_b + k_b);
    uint8_t  *slots_base = arena + base_b;

    uint32_t D = n_heads * head_dim;
    float scale = 1.0f / roar_sqrtf((float)head_dim);
    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7fffffff);
    uint32_t n_thr = g_ctx.n_threads;
    if (n_thr == 0u) n_thr = 1u;
    if (n_thr > ROAR_MAX_WORKERS) n_thr = ROAR_MAX_WORKERS;

    for (uint32_t h = 0u; h < n_heads; h++) {
        uint32_t hoff = h * head_dim;

        for (uint32_t dt = 0u; dt < nd; dt++) {
            uint32_t d_base = dt * 32u;
            HVX_Vector v_max = Q6_V_vzero();
            for (uint32_t kj = 0u; kj < t_valid; kj++) {
                HVX_Vector vv = *(const HVX_UVector *)(const void *)(v + (size_t)kj * D + hoff + d_base);
                v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vand_VV(vv, v_abs_mask));
            }
            float amax_v[32] __attribute__((aligned(128)));
            *((HVX_Vector *)(void *)amax_v) = v_max;
            for (uint32_t ln = 0u; ln < 32u; ln++) {
                roar_pow2_scale_for_max(amax_v[ln], &g_wa_sv[d_base + ln], &g_wa_inv_sv[d_base + ln]);
            }
        }

        roar_wa_pack_head_job_t pj = {
            q, k, v, D, hoff, t_valid, head_dim, nt, nd_al, q_tiles, k_tiles, v_tiles
        };
        roar_parallel_for(nt, roar_wa_pack_qkv_tile_worker, &pj);

        roar_wa_ring_t *r = &g_wa_ring;
        for (uint32_t s = 0u; s < n_slots; s++) {
            r->slots[s].state = ROAR_WA_SLOT_FREE;
            r->slots[s].qt = 0u;
        }
        r->q_done_count = 0u;
        r->n_slots      = n_slots;
        r->nt           = nt;
        r->nd           = nd;
        r->nd_al        = nd_al;
        r->t_valid      = t_valid;
        r->t_pad        = t_pad;
        r->stride_d     = D;
        r->hoff         = hoff;
        r->scale        = scale;
        r->bias_tile    = bias_tile;
        r->q_tiles      = q_tiles;
        r->k_tiles      = k_tiles;
        r->v_tiles      = v_tiles;
        r->slots_base   = slots_base;
        r->slot_stride  = (uint32_t)slot_b;
        r->slot_p_off   = (uint32_t)s_b;
        r->slot_o_off   = (uint32_t)(s_b + p_b);
        r->slot_sc_off  = (uint32_t)(s_b + p_b + o_b);
        r->out          = out;
        roar_parallel_for(n_thr, roar_wa_head_ring_worker, r);
    }
    return 1;
}

/* ============================================================================
 * 2x Conv1d GELU(erf) Stem:
 *   conv0: [n_mels, n_mel_frames] -> [n_mel_frames, d] (k=3, s=1, p=1) + GELU
 *   conv1: [n_mel_frames, d]      -> [t_enc, d]        (k=3, s=2, p=1) + GELU
 *   (conv1_w is pre-transposed to [d, 3, d] at pack time so t_out >= 1 reads
 *    3 contiguous rows of conv0_out with zero im2col copy!)
 * ============================================================================ */

static ROAR_NOINLINE int32_t roar_whisper_stem_f32(
    const RoarWhisperModelDesc *m,
    const roar_whisper_session_ptrs_t *s,
    const float *mel,
    uint32_t n_mel_frames,
    int allow_hmx,
    uint32_t *t_enc_out) {
    uint32_t n_mels = m->n_mels;
    uint32_t d = m->enc_d_model;
    if (n_mel_frames == 0u || (n_mel_frames & 1u) != 0u) return -10;
    uint32_t t_enc = n_mel_frames / 2u;
    if (t_enc == 0u || t_enc > m->enc_max_pos) return -11;

    const float *c0_w = (const float *)roar_slab_ptr(
        m->slab_va, m->n_slabs, m->conv0_w.slab_id, m->conv0_w.qs_off);
    const float *c0_b = roar_whisper_vec_ptr(m, &m->conv0_b);
    const float *c1_w = (const float *)roar_slab_ptr(
        m->slab_va, m->n_slabs, m->conv1_w.slab_id, m->conv1_w.qs_off);
    const float *c1_b = roar_whisper_vec_ptr(m, &m->conv1_b);
    const float *pos_emb = roar_whisper_vec_ptr(m, &m->enc_pos_emb);
    if (!c0_w || !c0_b || !c1_w || !c1_b || !pos_emb) return -12;
    if (m->conv0_w.dtype != ROAR_DTYPE_F32 || m->conv1_w.dtype != ROAR_DTYPE_F32) return -13;

    /* 1. conv0: tiled im2col [chunk, n_mels * 3] -> conv0_out [n_mel_frames, d] */
    uint32_t k0_in = n_mels * 3u;
    int c0_sc_ready = 0;
    for (uint32_t t0 = 0u; t0 < n_mel_frames; t0 += ROAR_WHISPER_STEM_CHUNK) {
        uint32_t tb = n_mel_frames - t0;
        if (tb > ROAR_WHISPER_STEM_CHUNK) tb = ROAR_WHISPER_STEM_CHUNK;

        for (uint32_t lt = 0u; lt < tb; lt++) {
            uint32_t to = t0 + lt;
            int32_t base_t = (int32_t)to - 1;
            float *dst = s->stem_im2col + (size_t)lt * k0_in;
            if (base_t >= 0 && (uint32_t)base_t + 3u <= n_mel_frames) {
                uint32_t bt = (uint32_t)base_t;
                for (uint32_t ic = 0u; ic < n_mels; ic++) {
                    const float *sr = mel + (size_t)ic * n_mel_frames + bt;
                    float *dr = dst + (size_t)ic * 3u;
                    dr[0] = sr[0];
                    dr[1] = sr[1];
                    dr[2] = sr[2];
                }
            } else {
                for (uint32_t ic = 0u; ic < n_mels; ic++) {
                    const float *sr = mel + (size_t)ic * n_mel_frames;
                    float *dr = dst + (size_t)ic * 3u;
                    for (uint32_t ki = 0u; ki < 3u; ki++) {
                        int32_t ti = base_t + (int32_t)ki;
                        dr[ki] = (ti >= 0 && (uint32_t)ti < n_mel_frames) ? sr[ti] : 0.0f;
                    }
                }
            }
        }

        if (allow_hmx != ROAR_HMX_MODE_OFF &&
            roar_whisper_f32_gemm_hmx(c0_w, c0_b, s->stem_im2col, d, k0_in, k0_in, tb,
                                      c0_sc_ready, s->conv0_out + (size_t)t0 * d)) {
            c0_sc_ready = 1;
        } else {
            roar_whisper_f32_gemm(c0_w, c0_b, s->stem_im2col, d, k0_in, k0_in, tb,
                                  s->conv0_out + (size_t)t0 * d);
        }
    }
    roar_whisper_gelu_erf_inplace_f32(s->conv0_out, n_mel_frames * d);

    /* 2. conv1: zero-copy strided GEMM on [t-1, t, t+1] time-major rows */
    uint32_t k1_in = 3u * d;
    roar_zero_f32(s->stem_pad_in, d);
    roar_copy_f32(s->stem_pad_in + d, s->conv0_out, d);
    if (n_mel_frames > 1u) {
        roar_copy_f32(s->stem_pad_in + 2u * d, s->conv0_out + d, d);
    } else {
        roar_zero_f32(s->stem_pad_in + 2u * d, d);
    }
    roar_whisper_f32_gemm(c1_w, c1_b, s->stem_pad_in, d, k1_in, k1_in, 1u, s->enc_x);

    if (t_enc > 1u) {
        if (allow_hmx == ROAR_HMX_MODE_OFF ||
            !roar_whisper_f32_gemm_hmx(c1_w, c1_b, s->conv0_out + d, d, k1_in, 2u * d, t_enc - 1u,
                                       0, s->enc_x + d)) {
            roar_whisper_f32_gemm(c1_w, c1_b, s->conv0_out + d, d, k1_in, 2u * d, t_enc - 1u,
                                  s->enc_x + d);
        }
    }
    roar_whisper_gelu_erf_inplace_f32(s->enc_x, t_enc * d);

    /* Add learned positional embedding [t_enc, d] */
    roar_add_scaled_inplace_f32(s->enc_x, pos_emb, 1.0f, t_enc * d);

    *t_enc_out = t_enc;
    return 0;
}

/* ============================================================================
 * Method 9: roar_op_whisper_encode
 * ============================================================================ */

static int32_t roar_op_whisper_encode(
    const RoarWhisperEncodeIn *in,
    const RoarWhisperModelDesc *m,
    const float *mel,
    RoarWhisperEncodeOut *out) {
    if (!in || !m || !mel || !out) return -1;
    roar_zero_bytes((uint8_t *)out, (uint32_t)sizeof(*out));

    roar_whisper_session_ptrs_t s;
    if (roar_whisper_session_layout(m, &s) != 0) {
        out->status = -2;
        return -2;
    }

    int hmx_ready = roar_hmx_is_ready();
    int allow_hmx = roar_hmx_mode_from_enc_flags(hmx_ready, in->flags);
    int allow_hmx_attn = (allow_hmx != ROAR_HMX_MODE_OFF && roar_hmx_attn_enabled()) ? 1 : 0;
    int use_udma = roar_udma_is_ready() ? 1 : 0;

    uint32_t d = m->enc_d_model;
    uint32_t nh = m->enc_n_heads;
    uint32_t hd = m->enc_head_dim;
    uint32_t d_ff = m->enc_ffn_dim;
    float eps = m->norm_eps;

    /* 1. 2x Conv1d GELU(erf) stem + learned pos_emb */
    uint64_t t0 = roar_qtimer_now();
    uint32_t t_enc = 0u;
    int32_t rc = roar_whisper_stem_f32(m, &s, mel, in->n_mel_frames, allow_hmx, &t_enc);
    uint64_t t1 = roar_qtimer_now();
    out->stem_us = roar_qtimer_us(t1 - t0);
    if (rc != 0) {
        out->status = rc;
        return rc;
    }
    uint32_t td = t_enc * d;
    roar_whisper_maybe_dump_f32(in, out, s.enc_x, td);

    /* Compute max d_ff tile that fits [t_enc, ff_tile] inside s.enc_ff (zero extra RAM!). */
    uint32_t cap_ff = ROAR_WHISPER_ENC_BATCH * d_ff;
    uint32_t ff_tile = (t_enc > 0u) ? ((cap_ff / t_enc) & ~31u) : 0u;
    if (ff_tile > 512u) ff_tile = 512u;

    /* 2. Pre-LN Transformer encoder blocks */
    for (uint32_t li = 0u; li < m->enc_n_layers; li++) {
        const RoarWhisperEncLayerDesc *b = &m->enc_layers[li];

        /* Pre-LN bidirectional self-attention: share 1 activation pack across Q, K, V! */
        roar_whisper_layernorm_rows_f32(
            s.enc_x,
            roar_whisper_vec_ptr(m, &b->norm_attn_w),
            roar_whisper_vec_ptr(m, &b->norm_attn_b),
            eps, t_enc, d, s.enc_h);

        roar_w_q8_proj_t qkv_projs[3] = {
            { &b->attn_q_w, roar_whisper_vec_ptr(m, &b->attn_q_b), s.enc_q, 0u, d, d, 0 },
            { &b->attn_k_w, NULL,                                  s.enc_k, 0u, d, d, 0 },
            { &b->attn_v_w, roar_whisper_vec_ptr(m, &b->attn_v_b), s.enc_v, 0u, d, d, 0 },
        };
        if (allow_hmx == ROAR_HMX_MODE_OFF ||
            !roar_whisper_q8_multi_gemm_hmx(m->slab_va, m->n_slabs, s.enc_h, d, t_enc, 0u, d, qkv_projs, 3u)) {
            roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->attn_q_w, qkv_projs[0].bias,
                                    s.enc_h, t_enc, s.enc_q, allow_hmx, use_udma);
            roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->attn_k_w, NULL,
                                    s.enc_h, t_enc, s.enc_k, allow_hmx, use_udma);
            roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->attn_v_w, qkv_projs[2].bias,
                                    s.enc_h, t_enc, s.enc_v, allow_hmx, use_udma);
        }

        if (!allow_hmx_attn ||
            !roar_whisper_bidir_attn_hmx_prepack(s.enc_q, s.enc_k, s.enc_v,
                                                 t_enc, nh, hd, s.enc_attn)) {
            roar_enc_bidir_attn_f32(s.enc_q, s.enc_k, s.enc_v,
                                    t_enc, nh, hd, s.enc_attn, allow_hmx_attn);
        }

        roar_whisper_linear_f32(m, &b->attn_out_w,
                                roar_whisper_vec_ptr(m, &b->attn_out_b),
                                s.enc_attn, t_enc, s.enc_proj, allow_hmx, use_udma);
        roar_add_scaled_inplace_f32(s.enc_x, s.enc_proj, 1.0f, td);

        /* Pre-LN FFN: d_ff-tiled fc1 (+bias) -> GELU(erf) -> fc2 (+bias), 1x weight load! */
        roar_whisper_layernorm_rows_f32(
            s.enc_x,
            roar_whisper_vec_ptr(m, &b->norm_ffn_w),
            roar_whisper_vec_ptr(m, &b->norm_ffn_b),
            eps, t_enc, d, s.enc_h);

        const float *fc1_b = roar_whisper_vec_ptr(m, &b->ffn_fc1_b);
        const float *fc2_b = roar_whisper_vec_ptr(m, &b->ffn_fc2_b);
        int fused_ff_ok = 0;
        if (allow_hmx != ROAR_HMX_MODE_OFF && ff_tile >= 32u &&
            b->ffn_fc1_w.dtype == ROAR_DTYPE_Q8_0 && b->ffn_fc2_w.dtype == ROAR_DTYPE_Q8_0 &&
            (d_ff & 31u) == 0u) {
            fused_ff_ok = 1;
            for (uint32_t ff0 = 0u; ff0 < d_ff; ff0 += ff_tile) {
                uint32_t fw = d_ff - ff0;
                if (fw > ff_tile) fw = ff_tile;
                roar_w_q8_proj_t p1 = { &b->ffn_fc1_w, fc1_b ? (fc1_b + ff0) : NULL, s.enc_ff, ff0, fw, fw, 0 };
                if (!roar_whisper_q8_multi_gemm_hmx(m->slab_va, m->n_slabs, s.enc_h, d, t_enc, 0u, d, &p1, 1u)) {
                    fused_ff_ok = 0;
                    break;
                }
                roar_whisper_gelu_erf_inplace_f32(s.enc_ff, t_enc * fw);
                int acc2 = (ff0 > 0u) ? 1 : 0;
                roar_w_q8_proj_t p2 = { &b->ffn_fc2_w, acc2 ? NULL : fc2_b, s.enc_proj, 0u, d, d, acc2 };
                if (!roar_whisper_q8_multi_gemm_hmx(m->slab_va, m->n_slabs, s.enc_ff, fw, t_enc, ff0, fw, &p2, 1u)) {
                    fused_ff_ok = 0;
                    break;
                }
            }
        }
        if (!fused_ff_ok) {
            for (uint32_t off = 0u; off < t_enc; off += ROAR_WHISPER_ENC_BATCH) {
                uint32_t ch = t_enc - off;
                if (ch > ROAR_WHISPER_ENC_BATCH) ch = ROAR_WHISPER_ENC_BATCH;
                roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->ffn_fc1_w, fc1_b,
                                        s.enc_h + (size_t)off * d, ch, s.enc_ff, allow_hmx, use_udma);
                roar_whisper_gelu_erf_inplace_f32(s.enc_ff, ch * d_ff);
                roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->ffn_fc2_w, fc2_b,
                                        s.enc_ff, ch, s.enc_proj + (size_t)off * d, allow_hmx, use_udma);
            }
        }
        roar_add_scaled_inplace_f32(s.enc_x, s.enc_proj, 1.0f, td);

        roar_whisper_maybe_dump_f32(in, out, s.enc_x, td);
    }

    /* 3. Final LayerNorm -> s.enc_h */
    roar_whisper_layernorm_rows_f32(
        s.enc_x,
        roar_whisper_vec_ptr(m, &m->enc_final_norm_w),
        roar_whisper_vec_ptr(m, &m->enc_final_norm_b),
        eps, t_enc, d, s.enc_h);

    uint64_t t2 = roar_qtimer_now();
    out->enc_us = roar_qtimer_us(t2 - t1);
    roar_whisper_maybe_dump_f32(in, out, s.enc_h, td);

    /* 4. One-shot Cross-KV precomputation directly into persistent FP16 head-major cache.
     * Each decoder layer shares 1 activation pack across cross_K and cross_V. */
    uint32_t nh_dec = m->dec_n_heads;
    uint32_t hd_dec = m->dec_head_dim;
    size_t cross_layer_elems = (size_t)nh_dec * m->enc_max_pos * hd_dec;
    for (uint32_t l = 0u; l < m->dec_n_layers; l++) {
        const RoarWhisperDecLayerDesc *db = &m->dec_layers[l];
        uint16_t *ck_l = s.cross_k + (size_t)l * cross_layer_elems;
        uint16_t *cv_l = s.cross_v + (size_t)l * cross_layer_elems;

        roar_w_q8_proj_t kv_projs[2] = {
            { &db->cross_k_w, NULL,                                     s.enc_k, 0u, d, d, 0 },
            { &db->cross_v_w, roar_whisper_vec_ptr(m, &db->cross_v_b),  s.enc_v, 0u, d, d, 0 },
        };
        if (allow_hmx == ROAR_HMX_MODE_OFF ||
            !roar_whisper_q8_multi_gemm_hmx(m->slab_va, m->n_slabs, s.enc_h, d, t_enc, 0u, d, kv_projs, 2u)) {
            roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &db->cross_k_w, NULL,
                                    s.enc_h, t_enc, s.enc_k, allow_hmx, use_udma);
            roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &db->cross_v_w, kv_projs[1].bias,
                                    s.enc_h, t_enc, s.enc_v, allow_hmx, use_udma);
        }
        roar_dec_kv_store_f16(s.enc_k, ck_l, nh_dec, hd_dec, m->enc_max_pos, 0u, t_enc);
        roar_dec_kv_store_f16(s.enc_v, cv_l, nh_dec, hd_dec, m->enc_max_pos, 0u, t_enc);
    }

    uint64_t t3 = roar_qtimer_now();
    out->cross_kv_us = roar_qtimer_us(t3 - t2);
    out->t_enc = t_enc;
    out->hmx_used = (uint32_t)allow_hmx;
    out->status = 0;
    return 0;
}

#endif /* ROAR_WHISPER_ENC_INC */