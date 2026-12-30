/* SPDX-License-Identifier: MIT
 * Speech & Conformer FP32 primitives and deterministic Cohere session slab layout.
 * Included inside roar_dsp_skel.c after roar_hmx_attn.inc.
 * All math matches engine/crates/roar-cpu/src/cohere/encoder.rs & kernels.rs 1:1.
 */
#ifndef ROAR_SPEECH_OPS_INC
#define ROAR_SPEECH_OPS_INC

#ifdef ROAR_DSP_MATH_INC
#define ROAR_SP_EXPF(x)    roar_expf(x)
#define ROAR_SP_SQRTF(x)   roar_sqrtf(x)
#define ROAR_SP_POWF(a, b) roar_powf((a), (b))
#define ROAR_SP_COSF(x)    roar_cosf(x)
#define ROAR_SP_SINF(x)    roar_sinf(x)
#else
#include <math.h>
#define ROAR_SP_EXPF(x)    expf(x)
#define ROAR_SP_SQRTF(x)   sqrtf(x)
#define ROAR_SP_POWF(a, b) powf((a), (b))
#define ROAR_SP_COSF(x)    cosf(x)
#define ROAR_SP_SINF(x)    sinf(x)
#endif
#include <stddef.h>
#include <stdint.h>

#define ROAR_ALIGN_UP(x, a) ((((uint64_t)(x)) + ((uint64_t)(a) - 1u)) & ~((uint64_t)(a) - 1u))

static inline void roar_zero_f32(float *dst, uint32_t n) {
    for (uint32_t i = 0u; i < n; i++) dst[i] = 0.0f;
}

static inline void roar_copy_f32(float *dst, const float *src, uint32_t n) {
    for (uint32_t i = 0u; i < n; i++) dst[i] = src[i];
}

static inline void roar_zero_bytes(uint8_t *dst, uint32_t n) {
    for (uint32_t i = 0u; i < n; i++) dst[i] = 0u;
}

static inline void roar_copy_bytes(uint8_t *dst, const uint8_t *src, uint32_t n) {
    for (uint32_t i = 0u; i < n; i++) dst[i] = src[i];
}

static inline float roar_sigmoid_f32(float x) {
    if (x >= 88.0f) return 1.0f;
    if (x <= -88.0f) return 0.0f;
    return 1.0f / (1.0f + ROAR_SP_EXPF(-x));
}

static inline float roar_silu_f32(float x) {
    return x * roar_sigmoid_f32(x);
}

static inline uint32_t roar_subsample_stage(uint32_t len, uint32_t sk, uint32_t stride) {
    if (stride == 0u || sk == 0u) return 0u;
    int32_t p = (int32_t)((sk - 1u) / 2u);
    int32_t n = (int32_t)len + 2 * p - (int32_t)sk;
    int32_t s = (int32_t)stride;
    int32_t q = (n >= 0) ? (n / s) : -((-n + s - 1) / s);
    return (q + 1 > 0) ? (uint32_t)(q + 1) : 0u;
}

static inline uint32_t roar_subsample_length(uint32_t len, uint32_t n_stages, uint32_t sk, uint32_t stride) {
    for (uint32_t i = 0u; i < n_stages; i++) {
        len = roar_subsample_stage(len, sk, stride);
    }
    return len;
}

/* ============================================================================
 * Deterministic Cohere Session Slab Layout (128 B-aligned sub-buffers)
 * ============================================================================ */

typedef struct {
    /* Encoder FP32 scratch */
    float *enc_x;
    float *enc_h;
    float *enc_q;
    float *enc_k;          /* max(enc_d_model, dec_d_model) wide for cross-KV precompute */
    float *enc_v;          /* max(enc_d_model, dec_d_model) wide for cross-KV precompute */
    float *enc_attn_out;
    float *enc_proj;
    float *enc_conv_pw1;
    float *enc_conv_glu;
    float *enc_conv_dw;
    float *enc_ff_scratch; /* 2 * 128 * max(enc_d_ff, dec_d_ff) */
    float *stem_flat;
    float *enc_dec;
    float *rope_cos;
    float *rope_sin;

    /* Decoder FP16 head-major KV caches (persist across encode -> decode chunks) */
    uint16_t *cross_k;     /* [dec_n_layers, dec_n_heads, max_enc_frames, dec_head_dim] */
    uint16_t *cross_v;     /* [dec_n_layers, dec_n_heads, max_enc_frames, dec_head_dim] */
    uint16_t *self_k;      /* [dec_n_layers, dec_n_kv_heads, max_ctx, dec_head_dim] */
    uint16_t *self_v;      /* [dec_n_layers, dec_n_kv_heads, max_ctx, dec_head_dim] */

    /* Decoder FP32 scratch (max_prompt = ROAR_DSP_MAX_PROMPT_LEN) */
    float *dec_x;
    float *dec_h;
    float *dec_q;
    float *dec_k;
    float *dec_v;
    float *dec_attn;
    float *dec_proj;
    float *dec_ff_scratch; /* 2 * max_prompt * dec_d_ff */
    float *dec_logits;     /* vocab_size */
    float *dec_rope_cos;   /* max_prompt * dec_head_dim */
    float *dec_rope_sin;   /* max_prompt * dec_head_dim */

    /* Persistent PhraseBoost raw AC trie + argmax scratch */
    RoarPhraseBoostHeaderWire *boost_hdr;
    RoarPhraseBoostNodeWire   *boost_nodes;
    RoarPhraseBoostEdgeWire   *boost_edges;
    uint32_t                  *boost_seen_bits;
    uint32_t                   boost_seen_words;
    int32_t                   *boost_touched_tok;
    float                     *boost_touched_val;
    uint32_t                   boost_touched_cap;

    uint32_t f_out;
    uint32_t flat_dim;
    uint64_t total_bytes;
} roar_cohere_session_ptrs_t;

static int32_t roar_slab_carve(
    uint8_t *base,
    uint64_t cap,
    uint64_t *off,
    uint64_t bytes,
    void **out_ptr) {
    uint64_t cur = ROAR_ALIGN_UP(*off, 128u);
    if (cur < *off) return -1;
    if (bytes > UINT64_MAX - cur) return -1;
    uint64_t next = cur + bytes;
    if (next > cap) return -1;
    *out_ptr = base ? (void *)(base + cur) : NULL;
    *off = next;
    return 0;
}

static int32_t roar_cohere_session_layout(
    const RoarCohereModelDesc *m,
    roar_cohere_session_ptrs_t *p) {
    if (!m || !p) return -1;
    roar_zero_bytes((uint8_t *)p, (uint32_t)sizeof(*p));

    if (m->session_slab_va == 0u || m->session_slab_bytes == 0u) return -1;
    if (m->enc_d_model == 0u || m->enc_d_ff == 0u || m->enc_head_dim == 0u) return -1;
    if (m->dec_d_model == 0u || m->dec_d_ff == 0u || m->dec_n_layers == 0u) return -1;
    if (m->dec_n_heads == 0u || m->dec_n_kv_heads == 0u || m->dec_head_dim == 0u) return -1;
    if (m->max_enc_frames == 0u || m->max_ctx == 0u || m->vocab_size == 0u) return -1;
    if (m->sub_n_stages == 0u || m->sub_n_stages > ROAR_DSP_MAX_SUB_STAGES) return -1;
    if (m->sub_channels == 0u || m->sub_kernel == 0u || m->sub_stride == 0u) return -1;

    uint32_t f_out = roar_subsample_length(m->n_mels, m->sub_n_stages, m->sub_kernel, m->sub_stride);
    if (f_out == 0u) return -1;
    uint32_t flat_dim = m->sub_channels * f_out;
    p->f_out = f_out;
    p->flat_dim = flat_dim;

    uint8_t *base = (uint8_t *)(uintptr_t)m->session_slab_va;
    uint64_t cap = (uint64_t)m->session_slab_bytes;
    uint64_t off = 0u;

    uint64_t max_enc = (uint64_t)m->max_enc_frames;
    uint64_t ed = (uint64_t)m->enc_d_model;
    uint64_t ed_ff = (uint64_t)m->enc_d_ff;
    uint64_t dd = (uint64_t)m->dec_d_model;
    uint64_t dd_ff = (uint64_t)m->dec_d_ff;
    uint64_t enc_kv_d = (ed > dd) ? ed : dd;
    uint64_t max_ff = (ed_ff > dd_ff) ? ed_ff : dd_ff;
    uint64_t dec_kv_dim = (uint64_t)m->dec_n_kv_heads * (uint64_t)m->dec_head_dim;
    uint64_t mp = (uint64_t)ROAR_DSP_MAX_PROMPT_LEN;

    void *ptr = NULL;
#define ROAR_CARVE(field, type, count)                                           \
    do {                                                                         \
        uint64_t _cnt = (uint64_t)(count);                                       \
        if (_cnt > UINT64_MAX / sizeof(type)) return -1;                         \
        if (roar_slab_carve(base, cap, &off, _cnt * sizeof(type), &ptr) != 0)    \
            return -1;                                                           \
        p->field = (type *)ptr;                                                  \
    } while (0)

    /* Encoder FP32 */
    ROAR_CARVE(enc_x,          float, max_enc * ed);
    ROAR_CARVE(enc_h,          float, max_enc * ed);
    ROAR_CARVE(enc_q,          float, max_enc * ed);
    ROAR_CARVE(enc_k,          float, max_enc * enc_kv_d);
    ROAR_CARVE(enc_v,          float, max_enc * enc_kv_d);
    ROAR_CARVE(enc_attn_out,   float, max_enc * ed);
    ROAR_CARVE(enc_proj,       float, max_enc * ed);
    ROAR_CARVE(enc_conv_pw1,   float, max_enc * 2u * ed);
    ROAR_CARVE(enc_conv_glu,   float, max_enc * ed);
    ROAR_CARVE(enc_conv_dw,    float, max_enc * ed);
    ROAR_CARVE(enc_ff_scratch, float, 2u * 128u * max_ff);
    ROAR_CARVE(stem_flat,      float, max_enc * (uint64_t)flat_dim);
    ROAR_CARVE(enc_dec,        float, max_enc * dd);
    ROAR_CARVE(rope_cos,       float, max_enc * (uint64_t)m->enc_head_dim);
    ROAR_CARVE(rope_sin,       float, max_enc * (uint64_t)m->enc_head_dim);

    /* Decoder FP16 head-major KV caches */
    uint64_t cross_elems = (uint64_t)m->dec_n_layers * (uint64_t)m->dec_n_heads * max_enc * (uint64_t)m->dec_head_dim;
    uint64_t self_elems  = (uint64_t)m->dec_n_layers * (uint64_t)m->dec_n_kv_heads * (uint64_t)m->max_ctx * (uint64_t)m->dec_head_dim;
    ROAR_CARVE(cross_k, uint16_t, cross_elems);
    ROAR_CARVE(cross_v, uint16_t, cross_elems);
    ROAR_CARVE(self_k,  uint16_t, self_elems);
    ROAR_CARVE(self_v,  uint16_t, self_elems);

    /* Decoder FP32 scratch */
    ROAR_CARVE(dec_x,          float, mp * dd);
    ROAR_CARVE(dec_h,          float, mp * dd);
    ROAR_CARVE(dec_q,          float, mp * dd);
    ROAR_CARVE(dec_k,          float, mp * dec_kv_dim);
    ROAR_CARVE(dec_v,          float, mp * dec_kv_dim);
    ROAR_CARVE(dec_attn,       float, mp * dd);
    ROAR_CARVE(dec_proj,       float, mp * dd);
    ROAR_CARVE(dec_ff_scratch, float, 2u * mp * dd_ff);
    ROAR_CARVE(dec_logits,     float, (uint64_t)m->vocab_size);
    ROAR_CARVE(dec_rope_cos,   float, mp * (uint64_t)m->dec_head_dim);
    ROAR_CARVE(dec_rope_sin,   float, mp * (uint64_t)m->dec_head_dim);

    /* Persistent PhraseBoost raw AC trie + argmax scratch */
    uint32_t seen_words = (m->vocab_size + 31u) / 32u;
    ROAR_CARVE(boost_hdr,         RoarPhraseBoostHeaderWire, 1u);
    ROAR_CARVE(boost_nodes,       RoarPhraseBoostNodeWire,   ROAR_DSP_MAX_BOOST_NODES);
    ROAR_CARVE(boost_edges,       RoarPhraseBoostEdgeWire,   ROAR_DSP_MAX_BOOST_EDGES);
    ROAR_CARVE(boost_seen_bits,   uint32_t, seen_words);
    ROAR_CARVE(boost_touched_tok, int32_t,  ROAR_DSP_MAX_BOOST_EDGES);
    ROAR_CARVE(boost_touched_val, float,    ROAR_DSP_MAX_BOOST_EDGES);
#undef ROAR_CARVE

    p->boost_seen_words = seen_words;
    p->boost_touched_cap = ROAR_DSP_MAX_BOOST_EDGES;
    p->total_bytes = ROAR_ALIGN_UP(off, 128u);
    if (p->total_bytes > cap) return -1;
    return 0;
}

/* ============================================================================
 * FP32 RMSNorm (multi-threaded over rows; never FP16)
 * ============================================================================ */

typedef struct {
    const float *x;
    const float *w;
    float *out;
    float eps;
    uint32_t dim;
    float inv_dim;
} roar_rmsnorm_arg_t;

static void roar_rmsnorm_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_rmsnorm_arg_t *a = (const roar_rmsnorm_arg_t *)arg;
    uint32_t dim = a->dim;
    float inv_dim = a->inv_dim;
    float eps = a->eps;
    const float *w = a->w;
    for (uint32_t r = start; r < end; r++) {
        const float *xr = a->x + (size_t)r * dim;
        float *orow = a->out + (size_t)r * dim;
        float sum_sq = 0.0f;
#ifdef ROAR_HVX_HELPERS_DEFINED
#ifdef ROAR_DSP_MATH_INC
        if (r + 2u < end && dim >= 256u) {
            roar_l2fetch_1d(a->x + (size_t)(r + 2u) * dim, dim * 4u);
        }
#endif
        sum_sq = roar_hvx_row_sum_sq_f32(xr, dim);
#else
        for (uint32_t i = 0u; i < dim; i++) {
            float v = xr[i];
            sum_sq += v * v;
        }
#endif
        float inv_rms = 1.0f / ROAR_SP_SQRTF(sum_sq * inv_dim + eps);
        uint32_t i = 0u;
#ifdef ROAR_HVX_HELPERS_DEFINED
        HVX_Vector v_inv = roar_hvx_vsplat_f32(inv_rms);
        if (w) {
            for (; i + 32u <= dim; i += 32u) {
                HVX_Vector vx = *(const HVX_UVector *)(const void *)(xr + i);
                HVX_Vector vw = *(const HVX_UVector *)(const void *)(w + i);
                HVX_Vector vt = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx, v_inv));
                *((HVX_UVector *)(void *)(orow + i)) =
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vt, vw));
            }
        } else {
            for (; i + 32u <= dim; i += 32u) {
                HVX_Vector vx = *(const HVX_UVector *)(const void *)(xr + i);
                *((HVX_UVector *)(void *)(orow + i)) =
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx, v_inv));
            }
        }
#endif
        if (w) {
            for (; i < dim; i++) {
                orow[i] = xr[i] * inv_rms * w[i];
            }
        } else {
            for (; i < dim; i++) {
                orow[i] = xr[i] * inv_rms;
            }
        }
    }
}

static ROAR_NOINLINE void roar_rms_norm_rows_f32(
    const float *x,
    const float *weight,
    float eps,
    uint32_t rows,
    uint32_t dim,
    float *out) {
    if (rows == 0u || dim == 0u) return;
    roar_rmsnorm_arg_t a;
    a.x = x;
    a.w = weight;
    a.out = out;
    a.eps = eps;
    a.dim = dim;
    a.inv_dim = 1.0f / (float)dim;
    if (rows >= 8u && (uint64_t)rows * dim >= 4096u) {
        roar_parallel_for(rows, roar_rmsnorm_worker, &a);
    } else {
        roar_rmsnorm_worker(0u, 1u, 0u, rows, &a);
    }
}

static ROAR_NOINLINE void roar_rms_norm_heads_inplace_f32(
    float *x,
    const float *weight,
    float eps,
    uint32_t n_tokens,
    uint32_t n_heads,
    uint32_t head_dim) {
    roar_rms_norm_rows_f32(x, weight, eps, n_tokens * n_heads, head_dim, x);
}

/* ============================================================================
 * NeoX Half-Split RoPE (1:1 with roar-cpu/src/kernels.rs)
 * ============================================================================ */

static ROAR_NOINLINE void roar_fill_rope_tables_f32(
    float theta,
    uint32_t head_dim,
    uint32_t pos0,
    uint32_t n_pos,
    float *cos_out,
    float *sin_out) {
    if (n_pos == 0u || head_dim < 2u || (head_dim & 1u) != 0u) return;
    uint32_t half = head_dim / 2u;
    for (uint32_t i = 0u; i < half; i++) {
        float e = (float)(2u * i) / (float)head_dim;
        float inv_freq = 1.0f / ROAR_SP_POWF(theta, e);
        for (uint32_t t = 0u; t < n_pos; t++) {
            float ang = (float)(pos0 + t) * inv_freq;
            float cv = ROAR_SP_COSF(ang);
            float sv = ROAR_SP_SINF(ang);
            float *ct = cos_out + (size_t)t * head_dim;
            float *st = sin_out + (size_t)t * head_dim;
            ct[i] = cv;
            ct[i + half] = cv;
            st[i] = sv;
            st[i + half] = sv;
        }
    }
}

typedef struct {
    float *x;
    const float *cos_tab;
    const float *sin_tab;
    uint32_t n_heads;
    uint32_t head_dim;
} roar_rope_arg_t;

static void roar_rope_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_rope_arg_t *a = (const roar_rope_arg_t *)arg;
    uint32_t nh = a->n_heads;
    uint32_t hd = a->head_dim;
    uint32_t half = hd / 2u;
    for (uint32_t t = start; t < end; t++) {
        const float *ct = a->cos_tab + (size_t)t * hd;
        const float *st = a->sin_tab + (size_t)t * hd;
        for (uint32_t h = 0u; h < nh; h++) {
            float *row = a->x + ((size_t)t * nh + h) * hd;
            uint32_t i = 0u;
#ifdef ROAR_HVX_HELPERS_DEFINED
            for (; i + 32u <= half; i += 32u) {
                HVX_Vector vx0 = *(const HVX_UVector *)(const void *)(row + i);
                HVX_Vector vx1 = *(const HVX_UVector *)(const void *)(row + i + half);
                HVX_Vector vc  = *(const HVX_UVector *)(const void *)(ct + i);
                HVX_Vector vs  = *(const HVX_UVector *)(const void *)(st + i);
                HVX_Vector v_out0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(vx0, vc), Q6_Vqf32_vmpy_VsfVsf(vx1, vs)));
                HVX_Vector v_out1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(vx0, vs), Q6_Vqf32_vmpy_VsfVsf(vx1, vc)));
                *((HVX_UVector *)(void *)(row + i))        = v_out0;
                *((HVX_UVector *)(void *)(row + i + half)) = v_out1;
            }
#endif
            for (; i < half; i++) {
                float x0 = row[i];
                float x1 = row[i + half];
                float c = ct[i];
                float s = st[i];
                row[i] = x0 * c - x1 * s;
                row[i + half] = x0 * s + x1 * c;
            }
        }
    }
}

static ROAR_NOINLINE void roar_apply_rope_neox_inplace_f32(
    float *x,
    const float *cos_tab,
    const float *sin_tab,
    uint32_t n_tokens,
    uint32_t n_heads,
    uint32_t head_dim) {
    if (n_tokens == 0u || n_heads == 0u || head_dim < 2u || (head_dim & 1u) != 0u) return;
    roar_rope_arg_t a;
    a.x = x;
    a.cos_tab = cos_tab;
    a.sin_tab = sin_tab;
    a.n_heads = n_heads;
    a.head_dim = head_dim;
    if (n_tokens >= 8u && (uint64_t)n_tokens * n_heads * head_dim >= 4096u) {
        roar_parallel_for(n_tokens, roar_rope_worker, &a);
    } else {
        roar_rope_worker(0u, 1u, 0u, n_tokens, &a);
    }
}

/* ============================================================================
 * GLU, SwiGLU Split & Scaled Residual Add
 * ============================================================================ */

typedef struct {
    const float *x;
    float *out;
    uint32_t dim;
} roar_glu_arg_t;

static void roar_glu_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_glu_arg_t *a = (const roar_glu_arg_t *)arg;
    uint32_t d = a->dim;
    for (uint32_t r = start; r < end; r++) {
        const float *src = a->x + (size_t)r * 2u * d;
        const float *b = src + d;
        float *dst = a->out + (size_t)r * d;
        uint32_t c = 0u;
#ifdef ROAR_HVX_HELPERS_DEFINED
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

static ROAR_NOINLINE void roar_glu_rows_f32(
    const float *x, uint32_t rows, uint32_t dim, float *out) {
    if (rows == 0u || dim == 0u) return;
    roar_glu_arg_t a;
    a.x = x;
    a.out = out;
    a.dim = dim;
    if (rows >= 8u && (uint64_t)rows * dim >= 4096u) {
        roar_parallel_for(rows, roar_glu_worker, &a);
    } else {
        roar_glu_worker(0u, 1u, 0u, rows, &a);
    }
}

static ROAR_NOINLINE void roar_swiglu_split_inplace_f32(
    float *gate, const float *up, uint32_t n) {
    uint32_t i = 0u;
#ifdef ROAR_HVX_HELPERS_DEFINED
    for (; i + 32u <= n; i += 32u) {
        HVX_Vector vg = *(const HVX_UVector *)(const void *)(gate + i);
        HVX_Vector vu = *(const HVX_UVector *)(const void *)(up + i);
        *((HVX_UVector *)(void *)(gate + i)) =
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(roar_hvx_silu_sf(vg), vu));
    }
#endif
    for (; i < n; i++) {
        gate[i] = roar_silu_f32(gate[i]) * up[i];
    }
}

typedef struct {
    float *dst;
    const float *src;
    float scale;
    uint32_t n;
} roar_add_scaled_arg_t;

static inline void roar_add_scaled_range_f32(
    float *dst, const float *src, float s, uint32_t i0, uint32_t i1) {
    uint32_t i = i0;
#ifdef ROAR_HVX_HELPERS_DEFINED
    if (s == 1.0f) {
        for (; i + 32u <= i1; i += 32u) {
            HVX_Vector vd = *(const HVX_UVector *)(const void *)(dst + i);
            HVX_Vector vs = *(const HVX_UVector *)(const void *)(src + i);
            *((HVX_UVector *)(void *)(dst + i)) =
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vd, vs));
        }
    } else {
        HVX_Vector v_s = roar_hvx_vsplat_f32(s);
        for (; i + 32u <= i1; i += 32u) {
            HVX_Vector vd = *(const HVX_UVector *)(const void *)(dst + i);
            HVX_Vector vs = *(const HVX_UVector *)(const void *)(src + i);
            *((HVX_UVector *)(void *)(dst + i)) =
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vs, v_s), vd));
        }
    }
#endif
    if (s == 1.0f) {
        for (; i < i1; i++) dst[i] += src[i];
    } else {
        for (; i < i1; i++) dst[i] += s * src[i];
    }
}

static void roar_add_scaled_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_add_scaled_arg_t *a = (const roar_add_scaled_arg_t *)arg;
    uint32_t i0 = start * 256u;
    uint32_t i1 = end * 256u;
    if (i1 > a->n) i1 = a->n;
    roar_add_scaled_range_f32(a->dst, a->src, a->scale, i0, i1);
}

static ROAR_NOINLINE void roar_add_scaled_inplace_f32(
    float *dst, const float *src, float scale, uint32_t n) {
    if (n == 0u) return;
    if (n >= 4096u) {
        roar_add_scaled_arg_t a;
        a.dst = dst;
        a.src = src;
        a.scale = scale;
        a.n = n;
        uint32_t chunks = (n + 255u) / 256u;
        roar_parallel_for(chunks, roar_add_scaled_worker, &a);
    } else {
        roar_add_scaled_range_f32(dst, src, scale, 0u, n);
    }
}

/* ============================================================================
 * Depthwise Conv1d + Folded Eval BN + SiLU (time-major [T, channels])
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
    uint32_t pad;
} roar_dw_conv1d_arg_t;

static void roar_dw_conv1d_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_dw_conv1d_arg_t *a = (const roar_dw_conv1d_arg_t *)arg;
    const float *x = a->x;
    const float *w = a->dw_w;
    const float *b = a->dw_b;
    const float *alpha = a->bn_alpha;
    const float *beta = a->bn_beta;
    float *out = a->out;
    uint32_t tv = a->t_valid;
    uint32_t C = a->channels;
    uint32_t K = a->kernel;
    uint32_t pad = a->pad;

    /* Parallelize over channels in 32-channel HVX blocks */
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
            float y = acc * av + betav;
            out[(size_t)t * C + c] = roar_silu_f32(y);
        }
    }
}

static ROAR_NOINLINE void roar_dw_conv1d_bn_silu_f32(
    const float *x,
    const float *dw_w,
    const float *dw_b,
    const float *bn_alpha,
    const float *bn_beta,
    uint32_t t_len,
    uint32_t t_valid,
    uint32_t channels,
    uint32_t kernel,
    float *out) {
    uint32_t tv = (t_valid < t_len) ? t_valid : t_len;
    if (tv < t_len) {
        roar_zero_f32(out + (size_t)tv * channels, (t_len - tv) * channels);
    }
    if (tv == 0u || channels == 0u || kernel == 0u) return;

    roar_dw_conv1d_arg_t a;
    a.x = x;
    a.dw_w = dw_w;
    a.dw_b = dw_b;
    a.bn_alpha = bn_alpha;
    a.bn_beta = bn_beta;
    a.out = out;
    a.t_valid = tv;
    a.channels = channels;
    a.kernel = kernel;
    a.pad = (kernel - 1u) / 2u;

    uint32_t c_blocks = (channels + 31u) / 32u;
    if (c_blocks >= 2u && (uint64_t)tv * channels * kernel >= 32768u) {
        roar_parallel_for(c_blocks, roar_dw_conv1d_worker, &a);
    } else {
        roar_dw_conv1d_worker(0u, 1u, 0u, c_blocks, &a);
    }
}

/* ============================================================================
 * Time-Tiled DwStridingSubsampling Stem in VTCM_HMX_POOL (exact FP32 parity)
 * ============================================================================ */

#ifdef VTCM_HMX_POOL_OFF
#define ROAR_HMX_POOL_OFFSET VTCM_HMX_POOL_OFF
#elif !defined(ROAR_HMX_POOL_OFFSET)
#define ROAR_HMX_POOL_OFFSET (4096u * 1024u)
#endif

typedef struct {
    const float *mel;         /* [n_mels, n_mel_frames] row-major */
    const float *mel_t;       /* optional [mel_t_len, mel_t_stride] padded transpose in VTCM */
    uint32_t     mel_ih0;
    uint32_t     mel_t_len;
    uint32_t     mel_t_stride;
    const float *conv0_w;     /* [sc, sk, sk] */
    const float *conv0_b;     /* [sc] */
    float *out_nchw;          /* [sc, t_len, f_out] */
    uint32_t n_mels;
    uint32_t n_mel_frames;
    uint32_t t_full;
    uint32_t t_valid;
    uint32_t t_lo;
    uint32_t t_hi;
    uint32_t f_out;
    uint32_t sc;
    uint32_t sk;
    uint32_t stride;
    uint32_t pad;
} roar_stem_conv0_arg_t;

static void roar_stem_conv0_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_stem_conv0_arg_t *a = (const roar_stem_conv0_arg_t *)arg;
    uint32_t t_len = a->t_hi - a->t_lo;
    uint32_t hw_out = t_len * a->f_out;
    uint32_t k_hw = a->sk * a->sk;
    int32_t pad = (int32_t)a->pad;
    int32_t stride = (int32_t)a->stride;
    int32_t h_in = (int32_t)a->n_mel_frames;
    int32_t w_in = (int32_t)a->n_mels;

#ifdef ROAR_HVX_HELPERS_DEFINED
    if (a->mel_t && a->sk == 3u && a->stride == 2u && a->pad == 1u && (a->f_out & 31u) == 0u) {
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
                if (gt >= a->t_valid) {
                    for (uint32_t ow = 0u; ow < a->f_out; ow += 32u) {
                        *((HVX_UVector *)(void *)(o_row + ow)) = v_zero;
                    }
                    continue;
                }
                int32_t ih0 = (int32_t)gt * 2 - 1;
                for (uint32_t ow = 0u; ow < a->f_out; ow += 32u) {
                    HVX_Vector acc = Q6_Vqf32_vadd_VsfVsf(v_bv, v_zero);
                    uint32_t base_col = ow * 2u; /* padded mel_t has iw=-1 at col 0 */
                    for (uint32_t ky = 0u; ky < 3u; ky++) {
                        int32_t ih = ih0 + (int32_t)ky;
                        if (ih < 0 || ih >= h_in) continue;
                        const float *mr = a->mel_t + (size_t)((uint32_t)ih - a->mel_ih0) * a->mel_t_stride + base_col;
                        HVX_Vector m0 = *(const HVX_UVector *)(const void *)(mr +  0u);
                        HVX_Vector m1 = *(const HVX_UVector *)(const void *)(mr + 32u);
                        HVX_VectorPair d01 = Q6_W_vdeal_VVR(m1, m0, -4); /* lo=even (kx=0), hi=odd (kx=1) */
                        HVX_Vector m2 = *(const HVX_UVector *)(const void *)(mr +  2u);
                        HVX_Vector m3 = *(const HVX_UVector *)(const void *)(mr + 34u);
                        HVX_VectorPair d23 = Q6_W_vdeal_VVR(m3, m2, -4); /* lo=even+2 (kx=2) */
                        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(d01), vw[ky * 3u + 0u]));
                        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(d01), vw[ky * 3u + 1u]));
                        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(d23), vw[ky * 3u + 2u]));
                    }
                    *((HVX_UVector *)(void *)(o_row + ow)) = roar_hvx_silu_sf(Q6_Vsf_equals_Vqf32(acc));
                }
            }
        }
        return;
    }
#endif

    for (uint32_t oc = start; oc < end; oc++) {
        float bv = a->conv0_b ? a->conv0_b[oc] : 0.0f;
        const float *w_oc = a->conv0_w + (size_t)oc * k_hw;
        float *o_base = a->out_nchw + (size_t)oc * hw_out;
        for (uint32_t lt = 0u; lt < t_len; lt++) {
            uint32_t gt = a->t_lo + lt;
            float *o_row = o_base + (size_t)lt * a->f_out;
            if (gt >= a->t_valid) {
                for (uint32_t ow = 0u; ow < a->f_out; ow++) o_row[ow] = 0.0f;
                continue;
            }
            int32_t ih0 = (int32_t)gt * stride - pad;
            for (uint32_t ow = 0u; ow < a->f_out; ow++) {
                int32_t iw0 = (int32_t)ow * stride - pad;
                float acc = bv;
                for (uint32_t ky = 0u; ky < a->sk; ky++) {
                    int32_t ih = ih0 + (int32_t)ky;
                    if (ih < 0 || ih >= h_in) continue;
                    const float *w_row = w_oc + ky * a->sk;
                    for (uint32_t kx = 0u; kx < a->sk; kx++) {
                        int32_t iw = iw0 + (int32_t)kx;
                        if (iw < 0 || iw >= w_in) continue;
                        /* mel is [n_mels, n_mel_frames], transposed view [ih, iw] = mel[iw * n_mel_frames + ih] */
                        acc += a->mel[(size_t)iw * a->n_mel_frames + (uint32_t)ih] * w_row[kx];
                    }
                }
                o_row[ow] = acc;
            }
#ifdef ROAR_HVX_HELPERS_DEFINED
            uint32_t owv = 0u;
            for (; owv + 32u <= a->f_out; owv += 32u) {
                HVX_Vector v = *(const HVX_UVector *)(const void *)(o_row + owv);
                *((HVX_UVector *)(void *)(o_row + owv)) = roar_hvx_silu_sf(v);
            }
            for (; owv < a->f_out; owv++) o_row[owv] = roar_silu_f32(o_row[owv]);
#else
            for (uint32_t owv = 0u; owv < a->f_out; owv++) o_row[owv] = roar_silu_f32(o_row[owv]);
#endif
        }
    }
}

typedef struct {
    const float *in_nchw;     /* [sc, in_len, f_in] */
    const float *dw_w;        /* [sc, sk, sk] */
    const float *dw_b;        /* [sc] */
    float *out_nchw;          /* [sc, out_len, f_out] */
    uint32_t in_lo;
    uint32_t in_len;
    uint32_t out_lo;
    uint32_t out_len;
    uint32_t t_full_in;
    uint32_t t_valid_out;
    uint32_t f_in;
    uint32_t f_out;
    uint32_t sc;
    uint32_t sk;
    uint32_t stride;
    uint32_t pad;
} roar_stem_dw_arg_t;

static void roar_stem_dw_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_stem_dw_arg_t *a = (const roar_stem_dw_arg_t *)arg;
    uint32_t hw_in = a->in_len * a->f_in;
    uint32_t hw_out = a->out_len * a->f_out;
    uint32_t k_hw = a->sk * a->sk;
    int32_t pad = (int32_t)a->pad;
    int32_t stride = (int32_t)a->stride;
    int32_t t_full_in = (int32_t)a->t_full_in;
    int32_t w_in = (int32_t)a->f_in;

#ifdef ROAR_HVX_HELPERS_DEFINED
    /* Pure-HVX fast paths for k=3, stride=2, pad=1 with ZERO scalar VTCM reads/writes. */
    if (a->sk == 3u && a->stride == 2u && a->pad == 1u &&
        a->f_in == 64u && a->f_out == 32u) {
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
                if (gt >= a->t_valid_out) {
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

    if (a->sk == 3u && a->stride == 2u && a->pad == 1u &&
        a->f_in == 32u && a->f_out == 16u) {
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
                if (gt0 < a->t_valid_out) {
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
                if (gt1 < a->t_valid_out) {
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

                HVX_Vector v_pair = Q6_V_vmux_QVV(q_lo64, v_out0, Q6_V_vror_VR(v_out1, 64));
                *((HVX_UVector *)(void *)(o_base + (size_t)lt * 16u)) = v_pair;
            }
            if (lt < a->out_len) {
                HVX_Vector v_out0 = v_zero;
                uint32_t gt0 = a->out_lo + lt;
                if (gt0 < a->t_valid_out) {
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

    for (uint32_t c = start; c < end; c++) {
        float bv = a->dw_b ? a->dw_b[c] : 0.0f;
        const float *i_base = a->in_nchw + (size_t)c * hw_in;
        const float *w_c = a->dw_w + (size_t)c * k_hw;
        float *o_base = a->out_nchw + (size_t)c * hw_out;
        for (uint32_t lt = 0u; lt < a->out_len; lt++) {
            uint32_t gt = a->out_lo + lt;
            float *o_row = o_base + (size_t)lt * a->f_out;
            if (gt >= a->t_valid_out) {
                for (uint32_t ow = 0u; ow < a->f_out; ow++) o_row[ow] = 0.0f;
                continue;
            }
            int32_t ih0 = (int32_t)gt * stride - pad;
            for (uint32_t ow = 0u; ow < a->f_out; ow++) {
                int32_t iw0 = (int32_t)ow * stride - pad;
                float acc = bv;
                for (uint32_t ky = 0u; ky < a->sk; ky++) {
                    int32_t gih = ih0 + (int32_t)ky;
                    if (gih < 0 || gih >= t_full_in) continue;
                    uint32_t lih = (uint32_t)gih - a->in_lo;
                    const float *i_row = i_base + (size_t)lih * a->f_in;
                    const float *w_row = w_c + ky * a->sk;
                    for (uint32_t kx = 0u; kx < a->sk; kx++) {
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
    const float *in_nchw;     /* [sc, t_len, f_dim] */
    const float *pw_w;        /* [sc, sc] */
    const float *pw_b;        /* [sc] */
    float *out_nchw;          /* [sc, t_len, f_dim] */
    uint32_t t_lo;
    uint32_t t_len;
    uint32_t t_valid_out;
    uint32_t f_dim;
    uint32_t sc;
} roar_stem_pw_arg_t;

static void roar_stem_pw_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_stem_pw_arg_t *a = (const roar_stem_pw_arg_t *)arg;
    uint32_t hw = a->t_len * a->f_dim;
    uint32_t sc = a->sc;
    uint32_t valid_rows = 0u;
    if (a->t_lo < a->t_valid_out) {
        valid_rows = a->t_valid_out - a->t_lo;
        if (valid_rows > a->t_len) valid_rows = a->t_len;
    }
    uint32_t valid_hw = valid_rows * a->f_dim;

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
            *((HVX_UVector *)(void *)(o0 + p)) = roar_hvx_silu_sf(Q6_Vsf_equals_Vqf32(acc0));
            *((HVX_UVector *)(void *)(o1 + p)) = roar_hvx_silu_sf(Q6_Vsf_equals_Vqf32(acc1));
            *((HVX_UVector *)(void *)(o2 + p)) = roar_hvx_silu_sf(Q6_Vsf_equals_Vqf32(acc2));
            *((HVX_UVector *)(void *)(o3 + p)) = roar_hvx_silu_sf(Q6_Vsf_equals_Vqf32(acc3));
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
            o0[p] = roar_silu_f32(a0);
            o1[p] = roar_silu_f32(a1);
            o2[p] = roar_silu_f32(a2);
            o3[p] = roar_silu_f32(a3);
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
            *((HVX_UVector *)(void *)(o_row + p)) = roar_hvx_silu_sf(Q6_Vsf_equals_Vqf32(acc));
        }
        for (; p < valid_hw; p++) {
            float acc = bv;
            for (uint32_t ic = 0u; ic < sc; ic++) acc += a->in_nchw[(size_t)ic * hw + p] * w_oc[ic];
            o_row[p] = roar_silu_f32(acc);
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
                float wt = w_oc[ic];
                acc += a->in_nchw[(size_t)ic * hw + p] * wt;
            }
            o_row[p] = roar_silu_f32(acc);
        }
        for (uint32_t p = valid_hw; p < hw; p++) {
            o_row[p] = 0.0f;
        }
    }
#endif
}

/* Compute exact stage input range [in_lo, in_hi) from desired output range [out_lo, out_hi). */
static inline void roar_stem_backprop_range(
    uint32_t out_lo,
    uint32_t out_hi,
    uint32_t t_full_in,
    uint32_t sk,
    uint32_t stride,
    uint32_t pad,
    uint32_t *in_lo_out,
    uint32_t *in_hi_out) {
    if (out_hi <= out_lo || t_full_in == 0u) {
        *in_lo_out = 0u;
        *in_hi_out = 0u;
        return;
    }
    int32_t lo = (int32_t)out_lo * (int32_t)stride - (int32_t)pad;
    int32_t hi = (int32_t)(out_hi - 1u) * (int32_t)stride - (int32_t)pad + (int32_t)(sk - 1u);
    if (lo < 0) lo = 0;
    if (hi >= (int32_t)t_full_in) hi = (int32_t)t_full_in - 1;
    if (hi < lo) {
        *in_lo_out = 0u;
        *in_hi_out = 0u;
    } else {
        *in_lo_out = (uint32_t)lo;
        *in_hi_out = (uint32_t)hi + 1u;
    }
}

/* L2-cached DDR buffer for padded mel_t transpose (avoids scalar VTCM writes in sub_b).
 * Covers mlen <= 144, mel_t_stride <= 136 (n_mels <= 128 + 4). */
static float g_stem_mel_t_ddr[144u * 136u] __attribute__((aligned(128)));

typedef struct {
    const float *mel;
    float *mel_t;
    uint32_t ih_lo;
    uint32_t n_mels;
    uint32_t n_mel_frames;
    uint32_t mel_t_stride;
} roar_stem_mel_t_arg_t;

static void roar_stem_mel_t_worker(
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
        dst_r[n_mels + 1u] = 0.0f;
        dst_r[n_mels + 2u] = 0.0f;
        dst_r[n_mels + 3u] = 0.0f;
    }
}

typedef struct {
    const float *sub_a;      /* [sc, out_len, f_final] in VTCM */
    float *stem_flat_out;    /* [t_valid, flat_dim] in DDR */
    uint32_t t0;
    uint32_t out_len;
    uint32_t f_final;
    uint32_t sc;
    uint32_t flat_dim;
} roar_stem_flatten_arg_t;

static void roar_stem_flatten_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_stem_flatten_arg_t *a = (const roar_stem_flatten_arg_t *)arg;
    uint32_t out_len = a->out_len;
    uint32_t f_final = a->f_final;
    uint32_t flat_dim = a->flat_dim;
    uint32_t tf = out_len * f_final;
    float *dst_base = a->stem_flat_out + (size_t)a->t0 * flat_dim;

#ifdef ROAR_HVX_HELPERS_DEFINED
    if (f_final == 16u) {
        float tmp[32] __attribute__((aligned(128)));
        for (uint32_t c = start; c < end; c++) {
            const float *src_c = a->sub_a + (size_t)c * tf;
            uint32_t col_off = c * 16u;
            uint32_t lt = 0u;
            for (; lt + 2u <= out_len; lt += 2u) {
                HVX_Vector v = *(const HVX_UVector *)(const void *)(src_c + (size_t)lt * 16u);
                *((HVX_Vector *)(void *)tmp) = v;
                roar_copy_f32(dst_base + (size_t)(lt + 0u) * flat_dim + col_off, tmp, 16u);
                roar_copy_f32(dst_base + (size_t)(lt + 1u) * flat_dim + col_off, tmp + 16u, 16u);
            }
            if (lt < out_len) {
                if (lt > 0u) {
                    HVX_Vector v = *(const HVX_UVector *)(const void *)(src_c + (size_t)(lt - 1u) * 16u);
                    *((HVX_Vector *)(void *)tmp) = v;
                    roar_copy_f32(dst_base + (size_t)lt * flat_dim + col_off, tmp + 16u, 16u);
                } else if (c + 1u < a->sc) {
                    HVX_Vector v = *(const HVX_UVector *)(const void *)src_c;
                    *((HVX_Vector *)(void *)tmp) = v;
                    roar_copy_f32(dst_base + col_off, tmp, 16u);
                } else {
                    roar_copy_f32(dst_base + col_off, src_c, 16u);
                }
            }
        }
        return;
    }
    if (f_final >= 32u && (f_final & 31u) == 0u) {
        for (uint32_t c = start; c < end; c++) {
            const float *src_c = a->sub_a + (size_t)c * tf;
            uint32_t col_off = c * f_final;
            for (uint32_t lt = 0u; lt < out_len; lt++) {
                const float *src = src_c + (size_t)lt * f_final;
                float *dst = dst_base + (size_t)lt * flat_dim + col_off;
                for (uint32_t f = 0u; f < f_final; f += 32u) {
                    HVX_Vector v = *(const HVX_UVector *)(const void *)(src + f);
                    *((HVX_UVector *)(void *)(dst + f)) = v;
                }
            }
        }
        return;
    }
#endif
    for (uint32_t c = start; c < end; c++) {
        const float *src_c = a->sub_a + (size_t)c * tf;
        uint32_t col_off = c * f_final;
        for (uint32_t lt = 0u; lt < out_len; lt++) {
            roar_copy_f32(dst_base + (size_t)lt * flat_dim + col_off,
                          src_c + (size_t)lt * f_final, f_final);
        }
    }
}

#if defined(ROAR_HVX_HELPERS_DEFINED) && defined(ROAR_DSP_HMX_F16_INC)
/* ============================================================================
 * FP16 HMX Cohere Stem Pointwise Conv (256x256, zero-transpose via Y = W @ X)
 *   A (act_tiles) = W[256, 256] pre-packed ONCE per encode (8x8 = 128 KiB each)
 *   B (wgt_tiles) = X = in_nchw[256, hw] packed contiguously (ZERO vscatter!)
 *   O (out_tiles) = Y = out_nchw[256, hw] unpacked contiguously with SiLU!
 * ============================================================================ */
#define ROAR_CO_PW_HMX_SC      256u
#define ROAR_CO_PW_HMX_NM      8u
#define ROAR_CO_PW_HMX_NK      8u
#define ROAR_CO_PW_HMX_RESERVE (1024u * 1024u) /* 1 MiB at VTCM_HMX_POOL + 0 */
#define ROAR_CO_PW_HMX_W0_OFF  4096u
#define ROAR_CO_PW_HMX_W1_OFF  (4096u + 64u * ROAR_HMX_TILE_BYTES)
#define ROAR_CO_PW_HMX_X_OFF   (264u * 1024u)
#define ROAR_CO_PW_HMX_MAX_NT  23u
#define ROAR_CO_PW_HMX_O_OFF   (ROAR_CO_PW_HMX_X_OFF + ROAR_CO_PW_HMX_MAX_NT * ROAR_CO_PW_HMX_NK * ROAR_HMX_TILE_BYTES)

_Static_assert((ROAR_CO_PW_HMX_W0_OFF % 4096u) == 0u, "CO PW HMX W0 4K align");
_Static_assert((ROAR_CO_PW_HMX_W1_OFF % 4096u) == 0u, "CO PW HMX W1 4K align");
_Static_assert((ROAR_CO_PW_HMX_X_OFF  % 4096u) == 0u, "CO PW HMX X 4K align");
_Static_assert((ROAR_CO_PW_HMX_O_OFF  % 4096u) == 0u, "CO PW HMX O 4K align");
_Static_assert(ROAR_CO_PW_HMX_O_OFF + ROAR_CO_PW_HMX_MAX_NT * ROAR_CO_PW_HMX_NM * ROAR_HMX_TILE_BYTES <= ROAR_CO_PW_HMX_RESERVE,
               "CO PW HMX reserve overflow");

static float g_co_pw_sw[2][ROAR_CO_PW_HMX_SC]     __attribute__((aligned(64)));
static float g_co_pw_inv_sw[2][ROAR_CO_PW_HMX_SC] __attribute__((aligned(64)));
static float g_co_pw_sx[1024]                     __attribute__((aligned(64)));
static float g_co_pw_inv_sx[1024]                 __attribute__((aligned(64)));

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
} roar_co_pw_hmx_job_t;

static void roar_co_pw_hmx_scale_x_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_co_pw_hmx_job_t *j = (const roar_co_pw_hmx_job_t *)arg;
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
        if (rem == 32u) {
            for (uint32_t ic = 0u; ic < ROAR_CO_PW_HMX_SC; ic++) {
                HVX_Vector vx = *(const HVX_UVector *)(const void *)(j->in_nchw + (size_t)ic * hw + p0);
                v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vand_VV(vx, v_absmask));
            }
        } else {
            HVX_VectorPred q_v = Q6_Q_vsetq_R((int32_t)(rem * 4u));
            for (uint32_t ic = 0u; ic < ROAR_CO_PW_HMX_SC; ic++) {
                HVX_Vector vx = Q6_V_vmux_QVV(
                    q_v, *(const HVX_UVector *)(const void *)(j->in_nchw + (size_t)ic * hw + p0), v_zero);
                v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vand_VV(vx, v_absmask));
            }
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

static void roar_co_pw_hmx_pack_x_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_co_pw_hmx_job_t *j = (const roar_co_pw_hmx_job_t *)arg;
    const HVX_Vector v_zero = Q6_V_vzero();
    uint32_t hw = j->hw;
    uint32_t valid_hw = j->valid_hw;
    const uint32_t nk = ROAR_CO_PW_HMX_NK;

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
                    HVX_Vector v0_hf = roar_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(r0 +  0u), v_inv0),
                        Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(r0 + 32u), v_inv1));
                    HVX_Vector v1_hf = roar_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(r1 +  0u), v_inv0),
                        Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(r1 + 32u), v_inv1));
                    HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
                    dst0[r] = Q6_V_lo_W(vp);
                    dst1[r] = Q6_V_hi_W(vp);
                }
            }
        } else {
            /* Caller guarantees (hw & 31u) == 0u so every HVX load stays inside VTCM row. */
            HVX_VectorPred q0 = (p0 >= valid_hw) ? Q6_Q_vsetq_R(0)
                : ((p0 + 32u <= valid_hw) ? Q6_Q_not_Q(Q6_Q_vsetq_R(0)) : Q6_Q_vsetq_R((int32_t)((valid_hw - p0) * 4u)));
            HVX_VectorPred q1 = (!has_t1 || p1 >= valid_hw) ? Q6_Q_vsetq_R(0)
                : ((p1 + 32u <= valid_hw) ? Q6_Q_not_Q(Q6_Q_vsetq_R(0)) : Q6_Q_vsetq_R((int32_t)((valid_hw - p1) * 4u)));
            for (uint32_t kt = 0u; kt < nk; kt++) {
                uint32_t k_base = kt * 32u;
                HVX_Vector *dst0 = (HVX_Vector *)(void *)(wgt0_base + (size_t)kt * ROAR_HMX_TILE_ELMS);
                HVX_Vector *dst1 = has_t1 ? (HVX_Vector *)(void *)(wgt1_base + (size_t)kt * ROAR_HMX_TILE_ELMS) : NULL;
                for (uint32_t r = 0u; r < 16u; r++) {
                    const float *r0 = j->in_nchw + (size_t)(k_base + 2u * r) * hw;
                    const float *r1 = r0 + hw;
                    HVX_Vector x0_a = (p0 < valid_hw) ? Q6_V_vmux_QVV(q0, *(const HVX_UVector *)(const void *)(r0 + p0), v_zero) : v_zero;
                    HVX_Vector x1_a = (p0 < valid_hw) ? Q6_V_vmux_QVV(q0, *(const HVX_UVector *)(const void *)(r1 + p0), v_zero) : v_zero;
                    HVX_Vector x0_b = (has_t1 && p1 < valid_hw) ? Q6_V_vmux_QVV(q1, *(const HVX_UVector *)(const void *)(r0 + p1), v_zero) : v_zero;
                    HVX_Vector x1_b = (has_t1 && p1 < valid_hw) ? Q6_V_vmux_QVV(q1, *(const HVX_UVector *)(const void *)(r1 + p1), v_zero) : v_zero;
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

static void roar_co_pw_hmx_unpack_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_co_pw_hmx_job_t *j = (const roar_co_pw_hmx_job_t *)arg;
    const HVX_Vector v_zero = Q6_V_vzero();
    uint32_t hw = j->hw;
    uint32_t valid_hw = j->valid_hw;
    uint32_t nn_chunk = j->nn_chunk;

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
                    HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[r]);
                    uint32_t c0 = oc0 + 2u * r;
                    uint32_t c1 = c0 + 1u;
                    HVX_Vector v_s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sx, roar_hvx_vsplat_f32(sw_mt[2u * r])));
                    HVX_Vector v_s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sx, roar_hvx_vsplat_f32(sw_mt[2u * r + 1u])));
                    HVX_Vector y0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p_qf)), v_s0);
                    HVX_Vector y1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p_qf)), v_s1);
                    if (b_mt) {
                        y0 = Q6_Vqf32_vadd_Vqf32Vsf(y0, roar_hvx_vsplat_f32(b_mt[2u * r]));
                        y1 = Q6_Vqf32_vadd_Vqf32Vsf(y1, roar_hvx_vsplat_f32(b_mt[2u * r + 1u]));
                    }
                    *((HVX_UVector *)(void *)(j->out_nchw + (size_t)c0 * hw + p0)) = roar_hvx_silu_sf(Q6_Vsf_equals_Vqf32(y0));
                    *((HVX_UVector *)(void *)(j->out_nchw + (size_t)c1 * hw + p0)) = roar_hvx_silu_sf(Q6_Vsf_equals_Vqf32(y1));
                }
            } else if (p0 >= valid_hw) {
                for (uint32_t c = oc0; c < oc0 + 32u; c++) {
                    *((HVX_UVector *)(void *)(j->out_nchw + (size_t)c * hw + p0)) = v_zero;
                }
            } else {
                HVX_VectorPred q_v = Q6_Q_vsetq_R((int32_t)((valid_hw - p0) * 4u));
                for (uint32_t r = 0u; r < 16u; r++) {
                    HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[r]);
                    uint32_t c0 = oc0 + 2u * r;
                    uint32_t c1 = c0 + 1u;
                    HVX_Vector v_s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sx, roar_hvx_vsplat_f32(sw_mt[2u * r])));
                    HVX_Vector v_s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sx, roar_hvx_vsplat_f32(sw_mt[2u * r + 1u])));
                    HVX_Vector y0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p_qf)), v_s0);
                    HVX_Vector y1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p_qf)), v_s1);
                    if (b_mt) {
                        y0 = Q6_Vqf32_vadd_Vqf32Vsf(y0, roar_hvx_vsplat_f32(b_mt[2u * r]));
                        y1 = Q6_Vqf32_vadd_Vqf32Vsf(y1, roar_hvx_vsplat_f32(b_mt[2u * r + 1u]));
                    }
                    *((HVX_UVector *)(void *)(j->out_nchw + (size_t)c0 * hw + p0)) =
                        Q6_V_vmux_QVV(q_v, roar_hvx_silu_sf(Q6_Vsf_equals_Vqf32(y0)), v_zero);
                    *((HVX_UVector *)(void *)(j->out_nchw + (size_t)c1 * hw + p0)) =
                        Q6_V_vmux_QVV(q_v, roar_hvx_silu_sf(Q6_Vsf_equals_Vqf32(y1)), v_zero);
                }
            }
        }
    }
}

static ROAR_NOINLINE void roar_co_pw_hmx_run(
    const void     *bias_tile,
    const uint16_t *w_tiles,
    const float    *sw,
    const float    *pw_b,
    const float    *in_nchw,
    float          *out_nchw,
    uint16_t       *x_tiles,
    uint16_t       *o_tiles,
    uint32_t        t_lo,
    uint32_t        t_len,
    uint32_t        t_valid_out,
    uint32_t        f_dim) {
    uint32_t hw = t_len * f_dim;
    if (hw == 0u) return;
    uint32_t vr = (t_lo < t_valid_out) ? (t_valid_out - t_lo) : 0u;
    if (vr > t_len) vr = t_len;
    uint32_t valid_hw = vr * f_dim;
    uint32_t nn_total = hw >> 5;
    uint32_t nn_valid = (valid_hw + 31u) >> 5;

    for (uint32_t nt0 = 0u; nt0 < nn_total; nt0 += ROAR_CO_PW_HMX_MAX_NT) {
        uint32_t nn_chunk = nn_total - nt0;
        if (nn_chunk > ROAR_CO_PW_HMX_MAX_NT) nn_chunk = ROAR_CO_PW_HMX_MAX_NT;

        roar_co_pw_hmx_job_t j;
        j.in_nchw  = in_nchw;
        j.out_nchw = out_nchw;
        j.pw_b     = pw_b;
        j.sw       = sw;
        j.sx       = g_co_pw_sx;
        j.inv_sx   = g_co_pw_inv_sx;
        j.x_tiles  = x_tiles;
        j.o_tiles  = o_tiles;
        j.hw       = hw;
        j.valid_hw = valid_hw;
        j.nt0      = nt0;
        j.nn_chunk = nn_chunk;

        if (nt0 < nn_valid) {
            uint32_t valid_nt = nn_valid - nt0;
            if (valid_nt > nn_chunk) valid_nt = nn_chunk;
            if (valid_nt >= 2u) {
                roar_parallel_for(valid_nt, roar_co_pw_hmx_scale_x_worker, &j);
            } else {
                roar_co_pw_hmx_scale_x_worker(0u, 1u, 0u, valid_nt, &j);
            }
            uint32_t n_pairs = (valid_nt + 1u) >> 1;
            if (n_pairs >= 2u) {
                roar_parallel_for(n_pairs, roar_co_pw_hmx_pack_x_worker, &j);
            } else {
                roar_co_pw_hmx_pack_x_worker(0u, 1u, 0u, n_pairs, &j);
            }
            uint16_t *last_out = NULL;
            for (uint32_t mt = 0u; mt < ROAR_CO_PW_HMX_NM; mt++) {
                const uint16_t *act_mt = w_tiles + (size_t)mt * ROAR_CO_PW_HMX_NK * ROAR_HMX_TILE_ELMS;
                for (uint32_t nt_l = 0u; nt_l < valid_nt; nt_l++) {
                    const uint16_t *wgt_nt = x_tiles + (size_t)nt_l * ROAR_CO_PW_HMX_NK * ROAR_HMX_TILE_ELMS;
                    uint16_t *out_mn = o_tiles + ((size_t)mt * nn_chunk + nt_l) * ROAR_HMX_TILE_ELMS;
                    roar_hmx_matmul_tile_f16_nowait(bias_tile, act_mt, wgt_nt, out_mn, ROAR_CO_PW_HMX_NK);
                    last_out = out_mn;
                }
            }
            if (last_out) {
                roar_hmx_wait_tile(last_out);
            }
        }
        roar_parallel_for(ROAR_CO_PW_HMX_NM, roar_co_pw_hmx_unpack_worker, &j);
    }
}
#endif /* ROAR_HVX_HELPERS_DEFINED && ROAR_DSP_HMX_F16_INC */

static ROAR_NOINLINE int32_t roar_cohere_stem_f32(
    const RoarCohereModelDesc *m,
    const float *mel,
    uint32_t n_mel_frames,
    uint32_t n_mel_valid,
    float *stem_flat_out,
    float *enc_x_out,
    uint32_t *t_valid_out,
    int allow_hmx,
    int use_udma) {
    if (!m || !mel || !stem_flat_out || !enc_x_out || !t_valid_out) return -1;
    uint32_t n_st = m->sub_n_stages;
    uint32_t sc = m->sub_channels;
    uint32_t sk = m->sub_kernel;
    uint32_t stride = m->sub_stride;
    if (n_st == 0u || n_st > ROAR_DSP_MAX_SUB_STAGES || sc == 0u || sk == 0u || stride == 0u) return -1;
    if (n_mel_valid > n_mel_frames) n_mel_valid = n_mel_frames;
    uint32_t pad = (sk - 1u) / 2u;

    const float *conv0_w = roar_vec_f32_ptr(m, &m->conv0_w);
    const float *conv0_b = roar_vec_f32_ptr(m, &m->conv0_b);
    if (!conv0_w) return -1;

    uint32_t t_full[ROAR_DSP_MAX_SUB_STAGES];
    uint32_t t_valid[ROAR_DSP_MAX_SUB_STAGES];
    uint32_t f_dim[ROAR_DSP_MAX_SUB_STAGES];
    for (uint32_t s = 0u; s < n_st; s++) {
        uint32_t tin = (s == 0u) ? n_mel_frames : t_full[s - 1u];
        uint32_t tvin = (s == 0u) ? n_mel_valid : t_valid[s - 1u];
        uint32_t fin = (s == 0u) ? m->n_mels : f_dim[s - 1u];
        t_full[s] = roar_subsample_stage(tin, sk, stride);
        t_valid[s] = roar_subsample_stage(tvin, sk, stride);
        f_dim[s] = roar_subsample_stage(fin, sk, stride);
        if (t_valid[s] == 0u || f_dim[s] == 0u) return -2;
    }

    uint32_t final_st = n_st - 1u;
    uint32_t tv_final = t_valid[final_st];
    uint32_t f_final = f_dim[final_st];
    uint32_t flat_dim = sc * f_final;
    if (tv_final > m->max_enc_frames) return -3;

    /* Enable batched FP16 HMX pointwise conv (256x256, zero-transpose) when supported. */
    int use_hmx_pw = 0;
    uint32_t vtcm_total = roar_vtcm_bytes();
#if defined(ROAR_HVX_HELPERS_DEFINED) && defined(ROAR_DSP_HMX_F16_INC)
    const void *pw_bias_tile = NULL;
    uint16_t *pw_w_tiles[2] = { NULL, NULL };
    uint16_t *pw_x_tiles = NULL;
    uint16_t *pw_o_tiles = NULL;
    if (allow_hmx && roar_hmx_is_ready() &&
        sc == ROAR_CO_PW_HMX_SC && n_st == 3u &&
        vtcm_total >= ROAR_HMX_POOL_OFFSET + ROAR_CO_PW_HMX_RESERVE) {
        uint8_t *hmx_pool = roar_vtcm_ptr(ROAR_HMX_POOL_OFFSET);
        if (hmx_pool) {
            pw_bias_tile = hmx_pool;
            pw_w_tiles[0] = (uint16_t *)(void *)(hmx_pool + ROAR_CO_PW_HMX_W0_OFF);
            pw_w_tiles[1] = (uint16_t *)(void *)(hmx_pool + ROAR_CO_PW_HMX_W1_OFF);
            pw_x_tiles = (uint16_t *)(void *)(hmx_pool + ROAR_CO_PW_HMX_X_OFF);
            pw_o_tiles = (uint16_t *)(void *)(hmx_pool + ROAR_CO_PW_HMX_O_OFF);
            for (uint32_t i = 0u; i < 2u; i++) {
                const float *pww = roar_vec_f32_ptr(m, &m->pw_w[i]);
                if (!pww) return -6;
                roar_hmx_compute_act_scales(
                    pww, ROAR_CO_PW_HMX_SC, ROAR_CO_PW_HMX_SC, g_co_pw_sw[i], g_co_pw_inv_sw[i]);
                roar_hmx_pack_act_f32_to_tiles(
                    pww, ROAR_CO_PW_HMX_SC, ROAR_CO_PW_HMX_SC, ROAR_CO_PW_HMX_SC,
                    0u, ROAR_CO_PW_HMX_SC, pw_w_tiles[i], g_co_pw_inv_sw[i]);
            }
            use_hmx_pw = 1;
        }
    }
#endif

    /* Determine VTCM_HMX_POOL scratch base (reserve bias tile or 1 MiB PW HMX arena!) */
    uint32_t stem_off = ROAR_HMX_POOL_OFFSET + (use_hmx_pw ? (1024u * 1024u) : 4096u);
    uint32_t pool_off = (vtcm_total > stem_off) ? stem_off : 0u;
    uint32_t pool_bytes = (vtcm_total > pool_off) ? (vtcm_total - pool_off) : 0u;
    uint8_t *pool_base = pool_bytes ? roar_vtcm_ptr(pool_off) : NULL;
    if (!pool_base || pool_bytes < 4096u) return -4;

    /* Choose largest T_out_tile in {8, 4, 2, 1} such that both ping-pong buffers fit in VTCM_HMX_POOL */
    uint32_t t_out_tile = 8u;
    uint64_t buf_a_bytes = 0u;
    uint64_t buf_b_bytes = 0u;
    for (;;) {
        uint32_t lo[ROAR_DSP_MAX_SUB_STAGES];
        uint32_t hi[ROAR_DSP_MAX_SUB_STAGES];
        uint64_t max_even = 0u;
        uint64_t max_odd = 0u;
        /* Worst-case halo across an interior tile of width t_out_tile */
        uint32_t cur_len = t_out_tile;
        for (int32_t s = (int32_t)final_st; s >= 0; s--) {
            uint64_t elems = (uint64_t)sc * (uint64_t)cur_len * (uint64_t)f_dim[s];
            uint64_t b = ROAR_ALIGN_UP(elems * sizeof(float), 128u);
            if (b > max_even) max_even = b;
            /* Next earlier stage worst-case input span for cur_len outputs */
            uint32_t in_len = (cur_len > 0u) ? ((cur_len - 1u) * stride + sk) : 0u;
            /* For s >= 1, both dw output (buf_b) and pw output (buf_a) hold cur_len */
            if (s >= 1 && b > max_odd) max_odd = b;
            (void)lo;
            (void)hi;
            cur_len = in_len;
        }
        buf_a_bytes = max_even;
        buf_b_bytes = max_odd;
        if (buf_a_bytes + buf_b_bytes <= (uint64_t)pool_bytes) break;
        if (t_out_tile == 1u) return -5;
        t_out_tile >>= 1u;
    }

    float *sub_a = (float *)pool_base;
    float *sub_b = (float *)(pool_base + buf_a_bytes);

    for (uint32_t t0 = 0u; t0 < tv_final; t0 += t_out_tile) {
        uint32_t t1 = t0 + t_out_tile;
        if (t1 > tv_final) t1 = tv_final;

        /* Back-propagate exact global time ranges [lo[s], hi[s]) for each stage */
        uint32_t lo[ROAR_DSP_MAX_SUB_STAGES];
        uint32_t hi[ROAR_DSP_MAX_SUB_STAGES];
        lo[final_st] = t0;
        hi[final_st] = t1;
        for (int32_t s = (int32_t)final_st; s >= 1; s--) {
            roar_stem_backprop_range(lo[s], hi[s], t_full[s - 1u], sk, stride, pad,
                                     &lo[s - 1u], &hi[s - 1u]);
        }

        /* Stage 0: transpose needed mel slice into L2-cached DDR buffer (fallback: sub_b) for HVX conv0 */
        const float *mel_t_ptr = NULL;
        uint32_t mel_ih0 = 0u, mel_t_len = 0u, mel_t_stride = m->n_mels + 4u;
        if (sk == 3u && stride == 2u && pad == 1u && hi[0] > lo[0]) {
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
                mel_t_len = mlen;
            }
        }

        roar_stem_conv0_arg_t c0;
        c0.mel = mel;
        c0.mel_t = mel_t_ptr;
        c0.mel_ih0 = mel_ih0;
        c0.mel_t_len = mel_t_len;
        c0.mel_t_stride = mel_t_stride;
        c0.conv0_w = conv0_w;
        c0.conv0_b = conv0_b;
        c0.out_nchw = sub_a;
        c0.n_mels = m->n_mels;
        c0.n_mel_frames = n_mel_frames;
        c0.t_full = t_full[0];
        c0.t_valid = t_valid[0];
        c0.t_lo = lo[0];
        c0.t_hi = hi[0];
        c0.f_out = f_dim[0];
        c0.sc = sc;
        c0.sk = sk;
        c0.stride = stride;
        c0.pad = pad;
        roar_parallel_for(sc, roar_stem_conv0_worker, &c0);

        /* Stages 1 .. n_st - 1: DW conv2d -> mask -> PW 1x1 -> mask -> SiLU */
        for (uint32_t s = 1u; s < n_st; s++) {
            uint32_t st = s - 1u;
            const float *dw_w = roar_vec_f32_ptr(m, &m->dw_w[st]);
            const float *dw_b = roar_vec_f32_ptr(m, &m->dw_b[st]);
            const float *pw_w = roar_vec_f32_ptr(m, &m->pw_w[st]);
            const float *pw_b = roar_vec_f32_ptr(m, &m->pw_b[st]);
            if (!dw_w || !pw_w) return -6;

            uint32_t in_len = hi[s - 1u] - lo[s - 1u];
            uint32_t out_len = hi[s] - lo[s];

            roar_stem_dw_arg_t dw;
            dw.in_nchw = sub_a;
            dw.dw_w = dw_w;
            dw.dw_b = dw_b;
            dw.out_nchw = sub_b;
            dw.in_lo = lo[s - 1u];
            dw.in_len = in_len;
            dw.out_lo = lo[s];
            dw.out_len = out_len;
            dw.t_full_in = t_full[s - 1u];
            dw.t_valid_out = t_valid[s];
            dw.f_in = f_dim[s - 1u];
            dw.f_out = f_dim[s];
            dw.sc = sc;
            dw.sk = sk;
            dw.stride = stride;
            dw.pad = pad;
            roar_parallel_for(sc, roar_stem_dw_worker, &dw);

#if defined(ROAR_HVX_HELPERS_DEFINED) && defined(ROAR_DSP_HMX_F16_INC)
            if (use_hmx_pw && ((out_len * f_dim[s]) & 31u) == 0u) {
                roar_co_pw_hmx_run(
                    pw_bias_tile, pw_w_tiles[st], g_co_pw_sw[st], pw_b,
                    sub_b, sub_a, pw_x_tiles, pw_o_tiles,
                    lo[s], out_len, t_valid[s], f_dim[s]);
                continue;
            }
#endif
            roar_stem_pw_arg_t pw;
            pw.in_nchw = sub_b;
            pw.pw_w = pw_w;
            pw.pw_b = pw_b;
            pw.out_nchw = sub_a;
            pw.t_lo = lo[s];
            pw.t_len = out_len;
            pw.t_valid_out = t_valid[s];
            pw.f_dim = f_dim[s];
            pw.sc = sc;
            roar_parallel_for(sc, roar_stem_pw_worker, &pw);
        }

        /* Flatten [sc, out_tile, f_final] -> stem_flat[t0..t1, sc * f_final] in DDR (4-thread HVX) */
        roar_stem_flatten_arg_t fl;
        fl.sub_a = sub_a;
        fl.stem_flat_out = stem_flat_out;
        fl.t0 = t0;
        fl.out_len = t1 - t0;
        fl.f_final = f_final;
        fl.sc = sc;
        fl.flat_dim = flat_dim;
        roar_parallel_for(sc, roar_stem_flatten_worker, &fl);
    }

    /* Project stem_flat[tv_final, flat_dim] -> enc_x_out[tv_final, enc_d_model] */
    roar_mat_linear_f32(m, &m->pre_out_w, &m->pre_out_b,
                        stem_flat_out, tv_final, enc_x_out, allow_hmx, use_udma);
    *t_valid_out = tv_final;
    return 0;
}

#endif /* ROAR_SPEECH_OPS_INC */
