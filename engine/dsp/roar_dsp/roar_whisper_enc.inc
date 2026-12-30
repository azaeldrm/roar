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

typedef struct {
    uint16_t *cross_k;   /* [dec_n_layers, dec_n_heads, enc_max_pos, dec_head_dim] */
    uint16_t *cross_v;   /* [dec_n_layers, dec_n_heads, enc_max_pos, dec_head_dim] */
    uint16_t *self_k;    /* [dec_n_layers, dec_n_heads, dec_max_ctx, dec_head_dim] */
    uint16_t *self_v;    /* [dec_n_layers, dec_n_heads, dec_max_ctx, dec_head_dim] */
} roar_whisper_lane_kv_ptrs_t;

static int32_t roar_whisper_carve_lane_kv(
    const RoarWhisperModelDesc *m,
    uint64_t lane_kv_va,
    uint32_t lane_kv_bytes,
    roar_whisper_lane_kv_ptrs_t *kv) {
    if (!m || !kv || lane_kv_va == 0u || lane_kv_bytes == 0u) return -1;
    if (m->dec_n_layers == 0u || m->dec_n_layers > ROAR_DSP_MAX_WHISPER_DEC_LAYERS) return -1;
    if (m->dec_n_heads == 0u || m->dec_head_dim == 0u || m->enc_max_pos == 0u || m->dec_max_ctx == 0u) return -1;

    uint64_t lh = 0u, lhd = 0u, cross_elems = 0u, self_elems = 0u;
    uint64_t cross_bytes = 0u, self_bytes = 0u;
    if (__builtin_mul_overflow((uint64_t)m->dec_n_layers, (uint64_t)m->dec_n_heads, &lh) ||
        __builtin_mul_overflow(lh, (uint64_t)m->dec_head_dim, &lhd) ||
        __builtin_mul_overflow(lhd, (uint64_t)m->enc_max_pos, &cross_elems) ||
        __builtin_mul_overflow(lhd, (uint64_t)m->dec_max_ctx, &self_elems) ||
        __builtin_mul_overflow(cross_elems, (uint64_t)sizeof(uint16_t), &cross_bytes) ||
        __builtin_mul_overflow(self_elems, (uint64_t)sizeof(uint16_t), &self_bytes)) {
        return -1;
    }

    uint8_t *base = (uint8_t *)(uintptr_t)lane_kv_va;
    uint64_t cap = (uint64_t)lane_kv_bytes;
    uint64_t off = 0u;
    void *ptr = NULL;
    if (roar_slab_carve(base, cap, &off, cross_bytes, &ptr) != 0) return -1;
    kv->cross_k = (uint16_t *)ptr;
    if (roar_slab_carve(base, cap, &off, cross_bytes, &ptr) != 0) return -1;
    kv->cross_v = (uint16_t *)ptr;
    if (roar_slab_carve(base, cap, &off, self_bytes, &ptr) != 0) return -1;
    kv->self_k = (uint16_t *)ptr;
    if (roar_slab_carve(base, cap, &off, self_bytes, &ptr) != 0) return -1;
    kv->self_v = (uint16_t *)ptr;
    return (ROAR_ALIGN_UP(off, 128u) <= cap) ? 0 : -1;
}

static int32_t roar_whisper_bind_lane_kv(
    const RoarWhisperModelDesc *m,
    roar_whisper_session_ptrs_t *s,
    uint64_t lane_kv_va,
    uint32_t lane_kv_bytes) {
    if (lane_kv_va == 0u) return 0;
    roar_whisper_lane_kv_ptrs_t kv;
    if (roar_whisper_carve_lane_kv(m, lane_kv_va, lane_kv_bytes, &kv) != 0) return -1;
    s->cross_k = kv.cross_k;
    s->cross_v = kv.cross_v;
    s->self_k  = kv.self_k;
    s->self_v  = kv.self_v;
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
    HVX_Vector v_d     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
        Q6_Vqf32_vmpy_VsfVsf(v_p, v_ax_c), v_one));
    HVX_Vector v_t     = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7ef311c3), v_d);
    HVX_Vector v_neg_d = Q6_V_vor_VV(v_d, v_sgn_m);
    for (int it = 0; it < 3; it++) {
        HVX_Vector v_ndt = Q6_Vqf32_vmpy_VsfVsf(v_neg_d, v_t);
        HVX_Vector v_r   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_ndt, v_two));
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
    HVX_Vector v_e        = roar_hvx_expf_le0_sf(v_neg_sq);
    HVX_Vector v_neg_poly = Q6_V_vxor_VV(v_poly, v_sgn_m);
    HVX_Vector v_mag      = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
        Q6_Vqf32_vmpy_VsfVsf(v_neg_poly, v_e), v_one));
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
    float *sa_out;
    float *inv_sa_out;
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
    const int do_sc = (a->sa_out && a->inv_sa_out) ? 1 : 0;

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
        for (; i + 64u <= dim; i += 64u) {
            HVX_Vector vx0 = *(const HVX_UVector *)(const void *)(xr + i);
            HVX_Vector vx1 = *(const HVX_UVector *)(const void *)(xr + i + 32u);
            v_sum = Q6_Vqf32_vadd_Vqf32Vsf(v_sum, vx0);
            v_sum = Q6_Vqf32_vadd_Vqf32Vsf(v_sum, vx1);
        }
        for (; i + 32u <= dim; i += 32u) {
            HVX_Vector vx = *(const HVX_UVector *)(const void *)(xr + i);
            v_sum = Q6_Vqf32_vadd_Vqf32Vsf(v_sum, vx);
        }
        float sum = (i > 0u) ? roar_hvx_hsum_qf32(v_sum) : 0.0f;
        for (; i < dim; i++) {
            sum += xr[i];
        }
        float mean = sum * a->inv_dim;
        HVX_Vector v_mean = roar_hvx_vsplat_f32(mean);
        HVX_Vector v_sq = v_zero;
        i = 0u;
        for (; i + 64u <= dim; i += 64u) {
            HVX_Vector vx0 = *(const HVX_UVector *)(const void *)(xr + i);
            HVX_Vector vx1 = *(const HVX_UVector *)(const void *)(xr + i + 32u);
            HVX_Vector vd0 = Q6_Vqf32_vsub_VsfVsf(vx0, v_mean);
            HVX_Vector vd1 = Q6_Vqf32_vsub_VsfVsf(vx1, v_mean);
            v_sq = Q6_Vqf32_vadd_Vqf32Vqf32(v_sq, Q6_Vqf32_vmpy_Vqf32Vqf32(vd0, vd0));
            v_sq = Q6_Vqf32_vadd_Vqf32Vqf32(v_sq, Q6_Vqf32_vmpy_Vqf32Vqf32(vd1, vd1));
        }
        for (; i + 32u <= dim; i += 32u) {
            HVX_Vector vx = *(const HVX_UVector *)(const void *)(xr + i);
            HVX_Vector vd = Q6_Vqf32_vsub_VsfVsf(vx, v_mean);
            v_sq = Q6_Vqf32_vadd_Vqf32Vqf32(v_sq, Q6_Vqf32_vmpy_Vqf32Vqf32(vd, vd));
        }
        float sq = (i > 0u) ? roar_hvx_hsum_qf32(v_sq) : 0.0f;
        for (; i < dim; i++) {
            float d = xr[i] - mean;
            sq += d * d;
        }
        float var = sq * a->inv_dim;
        float inv_std = 1.0f / roar_sqrtf(var + a->eps);
        HVX_Vector v_inv  = roar_hvx_vsplat_f32(inv_std);
        HVX_Vector v_absmask = Q6_V_vsplat_R(0x7fffffff);
        HVX_Vector v_amax = v_zero;
        i = 0u;
        for (; i + 64u <= dim; i += 64u) {
            HVX_Vector vx0 = *(const HVX_UVector *)(const void *)(xr + i);
            HVX_Vector vw0 = *(const HVX_UVector *)(const void *)(w + i);
            HVX_Vector vb0 = *(const HVX_UVector *)(const void *)(b + i);
            HVX_Vector vx1 = *(const HVX_UVector *)(const void *)(xr + i + 32u);
            HVX_Vector vw1 = *(const HVX_UVector *)(const void *)(w + i + 32u);
            HVX_Vector vb1 = *(const HVX_UVector *)(const void *)(b + i + 32u);
            HVX_Vector vd0 = Q6_Vqf32_vsub_VsfVsf(vx0, v_mean);
            HVX_Vector iw0 = Q6_Vqf32_vmpy_VsfVsf(vw0, v_inv);
            HVX_Vector vd1 = Q6_Vqf32_vsub_VsfVsf(vx1, v_mean);
            HVX_Vector iw1 = Q6_Vqf32_vmpy_VsfVsf(vw1, v_inv);
            HVX_Vector vo0 = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(vd0, iw0), vb0));
            HVX_Vector vo1 = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(vd1, iw1), vb1));
            *((HVX_UVector *)(void *)(orow + i))       = vo0;
            *((HVX_UVector *)(void *)(orow + i + 32u)) = vo1;
            if (do_sc) {
                v_amax = Q6_Vw_vmax_VwVw(v_amax, Q6_V_vand_VV(vo0, v_absmask));
                v_amax = Q6_Vw_vmax_VwVw(v_amax, Q6_V_vand_VV(vo1, v_absmask));
            }
        }
        for (; i + 32u <= dim; i += 32u) {
            HVX_Vector vx = *(const HVX_UVector *)(const void *)(xr + i);
            HVX_Vector vw = *(const HVX_UVector *)(const void *)(w + i);
            HVX_Vector vb = *(const HVX_UVector *)(const void *)(b + i);
            HVX_Vector vd_qf = Q6_Vqf32_vsub_VsfVsf(vx, v_mean);
            HVX_Vector v_inv_w = Q6_Vqf32_vmpy_VsfVsf(vw, v_inv);
            HVX_Vector vo = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(vd_qf, v_inv_w), vb));
            *((HVX_UVector *)(void *)(orow + i)) = vo;
            if (do_sc) {
                v_amax = Q6_Vw_vmax_VwVw(v_amax, Q6_V_vand_VV(vo, v_absmask));
            }
        }
        float amax = 0.0f;
        if (do_sc && i > 0u) {
            v_amax = Q6_Vw_vmax_VwVw(v_amax, Q6_V_vror_VR(v_amax, 64));
            v_amax = Q6_Vw_vmax_VwVw(v_amax, Q6_V_vror_VR(v_amax, 32));
            v_amax = Q6_Vw_vmax_VwVw(v_amax, Q6_V_vror_VR(v_amax, 16));
            v_amax = Q6_Vw_vmax_VwVw(v_amax, Q6_V_vror_VR(v_amax, 8));
            v_amax = Q6_Vw_vmax_VwVw(v_amax, Q6_V_vror_VR(v_amax, 4));
            float max_tmp[32] __attribute__((aligned(128)));
            *((HVX_Vector *)(void *)max_tmp) = v_amax;
            amax = max_tmp[0];
        }
        for (; i < dim; i++) {
            float v = (xr[i] - mean) * inv_std * w[i] + b[i];
            orow[i] = v;
            if (do_sc) {
                float av = roar_fabsf(v);
                if (av > amax) amax = av;
            }
        }
        if (do_sc) {
            roar_pow2_scale_for_max(amax, &a->sa_out[r], &a->inv_sa_out[r]);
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
        float amax = 0.0f;
        for (uint32_t i = 0u; i < dim; i++) {
            float n = (float)(((double)xr[i] - mean) * (double)inv_std);
            float v = n * w[i] + b[i];
            orow[i] = v;
            if (do_sc) {
                float av = roar_fabsf(v);
                if (av > amax) amax = av;
            }
        }
        if (do_sc) {
            roar_pow2_scale_for_max(amax, &a->sa_out[r], &a->inv_sa_out[r]);
        }
#endif
    }
}

static ROAR_NOINLINE void roar_whisper_layernorm_rows_sc_f32(
    const float *x,
    const float *weight,
    const float *bias,
    float eps,
    uint32_t rows,
    uint32_t dim,
    float *out,
    float *sa_out,
    float *inv_sa_out) {
    if (!x || !weight || !bias || !out || rows == 0u || dim == 0u) return;
    roar_whisper_ln_arg_t a;
    a.x = x;
    a.w = weight;
    a.b = bias;
    a.out = out;
    a.sa_out = sa_out;
    a.inv_sa_out = inv_sa_out;
    a.eps = eps;
    a.dim = dim;
    a.inv_dim = 1.0f / (float)dim;
    if (rows >= 8u && (uint64_t)rows * dim >= 4096u) {
        roar_parallel_for(rows, roar_whisper_ln_worker, &a);
    } else {
        roar_whisper_ln_worker(0u, 1u, 0u, rows, &a);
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
    roar_whisper_layernorm_rows_sc_f32(x, weight, bias, eps, rows, dim, out, NULL, NULL);
}

/* Fused strip-contiguous residual add + two-pass LayerNorm + pow2 activation scale scan.
 * Pass 1: x[r,i] += strip[nt,r,c] in-place while accumulating sum and sum_sq.
 * Pass 2: reads hot L1D x[r,i], writes out[r,i], tracks amax -> sa_out[r], inv_sa_out[r]. */
typedef struct {
    float       *x;
    const float *strip;
    const float *w;
    const float *b;
    float       *out;
    float       *sa_out;
    float       *inv_sa_out;
    float        eps;
    uint32_t     rows;
    uint32_t     dim;
    float        inv_dim;
} roar_w_add_strip_ln_arg_t;

static void roar_w_add_strip_and_layernorm_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid;
    (void)n_threads;
    const roar_w_add_strip_ln_arg_t *a = (const roar_w_add_strip_ln_arg_t *)arg;
    const uint32_t dim = a->dim;
    const uint32_t rows = a->rows;
    const uint32_t n_tiles = dim >> 5;
    const uint32_t strip_str = rows * 32u;
    const float *w = a->w;
    const float *b = a->b;
    const int do_sc = (a->sa_out && a->inv_sa_out) ? 1 : 0;
#if !(defined(__hexagon__) && defined(ROAR_HVX_HELPERS_DEFINED))
    double inv_dim_d = 1.0 / (double)dim;
    double eps_d = (double)a->eps;
#endif

    /* Process in 32-row chunks: within each chunk iterate nt outer / r inner so
     * strip[nt, r0..r1-1, 0..31] is read sequentially (up to 4 KiB contiguous per nt)
     * instead of thrashing across a rows*128 B (~192 KiB on Turbo) stride per row. */
    for (uint32_t r0 = start; r0 < end; r0 += 32u) {
        uint32_t r1 = (r0 + 32u < end) ? (r0 + 32u) : end;
        uint32_t rb = r1 - r0;
#if defined(__hexagon__) && defined(ROAR_HVX_HELPERS_DEFINED)
        uint32_t rb_bytes = rb * 128u;
        const float *sp_base = a->strip + (size_t)r0 * 32u;
        if (n_tiles > 0u) {
            roar_l2fetch_1d(sp_base, rb_bytes);
        }
        for (uint32_t nt = 0u; nt < n_tiles; nt++) {
            const float *sp = sp_base + (size_t)nt * strip_str;
            if (nt + 1u < n_tiles) {
                roar_l2fetch_1d(sp + strip_str, rb_bytes);
            }
            float *xp = a->x + (size_t)r0 * dim + (size_t)nt * 32u;
            for (uint32_t k = 0u; k < rb; k++) {
                HVX_Vector vx = *(const HVX_UVector *)(const void *)xp;
                HVX_Vector vs = *(const HVX_UVector *)(const void *)sp;
                *((HVX_UVector *)(void *)xp) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vx, vs));
                xp += dim;
                sp += 32u;
            }
        }
#else
        for (uint32_t nt = 0u; nt < n_tiles; nt++) {
            const float *sp = a->strip + (size_t)nt * strip_str + (size_t)r0 * 32u;
            float *xp = a->x + (size_t)r0 * dim + (size_t)nt * 32u;
            for (uint32_t k = 0u; k < rb; k++) {
                for (uint32_t c = 0u; c < 32u; c++) {
                    xp[c] += sp[c];
                }
                xp += dim;
                sp += 32u;
            }
        }
#endif
        for (uint32_t r = r0; r < r1; r++) {
            const float *xr = a->x + (size_t)r * dim;
            float *orow = a->out + (size_t)r * dim;
#if defined(__hexagon__) && defined(ROAR_HVX_HELPERS_DEFINED)
            if (r + 2u < r1 && dim >= 256u) {
                roar_l2fetch_1d(a->x + (size_t)(r + 2u) * dim, dim * 4u);
            }
            const HVX_Vector v_zero = Q6_V_vzero();
            HVX_Vector v_sum = v_zero;
            uint32_t i = 0u;
            for (; i + 64u <= dim; i += 64u) {
                HVX_Vector vx0 = *(const HVX_UVector *)(const void *)(xr + i);
                HVX_Vector vx1 = *(const HVX_UVector *)(const void *)(xr + i + 32u);
                v_sum = Q6_Vqf32_vadd_Vqf32Vsf(v_sum, vx0);
                v_sum = Q6_Vqf32_vadd_Vqf32Vsf(v_sum, vx1);
            }
            for (; i + 32u <= dim; i += 32u) {
                HVX_Vector vx = *(const HVX_UVector *)(const void *)(xr + i);
                v_sum = Q6_Vqf32_vadd_Vqf32Vsf(v_sum, vx);
            }
            float sum = (i > 0u) ? roar_hvx_hsum_qf32(v_sum) : 0.0f;
            float mean = sum * a->inv_dim;
            HVX_Vector v_mean = roar_hvx_vsplat_f32(mean);
            HVX_Vector v_sq = v_zero;
            i = 0u;
            for (; i + 64u <= dim; i += 64u) {
                HVX_Vector vx0 = *(const HVX_UVector *)(const void *)(xr + i);
                HVX_Vector vx1 = *(const HVX_UVector *)(const void *)(xr + i + 32u);
                HVX_Vector vd0 = Q6_Vqf32_vsub_VsfVsf(vx0, v_mean);
                HVX_Vector vd1 = Q6_Vqf32_vsub_VsfVsf(vx1, v_mean);
                v_sq = Q6_Vqf32_vadd_Vqf32Vqf32(v_sq, Q6_Vqf32_vmpy_Vqf32Vqf32(vd0, vd0));
                v_sq = Q6_Vqf32_vadd_Vqf32Vqf32(v_sq, Q6_Vqf32_vmpy_Vqf32Vqf32(vd1, vd1));
            }
            for (; i + 32u <= dim; i += 32u) {
                HVX_Vector vx = *(const HVX_UVector *)(const void *)(xr + i);
                HVX_Vector vd = Q6_Vqf32_vsub_VsfVsf(vx, v_mean);
                v_sq = Q6_Vqf32_vadd_Vqf32Vqf32(v_sq, Q6_Vqf32_vmpy_Vqf32Vqf32(vd, vd));
            }
            float sq  = (i > 0u) ? roar_hvx_hsum_qf32(v_sq) : 0.0f;
            float var = sq * a->inv_dim;
            float inv_std = 1.0f / roar_sqrtf(var + a->eps);
            HVX_Vector v_inv  = roar_hvx_vsplat_f32(inv_std);
            HVX_Vector v_absmask = Q6_V_vsplat_R(0x7fffffff);
            HVX_Vector v_amax = v_zero;
            i = 0u;
            for (; i + 64u <= dim; i += 64u) {
                HVX_Vector vx0 = *(const HVX_UVector *)(const void *)(xr + i);
                HVX_Vector vw0 = *(const HVX_UVector *)(const void *)(w + i);
                HVX_Vector vb0 = *(const HVX_UVector *)(const void *)(b + i);
                HVX_Vector vx1 = *(const HVX_UVector *)(const void *)(xr + i + 32u);
                HVX_Vector vw1 = *(const HVX_UVector *)(const void *)(w + i + 32u);
                HVX_Vector vb1 = *(const HVX_UVector *)(const void *)(b + i + 32u);
                HVX_Vector vd0 = Q6_Vqf32_vsub_VsfVsf(vx0, v_mean);
                HVX_Vector iw0 = Q6_Vqf32_vmpy_VsfVsf(vw0, v_inv);
                HVX_Vector vd1 = Q6_Vqf32_vsub_VsfVsf(vx1, v_mean);
                HVX_Vector iw1 = Q6_Vqf32_vmpy_VsfVsf(vw1, v_inv);
                HVX_Vector vo0 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(vd0, iw0), vb0));
                HVX_Vector vo1 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(vd1, iw1), vb1));
                *((HVX_UVector *)(void *)(orow + i))       = vo0;
                *((HVX_UVector *)(void *)(orow + i + 32u)) = vo1;
                if (do_sc) {
                    v_amax = Q6_Vw_vmax_VwVw(v_amax, Q6_V_vand_VV(vo0, v_absmask));
                    v_amax = Q6_Vw_vmax_VwVw(v_amax, Q6_V_vand_VV(vo1, v_absmask));
                }
            }
            for (; i + 32u <= dim; i += 32u) {
                HVX_Vector vx = *(const HVX_UVector *)(const void *)(xr + i);
                HVX_Vector vw = *(const HVX_UVector *)(const void *)(w + i);
                HVX_Vector vb = *(const HVX_UVector *)(const void *)(b + i);
                HVX_Vector vd_qf = Q6_Vqf32_vsub_VsfVsf(vx, v_mean);
                HVX_Vector v_inv_w = Q6_Vqf32_vmpy_VsfVsf(vw, v_inv);
                HVX_Vector vo = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(vd_qf, v_inv_w), vb));
                *((HVX_UVector *)(void *)(orow + i)) = vo;
                if (do_sc) {
                    v_amax = Q6_Vw_vmax_VwVw(v_amax, Q6_V_vand_VV(vo, v_absmask));
                }
            }
            if (do_sc) {
                float amax = 0.0f;
                if (i > 0u) {
                    v_amax = Q6_Vw_vmax_VwVw(v_amax, Q6_V_vror_VR(v_amax, 64));
                    v_amax = Q6_Vw_vmax_VwVw(v_amax, Q6_V_vror_VR(v_amax, 32));
                    v_amax = Q6_Vw_vmax_VwVw(v_amax, Q6_V_vror_VR(v_amax, 16));
                    v_amax = Q6_Vw_vmax_VwVw(v_amax, Q6_V_vror_VR(v_amax, 8));
                    v_amax = Q6_Vw_vmax_VwVw(v_amax, Q6_V_vror_VR(v_amax, 4));
                    float max_tmp[32] __attribute__((aligned(128)));
                    *((HVX_Vector *)(void *)max_tmp) = v_amax;
                    amax = max_tmp[0];
                }
                roar_pow2_scale_for_max(amax, &a->sa_out[r], &a->inv_sa_out[r]);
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
            float amax = 0.0f;
            for (uint32_t i = 0u; i < dim; i++) {
                float n = (float)(((double)xr[i] - mean) * (double)inv_std);
                float v = n * w[i] + b[i];
                orow[i] = v;
                if (do_sc) {
                    float av = roar_fabsf(v);
                    if (av > amax) amax = av;
                }
            }
            if (do_sc) {
                roar_pow2_scale_for_max(amax, &a->sa_out[r], &a->inv_sa_out[r]);
            }
#endif
        }
    }
}

static ROAR_NOINLINE void roar_w_add_strip_and_layernorm_f32(
    float *x,
    const float *strip,
    const float *weight,
    const float *bias,
    float eps,
    uint32_t rows,
    uint32_t dim,
    float *out,
    float *sa_out,
    float *inv_sa_out) {
    if (!x || !strip || !weight || !bias || !out || rows == 0u || dim == 0u || (dim & 31u) != 0u) return;
    roar_w_add_strip_ln_arg_t a;
    a.x = x;
    a.strip = strip;
    a.w = weight;
    a.b = bias;
    a.out = out;
    a.sa_out = sa_out;
    a.inv_sa_out = inv_sa_out;
    a.eps = eps;
    a.rows = rows;
    a.dim = dim;
    a.inv_dim = 1.0f / (float)dim;
    if (rows >= 8u && (uint64_t)rows * dim >= 4096u) {
        roar_parallel_for(rows, roar_w_add_strip_and_layernorm_worker, &a);
    } else {
        roar_w_add_strip_and_layernorm_worker(0u, 1u, 0u, rows, &a);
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
#define ROAR_W_RING_MAX_SLOTS 8u
#define ROAR_W_RING_MIN_SLOTS 2u
#define ROAR_W_MAX_FF_CHUNK  512u
#define ROAR_W_MAX_MID_NK    96u

enum {
    ROAR_W_APPLY_GELU_NONE    = 0,
    ROAR_W_APPLY_GELU_ERF     = 1,
    ROAR_W_APPLY_GELU_MID_F16 = 2,
};

enum {
    ROAR_W_DST_ROW_F32   = 0,
    ROAR_W_DST_STRIP_F32 = 1,
    ROAR_W_DST_HMX_Q     = 2,
    ROAR_W_DST_HMX_KV    = 3,
};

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
static float g_w_mid_sa[ROAR_W_MAX_FF_CHUNK]      __attribute__((aligned(64)));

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

static inline void roar_w_hmx_load_bias(const void *bias_tile) {
#if defined(__hexagon__) && defined(__HMX__)
    __asm__ volatile("bias = mxmem2(%0)" :: "r"(bias_tile) : "memory");
#else
    (void)bias_tile;
#endif
}

/* Queue one HMX FP16 matmul assuming bias register was already loaded via
 * roar_w_hmx_load_bias(); caller MUST call roar_hmx_wait_tile(last_out_tile). */
static inline void roar_w_hmx_matmul_f16_nobias_nowait(
    const void *act_tiles,
    const void *wgt_tiles,
    void       *out_tile,
    uint32_t    n_k_tiles) {
#if defined(__hexagon__) && defined(__HMX__)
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
    roar_hmx_matmul_tile_f16(NULL, act_tiles, wgt_tiles, out_tile, n_k_tiles);
#endif
}

/* Queue one HMX FP16 matmul without draining/syncht; caller MUST call
 * roar_hmx_wait_tile(last_out_tile) after a batch targeting distinct output tiles. */
static inline void roar_w_hmx_matmul_f16_nowait(
    const void *bias_tile,
    const void *act_tiles,
    const void *wgt_tiles,
    void       *out_tile,
    uint32_t    n_k_tiles) {
    roar_w_hmx_load_bias(bias_tile);
    roar_w_hmx_matmul_f16_nobias_nowait(act_tiles, wgt_tiles, out_tile, n_k_tiles);
}

/* Plan k_chunk (multiple of 32) and n_slots in [2..4] for act + n_slots*(wgt+out) <= pool. */
static uint32_t roar_whisper_plan_ring_cap(
    uint32_t nm, uint32_t k_len, uint32_t max_k_cap, uint32_t *k_chunk_out, uint32_t *n_slots_out) {
    uint32_t avail = VTCM_HMX_POOL_BYTES - ROAR_HMX_BIAS_BYTES;
    uint32_t k_max = (k_len + 31u) & ~31u;
    if (k_max > max_k_cap) k_max = max_k_cap;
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

static uint32_t roar_whisper_plan_ring(
    uint32_t nm, uint32_t k_len, uint32_t *k_chunk_out, uint32_t *n_slots_out) {
    return roar_whisper_plan_ring_cap(nm, k_len, 1280u, k_chunk_out, n_slots_out);
}

/* Plan single-M-pass decoupled wgt/out_sub ring when full-nm slot ring misses k_len (e.g. T=1500, K=1280). */
static uint32_t roar_whisper_plan_split_ring(
    uint32_t nm, uint32_t k_len,
    uint32_t *n_wgt_slots_out, uint32_t *n_out_slots_out, uint32_t *out_mt_chunk_out) {
    uint32_t avail = VTCM_HMX_POOL_BYTES - ROAR_HMX_BIAS_BYTES;
    uint32_t k_pad = (k_len + 31u) & ~31u;
    if (k_pad == 0u || k_pad > 1280u) return 0u;
    uint32_t nk = k_pad >> 5;
    uint32_t nk_al = (nk + 1u) & ~1u;
    uint32_t act_b = (nm * nk * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
    uint32_t wgt_b = (nk_al * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
    /* Prefer n_out=2..3, mt_ch=24 (24+23 = ONLY 2 syncht drains/nt for T=1500 vs 4 at mt_ch=12!).
     * Fits with n_wgt=2 on Turbo (3760 + 160 + 144 = 4064 <= 4092 KiB with n_out=3). */
    uint32_t out3_24_b = 3u * 24u * ROAR_HMX_TILE_BYTES;
    uint32_t out2_24_b = 2u * 24u * ROAR_HMX_TILE_BYTES;
    if (nm <= 48u && act_b + 2u * wgt_b + out3_24_b <= avail) {
        *n_wgt_slots_out = 2u;
        *n_out_slots_out = 3u;
        *out_mt_chunk_out = 24u;
        return 1u;
    }
    if (nm <= 48u && act_b + 2u * wgt_b + out2_24_b <= avail) {
        *n_wgt_slots_out = 2u;
        *n_out_slots_out = 2u;
        *out_mt_chunk_out = 24u;
        return 1u;
    }
    /* Fallback: 4 out-slots of mt_ch=12 (4*24 KiB = 96 KiB, holds 48 tiles >= 47 for T=1500). */
    uint32_t out4_12_b = 4u * 12u * ROAR_HMX_TILE_BYTES;
    if (act_b + 3u * wgt_b + out4_12_b <= avail) {
        *n_wgt_slots_out = 3u;
        *n_out_slots_out = 4u;
        *out_mt_chunk_out = 12u;
        return 1u;
    }
    if (act_b + 2u * wgt_b + out4_12_b <= avail) {
        *n_wgt_slots_out = 2u;
        *n_out_slots_out = 4u;
        *out_mt_chunk_out = 12u;
        return 1u;
    }
    if (act_b + 2u * wgt_b + 2u * 16u * ROAR_HMX_TILE_BYTES > avail) return 0u;
    uint32_t n_wgt = 3u;
    if (act_b + n_wgt * wgt_b + 2u * 16u * ROAR_HMX_TILE_BYTES > avail) n_wgt = 2u;
    uint32_t rem = avail - act_b - n_wgt * wgt_b;
    uint32_t n_out = 2u;
    uint32_t mt_ch = (rem / (n_out * ROAR_HMX_TILE_BYTES)) & ~1u; /* even => 4096 B aligned */
    if (mt_ch > nm) mt_ch = (nm + 1u) & ~1u;
    if (mt_ch > 24u) mt_ch = 24u;
    if (mt_ch < 16u) return 0u;
    *n_wgt_slots_out = n_wgt;
    *n_out_slots_out = n_out;
    *out_mt_chunk_out = mt_ch;
    return 1u;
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

/* Fused Q8_0 per-row scale compute + HMX weight tile pack for single-K-pass GEMMs
 * (k0 == 0 && k_valid == cols). Reads each scale row ONCE from UDMA TCM buffer,
 * writes sw[r] and inv_sw[r] (disjoint per nt, published via WGT_READY release). */
ROAR_NOINLINE static void roar_w_pack_q8_wgt_ntile_fused_sc(
    const uint8_t  *qs_base,
    const uint16_t *sc_base,
    uint32_t        n_end,
    uint32_t        k_end,
    uint32_t        row_stride,
    uint32_t        k_avail,
    uint32_t        sc_stride,
    uint32_t        sc_words_avail,
    uint32_t        k_chunk,
    uint32_t        n0,
    float          *sw_out,
    float          *inv_sw_out,
    uint16_t       *wgt_tiles) {
    uint32_t nk = (k_chunk + 31u) >> 5;
    if (n_end == 0u || nk == 0u) return;
    if (n_end < 32u || k_end < nk * 32u) {
        roar_hmx_zero_tiles(wgt_tiles, (size_t)nk * ROAR_HMX_TILE_BYTES);
    }

    const HVX_Vector     v_scat_base = *(const HVX_Vector *)(const void *)roar_hmx_scat_offsets;
    const HVX_VectorPred q_mask64    = Q6_Q_vsetq_R(64);
    const HVX_Vector     v_zero      = Q6_V_vzero();
    const HVX_Vector     v_absmask16 = Q6_Vh_vsplat_R(0x7fff);
    const HVX_Vector     v_inv128_hf = Q6_Vh_vsplat_R(0x2000); /* 1/128.0f = 2^-7 */
    uint16_t max_tmp[64] __attribute__((aligned(128)));
    uint16_t row_sc128_hf[128] __attribute__((aligned(128)));
    float row_sc[128] __attribute__((aligned(128)));
    uint32_t n_grp = (k_end + 31u) >> 5;
    uint32_t sc_words_max = sc_words_avail;
    uint32_t k_full = (k_end < nk * 32u) ? k_end : (nk * 32u);
    uint32_t nk_full4 = (k_full >> 7) * 4u;

    for (uint32_t ln = 0u; ln < n_end; ln++) {
        uint32_t r = n0 + ln;
        const uint8_t  *qr = qs_base + (size_t)ln * row_stride;
        const uint16_t *sr = (const uint16_t *)((const uint8_t *)sc_base + (size_t)ln * sc_stride);

        /* Fast path: nk <= 128 (cols <= 4096) — load sc row ONCE into L1D, compute amax & convert! */
        if (nk <= 128u) {
            HVX_Vector v_raw0 = v_zero, v_raw1 = v_zero;
            HVX_Vector v_max = v_zero;
            if (sc_words_max >= 64u) {
                v_raw0 = *(const HVX_UVector *)(const void *)sr;
            } else {
                uint16_t sc_tmp[64] __attribute__((aligned(128)));
                roar_memset_zero(sc_tmp, sizeof(sc_tmp));
                uint32_t copy_n = (n_grp < sc_words_max) ? n_grp : sc_words_max;
                if (copy_n > 64u) copy_n = 64u;
                for (uint32_t i = 0u; i < copy_n; i++) sc_tmp[i] = sr[i];
                v_raw0 = *(const HVX_Vector *)(const void *)sc_tmp;
            }
            if (n_grp < 64u) {
                HVX_Vector v_m0 = Q6_V_vmux_QVV(Q6_Q_vsetq_R((int32_t)(n_grp * 2u)), v_raw0, v_zero);
                v_max = Q6_V_vand_VV(v_m0, v_absmask16);
            } else {
                v_max = Q6_V_vand_VV(v_raw0, v_absmask16);
            }
            if (nk > 64u) {
                if (sc_words_max >= 128u) {
                    v_raw1 = *(const HVX_UVector *)(const void *)(sr + 64u);
                } else {
                    uint16_t sc_tmp[64] __attribute__((aligned(128)));
                    roar_memset_zero(sc_tmp, sizeof(sc_tmp));
                    uint32_t avail_w = (sc_words_max > 64u) ? (sc_words_max - 64u) : 0u;
                    uint32_t copy_n = (n_grp > 64u) ? (n_grp - 64u) : 0u;
                    if (copy_n > avail_w) copy_n = avail_w;
                    if (copy_n > 64u) copy_n = 64u;
                    for (uint32_t i = 0u; i < copy_n; i++) sc_tmp[i] = sr[64u + i];
                    v_raw1 = *(const HVX_Vector *)(const void *)sc_tmp;
                }
                if (n_grp > 64u) {
                    HVX_Vector v_m1 = (n_grp < 128u)
                        ? Q6_V_vmux_QVV(Q6_Q_vsetq_R((int32_t)((n_grp - 64u) * 2u)), v_raw1, v_zero)
                        : v_raw1;
                    v_max = Q6_Vuh_vmax_VuhVuh(v_max, Q6_V_vand_VV(v_m1, v_absmask16));
                }
            }
            v_max = Q6_Vuh_vmax_VuhVuh(v_max, Q6_V_vror_VR(v_max, 64));
            v_max = Q6_Vuh_vmax_VuhVuh(v_max, Q6_V_vror_VR(v_max, 32));
            v_max = Q6_Vuh_vmax_VuhVuh(v_max, Q6_V_vror_VR(v_max, 16));
            v_max = Q6_Vuh_vmax_VuhVuh(v_max, Q6_V_vror_VR(v_max, 8));
            v_max = Q6_Vuh_vmax_VuhVuh(v_max, Q6_V_vror_VR(v_max, 4));
            v_max = Q6_Vuh_vmax_VuhVuh(v_max, Q6_V_vror_VR(v_max, 2));
            *((HVX_Vector *)(void *)max_tmp) = v_max;
            float smax = roar_f16_to_f32_ieee(max_tmp[0]);
            roar_pow2_scale_for_max(smax * 128.0f, &sw_out[r], &inv_sw_out[r]);

            /* Scale block scales by inv_sw * 128 (smax*inv_sw*128 in [1,2)) so every block
             * down to smax/16,384 stays NORMAL FP16 (>= 2^-14, zero FTZ loss) and |q*sc| < 254! */
            HVX_Vector v_inv128 = roar_hvx_vsplat_f32(inv_sw_out[r] * 128.0f);
            HVX_VectorPair p0 = roar_hvx_f16_to_f32_pair(v_raw0);
            *((HVX_Vector *)(void *)(row_sc128_hf + 0u)) = roar_hvx_qf32_to_f16(
                Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p0), v_inv128),
                Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p0), v_inv128));
            HVX_VectorPair p1 = Q6_W_vcombine_VV(v_zero, v_zero);
            if (nk > 64u) {
                p1 = roar_hvx_f16_to_f32_pair(v_raw1);
                *((HVX_Vector *)(void *)(row_sc128_hf + 64u)) = roar_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p1), v_inv128),
                    Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p1), v_inv128));
            }

            HVX_Vector v_off = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t)(ln * 4u)));
            uint32_t kt = 0u;
            /* Branchless 64-lane Vhf/Vqf16 fast loop for all complete 128 B (4-block) chunks */
            for (; kt < nk_full4; kt += 4u) {
                HVX_Vector v_b = *(const HVX_UVector *)(const void *)(qr + kt * 32u);
                HVX_VectorPair vp_h = Q6_Wh_vunpack_Vb(v_b);
                HVX_Vector v_q0 = Q6_Vhf_equals_Vh(Q6_V_lo_W(vp_h));
                HVX_Vector v_q1 = Q6_Vhf_equals_Vh(Q6_V_hi_W(vp_h));
                HVX_Vector v_s0 = Q6_V_vmux_QVV(q_mask64,
                    Q6_Vh_vsplat_R((int16_t)row_sc128_hf[kt + 0u]),
                    Q6_Vh_vsplat_R((int16_t)row_sc128_hf[kt + 1u]));
                HVX_Vector v_s1 = Q6_V_vmux_QVV(q_mask64,
                    Q6_Vh_vsplat_R((int16_t)row_sc128_hf[kt + 2u]),
                    Q6_Vh_vsplat_R((int16_t)row_sc128_hf[kt + 3u]));
                HVX_Vector v_w0 = Q6_Vhf_equals_Vqf16(
                    Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(v_q0, v_s0), v_inv128_hf));
                HVX_Vector v_w1 = Q6_Vhf_equals_Vqf16(
                    Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(v_q1, v_s1), v_inv128_hf));
                Q6_vscatter_RMVwV((uintptr_t)(wgt_tiles + (size_t)(kt + 0u) * ROAR_HMX_TILE_ELMS),
                                  2u * ROAR_HMX_TILE_BYTES - 1u, v_off, v_w0);
                Q6_vscatter_RMVwV((uintptr_t)(wgt_tiles + (size_t)(kt + 2u) * ROAR_HMX_TILE_ELMS),
                                  2u * ROAR_HMX_TILE_BYTES - 1u, v_off, v_w1);
            }

            if (kt < nk && kt * 32u < k_end) {
                HVX_Vector v_inv = roar_hvx_vsplat_f32(inv_sw_out[r]);
                *((HVX_Vector *)(void *)(row_sc +  0u)) =
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p0), v_inv));
                *((HVX_Vector *)(void *)(row_sc + 32u)) =
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p0), v_inv));
                if (nk > 64u) {
                    *((HVX_Vector *)(void *)(row_sc + 64u)) =
                        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p1), v_inv));
                    *((HVX_Vector *)(void *)(row_sc + 96u)) =
                        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p1), v_inv));
                }
            }
            for (; kt + 3u < nk; kt += 4u) {
                uint32_t kc = kt * 32u;
                if (kc >= k_end) break;
                uint32_t rem = k_end - kc;
                HVX_Vector v_b;
                if (rem >= 128u) {
                    v_b = *(const HVX_UVector *)(const void *)(qr + kc);
                } else if (kc + 128u <= k_avail) {
                    v_b = Q6_V_vmux_QVV(Q6_Q_vsetq_R((int32_t)rem),
                                        *(const HVX_UVector *)(const void *)(qr + kc), v_zero);
                } else {
                    uint8_t tmp[128] __attribute__((aligned(128)));
                    roar_memset_zero(tmp, sizeof(tmp));
                    roar_memcpy_u8(tmp, qr + kc, rem);
                    v_b = *(const HVX_Vector *)(const void *)tmp;
                }
                HVX_VectorPair p16    = Q6_Wh_vunpack_Vb(v_b);
                HVX_VectorPair p32_lo = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
                HVX_VectorPair p32_hi = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p16));
                HVX_Vector v_s0 = roar_hvx_vsplat_f32(row_sc[kt + 0u]);
                HVX_Vector v_s1 = roar_hvx_vsplat_f32(row_sc[kt + 1u]);
                HVX_Vector v_hf0 = roar_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32_lo)), v_s0),
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p32_lo)), v_s1));
                Q6_vscatter_RMVwV((uintptr_t)(wgt_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS),
                                  2u * ROAR_HMX_TILE_BYTES - 1u, v_off, v_hf0);
                if (rem > 64u) {
                    HVX_Vector v_s2 = roar_hvx_vsplat_f32(row_sc[kt + 2u]);
                    HVX_Vector v_s3 = roar_hvx_vsplat_f32(row_sc[kt + 3u]);
                    HVX_Vector v_hf1 = roar_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32_hi)), v_s2),
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p32_hi)), v_s3));
                    Q6_vscatter_RMVwV((uintptr_t)(wgt_tiles + (size_t)(kt + 2u) * ROAR_HMX_TILE_ELMS),
                                      2u * ROAR_HMX_TILE_BYTES - 1u, v_off, v_hf1);
                }
            }
            if (kt + 1u < nk && kt * 32u < k_end) {
                uint32_t kc = kt * 32u;
                uint32_t rem = k_end - kc;
                if (rem > 64u) rem = 64u;
                HVX_Vector v_b;
                if (kc + 128u <= k_avail) {
                    v_b = *(const HVX_UVector *)(const void *)(qr + kc);
                    if (rem < 64u) v_b = Q6_V_vmux_QVV(Q6_Q_vsetq_R((int32_t)rem), v_b, v_zero);
                } else {
                    uint8_t tmp[128] __attribute__((aligned(128)));
                    roar_memset_zero(tmp, sizeof(tmp));
                    roar_memcpy_u8(tmp, qr + kc, rem);
                    v_b = *(const HVX_Vector *)(const void *)tmp;
                }
                HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(v_b);
                HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
                HVX_Vector v_s0 = roar_hvx_vsplat_f32(row_sc[kt + 0u]);
                HVX_Vector v_s1 = (rem > 32u) ? roar_hvx_vsplat_f32(row_sc[kt + 1u]) : v_zero;
                HVX_Vector v_hf = roar_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), v_s0),
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p32)), v_s1));
                uint16_t *pair_dst = wgt_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS;
                if (rem <= 32u) {
                    Q6_vscatter_QRMVwV(q_mask64, (uintptr_t)pair_dst, ROAR_HMX_TILE_BYTES - 1u, v_off, v_hf);
                } else {
                    Q6_vscatter_RMVwV((uintptr_t)pair_dst, 2u * ROAR_HMX_TILE_BYTES - 1u, v_off, v_hf);
                }
                kt += 2u;
            }
            if (kt < nk && kt * 32u < k_end) {
                uint32_t kc = kt * 32u;
                uint32_t rem = k_end - kc;
                if (rem > 32u) rem = 32u;
                HVX_Vector v_b;
                if (kc + 128u <= k_avail) {
                    v_b = *(const HVX_UVector *)(const void *)(qr + kc);
                    if (rem < 32u) v_b = Q6_V_vmux_QVV(Q6_Q_vsetq_R((int32_t)rem), v_b, v_zero);
                } else {
                    uint8_t tmp[128] __attribute__((aligned(128)));
                    roar_memset_zero(tmp, sizeof(tmp));
                    roar_memcpy_u8(tmp, qr + kc, rem);
                    v_b = *(const HVX_Vector *)(const void *)tmp;
                }
                HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(v_b);
                HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
                HVX_Vector v_s0 = roar_hvx_vsplat_f32(row_sc[kt]);
                HVX_Vector v_hf = roar_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), v_s0), v_zero);
                Q6_vscatter_QRMVwV(q_mask64, (uintptr_t)(wgt_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS),
                                   ROAR_HMX_TILE_BYTES - 1u, v_off, v_hf);
            }
        } else {
            /* Generic fallback for nk > 128 (cols > 4096) so wgt_tiles is never left stale. */
            float smax = 0.0f;
            uint32_t lim = (n_grp < sc_words_max) ? n_grp : sc_words_max;
            for (uint32_t g = 0u; g < lim; g++) {
                float s = roar_f16_to_f32_ieee(sr[g]);
                if (s < 0.0f) s = -s;
                if (s > smax) smax = s;
            }
            roar_pow2_scale_for_max(smax * 128.0f, &sw_out[r], &inv_sw_out[r]);
            HVX_Vector v_off = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t)(ln * 4u)));
            for (uint32_t kt = 0u; kt < nk; kt++) {
                uint32_t kc = kt * 32u;
                if (kc >= k_end) break;
                uint32_t rem = k_end - kc;
                if (rem > 32u) rem = 32u;
                uint8_t tmp[128] __attribute__((aligned(128)));
                roar_memset_zero(tmp, sizeof(tmp));
                roar_memcpy_u8(tmp, qr + kc, rem);
                HVX_Vector v_b = *(const HVX_Vector *)(const void *)tmp;
                HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(v_b);
                HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
                float sc_v = (kt < sc_words_max) ? (roar_f16_to_f32_ieee(sr[kt]) * inv_sw_out[r]) : 0.0f;
                HVX_Vector v_s0 = roar_hvx_vsplat_f32(sc_v);
                HVX_Vector v_hf = roar_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), v_s0), v_zero);
                Q6_vscatter_QRMVwV(q_mask64, (uintptr_t)(wgt_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS),
                                   ROAR_HMX_TILE_BYTES - 1u, v_off, v_hf);
            }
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
    int             fuse_wgt_sc;   /* compute g_w_wgt_sw/inv_sw inside pack_slot (single K-pass) */
    int             apply_gelu;    /* fuse GELU_ERF / GELU_MID_F16 directly inside unpack */
    int             dst_mode;      /* ROAR_W_DST_* */
    uint32_t        n_tiles;
    uint32_t        n_slots;
    uint32_t        m_valid;
    uint32_t        nm;
    uint32_t        rows;
    uint32_t        total_cols;
    uint32_t        k_off;         /* start col in weight matrix */
    uint32_t        k_chunk;       /* cols processed in this pass (<= max_k) */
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
    float          *sw;
    float          *inv_sw;
    const float    *lut;

    const uint16_t *act_base;
    uint8_t        *ring_base;
    const void     *bias_tile;
    float          *dst_f32;
    uint16_t       *dst_hmx;
    uint32_t        hmx_nd;
    float           hmx_pre_scale;
    uint16_t       *mid_act_vtcm;
    uint32_t        mid_nk;
    volatile uint32_t mid_overflow;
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

    if (r->fuse_wgt_sc) {
        if (udma_ok && r->can_udma_1d) {
            const uint8_t *su = roar_udma_slot_ptr(tid, bank);
            uint32_t sc_o = (n_end * r->row_stride + 127u) & ~127u;
            roar_w_pack_q8_wgt_ntile_fused_sc(
                su, (const uint16_t *)(const void *)(su + sc_o),
                n_end, r->k_valid, r->row_stride, r->row_stride, r->sc_stride, r->sc_stride >> 1,
                r->k_chunk, n0, r->sw, r->inv_sw, wgt_tiles);
        } else if (udma_ok && r->can_udma_2d) {
            const uint8_t *su = roar_udma_slot_ptr(tid, bank);
            uint32_t sc_o = (n_end * r->k_chunk_al + 127u) & ~127u;
            roar_w_pack_q8_wgt_ntile_fused_sc(
                su, (const uint16_t *)(const void *)(su + sc_o),
                n_end, r->k_valid, r->k_chunk_al, r->k_chunk_al, r->sc_chunk_al, r->sc_chunk_al >> 1,
                r->k_chunk, n0, r->sw, r->inv_sw, wgt_tiles);
        } else {
            uint32_t sc_off_w = r->k_off >> 5;
            uint32_t sc_tot_w = r->sc_stride >> 1;
            uint32_t sc_avail = (sc_tot_w > sc_off_w) ? (sc_tot_w - sc_off_w) : 0u;
            uint32_t k_avail = (r->row_stride > r->k_off) ? (r->row_stride - r->k_off) : 0u;
            roar_w_pack_q8_wgt_ntile_fused_sc(
                r->qs_base + (size_t)n0 * r->row_stride + r->k_off,
                (const uint16_t *)((const uint8_t *)r->sc_base + (size_t)n0 * r->sc_stride) + sc_off_w,
                n_end, r->k_valid, r->row_stride, k_avail, r->sc_stride, sc_avail,
                r->k_chunk, n0, r->sw, r->inv_sw, wgt_tiles);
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
    roar_w_hmx_load_bias(r->bias_tile);
    for (uint32_t mt = 0u; mt < nm; mt++) {
        roar_w_hmx_matmul_f16_nobias_nowait(
            r->act_base + (size_t)mt * nk * ROAR_HMX_TILE_ELMS,
            wgt_tiles,
            out_tiles + (size_t)mt * ROAR_HMX_TILE_ELMS,
            nk);
    }
    if (nm > 0u) {
        roar_hmx_wait_tile(out_tiles + (size_t)(nm - 1u) * ROAR_HMX_TILE_ELMS);
    }
}

/* Direct HMX FP16 output tile unpacker: writes 2 KiB contiguous HVX_Vector tile
 * in native HMX layout [r0(0), r1(0), r0(1), r1(1), ...] with FP32 scale+bias intermediate.
 * Zero vdeal/vshuff, zero 5 KiB-strided DDR traffic, immune to FP16 scale underflow! */
ROAR_NOINLINE static void roar_w_unpack_out_tile_hmx_f16(
    const uint16_t *out_tile,
    uint32_t        mt,
    uint32_t        m_valid,
    uint32_t        n0,
    uint32_t        n_rows,
    const float    *sa,
    const float    *sw,
    const float    *bias,
    float           pre_scale,
    uint16_t       *dst_tile) {
    uint32_t m0 = mt * 32u;
    uint32_t lm_end = (m0 + 32u <= m_valid) ? 32u : ((m0 < m_valid) ? (m_valid - m0) : 0u);
    uint32_t ln_end = (n0 + 32u <= n_rows) ? 32u : ((n0 < n_rows) ? (n_rows - n0) : 0u);
    const HVX_Vector *tile_vecs = (const HVX_Vector *)(const void *)out_tile;
    HVX_Vector *dst_vecs = (HVX_Vector *)(void *)dst_tile;
    const HVX_Vector v_zero = Q6_V_vzero();
    if (lm_end == 0u || ln_end == 0u) {
        for (uint32_t p = 0u; p < 16u; p++) dst_vecs[p] = v_zero;
        return;
    }

    HVX_Vector v_pre = roar_hvx_vsplat_f32(pre_scale);
    HVX_Vector v_sw, v_b;
    if (ln_end == 32u) {
        v_sw = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            *(const HVX_UVector *)(const void *)(sw + n0), v_pre));
        v_b = bias ? Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            *(const HVX_UVector *)(const void *)(bias + n0), v_pre)) : v_zero;
    } else {
        float tsw[32] __attribute__((aligned(128)));
        float tb[32]  __attribute__((aligned(128)));
        roar_memset_zero(tsw, sizeof(tsw));
        roar_memset_zero(tb,  sizeof(tb));
        for (uint32_t i = 0u; i < ln_end; i++) {
            tsw[i] = sw[n0 + i] * pre_scale;
            if (bias) tb[i] = bias[n0 + i] * pre_scale;
        }
        v_sw = *(const HVX_Vector *)(const void *)tsw;
        v_b  = *(const HVX_Vector *)(const void *)tb;
    }

    if (lm_end == 32u && ln_end == 32u) {
        if (bias) {
            for (uint32_t p = 0u; p < 16u; p++) {
                HVX_VectorPair pg = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[p]);
                uint32_t m_r0 = m0 + p * 2u;
                HVX_Vector v_s0 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0]));
                HVX_Vector v_s1 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0 + 1u]));
                HVX_Vector q0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(pg), v_s0), v_b);
                HVX_Vector q1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(pg), v_s1), v_b);
                dst_vecs[p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
            }
        } else {
            for (uint32_t p = 0u; p < 16u; p++) {
                HVX_VectorPair pg = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[p]);
                uint32_t m_r0 = m0 + p * 2u;
                HVX_Vector v_s0 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0]));
                HVX_Vector v_s1 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0 + 1u]));
                HVX_Vector q0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(pg), v_s0);
                HVX_Vector q1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(pg), v_s1);
                dst_vecs[p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
            }
        }
        return;
    }

    uint32_t n_pairs = (lm_end + 1u) >> 1;
    HVX_VectorPred q_n = (ln_end == 32u) ? Q6_Q_not_Q(Q6_Q_vsetq_R(0))
                                         : Q6_Q_vsetq_R((int32_t)(ln_end * 4u));
    for (uint32_t p = 0u; p < n_pairs; p++) {
        HVX_VectorPair pg = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[p]);
        uint32_t m_r0 = m0 + p * 2u;
        uint32_t m_r1 = m_r0 + 1u;
        HVX_Vector v_s0 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0]));
        HVX_Vector q0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(pg), v_s0);
        if (bias) q0 = Q6_Vqf32_vadd_Vqf32Vsf(q0, v_b);
        HVX_Vector q1 = v_zero;
        if (m_r1 < m_valid) {
            HVX_Vector v_s1 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r1]));
            q1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(pg), v_s1);
            if (bias) q1 = Q6_Vqf32_vadd_Vqf32Vsf(q1, v_b);
        }
        if (ln_end < 32u) {
            q0 = Q6_V_vmux_QVV(q_n, q0, v_zero);
            q1 = Q6_V_vmux_QVV(q_n, q1, v_zero);
        }
        dst_vecs[p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
    }
    for (uint32_t p = n_pairs; p < 16u; p++) {
        dst_vecs[p] = v_zero;
    }
}

/* Parallel 2 KiB HMX tile copy (16 HVX vectors per tile). */
typedef struct {
    const uint16_t *src;
    uint16_t       *dst;
} roar_w_copy_tiles_job_t;

ROAR_NOINLINE static void roar_w_copy_tiles_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_w_copy_tiles_job_t *j = (const roar_w_copy_tiles_job_t *)arg;
    const uint32_t n_tiles = end - start;
    const HVX_Vector *src = (const HVX_Vector *)(const void *)(j->src + (size_t)start * ROAR_HMX_TILE_ELMS);
    HVX_Vector *dst = (HVX_Vector *)(void *)(j->dst + (size_t)start * ROAR_HMX_TILE_ELMS);
    for (uint32_t t = 0u; t < n_tiles; t++) {
#if defined(__hexagon__)
        if (t + 2u < n_tiles) {
            roar_l2fetch_1d(src + (size_t)(t + 2u) * 16u, ROAR_HMX_TILE_BYTES);
        }
#endif
        const HVX_Vector *st = src + (size_t)t * 16u;
        HVX_Vector *dt = dst + (size_t)t * 16u;
        for (uint32_t i = 0u; i < 16u; i++) {
            dt[i] = st[i];
        }
    }
}

/* Parallel residual add from strip-contiguous [n_tiles, m_valid, 32] FP32 into row-major [m_valid, d]. */
typedef struct {
    float       *x;
    const float *strip;
    uint32_t     m_valid;
    uint32_t     d;
    uint32_t     n_tiles;
} roar_w_add_strip_job_t;

ROAR_NOINLINE static void roar_w_add_strip_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_w_add_strip_job_t *j = (const roar_w_add_strip_job_t *)arg;
    const uint32_t d = j->d;
    const uint32_t m_valid = j->m_valid;
    const uint32_t n_tiles = j->n_tiles;
    const uint32_t strip_str = m_valid * 32u;
    for (uint32_t r0 = start; r0 < end; r0 += 32u) {
        uint32_t r1 = (r0 + 32u < end) ? (r0 + 32u) : end;
        uint32_t rb = r1 - r0;
        uint32_t rb_bytes = rb * 128u;
        const float *sp_base = j->strip + (size_t)r0 * 32u;
        if (n_tiles > 0u) {
            roar_l2fetch_1d(sp_base, rb_bytes);
        }
        for (uint32_t nt = 0u; nt < n_tiles; nt++) {
            const float *sp = sp_base + (size_t)nt * strip_str;
            if (nt + 1u < n_tiles) {
                roar_l2fetch_1d(sp + strip_str, rb_bytes);
            }
            float *xp = j->x + (size_t)r0 * d + (size_t)nt * 32u;
            for (uint32_t k = 0u; k < rb; k++) {
                HVX_Vector vx = *(const HVX_UVector *)(const void *)xp;
                HVX_Vector vs = *(const HVX_UVector *)(const void *)sp;
                *((HVX_UVector *)(void *)xp) =
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vx, vs));
                xp += d;
                sp += 32u;
            }
        }
    }
}

static void roar_w_add_strip_to_row_f32(float *x, const float *strip, uint32_t m_valid, uint32_t d) {
    if (m_valid == 0u || d == 0u || (d & 31u) != 0u) return;
    roar_w_add_strip_job_t j = { x, strip, m_valid, d, d >> 5 };
    if (m_valid >= 16u) {
        roar_parallel_for(m_valid, roar_w_add_strip_worker, &j);
    } else {
        roar_w_add_strip_worker(0u, 1u, 0u, m_valid, &j);
    }
}

/* Fast Whisper-local HMX FP16 output tile unpacker using 1-instruction
 * roar_hvx_hmx_f16_to_qf32_pair (saves ~34 HVX ops per row pair on v73/v75/v79).
 * Supports fused accumulate + bias (for residual folds into s.enc_x). */
ROAR_NOINLINE static void roar_w_unpack_out_tile(
    const uint16_t *out_tile,
    uint32_t        m0,
    uint32_t        m_valid,
    uint32_t        n0,
    uint32_t        n_rows,
    uint32_t        out_stride,
    const float    *sa,
    const float    *sw,
    const float    *bias,
    int             accumulate,
    float          *y) {
    uint32_t lm_end = (m0 + 32u <= m_valid) ? 32u : (m_valid - m0);
    uint32_t ln_end = (n0 + 32u <= n_rows) ? 32u : (n_rows - n0);
    if (lm_end == 0u || ln_end == 0u) return;

    const HVX_Vector *tile_vecs = (const HVX_Vector *)(const void *)out_tile;

    if (ln_end == 32u) {
        HVX_Vector v_sw = *(const HVX_UVector *)(const void *)(sw + n0);
        uint32_t lm_full = lm_end & ~1u;
        if (accumulate && bias) {
            HVX_Vector v_bias = *(const HVX_UVector *)(const void *)(bias + n0);
            for (uint32_t lm = 0u; lm < lm_full; lm += 2u) {
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[lm >> 1]);
                uint32_t m_r0 = m0 + lm;
                HVX_Vector v_s0 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0]));
                HVX_Vector v_s1 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0 + 1u]));
                HVX_Vector v_r0 = Q6_Vqf32_vadd_Vqf32Vsf(
                    Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p_qf), v_s0), v_bias);
                HVX_Vector v_r1 = Q6_Vqf32_vadd_Vqf32Vsf(
                    Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p_qf), v_s1), v_bias);
                float *yr0 = y + (size_t)m_r0 * out_stride + n0;
                float *yr1 = yr0 + out_stride;
                *((HVX_UVector *)(void *)yr0) = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(v_r0, *(const HVX_UVector *)(const void *)yr0));
                *((HVX_UVector *)(void *)yr1) = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(v_r1, *(const HVX_UVector *)(const void *)yr1));
            }
            if (lm_end & 1u) {
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[lm_full >> 1]);
                uint32_t m_r0 = m0 + lm_full;
                HVX_Vector v_s0 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0]));
                HVX_Vector v_r0 = Q6_Vqf32_vadd_Vqf32Vsf(
                    Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p_qf), v_s0), v_bias);
                float *yr0 = y + (size_t)m_r0 * out_stride + n0;
                *((HVX_UVector *)(void *)yr0) = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(v_r0, *(const HVX_UVector *)(const void *)yr0));
            }
        } else if (accumulate) {
            for (uint32_t lm = 0u; lm < lm_full; lm += 2u) {
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[lm >> 1]);
                uint32_t m_r0 = m0 + lm;
                HVX_Vector v_s0 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0]));
                HVX_Vector v_s1 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0 + 1u]));
                HVX_Vector v_r0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p_qf), v_s0);
                HVX_Vector v_r1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p_qf), v_s1);
                float *yr0 = y + (size_t)m_r0 * out_stride + n0;
                float *yr1 = yr0 + out_stride;
                *((HVX_UVector *)(void *)yr0) = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(v_r0, *(const HVX_UVector *)(const void *)yr0));
                *((HVX_UVector *)(void *)yr1) = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(v_r1, *(const HVX_UVector *)(const void *)yr1));
            }
            if (lm_end & 1u) {
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[lm_full >> 1]);
                uint32_t m_r0 = m0 + lm_full;
                HVX_Vector v_s0 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0]));
                HVX_Vector v_r0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p_qf), v_s0);
                float *yr0 = y + (size_t)m_r0 * out_stride + n0;
                *((HVX_UVector *)(void *)yr0) = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(v_r0, *(const HVX_UVector *)(const void *)yr0));
            }
        } else if (bias) {
            HVX_Vector v_bias = *(const HVX_UVector *)(const void *)(bias + n0);
            for (uint32_t lm = 0u; lm < lm_full; lm += 2u) {
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[lm >> 1]);
                uint32_t m_r0 = m0 + lm;
                HVX_Vector v_s0 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0]));
                HVX_Vector v_s1 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0 + 1u]));
                HVX_Vector v_r0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p_qf), v_s0);
                HVX_Vector v_r1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p_qf), v_s1);
                float *yr0 = y + (size_t)m_r0 * out_stride + n0;
                float *yr1 = yr0 + out_stride;
                *((HVX_UVector *)(void *)yr0) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_r0, v_bias));
                *((HVX_UVector *)(void *)yr1) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_r1, v_bias));
            }
            if (lm_end & 1u) {
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[lm_full >> 1]);
                uint32_t m_r0 = m0 + lm_full;
                HVX_Vector v_s0 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0]));
                HVX_Vector v_r0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p_qf), v_s0);
                float *yr0 = y + (size_t)m_r0 * out_stride + n0;
                *((HVX_UVector *)(void *)yr0) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_r0, v_bias));
            }
        } else {
            for (uint32_t lm = 0u; lm < lm_full; lm += 2u) {
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[lm >> 1]);
                uint32_t m_r0 = m0 + lm;
                HVX_Vector v_s0 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0]));
                HVX_Vector v_s1 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0 + 1u]));
                float *yr0 = y + (size_t)m_r0 * out_stride + n0;
                float *yr1 = yr0 + out_stride;
                *((HVX_UVector *)(void *)yr0) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p_qf), v_s0));
                *((HVX_UVector *)(void *)yr1) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p_qf), v_s1));
            }
            if (lm_end & 1u) {
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[lm_full >> 1]);
                uint32_t m_r0 = m0 + lm_full;
                HVX_Vector v_s0 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0]));
                float *yr0 = y + (size_t)m_r0 * out_stride + n0;
                *((HVX_UVector *)(void *)yr0) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p_qf), v_s0));
            }
        }
        return;
    }

    /* Partial N tail (< 32 cols) */
    float tmp0[32] __attribute__((aligned(128)));
    float tmp1[32] __attribute__((aligned(128)));
    for (uint32_t lm = 0u; lm < lm_end; lm += 2u) {
        HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[lm >> 1]);
        *((HVX_Vector *)(void *)tmp0) = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p_qf));
        *((HVX_Vector *)(void *)tmp1) = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p_qf));

        uint32_t m_r0 = m0 + lm;
        float sm0 = sa[m_r0];
        float *yr0 = y + (size_t)m_r0 * out_stride + n0;
        for (uint32_t ln = 0u; ln < ln_end; ln++) {
            float v = tmp0[ln] * (sm0 * sw[n0 + ln]);
            yr0[ln] = accumulate ? (yr0[ln] + v + (bias ? bias[n0 + ln] : 0.0f))
                                 : (bias ? (v + bias[n0 + ln]) : v);
        }
        if (lm + 1u < lm_end) {
            uint32_t m_r1 = m_r0 + 1u;
            float sm1 = sa[m_r1];
            float *yr1 = y + (size_t)m_r1 * out_stride + n0;
            for (uint32_t ln = 0u; ln < ln_end; ln++) {
                float v = tmp1[ln] * (sm1 * sw[n0 + ln]);
                yr1[ln] = accumulate ? (yr1[ln] + v + (bias ? bias[n0 + ln] : 0.0f))
                                     : (bias ? (v + bias[n0 + ln]) : v);
            }
        }
    }
}

/* Fast interleaved 2-row HVX 2^t for t <= 0 (softmax & fused GELU).
 * Degree-3 Chebyshev minimax polynomial on f in [-0.5, 0.5] (max rel err 9.97e-5, 5x tighter
 * than FP16!) evaluated via Estrin's scheme purely in qf32 (0 intermediate qf32->sf conversions!)
 * + 1-instruction IEEE exponent add (p + (k << 23)) eliminating pow2 vmpy. */
static inline void roar_wa_exp2f_le0_sf_pair(
    HVX_Vector  v_in0,
    HVX_Vector  v_in1,
    HVX_Vector *v_out0,
    HVX_Vector *v_out1) {
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_nhalf = roar_hvx_vsplat_f32(-0.5f);
    const HVX_Vector v_abs_m = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_sgn_m = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_115   = Q6_V_vsplat_R(0x42e60000); /* 115.0f */
    const HVX_Vector v_c0    = roar_hvx_vsplat_f32(0.9999245570f);
    const HVX_Vector v_c2    = roar_hvx_vsplat_f32(0.2426394785f);
    const HVX_Vector v_c1_q  = Q6_Vqf32_vadd_VsfVsf(roar_hvx_vsplat_f32(0.6931367339f), v_zero);
    const HVX_Vector v_c3_q  = Q6_Vqf32_vadd_VsfVsf(roar_hvx_vsplat_f32(0.0558382829f), v_zero);

    /* Clamp |t| <= 115.0f while forcing sign negative (caller guarantees t <= 0).
     * Since exp(p) >= 126 and k >= -115, exp(p) + k >= 11 (always normal IEEE FP32). */
    HVX_Vector v_abs0   = Q6_V_vand_VV(v_in0, v_abs_m);
    HVX_Vector v_abs1   = Q6_V_vand_VV(v_in1, v_abs_m);
    HVX_VectorPred q_t0 = Q6_Q_vcmp_gt_VwVw(v_abs0, v_115);
    HVX_VectorPred q_t1 = Q6_Q_vcmp_gt_VwVw(v_abs1, v_115);
    v_abs0              = Q6_Vw_vmin_VwVw(v_abs0, v_115);
    v_abs1              = Q6_Vw_vmin_VwVw(v_abs1, v_115);
    HVX_Vector v_neg0   = Q6_V_vor_VV(v_abs0, v_sgn_m);
    HVX_Vector v_neg1   = Q6_V_vor_VV(v_abs1, v_sgn_m);

    /* k = trunc(t - 0.5) = nearest integer for t <= 0; f = t - k in [-0.5, 0.5] */
    HVX_Vector v_z0  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_neg0, v_nhalf));
    HVX_Vector v_z1  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_neg1, v_nhalf));
    HVX_Vector v_k0  = Q6_Vw_equals_Vsf(v_z0);
    HVX_Vector v_k1  = Q6_Vw_equals_Vsf(v_z1);
    HVX_Vector v_kf0 = Q6_Vsf_equals_Vw(v_k0);
    HVX_Vector v_kf1 = Q6_Vsf_equals_Vw(v_k1);

    HVX_Vector v_f0_q  = Q6_Vqf32_vsub_VsfVsf(v_neg0, v_kf0);
    HVX_Vector v_f1_q  = Q6_Vqf32_vsub_VsfVsf(v_neg1, v_kf1);
    HVX_Vector v_f20_q = Q6_Vqf32_vmpy_Vqf32Vqf32(v_f0_q, v_f0_q);
    HVX_Vector v_f21_q = Q6_Vqf32_vmpy_Vqf32Vqf32(v_f1_q, v_f1_q);

    HVX_Vector v_lo0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(v_c1_q, v_f0_q), v_c0);
    HVX_Vector v_lo1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(v_c1_q, v_f1_q), v_c0);
    HVX_Vector v_hi0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(v_c3_q, v_f0_q), v_c2);
    HVX_Vector v_hi1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(v_c3_q, v_f1_q), v_c2);
    HVX_Vector v_p0  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
        v_lo0, Q6_Vqf32_vmpy_Vqf32Vqf32(v_hi0, v_f20_q)));
    HVX_Vector v_p1  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
        v_lo1, Q6_Vqf32_vmpy_Vqf32Vqf32(v_hi1, v_f21_q)));

    HVX_Vector v_e0 = Q6_Vw_vadd_VwVw(v_p0, Q6_Vw_vasl_VwR(v_k0, 23));
    HVX_Vector v_e1 = Q6_Vw_vadd_VwVw(v_p1, Q6_Vw_vasl_VwR(v_k1, 23));
    *v_out0 = Q6_V_vmux_QVV(q_t0, v_zero, v_e0);
    *v_out1 = Q6_V_vmux_QVV(q_t1, v_zero, v_e1);
}

static inline HVX_Vector roar_wa_exp2f_le0_sf(HVX_Vector v_in) {
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_nhalf = roar_hvx_vsplat_f32(-0.5f);
    const HVX_Vector v_abs_m = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_sgn_m = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_115   = Q6_V_vsplat_R(0x42e60000);
    const HVX_Vector v_c0    = roar_hvx_vsplat_f32(0.9999245570f);
    const HVX_Vector v_c2    = roar_hvx_vsplat_f32(0.2426394785f);
    const HVX_Vector v_c1_q  = Q6_Vqf32_vadd_VsfVsf(roar_hvx_vsplat_f32(0.6931367339f), v_zero);
    const HVX_Vector v_c3_q  = Q6_Vqf32_vadd_VsfVsf(roar_hvx_vsplat_f32(0.0558382829f), v_zero);

    HVX_Vector v_abs    = Q6_V_vand_VV(v_in, v_abs_m);
    HVX_VectorPred q_t  = Q6_Q_vcmp_gt_VwVw(v_abs, v_115);
    v_abs               = Q6_Vw_vmin_VwVw(v_abs, v_115);
    HVX_Vector v_neg    = Q6_V_vor_VV(v_abs, v_sgn_m);
    HVX_Vector v_k      = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_neg, v_nhalf)));
    HVX_Vector v_f_q    = Q6_Vqf32_vsub_VsfVsf(v_neg, Q6_Vsf_equals_Vw(v_k));
    HVX_Vector v_f2_q   = Q6_Vqf32_vmpy_Vqf32Vqf32(v_f_q, v_f_q);
    HVX_Vector v_lo     = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(v_c1_q, v_f_q), v_c0);
    HVX_Vector v_hi     = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(v_c3_q, v_f_q), v_c2);
    HVX_Vector v_p      = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
        v_lo, Q6_Vqf32_vmpy_Vqf32Vqf32(v_hi, v_f2_q)));
    HVX_Vector v_e      = Q6_Vw_vadd_VwVw(v_p, Q6_Vw_vasl_VwR(v_k, 23));
    return Q6_V_vmux_QVV(q_t, v_zero, v_e);
}

/* Sub-pass 1 of fused GELU: compute e[lm] = exp2(-0.5 * log2(e) * x[lm]^2) into L1D ebuf.
 * Kept NOINLINE so its ~10 live vector regs never overlap Sub-pass 2's ~13 regs => 0 loop0 spills! */
ROAR_NOINLINE static void roar_w_gelu_exp2_pass(
    const float *x_buf, uint32_t lm_end, float *e_buf) {
    const HVX_Vector v_mlog2e_q = Q6_Vqf32_vadd_VsfVsf(
        roar_hvx_vsplat_f32(-0.7213475204444817f), Q6_V_vzero());
    for (uint32_t lm = 0u; lm < lm_end; lm++) {
        HVX_Vector x = *(const HVX_Vector *)(const void *)(x_buf + lm * 32u);
        HVX_Vector x2_q = Q6_Vqf32_vmpy_VsfVsf(x, x);
        HVX_Vector t = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(x2_q, v_mlog2e_q));
        *((HVX_Vector *)(void *)(e_buf + lm * 32u)) = roar_wa_exp2f_le0_sf(t);
    }
}

/* Sub-pass 2 of fused GELU: compute 0.5*x*(1 + erf(x/sqrt(2))) using precomputed e_buf,
 * storing directly to strided DDR output y. 0 loop0 vmem(r29) spills! */
ROAR_NOINLINE static void roar_w_gelu_erf_store_pass(
    const float *x_buf, const float *e_buf, uint32_t lm_end,
    uint32_t out_stride, float *y_dst) {
    const HVX_Vector v_half  = roar_hvx_vsplat_f32(0.5f);
    const HVX_Vector v_one   = roar_hvx_vsplat_f32(1.0f);
    const HVX_Vector v_two   = roar_hvx_vsplat_f32(2.0f);
    const HVX_Vector v_isqt2 = roar_hvx_vsplat_f32(0.70710678118654752440f);
    const HVX_Vector v_p     = roar_hvx_vsplat_f32(0.3275911f);
    const HVX_Vector v_abs_m = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_sgn_m = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_six   = roar_hvx_vsplat_f32(6.0f);
    const HVX_Vector v_a1    = roar_hvx_vsplat_f32( 0.254829592f);
    const HVX_Vector v_a2    = roar_hvx_vsplat_f32(-0.284496736f);
    const HVX_Vector v_a3    = roar_hvx_vsplat_f32( 1.421413741f);
    const HVX_Vector v_a4    = roar_hvx_vsplat_f32(-1.453152027f);
    const HVX_Vector v_a5    = roar_hvx_vsplat_f32( 1.061405429f);

    for (uint32_t lm = 0u; lm < lm_end; lm++) {
        HVX_Vector v_x  = *(const HVX_Vector *)(const void *)(x_buf + lm * 32u);
        HVX_Vector v_e  = *(const HVX_Vector *)(const void *)(e_buf + lm * 32u);
        HVX_Vector v_u  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_x, v_isqt2));
        HVX_Vector v_ax = Q6_V_vand_VV(v_u, v_abs_m);
        HVX_Vector v_sg = Q6_V_vand_VV(v_u, v_sgn_m);
        HVX_VectorPred q_big = Q6_Q_vcmp_gt_VwVw(v_ax, v_six);
        HVX_Vector v_ax_c = Q6_Vw_vmin_VwVw(v_ax, v_six);

        HVX_Vector v_d     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(v_p, v_ax_c), v_one));
        HVX_Vector v_t     = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7ef311c3), v_d);
        HVX_Vector v_neg_d = Q6_V_vor_VV(v_d, v_sgn_m);
        for (int it = 0; it < 2; it++) {
            HVX_Vector v_ndt = Q6_Vqf32_vmpy_VsfVsf(v_neg_d, v_t);
            HVX_Vector v_r   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_ndt, v_two));
            v_t = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_t, v_r));
        }

        HVX_Vector v_poly = v_a5;
        v_poly = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_poly, v_t), v_a4));
        v_poly = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_poly, v_t), v_a3));
        v_poly = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_poly, v_t), v_a2));
        v_poly = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v_poly, v_t), v_a1));
        v_poly = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_poly, v_t));

        HVX_Vector v_neg_poly = Q6_V_vxor_VV(v_poly, v_sgn_m);
        HVX_Vector v_mag      = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(v_neg_poly, v_e), v_one));
        v_mag = Q6_V_vmux_QVV(q_big, v_one, v_mag);
        HVX_Vector v_erf = Q6_V_vor_VV(v_mag, v_sg);

        HVX_Vector v_scale = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_one, v_erf));
        HVX_Vector v_hx = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_half, v_x));
        *((HVX_UVector *)(void *)(y_dst + (size_t)lm * out_stride)) =
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_hx, v_scale));
    }
}

/* Separate NOINLINE fused-GELU unpacker:
 *  - On !accumulate (99.9% case, single K-pass fc1), unpacks into a 4 KiB L1D-resident
 *    tmp[32*32] via roar_w_unpack_out_tile (0 spills) and runs two low-register-pressure
 *    NOINLINE passes (exp2 + erf) directly to DDR (0 loop0 vmem(r29) spills, 1 DDR write total!). */
ROAR_NOINLINE static void roar_w_unpack_out_tile_gelu(
    const uint16_t *out_tile,
    uint32_t        m0,
    uint32_t        m_valid,
    uint32_t        n0,
    uint32_t        n_rows,
    uint32_t        out_stride,
    const float    *sa,
    const float    *sw,
    const float    *bias,
    int             accumulate,
    float          *y) {
    uint32_t lm_end = (m0 + 32u <= m_valid) ? 32u : (m_valid - m0);
    uint32_t ln_end = (n0 + 32u <= n_rows) ? 32u : (n_rows - n0);
    if (lm_end == 0u || ln_end == 0u) return;

    if (ln_end == 32u && !accumulate) {
        const HVX_Vector *tile_vecs = (const HVX_Vector *)(const void *)out_tile;
        float tmp[32u * 32u] __attribute__((aligned(128)));
        float ebuf[32u * 32u] __attribute__((aligned(128)));
        HVX_Vector v_sw = *(const HVX_UVector *)(const void *)(sw + n0);
        uint32_t lm_full = lm_end & ~1u;
        if (bias) {
            HVX_Vector v_bias = *(const HVX_UVector *)(const void *)(bias + n0);
            for (uint32_t lm = 0u; lm < lm_full; lm += 2u) {
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[lm >> 1]);
                uint32_t m_r0 = m0 + lm;
                HVX_Vector v_s0 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0]));
                HVX_Vector v_s1 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0 + 1u]));
                HVX_Vector v_r0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p_qf), v_s0);
                HVX_Vector v_r1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p_qf), v_s1);
                *((HVX_Vector *)(void *)(tmp + lm * 32u)) =
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_r0, v_bias));
                *((HVX_Vector *)(void *)(tmp + (lm + 1u) * 32u)) =
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_r1, v_bias));
            }
            if (lm_end & 1u) {
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[lm_full >> 1]);
                uint32_t m_r0 = m0 + lm_full;
                HVX_Vector v_s0 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0]));
                HVX_Vector v_r0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p_qf), v_s0);
                *((HVX_Vector *)(void *)(tmp + lm_full * 32u)) =
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_r0, v_bias));
            }
        } else {
            for (uint32_t lm = 0u; lm < lm_full; lm += 2u) {
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[lm >> 1]);
                uint32_t m_r0 = m0 + lm;
                HVX_Vector v_s0 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0]));
                HVX_Vector v_s1 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0 + 1u]));
                *((HVX_Vector *)(void *)(tmp + lm * 32u)) =
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p_qf), v_s0));
                *((HVX_Vector *)(void *)(tmp + (lm + 1u) * 32u)) =
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p_qf), v_s1));
            }
            if (lm_end & 1u) {
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[lm_full >> 1]);
                uint32_t m_r0 = m0 + lm_full;
                HVX_Vector v_s0 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0]));
                *((HVX_Vector *)(void *)(tmp + lm_full * 32u)) =
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p_qf), v_s0));
            }
        }
        roar_w_gelu_exp2_pass(tmp, lm_end, ebuf);
        roar_w_gelu_erf_store_pass(tmp, ebuf, lm_end, out_stride, y + (size_t)m0 * out_stride + n0);
        return;
    }

    if (ln_end == 32u) {
        const HVX_Vector *tile_vecs = (const HVX_Vector *)(const void *)out_tile;
        float tmp[32u * 32u] __attribute__((aligned(128)));
        float ebuf[32u * 32u] __attribute__((aligned(128)));
        HVX_Vector v_sw = *(const HVX_UVector *)(const void *)(sw + n0);
        HVX_Vector v_b = bias ? *(const HVX_UVector *)(const void *)(bias + n0) : Q6_V_vzero();
        uint32_t lm_full = lm_end & ~1u;
        for (uint32_t lm = 0u; lm < lm_full; lm += 2u) {
            HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[lm >> 1]);
            uint32_t m_r0 = m0 + lm;
            HVX_Vector v_s0 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0]));
            HVX_Vector v_s1 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0 + 1u]));
            HVX_Vector v_r0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p_qf), v_s0);
            HVX_Vector v_r1 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p_qf), v_s1);
            if (bias) {
                v_r0 = Q6_Vqf32_vadd_Vqf32Vsf(v_r0, v_b);
                v_r1 = Q6_Vqf32_vadd_Vqf32Vsf(v_r1, v_b);
            }
            float *yr0 = y + (size_t)m_r0 * out_stride + n0;
            float *yr1 = yr0 + out_stride;
            *((HVX_Vector *)(void *)(tmp + lm * 32u)) = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(v_r0, *(const HVX_UVector *)(const void *)yr0));
            *((HVX_Vector *)(void *)(tmp + (lm + 1u) * 32u)) = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(v_r1, *(const HVX_UVector *)(const void *)yr1));
        }
        if (lm_end & 1u) {
            HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[lm_full >> 1]);
            uint32_t m_r0 = m0 + lm_full;
            HVX_Vector v_s0 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0]));
            HVX_Vector v_r0 = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p_qf), v_s0);
            if (bias) {
                v_r0 = Q6_Vqf32_vadd_Vqf32Vsf(v_r0, v_b);
            }
            float *yr0 = y + (size_t)m_r0 * out_stride + n0;
            *((HVX_Vector *)(void *)(tmp + lm_full * 32u)) = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(v_r0, *(const HVX_UVector *)(const void *)yr0));
        }
        roar_w_gelu_exp2_pass(tmp, lm_end, ebuf);
        roar_w_gelu_erf_store_pass(tmp, ebuf, lm_end, out_stride, y + (size_t)m0 * out_stride + n0);
        return;
    }

    const HVX_Vector *tile_vecs = (const HVX_Vector *)(const void *)out_tile;
    float tmp0[32] __attribute__((aligned(128)));
    float tmp1[32] __attribute__((aligned(128)));
    for (uint32_t lm = 0u; lm < lm_end; lm += 2u) {
        HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[lm >> 1]);
        *((HVX_Vector *)(void *)tmp0) = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p_qf));
        *((HVX_Vector *)(void *)tmp1) = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p_qf));

        uint32_t m_r0 = m0 + lm;
        float sm0 = sa[m_r0];
        float *yr0 = y + (size_t)m_r0 * out_stride + n0;
        for (uint32_t ln = 0u; ln < ln_end; ln++) {
            float v = tmp0[ln] * (sm0 * sw[n0 + ln]);
            if (bias) v += bias[n0 + ln];
            if (accumulate) v += yr0[ln];
            yr0[ln] = roar_whisper_gelu_erf_f32(v);
        }
        if (lm + 1u < lm_end) {
            uint32_t m_r1 = m_r0 + 1u;
            float sm1 = sa[m_r1];
            float *yr1 = y + (size_t)m_r1 * out_stride + n0;
            for (uint32_t ln = 0u; ln < ln_end; ln++) {
                float v = tmp1[ln] * (sm1 * sw[n0 + ln]);
                if (bias) v += bias[n0 + ln];
                if (accumulate) v += yr1[ln];
                yr1[ln] = roar_whisper_gelu_erf_f32(v);
            }
        }
    }
}

/* Fused unpack of fc1 HMX output tile + 64-lane Vhf/Vqf16 GELU_tanh DIRECTLY into VTCM
 * mid_act_vtcm FP16 activation tile layout [mt][nt_s][r1_half] with fixed power-of-2
 * mid_s = 16.0f (inv_mid_s = 0.0625f).
 *  - FP32 dequant -> Vhf (100% immune to subnormal Q8_0 scales).
 *  - 64-lane Vhf/Vqf16 exp2(u) deg-3 minimax on [-13, 0] + 1/(1+e) deg-4 minimax on [0, 1]
 *    (exact 1.0 at e=0, max_err=0.001105 on [0, 1]).
 *  - Zero amax, zero pow2_scale, zero mid_sc_ddr, zero rescale pass!
 *  - Sets *mid_overflow = 1 if |GELU(x)| > 2048.0f (caller transparently runs FP32 fallback). */
ROAR_NOINLINE static void roar_w_unpack_fc1_gelu_to_mid_f16(
    const uint16_t    *out_tile,
    uint32_t           mt,
    uint32_t           m_valid,
    uint32_t           nt_s,
    uint32_t           nk_s,
    uint32_t           rows_sub,
    const float       *sa,
    const float       *sw,
    const float       *bias,
    uint16_t          *mid_act_vtcm,
    volatile uint32_t *mid_overflow) {
    uint32_t m0 = mt * 32u;
    uint32_t n0 = nt_s * 32u;
    uint32_t lm_end = (m0 + 32u <= m_valid) ? 32u : ((m0 < m_valid) ? (m_valid - m0) : 0u);
    uint32_t ln_end = (n0 + 32u <= rows_sub) ? 32u : ((n0 < rows_sub) ? (rows_sub - n0) : 0u);
    HVX_Vector *dst_vecs = (HVX_Vector *)(void *)(
        mid_act_vtcm + ((size_t)mt * nk_s + nt_s) * ROAR_HMX_TILE_ELMS);
    const HVX_Vector v_zero = Q6_V_vzero();
    if (lm_end == 0u || ln_end == 0u) {
        for (uint32_t p = 0u; p < 16u; p++) dst_vecs[p] = v_zero;
        return;
    }

    const HVX_Vector *tile_vecs = (const HVX_Vector *)(const void *)out_tile;
    const HVX_Vector v_abs_mask_h = Q6_Vh_vsplat_R(0x7fff);
    const HVX_Vector v_ten_hf     = Q6_Vh_vsplat_R(0x4900);            /* 10.0f */
    const HVX_Vector v_mc1_hf     = Q6_Vh_vsplat_R((int16_t)0xc09b);   /* -2.302734375f */
    const HVX_Vector v_mc3_hf     = Q6_Vh_vsplat_R((int16_t)0xae97);   /* -0.10296630859375f */
    const HVX_Vector v_neg13_hf   = Q6_Vh_vsplat_R((int16_t)0xca80);   /* -13.0f */
    const HVX_Vector v_nhalf_hf   = Q6_Vh_vsplat_R((int16_t)0xb800);   /* -0.5f */
    const HVX_Vector v_one_hf     = Q6_Vh_vsplat_R(0x3c00);            /* 1.0f */
    const HVX_Vector v_ec1_hf     = Q6_Vh_vsplat_R(0x398b);            /* 0.69287109375f */
    const HVX_Vector v_ec2_hf     = Q6_Vh_vsplat_R(0x33b4);            /* 0.24072265625f */
    const HVX_Vector v_ec3_hf     = Q6_Vh_vsplat_R(0x2b1b);            /* 0.055511474609375f */
    const HVX_Vector v_rc1_hf     = Q6_Vh_vsplat_R((int16_t)0xbbe6);   /* -0.9873046875f */
    const HVX_Vector v_rc2_hf     = Q6_Vh_vsplat_R(0x3b06);            /* 0.8779296875f */
    const HVX_Vector v_rc3_hf     = Q6_Vh_vsplat_R((int16_t)0xb86a);   /* -0.5517578125f */
    const HVX_Vector v_rc4_hf     = Q6_Vh_vsplat_R(0x312c);            /* 0.16162109375f */
    const HVX_Vector v_inv16_hf   = Q6_Vh_vsplat_R(0x2c00);            /* 0.0625f (1/16) */

    HVX_Vector v_sw, v_b;
    int full_n = (ln_end == 32u);
    if (full_n) {
        v_sw = *(const HVX_UVector *)(const void *)(sw + n0);
        v_b  = bias ? *(const HVX_UVector *)(const void *)(bias + n0) : v_zero;
    } else {
        float tsw[32] __attribute__((aligned(128)));
        float tb[32]  __attribute__((aligned(128)));
        roar_memset_zero(tsw, sizeof(tsw));
        roar_memset_zero(tb,  sizeof(tb));
        for (uint32_t i = 0u; i < ln_end; i++) {
            tsw[i] = sw[n0 + i];
            if (bias) tb[i] = bias[n0 + i];
        }
        v_sw = *(const HVX_Vector *)(const void *)tsw;
        v_b  = *(const HVX_Vector *)(const void *)tb;
    }

    HVX_Vector v_max_abs = v_zero;
    if (full_n && lm_end == 32u) {
        /* Manually interleave 2 pairs (4 rows) per iteration so Hexagon dual-issues
         * across the two independent 64-lane Vhf/Vqf16 dependency chains. */
        for (uint32_t p = 0u; p < 16u; p += 2u) {
            HVX_VectorPair pga = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[p]);
            HVX_VectorPair pgb = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[p + 1u]);
            uint32_t ma = m0 + p * 2u;
            uint32_t mb = ma + 2u;
            HVX_Vector vsa0 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[ma]));
            HVX_Vector vsa1 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[ma + 1u]));
            HVX_Vector vxa0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(pga), vsa0), v_b);
            HVX_Vector vxa1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(pga), vsa1), v_b);
            HVX_Vector vsb0 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[mb]));
            HVX_Vector vsb1 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[mb + 1u]));
            HVX_Vector vxb0 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(pgb), vsb0), v_b);
            HVX_Vector vxb1 = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(pgb), vsb1), v_b);
            HVX_Vector vxa = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vxa1, vxa0));
            HVX_Vector vxb = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vxb1, vxb0));

            HVX_Vector axa = Q6_Vhf_vmin_VhfVhf(Q6_V_vand_VV(vxa, v_abs_mask_h), v_ten_hf);
            HVX_Vector axb = Q6_Vhf_vmin_VhfVhf(Q6_V_vand_VV(vxb, v_abs_mask_h), v_ten_hf);
            HVX_Vector x2a = Q6_Vqf16_vmpy_VhfVhf(axa, axa);
            HVX_Vector x2b = Q6_Vqf16_vmpy_VhfVhf(axb, axb);
            HVX_Vector ta  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(
                Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(x2a, v_mc3_hf), v_mc1_hf), axa));
            HVX_Vector tb  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(
                Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(x2b, v_mc3_hf), v_mc1_hf), axb));

            HVX_VectorPred qua = Q6_Q_vcmp_gt_VhfVhf(v_neg13_hf, ta);
            HVX_VectorPred qub = Q6_Q_vcmp_gt_VhfVhf(v_neg13_hf, tb);
            ta = Q6_Vhf_vmax_VhfVhf(ta, v_neg13_hf);
            tb = Q6_Vhf_vmax_VhfVhf(tb, v_neg13_hf);
            HVX_Vector ka  = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(ta, v_nhalf_hf)));
            HVX_Vector kb  = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(tb, v_nhalf_hf)));
            HVX_Vector fa  = Q6_Vqf16_vsub_VhfVhf(ta, Q6_Vhf_equals_Vh(ka));
            HVX_Vector fb  = Q6_Vqf16_vsub_VhfVhf(tb, Q6_Vhf_equals_Vh(kb));
            HVX_Vector pa  = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(fa, v_ec3_hf), v_ec2_hf);
            HVX_Vector pb  = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(fb, v_ec3_hf), v_ec2_hf);
            pa = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(pa, fa), v_ec1_hf);
            pb = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(pb, fb), v_ec1_hf);
            pa = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(pa, fa), v_one_hf));
            pb = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(pb, fb), v_one_hf));
            HVX_Vector ea  = Q6_V_vmux_QVV(qua, v_zero, Q6_Vh_vadd_VhVh(pa, Q6_Vh_vasl_VhR(ka, 10)));
            HVX_Vector eb  = Q6_V_vmux_QVV(qub, v_zero, Q6_Vh_vadd_VhVh(pb, Q6_Vh_vasl_VhR(kb, 10)));

            HVX_Vector ia  = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(ea, v_rc4_hf), v_rc3_hf);
            HVX_Vector ib  = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(eb, v_rc4_hf), v_rc3_hf);
            ia = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(ia, ea), v_rc2_hf);
            ib = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(ib, eb), v_rc2_hf);
            ia = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(ia, ea), v_rc1_hf);
            ib = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(ib, eb), v_rc1_hf);
            ia = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(ia, ea), v_one_hf);
            ib = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(ib, eb), v_one_hf);

            HVX_VectorPred qna = Q6_Q_vcmp_gt_VhfVhf(v_zero, vxa);
            HVX_VectorPred qnb = Q6_Q_vcmp_gt_VhfVhf(v_zero, vxb);
            HVX_Vector na  = Q6_V_vmux_QVV(qna, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vxa, ea)), vxa);
            HVX_Vector nb  = Q6_V_vmux_QVV(qnb, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vxb, eb)), vxb);
            HVX_Vector da  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(
                Q6_Vqf16_vmpy_Vqf16Vhf(ia, na), v_inv16_hf));
            HVX_Vector db  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(
                Q6_Vqf16_vmpy_Vqf16Vhf(ib, nb), v_inv16_hf));
            v_max_abs = Q6_Vhf_vmax_VhfVhf(v_max_abs, Q6_V_vand_VV(da, v_abs_mask_h));
            v_max_abs = Q6_Vhf_vmax_VhfVhf(v_max_abs, Q6_V_vand_VV(db, v_abs_mask_h));
            dst_vecs[p]      = da;
            dst_vecs[p + 1u] = db;
        }
    } else {
        uint32_t n_pairs = (lm_end + 1u) >> 1;
        HVX_VectorPred q_n = full_n ? Q6_Q_not_Q(Q6_Q_vsetq_R(0))
                                    : Q6_Q_vsetq_R((int32_t)(ln_end * 4u));
        for (uint32_t p = 0u; p < n_pairs; p++) {
            HVX_VectorPair pg = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[p]);
            uint32_t m_r0 = m0 + p * 2u;
            uint32_t m_r1 = m_r0 + 1u;
            HVX_Vector v_s0 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0]));
            HVX_Vector vx0_q = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(pg), v_s0), v_b);
            HVX_Vector vx1_q = v_zero;
            if (m_r1 < m_valid) {
                HVX_Vector v_s1 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r1]));
                vx1_q = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(pg), v_s1), v_b);
            }
            if (!full_n) {
                vx0_q = Q6_V_vmux_QVV(q_n, vx0_q, v_zero);
                vx1_q = Q6_V_vmux_QVV(q_n, vx1_q, v_zero);
            }
            HVX_Vector v_x = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vx1_q, vx0_q));

            HVX_Vector v_ax = Q6_Vhf_vmin_VhfVhf(Q6_V_vand_VV(v_x, v_abs_mask_h), v_ten_hf);
            HVX_Vector v_x2_q = Q6_Vqf16_vmpy_VhfVhf(v_ax, v_ax);
            HVX_Vector v_t = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(
                Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(v_x2_q, v_mc3_hf), v_mc1_hf), v_ax));

            HVX_VectorPred q_under = Q6_Q_vcmp_gt_VhfVhf(v_neg13_hf, v_t);
            v_t = Q6_Vhf_vmax_VhfVhf(v_t, v_neg13_hf);
            HVX_Vector v_k = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v_t, v_nhalf_hf)));
            HVX_Vector v_f_q = Q6_Vqf16_vsub_VhfVhf(v_t, Q6_Vhf_equals_Vh(v_k));
            HVX_Vector v_p_q = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(v_f_q, v_ec3_hf), v_ec2_hf);
            v_p_q = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(v_p_q, v_f_q), v_ec1_hf);
            HVX_Vector v_p = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(v_p_q, v_f_q), v_one_hf));
            HVX_Vector v_e = Q6_V_vmux_QVV(q_under, v_zero, Q6_Vh_vadd_VhVh(v_p, Q6_Vh_vasl_VhR(v_k, 10)));

            HVX_Vector v_inv_q = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(v_e, v_rc4_hf), v_rc3_hf);
            v_inv_q = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(v_inv_q, v_e), v_rc2_hf);
            v_inv_q = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(v_inv_q, v_e), v_rc1_hf);
            v_inv_q = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(v_inv_q, v_e), v_one_hf);

            HVX_VectorPred q_neg = Q6_Q_vcmp_gt_VhfVhf(v_zero, v_x);
            HVX_Vector v_num = Q6_V_vmux_QVV(q_neg, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(v_x, v_e)), v_x);
            HVX_Vector v_dst = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(
                Q6_Vqf16_vmpy_Vqf16Vhf(v_inv_q, v_num), v_inv16_hf));
            v_max_abs = Q6_Vhf_vmax_VhfVhf(v_max_abs, Q6_V_vand_VV(v_dst, v_abs_mask_h));
            dst_vecs[p] = v_dst;
        }
        for (uint32_t p = n_pairs; p < 16u; p++) {
            dst_vecs[p] = v_zero;
        }
    }

    /* Outlier guard: if any |GELU(x) / 16| > 128.0f (|GELU(x)| > 2048.0f, or Inf/NaN),
     * signal caller to fall back cleanly to exact FP32 path. */
    v_max_abs = Q6_Vhf_vmax_VhfVhf(v_max_abs, Q6_V_vror_VR(v_max_abs, 64));
    v_max_abs = Q6_Vhf_vmax_VhfVhf(v_max_abs, Q6_V_vror_VR(v_max_abs, 32));
    v_max_abs = Q6_Vhf_vmax_VhfVhf(v_max_abs, Q6_V_vror_VR(v_max_abs, 16));
    v_max_abs = Q6_Vhf_vmax_VhfVhf(v_max_abs, Q6_V_vror_VR(v_max_abs, 8));
    v_max_abs = Q6_Vhf_vmax_VhfVhf(v_max_abs, Q6_V_vror_VR(v_max_abs, 4));
    v_max_abs = Q6_Vhf_vmax_VhfVhf(v_max_abs, Q6_V_vror_VR(v_max_abs, 2));
    uint16_t ovf_tmp[64] __attribute__((aligned(128)));
    *((HVX_Vector *)(void *)ovf_tmp) = v_max_abs;
    if (ovf_tmp[0] > 0x5800u && mid_overflow) {
        __atomic_store_n(mid_overflow, 1u, __ATOMIC_RELEASE);
    }
}

static inline void roar_w_ring_unpack_slot(roar_w_ring_t *r, uint32_t nt, const uint8_t *slot_vtcm) {
    uint32_t n0 = nt * 32u;
    const uint16_t *out_tiles = (const uint16_t *)(const void *)(slot_vtcm + r->slot_out_off);
    if (r->apply_gelu == ROAR_W_APPLY_GELU_MID_F16) {
        for (uint32_t mt = 0u; mt < r->nm; mt++) {
            roar_w_unpack_fc1_gelu_to_mid_f16(
                out_tiles + (size_t)mt * ROAR_HMX_TILE_ELMS,
                mt, r->m_valid, nt, r->mid_nk, r->rows,
                r->sa, r->sw, r->bias, r->mid_act_vtcm, &r->mid_overflow);
        }
        return;
    }
    if (r->dst_mode == ROAR_W_DST_HMX_Q || r->dst_mode == ROAR_W_DST_HMX_KV) {
        uint32_t nd = r->hmx_nd;
        uint32_t h = nt / nd;
        uint32_t dt = nt % nd;
        for (uint32_t mt = 0u; mt < r->nm; mt++) {
            size_t tile_idx = (r->dst_mode == ROAR_W_DST_HMX_Q)
                ? (((size_t)h * r->nm + mt) * nd + dt)
                : (((size_t)h * nd + dt) * r->nm + mt);
            roar_w_unpack_out_tile_hmx_f16(
                out_tiles + (size_t)mt * ROAR_HMX_TILE_ELMS,
                mt, r->m_valid, n0, r->rows, r->sa, r->sw, r->bias,
                r->hmx_pre_scale, r->dst_hmx + tile_idx * ROAR_HMX_TILE_ELMS);
        }
        return;
    }
    if (r->dst_mode == ROAR_W_DST_STRIP_F32) {
        uint32_t ln_end = (n0 + 32u <= r->rows) ? 32u : (r->rows - n0);
        float *strip_y = r->dst_f32 + (size_t)nt * r->m_valid * 32u;
        const float *b_sub = r->bias ? (r->bias + n0) : NULL;
        for (uint32_t mt = 0u; mt < r->nm; mt++) {
            roar_w_unpack_out_tile(
                out_tiles + (size_t)mt * ROAR_HMX_TILE_ELMS,
                mt * 32u, r->m_valid, 0u, ln_end, 32u,
                r->sa, r->sw + n0, b_sub, r->accumulate, strip_y);
        }
        return;
    }
    if (r->apply_gelu == ROAR_W_APPLY_GELU_ERF) {
        for (uint32_t mt = 0u; mt < r->nm; mt++) {
            roar_w_unpack_out_tile_gelu(
                out_tiles + (size_t)mt * ROAR_HMX_TILE_ELMS,
                mt * 32u, r->m_valid, n0, r->rows, r->out_stride,
                r->sa, r->sw, r->bias, r->accumulate, r->dst_f32);
        }
        return;
    }
    for (uint32_t mt = 0u; mt < r->nm; mt++) {
        roar_w_unpack_out_tile(
            out_tiles + (size_t)mt * ROAR_HMX_TILE_ELMS,
            mt * 32u, r->m_valid, n0, r->rows, r->out_stride,
            r->sa, r->sw, r->bias, r->accumulate, r->dst_f32);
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

/* ============================================================================
 * Single-M-Pass Decoupled WGT/OUT-Sub Ring (e.g. Turbo T=1500, K=1280 in 1 pass!)
 *  - 3 x wgt_slots (80 KiB each) + 2 x out_slots (22 M-tiles = 44 KiB each).
 *  - Thread 0 owns HMX; processes nt in order, pushing mt chunks into free out_slots
 *    (if no out_slot is free, Thread 0 unpacks one itself => 100% deadlock-free!).
 *  - Workers 1..3 pack wgt_slots (with fused per-row scale compute!) and unpack out_slots
 *    (with fused GELU_ERF!).
 * ============================================================================ */
enum {
    ROAR_WS_WGT_FREE   = 0u,
    ROAR_WS_WGT_READY  = 1u,
    ROAR_WS_OUT_FREE   = 0u,
    ROAR_WS_OUT_READY  = 1u,
    ROAR_WS_OUT_UNPACK = 2u,
};

typedef struct {
    volatile uint32_t state;
    uint32_t          expected_nt;
} roar_ws_wgt_slot_t;

typedef struct {
    volatile uint32_t state;
    uint32_t          nt;
    uint32_t          mt0;
    uint32_t          mt_cnt;
} roar_ws_out_slot_t;

typedef struct {
    roar_ws_wgt_slot_t wgt_slots[4] __attribute__((aligned(64)));
    roar_ws_out_slot_t out_slots[4] __attribute__((aligned(64)));
    volatile uint32_t  next_nt  __attribute__((aligned(64)));
    volatile uint32_t  hmx_done __attribute__((aligned(64)));

    uint32_t        n_wgt_slots;
    uint32_t        n_out_slots;
    uint32_t        out_mt_chunk;
    uint32_t        wgt_slot_stride;
    uint32_t        out_slot_stride;
    uint8_t        *wgt_base;
    uint8_t        *out_base;
    roar_w_ring_t   base;
} roar_w_split_ring_t;

static roar_w_split_ring_t g_ws_ring __attribute__((aligned(64)));

static inline void roar_ws_unpack_out_slot(roar_w_split_ring_t *sr, uint32_t os) {
    roar_w_ring_t *r = &sr->base;
    uint32_t nt = sr->out_slots[os].nt;
    uint32_t n0 = nt * 32u;
    uint32_t mt0 = sr->out_slots[os].mt0;
    uint32_t mt_cnt = sr->out_slots[os].mt_cnt;
    const uint16_t *out_tiles = (const uint16_t *)(const void *)(sr->out_base + (size_t)os * sr->out_slot_stride);
    if (r->apply_gelu == ROAR_W_APPLY_GELU_MID_F16) {
        for (uint32_t i = 0u; i < mt_cnt; i++) {
            roar_w_unpack_fc1_gelu_to_mid_f16(
                out_tiles + (size_t)i * ROAR_HMX_TILE_ELMS,
                mt0 + i, r->m_valid, nt, r->mid_nk, r->rows,
                r->sa, r->sw, r->bias, r->mid_act_vtcm, &r->mid_overflow);
        }
        return;
    }
    if (r->dst_mode == ROAR_W_DST_HMX_Q || r->dst_mode == ROAR_W_DST_HMX_KV) {
        uint32_t nd = r->hmx_nd;
        uint32_t h = nt / nd;
        uint32_t dt = nt % nd;
        for (uint32_t i = 0u; i < mt_cnt; i++) {
            uint32_t mt = mt0 + i;
            size_t tile_idx = (r->dst_mode == ROAR_W_DST_HMX_Q)
                ? (((size_t)h * r->nm + mt) * nd + dt)
                : (((size_t)h * nd + dt) * r->nm + mt);
            roar_w_unpack_out_tile_hmx_f16(
                out_tiles + (size_t)i * ROAR_HMX_TILE_ELMS,
                mt, r->m_valid, n0, r->rows, r->sa, r->sw, r->bias,
                r->hmx_pre_scale, r->dst_hmx + tile_idx * ROAR_HMX_TILE_ELMS);
        }
        return;
    }
    if (r->dst_mode == ROAR_W_DST_STRIP_F32) {
        uint32_t ln_end = (n0 + 32u <= r->rows) ? 32u : (r->rows - n0);
        float *strip_y = r->dst_f32 + (size_t)nt * r->m_valid * 32u;
        const float *b_sub = r->bias ? (r->bias + n0) : NULL;
        for (uint32_t i = 0u; i < mt_cnt; i++) {
            roar_w_unpack_out_tile(
                out_tiles + (size_t)i * ROAR_HMX_TILE_ELMS,
                (mt0 + i) * 32u, r->m_valid, 0u, ln_end, 32u,
                r->sa, r->sw + n0, b_sub, r->accumulate, strip_y);
        }
        return;
    }
    if (r->apply_gelu == ROAR_W_APPLY_GELU_ERF) {
        for (uint32_t i = 0u; i < mt_cnt; i++) {
            roar_w_unpack_out_tile_gelu(
                out_tiles + (size_t)i * ROAR_HMX_TILE_ELMS,
                (mt0 + i) * 32u, r->m_valid, n0, r->rows, r->out_stride,
                r->sa, r->sw, r->bias, r->accumulate, r->dst_f32);
        }
        return;
    }
    for (uint32_t i = 0u; i < mt_cnt; i++) {
        roar_w_unpack_out_tile(
            out_tiles + (size_t)i * ROAR_HMX_TILE_ELMS,
            (mt0 + i) * 32u, r->m_valid, n0, r->rows, r->out_stride,
            r->sa, r->sw, r->bias, r->accumulate, r->dst_f32);
    }
}

static inline int roar_ws_try_unpack_one(roar_w_split_ring_t *sr) {
    for (uint32_t os = 0u; os < sr->n_out_slots; os++) {
        if (__atomic_load_n(&sr->out_slots[os].state, __ATOMIC_ACQUIRE) == ROAR_WS_OUT_READY) {
            uint32_t exp = ROAR_WS_OUT_READY;
            if (__atomic_compare_exchange_n(&sr->out_slots[os].state, &exp, ROAR_WS_OUT_UNPACK,
                                            0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                roar_ws_unpack_out_slot(sr, os);
                __atomic_store_n(&sr->out_slots[os].state, ROAR_WS_OUT_FREE, __ATOMIC_RELEASE);
                return 1;
            }
        }
    }
    return 0;
}

static inline int roar_ws_all_out_free(const roar_w_split_ring_t *sr) {
    for (uint32_t os = 0u; os < sr->n_out_slots; os++) {
        if (__atomic_load_n(&sr->out_slots[os].state, __ATOMIC_ACQUIRE) != ROAR_WS_OUT_FREE) return 0;
    }
    return 1;
}

ROAR_NOINLINE static void roar_ws_ring_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)start; (void)end;
    roar_w_split_ring_t *sr = (roar_w_split_ring_t *)arg;
    roar_w_ring_t *r = &sr->base;
    const uint32_t n_tiles = r->n_tiles;
    const uint32_t n_wgt = sr->n_wgt_slots;
    const uint32_t n_out = sr->n_out_slots;
    const uint32_t mt_ch = sr->out_mt_chunk;
    const uint32_t nm = r->nm;
    const uint32_t nk = r->nk;
    int can_udma = r->can_udma_1d || r->can_udma_2d;

    if (n_threads <= 1u) {
        for (uint32_t nt = 0u; nt < n_tiles; nt++) {
            int uok = 0;
            if (can_udma && roar_w_ring_udma_kick(r, 0u, 0u, nt) == 0) {
                uint32_t st = 0u;
                uok = (roar_udma_wait_bounded(ROAR_UDMA_DEFAULT_TIMEOUT, &st) == 0);
            }
            roar_w_ring_pack_slot(r, 0u, 0u, uok, nt, sr->wgt_base);
            const uint16_t *wgt_t = (const uint16_t *)(const void *)sr->wgt_base;
            uint16_t *out_t = (uint16_t *)(void *)sr->out_base;
            for (uint32_t mt0 = 0u; mt0 < nm; mt0 += mt_ch) {
                uint32_t cnt = nm - mt0;
                if (cnt > mt_ch) cnt = mt_ch;
                roar_w_hmx_load_bias(r->bias_tile);
                for (uint32_t i = 0u; i < cnt; i++) {
                    roar_w_hmx_matmul_f16_nobias_nowait(
                        r->act_base + (size_t)(mt0 + i) * nk * ROAR_HMX_TILE_ELMS,
                        wgt_t, out_t + (size_t)i * ROAR_HMX_TILE_ELMS, nk);
                }
                roar_hmx_wait_tile(out_t + (size_t)(cnt - 1u) * ROAR_HMX_TILE_ELMS);
                sr->out_slots[0].nt = nt;
                sr->out_slots[0].mt0 = mt0;
                sr->out_slots[0].mt_cnt = cnt;
                roar_ws_unpack_out_slot(sr, 0u);
            }
        }
        return;
    }

    if (tid == 0u) {
        roar_w_hmx_load_bias(r->bias_tile);
        for (uint32_t nt = 0u; nt < n_tiles; nt++) {
            uint32_t ws = nt % n_wgt;
            while (__atomic_load_n(&sr->wgt_slots[ws].state, __ATOMIC_ACQUIRE) != ROAR_WS_WGT_READY ||
                   __atomic_load_n(&sr->wgt_slots[ws].expected_nt, __ATOMIC_RELAXED) != nt) {
                if (!roar_ws_try_unpack_one(sr)) {
                    roar_hmx_spin_pause();
                }
            }
            const uint16_t *wgt_t = (const uint16_t *)(const void *)(sr->wgt_base + (size_t)ws * sr->wgt_slot_stride);
            for (uint32_t mt0 = 0u; mt0 < nm; mt0 += mt_ch) {
                uint32_t cnt = nm - mt0;
                if (cnt > mt_ch) cnt = mt_ch;
                uint32_t os = n_out;
                while (os == n_out) {
                    for (uint32_t k = 0u; k < n_out; k++) {
                        if (__atomic_load_n(&sr->out_slots[k].state, __ATOMIC_ACQUIRE) == ROAR_WS_OUT_FREE) {
                            os = k;
                            break;
                        }
                    }
                    if (os == n_out && !roar_ws_try_unpack_one(sr)) {
                        roar_hmx_spin_pause();
                    }
                }
                uint16_t *out_t = (uint16_t *)(void *)(sr->out_base + (size_t)os * sr->out_slot_stride);
                for (uint32_t i = 0u; i < cnt; i++) {
                    roar_w_hmx_matmul_f16_nobias_nowait(
                        r->act_base + (size_t)(mt0 + i) * nk * ROAR_HMX_TILE_ELMS,
                        wgt_t, out_t + (size_t)i * ROAR_HMX_TILE_ELMS, nk);
                }
                roar_hmx_wait_tile(out_t + (size_t)(cnt - 1u) * ROAR_HMX_TILE_ELMS);
                sr->out_slots[os].nt = nt;
                sr->out_slots[os].mt0 = mt0;
                sr->out_slots[os].mt_cnt = cnt;
                __atomic_store_n(&sr->out_slots[os].state, ROAR_WS_OUT_READY, __ATOMIC_RELEASE);
            }
            __atomic_store_n(&sr->wgt_slots[ws].expected_nt, nt + n_wgt, __ATOMIC_RELAXED);
            __atomic_store_n(&sr->wgt_slots[ws].state, ROAR_WS_WGT_FREE, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&sr->hmx_done, 1u, __ATOMIC_RELEASE);
        while (!roar_ws_all_out_free(sr)) {
            if (!roar_ws_try_unpack_one(sr)) {
                roar_hmx_spin_pause();
            }
        }
        return;
    }

    uint32_t cur = 0u;
    uint32_t nt_cur = __atomic_fetch_add(&sr->next_nt, 1u, __ATOMIC_RELAXED);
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
        uint32_t nt_next = __atomic_fetch_add(&sr->next_nt, 1u, __ATOMIC_RELAXED);
        if (nt_next < n_tiles && can_udma) {
            udma_in_flight = (roar_w_ring_udma_kick(r, tid, cur ^ 1u, nt_next) == 0);
        }
        uint32_t ws = nt_cur % n_wgt;
        while (__atomic_load_n(&sr->wgt_slots[ws].state, __ATOMIC_ACQUIRE) != ROAR_WS_WGT_FREE ||
               __atomic_load_n(&sr->wgt_slots[ws].expected_nt, __ATOMIC_RELAXED) != nt_cur) {
            if (!roar_ws_try_unpack_one(sr)) {
                roar_hmx_spin_pause();
            }
        }
        roar_w_ring_pack_slot(r, tid, cur, uok, nt_cur, sr->wgt_base + (size_t)ws * sr->wgt_slot_stride);
        __atomic_store_n(&sr->wgt_slots[ws].state, ROAR_WS_WGT_READY, __ATOMIC_RELEASE);
        nt_cur = nt_next;
        cur ^= 1u;
    }
    while (__atomic_load_n(&sr->hmx_done, __ATOMIC_ACQUIRE) == 0u || !roar_ws_all_out_free(sr)) {
        if (!roar_ws_try_unpack_one(sr)) {
            roar_hmx_spin_pause();
        }
    }
}

static void roar_ws_ring_init_and_run(roar_w_split_ring_t *sr) {
    for (uint32_t s = 0u; s < sr->n_wgt_slots; s++) {
        sr->wgt_slots[s].state = ROAR_WS_WGT_FREE;
        sr->wgt_slots[s].expected_nt = s;
    }
    for (uint32_t s = 0u; s < sr->n_out_slots; s++) {
        sr->out_slots[s].state = ROAR_WS_OUT_FREE;
        sr->out_slots[s].nt = 0u;
        sr->out_slots[s].mt0 = 0u;
        sr->out_slots[s].mt_cnt = 0u;
    }
    sr->next_nt = 0u;
    sr->hmx_done = 0u;
    uint32_t n_thr = g_ctx.n_threads;
    if (n_thr == 0u) n_thr = 1u;
    if (n_thr > ROAR_MAX_WORKERS) n_thr = ROAR_MAX_WORKERS;
    roar_parallel_for(n_thr, roar_ws_ring_worker, sr);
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
            r->fuse_wgt_sc    = 0;
            r->apply_gelu     = 0;
            r->dst_mode       = ROAR_W_DST_ROW_F32;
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
            r->bias           = (k0 > 0u) ? NULL : bias;
            r->sa             = g_w_act_sa;
            r->sw             = g_w_wgt_sw;
            r->inv_sw         = g_w_wgt_inv_sw;
            r->lut            = NULL;
            r->act_base       = act_base;
            r->ring_base      = ring_base;
            r->bias_tile      = bias_tile;
            r->dst_f32        = yb;
            r->dst_hmx        = NULL;
            r->hmx_nd         = 0u;
            r->hmx_pre_scale  = 1.0f;
            r->mid_act_vtcm   = NULL;
            r->mid_nk         = 0u;
            r->mid_overflow   = 0u;
            roar_w_ring_init_and_run(r);
        }
    }
    return 1;
}

/* Pre-pack FP32 activation [batch, k_len] into act_base for single-pass reuse across
 * multiple Q8_0 projections (Q/K/V, fc1 d_ff slices, cross_K/cross_V across all layers!). */
static ROAR_NOINLINE int roar_whisper_q8_ring_run_prepacked_act_ex(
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
    uint32_t           is_split,
    uint32_t           n_wgt_slots,
    uint32_t           n_out_slots,
    uint32_t           out_mt_chunk,
    int                wgt_sc_ready,
    int                apply_gelu,
    int                dst_mode,
    uint16_t          *dst_hmx,
    uint32_t           hmx_nd,
    float              hmx_pre_scale,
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

    uint32_t abs_k_off = k_off + k_sub_off;
    uint32_t nk = (k_sub_len + 31u) >> 5;
    uint32_t nk_al = (nk + 1u) & ~1u;
    int can_fuse_sc = (!wgt_sc_ready && (abs_k_off & 31u) == 0u && nk <= 128u &&
                       (wgt_sc_ready == 0 ? (abs_k_off == 0u && k_sub_len == w->cols) : 1)) ? 1 : 0;
    if (wgt_sc_ready < 0) {
        /* Explicit slice fuse mode: compute per-row scale from [abs_k_off .. abs_k_off + k_sub_len). */
        can_fuse_sc = ((abs_k_off & 31u) == 0u && nk <= 128u) ? 1 : 0;
        wgt_sc_ready = 0;
    }
    if (!wgt_sc_ready && !can_fuse_sc) {
        roar_hmx_compute_wgt_scales(sc_base, rows_sub, w->cols, w->sc_stride, g_w_wgt_sw, g_w_wgt_inv_sw);
    }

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

    if (is_split) {
        roar_w_split_ring_t *sr = &g_ws_ring;
        roar_w_ring_t *r = &sr->base;
        uint32_t wgt_str = (slot_wgt_b + 4095u) & ~4095u;
        uint32_t out_str = (out_mt_chunk * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
        sr->n_wgt_slots     = n_wgt_slots;
        sr->n_out_slots     = n_out_slots;
        sr->out_mt_chunk    = out_mt_chunk;
        sr->wgt_slot_stride = wgt_str;
        sr->out_slot_stride = out_str;
        sr->wgt_base        = ring_base;
        sr->out_base        = ring_base + (size_t)n_wgt_slots * wgt_str;

        r->is_f32         = 0;
        r->fuse_wgt_sc    = can_fuse_sc;
        r->apply_gelu     = apply_gelu;
        r->dst_mode       = dst_mode;
        r->n_tiles        = (rows_sub + 31u) >> 5;
        r->n_slots        = n_wgt_slots;
        r->m_valid        = m_valid;
        r->nm             = nm;
        r->rows           = rows_sub;
        r->total_cols     = w->cols;
        r->k_off          = abs_k_off;
        r->k_chunk        = nk * 32u;
        r->k_valid        = k_sub_len;
        r->nk             = nk;
        r->slot_stride    = wgt_str;
        r->slot_out_off   = 0u;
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
        r->dst_hmx        = dst_hmx;
        r->hmx_nd         = hmx_nd;
        r->hmx_pre_scale  = hmx_pre_scale;
        r->mid_act_vtcm   = NULL;
        r->mid_nk         = 0u;
        r->mid_overflow   = 0u;
        roar_ws_ring_init_and_run(sr);
        return 1;
    }

    roar_w_ring_t *r = &g_w_ring;
    r->is_f32         = 0;
    r->fuse_wgt_sc    = can_fuse_sc;
    r->apply_gelu     = apply_gelu;
    r->dst_mode       = dst_mode;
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
    r->dst_hmx        = dst_hmx;
    r->hmx_nd         = hmx_nd;
    r->hmx_pre_scale  = hmx_pre_scale;
    r->mid_act_vtcm   = NULL;
    r->mid_nk         = 0u;
    r->mid_overflow   = 0u;
    roar_w_ring_init_and_run(r);
    return 1;
}

static inline int roar_whisper_q8_ring_run_prepacked_act(
    const uint64_t    *slab_va,
    uint32_t           n_slabs,
    const RoarMatDesc *w,
    uint32_t           row_off,
    uint32_t           rows_sub,
    uint32_t           k_off,
    uint32_t           k_len,
    uint32_t           k_sub_off,
    uint32_t           k_sub_len,
    uint32_t           n_slots,
    uint32_t           is_split,
    uint32_t           n_wgt_slots,
    uint32_t           n_out_slots,
    uint32_t           out_mt_chunk,
    int                wgt_sc_ready,
    int                apply_gelu,
    uint16_t          *act_base,
    uint8_t           *ring_base,
    void              *bias_tile,
    const float       *bias_sub,
    uint32_t           m_valid,
    uint32_t           nm,
    uint32_t           out_stride,
    int                accumulate,
    float             *y) {
    return roar_whisper_q8_ring_run_prepacked_act_ex(
        slab_va, n_slabs, w, row_off, rows_sub, k_off, k_len, k_sub_off, k_sub_len,
        n_slots, is_split, n_wgt_slots, n_out_slots, out_mt_chunk,
        wgt_sc_ready, apply_gelu, ROAR_W_DST_ROW_F32, NULL, 0u, 1.0f,
        act_base, ring_base, bias_tile, bias_sub, m_valid, nm, out_stride, accumulate, y);
}

/* Fused In-VTCM Whisper FFN (FP16 HMX): fc1 + 64-lane Vhf/Vqf16 GELU_tanh (fixed mid_s=16.0f)
 * -> VTCM mid_act_f16 -> fc2 into strip-contiguous proj_scratch (zero 5 KiB-strided RMW!)
 * -> single parallel residual add into s.enc_x. */
static ROAR_NOINLINE int roar_whisper_ffn_gelu_f16_hmx(
    const uint64_t    *slab_va,
    uint32_t           n_slabs,
    const RoarMatDesc *fc1_w,
    const float       *fc1_b,
    const RoarMatDesc *fc2_w,
    const float       *fc2_b,
    const float       *x,
    uint32_t           batch,
    uint32_t           d,
    uint32_t           d_ff,
    float             *proj_scratch,
    float             *residual_x,
    int                act_scales_ready,
    uint32_t          *rows_done_out) {
    if (rows_done_out) *rows_done_out = 0u;
    if (!roar_hmx_is_ready() || !fc1_w || !fc2_w || !x || !proj_scratch || !residual_x) return 0;
    if (fc1_w->dtype != ROAR_DTYPE_Q8_0 || fc2_w->dtype != ROAR_DTYPE_Q8_0) return 0;
    if (batch < 4u || batch > ROAR_W_HMX_MAX_BATCH) return 0;
    if (d == 0u || d_ff == 0u || (d & 31u) != 0u || (d_ff & 31u) != 0u) return 0;
    if (d > ROAR_W_HMX_MAX_ROWS || d_ff > ROAR_W_HMX_MAX_ROWS) return 0;
    if (fc1_w->rows != d_ff || fc1_w->cols != d || fc2_w->rows != d || fc2_w->cols != d_ff) return 0;

    uint8_t *pool = roar_vtcm_ptr(VTCM_HMX_POOL_OFF);
    if (!pool || roar_vtcm_bytes() < VTCM_HMX_POOL_OFF + VTCM_HMX_POOL_BYTES) return 0;

    const uint32_t avail = VTCM_HMX_POOL_BYTES - ROAR_HMX_BIAS_BYTES;
    const uint32_t b_chunk = ROAR_W_MAX_FF_CHUNK;
    const uint32_t nm_max = ((batch < b_chunk ? batch : b_chunk) + 31u) >> 5;
    const uint32_t nk_in = d >> 5;
    const uint32_t nk_ff = d_ff >> 5;
    const uint32_t nk_in_al = (nk_in + 1u) & ~1u;
    const uint32_t x_b = (nm_max * nk_in * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
    const uint32_t slot_fc1 = ((nk_in_al + nm_max) * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;

    /* Plan largest d_slice (nk_s <= ROAR_W_MAX_MID_NK) with >= 3 slots for both fc1 & fc2. */
    uint32_t d_slice = 0u, n_slots_fc1 = 0u, n_slots_fc2 = 0u, single_slice = 0u;
    if (nk_ff <= ROAR_W_MAX_MID_NK) {
        uint32_t nk_s_al = (nk_ff + 1u) & ~1u;
        uint32_t mid_b = (nm_max * nk_ff * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
        uint32_t slot_fc2 = ((nk_s_al + nm_max) * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
        if (mid_b + x_b + 3u * slot_fc1 <= avail && mid_b + 3u * slot_fc2 <= avail) {
            d_slice = d_ff;
            n_slots_fc1 = (avail - mid_b - x_b) / slot_fc1;
            n_slots_fc2 = (avail - mid_b) / slot_fc2;
            single_slice = 1u;
        }
    }
    if (d_slice == 0u) {
        /* Prefer exact divisor 1280 (Turbo: 5120 = 4 * 1280 -> 8 slots on BOTH fc1 & fc2!). */
        uint32_t try_d = (d_ff % 1280u == 0u && d_ff > 1280u) ? 1280u : (ROAR_W_MAX_MID_NK * 32u);
        if (try_d > d_ff) try_d = d_ff;
        while (try_d >= 256u) {
            uint32_t nk_s = try_d >> 5;
            uint32_t nk_s_al = (nk_s + 1u) & ~1u;
            uint32_t mid_b = (nm_max * nk_s * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
            uint32_t slot_fc2 = ((nk_s_al + nm_max) * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
            if (x_b + mid_b + 4u * slot_fc1 <= avail && x_b + mid_b + 4u * slot_fc2 <= avail) {
                d_slice = try_d;
                n_slots_fc1 = (avail - x_b - mid_b) / slot_fc1;
                n_slots_fc2 = (avail - x_b - mid_b) / slot_fc2;
                break;
            }
            try_d = (try_d > 512u) ? (try_d - 256u) : (try_d - 128u);
        }
    }
    if (d_slice == 0u) return 0;
    if (n_slots_fc1 > ROAR_W_RING_MAX_SLOTS) n_slots_fc1 = ROAR_W_RING_MAX_SLOTS;
    if (n_slots_fc2 > ROAR_W_RING_MAX_SLOTS) n_slots_fc2 = ROAR_W_RING_MAX_SLOTS;

    const uint8_t *fc1_qs = roar_slab_ptr(slab_va, n_slabs, fc1_w->slab_id, fc1_w->qs_off);
    const uint16_t *fc1_sc = (const uint16_t *)roar_slab_ptr(slab_va, n_slabs, fc1_w->slab_id, fc1_w->sc_off);
    const uint8_t *fc2_qs = roar_slab_ptr(slab_va, n_slabs, fc2_w->slab_id, fc2_w->qs_off);
    const uint16_t *fc2_sc = (const uint16_t *)roar_slab_ptr(slab_va, n_slabs, fc2_w->slab_id, fc2_w->sc_off);
    if (!fc1_qs || !fc1_sc || !fc2_qs || !fc2_sc) return 0;

    void *bias_tile = pool;
    roar_whisper_ensure_f16_bias(bias_tile);
    uint8_t *arena = pool + ROAR_HMX_BIAS_BYTES;

    int udma_ready = roar_udma_is_ready();
    int fc1_u1d = udma_ready &&
        (roar_hmx_udma_1d_pair_bytes(32u, fc1_w->row_stride, fc1_w->sc_stride) <= ROAR_UDMA_SLOT_BYTES);
    uint32_t d_al = (d + 127u) & ~127u;
    uint32_t sc1_b = nk_in * 2u;
    uint32_t sc1_al = (sc1_b + 127u) & ~127u;
    int fc1_u2d = udma_ready && !fc1_u1d &&
        (fc1_w->row_stride <= ROAR_UDMA_MAX_2D_STR) &&
        (fc1_w->sc_stride <= ROAR_UDMA_MAX_2D_STR) &&
        (d <= ROAR_UDMA_MAX_2D_ROW) && (sc1_b <= ROAR_UDMA_MAX_2D_ROW) &&
        (roar_hmx_udma_1d_pair_bytes(32u, d_al, sc1_al) <= ROAR_UDMA_SLOT_BYTES);

    const float *lut = roar_f16_lut();
    uint32_t n_tiles_d = d >> 5;
    uint32_t init_m = (batch < b_chunk) ? batch : b_chunk;
    for (uint32_t i = 0u; i < init_m; i++) {
        g_w_mid_sa[i] = 16.0f;
    }

    for (uint32_t b0 = 0u; b0 < batch; b0 += b_chunk) {
        uint32_t m_valid = batch - b0;
        if (m_valid > b_chunk) m_valid = b_chunk;
        uint32_t nm = (m_valid + 31u) >> 5;

        const uint32_t nk_s_max = d_slice >> 5;
        const uint32_t mid_b_cur = (nm * nk_s_max * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
        const uint32_t x_b_cur   = (nm * nk_in * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;

        uint16_t *mid_act, *x_act;
        uint8_t *ring_fc1, *ring_fc2;
        if (single_slice) {
            /* Single slice (Small): mid_act first, x_act second so fc2 ring reuses x_act! */
            mid_act  = (uint16_t *)(void *)arena;
            x_act    = (uint16_t *)(void *)(arena + mid_b_cur);
            ring_fc1 = arena + mid_b_cur + x_b_cur;
            ring_fc2 = arena + mid_b_cur;
        } else {
            /* Multi slice (Turbo): x_act first so it persists untouched across ALL slices! */
            x_act    = (uint16_t *)(void *)arena;
            mid_act  = (uint16_t *)(void *)(arena + x_b_cur);
            ring_fc1 = arena + x_b_cur + mid_b_cur;
            ring_fc2 = ring_fc1;
        }

        const float *xb = x + (size_t)b0 * d;
        float *rb = residual_x + (size_t)b0 * d;

        /* Pack X ONCE per b_chunk (reused across all slices!). */
        const float *chunk_sa = act_scales_ready ? (g_w_act_sa + b0) : g_w_act_sa;
        const float *chunk_inv_sa = act_scales_ready ? (g_w_act_inv_sa + b0) : g_w_act_inv_sa;
        if (!act_scales_ready) {
            roar_w_compute_f32_scales(xb, m_valid, d, d, g_w_act_sa, g_w_act_inv_sa);
        }
        roar_w_pack_act_job_t pj = { xb, m_valid, d, d, 0u, nk_in, x_act, chunk_inv_sa };
        roar_parallel_for(nm * 16u, roar_w_pack_act_worker, &pj);

        const uint32_t slot_wgt_fc1 = nk_in_al * ROAR_HMX_TILE_BYTES;
        const uint32_t slot_str_fc1 = (slot_wgt_fc1 + nm * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;

        for (uint32_t ff0 = 0u; ff0 < d_ff; ff0 += d_slice) {
            uint32_t sw_len = d_ff - ff0;
            if (sw_len > d_slice) sw_len = d_slice;
            uint32_t nk_s = sw_len >> 5;
            uint32_t nk_s_al = (nk_s + 1u) & ~1u;

            /* 1. fc1 slice + 64-lane Vhf/Vqf16 GELU_tanh -> VTCM mid_act (fixed mid_s=16.0f) */
            roar_w_ring_t *r = &g_w_ring;
            r->is_f32         = 0;
            r->fuse_wgt_sc    = 1;
            r->apply_gelu     = ROAR_W_APPLY_GELU_MID_F16;
            r->dst_mode       = ROAR_W_DST_ROW_F32;
            r->n_tiles        = nk_s;
            r->n_slots        = n_slots_fc1;
            r->m_valid        = m_valid;
            r->nm             = nm;
            r->rows           = sw_len;
            r->total_cols     = d;
            r->k_off          = 0u;
            r->k_chunk        = d;
            r->k_valid        = d;
            r->nk             = nk_in;
            r->slot_stride    = slot_str_fc1;
            r->slot_out_off   = slot_wgt_fc1;
            r->k_chunk_al     = d_al;
            r->sc_chunk_bytes = sc1_b;
            r->sc_chunk_al    = sc1_al;
            r->out_stride     = sw_len;
            r->accumulate     = 0;
            r->can_udma_1d    = fc1_u1d;
            r->can_udma_2d    = fc1_u2d;
            r->qs_base        = fc1_qs + (size_t)ff0 * fc1_w->row_stride;
            r->sc_base        = (const uint16_t *)((const uint8_t *)fc1_sc + (size_t)ff0 * fc1_w->sc_stride);
            r->row_stride     = fc1_w->row_stride;
            r->sc_stride      = fc1_w->sc_stride;
            r->f32_w          = NULL;
            r->bias           = fc1_b ? (fc1_b + ff0) : NULL;
            r->sa             = chunk_sa;
            r->sw             = g_w_wgt_sw;
            r->inv_sw         = g_w_wgt_inv_sw;
            r->lut            = lut;
            r->act_base       = x_act;
            r->ring_base      = ring_fc1;
            r->bias_tile      = bias_tile;
            r->dst_f32        = NULL;
            r->dst_hmx        = NULL;
            r->hmx_nd         = 0u;
            r->hmx_pre_scale  = 1.0f;
            r->mid_act_vtcm   = mid_act;
            r->mid_nk         = nk_s;
            r->mid_overflow   = 0u;
            roar_w_ring_init_and_run(r);

            if (r->mid_overflow) {
                /* Rows [0..b0) already added their FFN residual into residual_x;
                 * rows [b0..batch) have NOT been touched yet. Report b0 so caller
                 * falls back to exact FP32 ONLY on [b0..batch). */
                if (rows_done_out) *rows_done_out = b0;
                return 0;
            }

            /* 2. fc2 slice directly from VTCM mid_act -> strip-contiguous proj_scratch (L2-resident!) */
            uint32_t sw_al = (sw_len + 127u) & ~127u;
            uint32_t sc2_b = nk_s * 2u;
            uint32_t sc2_al = (sc2_b + 127u) & ~127u;
            int fc2_u1d = udma_ready && (ff0 == 0u) && (sw_len >= d_ff) &&
                (roar_hmx_udma_1d_pair_bytes(32u, fc2_w->row_stride, fc2_w->sc_stride) <= ROAR_UDMA_SLOT_BYTES);
            int fc2_u2d = udma_ready && !fc2_u1d &&
                (fc2_w->row_stride <= ROAR_UDMA_MAX_2D_STR) &&
                (fc2_w->sc_stride <= ROAR_UDMA_MAX_2D_STR) &&
                (sw_len <= ROAR_UDMA_MAX_2D_ROW) && (sc2_b <= ROAR_UDMA_MAX_2D_ROW) &&
                (roar_hmx_udma_1d_pair_bytes(32u, sw_al, sc2_al) <= ROAR_UDMA_SLOT_BYTES);

            uint32_t slot_wgt_fc2 = nk_s_al * ROAR_HMX_TILE_BYTES;
            uint32_t slot_str_fc2 = (slot_wgt_fc2 + nm * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;

            r->is_f32         = 0;
            r->fuse_wgt_sc    = 1;
            r->apply_gelu     = ROAR_W_APPLY_GELU_NONE;
            r->dst_mode       = ROAR_W_DST_STRIP_F32;
            r->n_tiles        = n_tiles_d;
            r->n_slots        = n_slots_fc2;
            r->m_valid        = m_valid;
            r->nm             = nm;
            r->rows           = d;
            r->total_cols     = d_ff;
            r->k_off          = ff0;
            r->k_chunk        = sw_len;
            r->k_valid        = sw_len;
            r->nk             = nk_s;
            r->slot_stride    = slot_str_fc2;
            r->slot_out_off   = slot_wgt_fc2;
            r->k_chunk_al     = sw_al;
            r->sc_chunk_bytes = sc2_b;
            r->sc_chunk_al    = sc2_al;
            r->out_stride     = 32u;
            r->accumulate     = (ff0 > 0u) ? 1 : 0;
            r->can_udma_1d    = fc2_u1d;
            r->can_udma_2d    = fc2_u2d;
            r->qs_base        = fc2_qs;
            r->sc_base        = fc2_sc;
            r->row_stride     = fc2_w->row_stride;
            r->sc_stride      = fc2_w->sc_stride;
            r->f32_w          = NULL;
            r->bias           = (ff0 == 0u) ? fc2_b : NULL;
            r->sa             = g_w_mid_sa;
            r->sw             = g_w_wgt_sw;
            r->inv_sw         = g_w_wgt_inv_sw;
            r->lut            = lut;
            r->act_base       = mid_act;
            r->ring_base      = ring_fc2;
            r->bias_tile      = bias_tile;
            r->dst_f32        = proj_scratch;
            r->dst_hmx        = NULL;
            r->hmx_nd         = 0u;
            r->hmx_pre_scale  = 1.0f;
            r->mid_act_vtcm   = NULL;
            r->mid_nk         = 0u;
            r->mid_overflow   = 0u;
            roar_w_ring_init_and_run(r);
        }
        /* 3. Single sequential residual add of strip-contiguous proj_scratch into s.enc_x */
        roar_w_add_strip_to_row_f32(rb, proj_scratch, m_valid, d);
    }
    if (rows_done_out) *rows_done_out = batch;
    return 1;
}

/* Multi-projection helper: shares 1 single activation scale+pack across n_proj Q8_0 matrices
 * (e.g. Q/K/V, or ALL 2*dec_n_layers cross_K/cross_V!) that share the exact same input x. */
enum {
    ROAR_W_POST_NONE     = 0,
    ROAR_W_POST_GELU_ERF = 1,
};

typedef struct {
    const RoarMatDesc *w;
    const float       *bias;
    float             *y;
    uint32_t           row_off;
    uint32_t           rows_sub;
    uint32_t           out_stride;
    int                acc_in;
    int                post_act;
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
    uint32_t                n_proj,
    int                     allow_hmx,
    int                     use_udma) {
    (void)use_udma;
    if (!allow_hmx) return 0;
    if (!roar_hmx_is_ready() || !projs || n_proj == 0u || batch < 4u || k_len == 0u) return 0;
    if ((k_off & 31u) != 0u) return 0;

    for (uint32_t p = 0u; p < n_proj; p++) {
        const RoarMatDesc *w = projs[p].w;
        if (!w || w->dtype != ROAR_DTYPE_Q8_0) return 0;
        if (projs[p].rows_sub == 0u || projs[p].rows_sub > ROAR_W_HMX_MAX_ROWS) return 0;
        if (k_off + k_len > w->cols || projs[p].row_off + projs[p].rows_sub > w->rows) return 0;
        if (projs[p].post_act != ROAR_W_POST_NONE &&
            projs[p].post_act != ROAR_W_POST_GELU_ERF) {
            return 0;
        }
    }

    uint8_t *pool = roar_vtcm_ptr(VTCM_HMX_POOL_OFF);
    if (!pool || roar_vtcm_bytes() < VTCM_HMX_POOL_OFF + VTCM_HMX_POOL_BYTES) return 0;
    void *bias_tile = pool;
    roar_whisper_ensure_f16_bias(bias_tile);
    uint8_t *arena = pool + ROAR_HMX_BIAS_BYTES;

    /* Choose optimal b_chunk:
     *  - k_len <= 1280: keep single M-pass (use split wgt/out_sub ring if full-nm misses k_len!).
     *  - k_len > 1280 & batch > 512: use b_chunk=512 (nm=16) so Small fc2 (K=3072) fits in 1 K-pass
     *    and Turbo fc2 (K=5120) fits in 2 K-passes with n_slots=4 (cuts DDR RMW by 42-53%!). */
    uint32_t b_chunk = ROAR_W_HMX_MAX_BATCH;
    uint32_t max_k_cap = 1280u;
    if (k_len > 1280u && batch > 512u) {
        b_chunk = 512u;
        max_k_cap = 3072u;
    }

    /* Hoist wgt_scales outside (b0, kc0) for single-projection multi-pass matrices (e.g. Turbo fc2). */
    int precomputed_wsc = 0;
    if (n_proj == 1u) {
        const RoarMatDesc *w0 = projs[0].w;
        uint32_t nm0 = ((batch < b_chunk ? batch : b_chunk) + 31u) >> 5;
        uint32_t kc_est = 0u, ns_est = 0u;
        int need_multi_k = (roar_whisper_plan_ring_cap(nm0, k_len, max_k_cap, &kc_est, &ns_est) &&
                            kc_est < k_len);
        int multi_m = (batch > b_chunk);
        if ((need_multi_k || multi_m) && k_len < w0->cols) {
            need_multi_k = 1;
        }
        if (multi_m && need_multi_k) {
            const uint16_t *sc0 = (const uint16_t *)(
                roar_slab_ptr(slab_va, n_slabs, w0->slab_id, w0->sc_off)
                + (size_t)projs[0].row_off * w0->sc_stride);
            if (sc0) {
                roar_hmx_compute_wgt_scales(sc0, projs[0].rows_sub, w0->cols, w0->sc_stride,
                                            g_w_wgt_sw, g_w_wgt_inv_sw);
                precomputed_wsc = 1;
            }
        }
    }

    for (uint32_t b0 = 0u; b0 < batch; b0 += b_chunk) {
        uint32_t m_valid = batch - b0;
        if (m_valid > b_chunk) m_valid = b_chunk;
        uint32_t nm = (m_valid + 31u) >> 5;
        uint32_t k_chunk = 0u, n_slots = 0u;
        uint32_t is_split = 0u, n_wgt_slots = 0u, n_out_slots = 0u, out_mt_chunk = 0u;
        if (!roar_whisper_plan_ring_cap(nm, k_len, max_k_cap, &k_chunk, &n_slots)) return 0;

        /* If full-nm slot ring couldn't hold k_len <= 1280 in 1 pass, try single-M-pass split ring! */
        if (k_chunk < k_len && k_len <= 1280u &&
            roar_whisper_plan_split_ring(nm, k_len, &n_wgt_slots, &n_out_slots, &out_mt_chunk)) {
            k_chunk = (k_len + 31u) & ~31u;
            is_split = 1u;
        }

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
            int is_last_k = (kc0 + kc >= k_len) ? 1 : 0;

            roar_w_pack_act_job_t pj = {
                xb, m_valid, x_row_stride, kc, kc0, nk, act_base, g_w_act_inv_sa
            };
            roar_parallel_for(nm * 16u, roar_w_pack_act_worker, &pj);

            for (uint32_t p = 0u; p < n_proj; p++) {
                int acc = (projs[p].acc_in || kc0 > 0u) ? 1 : 0;
                int do_gelu = (is_last_k && projs[p].post_act == ROAR_W_POST_GELU_ERF) ? 1 : 0;
                int wsc_ok = (precomputed_wsc && n_proj == 1u) ? 1 : 0;
                if (!roar_whisper_q8_ring_run_prepacked_act(
                        slab_va, n_slabs, projs[p].w,
                        projs[p].row_off, projs[p].rows_sub,
                        k_off, k_len, kc0, kc,
                        n_slots, is_split, n_wgt_slots, n_out_slots, out_mt_chunk,
                        wsc_ok, do_gelu, act_base, ring_base, bias_tile,
                        (kc0 > 0u) ? NULL : projs[p].bias,
                        m_valid, nm, projs[p].out_stride, acc,
                        projs[p].y + (size_t)b0 * projs[p].out_stride)) {
                    return 0;
                }
            }
        }
    }
    return 1;
}

/* One-shot Cross-KV FP16 HMX helper: packs s.enc_h ONCE across ALL dec_n_layers
 * (eliminates 12x redundant packing on Small, 4x on Turbo!). */
static ROAR_NOINLINE int roar_whisper_cross_kv_f16_hmx(
    const RoarWhisperModelDesc *m,
    const roar_whisper_session_ptrs_t *s,
    uint32_t t_enc,
    uint32_t d) {
    if (!roar_hmx_is_ready() || t_enc < 4u || t_enc > ROAR_W_HMX_MAX_BATCH || d == 0u || d > 1280u) {
        return 0;
    }
    uint8_t *pool = roar_vtcm_ptr(VTCM_HMX_POOL_OFF);
    if (!pool || roar_vtcm_bytes() < VTCM_HMX_POOL_OFF + VTCM_HMX_POOL_BYTES) return 0;
    void *bias_tile = pool;
    roar_whisper_ensure_f16_bias(bias_tile);
    uint8_t *arena = pool + ROAR_HMX_BIAS_BYTES;

    uint32_t nm = (t_enc + 31u) >> 5;
    uint32_t k_chunk = 0u, n_slots = 0u;
    uint32_t is_split = 0u, n_wgt_slots = 0u, n_out_slots = 0u, out_mt_chunk = 0u;
    if (!roar_whisper_plan_ring_cap(nm, d, 1280u, &k_chunk, &n_slots)) return 0;
    if (k_chunk < d) {
        if (!roar_whisper_plan_split_ring(nm, d, &n_wgt_slots, &n_out_slots, &out_mt_chunk)) return 0;
        k_chunk = (d + 31u) & ~31u;
        is_split = 1u;
    }

    roar_w_compute_f32_scales(s->enc_h, t_enc, d, d, g_w_act_sa, g_w_act_inv_sa);
    uint32_t nk = (d + 31u) >> 5;
    uint32_t nk_max = k_chunk >> 5;
    uint32_t act_bytes = (nm * nk_max * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
    uint16_t *act_base = (uint16_t *)(void *)arena;
    uint8_t *ring_base = arena + act_bytes;

    roar_w_pack_act_job_t pj = { s->enc_h, t_enc, d, d, 0u, nk, act_base, g_w_act_inv_sa };
    roar_parallel_for(nm * 16u, roar_w_pack_act_worker, &pj);

    uint32_t nh_dec = m->dec_n_heads;
    uint32_t hd_dec = m->dec_head_dim;
    size_t cross_layer_elems = (size_t)nh_dec * m->enc_max_pos * hd_dec;

    for (uint32_t l = 0u; l < m->dec_n_layers; l++) {
        const RoarWhisperDecLayerDesc *db = &m->dec_layers[l];
        if (db->cross_k_w.dtype != ROAR_DTYPE_Q8_0 || db->cross_v_w.dtype != ROAR_DTYPE_Q8_0) return 0;
        if (!roar_whisper_q8_ring_run_prepacked_act(
                m->slab_va, m->n_slabs, &db->cross_k_w, 0u, d, 0u, d, 0u, d,
                n_slots, is_split, n_wgt_slots, n_out_slots, out_mt_chunk,
                0, 0, act_base, ring_base, bias_tile, NULL, t_enc, nm, d, 0, s->enc_k)) {
            return 0;
        }
        if (!roar_whisper_q8_ring_run_prepacked_act(
                m->slab_va, m->n_slabs, &db->cross_v_w, 0u, d, 0u, d, 0u, d,
                n_slots, is_split, n_wgt_slots, n_out_slots, out_mt_chunk,
                0, 0, act_base, ring_base, bias_tile,
                roar_whisper_vec_ptr(m, &db->cross_v_b), t_enc, nm, d, 0, s->enc_v)) {
            return 0;
        }
        uint16_t *ck_l = s->cross_k + (size_t)l * cross_layer_elems;
        uint16_t *cv_l = s->cross_v + (size_t)l * cross_layer_elems;
        roar_dec_kv_store_f16(s->enc_k, ck_l, nh_dec, hd_dec, m->enc_max_pos, 0u, t_enc);
        roar_dec_kv_store_f16(s->enc_v, cv_l, nh_dec, hd_dec, m->enc_max_pos, 0u, t_enc);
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
    if (allow_hmx) {
        roar_w_q8_proj_t pr = { w, bias, y, 0u, w->rows, w->rows, 0, ROAR_W_POST_NONE };
        if (roar_whisper_q8_multi_gemm_hmx(m->slab_va, m->n_slabs, x, w->cols, batch, 0u, w->cols,
                                           &pr, 1u, allow_hmx, use_udma)) {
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
#define ROAR_WA_MAX_D 2048u
#define ROAR_WA_MAX_SLOTS 8u
#define ROAR_WA_MAX_HEADS 64u
static float g_wa_sq[ROAR_WA_MAX_T]         __attribute__((aligned(64)));
static float g_wa_inv_sq[ROAR_WA_MAX_T]     __attribute__((aligned(64)));
static float g_wa_sk[ROAR_WA_MAX_T]         __attribute__((aligned(128)));
static float g_wa_inv_sk[ROAR_WA_MAX_T]     __attribute__((aligned(64)));
static float g_wa_sk_head[ROAR_WA_MAX_HEADS]     __attribute__((aligned(64)));
static float g_wa_inv_sk_head[ROAR_WA_MAX_HEADS] __attribute__((aligned(64)));
static float g_wa_sv_all[ROAR_WA_MAX_D]     __attribute__((aligned(128)));
static float g_wa_inv_sv_all[ROAR_WA_MAX_D] __attribute__((aligned(128)));

typedef struct {
    const float *k;
    const float *v;
    uint32_t     D;
    uint32_t     t_valid;
    uint32_t     n_heads;
    uint32_t     head_dim;
    uint32_t     nd;
} roar_wa_vscale_job_t;

/* Combined V per-column scale + K per-head uniform scale in ONE parallel pass (0 extra barriers!). */
ROAR_NOINLINE static void roar_wa_vscale_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_wa_vscale_job_t *j = (const roar_wa_vscale_job_t *)arg;
    const uint32_t D = j->D;
    const uint32_t t_valid = j->t_valid;
    const uint32_t n_v_jobs = j->n_heads * j->nd;
    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7fffffff);

    for (uint32_t idx = start; idx < end; idx++) {
        if (idx < n_v_jobs) {
            uint32_t d_base = idx * 32u;
            const float *vp = j->v + d_base;
            roar_l2fetch_2d(vp, 128u, D * 4u, t_valid);
            HVX_Vector v_max = Q6_V_vzero();
            for (uint32_t kj = 0u; kj < t_valid; kj++) {
                HVX_Vector vv = *(const HVX_UVector *)(const void *)vp;
                v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vand_VV(vv, v_abs_mask));
                vp += D;
            }
            float amax_v[32] __attribute__((aligned(128)));
            *((HVX_Vector *)(void *)amax_v) = v_max;
            for (uint32_t ln = 0u; ln < 32u; ln++) {
                roar_pow2_scale_for_max(
                    amax_v[ln], &g_wa_sv_all[d_base + ln], &g_wa_inv_sv_all[d_base + ln]);
            }
        } else {
            uint32_t h = idx - n_v_jobs;
            uint32_t hoff = h * j->head_dim;
            uint32_t nd = j->nd;
            const float *kp = j->k + hoff;
            roar_l2fetch_2d(kp, j->head_dim * 4u, D * 4u, t_valid);
            HVX_Vector v_max = Q6_V_vzero();
            for (uint32_t kj = 0u; kj < t_valid; kj++) {
                for (uint32_t dt = 0u; dt < nd; dt++) {
                    HVX_Vector kv = *(const HVX_UVector *)(const void *)(kp + dt * 32u);
                    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vand_VV(kv, v_abs_mask));
                }
                kp += D;
            }
            float amax = roar_hvx_vec_amax_sf(v_max);
            roar_pow2_scale_for_max(amax, &g_wa_sk_head[h], &g_wa_inv_sk_head[h]);
        }
    }
}

/* Pack K block [32, hd] as HMX weight tiles with uniform per-head power-of-2 scale inv_sk_h. */
ROAR_NOINLINE static void roar_wa_pack_k_tile_uniform(
    const float *k,
    uint32_t     stride_d,
    uint32_t     k_off,
    uint32_t     k0,
    uint32_t     t_valid,
    uint32_t     hd,
    float        inv_sk_h,
    uint16_t    *k_tiles) {
    uint32_t nk = hd >> 5;
    roar_hmx_zero_tiles(k_tiles, (size_t)nk * ROAR_HMX_TILE_BYTES);

    const HVX_Vector     v_scat_base = *(const HVX_Vector *)(const void *)roar_hmx_scat_offsets;
    const HVX_VectorPred q_mask64    = Q6_Q_vsetq_R(64);
    const HVX_Vector     v_zero      = Q6_V_vzero();
    const HVX_Vector     v_inv       = roar_hvx_vsplat_f32(inv_sk_h);
    uint32_t any_written = 0u;

    for (uint32_t ln = 0u; ln < 32u; ln++) {
        uint32_t kj = k0 + ln;
        if (kj >= t_valid) continue;
        any_written = 1u;
        const float *kr = k + (size_t)kj * stride_d + k_off;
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
    int          use_uniform_sk;
    float        inv_sk_head;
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
        if (kt + 1u < end) {
            uint32_t next_k0 = (kt + 1u) * 32u;
            if (next_k0 < j->t_valid) {
                uint32_t h_pf = j->t_valid - next_k0;
                if (h_pf > 32u) h_pf = 32u;
                uint32_t w_b = hd * 4u;
                uint32_t s_b = j->stride_d * 4u;
                size_t off_pf = (size_t)next_k0 * j->stride_d + j->hoff;
                roar_l2fetch_2d(j->q + off_pf, w_b, s_b, h_pf);
                roar_l2fetch_2d(j->k + off_pf, w_b, s_b, h_pf);
                roar_l2fetch_2d(j->v + off_pf, w_b, s_b, h_pf);
            }
        }
        roar_attn_pack_q_tile(
            j->q, j->stride_d, j->hoff, k0, j->t_valid, hd,
            j->q_tiles + (size_t)kt * nd * ROAR_HMX_TILE_ELMS,
            g_wa_sq + k0, g_wa_inv_sq + k0);
        if (j->use_uniform_sk) {
            roar_wa_pack_k_tile_uniform(
                j->k, j->stride_d, j->hoff, k0, j->t_valid, hd,
                j->inv_sk_head,
                j->k_tiles + (size_t)kt * nd_al * ROAR_HMX_TILE_ELMS);
        } else {
            roar_attn_pack_k_tile(
                j->k, j->stride_d, j->hoff, k0, j->t_valid, hd,
                j->k_tiles + (size_t)kt * nd_al * ROAR_HMX_TILE_ELMS,
                g_wa_sk + k0, g_wa_inv_sk + k0);
        }

        if (k0 + 32u > j->t_valid) {
            for (uint32_t dt = 0u; dt < nd; dt++) {
                roar_hmx_zero_tiles(
                    j->v_tiles + ((size_t)dt * nt + kt) * ROAR_HMX_TILE_ELMS,
                    ROAR_HMX_TILE_BYTES);
            }
        }
        const float *inv_sv_h = g_wa_inv_sv_all + j->hoff;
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
                HVX_Vector is0 = *(const HVX_UVector *)(const void *)(inv_sv_h + dc +  0u);
                HVX_Vector is1 = *(const HVX_UVector *)(const void *)(inv_sv_h + dc + 32u);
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
                HVX_Vector is0 = *(const HVX_UVector *)(const void *)(inv_sv_h + dc);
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
    float             sk_head;
    int               use_uniform_sk;
    int               direct_hmx;
    uint32_t          h_idx;
    uint32_t          n_tiles_d;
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
    uint16_t         *o_hmx;
} roar_wa_ring_t;

static roar_wa_ring_t g_wa_ring __attribute__((aligned(64)));

static inline float roar_wa_hmax_key_f32(HVX_Vector vmax) {
    vmax = Q6_Vw_vmax_VwVw(vmax, Q6_V_vror_VR(vmax, 64));
    vmax = Q6_Vw_vmax_VwVw(vmax, Q6_V_vror_VR(vmax, 32));
    vmax = Q6_Vw_vmax_VwVw(vmax, Q6_V_vror_VR(vmax, 16));
    vmax = Q6_Vw_vmax_VwVw(vmax, Q6_V_vror_VR(vmax, 8));
    vmax = Q6_Vw_vmax_VwVw(vmax, Q6_V_vror_VR(vmax, 4));
    int32_t tmp[32] __attribute__((aligned(128)));
    *((HVX_Vector *)(void *)tmp) = vmax;
    uint32_t u = (uint32_t)tmp[0];
    if (u & 0x80000000u) u ^= 0x7fffffffu;
    return rt_u32_to_f32(u);
}

/* 64-lane native Vhf/Vqf16 softmax fast path for 1 row pair (r0, r1) with uniform per-head sk_head:
 *   - Pass 1: 1-instruction Q6_Vhf_vmax_VhfVhf per kt (branchless loop0, 0 FP32 unpack, 0 stack writes!).
 *   - Pass 2: 64-lane Vqf16 deg-3 minimax 2^f (0x3c00,0x398b,0x33b4,0x2b1b, max rel err 0.08%!)
 *             clamped to [-13.0, 0.0] into 6 KiB e_hf_buf + exact FP32 sum via Q6_Wqf32_vmpy_VhfVhf.
 *   - Pass 3: direct p_tiles write via Q6_Vqf16_vmpy_VhfVhf (0 vshuff, 0 qf32_to_f16!). */
ROAR_NOINLINE static void roar_wa_softmax_hf_pair(
    const uint16_t *s_tiles,
    uint16_t       *p_tiles,
    uint32_t        r1_half,
    uint32_t        nt,
    uint32_t        nt_full,
    uint32_t        has_tail,
    uint32_t        tail_rem,
    float           sc0,
    float           sc1) {
    uint16_t e_hf_buf[48u * 64u] __attribute__((aligned(128)));
    const HVX_Vector v_zero      = Q6_V_vzero();
    const HVX_Vector v_one_hf    = Q6_Vh_vsplat_R(0x3c00); /* 1.0f */
    const HVX_Vector v_nmax_hf   = Q6_Vh_vsplat_R((int16_t)0xfbff); /* -65504.0f */
    const HVX_Vector v_neg13_hf  = Q6_Vh_vsplat_R((int16_t)0xca80); /* -13.0f */
    const HVX_Vector v_nhalf_hf  = Q6_Vh_vsplat_R((int16_t)0xb800); /* -0.5f */
    const HVX_Vector v_c0_hf     = Q6_Vh_vsplat_R(0x3c00); /* 1.000000 */
    const HVX_Vector v_c1_hf     = Q6_Vh_vsplat_R(0x398b); /* 0.692871 */
    const HVX_Vector v_c2_hf     = Q6_Vh_vsplat_R(0x33b4); /* 0.240723 */
    const HVX_Vector v_c3_hf     = Q6_Vh_vsplat_R(0x2b1b); /* 0.055511 */
    const HVX_VectorPred q_tail_hf = has_tail ? Q6_Q_vsetq_R((int32_t)(tail_rem * 4u)) : Q6_Q_vsetq_R(0);

    /* Pass 1: 1-instruction row-pair max directly in 64-lane Vhf */
    HVX_Vector vmax_hf = v_nmax_hf;
    for (uint32_t kt = 0u; kt < nt_full; kt++) {
        vmax_hf = Q6_Vhf_vmax_VhfVhf(
            vmax_hf, ((const HVX_Vector *)(const void *)(s_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS))[r1_half]);
    }
    if (has_tail) {
        HVX_Vector vt = ((const HVX_Vector *)(const void *)(s_tiles + (size_t)nt_full * ROAR_HMX_TILE_ELMS))[r1_half];
        vt = Q6_V_vmux_QVV(q_tail_hf, vt, v_nmax_hf);
        vmax_hf = Q6_Vhf_vmax_VhfVhf(vmax_hf, vt);
    }

    HVX_VectorPair pm = Q6_Wqf32_vmpy_VhfVhf(vmax_hf, v_one_hf);
    float m0 = roar_hvx_max32_sf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pm)));
    float m1 = roar_hvx_max32_sf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pm)));
    uint32_t m0_u16 = (uint32_t)roar_f32_to_f16_rne(m0);
    uint32_t m1_u16 = (uint32_t)roar_f32_to_f16_rne(m1);
    uint32_t s0_u16 = (uint32_t)roar_f32_to_f16_rne(sc0);
    uint32_t s1_u16 = (uint32_t)roar_f32_to_f16_rne(sc1);
    HVX_Vector v_m_pair_hf  = Q6_V_vsplat_R((int32_t)((m1_u16 << 16) | m0_u16));
    HVX_Vector v_sc_pair_hf = Q6_V_vsplat_R((int32_t)((s1_u16 << 16) | s0_u16));

    /* Pass 2: interleaved kt += 2 64-lane Vhf/Vqf16 2^((s - m) * sc_log2e) + exact FP32 sum */
    HVX_Vector v_l0a = v_zero, v_l1a = v_zero;
    HVX_Vector v_l0b = v_zero, v_l1b = v_zero;
    HVX_Vector *e_vecs = (HVX_Vector *)(void *)e_hf_buf;
    uint32_t kt = 0u;
    for (; kt + 1u < nt_full; kt += 2u) {
        HVX_Vector v_s0 = ((const HVX_Vector *)(const void *)(s_tiles + (size_t)(kt + 0u) * ROAR_HMX_TILE_ELMS))[r1_half];
        HVX_Vector v_s1 = ((const HVX_Vector *)(const void *)(s_tiles + (size_t)(kt + 1u) * ROAR_HMX_TILE_ELMS))[r1_half];
        HVX_Vector v_t0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(
            Q6_Vqf16_vsub_VhfVhf(v_s0, v_m_pair_hf), v_sc_pair_hf));
        HVX_Vector v_t1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(
            Q6_Vqf16_vsub_VhfVhf(v_s1, v_m_pair_hf), v_sc_pair_hf));
        HVX_VectorPred q_u0 = Q6_Q_vcmp_gt_VhfVhf(v_neg13_hf, v_t0);
        HVX_VectorPred q_u1 = Q6_Q_vcmp_gt_VhfVhf(v_neg13_hf, v_t1);
        v_t0 = Q6_Vhf_vmax_VhfVhf(v_t0, v_neg13_hf);
        v_t1 = Q6_Vhf_vmax_VhfVhf(v_t1, v_neg13_hf);
        HVX_Vector v_k0 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v_t0, v_nhalf_hf)));
        HVX_Vector v_k1 = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v_t1, v_nhalf_hf)));
        HVX_Vector v_f0 = Q6_Vqf16_vsub_VhfVhf(v_t0, Q6_Vhf_equals_Vh(v_k0));
        HVX_Vector v_f1 = Q6_Vqf16_vsub_VhfVhf(v_t1, Q6_Vhf_equals_Vh(v_k1));
        HVX_Vector v_p0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(v_f0, v_c3_hf), v_c2_hf);
        HVX_Vector v_p1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(v_f1, v_c3_hf), v_c2_hf);
        v_p0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(v_p0, v_f0), v_c1_hf);
        v_p1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(v_p1, v_f1), v_c1_hf);
        HVX_Vector v_pv0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(v_p0, v_f0), v_c0_hf));
        HVX_Vector v_pv1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(v_p1, v_f1), v_c0_hf));
        HVX_Vector v_e0 = Q6_V_vmux_QVV(q_u0, v_zero, Q6_Vh_vadd_VhVh(v_pv0, Q6_Vh_vasl_VhR(v_k0, 10)));
        HVX_Vector v_e1 = Q6_V_vmux_QVV(q_u1, v_zero, Q6_Vh_vadd_VhVh(v_pv1, Q6_Vh_vasl_VhR(v_k1, 10)));
        e_vecs[kt + 0u] = v_e0;
        e_vecs[kt + 1u] = v_e1;
        HVX_VectorPair pe0 = Q6_Wqf32_vmpy_VhfVhf(v_e0, v_one_hf);
        HVX_VectorPair pe1 = Q6_Wqf32_vmpy_VhfVhf(v_e1, v_one_hf);
        v_l0a = Q6_Vqf32_vadd_Vqf32Vqf32(v_l0a, Q6_V_lo_W(pe0));
        v_l1a = Q6_Vqf32_vadd_Vqf32Vqf32(v_l1a, Q6_V_hi_W(pe0));
        v_l0b = Q6_Vqf32_vadd_Vqf32Vqf32(v_l0b, Q6_V_lo_W(pe1));
        v_l1b = Q6_Vqf32_vadd_Vqf32Vqf32(v_l1b, Q6_V_hi_W(pe1));
    }
    HVX_Vector v_l0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_l0a, v_l0b);
    HVX_Vector v_l1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_l1a, v_l1b);
    if (kt < nt_full) {
        HVX_Vector v_s = ((const HVX_Vector *)(const void *)(s_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS))[r1_half];
        HVX_Vector v_t = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(
            Q6_Vqf16_vsub_VhfVhf(v_s, v_m_pair_hf), v_sc_pair_hf));
        HVX_VectorPred q_under = Q6_Q_vcmp_gt_VhfVhf(v_neg13_hf, v_t);
        v_t = Q6_Vhf_vmax_VhfVhf(v_t, v_neg13_hf);
        HVX_Vector v_k = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v_t, v_nhalf_hf)));
        HVX_Vector v_f_q = Q6_Vqf16_vsub_VhfVhf(v_t, Q6_Vhf_equals_Vh(v_k));
        HVX_Vector v_p_q = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(v_f_q, v_c3_hf), v_c2_hf);
        v_p_q = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(v_p_q, v_f_q), v_c1_hf);
        HVX_Vector v_p = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(v_p_q, v_f_q), v_c0_hf));
        HVX_Vector v_e = Q6_V_vmux_QVV(q_under, v_zero, Q6_Vh_vadd_VhVh(v_p, Q6_Vh_vasl_VhR(v_k, 10)));
        e_vecs[kt] = v_e;
        HVX_VectorPair pe = Q6_Wqf32_vmpy_VhfVhf(v_e, v_one_hf);
        v_l0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_l0, Q6_V_lo_W(pe));
        v_l1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_l1, Q6_V_hi_W(pe));
    }
    if (has_tail) {
        HVX_Vector v_s = ((const HVX_Vector *)(const void *)(s_tiles + (size_t)nt_full * ROAR_HMX_TILE_ELMS))[r1_half];
        HVX_Vector v_t = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(
            Q6_Vqf16_vsub_VhfVhf(v_s, v_m_pair_hf), v_sc_pair_hf));
        HVX_VectorPred q_under = Q6_Q_vcmp_gt_VhfVhf(v_neg13_hf, v_t);
        v_t = Q6_Vhf_vmax_VhfVhf(v_t, v_neg13_hf);
        HVX_Vector v_k = Q6_Vh_equals_Vhf(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(v_t, v_nhalf_hf)));
        HVX_Vector v_f_q = Q6_Vqf16_vsub_VhfVhf(v_t, Q6_Vhf_equals_Vh(v_k));
        HVX_Vector v_p_q = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(v_f_q, v_c3_hf), v_c2_hf);
        v_p_q = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(v_p_q, v_f_q), v_c1_hf);
        HVX_Vector v_p = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vqf16(v_p_q, v_f_q), v_c0_hf));
        HVX_Vector v_e = Q6_V_vmux_QVV(q_under, v_zero, Q6_Vh_vadd_VhVh(v_p, Q6_Vh_vasl_VhR(v_k, 10)));
        v_e = Q6_V_vmux_QVV(q_tail_hf, v_e, v_zero);
        e_vecs[nt_full] = v_e;
        HVX_VectorPair pe = Q6_Wqf32_vmpy_VhfVhf(v_e, v_one_hf);
        v_l0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_l0, Q6_V_lo_W(pe));
        v_l1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_l1, Q6_V_hi_W(pe));
    }

    /* Pass 3: normalize & write p_tiles DIRECTLY (0 vshuff, 0 qf32_to_f16!) */
    float l0 = roar_hvx_hsum_qf32(v_l0);
    float l1 = roar_hvx_hsum_qf32(v_l1);
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    uint32_t il0_u16 = (uint32_t)roar_f32_to_f16_rne(inv_l0);
    uint32_t il1_u16 = (uint32_t)roar_f32_to_f16_rne(inv_l1);
    HVX_Vector v_il_pair_hf = Q6_V_vsplat_R((int32_t)((il1_u16 << 16) | il0_u16));

    for (uint32_t kt = 0u; kt < nt; kt++) {
        ((HVX_Vector *)(void *)(p_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS))[r1_half] =
            Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(e_vecs[kt], v_il_pair_hf));
    }
}

ROAR_NOINLINE static void roar_wa_softmax_and_pack_slot(
    const roar_wa_ring_t *r, uint32_t qt, uint8_t *slot_vtcm) {
    const uint32_t nt = r->nt;
    const uint32_t t_pad = r->t_pad;
    const uint32_t t_valid = r->t_valid;
    const uint32_t nt_full = t_valid >> 5;
    const uint32_t has_tail = (nt > nt_full);
    const uint32_t tail_rem = t_valid & 31u;
    const HVX_VectorPred q_tail = Q6_Q_vsetq_R((int32_t)(tail_rem * 4u));
    const uint32_t q0 = qt * 32u;
    uint32_t q_cnt = t_valid - q0;
    if (q_cnt > 32u) q_cnt = 32u;

    const uint16_t *s_tiles = (const uint16_t *)(const void *)slot_vtcm;
    uint16_t       *p_tiles = (uint16_t       *)(void *)(slot_vtcm + r->slot_p_off);
    float          *scores  = (float          *)(void *)(slot_vtcm + r->slot_sc_off);

    const float scale_log2e = r->scale * 1.4426950408889634f;
    const float sc_lo = 0.001953125f; /* 2^-9 */
    const float sc_hi_raw = 4096.0f / (float)(r->nd * 32u);
    const float sc_hi = (sc_hi_raw > 64.0f) ? 64.0f : sc_hi_raw;
    const int use_uni = r->use_uniform_sk;
    const float sk_head_val = r->sk_head;
    const HVX_Vector v_sk_uni = roar_hvx_vsplat_f32(sk_head_val);
    const HVX_Vector v_zero     = Q6_V_vzero();
    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_ninf     = roar_hvx_vsplat_f32(-1.0e30f);
    const HVX_Vector v_ninf_key = Q6_V_vxor_VV(v_ninf, Q6_V_vand_VV(Q6_Vw_vasr_VwR(v_ninf, 31), v_abs_mask));
    const float *sk_ptr = g_wa_sk;

    for (uint32_t r1_half = 0u; r1_half < 16u; r1_half++) {
        uint32_t lm0 = r1_half * 2u;
        uint32_t lm1 = lm0 + 1u;
        if (lm0 >= q_cnt) {
            for (uint32_t kt = 0u; kt < nt; kt++) {
                ((HVX_Vector *)(void *)(p_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS))[r1_half] = v_zero;
            }
            continue;
        }

        if (use_uni && lm1 < q_cnt && nt <= 48u) {
            float sc0 = g_wa_sq[q0 + lm0] * sk_head_val * scale_log2e;
            float sc1 = g_wa_sq[q0 + lm1] * sk_head_val * scale_log2e;
            if (sc0 >= sc_lo && sc0 <= sc_hi && sc1 >= sc_lo && sc1 <= sc_hi) {
                roar_wa_softmax_hf_pair(s_tiles, p_tiles, r1_half, nt, nt_full, has_tail, tail_rem, sc0, sc1);
                continue;
            }
        }

        float *s0 = scores + (size_t)lm0 * t_pad;
        HVX_Vector v_sm0 = roar_hvx_vsplat_f32(g_wa_sq[q0 + lm0] * scale_log2e);

        if (lm1 < q_cnt) {
            /* Fast 2-row FP32 fallback (only hit if sc outside safe FP16 range or !use_uni) */
            float *s1 = scores + (size_t)lm1 * t_pad;
            HVX_Vector v_sm1 = roar_hvx_vsplat_f32(g_wa_sq[q0 + lm1] * scale_log2e);
            HVX_Vector vmax0 = v_ninf_key;
            HVX_Vector vmax1 = v_ninf_key;

            /* Pass 1: dequant HMX FP16 scores directly to qf32, scale by log2(e), store & track row max */
            for (uint32_t kt = 0u; kt < nt_full; kt++) {
                uint32_t k_base = kt * 32u;
                const HVX_Vector *ov = (const HVX_Vector *)(const void *)(s_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS);
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(ov[r1_half]);
                HVX_Vector v_sk = use_uni ? v_sk_uni : *(const HVX_Vector *)(const void *)(sk_ptr + k_base);
                HVX_Vector row0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(
                    Q6_V_lo_W(p_qf), Q6_Vqf32_vmpy_VsfVsf(v_sk, v_sm0)));
                HVX_Vector row1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(
                    Q6_V_hi_W(p_qf), Q6_Vqf32_vmpy_VsfVsf(v_sk, v_sm1)));
                *((HVX_Vector *)(void *)(s0 + k_base)) = row0;
                *((HVX_Vector *)(void *)(s1 + k_base)) = row1;
                vmax0 = Q6_Vw_vmax_VwVw(vmax0, Q6_V_vxor_VV(row0, Q6_V_vand_VV(Q6_Vw_vasr_VwR(row0, 31), v_abs_mask)));
                vmax1 = Q6_Vw_vmax_VwVw(vmax1, Q6_V_vxor_VV(row1, Q6_V_vand_VV(Q6_Vw_vasr_VwR(row1, 31), v_abs_mask)));
            }
            if (has_tail) {
                uint32_t k_base = nt_full * 32u;
                const HVX_Vector *ov = (const HVX_Vector *)(const void *)(s_tiles + (size_t)nt_full * ROAR_HMX_TILE_ELMS);
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(ov[r1_half]);
                HVX_Vector v_sk = use_uni ? v_sk_uni : *(const HVX_Vector *)(const void *)(sk_ptr + k_base);
                HVX_Vector row0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(
                    Q6_V_lo_W(p_qf), Q6_Vqf32_vmpy_VsfVsf(v_sk, v_sm0)));
                HVX_Vector row1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(
                    Q6_V_hi_W(p_qf), Q6_Vqf32_vmpy_VsfVsf(v_sk, v_sm1)));
                row0 = Q6_V_vmux_QVV(q_tail, row0, v_ninf);
                row1 = Q6_V_vmux_QVV(q_tail, row1, v_ninf);
                *((HVX_Vector *)(void *)(s0 + k_base)) = row0;
                *((HVX_Vector *)(void *)(s1 + k_base)) = row1;
                vmax0 = Q6_Vw_vmax_VwVw(vmax0, Q6_V_vxor_VV(row0, Q6_V_vand_VV(Q6_Vw_vasr_VwR(row0, 31), v_abs_mask)));
                vmax1 = Q6_Vw_vmax_VwVw(vmax1, Q6_V_vxor_VV(row1, Q6_V_vand_VV(Q6_Vw_vasr_VwR(row1, 31), v_abs_mask)));
            }

            HVX_Vector v_m0 = roar_hvx_vsplat_f32(roar_wa_hmax_key_f32(vmax0));
            HVX_Vector v_m1 = roar_hvx_vsplat_f32(roar_wa_hmax_key_f32(vmax1));
            HVX_Vector v_l0 = v_zero, v_l1 = v_zero;

            /* Pass 2: interleaved 2-row 2^(t - max) & sum (branchless loop0, ~2x fewer pkts!) */
            for (uint32_t kt = 0u; kt < nt_full; kt++) {
                uint32_t k_base = kt * 32u;
                HVX_Vector x0 = *(const HVX_Vector *)(const void *)(s0 + k_base);
                HVX_Vector x1 = *(const HVX_Vector *)(const void *)(s1 + k_base);
                HVX_Vector d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(x0, v_m0));
                HVX_Vector d1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(x1, v_m1));
                HVX_Vector e0, e1;
                roar_wa_exp2f_le0_sf_pair(d0, d1, &e0, &e1);
                *((HVX_Vector *)(void *)(s0 + k_base)) = e0;
                *((HVX_Vector *)(void *)(s1 + k_base)) = e1;
                v_l0 = Q6_Vqf32_vadd_Vqf32Vsf(v_l0, e0);
                v_l1 = Q6_Vqf32_vadd_Vqf32Vsf(v_l1, e1);
            }
            if (has_tail) {
                uint32_t k_base = nt_full * 32u;
                HVX_Vector x0 = *(const HVX_Vector *)(const void *)(s0 + k_base);
                HVX_Vector x1 = *(const HVX_Vector *)(const void *)(s1 + k_base);
                HVX_Vector d0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(x0, v_m0));
                HVX_Vector d1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(x1, v_m1));
                HVX_Vector e0, e1;
                roar_wa_exp2f_le0_sf_pair(d0, d1, &e0, &e1);
                e0 = Q6_V_vmux_QVV(q_tail, e0, v_zero);
                e1 = Q6_V_vmux_QVV(q_tail, e1, v_zero);
                *((HVX_Vector *)(void *)(s0 + k_base)) = e0;
                *((HVX_Vector *)(void *)(s1 + k_base)) = e1;
                v_l0 = Q6_Vqf32_vadd_Vqf32Vsf(v_l0, e0);
                v_l1 = Q6_Vqf32_vadd_Vqf32Vsf(v_l1, e1);
            }

            float l0 = roar_hvx_hsum_qf32(v_l0);
            float l1 = roar_hvx_hsum_qf32(v_l1);
            HVX_Vector v_il0 = roar_hvx_vsplat_f32((l0 > 0.0f) ? (1.0f / l0) : 0.0f);
            HVX_Vector v_il1 = roar_hvx_vsplat_f32((l1 > 0.0f) ? (1.0f / l1) : 0.0f);

            /* Pass 3: normalize & interleave into HMX P tiles */
            uint32_t kt = 0u;
            for (; kt + 1u < nt; kt += 2u) {
                uint32_t dc = kt * 32u;
                HVX_Vector v0_hf = roar_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(s0 + dc +  0u), v_il0),
                    Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(s0 + dc + 32u), v_il0));
                HVX_Vector v1_hf = roar_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(s1 + dc +  0u), v_il1),
                    Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(s1 + dc + 32u), v_il1));
                HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
                ((HVX_Vector *)(void *)(p_tiles + (size_t)(kt + 0u) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
                ((HVX_Vector *)(void *)(p_tiles + (size_t)(kt + 1u) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_hi_W(vp);
            }
            if (kt < nt) {
                uint32_t dc = kt * 32u;
                HVX_Vector v0_hf = roar_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(s0 + dc), v_il0), v_zero);
                HVX_Vector v1_hf = roar_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(s1 + dc), v_il1), v_zero);
                HVX_VectorPair vp = Q6_W_vshuff_VVR(v1_hf, v0_hf, -2);
                ((HVX_Vector *)(void *)(p_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
            }
        } else {
            /* Rare odd last row tail (only hit when t_valid is odd) */
            HVX_Vector vmax0 = v_ninf_key;
            for (uint32_t kt = 0u; kt < nt_full; kt++) {
                uint32_t k_base = kt * 32u;
                const HVX_Vector *ov = (const HVX_Vector *)(const void *)(s_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS);
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(ov[r1_half]);
                HVX_Vector v_sk = use_uni ? v_sk_uni : *(const HVX_Vector *)(const void *)(sk_ptr + k_base);
                HVX_Vector row0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(
                    Q6_V_lo_W(p_qf), Q6_Vqf32_vmpy_VsfVsf(v_sk, v_sm0)));
                *((HVX_Vector *)(void *)(s0 + k_base)) = row0;
                vmax0 = Q6_Vw_vmax_VwVw(vmax0, Q6_V_vxor_VV(row0, Q6_V_vand_VV(Q6_Vw_vasr_VwR(row0, 31), v_abs_mask)));
            }
            if (has_tail) {
                uint32_t k_base = nt_full * 32u;
                const HVX_Vector *ov = (const HVX_Vector *)(const void *)(s_tiles + (size_t)nt_full * ROAR_HMX_TILE_ELMS);
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(ov[r1_half]);
                HVX_Vector v_sk = use_uni ? v_sk_uni : *(const HVX_Vector *)(const void *)(sk_ptr + k_base);
                HVX_Vector row0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(
                    Q6_V_lo_W(p_qf), Q6_Vqf32_vmpy_VsfVsf(v_sk, v_sm0)));
                row0 = Q6_V_vmux_QVV(q_tail, row0, v_ninf);
                *((HVX_Vector *)(void *)(s0 + k_base)) = row0;
                vmax0 = Q6_Vw_vmax_VwVw(vmax0, Q6_V_vxor_VV(row0, Q6_V_vand_VV(Q6_Vw_vasr_VwR(row0, 31), v_abs_mask)));
            }

            HVX_Vector v_m0 = roar_hvx_vsplat_f32(roar_wa_hmax_key_f32(vmax0));
            HVX_Vector v_l0 = v_zero;
            for (uint32_t kt = 0u; kt < nt_full; kt++) {
                uint32_t k_base = kt * 32u;
                HVX_Vector x0 = *(const HVX_Vector *)(const void *)(s0 + k_base);
                HVX_Vector e0 = roar_wa_exp2f_le0_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(x0, v_m0)));
                *((HVX_Vector *)(void *)(s0 + k_base)) = e0;
                v_l0 = Q6_Vqf32_vadd_Vqf32Vsf(v_l0, e0);
            }
            if (has_tail) {
                uint32_t k_base = nt_full * 32u;
                HVX_Vector x0 = *(const HVX_Vector *)(const void *)(s0 + k_base);
                HVX_Vector e0 = Q6_V_vmux_QVV(
                    q_tail, roar_wa_exp2f_le0_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(x0, v_m0))), v_zero);
                *((HVX_Vector *)(void *)(s0 + k_base)) = e0;
                v_l0 = Q6_Vqf32_vadd_Vqf32Vsf(v_l0, e0);
            }

            float l0 = roar_hvx_hsum_qf32(v_l0);
            HVX_Vector v_il0 = roar_hvx_vsplat_f32((l0 > 0.0f) ? (1.0f / l0) : 0.0f);
            uint32_t kt = 0u;
            for (; kt + 1u < nt; kt += 2u) {
                uint32_t dc = kt * 32u;
                HVX_Vector v0_hf = roar_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(s0 + dc +  0u), v_il0),
                    Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(s0 + dc + 32u), v_il0));
                HVX_VectorPair vp = Q6_W_vshuff_VVR(v_zero, v0_hf, -2);
                ((HVX_Vector *)(void *)(p_tiles + (size_t)(kt + 0u) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
                ((HVX_Vector *)(void *)(p_tiles + (size_t)(kt + 1u) * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_hi_W(vp);
            }
            if (kt < nt) {
                uint32_t dc = kt * 32u;
                HVX_Vector v0_hf = roar_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(s0 + dc), v_il0), v_zero);
                HVX_VectorPair vp = Q6_W_vshuff_VVR(v_zero, v0_hf, -2);
                ((HVX_Vector *)(void *)(p_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS))[r1_half] = Q6_V_lo_W(vp);
            }
        }
    }
}

ROAR_NOINLINE static void roar_wa_unpack_o_slot(
    const roar_wa_ring_t *r, uint32_t qt, const uint8_t *slot_vtcm) {
    if (r->direct_hmx) {
        const uint16_t *o_tiles = (const uint16_t *)(const void *)(slot_vtcm + r->slot_o_off);
        uint16_t *dst_base = r->o_hmx + ((size_t)qt * r->n_tiles_d + r->h_idx * r->nd) * ROAR_HMX_TILE_ELMS;
        const HVX_Vector *src = (const HVX_Vector *)(const void *)o_tiles;
        HVX_Vector *dst = (HVX_Vector *)(void *)dst_base;
        uint32_t n_vecs = r->nd * 16u;
        for (uint32_t i = 0u; i < n_vecs; i++) {
            dst[i] = src[i];
        }
        return;
    }
    uint32_t q0 = qt * 32u;
    uint32_t q_cnt = r->t_valid - q0;
    if (q_cnt > 32u) q_cnt = 32u;
    uint32_t q_full = q_cnt & ~1u;
    const uint16_t *o_tiles = (const uint16_t *)(const void *)(slot_vtcm + r->slot_o_off);
    uint32_t D = r->stride_d;
    uint32_t hoff = r->hoff;
    const HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t dt = 0u; dt < r->nd; dt++) {
        const HVX_Vector *ov = (const HVX_Vector *)(const void *)(o_tiles + (size_t)dt * ROAR_HMX_TILE_ELMS);
        uint32_t d_base = dt * 32u;
        HVX_Vector v_sv = *(const HVX_UVector *)(const void *)(g_wa_sv_all + hoff + d_base);
        HVX_Vector v_sv_qf = Q6_Vqf32_vadd_VsfVsf(v_sv, v_zero);
        float *or0 = r->out + (size_t)q0 * D + hoff + d_base;
        for (uint32_t lm = 0u; lm < q_full; lm += 2u) {
            HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(ov[lm >> 1]);
            *((HVX_UVector *)(void *)or0) = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p_qf), v_sv_qf));
            *((HVX_UVector *)(void *)(or0 + D)) = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(p_qf), v_sv_qf));
            or0 += 2u * D;
        }
        if (q_cnt & 1u) {
            HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(ov[q_full >> 1]);
            *((HVX_UVector *)(void *)or0) = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(p_qf), v_sv_qf));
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
        roar_w_hmx_load_bias(r->bias_tile);
        for (uint32_t qt = 0u; qt < nt; qt++) {
            const uint16_t *qt_ptr = r->q_tiles + (size_t)qt * nd * ROAR_HMX_TILE_ELMS;
            for (uint32_t kt = 0u; kt < nt; kt++) {
                roar_w_hmx_matmul_f16_nobias_nowait(
                    qt_ptr,
                    r->k_tiles + (size_t)kt * nd_al * ROAR_HMX_TILE_ELMS,
                    s_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS, nd);
            }
            roar_hmx_wait_tile(s_tiles + (size_t)(nt - 1u) * ROAR_HMX_TILE_ELMS);
            roar_wa_softmax_and_pack_slot(r, qt, sv);
            for (uint32_t dt = 0u; dt < nd; dt++) {
                roar_w_hmx_matmul_f16_nobias_nowait(
                    p_tiles,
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
        roar_w_hmx_load_bias(r->bias_tile);
        while (__atomic_load_n(&r->q_done_count, __ATOMIC_ACQUIRE) < nt) {
            /* Priority 1: batch ALL currently-P_READY O = P @ V slots (up to 4) with ONE syncht! */
            uint32_t p_slots[4];
            uint32_t np = 0u;
            for (uint32_t s = 0u; s < n_slots && np < 4u; s++) {
                if (__atomic_load_n(&r->slots[s].state, __ATOMIC_ACQUIRE) == ROAR_WA_SLOT_P_READY) {
                    p_slots[np++] = s;
                }
            }
            if (np > 0u) {
                uint16_t *last_o = NULL;
                for (uint32_t i = 0u; i < np; i++) {
                    uint8_t *sv = r->slots_base + (size_t)p_slots[i] * r->slot_stride;
                    uint16_t *p_tiles = (uint16_t *)(void *)(sv + r->slot_p_off);
                    uint16_t *o_tiles = (uint16_t *)(void *)(sv + r->slot_o_off);
                    for (uint32_t dt = 0u; dt < nd; dt++) {
                        roar_w_hmx_matmul_f16_nobias_nowait(
                            p_tiles,
                            r->v_tiles + (size_t)dt * nt * ROAR_HMX_TILE_ELMS,
                            o_tiles + (size_t)dt * ROAR_HMX_TILE_ELMS, nt);
                    }
                    last_o = o_tiles + (size_t)(nd - 1u) * ROAR_HMX_TILE_ELMS;
                }
                roar_hmx_wait_tile(last_o);
                for (uint32_t i = 0u; i < np; i++) {
                    __atomic_store_n(&r->slots[p_slots[i]].state, ROAR_WA_SLOT_O_READY, __ATOMIC_RELEASE);
                }
                continue;
            }

            /* Priority 2: grab up to 2 FREE slots and launch S = Q[qt] @ K^T back-to-back with ONE syncht! */
            if (next_qt < nt) {
                uint32_t f_slots[2];
                uint32_t f_qts[2];
                uint32_t nf = 0u;
                for (uint32_t s = 0u; s < n_slots && nf < 2u && next_qt < nt; s++) {
                    if (__atomic_load_n(&r->slots[s].state, __ATOMIC_ACQUIRE) == ROAR_WA_SLOT_FREE) {
                        f_slots[nf] = s;
                        f_qts[nf] = next_qt++;
                        nf++;
                    }
                }
                if (nf > 0u) {
                    uint16_t *last_s = NULL;
                    for (uint32_t i = 0u; i < nf; i++) {
                        uint8_t *sv = r->slots_base + (size_t)f_slots[i] * r->slot_stride;
                        uint16_t *s_tiles = (uint16_t *)(void *)sv;
                        const uint16_t *qt_ptr = r->q_tiles + (size_t)f_qts[i] * nd * ROAR_HMX_TILE_ELMS;
                        for (uint32_t kt = 0u; kt < nt; kt++) {
                            roar_w_hmx_matmul_f16_nobias_nowait(
                                qt_ptr,
                                r->k_tiles + (size_t)kt * nd_al * ROAR_HMX_TILE_ELMS,
                                s_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS, nd);
                        }
                        last_s = s_tiles + (size_t)(nt - 1u) * ROAR_HMX_TILE_ELMS;
                    }
                    roar_hmx_wait_tile(last_s);
                    for (uint32_t i = 0u; i < nf; i++) {
                        r->slots[f_slots[i]].qt = f_qts[i];
                        __atomic_store_n(&r->slots[f_slots[i]].state, ROAR_WA_SLOT_S_READY, __ATOMIC_RELEASE);
                    }
                    continue;
                }
            }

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
    if (D > ROAR_WA_MAX_D) return 0;
    float scale = 1.0f / roar_sqrtf((float)head_dim);
    uint32_t n_thr = g_ctx.n_threads;
    if (n_thr == 0u) n_thr = 1u;
    if (n_thr > ROAR_MAX_WORKERS) n_thr = ROAR_MAX_WORKERS;

    /* Parallelize V column-max + K per-head uniform max scan across ALL heads ONCE (0 extra barriers!). */
    int use_uni = (n_heads <= ROAR_WA_MAX_HEADS) ? 1 : 0;
    roar_wa_vscale_job_t vj = { k, v, D, t_valid, n_heads, head_dim, nd };
    roar_parallel_for(n_heads * (nd + (uint32_t)use_uni), roar_wa_vscale_worker, &vj);

    for (uint32_t h = 0u; h < n_heads; h++) {
        uint32_t hoff = h * head_dim;

        roar_wa_pack_head_job_t pj = {
            q, k, v, D, hoff, t_valid, head_dim, nt, nd_al,
            use_uni, use_uni ? g_wa_inv_sk_head[h] : 1.0f,
            q_tiles, k_tiles, v_tiles
        };
        roar_parallel_for(nt, roar_wa_pack_qkv_tile_worker, &pj);

        roar_wa_ring_t *r = &g_wa_ring;
        for (uint32_t s = 0u; s < n_slots; s++) {
            r->slots[s].state = ROAR_WA_SLOT_FREE;
            r->slots[s].qt = 0u;
        }
        r->q_done_count   = 0u;
        r->n_slots        = n_slots;
        r->nt             = nt;
        r->nd             = nd;
        r->nd_al          = nd_al;
        r->t_valid        = t_valid;
        r->t_pad          = t_pad;
        r->stride_d       = D;
        r->hoff           = hoff;
        r->scale          = scale;
        r->sk_head        = use_uni ? g_wa_sk_head[h] : 1.0f;
        r->use_uniform_sk = use_uni;
        r->direct_hmx     = 0;
        r->h_idx          = h;
        r->n_tiles_d      = D >> 5;
        r->bias_tile      = bias_tile;
        r->q_tiles      = q_tiles;
        r->k_tiles      = k_tiles;
        r->v_tiles      = v_tiles;
        r->slots_base   = slots_base;
        r->slot_stride  = (uint32_t)slot_b;
        r->slot_p_off   = (uint32_t)s_b;
        r->slot_o_off   = (uint32_t)(s_b + p_b);
        r->slot_sc_off  = (uint32_t)(s_b + p_b + o_b);
        r->out          = out;
        r->o_hmx        = NULL;
        roar_parallel_for(n_thr, roar_wa_head_ring_worker, r);
    }
    return 1;
}

/* ============================================================================
 * Direct-HMX-Tile Whisper Q/K/V -> Attention -> O -> attn_out Fast Path
 *  - Q written by W_q@X directly as [nh, nm, nd, 16] HVX_Vector (pre-scaled by 1/sqrt(hd)).
 *  - K, V written by W_k@X, W_v@X directly as [nh, nd, nm, 16] HVX_Vector (pre-scaled by 0.25).
 *  - ZERO roar_wa_vscale_worker, ZERO FP32->FP16 conversion on Q/V/O, ZERO 5 KiB stride!
 *  - O written by P@V directly as [nm, n_tiles_d, 16] HVX_Vector (attn_out activation layout!).
 *  - attn_out copies O straight into VTCM (scale=4.0), writes strip-contiguous s.enc_proj,
 *    then runs 1 sequential residual add into s.enc_x.
 * ============================================================================ */

static int roar_whisper_direct_attn_can_fit(
    uint32_t t_enc, uint32_t nh, uint32_t hd, uint32_t d, uint32_t enc_max_pos) {
    if (!roar_hmx_is_ready() || !roar_hmx_attn_enabled()) return 0;
    if (t_enc < 4u || t_enc > ROAR_W_HMX_MAX_BATCH || t_enc > ROAR_WA_MAX_T) return 0;
    if ((hd & 31u) != 0u || hd < 32u || hd > ROAR_ATTN_MAX_HD) return 0;
    if ((d & 31u) != 0u || d != nh * hd || d > ROAR_WA_MAX_D || d > 1280u) return 0;
    if (nh > ROAR_WA_MAX_HEADS) return 0;
    uint32_t nm = (t_enc + 31u) >> 5;
    if ((uint64_t)nm * 32u * 2u > (uint64_t)enc_max_pos * 4u) return 0;

    uint32_t k_chunk = 0u, n_slots = 0u, nw = 0u, no = 0u, mtc = 0u;
    if (!roar_whisper_plan_ring_cap(nm, d, 1280u, &k_chunk, &n_slots)) return 0;
    if (k_chunk < d && !roar_whisper_plan_split_ring(nm, d, &nw, &no, &mtc)) return 0;

    uint32_t nd = hd >> 5;
    uint32_t nd_al = (nd + 1u) & ~1u;
    uint32_t t_pad = nm * 32u;
    uint64_t qv_b   = (uint64_t)ROAR_ALIGN_UP((uint64_t)nm * nd * ROAR_HMX_TILE_BYTES, 4096u);
    uint64_t k_b    = (uint64_t)ROAR_ALIGN_UP((uint64_t)nm * nd_al * ROAR_HMX_TILE_BYTES, 4096u);
    uint64_t s_b    = (uint64_t)ROAR_ALIGN_UP((uint64_t)nm * ROAR_HMX_TILE_BYTES, 4096u);
    uint64_t o_b    = (uint64_t)ROAR_ALIGN_UP((uint64_t)nd * ROAR_HMX_TILE_BYTES, 4096u);
    int need_sc_buf = ((t_enc & 1u) != 0u) || (nm > 48u);
    uint64_t sc_b   = need_sc_buf
        ? (uint64_t)ROAR_ALIGN_UP((uint64_t)32u * t_pad * sizeof(float), 4096u)
        : 0u;
    uint64_t avail  = (uint64_t)(VTCM_HMX_POOL_BYTES - ROAR_HMX_BIAS_BYTES);
    if (2u * qv_b + k_b + (2u * s_b + o_b + sc_b) > avail) return 0;
    return 1;
}

static ROAR_NOINLINE int roar_whisper_qkv_direct_f16_hmx(
    const RoarWhisperModelDesc     *m,
    const RoarWhisperEncLayerDesc  *b,
    const roar_whisper_session_ptrs_t *s,
    uint32_t                        t_enc,
    uint32_t                        d,
    uint32_t                        hd,
    int                             act_scales_ready) {
    if (b->attn_q_w.dtype != ROAR_DTYPE_Q8_0 ||
        b->attn_k_w.dtype != ROAR_DTYPE_Q8_0 ||
        b->attn_v_w.dtype != ROAR_DTYPE_Q8_0) {
        return 0;
    }
    uint8_t *pool = roar_vtcm_ptr(VTCM_HMX_POOL_OFF);
    if (!pool || roar_vtcm_bytes() < VTCM_HMX_POOL_OFF + VTCM_HMX_POOL_BYTES) return 0;
    void *bias_tile = pool;
    roar_whisper_ensure_f16_bias(bias_tile);
    uint8_t *arena = pool + ROAR_HMX_BIAS_BYTES;

    uint32_t nm = (t_enc + 31u) >> 5;
    uint32_t nd = hd >> 5;
    uint32_t k_chunk = 0u, n_slots = 0u;
    uint32_t is_split = 0u, n_wgt_slots = 0u, n_out_slots = 0u, out_mt_chunk = 0u;
    if (!roar_whisper_plan_ring_cap(nm, d, 1280u, &k_chunk, &n_slots)) return 0;
    if (k_chunk < d) {
        if (!roar_whisper_plan_split_ring(nm, d, &n_wgt_slots, &n_out_slots, &out_mt_chunk)) return 0;
        k_chunk = (d + 31u) & ~31u;
        is_split = 1u;
    }

    if (!act_scales_ready) {
        roar_w_compute_f32_scales(s->enc_h, t_enc, d, d, g_w_act_sa, g_w_act_inv_sa);
    }
    uint32_t nk = d >> 5;
    uint32_t nk_max = k_chunk >> 5;
    uint32_t act_bytes = (nm * nk_max * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
    uint16_t *act_base = (uint16_t *)(void *)arena;
    uint8_t *ring_base = arena + act_bytes;

    roar_w_pack_act_job_t pj = { s->enc_h, t_enc, d, d, 0u, nk, act_base, g_w_act_inv_sa };
    roar_parallel_for(nm * 16u, roar_w_pack_act_worker, &pj);

    float q_pre = 1.0f / roar_sqrtf((float)hd);
    const float kv_pre = 0.25f;

    if (!roar_whisper_q8_ring_run_prepacked_act_ex(
            m->slab_va, m->n_slabs, &b->attn_q_w, 0u, d, 0u, d, 0u, d,
            n_slots, is_split, n_wgt_slots, n_out_slots, out_mt_chunk,
            0, ROAR_W_APPLY_GELU_NONE, ROAR_W_DST_HMX_Q, (uint16_t *)(void *)s->enc_q, nd, q_pre,
            act_base, ring_base, bias_tile, roar_whisper_vec_ptr(m, &b->attn_q_b),
            t_enc, nm, d, 0, NULL)) {
        return 0;
    }
    if (!roar_whisper_q8_ring_run_prepacked_act_ex(
            m->slab_va, m->n_slabs, &b->attn_k_w, 0u, d, 0u, d, 0u, d,
            n_slots, is_split, n_wgt_slots, n_out_slots, out_mt_chunk,
            0, ROAR_W_APPLY_GELU_NONE, ROAR_W_DST_HMX_KV, (uint16_t *)(void *)s->enc_k, nd, kv_pre,
            act_base, ring_base, bias_tile, NULL,
            t_enc, nm, d, 0, NULL)) {
        return 0;
    }
    if (!roar_whisper_q8_ring_run_prepacked_act_ex(
            m->slab_va, m->n_slabs, &b->attn_v_w, 0u, d, 0u, d, 0u, d,
            n_slots, is_split, n_wgt_slots, n_out_slots, out_mt_chunk,
            0, ROAR_W_APPLY_GELU_NONE, ROAR_W_DST_HMX_KV, (uint16_t *)(void *)s->enc_v, nd, kv_pre,
            act_base, ring_base, bias_tile, roar_whisper_vec_ptr(m, &b->attn_v_b),
            t_enc, nm, d, 0, NULL)) {
        return 0;
    }
    return 1;
}

typedef struct {
    const uint16_t *q_hmx_h;
    const uint16_t *k_hmx_h;
    const uint16_t *v_hmx_h;
    uint32_t        t_valid;
    uint32_t        nd;
    uint32_t        nd_al;
    uint32_t        nt;
    uint16_t       *q_tiles;
    uint16_t       *k_tiles;
    uint16_t       *v_tiles;
} roar_wa_pack_direct_job_t;

/* Transpose K block [32, hd] directly from [nd, nt, 16] HMX output tiles into
 * HMX weight tile layout [nd_al] via vdeal + vshuff(-64) + vscatter (0 math, 0 scales!). */
ROAR_NOINLINE static void roar_wa_pack_k_tile_direct_f16(
    const uint16_t *k_hmx_h,
    uint32_t        nt,
    uint32_t        nd,
    uint32_t        kt,
    uint32_t        t_valid,
    uint16_t       *k_tiles_kt) {
    uint32_t k0 = kt * 32u;
    if (k0 + 32u > t_valid) {
        roar_hmx_zero_tiles(k_tiles_kt, (size_t)nd * ROAR_HMX_TILE_BYTES);
    }
    uint32_t valid_rows = (k0 < t_valid) ? (t_valid - k0) : 0u;
    if (valid_rows > 32u) valid_rows = 32u;
    if (valid_rows == 0u) return;

    const HVX_Vector     v_scat_base = *(const HVX_Vector *)(const void *)roar_hmx_scat_offsets;
    const HVX_VectorPred q_mask64    = Q6_Q_vsetq_R(64);
    uint32_t n_pairs = (valid_rows + 1u) >> 1;

    uint32_t dt = 0u;
    for (; dt + 1u < nd; dt += 2u) {
        const HVX_Vector *kv0 = (const HVX_Vector *)(const void *)(
            k_hmx_h + ((size_t)(dt + 0u) * nt + kt) * ROAR_HMX_TILE_ELMS);
        const HVX_Vector *kv1 = (const HVX_Vector *)(const void *)(
            k_hmx_h + ((size_t)(dt + 1u) * nt + kt) * ROAR_HMX_TILE_ELMS);
        uint16_t *pair_dst = k_tiles_kt + (size_t)dt * ROAR_HMX_TILE_ELMS;
        if (valid_rows == 32u) {
            for (uint32_t p = 0u; p < 16u; p++) {
                uint32_t ln0 = p * 2u;
                HVX_Vector d0 = Q6_Vh_vdeal_Vh(kv0[p]);
                HVX_Vector d1 = Q6_Vh_vdeal_Vh(kv1[p]);
                HVX_VectorPair rp = Q6_W_vshuff_VVR(d1, d0, -64);
                HVX_Vector v_off0 = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t)(ln0 * 4u)));
                HVX_Vector v_off1 = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t)((ln0 + 1u) * 4u)));
                Q6_vscatter_RMVwV((uintptr_t)pair_dst, 2u * ROAR_HMX_TILE_BYTES - 1u, v_off0, Q6_V_lo_W(rp));
                Q6_vscatter_RMVwV((uintptr_t)pair_dst, 2u * ROAR_HMX_TILE_BYTES - 1u, v_off1, Q6_V_hi_W(rp));
            }
        } else {
            for (uint32_t p = 0u; p < n_pairs; p++) {
                uint32_t ln0 = p * 2u;
                HVX_Vector d0 = Q6_Vh_vdeal_Vh(kv0[p]);
                HVX_Vector d1 = Q6_Vh_vdeal_Vh(kv1[p]);
                HVX_VectorPair rp = Q6_W_vshuff_VVR(d1, d0, -64);
                HVX_Vector v_off0 = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t)(ln0 * 4u)));
                Q6_vscatter_RMVwV((uintptr_t)pair_dst, 2u * ROAR_HMX_TILE_BYTES - 1u, v_off0, Q6_V_lo_W(rp));
                if (ln0 + 1u < valid_rows) {
                    HVX_Vector v_off1 = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t)((ln0 + 1u) * 4u)));
                    Q6_vscatter_RMVwV((uintptr_t)pair_dst, 2u * ROAR_HMX_TILE_BYTES - 1u, v_off1, Q6_V_hi_W(rp));
                }
            }
        }
    }
    if (dt < nd) {
        const HVX_Vector *kv0 = (const HVX_Vector *)(const void *)(
            k_hmx_h + ((size_t)dt * nt + kt) * ROAR_HMX_TILE_ELMS);
        uint16_t *tile_dst = k_tiles_kt + (size_t)dt * ROAR_HMX_TILE_ELMS;
        for (uint32_t p = 0u; p < n_pairs; p++) {
            uint32_t ln0 = p * 2u;
            HVX_Vector d0 = Q6_Vh_vdeal_Vh(kv0[p]);
            HVX_Vector v_off0 = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t)(ln0 * 4u)));
            Q6_vscatter_QRMVwV(q_mask64, (uintptr_t)tile_dst, ROAR_HMX_TILE_BYTES - 1u, v_off0, d0);
            if (ln0 + 1u < valid_rows) {
                HVX_Vector v_off1 = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t)((ln0 + 1u) * 4u)));
                Q6_vscatter_QRMVwV(q_mask64, (uintptr_t)tile_dst, ROAR_HMX_TILE_BYTES - 1u, v_off1, Q6_V_vror_VR(d0, 64));
            }
        }
    }
    roar_hmx_scatter_sync(k_tiles_kt);
}

ROAR_NOINLINE static void roar_wa_pack_direct_tile_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_wa_pack_direct_job_t *j = (const roar_wa_pack_direct_job_t *)arg;
    const uint32_t nd = j->nd;
    const uint32_t nd_al = j->nd_al;
    const uint32_t nt = j->nt;

    for (uint32_t kt = start; kt < end; kt++) {
#if defined(__hexagon__)
        if (kt + 2u < end) {
            uint32_t pf_kt = kt + 2u;
            roar_l2fetch_1d(j->q_hmx_h + (size_t)pf_kt * nd * ROAR_HMX_TILE_ELMS,
                            nd * ROAR_HMX_TILE_BYTES);
            for (uint32_t dt = 0u; dt < nd; dt++) {
                size_t pf_off = ((size_t)dt * nt + pf_kt) * ROAR_HMX_TILE_ELMS;
                roar_l2fetch_1d(j->v_hmx_h + pf_off, ROAR_HMX_TILE_BYTES);
                roar_l2fetch_1d(j->k_hmx_h + pf_off, ROAR_HMX_TILE_BYTES);
            }
        }
#endif
        /* Copy Q[h][kt][0..nd-1] sequentially (0 math!) */
        const HVX_Vector *qs = (const HVX_Vector *)(const void *)(
            j->q_hmx_h + (size_t)kt * nd * ROAR_HMX_TILE_ELMS);
        HVX_Vector *qd = (HVX_Vector *)(void *)(
            j->q_tiles + (size_t)kt * nd * ROAR_HMX_TILE_ELMS);
        uint32_t qv = nd * 16u;
        for (uint32_t i = 0u; i < qv; i++) qd[i] = qs[i];

        /* Copy V[h][dt][kt] sequentially (0 math!) */
        for (uint32_t dt = 0u; dt < nd; dt++) {
            size_t off = ((size_t)dt * nt + kt) * ROAR_HMX_TILE_ELMS;
            const HVX_Vector *vs = (const HVX_Vector *)(const void *)(j->v_hmx_h + off);
            HVX_Vector *vd = (HVX_Vector *)(void *)(j->v_tiles + off);
            for (uint32_t i = 0u; i < 16u; i++) vd[i] = vs[i];
        }

        /* Pack K[h][dt][kt] -> HMX weight tiles via vdeal + vshuff(-64) + vscatter */
        roar_wa_pack_k_tile_direct_f16(
            j->k_hmx_h, nt, nd, kt, j->t_valid,
            j->k_tiles + (size_t)kt * nd_al * ROAR_HMX_TILE_ELMS);
    }
}

static ROAR_NOINLINE int roar_whisper_bidir_attn_hmx_direct(
    const uint16_t *q_hmx,
    const uint16_t *k_hmx,
    const uint16_t *v_hmx,
    uint32_t        t_valid,
    uint32_t        n_heads,
    uint32_t        head_dim,
    uint16_t       *o_hmx) {
    if (!roar_hmx_is_ready() || !roar_hmx_attn_enabled()) return 0;
    if (t_valid == 0u || t_valid > ROAR_WA_MAX_T) return 0;
    if ((head_dim & 31u) != 0u || head_dim < 32u || head_dim > ROAR_ATTN_MAX_HD) return 0;

    uint32_t nt = (t_valid + 31u) >> 5;
    uint32_t t_pad = nt * 32u;
    uint32_t nd = head_dim >> 5;
    uint32_t nd_al = (nd + 1u) & ~1u;
    uint32_t n_tiles_d = n_heads * nd;

    uint64_t qv_b   = (uint64_t)ROAR_ALIGN_UP((uint64_t)nt * nd * ROAR_HMX_TILE_BYTES, 4096u);
    uint64_t k_b    = (uint64_t)ROAR_ALIGN_UP((uint64_t)nt * nd_al * ROAR_HMX_TILE_BYTES, 4096u);
    uint64_t s_b    = (uint64_t)ROAR_ALIGN_UP((uint64_t)nt * ROAR_HMX_TILE_BYTES, 4096u);
    uint64_t p_b    = s_b;
    uint64_t o_b    = (uint64_t)ROAR_ALIGN_UP((uint64_t)nd * ROAR_HMX_TILE_BYTES, 4096u);
    int need_sc_buf = ((t_valid & 1u) != 0u) || (nt > 48u);
    uint64_t sc_b   = need_sc_buf
        ? (uint64_t)ROAR_ALIGN_UP((uint64_t)32u * t_pad * sizeof(float), 4096u)
        : 0u;
    uint64_t slot_b = s_b + p_b + o_b + sc_b;
    uint64_t avail  = (uint64_t)(VTCM_HMX_POOL_BYTES - ROAR_HMX_BIAS_BYTES);
    uint64_t base_b = 2u * qv_b + k_b;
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

    uint32_t n_thr = g_ctx.n_threads;
    if (n_thr == 0u) n_thr = 1u;
    if (n_thr > ROAR_MAX_WORKERS) n_thr = ROAR_MAX_WORKERS;

    /* Uniform fixed scale: Q pre-scaled by 1/sqrt(hd), K & V pre-scaled by 0.25 -> logit scale 4.0! */
    for (uint32_t i = 0u; i < t_valid; i++) {
        g_wa_sq[i] = 1.0f;
    }

    size_t head_elems = (size_t)nt * nd * ROAR_HMX_TILE_ELMS;
    for (uint32_t h = 0u; h < n_heads; h++) {
        roar_wa_pack_direct_job_t pj = {
            q_hmx + (size_t)h * head_elems,
            k_hmx + (size_t)h * head_elems,
            v_hmx + (size_t)h * head_elems,
            t_valid, nd, nd_al, nt, q_tiles, k_tiles, v_tiles
        };
        roar_parallel_for(nt, roar_wa_pack_direct_tile_worker, &pj);

        roar_wa_ring_t *r = &g_wa_ring;
        for (uint32_t s = 0u; s < n_slots; s++) {
            r->slots[s].state = ROAR_WA_SLOT_FREE;
            r->slots[s].qt = 0u;
        }
        r->q_done_count   = 0u;
        r->n_slots        = n_slots;
        r->nt             = nt;
        r->nd             = nd;
        r->nd_al          = nd_al;
        r->t_valid        = t_valid;
        r->t_pad          = t_pad;
        r->stride_d       = n_heads * head_dim;
        r->hoff           = h * head_dim;
        r->scale          = 4.0f;
        r->sk_head        = 1.0f;
        r->use_uniform_sk = 1;
        r->direct_hmx     = 1;
        r->h_idx          = h;
        r->n_tiles_d      = n_tiles_d;
        r->bias_tile      = bias_tile;
        r->q_tiles        = q_tiles;
        r->k_tiles        = k_tiles;
        r->v_tiles        = v_tiles;
        r->slots_base     = slots_base;
        r->slot_stride    = (uint32_t)slot_b;
        r->slot_p_off     = (uint32_t)s_b;
        r->slot_o_off     = (uint32_t)(s_b + p_b);
        r->slot_sc_off    = (uint32_t)(s_b + p_b + o_b);
        r->out            = NULL;
        r->o_hmx          = o_hmx;
        roar_parallel_for(n_thr, roar_wa_head_ring_worker, r);
    }
    return 1;
}

static ROAR_NOINLINE int roar_whisper_attn_out_direct_f16_hmx(
    const RoarWhisperModelDesc     *m,
    const RoarWhisperEncLayerDesc  *b,
    const roar_whisper_session_ptrs_t *s,
    uint32_t                        t_enc,
    uint32_t                        d,
    int                             skip_residual_add) {
    if (b->attn_out_w.dtype != ROAR_DTYPE_Q8_0) return 0;
    uint8_t *pool = roar_vtcm_ptr(VTCM_HMX_POOL_OFF);
    if (!pool || roar_vtcm_bytes() < VTCM_HMX_POOL_OFF + VTCM_HMX_POOL_BYTES) return 0;
    void *bias_tile = pool;
    roar_whisper_ensure_f16_bias(bias_tile);
    uint8_t *arena = pool + ROAR_HMX_BIAS_BYTES;

    uint32_t nm = (t_enc + 31u) >> 5;
    uint32_t nk = d >> 5;
    uint32_t k_chunk = 0u, n_slots = 0u;
    uint32_t is_split = 0u, n_wgt_slots = 0u, n_out_slots = 0u, out_mt_chunk = 0u;
    if (!roar_whisper_plan_ring_cap(nm, d, 1280u, &k_chunk, &n_slots)) return 0;
    if (k_chunk < d) {
        if (!roar_whisper_plan_split_ring(nm, d, &n_wgt_slots, &n_out_slots, &out_mt_chunk)) return 0;
        k_chunk = (d + 31u) & ~31u;
        is_split = 1u;
    }

    uint32_t nk_max = k_chunk >> 5;
    uint32_t act_bytes = (nm * nk_max * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
    uint16_t *act_base = (uint16_t *)(void *)arena;
    uint8_t *ring_base = arena + act_bytes;

    /* Copy o_hmx straight into VTCM act_base (0 math, 0 scale scan, uniform sa = 4.0f!) */
    roar_w_copy_tiles_job_t cj = { (const uint16_t *)(const void *)s->enc_attn, act_base };
    roar_parallel_for(nm * nk, roar_w_copy_tiles_worker, &cj);
    for (uint32_t i = 0u; i < t_enc; i++) {
        g_w_act_sa[i] = 4.0f;
    }

    if (!roar_whisper_q8_ring_run_prepacked_act_ex(
            m->slab_va, m->n_slabs, &b->attn_out_w, 0u, d, 0u, d, 0u, d,
            n_slots, is_split, n_wgt_slots, n_out_slots, out_mt_chunk,
            0, ROAR_W_APPLY_GELU_NONE, ROAR_W_DST_STRIP_F32, NULL, 0u, 1.0f,
            act_base, ring_base, bias_tile, roar_whisper_vec_ptr(m, &b->attn_out_b),
            t_enc, nm, 32u, 0, s->enc_proj)) {
        return 0;
    }
    if (!skip_residual_add) {
        roar_w_add_strip_to_row_f32(s->enc_x, s->enc_proj, t_enc, d);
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

typedef struct {
    const float *mel;
    float       *im2col;
    uint32_t     n_mels;
    uint32_t     n_mel_frames;
    uint32_t     t0;
    uint32_t     k0_in;
} roar_whisper_conv0_im2col_arg_t;

ROAR_NOINLINE static void roar_whisper_conv0_im2col_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_whisper_conv0_im2col_arg_t *a = (const roar_whisper_conv0_im2col_arg_t *)arg;
    const float *mel = a->mel;
    const uint32_t n_mels = a->n_mels;
    const uint32_t n_mel_frames = a->n_mel_frames;
    const uint32_t k0_in = a->k0_in;
    const uint32_t t0 = a->t0;

    for (uint32_t lt = start; lt < end; lt++) {
        uint32_t to = t0 + lt;
        int32_t base_t = (int32_t)to - 1;
        float *dst = a->im2col + (size_t)lt * k0_in;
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
}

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

    /* 1. conv0: parallel tiled im2col [chunk, n_mels * 3] -> conv0_out [n_mel_frames, d] */
    uint32_t k0_in = n_mels * 3u;
    int c0_sc_ready = 0;
    for (uint32_t t0 = 0u; t0 < n_mel_frames; t0 += ROAR_WHISPER_STEM_CHUNK) {
        uint32_t tb = n_mel_frames - t0;
        if (tb > ROAR_WHISPER_STEM_CHUNK) tb = ROAR_WHISPER_STEM_CHUNK;

        roar_whisper_conv0_im2col_arg_t ic_arg = {
            mel, s->stem_im2col, n_mels, n_mel_frames, t0, k0_in
        };
        roar_parallel_for(tb, roar_whisper_conv0_im2col_worker, &ic_arg);

        if (allow_hmx &&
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
        if (!allow_hmx ||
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
    if (roar_whisper_bind_lane_kv(m, &s, in->lane_kv_va, in->lane_kv_bytes) != 0) {
        out->status = -2;
        return -2;
    }

    int hmx_ready = roar_hmx_is_ready();
    int allow_hmx = roar_hmx_mode_from_enc_flags(hmx_ready, in->flags);
    int allow_hmx_attn = (allow_hmx && roar_hmx_attn_enabled()) ? 1 : 0;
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

    /* Verify enc_q + conv0_out + enc_attn are contiguous [enc_max_pos, 4*d] dead scratch during FFN. */
    size_t te_ed_b = (size_t)m->enc_max_pos * d * sizeof(float);
    int ff_full_ok = ((uint8_t *)s.enc_q + te_ed_b == (uint8_t *)s.conv0_out) &&
                     ((uint8_t *)s.conv0_out + 2u * te_ed_b == (uint8_t *)s.enc_attn) &&
                     ((uint8_t *)s.enc_q + 4u * te_ed_b == (uint8_t *)s.enc_attn + te_ed_b) &&
                     (d_ff <= 4u * d) &&
                     (t_enc <= m->enc_max_pos);

    /* Compute max d_ff tile that fits [t_enc, ff_tile] inside s.enc_ff (fallback if !ff_full_ok). */
    uint32_t cap_ff = ROAR_WHISPER_ENC_BATCH * d_ff;
    uint32_t ff_tile = (t_enc > 0u) ? ((cap_ff / t_enc) & ~31u) : 0u;
    if (ff_tile > 512u) ff_tile = 512u;

    /* 2. Pre-LN Transformer encoder blocks */
    int direct_attn_ok = (allow_hmx && allow_hmx_attn &&
                          roar_whisper_direct_attn_can_fit(t_enc, nh, hd, d, m->enc_max_pos)) ? 1 : 0;
    uint64_t tk_qkv = 0u, tk_attn = 0u, tk_ffn = 0u, tk_norm = 0u;
    for (uint32_t li = 0u; li < m->enc_n_layers; li++) {
        const RoarWhisperEncLayerDesc *b = &m->enc_layers[li];

        /* Pre-LN bidirectional self-attention: share 1 activation pack across Q, K, V! */
        uint64_t ta = roar_qtimer_now();
        int norm_attn_sc_ready = 0;
        if (direct_attn_ok && t_enc <= ROAR_W_HMX_MAX_BATCH) {
            roar_whisper_layernorm_rows_sc_f32(
                s.enc_x,
                roar_whisper_vec_ptr(m, &b->norm_attn_w),
                roar_whisper_vec_ptr(m, &b->norm_attn_b),
                eps, t_enc, d, s.enc_h, g_w_act_sa, g_w_act_inv_sa);
            norm_attn_sc_ready = 1;
        } else {
            roar_whisper_layernorm_rows_f32(
                s.enc_x,
                roar_whisper_vec_ptr(m, &b->norm_attn_w),
                roar_whisper_vec_ptr(m, &b->norm_attn_b),
                eps, t_enc, d, s.enc_h);
        }
        uint64_t tb = roar_qtimer_now();
        tk_norm += tb - ta;

        int used_direct_qkv = 0;
        if (direct_attn_ok) {
            used_direct_qkv = roar_whisper_qkv_direct_f16_hmx(m, b, &s, t_enc, d, hd, norm_attn_sc_ready);
        }
        if (!used_direct_qkv) {
            roar_w_q8_proj_t qkv_projs[3] = {
                { &b->attn_q_w, roar_whisper_vec_ptr(m, &b->attn_q_b), s.enc_q, 0u, d, d, 0, ROAR_W_POST_NONE },
                { &b->attn_k_w, NULL,                                  s.enc_k, 0u, d, d, 0, ROAR_W_POST_NONE },
                { &b->attn_v_w, roar_whisper_vec_ptr(m, &b->attn_v_b), s.enc_v, 0u, d, d, 0, ROAR_W_POST_NONE },
            };
            if (!allow_hmx ||
                !roar_whisper_q8_multi_gemm_hmx(m->slab_va, m->n_slabs, s.enc_h, d, t_enc, 0u, d,
                                                qkv_projs, 3u, allow_hmx, use_udma)) {
                roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->attn_q_w, qkv_projs[0].bias,
                                        s.enc_h, t_enc, s.enc_q, allow_hmx, use_udma);
                roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->attn_k_w, NULL,
                                        s.enc_h, t_enc, s.enc_k, allow_hmx, use_udma);
                roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->attn_v_w, qkv_projs[2].bias,
                                        s.enc_h, t_enc, s.enc_v, allow_hmx, use_udma);
            }
        }
        uint64_t tc = roar_qtimer_now();
        tk_qkv += tc - tb;

        int used_direct_attn = 0;
        if (used_direct_qkv) {
            used_direct_attn = roar_whisper_bidir_attn_hmx_direct(
                (const uint16_t *)(const void *)s.enc_q,
                (const uint16_t *)(const void *)s.enc_k,
                (const uint16_t *)(const void *)s.enc_v,
                t_enc, nh, hd, (uint16_t *)(void *)s.enc_attn);
            if (!used_direct_attn) return -1;
        } else if (!allow_hmx_attn ||
                   !roar_whisper_bidir_attn_hmx_prepack(s.enc_q, s.enc_k, s.enc_v,
                                                        t_enc, nh, hd, s.enc_attn)) {
            roar_enc_bidir_attn_f32(s.enc_q, s.enc_k, s.enc_v,
                                    t_enc, nh, hd, s.enc_attn, allow_hmx_attn);
        }
        ta = roar_qtimer_now();
        tk_attn += ta - tc;

        /* attn_out: under direct HMX mode copy o_hmx straight into VTCM + strip-contiguous output! */
        const float *ao_b = roar_whisper_vec_ptr(m, &b->attn_out_b);
        int ao_fused = 0;
        int ao_deferred_add = 0;
        if (used_direct_attn) {
            ao_fused = roar_whisper_attn_out_direct_f16_hmx(m, b, &s, t_enc, d, 1);
            ao_deferred_add = ao_fused;
        } else if (allow_hmx) {
            roar_w_q8_proj_t ao = { &b->attn_out_w, ao_b, s.enc_x, 0u, d, d, 1, ROAR_W_POST_NONE };
            ao_fused = roar_whisper_q8_multi_gemm_hmx(m->slab_va, m->n_slabs, s.enc_attn, d, t_enc, 0u, d,
                                                      &ao, 1u, allow_hmx, use_udma);
        }
        if (!ao_fused) {
            roar_whisper_linear_f32(m, &b->attn_out_w, ao_b, s.enc_attn, t_enc, s.enc_proj, allow_hmx, use_udma);
            roar_add_scaled_inplace_f32(s.enc_x, s.enc_proj, 1.0f, td);
        }
        tb = roar_qtimer_now();
        tk_qkv += tb - ta;

        /* Pre-LN FFN: fuse deferred attn_out strip residual add + norm_ffn + act scales! */
        int norm_ffn_sc_ready = 0;
        if (ao_deferred_add && (d & 31u) == 0u && t_enc <= ROAR_W_HMX_MAX_BATCH) {
            roar_w_add_strip_and_layernorm_f32(
                s.enc_x, s.enc_proj,
                roar_whisper_vec_ptr(m, &b->norm_ffn_w),
                roar_whisper_vec_ptr(m, &b->norm_ffn_b),
                eps, t_enc, d, s.enc_h, g_w_act_sa, g_w_act_inv_sa);
            norm_ffn_sc_ready = 1;
        } else {
            if (ao_deferred_add) {
                roar_w_add_strip_to_row_f32(s.enc_x, s.enc_proj, t_enc, d);
            }
            if (allow_hmx && t_enc <= ROAR_W_HMX_MAX_BATCH) {
                roar_whisper_layernorm_rows_sc_f32(
                    s.enc_x,
                    roar_whisper_vec_ptr(m, &b->norm_ffn_w),
                    roar_whisper_vec_ptr(m, &b->norm_ffn_b),
                    eps, t_enc, d, s.enc_h, g_w_act_sa, g_w_act_inv_sa);
                norm_ffn_sc_ready = 1;
            } else {
                roar_whisper_layernorm_rows_f32(
                    s.enc_x,
                    roar_whisper_vec_ptr(m, &b->norm_ffn_w),
                    roar_whisper_vec_ptr(m, &b->norm_ffn_b),
                    eps, t_enc, d, s.enc_h);
            }
        }
        tc = roar_qtimer_now();
        tk_norm += tc - tb;

        const float *fc1_b = roar_whisper_vec_ptr(m, &b->ffn_fc1_b);
        const float *fc2_b = roar_whisper_vec_ptr(m, &b->ffn_fc2_b);
        int ffn_residual_done = 0;
        int fused_ff_ok = 0;
        uint32_t ffn_rows_done = 0u;
        if (allow_hmx &&
            roar_whisper_ffn_gelu_f16_hmx(m->slab_va, m->n_slabs,
                                          &b->ffn_fc1_w, fc1_b, &b->ffn_fc2_w, fc2_b,
                                          s.enc_h, t_enc, d, d_ff, s.enc_proj, s.enc_x,
                                          norm_ffn_sc_ready, &ffn_rows_done)) {
            fused_ff_ok = 1;
            ffn_residual_done = 1;
        }
        uint32_t ff_rem_rows = t_enc - ffn_rows_done;
        const float *ff_in_h = s.enc_h + (size_t)ffn_rows_done * d;
        float *ff_dst_x = s.enc_x + (size_t)ffn_rows_done * d;
        if (!fused_ff_ok && allow_hmx && ff_full_ok &&
            b->ffn_fc1_w.dtype == ROAR_DTYPE_Q8_0 && b->ffn_fc2_w.dtype == ROAR_DTYPE_Q8_0) {
            float *ff_full = s.enc_q;
            roar_w_q8_proj_t p1 = { &b->ffn_fc1_w, fc1_b, ff_full,    0u, d_ff, d_ff, 0, ROAR_W_POST_GELU_ERF };
            roar_w_q8_proj_t p2 = { &b->ffn_fc2_w, fc2_b, s.enc_proj, 0u, d,    d,    0, ROAR_W_POST_NONE };
            if (roar_whisper_q8_multi_gemm_hmx(m->slab_va, m->n_slabs, ff_in_h, d, ff_rem_rows, 0u, d,
                                               &p1, 1u, allow_hmx, use_udma) &&
                roar_whisper_q8_multi_gemm_hmx(m->slab_va, m->n_slabs, ff_full, d_ff, ff_rem_rows, 0u, d_ff,
                                               &p2, 1u, allow_hmx, use_udma)) {
                fused_ff_ok = 1;
            }
        }
        if (!fused_ff_ok && allow_hmx && ff_tile >= 32u &&
            b->ffn_fc1_w.dtype == ROAR_DTYPE_Q8_0 && b->ffn_fc2_w.dtype == ROAR_DTYPE_Q8_0 &&
            (d_ff & 31u) == 0u) {
            fused_ff_ok = 1;
            for (uint32_t ff0 = 0u; ff0 < d_ff; ff0 += ff_tile) {
                uint32_t fw = d_ff - ff0;
                if (fw > ff_tile) fw = ff_tile;
                roar_w_q8_proj_t p1 = { &b->ffn_fc1_w, fc1_b ? (fc1_b + ff0) : NULL, s.enc_ff, ff0, fw, fw, 0, ROAR_W_POST_NONE };
                if (!roar_whisper_q8_multi_gemm_hmx(m->slab_va, m->n_slabs, ff_in_h, d, ff_rem_rows, 0u, d,
                                                    &p1, 1u, allow_hmx, use_udma)) {
                    fused_ff_ok = 0;
                    break;
                }
                roar_whisper_gelu_erf_inplace_f32(s.enc_ff, ff_rem_rows * fw);
                int acc2 = (ff0 > 0u) ? 1 : 0;
                roar_w_q8_proj_t p2 = { &b->ffn_fc2_w, acc2 ? NULL : fc2_b, s.enc_proj, 0u, d, d, acc2, ROAR_W_POST_NONE };
                if (!roar_whisper_q8_multi_gemm_hmx(m->slab_va, m->n_slabs, s.enc_ff, fw, ff_rem_rows, ff0, fw,
                                                    &p2, 1u, allow_hmx, use_udma)) {
                    fused_ff_ok = 0;
                    break;
                }
            }
        }
        if (!fused_ff_ok) {
            for (uint32_t off = 0u; off < ff_rem_rows; off += ROAR_WHISPER_ENC_BATCH) {
                uint32_t ch = ff_rem_rows - off;
                if (ch > ROAR_WHISPER_ENC_BATCH) ch = ROAR_WHISPER_ENC_BATCH;
                roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->ffn_fc1_w, fc1_b,
                                        ff_in_h + (size_t)off * d, ch, s.enc_ff, allow_hmx, use_udma);
                roar_whisper_gelu_erf_inplace_f32(s.enc_ff, ch * d_ff);
                roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->ffn_fc2_w, fc2_b,
                                        s.enc_ff, ch, s.enc_proj + (size_t)off * d, allow_hmx, use_udma);
            }
        }
        if (!ffn_residual_done) {
            roar_add_scaled_inplace_f32(ff_dst_x, s.enc_proj, 1.0f, ff_rem_rows * d);
        }
        ta = roar_qtimer_now();
        tk_ffn += ta - tc;

        roar_whisper_maybe_dump_f32(in, out, s.enc_x, td);
    }

    /* 3. Final LayerNorm -> s.enc_h */
    uint64_t tf0 = roar_qtimer_now();
    roar_whisper_layernorm_rows_f32(
        s.enc_x,
        roar_whisper_vec_ptr(m, &m->enc_final_norm_w),
        roar_whisper_vec_ptr(m, &m->enc_final_norm_b),
        eps, t_enc, d, s.enc_h);

    uint64_t t2 = roar_qtimer_now();
    tk_norm += t2 - tf0;
    out->enc_us = roar_qtimer_us(t2 - t1);
    out->qkv_us = roar_qtimer_us(tk_qkv);
    out->attn_us = roar_qtimer_us(tk_attn);
    out->conv_us = 0u;
    out->ffn_us = roar_qtimer_us(tk_ffn);
    out->norm_us = roar_qtimer_us(tk_norm);
    out->other_us = 0u;
    roar_whisper_maybe_dump_f32(in, out, s.enc_h, td);

    /* 4. One-shot Cross-KV precomputation directly into persistent FP16 head-major cache.
     * Under F16 HMX mode, pack s.enc_h ONCE across ALL dec_n_layers (12x -> 1x on Small, 4x -> 1x on Turbo)! */
    if (!allow_hmx || !roar_whisper_cross_kv_f16_hmx(m, &s, t_enc, d)) {
        uint32_t nh_dec = m->dec_n_heads;
        uint32_t hd_dec = m->dec_head_dim;
        size_t cross_layer_elems = (size_t)nh_dec * m->enc_max_pos * hd_dec;
        for (uint32_t l = 0u; l < m->dec_n_layers; l++) {
            const RoarWhisperDecLayerDesc *db = &m->dec_layers[l];
            uint16_t *ck_l = s.cross_k + (size_t)l * cross_layer_elems;
            uint16_t *cv_l = s.cross_v + (size_t)l * cross_layer_elems;

            roar_w_q8_proj_t kv_projs[2] = {
                { &db->cross_k_w, NULL,                                     s.enc_k, 0u, d, d, 0, ROAR_W_POST_NONE },
                { &db->cross_v_w, roar_whisper_vec_ptr(m, &db->cross_v_b),  s.enc_v, 0u, d, d, 0, ROAR_W_POST_NONE },
            };
            if (!allow_hmx ||
                !roar_whisper_q8_multi_gemm_hmx(m->slab_va, m->n_slabs, s.enc_h, d, t_enc, 0u, d,
                                                kv_projs, 2u, allow_hmx, use_udma)) {
                roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &db->cross_k_w, NULL,
                                        s.enc_h, t_enc, s.enc_k, allow_hmx, use_udma);
                roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &db->cross_v_w, kv_projs[1].bias,
                                        s.enc_h, t_enc, s.enc_v, allow_hmx, use_udma);
            }
            roar_dec_kv_store_f16(s.enc_k, ck_l, nh_dec, hd_dec, m->enc_max_pos, 0u, t_enc);
            roar_dec_kv_store_f16(s.enc_v, cv_l, nh_dec, hd_dec, m->enc_max_pos, 0u, t_enc);
        }
    }

    uint64_t t3 = roar_qtimer_now();
    out->cross_kv_us = roar_qtimer_us(t3 - t2);
    out->t_enc = t_enc;
    out->hmx_used = (uint32_t)allow_hmx;
    out->status = 0;
    return 0;
}

#endif /* ROAR_WHISPER_ENC_INC */