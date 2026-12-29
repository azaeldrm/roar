/* SPDX-License-Identifier: MIT
 * Host verification tests for Roar DSP Cohere speech ops, PhraseBoost trie,
 * Conformer encoder + cross-KV precompute, and chunked autoregressive decoder.
 *
 * Build & run:
 *   cc -O2 -Wall -Wextra -Wno-unused-function -Werror \
 *      -I engine/dsp/roar_dsp \
 *      engine/dsp/roar_dsp/verify/test_cohere_ops.c -o /tmp/test_cohere_ops -lm
 *   /tmp/test_cohere_ops
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../roar_internal.h"

/* ============================================================================
 * Minimal stubs for the 8 roar_internal.h base runtime & math kernels
 * ============================================================================ */

#define STUB_VTCM_BYTES (8u * 1024u * 1024u)
static uint8_t g_stub_vtcm[STUB_VTCM_BYTES] ROAR_ALIGN128;
static float   g_stub_f16_lut[65536];
static uint64_t g_stub_tick = 1u;

static float stub_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16u;
    uint32_t exp  = (h >> 10u) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1u;
                exp--;
            }
            mant &= 0x03ffu;
            bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static uint16_t stub_f32_to_f16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16u) & 0x8000u;
    int32_t  exp  = (int32_t)((bits >> 23u) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x007fffffu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    uint32_t round = (mant + 0x00001000u);
    if (round & 0x00800000u) {
        round = 0u;
        exp++;
        if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10u) | (round >> 13u));
}

static void stub_init_lut(void) {
    for (uint32_t i = 0u; i < 65536u; i++) {
        g_stub_f16_lut[i] = stub_f16_to_f32((uint16_t)i);
    }
}

static uint8_t *roar_vtcm_ptr(uint32_t off) { return g_stub_vtcm + off; }
static uint32_t roar_vtcm_bytes(void) { return STUB_VTCM_BYTES; }
static const float *roar_f16_lut(void) { return g_stub_f16_lut; }
static uint64_t roar_qtimer_now(void) { return g_stub_tick++; }
static uint32_t roar_qtimer_us(uint64_t dt_ticks) { return (uint32_t)dt_ticks; }
static void roar_hvx_enter(void) {}
static void roar_hvx_leave(void) {}
static void roar_parallel_for(
    uint32_t total,
    void (*fn)(uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg),
    void *arg) {
    /* Split into 4 chunks to exercise tiling & worker partitioning logic */
    uint32_t n_thr = (total >= 4u) ? 4u : ((total > 0u) ? total : 1u);
    uint32_t base = total / n_thr;
    uint32_t rem = total % n_thr;
    uint32_t cur = 0u;
    for (uint32_t t = 0u; t < n_thr; t++) {
        uint32_t cnt = base + (t < rem ? 1u : 0u);
        if (cnt > 0u) fn(t, n_thr, cur, cur + cnt, arg);
        cur += cnt;
    }
}
static void roar_op_probe(RoarDspProbeOut *out) { memset(out, 0, sizeof(*out)); out->magic = ROAR_DSP_MAGIC; }
static int32_t roar_op_init(const RoarDspInitIn *in, RoarDspInitOut *out) { (void)in; memset(out, 0, sizeof(*out)); return 0; }
static void roar_op_shutdown(void) {}
static int roar_hmx_is_ready(void) { return 1; }
static int roar_hmx_attn_enabled(void) { return 1; }
static int roar_udma_is_ready(void) { return 1; }

static void roar_q8_gemv_f32(
    const uint8_t *qs_base, const uint16_t *sc_base,
    uint32_t rows, uint32_t cols, uint32_t row_stride, uint32_t sc_stride,
    const float *x, const float *bias, float *y, int use_udma) {
    (void)use_udma;
    uint32_t nb = cols / 32u;
    uint32_t sc_row_u16 = sc_stride / 2u;
    for (uint32_t r = 0u; r < rows; r++) {
        const int8_t *qr = (const int8_t *)(qs_base + (size_t)r * row_stride);
        const uint16_t *sr = sc_base + (size_t)r * sc_row_u16;
        float acc = bias ? bias[r] : 0.0f;
        for (uint32_t b = 0u; b < nb; b++) {
            float d = g_stub_f16_lut[sr[b]];
            float bs = 0.0f;
            for (uint32_t j = 0u; j < 32u; j++) {
                bs += (float)qr[b * 32u + j] * x[b * 32u + j];
            }
            acc += bs * d;
        }
        y[r] = acc;
    }
}

static void roar_q8_gemm_f32(
    const uint8_t *qs_base, const uint16_t *sc_base,
    uint32_t rows, uint32_t cols, uint32_t row_stride, uint32_t sc_stride,
    const float *x, uint32_t batch, const float *bias, float *y,
    int allow_hmx, int use_udma) {
    (void)allow_hmx;
    for (uint32_t t = 0u; t < batch; t++) {
        roar_q8_gemv_f32(qs_base, sc_base, rows, cols, row_stride, sc_stride,
                         x + (size_t)t * cols, bias, y + (size_t)t * rows, use_udma);
    }
}

static void roar_hmx_swiglu_f32(
    const RoarMatDesc *gate_w, const float *gate_b,
    const RoarMatDesc *up_w, const float *up_b,
    const RoarMatDesc *down_w, const float *down_b,
    const uint64_t *slab_va, uint32_t n_slabs,
    const float *x, uint32_t batch, float *y, float *scratch_f32,
    int allow_hmx, int use_udma) {
    uint32_t d_ff = gate_w->rows;
    float *gate = scratch_f32;
    float *up = scratch_f32 + (size_t)batch * d_ff;
    roar_q8_gemm_f32(roar_slab_ptr(slab_va, n_slabs, gate_w->slab_id, gate_w->qs_off),
                     (const uint16_t *)roar_slab_ptr(slab_va, n_slabs, gate_w->slab_id, gate_w->sc_off),
                     gate_w->rows, gate_w->cols, gate_w->row_stride, gate_w->sc_stride,
                     x, batch, gate_b, gate, allow_hmx, use_udma);
    roar_q8_gemm_f32(roar_slab_ptr(slab_va, n_slabs, up_w->slab_id, up_w->qs_off),
                     (const uint16_t *)roar_slab_ptr(slab_va, n_slabs, up_w->slab_id, up_w->sc_off),
                     up_w->rows, up_w->cols, up_w->row_stride, up_w->sc_stride,
                     x, batch, up_b, up, allow_hmx, use_udma);
    for (uint32_t i = 0u; i < batch * d_ff; i++) {
        float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
    roar_q8_gemm_f32(roar_slab_ptr(slab_va, n_slabs, down_w->slab_id, down_w->qs_off),
                     (const uint16_t *)roar_slab_ptr(slab_va, n_slabs, down_w->slab_id, down_w->sc_off),
                     down_w->rows, down_w->cols, down_w->row_stride, down_w->sc_stride,
                     gate, batch, down_b, y, allow_hmx, use_udma);
}

static void roar_enc_bidir_attn_f32(
    const float *q, const float *k, const float *v,
    uint32_t t_valid, uint32_t n_heads, uint32_t head_dim,
    float *out, int allow_hmx) {
    (void)allow_hmx;
    uint32_t row_stride = n_heads * head_dim;
    float scale = 1.0f / sqrtf((float)head_dim);
    float *scores = (float *)malloc((size_t)t_valid * sizeof(float));
    for (uint32_t h = 0u; h < n_heads; h++) {
        uint32_t hoff = h * head_dim;
        for (uint32_t qi = 0u; qi < t_valid; qi++) {
            const float *qp = q + (size_t)qi * row_stride + hoff;
            float max_v = -1e38f;
            for (uint32_t ki = 0u; ki < t_valid; ki++) {
                const float *kp = k + (size_t)ki * row_stride + hoff;
                float s = 0.0f;
                for (uint32_t d = 0u; d < head_dim; d++) s += qp[d] * kp[d];
                s *= scale;
                scores[ki] = s;
                if (s > max_v) max_v = s;
            }
            float sum = 0.0f;
            for (uint32_t ki = 0u; ki < t_valid; ki++) {
                float e = expf(scores[ki] - max_v);
                scores[ki] = e;
                sum += e;
            }
            float inv = 1.0f / sum;
            float *op = out + (size_t)qi * row_stride + hoff;
            for (uint32_t d = 0u; d < head_dim; d++) op[d] = 0.0f;
            for (uint32_t ki = 0u; ki < t_valid; ki++) {
                float w = scores[ki] * inv;
                const float *vp = v + (size_t)ki * row_stride + hoff;
                for (uint32_t d = 0u; d < head_dim; d++) op[d] += w * vp[d];
            }
        }
    }
    free(scores);
}

static void roar_q8_embed_lookup_f32(
    const RoarMatDesc *embed, const uint64_t *slab_va, uint32_t n_slabs,
    uint32_t tok_id, float *out) {
    const uint8_t *qs = roar_slab_ptr(slab_va, n_slabs, embed->slab_id, embed->qs_off);
    const uint16_t *sc = (const uint16_t *)roar_slab_ptr(slab_va, n_slabs, embed->slab_id, embed->sc_off);
    const int8_t *qr = (const int8_t *)(qs + (size_t)tok_id * embed->row_stride);
    const uint16_t *sr = sc + (size_t)tok_id * (embed->sc_stride / 2u);
    uint32_t nb = embed->cols / 32u;
    for (uint32_t b = 0u; b < nb; b++) {
        float d = g_stub_f16_lut[sr[b]];
        for (uint32_t j = 0u; j < 32u; j++) {
            out[b * 32u + j] = (float)qr[b * 32u + j] * d;
        }
    }
}

static void roar_dec_kv_store_f16(
    const float *src_f32, uint16_t *kv_head_major,
    uint32_t n_heads, uint32_t head_dim, uint32_t max_pos,
    uint32_t pos_start, uint32_t n_tok) {
    uint32_t row_stride = n_heads * head_dim;
    for (uint32_t t = 0u; t < n_tok; t++) {
        for (uint32_t h = 0u; h < n_heads; h++) {
            const float *src = src_f32 + (size_t)t * row_stride + h * head_dim;
            uint16_t *dst = kv_head_major + ((size_t)h * max_pos + (pos_start + t)) * head_dim;
            for (uint32_t d = 0u; d < head_dim; d++) dst[d] = stub_f32_to_f16(src[d]);
        }
    }
}

static void roar_dec_gqa_attn_f16(
    const float *q_f32, const uint16_t *k_cache, const uint16_t *v_cache,
    uint32_t n_tok, uint32_t past_len, uint32_t max_pos,
    uint32_t n_q_heads, uint32_t n_kv_heads, uint32_t head_dim,
    int is_causal, uint32_t kv_len, float *out_f32) {
    uint32_t q_stride = n_q_heads * head_dim;
    uint32_t group = n_q_heads / n_kv_heads;
    float scale = 1.0f / sqrtf((float)head_dim);
    float *scores = (float *)malloc((size_t)kv_len * sizeof(float));
    for (uint32_t h = 0u; h < n_q_heads; h++) {
        uint32_t kvh = h / group;
        const uint16_t *kh = k_cache + (size_t)kvh * max_pos * head_dim;
        const uint16_t *vh = v_cache + (size_t)kvh * max_pos * head_dim;
        for (uint32_t qi = 0u; qi < n_tok; qi++) {
            uint32_t attend_len = is_causal ? (past_len + qi + 1u) : kv_len;
            const float *qp = q_f32 + (size_t)qi * q_stride + h * head_dim;
            float max_v = -1e38f;
            for (uint32_t ki = 0u; ki < attend_len; ki++) {
                const uint16_t *kp = kh + (size_t)ki * head_dim;
                float s = 0.0f;
                for (uint32_t d = 0u; d < head_dim; d++) s += qp[d] * g_stub_f16_lut[kp[d]];
                s *= scale;
                scores[ki] = s;
                if (s > max_v) max_v = s;
            }
            float sum = 0.0f;
            for (uint32_t ki = 0u; ki < attend_len; ki++) {
                float e = expf(scores[ki] - max_v);
                scores[ki] = e;
                sum += e;
            }
            float inv = 1.0f / sum;
            float *op = out_f32 + (size_t)qi * q_stride + h * head_dim;
            for (uint32_t d = 0u; d < head_dim; d++) op[d] = 0.0f;
            for (uint32_t ki = 0u; ki < attend_len; ki++) {
                float w = scores[ki] * inv;
                const uint16_t *vp = vh + (size_t)ki * head_dim;
                for (uint32_t d = 0u; d < head_dim; d++) op[d] += w * g_stub_f16_lut[vp[d]];
            }
        }
    }
    free(scores);
}

static int32_t roar_udma_copy_test(const void *src_ddr, void *dst_ddr, uint32_t n_bytes) {
    memcpy(dst_ddr, src_ddr, n_bytes);
    return 0;
}

/* ============================================================================
 * Include the 4 owned implementation files under test
 * ============================================================================ */
#include "../roar_speech_ops.inc"
#include "../roar_phrase_boost.inc"
#include "../roar_cohere_enc.inc"
#include "../roar_cohere_dec.inc"

/* ============================================================================
 * Helpers & deterministic PRNG
 * ============================================================================ */

static uint32_t g_rng = 0x12345678u;
static float rand_f32(float scale) {
    g_rng ^= g_rng << 13u;
    g_rng ^= g_rng >> 17u;
    g_rng ^= g_rng << 5u;
    return (((float)(g_rng & 0x00ffffffu) / (float)0x00ffffffu) * 2.0f - 1.0f) * scale;
}

static void fill_rand(float *p, size_t n, float scale) {
    for (size_t i = 0; i < n; i++) p[i] = rand_f32(scale);
}

static float max_abs_diff(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

#define ASSERT_TRUE(cond, msg)                                                 \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));  \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

#define ASSERT_CLOSE(a, b, tol, msg)                                           \
    do {                                                                       \
        float _d = fabsf((a) - (b));                                           \
        if (_d > (tol)) {                                                      \
            fprintf(stderr, "FAIL [%s:%d]: %s (got %.8g, want %.8g, diff %.3e)\n", \
                    __FILE__, __LINE__, (msg), (double)(a), (double)(b), (double)_d); \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

/* ============================================================================
 * Naive full-sequence non-tiled Conv2d stem reference (mirrors encoder.rs)
 * ============================================================================ */

static void ref_conv2d_nchw(
    const float *in, const float *w, const float *b,
    uint32_t cin, uint32_t hin, uint32_t win,
    uint32_t cout, uint32_t k, uint32_t stride, uint32_t pad,
    float *out) {
    uint32_t hout = (hin + 2u * pad - k) / stride + 1u;
    uint32_t wout = (win + 2u * pad - k) / stride + 1u;
    for (uint32_t oc = 0u; oc < cout; oc++) {
        for (uint32_t oh = 0u; oh < hout; oh++) {
            int32_t ih0 = (int32_t)(oh * stride) - (int32_t)pad;
            for (uint32_t ow = 0u; ow < wout; ow++) {
                int32_t iw0 = (int32_t)(ow * stride) - (int32_t)pad;
                float acc = b ? b[oc] : 0.0f;
                for (uint32_t ic = 0u; ic < cin; ic++) {
                    for (uint32_t ky = 0u; ky < k; ky++) {
                        int32_t ih = ih0 + (int32_t)ky;
                        if (ih < 0 || ih >= (int32_t)hin) continue;
                        for (uint32_t kx = 0u; kx < k; kx++) {
                            int32_t iw = iw0 + (int32_t)kx;
                            if (iw < 0 || iw >= (int32_t)win) continue;
                            acc += in[((size_t)ic * hin + (uint32_t)ih) * win + (uint32_t)iw] *
                                   w[(((size_t)oc * cin + ic) * k + ky) * k + kx];
                        }
                    }
                }
                out[((size_t)oc * hout + oh) * wout + ow] = acc;
            }
        }
    }
}

static void ref_conv2d_dw_nchw(
    const float *in, const float *w, const float *b,
    uint32_t ch, uint32_t hin, uint32_t win,
    uint32_t k, uint32_t stride, uint32_t pad,
    float *out) {
    uint32_t hout = (hin + 2u * pad - k) / stride + 1u;
    uint32_t wout = (win + 2u * pad - k) / stride + 1u;
    for (uint32_t c = 0u; c < ch; c++) {
        for (uint32_t oh = 0u; oh < hout; oh++) {
            int32_t ih0 = (int32_t)(oh * stride) - (int32_t)pad;
            for (uint32_t ow = 0u; ow < wout; ow++) {
                int32_t iw0 = (int32_t)(ow * stride) - (int32_t)pad;
                float acc = b ? b[c] : 0.0f;
                for (uint32_t ky = 0u; ky < k; ky++) {
                    int32_t ih = ih0 + (int32_t)ky;
                    if (ih < 0 || ih >= (int32_t)hin) continue;
                    for (uint32_t kx = 0u; kx < k; kx++) {
                        int32_t iw = iw0 + (int32_t)kx;
                        if (iw < 0 || iw >= (int32_t)win) continue;
                        acc += in[((size_t)c * hin + (uint32_t)ih) * win + (uint32_t)iw] *
                               w[((size_t)c * k + ky) * k + kx];
                    }
                }
                out[((size_t)c * hout + oh) * wout + ow] = acc;
            }
        }
    }
}

static void ref_conv2d_pw_nchw(
    const float *in, const float *w, const float *b,
    uint32_t ch, uint32_t h, uint32_t win, float *out) {
    uint32_t hw = h * win;
    for (uint32_t oc = 0u; oc < ch; oc++) {
        for (uint32_t p = 0u; p < hw; p++) {
            float acc = b ? b[oc] : 0.0f;
            for (uint32_t ic = 0u; ic < ch; ic++) {
                acc += in[(size_t)ic * hw + p] * w[(size_t)oc * ch + ic];
            }
            out[(size_t)oc * hw + p] = acc;
        }
    }
}

static void ref_zero_pad_nchw(float *buf, uint32_t ch, uint32_t h_full, uint32_t h_valid, uint32_t w) {
    if (h_valid >= h_full) return;
    for (uint32_t c = 0u; c < ch; c++) {
        for (uint32_t h = h_valid; h < h_full; h++) {
            for (uint32_t x = 0u; x < w; x++) buf[((size_t)c * h_full + h) * w + x] = 0.0f;
        }
    }
}

static void ref_silu_inplace(float *buf, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float x = buf[i];
        buf[i] = x / (1.0f + expf(-x));
    }
}

/* ============================================================================
 * Test 1: Time-tiled roar_cohere_stem_f32 across T_mel = 110, 300, 1101
 * ============================================================================ */

static void test_stem_tiling(void) {
    const uint32_t n_mels = 16u;
    const uint32_t sc = 16u;
    const uint32_t sk = 3u;
    const uint32_t stride = 2u;
    const uint32_t pad = 1u;
    const uint32_t n_st = 3u;
    const uint32_t d_enc = 32u;
    const uint32_t f_out = roar_subsample_length(n_mels, n_st, sk, stride);
    const uint32_t flat_dim = sc * f_out;

    /* Allocate single F32 weight slab */
    uint32_t slab_cap = 2u * 1024u * 1024u;
    uint8_t *slab = (uint8_t *)calloc(1u, slab_cap);
    uint64_t off = 0u;

    RoarCohereModelDesc m;
    memset(&m, 0, sizeof(m));
    m.slab_va[0] = (uint64_t)(uintptr_t)slab;
    m.n_slabs = 1u;
    m.sub_n_stages = n_st;
    m.sub_channels = sc;
    m.sub_kernel = sk;
    m.sub_stride = stride;
    m.n_mels = n_mels;
    m.enc_d_model = d_enc;
    m.max_enc_frames = 256u;

    #define ALLOC_VEC(desc, count)                                             \
        do {                                                                   \
            off = ROAR_ALIGN_UP(off, 16u);                                     \
            float *_p = (float *)(slab + off);                                 \
            fill_rand(_p, (count), 0.3f);                                      \
            (desc).slab_id = 0u;                                               \
            (desc).off = (uint32_t)off;                                        \
            (desc).len = (uint32_t)(count);                                    \
            (desc).dtype = ROAR_DTYPE_F32;                                     \
            off += (uint64_t)(count) * 4u;                                     \
        } while (0)

    ALLOC_VEC(m.conv0_w, sc * sk * sk);
    ALLOC_VEC(m.conv0_b, sc);
    for (uint32_t st = 0u; st < n_st - 1u; st++) {
        ALLOC_VEC(m.dw_w[st], sc * sk * sk);
        ALLOC_VEC(m.dw_b[st], sc);
        ALLOC_VEC(m.pw_w[st], sc * sc);
        ALLOC_VEC(m.pw_b[st], sc);
    }
    off = ROAR_ALIGN_UP(off, 16u);
    float *out_w = (float *)(slab + off);
    fill_rand(out_w, (size_t)d_enc * flat_dim, 0.25f);
    m.pre_out_w.slab_id = 0u;
    m.pre_out_w.qs_off = (uint32_t)off;
    m.pre_out_w.rows = d_enc;
    m.pre_out_w.cols = flat_dim;
    m.pre_out_w.row_stride = flat_dim * 4u;
    m.pre_out_w.dtype = ROAR_DTYPE_F32;
    off += (uint64_t)d_enc * flat_dim * 4u;
    ALLOC_VEC(m.pre_out_b, d_enc);
    #undef ALLOC_VEC

    const uint32_t cases[4][2] = {
        { 110u,   87u },
        { 300u,  241u },
        { 1101u, 999u },
        { 1101u, 1101u },
    };

    for (uint32_t ci = 0u; ci < 4u; ci++) {
        uint32_t n_frames = cases[ci][0];
        uint32_t n_valid = cases[ci][1];
        float *mel = (float *)malloc((size_t)n_mels * n_frames * sizeof(float));
        fill_rand(mel, (size_t)n_mels * n_frames, 1.0f);

        /* Full non-tiled reference */
        float *mel_t = (float *)malloc((size_t)n_frames * n_mels * sizeof(float));
        for (uint32_t f = 0u; f < n_mels; f++) {
            for (uint32_t t = 0u; t < n_frames; t++) {
                mel_t[(size_t)t * n_mels + f] = mel[(size_t)f * n_frames + t];
            }
        }
        uint32_t tf = roar_subsample_stage(n_frames, sk, stride);
        uint32_t tv = roar_subsample_stage(n_valid, sk, stride);
        uint32_t fc = roar_subsample_stage(n_mels, sk, stride);
        float *a = (float *)malloc((size_t)sc * tf * fc * sizeof(float));
        ref_conv2d_nchw(mel_t, roar_vec_f32_ptr(&m, &m.conv0_w), roar_vec_f32_ptr(&m, &m.conv0_b),
                        1u, n_frames, n_mels, sc, sk, stride, pad, a);
        ref_zero_pad_nchw(a, sc, tf, tv, fc);
        ref_silu_inplace(a, (size_t)sc * tf * fc);
        for (uint32_t st = 0u; st < n_st - 1u; st++) {
            uint32_t tf_in = tf, fc_in = fc;
            tf = roar_subsample_stage(tf, sk, stride);
            tv = roar_subsample_stage(tv, sk, stride);
            fc = roar_subsample_stage(fc, sk, stride);
            float *b = (float *)malloc((size_t)sc * tf * fc * sizeof(float));
            ref_conv2d_dw_nchw(a, roar_vec_f32_ptr(&m, &m.dw_w[st]), roar_vec_f32_ptr(&m, &m.dw_b[st]),
                               sc, tf_in, fc_in, sk, stride, pad, b);
            ref_zero_pad_nchw(b, sc, tf, tv, fc);
            float *c = (float *)malloc((size_t)sc * tf * fc * sizeof(float));
            ref_conv2d_pw_nchw(b, roar_vec_f32_ptr(&m, &m.pw_w[st]), roar_vec_f32_ptr(&m, &m.pw_b[st]),
                               sc, tf, fc, c);
            ref_zero_pad_nchw(c, sc, tf, tv, fc);
            ref_silu_inplace(c, (size_t)sc * tf * fc);
            free(a);
            free(b);
            a = c;
        }
        float *ref_flat = (float *)malloc((size_t)tv * flat_dim * sizeof(float));
        for (uint32_t t = 0u; t < tv; t++) {
            for (uint32_t c = 0u; c < sc; c++) {
                memcpy(ref_flat + (size_t)t * flat_dim + c * fc,
                       a + ((size_t)c * tf + t) * fc, fc * sizeof(float));
            }
        }
        float *ref_x = (float *)malloc((size_t)tv * d_enc * sizeof(float));
        roar_mat_linear_f32(&m, &m.pre_out_w, &m.pre_out_b, ref_flat, tv, ref_x, 0, 0);

        float *got_flat = (float *)malloc((size_t)tv * flat_dim * sizeof(float));
        float *got_x = (float *)malloc((size_t)tv * d_enc * sizeof(float));
        uint32_t got_tv = 0u;
        int32_t rc = roar_cohere_stem_f32(&m, mel, n_frames, n_valid, got_flat, got_x, &got_tv, 1, 1);
        ASSERT_TRUE(rc == 0, "stem rc == 0");
        ASSERT_TRUE(got_tv == tv, "stem t_valid matches");

        float diff_flat = max_abs_diff(got_flat, ref_flat, (size_t)tv * flat_dim);
        float diff_x = max_abs_diff(got_x, ref_x, (size_t)tv * d_enc);
        ASSERT_TRUE(diff_flat < 1e-5f, "stem_flat max_abs < 1e-5");
        ASSERT_TRUE(diff_x < 1e-5f, "stem enc_x max_abs < 1e-5");
        printf("  [PASS] stem T_mel=%4u valid=%4u -> T_enc=%3u (flat_diff=%.2e, x_diff=%.2e)\n",
               n_frames, n_valid, tv, (double)diff_flat, (double)diff_x);

        free(mel); free(mel_t); free(a); free(ref_flat); free(ref_x); free(got_flat); free(got_x);
    }

    /* Also test real-dimension sc=256, n_mels=128 tile size fits VTCM_HMX_POOL! */
    {
        uint32_t sc2 = 256u, nm2 = 128u, n_frames = 110u, n_valid = 87u;
        uint32_t f2 = roar_subsample_length(nm2, 3u, 3u, 2u);
        uint32_t fd2 = sc2 * f2; /* 4096 */
        size_t s2_cap = 2u * 1024u * 1024u;
        uint8_t *s2 = (uint8_t *)calloc(1u, s2_cap);
        uint64_t o2 = 0u;
        RoarCohereModelDesc m2;
        memset(&m2, 0, sizeof(m2));
        m2.slab_va[0] = (uint64_t)(uintptr_t)s2;
        m2.n_slabs = 1u;
        m2.sub_n_stages = 3u;
        m2.sub_channels = sc2;
        m2.sub_kernel = 3u;
        m2.sub_stride = 2u;
        m2.n_mels = nm2;
        m2.enc_d_model = 16u;
        m2.max_enc_frames = 64u;
        #define A2(desc, cnt) do { o2 = ROAR_ALIGN_UP(o2, 16u); fill_rand((float*)(s2+o2), (cnt), 0.1f); (desc).off=(uint32_t)o2; (desc).len=(uint32_t)(cnt); (desc).dtype=ROAR_DTYPE_F32; o2 += (uint64_t)(cnt)*4u; } while(0)
        A2(m2.conv0_w, sc2 * 9u);
        A2(m2.conv0_b, sc2);
        for (uint32_t st = 0u; st < 2u; st++) {
            A2(m2.dw_w[st], sc2 * 9u);
            A2(m2.dw_b[st], sc2);
            A2(m2.pw_w[st], sc2 * sc2);
            A2(m2.pw_b[st], sc2);
        }
        o2 = ROAR_ALIGN_UP(o2, 16u);
        fill_rand((float *)(s2 + o2), 16u * fd2, 0.05f);
        m2.pre_out_w.qs_off = (uint32_t)o2; m2.pre_out_w.rows = 16u; m2.pre_out_w.cols = fd2;
        m2.pre_out_w.row_stride = fd2 * 4u; m2.pre_out_w.dtype = ROAR_DTYPE_F32;
        o2 += 16u * fd2 * 4u;
        A2(m2.pre_out_b, 16u);
        #undef A2
        float *mel2 = (float *)malloc((size_t)nm2 * n_frames * sizeof(float));
        fill_rand(mel2, (size_t)nm2 * n_frames, 0.5f);
        float *gf2 = (float *)malloc(64u * fd2 * sizeof(float));
        float *gx2 = (float *)malloc(64u * 16u * sizeof(float));
        uint32_t gtv2 = 0u;
        int32_t rc2 = roar_cohere_stem_f32(&m2, mel2, n_frames, n_valid, gf2, gx2, &gtv2, 0, 0);
        ASSERT_TRUE(rc2 == 0 && gtv2 == 11u, "real-size sc=256 n_mels=128 stem fits VTCM_HMX_POOL");
        printf("  [PASS] stem full Cohere dims (sc=256, n_mels=128, flat=4096) fits VTCM_HMX_POOL (T_enc=%u)\n", gtv2);
        free(mel2); free(gf2); free(gx2); free(s2);
    }

    free(slab);
}

/* ============================================================================
 * Test 2: RMSNorm (incl. 29k outlier), RoPE, GLU, DW Conv1d + BN + SiLU
 * ============================================================================ */

static void test_basic_ops(void) {
    /* RMSNorm with 29,000 outlier & Cohere eps = 2^-32 */
    const uint32_t rows = 16u, dim = 128u;
    const float eps = 2.3283064365386963e-10f; /* 2^-32 */
    float x[rows * dim], w[dim], got[rows * dim], ref[rows * dim];
    fill_rand(x, rows * dim, 2.0f);
    fill_rand(w, dim, 1.5f);
    x[3u * dim + 17u] = 29000.0f;
    x[7u * dim + 64u] = -28543.25f;

    roar_rms_norm_rows_f32(x, w, eps, rows, dim, got);
    for (uint32_t r = 0u; r < rows; r++) {
        double ss = 0.0;
        for (uint32_t i = 0u; i < dim; i++) {
            double v = (double)x[r * dim + i];
            ss += v * v;
        }
        float inv = (float)(1.0 / sqrt(ss / (double)dim + (double)eps));
        for (uint32_t i = 0u; i < dim; i++) ref[r * dim + i] = x[r * dim + i] * inv * w[i];
    }
    float d_rms = max_abs_diff(got, ref, rows * dim);
    ASSERT_TRUE(d_rms < 1e-5f, "rms_norm max_abs < 1e-5");
    printf("  [PASS] rms_norm (incl. 29,000 outlier, eps=2^-32) diff=%.2e\n", (double)d_rms);

    /* NeoX RoPE */
    const uint32_t T = 19u, nh = 4u, hd = 32u;
    float cos_t[T * hd], sin_t[T * hd], rx[T * nh * hd], rx_ref[T * nh * hd];
    fill_rand(rx, T * nh * hd, 1.5f);
    memcpy(rx_ref, rx, sizeof(rx));
    roar_fill_rope_tables_f32(10000.0f, hd, 5u, T, cos_t, sin_t);
    roar_apply_rope_neox_inplace_f32(rx, cos_t, sin_t, T, nh, hd);
    for (uint32_t t = 0u; t < T; t++) {
        for (uint32_t i = 0u; i < hd / 2u; i++) {
            double inv_f = 1.0 / pow(10000.0, (double)(2u * i) / (double)hd);
            double ang = (double)(5u + t) * inv_f;
            float c = (float)cos(ang), s = (float)sin(ang);
            for (uint32_t h = 0u; h < nh; h++) {
                float *row = rx_ref + (t * nh + h) * hd;
                float x0 = row[i], x1 = row[i + hd / 2u];
                row[i] = x0 * c - x1 * s;
                row[i + hd / 2u] = x0 * s + x1 * c;
            }
        }
    }
    float d_rope = max_abs_diff(rx, rx_ref, T * nh * hd);
    ASSERT_TRUE(d_rope < 1e-5f, "rope max_abs < 1e-5");
    printf("  [PASS] rope_neox diff=%.2e\n", (double)d_rope);

    /* GLU */
    float gx[T * 2u * dim], g_got[T * dim], g_ref[T * dim];
    fill_rand(gx, T * 2u * dim, 4.0f);
    roar_glu_rows_f32(gx, T, dim, g_got);
    for (uint32_t r = 0u; r < T; r++) {
        for (uint32_t c = 0u; c < dim; c++) {
            float a = gx[r * 2u * dim + c];
            float b = gx[r * 2u * dim + dim + c];
            g_ref[r * dim + c] = a * (1.0f / (1.0f + expf(-b)));
        }
    }
    float d_glu = max_abs_diff(g_got, g_ref, T * dim);
    ASSERT_TRUE(d_glu < 1e-5f, "glu max_abs < 1e-5");
    printf("  [PASS] glu_rows diff=%.2e\n", (double)d_glu);

    /* DW Conv1d + folded BN + SiLU (k=9, t_valid < t_len) */
    const uint32_t C = 64u, K = 9u, t_len = 23u, t_valid = 17u;
    float cx[t_len * C], cw[C * K], cb[C], ca[C], cbeta[C], cy[t_len * C], cy_ref[t_len * C];
    fill_rand(cx, t_len * C, 1.5f);
    fill_rand(cw, C * K, 0.5f);
    fill_rand(cb, C, 0.3f);
    fill_rand(ca, C, 1.2f);
    fill_rand(cbeta, C, 0.4f);
    memset(cy, 0x7f, sizeof(cy));
    memset(cy_ref, 0, sizeof(cy_ref));
    roar_dw_conv1d_bn_silu_f32(cx, cw, cb, ca, cbeta, t_len, t_valid, C, K, cy);
    uint32_t pad = (K - 1u) / 2u;
    for (uint32_t t = 0u; t < t_valid; t++) {
        for (uint32_t c = 0u; c < C; c++) {
            float acc = cb[c];
            for (uint32_t j = 0u; j < K; j++) {
                int32_t ti = (int32_t)t + (int32_t)j - (int32_t)pad;
                if (ti < 0 || ti >= (int32_t)t_valid) continue;
                acc += cw[c * K + j] * cx[(uint32_t)ti * C + c];
            }
            float y = acc * ca[c] + cbeta[c];
            cy_ref[t * C + c] = y / (1.0f + expf(-y));
        }
    }
    float d_dw = max_abs_diff(cy, cy_ref, t_len * C);
    ASSERT_TRUE(d_dw < 1e-5f, "dw_conv1d max_abs < 1e-5");
    printf("  [PASS] dw_conv1d_bn_silu (k=9, tv=%u/%u) diff=%.2e\n", t_valid, t_len, (double)d_dw);
}

/* ============================================================================
 * Test 3: PhraseBoost raw AC trie (all cases from phrase_boost.rs + edge cases)
 * ============================================================================ */

typedef struct {
    RoarPhraseBoostHeaderWire hdr;
    RoarPhraseBoostNodeWire   nodes[64];
    RoarPhraseBoostEdgeWire   edges[64];
    uint8_t                   wire[16 + 64 * 16 + 64 * 8];
    uint32_t                  wire_len;
} test_pb_t;

static void pb_build_wire(
    test_pb_t *pb,
    const int32_t *const *terms,
    const uint32_t *lens,
    uint32_t n_terms,
    float score,
    int32_t eos_id) {
    memset(pb, 0, sizeof(*pb));
    uint8_t term_flag[64] = {0};
    int32_t ch_tok[64][16];
    uint32_t ch_tgt[64][16];
    uint32_t ch_len[64] = {0};
    uint32_t n_nodes = 1u;

    for (uint32_t ti = 0u; ti < n_terms; ti++) {
        if (lens[ti] == 0u) continue;
        uint32_t s = 0u;
        for (uint32_t p = 0u; p < lens[ti]; p++) {
            int32_t tok = terms[ti][p];
            int found = -1;
            for (uint32_t j = 0u; j < ch_len[s]; j++) {
                if (ch_tok[s][j] == tok) { found = (int)ch_tgt[s][j]; break; }
            }
            if (found >= 0) {
                s = (uint32_t)found;
            } else {
                uint32_t id = n_nodes++;
                pb->nodes[id].earned = pb->nodes[s].earned + ((s == 0u) ? 0.0f : score);
                uint32_t pos = ch_len[s];
                while (pos > 0u && ch_tok[s][pos - 1u] > tok) {
                    ch_tok[s][pos] = ch_tok[s][pos - 1u];
                    ch_tgt[s][pos] = ch_tgt[s][pos - 1u];
                    pos--;
                }
                ch_tok[s][pos] = tok;
                ch_tgt[s][pos] = id;
                ch_len[s]++;
                s = id;
            }
        }
        term_flag[s] = 1u;
    }

    /* BFS fail links & locked bonuses */
    uint32_t q[64], qh = 0u, qt = 0u;
    for (uint32_t j = 0u; j < ch_len[0]; j++) {
        uint32_t c = ch_tgt[0][j];
        pb->nodes[c].fail = 0u;
        pb->nodes[c].locked = term_flag[c] ? pb->nodes[c].earned : 0.0f;
        q[qt++] = c;
    }
    while (qh < qt) {
        uint32_t u = q[qh++];
        for (uint32_t j = 0u; j < ch_len[u]; j++) {
            int32_t tok = ch_tok[u][j];
            uint32_t v = ch_tgt[u][j];
            uint32_t f = pb->nodes[u].fail;
            uint32_t tgt = 0u;
            int hit = 0;
            for (;;) {
                for (uint32_t k = 0u; k < ch_len[f]; k++) {
                    if (ch_tok[f][k] == tok) { tgt = ch_tgt[f][k]; hit = 1; break; }
                }
                if (hit || f == 0u) break;
                f = pb->nodes[f].fail;
            }
            pb->nodes[v].fail = (uint16_t)((hit && tgt != v) ? tgt : 0u);
            pb->nodes[v].locked = term_flag[v] ? pb->nodes[v].earned : pb->nodes[u].locked;
            q[qt++] = v;
        }
    }

    uint32_t n_edges = 0u;
    for (uint32_t i = 0u; i < n_nodes; i++) {
        pb->nodes[i].child_off = (uint16_t)n_edges;
        pb->nodes[i].child_len = (uint16_t)ch_len[i];
        for (uint32_t j = 0u; j < ch_len[i]; j++) {
            pb->edges[n_edges].token = ch_tok[i][j];
            pb->edges[n_edges].target = ch_tgt[i][j];
            n_edges++;
        }
    }
    pb->hdr.n_nodes = n_nodes;
    pb->hdr.n_edges = n_edges;
    pb->hdr.eos_id = eos_id;
    memcpy(pb->wire, &pb->hdr, sizeof(pb->hdr));
    memcpy(pb->wire + sizeof(pb->hdr), pb->nodes, n_nodes * sizeof(RoarPhraseBoostNodeWire));
    memcpy(pb->wire + sizeof(pb->hdr) + n_nodes * sizeof(RoarPhraseBoostNodeWire),
           pb->edges, n_edges * sizeof(RoarPhraseBoostEdgeWire));
    pb->wire_len = (uint32_t)(sizeof(pb->hdr) + n_nodes * sizeof(RoarPhraseBoostNodeWire) +
                              n_edges * sizeof(RoarPhraseBoostEdgeWire));
}

static void assert_pick_both(
    const test_pb_t *pb,
    const float *base_logits,
    uint32_t vocab,
    int32_t eos_id,
    uint32_t init_st,
    int32_t want_tok,
    uint32_t want_st,
    const char *label) {
    uint32_t seen[4] = {0};
    int32_t ttok[64];
    float tval[64];
    roar_phrase_boost_scratch_t sc = { seen, 4u, ttok, tval, 64u };

    float l1[64], l2[64];
    memcpy(l1, base_logits, vocab * sizeof(float));
    memcpy(l2, base_logits, vocab * sizeof(float));

    uint32_t st1 = init_st, st2 = init_st;
    int32_t got1 = roar_phrase_boost_pick(l1, vocab, eos_id, &pb->hdr, pb->nodes, pb->edges, &st1, &sc);
    int32_t got2 = roar_phrase_boost_pick(l2, vocab, eos_id, &pb->hdr, pb->nodes, pb->edges, &st2, NULL);

    ASSERT_TRUE(got1 == want_tok && st1 == want_st, label);
    ASSERT_TRUE(got2 == want_tok && st2 == want_st, label);
    /* Verify logits were completely restored & bitset left all-zero */
    ASSERT_TRUE(memcmp(l1, base_logits, vocab * sizeof(float)) == 0, "logits restored");
    ASSERT_TRUE(seen[0] == 0u && seen[1] == 0u, "seen_bits cleared");
}

static void test_phrase_boost(void) {
    /* 1. Multi-token unfinished rollback + EOS guard: [1, 2, 3], score=5.0, eos=5 */
    {
        const int32_t t0[] = { 1, 2, 3 };
        const int32_t *terms[] = { t0 };
        const uint32_t lens[] = { 3u };
        test_pb_t pb;
        pb_build_wire(&pb, terms, lens, 1u, 5.0f, 5);
        uint32_t s1 = roar_phrase_boost_next(&pb.hdr, pb.nodes, pb.edges, 0u, 1);
        uint32_t s2 = roar_phrase_boost_next(&pb.hdr, pb.nodes, pb.edges, s1, 2);
        uint32_t s3 = roar_phrase_boost_next(&pb.hdr, pb.nodes, pb.edges, s2, 3);
        ASSERT_TRUE(s1 != 0u && s2 != 0u && s3 != 0u, "states non-root");

        /* At s2: token 3 gets +5, others -5; if token 4 has logit 9.0, 4+0-5=4.0 < 3+10-5=5.0 => picks 3! */
        float l_ext[6] = { 0.0f, 0.0f, 0.0f, 0.0f, 9.0f, 0.0f };
        assert_pick_both(&pb, l_ext, 6u, 5, s2, 3, s3, "unfinished extends wins over +9 rival");

        /* At s2: EOS guard -> if unbiased plain == eos (5), return eos immediately and keep state */
        float l_eos[6] = { 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 2.0f };
        assert_pick_both(&pb, l_eos, 6u, 5, s2, 5, s2, "EOS guard preserves EOS & state");

        /* At s3 (terminal): earned=10, locked=10 => base=0, no bonus/penalty */
        float l_term[6] = { 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f };
        assert_pick_both(&pb, l_term, 6u, 5, s3, 4, 0u, "terminal keeps locked bonus");
    }

    /* 2. Failure-link overlap: [1, 2, 3] and [2, 4], score=5.0, eos=0 */
    {
        const int32_t t0[] = { 1, 2, 3 };
        const int32_t t1[] = { 2, 4 };
        const int32_t *terms[] = { t0, t1 };
        const uint32_t lens[] = { 3u, 2u };
        test_pb_t pb;
        pb_build_wire(&pb, terms, lens, 2u, 5.0f, 0);
        uint32_t a1 = roar_phrase_boost_next(&pb.hdr, pb.nodes, pb.edges, 0u, 1);
        uint32_t a2 = roar_phrase_boost_next(&pb.hdr, pb.nodes, pb.edges, a1, 2);
        uint32_t tgt_24 = roar_phrase_boost_next(&pb.hdr, pb.nodes, pb.edges,
                            roar_phrase_boost_next(&pb.hdr, pb.nodes, pb.edges, 0u, 2), 4);
        /* At a2: token 3 gets +5, token 4 gets 0, token 1/2 get -5!
         * With l[1]=4.0, l[4]=0.0 => 4 beats 1 (0.0 > -1.0) and transitions to [2,4]! */
        float l_ov[5] = { -10.0f, 4.0f, 4.0f, -6.0f, 0.0f };
        assert_pick_both(&pb, l_ov, 5u, 0, a2, 4, tgt_24, "failure-link overlap preserves earned bonus");
    }

    /* 3. Prefix sharing & unfinished extension after completed prefix: [1, 2], [1, 2, 3, 4] */
    {
        const int32_t t0[] = { 1, 2 };
        const int32_t t1[] = { 1, 2, 3, 4 };
        const int32_t *terms[] = { t0, t1 };
        const uint32_t lens[] = { 2u, 4u };
        test_pb_t pb;
        pb_build_wire(&pb, terms, lens, 2u, 5.0f, 5);
        uint32_t s1 = roar_phrase_boost_next(&pb.hdr, pb.nodes, pb.edges, 0u, 1);
        uint32_t s2 = roar_phrase_boost_next(&pb.hdr, pb.nodes, pb.edges, s1, 2);
        uint32_t s3 = roar_phrase_boost_next(&pb.hdr, pb.nodes, pb.edges, s2, 3);
        uint32_t s4 = roar_phrase_boost_next(&pb.hdr, pb.nodes, pb.edges, s3, 4);
        /* At s3: earned=10, locked=5 => breaking gives -5, extending to 4 gives +5 (diff=10) */
        float l3[6] = { 0.0f, 0.0f, 9.5f, 0.0f, 0.0f, -1.0f };
        assert_pick_both(&pb, l3, 6u, 5, s3, 4, s4, "unfinished after completed prefix");
    }

    /* 4. Negative zero, ties (first index wins), NaN safety, -INFINITY */
    {
        test_pb_t pb;
        memset(&pb, 0, sizeof(pb));
        pb.hdr.n_nodes = 1u; /* empty trie */
        float neg0 = -0.0f;
        float pos0 = +0.0f;
        float nanv = NAN;
        float ninf = -INFINITY;
        float l[6] = { nanv, ninf, neg0, pos0, -0.0f, nanv };
        ASSERT_TRUE(roar_argmax_f32(l, 6u) == 2, "-0.0 == +0.0, first index wins, NaN < -inf");
        ASSERT_TRUE(roar_argmax_f32_skip_eos(l, 6u, 2) == 3, "skip eos finds next tied +0.0");

        /* All -inf except NaN: real -inf must beat NaN */
        float l2[3] = { nanv, ninf, nanv };
        ASSERT_TRUE(roar_argmax_f32(l2, 3u) == 1, "-inf beats NaN");
    }

    printf("  [PASS] phrase_boost (all phrase_boost.rs cases, EOS guard, -0.0/ties/NaN)\n");
}

/* ============================================================================
 * Test 4: Synthetic 2-layer Encoder + 1-layer Decoder end-to-end
 * ============================================================================ */

static void alloc_f32_mat(
    uint8_t *slab, uint64_t *off, RoarMatDesc *d, uint32_t rows, uint32_t cols, float scale) {
    *off = ROAR_ALIGN_UP(*off, 128u);
    float *p = (float *)(slab + *off);
    fill_rand(p, (size_t)rows * cols, scale);
    d->slab_id = 0u;
    d->qs_off = (uint32_t)*off;
    d->sc_off = 0u;
    d->rows = rows;
    d->cols = cols;
    d->row_stride = cols * 4u;
    d->sc_stride = 0u;
    d->dtype = ROAR_DTYPE_F32;
    *off += (uint64_t)rows * cols * 4u;
}

static void alloc_f32_vec(
    uint8_t *slab, uint64_t *off, RoarVecDesc *v, uint32_t len, float scale, float base) {
    *off = ROAR_ALIGN_UP(*off, 128u);
    float *p = (float *)(slab + *off);
    for (uint32_t i = 0u; i < len; i++) p[i] = base + rand_f32(scale);
    v->slab_id = 0u;
    v->off = (uint32_t)*off;
    v->len = len;
    v->dtype = ROAR_DTYPE_F32;
    *off += (uint64_t)len * 4u;
}

static void test_synthetic_cohere_e2e(void) {
    stub_init_lut();

    const uint32_t n_mels = 16u, sc = 8u, sk = 3u, stride = 2u, n_st = 3u;
    const uint32_t f_out = roar_subsample_length(n_mels, n_st, sk, stride);
    const uint32_t flat_dim = sc * f_out;
    const uint32_t ed = 16u, ed_ff = 32u, enh = 2u, ehd = 8u, enc_k = 9u;
    const uint32_t dd = 16u, dd_ff = 32u, dnh = 4u, dnkv = 2u, dhd = 4u;
    const uint32_t vocab = 32u, max_enc = 16u, max_ctx = 32u;
    const int32_t eos_id = 3;

    uint32_t w_cap = 4u * 1024u * 1024u;
    uint32_t s_cap = 4u * 1024u * 1024u;
    uint8_t *w_slab = (uint8_t *)calloc(1u, w_cap);
    uint8_t *s_slab = (uint8_t *)calloc(1u, s_cap);
    uint64_t off = 0u;

    RoarCohereModelDesc m;
    memset(&m, 0, sizeof(m));
    m.slab_va[0] = (uint64_t)(uintptr_t)w_slab;
    m.n_slabs = 1u;
    m.session_slab_va = (uint64_t)(uintptr_t)s_slab;
    m.session_slab_bytes = s_cap;

    m.enc_n_layers = 2u;
    m.enc_d_model = ed;
    m.enc_n_heads = enh;
    m.enc_head_dim = ehd;
    m.enc_d_ff = ed_ff;
    m.enc_conv_kernel = enc_k;
    m.sub_n_stages = n_st;
    m.sub_channels = sc;
    m.sub_kernel = sk;
    m.sub_stride = stride;
    m.n_mels = n_mels;
    m.max_enc_frames = max_enc;
    m.enc_ffn_scale = 0.5f;
    m.enc_rms_eps = 2.3283064365386963e-10f;
    m.enc_rope_theta = 10000.0f;

    m.dec_n_layers = 1u;
    m.dec_d_model = dd;
    m.dec_n_heads = dnh;
    m.dec_n_kv_heads = dnkv;
    m.dec_head_dim = dhd;
    m.dec_d_ff = dd_ff;
    m.vocab_size = vocab;
    m.max_ctx = max_ctx;
    m.dec_rms_eps = 2.3283064365386963e-10f;
    m.dec_rope_theta = 10000.0f;
    m.eos_id = eos_id;

    alloc_f32_vec(w_slab, &off, &m.conv0_w, sc * sk * sk, 0.2f, 0.0f);
    alloc_f32_vec(w_slab, &off, &m.conv0_b, sc, 0.1f, 0.0f);
    for (uint32_t st = 0u; st < n_st - 1u; st++) {
        alloc_f32_vec(w_slab, &off, &m.dw_w[st], sc * sk * sk, 0.2f, 0.0f);
        alloc_f32_vec(w_slab, &off, &m.dw_b[st], sc, 0.1f, 0.0f);
        alloc_f32_vec(w_slab, &off, &m.pw_w[st], sc * sc, 0.2f, 0.0f);
        alloc_f32_vec(w_slab, &off, &m.pw_b[st], sc, 0.1f, 0.0f);
    }
    alloc_f32_mat(w_slab, &off, &m.pre_out_w, ed, flat_dim, 0.2f);
    alloc_f32_vec(w_slab, &off, &m.pre_out_b, ed, 0.05f, 0.0f);

    for (uint32_t il = 0u; il < m.enc_n_layers; il++) {
        RoarCohereEncLayerDesc *b = &m.enc_layers[il];
        alloc_f32_vec(w_slab, &off, &b->norm_ff1, ed, 0.1f, 1.0f);
        alloc_f32_vec(w_slab, &off, &b->norm_attn, ed, 0.1f, 1.0f);
        alloc_f32_vec(w_slab, &off, &b->attn_q_norm, ehd, 0.1f, 1.0f);
        alloc_f32_vec(w_slab, &off, &b->attn_k_norm, ehd, 0.1f, 1.0f);
        alloc_f32_vec(w_slab, &off, &b->norm_conv, ed, 0.1f, 1.0f);
        alloc_f32_vec(w_slab, &off, &b->norm_ff2, ed, 0.1f, 1.0f);

        alloc_f32_mat(w_slab, &off, &b->ff1_gate_w, ed_ff, ed, 0.15f);
        alloc_f32_mat(w_slab, &off, &b->ff1_up_w,   ed_ff, ed, 0.15f);
        alloc_f32_mat(w_slab, &off, &b->ff1_down_w, ed, ed_ff, 0.15f);
        alloc_f32_vec(w_slab, &off, &b->ff1_gate_b, ed_ff, 0.05f, 0.0f);
        alloc_f32_vec(w_slab, &off, &b->ff1_up_b,   ed_ff, 0.05f, 0.0f);
        alloc_f32_vec(w_slab, &off, &b->ff1_down_b, ed, 0.05f, 0.0f);

        alloc_f32_mat(w_slab, &off, &b->attn_q_w, ed, ed, 0.15f);
        alloc_f32_mat(w_slab, &off, &b->attn_k_w, ed, ed, 0.15f);
        alloc_f32_mat(w_slab, &off, &b->attn_v_w, ed, ed, 0.15f);
        alloc_f32_mat(w_slab, &off, &b->attn_out_w, ed, ed, 0.15f);
        alloc_f32_vec(w_slab, &off, &b->attn_out_b, ed, 0.05f, 0.0f);

        alloc_f32_mat(w_slab, &off, &b->conv_pw1_w, 2u * ed, ed, 0.15f);
        alloc_f32_mat(w_slab, &off, &b->conv_pw2_w, ed, ed, 0.15f);
        alloc_f32_vec(w_slab, &off, &b->conv_pw1_b, 2u * ed, 0.05f, 0.0f);
        alloc_f32_vec(w_slab, &off, &b->conv_pw2_b, ed, 0.05f, 0.0f);
        alloc_f32_vec(w_slab, &off, &b->conv_dw_w, ed * enc_k, 0.2f, 0.0f);
        alloc_f32_vec(w_slab, &off, &b->conv_dw_b, ed, 0.05f, 0.0f);
        alloc_f32_vec(w_slab, &off, &b->conv_bn_alpha, ed, 0.2f, 1.0f);
        alloc_f32_vec(w_slab, &off, &b->conv_bn_beta, ed, 0.05f, 0.0f);

        alloc_f32_mat(w_slab, &off, &b->ff2_gate_w, ed_ff, ed, 0.15f);
        alloc_f32_mat(w_slab, &off, &b->ff2_up_w,   ed_ff, ed, 0.15f);
        alloc_f32_mat(w_slab, &off, &b->ff2_down_w, ed, ed_ff, 0.15f);
        alloc_f32_vec(w_slab, &off, &b->ff2_gate_b, ed_ff, 0.05f, 0.0f);
        alloc_f32_vec(w_slab, &off, &b->ff2_up_b,   ed_ff, 0.05f, 0.0f);
        alloc_f32_vec(w_slab, &off, &b->ff2_down_b, ed, 0.05f, 0.0f);
    }

    alloc_f32_vec(w_slab, &off, &m.enc_final_norm, ed, 0.1f, 1.0f);
    alloc_f32_mat(w_slab, &off, &m.enc_dec_proj, dd, ed, 0.15f);
    alloc_f32_mat(w_slab, &off, &m.dec_embed, vocab, dd, 0.25f);
    alloc_f32_vec(w_slab, &off, &m.dec_final_norm, dd, 0.1f, 1.0f);

    RoarCohereDecLayerDesc *db = &m.dec_layers[0];
    alloc_f32_vec(w_slab, &off, &db->norm_self, dd, 0.1f, 1.0f);
    alloc_f32_vec(w_slab, &off, &db->self_q_norm, dhd, 0.1f, 1.0f);
    alloc_f32_vec(w_slab, &off, &db->self_k_norm, dhd, 0.1f, 1.0f);
    alloc_f32_vec(w_slab, &off, &db->norm_cross, dd, 0.1f, 1.0f);
    alloc_f32_vec(w_slab, &off, &db->cross_q_norm, dhd, 0.1f, 1.0f);
    alloc_f32_vec(w_slab, &off, &db->cross_k_norm, dhd, 0.1f, 1.0f);
    alloc_f32_vec(w_slab, &off, &db->norm_ff, dd, 0.1f, 1.0f);

    alloc_f32_mat(w_slab, &off, &db->self_q_w, dd, dd, 0.15f);
    alloc_f32_mat(w_slab, &off, &db->self_k_w, dnkv * dhd, dd, 0.15f);
    alloc_f32_mat(w_slab, &off, &db->self_v_w, dnkv * dhd, dd, 0.15f);
    alloc_f32_mat(w_slab, &off, &db->self_out_w, dd, dd, 0.15f);

    alloc_f32_mat(w_slab, &off, &db->cross_q_w, dd, dd, 0.15f);
    alloc_f32_mat(w_slab, &off, &db->cross_k_w, dd, dd, 0.15f);
    alloc_f32_mat(w_slab, &off, &db->cross_v_w, dd, dd, 0.15f);
    alloc_f32_mat(w_slab, &off, &db->cross_out_w, dd, dd, 0.15f);

    alloc_f32_mat(w_slab, &off, &db->ff_gate_w, dd_ff, dd, 0.15f);
    alloc_f32_mat(w_slab, &off, &db->ff_up_w,   dd_ff, dd, 0.15f);
    alloc_f32_mat(w_slab, &off, &db->ff_down_w, dd, dd_ff, 0.15f);
    ASSERT_TRUE(off <= w_cap, "weight slab fits");

    /* Run encoder with DUMP_LAYERS */
    const uint32_t n_mel_frames = 80u, n_mel_valid = 65u;
    float *mel = (float *)malloc((size_t)n_mels * n_mel_frames * sizeof(float));
    fill_rand(mel, (size_t)n_mels * n_mel_frames, 1.0f);

    float enc_dump[4096];
    RoarCohereEncodeIn ein;
    RoarCohereEncodeOut eout;
    memset(&ein, 0, sizeof(ein));
    ein.dump_va = (uint64_t)(uintptr_t)enc_dump;
    ein.dump_cap_bytes = sizeof(enc_dump);
    ein.n_mel_frames = n_mel_frames;
    ein.n_mel_valid = n_mel_valid;
    ein.flags = ROAR_ENC_FLAG_DUMP_LAYERS;

    int32_t rc = roar_op_cohere_encode(&ein, &m, mel, &eout);
    ASSERT_TRUE(rc == 0 && eout.status == 0, "cohere encode ok");
    uint32_t tv = roar_subsample_length(n_mel_valid, n_st, sk, stride);
    ASSERT_TRUE(eout.t_valid == tv, "encode t_valid matches");
    /* Expect stem + 2 layers + enc_out = 4 tensors of size tv * ed */
    uint64_t want_dump = (uint64_t)(4u * tv * ed) * sizeof(float);
    ASSERT_TRUE(eout.dump_written_bytes == want_dump, "encode dump_written_bytes exact");

    /* Run chunked K=4 + K=4 decode and verify exact match with 1-step-at-a-time decode */
    float logits_k4[8 * vocab];
    float logits_k1[8 * vocab];
    int32_t toks_k4[8], toks_k1[8];
    uint32_t n_gen_k4 = 0u, n_gen_k1 = 0u;

    /* Run 1-step-at-a-time first */
    {
        uint32_t n_past = 0u;
        int32_t prompt[6] = { 1, 7, 4, 5, 2, 8 };
        for (uint32_t step = 0u; step < 8u; step++) {
            RoarCohereDecodeIn din;
            RoarCohereDecodeOut dout;
            memset(&din, 0, sizeof(din));
            din.logits_dump_va = (uint64_t)(uintptr_t)(logits_k1 + step * vocab);
            din.logits_dump_cap = vocab * sizeof(float);
            din.t_valid = tv;
            din.n_past = n_past;
            din.max_steps = 1u;
            din.eos_id = 999; /* prevent early EOS so all 8 steps run */
            din.max_ctx = max_ctx;
            din.flags = ROAR_DEC_FLAG_DUMP_LOGITS;
            if (step == 0u) {
                din.flags |= ROAR_DEC_FLAG_FIRST_CHUNK;
                din.prompt_len = 6u;
                memcpy(din.prompt_tokens, prompt, sizeof(prompt));
            } else {
                din.prompt_len = 1u;
                din.prompt_tokens[0] = toks_k1[n_gen_k1 - 1u];
            }
            rc = roar_op_cohere_decode_chunk(&din, &m, NULL, 0u, &dout);
            ASSERT_TRUE(rc == 0 && dout.status == 0 && dout.n_generated == 1u, "k=1 step ok");
            ASSERT_TRUE(dout.logits_written_steps == 1u, "k=1 logits dumped");
            toks_k1[n_gen_k1++] = dout.tokens[0];
            n_past = dout.new_n_past;
        }
    }

    /* Run K=4 chunk 0 + K=4 chunk 1 */
    {
        int32_t prompt[6] = { 1, 7, 4, 5, 2, 8 };
        RoarCohereDecodeIn din;
        RoarCohereDecodeOut dout;
        memset(&din, 0, sizeof(din));
        din.logits_dump_va = (uint64_t)(uintptr_t)logits_k4;
        din.logits_dump_cap = 4u * vocab * sizeof(float);
        din.t_valid = tv;
        din.max_steps = 4u;
        din.eos_id = 999;
        din.max_ctx = max_ctx;
        din.flags = ROAR_DEC_FLAG_FIRST_CHUNK | ROAR_DEC_FLAG_DUMP_LOGITS;
        din.prompt_len = 6u;
        memcpy(din.prompt_tokens, prompt, sizeof(prompt));

        rc = roar_op_cohere_decode_chunk(&din, &m, NULL, 0u, &dout);
        ASSERT_TRUE(rc == 0 && dout.status == 0 && dout.n_generated == 4u, "k=4 chunk 0 ok");
        ASSERT_TRUE(dout.logits_written_steps == 4u && dout.new_n_past == 9u, "k=4 chunk 0 meta");
        for (uint32_t i = 0u; i < 4u; i++) toks_k4[n_gen_k4++] = dout.tokens[i];

        uint32_t cur_past = dout.new_n_past;
        memset(&din, 0, sizeof(din));
        din.logits_dump_va = (uint64_t)(uintptr_t)(logits_k4 + 4u * vocab);
        din.logits_dump_cap = 4u * vocab * sizeof(float);
        din.t_valid = tv;
        din.n_past = cur_past;
        din.max_steps = 4u;
        din.eos_id = 999;
        din.max_ctx = max_ctx;
        din.flags = ROAR_DEC_FLAG_DUMP_LOGITS;
        din.prompt_len = 1u;
        din.prompt_tokens[0] = toks_k4[n_gen_k4 - 1u];

        rc = roar_op_cohere_decode_chunk(&din, &m, NULL, 0u, &dout);
        ASSERT_TRUE(rc == 0 && dout.status == 0 && dout.n_generated == 4u, "k=4 chunk 1 ok");
        ASSERT_TRUE(dout.logits_written_steps == 4u && dout.new_n_past == 13u, "k=4 chunk 1 meta");
        for (uint32_t i = 0u; i < 4u; i++) toks_k4[n_gen_k4++] = dout.tokens[i];
    }

    ASSERT_TRUE(memcmp(toks_k4, toks_k1, sizeof(toks_k1)) == 0, "k=4 chunked == k=1 tokens");
    float d_log = max_abs_diff(logits_k4, logits_k1, 8u * vocab);
    ASSERT_TRUE(d_log == 0.0f, "k=4 chunked == k=1 exact logits");

    /* Verify PhraseBoost upload + persistence across chunks */
    {
        const int32_t t0[] = { toks_k1[0], (toks_k1[1] + 1) % (int32_t)vocab };
        const int32_t *terms[] = { t0 };
        const uint32_t lens[] = { 2u };
        test_pb_t pb;
        pb_build_wire(&pb, terms, lens, 1u, 100.0f, eos_id);

        RoarCohereDecodeIn din;
        RoarCohereDecodeOut dout;
        memset(&din, 0, sizeof(din));
        din.t_valid = tv;
        din.max_steps = 2u;
        din.eos_id = eos_id;
        din.max_ctx = max_ctx;
        din.flags = ROAR_DEC_FLAG_FIRST_CHUNK | ROAR_DEC_FLAG_UPLOAD_BOOST | ROAR_DEC_FLAG_USE_BOOST;
        din.prompt_len = 6u;
        int32_t prompt[6] = { 1, 7, 4, 5, 2, 8 };
        memcpy(din.prompt_tokens, prompt, sizeof(prompt));

        rc = roar_op_cohere_decode_chunk(&din, &m, pb.wire, pb.wire_len, &dout);
        ASSERT_TRUE(rc == 0 && dout.status == 0, "boosted chunk 0 ok");
        ASSERT_TRUE(dout.n_generated == 2u, "boosted chunk generated 2");
        ASSERT_TRUE(dout.tokens[0] == t0[0] && dout.tokens[1] == t0[1], "boosted term forced on step 1");
    }

    printf("  [PASS] synthetic 2L-enc + 1L-dec e2e (DUMP_LAYERS, DUMP_LOGITS, K=4==K=1 diff=%.2e, boost upload)\n",
           (double)d_log);

    free(mel);
    free(w_slab);
    free(s_slab);
}

int main(void) {
    printf("=== test_cohere_ops ===\n");
    test_stem_tiling();
    test_basic_ops();
    test_phrase_boost();
    test_synthetic_cohere_e2e();
    printf("ALL TESTS PASSED\n");
    return 0;
}
