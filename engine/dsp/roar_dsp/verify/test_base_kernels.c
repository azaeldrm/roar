/* SPDX-License-Identifier: MIT
 * Host-simulation unit test suite for Roar DSP base kernels:
 *   - roar_math.inc (FP16 <-> FP32 subnormals, expf/sqrtf/cosf/sinf)
 *   - roar_udma.inc (roar_udma_copy_test roundtrip)
 *   - roar_q8_hvx.inc (roar_q8_gemv_f32 l2fetch & UDMA, embed lookup, dec KV store + GQA/MHA attn)
 *   - roar_hmx_f16.inc (HMX FP16 GEMM w/ 29,000 outlier + 41% subnormal scales, fused SwiGLU)
 *   - roar_hmx_attn.inc (bidirectional FlashAttention Nano & 2B shapes)
 *
 * Compile:
 *   cc -O2 -pthread -Wall -Wextra -Wno-unused-function -Wno-psabi -Werror \
 *      -DROAR_HMX_HOST_SIM=1 -DROAR_HOST_UDMA_EMU=1 \
 *      -Iengine/dsp/roar_dsp engine/dsp/roar_dsp/verify/test_base_kernels.c -o test_base_kernels -lm
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../roar_internal.h"
#include "../roar_layout.inc"
#include "../roar_math.inc"
#include "../roar_udma.inc"
#include "../roar_workers.inc"
#include "../roar_q8_hvx.inc"
#include "../roar_hmx_f16.inc"
#include "../roar_hmx_attn.inc"
#include "../roar_speech_ops.inc"
#include "../roar_whisper_enc.inc"
#include "../roar_whisper_dec.inc"

/* Deterministic PRNG (xorshift64*) */
static uint64_t g_rng = 0x123456789abcdef0ull;

static uint32_t rng_u32(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1Dull) >> 32);
}

static float rng_f32(float lo, float hi) {
    float u = (float)(rng_u32() & 0x00ffffffu) / (float)0x01000000u;
    return lo + (hi - lo) * u;
}

static uint32_t align_up(uint32_t v, uint32_t a) {
    return (v + (a - 1u)) & ~(a - 1u);
}

static int check_finite_f32(const float *buf, size_t n, const char *name) {
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(buf[i])) {
            fprintf(stderr, "FAIL [%s]: non-finite at idx %zu (%f)\n", name, i, (double)buf[i]);
            return 0;
        }
    }
    return 1;
}

static double rel_l2_f64(const float *got, const double *ref, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    if (den == 0.0) return sqrt(num);
    return sqrt(num / den);
}

static double max_abs_f64(const float *got, const double *ref, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)got[i] - ref[i]);
        if (d > m) m = d;
    }
    return m;
}

typedef struct {
    uint8_t  *qs;
    uint16_t *sc;
    uint32_t  rows;
    uint32_t  cols;
    uint32_t  row_stride;
    uint32_t  sc_stride; /* bytes */
} q8_mat_t;

static q8_mat_t alloc_q8_mat(uint32_t rows, uint32_t cols, int with_subnormals, int with_neg128) {
    q8_mat_t m;
    m.rows = rows;
    m.cols = cols;
    m.row_stride = align_up(cols, 128u);
    uint32_t n_grp = (cols + 31u) / 32u;
    m.sc_stride = align_up(n_grp * 2u, 128u);
    void *qs = NULL, *sc = NULL;
    if (posix_memalign(&qs, 128u, (size_t)rows * m.row_stride) != 0 ||
        posix_memalign(&sc, 128u, (size_t)rows * m.sc_stride) != 0) {
        fprintf(stderr, "alloc_q8_mat failed\n");
        exit(2);
    }
    memset(qs, 0, (size_t)rows * m.row_stride);
    memset(sc, 0, (size_t)rows * m.sc_stride);
    m.qs = (uint8_t *)qs;
    m.sc = (uint16_t *)sc;

    for (uint32_t r = 0; r < rows; r++) {
        int8_t *qr = (int8_t *)(m.qs + (size_t)r * m.row_stride);
        uint16_t *sr = (uint16_t *)((uint8_t *)m.sc + (size_t)r * m.sc_stride);
        for (uint32_t g = 0; g < n_grp; g++) {
            float scale;
            if (with_subnormals && (rng_u32() % 100u) < 41u) {
                /* 41% subnormal Q8_0 scales < 2^-14 (~6.1e-5) */
                uint16_t sub = (uint16_t)(1u + (rng_u32() % 1023u));
                sr[g] = sub;
            } else {
                scale = rng_f32(0.0005f, 0.02f);
                sr[g] = roar_f32_to_f16_rne(scale);
            }
            for (uint32_t i = 0; i < 32u && (g * 32u + i) < cols; i++) {
                int32_t v = (int32_t)(rng_u32() % 255u) - 127;
                if (with_neg128 && i == 0u && ((r + g) & 7u) == 0u) {
                    v = -128;
                }
                qr[g * 32u + i] = (int8_t)v;
            }
        }
    }
    return m;
}

static void free_q8_mat(q8_mat_t *m) {
    free(m->qs);
    free(m->sc);
    m->qs = NULL;
    m->sc = NULL;
}

static void ref_q8_gemm_f64(
    const q8_mat_t *w,
    const float *x,
    uint32_t batch,
    const float *bias,
    double *y) {
    const float *lut = roar_f16_lut();
    for (uint32_t b = 0; b < batch; b++) {
        const float *xb = x + (size_t)b * w->cols;
        double *yb = y + (size_t)b * w->rows;
        for (uint32_t r = 0; r < w->rows; r++) {
            const int8_t *qr = (const int8_t *)(w->qs + (size_t)r * w->row_stride);
            const uint16_t *sr = (const uint16_t *)((const uint8_t *)w->sc + (size_t)r * w->sc_stride);
            double acc = bias ? (double)bias[r] : 0.0;
            for (uint32_t c = 0; c < w->cols; c++) {
                double wv = (double)qr[c] * (double)lut[sr[c >> 5]];
                acc += wv * (double)xb[c];
            }
            yb[r] = acc;
        }
    }
}

static int test_math(void) {
    double max_exp_rel = 0.0, max_sqrt_rel = 0.0, max_sin_abs = 0.0, max_cos_abs = 0.0;
    for (int i = -200; i <= 200; i++) {
        float x = (float)i * 0.1f;
        double re = fabs((double)roar_expf(x) - exp((double)x)) / fmax(exp((double)x), 1e-30);
        if (re > max_exp_rel) max_exp_rel = re;
        float s = roar_sinf(x), c = roar_cosf(x);
        double se = fabs((double)s - sin((double)x));
        double ce = fabs((double)c - cos((double)x));
        if (se > max_sin_abs) max_sin_abs = se;
        if (ce > max_cos_abs) max_cos_abs = ce;
    }
    for (int i = 1; i <= 200; i++) {
        float x = (float)i * 0.73f;
        double r = fabs((double)roar_sqrtf(x) - sqrt((double)x)) / sqrt((double)x);
        if (r > max_sqrt_rel) max_sqrt_rel = r;
    }
    /* Subnormal FP16 exact roundtrip */
    for (uint32_t h = 0; h < 65536u; h++) {
        if ((h & 0x7c00u) == 0x7c00u) continue; /* skip Inf/NaN */
        float f = roar_f16_to_f32_ieee((uint16_t)h);
        uint16_t h2 = roar_f32_to_f16_rne(f);
        if (h2 != (uint16_t)h) {
            fprintf(stderr, "FAIL [math]: FP16 roundtrip mismatch for 0x%04x -> %g -> 0x%04x\n", h, (double)f, h2);
            return 0;
        }
    }
    printf("PASS [math] exp_rel=%.2e sqrt_rel=%.2e sin_abs=%.2e cos_abs=%.2e f16_rt=exact\n",
           max_exp_rel, max_sqrt_rel, max_sin_abs, max_cos_abs);
    return (max_exp_rel < 1e-5 && max_sqrt_rel < 1e-6 && max_sin_abs < 1e-6 && max_cos_abs < 1e-6);
}

static int test_udma(void) {
    const uint32_t n = 300000u; /* > 128 KiB to test multi-chunk */
    uint8_t *src = (uint8_t *)malloc(n);
    uint8_t *dst = (uint8_t *)malloc(n);
    for (uint32_t i = 0; i < n; i++) {
        src[i] = (uint8_t)((i * 131u + 7u) & 0xffu);
        dst[i] = 0x5au;
    }
    int32_t rc = roar_udma_copy_test(src, dst, n);
    int ok = (rc == 0) && (memcmp(src, dst, n) == 0);
    printf("%s [udma_copy_test] n=%u rc=%d\n", ok ? "PASS" : "FAIL", n, rc);
    free(src);
    free(dst);
    return ok;
}

static int test_q8_gemv(uint32_t rows, uint32_t cols, int use_udma, const char *label) {
    q8_mat_t w = alloc_q8_mat(rows, cols, 1, 1);
    float *x = (float *)malloc((size_t)cols * sizeof(float));
    float *b = (float *)malloc((size_t)rows * sizeof(float));
    float *y = (float *)malloc((size_t)rows * sizeof(float));
    double *ref = (double *)malloc((size_t)rows * sizeof(double));
    for (uint32_t i = 0; i < cols; i++) x[i] = rng_f32(-2.0f, 2.0f);
    for (uint32_t i = 0; i < rows; i++) b[i] = rng_f32(-0.5f, 0.5f);

    roar_q8_gemv_f32(w.qs, w.sc, rows, cols, w.row_stride, w.sc_stride, x, b, y, use_udma);
    ref_q8_gemm_f64(&w, x, 1u, b, ref);

    int fin = check_finite_f32(y, rows, label);
    double rel = rel_l2_f64(y, ref, rows);
    /* Activation Q8 quantization adds ~5e-3 rel L2; allow <= 1.2e-2 */
    int ok = fin && (rel < 1.2e-2);
    printf("%s [%s] %ux%u udma=%d rel_l2=%.6f\n", ok ? "PASS" : "FAIL", label, rows, cols, use_udma, rel);

    free(x); free(b); free(y); free(ref);
    free_q8_mat(&w);
    return ok;
}

static int test_hmx_gemm(uint32_t B, uint32_t M, uint32_t K, int add_outlier, const char *label) {
    q8_mat_t w = alloc_q8_mat(M, K, 1, 1);
    float *x = (float *)malloc((size_t)B * K * sizeof(float));
    float *b = (float *)malloc((size_t)M * sizeof(float));
    float *y = (float *)malloc((size_t)B * M * sizeof(float));
    double *ref = (double *)malloc((size_t)B * M * sizeof(double));

    for (size_t i = 0; i < (size_t)B * K; i++) x[i] = rng_f32(-1.5f, 1.5f);
    if (add_outlier && B > 3u) {
        /* Adversarial Cohere 2B Layer 45 ~29,000.0 outlier row */
        x[(size_t)3u * K + 7u] = 29000.0f;
        x[(size_t)3u * K + 19u] = -28500.0f;
    }
    for (uint32_t r = 0; r < M; r++) b[r] = rng_f32(-0.5f, 0.5f);

    roar_q8_gemm_f32(w.qs, w.sc, M, K, w.row_stride, w.sc_stride, x, B, b, y, 1, 0);
    ref_q8_gemm_f64(&w, x, B, b, ref);

    int fin = check_finite_f32(y, (size_t)B * M, label);
    double rel = rel_l2_f64(y, ref, (size_t)B * M);
    int ok = fin && (rel < 5e-3);
    printf("%s [%s] B=%u M=%u K=%u outlier=%d rel_l2=%.6f\n",
           ok ? "PASS" : "FAIL", label, B, M, K, add_outlier, rel);

    free(x); free(b); free(y); free(ref);
    free_q8_mat(&w);
    return ok;
}

static int test_hmx_swiglu(uint32_t B, uint32_t d, uint32_t d_ff) {
    q8_mat_t wg = alloc_q8_mat(d_ff, d, 1, 0);
    q8_mat_t wu = alloc_q8_mat(d_ff, d, 1, 0);
    q8_mat_t wd = alloc_q8_mat(d, d_ff, 1, 0);

    float *bg = (float *)malloc((size_t)d_ff * sizeof(float));
    float *bu = (float *)malloc((size_t)d_ff * sizeof(float));
    float *bd = (float *)malloc((size_t)d * sizeof(float));
    float *x  = (float *)malloc((size_t)B * d * sizeof(float));
    float *y  = (float *)malloc((size_t)B * d * sizeof(float));
    float *sc = (float *)malloc((size_t)2u * B * d_ff * sizeof(float));

    for (uint32_t i = 0; i < d_ff; i++) { bg[i] = rng_f32(-0.2f, 0.2f); bu[i] = rng_f32(-0.2f, 0.2f); }
    for (uint32_t i = 0; i < d; i++) bd[i] = rng_f32(-0.2f, 0.2f);
    for (size_t i = 0; i < (size_t)B * d; i++) x[i] = rng_f32(-1.0f, 1.0f);

    /* Pack into slab descriptors */
    uint8_t *slab = (uint8_t *)malloc(64u * 1024u * 1024u);
    size_t off = 0u;
    RoarMatDesc dg, du, dd;
    memset(&dg, 0, sizeof(dg));
    memset(&du, 0, sizeof(du));
    memset(&dd, 0, sizeof(dd));

    dg.slab_id = 0u; dg.qs_off = (uint32_t)off; memcpy(slab + off, wg.qs, (size_t)wg.rows * wg.row_stride); off += align_up((uint32_t)((size_t)wg.rows * wg.row_stride), 128u);
    dg.sc_off = (uint32_t)off; memcpy(slab + off, wg.sc, (size_t)wg.rows * wg.sc_stride); off += align_up((uint32_t)((size_t)wg.rows * wg.sc_stride), 128u);
    dg.rows = wg.rows; dg.cols = wg.cols; dg.row_stride = wg.row_stride; dg.sc_stride = wg.sc_stride; dg.dtype = ROAR_DTYPE_Q8_0;

    du.slab_id = 0u; du.qs_off = (uint32_t)off; memcpy(slab + off, wu.qs, (size_t)wu.rows * wu.row_stride); off += align_up((uint32_t)((size_t)wu.rows * wu.row_stride), 128u);
    du.sc_off = (uint32_t)off; memcpy(slab + off, wu.sc, (size_t)wu.rows * wu.sc_stride); off += align_up((uint32_t)((size_t)wu.rows * wu.sc_stride), 128u);
    du.rows = wu.rows; du.cols = wu.cols; du.row_stride = wu.row_stride; du.sc_stride = wu.sc_stride; du.dtype = ROAR_DTYPE_Q8_0;

    dd.slab_id = 0u; dd.qs_off = (uint32_t)off; memcpy(slab + off, wd.qs, (size_t)wd.rows * wd.row_stride); off += align_up((uint32_t)((size_t)wd.rows * wd.row_stride), 128u);
    dd.sc_off = (uint32_t)off; memcpy(slab + off, wd.sc, (size_t)wd.rows * wd.sc_stride); off += align_up((uint32_t)((size_t)wd.rows * wd.sc_stride), 128u);
    dd.rows = wd.rows; dd.cols = wd.cols; dd.row_stride = wd.row_stride; dd.sc_stride = wd.sc_stride; dd.dtype = ROAR_DTYPE_Q8_0;

    uint64_t slabs[1] = { (uint64_t)(uintptr_t)slab };
    roar_hmx_swiglu_f32(&dg, bg, &du, bu, &dd, bd, slabs, 1u, x, B, y, sc, 1, 0);

    /* Exact FP64 reference */
    double *rg = (double *)malloc((size_t)B * d_ff * sizeof(double));
    double *ru = (double *)malloc((size_t)B * d_ff * sizeof(double));
    float  *rm = (float  *)malloc((size_t)B * d_ff * sizeof(float));
    double *ry = (double *)malloc((size_t)B * d * sizeof(double));
    ref_q8_gemm_f64(&wg, x, B, bg, rg);
    ref_q8_gemm_f64(&wu, x, B, bu, ru);
    for (size_t i = 0; i < (size_t)B * d_ff; i++) {
        double s = 1.0 / (1.0 + exp(-rg[i]));
        rm[i] = (float)(rg[i] * s * ru[i]);
    }
    ref_q8_gemm_f64(&wd, rm, B, bd, ry);

    int fin = check_finite_f32(y, (size_t)B * d, "hmx_swiglu_f16");
    double rel = rel_l2_f64(y, ry, (size_t)B * d);
    int ok = fin && (rel < 2e-3);
    printf("%s [hmx_swiglu_f16] B=%u d=%u d_ff=%u rel_l2=%.6f\n", ok ? "PASS" : "FAIL", B, d, d_ff, rel);

    free(rg); free(ru); free(rm); free(ry);
    free(slab); free(bg); free(bu); free(bd); free(x); free(y); free(sc);
    free_q8_mat(&wg); free_q8_mat(&wu); free_q8_mat(&wd);
    return ok;
}

static int test_enc_bidir_attn(uint32_t T, uint32_t nh, uint32_t hd, const char *label) {
    uint32_t D = nh * hd;
    float *q = (float *)malloc((size_t)T * D * sizeof(float));
    float *k = (float *)malloc((size_t)T * D * sizeof(float));
    float *v = (float *)malloc((size_t)T * D * sizeof(float));
    float *o = (float *)malloc((size_t)T * D * sizeof(float));
    double *ref = (double *)malloc((size_t)T * D * sizeof(double));

    for (size_t i = 0; i < (size_t)T * D; i++) {
        q[i] = rng_f32(-1.5f, 1.5f);
        k[i] = rng_f32(-1.5f, 1.5f);
        v[i] = rng_f32(-1.5f, 1.5f);
    }

    roar_enc_bidir_attn_f32(q, k, v, T, nh, hd, o, 1);

    /* Exact FP64 reference */
    double scale = 1.0 / sqrt((double)hd);
    double *scores = (double *)malloc((size_t)T * sizeof(double));
    for (uint32_t h = 0; h < nh; h++) {
        uint32_t hoff = h * hd;
        for (uint32_t qi = 0; qi < T; qi++) {
            double mx = -1e300;
            for (uint32_t kj = 0; kj < T; kj++) {
                double dot = 0.0;
                for (uint32_t d = 0; d < hd; d++) {
                    dot += (double)q[(size_t)qi * D + hoff + d] * (double)k[(size_t)kj * D + hoff + d];
                }
                double s = dot * scale;
                scores[kj] = s;
                if (s > mx) mx = s;
            }
            double sum = 0.0;
            for (uint32_t kj = 0; kj < T; kj++) {
                scores[kj] = exp(scores[kj] - mx);
                sum += scores[kj];
            }
            for (uint32_t d = 0; d < hd; d++) {
                double acc = 0.0;
                for (uint32_t kj = 0; kj < T; kj++) {
                    acc += scores[kj] * (double)v[(size_t)kj * D + hoff + d];
                }
                ref[(size_t)qi * D + hoff + d] = acc / sum;
            }
        }
    }
    free(scores);

    int fin = check_finite_f32(o, (size_t)T * D, label);
    double mx_err = max_abs_f64(o, ref, (size_t)T * D);
    int ok = fin && (mx_err < 5e-3);
    printf("%s [%s] T=%u nh=%u hd=%u max_abs=%.6f\n", ok ? "PASS" : "FAIL", label, T, nh, hd, mx_err);

    free(q); free(k); free(v); free(o); free(ref);
    return ok;
}

static int test_dec_gqa_attn(uint32_t n_q, uint32_t n_kv, uint32_t hd, uint32_t kv_len, int is_causal, const char *label) {
    uint32_t max_pos = kv_len + 16u;
    uint32_t n_tok = is_causal ? 3u : 1u;
    uint32_t past_len = is_causal ? (kv_len - n_tok) : 0u;

    float *k_src = (float *)malloc((size_t)kv_len * n_kv * hd * sizeof(float));
    float *v_src = (float *)malloc((size_t)kv_len * n_kv * hd * sizeof(float));
    uint16_t *k_cache = (uint16_t *)calloc((size_t)n_kv * max_pos * hd, sizeof(uint16_t));
    uint16_t *v_cache = (uint16_t *)calloc((size_t)n_kv * max_pos * hd, sizeof(uint16_t));
    float *q = (float *)malloc((size_t)n_tok * n_q * hd * sizeof(float));
    float *o = (float *)malloc((size_t)n_tok * n_q * hd * sizeof(float));
    double *ref = (double *)malloc((size_t)n_tok * n_q * hd * sizeof(double));

    for (size_t i = 0; i < (size_t)kv_len * n_kv * hd; i++) {
        k_src[i] = rng_f32(-1.5f, 1.5f);
        v_src[i] = rng_f32(-1.5f, 1.5f);
    }
    for (size_t i = 0; i < (size_t)n_tok * n_q * hd; i++) q[i] = rng_f32(-1.5f, 1.5f);

    roar_dec_kv_store_f16(k_src, k_cache, n_kv, hd, max_pos, 0u, kv_len);
    roar_dec_kv_store_f16(v_src, v_cache, n_kv, hd, max_pos, 0u, kv_len);
    roar_dec_gqa_attn_f16(q, k_cache, v_cache, n_tok, past_len, max_pos, n_q, n_kv, hd, is_causal, kv_len, o);

    const float *lut = roar_f16_lut();
    uint32_t group = n_q / n_kv;
    double scale = 1.0 / sqrt((double)hd);
    double *scores = (double *)malloc((size_t)max_pos * sizeof(double));
    for (uint32_t qh = 0; qh < n_q; qh++) {
        uint32_t kvh = is_causal ? (qh / group) : qh;
        for (uint32_t t = 0; t < n_tok; t++) {
            uint32_t len = is_causal ? (past_len + t + 1u) : kv_len;
            double mx = -1e300;
            for (uint32_t p = 0; p < len; p++) {
                double dot = 0.0;
                for (uint32_t d = 0; d < hd; d++) {
                    double qv = (double)q[((size_t)t * n_q + qh) * hd + d];
                    double kv = (double)lut[k_cache[((size_t)kvh * max_pos + p) * hd + d]];
                    dot += qv * kv;
                }
                double s = dot * scale;
                scores[p] = s;
                if (s > mx) mx = s;
            }
            double sum = 0.0;
            for (uint32_t p = 0; p < len; p++) {
                scores[p] = exp(scores[p] - mx);
                sum += scores[p];
            }
            for (uint32_t d = 0; d < hd; d++) {
                double acc = 0.0;
                for (uint32_t p = 0; p < len; p++) {
                    double vv = (double)lut[v_cache[((size_t)kvh * max_pos + p) * hd + d]];
                    acc += scores[p] * vv;
                }
                ref[((size_t)t * n_q + qh) * hd + d] = acc / sum;
            }
        }
    }
    free(scores);

    int fin = check_finite_f32(o, (size_t)n_tok * n_q * hd, label);
    double mx_err = max_abs_f64(o, ref, (size_t)n_tok * n_q * hd);
    int ok = fin && (mx_err < 2e-3);
    printf("%s [%s] Q=%u KV=%u hd=%u kv_len=%u causal=%d max_abs=%.6f\n",
           ok ? "PASS" : "FAIL", label, n_q, n_kv, hd, kv_len, is_causal, mx_err);

    free(k_src); free(v_src); free(k_cache); free(v_cache); free(q); free(o); free(ref);
    return ok;
}

static int test_q8_gemm_hvx_batched(uint32_t B, uint32_t rows, uint32_t cols, int use_udma, const char *label) {
    q8_mat_t w = alloc_q8_mat(rows, cols, 1, 1);
    float *x = (float *)malloc((size_t)B * cols * sizeof(float));
    float *b = (float *)malloc((size_t)rows * sizeof(float));
    float *y_batch = (float *)malloc((size_t)B * rows * sizeof(float));
    float *y_single = (float *)malloc((size_t)B * rows * sizeof(float));
    double *ref = (double *)malloc((size_t)B * rows * sizeof(double));

    for (size_t i = 0; i < (size_t)B * cols; i++) x[i] = rng_f32(-2.0f, 2.0f);
    for (uint32_t r = 0; r < rows; r++) b[r] = rng_f32(-0.5f, 0.5f);

    roar_q8_gemm_hvx_chunk(w.qs, w.sc, rows, cols, w.row_stride, w.sc_stride, x, B, b, y_batch, use_udma);
    for (uint32_t t = 0; t < B; t++) {
        roar_q8_gemv_f32(w.qs, w.sc, rows, cols, w.row_stride, w.sc_stride,
                         x + (size_t)t * cols, b, y_single + (size_t)t * rows, use_udma);
    }
    ref_q8_gemm_f64(&w, x, B, b, ref);

    int bit_exact = 1;
    for (size_t i = 0; i < (size_t)B * rows; i++) {
        uint32_t u0, u1;
        memcpy(&u0, &y_batch[i], 4);
        memcpy(&u1, &y_single[i], 4);
        if (u0 != u1) {
            fprintf(stderr, "FAIL [%s]: bit mismatch at %zu: batch=%.8g (0x%08x) vs single=%.8g (0x%08x)\n",
                    label, i, (double)y_batch[i], u0, (double)y_single[i], u1);
            bit_exact = 0;
            break;
        }
    }
    double rel = rel_l2_f64(y_batch, ref, (size_t)B * rows);
    int fin = check_finite_f32(y_batch, (size_t)B * rows, label);
    int ok = fin && bit_exact && (rel < 5e-3);
    printf("%s [%s] B=%u %ux%u udma=%d bit_exact=%d rel_l2=%.6f\n",
           ok ? "PASS" : "FAIL", label, B, rows, cols, use_udma, bit_exact, rel);

    free(x); free(b); free(y_batch); free(y_single); free(ref);
    free_q8_mat(&w);
    return ok;
}

static int test_q8_qkv_hvx(uint32_t B, uint32_t rows, uint32_t cols, int use_udma, const char *label) {
    q8_mat_t wq = alloc_q8_mat(rows, cols, 1, 1);
    q8_mat_t wk = alloc_q8_mat(rows, cols, 1, 1);
    q8_mat_t wv = alloc_q8_mat(rows, cols, 1, 1);
    float *bq = (float *)malloc((size_t)rows * sizeof(float));
    float *bv = (float *)malloc((size_t)rows * sizeof(float));
    float *x  = (float *)malloc((size_t)B * cols * sizeof(float));
    float *yq = (float *)malloc((size_t)B * rows * sizeof(float));
    float *yk = (float *)malloc((size_t)B * rows * sizeof(float));
    float *yv = (float *)malloc((size_t)B * rows * sizeof(float));
    float *rq = (float *)malloc((size_t)B * rows * sizeof(float));
    float *rk = (float *)malloc((size_t)B * rows * sizeof(float));
    float *rv = (float *)malloc((size_t)B * rows * sizeof(float));

    for (uint32_t r = 0; r < rows; r++) {
        bq[r] = rng_f32(-0.5f, 0.5f);
        bv[r] = rng_f32(-0.5f, 0.5f);
    }
    for (size_t i = 0; i < (size_t)B * cols; i++) x[i] = rng_f32(-1.5f, 1.5f);

    uint32_t q_bytes = align_up(rows * wq.row_stride, 128u);
    uint32_t s_bytes = align_up(rows * wq.sc_stride, 128u);
    uint32_t mat_bytes = q_bytes + s_bytes;
    uint8_t *slab = NULL;
    if (posix_memalign((void **)&slab, 128u, (size_t)3u * mat_bytes) != 0) {
        fprintf(stderr, "slab alloc failed\n");
        exit(2);
    }
    RoarMatDesc dq, dk, dv;
    memset(&dq, 0, sizeof(dq));
    memset(&dk, 0, sizeof(dk));
    memset(&dv, 0, sizeof(dv));
    q8_mat_t *mats[3] = { &wq, &wk, &wv };
    RoarMatDesc *descs[3] = { &dq, &dk, &dv };
    for (uint32_t m = 0; m < 3u; m++) {
        uint32_t off = m * mat_bytes;
        memcpy(slab + off, mats[m]->qs, (size_t)rows * mats[m]->row_stride);
        memcpy(slab + off + q_bytes, mats[m]->sc, (size_t)rows * mats[m]->sc_stride);
        descs[m]->slab_id = 0u;
        descs[m]->qs_off = off;
        descs[m]->sc_off = off + q_bytes;
        descs[m]->rows = rows;
        descs[m]->cols = cols;
        descs[m]->row_stride = mats[m]->row_stride;
        descs[m]->sc_stride = mats[m]->sc_stride;
        descs[m]->dtype = ROAR_DTYPE_Q8_0;
    }
    uint64_t slab_va[1] = { (uint64_t)(uintptr_t)slab };

    int handled = roar_q8_qkv_hvx_f32(
        slab_va, 1u,
        &dq, bq, yq,
        &dk, NULL, yk,
        &dv, bv, yv,
        x, B, use_udma);

    roar_q8_gemm_hvx_chunk(wq.qs, wq.sc, rows, cols, wq.row_stride, wq.sc_stride, x, B, bq, rq, use_udma);
    roar_q8_gemm_hvx_chunk(wk.qs, wk.sc, rows, cols, wk.row_stride, wk.sc_stride, x, B, NULL, rk, use_udma);
    roar_q8_gemm_hvx_chunk(wv.qs, wv.sc, rows, cols, wv.row_stride, wv.sc_stride, x, B, bv, rv, use_udma);

    int bit_exact = (handled == 1);
    size_t n = (size_t)B * rows;
    if (bit_exact) {
        if (memcmp(yq, rq, n * sizeof(float)) != 0 ||
            memcmp(yk, rk, n * sizeof(float)) != 0 ||
            memcmp(yv, rv, n * sizeof(float)) != 0) {
            bit_exact = 0;
        }
    }
    printf("%s [%s] B=%u %ux%u udma=%d handled=%d bit_exact=%d\n",
           bit_exact ? "PASS" : "FAIL", label, B, rows, cols, use_udma, handled, bit_exact);

    free(slab);
    free(bq); free(bv); free(x);
    free(yq); free(yk); free(yv);
    free(rq); free(rk); free(rv);
    free_q8_mat(&wq); free_q8_mat(&wk); free_q8_mat(&wv);
    return bit_exact;
}

static int test_dec_batch_kv_and_attn(uint32_t B, uint32_t nh, uint32_t hd) {
    uint32_t max_pos = 128u;
    uint32_t lens[8] = { 17u, 64u, 33u, 95u, 1u, 48u, 77u, 120u };
    uint32_t pos_arr[8];
    uint16_t *k_caches[8] = {0};
    uint16_t *v_caches[8] = {0};
    uint16_t *k_caches_ref[8] = {0};
    uint16_t *v_caches_ref[8] = {0};

    float *k_new = (float *)malloc((size_t)B * nh * hd * sizeof(float));
    float *v_new = (float *)malloc((size_t)B * nh * hd * sizeof(float));
    float *q     = (float *)malloc((size_t)B * nh * hd * sizeof(float));
    float *o_bat = (float *)malloc((size_t)B * nh * hd * sizeof(float));
    float *o_ref = (float *)malloc((size_t)B * nh * hd * sizeof(float));

    for (uint32_t b = 0; b < B; b++) {
        uint32_t kv_len = lens[b];
        pos_arr[b] = kv_len - 1u;
        size_t sz = (size_t)nh * max_pos * hd;
        k_caches[b] = (uint16_t *)calloc(sz, sizeof(uint16_t));
        v_caches[b] = (uint16_t *)calloc(sz, sizeof(uint16_t));
        k_caches_ref[b] = (uint16_t *)calloc(sz, sizeof(uint16_t));
        v_caches_ref[b] = (uint16_t *)calloc(sz, sizeof(uint16_t));

        /* Prefill earlier positions identically */
        float *k_pre = (float *)malloc((size_t)kv_len * nh * hd * sizeof(float));
        float *v_pre = (float *)malloc((size_t)kv_len * nh * hd * sizeof(float));
        for (size_t i = 0; i < (size_t)kv_len * nh * hd; i++) {
            k_pre[i] = rng_f32(-1.5f, 1.5f);
            v_pre[i] = rng_f32(-1.5f, 1.5f);
        }
        roar_dec_kv_store_f16(k_pre, k_caches[b], nh, hd, max_pos, 0u, kv_len - 1u);
        roar_dec_kv_store_f16(v_pre, v_caches[b], nh, hd, max_pos, 0u, kv_len - 1u);
        roar_dec_kv_store_f16(k_pre, k_caches_ref[b], nh, hd, max_pos, 0u, kv_len - 1u);
        roar_dec_kv_store_f16(v_pre, v_caches_ref[b], nh, hd, max_pos, 0u, kv_len - 1u);
        free(k_pre);
        free(v_pre);
    }
    for (size_t i = 0; i < (size_t)B * nh * hd; i++) {
        k_new[i] = rng_f32(-1.5f, 1.5f);
        v_new[i] = rng_f32(-1.5f, 1.5f);
        q[i]     = rng_f32(-1.5f, 1.5f);
    }

    roar_dec_batch_kv_store_f16(k_new, k_caches, pos_arr, B, nh, hd, max_pos);
    roar_dec_batch_kv_store_f16(v_new, v_caches, pos_arr, B, nh, hd, max_pos);
    roar_dec_batch_gqa_attn_f16(
        q, (const uint16_t *const *)k_caches, (const uint16_t *const *)v_caches,
        lens, B, max_pos, nh, nh, hd, o_bat);

    int kv_exact = 1;
    for (uint32_t b = 0; b < B; b++) {
        roar_dec_kv_store_f16(k_new + (size_t)b * nh * hd, k_caches_ref[b], nh, hd, max_pos, pos_arr[b], 1u);
        roar_dec_kv_store_f16(v_new + (size_t)b * nh * hd, v_caches_ref[b], nh, hd, max_pos, pos_arr[b], 1u);
        if (memcmp(k_caches[b], k_caches_ref[b], (size_t)nh * max_pos * hd * sizeof(uint16_t)) != 0 ||
            memcmp(v_caches[b], v_caches_ref[b], (size_t)nh * max_pos * hd * sizeof(uint16_t)) != 0) {
            kv_exact = 0;
        }
        roar_dec_gqa_attn_f16(
            q + (size_t)b * nh * hd, k_caches_ref[b], v_caches_ref[b],
            1u, pos_arr[b], max_pos, nh, nh, hd, 1, lens[b],
            o_ref + (size_t)b * nh * hd);
    }

    int attn_exact = (memcmp(o_bat, o_ref, (size_t)B * nh * hd * sizeof(float)) == 0);
    int ok = kv_exact && attn_exact;
    printf("%s [dec_batch_kv_attn] B=%u nh=%u hd=%u kv_exact=%d attn_exact=%d\n",
           ok ? "PASS" : "FAIL", B, nh, hd, kv_exact, attn_exact);

    for (uint32_t b = 0; b < B; b++) {
        free(k_caches[b]); free(v_caches[b]);
        free(k_caches_ref[b]); free(v_caches_ref[b]);
    }
    free(k_new); free(v_new); free(q); free(o_bat); free(o_ref);
    return ok;
}

static int32_t ref_argmax_and_logprob_scalar(
    float *logits, uint32_t vocab_size,
    const int32_t *sup, uint32_t n_sup,
    const int32_t *bsup, uint32_t n_bsup,
    int apply_begin, float *lp_out) {
    for (uint32_t i = 0; i < n_sup; i++) {
        if (sup[i] >= 0 && (uint32_t)sup[i] < vocab_size) logits[sup[i]] = ROAR_W_NEG_INF_MASK;
    }
    if (apply_begin) {
        for (uint32_t i = 0; i < n_bsup; i++) {
            if (bsup[i] >= 0 && (uint32_t)bsup[i] < vocab_size) logits[bsup[i]] = ROAR_W_NEG_INF_MASK;
        }
    }
    uint32_t best_id = 0u;
    float best_l = logits[0];
    for (uint32_t i = 1u; i < vocab_size; i++) {
        if (logits[i] > best_l) {
            best_l = logits[i];
            best_id = i;
        }
    }
    if (best_l <= ROAR_W_NEG_INF_CHECK) {
        *lp_out = ROAR_W_NEG_INF_MASK;
        return (int32_t)best_id;
    }
    double sum_exp = 0.0;
    for (uint32_t i = 0u; i < vocab_size; i++) {
        if (logits[i] > ROAR_W_NEG_INF_CHECK) sum_exp += (double)roar_expf(logits[i] - best_l);
    }
    *lp_out = (sum_exp <= 0.0) ? ROAR_W_NEG_INF_MASK : -roar_logf((float)sum_exp);
    return (int32_t)best_id;
}

static int test_whisper_hvx_argmax(void) {
    const uint32_t vocabs[2] = { 51865u, 51866u };
    int ok = 1;
    for (int vi = 0; vi < 2; vi++) {
        uint32_t V = vocabs[vi];
        float *l_hvx = (float *)malloc((size_t)V * sizeof(float));
        float *l_ref = (float *)malloc((size_t)V * sizeof(float));
        int32_t sup[4] = { 0, 31, 51864, 1234 };
        int32_t bsup[2] = { 50257, 220 };

        for (int mode = 0; mode < 4; mode++) {
            for (uint32_t i = 0; i < V; i++) {
                if (mode == 0) {
                    /* Random mixed positive/negative */
                    l_hvx[i] = rng_f32(-10.0f, 10.0f);
                } else if (mode == 1) {
                    /* Ties across lanes and -0.0f vs +0.0f */
                    l_hvx[i] = (i % 7u == 0u) ? -0.0f : -5.0f;
                    if (i == 17u) l_hvx[i] = 0.0f;
                    if (i == 100u) l_hvx[i] = -0.0f;
                    if (i == 51864u) l_hvx[i] = 0.0f;
                } else if (mode == 2) {
                    /* All negative values */
                    l_hvx[i] = rng_f32(-50.0f, -1.0f);
                } else {
                    /* All suppressed */
                    l_hvx[i] = ROAR_W_NEG_INF_MASK;
                }
            }
            if (mode == 1) {
                /* Also test exact tie between -0.0f at idx 13 and +0.0f at idx 1013 */
                l_hvx[13] = -0.0f;
                l_hvx[1013] = +0.0f;
            }
            if (mode == 0) {
                /* Tail winner test */
                l_hvx[V - 1u] = 12.5f;
            }
            memcpy(l_ref, l_hvx, (size_t)V * sizeof(float));

            float lp_hvx = 0.0f, lp_ref = 0.0f;
            int32_t id_hvx = roar_whisper_argmax_and_logprob_raw(
                l_hvx, V, sup, 4u, bsup, 2u, mode == 0, &lp_hvx);
            int32_t id_ref = ref_argmax_and_logprob_scalar(
                l_ref, V, sup, 4u, bsup, 2u, mode == 0, &lp_ref);

            uint32_t u0, u1;
            memcpy(&u0, &lp_hvx, 4);
            memcpy(&u1, &lp_ref, 4);
            if (id_hvx != id_ref || u0 != u1) {
                fprintf(stderr, "FAIL [whisper_argmax] V=%u mode=%d: hvx=(%d, %.8g) vs ref=(%d, %.8g)\n",
                        V, mode, id_hvx, (double)lp_hvx, id_ref, (double)lp_ref);
                ok = 0;
            }
        }
        free(l_hvx);
        free(l_ref);
    }
    printf("%s [whisper_hvx_argmax] vocabs={51865,51866} modes=4\n", ok ? "PASS" : "FAIL");
    return ok;
}

static uint32_t test_alloc_slab_bytes(uint32_t *off, uint32_t bytes) {
    uint32_t pos = align_up(*off, 128u);
    *off = pos + align_up(bytes, 128u);
    return pos;
}

static RoarVecDesc test_put_vec_f32(uint8_t *slab, uint32_t *off, uint32_t len, float val, float step) {
    uint32_t pos = test_alloc_slab_bytes(off, len * 4u);
    float *p = (float *)(void *)(slab + pos);
    for (uint32_t i = 0u; i < len; i++) p[i] = val + step * (float)i;
    RoarVecDesc v = { 0u, pos, len, ROAR_DTYPE_F32 };
    return v;
}

static RoarMatDesc test_put_mat_f32(uint8_t *slab, uint32_t *off, uint32_t rows, uint32_t cols, float scale) {
    uint32_t row_stride = cols * 4u;
    uint32_t pos = test_alloc_slab_bytes(off, rows * row_stride);
    float *p = (float *)(void *)(slab + pos);
    for (uint32_t r = 0u; r < rows; r++) {
        for (uint32_t c = 0u; c < cols; c++) {
            p[(size_t)r * cols + c] = scale * rng_f32(-1.0f, 1.0f);
        }
    }
    RoarMatDesc d = { 0u, pos, 0u, rows, cols, row_stride, 0u, ROAR_DTYPE_F32 };
    return d;
}

static int test_whisper_decode_batch_e2e(void) {
    const uint32_t dm = 64u, nh = 1u, hd = 64u, d_ff = 128u;
    const uint32_t enc_max_pos = 16u, dec_max_ctx = 32u, vocab = 64u;
    const int32_t eos_id = 60, no_speech_id = 61;

    RoarWhisperModelDesc *m = (RoarWhisperModelDesc *)calloc(1, sizeof(*m));
    void *w_raw = NULL, *s_raw = NULL, *l1_raw = NULL, *l2_raw = NULL;
    const uint32_t w_cap = 2u * 1024u * 1024u;
    const uint32_t s_cap = 16u * 1024u * 1024u;
    const uint32_t l_cap = 256u * 1024u;
    if (!m || posix_memalign(&w_raw, 128u, w_cap) != 0 ||
        posix_memalign(&s_raw, 128u, s_cap) != 0 ||
        posix_memalign(&l1_raw, 128u, l_cap) != 0 ||
        posix_memalign(&l2_raw, 128u, l_cap) != 0) {
        fprintf(stderr, "FAIL [whisper_decode_batch_e2e]: alloc\n");
        return 0;
    }
    uint8_t *wslab = (uint8_t *)w_raw;
    memset(wslab, 0, w_cap);
    memset(s_raw, 0, s_cap);
    memset(l1_raw, 0, l_cap);
    memset(l2_raw, 0, l_cap);

    uint32_t woff = 0u;
    m->slab_va[0] = (uint64_t)(uintptr_t)wslab;
    m->n_slabs = 1u;
    m->session_slab_va = (uint64_t)(uintptr_t)s_raw;
    m->session_slab_bytes = s_cap;
    m->enc_n_layers = 1u;
    m->enc_d_model = dm;
    m->enc_n_heads = nh;
    m->enc_head_dim = hd;
    m->enc_ffn_dim = d_ff;
    m->n_mels = 8u;
    m->enc_max_pos = enc_max_pos;
    m->dec_n_layers = 1u;
    m->dec_d_model = dm;
    m->dec_n_heads = nh;
    m->dec_head_dim = hd;
    m->dec_ffn_dim = d_ff;
    m->dec_max_ctx = dec_max_ctx;
    m->vocab_size = vocab;
    m->norm_eps = 1.0e-5f;
    m->eos_id = eos_id;
    m->no_speech_id = no_speech_id;
    m->timestamp_begin = 62;

    m->dec_token_embd = test_put_mat_f32(wslab, &woff, vocab, dm, 0.25f);
    m->dec_pos_emb = test_put_vec_f32(wslab, &woff, dec_max_ctx * dm, 0.01f, 0.0001f);
    m->dec_final_norm_w = test_put_vec_f32(wslab, &woff, dm, 1.0f, 0.0f);
    m->dec_final_norm_b = test_put_vec_f32(wslab, &woff, dm, 0.0f, 0.0f);

    RoarWhisperDecLayerDesc *dl = &m->dec_layers[0];
    dl->norm_self_w = test_put_vec_f32(wslab, &woff, dm, 1.0f, 0.0f);
    dl->norm_self_b = test_put_vec_f32(wslab, &woff, dm, 0.0f, 0.0f);
    dl->self_q_w = test_put_mat_f32(wslab, &woff, dm, dm, 0.1f);
    dl->self_q_b = test_put_vec_f32(wslab, &woff, dm, 0.0f, 0.0f);
    dl->self_k_w = test_put_mat_f32(wslab, &woff, dm, dm, 0.1f);
    dl->self_v_w = test_put_mat_f32(wslab, &woff, dm, dm, 0.1f);
    dl->self_v_b = test_put_vec_f32(wslab, &woff, dm, 0.0f, 0.0f);
    dl->self_out_w = test_put_mat_f32(wslab, &woff, dm, dm, 0.1f);
    dl->self_out_b = test_put_vec_f32(wslab, &woff, dm, 0.0f, 0.0f);
    dl->norm_cross_w = test_put_vec_f32(wslab, &woff, dm, 1.0f, 0.0f);
    dl->norm_cross_b = test_put_vec_f32(wslab, &woff, dm, 0.0f, 0.0f);
    dl->cross_q_w = test_put_mat_f32(wslab, &woff, dm, dm, 0.1f);
    dl->cross_q_b = test_put_vec_f32(wslab, &woff, dm, 0.0f, 0.0f);
    dl->cross_out_w = test_put_mat_f32(wslab, &woff, dm, dm, 0.1f);
    dl->cross_out_b = test_put_vec_f32(wslab, &woff, dm, 0.0f, 0.0f);
    dl->norm_ffn_w = test_put_vec_f32(wslab, &woff, dm, 1.0f, 0.0f);
    dl->norm_ffn_b = test_put_vec_f32(wslab, &woff, dm, 0.0f, 0.0f);
    dl->ffn_fc1_w = test_put_mat_f32(wslab, &woff, d_ff, dm, 0.1f);
    dl->ffn_fc1_b = test_put_vec_f32(wslab, &woff, d_ff, 0.0f, 0.0f);
    dl->ffn_fc2_w = test_put_mat_f32(wslab, &woff, dm, d_ff, 0.1f);
    dl->ffn_fc2_b = test_put_vec_f32(wslab, &woff, dm, 0.0f, 0.0f);

    /* Populate distinct FP16 cross KV for 3 lanes (lane 0 in session_slab, lanes 1..2 in l1/l2). */
    roar_whisper_session_ptrs_t s;
    roar_whisper_lane_kv_ptrs_t kv1, kv2;
    int ok = 1;
    if (roar_whisper_session_layout(m, &s) != 0 ||
        roar_whisper_carve_lane_kv(m, (uint64_t)(uintptr_t)l1_raw, l_cap, &kv1) != 0 ||
        roar_whisper_carve_lane_kv(m, (uint64_t)(uintptr_t)l2_raw, l_cap, &kv2) != 0) {
        fprintf(stderr, "FAIL [whisper_decode_batch_e2e]: layout\n");
        ok = 0;
    }
    uint16_t *cks[3] = { s.cross_k, kv1.cross_k, kv2.cross_k };
    uint16_t *cvs[3] = { s.cross_v, kv1.cross_v, kv2.cross_v };
    for (uint32_t b = 0u; b < 3u && ok; b++) {
        for (uint32_t i = 0u; i < enc_max_pos * hd; i++) {
            cks[b][i] = roar_f32_to_f16_rne(rng_f32(-0.5f, 0.5f) + 0.15f * (float)b);
            cvs[b][i] = roar_f32_to_f16_rne(rng_f32(-0.5f, 0.5f) - 0.15f * (float)b);
        }
    }

    RoarWhisperDecodeBatchIn *bin = (RoarWhisperDecodeBatchIn *)calloc(1, sizeof(*bin));
    RoarWhisperDecodeBatchOut bout;
    RoarWhisperDecodeIn *sin = (RoarWhisperDecodeIn *)calloc(1, sizeof(*sin));
    RoarWhisperDecodeOut sout[3];

    /* 1. Validation checks: duplicate session KV (va==0), overlapping KV, unsupported flags, n_past > max_ctx. */
    bin->n_lanes = 2u;
    bin->lane_active_mask = 0x3u;
    bin->max_steps = 4u;
    bin->flags = ROAR_WDEC_FLAG_FIRST_CHUNK;
    bin->eos_id = eos_id;
    bin->no_speech_id = no_speech_id;
    for (uint32_t b = 0u; b < 2u; b++) {
        bin->t_enc[b] = 8u;
        bin->prompt_len[b] = 2u;
        bin->prompt_tokens[b][0] = 1;
        bin->prompt_tokens[b][1] = 2;
    }
    if (roar_op_whisper_decode_batch(bin, m, &bout) != -7 || bout.status != -7) {
        fprintf(stderr, "FAIL [whisper_decode_batch_e2e]: expected -7 for duplicate va==0, got %d\n", bout.status);
        ok = 0;
    }
    bin->lane_kv_va[0] = (uint64_t)(uintptr_t)l1_raw;
    bin->lane_kv_bytes[0] = l_cap;
    bin->lane_kv_va[1] = (uint64_t)(uintptr_t)l1_raw + 128u;
    bin->lane_kv_bytes[1] = l_cap - 128u;
    if (roar_op_whisper_decode_batch(bin, m, &bout) != -7 || bout.status != -7) {
        fprintf(stderr, "FAIL [whisper_decode_batch_e2e]: expected -7 for overlapping KV, got %d\n", bout.status);
        ok = 0;
    }
    bin->lane_kv_va[0] = 0u;
    bin->lane_kv_bytes[0] = 0u;
    bin->lane_kv_va[1] = (uint64_t)(uintptr_t)l1_raw;
    bin->lane_kv_bytes[1] = l_cap;
    bin->flags = ROAR_WDEC_FLAG_FIRST_CHUNK | ROAR_WDEC_FLAG_RETURN_LOGITS_ONLY;
    if (roar_op_whisper_decode_batch(bin, m, &bout) != -4 || bout.status != -4) {
        fprintf(stderr, "FAIL [whisper_decode_batch_e2e]: expected -4 for RETURN_LOGITS_ONLY, got %d\n", bout.status);
        ok = 0;
    }
    bin->flags = 0u;
    bin->n_past[1] = dec_max_ctx + 1u;
    if (roar_op_whisper_decode_batch(bin, m, &bout) != -21 || bout.status != -21) {
        fprintf(stderr, "FAIL [whisper_decode_batch_e2e]: expected -21 for n_past > dec_max_ctx, got %d\n", bout.status);
        ok = 0;
    }

    /* 2. 3-lane lockstep prefill + decode vs sequential Method 10 (exact bit parity). */
    memset(bin, 0, sizeof(*bin));
    uint64_t vas[3] = { 0u, (uint64_t)(uintptr_t)l1_raw, (uint64_t)(uintptr_t)l2_raw };
    uint32_t caps[3] = { 0u, l_cap, l_cap };
    uint32_t tencs[3] = { 12u, 10u, 14u };
    bin->n_lanes = 3u;
    bin->lane_active_mask = 0x7u;
    bin->max_steps = 6u;
    bin->flags = ROAR_WDEC_FLAG_FIRST_CHUNK | ROAR_WDEC_FLAG_FORCE_NO_UDMA;
    bin->eos_id = eos_id;
    bin->no_speech_id = no_speech_id;
    bin->n_suppress = 1u;
    bin->suppress_tokens[0] = 63;
    for (uint32_t b = 0u; b < 3u; b++) {
        bin->lane_kv_va[b] = vas[b];
        bin->lane_kv_bytes[b] = caps[b];
        bin->t_enc[b] = tencs[b];
        bin->prompt_len[b] = 3u;
        bin->sot_row_idx[b] = 0;
        bin->is_begin_step[b] = 1u;
        bin->prompt_tokens[b][0] = 1;
        bin->prompt_tokens[b][1] = 2 + (int32_t)b;
        bin->prompt_tokens[b][2] = 5;
    }
    if (roar_op_whisper_decode_batch(bin, m, &bout) != 0 || bout.status != 0) {
        fprintf(stderr, "FAIL [whisper_decode_batch_e2e]: batch rc=%d\n", bout.status);
        ok = 0;
    }

    for (uint32_t b = 0u; b < 3u && ok; b++) {
        memset(sin, 0, sizeof(*sin));
        sin->lane_kv_va = vas[b];
        sin->lane_kv_bytes = caps[b];
        sin->t_enc = tencs[b];
        sin->max_steps = 6u;
        sin->flags = ROAR_WDEC_FLAG_FIRST_CHUNK | ROAR_WDEC_FLAG_FORCE_NO_UDMA;
        sin->prompt_len = 3u;
        sin->sot_row_idx = 0;
        sin->eos_id = eos_id;
        sin->no_speech_id = no_speech_id;
        sin->n_suppress = 1u;
        sin->suppress_tokens[0] = 63;
        sin->is_begin_step = 1u;
        sin->prompt_tokens[0] = 1;
        sin->prompt_tokens[1] = 2 + (int32_t)b;
        sin->prompt_tokens[2] = 5;
        if (roar_op_whisper_decode_chunk(sin, m, NULL, 0u, &sout[b]) != 0 || sout[b].status != 0) {
            fprintf(stderr, "FAIL [whisper_decode_batch_e2e]: single lane %u rc=%d\n", b, sout[b].status);
            ok = 0;
            continue;
        }
        if (bout.n_generated[b] != sout[b].n_generated ||
            bout.new_n_past[b] != sout[b].new_n_past ||
            bout.eos_hit[b] != sout[b].eos_hit ||
            fabsf(bout.sot_no_speech_prob[b] - sout[b].sot_no_speech_prob) > 1e-6f) {
            fprintf(stderr, "FAIL [whisper_decode_batch_e2e]: lane %u meta mismatch\n", b);
            ok = 0;
        }
        for (uint32_t k = 0u; k < sout[b].n_generated; k++) {
            if (bout.tokens[b][k] != sout[b].tokens[k] ||
                fabsf(bout.token_logprobs[b][k] - sout[b].token_logprobs[k]) > 1e-6f) {
                fprintf(stderr, "FAIL [whisper_decode_batch_e2e]: lane %u tok[%u] mismatch\n", b, k);
                ok = 0;
            }
        }
    }

    free(sin);
    free(bin);
    free(l2_raw);
    free(l1_raw);
    free(s_raw);
    free(w_raw);
    free(m);
    printf("%s [whisper_decode_batch_e2e] lanes=3 validation+parity\n", ok ? "PASS" : "FAIL");
    return ok;
}

static int test_coex_cycles(void) {
    /* Idempotency when already shut down. */
    roar_op_shutdown();
    roar_op_shutdown();
    if (g_ctx.initialized || g_ctx.vtcm_base != NULL || g_ctx.pwr_mask != 0u) {
        fprintf(stderr, "FAIL [coex_cycles]: dirty state after idle shutdown\n");
        return 0;
    }

    const uint32_t n_udma = 300000u;
    const uint32_t B = 64u, rows = 256u, cols = 512u;
    const uint32_t thread_schedule[12] = { 4u, 2u, 1u, 3u, 4u, 1u, 2u, 4u, 3u, 2u, 1u, 4u };

    uint8_t *udma_src = (uint8_t *)malloc(n_udma);
    uint8_t *udma_dst = (uint8_t *)malloc(n_udma);
    q8_mat_t w = alloc_q8_mat(rows, cols, 1, 1);
    float *x_gemv = (float *)malloc((size_t)cols * sizeof(float));
    float *b = (float *)malloc((size_t)rows * sizeof(float));
    float *y_gemv = (float *)malloc((size_t)rows * sizeof(float));
    float *y_gemv_ref = (float *)malloc((size_t)rows * sizeof(float));
    float *x_gemm = (float *)malloc((size_t)B * cols * sizeof(float));
    float *y_gemm = (float *)malloc((size_t)B * rows * sizeof(float));
    float *y_gemm_ref = (float *)malloc((size_t)B * rows * sizeof(float));

    for (uint32_t i = 0u; i < n_udma; i++) udma_src[i] = (uint8_t)((i * 131u + 7u) & 0xffu);
    for (uint32_t i = 0u; i < cols; i++) x_gemv[i] = rng_f32(-2.0f, 2.0f);
    for (uint32_t i = 0u; i < rows; i++) b[i] = rng_f32(-0.5f, 0.5f);
    for (size_t i = 0u; i < (size_t)B * cols; i++) x_gemm[i] = rng_f32(-1.5f, 1.5f);

    int ok = 1;
    for (int cycle = 0; cycle < 12; cycle++) {
        RoarDspInitIn init_in;
        RoarDspInitOut init_out;
        memset(&init_in, 0, sizeof(init_in));
        init_in.req_threads = thread_schedule[cycle];
        init_in.req_vtcm_bytes = VTCM_TOTAL_BYTES;
        init_in.udma_mode = 1u;
        init_in.hmx_flags = ROAR_INIT_HMX_ENABLE;

        if (roar_op_init(&init_in, &init_out) != 0 || init_out.status != 0 || !g_ctx.initialized) {
            fprintf(stderr, "FAIL [coex_cycles]: cycle %d init failed\n", cycle);
            ok = 0;
            break;
        }

        memset(udma_dst, 0x5a, n_udma);
        int32_t urc = roar_udma_copy_test(udma_src, udma_dst, n_udma);
        if (urc != 0 || memcmp(udma_src, udma_dst, n_udma) != 0) {
            fprintf(stderr, "FAIL [coex_cycles]: cycle %d udma mismatch rc=%d\n", cycle, urc);
            ok = 0;
        }

        memset(y_gemv, 0, (size_t)rows * sizeof(float));
        roar_q8_gemv_f32(w.qs, w.sc, rows, cols, w.row_stride, w.sc_stride, x_gemv, b, y_gemv, 1);

        memset(y_gemm, 0, (size_t)B * rows * sizeof(float));
        roar_q8_gemm_f32(w.qs, w.sc, rows, cols, w.row_stride, w.sc_stride, x_gemm, B, b, y_gemm, 1, 1);

        if (!check_finite_f32(y_gemv, rows, "coex_gemv") ||
            !check_finite_f32(y_gemm, (size_t)B * rows, "coex_gemm")) {
            ok = 0;
        }

        if (cycle == 0) {
            memcpy(y_gemv_ref, y_gemv, (size_t)rows * sizeof(float));
            memcpy(y_gemm_ref, y_gemm, (size_t)B * rows * sizeof(float));
        } else {
            if (memcmp(y_gemv, y_gemv_ref, (size_t)rows * sizeof(float)) != 0) {
                fprintf(stderr, "FAIL [coex_cycles]: cycle %d gemv not bit-identical\n", cycle);
                ok = 0;
            }
            if (memcmp(y_gemm, y_gemm_ref, (size_t)B * rows * sizeof(float)) != 0) {
                fprintf(stderr, "FAIL [coex_cycles]: cycle %d gemm not bit-identical\n", cycle);
                ok = 0;
            }
        }

        roar_op_shutdown();
        if (g_ctx.initialized || g_ctx.vtcm_base != NULL || g_ctx.pwr_mask != 0u || g_pool.stop != 0u) {
            fprintf(stderr, "FAIL [coex_cycles]: cycle %d dirty state after shutdown\n", cycle);
            ok = 0;
        }
        for (uint32_t t = 0u; t < ROAR_MAX_WORKERS; t++) {
            if (g_host_started[t] != 0) {
                fprintf(stderr, "FAIL [coex_cycles]: cycle %d worker %u still marked started\n", cycle, t);
                ok = 0;
            }
        }
        /* Extra idempotent shutdown check between cycles. */
        roar_op_shutdown();
    }

    free(udma_src); free(udma_dst);
    free(x_gemv); free(b); free(y_gemv); free(y_gemv_ref);
    free(x_gemm); free(y_gemm); free(y_gemm_ref);
    free_q8_mat(&w);
    printf("%s [coex_cycles] cycles=12 bit_exact=%d\n", ok ? "PASS" : "FAIL", ok);
    return ok;
}

int main(void) {
    RoarDspInitIn init_in;
    RoarDspInitOut init_out;
    memset(&init_in, 0, sizeof(init_in));
    init_in.req_threads = 4u;
    init_in.req_vtcm_bytes = VTCM_TOTAL_BYTES;
    init_in.udma_mode = 1u;
    init_in.hmx_flags = ROAR_INIT_HMX_ENABLE;

    if (roar_op_init(&init_in, &init_out) != 0 || init_out.status != 0) {
        fprintf(stderr, "roar_op_init failed\n");
        return 1;
    }
    printf("INIT OK: vtcm=%u B threads=%u udma_ok=%u hmx_ok=%u\n",
           init_out.vtcm_bytes, init_out.n_threads, init_out.udma_ok, init_out.hmx_ok);

    int ok = 1;
    ok &= test_math();
    ok &= test_udma();
    ok &= test_q8_gemv(512u, 1024u, 0, "q8_gemv_l2fetch");
    ok &= test_q8_gemv(2048u, 1024u, 1, "q8_gemv_udma");
    ok &= test_hmx_gemm(138u, 768u, 768u, 1, "hmx_gemm_nano_outlier");
    ok &= test_hmx_gemm(64u, 1280u, 3840u, 1, "hmx_gemm_2b_outlier");
    ok &= test_hmx_swiglu(138u, 768u, 2304u);
    ok &= test_enc_bidir_attn(138u, 8u, 96u, "bidir_attn_nano");
    ok &= test_enc_bidir_attn(64u, 8u, 160u, "bidir_attn_2b");
    ok &= test_dec_gqa_attn(8u, 4u, 128u, 47u, 1, "dec_gqa_causal");
    ok &= test_dec_gqa_attn(8u, 8u, 128u, 138u, 0, "dec_mha_cross");
    ok &= test_q8_gemm_hvx_batched(2u, 256u, 768u, 0, "q8_gemm_hvx_b2_direct");
    ok &= test_q8_gemm_hvx_batched(3u, 256u, 1408u, 0, "q8_gemm_hvx_b3_tail_direct");
    ok &= test_q8_gemm_hvx_batched(4u, 768u, 1024u, 1, "q8_gemm_hvx_b4_udma");
    ok &= test_q8_gemm_hvx_batched(6u, 256u, 1184u, 0, "q8_gemm_hvx_b6_stail_direct");
    ok &= test_q8_gemm_hvx_batched(8u, 768u, 1280u, 1, "q8_gemm_hvx_b8_udma");
    ok &= test_q8_qkv_hvx(1u, 768u, 768u, 0, "q8_qkv_hvx_b1_direct");
    ok &= test_q8_qkv_hvx(1u, 768u, 1024u, 1, "q8_qkv_hvx_b1_udma");
    ok &= test_q8_qkv_hvx(4u, 768u, 768u, 0, "q8_qkv_hvx_b4_direct");
    ok &= test_q8_qkv_hvx(4u, 768u, 1024u, 1, "q8_qkv_hvx_b4_udma");
    ok &= test_dec_batch_kv_and_attn(4u, 12u, 64u);
    ok &= test_whisper_hvx_argmax();
    ok &= test_whisper_decode_batch_e2e();

    roar_op_shutdown();
    ok &= test_coex_cycles();
    printf("%s\n", ok ? "ALL BASE KERNEL TESTS PASSED" : "SOME TESTS FAILED");
    return ok ? 0 : 1;
}
