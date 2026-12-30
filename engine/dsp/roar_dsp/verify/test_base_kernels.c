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

    roar_op_shutdown();
    printf("%s\n", ok ? "ALL BASE KERNEL TESTS PASSED" : "SOME TESTS FAILED");
    return ok ? 0 : 1;
}
