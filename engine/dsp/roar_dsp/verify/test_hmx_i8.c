/* SPDX-License-Identifier: MIT
 * Standalone host-sim unit test suite for clean-room W8A8 (U8 x S8) HMX encoder kernels
 * (engine/dsp/roar_dsp/roar_hmx_i8.inc).
 *
 * Compile:
 *   cc -O2 -Wall -Wextra -Wno-unused-function -Wno-psabi -Werror -pthread \
 *      -DROAR_HMX_HOST_SIM=1 -DROAR_HOST_UDMA_EMU=1 \
 *      -DROAR_SKIP_PARAKEET -DROAR_SKIP_WHISPER \
 *      -Iengine/dsp/roar_dsp engine/dsp/roar_dsp/verify/test_hmx_i8.c -lm -o /tmp/test_hmx_i8
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../roar_dsp_skel.c"

static uint64_t g_rng = 0xcafebabedeadbeefull;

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

static double rel_l2_f64(const float *got, const double *ref, size_t n) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return (den == 0.0) ? sqrt(num) : sqrt(num / den);
}

static double corr_f64(const float *got, const double *ref, size_t n) {
    double mg = 0.0, mr = 0.0;
    for (size_t i = 0; i < n; i++) {
        mg += (double)got[i];
        mr += ref[i];
    }
    mg /= (double)n;
    mr /= (double)n;
    double cov = 0.0, vg = 0.0, vr = 0.0;
    for (size_t i = 0; i < n; i++) {
        double dg = (double)got[i] - mg;
        double dr = ref[i] - mr;
        cov += dg * dr;
        vg += dg * dg;
        vr += dr * dr;
    }
    if (vg == 0.0 || vr == 0.0) return 0.0;
    return cov / sqrt(vg * vr);
}

static int all_finite(const float *buf, size_t n, const char *name) {
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(buf[i])) {
            fprintf(stderr, "FAIL [%s]: non-finite at %zu (%f)\n", name, i, (double)buf[i]);
            return 0;
        }
    }
    return 1;
}

typedef struct {
    uint8_t  *qs;
    uint16_t *sc;
    uint32_t  rows;
    uint32_t  cols;
    uint32_t  row_stride;
    uint32_t  sc_stride;
} q8_mat_t;

static q8_mat_t alloc_q8_mat(uint32_t rows, uint32_t cols, int subnormal_pct, int with_neg128, int subnormal_only) {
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
            if (subnormal_only) {
                sr[g] = (uint16_t)(16u + (rng_u32() % 1007u));
            } else if ((int)(rng_u32() % 100u) < subnormal_pct) {
                sr[g] = (uint16_t)(1u + (rng_u32() % 1023u));
            } else {
                float s = rng_f32(0.002f, 0.015f);
                if ((rng_u32() % 100u) < 5u) s = -s; /* exercise signed scale ratios */
                sr[g] = roar_f32_to_f16_rne(s);
            }
            for (uint32_t i = 0; i < 32u && (g * 32u + i) < cols; i++) {
                if (with_neg128 && r == 0u && g == 0u && i == 0u) {
                    qr[g * 32u + i] = -128;
                } else {
                    qr[g * 32u + i] = (int8_t)((int32_t)(rng_u32() % 255u) - 127);
                }
            }
        }
    }
    return m;
}

static void free_q8_mat(q8_mat_t *m) {
    free(m->qs);
    free(m->sc);
    memset(m, 0, sizeof(*m));
}

static void q8_gemm_ref_f64(
    const q8_mat_t *w, const float *x, uint32_t batch, const float *bias, double *y_ref) {
    for (uint32_t m = 0; m < batch; m++) {
        const float *xr = x + (size_t)m * w->cols;
        double *yr = y_ref + (size_t)m * w->rows;
        for (uint32_t r = 0; r < w->rows; r++) {
            const int8_t *qr = (const int8_t *)(w->qs + (size_t)r * w->row_stride);
            const uint16_t *sr = (const uint16_t *)((const uint8_t *)w->sc + (size_t)r * w->sc_stride);
            double acc = bias ? (double)bias[r] : 0.0;
            for (uint32_t c = 0; c < w->cols; c++) {
                double wf = (double)qr[c] * (double)roar_f16_to_f32_ieee(sr[c >> 5]);
                acc += wf * (double)xr[c];
            }
            yr[r] = acc;
        }
    }
}

static int test_gemm_shape(const char *tag, uint32_t batch, uint32_t n, uint32_t k, int subnormal_pct, int subnormal_only) {
    q8_mat_t w = alloc_q8_mat(n, k, subnormal_pct, 1, subnormal_only);
    float *x = (float *)malloc((size_t)batch * k * sizeof(float));
    float *b = (float *)malloc((size_t)n * sizeof(float));
    float *y = (float *)calloc((size_t)batch * n, sizeof(float));
    double *yr = (double *)malloc((size_t)batch * n * sizeof(double));
    for (size_t i = 0; i < (size_t)batch * k; i++) x[i] = rng_f32(-1.5f, 1.5f);
    for (uint32_t i = 0; i < n; i++) b[i] = rng_f32(-0.5f, 0.5f);

    int used = roar_hmx_i8_q8_gemm_f32(w.qs, w.sc, n, k, w.row_stride, w.sc_stride, x, batch, b, y, 1, 0);
    if (used != 1) {
        fprintf(stderr, "FAIL [%s]: expected W8A8 used==1, got %d\n", tag, used);
        return 1;
    }
    if (!all_finite(y, (size_t)batch * n, tag)) return 1;

    q8_gemm_ref_f64(&w, x, batch, b, yr);
    double rl2 = rel_l2_f64(y, yr, (size_t)batch * n);
    double cc = corr_f64(y, yr, (size_t)batch * n);
    printf("  GEMM %-28s M=%-3u N=%-4u K=%-4u  used=%d  rel_l2=%.5f  corr=%.6f\n",
           tag, batch, n, k, used, rl2, cc);

    int fail = (rl2 > 0.02 || cc < 0.999);
    if (fail) {
        fprintf(stderr, "FAIL [%s]: accuracy out of bounds (rel_l2=%.5f, corr=%.6f)\n", tag, rl2, cc);
    }

    free_q8_mat(&w);
    free(x); free(b); free(y); free(yr);
    return fail;
}

static int test_outlier_fallback(void) {
    const uint32_t batch = 32u, n = 128u, k = 1280u;
    q8_mat_t w = alloc_q8_mat(n, k, 41, 1, 0);
    float *x = (float *)malloc((size_t)batch * k * sizeof(float));
    float *b = (float *)malloc((size_t)n * sizeof(float));
    float *y = (float *)calloc((size_t)batch * n, sizeof(float));
    double *yr = (double *)malloc((size_t)batch * n * sizeof(double));
    for (size_t i = 0; i < (size_t)batch * k; i++) x[i] = rng_f32(-0.8f, 0.8f);
    for (uint32_t i = 0; i < n; i++) b[i] = rng_f32(-0.2f, 0.2f);
    /* Inject Cohere 2B Layer 45 outlier (~29,000) */
    x[7u * k + 13u] = 29000.0f;

    int used = roar_hmx_i8_q8_gemm_f32(w.qs, w.sc, n, k, w.row_stride, w.sc_stride, x, batch, b, y, 1, 0);
    if (used != 0) {
        fprintf(stderr, "FAIL [outlier_fallback]: expected return 0 on 29k outlier, got %d\n", used);
        return 1;
    }
    /* Verify dispatcher falls back cleanly to FP16 HMX -> rel_l2 < 0.002 */
    roar_q8_gemm_f32(w.qs, w.sc, n, k, w.row_stride, w.sc_stride, x, batch, b, y, ROAR_HMX_MODE_AUTO, 1);
    q8_gemm_ref_f64(&w, x, batch, b, yr);
    double rl2 = rel_l2_f64(y, yr, (size_t)batch * n);
    double cc = corr_f64(y, yr, (size_t)batch * n);
    printf("  OUTLIER 29k fallback           M=%-3u N=%-4u K=%-4u  i8_ret=%d  fp16_rel_l2=%.5f  corr=%.6f\n",
           batch, n, k, used, rl2, cc);

    int fail = (rl2 > 0.002 || cc < 0.9999);
    free_q8_mat(&w);
    free(x); free(b); free(y); free(yr);
    return fail;
}

static int test_swiglu(const char *tag, uint32_t batch, uint32_t d_model, uint32_t d_ff, int force_mid_outlier) {
    q8_mat_t gw = alloc_q8_mat(d_ff, d_model, 41, 1, 0);
    q8_mat_t uw = alloc_q8_mat(d_ff, d_model, 41, 1, 0);
    q8_mat_t dw = alloc_q8_mat(d_model, d_ff, 41, 1, 0);
    float *gb = (float *)malloc((size_t)d_ff * sizeof(float));
    float *ub = (float *)malloc((size_t)d_ff * sizeof(float));
    float *db = (float *)malloc((size_t)d_model * sizeof(float));
    float *x  = (float *)malloc((size_t)batch * d_model * sizeof(float));
    float *y  = (float *)calloc((size_t)batch * d_model, sizeof(float));
    double *g_ref = (double *)malloc((size_t)batch * d_ff * sizeof(double));
    double *u_ref = (double *)malloc((size_t)batch * d_ff * sizeof(double));
    double *mid_ref = (double *)malloc((size_t)batch * d_ff * sizeof(double));
    double *y_ref = (double *)malloc((size_t)batch * d_model * sizeof(double));

    for (size_t i = 0; i < (size_t)batch * d_model; i++) x[i] = rng_f32(-1.0f, 1.0f);
    for (uint32_t i = 0; i < d_ff; i++) {
        gb[i] = rng_f32(-0.3f, 0.3f);
        ub[i] = rng_f32(-0.3f, 0.3f);
    }
    for (uint32_t i = 0; i < d_model; i++) db[i] = rng_f32(-0.2f, 0.2f);
    if (force_mid_outlier) {
        /* Force channel 3 of gate*up to produce a huge ~200+ activation in mid_buf (Layer 45!). */
        gb[3] = 200.0f;
        ub[3] = 150.0f;
    }

    uint64_t slab_va[6] = {
        (uint64_t)(uintptr_t)gw.qs, (uint64_t)(uintptr_t)gw.sc,
        (uint64_t)(uintptr_t)uw.qs, (uint64_t)(uintptr_t)uw.sc,
        (uint64_t)(uintptr_t)dw.qs, (uint64_t)(uintptr_t)dw.sc,
    };
    /* Pack qs+sc into single slab per matrix */
    size_t g_qsb = (size_t)d_ff * gw.row_stride;
    size_t g_scb = (size_t)d_ff * gw.sc_stride;
    size_t u_qsb = (size_t)d_ff * uw.row_stride;
    size_t u_scb = (size_t)d_ff * uw.sc_stride;
    size_t d_qsb = (size_t)d_model * dw.row_stride;
    size_t d_scb = (size_t)d_model * dw.sc_stride;
    size_t off_g_sc = align_up((uint32_t)g_qsb, 128u);
    size_t off_u_qs = align_up((uint32_t)(off_g_sc + g_scb), 128u);
    size_t off_u_sc = align_up((uint32_t)(off_u_qs + u_qsb), 128u);
    size_t off_d_qs = align_up((uint32_t)(off_u_sc + u_scb), 128u);
    size_t off_d_sc = align_up((uint32_t)(off_d_qs + d_qsb), 128u);
    size_t slab_sz = off_d_sc + d_scb;
    void *slab_mem = NULL;
    if (posix_memalign(&slab_mem, 128u, slab_sz) != 0) exit(2);
    uint8_t *slab = (uint8_t *)slab_mem;
    memcpy(slab, gw.qs, g_qsb);
    memcpy(slab + off_g_sc, gw.sc, g_scb);
    memcpy(slab + off_u_qs, uw.qs, u_qsb);
    memcpy(slab + off_u_sc, uw.sc, u_scb);
    memcpy(slab + off_d_qs, dw.qs, d_qsb);
    memcpy(slab + off_d_sc, dw.sc, d_scb);
    slab_va[0] = (uint64_t)(uintptr_t)slab;

    RoarMatDesc gm = { 0u, 0u, (uint32_t)off_g_sc, d_ff, d_model, gw.row_stride, gw.sc_stride, ROAR_DTYPE_Q8_0 };
    RoarMatDesc um = { 0u, (uint32_t)off_u_qs, (uint32_t)off_u_sc, d_ff, d_model, uw.row_stride, uw.sc_stride, ROAR_DTYPE_Q8_0 };
    RoarMatDesc dm = { 0u, (uint32_t)off_d_qs, (uint32_t)off_d_sc, d_model, d_ff, dw.row_stride, dw.sc_stride, ROAR_DTYPE_Q8_0 };

    int used = roar_hmx_i8_swiglu_f32(&gm, gb, &um, ub, &dm, db, slab_va, 1u, x, batch, y, 1, 0);
    if (used != 1) {
        fprintf(stderr, "FAIL [%s]: expected SwiGLU used==1, got %d\n", tag, used);
        return 1;
    }
    if (!all_finite(y, (size_t)batch * d_model, tag)) return 1;

    q8_gemm_ref_f64(&gw, x, batch, gb, g_ref);
    q8_gemm_ref_f64(&uw, x, batch, ub, u_ref);
    for (size_t i = 0; i < (size_t)batch * d_ff; i++) {
        double g = g_ref[i];
        double sig = (g >= 0.0) ? (1.0 / (1.0 + exp(-g))) : (exp(g) / (1.0 + exp(g)));
        mid_ref[i] = g * sig * u_ref[i];
    }
    for (uint32_t m = 0; m < batch; m++) {
        for (uint32_t r = 0; r < d_model; r++) {
            const int8_t *qr = (const int8_t *)(dw.qs + (size_t)r * dw.row_stride);
            const uint16_t *sr = (const uint16_t *)((const uint8_t *)dw.sc + (size_t)r * dw.sc_stride);
            double acc = db[r];
            for (uint32_t c = 0; c < d_ff; c++) {
                acc += (double)qr[c] * (double)roar_f16_to_f32_ieee(sr[c >> 5]) * mid_ref[(size_t)m * d_ff + c];
            }
            y_ref[(size_t)m * d_model + r] = acc;
        }
    }

    double rl2 = rel_l2_f64(y, y_ref, (size_t)batch * d_model);
    double cc = corr_f64(y, y_ref, (size_t)batch * d_model);
    printf("  SWIGLU %-26s M=%-3u d=%-4u ff=%-4u  used=%d  rel_l2=%.5f  corr=%.6f\n",
           tag, batch, d_model, d_ff, used, rl2, cc);

    int fail = (rl2 > 0.02 || cc < 0.999);
    free(slab_mem);
    free_q8_mat(&gw); free_q8_mat(&uw); free_q8_mat(&dw);
    free(gb); free(ub); free(db); free(x); free(y);
    free(g_ref); free(u_ref); free(mid_ref); free(y_ref);
    return fail;
}

static int test_i24_extremes(void) {
    /* Verify zero overflow at worst-case K_sub=256 (a_u8=255, w_s8=-128 -> -8,355,840, and +127 -> +8,290,320). */
    uint8_t *pool = roar_vtcm_ptr(VTCM_HMX_POOL_OFF);
    uint8_t *bias = pool + ROAR_I8_BIAS_OFF;
    uint8_t *act  = pool + ROAR_I8_HEADER_BYTES;
    uint8_t *wgt  = act + 16384u;
    uint8_t *out  = wgt + 16384u;
    roar_i8_init_bias(bias);

    const uint32_t k = 256u, n = 64u, m = 32u;
    q8_mat_t w = alloc_q8_mat(n, k, 0, 0, 0);
    float *x = (float *)malloc((size_t)m * k * sizeof(float));
    float *y = (float *)calloc((size_t)m * n, sizeof(float));
    double *yr = (double *)malloc((size_t)m * n * sizeof(double));
    for (uint32_t r = 0; r < n; r++) {
        int8_t *qr = (int8_t *)(w.qs + (size_t)r * w.row_stride);
        uint16_t *sr = (uint16_t *)((uint8_t *)w.sc + (size_t)r * w.sc_stride);
        int8_t wv = (r < 32u) ? -128 : 127;
        for (uint32_t c = 0; c < k; c++) qr[c] = wv;
        for (uint32_t g = 0; g < k / 32u; g++) sr[g] = roar_f32_to_f16_rne(0.01f);
    }
    for (size_t i = 0; i < (size_t)m * k; i++) x[i] = 1.0f;

    int used = roar_hmx_i8_q8_gemm_f32(w.qs, w.sc, n, k, w.row_stride, w.sc_stride, x, m, NULL, y, 0, 0);
    q8_gemm_ref_f64(&w, x, m, NULL, yr);
    double rl2 = rel_l2_f64(y, yr, (size_t)m * n);
    printf("  I24_EXTREME worst-case         M=%-3u N=%-4u K=%-4u  used=%d  rel_l2=%.6f  y[0]=%.2f (ref=%.2f)\n",
           m, n, k, used, rl2, (double)y[0], yr[0]);
    (void)out;
    int fail = (used != 1 || rl2 > 1e-4);
    free_q8_mat(&w); free(x); free(y); free(yr);
    return fail;
}

static int test_method7_selftests(void) {
    /* ROAR_SELFTEST_HMX_W8A8_GEMM (9) */
    const uint32_t batch = 32u, n = 96u, k = 256u;
    q8_mat_t w = alloc_q8_mat(n, k, 41, 1, 0);
    float *x = (float *)malloc((size_t)batch * k * sizeof(float));
    float *y = (float *)calloc((size_t)batch * n, sizeof(float));
    for (size_t i = 0; i < (size_t)batch * k; i++) x[i] = rng_f32(-1.0f, 1.0f);

    RoarSelftestIn sin;
    memset(&sin, 0, sizeof(sin));
    sin.op = ROAR_SELFTEST_HMX_W8A8_GEMM;
    sin.m = batch; sin.n = n; sin.k = k;
    sin.row_stride = w.row_stride; sin.sc_stride = w.sc_stride;
    RoarSelftestOut sout;
    memset(&sout, 0, sizeof(sout));
    roar_remote_arg_t pra[6];
    memset(pra, 0, sizeof(pra));
    pra[0].buf.pv = &sin;  pra[0].buf.nLen = sizeof(sin);
    pra[1].buf.pv = w.qs;  pra[1].buf.nLen = (size_t)n * w.row_stride;
    pra[2].buf.pv = w.sc;  pra[2].buf.nLen = (size_t)n * w.sc_stride;
    pra[3].buf.pv = x;     pra[3].buf.nLen = (size_t)batch * k * sizeof(float);
    pra[4].buf.pv = &sout; pra[4].buf.nLen = sizeof(sout);
    pra[5].buf.pv = y;     pra[5].buf.nLen = (size_t)batch * n * sizeof(float);
    uint32_t sc = (ROAR_DSP_METHOD_SELFTEST << 24) | (4u << 16) | (2u << 8);
    int rc = roar_dsp_skel_handle_invoke(ROAR_DSP_MAGIC, sc, pra);
    int fail = (rc != 0 || sout.status != 0 || sout.out_u32 != 1u);
    printf("  METHOD7 W8A8_GEMM (9)          rc=%d status=%d out_u32=%u\n", rc, sout.status, sout.out_u32);
    free_q8_mat(&w); free(x); free(y);

    /* ROAR_SELFTEST_HMX_W8A8_SWIGLU (10) */
    const uint32_t d_model = 256u, d_ff = 128u;
    q8_mat_t gw = alloc_q8_mat(d_ff, d_model, 41, 1, 0);
    q8_mat_t uw = alloc_q8_mat(d_ff, d_model, 41, 1, 0);
    q8_mat_t dw = alloc_q8_mat(d_model, d_ff, 41, 1, 0);
    size_t g_qsb = (size_t)d_ff * gw.row_stride, g_scb = (size_t)d_ff * gw.sc_stride;
    size_t u_qsb = (size_t)d_ff * uw.row_stride, u_scb = (size_t)d_ff * uw.sc_stride;
    size_t d_qsb = (size_t)d_model * dw.row_stride, d_scb = (size_t)d_model * dw.sc_stride;
    size_t off_g_sc = align_up((uint32_t)g_qsb, 128u);
    size_t off_u_qs = align_up((uint32_t)(off_g_sc + g_scb), 128u);
    size_t off_u_sc = align_up((uint32_t)(off_u_qs + u_qsb), 128u);
    size_t off_d_qs = align_up((uint32_t)(off_u_sc + u_scb), 128u);
    size_t off_d_sc = align_up((uint32_t)(off_d_qs + d_qsb), 128u);
    void *slab_mem = NULL;
    if (posix_memalign(&slab_mem, 128u, off_d_sc + d_scb) != 0) exit(2);
    uint8_t *slab = (uint8_t *)slab_mem;
    memcpy(slab, gw.qs, g_qsb); memcpy(slab + off_g_sc, gw.sc, g_scb);
    memcpy(slab + off_u_qs, uw.qs, u_qsb); memcpy(slab + off_u_sc, uw.sc, u_scb);
    memcpy(slab + off_d_qs, dw.qs, d_qsb); memcpy(slab + off_d_sc, dw.sc, d_scb);
    uint64_t slab_va[1] = { (uint64_t)(uintptr_t)slab };
    RoarMatDesc mats[3] = {
        { 0u, 0u, (uint32_t)off_g_sc, d_ff, d_model, gw.row_stride, gw.sc_stride, ROAR_DTYPE_Q8_0 },
        { 0u, (uint32_t)off_u_qs, (uint32_t)off_u_sc, d_ff, d_model, uw.row_stride, uw.sc_stride, ROAR_DTYPE_Q8_0 },
        { 0u, (uint32_t)off_d_qs, (uint32_t)off_d_sc, d_model, d_ff, dw.row_stride, dw.sc_stride, ROAR_DTYPE_Q8_0 },
    };
    float *sx = (float *)malloc((size_t)batch * d_model * sizeof(float));
    float *sy = (float *)calloc((size_t)batch * d_model, sizeof(float));
    float *sscratch = (float *)calloc((size_t)2u * batch * d_ff, sizeof(float));
    for (size_t i = 0; i < (size_t)batch * d_model; i++) sx[i] = rng_f32(-1.0f, 1.0f);

    memset(&sin, 0, sizeof(sin));
    sin.op = ROAR_SELFTEST_HMX_W8A8_SWIGLU;
    sin.m = batch;
    sin.aux_va = (uint64_t)(uintptr_t)slab_va;
    sin.aux_u32 = 1u;
    memset(&sout, 0, sizeof(sout));
    memset(pra, 0, sizeof(pra));
    pra[0].buf.pv = &sin;     pra[0].buf.nLen = sizeof(sin);
    pra[1].buf.pv = sx;       pra[1].buf.nLen = (size_t)batch * d_model * sizeof(float);
    pra[2].buf.pv = mats;     pra[2].buf.nLen = sizeof(mats);
    pra[3].buf.pv = &sout;    pra[3].buf.nLen = sizeof(sout);
    pra[4].buf.pv = sy;       pra[4].buf.nLen = (size_t)batch * d_model * sizeof(float);
    pra[5].buf.pv = sscratch; pra[5].buf.nLen = (size_t)2u * batch * d_ff * sizeof(float);
    sc = (ROAR_DSP_METHOD_SELFTEST << 24) | (3u << 16) | (3u << 8);
    rc = roar_dsp_skel_handle_invoke(ROAR_DSP_MAGIC, sc, pra);
    int fail2 = (rc != 0 || sout.status != 0 || sout.out_u32 != 1u);
    printf("  METHOD7 W8A8_SWIGLU (10)       rc=%d status=%d out_u32=%u\n", rc, sout.status, sout.out_u32);

    free(slab_mem); free_q8_mat(&gw); free_q8_mat(&uw); free_q8_mat(&dw);
    free(sx); free(sy); free(sscratch);
    return fail || fail2;
}

int main(void) {
    RoarDspInitIn in;
    RoarDspInitOut out;
    memset(&in, 0, sizeof(in));
    memset(&out, 0, sizeof(out));
    in.req_threads = 4u;
    in.req_vtcm_bytes = 8u * 1024u * 1024u;
    in.udma_mode = 1u;
    in.hmx_flags = ROAR_INIT_HMX_ENABLE;
    if (roar_op_init(&in, &out) != 0 || !out.hmx_ok) {
        fprintf(stderr, "roar_op_init failed\n");
        return 2;
    }

    int fails = 0;
    printf("=== W8A8 (U8 x S8) HMX Unit Tests ===\n");
    /* Worst-case 24-bit signed accumulator check */
    fails += test_i24_extremes();
    /* Pure subnormal scales (< 2^-14) */
    fails += test_gemm_shape("subnormal_only", 32u, 128u, 256u, 100, 1);
    /* Non-multiple-of-32/64 tails */
    fails += test_gemm_shape("tail_M5_N35_K96", 5u, 35u, 96u, 41, 0);
    fails += test_gemm_shape("tail_M37_N96_K288", 37u, 96u, 288u, 41, 0);
    fails += test_gemm_shape("tail_M138_N1024_K320", 138u, 1024u, 320u, 41, 0);
    /* Model encoder shapes (Nano, 2B, Parakeet, Whisper) */
    fails += test_gemm_shape("nano_768x768", 32u, 768u, 768u, 41, 0);
    fails += test_gemm_shape("nano_768x2304", 16u, 2304u, 768u, 41, 0);
    fails += test_gemm_shape("nano_2304x768", 16u, 768u, 2304u, 41, 0);
    fails += test_gemm_shape("c2b_1280x1280", 12u, 1280u, 1280u, 41, 0);
    fails += test_gemm_shape("c2b_1280x3840", 8u, 3840u, 1280u, 41, 0);
    fails += test_gemm_shape("parakeet_1024x4096", 8u, 1024u, 4096u, 41, 0);
    fails += test_gemm_shape("whisper_s_768x3072", 8u, 3072u, 768u, 41, 0);
    fails += test_gemm_shape("whisper_l_1280x5120", 4u, 1280u, 5120u, 41, 0);
    /* Outlier fallback (Cohere 2B Layer 45 ~29k) */
    fails += test_outlier_fallback();
    /* Fused SwiGLU */
    fails += test_swiglu("tail_M13_d288_ff96", 13u, 288u, 96u, 0);
    fails += test_swiglu("nano_M37_d768_ff2304", 37u, 768u, 2304u, 0);
    fails += test_swiglu("mid_outlier_fp16_down", 16u, 256u, 128u, 1);
    /* Method 7 selftests 9 & 10 */
    fails += test_method7_selftests();

    roar_op_shutdown();
    if (fails != 0) {
        fprintf(stderr, "FAILED: %d test(s)\n", fails);
        return 1;
    }
    printf("ALL W8A8 HMX UNIT TESTS PASSED\n");
    return 0;
}
