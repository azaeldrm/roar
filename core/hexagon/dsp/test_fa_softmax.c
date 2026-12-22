/* SPDX-License-Identifier: MIT */
/*
 * Host PC unit test for the 4-row L1-buffered no-mask online softmax C mirror
 * (roar-fa-softmax-ref.h, mirroring fa_softmax_thread_nomask in flash-attn-ops.c):
 *
 * Tests multi-shape and multi-block online softmax (L1 <= 512 and VTCM > 512
 * paths) for row counts and column counts that are NOT multiples of 4 rows or
 * 32/64 columns, verifying every row sums to 1 within tolerance, weights match
 * a double-precision reference, tail P columns are zero, and poisoned padding
 * rows do not contaminate valid rows.
 *
 * Note: This tests the host C mirror (tile indexing, remainder masking/zeroing,
 * and online m/l/D rescaling), not the shipped HVX vector instructions.
 */
#include "roar-fa-softmax-ref.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t g_rng_state = 0x13579BDFu;

static float next_uniform(float lo, float hi) {
    uint32_t x = g_rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng_state = x;
    const float u = (float) (x & 0x00FFFFFFu) / (float) 0x01000000u;
    return lo + (hi - lo) * u;
}

typedef struct {
    const char * name;
    size_t       n_rows_g;
    size_t       Bc;
    size_t       n_blocks;
    size_t       block_kv[4];
    float        logit_lo;
    float        logit_hi;
    float        block_shift; /* per-block additive logit shift to stress online D rescaling */
} quad_case_t;

static int run_quad_case(const quad_case_t * tc, double * out_max_sum_err, double * out_max_w_err) {
    size_t total_kv = 0;
    for (size_t b = 0; b < tc->n_blocks; ++b) {
        total_kv += tc->block_kv[b];
    }

    const size_t n_row_tiles   = (tc->n_rows_g + 31u) >> 5;
    const size_t n_row_vec_cnt = (tc->n_rows_g + 63u) >> 6;
    const size_t padded_rows   = n_row_tiles * 32u;
    const size_t vec_rows      = n_row_vec_cnt * 64u;
    const size_t tile_elms     = padded_rows * tc->Bc;
    const size_t rb_stride     = (tc->Bc + 63u) >> 6;

    uint16_t * s_tiles       = (uint16_t *) calloc(tile_elms, sizeof(uint16_t));
    uint16_t * p_tiles       = (uint16_t *) calloc(tile_elms, sizeof(uint16_t));
    uint16_t * d_tiles       = (uint16_t *) calloc(n_row_tiles * 1024u, sizeof(uint16_t));
    uint16_t * vtcm_row_bufs = (uint16_t *) calloc(4u * rb_stride * 64u, sizeof(uint16_t));
    float *    m_vec         = (float *) calloc(vec_rows, sizeof(float));
    float *    l_vec         = (float *) calloc(vec_rows, sizeof(float));

    /* Store all FP16 logits S_all[r, c] and reconstructed unnormalized P_acc[r, c] across blocks. */
    uint16_t * s_all = (uint16_t *) calloc(tc->n_rows_g * total_kv, sizeof(uint16_t));
    double *   w_acc = (double *) calloc(tc->n_rows_g * total_kv, sizeof(double));

    if (!s_tiles || !p_tiles || !d_tiles || !vtcm_row_bufs || !m_vec || !l_vec || !s_all || !w_acc) {
        fprintf(stderr, "FAIL: out of memory in %s\n", tc->name);
        return 1;
    }

    /* Initialize running m = -65504.0 (HTP_FA_M_INITIAL_VAL) and l = 0.0. */
    for (size_t r = 0; r < vec_rows; ++r) {
        m_vec[r] = -65504.0f;
        l_vec[r] = 0.0f;
    }

    size_t kv_offset = 0;
    int    used_l1   = -1;
    for (size_t b = 0; b < tc->n_blocks; ++b) {
        const size_t kv_rows = tc->block_kv[b];

        /* Poison entire S and P buffers before filling valid region. */
        for (size_t i = 0; i < tile_elms; ++i) {
            s_tiles[i] = 0x7E00u; /* +NaN in padding rows/cols */
            p_tiles[i] = 0x3C00u; /* +1.0 to catch missing tail zeroing */
        }
        memset(d_tiles, 0, n_row_tiles * 1024u * sizeof(uint16_t));

        /* Fill valid rows/cols with FP16 logits (already scaled by log2(e) as in HMX FA). */
        const float shift = tc->block_shift * (float) b;
        for (size_t r = 0; r < tc->n_rows_g; ++r) {
            for (size_t c = 0; c < kv_rows; ++c) {
                const float    val = next_uniform(tc->logit_lo, tc->logit_hi) + shift;
                const uint16_t h   = roar_fa_f32_to_f16(val);
                s_all[r * total_kv + kv_offset + c]         = h;
                s_tiles[roar_fa_hmx_tile_idx(r, c, tc->Bc)] = h;
            }
            /* Poison remaining columns in the last 64-col chunk with huge positive values (+65504)
             * to verify tail masking in Pass 1 and tail zeroing in Pass 2! */
            const size_t chunk_end = ((kv_rows + 63u) & ~(size_t) 63u);
            for (size_t c = kv_rows; c < chunk_end; ++c) {
                s_tiles[roar_fa_hmx_tile_idx(r, c, tc->Bc)] = 0x7BFFu; /* +65504.0 */
            }
        }

        used_l1 = roar_fa_softmax_quad_nomask_block(
            s_tiles, p_tiles, m_vec, l_vec, d_tiles, vtcm_row_bufs,
            tc->n_rows_g, kv_rows, tc->Bc);

        /* Verify every padded column in the written chunks is strictly +0.0 (0x0000). */
        const size_t chunk_end = ((kv_rows + 63u) & ~(size_t) 63u);
        for (size_t r = 0; r < tc->n_rows_g; ++r) {
            for (size_t c = kv_rows; c < chunk_end; ++c) {
                const uint16_t ph = p_tiles[roar_fa_hmx_tile_idx(r, c, tc->Bc)];
                if (ph != 0x0000u) {
                    fprintf(stderr, "FAIL[%s]: non-zero tail P[%zu,%zu] = 0x%04x (kv_rows=%zu)\n",
                            tc->name, r, c, ph, kv_rows);
                    goto fail;
                }
            }
        }

        /* Online update of accumulated weights: rescale prior blocks by D[r], append P_b[r, :]. */
        for (size_t r = 0; r < tc->n_rows_g; ++r) {
            const size_t   r0 = r >> 5;
            const size_t   r1 = r & 31u;
            const uint16_t dh = d_tiles[r0 * 1024u + roar_fa_hmx_diag_idx(r1)];
            const double   df = (double) roar_fa_f16_to_f32(dh);
            for (size_t c = 0; c < kv_offset; ++c) {
                w_acc[r * total_kv + c] *= df;
            }
            for (size_t c = 0; c < kv_rows; ++c) {
                const uint16_t ph = p_tiles[roar_fa_hmx_tile_idx(r, c, tc->Bc)];
                w_acc[r * total_kv + kv_offset + c] = (double) roar_fa_f16_to_f32(ph);
            }
        }

        kv_offset += kv_rows;
    }

    const int expect_l1 = (tc->Bc <= 512u) ? 1 : 0;
    if (used_l1 != expect_l1) {
        fprintf(stderr, "FAIL[%s]: expected use_l1=%d, got %d\n", tc->name, expect_l1, used_l1);
        goto fail;
    }

    /* Compare normalized attention weights against exact double-precision softmax(2^S). */
    double max_sum_err = 0.0;
    double max_w_err   = 0.0;
    for (size_t r = 0; r < tc->n_rows_g; ++r) {
        const double inv_l = 1.0 / (double) l_vec[r];
        if (!isfinite(inv_l) || l_vec[r] <= 0.0f) {
            fprintf(stderr, "FAIL[%s]: invalid l_vec[%zu] = %g\n", tc->name, r, l_vec[r]);
            goto fail;
        }

        double row_sum = 0.0;
        double ref_max = -INFINITY;
        for (size_t c = 0; c < total_kv; ++c) {
            const double sv = (double) roar_fa_f16_to_f32(s_all[r * total_kv + c]);
            if (sv > ref_max) {
                ref_max = sv;
            }
            row_sum += w_acc[r * total_kv + c] * inv_l;
        }

        const double sum_err = fabs(row_sum - 1.0);
        if (sum_err > max_sum_err) {
            max_sum_err = sum_err;
        }

        double ref_denom = 0.0;
        for (size_t c = 0; c < total_kv; ++c) {
            const double sv = (double) roar_fa_f16_to_f32(s_all[r * total_kv + c]);
            ref_denom += exp2(sv - ref_max);
        }
        for (size_t c = 0; c < total_kv; ++c) {
            const double sv    = (double) roar_fa_f16_to_f32(s_all[r * total_kv + c]);
            const double ref_w = exp2(sv - ref_max) / ref_denom;
            const double got_w = w_acc[r * total_kv + c] * inv_l;
            const double w_err = fabs(got_w - ref_w);
            if (w_err > max_w_err) {
                max_w_err = w_err;
            }
        }
    }

    if (max_sum_err > *out_max_sum_err) {
        *out_max_sum_err = max_sum_err;
    }
    if (max_w_err > *out_max_w_err) {
        *out_max_w_err = max_w_err;
    }

    /* Stated error bounds (FP16 P/D quantization + FP32 l accumulation). */
    if (max_sum_err > 2.0e-3 || max_w_err > 1.5e-3) {
        fprintf(stderr, "FAIL[%s]: max_sum_err=%.6e max_w_err=%.6e\n", tc->name, max_sum_err, max_w_err);
        goto fail;
    }

    free(s_tiles);
    free(p_tiles);
    free(d_tiles);
    free(vtcm_row_bufs);
    free(m_vec);
    free(l_vec);
    free(s_all);
    free(w_acc);
    return 0;

fail:
    free(s_tiles);
    free(p_tiles);
    free(d_tiles);
    free(vtcm_row_bufs);
    free(m_vec);
    free(l_vec);
    free(s_all);
    free(w_acc);
    return 1;
}

static int test_quad_softmax_shapes(void) {
    const quad_case_t cases[] = {
        /* Tiny & non-multiple-of-4 rows, non-multiple-of-32/64 cols (L1 path) */
        { "1x1",                 1,  64, 1, {   1,   0,   0,   0 }, -8.0f,  4.0f,  0.0f },
        { "1x2_sharp",           1,  64, 1, {   2,   0,   0,   0 }, -1.0f,  0.0f,  0.0f },
        { "2x7",                 2,  64, 1, {   7,   0,   0,   0 }, -6.0f,  6.0f,  0.0f },
        { "3x31",                3,  64, 1, {  31,   0,   0,   0 }, -5.0f,  5.0f,  0.0f },
        { "5x32_exact32",        5,  64, 1, {  32,   0,   0,   0 }, -12.0f, 0.0f,  0.0f },
        { "5x33",                5,  64, 1, {  33,   0,   0,   0 }, -10.0f, 3.0f,  0.0f },
        { "7x63",                7,  64, 1, {  63,   0,   0,   0 }, -4.0f,  4.0f,  0.0f },
        { "9x64_exact64",        9,  64, 1, {  64,   0,   0,   0 }, -16.0f, 0.0f,  0.0f },
        { "13x65",              13, 128, 1, {  65,   0,   0,   0 }, -6.0f,  6.0f,  0.0f },
        { "31x95",              31, 128, 1, {  95,   0,   0,   0 }, -8.0f,  8.0f,  0.0f },
        { "33x127",             33, 128, 1, { 127,   0,   0,   0 }, -6.0f,  6.0f,  0.0f },
        { "63x156",             63, 192, 1, { 156,   0,   0,   0 }, -7.0f,  5.0f,  0.0f },
        { "65x348",             65, 384, 1, { 348,   0,   0,   0 }, -6.0f,  6.0f,  0.0f },
        { "100x512_L1_max",    100, 512, 1, { 512,   0,   0,   0 }, -8.0f,  4.0f,  0.0f },
        /* VTCM fallback path (Bc > 512) with odd row & col counts */
        { "35x513_VTCM",        35, 576, 1, { 513,   0,   0,   0 }, -6.0f,  6.0f,  0.0f },
        { "67x577_VTCM",        67, 640, 1, { 577,   0,   0,   0 }, -5.0f,  5.0f,  0.0f },
        /* Extreme negative logits with non-multiple-of-64 tail columns */
        { "11x77_extreme_neg",  11, 128, 1, {  77,   0,   0,   0 }, -65500.0f, -65492.0f, 0.0f },
        /* Whisper encoder exact KV split (448+448+448+156=1500) with odd row count */
        { "67x1500_whisper",    67, 448, 4, { 448, 448, 448, 156 }, -6.0f,  6.0f,  0.0f },
        /* Multi-block with rising block maxima (forces heavy D rescaling every block) */
        { "37x221_rising_m",    37, 128, 4, {  64,  64,  64,  29 }, -4.0f,  2.0f,  2.5f },
        /* Multi-block with falling block maxima (D == 1.0 after block 0) */
        { "39x221_falling_m",   39, 128, 4, {  64,  64,  64,  29 },  2.0f,  8.0f, -2.5f },
        /* Multi-block VTCM fallback (Bc = 576 > 512) */
        { "19x1165_VTCM_multi", 19, 576, 3, { 576, 576,  13,   0 }, -6.0f,  6.0f,  1.2f },
    };

    double       worst_sum_err = 0.0;
    double       worst_w_err   = 0.0;
    const size_t n_cases       = sizeof(cases) / sizeof(cases[0]);
    for (size_t i = 0; i < n_cases; ++i) {
        if (run_quad_case(&cases[i], &worst_sum_err, &worst_w_err) != 0) {
            return 1;
        }
    }

    printf("test_quad_softmax_shapes (host C mirror): %zu/%zu cases PASS (max_row_sum_err=%.6e, max_weight_err=%.6e)\n",
           n_cases, n_cases, worst_sum_err, worst_w_err);
    return 0;
}

int main(void) {
    if (test_quad_softmax_shapes() != 0) {
        return 1;
    }
    printf("ALL PASS\n");
    return 0;
}
