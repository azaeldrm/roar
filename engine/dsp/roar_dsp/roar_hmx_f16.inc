/* SPDX-License-Identifier: MIT
 * Clean-room Hexagon HMX FP16 32x32 GEMM + Async Overlapped VTCM Ring Pipeline
 * + Fused Single-Mid-Buffer SwiGLU.
 *
 * Sources (clean-room):
 *  - Qualcomm Hexagon HMX Programmer's Reference Manual (80-N2040-62 Rev. AA)
 *  - core/hexagon/htp/hmx-utils.h (MIT)
 *  - Google XNNPACK xnn-f16-hmx.c.in (BSD-3-Clause)
 *  - Upstream LLVM Hexagon headers a3d24e4a (Apache-2.0)
 *
 * Numerical invariant (Cohere 2B Layer 45 ~29k outlier + 41% < 2^-14 subnormal Q8_0 scales):
 *  - Per-row power-of-2 activation scale s_a[m] = 2^e_a => |X[m,k] / s_a[m]| <= 2.0
 *  - Per-row power-of-2 weight scale s_w[n] = 2^e_w     => |W[n,k] / s_w[n]| <= 2.0
 *  - Every product <= 4.0; chunked K_chunk <= 1024..4096 => |sum| <= 16,384 < 65,504!
 *  - Zero FP16 overflow AND tiny subnormal Q8_0 scales are lifted cleanly into normal FP16!
 *
 * Hardware invariants:
 *  - ZERO scalar memw/memh/memuh reads from VTCM (all VTCM reads use 128 B HVX vmem).
 *  - Max 32 croutons per :deep packet (Rt[dC] is 5 bits!).
 *  - Volatile read of final uint32_t (+2044) before syncht (HMX runs asynchronously!).
 *  - Every vscatter destination base is 4096 B-aligned so no 2*2048 B pair scatter crosses
 *    a 4 MiB VTCM TLB page boundary.
 *  - Under ROAR_HMX_HOST_SIM=1, executes exact IEEE FP16 32x32 tile matmul on host CPU
 *    using the exact same tile-packing, interleaving, scaling, and async ring layout.
 */
#ifndef ROAR_DSP_HMX_F16_INC
#define ROAR_DSP_HMX_F16_INC

#define ROAR_HMX_TILE_ROWS    32u
#define ROAR_HMX_TILE_COLS    32u
#define ROAR_HMX_TILE_ELMS    1024u
#define ROAR_HMX_TILE_BYTES   2048u
#define ROAR_HMX_MAX_BATCH    160u
#define ROAR_HMX_MIN_BATCH    4u
#define ROAR_HMX_MAX_DEEP     32u
#define ROAR_HMX_MIN_SLOTS    4u
#define ROAR_HMX_MAX_SLOTS    8u
#define ROAR_HMX_MAX_K_CHUNK  4096u
#define ROAR_HMX_BIAS_BYTES   4096u /* 2048 B bias tile + 2048 B pad so arena is 4096 B-aligned for vscatter */

/* Per-row power-of-2 scale tables in DDR (never VTCM — scalar reads!). */
static float g_hmx_sa[ROAR_HMX_MAX_BATCH]     __attribute__((aligned(64)));
static float g_hmx_inv_sa[ROAR_HMX_MAX_BATCH] __attribute__((aligned(64)));
static float g_hmx_sw[8192]                   __attribute__((aligned(64)));
static float g_hmx_inv_sw[8192]               __attribute__((aligned(64)));
static float g_hmx_sw_up[8192]                __attribute__((aligned(64)));
static float g_hmx_inv_sw_up[8192]            __attribute__((aligned(64)));
/* DDR FP32 staging when K > k_chunk or for fused SwiGLU output scaling */
#define ROAR_HMX_MAX_M_TILE_ACC (ROAR_HMX_MAX_BATCH * 4096u)
/* Per-(m, kt) power-of-2 scales for in-place FP16 mid_act inside fused SwiGLU (d_ff <= 4096 -> nk <= 128). */
#define ROAR_HMX_MAX_MID_NK     128u
static float g_hmx_mid_sc[ROAR_HMX_MAX_BATCH * ROAR_HMX_MAX_MID_NK] __attribute__((aligned(64)));

static inline void roar_hmx_spin_pause(void) {
#ifdef __hexagon__
    __asm__ volatile("pause(#16)" ::: "memory");
#else
    __asm__ volatile("" ::: "memory");
#endif
}

/* Execute one 32x32 HMX FP16 matmul (n_k_tiles * 32 K-elements) for a single M-tile (32 rows)
 * and a single N-tile (32 cols). */
static inline void roar_hmx_wait_tile(const void *out_tile) {
#ifdef __hexagon__
    (void)*(const volatile uint32_t *)((const uint8_t *)out_tile + (ROAR_HMX_TILE_BYTES - 4u));
    __asm__ volatile("syncht" ::: "memory");
#else
    (void)out_tile;
#endif
}

static inline void roar_hmx_matmul_tile_f16_nowait(
    const void *bias_tile,
    const void *act_tiles,  /* n_k_tiles contiguous 2048 B FP16 activation croutons */
    const void *wgt_tiles,  /* n_k_tiles contiguous 2048 B FP16 weight tiles */
    void       *out_tile,   /* 2048 B FP16 output tile */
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
#elif defined(ROAR_HMX_HOST_SIM)
    (void)bias_tile;
    const uint16_t *a_all = (const uint16_t *)act_tiles;
    const uint16_t *w_all = (const uint16_t *)wgt_tiles;
    uint16_t *o = (uint16_t *)out_tile;
    const float *lut = roar_f16_lut();

    float acc[32][32];
    for (uint32_t lm = 0u; lm < 32u; lm++) {
        for (uint32_t ln = 0u; ln < 32u; ln++) acc[lm][ln] = 0.0f;
    }

    for (uint32_t kt = 0u; kt < n_k_tiles; kt++) {
        const uint16_t *at = a_all + (size_t)kt * ROAR_HMX_TILE_ELMS;
        const uint16_t *wt = w_all + (size_t)kt * ROAR_HMX_TILE_ELMS;
        for (uint32_t lm = 0u; lm < 32u; lm++) {
            uint32_t a_row_off = (lm >> 1) * 64u + (lm & 1u);
            for (uint32_t lk = 0u; lk < 32u; lk++) {
                float av = lut[at[a_row_off + lk * 2u]];
                uint32_t w_k_off = (lk >> 1) * 64u + (lk & 1u);
                for (uint32_t ln = 0u; ln < 32u; ln++) {
                    float wv = lut[wt[w_k_off + ln * 2u]];
                    acc[lm][ln] += av * wv;
                }
            }
        }
    }

    for (uint32_t lm = 0u; lm < 32u; lm++) {
        uint32_t o_row_off = (lm >> 1) * 64u + (lm & 1u);
        for (uint32_t ln = 0u; ln < 32u; ln++) {
            o[o_row_off + ln * 2u] = roar_f32_to_f16_rne(acc[lm][ln]);
        }
    }
#else
    (void)bias_tile; (void)act_tiles; (void)wgt_tiles; (void)out_tile; (void)n_k_tiles;
#endif
}

static inline void roar_hmx_matmul_tile_f16(
    const void *bias_tile,
    const void *act_tiles,
    const void *wgt_tiles,
    void       *out_tile,
    uint32_t    n_k_tiles) {
    roar_hmx_matmul_tile_f16_nowait(bias_tile, act_tiles, wgt_tiles, out_tile, n_k_tiles);
    roar_hmx_wait_tile(out_tile);
}

/* Transpose scatter offsets (HMX PRM Sec 2.2.2, Fig. 7 & 8):
 * In an FP16 32x32 weight tile, input channel pair (2*w, 2*w+1) for output channel o
 * sits at byte offset w*128 + o*4. Extending w = 16..31 spans two consecutive 2048 B tiles. */
static const int32_t __attribute__((aligned(128))) roar_hmx_scat_offsets[32] = {
     0 * 128,  1 * 128,  2 * 128,  3 * 128,  4 * 128,  5 * 128,  6 * 128,  7 * 128,
     8 * 128,  9 * 128, 10 * 128, 11 * 128, 12 * 128, 13 * 128, 14 * 128, 15 * 128,
    16 * 128, 17 * 128, 18 * 128, 19 * 128, 20 * 128, 21 * 128, 22 * 128, 23 * 128,
    24 * 128, 25 * 128, 26 * 128, 27 * 128, 28 * 128, 29 * 128, 30 * 128, 31 * 128,
};

static inline void roar_hmx_scatter_sync(void *vtcm_addr) {
#ifdef __hexagon__
    HVX_Vector dummy;
    __asm__ volatile("vmem(%1+#0):scatter_release\n"
                     "%0 = vmem(%1+#0)\n"
                     : "=v"(dummy)
                     : "r"(vtcm_addr)
                     : "memory");
#else
    (void)vtcm_addr;
#endif
}

/* Zero VTCM tile buffer using 128 B HVX stores (no scalar loop or memset@plt). */
static inline void roar_hmx_zero_tiles(void *dst, size_t n_bytes) {
    HVX_Vector v_zero = Q6_V_vzero();
    uint8_t *p = (uint8_t *)dst;
    size_t n_vec = n_bytes >> 7;
    for (size_t i = 0u; i < n_vec; i++) {
        *((HVX_Vector *)(void *)(p + (i << 7))) = v_zero;
    }
    size_t done = n_vec << 7;
    if (done < n_bytes) {
        roar_memset_zero(p + done, n_bytes - done);
    }
}

/* Safe partial load of 1..63 FP32 elements into 2 x 32-lane HVX vectors (zero-padded). */
static inline void roar_hmx_load_f32x64_partial(
    const float *src, uint32_t count, HVX_Vector *v0_out, HVX_Vector *v1_out) {
    float buf[64] __attribute__((aligned(128)));
    roar_memset_zero(buf, sizeof(buf));
    if (src && count > 0u) {
        if (count > 64u) count = 64u;
        for (uint32_t i = 0u; i < count; i++) buf[i] = src[i];
    }
    *v0_out = *(const HVX_Vector *)(const void *)(buf +  0u);
    *v1_out = *(const HVX_Vector *)(const void *)(buf + 32u);
}

/* Pack FP32 activations X[m_valid, k_chunk] (starting at col k0, row stride cols)
 * into HMX activation tiles ordered [m_tile][k_tile], with per-row power-of-2 scale.
 * HVX-vectorized using Q6_W_vshuff_VVR(v1, v0, -2) + l2fetch prefetch. */
typedef struct {
    const float *x;
    uint32_t     m_valid;
    uint32_t     cols;
    uint32_t     k0;
    uint32_t     k_chunk;
    uint32_t     nk;
    uint16_t    *act_tiles;
    const float *inv_sa;
} roar_hmx_pack_act_job_t;

ROAR_NOINLINE static void roar_hmx_pack_act_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_hmx_pack_act_job_t *j = (const roar_hmx_pack_act_job_t *)arg;
    const HVX_Vector v_zero = Q6_V_vzero();
    uint32_t nk = j->nk;
    uint32_t k0 = j->k0;
    uint32_t k_chunk = j->k_chunk;
    uint32_t cols = j->cols;
    uint32_t k_valid_total = (k0 < cols) ? (cols - k0) : 0u;
    if (k_valid_total > k_chunk) k_valid_total = k_chunk;

    for (uint32_t pair_idx = start; pair_idx < end; pair_idx++) {
        uint32_t mt = pair_idx >> 4;
        uint32_t r1_half = pair_idx & 15u;
        uint32_t lm = r1_half * 2u;
        uint32_t m0 = mt * 32u + lm;
        uint32_t m1 = m0 + 1u;

        /* Prefetch next row pair (2 rows ahead) into L2 while packing current pair */
        if (pair_idx + 1u < end) {
            uint32_t m_pf = m0 + 2u;
            if (m_pf < j->m_valid) {
                roar_l2fetch_1d(j->x + (size_t)m_pf * cols + k0, k_valid_total * (uint32_t)sizeof(float));
                if (m_pf + 1u < j->m_valid) {
                    roar_l2fetch_1d(j->x + (size_t)(m_pf + 1u) * cols + k0, k_valid_total * (uint32_t)sizeof(float));
                }
            }
        }

        const float *x0 = (m0 < j->m_valid) ? (j->x + (size_t)m0 * cols + k0) : NULL;
        const float *x1 = (m1 < j->m_valid) ? (j->x + (size_t)m1 * cols + k0) : NULL;
        HVX_Vector v_inv0 = roar_hvx_vsplat_f32((m0 < j->m_valid) ? j->inv_sa[m0] : 0.0f);
        HVX_Vector v_inv1 = roar_hvx_vsplat_f32((m1 < j->m_valid) ? j->inv_sa[m1] : 0.0f);
        uint16_t *mt_base = j->act_tiles + (size_t)mt * nk * ROAR_HMX_TILE_ELMS;

        uint32_t kt = 0u;
        for (; kt + 1u < nk; kt += 2u) {
            uint32_t kc = kt * 32u;
            HVX_Vector v0_hf = v_zero;
            HVX_Vector v1_hf = v_zero;
            if (kc + 64u <= k_valid_total) {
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
                uint32_t rem = (kc < k_valid_total) ? (k_valid_total - kc) : 0u;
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
            uint32_t rem = (kc < k_valid_total) ? (k_valid_total - kc) : 0u;
            if (rem > 32u) rem = 32u;
            HVX_Vector v0_hf = v_zero;
            HVX_Vector v1_hf = v_zero;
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

static void roar_hmx_pack_act_f32_to_tiles(
    const float *x,
    uint32_t     m_valid,
    uint32_t     m_pad,
    uint32_t     cols,
    uint32_t     k0,
    uint32_t     k_chunk,
    uint16_t    *act_tiles,
    const float *inv_sa) {
    uint32_t nk = (k_chunk + 31u) >> 5;
    uint32_t nm = m_pad >> 5;
    uint32_t total_pairs = nm * 16u;
    if (total_pairs == 0u || nk == 0u) return;

    roar_hmx_pack_act_job_t job;
    job.x         = x;
    job.m_valid   = m_valid;
    job.cols      = cols;
    job.k0        = k0;
    job.k_chunk   = k_chunk;
    job.nk        = nk;
    job.act_tiles = act_tiles;
    job.inv_sa    = inv_sa;

    if (total_pairs >= 16u && (nm >= 2u || k_chunk >= 256u)) {
        roar_parallel_for(total_pairs, roar_hmx_pack_act_worker, &job);
    } else {
        roar_hmx_pack_act_worker(0u, 1u, 0u, total_pairs, &job);
    }
}

/* Parallel pure-HVX per-row power-of-2 activation scales (zero scalar VTCM stalls!). */
typedef struct {
    const float *x;
    uint32_t     cols;
    float       *sa;
    float       *inv_sa;
} roar_hmx_act_sc_job_t;

ROAR_NOINLINE static void roar_hmx_act_sc_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_hmx_act_sc_job_t *j = (const roar_hmx_act_sc_job_t *)arg;
    for (uint32_t m = start; m < end; m++) {
        if (m + 2u < end) {
            roar_l2fetch_1d(j->x + (size_t)(m + 2u) * j->cols, j->cols * (uint32_t)sizeof(float));
        }
        float amax = roar_hvx_row_amax_f32(j->x + (size_t)m * j->cols, j->cols);
        roar_pow2_scale_for_max(amax, &j->sa[m], &j->inv_sa[m]);
    }
}

static void roar_hmx_compute_act_scales(
    const float *x,
    uint32_t m_valid,
    uint32_t cols,
    float *sa,
    float *inv_sa) {
    if (m_valid == 0u) return;
    roar_hmx_act_sc_job_t j = { x, cols, sa, inv_sa };
    if (m_valid >= 8u && (uint64_t)m_valid * cols >= 4096u) {
        roar_parallel_for(m_valid, roar_hmx_act_sc_worker, &j);
    } else {
        roar_hmx_act_sc_worker(0u, 1u, 0u, m_valid, &j);
    }
}

/* Pure-HVX per-row max_u16 weight scale scanner (ZERO scalar VTCM reads!).
 * Chunks over UDMA slot if sc_bytes > ROAR_UDMA_SLOT_BYTES. */
typedef struct {
    const uint16_t *sc_base;
    uint32_t        cols;
    uint32_t        sc_stride;
    float          *sw;
    float          *inv_sw;
} roar_hmx_wgt_sc_job_t;

ROAR_NOINLINE static void roar_hmx_wgt_sc_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)n_threads;
    const roar_hmx_wgt_sc_job_t *j = (const roar_hmx_wgt_sc_job_t *)arg;
    const uint32_t n_grp = (j->cols + 31u) >> 5;
    const uint32_t sc_stride = j->sc_stride;
    const HVX_Vector v_zero    = Q6_V_vzero();
    const HVX_Vector v_absmask = Q6_Vh_vsplat_R(0x7fff);
    uint16_t max_tmp[64] __attribute__((aligned(128)));

    uint8_t *slot = (roar_udma_is_ready() && sc_stride > 0u && (sc_stride & 127u) == 0u &&
                     sc_stride <= ROAR_UDMA_SLOT_BYTES)
                        ? roar_udma_slot_ptr(tid, 0u)
                        : NULL;
    uint32_t max_chunk_rows = slot ? (ROAR_UDMA_SLOT_BYTES / sc_stride) : 0u;
    if (max_chunk_rows == 0u) slot = NULL;

    uint32_t r0 = start;
    while (r0 < end) {
        uint32_t chunk_rows = end - r0;
        if (slot && chunk_rows > max_chunk_rows) chunk_rows = max_chunk_rows;

        const uint8_t *sc_ptr = (const uint8_t *)j->sc_base + (size_t)r0 * sc_stride;
        uint32_t sc_bytes = chunk_rows * sc_stride;
        int from_vtcm = 0;
        if (slot && sc_bytes > 0u && sc_bytes <= ROAR_UDMA_SLOT_BYTES) {
            uint32_t st = 0u;
            if (roar_udma_start_1d_bank(tid, 0u, sc_ptr, slot, sc_bytes) == 0 &&
                roar_udma_wait_bounded(ROAR_UDMA_DEFAULT_TIMEOUT, &st) == 0) {
                sc_ptr = slot;
                from_vtcm = 1;
            }
        }

        for (uint32_t i = 0u; i < chunk_rows; i++) {
            uint32_t r = r0 + i;
            const uint16_t *sr = (const uint16_t *)(const void *)(sc_ptr + (size_t)i * sc_stride);
            HVX_Vector v_max = v_zero;
            uint32_t g = 0u;
            for (; g + 64u <= n_grp; g += 64u) {
                HVX_Vector v = *(const HVX_UVector *)(const void *)(sr + g);
                v = Q6_V_vand_VV(v, v_absmask);
                v_max = Q6_Vuh_vmax_VuhVuh(v_max, v);
            }
            if (g < n_grp) {
                uint32_t rem = n_grp - g;
                HVX_Vector v;
                if (from_vtcm || (g + 64u) * 2u <= sc_stride) {
                    v = *(const HVX_UVector *)(const void *)(sr + g);
                } else {
                    uint16_t tail_buf[64] __attribute__((aligned(128)));
                    roar_memset_zero(tail_buf, sizeof(tail_buf));
                    for (uint32_t k = 0u; k < rem; k++) tail_buf[k] = sr[g + k];
                    v = *(const HVX_Vector *)(const void *)tail_buf;
                }
                HVX_VectorPred q_tail = Q6_Q_vsetq_R((int32_t)(rem * 2u));
                v = Q6_V_vmux_QVV(q_tail, v, v_zero);
                v = Q6_V_vand_VV(v, v_absmask);
                v_max = Q6_Vuh_vmax_VuhVuh(v_max, v);
            }

            /* Horizontal unsigned-16 max reduction -> aligned DDR stack max_tmp[0] */
            v_max = Q6_Vuh_vmax_VuhVuh(v_max, Q6_V_vror_VR(v_max, 64));
            v_max = Q6_Vuh_vmax_VuhVuh(v_max, Q6_V_vror_VR(v_max, 32));
            v_max = Q6_Vuh_vmax_VuhVuh(v_max, Q6_V_vror_VR(v_max, 16));
            v_max = Q6_Vuh_vmax_VuhVuh(v_max, Q6_V_vror_VR(v_max, 8));
            v_max = Q6_Vuh_vmax_VuhVuh(v_max, Q6_V_vror_VR(v_max, 4));
            v_max = Q6_Vuh_vmax_VuhVuh(v_max, Q6_V_vror_VR(v_max, 2));
            *((HVX_Vector *)(void *)max_tmp) = v_max;
            float smax = roar_f16_to_f32_ieee(max_tmp[0]);
            roar_pow2_scale_for_max(smax * 128.0f, &j->sw[r], &j->inv_sw[r]);
        }

        r0 += chunk_rows;
    }
}

static void roar_hmx_compute_wgt_scales(
    const uint16_t *sc_base,
    uint32_t rows,
    uint32_t cols,
    uint32_t sc_stride, /* bytes */
    float *sw,
    float *inv_sw) {
    if (rows == 0u) return;
    roar_hmx_wgt_sc_job_t j = { sc_base, cols, sc_stride, sw, inv_sw };
    if (rows >= 64u) {
        roar_parallel_for(rows, roar_hmx_wgt_sc_worker, &j);
    } else {
        roar_hmx_wgt_sc_worker(0u, 1u, 0u, rows, &j);
    }
}

/* Expand 1 N-tile (up to 32 rows) of Q8_0 weights for K-slice [k0, k0+k_chunk) into
 * HMX weight tile layout [k_tile] ordered as tile[(lk/2)*64 + ln*2 + (lk&1)].
 * 100% Pure-HVX 128-byte-per-iteration (4 Q8_0 blocks per load!), pre-converted
 * exact IEEE FP16->FP32 scales in L1D stack row_sc[128], ZERO scalar VTCM reads! */
/* Internal helper: pack 1 N-tile (up to 32 rows) of Q8_0 weights for K-slice [k0, k0+k_chunk)
 * into HMX weight tile layout [k_tile]. When sw_out != NULL (autoscale_wgt=1, k_chunk >= cols),
 * computes per-row smax -> sw_out[r], inv_sw_r directly from the already-UDMA'd sr (zero extra DDR pass!). */
ROAR_NOINLINE static void roar_hmx_pack_q8_wgt_ntile_core(
    const uint8_t  *qs_base,
    const uint16_t *sc_base,
    uint32_t        rows,
    uint32_t        cols,
    uint32_t        row_stride,
    uint32_t        sc_stride,
    uint32_t        n0,
    uint32_t        k0,
    uint32_t        k_chunk,
    const float    *inv_sw,
    float          *sw_out,
    uint16_t       *wgt_tiles) {
    uint32_t nk = (k_chunk + 31u) >> 5;
    uint32_t n_end = (n0 + 32u <= rows) ? 32u : (rows - n0);
    if (n_end == 0u || nk == 0u) return;
    uint32_t k_end = (k0 < cols) ? (cols - k0) : 0u;
    if (k_end > k_chunk) k_end = k_chunk;
    if (n_end < 32u || k_end < nk * 32u) {
        roar_hmx_zero_tiles(wgt_tiles, (size_t)nk * ROAR_HMX_TILE_BYTES);
    }

    const HVX_Vector     v_scat_base = *(const HVX_Vector *)(const void *)roar_hmx_scat_offsets;
    const HVX_VectorPred q_mask64    = Q6_Q_vsetq_R(64);
    const HVX_Vector     v_zero      = Q6_V_vzero();
    const HVX_Vector     v_absmask   = Q6_Vh_vsplat_R(0x7fff);
    float row_sc[128] __attribute__((aligned(128)));
    uint16_t max_tmp[64] __attribute__((aligned(128)));
    uint32_t sc_words_max = sc_stride >> 1;

    for (uint32_t ln = 0u; ln < n_end; ln++) {
        uint32_t r = n0 + ln;
        const uint8_t  *qr = qs_base + (size_t)r * row_stride + k0;
        const uint16_t *sr = (const uint16_t *)((const uint8_t *)sc_base + (size_t)r * sc_stride) + (k0 >> 5);
        HVX_Vector v_off = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t)(ln * 4u)));

        float inv_sw_r = 0.0f;
        int   have_preconv = 0;
        if (sw_out) {
            HVX_Vector v_max = v_zero;
            if (nk <= 128u) {
                /* Single pass over sr: load, track smax, and pre-convert raw IEEE FP32 into row_sc. */
                for (uint32_t g = 0u; g < nk; g += 64u) {
                    uint32_t sc_idx = (k0 >> 5) + g;
                    uint32_t valid_n = nk - g;
                    if (valid_n > 64u) valid_n = 64u;
                    HVX_Vector v_raw;
                    if (sc_idx + 64u <= sc_words_max) {
                        v_raw = *(const HVX_UVector *)(const void *)(sr + g);
                    } else {
                        uint16_t sc_tmp[64] __attribute__((aligned(128)));
                        roar_memset_zero(sc_tmp, sizeof(sc_tmp));
                        uint32_t avail = (sc_idx < sc_words_max) ? (sc_words_max - sc_idx) : 0u;
                        uint32_t copy_n = (valid_n < avail) ? valid_n : avail;
                        for (uint32_t i = 0u; i < copy_n; i++) sc_tmp[i] = sr[g + i];
                        v_raw = *(const HVX_Vector *)(const void *)sc_tmp;
                    }
                    HVX_Vector v_masked = (valid_n < 64u)
                        ? Q6_V_vmux_QVV(Q6_Q_vsetq_R((int32_t)(valid_n * 2u)), v_raw, v_zero)
                        : v_raw;
                    v_max = Q6_Vuh_vmax_VuhVuh(v_max, Q6_V_vand_VV(v_masked, v_absmask));
                    HVX_VectorPair p_f32 = roar_hvx_f16_to_f32_pair(v_masked);
                    *((HVX_Vector *)(void *)(row_sc + g +  0u)) = Q6_V_lo_W(p_f32);
                    *((HVX_Vector *)(void *)(row_sc + g + 32u)) = Q6_V_hi_W(p_f32);
                }
                have_preconv = 1;
            } else {
                for (uint32_t g = 0u; g < nk; g += 64u) {
                    uint32_t sc_idx = (k0 >> 5) + g;
                    uint32_t valid_n = nk - g;
                    if (valid_n > 64u) valid_n = 64u;
                    HVX_Vector v_raw;
                    if (sc_idx + 64u <= sc_words_max) {
                        v_raw = *(const HVX_UVector *)(const void *)(sr + g);
                    } else {
                        uint16_t sc_tmp[64] __attribute__((aligned(128)));
                        roar_memset_zero(sc_tmp, sizeof(sc_tmp));
                        uint32_t avail = (sc_idx < sc_words_max) ? (sc_words_max - sc_idx) : 0u;
                        uint32_t copy_n = (valid_n < avail) ? valid_n : avail;
                        for (uint32_t i = 0u; i < copy_n; i++) sc_tmp[i] = sr[g + i];
                        v_raw = *(const HVX_Vector *)(const void *)sc_tmp;
                    }
                    HVX_Vector v_masked = (valid_n < 64u)
                        ? Q6_V_vmux_QVV(Q6_Q_vsetq_R((int32_t)(valid_n * 2u)), v_raw, v_zero)
                        : v_raw;
                    v_max = Q6_Vuh_vmax_VuhVuh(v_max, Q6_V_vand_VV(v_masked, v_absmask));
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
            float sw_r = 1.0f;
            roar_pow2_scale_for_max(smax * 128.0f, &sw_r, &inv_sw_r);
            sw_out[r] = sw_r;
        } else {
            inv_sw_r = inv_sw[r];
        }
        HVX_Vector v_inv = roar_hvx_vsplat_f32(inv_sw_r);

        /* Process in sub-chunks of up to 128 K-tiles (4096 elems) so row_sc[128] stays 512 B in L1D. */
        for (uint32_t k_sub = 0u; k_sub < nk; k_sub += 128u) {
            uint32_t sub_nk = nk - k_sub;
            if (sub_nk > 128u) sub_nk = 128u;

            /* 1. Pre-convert / scale uint16 Q8_0 scales for this row chunk. */
            if (have_preconv) {
                for (uint32_t g = 0u; g < sub_nk; g += 32u) {
                    HVX_Vector v_f = *(const HVX_Vector *)(const void *)(row_sc + g);
                    *((HVX_Vector *)(void *)(row_sc + g)) =
                        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_f, v_inv));
                }
            } else {
                for (uint32_t g = 0u; g < sub_nk; g += 64u) {
                    uint32_t sc_idx = (k0 >> 5) + k_sub + g;
                    HVX_Vector v_raw;
                    if (sc_idx + 64u <= sc_words_max) {
                        v_raw = *(const HVX_UVector *)(const void *)(sr + k_sub + g);
                    } else {
                        uint16_t sc_tmp[64] __attribute__((aligned(128)));
                        roar_memset_zero(sc_tmp, sizeof(sc_tmp));
                        uint32_t avail = (sc_idx < sc_words_max) ? (sc_words_max - sc_idx) : 0u;
                        uint32_t copy_n = sub_nk - g;
                        if (copy_n > 64u) copy_n = 64u;
                        if (copy_n > avail) copy_n = avail;
                        for (uint32_t i = 0u; i < copy_n; i++) sc_tmp[i] = sr[k_sub + g + i];
                        v_raw = *(const HVX_Vector *)(const void *)sc_tmp;
                    }
                    HVX_VectorPair p_f32 = roar_hvx_f16_to_f32_pair(v_raw);
                    *((HVX_Vector *)(void *)(row_sc + g +  0u)) =
                        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(p_f32), v_inv));
                    *((HVX_Vector *)(void *)(row_sc + g + 32u)) =
                        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(p_f32), v_inv));
                }
            }

            /* 2. Inner loop: 128 weight bytes = 4 Q8_0 blocks per single HVX load! */
            uint32_t kt = k_sub;
            uint32_t kt_lim = k_sub + sub_nk;
            for (; kt + 3u < kt_lim; kt += 4u) {
                uint32_t kc = kt * 32u;
                if (kc >= k_end) break;
                HVX_Vector v_b;
                uint32_t rem = k_end - kc;
                if (rem >= 128u) {
                    v_b = *(const HVX_UVector *)(const void *)(qr + kc);
                } else if (k0 + kc + 128u <= row_stride) {
                    v_b = *(const HVX_UVector *)(const void *)(qr + kc);
                    v_b = Q6_V_vmux_QVV(Q6_Q_vsetq_R((int32_t)rem), v_b, v_zero);
                } else {
                    uint8_t tmp[128] __attribute__((aligned(128)));
                    roar_memset_zero(tmp, sizeof(tmp));
                    roar_memcpy_u8(tmp, qr + kc, rem);
                    v_b = *(const HVX_Vector *)(const void *)tmp;
                }

                uint32_t ls = kt - k_sub;
                HVX_VectorPair p16    = Q6_Wh_vunpack_Vb(v_b);
                HVX_VectorPair p32_lo = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
                HVX_VectorPair p32_hi = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p16));

                HVX_Vector v_s0 = roar_hvx_vsplat_f32(row_sc[ls + 0u]);
                HVX_Vector v_s1 = roar_hvx_vsplat_f32(row_sc[ls + 1u]);
                HVX_Vector v_hf0 = roar_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32_lo)), v_s0),
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p32_lo)), v_s1));
                uint16_t *pair_dst0 = wgt_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS;
                Q6_vscatter_RMVwV((uintptr_t)pair_dst0, 2u * ROAR_HMX_TILE_BYTES - 1u, v_off, v_hf0);

                if (rem > 64u) {
                    HVX_Vector v_s2 = roar_hvx_vsplat_f32(row_sc[ls + 2u]);
                    HVX_Vector v_s3 = roar_hvx_vsplat_f32(row_sc[ls + 3u]);
                    HVX_Vector v_hf1 = roar_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32_hi)), v_s2),
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p32_hi)), v_s3));
                    uint16_t *pair_dst1 = wgt_tiles + (size_t)(kt + 2u) * ROAR_HMX_TILE_ELMS;
                    Q6_vscatter_RMVwV((uintptr_t)pair_dst1, 2u * ROAR_HMX_TILE_BYTES - 1u, v_off, v_hf1);
                }
            }

            /* 3. Tail: 64-byte pair (2 Q8_0 blocks) */
            if (kt + 1u < kt_lim) {
                uint32_t kc = kt * 32u;
                if (kc < k_end) {
                    uint32_t rem = k_end - kc;
                    if (rem > 64u) rem = 64u;
                    HVX_Vector v_b;
                    if (k0 + kc + 128u <= row_stride) {
                        v_b = *(const HVX_UVector *)(const void *)(qr + kc);
                        if (rem < 64u) {
                            v_b = Q6_V_vmux_QVV(Q6_Q_vsetq_R((int32_t)rem), v_b, v_zero);
                        }
                    } else {
                        uint8_t tmp[128] __attribute__((aligned(128)));
                        roar_memset_zero(tmp, sizeof(tmp));
                        roar_memcpy_u8(tmp, qr + kc, rem);
                        v_b = *(const HVX_Vector *)(const void *)tmp;
                    }
                    uint32_t ls = kt - k_sub;
                    HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(v_b);
                    HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
                    HVX_Vector v_s0 = roar_hvx_vsplat_f32(row_sc[ls + 0u]);
                    HVX_Vector v_s1 = (rem > 32u) ? roar_hvx_vsplat_f32(row_sc[ls + 1u]) : v_zero;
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
            }

            /* 4. Tail: single 32-byte block (1 Q8_0 block) */
            if (kt < kt_lim) {
                uint32_t kc = kt * 32u;
                if (kc < k_end) {
                    uint32_t rem = k_end - kc;
                    if (rem > 32u) rem = 32u;
                    HVX_Vector v_b;
                    if (k0 + kc + 128u <= row_stride) {
                        v_b = *(const HVX_UVector *)(const void *)(qr + kc);
                        if (rem < 32u) {
                            v_b = Q6_V_vmux_QVV(Q6_Q_vsetq_R((int32_t)rem), v_b, v_zero);
                        }
                    } else {
                        uint8_t tmp[128] __attribute__((aligned(128)));
                        roar_memset_zero(tmp, sizeof(tmp));
                        roar_memcpy_u8(tmp, qr + kc, rem);
                        v_b = *(const HVX_Vector *)(const void *)tmp;
                    }
                    uint32_t ls = kt - k_sub;
                    HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(v_b);
                    HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
                    HVX_Vector v_s0 = roar_hvx_vsplat_f32(row_sc[ls + 0u]);
                    HVX_Vector v_hf = roar_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), v_s0), v_zero);
                    uint16_t *tile = wgt_tiles + (size_t)kt * ROAR_HMX_TILE_ELMS;
                    Q6_vscatter_QRMVwV(q_mask64, (uintptr_t)tile, ROAR_HMX_TILE_BYTES - 1u, v_off, v_hf);
                }
            }
        }
    }

    roar_hmx_scatter_sync(wgt_tiles);
}

/* Public signature preserved for roar_whisper_enc.inc and existing callers. */
ROAR_NOINLINE static void roar_hmx_pack_q8_wgt_ntile(
    const uint8_t  *qs_base,
    const uint16_t *sc_base,
    uint32_t        rows,
    uint32_t        cols,
    uint32_t        row_stride,
    uint32_t        sc_stride,
    uint32_t        n0,
    uint32_t        k0,
    uint32_t        k_chunk,
    const float    *inv_sw,
    uint16_t       *wgt_tiles,
    const float    *lut) {
    (void)lut;
    roar_hmx_pack_q8_wgt_ntile_core(
        qs_base, sc_base, rows, cols, row_stride, sc_stride,
        n0, k0, k_chunk, inv_sw, NULL, wgt_tiles);
}

/* Unpack 1 HMX output tile (32x32 FP16) into FP32 Y[m, n] with scale s_a[m]*s_w[n] (+ bias[n]).
 * HVX-vectorized using 1-instruction roar_hvx_hmx_f16_to_qf32_pair + branchless inner loops. */
ROAR_NOINLINE static void roar_hmx_unpack_out_tile(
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
        uint32_t n_pairs = lm_end >> 1;
        uint32_t odd = lm_end & 1u;

        if (accumulate) {
            for (uint32_t p = 0u; p < n_pairs; p++) {
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[p]);
                uint32_t m_r0 = m0 + p * 2u;
                uint32_t m_r1 = m_r0 + 1u;
                HVX_Vector v_s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0])));
                HVX_Vector v_s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r1])));
                HVX_Vector v_r0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p_qf)), v_s0);
                HVX_Vector v_r1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p_qf)), v_s1);
                float *yr0 = y + (size_t)m_r0 * out_stride + n0;
                float *yr1 = yr0 + out_stride;
                *((HVX_UVector *)(void *)yr0) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_r0, *(const HVX_UVector *)(const void *)yr0));
                *((HVX_UVector *)(void *)yr1) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_r1, *(const HVX_UVector *)(const void *)yr1));
            }
            if (odd) {
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[n_pairs]);
                uint32_t m_r0 = m0 + n_pairs * 2u;
                HVX_Vector v_s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0])));
                HVX_Vector v_r0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p_qf)), v_s0);
                float *yr0 = y + (size_t)m_r0 * out_stride + n0;
                *((HVX_UVector *)(void *)yr0) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_r0, *(const HVX_UVector *)(const void *)yr0));
            }
        } else if (bias) {
            HVX_Vector v_bias = *(const HVX_UVector *)(const void *)(bias + n0);
            for (uint32_t p = 0u; p < n_pairs; p++) {
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[p]);
                uint32_t m_r0 = m0 + p * 2u;
                uint32_t m_r1 = m_r0 + 1u;
                HVX_Vector v_s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0])));
                HVX_Vector v_s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r1])));
                HVX_Vector v_r0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p_qf)), v_s0);
                HVX_Vector v_r1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p_qf)), v_s1);
                float *yr0 = y + (size_t)m_r0 * out_stride + n0;
                float *yr1 = yr0 + out_stride;
                *((HVX_UVector *)(void *)yr0) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_r0, v_bias));
                *((HVX_UVector *)(void *)yr1) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_r1, v_bias));
            }
            if (odd) {
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[n_pairs]);
                uint32_t m_r0 = m0 + n_pairs * 2u;
                HVX_Vector v_s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0])));
                HVX_Vector v_r0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p_qf)), v_s0);
                float *yr0 = y + (size_t)m_r0 * out_stride + n0;
                *((HVX_UVector *)(void *)yr0) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v_r0, v_bias));
            }
        } else {
            for (uint32_t p = 0u; p < n_pairs; p++) {
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[p]);
                uint32_t m_r0 = m0 + p * 2u;
                uint32_t m_r1 = m_r0 + 1u;
                HVX_Vector v_s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0])));
                HVX_Vector v_s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r1])));
                float *yr0 = y + (size_t)m_r0 * out_stride + n0;
                float *yr1 = yr0 + out_stride;
                *((HVX_UVector *)(void *)yr0) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p_qf)), v_s0));
                *((HVX_UVector *)(void *)yr1) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p_qf)), v_s1));
            }
            if (odd) {
                HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(tile_vecs[n_pairs]);
                uint32_t m_r0 = m0 + n_pairs * 2u;
                HVX_Vector v_s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(sa[m_r0])));
                float *yr0 = y + (size_t)m_r0 * out_stride + n0;
                *((HVX_UVector *)(void *)yr0) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p_qf)), v_s0));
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
            yr0[ln] = accumulate ? (yr0[ln] + v) : (bias ? (v + bias[n0 + ln]) : v);
        }
        if (lm + 1u < lm_end) {
            uint32_t m_r1 = m_r0 + 1u;
            float sm1 = sa[m_r1];
            float *yr1 = y + (size_t)m_r1 * out_stride + n0;
            for (uint32_t ln = 0u; ln < ln_end; ln++) {
                float v = tmp1[ln] * (sm1 * sw[n0 + ln]);
                yr1[ln] = accumulate ? (yr1[ln] + v) : (bias ? (v + bias[n0 + ln]) : v);
            }
        }
    }
}

/* Fused unpack of Gate + Up HMX output tiles into ONE single FP32 mid_buf:
 * mid[m, n] = SiLU(gate[m, n] * sa[m] * sw_g[n] + bias_g[n]) * (up[m, n] * sa[m] * sw_u[n] + bias_u[n]). */
ROAR_NOINLINE static void roar_hmx_unpack_swiglu_tile(
    const uint16_t *g_tile,
    const uint16_t *u_tile,
    uint32_t        m0,
    uint32_t        m_valid,
    uint32_t        n0,
    uint32_t        d_ff,
    const float    *sa,
    const float    *sw_g,
    const float    *sw_u,
    const float    *bias_g,
    const float    *bias_u,
    float          *mid_buf) {
    uint32_t lm_end = (m0 + 32u <= m_valid) ? 32u : (m_valid - m0);
    uint32_t ln_end = (n0 + 32u <= d_ff) ? 32u : (d_ff - n0);
    if (lm_end == 0u || ln_end == 0u) return;

    const HVX_Vector *g_vecs = (const HVX_Vector *)(const void *)g_tile;
    const HVX_Vector *u_vecs = (const HVX_Vector *)(const void *)u_tile;

    if (ln_end == 32u) {
        const float *swg_p = sw_g + n0;
        const float *swu_p = sw_u + n0;
        const float *bg_p  = bias_g ? (bias_g + n0) : NULL;
        const float *bu_p  = bias_u ? (bias_u + n0) : NULL;
        const HVX_Vector v_zero = Q6_V_vzero();
        uint32_t n_pairs = lm_end >> 1;
        uint32_t odd = lm_end & 1u;

        for (uint32_t p = 0u; p < n_pairs; p++) {
            uint32_t m_r0 = m0 + p * 2u;
            uint32_t m_r1 = m_r0 + 1u;
            HVX_Vector v_sa0 = roar_hvx_vsplat_f32(sa[m_r0]);
            HVX_Vector v_swg = *(const HVX_UVector *)(const void *)swg_p;
            HVX_Vector v_swu = *(const HVX_UVector *)(const void *)swu_p;
            HVX_Vector v_bg  = bg_p ? *(const HVX_UVector *)(const void *)bg_p : v_zero;
            HVX_Vector v_bu  = bu_p ? *(const HVX_UVector *)(const void *)bu_p : v_zero;
            HVX_VectorPair pg = roar_hvx_hmx_f16_to_qf32_pair(g_vecs[p]);
            HVX_VectorPair pu = roar_hvx_hmx_f16_to_qf32_pair(u_vecs[p]);
            HVX_Vector v_g0_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pg)),
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_swg, v_sa0))), v_bg));
            HVX_Vector v_u0_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pu)),
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_swu, v_sa0))), v_bu));
            *((HVX_UVector *)(void *)(mid_buf + (size_t)m_r0 * d_ff + n0)) =
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(roar_hvx_silu_sf(v_g0_sf), v_u0_sf));

            HVX_Vector v_sa1 = roar_hvx_vsplat_f32(sa[m_r1]);
            v_swg = *(const HVX_UVector *)(const void *)swg_p;
            v_swu = *(const HVX_UVector *)(const void *)swu_p;
            v_bg  = bg_p ? *(const HVX_UVector *)(const void *)bg_p : v_zero;
            v_bu  = bu_p ? *(const HVX_UVector *)(const void *)bu_p : v_zero;
            pg = roar_hvx_hmx_f16_to_qf32_pair(g_vecs[p]);
            pu = roar_hvx_hmx_f16_to_qf32_pair(u_vecs[p]);
            HVX_Vector v_g1_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pg)),
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_swg, v_sa1))), v_bg));
            HVX_Vector v_u1_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pu)),
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_swu, v_sa1))), v_bu));
            *((HVX_UVector *)(void *)(mid_buf + (size_t)m_r1 * d_ff + n0)) =
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(roar_hvx_silu_sf(v_g1_sf), v_u1_sf));
        }
        if (odd) {
            HVX_Vector v_swg = *(const HVX_UVector *)(const void *)swg_p;
            HVX_Vector v_swu = *(const HVX_UVector *)(const void *)swu_p;
            HVX_Vector v_bg  = bg_p ? *(const HVX_UVector *)(const void *)bg_p : v_zero;
            HVX_Vector v_bu  = bu_p ? *(const HVX_UVector *)(const void *)bu_p : v_zero;
            HVX_VectorPair pg = roar_hvx_hmx_f16_to_qf32_pair(g_vecs[n_pairs]);
            HVX_VectorPair pu = roar_hvx_hmx_f16_to_qf32_pair(u_vecs[n_pairs]);
            uint32_t m_r0 = m0 + n_pairs * 2u;
            HVX_Vector v_sa0 = roar_hvx_vsplat_f32(sa[m_r0]);
            HVX_Vector vg0_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pg)),
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_swg, v_sa0))), v_bg));
            HVX_Vector vu0_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pu)),
                    Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_swu, v_sa0))), v_bu));
            *((HVX_UVector *)(void *)(mid_buf + (size_t)m_r0 * d_ff + n0)) =
                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(roar_hvx_silu_sf(vg0_sf), vu0_sf));
        }
        return;
    }

    float tg0[32] __attribute__((aligned(128)));
    float tg1[32] __attribute__((aligned(128)));
    float tu0[32] __attribute__((aligned(128)));
    float tu1[32] __attribute__((aligned(128)));
    for (uint32_t lm = 0u; lm < lm_end; lm += 2u) {
        HVX_VectorPair pg = roar_hvx_hmx_f16_to_qf32_pair(g_vecs[lm >> 1]);
        HVX_VectorPair pu = roar_hvx_hmx_f16_to_qf32_pair(u_vecs[lm >> 1]);
        *((HVX_Vector *)(void *)tg0) = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pg));
        *((HVX_Vector *)(void *)tg1) = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pg));
        *((HVX_Vector *)(void *)tu0) = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pu));
        *((HVX_Vector *)(void *)tu1) = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pu));

        uint32_t m_r0 = m0 + lm;
        float sm0 = sa[m_r0];
        float *mr0 = mid_buf + (size_t)m_r0 * d_ff + n0;
        for (uint32_t ln = 0u; ln < ln_end; ln++) {
            float gv = tg0[ln] * (sm0 * sw_g[n0 + ln]) + (bias_g ? bias_g[n0 + ln] : 0.0f);
            float uv = tu0[ln] * (sm0 * sw_u[n0 + ln]) + (bias_u ? bias_u[n0 + ln] : 0.0f);
            mr0[ln] = roar_siluf(gv) * uv;
        }
        if (lm + 1u < lm_end) {
            uint32_t m_r1 = m_r0 + 1u;
            float sm1 = sa[m_r1];
            float *mr1 = mid_buf + (size_t)m_r1 * d_ff + n0;
            for (uint32_t ln = 0u; ln < ln_end; ln++) {
                float gv = tg1[ln] * (sm1 * sw_g[n0 + ln]) + (bias_g ? bias_g[n0 + ln] : 0.0f);
                float uv = tu1[ln] * (sm1 * sw_u[n0 + ln]) + (bias_u ? bias_u[n0 + ln] : 0.0f);
                mr1[ln] = roar_siluf(gv) * uv;
            }
        }
    }
}

static inline float roar_hvx_vec_amax_sf(HVX_Vector v) {
    HVX_Vector v_max = Q6_V_vand_VV(v, Q6_V_vsplat_R(0x7fffffff));
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 64));
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 32));
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 16));
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 8));
    v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 4));
    float tmp[32] __attribute__((aligned(128)));
    *((HVX_Vector *)(void *)tmp) = v_max;
    return tmp[0];
}

/* Fused unpack of Gate + Up HMX output tiles DIRECTLY into down_proj HMX FP16 activation tile
 * layout [mt][kt][r1_half] in VTCM, storing per-(m, kt) power-of-2 scale in DDR g_hmx_mid_sc.
 * Cuts SwiGLU mid_buf VTCM footprint in HALF (1.06 MiB for Cohere 2B T=138!) so T=1..160 runs
 * in ONE single weight pass with 8 ring slots for BOTH Gate+Up AND Down! */
ROAR_NOINLINE static void roar_hmx_unpack_swiglu_tile_f16act(
    const uint16_t *g_tile,
    const uint16_t *u_tile,
    uint32_t        mt,
    uint32_t        m_valid,
    uint32_t        nt,
    uint32_t        nk_ff,
    uint32_t        d_ff,
    const float    *sa,
    const float    *sw_g,
    const float    *sw_u,
    const float    *bias_g,
    const float    *bias_u,
    uint16_t       *mid_act_vtcm,
    float          *mid_sc_ddr) {
    uint32_t m0 = mt * 32u;
    uint32_t n0 = nt * 32u;
    uint32_t lm_end = (m0 + 32u <= m_valid) ? 32u : (m_valid - m0);
    uint32_t ln_end = (n0 + 32u <= d_ff) ? 32u : (d_ff - n0);
    if (lm_end == 0u || ln_end == 0u) return;

    const HVX_Vector *g_vecs = (const HVX_Vector *)(const void *)g_tile;
    const HVX_Vector *u_vecs = (const HVX_Vector *)(const void *)u_tile;
    HVX_Vector *dst_vecs = (HVX_Vector *)(void *)(
        mid_act_vtcm + ((size_t)mt * nk_ff + nt) * ROAR_HMX_TILE_ELMS);
    const HVX_Vector v_zero = Q6_V_vzero();
    HVX_Vector v_swg, v_swu, v_bg, v_bu;
    HVX_VectorPred q_n;
    int full_n = (ln_end == 32u);

    if (full_n) {
        v_swg = *(const HVX_UVector *)(const void *)(sw_g + n0);
        v_swu = *(const HVX_UVector *)(const void *)(sw_u + n0);
        v_bg  = bias_g ? *(const HVX_UVector *)(const void *)(bias_g + n0) : v_zero;
        v_bu  = bias_u ? *(const HVX_UVector *)(const void *)(bias_u + n0) : v_zero;
        q_n   = Q6_Q_not_Q(Q6_Q_vsetq_R(0));
    } else {
        float tswg[32] __attribute__((aligned(128)));
        float tswu[32] __attribute__((aligned(128)));
        float tbg[32]  __attribute__((aligned(128)));
        float tbu[32]  __attribute__((aligned(128)));
        roar_memset_zero(tswg, sizeof(tswg));
        roar_memset_zero(tswu, sizeof(tswu));
        roar_memset_zero(tbg,  sizeof(tbg));
        roar_memset_zero(tbu,  sizeof(tbu));
        for (uint32_t i = 0u; i < ln_end; i++) {
            tswg[i] = sw_g[n0 + i];
            tswu[i] = sw_u[n0 + i];
            if (bias_g) tbg[i] = bias_g[n0 + i];
            if (bias_u) tbu[i] = bias_u[n0 + i];
        }
        v_swg = *(const HVX_Vector *)(const void *)tswg;
        v_swu = *(const HVX_Vector *)(const void *)tswu;
        v_bg  = *(const HVX_Vector *)(const void *)tbg;
        v_bu  = *(const HVX_Vector *)(const void *)tbu;
        q_n   = Q6_Q_vsetq_R((int32_t)(ln_end * 4u));
    }

    uint32_t n_pairs = (lm_end + 1u) >> 1;
    for (uint32_t p = 0u; p < n_pairs; p++) {
        HVX_VectorPair pg = roar_hvx_hmx_f16_to_qf32_pair(g_vecs[p]);
        HVX_VectorPair pu = roar_hvx_hmx_f16_to_qf32_pair(u_vecs[p]);
        uint32_t m_r0 = m0 + p * 2u;
        uint32_t m_r1 = m_r0 + 1u;

        HVX_Vector v_sa0 = roar_hvx_vsplat_f32(sa[m_r0]);
        HVX_Vector v_sg0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_swg, v_sa0));
        HVX_Vector v_su0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_swu, v_sa0));
        HVX_Vector vg0_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pg)), v_sg0), v_bg));
        HVX_Vector vu0_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pu)), v_su0), v_bu));
        HVX_Vector vm0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(roar_hvx_silu_sf(vg0_sf), vu0_sf));
        if (!full_n) vm0 = Q6_V_vmux_QVV(q_n, vm0, v_zero);

        float sc0 = 1.0f, inv0 = 0.0f;
        roar_pow2_scale_for_max(roar_hvx_vec_amax_sf(vm0), &sc0, &inv0);
        mid_sc_ddr[(size_t)m_r0 * nk_ff + nt] = sc0;
        HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(vm0, roar_hvx_vsplat_f32(inv0));

        HVX_Vector q1 = v_zero;
        if (m_r1 < m_valid) {
            HVX_Vector v_sa1 = roar_hvx_vsplat_f32(sa[m_r1]);
            HVX_Vector v_sg1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_swg, v_sa1));
            HVX_Vector v_su1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_swu, v_sa1));
            HVX_Vector vg1_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pg)), v_sg1), v_bg));
            HVX_Vector vu1_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pu)), v_su1), v_bu));
            HVX_Vector vm1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(roar_hvx_silu_sf(vg1_sf), vu1_sf));
            if (!full_n) vm1 = Q6_V_vmux_QVV(q_n, vm1, v_zero);

            float sc1 = 1.0f, inv1 = 0.0f;
            roar_pow2_scale_for_max(roar_hvx_vec_amax_sf(vm1), &sc1, &inv1);
            mid_sc_ddr[(size_t)m_r1 * nk_ff + nt] = sc1;
            q1 = Q6_Vqf32_vmpy_VsfVsf(vm1, roar_hvx_vsplat_f32(inv1));
        }

        /* Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0)) produces [q0[0], q1[0], q0[1], q1[1], ...]
         * which IS the exact HMX activation tile layout — zero vdeal, zero vshuff! */
        dst_vecs[p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
    }
    for (uint32_t p = n_pairs; p < 16u; p++) {
        dst_vecs[p] = v_zero;
    }
}

typedef struct {
    uint16_t    *mid_act;
    const float *mid_sc;
    const float *inv_sa;
    uint32_t     m_valid;
    uint32_t     nk_ff;
} roar_hmx_rescale_mid_job_t;

ROAR_NOINLINE static void roar_hmx_rescale_mid_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_hmx_rescale_mid_job_t *j = (const roar_hmx_rescale_mid_job_t *)arg;
    const uint32_t nk_ff = j->nk_ff;
    const HVX_Vector v_zero = Q6_V_vzero();
    for (uint32_t pair_idx = start; pair_idx < end; pair_idx++) {
        uint32_t mt = pair_idx >> 4;
        uint32_t p  = pair_idx & 15u;
        uint32_t m0 = mt * 32u + p * 2u;
        uint32_t m1 = m0 + 1u;
        if (m0 >= j->m_valid) {
            for (uint32_t kt = 0u; kt < nk_ff; kt++) {
                HVX_Vector *dv = (HVX_Vector *)(void *)(
                    j->mid_act + ((size_t)mt * nk_ff + kt) * ROAR_HMX_TILE_ELMS);
                dv[p] = v_zero;
            }
            continue;
        }
        float inv0 = j->inv_sa[m0];
        float inv1 = (m1 < j->m_valid) ? j->inv_sa[m1] : 0.0f;
        const float *sc_r0 = j->mid_sc + (size_t)m0 * nk_ff;
        const float *sc_r1 = (m1 < j->m_valid) ? (j->mid_sc + (size_t)m1 * nk_ff) : sc_r0;
        for (uint32_t kt = 0u; kt < nk_ff; kt++) {
            float r0 = sc_r0[kt] * inv0;
            float r1 = (m1 < j->m_valid) ? (sc_r1[kt] * inv1) : 0.0f;
            if (r0 == 1.0f && (m1 >= j->m_valid || r1 == 1.0f)) continue;
            HVX_Vector *dv = (HVX_Vector *)(void *)(
                j->mid_act + ((size_t)mt * nk_ff + kt) * ROAR_HMX_TILE_ELMS);
            HVX_VectorPair p_qf = roar_hvx_hmx_f16_to_qf32_pair(dv[p]);
            HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p_qf)), roar_hvx_vsplat_f32(r0));
            HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p_qf)), roar_hvx_vsplat_f32(r1));
            dv[p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
        }
    }
}

typedef struct {
    const float *mid_sc;
    float       *sa;
    float       *inv_sa;
    uint32_t     nk_ff;
} roar_hmx_mid_sc_job_t;

ROAR_NOINLINE static void roar_hmx_mid_sc_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_hmx_mid_sc_job_t *j = (const roar_hmx_mid_sc_job_t *)arg;
    for (uint32_t m = start; m < end; m++) {
        float smax = roar_hvx_row_amax_f32(j->mid_sc + (size_t)m * j->nk_ff, j->nk_ff);
        roar_pow2_scale_for_max(smax * 2.0f, &j->sa[m], &j->inv_sa[m]);
    }
}

/* ============================================================================
 * Asynchronous Overlapped HMX Ring Pipeline (DDR control state, VTCM slots)
 * ============================================================================ */
enum {
    HMX_SLOT_FREE       = 0u,
    HMX_SLOT_WGT_READY  = 1u,
    HMX_SLOT_OUT_READY  = 2u,
    HMX_SLOT_CONVERTING = 3u,
};

typedef struct __attribute__((aligned(64))) {
    uint32_t state;
    uint32_t expected_nt;
    uint8_t  pad[56];
} roar_hmx_slot_ctl_t;

typedef struct __attribute__((aligned(64))) {
    roar_hmx_slot_ctl_t slots[ROAR_HMX_MAX_SLOTS];
    uint32_t next_nt  __attribute__((aligned(64)));
    uint32_t hmx_done __attribute__((aligned(64)));

    /* Immutable problem descriptor for the current (b0, k0) ring run */
    uint32_t        n_tiles;
    uint32_t        n_slots;
    uint32_t        m_valid;
    uint32_t        nm;
    uint32_t        rows;
    uint32_t        cols;
    uint32_t        k0;
    uint32_t        k_chunk;
    uint32_t        nk;
    uint32_t        slot_stride;
    uint32_t        slot_out_off;
    uint32_t        slot_up_wgt_off;
    uint32_t        slot_up_out_off;
    uint32_t        k_chunk_al;
    uint32_t        sc_chunk_bytes;
    uint32_t        sc_chunk_al;
    int             accumulate;
    int             bias_active;
    int             is_swiglu_gu;
    int             swiglu_f16_mid;
    int             autoscale_wgt;
    int             can_udma_1d;
    int             can_udma_2d;

    const uint8_t  *qs0;
    const uint16_t *sc0;
    uint32_t        row_stride0;
    uint32_t        sc_stride0;
    const float    *inv_sw0;
    float          *sw0;
    const float    *bias0;

    const uint8_t  *qs1;
    const uint16_t *sc1;
    uint32_t        row_stride1;
    uint32_t        sc_stride1;
    const float    *inv_sw1;
    float          *sw1;
    const float    *bias1;

    const float    *sa;
    const uint16_t *act_base;
    uint8_t        *ring_base;
    const void     *bias_tile;
    float          *dst_f32;
    uint16_t       *dst_mid_f16;
    float          *dst_mid_sc;
} roar_hmx_ring_t;

static roar_hmx_ring_t g_hmx_ring __attribute__((aligned(64)));

static inline uint32_t roar_hmx_udma_1d_pair_bytes(uint32_t n_end, uint32_t row_str, uint32_t sc_str) {
    uint32_t qs_b = n_end * row_str;
    uint32_t sc_o = (qs_b + 127u) & ~127u;
    uint32_t sc_b = n_end * sc_str;
    return sc_o + sc_b;
}

static inline uint32_t roar_hmx_udma_1d_quad_bytes(
    uint32_t n_end, uint32_t rs0, uint32_t ss0, uint32_t rs1, uint32_t ss1) {
    uint32_t g_qs_b = n_end * rs0;
    uint32_t g_sc_o = (g_qs_b + 127u) & ~127u;
    uint32_t g_sc_b = n_end * ss0;
    uint32_t u_qs_o = (g_sc_o + g_sc_b + 127u) & ~127u;
    uint32_t u_qs_b = n_end * rs1;
    uint32_t u_sc_o = (u_qs_o + u_qs_b + 127u) & ~127u;
    uint32_t u_sc_b = n_end * ss1;
    return u_sc_o + u_sc_b;
}

static inline int roar_hmx_ring_udma_kick(
    const roar_hmx_ring_t *r, uint32_t tid, uint32_t bank, uint32_t nt) {
    uint32_t n0 = nt * 32u;
    uint32_t n_end = (n0 + 32u <= r->rows) ? 32u : (r->rows - n0);
    if (n_end == 0u) return -1;
    uint8_t *slot = roar_udma_slot_ptr(tid, bank);
    if (!slot) return -1;

    if (r->is_swiglu_gu) {
        if (!r->can_udma_1d) return -1;
        uint32_t g_qs_b = n_end * r->row_stride0;
        uint32_t g_sc_o = (g_qs_b + 127u) & ~127u;
        uint32_t g_sc_b = n_end * r->sc_stride0;
        uint32_t u_qs_o = (g_sc_o + g_sc_b + 127u) & ~127u;
        uint32_t u_qs_b = n_end * r->row_stride1;
        uint32_t u_sc_o = (u_qs_o + u_qs_b + 127u) & ~127u;
        uint32_t u_sc_b = n_end * r->sc_stride1;
        if (u_sc_o + u_sc_b > ROAR_UDMA_SLOT_BYTES) return -1;
        return roar_udma_start_1d_quad_bank(
            tid, bank,
            r->qs0 + (size_t)n0 * r->row_stride0, slot, g_qs_b,
            (const uint8_t *)r->sc0 + (size_t)n0 * r->sc_stride0, slot + g_sc_o, g_sc_b,
            r->qs1 + (size_t)n0 * r->row_stride1, slot + u_qs_o, u_qs_b,
            (const uint8_t *)r->sc1 + (size_t)n0 * r->sc_stride1, slot + u_sc_o, u_sc_b);
    }

    if (r->can_udma_1d) {
        uint32_t qs_b = n_end * r->row_stride0;
        uint32_t sc_o = (qs_b + 127u) & ~127u;
        uint32_t sc_b = n_end * r->sc_stride0;
        if (sc_o + sc_b > ROAR_UDMA_SLOT_BYTES) return -1;
        return roar_udma_start_1d_pair_bank(
            tid, bank,
            r->qs0 + (size_t)n0 * r->row_stride0, slot, qs_b,
            (const uint8_t *)r->sc0 + (size_t)n0 * r->sc_stride0, slot + sc_o, sc_b);
    }

    if (r->can_udma_2d) {
        uint32_t qs_b = n_end * r->k_chunk_al;
        uint32_t sc_o = (qs_b + 127u) & ~127u;
        uint32_t sc_b = n_end * r->sc_chunk_al;
        if (sc_o + sc_b > ROAR_UDMA_SLOT_BYTES) return -1;
        return roar_udma_start_2d_pair_bank(
            tid, bank,
            r->qs0 + (size_t)n0 * r->row_stride0 + r->k0, slot,
            r->k_chunk, n_end, r->row_stride0, r->k_chunk_al,
            (const uint8_t *)r->sc0 + (size_t)n0 * r->sc_stride0 + (r->k0 >> 5) * 2u, slot + sc_o,
            r->sc_chunk_bytes, n_end, r->sc_stride0, r->sc_chunk_al);
    }

    return -1;
}

static inline void roar_hmx_ring_pack_slot(
    const roar_hmx_ring_t *r, uint32_t tid, uint32_t bank, int udma_ok, uint32_t nt, uint8_t *slot_vtcm) {
    uint32_t n0 = nt * 32u;
    uint32_t n_end = (n0 + 32u <= r->rows) ? 32u : (r->rows - n0);
    uint16_t *wgt0 = (uint16_t *)(void *)slot_vtcm;

    if (udma_ok) {
        uint8_t *udma = roar_udma_slot_ptr(tid, bank);
        if (r->is_swiglu_gu && r->can_udma_1d) {
            uint32_t g_qs_b = n_end * r->row_stride0;
            uint32_t g_sc_o = (g_qs_b + 127u) & ~127u;
            uint32_t g_sc_b = n_end * r->sc_stride0;
            uint32_t u_qs_o = (g_sc_o + g_sc_b + 127u) & ~127u;
            uint32_t u_qs_b = n_end * r->row_stride1;
            uint32_t u_sc_o = (u_qs_o + u_qs_b + 127u) & ~127u;
            uint16_t *wgt1 = (uint16_t *)(void *)(slot_vtcm + r->slot_up_wgt_off);
            roar_hmx_pack_q8_wgt_ntile_core(
                udma, (const uint16_t *)(const void *)(udma + g_sc_o),
                n_end, r->cols, r->row_stride0, r->sc_stride0,
                0u, 0u, r->k_chunk,
                r->autoscale_wgt ? NULL : (r->inv_sw0 + n0),
                r->autoscale_wgt ? (r->sw0 + n0) : NULL, wgt0);
            roar_hmx_pack_q8_wgt_ntile_core(
                udma + u_qs_o, (const uint16_t *)(const void *)(udma + u_sc_o),
                n_end, r->cols, r->row_stride1, r->sc_stride1,
                0u, 0u, r->k_chunk,
                r->autoscale_wgt ? NULL : (r->inv_sw1 + n0),
                r->autoscale_wgt ? (r->sw1 + n0) : NULL, wgt1);
            return;
        }
        if (r->can_udma_1d) {
            uint32_t qs_b = n_end * r->row_stride0;
            uint32_t sc_o = (qs_b + 127u) & ~127u;
            roar_hmx_pack_q8_wgt_ntile_core(
                udma, (const uint16_t *)(const void *)(udma + sc_o),
                n_end, r->cols, r->row_stride0, r->sc_stride0,
                0u, 0u, r->k_chunk,
                r->autoscale_wgt ? NULL : (r->inv_sw0 + n0),
                r->autoscale_wgt ? (r->sw0 + n0) : NULL, wgt0);
            return;
        }
        if (r->can_udma_2d) {
            uint32_t qs_b = n_end * r->k_chunk_al;
            uint32_t sc_o = (qs_b + 127u) & ~127u;
            roar_hmx_pack_q8_wgt_ntile_core(
                udma, (const uint16_t *)(const void *)(udma + sc_o),
                n_end, r->k_chunk, r->k_chunk_al, r->sc_chunk_al,
                0u, 0u, r->k_chunk,
                r->autoscale_wgt ? NULL : (r->inv_sw0 + n0),
                r->autoscale_wgt ? (r->sw0 + n0) : NULL, wgt0);
            return;
        }
    }

    roar_hmx_pack_q8_wgt_ntile_core(
        r->qs0, r->sc0, r->rows, r->cols, r->row_stride0, r->sc_stride0,
        n0, r->k0, r->k_chunk,
        r->autoscale_wgt ? NULL : r->inv_sw0,
        r->autoscale_wgt ? r->sw0 : NULL, wgt0);
    if (r->is_swiglu_gu) {
        uint16_t *wgt1 = (uint16_t *)(void *)(slot_vtcm + r->slot_up_wgt_off);
        roar_hmx_pack_q8_wgt_ntile_core(
            r->qs1, r->sc1, r->rows, r->cols, r->row_stride1, r->sc_stride1,
            n0, r->k0, r->k_chunk,
            r->autoscale_wgt ? NULL : r->inv_sw1,
            r->autoscale_wgt ? r->sw1 : NULL, wgt1);
    }
}

static inline void roar_hmx_ring_compute_slot(const roar_hmx_ring_t *r, uint8_t *slot_vtcm) {
    const uint16_t *wgt0 = (const uint16_t *)(const void *)slot_vtcm;
    uint16_t *out0 = (uint16_t *)(void *)(slot_vtcm + r->slot_out_off);
    uint32_t nk = r->nk;
    uint32_t nm = r->nm;
    uint16_t *last_out = NULL;
    for (uint32_t mt = 0u; mt < nm; mt++) {
        const uint16_t *act_t = r->act_base + (size_t)mt * nk * ROAR_HMX_TILE_ELMS;
        uint16_t *ot = out0 + (size_t)mt * ROAR_HMX_TILE_ELMS;
        roar_hmx_matmul_tile_f16_nowait(r->bias_tile, act_t, wgt0, ot, nk);
        last_out = ot;
    }
    if (r->is_swiglu_gu) {
        const uint16_t *wgt1 = (const uint16_t *)(const void *)(slot_vtcm + r->slot_up_wgt_off);
        uint16_t *out1 = (uint16_t *)(void *)(slot_vtcm + r->slot_up_out_off);
        for (uint32_t mt = 0u; mt < nm; mt++) {
            const uint16_t *act_t = r->act_base + (size_t)mt * nk * ROAR_HMX_TILE_ELMS;
            uint16_t *ot = out1 + (size_t)mt * ROAR_HMX_TILE_ELMS;
            roar_hmx_matmul_tile_f16_nowait(r->bias_tile, act_t, wgt1, ot, nk);
            last_out = ot;
        }
    }
    if (last_out) {
        roar_hmx_wait_tile(last_out);
    }
}

static inline void roar_hmx_ring_unpack_slot(const roar_hmx_ring_t *r, uint32_t nt, const uint8_t *slot_vtcm) {
    uint32_t n0 = nt * 32u;
    uint32_t nm = r->nm;
    const uint16_t *out0 = (const uint16_t *)(const void *)(slot_vtcm + r->slot_out_off);

    if (r->is_swiglu_gu) {
        const uint16_t *out1 = (const uint16_t *)(const void *)(slot_vtcm + r->slot_up_out_off);
        if (r->swiglu_f16_mid) {
            uint32_t nk_ff = r->n_tiles;
            for (uint32_t mt = 0u; mt < nm; mt++) {
                roar_hmx_unpack_swiglu_tile_f16act(
                    out0 + (size_t)mt * ROAR_HMX_TILE_ELMS,
                    out1 + (size_t)mt * ROAR_HMX_TILE_ELMS,
                    mt, r->m_valid, nt, nk_ff, r->rows,
                    r->sa, r->sw0, r->sw1, r->bias0, r->bias1,
                    r->dst_mid_f16, r->dst_mid_sc);
            }
            return;
        }
        for (uint32_t mt = 0u; mt < nm; mt++) {
            roar_hmx_unpack_swiglu_tile(
                out0 + (size_t)mt * ROAR_HMX_TILE_ELMS,
                out1 + (size_t)mt * ROAR_HMX_TILE_ELMS,
                mt * 32u, r->m_valid, n0, r->rows,
                r->sa, r->sw0, r->sw1, r->bias0, r->bias1, r->dst_f32);
        }
        return;
    }

    const float *bias = r->bias_active ? r->bias0 : NULL;
    for (uint32_t mt = 0u; mt < nm; mt++) {
        roar_hmx_unpack_out_tile(
            out0 + (size_t)mt * ROAR_HMX_TILE_ELMS,
            mt * 32u, r->m_valid, n0, r->rows, r->rows,
            r->sa, r->sw0, bias, r->accumulate, r->dst_f32);
    }
}

static inline int roar_hmx_try_unpack_one(roar_hmx_ring_t *r) {
    uint32_t n_slots = r->n_slots;
    for (uint32_t h = 0u; h < n_slots; h++) {
        if (__atomic_load_n(&r->slots[h].state, __ATOMIC_ACQUIRE) == HMX_SLOT_OUT_READY) {
            uint32_t exp = HMX_SLOT_OUT_READY;
            if (__atomic_compare_exchange_n(&r->slots[h].state, &exp, HMX_SLOT_CONVERTING,
                                            0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                uint32_t nt_u = __atomic_load_n(&r->slots[h].expected_nt, __ATOMIC_RELAXED);
                roar_hmx_ring_unpack_slot(r, nt_u, r->ring_base + (size_t)h * r->slot_stride);
                __atomic_store_n(&r->slots[h].expected_nt, nt_u + n_slots, __ATOMIC_RELAXED);
                __atomic_store_n(&r->slots[h].state, HMX_SLOT_FREE, __ATOMIC_RELEASE);
                return 1;
            }
        }
    }
    return 0;
}

static inline int roar_hmx_all_slots_free(const roar_hmx_ring_t *r) {
    uint32_t n_slots = r->n_slots;
    for (uint32_t h = 0u; h < n_slots; h++) {
        if (__atomic_load_n(&r->slots[h].state, __ATOMIC_ACQUIRE) != HMX_SLOT_FREE) {
            return 0;
        }
    }
    return 1;
}

ROAR_NOINLINE static void roar_hmx_ring_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)start; (void)end;
    roar_hmx_ring_t *r = (roar_hmx_ring_t *)arg;
    const uint32_t n_tiles = r->n_tiles;
    const uint32_t n_slots = r->n_slots;

    /* Single-thread fallback: simple sequential pack -> HMX -> unpack */
    if (n_threads <= 1u) {
        int can_udma = r->can_udma_1d || r->can_udma_2d;
        for (uint32_t nt = 0u; nt < n_tiles; nt++) {
            uint8_t *slot_vtcm = r->ring_base;
            int udma_ok = 0;
            if (can_udma && roar_hmx_ring_udma_kick(r, 0u, 0u, nt) == 0) {
                uint32_t st = 0u;
                udma_ok = (roar_udma_wait_bounded(ROAR_UDMA_DEFAULT_TIMEOUT, &st) == 0);
            }
            roar_hmx_ring_pack_slot(r, 0u, 0u, udma_ok, nt, slot_vtcm);
            roar_hmx_ring_compute_slot(r, slot_vtcm);
            roar_hmx_ring_unpack_slot(r, nt, slot_vtcm);
        }
        return;
    }

    /* Thread 0: Dedicated HMX Consumer (runs HMX tiles back-to-back!) */
    if (tid == 0u) {
        for (uint32_t nt = 0u; nt < n_tiles; nt++) {
            uint32_t s = nt % n_slots;
            while (__atomic_load_n(&r->slots[s].state, __ATOMIC_ACQUIRE) != HMX_SLOT_WGT_READY ||
                   __atomic_load_n(&r->slots[s].expected_nt, __ATOMIC_RELAXED) != nt) {
                if (!roar_hmx_try_unpack_one(r)) {
                    roar_hmx_spin_pause();
                }
            }
            uint8_t *slot_vtcm = r->ring_base + (size_t)s * r->slot_stride;
            roar_hmx_ring_compute_slot(r, slot_vtcm);
            __atomic_store_n(&r->slots[s].state, HMX_SLOT_OUT_READY, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&r->hmx_done, 1u, __ATOMIC_RELEASE);
        while (!roar_hmx_all_slots_free(r)) {
            if (!roar_hmx_try_unpack_one(r)) {
                roar_hmx_spin_pause();
            }
        }
        return;
    }

    /* Workers (tid >= 1): double-buffered UDMA ping-pong producers + opportunistic unpackers */
    int can_udma = r->can_udma_1d || r->can_udma_2d;
    uint32_t cur = 0u;
    uint32_t nt_cur = __atomic_fetch_add(&r->next_nt, 1u, __ATOMIC_RELAXED);
    int udma_in_flight = 0;
    if (nt_cur < n_tiles && can_udma) {
        udma_in_flight = (roar_hmx_ring_udma_kick(r, tid, cur, nt_cur) == 0);
    }

    while (nt_cur < n_tiles) {
        int udma_ok_cur = 0;
        if (udma_in_flight) {
            uint32_t st = 0u;
            udma_ok_cur = (roar_udma_wait_bounded(ROAR_UDMA_DEFAULT_TIMEOUT, &st) == 0);
            udma_in_flight = 0;
        }

        uint32_t nt_next = __atomic_fetch_add(&r->next_nt, 1u, __ATOMIC_RELAXED);
        if (nt_next < n_tiles && can_udma) {
            udma_in_flight = (roar_hmx_ring_udma_kick(r, tid, cur ^ 1u, nt_next) == 0);
        }

        uint32_t s = nt_cur % n_slots;
        while (__atomic_load_n(&r->slots[s].state, __ATOMIC_ACQUIRE) != HMX_SLOT_FREE ||
               __atomic_load_n(&r->slots[s].expected_nt, __ATOMIC_RELAXED) != nt_cur) {
            if (!roar_hmx_try_unpack_one(r)) {
                roar_hmx_spin_pause();
            }
        }

        uint8_t *slot_vtcm = r->ring_base + (size_t)s * r->slot_stride;
        roar_hmx_ring_pack_slot(r, tid, cur, udma_ok_cur, nt_cur, slot_vtcm);
        __atomic_store_n(&r->slots[s].state, HMX_SLOT_WGT_READY, __ATOMIC_RELEASE);

        nt_cur = nt_next;
        cur ^= 1u;
    }

    while (__atomic_load_n(&r->hmx_done, __ATOMIC_ACQUIRE) == 0u || !roar_hmx_all_slots_free(r)) {
        if (!roar_hmx_try_unpack_one(r)) {
            roar_hmx_spin_pause();
        }
    }
}

static void roar_hmx_ring_init_and_run(roar_hmx_ring_t *r) {
    for (uint32_t s = 0u; s < r->n_slots; s++) {
        r->slots[s].state = HMX_SLOT_FREE;
        r->slots[s].expected_nt = s;
    }
    r->next_nt = 0u;
    r->hmx_done = 0u;
    uint32_t n_thr = g_ctx.n_threads;
    if (n_thr == 0u) n_thr = 1u;
    if (n_thr > ROAR_MAX_WORKERS) n_thr = ROAR_MAX_WORKERS;
    roar_parallel_for(n_thr, roar_hmx_ring_worker, r);
}

/* Plan VTCM ring layout for B <= ROAR_HMX_MAX_BATCH and K <= cols inside VTCM_HMX_POOL. */
static int roar_hmx_plan_vtcm(
    uint32_t nm,
    uint32_t cols,
    uint32_t *k_chunk_out,
    uint32_t *n_slots_out) {
    uint32_t avail = VTCM_HMX_POOL_BYTES - ROAR_HMX_BIAS_BYTES;
    uint32_t k_chunk = (cols + 31u) & ~31u;
    if (k_chunk > ROAR_HMX_MAX_K_CHUNK) k_chunk = ROAR_HMX_MAX_K_CHUNK;

    while (k_chunk >= 32u) {
        uint32_t nk = k_chunk >> 5;
        uint32_t act_b = (nm * nk * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
        uint32_t slot_b = ((nk + nm) * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
        if (act_b + ROAR_HMX_MIN_SLOTS * slot_b <= avail) {
            uint32_t n_slots = (avail - act_b) / slot_b;
            if (n_slots > ROAR_HMX_MAX_SLOTS) n_slots = ROAR_HMX_MAX_SLOTS;
            *k_chunk_out = k_chunk;
            *n_slots_out = n_slots;
            return 0;
        }
        if (k_chunk <= 1024u) {
            k_chunk >>= 1;
        } else {
            k_chunk = (k_chunk - 1u) & ~1023u;
            if (k_chunk == 0u) k_chunk = 1024u;
        }
    }
    return -1;
}

/* Run HMX FP16 Q8_0 GEMM for arbitrary batch/rows/cols using async overlapped ring pipeline. */
static int roar_hmx_q8_gemm_f32_impl(
    const uint8_t  *qs_base,
    const uint16_t *sc_base,
    uint32_t        rows,
    uint32_t        cols,
    uint32_t        row_stride,
    uint32_t        sc_stride,
    const float    *x,
    uint32_t        batch,
    const float    *bias,
    float          *y) {
    if (!roar_hmx_is_ready()) return -1;
    if (rows == 0u || cols == 0u || batch == 0u) return 0;
    if (rows > 8192u) return -2;

    uint8_t *pool = roar_vtcm_ptr(VTCM_HMX_POOL_OFF);
    if (!pool || roar_vtcm_bytes() < VTCM_HMX_POOL_OFF + VTCM_HMX_POOL_BYTES) return -3;
    const void *bias_tile = pool;
    uint8_t *arena = pool + ROAR_HMX_BIAS_BYTES;

    uint32_t n_tiles = (rows + 31u) >> 5;
    int udma_ready = roar_udma_is_ready();
    int wgt_scales_done = 0;

    for (uint32_t b0 = 0u; b0 < batch; b0 += ROAR_HMX_MAX_BATCH) {
        uint32_t m_valid = batch - b0;
        if (m_valid > ROAR_HMX_MAX_BATCH) m_valid = ROAR_HMX_MAX_BATCH;
        uint32_t m_pad = (m_valid + 31u) & ~31u;
        uint32_t nm = m_pad >> 5;

        uint32_t k_chunk = 0u, n_slots = 0u;
        if (roar_hmx_plan_vtcm(nm, cols, &k_chunk, &n_slots) != 0) return -4;

        int single_k = (k_chunk >= cols) ? 1 : 0;
        if (!single_k && !wgt_scales_done) {
            roar_hmx_compute_wgt_scales(sc_base, rows, cols, sc_stride, g_hmx_sw, g_hmx_inv_sw);
            wgt_scales_done = 1;
        }

        const float *xb = x + (size_t)b0 * cols;
        float *yb = y + (size_t)b0 * rows;

        roar_hmx_compute_act_scales(xb, m_valid, cols, g_hmx_sa, g_hmx_inv_sa);

        uint32_t nk_max = k_chunk >> 5;
        uint32_t act_bytes = (nm * nk_max * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
        uint16_t *act_base = (uint16_t *)(void *)arena;
        uint8_t *ring_base = arena + act_bytes;

        for (uint32_t k0 = 0u; k0 < cols; k0 += k_chunk) {
            uint32_t kc = cols - k0;
            if (kc > k_chunk) kc = k_chunk;
            uint32_t nk = (kc + 31u) >> 5;
            uint32_t slot_wgt_bytes = nk * ROAR_HMX_TILE_BYTES;
            uint32_t slot_out_bytes = nm * ROAR_HMX_TILE_BYTES;
            uint32_t slot_stride = (slot_wgt_bytes + slot_out_bytes + 4095u) & ~4095u;
            int accumulate = (k0 > 0u) ? 1 : 0;

            roar_hmx_pack_act_f32_to_tiles(xb, m_valid, m_pad, cols, k0, kc, act_base, g_hmx_inv_sa);

            uint32_t k_chunk_al = (kc + 127u) & ~127u;
            uint32_t sc_chunk_b = nk * 2u;
            uint32_t sc_chunk_al = (sc_chunk_b + 127u) & ~127u;
            int can_udma_1d = udma_ready && (k0 == 0u) && (kc >= cols) &&
                              (roar_hmx_udma_1d_pair_bytes(32u, row_stride, sc_stride) <= ROAR_UDMA_SLOT_BYTES);
            int can_udma_2d = udma_ready && !can_udma_1d &&
                              (row_stride <= ROAR_UDMA_MAX_2D_STR) &&
                              (sc_stride <= ROAR_UDMA_MAX_2D_STR) &&
                              (kc <= ROAR_UDMA_MAX_2D_ROW) &&
                              (sc_chunk_b <= ROAR_UDMA_MAX_2D_ROW) &&
                              (roar_hmx_udma_1d_pair_bytes(32u, k_chunk_al, sc_chunk_al) <= ROAR_UDMA_SLOT_BYTES);

            roar_hmx_ring_t *r = &g_hmx_ring;
            r->n_tiles         = n_tiles;
            r->n_slots         = n_slots;
            r->m_valid         = m_valid;
            r->nm              = nm;
            r->rows            = rows;
            r->cols            = cols;
            r->k0              = k0;
            r->k_chunk         = kc;
            r->nk              = nk;
            r->slot_stride     = slot_stride;
            r->slot_out_off    = slot_wgt_bytes;
            r->slot_up_wgt_off = 0u;
            r->slot_up_out_off = 0u;
            r->k_chunk_al      = k_chunk_al;
            r->sc_chunk_bytes  = sc_chunk_b;
            r->sc_chunk_al     = sc_chunk_al;
            r->accumulate      = accumulate;
            r->bias_active     = (k0 == 0u && kc >= cols && bias != NULL) ? 1 : 0;
            r->is_swiglu_gu    = 0;
            r->swiglu_f16_mid  = 0;
            r->autoscale_wgt   = single_k;
            r->can_udma_1d     = can_udma_1d;
            r->can_udma_2d     = can_udma_2d;
            r->qs0             = qs_base;
            r->sc0             = sc_base;
            r->row_stride0     = row_stride;
            r->sc_stride0      = sc_stride;
            r->inv_sw0         = g_hmx_inv_sw;
            r->sw0             = g_hmx_sw;
            r->bias0           = bias;
            r->qs1             = NULL;
            r->sc1             = NULL;
            r->row_stride1     = 0u;
            r->sc_stride1      = 0u;
            r->inv_sw1         = NULL;
            r->sw1             = NULL;
            r->bias1           = NULL;
            r->sa              = g_hmx_sa;
            r->act_base        = act_base;
            r->ring_base       = ring_base;
            r->bias_tile       = bias_tile;
            r->dst_f32         = yb;
            r->dst_mid_f16     = NULL;
            r->dst_mid_sc      = NULL;
            roar_hmx_ring_init_and_run(r);

            if (bias && k0 > 0u && k0 + kc >= cols) {
                for (uint32_t m = 0u; m < m_valid; m++) {
                    float *yr = yb + (size_t)m * rows;
                    uint32_t c = 0u;
                    for (; c + 32u <= rows; c += 32u) {
                        HVX_Vector vy = *(const HVX_UVector *)(const void *)(yr + c);
                        HVX_Vector vb = *(const HVX_UVector *)(const void *)(bias + c);
                        *((HVX_UVector *)(void *)(yr + c)) =
                            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vy, vb));
                    }
                    for (; c < rows; c++) yr[c] += bias[c];
                }
            }
        }
    }
    return 0;
}

/* Shared-activation FP16 HMX multi-GEMM (e.g. Q, K, V or cross_K, cross_V).
 * Computes act scales + VTCM FP16 activation tile packing ONCE per batch chunk,
 * then streams each Q8_0 projection through the async HMX ring with autoscale_wgt=1.
 * Returns 1 if handled via FP16 HMX, 0 if caller should fall back. */
typedef struct {
    const RoarMatDesc *w;
    const float       *bias;
    float             *dst;
} roar_f16_q8_proj_t;

ROAR_NOINLINE static int roar_hmx_q8_multi_gemm_f16(
    const uint64_t           *slab_va,
    uint32_t                  n_slabs,
    const float              *x,
    uint32_t                  cols,
    uint32_t                  batch,
    const roar_f16_q8_proj_t *projs,
    uint32_t                  n_projs) {
    if (!roar_hmx_is_ready() || batch < ROAR_HMX_MIN_BATCH || cols == 0u || n_projs == 0u) return 0;
    if (cols > ROAR_HMX_MAX_K_CHUNK) return 0;
    for (uint32_t p = 0u; p < n_projs; p++) {
        if (!projs[p].w || !projs[p].dst || projs[p].w->dtype != ROAR_DTYPE_Q8_0 ||
            projs[p].w->cols != cols || projs[p].w->rows == 0u || projs[p].w->rows > 8192u) {
            return 0;
        }
    }

    uint8_t *pool = roar_vtcm_ptr(VTCM_HMX_POOL_OFF);
    if (!pool || roar_vtcm_bytes() < VTCM_HMX_POOL_OFF + VTCM_HMX_POOL_BYTES) return 0;
    const void *bias_tile = pool;
    uint8_t *arena = pool + ROAR_HMX_BIAS_BYTES;
    int udma_ready = roar_udma_is_ready();

    for (uint32_t b0 = 0u; b0 < batch; b0 += ROAR_HMX_MAX_BATCH) {
        uint32_t m_valid = batch - b0;
        if (m_valid > ROAR_HMX_MAX_BATCH) m_valid = ROAR_HMX_MAX_BATCH;
        uint32_t m_pad = (m_valid + 31u) & ~31u;
        uint32_t nm = m_pad >> 5;

        uint32_t k_chunk = 0u, n_slots = 0u;
        if (roar_hmx_plan_vtcm(nm, cols, &k_chunk, &n_slots) != 0 || k_chunk < cols) return 0;

        uint32_t nk = (cols + 31u) >> 5;
        uint32_t act_bytes = (nm * nk * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
        uint16_t *act_base = (uint16_t *)(void *)arena;
        uint8_t  *ring_base = arena + act_bytes;
        uint32_t slot_wgt_bytes = nk * ROAR_HMX_TILE_BYTES;
        uint32_t slot_out_bytes = nm * ROAR_HMX_TILE_BYTES;
        uint32_t slot_stride = (slot_wgt_bytes + slot_out_bytes + 4095u) & ~4095u;

        const float *xb = x + (size_t)b0 * cols;
        roar_hmx_compute_act_scales(xb, m_valid, cols, g_hmx_sa, g_hmx_inv_sa);
        roar_hmx_pack_act_f32_to_tiles(xb, m_valid, m_pad, cols, 0u, cols, act_base, g_hmx_inv_sa);

        for (uint32_t p = 0u; p < n_projs; p++) {
            const RoarMatDesc *w = projs[p].w;
            const uint8_t  *qs = roar_slab_ptr(slab_va, n_slabs, w->slab_id, w->qs_off);
            const uint16_t *sc = (const uint16_t *)roar_slab_ptr(slab_va, n_slabs, w->slab_id, w->sc_off);
            int can_udma_1d = udma_ready &&
                (roar_hmx_udma_1d_pair_bytes(32u, w->row_stride, w->sc_stride) <= ROAR_UDMA_SLOT_BYTES);

            roar_hmx_ring_t *r = &g_hmx_ring;
            r->n_tiles         = (w->rows + 31u) >> 5;
            r->n_slots         = n_slots;
            r->m_valid         = m_valid;
            r->nm              = nm;
            r->rows            = w->rows;
            r->cols            = cols;
            r->k0              = 0u;
            r->k_chunk         = cols;
            r->nk              = nk;
            r->slot_stride     = slot_stride;
            r->slot_out_off    = slot_wgt_bytes;
            r->slot_up_wgt_off = 0u;
            r->slot_up_out_off = 0u;
            r->k_chunk_al      = 0u;
            r->sc_chunk_bytes  = 0u;
            r->sc_chunk_al     = 0u;
            r->accumulate      = 0;
            r->bias_active     = (projs[p].bias != NULL) ? 1 : 0;
            r->is_swiglu_gu    = 0;
            r->swiglu_f16_mid  = 0;
            r->autoscale_wgt   = 1;
            r->can_udma_1d     = can_udma_1d;
            r->can_udma_2d     = 0;
            r->qs0             = qs;
            r->sc0             = sc;
            r->row_stride0     = w->row_stride;
            r->sc_stride0      = w->sc_stride;
            r->inv_sw0         = g_hmx_inv_sw;
            r->sw0             = g_hmx_sw;
            r->bias0           = projs[p].bias;
            r->qs1             = NULL;
            r->sc1             = NULL;
            r->row_stride1     = 0u;
            r->sc_stride1      = 0u;
            r->inv_sw1         = NULL;
            r->sw1             = NULL;
            r->bias1           = NULL;
            r->sa              = g_hmx_sa;
            r->act_base        = act_base;
            r->ring_base       = ring_base;
            r->bias_tile       = bias_tile;
            r->dst_f32         = projs[p].dst + (size_t)b0 * w->rows;
            r->dst_mid_f16     = NULL;
            r->dst_mid_sc      = NULL;
            roar_hmx_ring_init_and_run(r);
        }
    }
    return 1;
}

static void roar_q8_gemm_f32(
    const uint8_t *qs_base,
    const uint16_t *sc_base,
    uint32_t rows,
    uint32_t cols,
    uint32_t row_stride,
    uint32_t sc_stride,
    const float *x,
    uint32_t batch,
    const float *bias,
    float *y,
    int allow_hmx,
    int use_udma) {
    if (rows == 0u || cols == 0u || batch == 0u) return;
    if (batch == 1u) {
        roar_q8_gemv_f32(qs_base, sc_base, rows, cols, row_stride, sc_stride, x, bias, y, use_udma);
        return;
    }
    if (batch >= ROAR_HMX_MIN_BATCH && allow_hmx && roar_hmx_is_ready()) {
        if (roar_hmx_q8_gemm_f32_impl(qs_base, sc_base, rows, cols, row_stride, sc_stride, x, batch, bias, y) == 0) {
            return;
        }
    }
    roar_q8_gemm_hvx_chunk(qs_base, sc_base, rows, cols, row_stride, sc_stride, x, batch, bias, y, use_udma);
}

/* Parallel pure-HVX in-place SiLU(gate) * up (used by non-fused fallback). */
typedef struct {
    float       *gate;
    const float *up;
    uint32_t     n;
} roar_hmx_silu_mul_job_t;

ROAR_NOINLINE static void roar_hmx_silu_mul_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_hmx_silu_mul_job_t *j = (const roar_hmx_silu_mul_job_t *)arg;
    uint32_t i0 = start * 32u;
    uint32_t i1 = end * 32u;
    if (i1 > j->n) i1 = j->n;
    uint32_t i = i0;
    for (; i + 32u <= i1; i += 32u) {
        HVX_Vector vg = *(const HVX_UVector *)(const void *)(j->gate + i);
        HVX_Vector vu = *(const HVX_UVector *)(const void *)(j->up + i);
        HVX_Vector vs = roar_hvx_silu_sf(vg);
        *((HVX_UVector *)(void *)(j->gate + i)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs, vu));
    }
    for (; i < i1; i++) {
        j->gate[i] = roar_siluf(j->gate[i]) * j->up[i];
    }
}

static void roar_hmx_silu_mul_inplace(float *gate, const float *up, uint32_t n) {
    if (n == 0u) return;
    roar_hmx_silu_mul_job_t job;
    job.gate = gate;
    job.up   = up;
    job.n    = n;
    uint32_t n_vecs = (n + 31u) >> 5;
    if (n_vecs >= 8u) {
        roar_parallel_for(n_vecs, roar_hmx_silu_mul_worker, &job);
    } else {
        roar_hmx_silu_mul_worker(0u, 1u, 0u, n_vecs, &job);
    }
}

/* Fused Single-Mid-Buffer SwiGLU inside VTCM_HMX_POOL:
 *   y = down(SiLU(gate(x) + gate_b) * (up(x) + up_b)) + down_b.
 *
 * Each ring slot holds BOTH gate_wgt + up_wgt (loaded via quad UDMA ping-pong!),
 * Thread 0 computes gate & up HMX tiles back-to-back, unpack workers compute
 * SiLU(g)*u directly into ONE single FP32 mid_buf inside VTCM_HMX_POOL.
 * This raises Nano (d_ff=2304) to chosen_b = 160 (1 pass for T=138!) and
 * 2B (d_ff=3840) to chosen_b = 128 (2 passes instead of 5!). */
static void roar_hmx_swiglu_f32(
    const RoarMatDesc *gate_w,
    const float *gate_b,
    const RoarMatDesc *up_w,
    const float *up_b,
    const RoarMatDesc *down_w,
    const float *down_b,
    const uint64_t *slab_va,
    uint32_t n_slabs,
    const float *x,
    uint32_t batch,
    float *y,
    float *scratch_f32,
    int allow_hmx,
    int use_udma) {
    if (!gate_w || !up_w || !down_w || batch == 0u) return;
    const uint8_t  *g_qs = roar_slab_ptr(slab_va, n_slabs, gate_w->slab_id, gate_w->qs_off);
    const uint16_t *g_sc = (const uint16_t *)roar_slab_ptr(slab_va, n_slabs, gate_w->slab_id, gate_w->sc_off);
    const uint8_t  *u_qs = roar_slab_ptr(slab_va, n_slabs, up_w->slab_id, up_w->qs_off);
    const uint16_t *u_sc = (const uint16_t *)roar_slab_ptr(slab_va, n_slabs, up_w->slab_id, up_w->sc_off);
    const uint8_t  *d_qs = roar_slab_ptr(slab_va, n_slabs, down_w->slab_id, down_w->qs_off);
    const uint16_t *d_sc = (const uint16_t *)roar_slab_ptr(slab_va, n_slabs, down_w->slab_id, down_w->sc_off);

    uint32_t d_model = gate_w->cols;
    uint32_t d_ff    = gate_w->rows;
    uint32_t d_out   = down_w->rows;

    int try_fused = (batch >= ROAR_HMX_MIN_BATCH) && allow_hmx && roar_hmx_is_ready() &&
                    (gate_w->dtype == ROAR_DTYPE_Q8_0) &&
                    (up_w->dtype == ROAR_DTYPE_Q8_0) &&
                    (down_w->dtype == ROAR_DTYPE_Q8_0) &&
                    (d_ff <= ROAR_HMX_MAX_K_CHUNK) && (d_model <= ROAR_HMX_MAX_K_CHUNK) && (d_out <= 8192u);

    if (try_fused) {
        uint8_t *pool = roar_vtcm_ptr(VTCM_HMX_POOL_OFF);
        uint32_t avail = VTCM_HMX_POOL_BYTES - ROAR_HMX_BIAS_BYTES;
        uint32_t nk_in  = (d_model + 31u) >> 5;
        uint32_t nk_ff  = (d_ff + 31u) >> 5;
        uint32_t up_wgt_off = (nk_in * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;

        /* In-place FP16 mid_act tiles at arena+0 (HALF the VTCM footprint of FP32 mid_buf!):
         *  - Gate+Up phase: [mid_act][act_gu][ring_gu] -> 8 slots for T=1..160!
         *  - Down phase:    [mid_act][ring_dn] (act_gu freed!) -> 8 slots for T=1..160!
         * Cohere 2B T=138 (d=1280, d_ff=3840) runs in ONE single pass with ZERO weight re-reads! */
        uint32_t chosen_b = 0u, n_slots_gu = 0u, n_slots_dn = 0u;
        uint32_t slot_gu_b = 0u, slot_dn_b = 0u;
        if (nk_ff <= ROAR_HMX_MAX_MID_NK) {
            for (uint32_t cb = ROAR_HMX_MAX_BATCH; cb >= 32u; cb -= 32u) {
                uint32_t nm = cb >> 5;
                uint32_t mid_act_b = (nm * nk_ff * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
                uint32_t act_gu_b  = (nm * nk_in * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
                uint32_t s_gu = (2u * up_wgt_off + 2u * nm * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
                uint32_t s_dn = ((nk_ff + nm) * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
                if (mid_act_b + act_gu_b + ROAR_HMX_MIN_SLOTS * s_gu <= avail &&
                    mid_act_b + ROAR_HMX_MIN_SLOTS * s_dn <= avail) {
                    chosen_b   = cb;
                    slot_gu_b  = s_gu;
                    slot_dn_b  = s_dn;
                    n_slots_gu = (avail - mid_act_b - act_gu_b) / s_gu;
                    n_slots_dn = (avail - mid_act_b) / s_dn;
                    if (n_slots_gu > ROAR_HMX_MAX_SLOTS) n_slots_gu = ROAR_HMX_MAX_SLOTS;
                    if (n_slots_dn > ROAR_HMX_MAX_SLOTS) n_slots_dn = ROAR_HMX_MAX_SLOTS;
                    break;
                }
            }
        }

        if (chosen_b > 0u && pool && roar_vtcm_bytes() >= VTCM_HMX_POOL_OFF + VTCM_HMX_POOL_BYTES) {
            const void *bias_tile = pool;
            uint8_t *arena = pool + ROAR_HMX_BIAS_BYTES;
            int udma_ready = roar_udma_is_ready();

            uint32_t n_tiles_ff  = nk_ff;
            uint32_t n_tiles_out = (d_out + 31u) >> 5;

            int gu_udma_1d = udma_ready &&
                (roar_hmx_udma_1d_quad_bytes(32u, gate_w->row_stride, gate_w->sc_stride,
                                             up_w->row_stride, up_w->sc_stride) <= ROAR_UDMA_SLOT_BYTES);
            int dn_udma_1d = udma_ready &&
                (roar_hmx_udma_1d_pair_bytes(32u, down_w->row_stride, down_w->sc_stride) <= ROAR_UDMA_SLOT_BYTES);

            for (uint32_t b0 = 0u; b0 < batch; b0 += chosen_b) {
                uint32_t m_valid = batch - b0;
                if (m_valid > chosen_b) m_valid = chosen_b;
                uint32_t m_pad = (m_valid + 31u) & ~31u;
                uint32_t nm = m_pad >> 5;

                uint32_t mid_act_b = (nm * nk_ff * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
                uint32_t act_gu_b  = (nm * nk_in * ROAR_HMX_TILE_BYTES + 4095u) & ~4095u;
                uint16_t *mid_act    = (uint16_t *)(void *)arena;
                uint16_t *act_gu     = (uint16_t *)(void *)(arena + mid_act_b);
                uint8_t  *ring_gu    = arena + mid_act_b + act_gu_b;
                uint8_t  *ring_dn    = arena + mid_act_b;

                const float *xb = x + (size_t)b0 * d_model;
                float *yb = y + (size_t)b0 * d_out;

                /* 1. Pack X once into VTCM FP16 activation tiles */
                roar_hmx_compute_act_scales(xb, m_valid, d_model, g_hmx_sa, g_hmx_inv_sa);
                roar_hmx_pack_act_f32_to_tiles(xb, m_valid, m_pad, d_model, 0u, d_model, act_gu, g_hmx_inv_sa);

                /* 2. Fused Gate + Up async HMX ring (autoscale_wgt=1) -> FP16 mid_act in VTCM */
                roar_hmx_ring_t *r = &g_hmx_ring;
                r->n_tiles         = n_tiles_ff;
                r->n_slots         = n_slots_gu;
                r->m_valid         = m_valid;
                r->nm              = nm;
                r->rows            = d_ff;
                r->cols            = d_model;
                r->k0              = 0u;
                r->k_chunk         = d_model;
                r->nk              = nk_in;
                r->slot_stride     = slot_gu_b;
                r->slot_out_off    = 2u * up_wgt_off;
                r->slot_up_wgt_off = up_wgt_off;
                r->slot_up_out_off = 2u * up_wgt_off + nm * ROAR_HMX_TILE_BYTES;
                r->k_chunk_al      = 0u;
                r->sc_chunk_bytes  = 0u;
                r->sc_chunk_al     = 0u;
                r->accumulate      = 0;
                r->bias_active     = 0;
                r->is_swiglu_gu    = 1;
                r->swiglu_f16_mid  = 1;
                r->autoscale_wgt   = 1;
                r->can_udma_1d     = gu_udma_1d;
                r->can_udma_2d     = 0;
                r->qs0             = g_qs;
                r->sc0             = g_sc;
                r->row_stride0     = gate_w->row_stride;
                r->sc_stride0      = gate_w->sc_stride;
                r->inv_sw0         = g_hmx_inv_sw;
                r->sw0             = g_hmx_sw;
                r->bias0           = gate_b;
                r->qs1             = u_qs;
                r->sc1             = u_sc;
                r->row_stride1     = up_w->row_stride;
                r->sc_stride1      = up_w->sc_stride;
                r->inv_sw1         = g_hmx_inv_sw_up;
                r->sw1             = g_hmx_sw_up;
                r->bias1           = up_b;
                r->sa              = g_hmx_sa;
                r->act_base        = act_gu;
                r->ring_base       = ring_gu;
                r->bias_tile       = bias_tile;
                r->dst_f32         = NULL;
                r->dst_mid_f16     = mid_act;
                r->dst_mid_sc      = g_hmx_mid_sc;
                roar_hmx_ring_init_and_run(r);

                /* 3. Compute exact per-row down_proj scales & rescale mid_act in-place in VTCM! */
                roar_hmx_mid_sc_job_t sj = { g_hmx_mid_sc, g_hmx_sa, g_hmx_inv_sa, nk_ff };
                if (m_valid >= 8u) {
                    roar_parallel_for(m_valid, roar_hmx_mid_sc_worker, &sj);
                } else {
                    roar_hmx_mid_sc_worker(0u, 1u, 0u, m_valid, &sj);
                }
                roar_hmx_rescale_mid_job_t rj = { mid_act, g_hmx_mid_sc, g_hmx_inv_sa, m_valid, nk_ff };
                uint32_t total_pairs = nm * 16u;
                if (total_pairs >= 16u) {
                    roar_parallel_for(total_pairs, roar_hmx_rescale_mid_worker, &rj);
                } else {
                    roar_hmx_rescale_mid_worker(0u, 1u, 0u, total_pairs, &rj);
                }

                /* 4. Down async HMX ring (autoscale_wgt=1, act_base=mid_act, 8 slots!) -> DDR y */
                r->n_tiles         = n_tiles_out;
                r->n_slots         = n_slots_dn;
                r->rows            = d_out;
                r->cols            = d_ff;
                r->k0              = 0u;
                r->k_chunk         = d_ff;
                r->nk              = nk_ff;
                r->slot_stride     = slot_dn_b;
                r->slot_out_off    = nk_ff * ROAR_HMX_TILE_BYTES;
                r->slot_up_wgt_off = 0u;
                r->slot_up_out_off = 0u;
                r->accumulate      = 0;
                r->bias_active     = (down_b != NULL) ? 1 : 0;
                r->is_swiglu_gu    = 0;
                r->swiglu_f16_mid  = 0;
                r->autoscale_wgt   = 1;
                r->can_udma_1d     = dn_udma_1d;
                r->can_udma_2d     = 0;
                r->qs0             = d_qs;
                r->sc0             = d_sc;
                r->row_stride0     = down_w->row_stride;
                r->sc_stride0      = down_w->sc_stride;
                r->inv_sw0         = g_hmx_inv_sw;
                r->sw0             = g_hmx_sw;
                r->bias0           = down_b;
                r->qs1             = NULL;
                r->sc1             = NULL;
                r->row_stride1     = 0u;
                r->sc_stride1      = 0u;
                r->inv_sw1         = NULL;
                r->sw1             = NULL;
                r->bias1           = NULL;
                r->act_base        = mid_act;
                r->ring_base       = ring_dn;
                r->dst_f32         = yb;
                r->dst_mid_f16     = NULL;
                r->dst_mid_sc      = NULL;
                roar_hmx_ring_init_and_run(r);
            }
            return;
        }
    }

    /* Fallback path: uses caller-provided scratch_f32 (size >= 2 * batch * d_ff) */
    if (!scratch_f32) return;
    float *gate_buf = scratch_f32;
    float *up_buf   = scratch_f32 + (size_t)batch * d_ff;

    roar_q8_gemm_f32(g_qs, g_sc, d_ff, d_model, gate_w->row_stride, gate_w->sc_stride,
                     x, batch, gate_b, gate_buf, allow_hmx, use_udma);
    roar_q8_gemm_f32(u_qs, u_sc, d_ff, d_model, up_w->row_stride, up_w->sc_stride,
                     x, batch, up_b, up_buf, allow_hmx, use_udma);

    size_t n_mid = (size_t)batch * d_ff;
    roar_hmx_silu_mul_inplace(gate_buf, up_buf, (uint32_t)n_mid);

    roar_q8_gemm_f32(d_qs, d_sc, d_out, d_ff, down_w->row_stride, down_w->sc_stride,
                     gate_buf, batch, down_b, y, allow_hmx, use_udma);
}

#endif /* ROAR_DSP_HMX_F16_INC */
