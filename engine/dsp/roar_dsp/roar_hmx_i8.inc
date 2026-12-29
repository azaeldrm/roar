/* SPDX-License-Identifier: MIT
 * Clean-room Hexagon W8A8 (U8 x S8, zero-point 128) HMX encoder GEMM
 * + Async Overlapped 1D-UDMA VTCM Ring Pipeline + Fused Single-Mid-Buffer SwiGLU
 * + Fast Parallel Pure-HVX 1D-UDMA FP16 Outlier Fallback.
 *
 * Mathematical & hardware invariants:
 *  - Per-HMX-call superblock size K_sub = 256 (8 Q8_0 blocks = 8 HMX K-tiles):
 *      Worst-case |sum_{k=0}^{255} u8[k] * s8[k]| <= 256 * 255 * 128 = 8,355,840
 *      STRICTLY inside signed 24-bit range [-8,388,608, +8,388,607] -> ZERO overflow!
 *  - Multiple K_sub superblocks are grouped into a single K_pass (up to full cols when
 *    VTCM allows), fetched with ONE contiguous 1D UDMA burst per row pair, computed
 *    back-to-back on Thread 0 (100% pure HMX), and accumulated across K_sub in HVX
 *    FP32 registers by worker threads with a SINGLE write to DDR y (zero 2D UDMA
 *    multi-pass DDR RMW for all ASR shapes up to K <= 2560!).
 *  - Zero-point 128 offset:
 *      sum_k (a_i8[k] + 128) * w_i8[k] - 128 * sum_k w_i8[k] = sum_k a_i8[k] * w_i8[k]
 *  - Activation packing (verified on S24 Ultra v75):
 *      32 rows packed into the 32 odd :cm spatial pegs (even pegs zeroed) so
 *      bias 0x4000 (S=16) + cvt.uh = acc(3):2x1 extracts [15:0] and
 *      bias 0x2000 (S=8)  + cvt.ub = acc(2)     extracts signed [23:16].
 *  - 64-channel weight.b:deep (2048 B/K-tile) for full row pairs; 32-channel
 *      weight.b (1024 B/K-tile) for odd tail tiles.
 *  - Per-superblock weight rescaling uses exact IEEE FP16->FP32 (zero FTZ/underflow
 *      on Cohere's 41% < 2^-14 subnormal Q8_0 scales) and per-(row, superblock)
 *      activation quantization.
 *  - Automatic outlier fallback (force_w8a8 == 0): protects extreme outlier layers
 *      (e.g. Cohere 2B Layer 45 ~29k) via a 4-thread parallel, pure-HVX, 1D-UDMA
 *      FP16 HMX ring (no scalar fallback loops!).
 *  - ZERO scalar memw/memh/memuh/memb reads from VTCM; all metadata tables (sa,
 *      inv_sa, sw, w_sum, ring control) live in DDR.
 *  - Every vscatter destination base is 4096 B-aligned inside VTCM_HMX_POOL.
 *  - ROAR_HMX_HOST_SIM simulates the exact same quantization, weight rescaling,
 *      u8 x s8 integer matmul, 24-bit split, HVX unpack, offset subtraction, and
 *      FP32 dequantization on host CPU.
 */
#ifndef ROAR_DSP_HMX_I8_INC
#define ROAR_DSP_HMX_I8_INC

#define ROAR_I8_TILE_ROWS    32u
#define ROAR_I8_TILE_COLS    32u
#define ROAR_I8_TILE_BYTES   2048u
#define ROAR_I8_WGT32_BYTES  1024u /* 32 output channels x 32 K x 1 B */
#define ROAR_I8_WGT64_BYTES  2048u /* 64 output channels x 32 K x 1 B (:deep) */
#define ROAR_I8_KSUB         256u  /* 8 Q8_0 blocks = 8 HMX K-tiles (provably fits i24) */
#define ROAR_I8_KSUB_TILES   8u
#define ROAR_I8_MAX_BATCH    160u
#define ROAR_I8_MIN_BATCH    4u
#define ROAR_I8_MIN_SLOTS    3u
#define ROAR_I8_MAX_SLOTS    8u
#define ROAR_I8_MAX_DEEP_F16 32u
#define ROAR_I8_HEADER_BYTES 4096u /* [0..2047]: FP16 zero bias; [2048..4095]: INT8 cvt bias */
#define ROAR_I8_BIAS_OFF     2048u
#ifndef ROAR_I8_OUTLIER_AMAX
#define ROAR_I8_OUTLIER_AMAX 64.0f
#endif
#ifndef ROAR_I8_OUTLIER_CREST
#define ROAR_I8_OUTLIER_CREST 12.0f
#endif
#define ROAR_I8_MAX_SUBBLOCKS 64u  /* supports K up to 16,384 */

typedef struct __attribute__((aligned(64))) {
    float   sw[ROAR_I8_MAX_SUBBLOCKS][64];
    int32_t w_sum[ROAR_I8_MAX_SUBBLOCKS][64];
} roar_i8_gu_meta_t;

/* DDR activation scale tables and thread-0 metadata scratch (never VTCM). */
static float g_i8_sa[ROAR_I8_MAX_BATCH]     __attribute__((aligned(64)));
static float g_i8_inv_sa[ROAR_I8_MAX_BATCH] __attribute__((aligned(64)));
static float g_i8_sa_ksub[ROAR_I8_MAX_SUBBLOCKS][ROAR_I8_MAX_BATCH]     __attribute__((aligned(64)));
static float g_i8_inv_sa_ksub[ROAR_I8_MAX_SUBBLOCKS][ROAR_I8_MAX_BATCH] __attribute__((aligned(64)));
/* Per-slot weight metadata for Gate (or single GEMM) and Up (all K_sub in pass). */
static roar_i8_gu_meta_t g_i8_gu_meta_g[ROAR_I8_MAX_SLOTS];
static roar_i8_gu_meta_t g_i8_gu_meta_u[ROAR_I8_MAX_SLOTS];
/* FP16 fallback scale tables for SwiGLU down_proj when mid_buf hits outlier threshold. */
static float g_i8_fb_sw[8192]     __attribute__((aligned(64)));
static float g_i8_fb_inv_sw[8192] __attribute__((aligned(64)));

/* Transpose scatter offsets for 128 weight bytes (32 words = 4 Q8_0 blocks = 4 K-tiles):
 *  - 32-channel weight.b:       k4 * 128
 *  - 64-channel weight.b:deep:  (k4>>3)*2048+(k4&7)*128 */
static const int32_t __attribute__((aligned(128))) roar_i8_scat_32[32] = {
     0 * 128,  1 * 128,  2 * 128,  3 * 128,  4 * 128,  5 * 128,  6 * 128,  7 * 128,
     8 * 128,  9 * 128, 10 * 128, 11 * 128, 12 * 128, 13 * 128, 14 * 128, 15 * 128,
    16 * 128, 17 * 128, 18 * 128, 19 * 128, 20 * 128, 21 * 128, 22 * 128, 23 * 128,
    24 * 128, 25 * 128, 26 * 128, 27 * 128, 28 * 128, 29 * 128, 30 * 128, 31 * 128,
};

static const int32_t __attribute__((aligned(128))) roar_i8_scat_deep[32] = {
    0 * 2048 + 0 * 128, 0 * 2048 + 1 * 128, 0 * 2048 + 2 * 128, 0 * 2048 + 3 * 128,
    0 * 2048 + 4 * 128, 0 * 2048 + 5 * 128, 0 * 2048 + 6 * 128, 0 * 2048 + 7 * 128,
    1 * 2048 + 0 * 128, 1 * 2048 + 1 * 128, 1 * 2048 + 2 * 128, 1 * 2048 + 3 * 128,
    1 * 2048 + 4 * 128, 1 * 2048 + 5 * 128, 1 * 2048 + 6 * 128, 1 * 2048 + 7 * 128,
    2 * 2048 + 0 * 128, 2 * 2048 + 1 * 128, 2 * 2048 + 2 * 128, 2 * 2048 + 3 * 128,
    2 * 2048 + 4 * 128, 2 * 2048 + 5 * 128, 2 * 2048 + 6 * 128, 2 * 2048 + 7 * 128,
    3 * 2048 + 0 * 128, 3 * 2048 + 1 * 128, 3 * 2048 + 2 * 128, 3 * 2048 + 3 * 128,
    3 * 2048 + 4 * 128, 3 * 2048 + 5 * 128, 3 * 2048 + 6 * 128, 3 * 2048 + 7 * 128,
};

/* FP16 transpose scatter offsets for SwiGLU outlier FP16 down_proj fallback. */
static const int32_t __attribute__((aligned(128))) roar_i8_scat_f16[32] = {
     0 * 128,  1 * 128,  2 * 128,  3 * 128,  4 * 128,  5 * 128,  6 * 128,  7 * 128,
     8 * 128,  9 * 128, 10 * 128, 11 * 128, 12 * 128, 13 * 128, 14 * 128, 15 * 128,
    16 * 128, 17 * 128, 18 * 128, 19 * 128, 20 * 128, 21 * 128, 22 * 128, 23 * 128,
    24 * 128, 25 * 128, 26 * 128, 27 * 128, 28 * 128, 29 * 128, 30 * 128, 31 * 128,
};

static inline void roar_i8_spin_pause(void) {
#ifdef __hexagon__
    __asm__ volatile("pause(#16)" ::: "memory");
#else
    __asm__ volatile("" ::: "memory");
#endif
}

static inline void roar_i8_scatter_sync(void *vtcm_addr) {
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

static inline void roar_i8_wait_tile(const void *out_tile) {
#ifdef __hexagon__
    (void)*(const volatile uint32_t *)((const uint8_t *)out_tile + (ROAR_I8_TILE_BYTES - 4u));
    __asm__ volatile("syncht" ::: "memory");
#else
    (void)out_tile;
#endif
}

static inline void roar_i8_zero_tiles(void *dst, size_t n_bytes) {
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

/* Initialize INT8 HMX cvt bias descriptors in VTCM (pool + 2048):
 *   bias[0] (+0):   0x4000 (S=16) for cvt.uh = acc(3):2x1 -> bits [15:0]
 *   bias[1] (+128): 0x2000 (S=8)  for cvt.ub = acc(2)     -> signed bits [23:16] */
static inline void roar_i8_init_bias(uint8_t *bias_base) {
    HVX_Vector *bv = (HVX_Vector *)(void *)bias_base;
    bv[0] = Q6_V_vsplat_R(0x4000);
    bv[1] = Q6_V_vsplat_R(0x2000);
    roar_i8_scatter_sync(bias_base);
}

/* Portable HVX helpers (present on both Hexagon and hvx_host_emu.h). */
static inline HVX_Vector roar_i8_round_sf_to_i32(HVX_Vector v_sf) {
#ifdef __hexagon__
    HVX_Vector v_sign = Q6_V_vand_VV(v_sf, Q6_V_vsplat_R((int32_t)0x80000000u));
    HVX_Vector v_half = Q6_V_vor_VV(v_sign, roar_hvx_vsplat_f32(0.5f));
    return Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sf, v_half)));
#else
    return Q6_Vw_equals_Vsf(v_sf);
#endif
}

static inline HVX_Vector roar_i8_pack_i32x128_to_s8(
    HVX_Vector w0, HVX_Vector w1, HVX_Vector w2, HVX_Vector w3) {
    HVX_Vector h0 = Q6_Vh_vpack_VwVw_sat(w1, w0);
    HVX_Vector h1 = Q6_Vh_vpack_VwVw_sat(w3, w2);
    return Q6_Vb_vpack_VhVh_sat(h1, h0);
}

static inline int32_t roar_i8_hsum_i32(HVX_Vector v) {
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 4));
    int32_t tmp[32] __attribute__((aligned(128)));
    *((HVX_Vector *)(void *)tmp) = v;
    return tmp[0];
}

static inline HVX_Vector roar_i8_vasl_add(HVX_Vector acc, HVX_Vector v, int shift) {
#ifdef __hexagon__
    return Q6_Vw_vaslacc_VwVwR(acc, v, shift);
#else
    return Q6_Vw_vadd_VwVw(acc, Q6_Vw_vasl_VwR(v, shift));
#endif
}

static inline HVX_VectorPair roar_i8_unpack_u8_to_u16(HVX_Vector v_u8) {
#ifdef __hexagon__
    return Q6_Wuh_vunpack_Vub(v_u8);
#else
    HVX_VectorPair p;
    for (int i = 0; i < 64; i++) {
        p.v[0].h[i] = (uint16_t)v_u8.b[i];
        p.v[1].h[i] = (uint16_t)v_u8.b[64 + i];
    }
    return p;
#endif
}

/* Reconstruct two 32-column signed int32 rows (2*v, 2*v+1) from 24-bit :cm output tiles. */
static inline void roar_i8_unpack_i24_2rows(
    const HVX_Vector *out_lo16,
    const HVX_Vector *out_hi8,
    uint32_t v,
    HVX_Vector *out_r0,
    HVX_Vector *out_r1) {
    HVX_VectorPair w_lo = roar_i8_unpack_u8_to_u16(out_lo16[v]);
    HVX_VectorPair w_hi = Q6_Wh_vunpack_Vb(out_hi8[v]);

    HVX_VectorPair r0_01 = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(w_lo));
    HVX_Vector r0_2 = Q6_V_hi_W(Q6_Ww_vunpack_Vh(Q6_V_lo_W(w_hi)));
    HVX_Vector acc0 = roar_i8_vasl_add(Q6_V_lo_W(r0_01), Q6_V_hi_W(r0_01), 8);
    *out_r0 = roar_i8_vasl_add(acc0, r0_2, 16);

    HVX_VectorPair r1_01 = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(w_lo));
    HVX_Vector r1_2 = Q6_V_hi_W(Q6_Ww_vunpack_Vh(Q6_V_hi_W(w_hi)));
    HVX_Vector acc1 = roar_i8_vasl_add(Q6_V_lo_W(r1_01), Q6_V_hi_W(r1_01), 8);
    *out_r1 = roar_i8_vasl_add(acc1, r1_2, 16);
}

/* Single-pass HVX outlier detector (protects Cohere 2B Layer 45 ~29k!).
 * Computes row amax and sum_sq in ONE pass over each row. */
static inline int roar_i8_rows_safe_for_w8a8(const float *x, uint32_t m_valid, uint32_t cols) {
    if (cols == 0u || m_valid == 0u) return 1;
    const float inv_cols = 1.0f / (float)cols;
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_absmask = Q6_V_vsplat_R(0x7fffffff);
    float tmp[32] __attribute__((aligned(128)));

    for (uint32_t m = 0u; m < m_valid; m++) {
        const float *xr = x + (size_t)m * cols;
        HVX_Vector v_max = v_zero;
        HVX_Vector v_sum = v_zero;
        uint32_t c = 0u;
        for (; c + 32u <= cols; c += 32u) {
            HVX_Vector v = *(const HVX_UVector *)(const void *)(xr + c);
            HVX_Vector va = Q6_V_vand_VV(v, v_absmask);
            v_max = Q6_Vw_vmax_VwVw(v_max, va);
            v_sum = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum, Q6_Vqf32_vmpy_VsfVsf(v, v));
        }
        v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 64));
        v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 32));
        v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 16));
        v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 8));
        v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 4));
        *((HVX_Vector *)(void *)tmp) = v_max;
        float amax = tmp[0];

        v_sum = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum, Q6_V_vror_VR(v_sum, 64));
        v_sum = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum, Q6_V_vror_VR(v_sum, 32));
        v_sum = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum, Q6_V_vror_VR(v_sum, 16));
        v_sum = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum, Q6_V_vror_VR(v_sum, 8));
        v_sum = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum, Q6_V_vror_VR(v_sum, 4));
        *((HVX_Vector *)(void *)tmp) = Q6_Vsf_equals_Vqf32(v_sum);
        float sum_sq = tmp[0];

        for (; c < cols; c++) {
            float v = xr[c];
            float a = roar_fabsf(v);
            if (a > amax) amax = a;
            sum_sq += v * v;
        }
        if (amax > ROAR_I8_OUTLIER_AMAX) {
            return 0;
        }
        if (amax > 0.0f) {
            float rms = roar_sqrtf(sum_sq * inv_cols);
            if (rms > 0.0f && amax > ROAR_I8_OUTLIER_CREST * rms) {
                return 0;
            }
        }
    }
    return 1;
}

/* Safe partial load of 1..127 FP32 elements into 4 x 32-lane HVX vectors (zero-padded). */
static inline void roar_i8_load_f32x128_partial(
    const float *src, uint32_t count,
    HVX_Vector *v0, HVX_Vector *v1, HVX_Vector *v2, HVX_Vector *v3) {
    float buf[128] __attribute__((aligned(128)));
    roar_memset_zero(buf, sizeof(buf));
    if (src && count > 0u) {
        if (count > 128u) count = 128u;
        for (uint32_t i = 0u; i < count; i++) buf[i] = src[i];
    }
    *v0 = *(const HVX_Vector *)(const void *)(buf +  0u);
    *v1 = *(const HVX_Vector *)(const void *)(buf + 32u);
    *v2 = *(const HVX_Vector *)(const void *)(buf + 64u);
    *v3 = *(const HVX_Vector *)(const void *)(buf + 96u);
}

/* ============================================================================
 * Parallel HVX Activation Quantization (scales + U8 :cm tile packing)
 * Packs ALL n_ksub superblocks in a K_pass across all workers in ONE barrier!
 * ============================================================================ */
typedef struct {
    const float *x;
    uint32_t     m_valid;
    uint32_t     nm;
    uint32_t     cols;
    uint32_t     k0_pass;
    uint32_t     k_pass;
    uint32_t     n_ksub;
    uint8_t     *act_all;
    uint32_t     act_sub_stride;
} roar_i8_act_pack_job_t;

ROAR_NOINLINE static void roar_i8_act_sc_ksub_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_i8_act_pack_job_t *j = (const roar_i8_act_pack_job_t *)arg;
    const uint32_t m_valid = j->m_valid;
    const uint32_t cols    = j->cols;
    const uint32_t k0_pass = j->k0_pass;
    const uint32_t k_pass  = j->k_pass;
    const float    inv_127 = 1.0f / 127.0f;

    for (uint32_t idx = start; idx < end; idx++) {
        uint32_t ks = idx / m_valid;
        uint32_t m  = idx - ks * m_valid;
        uint32_t k_rel = ks * ROAR_I8_KSUB;
        uint32_t kc = k_pass - k_rel;
        if (kc > ROAR_I8_KSUB) kc = ROAR_I8_KSUB;
        const float *xr = j->x + (size_t)m * cols + k0_pass + k_rel;
        float amax = roar_hvx_row_amax_f32(xr, kc);
        if (amax > 0.0f) {
            g_i8_sa_ksub[ks][m]     = amax * inv_127;
            g_i8_inv_sa_ksub[ks][m] = 127.0f / amax;
        } else {
            g_i8_sa_ksub[ks][m]     = 0.0f;
            g_i8_inv_sa_ksub[ks][m] = 0.0f;
        }
    }
}

ROAR_NOINLINE static void roar_i8_act_pack_ksub_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_i8_act_pack_job_t *j = (const roar_i8_act_pack_job_t *)arg;
    const uint32_t m_valid = j->m_valid;
    const uint32_t nm      = j->nm;
    const uint32_t cols    = j->cols;
    const uint32_t k0_pass = j->k0_pass;
    const uint32_t k_pass  = j->k_pass;
    const uint32_t items_per_ks = nm * 16u;
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_0x80 = Q6_Vb_vsplat_R(-128);

    for (uint32_t idx = start; idx < end; idx++) {
        uint32_t ks = idx / items_per_ks;
        uint32_t rem_i = idx - ks * items_per_ks;
        uint32_t mt = rem_i >> 4;
        uint32_t v  = rem_i & 15u;

        uint32_t k_rel = ks * ROAR_I8_KSUB;
        uint32_t kc = k_pass - k_rel;
        if (kc > ROAR_I8_KSUB) kc = ROAR_I8_KSUB;
        uint32_t nk = (kc + 31u) >> 5;
        uint32_t k0 = k0_pass + k_rel;

        uint32_t m0 = mt * 32u + 2u * v;
        uint32_t m1 = m0 + 1u;
        const float *x0 = (m0 < m_valid) ? (j->x + (size_t)m0 * cols + k0) : NULL;
        const float *x1 = (m1 < m_valid) ? (j->x + (size_t)m1 * cols + k0) : NULL;
        HVX_Vector v_inv0 = roar_hvx_vsplat_f32((m0 < m_valid) ? g_i8_inv_sa_ksub[ks][m0] : 0.0f);
        HVX_Vector v_inv1 = roar_hvx_vsplat_f32((m1 < m_valid) ? g_i8_inv_sa_ksub[ks][m1] : 0.0f);

        uint8_t *act_ks = j->act_all + (size_t)ks * j->act_sub_stride;
        HVX_Vector *vtcm_vec = (HVX_Vector *)(void *)(act_ks + (size_t)mt * nk * ROAR_I8_TILE_BYTES);

        if (idx + 1u < end) {
            uint32_t m_pf = m0 + 2u;
            if (m_pf < m_valid) {
                roar_l2fetch_1d(j->x + (size_t)m_pf * cols + k0, kc * (uint32_t)sizeof(float));
            }
        }

        uint32_t t = 0u;
        uint32_t k = 0u;
        for (; k + 128u <= kc; k += 128u, t += 4u) {
            HVX_Vector v_r0 = v_zero;
            HVX_Vector v_r1 = v_zero;
            if (x0) {
                HVX_Vector a0 = *(const HVX_UVector *)(const void *)(x0 + k +  0u);
                HVX_Vector a1 = *(const HVX_UVector *)(const void *)(x0 + k + 32u);
                HVX_Vector a2 = *(const HVX_UVector *)(const void *)(x0 + k + 64u);
                HVX_Vector a3 = *(const HVX_UVector *)(const void *)(x0 + k + 96u);
                HVX_Vector q0 = roar_i8_round_sf_to_i32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a0, v_inv0)));
                HVX_Vector q1 = roar_i8_round_sf_to_i32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a1, v_inv0)));
                HVX_Vector q2 = roar_i8_round_sf_to_i32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a2, v_inv0)));
                HVX_Vector q3 = roar_i8_round_sf_to_i32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a3, v_inv0)));
                v_r0 = Q6_V_vxor_VV(roar_i8_pack_i32x128_to_s8(q0, q1, q2, q3), v_0x80);
            }
            if (x1) {
                HVX_Vector b0 = *(const HVX_UVector *)(const void *)(x1 + k +  0u);
                HVX_Vector b1 = *(const HVX_UVector *)(const void *)(x1 + k + 32u);
                HVX_Vector b2 = *(const HVX_UVector *)(const void *)(x1 + k + 64u);
                HVX_Vector b3 = *(const HVX_UVector *)(const void *)(x1 + k + 96u);
                HVX_Vector q0 = roar_i8_round_sf_to_i32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(b0, v_inv1)));
                HVX_Vector q1 = roar_i8_round_sf_to_i32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(b1, v_inv1)));
                HVX_Vector q2 = roar_i8_round_sf_to_i32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(b2, v_inv1)));
                HVX_Vector q3 = roar_i8_round_sf_to_i32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(b3, v_inv1)));
                v_r1 = Q6_V_vxor_VV(roar_i8_pack_i32x128_to_s8(q0, q1, q2, q3), v_0x80);
            }
            HVX_VectorPair p0  = Q6_W_vshuff_VVR(v_r0, v_zero, -32);
            HVX_VectorPair p1  = Q6_W_vshuff_VVR(v_r1, v_zero, -32);
            HVX_VectorPair q01 = Q6_W_vshuff_VVR(Q6_V_lo_W(p1), Q6_V_lo_W(p0), -64);
            HVX_VectorPair q23 = Q6_W_vshuff_VVR(Q6_V_hi_W(p1), Q6_V_hi_W(p0), -64);
            vtcm_vec[(t + 0u) * 16u + v] = Q6_V_lo_W(q01);
            vtcm_vec[(t + 1u) * 16u + v] = Q6_V_hi_W(q01);
            vtcm_vec[(t + 2u) * 16u + v] = Q6_V_lo_W(q23);
            vtcm_vec[(t + 3u) * 16u + v] = Q6_V_hi_W(q23);
        }

        if (k < kc) {
            uint32_t rem = kc - k;
            HVX_VectorPred qmask = Q6_Q_vsetq_R((int32_t)rem);
            HVX_Vector v_r0 = v_zero;
            HVX_Vector v_r1 = v_zero;
            if (x0) {
                HVX_Vector a0, a1, a2, a3;
                roar_i8_load_f32x128_partial(x0 + k, rem, &a0, &a1, &a2, &a3);
                HVX_Vector q0 = roar_i8_round_sf_to_i32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a0, v_inv0)));
                HVX_Vector q1 = roar_i8_round_sf_to_i32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a1, v_inv0)));
                HVX_Vector q2 = roar_i8_round_sf_to_i32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a2, v_inv0)));
                HVX_Vector q3 = roar_i8_round_sf_to_i32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a3, v_inv0)));
                v_r0 = Q6_V_vmux_QVV(qmask, Q6_V_vxor_VV(roar_i8_pack_i32x128_to_s8(q0, q1, q2, q3), v_0x80), v_zero);
            }
            if (x1) {
                HVX_Vector b0, b1, b2, b3;
                roar_i8_load_f32x128_partial(x1 + k, rem, &b0, &b1, &b2, &b3);
                HVX_Vector q0 = roar_i8_round_sf_to_i32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(b0, v_inv1)));
                HVX_Vector q1 = roar_i8_round_sf_to_i32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(b1, v_inv1)));
                HVX_Vector q2 = roar_i8_round_sf_to_i32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(b2, v_inv1)));
                HVX_Vector q3 = roar_i8_round_sf_to_i32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(b3, v_inv1)));
                v_r1 = Q6_V_vmux_QVV(qmask, Q6_V_vxor_VV(roar_i8_pack_i32x128_to_s8(q0, q1, q2, q3), v_0x80), v_zero);
            }
            HVX_VectorPair p0  = Q6_W_vshuff_VVR(v_r0, v_zero, -32);
            HVX_VectorPair p1  = Q6_W_vshuff_VVR(v_r1, v_zero, -32);
            HVX_VectorPair q01 = Q6_W_vshuff_VVR(Q6_V_lo_W(p1), Q6_V_lo_W(p0), -64);
            HVX_VectorPair q23 = Q6_W_vshuff_VVR(Q6_V_hi_W(p1), Q6_V_hi_W(p0), -64);
            uint32_t rem_tiles = (rem + 31u) >> 5;
            vtcm_vec[(t + 0u) * 16u + v] = Q6_V_lo_W(q01);
            if (rem_tiles > 1u) vtcm_vec[(t + 1u) * 16u + v] = Q6_V_hi_W(q01);
            if (rem_tiles > 2u) vtcm_vec[(t + 2u) * 16u + v] = Q6_V_lo_W(q23);
            if (rem_tiles > 3u) vtcm_vec[(t + 3u) * 16u + v] = Q6_V_hi_W(q23);
        }
    }
}

static void roar_i8_pack_act_ksub_par(
    const float *x,
    uint32_t     m_valid,
    uint32_t     nm,
    uint32_t     cols,
    uint32_t     k0_pass,
    uint32_t     k_pass,
    uint32_t     n_ksub,
    uint8_t     *act_all,
    uint32_t     act_sub_stride) {
    roar_i8_act_pack_job_t j = {
        x, m_valid, nm, cols, k0_pass, k_pass, n_ksub, act_all, act_sub_stride
    };
    uint32_t total_sc = n_ksub * m_valid;
    if (total_sc >= 16u) {
        roar_parallel_for(total_sc, roar_i8_act_sc_ksub_worker, &j);
    } else {
        roar_i8_act_sc_ksub_worker(0u, 1u, 0u, total_sc, &j);
    }
    uint32_t total_pk = n_ksub * nm * 16u;
    if (total_pk >= 16u) {
        roar_parallel_for(total_pk, roar_i8_act_pack_ksub_worker, &j);
    } else {
        roar_i8_act_pack_ksub_worker(0u, 1u, 0u, total_pk, &j);
    }
    roar_i8_scatter_sync(act_all);
}

/* ============================================================================
 * Fast Multi-Subblock Q8_0 Weight Packer (HVX batch scale convert + 1 sync!)
 * Packs up to 64 rows x ALL n_ksub subblocks in [k0_pass, k0_pass + k_pass)
 * into wgt_tiles (contiguous K_sub slices of nk * (is_deep ? 2048 : 1024) B).
 * ============================================================================ */
ROAR_NOINLINE static void roar_i8_pack_q8_wgt_ksub(
    const uint8_t     *qs_base,
    const uint16_t    *sc_base,
    uint32_t           n_end,
    uint32_t           cols,
    uint32_t           row_stride,
    uint32_t           sc_stride,
    uint32_t           n0,
    uint32_t           k0_pass,
    uint32_t           k_pass,
    uint32_t           n_ksub,
    int                is_deep,
    uint8_t           *wgt_tiles,
    roar_i8_gu_meta_t *meta) {
    const uint32_t n_cap = is_deep ? 64u : 32u;
    const uint32_t tile_bytes = is_deep ? ROAR_I8_WGT64_BYTES : ROAR_I8_WGT32_BYTES;
    const uint32_t nk_total = (k_pass + 31u) >> 5;
    const uint32_t k_end_pass = (k0_pass < cols) ? ((cols - k0_pass < k_pass) ? (cols - k0_pass) : k_pass) : 0u;
    const uint32_t sc_words_max = sc_stride >> 1;

    if (n_end == 0u || nk_total == 0u) return;
    if (n_end < n_cap || k_end_pass < nk_total * 32u) {
        roar_i8_zero_tiles(wgt_tiles, (size_t)nk_total * tile_bytes);
    }
    if (n_end < n_cap) {
        for (uint32_t ks = 0u; ks < n_ksub; ks++) {
            for (uint32_t ln = n_end; ln < n_cap; ln++) {
                meta->sw[ks][ln] = 0.0f;
                meta->w_sum[ks][ln] = 0;
            }
        }
    }

    const HVX_Vector v_scat_base = *(const HVX_Vector *)(const void *)(
        is_deep ? roar_i8_scat_deep : roar_i8_scat_32);
    const HVX_Vector v_zero    = Q6_V_vzero();
    const HVX_Vector v_ones_s8 = Q6_Vb_vsplat_R(1);
    const uint32_t   mu        = (is_deep ? 8192u : 4096u) - 1u;
    float d_row[128] __attribute__((aligned(128)));

    for (uint32_t ln = 0u; ln < n_end; ln++) {
        uint32_t r = n0 + ln;
        const uint8_t  *qr_pass = qs_base + (size_t)r * row_stride + k0_pass;
        const uint16_t *sr_pass = (const uint16_t *)((const uint8_t *)sc_base + (size_t)r * sc_stride) + (k0_pass >> 5);
        const uint32_t  sub_off = is_deep ? ((ln >> 5) * ROAR_I8_WGT32_BYTES + (ln & 31u) * 4u)
                                          : (ln * 4u);
        const HVX_Vector v_off  = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t)sub_off));

        uint32_t d_cached_base = 0xFFFFFFFFu;
        uint32_t w_off = 0u;

        for (uint32_t ks = 0u; ks < n_ksub; ks++) {
            uint32_t k_rel = ks * ROAR_I8_KSUB;
            uint32_t kc = k_pass - k_rel;
            if (kc > ROAR_I8_KSUB) kc = ROAR_I8_KSUB;
            uint32_t nk = (kc + 31u) >> 5;
            uint32_t k_end = (k_rel < k_end_pass) ? ((k_end_pass - k_rel < kc) ? (k_end_pass - k_rel) : kc) : 0u;
            uint32_t g_base = ks * ROAR_I8_KSUB_TILES;

            /* Batch-convert up to 128 FP16 Q8_0 scales at once via exact IEEE HVX FP16->FP32. */
            if (d_cached_base == 0xFFFFFFFFu || (g_base - d_cached_base) + nk > 128u) {
                d_cached_base = g_base;
                uint32_t rem_g = (nk_total > g_base) ? (nk_total - g_base) : 0u;
                if (rem_g > 128u) rem_g = 128u;
                for (uint32_t g = 0u; g < rem_g; g += 64u) {
                    uint32_t sc_idx = (k0_pass >> 5) + g_base + g;
                    HVX_Vector v_raw;
                    if (sc_idx + 64u <= sc_words_max) {
                        v_raw = *(const HVX_UVector *)(const void *)(sr_pass + g_base + g);
                    } else {
                        uint16_t sc_tmp[64] __attribute__((aligned(128)));
                        roar_memset_zero(sc_tmp, sizeof(sc_tmp));
                        uint32_t avail = (sc_idx < sc_words_max) ? (sc_words_max - sc_idx) : 0u;
                        uint32_t cp = rem_g - g;
                        if (cp > 64u) cp = 64u;
                        if (cp > avail) cp = avail;
                        for (uint32_t i = 0u; i < cp; i++) sc_tmp[i] = sr_pass[g_base + g + i];
                        v_raw = *(const HVX_Vector *)(const void *)sc_tmp;
                    }
                    HVX_VectorPair p_f32 = roar_hvx_f16_to_f32_pair(v_raw);
                    *((HVX_Vector *)(void *)(d_row + g +  0u)) = Q6_V_lo_W(p_f32);
                    *((HVX_Vector *)(void *)(d_row + g + 32u)) = Q6_V_hi_W(p_f32);
                }
            }

            const float *d_f32 = d_row + (g_base - d_cached_base);
            float d_max = 0.0f;
            for (uint32_t g = 0u; g < nk; g++) {
                float a = roar_fabsf(d_f32[g]);
                if (a > d_max) d_max = a;
            }
            meta->sw[ks][ln] = d_max;
            if (d_max == 0.0f || k_end == 0u) {
                meta->w_sum[ks][ln] = 0;
                w_off += nk * tile_bytes;
                continue;
            }
            const float inv_dmax = 1.0f / d_max;
            float ratio[ROAR_I8_KSUB_TILES];
            for (uint32_t g = 0u; g < nk; g++) ratio[g] = d_f32[g] * inv_dmax;
            for (uint32_t g = nk; g < ROAR_I8_KSUB_TILES; g++) ratio[g] = 0.0f;

            const uint8_t *qr = qr_pass + k_rel;
            uint8_t *wgt_ks = wgt_tiles + w_off;
            HVX_Vector v_wsum = v_zero;

            for (uint32_t kt_base = 0u; kt_base < nk; kt_base += 4u) {
                uint32_t kc_off = kt_base * 32u;
                if (kc_off >= k_end) break;
                uint32_t rem = k_end - kc_off;
                if (rem > 128u) rem = 128u;

                HVX_Vector v_b;
                if (rem == 128u) {
                    v_b = *(const HVX_UVector *)(const void *)(qr + kc_off);
                } else if (k0_pass + k_rel + kc_off + 128u <= row_stride) {
                    v_b = *(const HVX_UVector *)(const void *)(qr + kc_off);
                    v_b = Q6_V_vmux_QVV(Q6_Q_vsetq_R((int32_t)rem), v_b, v_zero);
                } else {
                    uint8_t tmp[128] __attribute__((aligned(128)));
                    roar_memset_zero(tmp, sizeof(tmp));
                    roar_memcpy_u8(tmp, qr + kc_off, rem);
                    v_b = *(const HVX_Vector *)(const void *)tmp;
                }

                HVX_VectorPair p16    = Q6_Wh_vunpack_Vb(v_b);
                HVX_VectorPair p32_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
                HVX_VectorPair p32_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p16));

                HVX_Vector w0 = roar_i8_round_sf_to_i32(Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32_01)), roar_hvx_vsplat_f32(ratio[kt_base + 0u]))));
                HVX_Vector w1 = roar_i8_round_sf_to_i32(Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p32_01)), roar_hvx_vsplat_f32(ratio[kt_base + 1u]))));
                HVX_Vector w2 = roar_i8_round_sf_to_i32(Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32_23)), roar_hvx_vsplat_f32(ratio[kt_base + 2u]))));
                HVX_Vector w3 = roar_i8_round_sf_to_i32(Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p32_23)), roar_hvx_vsplat_f32(ratio[kt_base + 3u]))));

                HVX_Vector v_q = roar_i8_pack_i32x128_to_s8(w0, w1, w2, w3);
                uint8_t *dst_base = wgt_ks + (size_t)kt_base * tile_bytes;
                if (rem == 128u) {
                    v_wsum = Q6_Vw_vrmpyacc_VwVbVb(v_wsum, v_q, v_ones_s8);
                    Q6_vscatter_RMVwV((uintptr_t)dst_base, mu, v_off, v_q);
                } else {
                    v_q = Q6_V_vmux_QVV(Q6_Q_vsetq_R((int32_t)rem), v_q, v_zero);
                    v_wsum = Q6_Vw_vrmpyacc_VwVbVb(v_wsum, v_q, v_ones_s8);
                    uint32_t mask_bytes = (rem + 3u) & ~3u;
                    HVX_VectorPred qm = (mask_bytes >= 128u)
                        ? Q6_Q_not_Q(Q6_Q_vsetq_R(0))
                        : Q6_Q_vsetq_R((int32_t)mask_bytes);
                    Q6_vscatter_QRMVwV(qm, (uintptr_t)dst_base, mu, v_off, v_q);
                }
            }
            meta->w_sum[ks][ln] = roar_i8_hsum_i32(v_wsum);
            w_off += nk * tile_bytes;
        }
    }

    roar_i8_scatter_sync(wgt_tiles);
}

/* Execute one W8A8 (U8 x S8) HMX matmul over nk <= 8 K-tiles (K_sub <= 256). */
static inline void roar_i8_hmx_matmul_sub(
    const uint8_t *bias_base,
    const uint8_t *act_tiles,
    const uint8_t *wgt_tiles,
    uint8_t       *out_tiles,
    uint32_t       nk,
    int            is_deep) {
#if defined(__hexagon__) && defined(__HMX__)
    const uint32_t act_rng = nk * ROAR_I8_TILE_BYTES - 1u;
    const uint32_t wgt_rng = nk * (is_deep ? ROAR_I8_WGT64_BYTES : ROAR_I8_WGT32_BYTES) - 1u;
    const uint32_t bias0 = (uint32_t)(uintptr_t)bias_base;
    const uint32_t bias1 = bias0 + 128u;
    uint8_t *out0_lo = out_tiles + 0u * ROAR_I8_TILE_BYTES;
    uint8_t *out0_hi = out_tiles + 1u * ROAR_I8_TILE_BYTES;

    __asm__ volatile("mxclracc" ::: "memory");
    if (is_deep) {
        __asm__ volatile(
            "{ activation.ub = mxmem(%0, %1):deep:cm\n"
            "  weight.b = mxmem(%2, %3):deep }"
            :: "r"(act_tiles), "r"(act_rng), "r"(wgt_tiles), "r"(wgt_rng)
            : "memory");
    } else {
        __asm__ volatile(
            "{ activation.ub = mxmem(%0, %1):deep:cm\n"
            "  weight.b = mxmem(%2, %3) }"
            :: "r"(act_tiles), "r"(act_rng), "r"(wgt_tiles), "r"(wgt_rng)
            : "memory");
    }
    __asm__ volatile(
        "bias = mxmem(%0)\n"
        "cvt.uh = acc(%1):2x1\n"
        "mxmem(%2, %3):cm = cvt"
        :: "r"(bias0), "r"(3u), "r"(out0_lo), "r"(0x7ffu)
        : "memory");
    __asm__ volatile(
        "bias = mxmem(%0)\n"
        "cvt.ub = acc(%1)\n"
        "mxmem(%2, %3):cm = cvt"
        :: "r"(bias1), "r"(2u), "r"(out0_hi), "r"(0x7ffu)
        : "memory");
    if (is_deep) {
        uint8_t *out1_lo = out_tiles + 2u * ROAR_I8_TILE_BYTES;
        uint8_t *out1_hi = out_tiles + 3u * ROAR_I8_TILE_BYTES;
        __asm__ volatile(
            "bias = mxmem(%0)\n"
            "cvt.uh = acc(%1):2x1\n"
            "mxmem(%2, %3):cm = cvt"
            :: "r"(bias0), "r"(3u), "r"(out1_lo), "r"(0x7ffu)
            : "memory");
        __asm__ volatile(
            "bias = mxmem(%0)\n"
            "cvt.ub = acc(%1)\n"
            "mxmem(%2, %3):cm = cvt"
            :: "r"(bias1), "r"(2u), "r"(out1_hi), "r"(0x7ffu)
            : "memory");
        roar_i8_wait_tile(out1_hi);
    } else {
        roar_i8_wait_tile(out0_hi);
    }
#elif defined(ROAR_HMX_HOST_SIM)
    (void)bias_base;
    const uint32_t wgt_tile_bytes = is_deep ? ROAR_I8_WGT64_BYTES : ROAR_I8_WGT32_BYTES;
    const uint32_t n_sub = is_deep ? 2u : 1u;

    for (uint32_t sub = 0u; sub < n_sub; sub++) {
        int32_t acc[32][32];
        for (uint32_t lm = 0u; lm < 32u; lm++)
            for (uint32_t ln = 0u; ln < 32u; ln++) acc[lm][ln] = 0;
        for (uint32_t kt = 0u; kt < nk; kt++) {
            const uint8_t *at = act_tiles + (size_t)kt * ROAR_I8_TILE_BYTES;
            const int8_t  *wt = (const int8_t *)(wgt_tiles + (size_t)kt * wgt_tile_bytes + (size_t)sub * ROAR_I8_WGT32_BYTES);
            for (uint32_t lm = 0u; lm < 32u; lm++) {
                uint32_t v = lm >> 1;
                uint32_t peg_off = v * 128u + (lm & 1u) * 64u + 32u;
                for (uint32_t k4 = 0u; k4 < 8u; k4++) {
                    const uint8_t *ak = at + peg_off + k4 * 4u;
                    const int8_t  *wk = wt + k4 * 128u;
                    int32_t a0 = ak[0], a1 = ak[1], a2 = ak[2], a3 = ak[3];
                    for (uint32_t ln = 0u; ln < 32u; ln++) {
                        acc[lm][ln] += a0 * (int32_t)wk[ln * 4u + 0u]
                                     + a1 * (int32_t)wk[ln * 4u + 1u]
                                     + a2 * (int32_t)wk[ln * 4u + 2u]
                                     + a3 * (int32_t)wk[ln * 4u + 3u];
                    }
                }
            }
        }
        uint8_t *out_lo = out_tiles + (size_t)(sub * 2u + 0u) * ROAR_I8_TILE_BYTES;
        uint8_t *out_hi = out_tiles + (size_t)(sub * 2u + 1u) * ROAR_I8_TILE_BYTES;
        roar_i8_zero_tiles(out_lo, ROAR_I8_TILE_BYTES);
        roar_i8_zero_tiles(out_hi, ROAR_I8_TILE_BYTES);
        for (uint32_t lm = 0u; lm < 32u; lm++) {
            uint32_t v = lm >> 1;
            uint32_t even_off = v * 128u + (lm & 1u) * 64u;
            uint32_t odd_off  = even_off + 32u;
            for (uint32_t ln = 0u; ln < 32u; ln++) {
                uint32_t u = (uint32_t)acc[lm][ln];
                out_lo[even_off + ln] = (uint8_t)(u & 0xffu);
                out_lo[odd_off  + ln] = (uint8_t)((u >> 8) & 0xffu);
                out_hi[odd_off  + ln] = (uint8_t)((u >> 16) & 0xffu);
            }
        }
    }
#else
    (void)bias_base; (void)act_tiles; (void)wgt_tiles; (void)out_tiles; (void)nk; (void)is_deep;
#endif
}

/* Unpack & accumulate ALL n_ksub 24-bit HMX outputs for one 64-col (or 32-col) pair
 * purely in HVX FP32 registers, writing DDR y ONCE (no per-ksub DDR RMW!). */
ROAR_NOINLINE static void roar_i8_unpack_ksub_to_y(
    const uint8_t           *out_base,
    uint32_t                 out_ks_stride,
    uint32_t                 n_ksub,
    uint32_t                 nm,
    uint32_t                 m_valid,
    uint32_t                 n0,
    uint32_t                 n_rows,
    int                      is_deep,
    const roar_i8_gu_meta_t *meta,
    const float             *bias,
    int                      accumulate,
    float                   *y) {
    const uint32_t n_sub = is_deep ? 2u : 1u;
    const uint32_t out_tile_stride = (is_deep ? 4u : 2u) * ROAR_I8_TILE_BYTES;
    const HVX_Vector v_zero = Q6_V_vzero();
    float row_tmp[32] __attribute__((aligned(128)));

    for (uint32_t sub = 0u; sub < n_sub; sub++) {
        uint32_t sn0 = n0 + sub * 32u;
        if (sn0 >= n_rows) break;
        uint32_t ln_end = (sn0 + 32u <= n_rows) ? 32u : (n_rows - sn0);
        HVX_Vector v_bias = v_zero;
        if (bias && !accumulate) {
            if (ln_end == 32u) {
                v_bias = *(const HVX_UVector *)(const void *)(bias + sn0);
            } else {
                roar_memset_zero(row_tmp, sizeof(row_tmp));
                for (uint32_t c = 0u; c < ln_end; c++) row_tmp[c] = bias[sn0 + c];
                v_bias = *(const HVX_Vector *)(const void *)row_tmp;
            }
        }

        for (uint32_t mt = 0u; mt < nm; mt++) {
            uint32_t m0 = mt * 32u;
            uint32_t lm_end = (m0 + 32u <= m_valid) ? 32u : (m_valid - m0);
            if (lm_end == 0u) break;

            for (uint32_t v = 0u; v < ((lm_end + 1u) >> 1); v++) {
                uint32_t mr0 = m0 + 2u * v;
                uint32_t mr1 = mr0 + 1u;
                int has1 = (2u * v + 1u < lm_end);
                HVX_Vector acc0 = v_zero;
                HVX_Vector acc1 = v_zero;

                for (uint32_t ks = 0u; ks < n_ksub; ks++) {
                    const uint8_t *ot = out_base + (size_t)ks * out_ks_stride + (size_t)mt * out_tile_stride;
                    const HVX_Vector *lo_vecs = (const HVX_Vector *)(const void *)(ot + (size_t)(sub * 2u + 0u) * ROAR_I8_TILE_BYTES);
                    const HVX_Vector *hi_vecs = (const HVX_Vector *)(const void *)(ot + (size_t)(sub * 2u + 1u) * ROAR_I8_TILE_BYTES);
                    HVX_Vector raw0, raw1;
                    roar_i8_unpack_i24_2rows(lo_vecs, hi_vecs, v, &raw0, &raw1);

                    HVX_Vector v_sw  = *(const HVX_UVector *)(const void *)(meta->sw[ks] + sub * 32u);
                    HVX_Vector v_off = Q6_Vw_vasl_VwR(*(const HVX_UVector *)(const void *)(meta->w_sum[ks] + sub * 32u), 7);

                    HVX_Vector s0 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(g_i8_sa_ksub[ks][mr0]));
                    HVX_Vector v0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(raw0, v_off)), Q6_Vsf_equals_Vqf32(s0));
                    acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, v0);

                    if (has1) {
                        HVX_Vector s1 = Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(g_i8_sa_ksub[ks][mr1]));
                        HVX_Vector v1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(raw1, v_off)), Q6_Vsf_equals_Vqf32(s1));
                        acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, v1);
                    }
                }

                float *yr0 = y + (size_t)mr0 * n_rows + sn0;
                if (ln_end == 32u) {
                    if (accumulate) {
                        *((HVX_UVector *)(void *)yr0) = Q6_Vsf_equals_Vqf32(
                            Q6_Vqf32_vadd_Vqf32Vsf(acc0, *(const HVX_UVector *)(const void *)yr0));
                    } else if (bias) {
                        *((HVX_UVector *)(void *)yr0) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(acc0, v_bias));
                    } else {
                        *((HVX_UVector *)(void *)yr0) = Q6_Vsf_equals_Vqf32(acc0);
                    }
                    if (has1) {
                        float *yr1 = y + (size_t)mr1 * n_rows + sn0;
                        if (accumulate) {
                            *((HVX_UVector *)(void *)yr1) = Q6_Vsf_equals_Vqf32(
                                Q6_Vqf32_vadd_Vqf32Vsf(acc1, *(const HVX_UVector *)(const void *)yr1));
                        } else if (bias) {
                            *((HVX_UVector *)(void *)yr1) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(acc1, v_bias));
                        } else {
                            *((HVX_UVector *)(void *)yr1) = Q6_Vsf_equals_Vqf32(acc1);
                        }
                    }
                } else {
                    *((HVX_Vector *)(void *)row_tmp) = (bias && !accumulate)
                        ? Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(acc0, v_bias))
                        : Q6_Vsf_equals_Vqf32(acc0);
                    if (accumulate) {
                        for (uint32_t c = 0u; c < ln_end; c++) yr0[c] += row_tmp[c];
                    } else {
                        for (uint32_t c = 0u; c < ln_end; c++) yr0[c] = row_tmp[c];
                    }
                    if (has1) {
                        float *yr1 = y + (size_t)mr1 * n_rows + sn0;
                        *((HVX_Vector *)(void *)row_tmp) = (bias && !accumulate)
                            ? Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(acc1, v_bias))
                            : Q6_Vsf_equals_Vqf32(acc1);
                        if (accumulate) {
                            for (uint32_t c = 0u; c < ln_end; c++) yr1[c] += row_tmp[c];
                        } else {
                            for (uint32_t c = 0u; c < ln_end; c++) yr1[c] = row_tmp[c];
                        }
                    }
                }
            }
        }
    }
}

/* Fused unpack + accumulate Gate & Up across ALL n_ksub in HVX FP32 registers,
 * compute SiLU(g + bias_g) * (u + bias_u), and write mid_buf ONCE! */
ROAR_NOINLINE static void roar_i8_unpack_swiglu_ksub_to_mid(
    const uint8_t           *g_out_base,
    const uint8_t           *u_out_base,
    uint32_t                 out_ks_stride,
    uint32_t                 n_ksub,
    uint32_t                 nm,
    uint32_t                 m_valid,
    uint32_t                 n0,
    uint32_t                 d_ff,
    int                      is_deep,
    const roar_i8_gu_meta_t *meta_g,
    const roar_i8_gu_meta_t *meta_u,
    const float             *bias_g,
    const float             *bias_u,
    float                   *mid_buf) {
    const uint32_t n_sub = is_deep ? 2u : 1u;
    const uint32_t out_tile_stride = (is_deep ? 4u : 2u) * ROAR_I8_TILE_BYTES;
    const HVX_Vector v_zero = Q6_V_vzero();
    float row_tmp[32] __attribute__((aligned(128)));

    for (uint32_t sub = 0u; sub < n_sub; sub++) {
        uint32_t sn0 = n0 + sub * 32u;
        if (sn0 >= d_ff) break;
        uint32_t ln_end = (sn0 + 32u <= d_ff) ? 32u : (d_ff - sn0);
        HVX_Vector v_bg = v_zero, v_bu = v_zero;
        if (bias_g) {
            if (ln_end == 32u) {
                v_bg = *(const HVX_UVector *)(const void *)(bias_g + sn0);
            } else {
                roar_memset_zero(row_tmp, sizeof(row_tmp));
                for (uint32_t c = 0u; c < ln_end; c++) row_tmp[c] = bias_g[sn0 + c];
                v_bg = *(const HVX_Vector *)(const void *)row_tmp;
            }
        }
        if (bias_u) {
            if (ln_end == 32u) {
                v_bu = *(const HVX_UVector *)(const void *)(bias_u + sn0);
            } else {
                roar_memset_zero(row_tmp, sizeof(row_tmp));
                for (uint32_t c = 0u; c < ln_end; c++) row_tmp[c] = bias_u[sn0 + c];
                v_bu = *(const HVX_Vector *)(const void *)row_tmp;
            }
        }

        for (uint32_t mt = 0u; mt < nm; mt++) {
            uint32_t m0 = mt * 32u;
            uint32_t lm_end = (m0 + 32u <= m_valid) ? 32u : (m_valid - m0);
            if (lm_end == 0u) break;

            for (uint32_t v = 0u; v < ((lm_end + 1u) >> 1); v++) {
                uint32_t mr0 = m0 + 2u * v;
                uint32_t mr1 = mr0 + 1u;
                int has1 = (2u * v + 1u < lm_end);
                HVX_Vector g0 = v_zero, g1 = v_zero;
                HVX_Vector u0 = v_zero, u1 = v_zero;

                for (uint32_t ks = 0u; ks < n_ksub; ks++) {
                    HVX_Vector v_sa0 = roar_hvx_vsplat_f32(g_i8_sa_ksub[ks][mr0]);
                    HVX_Vector v_sa1 = has1 ? roar_hvx_vsplat_f32(g_i8_sa_ksub[ks][mr1]) : v_zero;

                    const uint8_t *got = g_out_base + (size_t)ks * out_ks_stride + (size_t)mt * out_tile_stride;
                    const HVX_Vector *g_lo = (const HVX_Vector *)(const void *)(got + (size_t)(sub * 2u + 0u) * ROAR_I8_TILE_BYTES);
                    const HVX_Vector *g_hi = (const HVX_Vector *)(const void *)(got + (size_t)(sub * 2u + 1u) * ROAR_I8_TILE_BYTES);
                    HVX_Vector gr0, gr1;
                    roar_i8_unpack_i24_2rows(g_lo, g_hi, v, &gr0, &gr1);
                    HVX_Vector g_sw  = *(const HVX_UVector *)(const void *)(meta_g->sw[ks] + sub * 32u);
                    HVX_Vector g_off = Q6_Vw_vasl_VwR(*(const HVX_UVector *)(const void *)(meta_g->w_sum[ks] + sub * 32u), 7);
                    g0 = Q6_Vqf32_vadd_Vqf32Vqf32(g0, Q6_Vqf32_vmpy_VsfVsf(
                        Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(gr0, g_off)),
                        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g_sw, v_sa0))));
                    if (has1) {
                        g1 = Q6_Vqf32_vadd_Vqf32Vqf32(g1, Q6_Vqf32_vmpy_VsfVsf(
                            Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(gr1, g_off)),
                            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g_sw, v_sa1))));
                    }

                    const uint8_t *uot = u_out_base + (size_t)ks * out_ks_stride + (size_t)mt * out_tile_stride;
                    const HVX_Vector *u_lo = (const HVX_Vector *)(const void *)(uot + (size_t)(sub * 2u + 0u) * ROAR_I8_TILE_BYTES);
                    const HVX_Vector *u_hi = (const HVX_Vector *)(const void *)(uot + (size_t)(sub * 2u + 1u) * ROAR_I8_TILE_BYTES);
                    HVX_Vector ur0, ur1;
                    roar_i8_unpack_i24_2rows(u_lo, u_hi, v, &ur0, &ur1);
                    HVX_Vector u_sw  = *(const HVX_UVector *)(const void *)(meta_u->sw[ks] + sub * 32u);
                    HVX_Vector u_off = Q6_Vw_vasl_VwR(*(const HVX_UVector *)(const void *)(meta_u->w_sum[ks] + sub * 32u), 7);
                    u0 = Q6_Vqf32_vadd_Vqf32Vqf32(u0, Q6_Vqf32_vmpy_VsfVsf(
                        Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(ur0, u_off)),
                        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(u_sw, v_sa0))));
                    if (has1) {
                        u1 = Q6_Vqf32_vadd_Vqf32Vqf32(u1, Q6_Vqf32_vmpy_VsfVsf(
                            Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(ur1, u_off)),
                            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(u_sw, v_sa1))));
                    }
                }

                HVX_Vector g0_sf = bias_g ? Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(g0, v_bg)) : Q6_Vsf_equals_Vqf32(g0);
                HVX_Vector u0_sf = bias_u ? Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(u0, v_bu)) : Q6_Vsf_equals_Vqf32(u0);
                HVX_Vector m0_v  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(roar_hvx_silu_sf(g0_sf), u0_sf));
                float *mr0_p = mid_buf + (size_t)mr0 * d_ff + sn0;
                if (ln_end == 32u) {
                    *((HVX_UVector *)(void *)mr0_p) = m0_v;
                } else {
                    *((HVX_Vector *)(void *)row_tmp) = m0_v;
                    for (uint32_t c = 0u; c < ln_end; c++) mr0_p[c] = row_tmp[c];
                }

                if (has1) {
                    HVX_Vector g1_sf = bias_g ? Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(g1, v_bg)) : Q6_Vsf_equals_Vqf32(g1);
                    HVX_Vector u1_sf = bias_u ? Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(u1, v_bu)) : Q6_Vsf_equals_Vqf32(u1);
                    HVX_Vector m1_v  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(roar_hvx_silu_sf(g1_sf), u1_sf));
                    float *mr1_p = mid_buf + (size_t)mr1 * d_ff + sn0;
                    if (ln_end == 32u) {
                        *((HVX_UVector *)(void *)mr1_p) = m1_v;
                    } else {
                        *((HVX_Vector *)(void *)row_tmp) = m1_v;
                        for (uint32_t c = 0u; c < ln_end; c++) mr1_p[c] = row_tmp[c];
                    }
                }
            }
        }
    }
}

/* ============================================================================
 * Async Overlapped 1D-UDMA W8A8 Ring Pipeline (GEMM + Fused Gate/Up SwiGLU)
 * ============================================================================ */
enum {
    I8_SLOT_FREE       = 0u,
    I8_SLOT_WGT_READY  = 1u,
    I8_SLOT_OUT_READY  = 2u,
    I8_SLOT_CONVERTING = 3u,
};

typedef struct __attribute__((aligned(64))) {
    uint32_t state;
    uint32_t expected_np;
    uint8_t  pad[56];
} roar_i8_slot_ctl_t;

typedef struct __attribute__((aligned(64))) {
    roar_i8_slot_ctl_t slots[ROAR_I8_MAX_SLOTS];
    uint32_t next_np  __attribute__((aligned(64)));
    uint32_t hmx_done __attribute__((aligned(64)));

    uint32_t n_pairs;
    uint32_t n_slots;
    uint32_t m_valid;
    uint32_t nm;
    uint32_t rows;
    uint32_t cols;
    uint32_t k0_pass;
    uint32_t k_pass;
    uint32_t n_ksub;
    uint32_t act_sub_stride;
    uint32_t slot_stride;
    uint32_t slot_out_off;
    uint32_t slot_up_wgt_off;
    uint32_t slot_up_out_off;
    uint32_t out_ks_stride;
    int      accumulate;
    int      bias_active;
    int      is_swiglu_gu;
    int      can_udma_1d;
    int      can_udma_quad;

    const uint8_t  *qs0;
    const uint16_t *sc0;
    uint32_t        rs0;
    uint32_t        ss0;
    const float    *bias0;

    const uint8_t  *qs1;
    const uint16_t *sc1;
    uint32_t        rs1;
    uint32_t        ss1;
    const float    *bias1;

    const uint8_t  *act_all;
    uint8_t        *ring_base;
    const uint8_t  *bias_base;
    float          *dst_f32;
} roar_i8_ring_t;

static roar_i8_ring_t g_i8_ring __attribute__((aligned(64)));

static inline uint32_t roar_i8_udma_pair_bytes(uint32_t n_end, uint32_t row_str, uint32_t sc_str) {
    uint32_t qs_b = n_end * row_str;
    uint32_t sc_o = (qs_b + 127u) & ~127u;
    return sc_o + n_end * sc_str;
}

static inline uint32_t roar_i8_udma_quad_bytes(
    uint32_t n_end, uint32_t rs0, uint32_t ss0, uint32_t rs1, uint32_t ss1) {
    uint32_t g_qs_b = n_end * rs0;
    uint32_t g_sc_o = (g_qs_b + 127u) & ~127u;
    uint32_t u_qs_o = (g_sc_o + n_end * ss0 + 127u) & ~127u;
    uint32_t u_qs_b = n_end * rs1;
    uint32_t u_sc_o = (u_qs_o + u_qs_b + 127u) & ~127u;
    return u_sc_o + n_end * ss1;
}

static inline int roar_i8_ring_udma_kick(
    const roar_i8_ring_t *r, uint32_t tid, uint32_t bank, uint32_t np) {
    uint32_t n0 = np * 64u;
    uint32_t n_end = (n0 + 64u <= r->rows) ? 64u : (r->rows - n0);
    if (n_end == 0u) return -1;
    uint8_t *slot = roar_udma_slot_ptr(tid, bank);
    if (!slot) return -1;

    if (r->is_swiglu_gu && r->can_udma_quad &&
        roar_i8_udma_quad_bytes(n_end, r->rs0, r->ss0, r->rs1, r->ss1) <= ROAR_UDMA_SLOT_BYTES) {
        uint32_t g_qs_b = n_end * r->rs0;
        uint32_t g_sc_o = (g_qs_b + 127u) & ~127u;
        uint32_t u_qs_o = (g_sc_o + n_end * r->ss0 + 127u) & ~127u;
        uint32_t u_qs_b = n_end * r->rs1;
        uint32_t u_sc_o = (u_qs_o + u_qs_b + 127u) & ~127u;
        return roar_udma_start_1d_quad_bank(
            tid, bank,
            r->qs0 + (size_t)n0 * r->rs0, slot, g_qs_b,
            (const uint8_t *)r->sc0 + (size_t)n0 * r->ss0, slot + g_sc_o, n_end * r->ss0,
            r->qs1 + (size_t)n0 * r->rs1, slot + u_qs_o, u_qs_b,
            (const uint8_t *)r->sc1 + (size_t)n0 * r->ss1, slot + u_sc_o, n_end * r->ss1);
    }

    if (!r->is_swiglu_gu && r->can_udma_1d &&
        roar_i8_udma_pair_bytes(n_end, r->rs0, r->ss0) <= ROAR_UDMA_SLOT_BYTES) {
        uint32_t qs_b = n_end * r->rs0;
        uint32_t sc_o = (qs_b + 127u) & ~127u;
        return roar_udma_start_1d_pair_bank(
            tid, bank,
            r->qs0 + (size_t)n0 * r->rs0, slot, qs_b,
            (const uint8_t *)r->sc0 + (size_t)n0 * r->ss0, slot + sc_o, n_end * r->ss0);
    }
    return -1;
}

static inline void roar_i8_ring_pack_slot(
    const roar_i8_ring_t *r, uint32_t tid, uint32_t bank, int udma_ok,
    uint32_t np, uint32_t s, uint8_t *slot_vtcm) {
    uint32_t n0 = np * 64u;
    uint32_t n_end = (n0 + 64u <= r->rows) ? 64u : (r->rows - n0);
    int is_deep = (n_end > 32u) ? 1 : 0;

    if (udma_ok) {
        uint8_t *udma = roar_udma_slot_ptr(tid, bank);
        if (r->is_swiglu_gu && r->can_udma_quad &&
            roar_i8_udma_quad_bytes(n_end, r->rs0, r->ss0, r->rs1, r->ss1) <= ROAR_UDMA_SLOT_BYTES) {
            uint32_t g_qs_b = n_end * r->rs0;
            uint32_t g_sc_o = (g_qs_b + 127u) & ~127u;
            uint32_t u_qs_o = (g_sc_o + n_end * r->ss0 + 127u) & ~127u;
            uint32_t u_qs_b = n_end * r->rs1;
            uint32_t u_sc_o = (u_qs_o + u_qs_b + 127u) & ~127u;
            roar_i8_pack_q8_wgt_ksub(
                udma, (const uint16_t *)(const void *)(udma + g_sc_o),
                n_end, r->cols, r->rs0, r->ss0, 0u, r->k0_pass, r->k_pass, r->n_ksub,
                is_deep, slot_vtcm, &g_i8_gu_meta_g[s]);
            roar_i8_pack_q8_wgt_ksub(
                udma + u_qs_o, (const uint16_t *)(const void *)(udma + u_sc_o),
                n_end, r->cols, r->rs1, r->ss1, 0u, r->k0_pass, r->k_pass, r->n_ksub,
                is_deep, slot_vtcm + r->slot_up_wgt_off, &g_i8_gu_meta_u[s]);
            return;
        }
        if (!r->is_swiglu_gu && r->can_udma_1d &&
            roar_i8_udma_pair_bytes(n_end, r->rs0, r->ss0) <= ROAR_UDMA_SLOT_BYTES) {
            uint32_t qs_b = n_end * r->rs0;
            uint32_t sc_o = (qs_b + 127u) & ~127u;
            roar_i8_pack_q8_wgt_ksub(
                udma, (const uint16_t *)(const void *)(udma + sc_o),
                n_end, r->cols, r->rs0, r->ss0, 0u, r->k0_pass, r->k_pass, r->n_ksub,
                is_deep, slot_vtcm, &g_i8_gu_meta_g[s]);
            return;
        }
    }

    roar_i8_pack_q8_wgt_ksub(
        r->qs0, r->sc0, n_end, r->cols, r->rs0, r->ss0, n0, r->k0_pass, r->k_pass, r->n_ksub,
        is_deep, slot_vtcm, &g_i8_gu_meta_g[s]);
    if (r->is_swiglu_gu) {
        roar_i8_pack_q8_wgt_ksub(
            r->qs1, r->sc1, n_end, r->cols, r->rs1, r->ss1, n0, r->k0_pass, r->k_pass, r->n_ksub,
            is_deep, slot_vtcm + r->slot_up_wgt_off, &g_i8_gu_meta_u[s]);
    }
}

/* Thread 0 runs 100% PURE HMX across all K_sub superblocks & M-tiles! */
static inline void roar_i8_ring_compute_slot(
    const roar_i8_ring_t *r, uint32_t np, uint8_t *slot_vtcm) {
    uint32_t n0 = np * 64u;
    int is_deep = (n0 + 32u < r->rows) ? 1 : 0;
    uint32_t wgt_tile_bytes  = is_deep ? ROAR_I8_WGT64_BYTES : ROAR_I8_WGT32_BYTES;
    uint32_t out_tile_stride = (is_deep ? 4u : 2u) * ROAR_I8_TILE_BYTES;
    uint8_t *out0_base = slot_vtcm + r->slot_out_off;
    uint8_t *out1_base = slot_vtcm + r->slot_up_out_off;
    const uint8_t *wgt0_base = slot_vtcm;
    const uint8_t *wgt1_base = slot_vtcm + r->slot_up_wgt_off;

    uint32_t w_off = 0u;
    for (uint32_t ks = 0u; ks < r->n_ksub; ks++) {
        uint32_t k_rel = ks * ROAR_I8_KSUB;
        uint32_t kc = r->k_pass - k_rel;
        if (kc > ROAR_I8_KSUB) kc = ROAR_I8_KSUB;
        uint32_t nk = (kc + 31u) >> 5;
        const uint8_t *act_ks = r->act_all + (size_t)ks * r->act_sub_stride;
        uint8_t *out0_ks = out0_base + (size_t)ks * r->out_ks_stride;
        const uint8_t *wgt0_ks = wgt0_base + w_off;

        for (uint32_t mt = 0u; mt < r->nm; mt++) {
            const uint8_t *act_t = act_ks + (size_t)mt * nk * ROAR_I8_TILE_BYTES;
            roar_i8_hmx_matmul_sub(r->bias_base, act_t, wgt0_ks,
                                   out0_ks + (size_t)mt * out_tile_stride, nk, is_deep);
        }
        if (r->is_swiglu_gu) {
            uint8_t *out1_ks = out1_base + (size_t)ks * r->out_ks_stride;
            const uint8_t *wgt1_ks = wgt1_base + w_off;
            for (uint32_t mt = 0u; mt < r->nm; mt++) {
                const uint8_t *act_t = act_ks + (size_t)mt * nk * ROAR_I8_TILE_BYTES;
                roar_i8_hmx_matmul_sub(r->bias_base, act_t, wgt1_ks,
                                       out1_ks + (size_t)mt * out_tile_stride, nk, is_deep);
            }
        }
        w_off += nk * wgt_tile_bytes;
    }
}

static inline void roar_i8_ring_unpack_slot(
    const roar_i8_ring_t *r, uint32_t np, uint32_t s, const uint8_t *slot_vtcm) {
    uint32_t n0 = np * 64u;
    int is_deep = (n0 + 32u < r->rows) ? 1 : 0;
    const uint8_t *out0_base = slot_vtcm + r->slot_out_off;
    if (r->is_swiglu_gu) {
        const uint8_t *out1_base = slot_vtcm + r->slot_up_out_off;
        roar_i8_unpack_swiglu_ksub_to_mid(
            out0_base, out1_base, r->out_ks_stride, r->n_ksub, r->nm, r->m_valid,
            n0, r->rows, is_deep, &g_i8_gu_meta_g[s], &g_i8_gu_meta_u[s],
            r->bias0, r->bias1, r->dst_f32);
    } else {
        const float *bias = r->bias_active ? r->bias0 : NULL;
        roar_i8_unpack_ksub_to_y(
            out0_base, r->out_ks_stride, r->n_ksub, r->nm, r->m_valid,
            n0, r->rows, is_deep, &g_i8_gu_meta_g[s],
            bias, r->accumulate, r->dst_f32);
    }
}

static inline int roar_i8_try_unpack_one(roar_i8_ring_t *r) {
    uint32_t n_slots = r->n_slots;
    for (uint32_t h = 0u; h < n_slots; h++) {
        if (__atomic_load_n(&r->slots[h].state, __ATOMIC_ACQUIRE) == I8_SLOT_OUT_READY) {
            uint32_t exp = I8_SLOT_OUT_READY;
            if (__atomic_compare_exchange_n(&r->slots[h].state, &exp, I8_SLOT_CONVERTING,
                                            0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                uint32_t np_u = __atomic_load_n(&r->slots[h].expected_np, __ATOMIC_RELAXED);
                roar_i8_ring_unpack_slot(r, np_u, h, r->ring_base + (size_t)h * r->slot_stride);
                __atomic_store_n(&r->slots[h].expected_np, np_u + n_slots, __ATOMIC_RELAXED);
                __atomic_store_n(&r->slots[h].state, I8_SLOT_FREE, __ATOMIC_RELEASE);
                return 1;
            }
        }
    }
    return 0;
}

static inline int roar_i8_all_slots_free(const roar_i8_ring_t *r) {
    uint32_t n_slots = r->n_slots;
    for (uint32_t h = 0u; h < n_slots; h++) {
        if (__atomic_load_n(&r->slots[h].state, __ATOMIC_ACQUIRE) != I8_SLOT_FREE) {
            return 0;
        }
    }
    return 1;
}

ROAR_NOINLINE static void roar_i8_ring_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)start; (void)end;
    roar_i8_ring_t *r = (roar_i8_ring_t *)arg;
    const uint32_t n_pairs = r->n_pairs;
    const uint32_t n_slots = r->n_slots;
    const int can_udma = r->is_swiglu_gu ? r->can_udma_quad : r->can_udma_1d;

    if (n_threads <= 1u) {
        for (uint32_t np = 0u; np < n_pairs; np++) {
            uint8_t *slot_vtcm = r->ring_base;
            int udma_ok = 0;
            if (can_udma && roar_i8_ring_udma_kick(r, 0u, 0u, np) == 0) {
                uint32_t st = 0u;
                udma_ok = (roar_udma_wait_bounded(ROAR_UDMA_DEFAULT_TIMEOUT, &st) == 0);
            }
            roar_i8_ring_pack_slot(r, 0u, 0u, udma_ok, np, 0u, slot_vtcm);
            roar_i8_ring_compute_slot(r, np, slot_vtcm);
            roar_i8_ring_unpack_slot(r, np, 0u, slot_vtcm);
        }
        return;
    }

    if (tid == 0u) {
        for (uint32_t np = 0u; np < n_pairs; np++) {
            uint32_t s = np % n_slots;
            while (__atomic_load_n(&r->slots[s].state, __ATOMIC_ACQUIRE) != I8_SLOT_WGT_READY ||
                   __atomic_load_n(&r->slots[s].expected_np, __ATOMIC_RELAXED) != np) {
                if (!roar_i8_try_unpack_one(r)) {
                    roar_i8_spin_pause();
                }
            }
            uint8_t *slot_vtcm = r->ring_base + (size_t)s * r->slot_stride;
            roar_i8_ring_compute_slot(r, np, slot_vtcm);
            __atomic_store_n(&r->slots[s].state, I8_SLOT_OUT_READY, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&r->hmx_done, 1u, __ATOMIC_RELEASE);
        while (!roar_i8_all_slots_free(r)) {
            if (!roar_i8_try_unpack_one(r)) {
                roar_i8_spin_pause();
            }
        }
        return;
    }

    uint32_t cur = 0u;
    uint32_t np_cur = __atomic_fetch_add(&r->next_np, 1u, __ATOMIC_RELAXED);
    int udma_in_flight = 0;
    if (np_cur < n_pairs && can_udma) {
        udma_in_flight = (roar_i8_ring_udma_kick(r, tid, cur, np_cur) == 0);
    }

    while (np_cur < n_pairs) {
        int udma_ok_cur = 0;
        if (udma_in_flight) {
            uint32_t st = 0u;
            udma_ok_cur = (roar_udma_wait_bounded(ROAR_UDMA_DEFAULT_TIMEOUT, &st) == 0);
            udma_in_flight = 0;
        }
        uint32_t np_next = __atomic_fetch_add(&r->next_np, 1u, __ATOMIC_RELAXED);
        if (np_next < n_pairs && can_udma) {
            udma_in_flight = (roar_i8_ring_udma_kick(r, tid, cur ^ 1u, np_next) == 0);
        }
        uint32_t s = np_cur % n_slots;
        while (__atomic_load_n(&r->slots[s].state, __ATOMIC_ACQUIRE) != I8_SLOT_FREE ||
               __atomic_load_n(&r->slots[s].expected_np, __ATOMIC_RELAXED) != np_cur) {
            if (!roar_i8_try_unpack_one(r)) {
                roar_i8_spin_pause();
            }
        }
        uint8_t *slot_vtcm = r->ring_base + (size_t)s * r->slot_stride;
        roar_i8_ring_pack_slot(r, tid, cur, udma_ok_cur, np_cur, s, slot_vtcm);
        __atomic_store_n(&r->slots[s].state, I8_SLOT_WGT_READY, __ATOMIC_RELEASE);
        np_cur = np_next;
        cur ^= 1u;
    }

    while (__atomic_load_n(&r->hmx_done, __ATOMIC_ACQUIRE) == 0u || !roar_i8_all_slots_free(r)) {
        if (!roar_i8_try_unpack_one(r)) {
            roar_i8_spin_pause();
        }
    }
}

static void roar_i8_ring_init_and_run(roar_i8_ring_t *r) {
    for (uint32_t s = 0u; s < r->n_slots; s++) {
        r->slots[s].state = I8_SLOT_FREE;
        r->slots[s].expected_np = s;
    }
    r->next_np = 0u;
    r->hmx_done = 0u;
    uint32_t n_thr = g_ctx.n_threads;
    if (n_thr == 0u) n_thr = 1u;
    if (n_thr > ROAR_MAX_WORKERS) n_thr = ROAR_MAX_WORKERS;
    roar_parallel_for(n_thr, roar_i8_ring_worker, r);
}

/* Choose largest K_pass (multiple of 256, or full cols) where act + >= ROAR_I8_MIN_SLOTS fit. */
static uint32_t roar_i8_plan_kpass(
    uint32_t nm,
    uint32_t cols,
    uint32_t avail,
    uint32_t *n_slots_out) {
    uint32_t n_ksub_total = (cols + ROAR_I8_KSUB - 1u) / ROAR_I8_KSUB;
    if (n_ksub_total == 0u) return 0u;
    uint32_t max_ks = (n_ksub_total > ROAR_I8_MAX_SUBBLOCKS) ? ROAR_I8_MAX_SUBBLOCKS : n_ksub_total;
    uint32_t out_ks_stride = nm * 4u * ROAR_I8_TILE_BYTES;

    for (uint32_t ks = max_ks; ks >= 1u; ks--) {
        uint32_t kp = (ks == n_ksub_total) ? cols : (ks * ROAR_I8_KSUB);
        uint32_t nk_p = (kp + 31u) >> 5;
        uint32_t act_sub_b = nm * ROAR_I8_KSUB_TILES * ROAR_I8_TILE_BYTES;
        uint32_t act_b = (ks * act_sub_b + 4095u) & ~4095u;
        uint32_t slot_wgt_b = (nk_p * ROAR_I8_WGT64_BYTES + 4095u) & ~4095u;
        uint32_t slot_out_b = (ks * out_ks_stride + 4095u) & ~4095u;
        uint32_t slot_b = slot_wgt_b + slot_out_b;
        if (act_b + ROAR_I8_MIN_SLOTS * slot_b <= avail) {
            uint32_t n_slots = (avail - act_b) / slot_b;
            if (n_slots > ROAR_I8_MAX_SLOTS) n_slots = ROAR_I8_MAX_SLOTS;
            *n_slots_out = n_slots;
            return kp;
        }
    }
    return 0u;
}

static void roar_i8_run_gemm_in_arena(
    uint8_t        *bias_base,
    uint8_t        *arena,
    uint32_t        avail,
    const uint8_t  *qs_base,
    const uint16_t *sc_base,
    uint32_t        rows,
    uint32_t        cols,
    uint32_t        row_stride,
    uint32_t        sc_stride,
    const float    *xb,
    uint32_t        m_valid,
    uint32_t        nm,
    const float    *bias,
    float          *yb,
    int             udma_ready) {
    uint32_t n_slots = 0u;
    uint32_t k_pass = roar_i8_plan_kpass(nm, cols, avail, &n_slots);
    if (k_pass == 0u || n_slots == 0u) return;

    uint32_t n_pairs = (rows + 63u) >> 6;
    uint32_t act_sub_stride = nm * ROAR_I8_KSUB_TILES * ROAR_I8_TILE_BYTES;
    uint32_t out_ks_stride = nm * 4u * ROAR_I8_TILE_BYTES;
    int can_udma_1d = udma_ready &&
                      (roar_i8_udma_pair_bytes(32u, row_stride, sc_stride) <= ROAR_UDMA_SLOT_BYTES);

    for (uint32_t k0 = 0u; k0 < cols; k0 += k_pass) {
        uint32_t kp = cols - k0;
        if (kp > k_pass) kp = k_pass;
        uint32_t n_ksub = (kp + ROAR_I8_KSUB - 1u) / ROAR_I8_KSUB;
        uint32_t nk_p = (kp + 31u) >> 5;
        uint32_t act_b = (n_ksub * act_sub_stride + 4095u) & ~4095u;
        uint32_t slot_wgt_b = (nk_p * ROAR_I8_WGT64_BYTES + 4095u) & ~4095u;
        uint32_t slot_out_b = (n_ksub * out_ks_stride + 4095u) & ~4095u;
        uint32_t slot_stride = slot_wgt_b + slot_out_b;
        uint32_t cur_n_slots = (avail - act_b) / slot_stride;
        if (cur_n_slots > ROAR_I8_MAX_SLOTS) cur_n_slots = ROAR_I8_MAX_SLOTS;

        uint8_t *act_all   = arena;
        uint8_t *ring_base = arena + act_b;

        roar_i8_pack_act_ksub_par(xb, m_valid, nm, cols, k0, kp, n_ksub, act_all, act_sub_stride);

        roar_i8_ring_t *r = &g_i8_ring;
        r->n_pairs         = n_pairs;
        r->n_slots         = cur_n_slots;
        r->m_valid         = m_valid;
        r->nm              = nm;
        r->rows            = rows;
        r->cols            = cols;
        r->k0_pass         = k0;
        r->k_pass          = kp;
        r->n_ksub          = n_ksub;
        r->act_sub_stride  = act_sub_stride;
        r->slot_stride     = slot_stride;
        r->slot_out_off    = slot_wgt_b;
        r->slot_up_wgt_off = 0u;
        r->slot_up_out_off = 0u;
        r->out_ks_stride   = out_ks_stride;
        r->accumulate      = (k0 > 0u) ? 1 : 0;
        r->bias_active     = (k0 == 0u && bias != NULL) ? 1 : 0;
        r->is_swiglu_gu    = 0;
        r->can_udma_1d     = can_udma_1d;
        r->can_udma_quad   = 0;
        r->qs0             = qs_base;
        r->sc0             = sc_base;
        r->rs0             = row_stride;
        r->ss0             = sc_stride;
        r->bias0           = bias;
        r->qs1             = NULL;
        r->sc1             = NULL;
        r->rs1             = 0u;
        r->ss1             = 0u;
        r->bias1           = NULL;
        r->act_all         = act_all;
        r->ring_base       = ring_base;
        r->bias_base       = bias_base;
        r->dst_f32         = yb;
        roar_i8_ring_init_and_run(r);
    }
}

/* ============================================================================
 * Public W8A8 Entry Point 1: Q8_0 GEMM (returns 1 if executed, 0 to fall back)
 * ============================================================================ */
static int roar_hmx_i8_q8_gemm_f32(
    const uint8_t  *qs_base,
    const uint16_t *sc_base,
    uint32_t        rows,
    uint32_t        cols,
    uint32_t        row_stride,
    uint32_t        sc_stride,
    const float    *x,
    uint32_t        batch,
    const float    *bias,
    float          *y,
    int             use_udma,
    int             force_w8a8) {
    if (!roar_hmx_is_ready()) return 0;
    if (rows == 0u || cols == 0u || batch < ROAR_I8_MIN_BATCH) return 0;

    uint8_t *pool = roar_vtcm_ptr(VTCM_HMX_POOL_OFF);
    if (!pool || roar_vtcm_bytes() < VTCM_HMX_POOL_OFF + VTCM_HMX_POOL_BYTES) return 0;

    /* Outlier check BEFORE touching VTCM (protects Cohere 2B Layer 45 ~29k!). */
    if (!force_w8a8 && !roar_i8_rows_safe_for_w8a8(x, batch, cols)) {
        return 0;
    }

    uint8_t *bias_base = pool + ROAR_I8_BIAS_OFF;
    uint8_t *arena     = pool + ROAR_I8_HEADER_BYTES;
    uint32_t avail     = VTCM_HMX_POOL_BYTES - ROAR_I8_HEADER_BYTES;
    roar_i8_init_bias(bias_base);

    const int udma_ready = (use_udma != 0) && roar_udma_is_ready();

    for (uint32_t b0 = 0u; b0 < batch; b0 += ROAR_I8_MAX_BATCH) {
        uint32_t m_valid = batch - b0;
        if (m_valid > ROAR_I8_MAX_BATCH) m_valid = ROAR_I8_MAX_BATCH;
        uint32_t m_pad = (m_valid + 31u) & ~31u;
        uint32_t nm = m_pad >> 5;
        uint32_t dummy_slots = 0u;
        if (roar_i8_plan_kpass(nm, cols, avail, &dummy_slots) == 0u) return 0;

        roar_i8_run_gemm_in_arena(
            bias_base, arena, avail,
            qs_base, sc_base, rows, cols, row_stride, sc_stride,
            x + (size_t)b0 * cols, m_valid, nm, bias, y + (size_t)b0 * rows,
            udma_ready);
    }
    return 1;
}

/* ============================================================================
 * Fast 4-Thread Parallel Pure-HVX 1D-UDMA FP16 HMX Down-Projection Fallback
 * Used ONLY when SwiGLU mid_buf triggers outlier protection (e.g. Cohere 2B
 * Layer 45 ~29k). Keeps mid_buf untouched inside VTCM_HMX_POOL[0..mid_b) and
 * runs at full roar_hmx_f16 speed (zero scalar loops, 4 threads, 1D UDMA!).
 * ============================================================================ */
static inline void roar_i8_fb_matmul_f16(
    const void *bias_tile,
    const void *act_tiles,
    const void *wgt_tiles,
    void       *out_tile,
    uint32_t    nk) {
#if defined(__hexagon__) && defined(__HMX__)
    __asm__ volatile("bias = mxmem2(%0)" :: "r"(bias_tile) : "memory");
    __asm__ volatile("mxclracc.hf" ::: "memory");
    const uint8_t *ap = (const uint8_t *)act_tiles;
    const uint8_t *wp = (const uint8_t *)wgt_tiles;
    uint32_t rem = nk;
    while (rem > 0u) {
        uint32_t chunk = (rem > ROAR_I8_MAX_DEEP_F16) ? ROAR_I8_MAX_DEEP_F16 : rem;
        uint32_t art = ((chunk - 1u) << 11) | 0x77cu;
        uint32_t wrt = chunk * ROAR_I8_TILE_BYTES - 1u;
        __asm__ volatile(
            "{ activation.hf = mxmem(%0, %1):deep\n"
            "  weight.hf = mxmem(%2, %3) }"
            :: "r"(ap), "r"(art), "r"(wp), "r"(wrt)
            : "memory");
        ap += chunk * ROAR_I8_TILE_BYTES;
        wp += chunk * ROAR_I8_TILE_BYTES;
        rem -= chunk;
    }
    __asm__ volatile("mxmem(%0, %1):after.hf = acc" :: "r"(out_tile), "r"(0u) : "memory");
    roar_i8_wait_tile(out_tile);
#elif defined(ROAR_HMX_HOST_SIM)
    (void)bias_tile;
    const uint16_t *a_all = (const uint16_t *)act_tiles;
    const uint16_t *w_all = (const uint16_t *)wgt_tiles;
    uint16_t *o = (uint16_t *)out_tile;
    const float *lut = roar_f16_lut();
    float acc[32][32];
    for (uint32_t lm = 0u; lm < 32u; lm++)
        for (uint32_t ln = 0u; ln < 32u; ln++) acc[lm][ln] = 0.0f;
    for (uint32_t kt = 0u; kt < nk; kt++) {
        const uint16_t *at = a_all + (size_t)kt * 1024u;
        const uint16_t *wt = w_all + (size_t)kt * 1024u;
        for (uint32_t lm = 0u; lm < 32u; lm++) {
            uint32_t ao = (lm >> 1) * 64u + (lm & 1u);
            for (uint32_t lk = 0u; lk < 32u; lk++) {
                float av = lut[at[ao + lk * 2u]];
                uint32_t wo = (lk >> 1) * 64u + (lk & 1u);
                for (uint32_t ln = 0u; ln < 32u; ln++) {
                    acc[lm][ln] += av * lut[wt[wo + ln * 2u]];
                }
            }
        }
    }
    for (uint32_t lm = 0u; lm < 32u; lm++) {
        uint32_t oo = (lm >> 1) * 64u + (lm & 1u);
        for (uint32_t ln = 0u; ln < 32u; ln++) {
            o[oo + ln * 2u] = roar_f32_to_f16_rne(acc[lm][ln]);
        }
    }
#else
    (void)bias_tile; (void)act_tiles; (void)wgt_tiles; (void)out_tile; (void)nk;
#endif
}

typedef struct __attribute__((aligned(64))) {
    roar_i8_slot_ctl_t slots[ROAR_I8_MAX_SLOTS];
    uint32_t next_nt  __attribute__((aligned(64)));
    uint32_t hmx_done __attribute__((aligned(64)));

    const void     *bias_tile_f16;
    const float    *mid_buf;
    const uint8_t  *d_qs;
    const uint16_t *d_sc;
    const float    *down_b;
    uint16_t       *act_f16;
    uint8_t        *ring_base;
    float          *y;
    uint32_t        m_valid;
    uint32_t        nm;
    uint32_t        d_out;
    uint32_t        d_ff;
    uint32_t        row_stride;
    uint32_t        sc_stride;
    uint32_t        k0;
    uint32_t        kc;
    uint32_t        nk;
    uint32_t        n_tiles;
    uint32_t        n_slots;
    uint32_t        slot_stride;
    uint32_t        slot_out_off;
    int             accumulate;
    int             can_udma_1d;
} roar_i8_fb_ring_t;

static roar_i8_fb_ring_t g_i8_fb_ring __attribute__((aligned(64)));

ROAR_NOINLINE static void roar_i8_fb_act_sc_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_i8_fb_ring_t *r = (const roar_i8_fb_ring_t *)arg;
    for (uint32_t m = start; m < end; m++) {
        float amax = roar_hvx_row_amax_f32(r->mid_buf + (size_t)m * r->d_ff, r->d_ff);
        roar_pow2_scale_for_max(amax, &g_i8_sa[m], &g_i8_inv_sa[m]);
    }
}

ROAR_NOINLINE static void roar_i8_fb_wgt_sc_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_i8_fb_ring_t *r = (const roar_i8_fb_ring_t *)arg;
    const uint32_t n_grp = (r->d_ff + 31u) >> 5;
    const uint32_t sc_stride = r->sc_stride;
    const HVX_Vector v_zero    = Q6_V_vzero();
    const HVX_Vector v_absmask = Q6_Vh_vsplat_R(0x7fff);
    uint16_t max_tmp[64] __attribute__((aligned(128)));

    for (uint32_t row = start; row < end; row++) {
        const uint16_t *sr = (const uint16_t *)((const uint8_t *)r->d_sc + (size_t)row * sc_stride);
        HVX_Vector v_max = v_zero;
        uint32_t g = 0u;
        for (; g + 64u <= n_grp; g += 64u) {
            HVX_Vector v = Q6_V_vand_VV(*(const HVX_UVector *)(const void *)(sr + g), v_absmask);
            v_max = Q6_Vuh_vmax_VuhVuh(v_max, v);
        }
        if (g < n_grp) {
            uint32_t rem = n_grp - g;
            HVX_Vector v;
            if ((g + 64u) * 2u <= sc_stride) {
                v = *(const HVX_UVector *)(const void *)(sr + g);
            } else {
                uint16_t tb[64] __attribute__((aligned(128)));
                roar_memset_zero(tb, sizeof(tb));
                for (uint32_t k = 0u; k < rem; k++) tb[k] = sr[g + k];
                v = *(const HVX_Vector *)(const void *)tb;
            }
            v = Q6_V_vand_VV(Q6_V_vmux_QVV(Q6_Q_vsetq_R((int32_t)(rem * 2u)), v, v_zero), v_absmask);
            v_max = Q6_Vuh_vmax_VuhVuh(v_max, v);
        }
        v_max = Q6_Vuh_vmax_VuhVuh(v_max, Q6_V_vror_VR(v_max, 64));
        v_max = Q6_Vuh_vmax_VuhVuh(v_max, Q6_V_vror_VR(v_max, 32));
        v_max = Q6_Vuh_vmax_VuhVuh(v_max, Q6_V_vror_VR(v_max, 16));
        v_max = Q6_Vuh_vmax_VuhVuh(v_max, Q6_V_vror_VR(v_max, 8));
        v_max = Q6_Vuh_vmax_VuhVuh(v_max, Q6_V_vror_VR(v_max, 4));
        v_max = Q6_Vuh_vmax_VuhVuh(v_max, Q6_V_vror_VR(v_max, 2));
        *((HVX_Vector *)(void *)max_tmp) = v_max;
        float smax = roar_f16_to_f32_ieee(max_tmp[0]);
        roar_pow2_scale_for_max(smax * 128.0f, &g_i8_fb_sw[row], &g_i8_fb_inv_sw[row]);
    }
}

ROAR_NOINLINE static void roar_i8_fb_pack_act_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)tid; (void)n_threads;
    const roar_i8_fb_ring_t *r = (const roar_i8_fb_ring_t *)arg;
    const HVX_Vector v_zero = Q6_V_vzero();
    const uint32_t nk = r->nk;
    const uint32_t kc = r->kc;
    const uint32_t k0 = r->k0;
    const uint32_t cols = r->d_ff;

    for (uint32_t pair_idx = start; pair_idx < end; pair_idx++) {
        uint32_t mt = pair_idx >> 4;
        uint32_t rh = pair_idx & 15u;
        uint32_t m0 = mt * 32u + rh * 2u;
        uint32_t m1 = m0 + 1u;
        const float *x0 = (m0 < r->m_valid) ? (r->mid_buf + (size_t)m0 * cols + k0) : NULL;
        const float *x1 = (m1 < r->m_valid) ? (r->mid_buf + (size_t)m1 * cols + k0) : NULL;
        HVX_Vector v_i0 = roar_hvx_vsplat_f32((m0 < r->m_valid) ? g_i8_inv_sa[m0] : 0.0f);
        HVX_Vector v_i1 = roar_hvx_vsplat_f32((m1 < r->m_valid) ? g_i8_inv_sa[m1] : 0.0f);
        uint16_t *mt_b = r->act_f16 + (size_t)mt * nk * 1024u;

        uint32_t kt = 0u;
        for (; kt + 1u < nk; kt += 2u) {
            uint32_t ko = kt * 32u;
            HVX_Vector h0 = v_zero, h1 = v_zero;
            if (ko + 64u <= kc) {
                if (x0) {
                    h0 = roar_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(x0 + ko), v_i0),
                        Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(x0 + ko + 32u), v_i0));
                }
                if (x1) {
                    h1 = roar_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(x1 + ko), v_i1),
                        Q6_Vqf32_vmpy_VsfVsf(*(const HVX_UVector *)(const void *)(x1 + ko + 32u), v_i1));
                }
            } else {
                uint32_t rem = (ko < kc) ? (kc - ko) : 0u;
                float t[64] __attribute__((aligned(128)));
                if (x0 && rem > 0u) {
                    roar_memset_zero(t, sizeof(t));
                    for (uint32_t i = 0u; i < rem; i++) t[i] = x0[ko + i];
                    h0 = roar_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)t, v_i0),
                        Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(t + 32u), v_i0));
                }
                if (x1 && rem > 0u) {
                    roar_memset_zero(t, sizeof(t));
                    for (uint32_t i = 0u; i < rem; i++) t[i] = x1[ko + i];
                    h1 = roar_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)t, v_i1),
                        Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)(t + 32u), v_i1));
                }
            }
            HVX_VectorPair vp = Q6_W_vshuff_VVR(h1, h0, -2);
            ((HVX_Vector *)(void *)(mt_b + (size_t)kt * 1024u))[rh] = Q6_V_lo_W(vp);
            ((HVX_Vector *)(void *)(mt_b + (size_t)(kt + 1u) * 1024u))[rh] = Q6_V_hi_W(vp);
        }
        if (kt < nk) {
            uint32_t ko = kt * 32u;
            uint32_t rem = (ko < kc) ? (kc - ko) : 0u;
            if (rem > 32u) rem = 32u;
            HVX_Vector h0 = v_zero, h1 = v_zero;
            float t[32] __attribute__((aligned(128)));
            if (x0 && rem > 0u) {
                roar_memset_zero(t, sizeof(t));
                for (uint32_t i = 0u; i < rem; i++) t[i] = x0[ko + i];
                h0 = roar_hvx_qf32_to_f16(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)t, v_i0), v_zero);
            }
            if (x1 && rem > 0u) {
                roar_memset_zero(t, sizeof(t));
                for (uint32_t i = 0u; i < rem; i++) t[i] = x1[ko + i];
                h1 = roar_hvx_qf32_to_f16(Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(const void *)t, v_i1), v_zero);
            }
            HVX_VectorPair vp = Q6_W_vshuff_VVR(h1, h0, -2);
            ((HVX_Vector *)(void *)(mt_b + (size_t)kt * 1024u))[rh] = Q6_V_lo_W(vp);
        }
    }
}

ROAR_NOINLINE static void roar_i8_fb_pack_wgt_ntile(
    const uint8_t  *qs_base,
    const uint16_t *sc_base,
    uint32_t        n_end,
    uint32_t        k0,
    uint32_t        kc,
    uint32_t        row_stride,
    uint32_t        sc_stride,
    const float    *inv_sw,
    uint16_t       *wgt_tiles) {
    uint32_t nk = (kc + 31u) >> 5;
    if (n_end == 0u || nk == 0u) return;
    if (n_end < 32u || kc < nk * 32u) {
        roar_i8_zero_tiles(wgt_tiles, (size_t)nk * ROAR_I8_TILE_BYTES);
    }
    const HVX_Vector v_scat_base = *(const HVX_Vector *)(const void *)roar_i8_scat_f16;
    const HVX_VectorPred q_m64   = Q6_Q_vsetq_R(64);
    const HVX_Vector v_zero      = Q6_V_vzero();
    uint32_t sc_words_max        = sc_stride >> 1;
    float row_sc[128] __attribute__((aligned(128)));

    for (uint32_t ln = 0u; ln < n_end; ln++) {
        const uint8_t  *qr = qs_base + (size_t)ln * row_stride + k0;
        const uint16_t *sr = (const uint16_t *)((const uint8_t *)sc_base + (size_t)ln * sc_stride) + (k0 >> 5);
        HVX_Vector v_inv = roar_hvx_vsplat_f32(inv_sw[ln]);
        HVX_Vector v_off = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t)(ln * 4u)));

        for (uint32_t ks = 0u; ks < nk; ks += 128u) {
            uint32_t sub_nk = nk - ks;
            if (sub_nk > 128u) sub_nk = 128u;
            for (uint32_t g = 0u; g < sub_nk; g += 64u) {
                uint32_t sc_idx = (k0 >> 5) + ks + g;
                HVX_Vector v_raw;
                if (sc_idx + 64u <= sc_words_max) {
                    v_raw = *(const HVX_UVector *)(const void *)(sr + ks + g);
                } else {
                    uint16_t tb[64] __attribute__((aligned(128)));
                    roar_memset_zero(tb, sizeof(tb));
                    uint32_t av = (sc_idx < sc_words_max) ? (sc_words_max - sc_idx) : 0u;
                    uint32_t cp = sub_nk - g;
                    if (cp > 64u) cp = 64u;
                    if (cp > av) cp = av;
                    for (uint32_t i = 0u; i < cp; i++) tb[i] = sr[ks + g + i];
                    v_raw = *(const HVX_Vector *)(const void *)tb;
                }
                HVX_VectorPair pf = roar_hvx_f16_to_f32_pair(v_raw);
                *((HVX_Vector *)(void *)(row_sc + g +  0u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(pf), v_inv));
                *((HVX_Vector *)(void *)(row_sc + g + 32u)) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(pf), v_inv));
            }

            uint32_t kt = ks;
            uint32_t kt_lim = ks + sub_nk;
            for (; kt + 3u < kt_lim; kt += 4u) {
                uint32_t ko = kt * 32u;
                if (ko >= kc) break;
                uint32_t rem = kc - ko;
                HVX_Vector v_b;
                if (rem >= 128u) {
                    v_b = *(const HVX_UVector *)(const void *)(qr + ko);
                } else if (k0 + ko + 128u <= row_stride) {
                    v_b = Q6_V_vmux_QVV(Q6_Q_vsetq_R((int32_t)rem), *(const HVX_UVector *)(const void *)(qr + ko), v_zero);
                } else {
                    uint8_t tmp[128] __attribute__((aligned(128)));
                    roar_memset_zero(tmp, sizeof(tmp));
                    roar_memcpy_u8(tmp, qr + ko, rem);
                    v_b = *(const HVX_Vector *)(const void *)tmp;
                }
                uint32_t ls = kt - ks;
                HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(v_b);
                HVX_VectorPair p_lo = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
                HVX_VectorPair p_hi = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p16));
                HVX_Vector v_hf0 = roar_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p_lo)), roar_hvx_vsplat_f32(row_sc[ls + 0u])),
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p_lo)), roar_hvx_vsplat_f32(row_sc[ls + 1u])));
                Q6_vscatter_RMVwV((uintptr_t)(wgt_tiles + (size_t)kt * 1024u), 2u * ROAR_I8_TILE_BYTES - 1u, v_off, v_hf0);
                if (rem > 64u) {
                    HVX_Vector v_hf1 = roar_hvx_qf32_to_f16(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p_hi)), roar_hvx_vsplat_f32(row_sc[ls + 2u])),
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p_hi)), roar_hvx_vsplat_f32(row_sc[ls + 3u])));
                    Q6_vscatter_RMVwV((uintptr_t)(wgt_tiles + (size_t)(kt + 2u) * 1024u), 2u * ROAR_I8_TILE_BYTES - 1u, v_off, v_hf1);
                }
            }
            for (; kt < kt_lim; kt++) {
                uint32_t ko = kt * 32u;
                if (ko >= kc) break;
                uint32_t rem = kc - ko;
                if (rem > 32u) rem = 32u;
                uint8_t tmp[128] __attribute__((aligned(128)));
                roar_memset_zero(tmp, sizeof(tmp));
                roar_memcpy_u8(tmp, qr + ko, rem);
                HVX_Vector v_b = *(const HVX_Vector *)(const void *)tmp;
                HVX_VectorPair p16 = Q6_Wh_vunpack_Vb(v_b);
                HVX_VectorPair p_lo = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
                HVX_Vector v_hf = roar_hvx_qf32_to_f16(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p_lo)), roar_hvx_vsplat_f32(row_sc[kt - ks])), v_zero);
                Q6_vscatter_QRMVwV(q_m64, (uintptr_t)(wgt_tiles + (size_t)kt * 1024u), ROAR_I8_TILE_BYTES - 1u, v_off, v_hf);
            }
        }
    }
    roar_i8_scatter_sync(wgt_tiles);
}

static inline void roar_i8_fb_unpack_slot(const roar_i8_fb_ring_t *r, uint32_t nt, const uint8_t *slot_vtcm) {
    uint32_t n0 = nt * 32u;
    uint32_t ln_end = (n0 + 32u <= r->d_out) ? 32u : (r->d_out - n0);
    const uint16_t *out_base = (const uint16_t *)(const void *)(slot_vtcm + r->slot_out_off);
    const float *bias = (!r->accumulate && r->down_b != NULL) ? r->down_b : NULL;
    float tmp0[32] __attribute__((aligned(128)));
    float tmp1[32] __attribute__((aligned(128)));

    for (uint32_t mt = 0u; mt < r->nm; mt++) {
        uint32_t m0 = mt * 32u;
        uint32_t lm_end = (m0 + 32u <= r->m_valid) ? 32u : (r->m_valid - m0);
        const HVX_Vector *ov = (const HVX_Vector *)(const void *)(out_base + (size_t)mt * 1024u);

        if (ln_end == 32u) {
            HVX_Vector v_sw = *(const HVX_UVector *)(const void *)(g_i8_fb_sw + n0);
            HVX_Vector v_b  = bias ? *(const HVX_UVector *)(const void *)(bias + n0) : Q6_V_vzero();
            for (uint32_t lm = 0u; lm < lm_end; lm += 2u) {
                HVX_VectorPair pf = roar_hvx_f16_to_f32_pair(Q6_Vh_vdeal_Vh(ov[lm >> 1]));
                uint32_t mr0 = m0 + lm;
                HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(g_i8_sa[mr0])));
                HVX_Vector v0 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(pf), s0);
                float *yr0 = r->y + (size_t)mr0 * r->d_out + n0;
                if (r->accumulate) {
                    *((HVX_UVector *)(void *)yr0) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v0, *(const HVX_UVector *)(const void *)yr0));
                } else if (bias) {
                    *((HVX_UVector *)(void *)yr0) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v0, v_b));
                } else {
                    *((HVX_UVector *)(void *)yr0) = Q6_Vsf_equals_Vqf32(v0);
                }
                if (lm + 1u < lm_end) {
                    uint32_t mr1 = mr0 + 1u;
                    HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_sw, roar_hvx_vsplat_f32(g_i8_sa[mr1])));
                    HVX_Vector v1 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(pf), s1);
                    float *yr1 = r->y + (size_t)mr1 * r->d_out + n0;
                    if (r->accumulate) {
                        *((HVX_UVector *)(void *)yr1) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v1, *(const HVX_UVector *)(const void *)yr1));
                    } else if (bias) {
                        *((HVX_UVector *)(void *)yr1) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(v1, v_b));
                    } else {
                        *((HVX_UVector *)(void *)yr1) = Q6_Vsf_equals_Vqf32(v1);
                    }
                }
            }
        } else {
            for (uint32_t lm = 0u; lm < lm_end; lm += 2u) {
                HVX_VectorPair pf = roar_hvx_f16_to_f32_pair(Q6_Vh_vdeal_Vh(ov[lm >> 1]));
                *((HVX_Vector *)(void *)tmp0) = Q6_V_lo_W(pf);
                *((HVX_Vector *)(void *)tmp1) = Q6_V_hi_W(pf);
                uint32_t mr0 = m0 + lm;
                float *yr0 = r->y + (size_t)mr0 * r->d_out + n0;
                for (uint32_t ln = 0u; ln < ln_end; ln++) {
                    float v = tmp0[ln] * (g_i8_sa[mr0] * g_i8_fb_sw[n0 + ln]);
                    yr0[ln] = r->accumulate ? (yr0[ln] + v) : (bias ? (v + bias[n0 + ln]) : v);
                }
                if (lm + 1u < lm_end) {
                    uint32_t mr1 = mr0 + 1u;
                    float *yr1 = r->y + (size_t)mr1 * r->d_out + n0;
                    for (uint32_t ln = 0u; ln < ln_end; ln++) {
                        float v = tmp1[ln] * (g_i8_sa[mr1] * g_i8_fb_sw[n0 + ln]);
                        yr1[ln] = r->accumulate ? (yr1[ln] + v) : (bias ? (v + bias[n0 + ln]) : v);
                    }
                }
            }
        }
    }
}

static inline int roar_i8_fb_try_unpack_one(roar_i8_fb_ring_t *r) {
    uint32_t n_slots = r->n_slots;
    for (uint32_t h = 0u; h < n_slots; h++) {
        if (__atomic_load_n(&r->slots[h].state, __ATOMIC_ACQUIRE) == I8_SLOT_OUT_READY) {
            uint32_t exp = I8_SLOT_OUT_READY;
            if (__atomic_compare_exchange_n(&r->slots[h].state, &exp, I8_SLOT_CONVERTING,
                                            0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                uint32_t nt_u = __atomic_load_n(&r->slots[h].expected_np, __ATOMIC_RELAXED);
                roar_i8_fb_unpack_slot(r, nt_u, r->ring_base + (size_t)h * r->slot_stride);
                __atomic_store_n(&r->slots[h].expected_np, nt_u + n_slots, __ATOMIC_RELAXED);
                __atomic_store_n(&r->slots[h].state, I8_SLOT_FREE, __ATOMIC_RELEASE);
                return 1;
            }
        }
    }
    return 0;
}

static inline int roar_i8_fb_all_free(const roar_i8_fb_ring_t *r) {
    for (uint32_t h = 0u; h < r->n_slots; h++) {
        if (__atomic_load_n(&r->slots[h].state, __ATOMIC_ACQUIRE) != I8_SLOT_FREE) return 0;
    }
    return 1;
}

static inline int roar_i8_fb_udma_kick(const roar_i8_fb_ring_t *r, uint32_t tid, uint32_t bank, uint32_t nt) {
    if (!r->can_udma_1d) return -1;
    uint32_t n0 = nt * 32u;
    uint32_t n_end = (n0 + 32u <= r->d_out) ? 32u : (r->d_out - n0);
    if (n_end == 0u) return -1;
    uint32_t qs_b = n_end * r->row_stride;
    uint32_t sc_o = (qs_b + 127u) & ~127u;
    if (sc_o + n_end * r->sc_stride > ROAR_UDMA_SLOT_BYTES) return -1;
    uint8_t *slot = roar_udma_slot_ptr(tid, bank);
    if (!slot) return -1;
    return roar_udma_start_1d_pair_bank(
        tid, bank,
        r->d_qs + (size_t)n0 * r->row_stride, slot, qs_b,
        (const uint8_t *)r->d_sc + (size_t)n0 * r->sc_stride, slot + sc_o, n_end * r->sc_stride);
}

ROAR_NOINLINE static void roar_i8_fb_ring_worker(
    uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg) {
    (void)start; (void)end;
    roar_i8_fb_ring_t *r = (roar_i8_fb_ring_t *)arg;
    const uint32_t n_tiles = r->n_tiles;
    const uint32_t n_slots = r->n_slots;

    if (n_threads <= 1u) {
        for (uint32_t nt = 0u; nt < n_tiles; nt++) {
            uint8_t *sv = r->ring_base;
            uint32_t n0 = nt * 32u;
            uint32_t n_end = (n0 + 32u <= r->d_out) ? 32u : (r->d_out - n0);
            int uok = 0;
            if (roar_i8_fb_udma_kick(r, 0u, 0u, nt) == 0) {
                uint32_t st = 0u;
                uok = (roar_udma_wait_bounded(ROAR_UDMA_DEFAULT_TIMEOUT, &st) == 0);
            }
            if (uok) {
                uint8_t *ud = roar_udma_slot_ptr(0u, 0u);
                uint32_t sc_o = (n_end * r->row_stride + 127u) & ~127u;
                roar_i8_fb_pack_wgt_ntile(ud, (const uint16_t *)(const void *)(ud + sc_o),
                                          n_end, r->k0, r->kc, r->row_stride, r->sc_stride,
                                          g_i8_fb_inv_sw + n0, (uint16_t *)(void *)sv);
            } else {
                roar_i8_fb_pack_wgt_ntile(r->d_qs + (size_t)n0 * r->row_stride,
                                          (const uint16_t *)((const uint8_t *)r->d_sc + (size_t)n0 * r->sc_stride),
                                          n_end, r->k0, r->kc, r->row_stride, r->sc_stride,
                                          g_i8_fb_inv_sw + n0, (uint16_t *)(void *)sv);
            }
            uint16_t *out_b = (uint16_t *)(void *)(sv + r->slot_out_off);
            for (uint32_t mt = 0u; mt < r->nm; mt++) {
                roar_i8_fb_matmul_f16(r->bias_tile_f16, r->act_f16 + (size_t)mt * r->nk * 1024u,
                                      sv, out_b + (size_t)mt * 1024u, r->nk);
            }
            roar_i8_fb_unpack_slot(r, nt, sv);
        }
        return;
    }

    if (tid == 0u) {
        for (uint32_t nt = 0u; nt < n_tiles; nt++) {
            uint32_t s = nt % n_slots;
            while (__atomic_load_n(&r->slots[s].state, __ATOMIC_ACQUIRE) != I8_SLOT_WGT_READY ||
                   __atomic_load_n(&r->slots[s].expected_np, __ATOMIC_RELAXED) != nt) {
                if (!roar_i8_fb_try_unpack_one(r)) roar_i8_spin_pause();
            }
            uint8_t *sv = r->ring_base + (size_t)s * r->slot_stride;
            uint16_t *out_b = (uint16_t *)(void *)(sv + r->slot_out_off);
            for (uint32_t mt = 0u; mt < r->nm; mt++) {
                roar_i8_fb_matmul_f16(r->bias_tile_f16, r->act_f16 + (size_t)mt * r->nk * 1024u,
                                      sv, out_b + (size_t)mt * 1024u, r->nk);
            }
            __atomic_store_n(&r->slots[s].state, I8_SLOT_OUT_READY, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&r->hmx_done, 1u, __ATOMIC_RELEASE);
        while (!roar_i8_fb_all_free(r)) {
            if (!roar_i8_fb_try_unpack_one(r)) roar_i8_spin_pause();
        }
        return;
    }

    uint32_t cur = 0u;
    uint32_t nt_cur = __atomic_fetch_add(&r->next_nt, 1u, __ATOMIC_RELAXED);
    int in_flight = 0;
    if (nt_cur < n_tiles && r->can_udma_1d) {
        in_flight = (roar_i8_fb_udma_kick(r, tid, cur, nt_cur) == 0);
    }
    while (nt_cur < n_tiles) {
        int uok = 0;
        if (in_flight) {
            uint32_t st = 0u;
            uok = (roar_udma_wait_bounded(ROAR_UDMA_DEFAULT_TIMEOUT, &st) == 0);
            in_flight = 0;
        }
        uint32_t nt_next = __atomic_fetch_add(&r->next_nt, 1u, __ATOMIC_RELAXED);
        if (nt_next < n_tiles && r->can_udma_1d) {
            in_flight = (roar_i8_fb_udma_kick(r, tid, cur ^ 1u, nt_next) == 0);
        }
        uint32_t s = nt_cur % n_slots;
        while (__atomic_load_n(&r->slots[s].state, __ATOMIC_ACQUIRE) != I8_SLOT_FREE ||
               __atomic_load_n(&r->slots[s].expected_np, __ATOMIC_RELAXED) != nt_cur) {
            if (!roar_i8_fb_try_unpack_one(r)) roar_i8_spin_pause();
        }
        uint8_t *sv = r->ring_base + (size_t)s * r->slot_stride;
        uint32_t n0 = nt_cur * 32u;
        uint32_t n_end = (n0 + 32u <= r->d_out) ? 32u : (r->d_out - n0);
        if (uok) {
            uint8_t *ud = roar_udma_slot_ptr(tid, cur);
            uint32_t sc_o = (n_end * r->row_stride + 127u) & ~127u;
            roar_i8_fb_pack_wgt_ntile(ud, (const uint16_t *)(const void *)(ud + sc_o),
                                      n_end, r->k0, r->kc, r->row_stride, r->sc_stride,
                                      g_i8_fb_inv_sw + n0, (uint16_t *)(void *)sv);
        } else {
            roar_i8_fb_pack_wgt_ntile(r->d_qs + (size_t)n0 * r->row_stride,
                                      (const uint16_t *)((const uint8_t *)r->d_sc + (size_t)n0 * r->sc_stride),
                                      n_end, r->k0, r->kc, r->row_stride, r->sc_stride,
                                      g_i8_fb_inv_sw + n0, (uint16_t *)(void *)sv);
        }
        __atomic_store_n(&r->slots[s].state, I8_SLOT_WGT_READY, __ATOMIC_RELEASE);
        nt_cur = nt_next;
        cur ^= 1u;
    }
    while (__atomic_load_n(&r->hmx_done, __ATOMIC_ACQUIRE) == 0u || !roar_i8_fb_all_free(r)) {
        if (!roar_i8_fb_try_unpack_one(r)) roar_i8_spin_pause();
    }
}

ROAR_NOINLINE static void roar_i8_fb_down_f16_inplace(
    const void     *bias_tile_f16,
    uint8_t        *work_base,
    uint32_t        work_bytes,
    const float    *mid_buf,
    uint32_t        m_valid,
    uint32_t        m_pad,
    const uint8_t  *d_qs,
    const uint16_t *d_sc,
    uint32_t        d_out,
    uint32_t        d_ff,
    uint32_t        row_stride,
    uint32_t        sc_stride,
    const float    *down_b,
    float          *y,
    int             udma_ready) {
    const uint32_t nm = m_pad >> 5;
    const uint32_t n_tiles = (d_out + 31u) >> 5;
    const uint32_t nk_full = (d_ff + 31u) >> 5;

    /* Pick largest k_chunk (up to full d_ff!) where act_f16 + >=3 FP16 ring slots fit. */
    uint32_t k_chunk = 0u, n_slots = 0u;
    for (uint32_t nk_try = nk_full; nk_try >= 8u; ) {
        uint32_t act_b = (nm * nk_try * ROAR_I8_TILE_BYTES + 4095u) & ~4095u;
        uint32_t slot_b = ((nk_try + nm) * ROAR_I8_TILE_BYTES + 4095u) & ~4095u;
        if (act_b + ROAR_I8_MIN_SLOTS * slot_b <= work_bytes) {
            k_chunk = (nk_try == nk_full) ? d_ff : (nk_try * 32u);
            n_slots = (work_bytes - act_b) / slot_b;
            if (n_slots > ROAR_I8_MAX_SLOTS) n_slots = ROAR_I8_MAX_SLOTS;
            break;
        }
        if (nk_try <= 8u) break;
        nk_try = (nk_try > 16u) ? (nk_try >> 1) : 8u;
    }
    if (k_chunk == 0u || n_slots == 0u) {
        k_chunk = (d_ff < ROAR_I8_KSUB) ? d_ff : ROAR_I8_KSUB;
        n_slots = 1u;
    }

    roar_i8_fb_ring_t *r = &g_i8_fb_ring;
    r->bias_tile_f16 = bias_tile_f16;
    r->mid_buf       = mid_buf;
    r->d_qs          = d_qs;
    r->d_sc          = d_sc;
    r->down_b        = down_b;
    r->act_f16       = (uint16_t *)(void *)work_base;
    r->y             = y;
    r->m_valid       = m_valid;
    r->nm            = nm;
    r->d_out         = d_out;
    r->d_ff          = d_ff;
    r->row_stride    = row_stride;
    r->sc_stride     = sc_stride;
    r->n_tiles       = n_tiles;
    r->can_udma_1d   = udma_ready &&
                       (roar_i8_udma_pair_bytes(32u, row_stride, sc_stride) <= ROAR_UDMA_SLOT_BYTES);

    roar_parallel_for(m_valid, roar_i8_fb_act_sc_worker, r);
    roar_parallel_for(d_out, roar_i8_fb_wgt_sc_worker, r);

    uint32_t n_thr = g_ctx.n_threads;
    if (n_thr == 0u) n_thr = 1u;
    if (n_thr > ROAR_MAX_WORKERS) n_thr = ROAR_MAX_WORKERS;

    for (uint32_t k0 = 0u; k0 < d_ff; k0 += k_chunk) {
        uint32_t kc = d_ff - k0;
        if (kc > k_chunk) kc = k_chunk;
        uint32_t nk = (kc + 31u) >> 5;
        uint32_t act_b = (nm * nk * ROAR_I8_TILE_BYTES + 4095u) & ~4095u;
        uint32_t slot_wgt_b = nk * ROAR_I8_TILE_BYTES;
        uint32_t slot_stride = (slot_wgt_b + nm * ROAR_I8_TILE_BYTES + 4095u) & ~4095u;
        uint32_t cur_slots = (work_bytes - act_b) / slot_stride;
        if (cur_slots == 0u) cur_slots = 1u;
        if (cur_slots > ROAR_I8_MAX_SLOTS) cur_slots = ROAR_I8_MAX_SLOTS;

        r->k0           = k0;
        r->kc           = kc;
        r->nk           = nk;
        r->n_slots      = cur_slots;
        r->slot_stride  = slot_stride;
        r->slot_out_off = slot_wgt_b;
        r->ring_base    = work_base + act_b;
        r->accumulate   = (k0 > 0u) ? 1 : 0;

        roar_parallel_for(nm * 16u, roar_i8_fb_pack_act_worker, r);
        roar_i8_scatter_sync(r->act_f16);

        for (uint32_t s = 0u; s < cur_slots; s++) {
            r->slots[s].state = I8_SLOT_FREE;
            r->slots[s].expected_np = s;
        }
        r->next_nt = 0u;
        r->hmx_done = 0u;
        roar_parallel_for(n_thr, roar_i8_fb_ring_worker, r);
    }
}

/* ============================================================================
 * Public W8A8 Entry Point 2: Fused Single-Mid-Buffer SwiGLU
 *   y = down(SiLU(gate(x) + gate_b) * (up(x) + up_b)) + down_b
 * Layout in VTCM_HMX_POOL[4096..4 MiB]:
 *   [0 .. mid_b)          : single FP32 mid_buf (never overlaps act or ring!)
 *   [mid_b .. avail)      : shared work arena for Gate+Up, W8A8 Down, & FP16 Down
 * ============================================================================ */
static int roar_hmx_i8_swiglu_f32(
    const RoarMatDesc *gate_w,
    const float       *gate_b,
    const RoarMatDesc *up_w,
    const float       *up_b,
    const RoarMatDesc *down_w,
    const float       *down_b,
    const uint64_t    *slab_va,
    uint32_t           n_slabs,
    const float       *x,
    uint32_t           batch,
    float             *y,
    int                use_udma,
    int                force_w8a8) {
    if (!roar_hmx_is_ready() || !gate_w || !up_w || !down_w) return 0;
    if (batch < ROAR_I8_MIN_BATCH) return 0;
    if (gate_w->dtype != ROAR_DTYPE_Q8_0 ||
        up_w->dtype   != ROAR_DTYPE_Q8_0 ||
        down_w->dtype != ROAR_DTYPE_Q8_0) {
        return 0;
    }

    uint32_t d_model = gate_w->cols;
    uint32_t d_ff    = gate_w->rows;
    uint32_t d_out   = down_w->rows;
    uint32_t n_ksub_in = (d_model + ROAR_I8_KSUB - 1u) / ROAR_I8_KSUB;
    if (d_model == 0u || d_ff == 0u || d_out == 0u || n_ksub_in > ROAR_I8_MAX_SUBBLOCKS) return 0;
    if (d_out > 8192u) return 0;

    uint8_t *pool = roar_vtcm_ptr(VTCM_HMX_POOL_OFF);
    if (!pool || roar_vtcm_bytes() < VTCM_HMX_POOL_OFF + VTCM_HMX_POOL_BYTES) return 0;

    /* Check input activation outliers BEFORE touching VTCM. */
    if (!force_w8a8 && !roar_i8_rows_safe_for_w8a8(x, batch, d_model)) {
        return 0;
    }

    const uint8_t  *g_qs = roar_slab_ptr(slab_va, n_slabs, gate_w->slab_id, gate_w->qs_off);
    const uint16_t *g_sc = (const uint16_t *)roar_slab_ptr(slab_va, n_slabs, gate_w->slab_id, gate_w->sc_off);
    const uint8_t  *u_qs = roar_slab_ptr(slab_va, n_slabs, up_w->slab_id, up_w->qs_off);
    const uint16_t *u_sc = (const uint16_t *)roar_slab_ptr(slab_va, n_slabs, up_w->slab_id, up_w->sc_off);
    const uint8_t  *d_qs = roar_slab_ptr(slab_va, n_slabs, down_w->slab_id, down_w->qs_off);
    const uint16_t *d_sc = (const uint16_t *)roar_slab_ptr(slab_va, n_slabs, down_w->slab_id, down_w->sc_off);

    uint8_t *bias_f16  = pool;
    uint8_t *bias_base = pool + ROAR_I8_BIAS_OFF;
    uint8_t *arena     = pool + ROAR_I8_HEADER_BYTES;
    uint32_t avail     = VTCM_HMX_POOL_BYTES - ROAR_I8_HEADER_BYTES;

    uint32_t nk_in       = (d_model + 31u) >> 5;
    uint32_t slot_up_wgt = (nk_in * ROAR_I8_WGT64_BYTES + 4095u) & ~4095u;

    /* Choose largest batch chunk cb (160, 128, 96, 64, 32) where:
     *   mid_buf + act_gu + >= 2 Gate+Up slots fit AND down_proj fits in work arena. */
    uint32_t chosen_b = 0u, n_slots_gu = 0u;
    for (uint32_t cb = ROAR_I8_MAX_BATCH; cb >= 32u; cb -= 32u) {
        uint32_t nm = cb >> 5;
        uint32_t mid_b = (cb * d_ff * 4u + 4095u) & ~4095u;
        if (mid_b >= avail) continue;
        uint32_t work_avail = avail - mid_b;
        uint32_t act_sub_b  = nm * ROAR_I8_KSUB_TILES * ROAR_I8_TILE_BYTES;
        uint32_t act_gu_b   = (n_ksub_in * act_sub_b + 4095u) & ~4095u;
        uint32_t out_ks_b   = nm * 4u * ROAR_I8_TILE_BYTES;
        uint32_t slot_out_b = (n_ksub_in * out_ks_b + 4095u) & ~4095u;
        uint32_t slot_gu_b  = 2u * slot_up_wgt + 2u * slot_out_b;
        uint32_t dn_slots   = 0u;
        if (act_gu_b + 2u * slot_gu_b <= work_avail &&
            roar_i8_plan_kpass(nm, d_ff, work_avail, &dn_slots) != 0u) {
            chosen_b = cb;
            n_slots_gu = (work_avail - act_gu_b) / slot_gu_b;
            if (n_slots_gu > ROAR_I8_MAX_SLOTS) n_slots_gu = ROAR_I8_MAX_SLOTS;
            break;
        }
    }
    if (chosen_b == 0u || n_slots_gu == 0u) return 0;

    roar_i8_init_bias(bias_base);
    int udma_ready = (use_udma != 0) && roar_udma_is_ready();
    int gu_quad_udma = udma_ready &&
        (roar_i8_udma_quad_bytes(64u, gate_w->row_stride, gate_w->sc_stride,
                                 up_w->row_stride, up_w->sc_stride) <= ROAR_UDMA_SLOT_BYTES);
    uint32_t n_pairs_ff = (d_ff + 63u) >> 6;

    for (uint32_t b0 = 0u; b0 < batch; b0 += chosen_b) {
        uint32_t m_valid = batch - b0;
        if (m_valid > chosen_b) m_valid = chosen_b;
        uint32_t m_pad = (m_valid + 31u) & ~31u;
        uint32_t nm = m_pad >> 5;

        uint32_t mid_b      = (chosen_b * d_ff * 4u + 4095u) & ~4095u;
        float   *mid_buf    = (float *)(void *)arena;
        uint8_t *work_base  = arena + mid_b;
        uint32_t work_avail = avail - mid_b;

        uint32_t act_sub_stride = nm * ROAR_I8_KSUB_TILES * ROAR_I8_TILE_BYTES;
        uint32_t out_ks_stride  = nm * 4u * ROAR_I8_TILE_BYTES;
        uint32_t act_gu_b       = (n_ksub_in * act_sub_stride + 4095u) & ~4095u;
        uint32_t slot_out_b     = (n_ksub_in * out_ks_stride + 4095u) & ~4095u;
        uint32_t slot_gu_b      = 2u * slot_up_wgt + 2u * slot_out_b;
        uint32_t cur_slots_gu   = (work_avail - act_gu_b) / slot_gu_b;
        if (cur_slots_gu > ROAR_I8_MAX_SLOTS) cur_slots_gu = ROAR_I8_MAX_SLOTS;

        uint8_t *act_all   = work_base;
        uint8_t *ring_base = work_base + act_gu_b;

        const float *xb = x + (size_t)b0 * d_model;
        float *yb = y + (size_t)b0 * d_out;

        /* 1. Parallel HVX pack X once across all K_sub into act_all */
        roar_i8_pack_act_ksub_par(xb, m_valid, nm, d_model, 0u, d_model, n_ksub_in, act_all, act_sub_stride);

        /* 2. Fused Gate + Up async W8A8 HMX ring -> ONE single FP32 mid_buf in VTCM */
        roar_i8_ring_t *gr = &g_i8_ring;
        gr->n_pairs         = n_pairs_ff;
        gr->n_slots         = cur_slots_gu;
        gr->m_valid         = m_valid;
        gr->nm              = nm;
        gr->rows            = d_ff;
        gr->cols            = d_model;
        gr->k0_pass         = 0u;
        gr->k_pass          = d_model;
        gr->n_ksub          = n_ksub_in;
        gr->act_sub_stride  = act_sub_stride;
        gr->slot_stride     = slot_gu_b;
        gr->slot_out_off    = 2u * slot_up_wgt;
        gr->slot_up_wgt_off = slot_up_wgt;
        gr->slot_up_out_off = 2u * slot_up_wgt + slot_out_b;
        gr->out_ks_stride   = out_ks_stride;
        gr->accumulate      = 0;
        gr->bias_active     = 0;
        gr->is_swiglu_gu    = 1;
        gr->can_udma_1d     = 0;
        gr->can_udma_quad   = gu_quad_udma;
        gr->qs0             = g_qs;
        gr->sc0             = g_sc;
        gr->rs0             = gate_w->row_stride;
        gr->ss0             = gate_w->sc_stride;
        gr->bias0           = gate_b;
        gr->qs1             = u_qs;
        gr->sc1             = u_sc;
        gr->rs1             = up_w->row_stride;
        gr->ss1             = up_w->sc_stride;
        gr->bias1           = up_b;
        gr->act_all         = act_all;
        gr->ring_base       = ring_base;
        gr->bias_base       = bias_base;
        gr->dst_f32         = mid_buf;
        roar_i8_ring_init_and_run(gr);

        /* 3. Outlier check on mid_buf (Cohere 2B Layer 45 down_proj!):
         *    If outlier detected, run down_proj on our FAST 4-thread parallel HVX+UDMA FP16 ring! */
        if (!force_w8a8 && !roar_i8_rows_safe_for_w8a8(mid_buf, m_valid, d_ff)) {
            roar_i8_fb_down_f16_inplace(
                bias_f16, work_base, work_avail,
                mid_buf, m_valid, m_pad,
                d_qs, d_sc, d_out, d_ff, down_w->row_stride, down_w->sc_stride, down_b, yb,
                udma_ready);
            continue;
        }

        /* 4. Down projection via single-pass 1D-UDMA async W8A8 HMX ring -> DDR y */
        roar_i8_run_gemm_in_arena(
            bias_base, work_base, work_avail,
            d_qs, d_sc, d_out, d_ff, down_w->row_stride, down_w->sc_stride,
            mid_buf, m_valid, nm, down_b, yb, udma_ready);
    }
    return 1;
}

#endif /* ROAR_DSP_HMX_I8_INC */
