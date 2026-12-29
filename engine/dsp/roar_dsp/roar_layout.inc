/* SPDX-License-Identifier: MIT
 * Exact 8 MiB VTCM static layout and DDR global context for Roar Hexagon DSP.
 * All offsets are 128 B-aligned; VTCM_HMX_POOL is 2,048 B-aligned.
 * Scalar-read structs (g_ctx, descriptors, per-row scale tables) live in DDR,
 * NEVER in VTCM (scalar memw from VTCM stalls ~4x on Hexagon).
 */
#ifndef ROAR_DSP_LAYOUT_INC
#define ROAR_DSP_LAYOUT_INC

#define ROAR_MAX_WORKERS        4u
#define ROAR_MAX_WORKERS_V79    8u
#define ROAR_UDMA_SLOT_BYTES    (256u * 1024u)
#define ROAR_UDMA_SLOTS_PER_THR 2u
#define ROAR_UDMA_MIN_GEMV_ELEMS (512u * 1024u)
#define ROAR_ACT_BATCH_MAX_ROWS 16u
#define ROAR_ACT_BATCH_ROW_BYTES (32u * 1024u) /* up to 32768 int8 cols */
#define ROAR_MAX_Q8_GROUPS      1024u          /* cols up to 32768 */

/* 8 MiB VTCM static map (total = 8,192 KiB exact) */
#define VTCM_F16_LUT_OFF    0u
#define VTCM_F16_LUT_BYTES  (256u * 1024u)     /* 65,536 * sizeof(float) */

#define VTCM_THR_OUT_OFF    (256u * 1024u)
#define VTCM_THR_OUT_BYTES  (8u * 128u)        /* 1 KiB (future-proof for 8 threads) */

#define VTCM_ACT_BATCH_OFF  (260u * 1024u)
#define VTCM_ACT_BATCH_BYTES (516u * 1024u)    /* 516 KiB: batched HVX Q8 act rows */

#define VTCM_UDMA_BUF_OFF   (784u * 1024u)
#define VTCM_UDMA_BUF_BYTES (ROAR_MAX_WORKERS * ROAR_UDMA_SLOTS_PER_THR * ROAR_UDMA_SLOT_BYTES) /* 2,048 KiB */

/* Page 1 (4 MiB .. 8 MiB): single contiguous 4 MiB TLB page so neither HVX vscatter
 * nor HMX 64 KiB mxmem:deep packets can ever straddle a 4 MiB VTCM page boundary! */
#define VTCM_HMX_POOL_OFF   (4096u * 1024u)
#define VTCM_HMX_POOL_BYTES (4096u * 1024u)    /* 4.00 MiB (4,194,304 B) */

#define VTCM_TOTAL_BYTES    (8192u * 1024u)    /* 8,388,608 B exact */

_Static_assert((VTCM_F16_LUT_OFF % 128u) == 0u, "VTCM_F16_LUT 128B align");
_Static_assert((VTCM_THR_OUT_OFF % 128u) == 0u, "VTCM_THR_OUT 128B align");
_Static_assert((VTCM_ACT_BATCH_OFF % 128u) == 0u, "VTCM_ACT_BATCH 128B align");
_Static_assert((VTCM_UDMA_BUF_OFF % 128u) == 0u, "VTCM_UDMA_BUF 128B align");
_Static_assert((VTCM_HMX_POOL_OFF % 4096u) == 0u, "VTCM_HMX_POOL 4096B align");
_Static_assert(VTCM_F16_LUT_OFF + VTCM_F16_LUT_BYTES <= VTCM_THR_OUT_OFF, "LUT overlap");
_Static_assert(VTCM_THR_OUT_OFF + VTCM_THR_OUT_BYTES <= VTCM_ACT_BATCH_OFF, "THR_OUT overlap");
_Static_assert(VTCM_ACT_BATCH_OFF + VTCM_ACT_BATCH_BYTES <= VTCM_UDMA_BUF_OFF, "ACT_BATCH overlap");
_Static_assert(VTCM_UDMA_BUF_OFF + VTCM_UDMA_BUF_BYTES <= VTCM_HMX_POOL_OFF, "UDMA_BUF overlap");
_Static_assert(VTCM_HMX_POOL_OFF + VTCM_HMX_POOL_BYTES == VTCM_TOTAL_BYTES, "HMX_POOL total");
_Static_assert(VTCM_UDMA_BUF_BYTES == 2048u * 1024u, "UDMA_BUF size == 2 MiB");
_Static_assert(VTCM_HMX_POOL_BYTES == 4096u * 1024u, "HMX_POOL size == 4096 KiB");

/* DDR global runtime state (never in VTCM). */
typedef struct {
    uint8_t *vtcm_base;
    uint32_t vtcm_bytes;
    uint32_t compute_res_ctx;
    uint32_t n_threads;
    uint32_t pwr_mask;
    uint32_t udma_mode;      /* 0=off, 1=src_bypass(default), 2=allocating */
    int      udma_ok;
    int32_t  udma_rc;
    int      hmx_ok;
    int      hmx_attn_ok;
    uint32_t hmx_step;
    int32_t  hmx_rc;
    int      hmx_locked;
    int      hvx_master_locked;
    int      initialized;
    uint64_t last_hvx_end;
} roar_dsp_ctx_t;

static roar_dsp_ctx_t g_ctx;

/* DDR per-row FP32 activation scale scratch for Q8 HVX GEMV/GEMM (scalar reads stay in DDR!). */
static float g_act_sc_ddr[ROAR_ACT_BATCH_MAX_ROWS][ROAR_MAX_Q8_GROUPS] __attribute__((aligned(64)));

static inline uint8_t *roar_vtcm_ptr(uint32_t off) {
    return g_ctx.vtcm_base ? (g_ctx.vtcm_base + off) : NULL;
}

static inline uint32_t roar_vtcm_bytes(void) {
    return g_ctx.vtcm_bytes;
}

static inline const float *roar_f16_lut(void) {
    return (const float *)(const void *)roar_vtcm_ptr(VTCM_F16_LUT_OFF);
}

static inline uint8_t *roar_udma_slot_ptr(uint32_t tid, uint32_t slot) {
    return roar_vtcm_ptr(VTCM_UDMA_BUF_OFF +
                         (tid * ROAR_UDMA_SLOTS_PER_THR + (slot & 1u)) * ROAR_UDMA_SLOT_BYTES);
}

static inline int roar_hmx_is_ready(void) {
#ifdef __hexagon__
    return (g_ctx.hmx_ok != 0) && (g_ctx.hmx_locked != 0);
#else
    return g_ctx.hmx_ok != 0;
#endif
}

static inline int roar_hmx_attn_enabled(void) {
    return (g_ctx.hmx_ok != 0) && (g_ctx.hmx_attn_ok != 0);
}

static inline int roar_udma_is_ready(void) {
    return (g_ctx.udma_ok != 0) && (g_ctx.udma_mode != 0u);
}

#endif /* ROAR_DSP_LAYOUT_INC */
