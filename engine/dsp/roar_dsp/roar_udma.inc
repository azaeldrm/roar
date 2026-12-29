/* SPDX-License-Identifier: MIT
 * Hexagon hardware UDMA (1D + 2D) driver using the universal 16-bit type-1 2D
 * descriptor layout (hexagon_udma_descriptor_type1_t on v73/v75/v79), DDR
 * descriptor storage, src_bypass=1, and bounded polling wait.
 *
 * Hardware invariants (S24 Ultra verified):
 *  - Descriptors ALWAYS reside in DDR (g_udma_desc_ddr), NEVER VTCM!
 *  - Publish descriptors with dccleaninva + syncht before Q6_dmstart_A.
 *  - NEVER call blocking Q6_R_dmwait — use roar_udma_wait_bounded() (dmpoll + dmpause).
 */
#ifndef ROAR_DSP_UDMA_INC
#define ROAR_DSP_UDMA_INC

#define ROAR_UDMA_CTRL_SRC_BYPASS (1u << 29)
#define ROAR_UDMA_CTRL_DONE       (1u << 31)
#define ROAR_UDMA_DEFAULT_TIMEOUT 19200000u /* 1s at 19.2 MHz */

/* 16-byte 1D descriptor (type 0) */
typedef struct __attribute__((aligned(16))) {
    uint32_t next;
    uint32_t size:24;
    uint32_t desc_size:2;
    uint32_t dst_comp:1;
    uint32_t src_comp:1;
    uint32_t dst_bypass:1;
    uint32_t src_bypass:1;
    uint32_t order:1;
    uint32_t done:1;
    uint32_t src;
    uint32_t dst;
} roar_udma_desc_1d_t;
_Static_assert(sizeof(roar_udma_desc_1d_t) == 16u, "roar_udma_desc_1d_t size");

/* 32-byte 2D descriptor (type 1): always 16-bit layout (hexagon_udma_descriptor_type1_t) on v73/v75/v79 */
#define ROAR_UDMA_2D_IS_16BIT 1
#define ROAR_UDMA_MAX_2D_ROW  0xFFFFu
#define ROAR_UDMA_MAX_2D_STR  0xFFFFu
typedef struct __attribute__((aligned(32))) {
    uint32_t next;
    uint32_t reserved0:24;
    uint32_t desc_size:2;
    uint32_t dst_comp:1;
    uint32_t src_comp:1;
    uint32_t dst_bypass:1;
    uint32_t src_bypass:1;
    uint32_t order:1;
    uint32_t done:1;
    uint32_t src;
    uint32_t dst;
    uint32_t desc_type:8;
    uint32_t reserved1:24;
    uint32_t row_size:16;
    uint32_t nrows:16;
    uint32_t src_stride:16;
    uint32_t dst_stride:16;
    uint32_t src_offset:16;
    uint32_t dst_offset:16;
} roar_udma_desc_2d_t;
_Static_assert(sizeof(roar_udma_desc_2d_t) == 32u, "roar_udma_desc_2d_t size");

typedef struct __attribute__((aligned(64))) {
    roar_udma_desc_2d_t d2[2][2]; /* 128 B: 2 ping-pong banks x 2 chainable 2D descs */
    roar_udma_desc_1d_t d1[2][4]; /* 128 B: 2 ping-pong banks x 4 chainable 1D descs */
} roar_udma_desc_slot_t;
_Static_assert((sizeof(roar_udma_desc_slot_t) % 64u) == 0u, "roar_udma_desc_slot_t 64B aligned");

/* Descriptors MUST live in DDR — NEVER VTCM! */
static roar_udma_desc_slot_t g_udma_desc_ddr[ROAR_MAX_WORKERS] __attribute__((aligned(64), unused));

static inline void roar_udma_fill_1d(
    roar_udma_desc_1d_t *d,
    uint32_t src,
    uint32_t dst,
    uint32_t n_bytes,
    uint32_t src_bypass,
    uint32_t next_addr) {
    roar_memset_zero(d, sizeof(*d));
    d->next       = next_addr;
    d->size       = n_bytes & 0x00FFFFFFu;
    d->desc_size  = 0u; /* type 0 = 1D */
    d->src_bypass = src_bypass ? 1u : 0u;
    d->src        = src;
    d->dst        = dst;
}

static inline void roar_udma_fill_2d(
    roar_udma_desc_2d_t *d,
    uint32_t src,
    uint32_t dst,
    uint32_t row_size,
    uint32_t nrows,
    uint32_t src_stride,
    uint32_t dst_stride,
    uint32_t src_bypass,
    uint32_t next_addr) {
    roar_memset_zero(d, sizeof(*d));
    d->next       = next_addr;
    d->desc_size  = 1u; /* type 1 = 2D */
    d->desc_type  = 0u;
    d->src_bypass = src_bypass ? 1u : 0u;
    d->src        = src;
    d->dst        = dst;
    d->row_size   = row_size & 0xFFFFu;
    d->nrows      = nrows & 0xFFFFu;
    d->src_stride = src_stride & 0xFFFFu;
    d->dst_stride = dst_stride & 0xFFFFu;
}

#ifdef __hexagon__
#include <hexagon_protos.h>

static inline void roar_udma_clean_desc(const void *desc, uint32_t bytes) {
    uintptr_t p = ((uintptr_t)desc) & ~(uintptr_t)31u;
    uintptr_t end = (uintptr_t)desc + (uintptr_t)bytes;
    while (p < end) {
        __asm__ volatile("dccleaninva(%0)" :: "r"(p) : "memory");
        p += 32u;
    }
    __asm__ volatile("syncht" ::: "memory");
}

static inline int32_t roar_udma_wait_bounded(uint64_t timeout_ticks, uint32_t *status_out) {
    uint64_t t0 = roar_qtimer_now();
    for (;;) {
        uint32_t st = (uint32_t)Q6_R_dmpoll();
        uint32_t dstate = st & 3u;
        if (dstate == 0u) {
            if (status_out) *status_out = 0u;
            return 0;
        }
        if (dstate >= 2u) {
            if (status_out) *status_out = st;
            return -2;
        }
        if ((roar_qtimer_now() - t0) > timeout_ticks) {
            uint32_t pst = (uint32_t)Q6_R_dmpause();
            if (status_out) *status_out = pst ? pst : st;
            return -1;
        }
        __asm__ volatile("pause(#8)" ::: "memory");
    }
}

static inline void roar_udma_kick_desc(void *desc, uint32_t desc_bytes) {
    roar_udma_clean_desc(desc, desc_bytes);
    Q6_dmstart_A((void *)desc);
}

static inline int32_t roar_udma_start_1d_bank(uint32_t tid, uint32_t bank, const void *src, void *dst, uint32_t n_bytes) {
    if (n_bytes == 0u || n_bytes > 0x00FFFFFFu) return -2;
    roar_udma_desc_1d_t *d = &g_udma_desc_ddr[tid].d1[bank & 1u][0];
    uint32_t bypass = (g_ctx.udma_mode == 1u) ? 1u : 0u;
    roar_udma_fill_1d(d, (uint32_t)(uintptr_t)src, (uint32_t)(uintptr_t)dst, n_bytes, bypass, 0u);
    roar_udma_kick_desc(d, sizeof(*d));
    return 0;
}

static inline int32_t roar_udma_start_1d(uint32_t tid, const void *src, void *dst, uint32_t n_bytes) {
    return roar_udma_start_1d_bank(tid, 0u, src, dst, n_bytes);
}

static inline int32_t roar_udma_start_1d_pair_bank(
    uint32_t tid,
    uint32_t bank,
    const void *src0, void *dst0, uint32_t bytes0,
    const void *src1, void *dst1, uint32_t bytes1) {
    if (bytes0 == 0u || bytes0 > 0x00FFFFFFu || bytes1 > 0x00FFFFFFu) return -2;
    roar_udma_desc_1d_t *d0 = &g_udma_desc_ddr[tid].d1[bank & 1u][0];
    roar_udma_desc_1d_t *d1 = &g_udma_desc_ddr[tid].d1[bank & 1u][1];
    uint32_t bypass = (g_ctx.udma_mode == 1u) ? 1u : 0u;
    uint32_t next0 = (bytes1 > 0u) ? (uint32_t)(uintptr_t)d1 : 0u;
    roar_udma_fill_1d(d0, (uint32_t)(uintptr_t)src0, (uint32_t)(uintptr_t)dst0, bytes0, bypass, next0);
    if (bytes1 > 0u) {
        roar_udma_fill_1d(d1, (uint32_t)(uintptr_t)src1, (uint32_t)(uintptr_t)dst1, bytes1, bypass, 0u);
    }
    roar_udma_kick_desc(d0, (bytes1 > 0u) ? (uint32_t)(2u * sizeof(*d0)) : (uint32_t)sizeof(*d0));
    return 0;
}

static inline int32_t roar_udma_start_1d_pair(
    uint32_t tid,
    const void *src0, void *dst0, uint32_t bytes0,
    const void *src1, void *dst1, uint32_t bytes1) {
    return roar_udma_start_1d_pair_bank(tid, 0u, src0, dst0, bytes0, src1, dst1, bytes1);
}

static inline int32_t roar_udma_start_1d_quad_bank(
    uint32_t tid,
    uint32_t bank,
    const void *src0, void *dst0, uint32_t bytes0,
    const void *src1, void *dst1, uint32_t bytes1,
    const void *src2, void *dst2, uint32_t bytes2,
    const void *src3, void *dst3, uint32_t bytes3) {
    if (bytes0 == 0u || bytes1 == 0u || bytes2 == 0u || bytes3 == 0u) return -2;
    if ((bytes0 | bytes1 | bytes2 | bytes3) > 0x00FFFFFFu) return -2;
    roar_udma_desc_1d_t *d = g_udma_desc_ddr[tid].d1[bank & 1u];
    uint32_t bypass = (g_ctx.udma_mode == 1u) ? 1u : 0u;
    roar_udma_fill_1d(&d[0], (uint32_t)(uintptr_t)src0, (uint32_t)(uintptr_t)dst0, bytes0, bypass, (uint32_t)(uintptr_t)&d[1]);
    roar_udma_fill_1d(&d[1], (uint32_t)(uintptr_t)src1, (uint32_t)(uintptr_t)dst1, bytes1, bypass, (uint32_t)(uintptr_t)&d[2]);
    roar_udma_fill_1d(&d[2], (uint32_t)(uintptr_t)src2, (uint32_t)(uintptr_t)dst2, bytes2, bypass, (uint32_t)(uintptr_t)&d[3]);
    roar_udma_fill_1d(&d[3], (uint32_t)(uintptr_t)src3, (uint32_t)(uintptr_t)dst3, bytes3, bypass, 0u);
    roar_udma_kick_desc(&d[0], (uint32_t)(4u * sizeof(d[0])));
    return 0;
}

static inline int32_t roar_udma_start_2d_pair_bank(
    uint32_t tid,
    uint32_t bank,
    const void *src0, void *dst0, uint32_t row0, uint32_t n0, uint32_t sstr0, uint32_t dstr0,
    const void *src1, void *dst1, uint32_t row1, uint32_t n1, uint32_t sstr1, uint32_t dstr1) {
    if (row0 > ROAR_UDMA_MAX_2D_ROW || sstr0 > ROAR_UDMA_MAX_2D_STR || dstr0 > ROAR_UDMA_MAX_2D_STR) return -2;
    if (n1 > 0u && (row1 > ROAR_UDMA_MAX_2D_ROW || sstr1 > ROAR_UDMA_MAX_2D_STR || dstr1 > ROAR_UDMA_MAX_2D_STR)) return -2;
    roar_udma_desc_2d_t *d0 = &g_udma_desc_ddr[tid].d2[bank & 1u][0];
    roar_udma_desc_2d_t *d1 = &g_udma_desc_ddr[tid].d2[bank & 1u][1];
    uint32_t bypass = (g_ctx.udma_mode == 1u) ? 1u : 0u;
    uint32_t next0 = (n1 > 0u) ? (uint32_t)(uintptr_t)d1 : 0u;
    roar_udma_fill_2d(d0, (uint32_t)(uintptr_t)src0, (uint32_t)(uintptr_t)dst0,
                      row0, n0, sstr0, dstr0, bypass, next0);
    if (n1 > 0u) {
        roar_udma_fill_2d(d1, (uint32_t)(uintptr_t)src1, (uint32_t)(uintptr_t)dst1,
                          row1, n1, sstr1, dstr1, bypass, 0u);
    }
    roar_udma_kick_desc(d0, n1 > 0u ? (uint32_t)(2u * sizeof(*d0)) : (uint32_t)sizeof(*d0));
    return 0;
}

static inline int32_t roar_udma_start_2d_pair(
    uint32_t tid,
    const void *src0, void *dst0, uint32_t row0, uint32_t n0, uint32_t sstr0, uint32_t dstr0,
    const void *src1, void *dst1, uint32_t row1, uint32_t n1, uint32_t sstr1, uint32_t dstr1) {
    return roar_udma_start_2d_pair_bank(tid, 0u, src0, dst0, row0, n0, sstr0, dstr0,
                                        src1, dst1, row1, n1, sstr1, dstr1);
}

#elif defined(ROAR_HOST_UDMA_EMU)

/* Host emulation of 1D/2D descriptor DMA via memcpy */
static inline int32_t roar_udma_wait_bounded(uint64_t timeout_ticks, uint32_t *status_out) {
    (void)timeout_ticks;
    if (status_out) *status_out = 0u;
    return 0;
}

static inline int32_t roar_udma_start_1d_bank(uint32_t tid, uint32_t bank, const void *src, void *dst, uint32_t n_bytes) {
    (void)tid; (void)bank;
    if (n_bytes == 0u || n_bytes > 0x00FFFFFFu) return -2;
    memcpy(dst, src, n_bytes);
    return 0;
}

static inline int32_t roar_udma_start_1d(uint32_t tid, const void *src, void *dst, uint32_t n_bytes) {
    return roar_udma_start_1d_bank(tid, 0u, src, dst, n_bytes);
}

static inline int32_t roar_udma_start_1d_pair_bank(
    uint32_t tid,
    uint32_t bank,
    const void *src0, void *dst0, uint32_t bytes0,
    const void *src1, void *dst1, uint32_t bytes1) {
    (void)tid; (void)bank;
    if (bytes0 == 0u || bytes0 > 0x00FFFFFFu || bytes1 > 0x00FFFFFFu) return -2;
    memcpy(dst0, src0, bytes0);
    if (bytes1 > 0u) memcpy(dst1, src1, bytes1);
    return 0;
}

static inline int32_t roar_udma_start_1d_pair(
    uint32_t tid,
    const void *src0, void *dst0, uint32_t bytes0,
    const void *src1, void *dst1, uint32_t bytes1) {
    return roar_udma_start_1d_pair_bank(tid, 0u, src0, dst0, bytes0, src1, dst1, bytes1);
}

static inline int32_t roar_udma_start_1d_quad_bank(
    uint32_t tid,
    uint32_t bank,
    const void *src0, void *dst0, uint32_t bytes0,
    const void *src1, void *dst1, uint32_t bytes1,
    const void *src2, void *dst2, uint32_t bytes2,
    const void *src3, void *dst3, uint32_t bytes3) {
    (void)tid; (void)bank;
    if (bytes0 == 0u || bytes1 == 0u || bytes2 == 0u || bytes3 == 0u) return -2;
    memcpy(dst0, src0, bytes0);
    memcpy(dst1, src1, bytes1);
    memcpy(dst2, src2, bytes2);
    memcpy(dst3, src3, bytes3);
    return 0;
}

static inline int32_t roar_udma_start_2d_pair_bank(
    uint32_t tid,
    uint32_t bank,
    const void *src0, void *dst0, uint32_t row0, uint32_t n0, uint32_t sstr0, uint32_t dstr0,
    const void *src1, void *dst1, uint32_t row1, uint32_t n1, uint32_t sstr1, uint32_t dstr1) {
    (void)tid; (void)bank;
    const uint8_t *s0 = (const uint8_t *)src0;
    uint8_t *o0 = (uint8_t *)dst0;
    for (uint32_t i = 0u; i < n0; i++) {
        memcpy(o0 + (size_t)i * dstr0, s0 + (size_t)i * sstr0, row0);
    }
    if (n1 > 0u) {
        const uint8_t *s1 = (const uint8_t *)src1;
        uint8_t *o1 = (uint8_t *)dst1;
        for (uint32_t i = 0u; i < n1; i++) {
            memcpy(o1 + (size_t)i * dstr1, s1 + (size_t)i * sstr1, row1);
        }
    }
    return 0;
}

static inline int32_t roar_udma_start_2d_pair(
    uint32_t tid,
    const void *src0, void *dst0, uint32_t row0, uint32_t n0, uint32_t sstr0, uint32_t dstr0,
    const void *src1, void *dst1, uint32_t row1, uint32_t n1, uint32_t sstr1, uint32_t dstr1) {
    return roar_udma_start_2d_pair_bank(tid, 0u, src0, dst0, row0, n0, sstr0, dstr0,
                                        src1, dst1, row1, n1, sstr1, dstr1);
}

#else

static inline int32_t roar_udma_wait_bounded(uint64_t timeout_ticks, uint32_t *status_out) {
    (void)timeout_ticks;
    if (status_out) *status_out = 0u;
    return -1;
}
static inline int32_t roar_udma_start_1d_bank(uint32_t tid, uint32_t bank, const void *src, void *dst, uint32_t n_bytes) {
    (void)tid; (void)bank; (void)src; (void)dst; (void)n_bytes;
    return -1;
}
static inline int32_t roar_udma_start_1d(uint32_t tid, const void *src, void *dst, uint32_t n_bytes) {
    (void)tid; (void)src; (void)dst; (void)n_bytes;
    return -1;
}
static inline int32_t roar_udma_start_1d_pair_bank(
    uint32_t tid, uint32_t bank,
    const void *src0, void *dst0, uint32_t bytes0,
    const void *src1, void *dst1, uint32_t bytes1) {
    (void)tid; (void)bank; (void)src0; (void)dst0; (void)bytes0; (void)src1; (void)dst1; (void)bytes1;
    return -1;
}
static inline int32_t roar_udma_start_1d_pair(
    uint32_t tid,
    const void *src0, void *dst0, uint32_t bytes0,
    const void *src1, void *dst1, uint32_t bytes1) {
    (void)tid; (void)src0; (void)dst0; (void)bytes0; (void)src1; (void)dst1; (void)bytes1;
    return -1;
}
static inline int32_t roar_udma_start_1d_quad_bank(
    uint32_t tid, uint32_t bank,
    const void *src0, void *dst0, uint32_t bytes0,
    const void *src1, void *dst1, uint32_t bytes1,
    const void *src2, void *dst2, uint32_t bytes2,
    const void *src3, void *dst3, uint32_t bytes3) {
    (void)tid; (void)bank; (void)src0; (void)dst0; (void)bytes0; (void)src1; (void)dst1; (void)bytes1;
    (void)src2; (void)dst2; (void)bytes2; (void)src3; (void)dst3; (void)bytes3;
    return -1;
}
static inline int32_t roar_udma_start_2d_pair_bank(
    uint32_t tid, uint32_t bank,
    const void *src0, void *dst0, uint32_t row0, uint32_t n0, uint32_t sstr0, uint32_t dstr0,
    const void *src1, void *dst1, uint32_t row1, uint32_t n1, uint32_t sstr1, uint32_t dstr1) {
    (void)tid; (void)bank; (void)src0; (void)dst0; (void)row0; (void)n0; (void)sstr0; (void)dstr0;
    (void)src1; (void)dst1; (void)row1; (void)n1; (void)sstr1; (void)dstr1;
    return -1;
}
static inline int32_t roar_udma_start_2d_pair(
    uint32_t tid,
    const void *src0, void *dst0, uint32_t row0, uint32_t n0, uint32_t sstr0, uint32_t dstr0,
    const void *src1, void *dst1, uint32_t row1, uint32_t n1, uint32_t sstr1, uint32_t dstr1) {
    (void)tid; (void)src0; (void)dst0; (void)row0; (void)n0; (void)sstr0; (void)dstr0;
    (void)src1; (void)dst1; (void)row1; (void)n1; (void)sstr1; (void)dstr1;
    return -1;
}

#endif

/* End-to-end UDMA health check: copies DDR -> VTCM -> DDR in <= 128 KiB chunks. */
static int32_t roar_udma_copy_test(const void *src_ddr, void *dst_ddr, uint32_t n_bytes) {
    if (!src_ddr || !dst_ddr || n_bytes == 0u) return -1;
    uint8_t *vtcm_buf = roar_udma_slot_ptr(0u, 0u);
    if (!vtcm_buf) return -2;

#ifdef __hexagon__
    roar_udma_clean_desc(src_ddr, n_bytes);
    roar_udma_clean_desc(dst_ddr, n_bytes);
#endif

    const uint8_t *s = (const uint8_t *)src_ddr;
    uint8_t *d = (uint8_t *)dst_ddr;
    uint32_t off = 0u;
    while (off < n_bytes) {
        uint32_t chunk = n_bytes - off;
        if (chunk > ROAR_UDMA_SLOT_BYTES) chunk = ROAR_UDMA_SLOT_BYTES;
        uint32_t st = 0u;

        int32_t rc = roar_udma_start_1d(0u, s + off, vtcm_buf, chunk);
        if (rc != 0) return rc;
        rc = roar_udma_wait_bounded(ROAR_UDMA_DEFAULT_TIMEOUT, &st);
        if (rc != 0) return -10;

        rc = roar_udma_start_1d(0u, vtcm_buf, d + off, chunk);
        if (rc != 0) return rc;
        rc = roar_udma_wait_bounded(ROAR_UDMA_DEFAULT_TIMEOUT, &st);
        if (rc != 0) return -11;

        off += chunk;
    }
#ifdef __hexagon__
    roar_udma_clean_desc(dst_ddr, n_bytes);
#endif
    return 0;
}

#endif /* ROAR_DSP_UDMA_INC */
