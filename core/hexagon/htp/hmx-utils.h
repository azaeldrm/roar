/* SPDX-License-Identifier: MIT
 *
 * Clean-room Hexagon Matrix eXtension (HMX) helpers and instruction macros
 * for ggml-hexagon HTP kernels.
 *
 * Sources:
 *  - Qualcomm Hexagon V81 HMX Programmer's Reference Manual (80-N2040-62 Rev. AA)
 *  - Google XNNPACK HMX microkernel templates (BSD-3-Clause, xnn-f16-hmx.c.in, xnn-qs8-hmx.c.in)
 *  - Upstream LLVM Hexagon headers (Apache-2.0, hmx_hexagon_protos.h, hvx_hexagon_protos.h)
 *  - Call-site contracts in ggml/src/ggml-hexagon/htp/
 */
#ifndef HMX_UTILS_H
#define HMX_UTILS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __HEXAGON_ARCH__
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <hmx_hexagon_protos.h>
#endif

/* ---- FP16 tile geometry (HMX PRM 80-N2040-62 Sec 2.2.1 & 2.2.2) ----
 * An FP16 activation crouton or weight tile is 32 x 32 IEEE-754 half-precision
 * elements = 1024 elements = 2048 bytes (16 HVX 128B vectors).
 */
#ifndef HMX_FP16_TILE_N_ROWS
#define HMX_FP16_TILE_N_ROWS 32
#endif
#ifndef HMX_FP16_TILE_N_COLS
#define HMX_FP16_TILE_N_COLS 32
#endif
#ifndef HMX_FP16_TILE_N_ELMS
#define HMX_FP16_TILE_N_ELMS 1024
#endif
#ifndef HMX_FP16_TILE_SIZE
#define HMX_FP16_TILE_SIZE 2048
#endif

/* ---- HMX inline-assembly string macros (LLVM hmx_hexagon_protos.h, HMX PRM, XNNPACK) ----
 * Call sites concatenate these inside asm volatile(...) blocks; each expands to
 * one complete Hexagon packet terminated by a newline.
 */

/* HMX PRM Sec 2.3.1 / LLVM Q6_bias_mxmem2_A: load 256B bias set from 256B-aligned VTCM addr. */
#define HMX_SET_BIAS(addr) "{ bias = mxmem2(" addr ") }\n"

/* HMX PRM Sec 2.5 / LLVM Q6_mxclracc_hf: clear FP16 accumulator pair. */
#define HMX_CLRACC_F16() "{ mxclracc.hf }\n"

/* XNNPACK xnn-qs8-hmx.c.in / LLVM Q6_mxclracc: clear integer accumulator pair. */
#define HMX_CLRACC_INT() "{ mxclracc }\n"

/* HMX PRM Sec 2.2.1, 2.2.2 / LLVM Q6_activation_hf_mxmem_RR + Q6_weight_hf_mxmem_RR:
 * single-crouton FP16 multiply-accumulate. range = 2047 (0x7FF) encodes dC=0, SM=0b11111,
 * in_stop=31 for activation Rt and dW=2047 for weight Rt.
 */
#define HMX_LOAD_MPY_F16(act, wgt, range) \
    "{ activation.hf = mxmem(" act ", " range ")\n" \
    "  weight.hf = mxmem(" wgt ", " range ") }\n"

/* HMX PRM Sec 4.2.1 / LLVM Q6_activation_hf_mxmem_RR_deep + Q6_weight_hf_mxmem_RR:
 * multi-crouton FP16 multiply-accumulate (1..32 tiles). range = 2048*n - 1 encodes
 * dC=(n-1) at bits [31:11], SM=0b11111, in_stop=31 for activation Rt and dW=2048*n-1 for weight Rt.
 */
#define HMX_LOAD_MPY_DEEP_F16(act, wgt, range) \
    "{ activation.hf = mxmem(" act ", " range "):deep\n" \
    "  weight.hf = mxmem(" wgt ", " range ") }\n"

/* LLVM Q6_mxmem_AR_after_hf: convert FP16 accumulator with loaded bias, store to VTCM, clear acc. */
#define HMX_STORE_AFTER_F16(out, ctrl) "{ mxmem(" out ", " ctrl "):after.hf = acc }\n"

/* LLVM Q6_activation_ub_mxmem_RR_deep + Q6_weight_b_mxmem_RR:
 * multi-tile u8 (spatial-major) x s8 multiply-accumulate.
 */
#define HMX_LOAD_MPY_DEEP_U8_S8_SM(act, act_rng, wgt, wgt_rng) \
    "{ activation.ub = mxmem(" act ", " act_rng "):deep\n" \
    "  weight.b = mxmem(" wgt ", " wgt_rng ") }\n"

/* XNNPACK xnn-qs8-hmx.c.in / LLVM Q6_activation_ub_mxmem_RR_deep_cm + Q6_weight_b_mxmem_RR:
 * multi-tile u8 (channel-major :cm) x s8 multiply-accumulate (32 output channels).
 */
#define HMX_LOAD_MPY_DEEP_U8_S8_CM(act, act_rng, wgt, wgt_rng) \
    "{ activation.ub = mxmem(" act ", " act_rng "):deep:cm\n" \
    "  weight.b = mxmem(" wgt ", " wgt_rng ") }\n"

/* HMX PRM Sec 4.3 / LLVM Q6_activation_ub_mxmem_RR_deep_cm + Q6_weight_b_mxmem_RR_deep:
 * multi-tile u8 (:cm) x s8 multiply-accumulate across 64 output channels (both accumulators).
 */
#define HMX_LOAD_MPY_DEEP_U8_S8_CM_64C(act, act_rng, wgt, wgt_rng) \
    "{ activation.ub = mxmem(" act ", " act_rng "):deep:cm\n" \
    "  weight.b = mxmem(" wgt ", " wgt_rng "):deep }\n"

/* XNNPACK xnn-qs8-hmx.c.in / LLVM Q6_cvt_ub_acc_R: convert int accumulator to unsigned byte cvt state. */
#define HMX_CVT_UB_ACC(ctrl) "{ cvt.ub = acc(" ctrl ") }\n"

/* XNNPACK xnn-qs8-hmx.c.in / LLVM Q6_mxmem_cvt_RR_cm: store cvt state to VTCM in :cm layout. */
#define HMX_STORE_CVT_CM(out, rng) "{ mxmem(" out ", " rng "):cm = cvt }\n"

/* ---- W8A8 / convert register bit-field & bias helpers ---- */

/* HMX PRM Sec 2.3.1 (Fig. 14, Table 3, Sec 5.2) / LLVM Q6_bias_mxmem2_A:
 * Rs[31:8] = 256B-aligned VTCM bias address, Rs[1:0] = bias register bank index (0..3).
 */
static inline void hmx_load_bias_bank(const void * bias_ptr, uint32_t bank) {
    Q6_bias_mxmem2_A((void *) ((uintptr_t) bias_ptr | (bank & 3u)));
}

/* HMX PRM Sec 2.3.3 (Fig. 17, Table 6) + XNNPACK xnn-qs8-hmx.c.in (0x0003 retain+wrap, 0x0002 clear+wrap):
 * Rs[13:12] = bias_bank (0..3)
 * Rs[8]     = rnd (0..1; all htp call sites pass 0)
 * Rs[1]     = no_sat / wrap (0 = saturate to [0,255], 1 = wrap mod 256 for low byte extraction)
 * Rs[0]     = retain_acc (0 = clear & swap acc, 1 = retain acc)
 */
static inline uint32_t hmx_cvt_ctrl(uint32_t bias_bank, uint32_t rnd, uint32_t no_sat, uint32_t retain_acc) {
    return ((bias_bank & 3u) << 12) | ((rnd & 1u) << 8) | ((no_sat & 1u) << 1) | (retain_acc & 1u);
}

/* HMX PRM Sec 2.2.1 & 4.2.1 (Table 1) + XNNPACK xnn-qs8-hmx.c.in (num_k_tiles * 2048 - 1):
 * Activation Rt for deep u8 loads of n_tiles contiguous 2048B croutons:
 * Rt[31:11] = dC = n_tiles - 1, Rt[10:0] = 0x7FF (SM=0b11111, in_stop=31).
 */
static inline uint32_t hmx_act_sm_range(uint32_t n_tiles) {
    return n_tiles * 2048u - 1u;
}

/* HMX PRM Sec 2.2.2 (Table 2, Sec 3.2) + XNNPACK xnn-qs8-hmx.c.in (num_k_tiles * 1024 - 1):
 * Weight Rt = distance in bytes to last byte of the last 128B weight vector (n_bytes - 1).
 */
static inline uint32_t hmx_wt_b_range(uint32_t n_bytes) {
    return n_bytes - 1u;
}

/* XNNPACK xnn-qs8-hmx.c.in (0x7FF) / HMX PRM Sec 2.4.1 (Table 8):
 * Store range Rt for mxmem(out, Rt):cm = cvt (one 2048B tile, spatial mask = 0b11111).
 */
static inline uint32_t hmx_out_cm_range(void) {
    return 0x7FFu;
}

/* ---- FP16 bias/scale setup (HMX PRM Sec 2.3.1, Fig. 13 & 15, Sec 3.1; XNNPACK xnn-f16-hmx.c.in) ----
 * Writes a 256B bias register set (2 HVX vectors):
 *   vec[0]: 32 lanes of (output_bias_fp16 << 16) | scale_fp16
 *   vec[1]: zeros (input_bias = 0, shape = 0 (identity), extra mantissa bits = 0)
 */
static inline void hmx_init_column_scales(void * dst, HVX_Vector scales) {
    HVX_Vector * v = (HVX_Vector *) dst;
    v[0] = scales;
    v[1] = Q6_V_vzero();
}

/* ---- Transpose scatter offsets (HMX PRM Sec 2.2.2, Fig. 7 & 8) ----
 * In an FP16 32x32 weight tile, input channel pair (2*w, 2*w+1) for output channel o
 * sits at byte offset w * 128 + o * 4 (w = 0..15).
 * Extending w = 16..31 gives byte offset 2048 + (w - 16) * 128 = w * 128, so a single
 * 32-word Q6_vscatter_RMVwV spans two consecutive 2048B tiles (4096B pair region).
 */
static const int32_t __attribute__((aligned(128))) hmx_transpose_scatter_offsets[32] = {
     0 * 128,  1 * 128,  2 * 128,  3 * 128,  4 * 128,  5 * 128,  6 * 128,  7 * 128,
     8 * 128,  9 * 128, 10 * 128, 11 * 128, 12 * 128, 13 * 128, 14 * 128, 15 * 128,
    16 * 128, 17 * 128, 18 * 128, 19 * 128, 20 * 128, 21 * 128, 22 * 128, 23 * 128,
    24 * 128, 25 * 128, 26 * 128, 27 * 128, 28 * 128, 29 * 128, 30 * 128, 31 * 128,
};

/* Safe partial load of 1..63 FP16 elements with zero-padding to 64 elements (128B). */
static inline HVX_Vector hmx_load_f16_partial(const __fp16 * src, uint32_t count) {
    __attribute__((aligned(128))) __fp16 buf[64];
    HVX_Vector v = Q6_V_vzero();
    __builtin_memcpy(buf, &v, sizeof(buf));
    if (src != NULL) {
        for (uint32_t i = 0; i < count; ++i) {
            buf[i] = src[i];
        }
    }
    __builtin_memcpy(&v, buf, sizeof(buf));
    return v;
}

/* Drain preceding HVX VTCM scatter stores before subsequent HMX/HVX reads. */
static inline void hmx_scatter_sync(void * vtcm_addr) {
#ifdef __HEXAGON_ARCH__
    HVX_Vector dummy;
    __asm__ volatile("vmem(%1+#0):scatter_release\n"
                     "%0 = vmem(%1+#0)\n"
                     : "=v"(dummy)
                     : "r"(vtcm_addr)
                     : "memory");
#else
    (void) vtcm_addr;
#endif
}

/* ---- FP16 tile interleavers (HMX PRM Sec 2.2.1 Fig. 4 & Sec 2.2.2 Fig. 8; XNNPACK xnn-f16-hmx.c.in) ---- */

/* Transpose-interleave row-major src[n_rows, n_cols] (row stride src_stride elements)
 * for rows r in [start_row, end_row) into HMX FP16 weight tiles ordered [rt][ct], where:
 *   rt = r / 32, local_r = r % 32 (output channel within tile)
 *   ct = c / 32, local_c = c % 32 (input channel within tile)
 *   tile[(local_c / 2) * 64 + local_r * 2 + (local_c & 1)] = src[r * src_stride + c]
 * Rows >= n_rows (within [start_row, end_row)) and columns >= n_cols (up to ceil(n_cols/32)*32)
 * are zero-padded.
 */
static inline void hmx_interleave_rows_to_tiles(
    __fp16 * __restrict__       dst,
    const __fp16 * __restrict__ src,
    uint32_t                    n_rows,
    uint32_t                    n_cols,
    size_t                      src_stride,
    uint32_t                    start_row,
    uint32_t                    end_row) {
    if (start_row >= end_row || n_cols == 0u) {
        return;
    }

    const uint32_t       n_col_tiles = (n_cols + HMX_FP16_TILE_N_COLS - 1u) / HMX_FP16_TILE_N_COLS;
    const HVX_Vector     v_scat_base = *(const HVX_Vector *) hmx_transpose_scatter_offsets;
    const HVX_VectorPred q_mask64    = Q6_Q_vsetq_R(64);
    const HVX_Vector     v_zero      = Q6_V_vzero();

    for (uint32_t r = start_row; r < end_row; ++r) {
        const uint32_t   rt            = r >> 5;
        const uint32_t   local_r       = r & 31u;
        const HVX_Vector v_off         = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R((int32_t) (local_r * 4u)));
        __fp16 *         row_tile_base = dst + (size_t) rt * n_col_tiles * HMX_FP16_TILE_N_ELMS;
        const __fp16 *   s             = (r < n_rows) ? (src + (size_t) r * src_stride) : NULL;

        uint32_t c = 0u;
        for (; c + 64u <= n_cols; c += 64u) {
            const HVX_Vector v        = s ? *(const HVX_UVector *) (s + c) : v_zero;
            __fp16 *         pair_dst = row_tile_base + (size_t) (c >> 5) * HMX_FP16_TILE_N_ELMS;
            Q6_vscatter_RMVwV((uintptr_t) pair_dst, 2u * HMX_FP16_TILE_SIZE - 1u, v_off, v);
        }

        const uint32_t rem = n_cols - c;
        if (rem > 0u) {
            const HVX_Vector v        = s ? hmx_load_f16_partial(s + c, rem) : v_zero;
            __fp16 *         tail_dst = row_tile_base + (size_t) (c >> 5) * HMX_FP16_TILE_N_ELMS;
            if (rem <= 32u) {
                Q6_vscatter_QRMVwV(q_mask64, (uintptr_t) tail_dst, HMX_FP16_TILE_SIZE - 1u, v_off, v);
            } else {
                Q6_vscatter_RMVwV((uintptr_t) tail_dst, 2u * HMX_FP16_TILE_SIZE - 1u, v_off, v);
            }
        }
    }

    hmx_scatter_sync(dst + (size_t) (start_row >> 5) * n_col_tiles * HMX_FP16_TILE_N_ELMS);
}

/* Row-pair interleave src[n_rows, n_cols] (row stride src_stride elements) for even row pairs
 * r in [start_row, end_row) (start_row even) into HMX FP16 tiles ordered [c0][r0], where:
 *   r0 = r / 32, local_r = r % 32 (spatial / input-channel row within tile)
 *   c0 = c / 32, local_c = c % 32 (channel / output-channel col within tile)
 *   tile = dst + (c0 * tile_col_stride + r0) * HMX_FP16_TILE_N_ELMS
 *   tile[(local_r / 2) * 64 + local_c * 2 + (local_r & 1)] = src[r * src_stride + c]
 * Matches HMX PRM Fig. 4 / Fig. 8 and XNNPACK transfer_lhs_to_vtcm (Q6_W_vshuff_VVR(..., -2)).
 * Rows >= min(n_rows, end_row) in a processed pair and columns >= n_cols are zero-padded.
 */
static inline void hmx_interleave_cols_to_tiles(
    __fp16 * __restrict__       dst,
    const __fp16 * __restrict__ src,
    uint32_t                    n_rows,
    uint32_t                    n_cols,
    size_t                      src_stride,
    uint32_t                    tile_col_stride,
    uint32_t                    start_row,
    uint32_t                    end_row) {
    if (start_row >= end_row || n_cols == 0u) {
        return;
    }

    const size_t     tile_stride = (size_t) tile_col_stride * HMX_FP16_TILE_N_ELMS;
    const HVX_Vector v_zero      = Q6_V_vzero();

    for (uint32_t r = start_row; r < end_row; r += 2u) {
        const uint32_t r0      = r >> 5;
        const uint32_t r1_half = (r & 31u) >> 1;
        __fp16 *       tb      = dst + (size_t) r0 * HMX_FP16_TILE_N_ELMS;
        const __fp16 * s0      = (r < n_rows) ? (src + (size_t) r * src_stride) : NULL;
        const __fp16 * s1      = ((r + 1u) < end_row && (r + 1u) < n_rows) ? (src + (size_t) (r + 1u) * src_stride) : NULL;

        uint32_t c = 0u;
        for (; c + 64u <= n_cols; c += 64u) {
            const HVX_Vector     v0 = s0 ? *(const HVX_UVector *) (s0 + c) : v_zero;
            const HVX_Vector     v1 = s1 ? *(const HVX_UVector *) (s1 + c) : v_zero;
            const HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);
            const size_t         c0 = (size_t) (c >> 5);
            ((HVX_Vector *) (tb + (c0 + 0u) * tile_stride))[r1_half] = Q6_V_lo_W(vp);
            ((HVX_Vector *) (tb + (c0 + 1u) * tile_stride))[r1_half] = Q6_V_hi_W(vp);
        }

        const uint32_t rem = n_cols - c;
        if (rem > 0u) {
            const HVX_Vector     v0 = s0 ? hmx_load_f16_partial(s0 + c, rem) : v_zero;
            const HVX_Vector     v1 = s1 ? hmx_load_f16_partial(s1 + c, rem) : v_zero;
            const HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);
            const size_t         c0 = (size_t) (c >> 5);
            ((HVX_Vector *) (tb + (c0 + 0u) * tile_stride))[r1_half] = Q6_V_lo_W(vp);
            if (rem > 32u) {
                ((HVX_Vector *) (tb + (c0 + 1u) * tile_stride))[r1_half] = Q6_V_hi_W(vp);
            }
        }
    }
}

#endif /* HMX_UTILS_H */
