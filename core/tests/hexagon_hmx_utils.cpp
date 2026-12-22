/* SPDX-License-Identifier: MIT
 *
 * Host unit tests for core/hexagon/htp/hmx-utils.h.
 * Compares every helper against independent scalar references written directly
 * from Qualcomm's HMX Programmer's Reference Manual (80-N2040-62 Rev. AA) and
 * XNNPACK's HMX templates.
 */
#include "hvx_host.h"
#include "hmx-utils.h"
#include "test.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

struct alignas(128) AlignedVec {
    uint16_t h[64];
};

constexpr uint16_t kSentinel = 0xBEEFu;

uint16_t pattern_elem(uint32_t r, uint32_t c) {
    const uint32_t v = ((r * 131u + c * 17u + 1u) & 0x7FFFu);
    return static_cast<uint16_t>(v == kSentinel ? 0x1234u : v);
}

/* Independent scalar reference for HMX PRM Sec 2.2.2 (Fig. 7 & 8) FP16 weight tile layout.
 * Row r of row-major src[n_rows, n_cols] becomes output channel (r % 32) in row tile (r / 32);
 * column c becomes input channel (c % 32) in column tile (c / 32).
 * Within a 32x32 tile (16 vectors of 64 fp16 elements):
 *   vec = local_c / 2, pair = local_r, sub = local_c % 2
 *   offset_elms = vec * 64 + local_r * 2 + sub.
 */
void ref_interleave_rows_to_tiles(
    uint16_t *       dst,
    const uint16_t * src,
    uint32_t         n_rows,
    uint32_t         n_cols,
    size_t           src_stride,
    uint32_t         start_row,
    uint32_t         end_row) {
    if (start_row >= end_row || n_cols == 0u) {
        return;
    }
    const uint32_t n_col_tiles = (n_cols + 31u) / 32u;
    for (uint32_t r = start_row; r < end_row; ++r) {
        const uint32_t rt      = r / 32u;
        const uint32_t local_r = r % 32u;
        for (uint32_t ct = 0u; ct < n_col_tiles; ++ct) {
            uint16_t * tile = dst + ((size_t) rt * n_col_tiles + ct) * 1024u;
            for (uint32_t local_c = 0u; local_c < 32u; ++local_c) {
                const uint32_t c   = ct * 32u + local_c;
                const uint16_t val = (r < n_rows && c < n_cols) ? src[(size_t) r * src_stride + c] : 0u;
                const uint32_t idx = (local_c / 2u) * 64u + local_r * 2u + (local_c & 1u);
                tile[idx]          = val;
            }
        }
    }
}

/* Independent scalar reference for HMX PRM Sec 2.2.1 (Fig. 4) / Sec 2.2.2 (Fig. 8) non-transposed
 * row-pair interleaved tiles ordered [c0][r0] with tile stride tile_col_stride along c0:
 *   tile = dst + (c0 * tile_col_stride + r0) * 1024
 *   offset_elms = (local_r / 2) * 64 + local_c * 2 + (local_r % 2).
 */
void ref_interleave_cols_to_tiles(
    uint16_t *       dst,
    const uint16_t * src,
    uint32_t         n_rows,
    uint32_t         n_cols,
    size_t           src_stride,
    uint32_t         tile_col_stride,
    uint32_t         start_row,
    uint32_t         end_row) {
    if (start_row >= end_row || n_cols == 0u) {
        return;
    }
    const uint32_t n_col_tiles = (n_cols + 31u) / 32u;
    for (uint32_t r = start_row; r < end_row; r += 2u) {
        const uint32_t r0      = r / 32u;
        const uint32_t r1_half = (r % 32u) / 2u;
        for (uint32_t c0 = 0u; c0 < n_col_tiles; ++c0) {
            uint16_t * tile = dst + ((size_t) c0 * tile_col_stride + r0) * 1024u;
            for (uint32_t local_c = 0u; local_c < 32u; ++local_c) {
                const uint32_t c = c0 * 32u + local_c;
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t rr  = r + sub;
                    const uint16_t val = (rr < n_rows && rr < end_row && c < n_cols)
                                             ? src[(size_t) rr * src_stride + c]
                                             : 0u;
                    tile[r1_half * 64u + local_c * 2u + sub] = val;
                }
            }
        }
    }
}

void check_rows_case(
    uint32_t n_rows,
    uint32_t n_cols,
    size_t   src_stride,
    uint32_t start_row,
    uint32_t end_row) {
    const uint32_t total_rows  = std::max(n_rows, end_row);
    const uint32_t n_row_tiles = std::max(1u, (total_rows + 31u) / 32u);
    const uint32_t n_col_tiles = std::max(1u, (n_cols + 31u) / 32u);
    const size_t   dst_elms    = (size_t) n_row_tiles * n_col_tiles * HMX_FP16_TILE_N_ELMS;

    std::vector<uint16_t> src((size_t) std::max(1u, n_rows) * std::max<size_t>(1, src_stride), 0x7777u);
    for (uint32_t r = 0; r < n_rows; ++r) {
        for (uint32_t c = 0; c < n_cols; ++c) {
            src[(size_t) r * src_stride + c] = pattern_elem(r, c);
        }
    }

    std::vector<AlignedVec> got_vecs(dst_elms / 64u);
    std::vector<uint16_t>   ref(dst_elms, kSentinel);
    auto * got = reinterpret_cast<uint16_t *>(got_vecs.data());
    std::fill(got, got + dst_elms, kSentinel);

    hvx_host_scatter_oob_count = 0;
    hmx_interleave_rows_to_tiles(got, src.data(), n_rows, n_cols, src_stride, start_row, end_row);
    CHECK_EQ(hvx_host_scatter_oob_count, 0u);

    ref_interleave_rows_to_tiles(ref.data(), src.data(), n_rows, n_cols, src_stride, start_row, end_row);

    for (size_t i = 0; i < dst_elms; ++i) {
        CHECK_EQ(got[i], ref[i]);
    }
}

void check_cols_case(
    uint32_t n_rows,
    uint32_t n_cols,
    size_t   src_stride,
    uint32_t tile_col_stride,
    uint32_t start_row,
    uint32_t end_row) {
    const uint32_t n_col_tiles = std::max(1u, (n_cols + 31u) / 32u);
    const size_t   dst_elms    = (size_t) n_col_tiles * tile_col_stride * HMX_FP16_TILE_N_ELMS;

    std::vector<uint16_t> src((size_t) std::max(1u, n_rows) * std::max<size_t>(1, src_stride), 0x6666u);
    for (uint32_t r = 0; r < n_rows; ++r) {
        for (uint32_t c = 0; c < n_cols; ++c) {
            src[(size_t) r * src_stride + c] = pattern_elem(r, c);
        }
    }

    /* Ensure 128B alignment for HVX_Vector stores inside hmx_interleave_cols_to_tiles. */
    std::vector<AlignedVec> got_vecs(dst_elms / 64u);
    std::vector<uint16_t>   ref(dst_elms, kSentinel);
    auto * got = reinterpret_cast<uint16_t *>(got_vecs.data());
    std::fill(got, got + dst_elms, kSentinel);

    hmx_interleave_cols_to_tiles(got, src.data(), n_rows, n_cols, src_stride, tile_col_stride, start_row, end_row);
    ref_interleave_cols_to_tiles(ref.data(), src.data(), n_rows, n_cols, src_stride, tile_col_stride, start_row, end_row);

    for (size_t i = 0; i < dst_elms; ++i) {
        CHECK_EQ(got[i], ref[i]);
    }
}

/* Exact IEEE-754 half-precision encode/decode for small integers in [-2048, 2048]. */
uint16_t int_to_fp16(int v) {
    if (v == 0) return 0u;
    const uint16_t sign = v < 0 ? 0x8000u : 0u;
    uint32_t mag = static_cast<uint32_t>(v < 0 ? -v : v);
    int exp = 0;
    while ((mag >> exp) > 1u) {
        ++exp;
    }
    const uint32_t mant = (mag - (1u << exp)) << (10 - exp);
    return static_cast<uint16_t>(sign | ((exp + 15) << 10) | mant);
}

int fp16_to_int(uint16_t h) {
    if (h == 0u || h == 0x8000u) return 0;
    const int sign = (h & 0x8000u) ? -1 : 1;
    const int exp  = static_cast<int>((h >> 10) & 0x1Fu) - 15;
    const int mant = 1024 + static_cast<int>(h & 0x3FFu);
    const int mag  = (exp >= 10) ? (mant << (exp - 10)) : (mant >> (10 - exp));
    return sign * mag;
}

} // namespace

TEST(fp16_tile_constants) {
    CHECK_EQ(HMX_FP16_TILE_N_ROWS, 32);
    CHECK_EQ(HMX_FP16_TILE_N_COLS, 32);
    CHECK_EQ(HMX_FP16_TILE_N_ELMS, 1024);
    CHECK_EQ(HMX_FP16_TILE_SIZE, 2048);
    CHECK_EQ(HMX_FP16_TILE_N_ROWS * HMX_FP16_TILE_N_COLS, HMX_FP16_TILE_N_ELMS);
    CHECK_EQ(HMX_FP16_TILE_N_ELMS * sizeof(__fp16), HMX_FP16_TILE_SIZE);
}

TEST(cvt_ctrl_fields_and_limits) {
    /* Individual bit positions per HMX PRM Table 6 & XNNPACK xnn-qs8-hmx.c.in. */
    CHECK_EQ(hmx_cvt_ctrl(0, 0, 0, 0), 0x0000u);
    CHECK_EQ(hmx_cvt_ctrl(0, 0, 0, 1), 0x0001u); // bit 0: retain_acc
    CHECK_EQ(hmx_cvt_ctrl(0, 0, 1, 0), 0x0002u); // bit 1: no_sat / wrap (XNNPACK 0x0002)
    CHECK_EQ(hmx_cvt_ctrl(0, 0, 1, 1), 0x0003u); // retain + wrap (XNNPACK 0x0003)
    CHECK_EQ(hmx_cvt_ctrl(0, 1, 0, 0), 0x0100u); // bit 8: rnd
    CHECK_EQ(hmx_cvt_ctrl(1, 0, 0, 0), 0x1000u); // bits [13:12]: bias bank 1
    CHECK_EQ(hmx_cvt_ctrl(2, 0, 0, 0), 0x2000u); // bits [13:12]: bias bank 2
    CHECK_EQ(hmx_cvt_ctrl(3, 0, 0, 0), 0x3000u); // bits [13:12]: bias bank 3

    /* Exact call-site combinations used in hmx-fa-w8a8-kernels.h and hmx-mm-w8a8-kernels.h. */
    CHECK_EQ(hmx_cvt_ctrl(0, 0, 0, 1), 0x0001u);
    CHECK_EQ(hmx_cvt_ctrl(1, 0, 1, 0), 0x1002u);
    CHECK_EQ(hmx_cvt_ctrl(2, 0, 0, 1), 0x2001u);
    CHECK_EQ(hmx_cvt_ctrl(3, 0, 1, 0), 0x3002u);

    /* Field masking: out-of-range inputs must never bleed into reserved bits. */
    constexpr uint32_t kAllowedMask = (3u << 12) | (1u << 8) | (1u << 1) | 1u;
    CHECK_EQ(hmx_cvt_ctrl(0xFFu, 0xFFu, 0xFFu, 0xFFu), kAllowedMask);
    CHECK_EQ(hmx_cvt_ctrl(4u, 2u, 2u, 2u), 0u);
    CHECK_EQ(hmx_cvt_ctrl(5u, 3u, 3u, 3u), (1u << 12) | (1u << 8) | (1u << 1) | 1u);
}

TEST(range_helpers_and_limits) {
    /* hmx_act_sm_range: Rt[31:11] = dC = n_tiles - 1, Rt[10:0] = 0x7FF. */
    const uint32_t tile_counts[] = {1u, 2u, 3u, 7u, 16u, 32u, 64u, (1u << 21)};
    for (uint32_t n : tile_counts) {
        const uint32_t r = hmx_act_sm_range(n);
        CHECK_EQ(r >> 11, n - 1u);
        CHECK_EQ(r & 0x7FFu, 0x7FFu);
        /* PRM Table 1 check: in_stop = Rt[6:2] == 31, spatial mask Rt[10:7],Rt[1] == 0b11111. */
        CHECK_EQ((r >> 2) & 0x1Fu, 31u);
        CHECK_EQ(((r >> 7) & 0xFu), 0xFu);
        CHECK_EQ((r >> 1) & 1u, 1u);
    }
    CHECK_EQ(hmx_act_sm_range(1u), 2047u);
    CHECK_EQ(hmx_act_sm_range(32u), 65535u);
    CHECK_EQ(hmx_act_sm_range(64u), 131071u);

    /* hmx_wt_b_range: Rt[31:7] = (n_bytes / 128) - 1, Rt[6:0] = 0x7F (PRM Table 2). */
    const uint32_t byte_counts[] = {128u, 1024u, 2048u, 4096u, 32768u, 65536u};
    for (uint32_t b : byte_counts) {
        const uint32_t r = hmx_wt_b_range(b);
        CHECK_EQ(r, b - 1u);
        CHECK_EQ(r >> 7, (b / 128u) - 1u);
        CHECK_EQ(r & 0x7Fu, 0x7Fu);
    }

    /* hmx_out_cm_range: 0x7FF (XNNPACK xnn-qs8-hmx.c.in, PRM Table 8). */
    CHECK_EQ(hmx_out_cm_range(), 0x7FFu);
}

TEST(load_bias_bank_encoding) {
    alignas(256) uint8_t buf[256] = {};
    const uintptr_t base = reinterpret_cast<uintptr_t>(buf);
    CHECK_EQ(base & 0xFFu, 0u);

    hvx_host_bias_load_count = 0;
    for (uint32_t bank = 0; bank < 4; ++bank) {
        hmx_load_bias_bank(buf, bank);
        CHECK_EQ(hvx_host_last_bias_rs, base | bank);
        CHECK_EQ(hvx_host_last_bias_rs & ~static_cast<uintptr_t>(0xFFu), base);
        CHECK_EQ(hvx_host_last_bias_rs & 0xFCu, 0u); // reserved bits [7:2] stay 0
        CHECK_EQ(hvx_host_last_bias_rs & 3u, bank);
    }
    CHECK_EQ(hvx_host_bias_load_count, 4u);

    /* Out-of-range bank indices mask to 2 bits and do not corrupt reserved bits [7:2]. */
    hmx_load_bias_bank(buf, 0xFFu);
    CHECK_EQ(hvx_host_last_bias_rs, base | 3u);
    hmx_load_bias_bank(buf, 4u);
    CHECK_EQ(hvx_host_last_bias_rs, base | 0u);
}

TEST(init_column_scales_uniform_and_per_channel) {
    alignas(256) uint8_t buf[384];
    std::memset(buf, 0xA5, sizeof(buf));

    /* Uniform FP16 1.0 scale (0x3c00), output bias 0.0. */
    hmx_init_column_scales(buf, Q6_V_vsplat_R(0x3c00));
    for (int ch = 0; ch < 32; ++ch) {
        uint32_t lo = 0, hi = 0;
        std::memcpy(&lo, buf + ch * 4, 4);
        std::memcpy(&hi, buf + 128 + ch * 4, 4);
        CHECK_EQ(lo, 0x00003c00u);
        CHECK_EQ(hi, 0u);
    }
    /* Guard bytes past 256B untouched. */
    for (size_t i = 256; i < sizeof(buf); ++i) {
        CHECK_EQ(buf[i], 0xA5u);
    }

    /* Distinct per-channel (output_bias_f16 << 16 | scale_f16). */
    alignas(128) uint32_t per_ch[32];
    for (uint32_t ch = 0; ch < 32; ++ch) {
        per_ch[ch] = ((0x4000u + ch) << 16) | (0x3800u + ch);
    }
    HVX_Vector v_scales;
    std::memcpy(&v_scales, per_ch, sizeof(v_scales));

    std::memset(buf, 0x5A, sizeof(buf));
    hmx_init_column_scales(buf, v_scales);
    for (uint32_t ch = 0; ch < 32; ++ch) {
        uint32_t lo = 0, hi = 0;
        std::memcpy(&lo, buf + ch * 4, 4);
        std::memcpy(&hi, buf + 128 + ch * 4, 4);
        CHECK_EQ(lo, per_ch[ch]);
        CHECK_EQ(hi, 0u);
    }
    for (size_t i = 256; i < sizeof(buf); ++i) {
        CHECK_EQ(buf[i], 0x5Au);
    }
}

TEST(transpose_scatter_offsets_and_scatter_pattern) {
    CHECK_EQ(reinterpret_cast<uintptr_t>(hmx_transpose_scatter_offsets) % 128u, 0u);
    for (uint32_t w = 0; w < 32u; ++w) {
        const uint32_t tile_idx = w / 16u;
        const uint32_t vec_idx  = w % 16u;
        const uint32_t expected = tile_idx * 2048u + vec_idx * 128u;
        CHECK_EQ(hmx_transpose_scatter_offsets[w], static_cast<int32_t>(expected));
    }

    /* Verify direct single-tile scatter pattern (as used in hmx-mm-f16-kernels.h). */
    alignas(128) uint16_t src[32 * 32];
    for (uint32_t r = 0; r < 32; ++r) {
        for (uint32_t c = 0; c < 32; ++c) {
            src[r * 32 + c] = pattern_elem(r, c);
        }
    }

    alignas(128) uint16_t got[1024];
    std::vector<uint16_t> ref(1024, kSentinel);
    std::fill(got, got + 1024, kSentinel);

    const HVX_Vector     v_base = *reinterpret_cast<const HVX_Vector *>(hmx_transpose_scatter_offsets);
    const HVX_Vector     v_step = Q6_V_vsplat_R(4);
    const HVX_VectorPred q64    = Q6_Q_vsetq_R(64);
    HVX_Vector           v_off  = v_base;
    hvx_host_scatter_oob_count  = 0;

    for (uint32_t r = 0; r < 32; ++r) {
        alignas(128) uint16_t row_pad[64] = {};
        std::memcpy(row_pad, src + r * 32, 32 * sizeof(uint16_t));
        HVX_Vector v_row;
        std::memcpy(&v_row, row_pad, sizeof(v_row));
        Q6_vscatter_QRMVwV(q64, reinterpret_cast<uintptr_t>(got), HMX_FP16_TILE_SIZE - 1u, v_off, v_row);
        v_off = Q6_Vw_vadd_VwVw(v_off, v_step);
    }
    CHECK_EQ(hvx_host_scatter_oob_count, 0u);

    ref_interleave_rows_to_tiles(ref.data(), src, 32, 32, 32, 0, 32);
    for (int i = 0; i < 1024; ++i) {
        CHECK_EQ(got[i], ref[i]);
    }
}

TEST(interleave_rows_full_and_partial_tiles) {
    /* Exact multiples of 32 and 64. */
    check_rows_case(32, 32, 32, 0, 32);
    check_rows_case(32, 64, 64, 0, 32);
    check_rows_case(32, 96, 96, 0, 32);
    check_rows_case(64, 128, 128, 0, 64);

    /* Partial column tiles (not multiples of 32 or 64). */
    check_rows_case(32, 1, 1, 0, 32);
    check_rows_case(32, 17, 17, 0, 32);
    check_rows_case(32, 31, 31, 0, 32);
    check_rows_case(32, 33, 33, 0, 32);
    check_rows_case(32, 45, 45, 0, 32);
    check_rows_case(32, 63, 63, 0, 32);
    check_rows_case(32, 65, 65, 0, 32);
    check_rows_case(32, 97, 97, 0, 32);

    /* Unaligned row counts and zero-padding beyond n_rows. */
    check_rows_case(1, 32, 32, 0, 32);
    check_rows_case(5, 64, 64, 0, 6);   // lightning-indexer pattern: end_row = round_up(nr, 2)
    check_rows_case(13, 96, 96, 0, 32);
    check_rows_case(33, 64, 64, 0, 64); // crosses 32-row tile boundary
    check_rows_case(47, 45, 45, 0, 64); // both rows and cols partial
    check_rows_case(0, 64, 64, 0, 32);  // all-padded rows

    /* Non-unit / unaligned row strides. */
    check_rows_case(37, 50, 57, 0, 64);
    check_rows_case(19, 96, 131, 0, 32);

    /* Partial row slices (multithreaded partitioning; untouched rows keep sentinel). */
    check_rows_case(64, 128, 128, 32, 64);
    check_rows_case(32, 64, 64, 5, 21);
    check_rows_case(55, 70, 79, 26, 53);

    /* Empty / degenerate ranges must not touch destination. */
    check_rows_case(32, 64, 64, 16, 16);
    check_rows_case(32, 64, 64, 20, 10);
    check_rows_case(32, 0, 64, 0, 32);
}

TEST(interleave_cols_full_and_partial_tiles) {
    /* conv2d pattern: tile_col_stride = 1, 32 rows. */
    check_cols_case(32, 32, 32, 1, 0, 32);
    check_cols_case(32, 64, 64, 1, 0, 32);
    check_cols_case(32, 96, 96, 1, 0, 32);
    check_cols_case(32, 128, 128, 1, 0, 32);

    /* flash-attn V pattern: tile_col_stride > 1. */
    check_cols_case(64, 128, 128, 2, 0, 64);
    check_cols_case(70, 96, 96, 3, 0, 70);

    /* Partial column tiles. */
    check_cols_case(32, 1, 1, 1, 0, 32);
    check_cols_case(32, 17, 17, 1, 0, 32);
    check_cols_case(32, 31, 31, 1, 0, 32);
    check_cols_case(32, 33, 33, 1, 0, 32);
    check_cols_case(32, 45, 45, 1, 0, 32);
    check_cols_case(32, 63, 63, 1, 0, 32);
    check_cols_case(32, 65, 65, 1, 0, 32);
    check_cols_case(32, 100, 100, 1, 0, 32);

    /* Unaligned / odd row counts and zero-padding. */
    check_cols_case(1, 64, 64, 1, 0, 1);
    check_cols_case(1, 64, 64, 1, 0, 32);
    check_cols_case(33, 96, 96, 2, 0, 33);
    check_cols_case(33, 96, 96, 2, 0, 64);
    check_cols_case(47, 45, 45, 2, 0, 47);

    /* Non-unit / unaligned row strides. */
    check_cols_case(37, 50, 55, 2, 0, 37);
    check_cols_case(64, 96, 137, 2, 0, 64);

    /* Empty / degenerate ranges. */
    check_cols_case(32, 64, 64, 1, 16, 16);
    check_cols_case(32, 64, 64, 1, 20, 10);
    check_cols_case(32, 0, 64, 1, 0, 32);
}

TEST(interleave_cols_multithread_slices_no_clobber) {
    /* Mirrors fa_phase_v_interleave: 100 rows split across 4 threads at 2-row boundaries. */
    constexpr uint32_t kRows           = 100;
    constexpr uint32_t kCols           = 96;
    constexpr size_t   kStride         = 103;
    constexpr uint32_t kTileColStride  = 4;
    constexpr uint32_t kNColTiles      = 3;
    constexpr size_t   kDstElms        = kNColTiles * kTileColStride * HMX_FP16_TILE_N_ELMS;

    std::vector<uint16_t> src(kRows * kStride, 0x4444u);
    for (uint32_t r = 0; r < kRows; ++r) {
        for (uint32_t c = 0; c < kCols; ++c) {
            src[r * kStride + c] = pattern_elem(r, c);
        }
    }

    std::vector<AlignedVec> got_vecs(kDstElms / 64u);
    auto * got = reinterpret_cast<uint16_t *>(got_vecs.data());
    std::fill(got, got + kDstElms, kSentinel);

    const uint32_t slices[][2] = {{0, 26}, {26, 52}, {52, 78}, {78, 100}};
    for (const auto & s : slices) {
        hmx_interleave_cols_to_tiles(got, src.data(), kRows, kCols, kStride, kTileColStride, s[0], s[1]);
    }

    std::vector<uint16_t> ref(kDstElms, kSentinel);
    ref_interleave_cols_to_tiles(ref.data(), src.data(), kRows, kCols, kStride, kTileColStride, 0, kRows);

    for (size_t i = 0; i < kDstElms; ++i) {
        CHECK_EQ(got[i], ref[i]);
    }
}

TEST(tiled_gemm_matches_prm_dot_product) {
    /* Verify that activation tiles packed by hmx_interleave_cols_to_tiles (PRM Fig. 4)
     * and weight tiles packed by hmx_interleave_rows_to_tiles (PRM Fig. 8) multiply
     * according to PRM Sec 2.2.4 Equation 3: ACC(s, o) = sum_i A(s, i) * W(o, i).
     */
    constexpr uint32_t M = 29; // partial row tile
    constexpr uint32_t N = 45; // 1 full + 1 partial output tile
    constexpr uint32_t K = 75; // 2 full + 1 partial dot tile
    constexpr uint32_t n_k_tiles = (K + 31u) / 32u;
    constexpr uint32_t n_n_tiles = (N + 31u) / 32u;

    std::vector<uint16_t> A(M * K);
    std::vector<uint16_t> B(N * K); // row-major [N, K] (B^T in A @ B^T)
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < K; ++k) {
            const int v = static_cast<int>((m * 3u + k * 5u) % 7u) - 3;
            A[m * K + k] = int_to_fp16(v);
        }
    }
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t k = 0; k < K; ++k) {
            const int v = static_cast<int>((n * 7u + k * 2u) % 5u) - 2;
            B[n * K + k] = int_to_fp16(v);
        }
    }

    std::vector<AlignedVec> act_vecs((size_t) n_k_tiles * 16u);
    std::vector<AlignedVec> wgt_vecs((size_t) n_n_tiles * n_k_tiles * 16u);
    auto * act_tiles = reinterpret_cast<uint16_t *>(act_vecs.data());
    auto * wgt_tiles = reinterpret_cast<uint16_t *>(wgt_vecs.data());

    hmx_interleave_cols_to_tiles(act_tiles, A.data(), M, K, K, 1, 0, 32);
    hmx_interleave_rows_to_tiles(wgt_tiles, B.data(), N, K, K, 0, n_n_tiles * 32u);

    /* Emulate HMX PRM Sec 2.2.4 multiply directly on the VTCM-formatted tiles. */
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            const uint32_t nt = n / 32u;
            const uint32_t o  = n % 32u;
            int acc = 0;
            for (uint32_t kt = 0; kt < n_k_tiles; ++kt) {
                const uint16_t * a_tile = act_tiles + kt * 1024u;
                const uint16_t * w_tile = wgt_tiles + (nt * n_k_tiles + kt) * 1024u;
                for (uint32_t i = 0; i < 32u; ++i) {
                    /* PRM Fig. 4: activation (spatial=m, in_ch=i) at (m/2)*64 + i*2 + (m&1). */
                    const uint16_t a_h = a_tile[(m / 2u) * 64u + i * 2u + (m & 1u)];
                    /* PRM Fig. 8: weight (in_ch=i, out_ch=o) at (i/2)*64 + o*2 + (i&1). */
                    const uint16_t w_h = w_tile[(i / 2u) * 64u + o * 2u + (i & 1u)];
                    acc += fp16_to_int(a_h) * fp16_to_int(w_h);
                }
            }

            int expected = 0;
            for (uint32_t k = 0; k < K; ++k) {
                expected += fp16_to_int(A[m * K + k]) * fp16_to_int(B[n * K + k]);
            }
            CHECK_EQ(acc, expected);
        }
    }
}

ROAR_TEST_MAIN()
