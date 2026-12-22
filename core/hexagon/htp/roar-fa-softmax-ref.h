/* SPDX-License-Identifier: MIT */
#ifndef ROAR_FA_SOFTMAX_REF_H
#define ROAR_FA_SOFTMAX_REF_H

/*
 * Host-only plain-C mirror of the 4-row L1-buffered no-mask online softmax
 * (fa_softmax_thread_nomask / fa_softmax_quad_s_max_nomask /
 * fa_softmax_quad_exp_sum_nomask + fa_softmax_update_mld) in flash-attn-ops.c.
 *
 * Used exclusively by host PC unit tests (test_fa_softmax.c) to verify HMX
 * 32x32 tile indexing, non-multiple-of-4 row handling, non-multiple-of-32/64
 * tail-column masking and zeroing, L1 (Bc <= 512) vs VTCM (Bc > 512) buffer
 * selection, and multi-block online m/l/D rescaling.
 *
 * NOTE: This is a host C mirror, not the shipped HVX intrinsics. Elementwise
 * exp2 uses standard double-precision exp2 rounded to IEEE binary16 (modeling
 * upstream hvx_vec_exp2_neg_f16 used on v75).
 */
#if !defined(__hexagon__)

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline float roar_fa_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31;
    uint32_t       exp  = (h >> 10) & 0x1Fu;
    uint32_t       mant = h & 0x3FFu;
    uint32_t       bits;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 127u - 14u;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }

    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint16_t roar_fa_f32_to_f16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));

    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp  = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0u) {
            return (uint16_t) (sign | 0x7C00u);
        }
        return (uint16_t) (sign | 0x7E00u | (mant >> 13));
    }

    const int32_t e = (int32_t) exp - 127 + 15;
    if (e >= 31) {
        return (uint16_t) (sign | 0x7C00u);
    }
    if (e <= 0) {
        if (e < -10) {
            return (uint16_t) sign;
        }
        const uint32_t m         = (0x800000u | mant);
        const uint32_t shift     = (uint32_t) (14 - e);
        const uint32_t round_bit = 1u << (shift - 1u);
        const uint32_t sticky    = m & (round_bit - 1u);
        uint32_t       q         = m >> shift;
        if ((m & round_bit) && (sticky != 0u || (q & 1u) != 0u)) {
            q++;
        }
        return (uint16_t) (sign | q);
    }

    uint32_t       h_mant = mant >> 13;
    const uint32_t rem    = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
        h_mant++;
        if (h_mant == 0x400u) {
            h_mant = 0u;
            if (e + 1 >= 31) {
                return (uint16_t) (sign | 0x7C00u);
            }
            return (uint16_t) (sign | ((uint32_t) (e + 1) << 10));
        }
    }
    return (uint16_t) (sign | ((uint32_t) e << 10) | h_mant);
}

static inline uint16_t roar_fa_ref_exp2_f16(uint16_t x_bits) {
    const double x = (double) roar_fa_f16_to_f32(x_bits);
    if (isnan(x)) {
        return 0x0000u;
    }
    if (x <= -25.0) {
        return 0x0000u;
    }
    return roar_fa_f32_to_f16((float) exp2(x));
}

/* Exact HMX FP16 32x32 tile element index for row r (0..g_br-1) and col c (0..Bc-1). */
static inline size_t roar_fa_hmx_tile_idx(size_t r, size_t c, size_t Bc) {
    const size_t r0 = r >> 5;
    const size_t r1 = r & 31u;
    const size_t ct = c >> 5;
    const size_t cc = c & 31u;
    return r0 * 32u * Bc + ct * 1024u + (r1 >> 1) * 64u + cc * 2u + (r1 & 1u);
}

/* Exact HMX FP16 32x32 diagonal tile offset for row r1 in [0, 31]. */
static inline size_t roar_fa_hmx_diag_idx(size_t r1) {
    return (r1 >> 1) * 64u + r1 * 2u + (r1 & 1u);
}

/*
 * Host scalar mirror of fa_softmax_thread_nomask + fa_softmax_update_mld.
 * Operates directly on the HMX 32x32 FP16 tile layout (s_tiles, p_tiles, d_tiles)
 * and 32-row FP32 running state (m_vec, l_vec).
 *
 * vtcm_row_bufs must hold at least 4 * (Bc / 64) * 64 uint16_t elements when Bc > 512.
 * Returns 1 if the L1 buffer path (Bc <= 512) was taken, 0 if VTCM fallback was taken.
 */
static inline int roar_fa_softmax_quad_nomask_block(
        const uint16_t * s_tiles,
        uint16_t *       p_tiles,
        float *          m_vec,
        float *          l_vec,
        uint16_t *       d_tiles,
        uint16_t *       vtcm_row_bufs,
        size_t           n_rows_g,
        size_t           kv_rows,
        size_t           Bc) {
    const uint16_t NEG_INF_F16   = 0xFBFFu; /* -65504.0 */
    const size_t   n_row_tiles   = (n_rows_g + 31u) >> 5;
    const size_t   n_row_vec_cnt = (n_rows_g + 63u) >> 6;
    const size_t   rb_stride     = (Bc + 63u) >> 6;
    const int      use_l1        = (Bc <= 512u) ? 1 : 0;

    uint16_t   rb_l1[4][8 * 64];
    uint16_t * rb[4];
    for (int k = 0; k < 4; ++k) {
        rb[k] = use_l1 ? rb_l1[k] : (vtcm_row_bufs + (size_t) k * rb_stride * 64u);
    }

    const size_t full_cols = kv_rows & ~(size_t) 63u;
    const size_t tail_rem  = kv_rows - full_cols;

    for (size_t r_vec_idx = 0; r_vec_idx < n_row_vec_cnt; ++r_vec_idx) {
        const size_t t0 = r_vec_idx * 2u;
        const size_t t1 = t0 + 1u;

        uint16_t v_m_prev[64];
        uint16_t m_new_l1[64];
        float    rsum_l1[64];
        for (size_t lane = 0; lane < 32u; ++lane) {
            v_m_prev[lane]       = roar_fa_f32_to_f16(m_vec[t0 * 32u + lane]);
            v_m_prev[32u + lane] = roar_fa_f32_to_f16(m_vec[t1 * 32u + lane]);
        }
        for (size_t lane = 0; lane < 64u; ++lane) {
            m_new_l1[lane] = NEG_INF_F16;
            rsum_l1[lane]  = 0.0f;
        }

        for (size_t r_vec_off = 0; r_vec_off < 64u; r_vec_off += 4u) {
            const size_t r = r_vec_idx * 64u + r_vec_off;
            if (r >= n_rows_g) {
                break;
            }

            const size_t r0      = r >> 5;
            const size_t r1_base = r & 31u;

            /* Pass 1: de-interleave 4 rows from S tiles, mask tail columns to -65504, compute row max. */
            float vmax[4] = { -65504.0f, -65504.0f, -65504.0f, -65504.0f };
            for (size_t c = 0; c < full_cols; c += 64u) {
                for (size_t k = 0; k < 4u; ++k) {
                    const size_t row = r0 * 32u + r1_base + k;
                    for (size_t j = 0; j < 64u; ++j) {
                        const uint16_t h = s_tiles[roar_fa_hmx_tile_idx(row, c + j, Bc)];
                        rb[k][c + j]     = h;
                        const float fv   = roar_fa_f16_to_f32(h);
                        if (fv > vmax[k]) {
                            vmax[k] = fv;
                        }
                    }
                }
            }
            if (tail_rem > 0u) {
                for (size_t k = 0; k < 4u; ++k) {
                    const size_t row = r0 * 32u + r1_base + k;
                    for (size_t j = 0; j < 64u; ++j) {
                        const uint16_t h = (j < tail_rem) ? s_tiles[roar_fa_hmx_tile_idx(row, full_cols + j, Bc)] : NEG_INF_F16;
                        rb[k][full_cols + j] = h;
                        const float fv       = roar_fa_f16_to_f32(h);
                        if (fv > vmax[k]) {
                            vmax[k] = fv;
                        }
                    }
                }
            }

            /* Merge with previous running max in FP16 (mirrors Q6_Vhf_vmax_VhfVhf(m4_prev, m4_s_hf)). */
            uint16_t m4_new[4];
            for (size_t k = 0; k < 4u; ++k) {
                const float mp = roar_fa_f16_to_f32(v_m_prev[r_vec_off + k]);
                const float ms = roar_fa_f16_to_f32(roar_fa_f32_to_f16(vmax[k]));
                m4_new[k]      = roar_fa_f32_to_f16(mp > ms ? mp : ms);
                m_new_l1[r_vec_off + k] = m4_new[k];
            }

            /* Pass 2: exp2(s - m_new), zero tail columns, interleave to P tiles, sum in FP32. */
            float sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            for (size_t c = 0; c < full_cols; c += 64u) {
                for (size_t k = 0; k < 4u; ++k) {
                    const size_t row = r0 * 32u + r1_base + k;
                    const float  mf  = roar_fa_f16_to_f32(m4_new[k]);
                    for (size_t j = 0; j < 64u; ++j) {
                        const uint16_t diff_h = roar_fa_f32_to_f16(roar_fa_f16_to_f32(rb[k][c + j]) - mf);
                        const uint16_t p_h    = roar_fa_ref_exp2_f16(diff_h);
                        p_tiles[roar_fa_hmx_tile_idx(row, c + j, Bc)] = p_h;
                        sum[k] += roar_fa_f16_to_f32(p_h);
                    }
                }
            }
            if (tail_rem > 0u) {
                for (size_t k = 0; k < 4u; ++k) {
                    const size_t row = r0 * 32u + r1_base + k;
                    const float  mf  = roar_fa_f16_to_f32(m4_new[k]);
                    for (size_t j = 0; j < 64u; ++j) {
                        uint16_t p_h = 0x0000u;
                        if (j < tail_rem) {
                            const uint16_t diff_h = roar_fa_f32_to_f16(roar_fa_f16_to_f32(rb[k][full_cols + j]) - mf);
                            p_h = roar_fa_ref_exp2_f16(diff_h);
                        }
                        p_tiles[roar_fa_hmx_tile_idx(row, full_cols + j, Bc)] = p_h;
                        sum[k] += roar_fa_f16_to_f32(p_h);
                    }
                }
            }

            for (size_t k = 0; k < 4u; ++k) {
                rsum_l1[r_vec_off + k] = sum[k];
            }
        }

        /* fa_softmax_update_mld: update running m, l (FP32) and scatter D diagonal tiles (FP16). */
        for (size_t half = 0; half < 2u; ++half) {
            const size_t tile = t0 + half;
            for (size_t lane = 0; lane < 32u; ++lane) {
                const float    m_prev     = m_vec[tile * 32u + lane];
                const float    m_acc      = roar_fa_f16_to_f32(m_new_l1[half * 32u + lane]);
                const float    m_curr     = (m_prev > m_acc) ? m_prev : m_acc;
                const uint16_t exp_diff_h = roar_fa_ref_exp2_f16(roar_fa_f32_to_f16(m_prev - m_curr));
                const float    exp_diff_f = roar_fa_f16_to_f32(exp_diff_h);
                const float    l_curr     = l_vec[tile * 32u + lane] * exp_diff_f + rsum_l1[half * 32u + lane];

                m_vec[tile * 32u + lane] = m_curr;
                l_vec[tile * 32u + lane] = l_curr;
                if (tile < n_row_tiles) {
                    d_tiles[tile * 1024u + roar_fa_hmx_diag_idx(lane)] = exp_diff_h;
                }
            }
        }
    }

    return use_l1;
}

#ifdef __cplusplus
}
#endif

#endif /* !defined(__hexagon__) */

#endif /* ROAR_FA_SOFTMAX_REF_H */
