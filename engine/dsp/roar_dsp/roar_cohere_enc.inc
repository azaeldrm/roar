/* SPDX-License-Identifier: MIT
 * Full Cohere Transcribe 2 Conformer Encoder + enc_dec_proj + One-Shot Cross-KV Precompute.
 * Included inside roar_dsp_skel.c after roar_phrase_boost.inc.
 * Matches engine/crates/roar-cpu/src/cohere/encoder.rs & decoder.rs::prepare_cross_kv 1:1.
 */
#ifndef ROAR_COHERE_ENC_INC
#define ROAR_COHERE_ENC_INC

#include <stddef.h>
#include <stdint.h>

static inline void roar_enc_maybe_dump_f32(
    const RoarCohereEncodeIn *in,
    RoarCohereEncodeOut *out,
    const float *src,
    uint32_t n_elems) {
    if (!in || !out || !src || n_elems == 0u) return;
    if (!(in->flags & ROAR_ENC_FLAG_DUMP_LAYERS) || in->dump_va == 0u) return;
    uint64_t bytes = (uint64_t)n_elems * sizeof(float);
    if (out->dump_written_bytes + bytes <= in->dump_cap_bytes) {
        float *dst = (float *)(uintptr_t)(in->dump_va + out->dump_written_bytes);
        roar_copy_f32(dst, src, n_elems);
        out->dump_written_bytes += bytes;
    }
}

/* Chunked SwiGLU FFN helper so enc_ff_scratch (2 * 128 * max_ff) never overflows for t_valid > 128. */
static ROAR_NOINLINE void roar_enc_swiglu_chunked_f32(
    const RoarCohereModelDesc *m,
    const RoarMatDesc *gate_w,
    const RoarVecDesc *gate_b,
    const RoarMatDesc *up_w,
    const RoarVecDesc *up_b,
    const RoarMatDesc *down_w,
    const RoarVecDesc *down_b,
    const float *x,
    uint32_t t_valid,
    float *y,
    float *scratch_f32,
    int allow_hmx,
    int use_udma) {
    uint32_t d_in = gate_w->cols;
    uint32_t d_ff = gate_w->rows;
    uint32_t d_out = down_w->rows;
    const float *gb = roar_vec_f32_ptr(m, gate_b);
    const float *ub = roar_vec_f32_ptr(m, up_b);
    const float *db = roar_vec_f32_ptr(m, down_b);
    int all_q8 = (gate_w->dtype == ROAR_DTYPE_Q8_0) &&
                 (up_w->dtype == ROAR_DTYPE_Q8_0) &&
                 (down_w->dtype == ROAR_DTYPE_Q8_0);

    if (all_q8 && allow_hmx && roar_hmx_is_ready() &&
        d_ff <= 4096u && d_in <= 4096u && d_out <= 8192u) {
        roar_hmx_swiglu_f32(gate_w, gb, up_w, ub, down_w, db,
                            m->slab_va, m->n_slabs,
                            x, t_valid, y, scratch_f32, allow_hmx, use_udma);
        return;
    }

    for (uint32_t off = 0u; off < t_valid; off += 128u) {
        uint32_t b = t_valid - off;
        if (b > 128u) b = 128u;
        const float *xb = x + (size_t)off * d_in;
        float *yb = y + (size_t)off * d_out;
        if (all_q8) {
            roar_hmx_swiglu_f32(gate_w, gb, up_w, ub, down_w, db,
                                m->slab_va, m->n_slabs,
                                xb, b, yb, scratch_f32, allow_hmx, use_udma);
        } else {
            float *gate = scratch_f32;
            float *up = scratch_f32 + (size_t)b * d_ff;
            roar_mat_linear_f32(m, gate_w, gate_b, xb, b, gate, allow_hmx, use_udma);
            roar_mat_linear_f32(m, up_w,   up_b,   xb, b, up,   allow_hmx, use_udma);
            roar_swiglu_split_inplace_f32(gate, up, b * d_ff);
            roar_mat_linear_f32(m, down_w, down_b, gate, b, yb, allow_hmx, use_udma);
        }
    }
}

static int32_t roar_op_cohere_encode(
    const RoarCohereEncodeIn *in,
    const RoarCohereModelDesc *m,
    const float *mel,
    RoarCohereEncodeOut *out) {
    if (!in || !m || !mel || !out) return -1;
    roar_zero_bytes((uint8_t *)out, (uint32_t)sizeof(*out));

    if (m->enc_n_layers > ROAR_DSP_MAX_ENC_LAYERS || m->dec_n_layers > ROAR_DSP_MAX_DEC_LAYERS) {
        out->status = -1;
        return -1;
    }

    roar_cohere_session_ptrs_t s;
    if (roar_cohere_session_layout(m, &s) != 0) {
        out->status = -2;
        return -2;
    }

    int hmx_ready = roar_hmx_is_ready();
    int allow_hmx = roar_hmx_mode_from_enc_flags(hmx_ready, in->flags);
    int allow_hmx_attn = (allow_hmx && roar_hmx_attn_enabled()) ? 1 : 0;
    int use_udma = roar_udma_is_ready() ? 1 : 0;

    uint32_t d_enc = m->enc_d_model;
    uint32_t nh_enc = m->enc_n_heads;
    uint32_t hd_enc = m->enc_head_dim;
    uint32_t d_dec = m->dec_d_model;
    uint32_t nh_dec = m->dec_n_heads;
    uint32_t hd_dec = m->dec_head_dim;
    float eps_enc = m->enc_rms_eps;
    float eps_dec = m->dec_rms_eps;

    /* 1. Time-tiled DwStridingSubsampling stem + pre_out projection */
    uint64_t t0 = roar_qtimer_now();
    uint32_t t_valid = 0u;
    int32_t rc = roar_cohere_stem_f32(
        m, mel, in->n_mel_frames, in->n_mel_valid,
        s.stem_flat, s.enc_x, &t_valid, allow_hmx, use_udma);
    uint64_t t1 = roar_qtimer_now();
    out->stem_us = roar_qtimer_us(t1 - t0);
    if (rc != 0 || t_valid == 0u || t_valid > m->max_enc_frames) {
        out->status = (rc != 0) ? rc : -3;
        return out->status;
    }

    roar_enc_maybe_dump_f32(in, out, s.enc_x, t_valid * d_enc);

    /* 2. Precompute encoder NeoX RoPE tables once for all blocks */
    uint64_t tk_qkv = 0u, tk_attn = 0u, tk_conv = 0u, tk_ffn = 0u, tk_norm = 0u, tk_other = 0u;
    uint64_t ts0 = roar_qtimer_now();
    roar_fill_rope_tables_f32(m->enc_rope_theta, hd_enc, 0u, t_valid, s.rope_cos, s.rope_sin);
    tk_other += roar_qtimer_now() - ts0;

    /* 3. Conformer blocks */
    for (uint32_t il = 0u; il < m->enc_n_layers; il++) {
        const RoarCohereEncLayerDesc *b = &m->enc_layers[il];

        /* 3a. Half-step SwiGLU FF1 */
        uint64_t ta = roar_qtimer_now();
        roar_rms_norm_rows_f32(s.enc_x, roar_vec_f32_ptr(m, &b->norm_ff1),
                               eps_enc, t_valid, d_enc, s.enc_h);
        uint64_t tb = roar_qtimer_now();
        tk_norm += tb - ta;
        roar_enc_swiglu_chunked_f32(
            m, &b->ff1_gate_w, &b->ff1_gate_b,
            &b->ff1_up_w, &b->ff1_up_b,
            &b->ff1_down_w, &b->ff1_down_b,
            s.enc_h, t_valid, s.enc_proj, s.enc_ff_scratch, allow_hmx, use_udma);
        roar_add_scaled_inplace_f32(s.enc_x, s.enc_proj, m->enc_ffn_scale, t_valid * d_enc);
        uint64_t tc = roar_qtimer_now();
        tk_ffn += tc - tb;

        /* 3b. Bidirectional RoPE + QK-Norm MHSA */
        roar_rms_norm_rows_f32(s.enc_x, roar_vec_f32_ptr(m, &b->norm_attn),
                               eps_enc, t_valid, d_enc, s.enc_h);
        ta = roar_qtimer_now();
        tk_norm += ta - tc;
        int f16_qkv_ok = 0;
#ifdef ROAR_DSP_HMX_F16_INC
        if (allow_hmx &&
            b->attn_q_w.dtype == ROAR_DTYPE_Q8_0 &&
            b->attn_k_w.dtype == ROAR_DTYPE_Q8_0 &&
            b->attn_v_w.dtype == ROAR_DTYPE_Q8_0) {
            roar_f16_q8_proj_t qkv_f16[3] = {
                { &b->attn_q_w, NULL, s.enc_q },
                { &b->attn_k_w, NULL, s.enc_k },
                { &b->attn_v_w, NULL, s.enc_v },
            };
            f16_qkv_ok = roar_hmx_q8_multi_gemm_f16(
                m->slab_va, m->n_slabs, s.enc_h, d_enc, t_valid, qkv_f16, 3u);
        }
#endif
        if (!f16_qkv_ok) {
            roar_mat_linear_f32(m, &b->attn_q_w, NULL, s.enc_h, t_valid, s.enc_q, allow_hmx, use_udma);
            roar_mat_linear_f32(m, &b->attn_k_w, NULL, s.enc_h, t_valid, s.enc_k, allow_hmx, use_udma);
            roar_mat_linear_f32(m, &b->attn_v_w, NULL, s.enc_h, t_valid, s.enc_v, allow_hmx, use_udma);
        }
        tb = roar_qtimer_now();
        tk_qkv += tb - ta;

        roar_rms_norm_heads_inplace_f32(s.enc_q, roar_vec_f32_ptr(m, &b->attn_q_norm),
                                        eps_enc, t_valid, nh_enc, hd_enc);
        roar_rms_norm_heads_inplace_f32(s.enc_k, roar_vec_f32_ptr(m, &b->attn_k_norm),
                                        eps_enc, t_valid, nh_enc, hd_enc);
        roar_apply_rope_neox_inplace_f32(s.enc_q, s.rope_cos, s.rope_sin,
                                         t_valid, nh_enc, hd_enc);
        roar_apply_rope_neox_inplace_f32(s.enc_k, s.rope_cos, s.rope_sin,
                                         t_valid, nh_enc, hd_enc);

        roar_enc_bidir_attn_f32(s.enc_q, s.enc_k, s.enc_v,
                                t_valid, nh_enc, hd_enc, s.enc_attn_out, allow_hmx_attn);
        tc = roar_qtimer_now();
        tk_attn += tc - tb;
        roar_mat_linear_f32(m, &b->attn_out_w, &b->attn_out_b,
                            s.enc_attn_out, t_valid, s.enc_proj, allow_hmx, use_udma);
        roar_add_scaled_inplace_f32(s.enc_x, s.enc_proj, 1.0f, t_valid * d_enc);
        ta = roar_qtimer_now();
        tk_qkv += ta - tc;

        /* 3c. Conformer Conv Module: PW1 -> GLU -> DW Conv1d + folded BN + SiLU -> PW2 */
        roar_rms_norm_rows_f32(s.enc_x, roar_vec_f32_ptr(m, &b->norm_conv),
                               eps_enc, t_valid, d_enc, s.enc_h);
        tb = roar_qtimer_now();
        tk_norm += tb - ta;
        roar_mat_linear_f32(m, &b->conv_pw1_w, &b->conv_pw1_b,
                            s.enc_h, t_valid, s.enc_conv_pw1, allow_hmx, use_udma);
        roar_glu_rows_f32(s.enc_conv_pw1, t_valid, d_enc, s.enc_conv_glu);
        roar_dw_conv1d_bn_silu_f32(
            s.enc_conv_glu,
            roar_vec_f32_ptr(m, &b->conv_dw_w),
            roar_vec_f32_ptr(m, &b->conv_dw_b),
            roar_vec_f32_ptr(m, &b->conv_bn_alpha),
            roar_vec_f32_ptr(m, &b->conv_bn_beta),
            t_valid, t_valid, d_enc, m->enc_conv_kernel, s.enc_conv_dw);
        roar_mat_linear_f32(m, &b->conv_pw2_w, &b->conv_pw2_b,
                            s.enc_conv_dw, t_valid, s.enc_proj, allow_hmx, use_udma);
        roar_add_scaled_inplace_f32(s.enc_x, s.enc_proj, 1.0f, t_valid * d_enc);
        tc = roar_qtimer_now();
        tk_conv += tc - tb;

        /* 3d. Half-step SwiGLU FF2 */
        roar_rms_norm_rows_f32(s.enc_x, roar_vec_f32_ptr(m, &b->norm_ff2),
                               eps_enc, t_valid, d_enc, s.enc_h);
        ta = roar_qtimer_now();
        tk_norm += ta - tc;
        roar_enc_swiglu_chunked_f32(
            m, &b->ff2_gate_w, &b->ff2_gate_b,
            &b->ff2_up_w, &b->ff2_up_b,
            &b->ff2_down_w, &b->ff2_down_b,
            s.enc_h, t_valid, s.enc_proj, s.enc_ff_scratch, allow_hmx, use_udma);
        roar_add_scaled_inplace_f32(s.enc_x, s.enc_proj, m->enc_ffn_scale, t_valid * d_enc);
        tb = roar_qtimer_now();
        tk_ffn += tb - ta;

        roar_enc_maybe_dump_f32(in, out, s.enc_x, t_valid * d_enc);
    }

    /* 4. Final norm + encoder->decoder projection (no bias) */
    uint64_t tf0 = roar_qtimer_now();
    roar_rms_norm_rows_f32(s.enc_x, roar_vec_f32_ptr(m, &m->enc_final_norm),
                           eps_enc, t_valid, d_enc, s.enc_h);
    uint64_t tf1 = roar_qtimer_now();
    tk_norm += tf1 - tf0;
    roar_mat_linear_f32(m, &m->enc_dec_proj, NULL, s.enc_h, t_valid, s.enc_dec, allow_hmx, use_udma);
    uint64_t t2 = roar_qtimer_now();
    tk_other += t2 - tf1;
    out->enc_us = roar_qtimer_us(t2 - t1);
    out->qkv_us = roar_qtimer_us(tk_qkv);
    out->attn_us = roar_qtimer_us(tk_attn);
    out->conv_us = roar_qtimer_us(tk_conv);
    out->ffn_us = roar_qtimer_us(tk_ffn);
    out->norm_us = roar_qtimer_us(tk_norm);
    out->other_us = roar_qtimer_us(tk_other);

    roar_enc_maybe_dump_f32(in, out, s.enc_dec, t_valid * d_dec);

    /* 5. One-shot Cross-KV precomputation directly into session slab FP16 head-major cache */
    size_t cross_layer_elems = (size_t)nh_dec * m->max_enc_frames * hd_dec;
    for (uint32_t l = 0u; l < m->dec_n_layers; l++) {
        const RoarCohereDecLayerDesc *db = &m->dec_layers[l];
        uint16_t *ck_l = s.cross_k + (size_t)l * cross_layer_elems;
        uint16_t *cv_l = s.cross_v + (size_t)l * cross_layer_elems;

        int f16_kv_ok = 0;
#ifdef ROAR_DSP_HMX_F16_INC
        if (allow_hmx &&
            db->cross_k_w.dtype == ROAR_DTYPE_Q8_0 &&
            db->cross_v_w.dtype == ROAR_DTYPE_Q8_0) {
            roar_f16_q8_proj_t kv_f16[2] = {
                { &db->cross_k_w, NULL, s.enc_k },
                { &db->cross_v_w, NULL, s.enc_v },
            };
            f16_kv_ok = roar_hmx_q8_multi_gemm_f16(
                m->slab_va, m->n_slabs, s.enc_dec, d_dec, t_valid, kv_f16, 2u);
        }
#endif
        if (!f16_kv_ok) {
            roar_mat_linear_f32(m, &db->cross_k_w, NULL, s.enc_dec, t_valid, s.enc_k, allow_hmx, use_udma);
            roar_mat_linear_f32(m, &db->cross_v_w, NULL, s.enc_dec, t_valid, s.enc_v, allow_hmx, use_udma);
        }
        roar_rms_norm_heads_inplace_f32(s.enc_k, roar_vec_f32_ptr(m, &db->cross_k_norm),
                                        eps_dec, t_valid, nh_dec, hd_dec);
        roar_dec_kv_store_f16(s.enc_k, ck_l, nh_dec, hd_dec, m->max_enc_frames, 0u, t_valid);
        roar_dec_kv_store_f16(s.enc_v, cv_l, nh_dec, hd_dec, m->max_enc_frames, 0u, t_valid);
    }
    uint64_t t3 = roar_qtimer_now();
    out->cross_kv_us = roar_qtimer_us(t3 - t2);
    out->t_valid = t_valid;
    out->hmx_used = (uint32_t)allow_hmx;
    out->status = 0;
    return 0;
}

#endif /* ROAR_COHERE_ENC_INC */
