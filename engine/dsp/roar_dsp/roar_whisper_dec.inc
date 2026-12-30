/* SPDX-License-Identifier: MIT
 * 100% DSP-Resident OpenAI Whisper Decoder (K = 1..16 tokens per RPC).
 * Included inside roar_dsp_skel.c after roar_whisper_enc.inc.
 * Matches engine/crates/roar-cpu/src/whisper/decoder.rs & fallback.rs 1:1.
 *
 * Output contract for normal greedy chunks:
 *   - out->tokens[0..n_generated) and out->token_logprobs[0..n_generated) include
 *     every sampled token of the chunk, INCLUDING eos_id when out->eos_hit == 1,
 *     so the host accumulates exact avg_logprob over all steps (matching roar-cpu).
 *   - Optional logits_dump_va receives raw pre-suppression logits for each step.
 * Output contract for ROAR_WDEC_FLAG_RETURN_LOGITS_ONLY:
 *   - Runs prompt_tokens[..prompt_len] forward (chunked <= 64 tok), updates self-KV,
 *     computes out->sot_no_speech_prob if in->sot_row_idx >= 0, copies raw last-row
 *     logits to logits_out[..vocab_size], and returns immediately (n_generated = 0).
 *
 * Zero libm imports; safe under -nostdlib -ffreestanding -ffinite-math-only.
 */
#ifndef ROAR_WHISPER_DEC_INC
#define ROAR_WHISPER_DEC_INC

#include <stddef.h>
#include <stdint.h>

#define ROAR_W_NEG_INF_MASK  (-1.0e30f)
#define ROAR_W_NEG_INF_CHECK (-1.0e29f)

/* Compute softmax(raw_logits)[no_speech_id] in HVX + double accumulation (zero libm imports). */
static float roar_whisper_no_speech_prob(
    const float *logits,
    uint32_t vocab_size,
    int32_t no_speech_id) {
    if (!logits || vocab_size == 0u || no_speech_id < 0 || (uint32_t)no_speech_id >= vocab_size) {
        return 0.0f;
    }
    uint32_t ns_idx = (uint32_t)no_speech_id;
    float max_l = logits[0];
    uint32_t i = 0u;
#if defined(__hexagon__) && defined(ROAR_HVX_HELPERS_DEFINED)
    if (vocab_size >= 64u) {
        const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7fffffff);
        HVX_Vector v0 = *(const HVX_UVector *)(const void *)logits;
        HVX_Vector v_max = Q6_V_vxor_VV(v0, Q6_V_vand_VV(Q6_Vw_vasr_VwR(v0, 31), v_abs_mask));
        for (i = 32u; i + 32u <= vocab_size; i += 32u) {
            HVX_Vector vx = *(const HVX_UVector *)(const void *)(logits + i);
            v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vxor_VV(vx, Q6_V_vand_VV(Q6_Vw_vasr_VwR(vx, 31), v_abs_mask)));
        }
        v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 64));
        v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 32));
        v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 16));
        v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 8));
        v_max = Q6_Vw_vmax_VwVw(v_max, Q6_V_vror_VR(v_max, 4));
        int32_t tmp[32] __attribute__((aligned(128)));
        *((HVX_Vector *)(void *)tmp) = v_max;
        uint32_t u = (uint32_t)tmp[0];
        if (u & 0x80000000u) u ^= 0x7fffffffu;
        max_l = rt_u32_to_f32(u);
    }
#endif
    for (; i < vocab_size; i++) {
        if (logits[i] > max_l) max_l = logits[i];
    }
    double sum = 0.0;
    double ns = (double)roar_expf(logits[ns_idx] - max_l);
    i = 0u;
#if defined(__hexagon__) && defined(ROAR_HVX_HELPERS_DEFINED)
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_ml = roar_hvx_vsplat_f32(max_l);
    HVX_Vector v_acc = v_zero;
    uint32_t flush = 0u;
    for (; i + 32u <= vocab_size; i += 32u) {
        HVX_Vector vx = *(const HVX_UVector *)(const void *)(logits + i);
        HVX_Vector vd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
            Q6_Vqf32_vadd_VsfVsf(vx, v_zero), Q6_Vqf32_vadd_VsfVsf(v_ml, v_zero)));
        HVX_Vector ve = roar_hvx_expf_le0_sf(vd);
        v_acc = Q6_Vqf32_vadd_Vqf32Vsf(v_acc, ve);
        flush++;
        if (flush == 64u) {
            sum += (double)roar_hvx_hsum_qf32(v_acc);
            v_acc = v_zero;
            flush = 0u;
        }
    }
    if (flush > 0u) sum += (double)roar_hvx_hsum_qf32(v_acc);
#endif
    for (; i < vocab_size; i++) {
        sum += (double)roar_expf(logits[i] - max_l);
    }
    return (sum > 0.0) ? ((float)ns / (float)sum) : 0.0f;
}

/* Mask suppress_tokens (+ optional begin_suppress_tokens) and compute fused greedy
 * HVX argmax + raw unscaled log_softmax[best_id] (HVX expf + double chunk sums, zero libm). */
static int32_t roar_whisper_argmax_and_logprob_raw(
    float *logits,
    uint32_t vocab_size,
    const int32_t *suppress_tokens,
    uint32_t n_suppress,
    const int32_t *begin_suppress_tokens,
    uint32_t n_begin_suppress,
    int apply_begin,
    float *lp_out) {
    if (n_suppress > ROAR_DSP_MAX_WHISPER_SUPPRESS) n_suppress = ROAR_DSP_MAX_WHISPER_SUPPRESS;
    if (suppress_tokens) {
        for (uint32_t i = 0u; i < n_suppress; i++) {
            int32_t id = suppress_tokens[i];
            if (id >= 0 && (uint32_t)id < vocab_size) {
                logits[(uint32_t)id] = ROAR_W_NEG_INF_MASK;
            }
        }
    }
    if (apply_begin && begin_suppress_tokens) {
        if (n_begin_suppress > ROAR_DSP_MAX_WHISPER_BEGIN_SUPPRESS) {
            n_begin_suppress = ROAR_DSP_MAX_WHISPER_BEGIN_SUPPRESS;
        }
        for (uint32_t i = 0u; i < n_begin_suppress; i++) {
            int32_t id = begin_suppress_tokens[i];
            if (id >= 0 && (uint32_t)id < vocab_size) {
                logits[(uint32_t)id] = ROAR_W_NEG_INF_MASK;
            }
        }
    }

    uint32_t best_id = 0u;
    float best_l = logits[0];
    uint32_t i = 1u;
#if defined(ROAR_HVX_HELPERS_DEFINED)
    if (vocab_size >= 32u) {
        const HVX_Vector v_zero = Q6_V_vzero();
        const HVX_Vector v_neg0 = Q6_V_vsplat_R((int32_t)0x80000000u);
        const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7fffffff);
        const HVX_Vector v_32 = Q6_V_vsplat_R(32);
        int32_t init_idxs[32] __attribute__((aligned(128)));
        for (uint32_t lane = 0u; lane < 32u; lane++) init_idxs[lane] = (int32_t)lane;
        HVX_Vector v_max_key = Q6_V_vsplat_R((int32_t)0x80000000u);
        HVX_Vector v_best_idx = v_zero;
        HVX_Vector v_cur_idx = *(const HVX_Vector *)(const void *)init_idxs;
        for (i = 0u; i + 32u <= vocab_size; i += 32u) {
            HVX_Vector vx = *(const HVX_UVector *)(const void *)(logits + i);
            HVX_Vector v_canon = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(vx, v_neg0), v_zero, vx);
            HVX_Vector vx_key = Q6_V_vxor_VV(
                v_canon, Q6_V_vand_VV(Q6_Vw_vasr_VwR(v_canon, 31), v_abs_mask));
            HVX_VectorPred q_gt = Q6_Q_vcmp_gt_VwVw(vx_key, v_max_key);
            v_max_key = Q6_V_vmux_QVV(q_gt, vx_key, v_max_key);
            v_best_idx = Q6_V_vmux_QVV(q_gt, v_cur_idx, v_best_idx);
            v_cur_idx = Q6_Vw_vadd_VwVw(v_cur_idx, v_32);
        }
        int32_t keys[32] __attribute__((aligned(128)));
        uint32_t idxs[32] __attribute__((aligned(128)));
        *((HVX_Vector *)(void *)keys) = v_max_key;
        *((HVX_Vector *)(void *)idxs) = v_best_idx;
        int32_t best_k = keys[0];
        best_id = idxs[0];
        for (uint32_t lane = 1u; lane < 32u; lane++) {
            if (keys[lane] > best_k || (keys[lane] == best_k && idxs[lane] < best_id)) {
                best_k = keys[lane];
                best_id = idxs[lane];
            }
        }
        best_l = logits[best_id];
    }
#endif
    for (; i < vocab_size; i++) {
        if (logits[i] > best_l) {
            best_l = logits[i];
            best_id = i;
        }
    }
    if (best_l <= ROAR_W_NEG_INF_CHECK) {
        *lp_out = ROAR_W_NEG_INF_MASK;
        return (int32_t)best_id;
    }
    double sum_exp = 0.0;
    i = 0u;
#if defined(__hexagon__) && defined(ROAR_HVX_HELPERS_DEFINED)
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_bl = roar_hvx_vsplat_f32(best_l);
    const HVX_Vector v_chk = roar_hvx_vsplat_f32(ROAR_W_NEG_INF_CHECK);
    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_chk_key = Q6_V_vxor_VV(v_chk, Q6_V_vand_VV(Q6_Vw_vasr_VwR(v_chk, 31), v_abs_mask));
    HVX_Vector v_acc = v_zero;
    uint32_t flush = 0u;
    for (; i + 32u <= vocab_size; i += 32u) {
        HVX_Vector vx = *(const HVX_UVector *)(const void *)(logits + i);
        HVX_Vector vx_key = Q6_V_vxor_VV(vx, Q6_V_vand_VV(Q6_Vw_vasr_VwR(vx, 31), v_abs_mask));
        HVX_VectorPred q_ok = Q6_Q_vcmp_gt_VwVw(vx_key, v_chk_key);
        HVX_Vector vd = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(
            Q6_Vqf32_vadd_VsfVsf(vx, v_zero), Q6_Vqf32_vadd_VsfVsf(v_bl, v_zero)));
        HVX_Vector ve = Q6_V_vmux_QVV(q_ok, roar_hvx_expf_le0_sf(vd), v_zero);
        v_acc = Q6_Vqf32_vadd_Vqf32Vsf(v_acc, ve);
        flush++;
        if (flush == 64u) {
            sum_exp += (double)roar_hvx_hsum_qf32(v_acc);
            v_acc = v_zero;
            flush = 0u;
        }
    }
    if (flush > 0u) sum_exp += (double)roar_hvx_hsum_qf32(v_acc);
#endif
    for (; i < vocab_size; i++) {
        float l = logits[i];
        if (l > ROAR_W_NEG_INF_CHECK) {
            sum_exp += (double)roar_expf(l - best_l);
        }
    }
    if (sum_exp <= 0.0) {
        *lp_out = ROAR_W_NEG_INF_MASK;
    } else {
        *lp_out = -roar_logf((float)sum_exp);
    }
    return (int32_t)best_id;
}

static inline int32_t roar_whisper_argmax_and_logprob(
    float *logits,
    uint32_t vocab_size,
    const RoarWhisperDecodeIn *in,
    int apply_begin,
    float *lp_out) {
    return roar_whisper_argmax_and_logprob_raw(
        logits, vocab_size,
        in->suppress_tokens, in->n_suppress,
        in->begin_suppress_tokens, in->n_begin_suppress,
        apply_begin, lp_out);
}

static ROAR_NOINLINE void roar_whisper_lm_head_row(
    const RoarWhisperModelDesc *m,
    const roar_whisper_session_ptrs_t *s,
    const float *x_row,
    int use_udma) {
    uint32_t dm = m->dec_d_model;
    roar_whisper_layernorm_rows_f32(
        x_row,
        roar_whisper_vec_ptr(m, &m->dec_final_norm_w),
        roar_whisper_vec_ptr(m, &m->dec_final_norm_b),
        m->norm_eps, 1u, dm, s->dec_h);

    if (m->dec_token_embd.dtype == ROAR_DTYPE_Q8_0) {
        const uint8_t *qs = roar_slab_ptr(
            m->slab_va, m->n_slabs, m->dec_token_embd.slab_id, m->dec_token_embd.qs_off);
        const uint16_t *sc = (const uint16_t *)roar_slab_ptr(
            m->slab_va, m->n_slabs, m->dec_token_embd.slab_id, m->dec_token_embd.sc_off);
        roar_q8_gemv_f32(qs, sc, m->dec_token_embd.rows, m->dec_token_embd.cols,
                         m->dec_token_embd.row_stride, m->dec_token_embd.sc_stride,
                         s->dec_h, NULL, s->dec_logits, use_udma);
    } else {
        roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &m->dec_token_embd,
                                NULL, s->dec_h, 1u, s->dec_logits, 0, use_udma);
    }
}

static ROAR_NOINLINE int32_t roar_whisper_dec_forward_chunk(
    const RoarWhisperModelDesc *m,
    const roar_whisper_session_ptrs_t *s,
    const int32_t *tokens,
    uint32_t n_tok,
    uint32_t past_len,
    uint32_t t_enc,
    int32_t local_sot_row,
    int compute_last_logits,
    int use_udma,
    int32_t no_speech_id,
    float *sot_ns_prob_out) {
    uint32_t dm = m->dec_d_model;
    uint32_t d_ff = m->dec_ffn_dim;
    uint32_t nh = m->dec_n_heads;
    uint32_t hd = m->dec_head_dim;
    float eps = m->norm_eps;
    uint32_t td = n_tok * dm;

    if (n_tok == 0u || n_tok > ROAR_WHISPER_DEC_CHUNK) return -20;
    if (past_len + n_tok > m->dec_max_ctx) return -21;

    const float *pos_emb = roar_whisper_vec_ptr(m, &m->dec_pos_emb);
    if (!pos_emb) return -22;

    /* 1. Token embedding + learned positional embedding */
    for (uint32_t t = 0u; t < n_tok; t++) {
        int32_t tok = tokens[t];
        if (tok < 0 || (uint32_t)tok >= m->vocab_size) return -23;
        float *dst = s->dec_x + (size_t)t * dm;
        if (m->dec_token_embd.dtype == ROAR_DTYPE_Q8_0) {
            roar_q8_embed_lookup_f32(&m->dec_token_embd, m->slab_va, m->n_slabs, (uint32_t)tok, dst);
        } else if (m->dec_token_embd.dtype == ROAR_DTYPE_F32) {
            const float *wf = (const float *)roar_slab_ptr(
                m->slab_va, m->n_slabs, m->dec_token_embd.slab_id, m->dec_token_embd.qs_off);
            if (!wf) return -24;
            uint32_t rs = m->dec_token_embd.row_stride / 4u;
            roar_copy_f32(dst, wf + (size_t)(uint32_t)tok * rs, dm);
        } else if (m->dec_token_embd.dtype == ROAR_DTYPE_F16) {
            const uint16_t *wh = (const uint16_t *)roar_slab_ptr(
                m->slab_va, m->n_slabs, m->dec_token_embd.slab_id, m->dec_token_embd.qs_off);
            const float *lut = roar_f16_lut();
            if (!wh || !lut) return -24;
            uint32_t rs = m->dec_token_embd.row_stride / 2u;
            const uint16_t *row = wh + (size_t)(uint32_t)tok * rs;
            for (uint32_t c = 0u; c < dm; c++) dst[c] = lut[row[c]];
        } else {
            return -25;
        }
        roar_add_scaled_inplace_f32(dst, pos_emb + (size_t)(past_len + t) * dm, 1.0f, dm);
    }

    size_t self_layer_elems = (size_t)nh * m->dec_max_ctx * hd;
    size_t cross_layer_elems = (size_t)nh * m->enc_max_pos * hd;

    /* 2. Decoder layers */
    for (uint32_t l = 0u; l < m->dec_n_layers; l++) {
        const RoarWhisperDecLayerDesc *b = &m->dec_layers[l];
        uint16_t *self_k_l = s->self_k + (size_t)l * self_layer_elems;
        uint16_t *self_v_l = s->self_v + (size_t)l * self_layer_elems;
        const uint16_t *cross_k_l = s->cross_k + (size_t)l * cross_layer_elems;
        const uint16_t *cross_v_l = s->cross_v + (size_t)l * cross_layer_elems;

        /* Causal self-attention */
        roar_whisper_layernorm_rows_f32(
            s->dec_x,
            roar_whisper_vec_ptr(m, &b->norm_self_w),
            roar_whisper_vec_ptr(m, &b->norm_self_b),
            eps, n_tok, dm, s->dec_h);
        if (!roar_q8_qkv_hvx_f32(
                m->slab_va, m->n_slabs,
                &b->self_q_w, roar_whisper_vec_ptr(m, &b->self_q_b), s->dec_q,
                &b->self_k_w, NULL,                                   s->dec_k,
                &b->self_v_w, roar_whisper_vec_ptr(m, &b->self_v_b), s->dec_v,
                s->dec_h, n_tok, use_udma)) {
            roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->self_q_w,
                                    roar_whisper_vec_ptr(m, &b->self_q_b),
                                    s->dec_h, n_tok, s->dec_q, 0, use_udma);
            roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->self_k_w,
                                    NULL, /* Whisper self K has no bias */
                                    s->dec_h, n_tok, s->dec_k, 0, use_udma);
            roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->self_v_w,
                                    roar_whisper_vec_ptr(m, &b->self_v_b),
                                    s->dec_h, n_tok, s->dec_v, 0, use_udma);
        }

        roar_dec_kv_store_f16(s->dec_k, self_k_l, nh, hd, m->dec_max_ctx, past_len, n_tok);
        roar_dec_kv_store_f16(s->dec_v, self_v_l, nh, hd, m->dec_max_ctx, past_len, n_tok);

        roar_dec_gqa_attn_f16(s->dec_q, self_k_l, self_v_l,
                              n_tok, past_len, m->dec_max_ctx,
                              nh, nh, hd, 1, past_len + n_tok, s->dec_attn);
        roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->self_out_w,
                                roar_whisper_vec_ptr(m, &b->self_out_b),
                                s->dec_attn, n_tok, s->dec_proj, 0, use_udma);
        roar_add_scaled_inplace_f32(s->dec_x, s->dec_proj, 1.0f, td);

        /* Cross-attention against precomputed FP16 cross KV */
        roar_whisper_layernorm_rows_f32(
            s->dec_x,
            roar_whisper_vec_ptr(m, &b->norm_cross_w),
            roar_whisper_vec_ptr(m, &b->norm_cross_b),
            eps, n_tok, dm, s->dec_h);
        roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->cross_q_w,
                                roar_whisper_vec_ptr(m, &b->cross_q_b),
                                s->dec_h, n_tok, s->dec_q, 0, use_udma);
        roar_dec_gqa_attn_f16(s->dec_q, cross_k_l, cross_v_l,
                              n_tok, 0u, m->enc_max_pos,
                              nh, nh, hd, 0, t_enc, s->dec_attn);
        roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->cross_out_w,
                                roar_whisper_vec_ptr(m, &b->cross_out_b),
                                s->dec_attn, n_tok, s->dec_proj, 0, use_udma);
        roar_add_scaled_inplace_f32(s->dec_x, s->dec_proj, 1.0f, td);

        /* FFN: fc1 (+bias) -> GELU(erf) -> fc2 (+bias) */
        roar_whisper_layernorm_rows_f32(
            s->dec_x,
            roar_whisper_vec_ptr(m, &b->norm_ffn_w),
            roar_whisper_vec_ptr(m, &b->norm_ffn_b),
            eps, n_tok, dm, s->dec_h);
        roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->ffn_fc1_w,
                                roar_whisper_vec_ptr(m, &b->ffn_fc1_b),
                                s->dec_h, n_tok, s->dec_ff, 0, use_udma);
        roar_whisper_gelu_erf_inplace_f32(s->dec_ff, n_tok * d_ff);
        roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->ffn_fc2_w,
                                roar_whisper_vec_ptr(m, &b->ffn_fc2_b),
                                s->dec_ff, n_tok, s->dec_proj, 0, use_udma);
        roar_add_scaled_inplace_f32(s->dec_x, s->dec_proj, 1.0f, td);
    }

    /* 3. Optional SOT no-speech probability (computed on raw unsuppressed logits) */
    int sot_is_last = (local_sot_row >= 0 && (uint32_t)local_sot_row == n_tok - 1u);
    if (local_sot_row >= 0 && (uint32_t)local_sot_row < n_tok && !sot_is_last) {
        const float *sot_x = s->dec_x + (size_t)(uint32_t)local_sot_row * dm;
        roar_whisper_lm_head_row(m, s, sot_x, use_udma);
        if (sot_ns_prob_out) {
            *sot_ns_prob_out = roar_whisper_no_speech_prob(s->dec_logits, m->vocab_size, no_speech_id);
        }
    }

    /* 4. Final logits on last row (reused for SOT if sot_is_last) */
    if (compute_last_logits || sot_is_last) {
        const float *last_x = s->dec_x + (size_t)(n_tok - 1u) * dm;
        roar_whisper_lm_head_row(m, s, last_x, use_udma);
        if (sot_is_last && sot_ns_prob_out) {
            *sot_ns_prob_out = roar_whisper_no_speech_prob(s->dec_logits, m->vocab_size, no_speech_id);
        }
    }
    return 0;
}

static ROAR_NOINLINE int32_t roar_whisper_prefill_prompt(
    const RoarWhisperModelDesc *m,
    const roar_whisper_session_ptrs_t *s,
    const int32_t *prompt_tokens,
    uint32_t prompt_len,
    uint32_t past_start,
    uint32_t t_enc,
    int32_t sot_row_idx,
    int32_t no_speech_id,
    int use_udma,
    float *sot_ns_prob_out) {
    if (prompt_len == 0u || prompt_len > ROAR_DSP_MAX_WHISPER_PROMPT) return -30;
    if (past_start + prompt_len > m->dec_max_ctx) return -31;

    for (uint32_t off = 0u; off < prompt_len; off += ROAR_WHISPER_DEC_CHUNK) {
        uint32_t ch = prompt_len - off;
        if (ch > ROAR_WHISPER_DEC_CHUNK) ch = ROAR_WHISPER_DEC_CHUNK;
        int is_last = (off + ch == prompt_len);
        int32_t local_sot = -1;
        if (sot_row_idx >= 0 &&
            (uint32_t)sot_row_idx >= off &&
            (uint32_t)sot_row_idx < off + ch) {
            local_sot = sot_row_idx - (int32_t)off;
        }
        int32_t rc = roar_whisper_dec_forward_chunk(
            m, s, prompt_tokens + off, ch, past_start + off, t_enc,
            local_sot, is_last, use_udma, no_speech_id, sot_ns_prob_out);
        if (rc != 0) return rc;
    }
    return 0;
}

/* ============================================================================
 * Method 10: roar_op_whisper_decode_chunk
 * ============================================================================ */

static int32_t roar_op_whisper_decode_chunk(
    const RoarWhisperDecodeIn *in,
    const RoarWhisperModelDesc *m,
    float *logits_out,
    uint32_t logits_out_cap_elems,
    RoarWhisperDecodeOut *out) {
    if (!in || !m || !out) return -1;
    roar_zero_bytes((uint8_t *)out, (uint32_t)sizeof(*out));

    roar_whisper_session_ptrs_t s;
    if (roar_whisper_session_layout(m, &s) != 0) {
        out->status = -2;
        return -2;
    }
    if (roar_whisper_bind_lane_kv(m, &s, in->lane_kv_va, in->lane_kv_bytes) != 0) {
        out->status = -2;
        return -2;
    }
    if (in->t_enc == 0u || in->t_enc > m->enc_max_pos) {
        out->status = -3;
        return -3;
    }

    int use_udma = (roar_udma_is_ready() && !(in->flags & ROAR_WDEC_FLAG_FORCE_NO_UDMA)) ? 1 : 0;
    int32_t no_speech_id = (in->no_speech_id >= 0) ? in->no_speech_id : m->no_speech_id;
    int return_logits_only = (in->flags & ROAR_WDEC_FLAG_RETURN_LOGITS_ONLY) ? 1 : 0;
    int first_chunk = (in->flags & ROAR_WDEC_FLAG_FIRST_CHUNK) ? 1 : 0;

    uint64_t t0 = roar_qtimer_now();
    uint32_t cur_n_past = first_chunk ? 0u : in->n_past;
    float sot_ns_prob = 0.0f;

    if (return_logits_only) {
        if (!logits_out || logits_out_cap_elems < m->vocab_size) {
            out->status = -4;
            return -4;
        }
        int32_t rc = roar_whisper_prefill_prompt(
            m, &s, in->prompt_tokens, in->prompt_len, cur_n_past, in->t_enc,
            in->sot_row_idx, no_speech_id, use_udma, &sot_ns_prob);
        if (rc != 0) {
            out->status = rc;
            return rc;
        }
        roar_copy_f32(logits_out, s.dec_logits, m->vocab_size);
        uint64_t t1 = roar_qtimer_now();
        out->new_n_past = cur_n_past + in->prompt_len;
        out->sot_no_speech_prob = sot_ns_prob;
        out->decode_us = roar_qtimer_us(t1 - t0);
        out->udma_used = (uint32_t)use_udma;
        out->logits_written_steps = 1u;
        out->status = 0;
        return 0;
    }

    if (in->max_steps == 0u || in->max_steps > ROAR_DSP_MAX_DECODE_CHUNK) {
        out->status = -5;
        return -5;
    }

    uint32_t n_gen = 0u;
    int32_t eos_hit = 0;

    for (uint32_t step = 0u; step < in->max_steps; step++) {
        int32_t rc = 0;
        if (step == 0u && first_chunk) {
            rc = roar_whisper_prefill_prompt(
                m, &s, in->prompt_tokens, in->prompt_len, 0u, in->t_enc,
                in->sot_row_idx, no_speech_id, use_udma, &sot_ns_prob);
            if (rc != 0) {
                out->status = rc;
                return rc;
            }
            cur_n_past = in->prompt_len;
        } else {
            int32_t tok;
            if (step == 0u) {
                if (in->prompt_len == 0u) {
                    out->status = -6;
                    return -6;
                }
                tok = in->prompt_tokens[0];
            } else {
                tok = out->tokens[n_gen - 1u];
            }
            if (cur_n_past + 1u > m->dec_max_ctx) break;
            rc = roar_whisper_dec_forward_chunk(
                m, &s, &tok, 1u, cur_n_past, in->t_enc,
                -1, 1, use_udma, no_speech_id, NULL);
            if (rc != 0) {
                out->status = rc;
                return rc;
            }
            cur_n_past += 1u;
        }

        /* Optional raw pre-suppression logits dump */
        if ((in->flags & ROAR_WDEC_FLAG_DUMP_LOGITS) && in->logits_dump_va != 0u) {
            uint64_t step_bytes = (uint64_t)m->vocab_size * sizeof(float);
            uint64_t off = (uint64_t)step * step_bytes;
            if (off + step_bytes <= in->logits_dump_cap) {
                float *dst = (float *)(uintptr_t)(in->logits_dump_va + off);
                roar_copy_f32(dst, s.dec_logits, m->vocab_size);
                out->logits_written_steps++;
            }
        }

        int apply_begin = (step == 0u && in->is_begin_step != 0u) ? 1 : 0;
        float lp = ROAR_W_NEG_INF_MASK;
        int32_t chosen = roar_whisper_argmax_and_logprob(
            s.dec_logits, m->vocab_size, in, apply_begin, &lp);

        out->tokens[n_gen] = chosen;
        out->token_logprobs[n_gen] = lp;
        n_gen++;

        if (chosen == in->eos_id) {
            eos_hit = 1;
            break;
        }
        if (cur_n_past + 1u > m->dec_max_ctx) break;
    }

    uint64_t t1 = roar_qtimer_now();
    out->n_generated = n_gen;
    out->new_n_past = cur_n_past;
    out->eos_hit = (uint32_t)eos_hit;
    out->sot_no_speech_prob = sot_ns_prob;
    out->decode_us = roar_qtimer_us(t1 - t0);
    out->udma_used = (uint32_t)use_udma;
    out->status = 0;
    return 0;
}

/* ============================================================================
 * Method 11: Multi-Lane Batched Whisper Decode (B = 1..ROAR_DSP_MAX_WHISPER_LANES)
 * ============================================================================ */

static ROAR_NOINLINE float *roar_whisper_dec_batch_lm_head(
    const RoarWhisperModelDesc *m,
    const roar_whisper_session_ptrs_t *s,
    uint32_t n_act,
    int allow_hmx,
    int use_udma) {
    uint32_t dm = m->dec_d_model;
    uint32_t vocab = m->vocab_size;
    if ((uint64_t)m->enc_max_pos * (uint64_t)m->enc_d_model < (uint64_t)n_act * (uint64_t)vocab) {
        return NULL;
    }
    roar_whisper_layernorm_rows_f32(
        s->dec_x,
        roar_whisper_vec_ptr(m, &m->dec_final_norm_w),
        roar_whisper_vec_ptr(m, &m->dec_final_norm_b),
        m->norm_eps, n_act, dm, s->dec_h);
    roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &m->dec_token_embd,
                            NULL, s->dec_h, n_act, s->enc_x, allow_hmx, use_udma);
    return s->enc_x;
}

static ROAR_NOINLINE int32_t roar_whisper_dec_forward_batch_1step(
    const RoarWhisperModelDesc *m,
    const roar_whisper_session_ptrs_t *s,
    const roar_whisper_lane_kv_ptrs_t *lane_kvs,
    const int32_t *tokens,
    const uint32_t *past_lens,
    const uint32_t *t_encs,
    uint32_t n_act,
    int allow_hmx,
    int use_udma) {
    if (n_act == 0u || n_act > ROAR_DSP_MAX_WHISPER_LANES) return -20;

    uint32_t dm = m->dec_d_model;
    uint32_t d_ff = m->dec_ffn_dim;
    uint32_t nh = m->dec_n_heads;
    uint32_t hd = m->dec_head_dim;
    float eps = m->norm_eps;
    uint32_t td = n_act * dm;

    const float *pos_emb = roar_whisper_vec_ptr(m, &m->dec_pos_emb);
    if (!pos_emb) return -22;

    int eff_hmx = (allow_hmx && n_act >= ROAR_HMX_MIN_BATCH) ? 1 : 0;

    /* 1. Token embedding + learned positional embedding for each active lane */
    for (uint32_t a = 0u; a < n_act; a++) {
        int32_t tok = tokens[a];
        if (tok < 0 || (uint32_t)tok >= m->vocab_size) return -23;
        if (past_lens[a] >= m->dec_max_ctx) return -21;
        float *dst = s->dec_x + (size_t)a * dm;
        if (m->dec_token_embd.dtype == ROAR_DTYPE_Q8_0) {
            roar_q8_embed_lookup_f32(&m->dec_token_embd, m->slab_va, m->n_slabs, (uint32_t)tok, dst);
        } else if (m->dec_token_embd.dtype == ROAR_DTYPE_F32) {
            const float *wf = (const float *)roar_slab_ptr(
                m->slab_va, m->n_slabs, m->dec_token_embd.slab_id, m->dec_token_embd.qs_off);
            if (!wf) return -24;
            uint32_t rs = m->dec_token_embd.row_stride / 4u;
            roar_copy_f32(dst, wf + (size_t)(uint32_t)tok * rs, dm);
        } else if (m->dec_token_embd.dtype == ROAR_DTYPE_F16) {
            const uint16_t *wh = (const uint16_t *)roar_slab_ptr(
                m->slab_va, m->n_slabs, m->dec_token_embd.slab_id, m->dec_token_embd.qs_off);
            const float *lut = roar_f16_lut();
            if (!wh || !lut) return -24;
            uint32_t rs = m->dec_token_embd.row_stride / 2u;
            const uint16_t *row = wh + (size_t)(uint32_t)tok * rs;
            for (uint32_t c = 0u; c < dm; c++) dst[c] = lut[row[c]];
        } else {
            return -25;
        }
        roar_add_scaled_inplace_f32(dst, pos_emb + (size_t)past_lens[a] * dm, 1.0f, dm);
    }

    size_t self_layer_elems = (size_t)nh * m->dec_max_ctx * hd;
    size_t cross_layer_elems = (size_t)nh * m->enc_max_pos * hd;

    uint16_t *self_k_ptrs[ROAR_DSP_MAX_WHISPER_LANES];
    uint16_t *self_v_ptrs[ROAR_DSP_MAX_WHISPER_LANES];
    const uint16_t *cross_k_ptrs[ROAR_DSP_MAX_WHISPER_LANES];
    const uint16_t *cross_v_ptrs[ROAR_DSP_MAX_WHISPER_LANES];
    uint32_t self_lens[ROAR_DSP_MAX_WHISPER_LANES];

    for (uint32_t a = 0u; a < n_act; a++) {
        self_lens[a] = past_lens[a] + 1u;
    }

    /* 2. Decoder layers */
    for (uint32_t l = 0u; l < m->dec_n_layers; l++) {
        const RoarWhisperDecLayerDesc *b = &m->dec_layers[l];
        size_t self_off = (size_t)l * self_layer_elems;
        size_t cross_off = (size_t)l * cross_layer_elems;
        for (uint32_t a = 0u; a < n_act; a++) {
            self_k_ptrs[a] = lane_kvs[a].self_k + self_off;
            self_v_ptrs[a] = lane_kvs[a].self_v + self_off;
            cross_k_ptrs[a] = lane_kvs[a].cross_k + cross_off;
            cross_v_ptrs[a] = lane_kvs[a].cross_v + cross_off;
        }

        /* Causal self-attention */
        roar_whisper_layernorm_rows_f32(
            s->dec_x,
            roar_whisper_vec_ptr(m, &b->norm_self_w),
            roar_whisper_vec_ptr(m, &b->norm_self_b),
            eps, n_act, dm, s->dec_h);
        if (eff_hmx || !roar_q8_qkv_hvx_f32(
                m->slab_va, m->n_slabs,
                &b->self_q_w, roar_whisper_vec_ptr(m, &b->self_q_b), s->dec_q,
                &b->self_k_w, NULL,                                   s->dec_k,
                &b->self_v_w, roar_whisper_vec_ptr(m, &b->self_v_b), s->dec_v,
                s->dec_h, n_act, use_udma)) {
            roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->self_q_w,
                                    roar_whisper_vec_ptr(m, &b->self_q_b),
                                    s->dec_h, n_act, s->dec_q, eff_hmx, use_udma);
            roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->self_k_w,
                                    NULL,
                                    s->dec_h, n_act, s->dec_k, eff_hmx, use_udma);
            roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->self_v_w,
                                    roar_whisper_vec_ptr(m, &b->self_v_b),
                                    s->dec_h, n_act, s->dec_v, eff_hmx, use_udma);
        }

        roar_dec_batch_kv_store_f16(s->dec_k, self_k_ptrs, past_lens, n_act, nh, hd, m->dec_max_ctx);
        roar_dec_batch_kv_store_f16(s->dec_v, self_v_ptrs, past_lens, n_act, nh, hd, m->dec_max_ctx);

        roar_dec_batch_gqa_attn_f16(
            s->dec_q,
            (const uint16_t *const *)self_k_ptrs,
            (const uint16_t *const *)self_v_ptrs,
            self_lens, n_act, m->dec_max_ctx, nh, nh, hd, s->dec_attn);

        roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->self_out_w,
                                roar_whisper_vec_ptr(m, &b->self_out_b),
                                s->dec_attn, n_act, s->dec_proj, eff_hmx, use_udma);
        roar_add_scaled_inplace_f32(s->dec_x, s->dec_proj, 1.0f, td);

        /* Cross-attention against per-lane precomputed FP16 cross KV */
        roar_whisper_layernorm_rows_f32(
            s->dec_x,
            roar_whisper_vec_ptr(m, &b->norm_cross_w),
            roar_whisper_vec_ptr(m, &b->norm_cross_b),
            eps, n_act, dm, s->dec_h);
        roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->cross_q_w,
                                roar_whisper_vec_ptr(m, &b->cross_q_b),
                                s->dec_h, n_act, s->dec_q, eff_hmx, use_udma);
        roar_dec_batch_gqa_attn_f16(
            s->dec_q, cross_k_ptrs, cross_v_ptrs,
            t_encs, n_act, m->enc_max_pos, nh, nh, hd, s->dec_attn);
        roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->cross_out_w,
                                roar_whisper_vec_ptr(m, &b->cross_out_b),
                                s->dec_attn, n_act, s->dec_proj, eff_hmx, use_udma);
        roar_add_scaled_inplace_f32(s->dec_x, s->dec_proj, 1.0f, td);

        /* FFN: fc1 (+bias) -> GELU(erf) -> fc2 (+bias) */
        roar_whisper_layernorm_rows_f32(
            s->dec_x,
            roar_whisper_vec_ptr(m, &b->norm_ffn_w),
            roar_whisper_vec_ptr(m, &b->norm_ffn_b),
            eps, n_act, dm, s->dec_h);
        roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->ffn_fc1_w,
                                roar_whisper_vec_ptr(m, &b->ffn_fc1_b),
                                s->dec_h, n_act, s->dec_ff, eff_hmx, use_udma);
        roar_whisper_gelu_erf_inplace_f32(s->dec_ff, n_act * d_ff);
        roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->ffn_fc2_w,
                                roar_whisper_vec_ptr(m, &b->ffn_fc2_b),
                                s->dec_ff, n_act, s->dec_proj, eff_hmx, use_udma);
        roar_add_scaled_inplace_f32(s->dec_x, s->dec_proj, 1.0f, td);
    }
    return 0;
}

static int32_t roar_op_whisper_decode_batch(
    const RoarWhisperDecodeBatchIn *in,
    const RoarWhisperModelDesc *m,
    RoarWhisperDecodeBatchOut *out) {
    if (!in || !m || !out) return -1;
    roar_zero_bytes((uint8_t *)out, (uint32_t)sizeof(*out));

    if (in->n_lanes == 0u || in->n_lanes > ROAR_DSP_MAX_WHISPER_LANES) {
        out->status = -2;
        return -2;
    }
    if (in->max_steps == 0u || in->max_steps > ROAR_DSP_MAX_DECODE_CHUNK) {
        out->status = -5;
        return -5;
    }
    if ((in->flags & (ROAR_WDEC_FLAG_DUMP_LOGITS | ROAR_WDEC_FLAG_RETURN_LOGITS_ONLY)) != 0u) {
        out->status = -4;
        return -4;
    }

    roar_whisper_session_ptrs_t s;
    if (roar_whisper_session_layout(m, &s) != 0) {
        out->status = -2;
        return -2;
    }

    uint32_t n_lanes = in->n_lanes;
    uint32_t dm = m->dec_d_model;
    uint32_t vocab = m->vocab_size;
    int first_chunk = (in->flags & ROAR_WDEC_FLAG_FIRST_CHUNK) ? 1 : 0;
    int use_udma = (roar_udma_is_ready() && !(in->flags & ROAR_WDEC_FLAG_FORCE_NO_UDMA)) ? 1 : 0;
    int allow_hmx = (roar_hmx_is_ready() && (in->flags & ROAR_WDEC_FLAG_ALLOW_HMX)) ? 1 : 0;
    int hmx_used = 0;
    int32_t no_speech_id = (in->no_speech_id >= 0) ? in->no_speech_id : m->no_speech_id;

    roar_whisper_lane_kv_ptrs_t lane_kvs[ROAR_DSP_MAX_WHISPER_LANES];
    uint32_t cur_n_past[ROAR_DSP_MAX_WHISPER_LANES];
    uint32_t lane_active[ROAR_DSP_MAX_WHISPER_LANES];
    roar_zero_bytes((uint8_t *)lane_kvs, (uint32_t)sizeof(lane_kvs));
    roar_zero_bytes((uint8_t *)cur_n_past, (uint32_t)sizeof(cur_n_past));
    roar_zero_bytes((uint8_t *)lane_active, (uint32_t)sizeof(lane_active));

    uint32_t init_n_act = 0u;
    uint32_t active_lanes[ROAR_DSP_MAX_WHISPER_LANES];
    roar_whisper_lane_kv_ptrs_t active_kvs[ROAR_DSP_MAX_WHISPER_LANES];
    int32_t step_tokens[ROAR_DSP_MAX_WHISPER_LANES];
    uint32_t step_past[ROAR_DSP_MAX_WHISPER_LANES];
    uint32_t step_t_enc[ROAR_DSP_MAX_WHISPER_LANES];

    uint32_t session_kv_users = 0u;
    uint64_t kv_range_lo[ROAR_DSP_MAX_WHISPER_LANES];
    uint64_t kv_range_hi[ROAR_DSP_MAX_WHISPER_LANES];
    uint32_t n_kv_ranges = 0u;

    for (uint32_t b = 0u; b < n_lanes; b++) {
        uint32_t act = (in->lane_active_mask >> b) & 1u;
        lane_active[b] = act;
        if (!act) continue;
        if (in->t_enc[b] == 0u || in->t_enc[b] > m->enc_max_pos) {
            out->status = -3;
            return -3;
        }
        if (in->lane_kv_va[b] == 0u) {
            if (session_kv_users > 0u) {
                out->status = -7;
                return -7;
            }
            session_kv_users++;
            lane_kvs[b].cross_k = s.cross_k;
            lane_kvs[b].cross_v = s.cross_v;
            lane_kvs[b].self_k  = s.self_k;
            lane_kvs[b].self_v  = s.self_v;
        } else {
            if (roar_whisper_carve_lane_kv(m, in->lane_kv_va[b], in->lane_kv_bytes[b], &lane_kvs[b]) != 0) {
                out->status = -2;
                return -2;
            }
            uint64_t lo = in->lane_kv_va[b];
            uint64_t hi = lo + (uint64_t)in->lane_kv_bytes[b];
            if (hi < lo) {
                out->status = -7;
                return -7;
            }
            for (uint32_t k = 0u; k < n_kv_ranges; k++) {
                if (lo < kv_range_hi[k] && kv_range_lo[k] < hi) {
                    out->status = -7;
                    return -7;
                }
            }
            kv_range_lo[n_kv_ranges] = lo;
            kv_range_hi[n_kv_ranges] = hi;
            n_kv_ranges++;
        }
        cur_n_past[b] = first_chunk ? 0u : in->n_past[b];
        if (!first_chunk && cur_n_past[b] > m->dec_max_ctx) {
            out->status = -21;
            return -21;
        }
        if (first_chunk) {
            if (in->prompt_len[b] == 0u || in->prompt_len[b] > ROAR_DSP_MAX_WHISPER_PROMPT) {
                out->status = -30;
                return -30;
            }
            if (in->prompt_len[b] > m->dec_max_ctx) {
                out->status = -31;
                return -31;
            }
        }
        active_lanes[init_n_act] = b;
        active_kvs[init_n_act] = lane_kvs[b];
        step_t_enc[init_n_act] = in->t_enc[b];
        init_n_act++;
    }

    uint64_t t0 = roar_qtimer_now();
    uint32_t start_step = 0u;

    if (first_chunk && init_n_act > 0u) {
        uint32_t common_prompt_len = in->prompt_len[active_lanes[0]];
        int32_t common_sot_row = in->sot_row_idx[active_lanes[0]];
        int same_prompt_shape = 1;
        for (uint32_t a = 1u; a < init_n_act; a++) {
            uint32_t b = active_lanes[a];
            if (in->prompt_len[b] != common_prompt_len || in->sot_row_idx[b] != common_sot_row) {
                same_prompt_shape = 0;
                break;
            }
        }

        if (same_prompt_shape && init_n_act >= 2u) {
            int eff_hmx = (allow_hmx && init_n_act >= ROAR_HMX_MIN_BATCH) ? 1 : 0;
            if (eff_hmx) hmx_used = 1;
            for (uint32_t p = 0u; p < common_prompt_len; p++) {
                for (uint32_t a = 0u; a < init_n_act; a++) {
                    step_tokens[a] = in->prompt_tokens[active_lanes[a]][p];
                    step_past[a] = p;
                }
                int32_t rc = roar_whisper_dec_forward_batch_1step(
                    m, &s, active_kvs, step_tokens, step_past, step_t_enc,
                    init_n_act, eff_hmx, use_udma);
                if (rc != 0) {
                    out->status = rc;
                    return rc;
                }
                int is_sot = (common_sot_row >= 0 && p == (uint32_t)common_sot_row);
                int is_last = (p == common_prompt_len - 1u);
                if (is_sot || is_last) {
                    float *lm_logits = roar_whisper_dec_batch_lm_head(
                        m, &s, init_n_act, eff_hmx, use_udma);
                    for (uint32_t a = 0u; a < init_n_act; a++) {
                        uint32_t b = active_lanes[a];
                        float *logits_a;
                        if (lm_logits) {
                            logits_a = lm_logits + (size_t)a * vocab;
                        } else {
                            roar_whisper_lm_head_row(m, &s, s.dec_x + (size_t)a * dm, use_udma);
                            logits_a = s.dec_logits;
                        }
                        if (is_sot) {
                            out->sot_no_speech_prob[b] = roar_whisper_no_speech_prob(
                                logits_a, vocab, no_speech_id);
                        }
                        if (is_last) {
                            int apply_begin = (in->is_begin_step[b] != 0u) ? 1 : 0;
                            float lp = ROAR_W_NEG_INF_MASK;
                            int32_t chosen = roar_whisper_argmax_and_logprob_raw(
                                logits_a, vocab,
                                in->suppress_tokens, in->n_suppress,
                                in->begin_suppress_tokens, in->n_begin_suppress,
                                apply_begin, &lp);
                            out->tokens[b][0] = chosen;
                            out->token_logprobs[b][0] = lp;
                            out->n_generated[b] = 1u;
                            if (chosen == in->eos_id) out->eos_hit[b] = 1u;
                        }
                    }
                }
            }
            for (uint32_t a = 0u; a < init_n_act; a++) {
                cur_n_past[active_lanes[a]] = common_prompt_len;
            }
        } else {
            /* Single active lane or varying prompt_len / sot_row_idx: per-lane prefill */
            uint16_t *orig_ck = s.cross_k, *orig_cv = s.cross_v;
            uint16_t *orig_sk = s.self_k,  *orig_sv = s.self_v;
            for (uint32_t a = 0u; a < init_n_act; a++) {
                uint32_t b = active_lanes[a];
                s.cross_k = lane_kvs[b].cross_k;
                s.cross_v = lane_kvs[b].cross_v;
                s.self_k  = lane_kvs[b].self_k;
                s.self_v  = lane_kvs[b].self_v;
                float sot_ns_prob = 0.0f;
                int32_t rc = roar_whisper_prefill_prompt(
                    m, &s, in->prompt_tokens[b], in->prompt_len[b], 0u, in->t_enc[b],
                    in->sot_row_idx[b], no_speech_id, use_udma, &sot_ns_prob);
                if (rc != 0) {
                    out->status = rc;
                    return rc;
                }
                cur_n_past[b] = in->prompt_len[b];
                out->sot_no_speech_prob[b] = sot_ns_prob;
                int apply_begin = (in->is_begin_step[b] != 0u) ? 1 : 0;
                float lp = ROAR_W_NEG_INF_MASK;
                int32_t chosen = roar_whisper_argmax_and_logprob_raw(
                    s.dec_logits, vocab,
                    in->suppress_tokens, in->n_suppress,
                    in->begin_suppress_tokens, in->n_begin_suppress,
                    apply_begin, &lp);
                out->tokens[b][0] = chosen;
                out->token_logprobs[b][0] = lp;
                out->n_generated[b] = 1u;
                if (chosen == in->eos_id) out->eos_hit[b] = 1u;
            }
            s.cross_k = orig_ck; s.cross_v = orig_cv;
            s.self_k  = orig_sk; s.self_v  = orig_sv;
        }
        start_step = 1u;
    }

    uint16_t *orig_ck = s.cross_k, *orig_cv = s.cross_v;
    uint16_t *orig_sk = s.self_k,  *orig_sv = s.self_v;

    for (uint32_t step = start_step; step < in->max_steps; step++) {
        uint32_t n_act = 0u;
        for (uint32_t b = 0u; b < n_lanes; b++) {
            if (!lane_active[b] || out->eos_hit[b] || cur_n_past[b] >= m->dec_max_ctx) continue;
            int32_t tok;
            if (step == 0u) {
                if (in->prompt_len[b] == 0u) {
                    out->status = -6;
                    return -6;
                }
                tok = in->prompt_tokens[b][0];
            } else {
                tok = out->tokens[b][out->n_generated[b] - 1u];
            }
            active_lanes[n_act] = b;
            active_kvs[n_act] = lane_kvs[b];
            step_tokens[n_act] = tok;
            step_past[n_act] = cur_n_past[b];
            step_t_enc[n_act] = in->t_enc[b];
            n_act++;
        }
        if (n_act == 0u) break;

        if (n_act == 1u) {
            uint32_t b = active_lanes[0];
            s.cross_k = lane_kvs[b].cross_k;
            s.cross_v = lane_kvs[b].cross_v;
            s.self_k  = lane_kvs[b].self_k;
            s.self_v  = lane_kvs[b].self_v;
            int32_t tok = step_tokens[0];
            int32_t rc = roar_whisper_dec_forward_chunk(
                m, &s, &tok, 1u, cur_n_past[b], in->t_enc[b],
                -1, 1, use_udma, no_speech_id, NULL);
            if (rc != 0) {
                out->status = rc;
                return rc;
            }
            int apply_begin = (step == 0u && in->is_begin_step[b] != 0u) ? 1 : 0;
            float lp = ROAR_W_NEG_INF_MASK;
            int32_t chosen = roar_whisper_argmax_and_logprob_raw(
                s.dec_logits, vocab,
                in->suppress_tokens, in->n_suppress,
                in->begin_suppress_tokens, in->n_begin_suppress,
                apply_begin, &lp);
            uint32_t ng = out->n_generated[b];
            out->tokens[b][ng] = chosen;
            out->token_logprobs[b][ng] = lp;
            out->n_generated[b] = ng + 1u;
            cur_n_past[b] += 1u;
            if (chosen == in->eos_id) out->eos_hit[b] = 1u;
        } else {
            int eff_hmx = (allow_hmx && n_act >= ROAR_HMX_MIN_BATCH) ? 1 : 0;
            if (eff_hmx) hmx_used = 1;
            int32_t rc = roar_whisper_dec_forward_batch_1step(
                m, &s, active_kvs, step_tokens, step_past, step_t_enc,
                n_act, eff_hmx, use_udma);
            if (rc != 0) {
                out->status = rc;
                return rc;
            }
            float *lm_logits = roar_whisper_dec_batch_lm_head(
                m, &s, n_act, eff_hmx, use_udma);
            for (uint32_t a = 0u; a < n_act; a++) {
                uint32_t b = active_lanes[a];
                float *logits_a;
                if (lm_logits) {
                    logits_a = lm_logits + (size_t)a * vocab;
                } else {
                    roar_whisper_lm_head_row(m, &s, s.dec_x + (size_t)a * dm, use_udma);
                    logits_a = s.dec_logits;
                }
                int apply_begin = (step == 0u && in->is_begin_step[b] != 0u) ? 1 : 0;
                float lp = ROAR_W_NEG_INF_MASK;
                int32_t chosen = roar_whisper_argmax_and_logprob_raw(
                    logits_a, vocab,
                    in->suppress_tokens, in->n_suppress,
                    in->begin_suppress_tokens, in->n_begin_suppress,
                    apply_begin, &lp);
                uint32_t ng = out->n_generated[b];
                out->tokens[b][ng] = chosen;
                out->token_logprobs[b][ng] = lp;
                out->n_generated[b] = ng + 1u;
                cur_n_past[b] += 1u;
                if (chosen == in->eos_id) out->eos_hit[b] = 1u;
            }
        }
    }

    s.cross_k = orig_ck; s.cross_v = orig_cv;
    s.self_k  = orig_sk; s.self_v  = orig_sv;

    uint64_t t1 = roar_qtimer_now();
    for (uint32_t b = 0u; b < n_lanes; b++) {
        out->new_n_past[b] = cur_n_past[b];
    }
    out->decode_us = roar_qtimer_us(t1 - t0);
    out->udma_used = (uint32_t)use_udma;
    out->hmx_used = (uint32_t)hmx_used;
    out->status = 0;
    return 0;
}

#endif /* ROAR_WHISPER_DEC_INC */