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
 * argmax + raw unscaled log_softmax[best_id] (HVX expf + double chunk sums, zero libm). */
static int32_t roar_whisper_argmax_and_logprob(
    float *logits,
    uint32_t vocab_size,
    const RoarWhisperDecodeIn *in,
    int apply_begin,
    float *lp_out) {
    uint32_t n_sup = in->n_suppress;
    if (n_sup > ROAR_DSP_MAX_WHISPER_SUPPRESS) n_sup = ROAR_DSP_MAX_WHISPER_SUPPRESS;
    for (uint32_t i = 0u; i < n_sup; i++) {
        int32_t id = in->suppress_tokens[i];
        if (id >= 0 && (uint32_t)id < vocab_size) {
            logits[(uint32_t)id] = ROAR_W_NEG_INF_MASK;
        }
    }
    if (apply_begin) {
        uint32_t n_bsup = in->n_begin_suppress;
        if (n_bsup > ROAR_DSP_MAX_WHISPER_BEGIN_SUPPRESS) n_bsup = ROAR_DSP_MAX_WHISPER_BEGIN_SUPPRESS;
        for (uint32_t i = 0u; i < n_bsup; i++) {
            int32_t id = in->begin_suppress_tokens[i];
            if (id >= 0 && (uint32_t)id < vocab_size) {
                logits[(uint32_t)id] = ROAR_W_NEG_INF_MASK;
            }
        }
    }

    uint32_t best_id = 0u;
    float best_l = logits[0];
    for (uint32_t i = 1u; i < vocab_size; i++) {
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
    uint32_t i = 0u;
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
        roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->self_q_w,
                                roar_whisper_vec_ptr(m, &b->self_q_b),
                                s->dec_h, n_tok, s->dec_q, 0, use_udma);
        roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->self_k_w,
                                NULL, /* Whisper self K has no bias */
                                s->dec_h, n_tok, s->dec_k, 0, use_udma);
        roar_mat_linear_raw_f32(m->slab_va, m->n_slabs, &b->self_v_w,
                                roar_whisper_vec_ptr(m, &b->self_v_b),
                                s->dec_h, n_tok, s->dec_v, 0, use_udma);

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

#endif /* ROAR_WHISPER_DEC_INC */