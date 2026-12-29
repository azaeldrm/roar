/* SPDX-License-Identifier: MIT
 * 100% DSP-Resident Chunked Autoregressive Cohere Decoder (K = 1..16 tokens per RPC).
 * Included inside roar_dsp_skel.c after roar_cohere_enc.inc.
 * Matches engine/crates/roar-cpu/src/cohere/decoder.rs 1:1.
 */
#ifndef ROAR_COHERE_DEC_INC
#define ROAR_COHERE_DEC_INC

#include <stddef.h>
#include <stdint.h>

static ROAR_NOINLINE int32_t roar_dec_forward_f32(
    const RoarCohereModelDesc *m,
    const roar_cohere_session_ptrs_t *s,
    const int32_t *tokens,
    uint32_t n_tok,
    uint32_t past_len,
    uint32_t t_valid,
    int use_udma) {
    uint32_t dm = m->dec_d_model;
    uint32_t d_ff = m->dec_d_ff;
    uint32_t nh = m->dec_n_heads;
    uint32_t n_kv = m->dec_n_kv_heads;
    uint32_t hd = m->dec_head_dim;
    float eps = m->dec_rms_eps;

    if (n_tok == 0u || n_tok > ROAR_DSP_MAX_PROMPT_LEN) return -1;
    if (past_len + n_tok > m->max_ctx) return -2;

    /* Token embedding lookup (handles Q8_0 and F32 cleanly) */
    for (uint32_t t = 0u; t < n_tok; t++) {
        int32_t tok = tokens[t];
        if (tok < 0 || (uint32_t)tok >= m->vocab_size) return -3;
        float *dst = s->dec_x + (size_t)t * dm;
        if (m->dec_embed.dtype == ROAR_DTYPE_Q8_0) {
            roar_q8_embed_lookup_f32(&m->dec_embed, m->slab_va, m->n_slabs, (uint32_t)tok, dst);
        } else if (m->dec_embed.dtype == ROAR_DTYPE_F32) {
            const float *wf = (const float *)roar_slab_ptr(
                m->slab_va, m->n_slabs, m->dec_embed.slab_id, m->dec_embed.qs_off);
            if (!wf) return -4;
            uint32_t rs = m->dec_embed.row_stride / 4u;
            roar_copy_f32(dst, wf + (size_t)(uint32_t)tok * rs, dm);
        } else {
            return -5;
        }
    }

    roar_fill_rope_tables_f32(m->dec_rope_theta, hd, past_len, n_tok,
                              s->dec_rope_cos, s->dec_rope_sin);

    size_t self_layer_elems = (size_t)n_kv * m->max_ctx * hd;
    size_t cross_layer_elems = (size_t)nh * m->max_enc_frames * hd;
    float *gate = s->dec_ff_scratch;
    float *up = s->dec_ff_scratch + (size_t)n_tok * d_ff;

    for (uint32_t l = 0u; l < m->dec_n_layers; l++) {
        const RoarCohereDecLayerDesc *b = &m->dec_layers[l];
        uint16_t *self_k_l = s->self_k + (size_t)l * self_layer_elems;
        uint16_t *self_v_l = s->self_v + (size_t)l * self_layer_elems;
        const uint16_t *cross_k_l = s->cross_k + (size_t)l * cross_layer_elems;
        const uint16_t *cross_v_l = s->cross_v + (size_t)l * cross_layer_elems;

        /* 1. Causal self-attention (GQA 8Q/4KV, hd=128, no bias) */
        roar_rms_norm_rows_f32(s->dec_x, roar_vec_f32_ptr(m, &b->norm_self),
                               eps, n_tok, dm, s->dec_h);
        roar_mat_linear_f32(m, &b->self_q_w, NULL, s->dec_h, n_tok, s->dec_q, 0, use_udma);
        roar_mat_linear_f32(m, &b->self_k_w, NULL, s->dec_h, n_tok, s->dec_k, 0, use_udma);
        roar_mat_linear_f32(m, &b->self_v_w, NULL, s->dec_h, n_tok, s->dec_v, 0, use_udma);

        roar_rms_norm_heads_inplace_f32(s->dec_q, roar_vec_f32_ptr(m, &b->self_q_norm),
                                        eps, n_tok, nh, hd);
        roar_rms_norm_heads_inplace_f32(s->dec_k, roar_vec_f32_ptr(m, &b->self_k_norm),
                                        eps, n_tok, n_kv, hd);
        roar_apply_rope_neox_inplace_f32(s->dec_q, s->dec_rope_cos, s->dec_rope_sin,
                                         n_tok, nh, hd);
        roar_apply_rope_neox_inplace_f32(s->dec_k, s->dec_rope_cos, s->dec_rope_sin,
                                         n_tok, n_kv, hd);

        roar_dec_kv_store_f16(s->dec_k, self_k_l, n_kv, hd, m->max_ctx, past_len, n_tok);
        roar_dec_kv_store_f16(s->dec_v, self_v_l, n_kv, hd, m->max_ctx, past_len, n_tok);

        roar_dec_gqa_attn_f16(s->dec_q, self_k_l, self_v_l,
                              n_tok, past_len, m->max_ctx,
                              nh, n_kv, hd, 1, past_len + n_tok, s->dec_attn);
        roar_mat_linear_f32(m, &b->self_out_w, NULL, s->dec_attn, n_tok, s->dec_proj, 0, use_udma);
        roar_add_scaled_inplace_f32(s->dec_x, s->dec_proj, 1.0f, n_tok * dm);

        /* 2. Cross-attention (MHA 8Q/8KV, hd=128, no bias, NO RoPE) */
        roar_rms_norm_rows_f32(s->dec_x, roar_vec_f32_ptr(m, &b->norm_cross),
                               eps, n_tok, dm, s->dec_h);
        roar_mat_linear_f32(m, &b->cross_q_w, NULL, s->dec_h, n_tok, s->dec_q, 0, use_udma);
        roar_rms_norm_heads_inplace_f32(s->dec_q, roar_vec_f32_ptr(m, &b->cross_q_norm),
                                        eps, n_tok, nh, hd);
        roar_dec_gqa_attn_f16(s->dec_q, cross_k_l, cross_v_l,
                              n_tok, 0u, m->max_enc_frames,
                              nh, nh, hd, 0, t_valid, s->dec_attn);
        roar_mat_linear_f32(m, &b->cross_out_w, NULL, s->dec_attn, n_tok, s->dec_proj, 0, use_udma);
        roar_add_scaled_inplace_f32(s->dec_x, s->dec_proj, 1.0f, n_tok * dm);

        /* 3. SwiGLU FFN (no bias) */
        roar_rms_norm_rows_f32(s->dec_x, roar_vec_f32_ptr(m, &b->norm_ff),
                               eps, n_tok, dm, s->dec_h);
        roar_mat_linear_f32(m, &b->ff_gate_w, NULL, s->dec_h, n_tok, gate, 0, use_udma);
        roar_mat_linear_f32(m, &b->ff_up_w,   NULL, s->dec_h, n_tok, up,   0, use_udma);
        roar_swiglu_split_inplace_f32(gate, up, n_tok * d_ff);
        roar_mat_linear_f32(m, &b->ff_down_w, NULL, gate, n_tok, s->dec_proj, 0, use_udma);
        roar_add_scaled_inplace_f32(s->dec_x, s->dec_proj, 1.0f, n_tok * dm);
    }

    /* Final RMSNorm on last token only -> tied LM head */
    const float *last_in = s->dec_x + (size_t)(n_tok - 1u) * dm;
    roar_rms_norm_rows_f32(last_in, roar_vec_f32_ptr(m, &m->dec_final_norm),
                           eps, 1u, dm, s->dec_h);

    if (m->dec_embed.dtype == ROAR_DTYPE_Q8_0) {
        const uint8_t *qs = roar_slab_ptr(
            m->slab_va, m->n_slabs, m->dec_embed.slab_id, m->dec_embed.qs_off);
        const uint16_t *sc = (const uint16_t *)roar_slab_ptr(
            m->slab_va, m->n_slabs, m->dec_embed.slab_id, m->dec_embed.sc_off);
        roar_q8_gemv_f32(qs, sc, m->dec_embed.rows, m->dec_embed.cols,
                         m->dec_embed.row_stride, m->dec_embed.sc_stride,
                         s->dec_h, NULL, s->dec_logits, use_udma);
    } else {
        roar_mat_linear_f32(m, &m->dec_embed, NULL, s->dec_h, 1u, s->dec_logits, 0, use_udma);
    }
    return 0;
}

static int32_t roar_op_cohere_decode_chunk(
    const RoarCohereDecodeIn *in,
    const RoarCohereModelDesc *m,
    const uint8_t *boost_bytes,
    uint32_t boost_bytes_len,
    RoarCohereDecodeOut *out) {
    if (!in || !m || !out) return -1;
    roar_zero_bytes((uint8_t *)out, (uint32_t)sizeof(*out));

    if (m->dec_n_layers > ROAR_DSP_MAX_DEC_LAYERS) {
        out->status = -1;
        return -1;
    }
    if (in->t_valid == 0u || in->t_valid > m->max_enc_frames) {
        out->status = -2;
        return -2;
    }
    if (in->max_steps == 0u || in->max_steps > ROAR_DSP_MAX_DECODE_CHUNK) {
        out->status = -3;
        return -3;
    }

    uint32_t max_ctx = (in->max_ctx == 0u || in->max_ctx > m->max_ctx) ? m->max_ctx : in->max_ctx;

    roar_cohere_session_ptrs_t s;
    if (roar_cohere_session_layout(m, &s) != 0) {
        out->status = -4;
        return -4;
    }

    if (in->flags & ROAR_DEC_FLAG_UPLOAD_BOOST) {
        int32_t urc = roar_phrase_boost_upload(
            boost_bytes, boost_bytes_len, s.boost_hdr, s.boost_nodes, s.boost_edges);
        if (urc != 0) {
            out->status = -10 + urc;
            return out->status;
        }
        /* Ensure bitset starts cleanly zeroed for a fresh trie upload. */
        for (uint32_t i = 0u; i < s.boost_seen_words; i++) s.boost_seen_bits[i] = 0u;
    }

    int use_udma = (roar_udma_is_ready() && !(in->flags & ROAR_DEC_FLAG_FORCE_NO_UDMA)) ? 1 : 0;
    int use_boost = (in->flags & ROAR_DEC_FLAG_USE_BOOST) ? 1 : 0;

    roar_phrase_boost_scratch_t pb_scratch;
    pb_scratch.seen_bits = s.boost_seen_bits;
    pb_scratch.seen_words = s.boost_seen_words;
    pb_scratch.touched_tok = s.boost_touched_tok;
    pb_scratch.touched_val = s.boost_touched_val;
    pb_scratch.touched_cap = s.boost_touched_cap;

    uint64_t t0 = roar_qtimer_now();
    uint32_t cur_n_past = (in->flags & ROAR_DEC_FLAG_FIRST_CHUNK) ? 0u : in->n_past;
    uint32_t boost_state = in->boost_state;
    uint32_t n_gen = 0u;
    int32_t eos_hit = 0;

    for (uint32_t step = 0u; step < in->max_steps; step++) {
        int32_t rc = 0;
        if (step == 0u && (in->flags & ROAR_DEC_FLAG_FIRST_CHUNK)) {
            if (in->prompt_len == 0u || in->prompt_len > ROAR_DSP_MAX_PROMPT_LEN ||
                in->prompt_len + 1u > max_ctx) {
                out->status = -5;
                return -5;
            }
            rc = roar_dec_forward_f32(m, &s, in->prompt_tokens, in->prompt_len,
                                      0u, in->t_valid, use_udma);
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
            if (cur_n_past + 1u >= max_ctx) break;
            rc = roar_dec_forward_f32(m, &s, &tok, 1u, cur_n_past, in->t_valid, use_udma);
            if (rc != 0) {
                out->status = rc;
                return rc;
            }
            cur_n_past += 1u;
        }

        /* Optional pre-boost logits dump */
        if ((in->flags & ROAR_DEC_FLAG_DUMP_LOGITS) && in->logits_dump_va != 0u) {
            uint64_t step_bytes = (uint64_t)m->vocab_size * sizeof(float);
            uint64_t off = (uint64_t)step * step_bytes;
            if (off + step_bytes <= in->logits_dump_cap) {
                float *dst = (float *)(uintptr_t)(in->logits_dump_va + off);
                roar_copy_f32(dst, s.dec_logits, m->vocab_size);
                out->logits_written_steps++;
            }
        }

        int32_t chosen;
        if (use_boost) {
            chosen = roar_phrase_boost_pick(
                s.dec_logits, m->vocab_size, in->eos_id,
                s.boost_hdr, s.boost_nodes, s.boost_edges,
                &boost_state, &pb_scratch);
        } else {
            chosen = roar_argmax_f32(s.dec_logits, m->vocab_size);
        }

        if (chosen == in->eos_id) {
            eos_hit = 1;
            break;
        }
        out->tokens[n_gen++] = chosen;
        if (cur_n_past + 1u >= max_ctx) break;
    }

    uint64_t t1 = roar_qtimer_now();
    out->n_generated = n_gen;
    out->new_n_past = cur_n_past;
    out->new_boost_state = boost_state;
    out->eos_hit = (uint32_t)eos_hit;
    out->decode_us = roar_qtimer_us(t1 - t0);
    out->udma_used = (uint32_t)use_udma;
    out->status = 0;
    return 0;
}

#endif /* ROAR_COHERE_DEC_INC */
