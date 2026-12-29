use roar_core::cancel::CancelCheck;
use roar_core::gguf::GgufFile;
use roar_core::{RoarError, RoarResult};

use crate::kernels::{self, QuantizedMatrix};
use crate::pool::CpuPool;

use super::ops::{add_inplace, gelu_erf_inplace, layer_norm_rows, LAYER_NORM_EPS};
use super::weights::{WhisperHParams, WhisperWeights};

/// Reusable KV caches and scratch buffers for the Whisper decoder.
pub struct DecoderState {
    pub dm: usize,
    pub max_ctx: usize,
    pub vocab_size: usize,

    // Per-layer caches:
    // self_k/v[l]: [max_ctx, d_model]
    // cross_k/v[l]: [t_enc, d_model]
    self_k: Vec<Vec<f32>>,
    self_v: Vec<Vec<f32>>,
    cross_k: Vec<Vec<f32>>,
    cross_v: Vec<Vec<f32>>,

    // Scratch buffers
    x: Vec<f32>,
    h: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    ff: Vec<f32>,
    pub logits: Vec<f32>,
    pub sot_logits: Vec<f32>,
    pub sample_scratch: Vec<f64>,
    xq: QuantizedMatrix,
    xq_ff: QuantizedMatrix,
}

impl DecoderState {
    pub fn new(hp: &WhisperHParams) -> Self {
        let dm = hp.dec_d_model;
        let max_ctx = hp.dec_max_target_positions;
        let n_layers = hp.dec_n_layers;
        let max_cross = hp.enc_max_source_positions;

        let self_k = (0..n_layers)
            .map(|_| vec![0.0f32; max_ctx * dm])
            .collect();
        let self_v = (0..n_layers)
            .map(|_| vec![0.0f32; max_ctx * dm])
            .collect();
        let cross_k = (0..n_layers)
            .map(|_| vec![0.0f32; max_cross * dm])
            .collect();
        let cross_v = (0..n_layers)
            .map(|_| vec![0.0f32; max_cross * dm])
            .collect();

        Self {
            dm,
            max_ctx,
            vocab_size: hp.dec_vocab_size,
            self_k,
            self_v,
            cross_k,
            cross_v,
            x: Vec::new(),
            h: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            attn_out: Vec::new(),
            proj_out: Vec::new(),
            ff: Vec::new(),
            logits: vec![0.0f32; hp.dec_vocab_size],
            sot_logits: vec![0.0f32; hp.dec_vocab_size],
            sample_scratch: Vec::new(),
            xq: QuantizedMatrix::new(),
            xq_ff: QuantizedMatrix::new(),
        }
    }

    fn ensure_cross_cap(&mut self, t_enc: usize) {
        let need = t_enc * self.dm;
        for ck in &mut self.cross_k {
            if ck.len() < need {
                ck.resize(need, 0.0);
            }
        }
        for cv in &mut self.cross_v {
            if cv.len() < need {
                cv.resize(need, 0.0);
            }
        }
    }

    fn ensure_tok_scratch(&mut self, n_tok: usize, hp: &WhisperHParams) {
        let td = n_tok * hp.dec_d_model;
        self.x.resize(td, 0.0);
        self.h.resize(td, 0.0);
        self.q.resize(td, 0.0);
        self.k.resize(td, 0.0);
        self.v.resize(td, 0.0);
        self.attn_out.resize(td, 0.0);
        self.proj_out.resize(td, 0.0);
        self.ff.resize(n_tok * hp.dec_ffn_dim, 0.0);
    }

    /// Precompute cross-attention K/V for all decoder layers from `enc_out` (`[t_enc, d_model]`).
    /// Computed once per 30 s chunk and reused across all decode steps AND fallback retries.
    pub fn precompute_cross_kv(
        &mut self,
        file: &GgufFile,
        pool: &CpuPool,
        hp: &WhisperHParams,
        w: &WhisperWeights,
        enc_out: &[f32],
        t_enc: usize,
        cancel: CancelCheck<'_>,
    ) -> RoarResult<()> {
        let d = hp.dec_d_model;
        let td = t_enc * d;
        self.ensure_cross_cap(t_enc);

        let needs_q8 = w
            .dec_blocks
            .iter()
            .any(|b| b.cross_k_w.needs_q8_activation() || b.cross_v_w.needs_q8_activation());
        if needs_q8 {
            kernels::quantize_matrix_q8_0(pool, &enc_out[..td], t_enc, d, &mut self.xq);
        }

        for (li, block) in w.dec_blocks.iter().enumerate() {
            if cancel.is_cancelled() {
                return Err(RoarError::cancelled());
            }
            block.cross_k_w.linear(
                file,
                pool,
                &enc_out[..td],
                &self.xq,
                None, // Whisper cross K has no bias
                t_enc,
                &mut self.cross_k[li][..td],
            );
            block.cross_v_w.linear(
                file,
                pool,
                &enc_out[..td],
                &self.xq,
                Some(&block.cross_v_b),
                t_enc,
                &mut self.cross_v[li][..td],
            );
        }
        Ok(())
    }

    /// Run decoder forward pass for `token_ids` starting at `past_len`.
    /// Updates self-KV cache at `[past_len .. past_len + token_ids.len())`.
    /// Populates `self.logits` with the last token's raw unscaled logits.
    /// If `capture_sot_row` is `Some(sot_idx)`, also populates `self.sot_logits`
    /// with the raw unscaled logits at row `sot_idx`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        file: &GgufFile,
        pool: &CpuPool,
        hp: &WhisperHParams,
        w: &WhisperWeights,
        token_ids: &[i32],
        past_len: usize,
        t_enc: usize,
        capture_sot_row: Option<usize>,
    ) -> RoarResult<()> {
        let n_tok = token_ids.len();
        if n_tok == 0 {
            return Err(RoarError::invalid_arg("whisper: empty decoder token_ids"));
        }
        if past_len + n_tok > self.max_ctx {
            return Err(RoarError::input_too_long(
                "whisper: decoder context window exceeded",
            ));
        }

        let d = hp.dec_d_model;
        let d_ff = hp.dec_ffn_dim;
        let n_heads = hp.dec_n_heads;
        let head_dim = hp.dec_head_dim;
        let td = n_tok * d;
        let cross_len = t_enc * d;

        self.ensure_tok_scratch(n_tok, hp);

        // Token embedding + learned positional embedding
        for (i, &tid) in token_ids.iter().enumerate() {
            if tid < 0 || (tid as usize) >= self.vocab_size {
                return Err(RoarError::invalid_arg(format!(
                    "whisper: token id {tid} out of range (vocab={})",
                    self.vocab_size
                )));
            }
            let pos = past_len + i;
            let row = &mut self.x[i * d..(i + 1) * d];
            w.dec_token_embd.embed_lookup(file, tid as usize, row);
            add_inplace(row, &w.dec_pos_emb[pos * d..(pos + 1) * d]);
        }

        for (li, block) in w.dec_blocks.iter().enumerate() {
            // 1. Causal self-attention
            layer_norm_rows(
                pool,
                &self.x[..td],
                &block.norm_self_w,
                &block.norm_self_b,
                LAYER_NORM_EPS,
                n_tok,
                d,
                &mut self.h[..td],
            );
            if block.self_q_w.needs_q8_activation()
                || block.self_k_w.needs_q8_activation()
                || block.self_v_w.needs_q8_activation()
            {
                kernels::quantize_matrix_q8_0(pool, &self.h[..td], n_tok, d, &mut self.xq);
            }
            block.self_q_w.linear(
                file,
                pool,
                &self.h[..td],
                &self.xq,
                Some(&block.self_q_b),
                n_tok,
                &mut self.q[..td],
            );
            block.self_k_w.linear(
                file,
                pool,
                &self.h[..td],
                &self.xq,
                None, // Whisper self K has no bias
                n_tok,
                &mut self.k[..td],
            );
            block.self_v_w.linear(
                file,
                pool,
                &self.h[..td],
                &self.xq,
                Some(&block.self_v_b),
                n_tok,
                &mut self.v[..td],
            );

            let kv_off = past_len * d;
            self.self_k[li][kv_off..kv_off + td].copy_from_slice(&self.k[..td]);
            self.self_v[li][kv_off..kv_off + td].copy_from_slice(&self.v[..td]);

            kernels::decoder_self_attn_gqa(
                pool,
                &self.q[..td],
                &self.self_k[li][..kv_off + td],
                &self.self_v[li][..kv_off + td],
                n_tok,
                past_len,
                n_heads,
                n_heads,
                head_dim,
                &mut self.attn_out[..td],
            );

            if block.self_out_w.needs_q8_activation() {
                kernels::quantize_matrix_q8_0(pool, &self.attn_out[..td], n_tok, d, &mut self.xq);
            }
            block.self_out_w.linear(
                file,
                pool,
                &self.attn_out[..td],
                &self.xq,
                Some(&block.self_out_b),
                n_tok,
                &mut self.proj_out[..td],
            );
            add_inplace(&mut self.x[..td], &self.proj_out[..td]);

            // 2. Cross-attention against precomputed cross KV
            layer_norm_rows(
                pool,
                &self.x[..td],
                &block.norm_cross_w,
                &block.norm_cross_b,
                LAYER_NORM_EPS,
                n_tok,
                d,
                &mut self.h[..td],
            );
            if block.cross_q_w.needs_q8_activation() {
                kernels::quantize_matrix_q8_0(pool, &self.h[..td], n_tok, d, &mut self.xq);
            }
            block.cross_q_w.linear(
                file,
                pool,
                &self.h[..td],
                &self.xq,
                Some(&block.cross_q_b),
                n_tok,
                &mut self.q[..td],
            );
            kernels::decoder_cross_attn(
                pool,
                &self.q[..td],
                &self.cross_k[li][..cross_len],
                &self.cross_v[li][..cross_len],
                n_tok,
                t_enc,
                n_heads,
                head_dim,
                &mut self.attn_out[..td],
            );
            if block.cross_out_w.needs_q8_activation() {
                kernels::quantize_matrix_q8_0(pool, &self.attn_out[..td], n_tok, d, &mut self.xq);
            }
            block.cross_out_w.linear(
                file,
                pool,
                &self.attn_out[..td],
                &self.xq,
                Some(&block.cross_out_b),
                n_tok,
                &mut self.proj_out[..td],
            );
            add_inplace(&mut self.x[..td], &self.proj_out[..td]);

            // 3. FFN: fc2(GELU_erf(fc1(LN(x))))
            layer_norm_rows(
                pool,
                &self.x[..td],
                &block.norm_ffn_w,
                &block.norm_ffn_b,
                LAYER_NORM_EPS,
                n_tok,
                d,
                &mut self.h[..td],
            );
            if block.ffn_fc1_w.needs_q8_activation() {
                kernels::quantize_matrix_q8_0(pool, &self.h[..td], n_tok, d, &mut self.xq);
            }
            block.ffn_fc1_w.linear(
                file,
                pool,
                &self.h[..td],
                &self.xq,
                Some(&block.ffn_fc1_b),
                n_tok,
                &mut self.ff[..n_tok * d_ff],
            );
            gelu_erf_inplace(pool, &mut self.ff[..n_tok * d_ff]);
            if block.ffn_fc2_w.needs_q8_activation() {
                kernels::quantize_matrix_q8_0(
                    pool,
                    &self.ff[..n_tok * d_ff],
                    n_tok,
                    d_ff,
                    &mut self.xq_ff,
                );
            }
            block.ffn_fc2_w.linear(
                file,
                pool,
                &self.ff[..n_tok * d_ff],
                &self.xq_ff,
                Some(&block.ffn_fc2_b),
                n_tok,
                &mut self.proj_out[..td],
            );
            add_inplace(&mut self.x[..td], &self.proj_out[..td]);
        }

        // Final LayerNorm + tied token_embd LM head on last row (and SOT row if requested)
        layer_norm_rows(
            pool,
            &self.x[..td],
            &w.dec_final_norm_w,
            &w.dec_final_norm_b,
            LAYER_NORM_EPS,
            n_tok,
            d,
            &mut self.h[..td],
        );

        let last_off = (n_tok - 1) * d;
        let last_row = &self.h[last_off..last_off + d];
        if w.dec_token_embd.needs_q8_activation() {
            kernels::quantize_matrix_q8_0(pool, last_row, 1, d, &mut self.xq);
        }
        w.dec_token_embd
            .linear(file, pool, last_row, &self.xq, None, 1, &mut self.logits);

        if let Some(sot_idx) = capture_sot_row {
            if sot_idx == n_tok - 1 {
                self.sot_logits.copy_from_slice(&self.logits);
            } else if sot_idx < n_tok {
                let sot_off = sot_idx * d;
                let sot_row = &self.h[sot_off..sot_off + d];
                if w.dec_token_embd.needs_q8_activation() {
                    kernels::quantize_matrix_q8_0(pool, sot_row, 1, d, &mut self.xq);
                }
                w.dec_token_embd.linear(
                    file,
                    pool,
                    sot_row,
                    &self.xq,
                    None,
                    1,
                    &mut self.sot_logits,
                );
            }
        }

        Ok(())
    }

    /// Run single-token SOT pass using precomputed cross-KV to detect spoken language.
    /// Returns `(lang_token_id, lang_code)`.
    pub fn detect_language(
        &mut self,
        file: &GgufFile,
        pool: &CpuPool,
        hp: &WhisperHParams,
        w: &WhisperWeights,
        t_enc: usize,
        lang_codes: &[String],
        lang_token_ids: &[i32],
    ) -> RoarResult<(i32, String)> {
        let sot = hp.decoder_start_token_id;
        self.forward(file, pool, hp, w, &[sot], 0, t_enc, None)?;

        let mut best_val = f32::NEG_INFINITY;
        let mut best_idx: Option<usize> = None;
        for (i, &id) in lang_token_ids.iter().enumerate() {
            if id >= 0 && (id as usize) < self.logits.len() {
                let v = self.logits[id as usize];
                if v > best_val {
                    best_val = v;
                    best_idx = Some(i);
                }
            }
        }
        let idx = best_idx.ok_or_else(|| {
            RoarError::failed("whisper: could not resolve a decoder language token")
        })?;
        Ok((lang_token_ids[idx], lang_codes[idx].clone()))
    }
}
