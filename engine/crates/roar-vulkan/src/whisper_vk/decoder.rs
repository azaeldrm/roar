use roar_core::cancel::CancelCheck;
use roar_core::{RoarError, RoarResult};
use roar_cpu::whisper::ops::LAYER_NORM_EPS;
use roar_cpu::whisper::weights::WhisperHParams;

use crate::vk::buffer::{alloc_buffer_raw, free_buffer, read_device_buffer, BufKind, VkBuf};
use crate::vk::VkContext;

use super::ops;
use super::weights::GpuWhisperWeights;

pub struct GpuWhisperDecoderState {
    pub dm: usize,
    pub max_ctx: usize,
    pub vocab_size: usize,

    self_k: Vec<VkBuf>,
    self_v: Vec<VkBuf>,
    cross_k: Vec<VkBuf>,
    cross_v: Vec<VkBuf>,
    cross_cap: usize,

    x: VkBuf,
    h: VkBuf,
    q: VkBuf,
    k: VkBuf,
    v: VkBuf,
    attn_out: VkBuf,
    ff: VkBuf,
    logits_gpu: VkBuf,
    sot_logits_gpu: VkBuf,
    pub logits: Vec<f32>,
    pub sot_logits: Vec<f32>,
    pub sample_scratch: Vec<f64>,
    xq_qs: VkBuf,
    xq_sc: VkBuf,
}

impl GpuWhisperDecoderState {
    pub fn new(ctx: &VkContext, hp: &WhisperHParams) -> RoarResult<Self> {
        let dm = hp.dec_d_model;
        let max_ctx = hp.dec_max_target_positions;
        let n_layers = hp.dec_n_layers;
        let cross_cap = hp.enc_max_source_positions.max(1);

        let mut self_k = Vec::with_capacity(n_layers);
        let mut self_v = Vec::with_capacity(n_layers);
        let mut cross_k = Vec::with_capacity(n_layers);
        let mut cross_v = Vec::with_capacity(n_layers);

        for _ in 0..n_layers {
            self_k.push(alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, max_ctx * dm * 4, BufKind::Device)?);
            self_v.push(alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, max_ctx * dm * 4, BufKind::Device)?);
            cross_k.push(alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, cross_cap * dm * 4, BufKind::Device)?);
            cross_v.push(alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, cross_cap * dm * 4, BufKind::Device)?);
        }

        let logits_gpu = alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, hp.dec_vocab_size * 4, BufKind::Device)?;
        let sot_logits_gpu = alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, hp.dec_vocab_size * 4, BufKind::Device)?;

        Ok(Self {
            dm,
            max_ctx,
            vocab_size: hp.dec_vocab_size,
            self_k,
            self_v,
            cross_k,
            cross_v,
            cross_cap,
            x: VkBuf::default(),
            h: VkBuf::default(),
            q: VkBuf::default(),
            k: VkBuf::default(),
            v: VkBuf::default(),
            attn_out: VkBuf::default(),
            ff: VkBuf::default(),
            logits_gpu,
            sot_logits_gpu,
            logits: vec![0.0f32; hp.dec_vocab_size],
            sot_logits: vec![0.0f32; hp.dec_vocab_size],
            sample_scratch: Vec::new(),
            xq_qs: VkBuf::default(),
            xq_sc: VkBuf::default(),
        })
    }

    fn ensure_buf(ctx: &VkContext, buf: &mut VkBuf, bytes: usize) -> RoarResult<()> {
        if buf.is_valid() && buf.size >= bytes {
            return Ok(());
        }
        if buf.is_valid() {
            free_buffer(ctx, buf);
        }
        *buf = alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, bytes, BufKind::Device)?;
        Ok(())
    }

    fn ensure_cross_cap(&mut self, ctx: &VkContext, t_enc: usize) -> RoarResult<()> {
        if t_enc <= self.cross_cap {
            return Ok(());
        }
        let bytes = t_enc * self.dm * 4;
        for ck in &mut self.cross_k {
            Self::ensure_buf(ctx, ck, bytes)?;
        }
        for cv in &mut self.cross_v {
            Self::ensure_buf(ctx, cv, bytes)?;
        }
        self.cross_cap = t_enc;
        Ok(())
    }

    fn ensure_tok_scratch(&mut self, ctx: &VkContext, n_tok: usize, hp: &WhisperHParams) -> RoarResult<()> {
        let dm = hp.dec_d_model;
        let d_ff = hp.dec_ffn_dim;
        Self::ensure_buf(ctx, &mut self.x, n_tok * dm * 4)?;
        Self::ensure_buf(ctx, &mut self.h, n_tok * dm * 4)?;
        Self::ensure_buf(ctx, &mut self.q, n_tok * dm * 4)?;
        Self::ensure_buf(ctx, &mut self.k, n_tok * dm * 4)?;
        Self::ensure_buf(ctx, &mut self.v, n_tok * dm * 4)?;
        Self::ensure_buf(ctx, &mut self.attn_out, n_tok * dm * 4)?;
        Self::ensure_buf(ctx, &mut self.ff, n_tok * d_ff * 4)?;
        if ctx.tier == crate::vk::VkTier::Dp4aVk13 {
            let max_k = dm.max(d_ff);
            let max_blocks = n_tok * max_k.div_ceil(32);
            Self::ensure_buf(ctx, &mut self.xq_qs, max_blocks * 8 * 4)?;
            Self::ensure_buf(ctx, &mut self.xq_sc, max_blocks * 4)?;
        }
        Ok(())
    }

    pub fn free(mut self, ctx: &VkContext) {
        for b in &mut self.self_k { free_buffer(ctx, b); }
        for b in &mut self.self_v { free_buffer(ctx, b); }
        for b in &mut self.cross_k { free_buffer(ctx, b); }
        for b in &mut self.cross_v { free_buffer(ctx, b); }
        free_buffer(ctx, &mut self.x);
        free_buffer(ctx, &mut self.h);
        free_buffer(ctx, &mut self.q);
        free_buffer(ctx, &mut self.k);
        free_buffer(ctx, &mut self.v);
        free_buffer(ctx, &mut self.attn_out);
        free_buffer(ctx, &mut self.ff);
        free_buffer(ctx, &mut self.logits_gpu);
        free_buffer(ctx, &mut self.sot_logits_gpu);
        free_buffer(ctx, &mut self.xq_qs);
        free_buffer(ctx, &mut self.xq_sc);
    }

    pub fn precompute_cross_kv(
        &mut self,
        ctx: &mut VkContext,
        hp: &WhisperHParams,
        w: &GpuWhisperWeights,
        enc_out: &VkBuf,
        t_enc: usize,
        cancel: CancelCheck<'_>,
    ) -> RoarResult<()> {
        self.ensure_cross_cap(ctx, t_enc)?;
        if ctx.tier == crate::vk::VkTier::Dp4aVk13 {
            let d = hp.dec_d_model;
            let max_blocks = t_enc * d.div_ceil(32);
            Self::ensure_buf(ctx, &mut self.xq_qs, max_blocks * 8 * 4)?;
            Self::ensure_buf(ctx, &mut self.xq_sc, max_blocks * 4)?;
        }

        ctx.begin_batch()?;
        for (l, b) in w.dec_blocks.iter().enumerate() {
            if cancel.is_cancelled() {
                let _ = ctx.submit_and_wait();
                return Err(RoarError::cancelled());
            }
            ops::linear(ctx, w, &b.cross_k_w, enc_out.buffer, None, self.cross_k[l].buffer, t_enc, false, 1.0, Some(&self.xq_qs), Some(&self.xq_sc))?;
            ops::linear(ctx, w, &b.cross_v_w, enc_out.buffer, Some(b.cross_v_b), self.cross_v[l].buffer, t_enc, false, 1.0, Some(&self.xq_qs), Some(&self.xq_sc))?;
        }
        ctx.submit_and_wait()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        ctx: &mut VkContext,
        hp: &WhisperHParams,
        w: &GpuWhisperWeights,
        token_ids: &[i32],
        past_len: usize,
        t_enc: usize,
        capture_sot_row: Option<usize>,
    ) -> RoarResult<()> {
        let n_tok = token_ids.len();
        if n_tok == 0 {
            return Err(RoarError::invalid_arg("whisper-vk: empty decoder token_ids"));
        }
        if past_len + n_tok > self.max_ctx {
            return Err(RoarError::input_too_long(
                "whisper-vk: decoder context window exceeded",
            ));
        }
        let emb = w.dec_token_embd.as_ref().expect("gpu decoder weights loaded");
        let dec_pos = w.dec_pos_emb.expect("gpu dec_pos_emb loaded");
        let dec_fn_w = w.dec_final_norm_w.expect("gpu dec_final_norm_w loaded");
        let dec_fn_b = w.dec_final_norm_b.expect("gpu dec_final_norm_b loaded");

        let d = hp.dec_d_model;
        let d_ff = hp.dec_ffn_dim;
        let n_heads = hp.dec_n_heads;
        let head_dim = hp.dec_head_dim;
        let td = n_tok * d;

        self.ensure_tok_scratch(ctx, n_tok, hp)?;
        ctx.begin_batch()?;

        for (i, &tid) in token_ids.iter().enumerate() {
            if tid < 0 || (tid as usize) >= self.vocab_size {
                let _ = ctx.submit_and_wait();
                return Err(RoarError::invalid_arg(format!(
                    "whisper-vk: token id {tid} out of range (vocab={})",
                    self.vocab_size
                )));
            }
            ops::embed_lookup(ctx, w, emb, tid as u32, self.x.buffer, (i * d) as u32)?;
        }
        ops::add_pos_emb_inplace(ctx, w, self.x.buffer, dec_pos, past_len * d, td)?;

        for (l, b) in w.dec_blocks.iter().enumerate() {
            // 1. Causal self-attention
            ops::layer_norm_rows(ctx, w, self.x.buffer, b.norm_self_w, b.norm_self_b, self.h.buffer, n_tok, d, LAYER_NORM_EPS)?;
            ops::linear(ctx, w, &b.self_q_w, self.h.buffer, Some(b.self_q_b), self.q.buffer, n_tok, false, 1.0, Some(&self.xq_qs), Some(&self.xq_sc))?;
            ops::linear(ctx, w, &b.self_k_w, self.h.buffer, None, self.k.buffer, n_tok, false, 1.0, Some(&self.xq_qs), Some(&self.xq_sc))?;
            ops::linear(ctx, w, &b.self_v_w, self.h.buffer, Some(b.self_v_b), self.v.buffer, n_tok, false, 1.0, Some(&self.xq_qs), Some(&self.xq_sc))?;

            let dst_off = (past_len * d) as u32;
            ops::kv_write(ctx, self.k.buffer, self.self_k[l].buffer, td, 0, dst_off)?;
            ops::kv_write(ctx, self.v.buffer, self.self_v[l].buffer, td, 0, dst_off)?;

            ops::dec_attn(
                ctx,
                self.q.buffer,
                self.self_k[l].buffer,
                self.self_v[l].buffer,
                self.attn_out.buffer,
                n_tok,
                past_len,
                past_len + n_tok,
                n_heads,
                n_heads,
                head_dim,
                true,
            )?;
            ops::linear(ctx, w, &b.self_out_w, self.attn_out.buffer, Some(b.self_out_b), self.x.buffer, n_tok, true, 1.0, Some(&self.xq_qs), Some(&self.xq_sc))?;

            // 2. Cross-attention against cached cross KV
            ops::layer_norm_rows(ctx, w, self.x.buffer, b.norm_cross_w, b.norm_cross_b, self.h.buffer, n_tok, d, LAYER_NORM_EPS)?;
            ops::linear(ctx, w, &b.cross_q_w, self.h.buffer, Some(b.cross_q_b), self.q.buffer, n_tok, false, 1.0, Some(&self.xq_qs), Some(&self.xq_sc))?;
            ops::dec_attn(
                ctx,
                self.q.buffer,
                self.cross_k[l].buffer,
                self.cross_v[l].buffer,
                self.attn_out.buffer,
                n_tok,
                0,
                t_enc,
                n_heads,
                n_heads,
                head_dim,
                false,
            )?;
            ops::linear(ctx, w, &b.cross_out_w, self.attn_out.buffer, Some(b.cross_out_b), self.x.buffer, n_tok, true, 1.0, Some(&self.xq_qs), Some(&self.xq_sc))?;

            // 3. FFN: fc2(GELU_erf(fc1(LN(x))))
            ops::layer_norm_rows(ctx, w, self.x.buffer, b.norm_ffn_w, b.norm_ffn_b, self.h.buffer, n_tok, d, LAYER_NORM_EPS)?;
            ops::linear(ctx, w, &b.ffn_fc1_w, self.h.buffer, Some(b.ffn_fc1_b), self.ff.buffer, n_tok, false, 1.0, Some(&self.xq_qs), Some(&self.xq_sc))?;
            ops::gelu_erf_inplace(ctx, self.ff.buffer, n_tok * d_ff)?;
            ops::linear(ctx, w, &b.ffn_fc2_w, self.ff.buffer, Some(b.ffn_fc2_b), self.x.buffer, n_tok, true, 1.0, Some(&self.xq_qs), Some(&self.xq_sc))?;
        }

        // Final LayerNorm + tied token_embd LM head on last row (and SOT row if requested).
        ops::layer_norm_rows(ctx, w, self.x.buffer, dec_fn_w, dec_fn_b, self.h.buffer, n_tok, d, LAYER_NORM_EPS)?;
        let last_off = ((n_tok - 1) * d) as u32;
        ops::linear_off(ctx, w, emb, self.h.buffer, last_off, None, self.logits_gpu.buffer, 0, 1, false, 1.0, None, None)?;

        let need_separate_sot = capture_sot_row.is_some_and(|s| s != n_tok - 1 && s < n_tok);
        if let Some(sot_idx) = capture_sot_row
            && need_separate_sot
        {
            ops::linear_off(ctx, w, emb, self.h.buffer, (sot_idx * d) as u32, None, self.sot_logits_gpu.buffer, 0, 1, false, 1.0, None, None)?;
        }

        ctx.submit_and_wait()?;

        let lbytes = unsafe {
            std::slice::from_raw_parts_mut(self.logits.as_mut_ptr().cast::<u8>(), self.vocab_size * 4)
        };
        read_device_buffer(ctx, &self.logits_gpu, lbytes)?;

        if let Some(sot_idx) = capture_sot_row {
            if sot_idx == n_tok - 1 {
                self.sot_logits.copy_from_slice(&self.logits);
            } else if need_separate_sot {
                let sbytes = unsafe {
                    std::slice::from_raw_parts_mut(
                        self.sot_logits.as_mut_ptr().cast::<u8>(),
                        self.vocab_size * 4,
                    )
                };
                read_device_buffer(ctx, &self.sot_logits_gpu, sbytes)?;
            }
        }
        Ok(())
    }

    pub fn detect_language(
        &mut self,
        ctx: &mut VkContext,
        hp: &WhisperHParams,
        w: &GpuWhisperWeights,
        t_enc: usize,
        lang_codes: &[String],
        lang_token_ids: &[i32],
    ) -> RoarResult<(i32, String)> {
        let sot = hp.decoder_start_token_id;
        self.forward(ctx, hp, w, &[sot], 0, t_enc, None)?;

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
            RoarError::failed("whisper-vk: could not resolve a decoder language token")
        })?;
        Ok((lang_token_ids[idx], lang_codes[idx].clone()))
    }
}
