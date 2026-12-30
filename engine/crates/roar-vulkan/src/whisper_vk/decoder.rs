use roar_core::cancel::CancelCheck;
use roar_core::{RoarError, RoarResult};
use roar_cpu::whisper::ops::LAYER_NORM_EPS;
use roar_cpu::whisper::weights::WhisperHParams;

use crate::vk::buffer::{
    alloc_buffer_raw, free_buffer, invalidate_host_buf, prefault_read_volatile, read_device_buffer,
    upload_device_buffer, BufKind, VkBuf,
};
use crate::vk::ffi::{VkBufferCopy, VkDeviceSize, VK_NULL_HANDLE};
use crate::vk::push::{as_bytes, ActKind, WhisperPickS1Push, WhisperPickS2Push};
use crate::vk::VkContext;

use super::ops;
use super::weights::GpuWhisperWeights;

const PICK_N_PARTS: usize = 32;

fn build_suppress_bitmask(vocab_size: usize, lists: &[&[i32]]) -> Vec<u8> {
    let n_words = vocab_size.div_ceil(32).max(1);
    let mut words = vec![0u32; n_words];
    for &ids in lists {
        for &id in ids {
            if id >= 0 && (id as usize) < vocab_size {
                let u = id as usize;
                words[u >> 5] |= 1u32 << (u & 31);
            }
        }
    }
    let mut bytes = Vec::with_capacity(n_words * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

pub struct GpuWhisperDecoderState {
    pub dm: usize,
    pub max_ctx: usize,
    pub vocab_size: usize,
    use_fp16_kv: bool,

    self_k: Vec<VkBuf>,
    self_v: Vec<VkBuf>,
    cross_k: Vec<VkBuf>,
    cross_v: Vec<VkBuf>,
    cross_cap: usize,
    cross_tmp_k: VkBuf,
    cross_tmp_v: VkBuf,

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

    suppress_mask_gpu: VkBuf,
    begin_suppress_mask_gpu: VkBuf,
    pick_part_max: VkBuf,
    pick_part_idx: VkBuf,
    pick_part_sum: VkBuf,
    pick_out_dev: VkBuf,
    pick_out_host: VkBuf,
    pick_sot_out_dev: VkBuf,
    pick_sot_out_host: VkBuf,
}

impl GpuWhisperDecoderState {
    pub fn new(ctx: &mut VkContext, hp: &WhisperHParams) -> RoarResult<Self> {
        let dm = hp.dec_d_model;
        let max_ctx = hp.dec_max_target_positions;
        let n_layers = hp.dec_n_layers;
        let cross_cap = hp.enc_max_source_positions.max(1);
        let use_fp16_kv = ctx.use_fp16_kv && hp.dec_head_dim.is_multiple_of(2);
        let kv_elem_bytes = if use_fp16_kv { 2 } else { 4 };

        let mut self_k = Vec::with_capacity(n_layers);
        let mut self_v = Vec::with_capacity(n_layers);
        let mut cross_k = Vec::with_capacity(n_layers);
        let mut cross_v = Vec::with_capacity(n_layers);

        for _ in 0..n_layers {
            self_k.push(alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, max_ctx * dm * kv_elem_bytes, BufKind::Device)?);
            self_v.push(alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, max_ctx * dm * kv_elem_bytes, BufKind::Device)?);
            cross_k.push(alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, cross_cap * dm * kv_elem_bytes, BufKind::Device)?);
            cross_v.push(alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, cross_cap * dm * kv_elem_bytes, BufKind::Device)?);
        }

        let logits_gpu = alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, hp.dec_vocab_size * 4, BufKind::Device)?;
        let sot_logits_gpu = alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, hp.dec_vocab_size * 4, BufKind::Device)?;

        let sup_bytes = build_suppress_bitmask(hp.dec_vocab_size, &[&hp.suppress_tokens]);
        let beg_sup_bytes = build_suppress_bitmask(
            hp.dec_vocab_size,
            &[&hp.suppress_tokens, &hp.begin_suppress_tokens],
        );
        let suppress_mask_gpu = upload_device_buffer(ctx, &sup_bytes)?;
        let begin_suppress_mask_gpu = upload_device_buffer(ctx, &beg_sup_bytes)?;

        let pick_part_max = alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, PICK_N_PARTS * 4, BufKind::Device)?;
        let pick_part_idx = alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, PICK_N_PARTS * 4, BufKind::Device)?;
        let pick_part_sum = alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, PICK_N_PARTS * 4, BufKind::Device)?;
        let pick_out_dev = alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, 16, BufKind::Device)?;
        let pick_out_host = alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, 16, BufKind::HostReadback)?;
        prefault_read_volatile(&pick_out_host);
        let pick_sot_out_dev = alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, 16, BufKind::Device)?;
        let pick_sot_out_host = alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, 16, BufKind::HostReadback)?;
        prefault_read_volatile(&pick_sot_out_host);

        Ok(Self {
            dm,
            max_ctx,
            vocab_size: hp.dec_vocab_size,
            use_fp16_kv,
            self_k,
            self_v,
            cross_k,
            cross_v,
            cross_cap,
            cross_tmp_k: VkBuf::default(),
            cross_tmp_v: VkBuf::default(),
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
            suppress_mask_gpu,
            begin_suppress_mask_gpu,
            pick_part_max,
            pick_part_idx,
            pick_part_sum,
            pick_out_dev,
            pick_out_host,
            pick_sot_out_dev,
            pick_sot_out_host,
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
        let kv_elem_bytes = if self.use_fp16_kv { 2 } else { 4 };
        let bytes = t_enc * self.dm * kv_elem_bytes;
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
        free_buffer(ctx, &mut self.cross_tmp_k);
        free_buffer(ctx, &mut self.cross_tmp_v);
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
        free_buffer(ctx, &mut self.suppress_mask_gpu);
        free_buffer(ctx, &mut self.begin_suppress_mask_gpu);
        free_buffer(ctx, &mut self.pick_part_max);
        free_buffer(ctx, &mut self.pick_part_idx);
        free_buffer(ctx, &mut self.pick_part_sum);
        free_buffer(ctx, &mut self.pick_out_dev);
        free_buffer(ctx, &mut self.pick_out_host);
        free_buffer(ctx, &mut self.pick_sot_out_dev);
        free_buffer(ctx, &mut self.pick_sot_out_host);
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
        let d = hp.dec_d_model;
        let nh = hp.dec_n_heads;
        let hd = hp.dec_head_dim;
        if self.use_fp16_kv {
            Self::ensure_buf(ctx, &mut self.cross_tmp_k, t_enc * d * 4)?;
            Self::ensure_buf(ctx, &mut self.cross_tmp_v, t_enc * d * 4)?;
        }
        if ctx.tier == crate::vk::VkTier::Dp4aVk13 {
            let max_blocks = t_enc * d.div_ceil(32);
            Self::ensure_buf(ctx, &mut self.xq_qs, max_blocks * 8 * 4)?;
            Self::ensure_buf(ctx, &mut self.xq_sc, max_blocks * 4)?;
        }

        ctx.begin_batch()?;
        let enc_pq = ops::quantize_act(ctx, enc_out.buffer, 0, t_enc, d, &self.xq_qs, &self.xq_sc)?;
        if self.use_fp16_kv {
            for (l, b) in w.dec_blocks.iter().enumerate() {
                if cancel.is_cancelled() {
                    let _ = ctx.submit_and_wait();
                    return Err(RoarError::cancelled());
                }
                let mut layer_macs = 0u64;
                layer_macs += ops::linear_ex(ctx, w, &b.cross_k_w, enc_out.buffer, 0, None, self.cross_tmp_k.buffer, 0, t_enc, false, 1.0, ActKind::None, Some(&self.xq_qs), Some(&self.xq_sc), enc_pq, false)?;
                layer_macs += ops::linear_ex(ctx, w, &b.cross_v_w, enc_out.buffer, 0, Some(b.cross_v_b), self.cross_tmp_v.buffer, 0, t_enc, false, 1.0, ActKind::None, Some(&self.xq_qs), Some(&self.xq_sc), enc_pq, false)?;
                ctx.barrier_compute();
                ops::kv_write_f16_ex(ctx, self.cross_tmp_k.buffer, self.cross_k[l].buffer, t_enc, nh, hd, self.cross_cap, 0, false)?;
                ops::kv_write_f16_ex(ctx, self.cross_tmp_v.buffer, self.cross_v[l].buffer, t_enc, nh, hd, self.cross_cap, 0, false)?;
                ctx.barrier_compute();
                ctx.maybe_split_submit(layer_macs)?;
            }
        } else {
            let mut cross_macs = 0u64;
            for (l, b) in w.dec_blocks.iter().enumerate() {
                if cancel.is_cancelled() {
                    let _ = ctx.submit_and_wait();
                    return Err(RoarError::cancelled());
                }
                cross_macs += ops::linear_ex(ctx, w, &b.cross_k_w, enc_out.buffer, 0, None, self.cross_k[l].buffer, 0, t_enc, false, 1.0, ActKind::None, Some(&self.xq_qs), Some(&self.xq_sc), enc_pq, false)?;
                cross_macs += ops::linear_ex(ctx, w, &b.cross_v_w, enc_out.buffer, 0, Some(b.cross_v_b), self.cross_v[l].buffer, 0, t_enc, false, 1.0, ActKind::None, Some(&self.xq_qs), Some(&self.xq_sc), enc_pq, false)?;
            }
            ctx.barrier_compute();
            ctx.maybe_split_submit(cross_macs)?;
        }
        ctx.submit_and_wait()
    }

    #[allow(clippy::too_many_arguments)]
    fn record_decoder_graph(
        &mut self,
        ctx: &mut VkContext,
        hp: &WhisperHParams,
        w: &GpuWhisperWeights,
        token_ids: &[i32],
        past_len: usize,
        t_enc: usize,
        capture_sot_row: Option<usize>,
    ) -> RoarResult<bool> {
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
            ops::embed_lookup_ex(ctx, w, emb, tid as u32, self.x.buffer, (i * d) as u32, false)?;
        }
        ctx.barrier_compute();

        let fuse_pos_ln = !w.dec_blocks.is_empty();
        if !fuse_pos_ln {
            ops::add_pos_emb_inplace(ctx, w, self.x.buffer, dec_pos, past_len * d, td)?;
        }

        for (l, b) in w.dec_blocks.iter().enumerate() {
            // 1. Causal self-attention (shared quant_act + concurrent Q/K/V)
            if l == 0 && fuse_pos_ln {
                ops::add_layer_norm_rows(ctx, w, self.x.buffer, dec_pos, past_len * d, b.norm_self_w, b.norm_self_b, self.h.buffer, n_tok, d, LAYER_NORM_EPS)?;
            } else {
                ops::layer_norm_rows(ctx, w, self.x.buffer, b.norm_self_w, b.norm_self_b, self.h.buffer, n_tok, d, LAYER_NORM_EPS)?;
            }
            let h_pq = ops::quantize_act(ctx, self.h.buffer, 0, n_tok, d, &self.xq_qs, &self.xq_sc)?;
            let mut qkv_macs = 0u64;
            qkv_macs += ops::linear_ex(ctx, w, &b.self_q_w, self.h.buffer, 0, Some(b.self_q_b), self.q.buffer, 0, n_tok, false, 1.0, ActKind::None, Some(&self.xq_qs), Some(&self.xq_sc), h_pq, false)?;
            qkv_macs += ops::linear_ex(ctx, w, &b.self_k_w, self.h.buffer, 0, None, self.k.buffer, 0, n_tok, false, 1.0, ActKind::None, Some(&self.xq_qs), Some(&self.xq_sc), h_pq, false)?;
            qkv_macs += ops::linear_ex(ctx, w, &b.self_v_w, self.h.buffer, 0, Some(b.self_v_b), self.v.buffer, 0, n_tok, false, 1.0, ActKind::None, Some(&self.xq_qs), Some(&self.xq_sc), h_pq, false)?;
            ctx.barrier_compute();
            ctx.maybe_split_submit(qkv_macs)?;

            if self.use_fp16_kv {
                ops::kv_write_f16_ex(ctx, self.k.buffer, self.self_k[l].buffer, n_tok, n_heads, head_dim, self.max_ctx, past_len, false)?;
                ops::kv_write_f16_ex(ctx, self.v.buffer, self.self_v[l].buffer, n_tok, n_heads, head_dim, self.max_ctx, past_len, false)?;
            } else {
                let dst_off = (past_len * d) as u32;
                ops::kv_write_ex(ctx, self.k.buffer, self.self_k[l].buffer, td, 0, dst_off, false)?;
                ops::kv_write_ex(ctx, self.v.buffer, self.self_v[l].buffer, td, 0, dst_off, false)?;
            }
            ctx.barrier_compute();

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
                self.max_ctx,
                self.use_fp16_kv,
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
                self.cross_cap,
                self.use_fp16_kv,
            )?;
            ops::linear(ctx, w, &b.cross_out_w, self.attn_out.buffer, Some(b.cross_out_b), self.x.buffer, n_tok, true, 1.0, Some(&self.xq_qs), Some(&self.xq_sc))?;

            // 3. FFN: fc2(fused GELU_erf(fc1(LN(x))))
            ops::layer_norm_rows(ctx, w, self.x.buffer, b.norm_ffn_w, b.norm_ffn_b, self.h.buffer, n_tok, d, LAYER_NORM_EPS)?;
            ops::linear_ex(ctx, w, &b.ffn_fc1_w, self.h.buffer, 0, Some(b.ffn_fc1_b), self.ff.buffer, 0, n_tok, false, 1.0, ActKind::GeluErf, Some(&self.xq_qs), Some(&self.xq_sc), false, true)?;
            ops::linear(ctx, w, &b.ffn_fc2_w, self.ff.buffer, Some(b.ffn_fc2_b), self.x.buffer, n_tok, true, 1.0, Some(&self.xq_qs), Some(&self.xq_sc))?;
        }

        // Final LayerNorm + tied token_embd LM head on last row (and SOT row concurrently if requested).
        ops::layer_norm_rows(ctx, w, self.x.buffer, dec_fn_w, dec_fn_b, self.h.buffer, n_tok, d, LAYER_NORM_EPS)?;
        let last_off = ((n_tok - 1) * d) as u32;
        let need_separate_sot = capture_sot_row.is_some_and(|s| s != n_tok - 1 && s < n_tok);
        if let Some(sot_idx) = capture_sot_row
            && need_separate_sot
        {
            let mut lm_macs = 0u64;
            lm_macs += ops::linear_ex(ctx, w, emb, self.h.buffer, last_off, None, self.logits_gpu.buffer, 0, 1, false, 1.0, ActKind::None, None, None, false, false)?;
            lm_macs += ops::linear_ex(ctx, w, emb, self.h.buffer, (sot_idx * d) as u32, None, self.sot_logits_gpu.buffer, 0, 1, false, 1.0, ActKind::None, None, None, false, false)?;
            ctx.barrier_compute();
            ctx.maybe_split_submit(lm_macs)?;
        } else {
            ops::linear_off(ctx, w, emb, self.h.buffer, last_off, None, self.logits_gpu.buffer, 0, 1, false, 1.0, None, None)?;
        }
        Ok(need_separate_sot)
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_pick(
        ctx: &mut VkContext,
        logits_buf: u64,
        mask_buf: u64,
        use_mask: bool,
        target_id: u32,
        n_vocab: usize,
        part_max: &VkBuf,
        part_idx: &VkBuf,
        part_sum: &VkBuf,
        out_dev: &VkBuf,
        out_host: &VkBuf,
    ) -> RoarResult<()> {
        let p1 = WhisperPickS1Push {
            n: n_vocab as u32,
            off_logits: 0,
            use_mask: u32::from(use_mask),
        };
        ctx.dispatch(
            ctx.pipes.whisper_pick_s1,
            &[logits_buf, mask_buf, part_max.buffer, part_idx.buffer, part_sum.buffer],
            &[false, false, true, true, true],
            as_bytes(&p1),
            PICK_N_PARTS as u32,
            1,
            1,
        )?;
        ctx.barrier_compute();

        let uma_direct = out_host.is_device_local && !out_host.mapped.is_null();
        let dst_buf = if uma_direct { out_host.buffer } else { out_dev.buffer };
        let p2 = WhisperPickS2Push {
            n_parts: PICK_N_PARTS as u32,
            n_vocab: n_vocab as u32,
            off_logits: 0,
            target_id,
        };
        ctx.dispatch(
            ctx.pipes.whisper_pick_s2,
            &[part_max.buffer, part_idx.buffer, part_sum.buffer, logits_buf, dst_buf],
            &[false, false, false, false, true],
            as_bytes(&p2),
            1,
            1,
            1,
        )?;
        if !uma_direct {
            ctx.barrier_transfer();
            let region = VkBufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: 16 as VkDeviceSize,
            };
            unsafe {
                (ctx.fns.cmd_copy_buffer)(ctx.active_cb(), out_dev.buffer, out_host.buffer, 1, &region);
            }
        }
        Ok(())
    }

    fn read_pick_host(ctx: &VkContext, buf: &VkBuf) -> RoarResult<(i32, f32, f32)> {
        invalidate_host_buf(ctx, buf, 0, 16)?;
        let words: [u32; 4] = unsafe {
            let p = buf.mapped.cast::<u32>();
            [
                std::ptr::read_volatile(p.add(0)),
                std::ptr::read_volatile(p.add(1)),
                std::ptr::read_volatile(p.add(2)),
                std::ptr::read_volatile(p.add(3)),
            ]
        };
        Ok((words[0] as i32, f32::from_bits(words[1]), f32::from_bits(words[2])))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_greedy_pick(
        &mut self,
        ctx: &mut VkContext,
        hp: &WhisperHParams,
        w: &GpuWhisperWeights,
        token_ids: &[i32],
        past_len: usize,
        t_enc: usize,
        is_begin_step: bool,
        capture_sot_row: Option<usize>,
        no_speech_token_id: i32,
    ) -> RoarResult<(i32, f32, Option<f32>)> {
        let need_separate_sot =
            self.record_decoder_graph(ctx, hp, w, token_ids, past_len, t_enc, capture_sot_row)?;
        let mask_buf = if is_begin_step {
            self.begin_suppress_mask_gpu.buffer
        } else {
            self.suppress_mask_gpu.buffer
        };
        Self::dispatch_pick(
            ctx,
            self.logits_gpu.buffer,
            mask_buf,
            true,
            u32::MAX,
            self.vocab_size,
            &self.pick_part_max,
            &self.pick_part_idx,
            &self.pick_part_sum,
            &self.pick_out_dev,
            &self.pick_out_host,
        )?;

        let want_sot = capture_sot_row.is_some();
        if want_sot {
            ctx.barrier_compute();
            let sot_buf = if need_separate_sot {
                self.sot_logits_gpu.buffer
            } else {
                self.logits_gpu.buffer
            };
            let target_id = if no_speech_token_id >= 0 {
                no_speech_token_id as u32
            } else {
                u32::MAX
            };
            Self::dispatch_pick(
                ctx,
                sot_buf,
                VK_NULL_HANDLE,
                false,
                target_id,
                self.vocab_size,
                &self.pick_part_max,
                &self.pick_part_idx,
                &self.pick_part_sum,
                &self.pick_sot_out_dev,
                &self.pick_sot_out_host,
            )?;
        }

        ctx.submit_and_wait()?;
        let (best_id, best_lp, _) = Self::read_pick_host(ctx, &self.pick_out_host)?;
        let ns = if want_sot {
            let (_, _, ns_prob) = Self::read_pick_host(ctx, &self.pick_sot_out_host)?;
            Some(ns_prob)
        } else {
            None
        };
        Ok((best_id, best_lp, ns))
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
        let need_separate_sot =
            self.record_decoder_graph(ctx, hp, w, token_ids, past_len, t_enc, capture_sot_row)?;

        ctx.submit_and_wait()?;

        let lbytes = unsafe {
            std::slice::from_raw_parts_mut(self.logits.as_mut_ptr().cast::<u8>(), self.vocab_size * 4)
        };
        read_device_buffer(ctx, &self.logits_gpu, lbytes)?;

        if let Some(sot_idx) = capture_sot_row {
            if sot_idx == token_ids.len() - 1 {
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

#[cfg(test)]
mod tests {
    use super::*;
    use roar_cpu::whisper::fallback::{argmax_and_logprob, no_speech_prob, suppress_tokens_inplace};
    use std::sync::Mutex;

    // Serialize GPU unit tests in one process to avoid concurrent NVIDIA VkInstance/VkDevice init deadlock.
    static VK_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn gpu_whisper_pick_matches_cpu_oracle() {
        let _guard = VK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(mut ctx) = VkContext::new(None, false) else {
            return;
        };
        let n_vocab = 51865usize;
        let mut logits = vec![0.0f32; n_vocab];
        for (i, v) in logits.iter_mut().enumerate() {
            let h = ((i as u32).wrapping_mul(2_654_435_761) >> 16) as f32;
            *v = (h / 65535.0) * 8.0 - 4.0;
        }
        let suppress = vec![50257i32, 50258, 50362, 100];
        let begin_suppress = vec![220i32, 50257, 12345];
        let ns_id = 50362i32;

        // Place peak on a suppressed token and a tie on two unsuppressed tokens.
        logits[50257] = 12.0;
        logits[12345] = 11.5;
        logits[400] = 9.25;
        logits[900] = 9.25; // tie: index 400 must win!
        logits[ns_id as usize] = 8.5;

        let logits_bytes = unsafe {
            std::slice::from_raw_parts(logits.as_ptr().cast::<u8>(), logits.len() * 4)
        };
        let logits_gpu = upload_device_buffer(&mut ctx, logits_bytes).expect("upload logits");
        let sup_gpu = upload_device_buffer(
            &mut ctx,
            &build_suppress_bitmask(n_vocab, &[&suppress]),
        )
        .expect("upload sup mask");
        let beg_gpu = upload_device_buffer(
            &mut ctx,
            &build_suppress_bitmask(n_vocab, &[&suppress, &begin_suppress]),
        )
        .expect("upload beg mask");
        let pmax = alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, PICK_N_PARTS * 4, BufKind::Device).unwrap();
        let pidx = alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, PICK_N_PARTS * 4, BufKind::Device).unwrap();
        let psum = alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, PICK_N_PARTS * 4, BufKind::Device).unwrap();
        let odev = alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, 16, BufKind::Device).unwrap();
        let ohost = alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, 16, BufKind::HostReadback).unwrap();
        prefault_read_volatile(&ohost);

        // 1. Masked begin step
        ctx.begin_batch().unwrap();
        GpuWhisperDecoderState::dispatch_pick(
            &mut ctx, logits_gpu.buffer, beg_gpu.buffer, true, u32::MAX, n_vocab,
            &pmax, &pidx, &psum, &odev, &ohost,
        ).unwrap();
        ctx.submit_and_wait().unwrap();
        let (gpu_id, gpu_lp, _) = GpuWhisperDecoderState::read_pick_host(&ctx, &ohost).unwrap();

        let mut cpu_logits = logits.clone();
        suppress_tokens_inplace(&mut cpu_logits, &suppress);
        suppress_tokens_inplace(&mut cpu_logits, &begin_suppress);
        let (cpu_id, cpu_lp) = argmax_and_logprob(&cpu_logits);
        assert_eq!(gpu_id, cpu_id, "begin step token mismatch");
        assert_eq!(gpu_id, 400, "first-index-wins tie-break failed");
        assert!((gpu_lp - cpu_lp).abs() < 1e-4, "lp gpu={gpu_lp} cpu={cpu_lp}");

        // 2. Unmasked SOT no_speech_prob
        ctx.begin_batch().unwrap();
        GpuWhisperDecoderState::dispatch_pick(
            &mut ctx, logits_gpu.buffer, VK_NULL_HANDLE, false, ns_id as u32, n_vocab,
            &pmax, &pidx, &psum, &odev, &ohost,
        ).unwrap();
        ctx.submit_and_wait().unwrap();
        let (gpu_sot_id, _, gpu_ns) = GpuWhisperDecoderState::read_pick_host(&ctx, &ohost).unwrap();
        let cpu_ns = no_speech_prob(&logits, ns_id);
        assert_eq!(gpu_sot_id, 50257);
        assert!((gpu_ns - cpu_ns).abs() < 1e-5, "ns gpu={gpu_ns} cpu={cpu_ns}");

        // 3. Regular masked step (only suppress, not begin_suppress)
        ctx.begin_batch().unwrap();
        GpuWhisperDecoderState::dispatch_pick(
            &mut ctx, logits_gpu.buffer, sup_gpu.buffer, true, u32::MAX, n_vocab,
            &pmax, &pidx, &psum, &odev, &ohost,
        ).unwrap();
        ctx.submit_and_wait().unwrap();
        let (gpu_reg_id, gpu_reg_lp, _) = GpuWhisperDecoderState::read_pick_host(&ctx, &ohost).unwrap();
        let mut cpu_reg = logits.clone();
        suppress_tokens_inplace(&mut cpu_reg, &suppress);
        let (cpu_reg_id, cpu_reg_lp) = argmax_and_logprob(&cpu_reg);
        assert_eq!(gpu_reg_id, cpu_reg_id);
        assert_eq!(gpu_reg_id, 12345);
        assert!((gpu_reg_lp - cpu_reg_lp).abs() < 1e-4, "reg lp gpu={gpu_reg_lp} cpu={cpu_reg_lp}");

        for mut b in [logits_gpu, sup_gpu, beg_gpu, pmax, pidx, psum, odev, ohost] {
            free_buffer(&ctx, &mut b);
        }
    }

    #[test]
    fn gpu_kv_write_f16_packs_normals_and_handles_subnormals() {
        let _guard = VK_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(mut ctx) = VkContext::new(None, false) else {
            return;
        };
        // KV cache activations use hardware GLSL packHalf2x16 (1-cycle conversion),
        // while Q8_0 weight scales keep subnormal-safe integer decode in rk_common.glsl.
        // 1 token, 1 head, head_dim = 16 -> 8 packed u32 pairs.
        let inputs: [f32; 16] = [
            0.0,
            -0.0,
            1.0,
            -2.5,
            6.103_515_6e-5, // smallest normal fp16 (2^-14)
            5.960_464_5e-8, // smallest subnormal fp16 (2^-24, may FTZ on hardware)
            3.0e-5,         // mid subnormal fp16 (may FTZ on hardware)
            -1.5e-5,        // negative subnormal fp16 (may FTZ on hardware)
            65504.0,        // max finite fp16
            -65504.0,       // min finite fp16
            100000.0,       // overflow -> +inf
            -100000.0,      // overflow -> -inf
            f32::NAN,
            0.333_333_34,
            123.456,
            -0.000_123_4,
        ];
        let in_bytes = unsafe {
            std::slice::from_raw_parts(inputs.as_ptr().cast::<u8>(), std::mem::size_of_val(&inputs))
        };
        let src_gpu = upload_device_buffer(&mut ctx, in_bytes).unwrap();
        let mut dst_gpu = alloc_buffer_raw(
            &ctx.fns,
            ctx.device,
            &ctx.mem_props,
            ctx.is_uma,
            4 * 16 * 2,
            BufKind::Device,
        )
        .unwrap();
        ctx.begin_batch().unwrap();
        ops::kv_write_f16_ex(&mut ctx, src_gpu.buffer, dst_gpu.buffer, 1, 1, 16, 4, 2, true)
            .unwrap();
        ctx.submit_and_wait().unwrap();

        let mut full = vec![0u8; 4 * 16 * 2];
        read_device_buffer(&mut ctx, &dst_gpu, &mut full).unwrap();
        let base = 2 * 16 * 2;
        let mut got = [0u16; 16];
        for i in 0..16 {
            got[i] = u16::from_le_bytes([full[base + i * 2], full[base + i * 2 + 1]]);
        }
        fn cpu_f32_to_f16(v: f32) -> u16 {
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = (bits >> 23) & 0xFF;
            let mant = bits & 0x007F_FFFF;
            if exp == 0xFF {
                return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
            }
            let e = exp as i32 - 127 + 15;
            if e >= 31 {
                return sign | 0x7C00;
            }
            if e <= 0 {
                if e < -10 {
                    return sign;
                }
                let m = mant | 0x0080_0000;
                let shift = (14 - e) as u32;
                let half = 1u32 << (shift - 1);
                let rem = m & ((1u32 << shift) - 1);
                let mut hm = m >> shift;
                if rem > half || (rem == half && (hm & 1) != 0) {
                    hm += 1;
                }
                return sign | hm as u16;
            }
            let rem = mant & 0x1FFF;
            let mut h = sign | ((e as u16) << 10) | ((mant >> 13) as u16);
            if rem > 0x1000 || (rem == 0x1000 && (h & 1) != 0) {
                h += 1;
            }
            h
        }
        for i in 0..16 {
            let exp = cpu_f32_to_f16(inputs[i]);
            if inputs[i].is_nan() {
                assert_eq!(got[i] & 0x7C00, 0x7C00, "lane {i} NaN exponent");
                assert_ne!(got[i] & 0x03FF, 0, "lane {i} NaN mantissa");
            } else if inputs[i] != 0.0 && inputs[i].abs() < 6.103_515_6e-5 {
                // Hardware packHalf2x16 may preserve IEEE subnormals or flush them to signed/unsigned zero.
                assert!(
                    got[i] == exp || got[i] == 0x0000 || got[i] == 0x8000,
                    "lane {i} subnormal ({}): got 0x{:04X}, expected 0x{:04X} or ±0",
                    inputs[i],
                    got[i],
                    exp
                );
            } else {
                assert_eq!(
                    got[i], exp,
                    "lane {i} ({}): got 0x{:04X}, expected 0x{:04X}",
                    inputs[i], got[i], exp
                );
            }
        }
        let mut s = src_gpu;
        free_buffer(&ctx, &mut s);
        free_buffer(&ctx, &mut dst_gpu);
    }
}
