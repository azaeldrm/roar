use roar_core::cancel::CancelCheck;
use roar_core::text::{stop_on_loop, trim_loop, PhraseBoost};
use roar_core::{LayerObserver, RoarError, RoarResult};
use roar_cpu::cohere::decoder::DecodeResult;
use roar_cpu::cohere::weights::HParams;

use crate::vk::buffer::{
    alloc_buffer_raw, free_buffer, invalidate_host_buf, prefault_read_volatile, read_device_buffer,
    BufKind, VkBuf,
};
use crate::vk::ffi::{VkBufferCopy, VkDeviceSize};
use crate::vk::push::{as_bytes, ActKind, ArgmaxS1Push, ArgmaxS2Push};
use crate::vk::VkContext;

use super::ops;
use super::weights::GpuCohereWeights;

const ARGMAX_N_PARTS: usize = 32;

pub struct GpuDecoderState {
    max_ctx: usize,
    kv_dim: usize,
    dm: usize,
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
    gate: VkBuf,
    up: VkBuf,
    sw: VkBuf,
    logits_gpu: VkBuf,
    logits_host: Vec<f32>,
    xq_qs: VkBuf,
    xq_sc: VkBuf,

    argmax_part_val: VkBuf,
    argmax_part_idx: VkBuf,
    argmax_out_dev: VkBuf,
    argmax_out_host: VkBuf,
}

impl GpuDecoderState {
    pub fn new(ctx: &VkContext, hp: &HParams, max_cross_frames: usize) -> RoarResult<Self> {
        let max_ctx = hp.gen_max_length;
        let dm = hp.dec_d_model;
        let kv_dim = hp.dec_n_kv_heads * hp.dec_head_dim;
        let n_layers = hp.dec_n_layers;
        let cross_cap = max_cross_frames.max(1);
        let use_fp16_kv = ctx.use_fp16_kv && hp.dec_head_dim.is_multiple_of(2);
        let kv_elem_bytes = if use_fp16_kv { 2 } else { 4 };

        let mut self_k = Vec::with_capacity(n_layers);
        let mut self_v = Vec::with_capacity(n_layers);
        let mut cross_k = Vec::with_capacity(n_layers);
        let mut cross_v = Vec::with_capacity(n_layers);

        for _ in 0..n_layers {
            self_k.push(alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, max_ctx * kv_dim * kv_elem_bytes, BufKind::Device)?);
            self_v.push(alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, max_ctx * kv_dim * kv_elem_bytes, BufKind::Device)?);
            cross_k.push(alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, cross_cap * dm * kv_elem_bytes, BufKind::Device)?);
            cross_v.push(alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, cross_cap * dm * kv_elem_bytes, BufKind::Device)?);
        }

        let logits_gpu = alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, hp.vocab_size * 4, BufKind::Device)?;
        let argmax_part_val = alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, ARGMAX_N_PARTS * 4, BufKind::Device)?;
        let argmax_part_idx = alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, ARGMAX_N_PARTS * 4, BufKind::Device)?;
        let argmax_out_dev = alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, 16, BufKind::Device)?;
        let argmax_out_host = alloc_buffer_raw(&ctx.fns, ctx.device, &ctx.mem_props, ctx.is_uma, 16, BufKind::HostReadback)?;
        prefault_read_volatile(&argmax_out_host);

        Ok(Self {
            max_ctx,
            kv_dim,
            dm,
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
            gate: VkBuf::default(),
            up: VkBuf::default(),
            sw: VkBuf::default(),
            logits_gpu,
            logits_host: vec![0.0f32; hp.vocab_size],
            xq_qs: VkBuf::default(),
            xq_sc: VkBuf::default(),
            argmax_part_val,
            argmax_part_idx,
            argmax_out_dev,
            argmax_out_host,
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

    fn ensure_cross_cap(&mut self, ctx: &VkContext, t_valid: usize) -> RoarResult<()> {
        if t_valid <= self.cross_cap {
            return Ok(());
        }
        let kv_elem_bytes = if self.use_fp16_kv { 2 } else { 4 };
        let bytes = t_valid * self.dm * kv_elem_bytes;
        for ck in &mut self.cross_k {
            Self::ensure_buf(ctx, ck, bytes)?;
        }
        for cv in &mut self.cross_v {
            Self::ensure_buf(ctx, cv, bytes)?;
        }
        self.cross_cap = t_valid;
        Ok(())
    }

    fn ensure_token_scratch(&mut self, ctx: &VkContext, n_tok: usize, hp: &HParams) -> RoarResult<()> {
        let dm = hp.dec_d_model;
        let d_ff = hp.dec_d_ff;
        let kv_dim = self.kv_dim;
        Self::ensure_buf(ctx, &mut self.x, n_tok * dm * 4)?;
        Self::ensure_buf(ctx, &mut self.h, n_tok * dm * 4)?;
        Self::ensure_buf(ctx, &mut self.q, n_tok * dm * 4)?;
        Self::ensure_buf(ctx, &mut self.k, n_tok * kv_dim * 4)?;
        Self::ensure_buf(ctx, &mut self.v, n_tok * kv_dim * 4)?;
        Self::ensure_buf(ctx, &mut self.attn_out, n_tok * dm * 4)?;
        Self::ensure_buf(ctx, &mut self.gate, n_tok * d_ff * 4)?;
        Self::ensure_buf(ctx, &mut self.up, n_tok * d_ff * 4)?;
        Self::ensure_buf(ctx, &mut self.sw, n_tok * d_ff * 4)?;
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
        free_buffer(ctx, &mut self.gate);
        free_buffer(ctx, &mut self.up);
        free_buffer(ctx, &mut self.sw);
        free_buffer(ctx, &mut self.logits_gpu);
        free_buffer(ctx, &mut self.xq_qs);
        free_buffer(ctx, &mut self.xq_sc);
        free_buffer(ctx, &mut self.argmax_part_val);
        free_buffer(ctx, &mut self.argmax_part_idx);
        free_buffer(ctx, &mut self.argmax_out_dev);
        free_buffer(ctx, &mut self.argmax_out_host);
    }
}

fn argmax(logits: &[f32]) -> i32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as i32
}

fn pick_token(
    logits: &mut [f32],
    eos_id: i32,
    boost: Option<&PhraseBoost>,
    boost_state: &mut usize,
) -> i32 {
    let plain = argmax(logits);
    let Some(b) = boost else {
        return plain;
    };
    if b.is_empty() || plain == eos_id {
        return plain;
    }
    b.apply(*boost_state, logits, eos_id);
    if let Ok(eos_idx) = usize::try_from(eos_id)
        && eos_idx < logits.len()
    {
        logits[eos_idx] = f32::NEG_INFINITY;
    }
    let best = argmax(logits);
    *boost_state = b.next(*boost_state, best);
    best
}

fn prepare_cross_kv_gpu(
    ctx: &mut VkContext,
    hp: &HParams,
    w: &GpuCohereWeights,
    enc_out: &VkBuf,
    t_valid: usize,
    state: &mut GpuDecoderState,
) -> RoarResult<()> {
    state.ensure_cross_cap(ctx, t_valid)?;
    let dm = hp.dec_d_model;
    let nh = hp.dec_n_heads;
    let hd = hp.dec_head_dim;
    let eps = hp.dec_rms_eps;
    if state.use_fp16_kv {
        GpuDecoderState::ensure_buf(ctx, &mut state.cross_tmp_k, t_valid * dm * 4)?;
        GpuDecoderState::ensure_buf(ctx, &mut state.cross_tmp_v, t_valid * dm * 4)?;
    }
    if ctx.tier == crate::vk::VkTier::Dp4aVk13 {
        let max_blocks = t_valid * dm.div_ceil(32);
        GpuDecoderState::ensure_buf(ctx, &mut state.xq_qs, max_blocks * 8 * 4)?;
        GpuDecoderState::ensure_buf(ctx, &mut state.xq_sc, max_blocks * 4)?;
    }

    ctx.begin_batch()?;
    let enc_pq = ops::quantize_act(ctx, enc_out.buffer, t_valid, dm, &state.xq_qs, &state.xq_sc)?;
    if state.use_fp16_kv {
        for (l, b) in w.dec_blocks.iter().enumerate() {
            let mut layer_macs = 0u64;
            layer_macs += ops::linear_ex(ctx, w, &b.cross_k_w, enc_out.buffer, None, state.cross_tmp_k.buffer, t_valid, false, 1.0, ActKind::None, Some(&state.xq_qs), Some(&state.xq_sc), enc_pq, false)?;
            layer_macs += ops::linear_ex(ctx, w, &b.cross_v_w, enc_out.buffer, None, state.cross_tmp_v.buffer, t_valid, false, 1.0, ActKind::None, Some(&state.xq_qs), Some(&state.xq_sc), enc_pq, false)?;
            ctx.barrier_compute();
            ops::rms_norm_rows_ex(ctx, w, state.cross_tmp_k.buffer, b.cross_k_norm, state.cross_tmp_k.buffer, t_valid * nh, hd, 0, 0, eps, false)?;
            ctx.barrier_compute();
            ops::kv_write_f16_ex(ctx, state.cross_tmp_k.buffer, state.cross_k[l].buffer, t_valid, nh, hd, state.cross_cap, 0, false)?;
            ops::kv_write_f16_ex(ctx, state.cross_tmp_v.buffer, state.cross_v[l].buffer, t_valid, nh, hd, state.cross_cap, 0, false)?;
            ctx.barrier_compute();
            ctx.maybe_split_submit(layer_macs)?;
        }
    } else {
        let mut cross_macs = 0u64;
        for (l, b) in w.dec_blocks.iter().enumerate() {
            cross_macs += ops::linear_ex(ctx, w, &b.cross_k_w, enc_out.buffer, None, state.cross_k[l].buffer, t_valid, false, 1.0, ActKind::None, Some(&state.xq_qs), Some(&state.xq_sc), enc_pq, false)?;
            cross_macs += ops::linear_ex(ctx, w, &b.cross_v_w, enc_out.buffer, None, state.cross_v[l].buffer, t_valid, false, 1.0, ActKind::None, Some(&state.xq_qs), Some(&state.xq_sc), enc_pq, false)?;
        }
        ctx.barrier_compute();
        ctx.maybe_split_submit(cross_macs)?;
        for (l, b) in w.dec_blocks.iter().enumerate() {
            ops::rms_norm_rows_ex(ctx, w, state.cross_k[l].buffer, b.cross_k_norm, state.cross_k[l].buffer, t_valid * nh, hd, 0, 0, eps, false)?;
        }
        ctx.barrier_compute();
    }
    ctx.submit_and_wait()
}

#[allow(clippy::too_many_arguments)]
fn record_decoder_graph(
    ctx: &mut VkContext,
    hp: &HParams,
    w: &GpuCohereWeights,
    tokens: &[i32],
    past_len: usize,
    t_valid: usize,
    state: &mut GpuDecoderState,
) -> RoarResult<()> {
    let n_tok = tokens.len();
    let dm = hp.dec_d_model;
    let d_ff = hp.dec_d_ff;
    let nh = hp.dec_n_heads;
    let n_kv = hp.dec_n_kv_heads;
    let hd = hp.dec_head_dim;
    let kv_dim = state.kv_dim;
    let eps = hp.dec_rms_eps;
    let use_rope_tables = past_len + n_tok <= w.dec_rope_max_pos;

    state.ensure_token_scratch(ctx, n_tok, hp)?;
    ctx.begin_batch()?;

    for (t, &tok) in tokens.iter().enumerate() {
        let idx = usize::try_from(tok).map_err(|_| RoarError::invalid_arg("cohere-vk: negative token"))?;
        if idx >= hp.vocab_size {
            let _ = ctx.submit_and_wait();
            return Err(RoarError::invalid_arg(format!(
                "cohere-vk: token id {idx} exceeds vocab {}",
                hp.vocab_size
            )));
        }
        ops::embed_lookup_ex(ctx, w, &w.dec_embed, idx as u32, state.x.buffer, (t * dm) as u32, false)?;
    }
    ctx.barrier_compute();

    for (l, b) in w.dec_blocks.iter().enumerate() {
        // 1. Causal self-attention (GQA; shared quant_act + concurrent Q/K/V, norm, rope, kv_write)
        ops::rms_norm_rows(ctx, w, state.x.buffer, b.norm_self_w, state.h.buffer, n_tok, dm, 0, 0, eps)?;
        let h_pq = ops::quantize_act(ctx, state.h.buffer, n_tok, dm, &state.xq_qs, &state.xq_sc)?;
        let mut qkv_macs = 0u64;
        qkv_macs += ops::linear_ex(ctx, w, &b.self_q_w, state.h.buffer, None, state.q.buffer, n_tok, false, 1.0, ActKind::None, Some(&state.xq_qs), Some(&state.xq_sc), h_pq, false)?;
        qkv_macs += ops::linear_ex(ctx, w, &b.self_k_w, state.h.buffer, None, state.k.buffer, n_tok, false, 1.0, ActKind::None, Some(&state.xq_qs), Some(&state.xq_sc), h_pq, false)?;
        qkv_macs += ops::linear_ex(ctx, w, &b.self_v_w, state.h.buffer, None, state.v.buffer, n_tok, false, 1.0, ActKind::None, Some(&state.xq_qs), Some(&state.xq_sc), h_pq, false)?;
        ctx.barrier_compute();
        ctx.maybe_split_submit(qkv_macs)?;

        ops::rms_norm_rows_ex(ctx, w, state.q.buffer, b.self_q_norm, state.q.buffer, n_tok * nh, hd, 0, 0, eps, false)?;
        ops::rms_norm_rows_ex(ctx, w, state.k.buffer, b.self_k_norm, state.k.buffer, n_tok * n_kv, hd, 0, 0, eps, false)?;
        ctx.barrier_compute();

        ops::rope_neox_inplace_ex(ctx, w, state.q.buffer, w.dec_rope_cos, w.dec_rope_sin, n_tok, nh, hd, past_len, hp.dec_rope_theta, use_rope_tables, false)?;
        ops::rope_neox_inplace_ex(ctx, w, state.k.buffer, w.dec_rope_cos, w.dec_rope_sin, n_tok, n_kv, hd, past_len, hp.dec_rope_theta, use_rope_tables, false)?;
        ctx.barrier_compute();

        if state.use_fp16_kv {
            ops::kv_write_f16_ex(ctx, state.k.buffer, state.self_k[l].buffer, n_tok, n_kv, hd, state.max_ctx, past_len, false)?;
            ops::kv_write_f16_ex(ctx, state.v.buffer, state.self_v[l].buffer, n_tok, n_kv, hd, state.max_ctx, past_len, false)?;
        } else {
            let dst_off = (past_len * kv_dim) as u32;
            ops::kv_write_ex(ctx, state.k.buffer, state.self_k[l].buffer, n_tok * kv_dim, 0, dst_off, false)?;
            ops::kv_write_ex(ctx, state.v.buffer, state.self_v[l].buffer, n_tok * kv_dim, 0, dst_off, false)?;
        }
        ctx.barrier_compute();

        ops::dec_attn(
            ctx,
            state.q.buffer,
            state.self_k[l].buffer,
            state.self_v[l].buffer,
            state.attn_out.buffer,
            n_tok,
            past_len,
            past_len + n_tok,
            nh,
            n_kv,
            hd,
            true,
            state.max_ctx,
            state.use_fp16_kv,
        )?;
        ops::linear(ctx, w, &b.self_out_w, state.attn_out.buffer, None, state.x.buffer, n_tok, true, 1.0, Some(&state.xq_qs), Some(&state.xq_sc))?;

        // 2. Cross-attention over cached encoder keys/values
        ops::rms_norm_rows(ctx, w, state.x.buffer, b.norm_cross_w, state.h.buffer, n_tok, dm, 0, 0, eps)?;
        ops::linear(ctx, w, &b.cross_q_w, state.h.buffer, None, state.q.buffer, n_tok, false, 1.0, Some(&state.xq_qs), Some(&state.xq_sc))?;
        ops::rms_norm_rows(ctx, w, state.q.buffer, b.cross_q_norm, state.q.buffer, n_tok * nh, hd, 0, 0, eps)?;
        ops::dec_attn(
            ctx,
            state.q.buffer,
            state.cross_k[l].buffer,
            state.cross_v[l].buffer,
            state.attn_out.buffer,
            n_tok,
            0,
            t_valid,
            nh,
            nh,
            hd,
            false,
            state.cross_cap,
            state.use_fp16_kv,
        )?;
        ops::linear(ctx, w, &b.cross_out_w, state.attn_out.buffer, None, state.x.buffer, n_tok, true, 1.0, Some(&state.xq_qs), Some(&state.xq_sc))?;

        // 3. SwiGLU MLP (shared quant_act + concurrent gate/up)
        ops::rms_norm_rows(ctx, w, state.x.buffer, b.norm_ff_w, state.h.buffer, n_tok, dm, 0, 0, eps)?;
        let h_pq = ops::quantize_act(ctx, state.h.buffer, n_tok, dm, &state.xq_qs, &state.xq_sc)?;
        let mut ff_macs = 0u64;
        ff_macs += ops::linear_ex(ctx, w, &b.ff_gate_w, state.h.buffer, None, state.gate.buffer, n_tok, false, 1.0, ActKind::None, Some(&state.xq_qs), Some(&state.xq_sc), h_pq, false)?;
        ff_macs += ops::linear_ex(ctx, w, &b.ff_up_w, state.h.buffer, None, state.up.buffer, n_tok, false, 1.0, ActKind::None, Some(&state.xq_qs), Some(&state.xq_sc), h_pq, false)?;
        ctx.barrier_compute();
        ctx.maybe_split_submit(ff_macs)?;
        ops::swiglu_split(ctx, state.gate.buffer, state.up.buffer, state.sw.buffer, n_tok * d_ff)?;
        ops::linear(ctx, w, &b.ff_down_w, state.sw.buffer, None, state.x.buffer, n_tok, true, 1.0, Some(&state.xq_qs), Some(&state.xq_sc))?;
    }

    // Final RMSNorm on last token only -> tied LM head (M = 1 -> fast GEMV).
    let last_off = ((n_tok - 1) * dm) as u32;
    ops::rms_norm_rows(ctx, w, state.x.buffer, w.dec_final_norm, state.h.buffer, 1, dm, last_off, 0, eps)?;
    ops::linear(ctx, w, &w.dec_embed, state.h.buffer, None, state.logits_gpu.buffer, 1, false, 1.0, None, None)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_decoder_forward_argmax_gpu(
    ctx: &mut VkContext,
    hp: &HParams,
    w: &GpuCohereWeights,
    tokens: &[i32],
    past_len: usize,
    t_valid: usize,
    state: &mut GpuDecoderState,
) -> RoarResult<i32> {
    record_decoder_graph(ctx, hp, w, tokens, past_len, t_valid, state)?;

    let s1 = ArgmaxS1Push {
        n: hp.vocab_size as u32,
        off_logits: 0,
    };
    ctx.dispatch(
        ctx.pipes.argmax_s1,
        &[state.logits_gpu.buffer, state.argmax_part_val.buffer, state.argmax_part_idx.buffer],
        &[false, true, true],
        as_bytes(&s1),
        ARGMAX_N_PARTS as u32,
        1,
        1,
    )?;
    ctx.barrier_compute();

    let uma_direct = state.argmax_out_host.is_device_local && !state.argmax_out_host.mapped.is_null();
    let dst_buf = if uma_direct {
        state.argmax_out_host.buffer
    } else {
        state.argmax_out_dev.buffer
    };
    let s2 = ArgmaxS2Push {
        n_parts: ARGMAX_N_PARTS as u32,
    };
    ctx.dispatch(
        ctx.pipes.argmax_s2,
        &[state.argmax_part_val.buffer, state.argmax_part_idx.buffer, dst_buf],
        &[false, false, true],
        as_bytes(&s2),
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
            (ctx.fns.cmd_copy_buffer)(
                ctx.active_cb(),
                state.argmax_out_dev.buffer,
                state.argmax_out_host.buffer,
                1,
                &region,
            );
        }
    }

    ctx.submit_and_wait()?;
    invalidate_host_buf(ctx, &state.argmax_out_host, 0, 16)?;
    let tok = unsafe { std::ptr::read_volatile(state.argmax_out_host.mapped.cast::<u32>()) };
    Ok(if tok == u32::MAX { 0 } else { tok as i32 })
}

#[allow(clippy::too_many_arguments)]
fn run_decoder_forward_gpu(
    ctx: &mut VkContext,
    hp: &HParams,
    w: &GpuCohereWeights,
    tokens: &[i32],
    past_len: usize,
    t_valid: usize,
    state: &mut GpuDecoderState,
) -> RoarResult<()> {
    record_decoder_graph(ctx, hp, w, tokens, past_len, t_valid, state)?;
    ctx.submit_and_wait()?;

    let out_bytes = unsafe {
        std::slice::from_raw_parts_mut(state.logits_host.as_mut_ptr().cast::<u8>(), hp.vocab_size * 4)
    };
    read_device_buffer(ctx, &state.logits_gpu, out_bytes)
}

#[allow(clippy::too_many_arguments)]
pub fn decode_gpu(
    ctx: &mut VkContext,
    hp: &HParams,
    w: &GpuCohereWeights,
    enc_out: &VkBuf,
    t_valid: usize,
    prompt: &[i32],
    boost: Option<&PhraseBoost>,
    state: &mut GpuDecoderState,
    cancel: CancelCheck<'_>,
    mut observer: Option<&mut (dyn LayerObserver + '_)>,
) -> RoarResult<DecodeResult> {
    let mut result = DecodeResult::default();
    let p_len = prompt.len();
    if p_len == 0 || p_len + 1 > state.max_ctx {
        return Err(RoarError::invalid_arg("cohere-vk: invalid prompt length"));
    }

    prepare_cross_kv_gpu(ctx, hp, w, enc_out, t_valid, state)?;

    let use_gpu_argmax = observer.is_none() && boost.is_none();
    let mut boost_state = PhraseBoost::K_START;

    // Prompt prefill (step 0).
    let first_tok = if use_gpu_argmax {
        run_decoder_forward_argmax_gpu(ctx, hp, w, prompt, 0, t_valid, state)?
    } else {
        run_decoder_forward_gpu(ctx, hp, w, prompt, 0, t_valid, state)?;
        if let Some(obs) = observer.as_deref_mut() {
            obs.observe("decoder_logits_step_0", &[hp.vocab_size], &state.logits_host);
        }
        pick_token(&mut state.logits_host, hp.eos_id, boost, &mut boost_state)
    };

    if first_tok == hp.eos_id {
        result.hit_eos = true;
        return Ok(result);
    }
    result.tokens.push(first_tok);
    if stop_on_loop(&mut result.tokens) {
        result.repetition = true;
        return Ok(result);
    }
    if p_len + 1 >= state.max_ctx {
        trim_loop(&mut result.tokens);
        result.truncated = true;
        return Ok(result);
    }

    let mut n_past = p_len;
    let mut step_idx = 1usize;

    loop {
        if cancel.is_cancelled() {
            return Err(RoarError::cancelled());
        }
        let cur_tok = *result.tokens.last().expect("tokens non-empty");
        let chosen = if use_gpu_argmax {
            run_decoder_forward_argmax_gpu(ctx, hp, w, &[cur_tok], n_past, t_valid, state)?
        } else {
            run_decoder_forward_gpu(ctx, hp, w, &[cur_tok], n_past, t_valid, state)?;
            if let Some(obs) = observer.as_deref_mut() {
                let name = format!("decoder_logits_step_{step_idx}");
                obs.observe(&name, &[hp.vocab_size], &state.logits_host);
            }
            pick_token(&mut state.logits_host, hp.eos_id, boost, &mut boost_state)
        };
        n_past += 1;
        step_idx += 1;

        if chosen == hp.eos_id {
            result.hit_eos = true;
            return Ok(result);
        }
        result.tokens.push(chosen);
        if stop_on_loop(&mut result.tokens) {
            result.repetition = true;
            return Ok(result);
        }
        if n_past + 1 >= state.max_ctx {
            trim_loop(&mut result.tokens);
            result.truncated = true;
            return Ok(result);
        }
    }
}
