use roar_core::cancel::CancelCheck;
use roar_core::{LayerObserver, RoarError, RoarResult};
use roar_cpu::cohere::weights::{subsample_stage, HParams};

use crate::vk::buffer::{alloc_buffer_raw, free_buffer, read_device_buffer, upload_into_buf, BufKind, VkBuf};
use crate::vk::push::ActKind;
use crate::vk::VkContext;

use super::ops;
use super::weights::GpuCohereWeights;

/// Reusable GPU scratch buffers for the Cohere Conformer encoder.
#[derive(Default)]
pub struct GpuEncoderState {
    mel_in: VkBuf,
    mel_t: VkBuf,
    sub_a: VkBuf,
    sub_b: VkBuf,
    stem_flat: VkBuf,

    x: VkBuf,
    h: VkBuf,
    gate: VkBuf,
    up: VkBuf,
    sw: VkBuf,
    q: VkBuf,
    k: VkBuf,
    v: VkBuf,
    attn_out: VkBuf,
    conv_pw1: VkBuf,
    conv_glu: VkBuf,
    conv_dw: VkBuf,
    conv_pw2: VkBuf,
    enc_out: VkBuf,

    // Optional DP4A activation quantization scratch
    xq_qs: VkBuf,
    xq_sc: VkBuf,
}

impl GpuEncoderState {
    pub fn ensure_buf(ctx: &VkContext, buf: &mut VkBuf, bytes: usize) -> RoarResult<()> {
        if buf.is_valid() && buf.size >= bytes {
            return Ok(());
        }
        if buf.is_valid() {
            free_buffer(ctx, buf);
        }
        *buf = alloc_buffer_raw(
            &ctx.fns,
            ctx.device,
            &ctx.mem_props,
            ctx.is_uma,
            bytes,
            BufKind::Device,
        )?;
        Ok(())
    }

    pub fn enc_out_buf(&self) -> &VkBuf {
        &self.enc_out
    }

    pub fn free(mut self, ctx: &VkContext) {
        free_buffer(ctx, &mut self.mel_in);
        free_buffer(ctx, &mut self.mel_t);
        free_buffer(ctx, &mut self.sub_a);
        free_buffer(ctx, &mut self.sub_b);
        free_buffer(ctx, &mut self.stem_flat);
        free_buffer(ctx, &mut self.x);
        free_buffer(ctx, &mut self.h);
        free_buffer(ctx, &mut self.gate);
        free_buffer(ctx, &mut self.up);
        free_buffer(ctx, &mut self.sw);
        free_buffer(ctx, &mut self.q);
        free_buffer(ctx, &mut self.k);
        free_buffer(ctx, &mut self.v);
        free_buffer(ctx, &mut self.attn_out);
        free_buffer(ctx, &mut self.conv_pw1);
        free_buffer(ctx, &mut self.conv_glu);
        free_buffer(ctx, &mut self.conv_dw);
        free_buffer(ctx, &mut self.conv_pw2);
        free_buffer(ctx, &mut self.enc_out);
        free_buffer(ctx, &mut self.xq_qs);
        free_buffer(ctx, &mut self.xq_sc);
    }
}

fn read_f32_vec(ctx: &mut VkContext, buf: &VkBuf, len: usize) -> RoarResult<Vec<f32>> {
    let mut out = vec![0.0f32; len];
    let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), len * 4) };
    read_device_buffer(ctx, buf, bytes)?;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn run_encoder_gpu(
    ctx: &mut VkContext,
    hp: &HParams,
    w: &GpuCohereWeights,
    mel: &[f32],
    n_mel_frames: usize,
    n_mel_valid: usize,
    state: &mut GpuEncoderState,
    read_back_enc_out: Option<&mut Vec<f32>>,
    cancel: CancelCheck<'_>,
    mut observer: Option<&mut (dyn LayerObserver + '_)>,
) -> RoarResult<usize> {
    let d = hp.enc_d_model;
    let d_ff = hp.enc_d_ff;
    let nh = hp.enc_n_heads;
    let hd = hp.enc_head_dim;
    let sc = hp.sub_channels;
    let sk = hp.sub_kernel;
    let stride = hp.sub_stride;
    let pad = (sk - 1) / 2;

    if mel.len() < hp.n_mels * n_mel_frames {
        return Err(RoarError::invalid_arg("cohere-vk: mel buffer too short"));
    }

    // Compute subsampling dimensions upfront.
    let mut t_full = subsample_stage(n_mel_frames, hp);
    let mut t_valid = subsample_stage(n_mel_valid, hp);
    let mut f_cur = subsample_stage(hp.n_mels, hp);
    if t_valid == 0 {
        return Err(RoarError::invalid_arg("cohere-vk: audio too short for encoder"));
    }
    let mut max_sub_elems = sc * t_full * f_cur;
    let mut t_valid_final = t_valid;
    let mut t_full_final = t_full;
    let mut f_cur_final = f_cur;
    for _ in 0..(hp.sub_n_stages - 1) {
        t_full_final = subsample_stage(t_full_final, hp);
        t_valid_final = subsample_stage(t_valid_final, hp);
        f_cur_final = subsample_stage(f_cur_final, hp);
        if t_valid_final == 0 {
            return Err(RoarError::invalid_arg("cohere-vk: audio too short for encoder"));
        }
        max_sub_elems = max_sub_elems.max(sc * t_full_final * f_cur_final);
    }
    let flat_dim = sc * f_cur_final;

    // Upload mel input (reusing buffer across runs).
    let mel_bytes = unsafe {
        std::slice::from_raw_parts(mel.as_ptr().cast::<u8>(), hp.n_mels * n_mel_frames * 4)
    };
    upload_into_buf(ctx, &mut state.mel_in, mel_bytes)?;

    // Ensure scratch buffers.
    GpuEncoderState::ensure_buf(ctx, &mut state.mel_t, hp.n_mels * n_mel_frames * 4)?;
    GpuEncoderState::ensure_buf(ctx, &mut state.sub_a, max_sub_elems * 4)?;
    GpuEncoderState::ensure_buf(ctx, &mut state.sub_b, max_sub_elems * 4)?;
    GpuEncoderState::ensure_buf(ctx, &mut state.stem_flat, t_valid_final * flat_dim * 4)?;
    GpuEncoderState::ensure_buf(ctx, &mut state.x, t_valid_final * d * 4)?;
    GpuEncoderState::ensure_buf(ctx, &mut state.h, t_valid_final * d * 4)?;
    GpuEncoderState::ensure_buf(ctx, &mut state.gate, t_valid_final * d_ff * 4)?;
    GpuEncoderState::ensure_buf(ctx, &mut state.up, t_valid_final * d_ff * 4)?;
    GpuEncoderState::ensure_buf(ctx, &mut state.sw, t_valid_final * d_ff * 4)?;
    GpuEncoderState::ensure_buf(ctx, &mut state.q, t_valid_final * d * 4)?;
    GpuEncoderState::ensure_buf(ctx, &mut state.k, t_valid_final * d * 4)?;
    GpuEncoderState::ensure_buf(ctx, &mut state.v, t_valid_final * d * 4)?;
    GpuEncoderState::ensure_buf(ctx, &mut state.attn_out, t_valid_final * d * 4)?;
    GpuEncoderState::ensure_buf(ctx, &mut state.conv_pw1, t_valid_final * 2 * d * 4)?;
    GpuEncoderState::ensure_buf(ctx, &mut state.conv_glu, t_valid_final * d * 4)?;
    GpuEncoderState::ensure_buf(ctx, &mut state.conv_dw, t_valid_final * d * 4)?;
    GpuEncoderState::ensure_buf(ctx, &mut state.conv_pw2, t_valid_final * d * 4)?;
    GpuEncoderState::ensure_buf(ctx, &mut state.enc_out, t_valid_final * hp.dec_d_model * 4)?;

    // Quantized activation scratch (only needed for DP4A tier).
    if ctx.tier == crate::vk::VkTier::Dp4aVk13 {
        let max_k = d.max(d_ff).max(flat_dim);
        let max_blocks = t_valid_final * max_k.div_ceil(32);
        GpuEncoderState::ensure_buf(ctx, &mut state.xq_qs, max_blocks * 8 * 4)?;
        GpuEncoderState::ensure_buf(ctx, &mut state.xq_sc, max_blocks * 4)?;
    }

    let use_rope_tables = t_valid_final <= w.enc_rope_max_pos;

    ctx.begin_batch()?;

    // 1. Transpose mel [n_mels, n_mel_frames] -> [n_mel_frames, n_mels].
    ops::mel_transpose(ctx, state.mel_in.buffer, state.mel_t.buffer, hp.n_mels, n_mel_frames)?;

    // 2. Stage 0: conv2d -> mask -> SiLU.
    ops::conv2d_sub(
        ctx,
        w,
        state.mel_t.buffer,
        w.pre_encode.conv0_w,
        w.pre_encode.conv0_b,
        state.sub_a.buffer,
        0,
        1,
        n_mel_frames,
        hp.n_mels,
        sc,
        t_full,
        f_cur,
        t_valid,
        sk,
        sk,
        stride,
        pad,
        true,
    )?;

    // 3. Remaining subsampling stages: depthwise -> pointwise + SiLU.
    for st in 0..(hp.sub_n_stages - 1) {
        let t_in = t_full;
        let f_in = f_cur;
        t_full = subsample_stage(t_full, hp);
        t_valid = subsample_stage(t_valid, hp);
        f_cur = subsample_stage(f_cur, hp);

        ops::conv2d_sub(
            ctx,
            w,
            state.sub_a.buffer,
            w.pre_encode.dw_w[st],
            w.pre_encode.dw_b[st],
            state.sub_b.buffer,
            1,
            sc,
            t_in,
            f_in,
            sc,
            t_full,
            f_cur,
            t_valid,
            sk,
            sk,
            stride,
            pad,
            false,
        )?;
        ops::conv2d_sub(
            ctx,
            w,
            state.sub_b.buffer,
            w.pre_encode.pw_w[st],
            w.pre_encode.pw_b[st],
            state.sub_a.buffer,
            2,
            sc,
            t_full,
            f_cur,
            sc,
            t_full,
            f_cur,
            t_valid,
            1,
            1,
            1,
            0,
            true,
        )?;
    }

    // 4. Flatten [sc, t_full, f_cur] -> [t_valid, flat_dim] & project to d_model.
    ops::sub_flatten(
        ctx,
        state.sub_a.buffer,
        state.stem_flat.buffer,
        sc,
        t_full,
        t_valid,
        f_cur,
    )?;
    ops::linear(
        ctx,
        w,
        &w.pre_encode.out_w,
        state.stem_flat.buffer,
        Some(w.pre_encode.out_b),
        state.x.buffer,
        t_valid,
        false,
        1.0,
        Some(&state.xq_qs),
        Some(&state.xq_sc),
    )?;

    if let Some(obs) = observer.as_deref_mut() {
        ctx.submit_and_wait()?;
        let data = read_f32_vec(ctx, &state.x, t_valid * d)?;
        obs.observe("encoder_stem", &[t_valid, d], &data);
        ctx.begin_batch()?;
    }

    // 5. Conformer blocks.
    for (il, b) in w.enc_blocks.iter().enumerate() {
        if cancel.is_cancelled() {
            let _ = ctx.submit_and_wait();
            return Err(RoarError::cancelled());
        }

        // Half-step SwiGLU FFN 1 (shared quant_act + concurrent gate/up)
        ops::rms_norm_rows(ctx, w, state.x.buffer, b.norm_ff1_w, state.h.buffer, t_valid, d, 0, 0, hp.enc_rms_eps)?;
        let h_pq = ops::quantize_act(ctx, state.h.buffer, t_valid, d, &state.xq_qs, &state.xq_sc)?;
        let mut ff1_macs = 0u64;
        ff1_macs += ops::linear_ex(ctx, w, &b.ff1_gate_w, state.h.buffer, b.ff1_gate_b, state.gate.buffer, t_valid, false, 1.0, ActKind::None, Some(&state.xq_qs), Some(&state.xq_sc), h_pq, false)?;
        ff1_macs += ops::linear_ex(ctx, w, &b.ff1_up_w, state.h.buffer, b.ff1_up_b, state.up.buffer, t_valid, false, 1.0, ActKind::None, Some(&state.xq_qs), Some(&state.xq_sc), h_pq, false)?;
        ctx.barrier_compute();
        ctx.maybe_split_submit(ff1_macs)?;
        ops::swiglu_split(ctx, state.gate.buffer, state.up.buffer, state.sw.buffer, t_valid * d_ff)?;
        ops::linear(ctx, w, &b.ff1_down_w, state.sw.buffer, b.ff1_down_b, state.x.buffer, t_valid, true, hp.enc_ffn_scale, Some(&state.xq_qs), Some(&state.xq_sc))?;

        // Self-attention with Q/K RMSNorm and NeoX RoPE (shared quant_act + concurrent Q/K/V, norm, rope)
        ops::rms_norm_rows(ctx, w, state.x.buffer, b.norm_attn_w, state.h.buffer, t_valid, d, 0, 0, hp.enc_rms_eps)?;
        let h_pq = ops::quantize_act(ctx, state.h.buffer, t_valid, d, &state.xq_qs, &state.xq_sc)?;
        let mut qkv_macs = 0u64;
        qkv_macs += ops::linear_ex(ctx, w, &b.attn_q_w, state.h.buffer, None, state.q.buffer, t_valid, false, 1.0, ActKind::None, Some(&state.xq_qs), Some(&state.xq_sc), h_pq, false)?;
        qkv_macs += ops::linear_ex(ctx, w, &b.attn_k_w, state.h.buffer, None, state.k.buffer, t_valid, false, 1.0, ActKind::None, Some(&state.xq_qs), Some(&state.xq_sc), h_pq, false)?;
        qkv_macs += ops::linear_ex(ctx, w, &b.attn_v_w, state.h.buffer, None, state.v.buffer, t_valid, false, 1.0, ActKind::None, Some(&state.xq_qs), Some(&state.xq_sc), h_pq, false)?;
        ctx.barrier_compute();
        ctx.maybe_split_submit(qkv_macs)?;

        ops::rms_norm_rows_ex(ctx, w, state.q.buffer, b.attn_q_norm, state.q.buffer, t_valid * nh, hd, 0, 0, hp.enc_rms_eps, false)?;
        ops::rms_norm_rows_ex(ctx, w, state.k.buffer, b.attn_k_norm, state.k.buffer, t_valid * nh, hd, 0, 0, hp.enc_rms_eps, false)?;
        ctx.barrier_compute();

        ops::rope_neox_inplace_ex(ctx, w, state.q.buffer, w.enc_rope_cos, w.enc_rope_sin, t_valid, nh, hd, 0, hp.enc_rope_theta, use_rope_tables, false)?;
        ops::rope_neox_inplace_ex(ctx, w, state.k.buffer, w.enc_rope_cos, w.enc_rope_sin, t_valid, nh, hd, 0, hp.enc_rope_theta, use_rope_tables, false)?;
        ctx.barrier_compute();

        ops::enc_attn(ctx, state.q.buffer, state.k.buffer, state.v.buffer, state.attn_out.buffer, t_valid, t_valid, nh, hd)?;
        ops::linear(ctx, w, &b.attn_out_w, state.attn_out.buffer, b.attn_out_b, state.x.buffer, t_valid, true, 1.0, Some(&state.xq_qs), Some(&state.xq_sc))?;

        // Depthwise convolution module with folded BatchNorm + SiLU
        ops::rms_norm_rows(ctx, w, state.x.buffer, b.norm_conv_w, state.h.buffer, t_valid, d, 0, 0, hp.enc_rms_eps)?;
        ops::linear(ctx, w, &b.conv_pw1_w, state.h.buffer, b.conv_pw1_b, state.conv_pw1.buffer, t_valid, false, 1.0, Some(&state.xq_qs), Some(&state.xq_sc))?;
        ops::glu_rows(ctx, state.conv_pw1.buffer, state.conv_glu.buffer, t_valid, d)?;
        ops::dw_conv1d_bn_silu(
            ctx,
            w,
            state.conv_glu.buffer,
            b.conv_dw_w,
            b.conv_dw_b,
            b.conv_bn_alpha,
            b.conv_bn_beta,
            state.conv_dw.buffer,
            t_valid,
            t_valid,
            d,
            hp.enc_conv_kernel,
        )?;
        ops::linear(ctx, w, &b.conv_pw2_w, state.conv_dw.buffer, b.conv_pw2_b, state.x.buffer, t_valid, true, 1.0, Some(&state.xq_qs), Some(&state.xq_sc))?;

        // Half-step SwiGLU FFN 2 (shared quant_act + concurrent gate/up)
        ops::rms_norm_rows(ctx, w, state.x.buffer, b.norm_ff2_w, state.h.buffer, t_valid, d, 0, 0, hp.enc_rms_eps)?;
        let h_pq = ops::quantize_act(ctx, state.h.buffer, t_valid, d, &state.xq_qs, &state.xq_sc)?;
        let mut ff2_macs = 0u64;
        ff2_macs += ops::linear_ex(ctx, w, &b.ff2_gate_w, state.h.buffer, b.ff2_gate_b, state.gate.buffer, t_valid, false, 1.0, ActKind::None, Some(&state.xq_qs), Some(&state.xq_sc), h_pq, false)?;
        ff2_macs += ops::linear_ex(ctx, w, &b.ff2_up_w, state.h.buffer, b.ff2_up_b, state.up.buffer, t_valid, false, 1.0, ActKind::None, Some(&state.xq_qs), Some(&state.xq_sc), h_pq, false)?;
        ctx.barrier_compute();
        ctx.maybe_split_submit(ff2_macs)?;
        ops::swiglu_split(ctx, state.gate.buffer, state.up.buffer, state.sw.buffer, t_valid * d_ff)?;
        ops::linear(ctx, w, &b.ff2_down_w, state.sw.buffer, b.ff2_down_b, state.x.buffer, t_valid, true, hp.enc_ffn_scale, Some(&state.xq_qs), Some(&state.xq_sc))?;

        if let Some(obs) = observer.as_deref_mut() {
            ctx.submit_and_wait()?;
            let data = read_f32_vec(ctx, &state.x, t_valid * d)?;
            let name = format!("encoder_layer_{il}");
            obs.observe(&name, &[t_valid, d], &data);
            ctx.begin_batch()?;
        }
    }

    // 6. Final RMSNorm -> enc_dec_proj.
    ops::rms_norm_rows(ctx, w, state.x.buffer, w.enc_final_norm, state.h.buffer, t_valid, d, 0, 0, hp.enc_rms_eps)?;
    ops::linear(ctx, w, &w.enc_dec_proj, state.h.buffer, None, state.enc_out.buffer, t_valid, false, 1.0, Some(&state.xq_qs), Some(&state.xq_sc))?;

    ctx.submit_and_wait()?;

    let need_read = observer.is_some() || read_back_enc_out.is_some();
    if need_read {
        let data = read_f32_vec(ctx, &state.enc_out, t_valid * hp.dec_d_model)?;
        if let Some(obs) = observer {
            obs.observe("encoder_out", &[t_valid, hp.dec_d_model], &data);
        }
        if let Some(dst) = read_back_enc_out {
            *dst = data;
        }
    }

    Ok(t_valid)
}
