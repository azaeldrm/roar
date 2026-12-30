use roar_core::cancel::CancelCheck;
use roar_core::{LayerObserver, RoarError, RoarResult};
use roar_cpu::whisper::ops::LAYER_NORM_EPS;
use roar_cpu::whisper::weights::WhisperHParams;

use crate::vk::buffer::{
    alloc_buffer_raw, free_buffer, read_device_buffer, upload_into_buf, BufKind, VkBuf,
};
use crate::vk::push::ActKind;
use crate::vk::VkContext;

use super::ops;
use super::weights::GpuWhisperWeights;

#[derive(Default)]
pub struct GpuWhisperEncoderState {
    mel_in: VkBuf,
    im2col: VkBuf,
    stem_a: VkBuf,
    x: VkBuf,
    h: VkBuf,
    q: VkBuf,
    k: VkBuf,
    v: VkBuf,
    attn_out: VkBuf,
    ff: VkBuf,
    enc_out: VkBuf,
    xq_qs: VkBuf,
    xq_sc: VkBuf,
}

impl GpuWhisperEncoderState {
    fn ensure_buf(ctx: &VkContext, buf: &mut VkBuf, bytes: usize) -> RoarResult<()> {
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
        free_buffer(ctx, &mut self.im2col);
        free_buffer(ctx, &mut self.stem_a);
        free_buffer(ctx, &mut self.x);
        free_buffer(ctx, &mut self.h);
        free_buffer(ctx, &mut self.q);
        free_buffer(ctx, &mut self.k);
        free_buffer(ctx, &mut self.v);
        free_buffer(ctx, &mut self.attn_out);
        free_buffer(ctx, &mut self.ff);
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
    hp: &WhisperHParams,
    w: &GpuWhisperWeights,
    mel_cf: &[f32],
    n_mel_frames: usize,
    state: &mut GpuWhisperEncoderState,
    read_back_enc_out: Option<&mut Vec<f32>>,
    cancel: CancelCheck<'_>,
    mut observer: Option<&mut (dyn LayerObserver + '_)>,
) -> RoarResult<usize> {
    let n_mels = hp.enc_num_mel_bins;
    let d = hp.enc_d_model;
    let d_ff = hp.enc_ffn_dim;
    let n_heads = hp.enc_n_heads;
    let head_dim = hp.enc_head_dim;

    if n_mel_frames == 0 || !n_mel_frames.is_multiple_of(2) {
        return Err(RoarError::invalid_arg(format!(
            "whisper-vk: n_mel_frames ({n_mel_frames}) must be positive and even"
        )));
    }
    let t_enc = n_mel_frames / 2;
    if t_enc > hp.enc_max_source_positions {
        return Err(RoarError::input_too_long(format!(
            "whisper-vk: t_enc ({t_enc}) exceeds max_source_positions ({})",
            hp.enc_max_source_positions
        )));
    }
    if mel_cf.len() < n_mels * n_mel_frames {
        return Err(RoarError::invalid_arg("whisper-vk: mel buffer too short"));
    }

    let mel_bytes = unsafe {
        std::slice::from_raw_parts(mel_cf.as_ptr().cast::<u8>(), n_mels * n_mel_frames * 4)
    };
    upload_into_buf(ctx, &mut state.mel_in, mel_bytes)?;

    let td = t_enc * d;
    let im2col_elems = (n_mel_frames * n_mels * 3).max(t_enc * d * 3);
    GpuWhisperEncoderState::ensure_buf(ctx, &mut state.im2col, im2col_elems * 4)?;
    GpuWhisperEncoderState::ensure_buf(ctx, &mut state.stem_a, n_mel_frames * d * 4)?;
    GpuWhisperEncoderState::ensure_buf(ctx, &mut state.x, td * 4)?;
    GpuWhisperEncoderState::ensure_buf(ctx, &mut state.h, td * 4)?;
    GpuWhisperEncoderState::ensure_buf(ctx, &mut state.q, td * 4)?;
    GpuWhisperEncoderState::ensure_buf(ctx, &mut state.k, td * 4)?;
    GpuWhisperEncoderState::ensure_buf(ctx, &mut state.v, td * 4)?;
    GpuWhisperEncoderState::ensure_buf(ctx, &mut state.attn_out, td * 4)?;
    GpuWhisperEncoderState::ensure_buf(ctx, &mut state.ff, t_enc * d_ff * 4)?;
    GpuWhisperEncoderState::ensure_buf(ctx, &mut state.enc_out, td * 4)?;

    if ctx.tier == crate::vk::VkTier::Dp4aVk13 {
        let max_k = d.max(d_ff);
        let max_blocks = t_enc * max_k.div_ceil(32);
        GpuWhisperEncoderState::ensure_buf(ctx, &mut state.xq_qs, max_blocks * 8 * 4)?;
        GpuWhisperEncoderState::ensure_buf(ctx, &mut state.xq_sc, max_blocks * 4)?;
    }

    ctx.begin_batch()?;

    // Conv1d stem 0: [n_mels, n_mel_frames] -> [n_mel_frames, d] (k=3, s=1, p=1) + fused GELU(erf)
    ops::im2col_1d(ctx, state.mel_in.buffer, state.im2col.buffer, n_mels, n_mel_frames, 3, 1, 1, false)?;
    ops::linear_ex(ctx, w, &w.conv0_w, state.im2col.buffer, 0, Some(w.conv0_b), state.stem_a.buffer, 0, n_mel_frames, false, 1.0, ActKind::GeluErf, None, None, false, true)?;

    if cancel.is_cancelled() {
        let _ = ctx.submit_and_wait();
        return Err(RoarError::cancelled());
    }

    // Conv1d stem 1: reads time-first stem_a directly (zero transpose!) -> [t_enc, d] (k=3, s=2, p=1) + fused GELU(erf)
    ops::im2col_1d(ctx, state.stem_a.buffer, state.im2col.buffer, d, n_mel_frames, 3, 2, 1, true)?;
    ops::linear_ex(ctx, w, &w.conv1_w, state.im2col.buffer, 0, Some(w.conv1_b), state.x.buffer, 0, t_enc, false, 1.0, ActKind::GeluErf, None, None, false, true)?;

    // When observing encoder_stem, add pos_emb explicitly before reading state.x.
    // Otherwise fuse pos_emb add into block 0's norm_attn (rk_norm mode 4).
    let fuse_pos_ln = observer.is_none() && !w.enc_blocks.is_empty();
    if !fuse_pos_ln {
        ops::add_pos_emb_inplace(ctx, w, state.x.buffer, w.enc_pos_emb, 0, td)?;
    }

    if let Some(obs) = observer.as_deref_mut() {
        ctx.submit_and_wait()?;
        let data = read_f32_vec(ctx, &state.x, td)?;
        obs.observe("encoder_stem", &[t_enc, d], &data);
        ctx.begin_batch()?;
    }

    for (li, b) in w.enc_blocks.iter().enumerate() {
        if cancel.is_cancelled() {
            let _ = ctx.submit_and_wait();
            return Err(RoarError::cancelled());
        }

        // Pre-LN self-attention (shared quant_act + concurrent Q/K/V)
        if li == 0 && fuse_pos_ln {
            ops::add_layer_norm_rows(ctx, w, state.x.buffer, w.enc_pos_emb, 0, b.norm_attn_w, b.norm_attn_b, state.h.buffer, t_enc, d, LAYER_NORM_EPS)?;
        } else {
            ops::layer_norm_rows(ctx, w, state.x.buffer, b.norm_attn_w, b.norm_attn_b, state.h.buffer, t_enc, d, LAYER_NORM_EPS)?;
        }
        let h_pq = ops::quantize_act(ctx, state.h.buffer, 0, t_enc, d, &state.xq_qs, &state.xq_sc)?;
        let mut qkv_macs = 0u64;
        qkv_macs += ops::linear_ex(ctx, w, &b.attn_q_w, state.h.buffer, 0, Some(b.attn_q_b), state.q.buffer, 0, t_enc, false, 1.0, ActKind::None, Some(&state.xq_qs), Some(&state.xq_sc), h_pq, false)?;
        qkv_macs += ops::linear_ex(ctx, w, &b.attn_k_w, state.h.buffer, 0, None, state.k.buffer, 0, t_enc, false, 1.0, ActKind::None, Some(&state.xq_qs), Some(&state.xq_sc), h_pq, false)?;
        qkv_macs += ops::linear_ex(ctx, w, &b.attn_v_w, state.h.buffer, 0, Some(b.attn_v_b), state.v.buffer, 0, t_enc, false, 1.0, ActKind::None, Some(&state.xq_qs), Some(&state.xq_sc), h_pq, false)?;
        ctx.barrier_compute();
        ctx.maybe_split_submit(qkv_macs)?;

        ops::enc_attn(ctx, state.q.buffer, state.k.buffer, state.v.buffer, state.attn_out.buffer, t_enc, t_enc, n_heads, head_dim)?;
        ops::linear(ctx, w, &b.attn_out_w, state.attn_out.buffer, Some(b.attn_out_b), state.x.buffer, t_enc, true, 1.0, Some(&state.xq_qs), Some(&state.xq_sc))?;

        // Pre-LN FFN: fc2(fused GELU_erf(fc1(LN(x))))
        ops::layer_norm_rows(ctx, w, state.x.buffer, b.norm_ffn_w, b.norm_ffn_b, state.h.buffer, t_enc, d, LAYER_NORM_EPS)?;
        ops::linear_ex(ctx, w, &b.ffn_fc1_w, state.h.buffer, 0, Some(b.ffn_fc1_b), state.ff.buffer, 0, t_enc, false, 1.0, ActKind::GeluErf, Some(&state.xq_qs), Some(&state.xq_sc), false, true)?;
        ops::linear(ctx, w, &b.ffn_fc2_w, state.ff.buffer, Some(b.ffn_fc2_b), state.x.buffer, t_enc, true, 1.0, Some(&state.xq_qs), Some(&state.xq_sc))?;

        if let Some(obs) = observer.as_deref_mut() {
            ctx.submit_and_wait()?;
            let data = read_f32_vec(ctx, &state.x, td)?;
            let name = format!("encoder_layer_{li}");
            obs.observe(&name, &[t_enc, d], &data);
            ctx.begin_batch()?;
        }
    }

    // Final LayerNorm -> enc_out
    ops::layer_norm_rows(ctx, w, state.x.buffer, w.enc_final_norm_w, w.enc_final_norm_b, state.enc_out.buffer, t_enc, d, LAYER_NORM_EPS)?;
    ctx.submit_and_wait()?;

    let need_read = observer.is_some() || read_back_enc_out.is_some();
    if need_read {
        let data = read_f32_vec(ctx, &state.enc_out, td)?;
        if let Some(obs) = observer {
            obs.observe("encoder_out", &[t_enc, d], &data);
        }
        if let Some(dst) = read_back_enc_out {
            *dst = data;
        }
    }

    Ok(t_enc)
}
