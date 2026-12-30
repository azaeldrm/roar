use roar_core::cancel::CancelCheck;
use roar_core::{LayerObserver, RoarError, RoarResult};
use roar_cpu::parakeet::encoder::fill_rel_pos_emb;
use roar_cpu::parakeet::weights::{ConvNormType, HParams, NORM_EPS};

use crate::vk::buffer::{
    alloc_buffer_raw, free_buffer, read_device_buffer, upload_device_buffer, upload_into_buf,
    BufKind, VkBuf,
};
use crate::vk::push::ActKind;
use crate::vk::VkContext;

use super::ops;
use super::weights::GpuParakeetWeights;

#[derive(Default)]
pub struct GpuParakeetEncoderState {
    mel_in: VkBuf,
    mel_t: VkBuf,
    sub_a: VkBuf,
    sub_b: VkBuf,
    stem_flat: VkBuf,

    x: VkBuf,
    h: VkBuf,
    ff_mid: VkBuf,
    ff_out: VkBuf,
    q: VkBuf,
    k: VkBuf,
    v: VkBuf,
    pos_emb_gpu: VkBuf,
    cached_pos_key: (usize, usize, usize), // (d_model, pos_len, zero_index)
    p_proj: VkBuf,
    attn_ctx: VkBuf,
    conv_pw1: VkBuf,
    conv_glu: VkBuf,
    conv_dw: VkBuf,
    conv_pw2: VkBuf,

    xq_qs: VkBuf,
    xq_sc: VkBuf,
    pos_xq_qs: VkBuf,
    pos_xq_sc: VkBuf,
    pos_xq_valid: bool,
}

impl GpuParakeetEncoderState {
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

    pub fn free(mut self, ctx: &VkContext) {
        free_buffer(ctx, &mut self.mel_in);
        free_buffer(ctx, &mut self.mel_t);
        free_buffer(ctx, &mut self.sub_a);
        free_buffer(ctx, &mut self.sub_b);
        free_buffer(ctx, &mut self.stem_flat);
        free_buffer(ctx, &mut self.x);
        free_buffer(ctx, &mut self.h);
        free_buffer(ctx, &mut self.ff_mid);
        free_buffer(ctx, &mut self.ff_out);
        free_buffer(ctx, &mut self.q);
        free_buffer(ctx, &mut self.k);
        free_buffer(ctx, &mut self.v);
        free_buffer(ctx, &mut self.pos_emb_gpu);
        free_buffer(ctx, &mut self.p_proj);
        free_buffer(ctx, &mut self.attn_ctx);
        free_buffer(ctx, &mut self.conv_pw1);
        free_buffer(ctx, &mut self.conv_glu);
        free_buffer(ctx, &mut self.conv_dw);
        free_buffer(ctx, &mut self.conv_pw2);
        free_buffer(ctx, &mut self.xq_qs);
        free_buffer(ctx, &mut self.xq_sc);
        free_buffer(ctx, &mut self.pos_xq_qs);
        free_buffer(ctx, &mut self.pos_xq_sc);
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
    w: &GpuParakeetWeights,
    mel: &[f32],
    n_mel_frames: usize,
    n_samples: usize,
    state: &mut GpuParakeetEncoderState,
    out_enc: &mut Vec<f32>,
    cancel: CancelCheck<'_>,
    mut observer: Option<&mut (dyn LayerObserver + '_)>,
) -> RoarResult<usize> {
    let d = hp.enc_d_model;
    let d_ff = hp.enc_d_ff;
    let nh = hp.enc_n_heads;
    let hd = hp.enc_head_dim;
    let sc = hp.enc_subsampling_channels;
    let n_mels = hp.fe_num_mels;

    if mel.len() < n_mels * n_mel_frames {
        return Err(RoarError::invalid_arg("parakeet-vk: mel buffer too short"));
    }

    let lens = hp.pre_encode_stage_lengths(n_samples, n_mel_frames);
    let mask_after_stride = hp.kestrel_length_masking && !hp.mask_after_pointwise;

    let t1 = HParams::subsampling_stage_out(n_mel_frames);
    let f1 = HParams::subsampling_stage_out(n_mels);
    let t2 = HParams::subsampling_stage_out(t1);
    let f2 = HParams::subsampling_stage_out(f1);
    let t_enc = HParams::subsampling_stage_out(t2);
    let f_cur = HParams::subsampling_stage_out(f2);

    if t1 == 0 || lens[3] == 0 || t_enc == 0 {
        return Err(RoarError::invalid_arg(
            "parakeet-vk: audio too short for encoder",
        ));
    }

    let t_valid = if hp.kestrel_length_masking {
        lens[3].min(t_enc)
    } else {
        t_enc
    };
    let max_sub_elems = (sc * t1 * f1).max(sc * t2 * f2).max(sc * t_enc * f_cur);
    let flat_dim = sc * f_cur;

    // Decide full vs local-window attention (matches roar-cpu/src/parakeet/encoder.rs).
    let band_covers_all = hp.enc_att_context_left >= 0
        && hp.enc_att_context_right >= 0
        && (t_enc.saturating_sub(1) as i32)
            <= hp.enc_att_context_left.min(hp.enc_att_context_right);
    let local_window = if !band_covers_all
        && hp.enc_att_context_left >= 0
        && hp.enc_att_context_right >= 0
    {
        Some((
            hp.enc_att_context_left as usize,
            hp.enc_att_context_right as usize,
        ))
    } else {
        None
    };

    let (pos_len, zero_index) = if let Some((wl, wr)) = local_window {
        (wl + wr + 1, wl)
    } else {
        (2 * t_enc - 1, t_enc - 1)
    };

    // Upload mel input (reusing buffer across runs).
    let mel_bytes = unsafe {
        std::slice::from_raw_parts(mel.as_ptr().cast::<u8>(), n_mels * n_mel_frames * 4)
    };
    upload_into_buf(ctx, &mut state.mel_in, mel_bytes)?;

    // Upload sinusoidal rel_pos_emb only when (d, pos_len, zero_index) changes.
    let pos_key = (d, pos_len, zero_index);
    if !state.pos_emb_gpu.is_valid() || state.cached_pos_key != pos_key {
        let mut pos_emb_host = Vec::new();
        fill_rel_pos_emb(d, pos_len, zero_index, &mut pos_emb_host);
        let pbytes = unsafe {
            std::slice::from_raw_parts(
                pos_emb_host.as_ptr().cast::<u8>(),
                pos_emb_host.len() * 4,
            )
        };
        if state.pos_emb_gpu.is_valid() {
            free_buffer(ctx, &mut state.pos_emb_gpu);
        }
        state.pos_emb_gpu = upload_device_buffer(ctx, pbytes)?;
        state.cached_pos_key = pos_key;
        state.pos_xq_valid = false;
    }

    // Ensure scratch buffers.
    let td = t_enc * d;
    GpuParakeetEncoderState::ensure_buf(ctx, &mut state.mel_t, n_mels * n_mel_frames * 4)?;
    GpuParakeetEncoderState::ensure_buf(ctx, &mut state.sub_a, max_sub_elems * 4)?;
    GpuParakeetEncoderState::ensure_buf(ctx, &mut state.sub_b, max_sub_elems * 4)?;
    GpuParakeetEncoderState::ensure_buf(ctx, &mut state.stem_flat, t_enc * flat_dim * 4)?;
    GpuParakeetEncoderState::ensure_buf(ctx, &mut state.x, td * 4)?;
    GpuParakeetEncoderState::ensure_buf(ctx, &mut state.h, td * 4)?;
    GpuParakeetEncoderState::ensure_buf(ctx, &mut state.ff_mid, t_enc * d_ff * 4)?;
    GpuParakeetEncoderState::ensure_buf(ctx, &mut state.ff_out, td * 4)?;
    GpuParakeetEncoderState::ensure_buf(ctx, &mut state.q, td * 4)?;
    GpuParakeetEncoderState::ensure_buf(ctx, &mut state.k, td * 4)?;
    GpuParakeetEncoderState::ensure_buf(ctx, &mut state.v, td * 4)?;
    GpuParakeetEncoderState::ensure_buf(ctx, &mut state.p_proj, pos_len * d * 4)?;
    GpuParakeetEncoderState::ensure_buf(ctx, &mut state.attn_ctx, td * 4)?;
    GpuParakeetEncoderState::ensure_buf(ctx, &mut state.conv_pw1, t_enc * 2 * d * 4)?;
    GpuParakeetEncoderState::ensure_buf(ctx, &mut state.conv_glu, td * 4)?;
    GpuParakeetEncoderState::ensure_buf(ctx, &mut state.conv_dw, td * 4)?;
    GpuParakeetEncoderState::ensure_buf(ctx, &mut state.conv_pw2, td * 4)?;

    if ctx.tier == crate::vk::VkTier::Dp4aVk13 {
        let max_m = t_enc.max(pos_len);
        let max_k = d.max(d_ff).max(flat_dim);
        let max_blocks = max_m * max_k.div_ceil(32);
        GpuParakeetEncoderState::ensure_buf(ctx, &mut state.xq_qs, max_blocks * 8 * 4)?;
        GpuParakeetEncoderState::ensure_buf(ctx, &mut state.xq_sc, max_blocks * 4)?;

        let pos_blocks = pos_len * d.div_ceil(32);
        let pos_qs_bytes = pos_blocks * 8 * 4;
        let pos_sc_bytes = pos_blocks * 4;
        if !state.pos_xq_qs.is_valid()
            || state.pos_xq_qs.size < pos_qs_bytes
            || !state.pos_xq_sc.is_valid()
            || state.pos_xq_sc.size < pos_sc_bytes
        {
            GpuParakeetEncoderState::ensure_buf(ctx, &mut state.pos_xq_qs, pos_qs_bytes)?;
            GpuParakeetEncoderState::ensure_buf(ctx, &mut state.pos_xq_sc, pos_sc_bytes)?;
            state.pos_xq_valid = false;
        }
    }

    let dw_pad_left = if hp.enc_conv_context_left >= 0 && hp.enc_conv_context_right >= 0 {
        hp.enc_conv_context_left as usize
    } else {
        (hp.enc_conv_kernel - 1) / 2
    };

    ctx.begin_batch()?;

    // Pre-quantize rel_pos_emb once per unique pos_key in DP4A tier.
    if ctx.tier == crate::vk::VkTier::Dp4aVk13 && pos_len >= 8 && !state.pos_xq_valid {
        state.pos_xq_valid = ops::quantize_act(
            ctx,
            state.pos_emb_gpu.buffer,
            pos_len,
            d,
            &state.pos_xq_qs,
            &state.pos_xq_sc,
        )?;
    }

    // 1. Transpose mel [n_mels, n_mel_frames] -> [n_mel_frames, n_mels].
    ops::mel_transpose(ctx, state.mel_in.buffer, state.mel_t.buffer, n_mels, n_mel_frames)?;

    // 2. Stage 0: conv0 (k=3, s=2, p=1) + ReLU + optional valid mask.
    let h_valid_0 = if hp.kestrel_length_masking {
        lens[1].min(t1)
    } else {
        t1
    };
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
        n_mels,
        sc,
        t1,
        f1,
        h_valid_0,
        3,
        3,
        2,
        1,
        2, // ReLU
    )?;

    // 3. Stage 1 & 2: dw (k=3, s=2, p=1) -> pw (1x1) + ReLU.
    let stages = [
        (w.pre_encode.conv2_w, w.pre_encode.conv2_b, w.pre_encode.conv3_w, w.pre_encode.conv3_b, t1, f1, t2, f2, lens[2]),
        (w.pre_encode.conv5_w, w.pre_encode.conv5_b, w.pre_encode.conv6_w, w.pre_encode.conv6_b, t2, f2, t_enc, f_cur, lens[3]),
    ];
    for (dw_w, dw_b, pw_w, pw_b, t_in, f_in, t_out, f_out, stage_valid) in stages {
        let dw_h_valid = if mask_after_stride {
            stage_valid.min(t_out)
        } else {
            t_out
        };
        let pw_h_valid = if hp.kestrel_length_masking && !mask_after_stride {
            stage_valid.min(t_out)
        } else {
            t_out
        };
        ops::conv2d_sub(
            ctx,
            w,
            state.sub_a.buffer,
            dw_w,
            dw_b,
            state.sub_b.buffer,
            1,
            sc,
            t_in,
            f_in,
            sc,
            t_out,
            f_out,
            dw_h_valid,
            3,
            3,
            2,
            1,
            0, // none
        )?;
        ops::conv2d_sub(
            ctx,
            w,
            state.sub_b.buffer,
            pw_w,
            pw_b,
            state.sub_a.buffer,
            2,
            sc,
            t_out,
            f_out,
            sc,
            t_out,
            f_out,
            pw_h_valid,
            1,
            1,
            1,
            0,
            2, // ReLU
        )?;
    }

    // 4. Flatten [sc, t_enc, f_cur] -> [t_enc, flat_dim] & project to d_model.
    ops::sub_flatten(ctx, state.sub_a.buffer, state.stem_flat.buffer, sc, t_enc, t_enc, f_cur)?;
    ops::linear(
        ctx,
        w,
        &w.pre_encode.out_w,
        state.stem_flat.buffer,
        Some(w.pre_encode.out_b),
        state.x.buffer,
        t_enc,
        false,
        1.0,
        Some(&state.xq_qs),
        Some(&state.xq_sc),
    )?;
    if hp.enc_xscaling {
        ops::scale_inplace(ctx, state.x.buffer, td, (d as f32).sqrt())?;
    }

    if let Some(obs) = observer.as_deref_mut() {
        ctx.submit_and_wait()?;
        let data = read_f32_vec(ctx, &state.x, td)?;
        obs.observe("encoder_stem", &[t_enc, d], &data);
        ctx.begin_batch()?;
    }

    // 5. FastConformer blocks.
    for (li, blk) in w.blocks.iter().enumerate() {
        if cancel.is_cancelled() {
            let _ = ctx.submit_and_wait();
            return Err(RoarError::cancelled());
        }

        // Macaron FF1: x += 0.5 * lin2(fused silu(lin1(LN(x))))
        ops::layer_norm_rows(ctx, w, state.x.buffer, blk.norm_ff1_w, blk.norm_ff1_b, state.h.buffer, t_enc, d, NORM_EPS)?;
        ops::linear_ex(ctx, w, &blk.ff1_lin1_w, state.h.buffer, blk.ff1_lin1_b, state.ff_mid.buffer, t_enc, false, 1.0, ActKind::Silu, Some(&state.xq_qs), Some(&state.xq_sc), false, true)?;
        ops::linear(ctx, w, &blk.ff1_lin2_w, state.ff_mid.buffer, blk.ff1_lin2_b, state.x.buffer, t_enc, true, 0.5, Some(&state.xq_qs), Some(&state.xq_sc))?;

        // RelPosMHSA: shared quant_act(h) + pre-quantized pos_emb -> 4 concurrent dispatches (Q, K, V, P)
        ops::layer_norm_rows(ctx, w, state.x.buffer, blk.norm_attn_w, blk.norm_attn_b, state.h.buffer, t_enc, d, NORM_EPS)?;
        let h_pq = ops::quantize_act(ctx, state.h.buffer, t_enc, d, &state.xq_qs, &state.xq_sc)?;
        let mut qkvp_macs = 0u64;
        qkvp_macs += ops::linear_ex(ctx, w, &blk.attn_q_w, state.h.buffer, blk.attn_q_b, state.q.buffer, t_enc, false, 1.0, ActKind::None, Some(&state.xq_qs), Some(&state.xq_sc), h_pq, false)?;
        qkvp_macs += ops::linear_ex(ctx, w, &blk.attn_k_w, state.h.buffer, blk.attn_k_b, state.k.buffer, t_enc, false, 1.0, ActKind::None, Some(&state.xq_qs), Some(&state.xq_sc), h_pq, false)?;
        qkvp_macs += ops::linear_ex(ctx, w, &blk.attn_v_w, state.h.buffer, blk.attn_v_b, state.v.buffer, t_enc, false, 1.0, ActKind::None, Some(&state.xq_qs), Some(&state.xq_sc), h_pq, false)?;
        qkvp_macs += ops::linear_ex(ctx, w, &blk.attn_pos_w, state.pos_emb_gpu.buffer, None, state.p_proj.buffer, pos_len, false, 1.0, ActKind::None, Some(&state.pos_xq_qs), Some(&state.pos_xq_sc), state.pos_xq_valid, false)?;
        ctx.barrier_compute();
        ctx.maybe_split_submit(qkvp_macs)?;
        ops::rel_pos_attn(
            ctx,
            w,
            state.q.buffer,
            state.k.buffer,
            state.v.buffer,
            state.p_proj.buffer,
            blk.attn_pos_u,
            blk.attn_pos_v,
            state.attn_ctx.buffer,
            t_enc,
            t_valid,
            pos_len,
            nh,
            hd,
            local_window,
        )?;
        ops::linear(ctx, w, &blk.attn_out_w, state.attn_ctx.buffer, blk.attn_out_b, state.x.buffer, t_enc, true, 1.0, Some(&state.xq_qs), Some(&state.xq_sc))?;

        // Conv module: x += PW2(SiLU(BN/LN(DW(GLU(PW1(LN_conv(x)))))))
        ops::layer_norm_rows(ctx, w, state.x.buffer, blk.norm_conv_w, blk.norm_conv_b, state.h.buffer, t_enc, d, NORM_EPS)?;
        ops::linear(ctx, w, &blk.conv_pw1_w, state.h.buffer, blk.conv_pw1_b, state.conv_pw1.buffer, t_enc, false, 1.0, Some(&state.xq_qs), Some(&state.xq_sc))?;
        ops::glu_rows(ctx, state.conv_pw1.buffer, state.conv_glu.buffer, t_enc, d)?;
        if hp.enc_conv_norm_type == ConvNormType::BatchNorm {
            ops::dw_conv1d(
                ctx,
                w,
                state.conv_glu.buffer,
                blk.conv_dw_w,
                blk.conv_dw_b,
                blk.conv_bn_alpha,
                blk.conv_bn_beta,
                state.conv_dw.buffer,
                t_enc,
                t_valid,
                d,
                hp.enc_conv_kernel,
                dw_pad_left,
                1, // BN + SiLU
            )?;
        } else {
            ops::dw_conv1d(
                ctx,
                w,
                state.conv_glu.buffer,
                blk.conv_dw_w,
                blk.conv_dw_b,
                w.zero_d,
                w.zero_d,
                state.conv_dw.buffer,
                t_enc,
                t_valid,
                d,
                hp.enc_conv_kernel,
                dw_pad_left,
                2, // raw (skip BN & SiLU)
            )?;
            ops::layer_norm_rows(
                ctx,
                w,
                state.conv_dw.buffer,
                blk.conv_bn_alpha,
                blk.conv_bn_beta,
                state.conv_dw.buffer,
                t_valid,
                d,
                NORM_EPS,
            )?;
            ops::silu_inplace(ctx, state.conv_dw.buffer, t_valid * d)?;
        }
        ops::linear(ctx, w, &blk.conv_pw2_w, state.conv_dw.buffer, blk.conv_pw2_b, state.x.buffer, t_enc, true, 1.0, Some(&state.xq_qs), Some(&state.xq_sc))?;

        // Macaron FF2: x += 0.5 * lin2(fused silu(lin1(LN(x))))
        ops::layer_norm_rows(ctx, w, state.x.buffer, blk.norm_ff2_w, blk.norm_ff2_b, state.h.buffer, t_enc, d, NORM_EPS)?;
        ops::linear_ex(ctx, w, &blk.ff2_lin1_w, state.h.buffer, blk.ff2_lin1_b, state.ff_mid.buffer, t_enc, false, 1.0, ActKind::Silu, Some(&state.xq_qs), Some(&state.xq_sc), false, true)?;
        ops::linear(ctx, w, &blk.ff2_lin2_w, state.ff_mid.buffer, blk.ff2_lin2_b, state.x.buffer, t_enc, true, 0.5, Some(&state.xq_qs), Some(&state.xq_sc))?;

        // Final per-block LayerNorm (norm_out) — in-place safe in rk_norm.
        ops::layer_norm_rows(ctx, w, state.x.buffer, blk.norm_out_w, blk.norm_out_b, state.x.buffer, t_enc, d, NORM_EPS)?;

        if let Some(obs) = observer.as_deref_mut() {
            ctx.submit_and_wait()?;
            let data = read_f32_vec(ctx, &state.x, td)?;
            let name = format!("encoder_layer_{li}");
            obs.observe(&name, &[t_enc, d], &data);
            ctx.begin_batch()?;
        }
    }

    ctx.submit_and_wait()?;

    let valid_elems = t_valid * d;
    out_enc.resize(valid_elems, 0.0);
    let out_bytes =
        unsafe { std::slice::from_raw_parts_mut(out_enc.as_mut_ptr().cast::<u8>(), valid_elems * 4) };
    read_device_buffer(ctx, &state.x, out_bytes)?;

    if let Some(obs) = observer {
        obs.observe("encoder_out", &[t_valid, d], &out_enc[..valid_elems]);
    }

    Ok(t_valid)
}
