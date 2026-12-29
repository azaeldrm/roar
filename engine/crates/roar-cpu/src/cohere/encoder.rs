use roar_core::cancel::CancelCheck;
use roar_core::gguf::GgufFile;
use roar_core::{LayerObserver, RoarError, RoarResult};

use crate::kernels::{self, QuantizedMatrix};
use crate::pool::CpuPool;

use super::weights::{subsample_stage, CohereWeights, HParams, LinearWeight};

/// Reusable scratch buffers for the Cohere Conformer encoder.
#[derive(Default)]
pub struct EncoderState {
    // Subsampling ping-pong buffers
    mel_t: Vec<f32>,
    sub_a: Vec<f32>,
    sub_b: Vec<f32>,
    stem_flat: Vec<f32>,

    // Residual stream & intermediates
    x: Vec<f32>,
    h: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    sw: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    conv_pw1: Vec<f32>,
    conv_glu: Vec<f32>,
    conv_dw: Vec<f32>,
    conv_pw2: Vec<f32>,

    // Quantized activation scratch
    xq: QuantizedMatrix,
    xq_ff: QuantizedMatrix,

    // RoPE tables
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
}

fn zero_padded_nchw(buf: &mut [f32], channels: usize, h_full: usize, h_valid: usize, w: usize) {
    if h_valid >= h_full {
        return;
    }
    let hw = h_full * w;
    for c in 0..channels {
        let base = c * hw;
        buf[base + h_valid * w..base + hw].fill(0.0);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_swiglu_ffn(
    file: &GgufFile,
    pool: &CpuPool,
    h: &[f32],
    xq_h: &QuantizedMatrix,
    xq_ff: &mut QuantizedMatrix,
    gate_w: &LinearWeight,
    up_w: &LinearWeight,
    gate_b: Option<&[f32]>,
    up_b: Option<&[f32]>,
    down_w: &LinearWeight,
    down_b: Option<&[f32]>,
    t: usize,
    d_ff: usize,
    gate: &mut [f32],
    up: &mut [f32],
    sw: &mut [f32],
    out: &mut [f32],
) {
    gate_w.linear(file, pool, h, xq_h, gate_b, t, gate);
    up_w.linear(file, pool, h, xq_h, up_b, t, up);
    kernels::swiglu_split_into(&gate[..t * d_ff], &up[..t * d_ff], &mut sw[..t * d_ff]);
    if down_w.needs_q8_activation() {
        kernels::quantize_matrix_q8_0(pool, sw, t, d_ff, xq_ff);
    }
    down_w.linear(file, pool, sw, xq_ff, down_b, t, out);
}

#[allow(clippy::too_many_arguments)]
pub fn run_encoder(
    file: &GgufFile,
    pool: &CpuPool,
    hp: &HParams,
    w: &CohereWeights,
    mel: &[f32],
    n_mel_frames: usize,
    n_mel_valid: usize,
    state: &mut EncoderState,
    out_enc: &mut Vec<f32>,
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
        return Err(RoarError::invalid_arg("cohere: mel buffer too short"));
    }

    // Transpose mel [n_mels, n_mel_frames] -> NCHW [1, H = n_mel_frames, W = n_mels].
    state.mel_t.resize(n_mel_frames * hp.n_mels, 0.0);
    for m in 0..hp.n_mels {
        let row = &mel[m * n_mel_frames..(m + 1) * n_mel_frames];
        for t in 0..n_mel_frames {
            state.mel_t[t * hp.n_mels + m] = row[t];
        }
    }

    // Stage 0: conv.0 (stride=2, pad=1) -> mask padded frames -> SiLU.
    let mut t_full = subsample_stage(n_mel_frames, hp);
    let mut t_valid = subsample_stage(n_mel_valid, hp);
    let mut f_cur = subsample_stage(hp.n_mels, hp);
    if t_valid == 0 {
        return Err(RoarError::invalid_arg(
            "cohere: audio too short for encoder",
        ));
    }

    state.sub_a.resize(sc * t_full * f_cur, 0.0);
    kernels::conv2d_f32_nchw(
        pool,
        &state.mel_t,
        &w.pre_encode.conv0_w,
        Some(&w.pre_encode.conv0_b),
        1,
        n_mel_frames,
        hp.n_mels,
        sc,
        sk,
        sk,
        stride,
        pad,
        &mut state.sub_a,
    );
    zero_padded_nchw(&mut state.sub_a, sc, t_full, t_valid, f_cur);
    kernels::silu_inplace(&mut state.sub_a);

    // Remaining stages: depthwise conv2d -> mask -> pointwise 1x1 conv2d -> mask -> SiLU.
    for st in 0..(hp.sub_n_stages - 1) {
        let t_in = t_full;
        let f_in = f_cur;
        t_full = subsample_stage(t_full, hp);
        t_valid = subsample_stage(t_valid, hp);
        f_cur = subsample_stage(f_cur, hp);
        if t_valid == 0 {
            return Err(RoarError::invalid_arg(
                "cohere: audio too short for encoder",
            ));
        }

        let dw_len = sc * t_full * f_cur;
        state.sub_b.resize(dw_len, 0.0);
        kernels::conv2d_dw_f32_nchw(
            pool,
            &state.sub_a[..sc * t_in * f_in],
            &w.pre_encode.dw_w[st],
            Some(&w.pre_encode.dw_b[st]),
            sc,
            t_in,
            f_in,
            sk,
            sk,
            stride,
            pad,
            &mut state.sub_b[..dw_len],
        );
        zero_padded_nchw(&mut state.sub_b[..dw_len], sc, t_full, t_valid, f_cur);

        state.sub_a.resize(dw_len, 0.0);
        kernels::conv2d_pw1x1_f32_nchw(
            pool,
            &state.sub_b[..dw_len],
            &w.pre_encode.pw_w[st],
            Some(&w.pre_encode.pw_b[st]),
            sc,
            t_full,
            f_cur,
            sc,
            &mut state.sub_a[..dw_len],
        );
        zero_padded_nchw(&mut state.sub_a[..dw_len], sc, t_full, t_valid, f_cur);
        kernels::silu_inplace(&mut state.sub_a[..dw_len]);
    }

    // Flatten [sc, t_full, f_cur] -> [t_valid, sc * f_cur] (frames >= t_valid are masked out in
    // attention and conv1d, so running Conformer blocks on 0..t_valid gives exact parity).
    let flat_dim = sc * f_cur;
    state.stem_flat.resize(t_valid * flat_dim, 0.0);
    let tf = t_full * f_cur;
    for t in 0..t_valid {
        let dst = &mut state.stem_flat[t * flat_dim..(t + 1) * flat_dim];
        for c in 0..sc {
            let src_off = c * tf + t * f_cur;
            dst[c * f_cur..(c + 1) * f_cur].copy_from_slice(&state.sub_a[src_off..src_off + f_cur]);
        }
    }

    state.x.resize(t_valid * d, 0.0);
    if w.pre_encode.out_w.needs_q8_activation() {
        kernels::quantize_matrix_q8_0(pool, &state.stem_flat, t_valid, flat_dim, &mut state.xq);
    }
    w.pre_encode.out_w.linear(
        file,
        pool,
        &state.stem_flat,
        &state.xq,
        Some(&w.pre_encode.out_b),
        t_valid,
        &mut state.x,
    );

    if let Some(obs) = observer.as_deref_mut() {
        obs.observe("encoder_stem", &[t_valid, d], &state.x[..t_valid * d]);
    }

    // Precompute RoPE tables once for all encoder layers.
    kernels::fill_rope_tables(
        hp.enc_rope_theta,
        hd,
        0,
        t_valid,
        &mut state.rope_cos,
        &mut state.rope_sin,
    );

    // Ensure scratch buffers are sized for t_valid.
    state.h.resize(t_valid * d, 0.0);
    state.gate.resize(t_valid * d_ff, 0.0);
    state.up.resize(t_valid * d_ff, 0.0);
    state.sw.resize(t_valid * d_ff, 0.0);
    state.q.resize(t_valid * d, 0.0);
    state.k.resize(t_valid * d, 0.0);
    state.v.resize(t_valid * d, 0.0);
    state.attn_out.resize(t_valid * d, 0.0);
    state.proj_out.resize(t_valid * d, 0.0);
    state.conv_pw1.resize(t_valid * 2 * d, 0.0);
    state.conv_glu.resize(t_valid * d, 0.0);
    state.conv_dw.resize(t_valid * d, 0.0);
    state.conv_pw2.resize(t_valid * d, 0.0);

    for (il, b) in w.enc_blocks.iter().enumerate() {
        if cancel.is_cancelled() {
            return Err(RoarError::cancelled());
        }

        // 1. Half-step SwiGLU FFN 1
        kernels::rms_norm_rows(
            &state.x,
            &b.norm_ff1_w,
            hp.enc_rms_eps,
            t_valid,
            d,
            &mut state.h,
        );
        if b.ff1_gate_w.needs_q8_activation() || b.ff1_up_w.needs_q8_activation() {
            kernels::quantize_matrix_q8_0(pool, &state.h, t_valid, d, &mut state.xq);
        }
        run_swiglu_ffn(
            file,
            pool,
            &state.h,
            &state.xq,
            &mut state.xq_ff,
            &b.ff1_gate_w,
            &b.ff1_up_w,
            b.ff1_gate_b.as_deref(),
            b.ff1_up_b.as_deref(),
            &b.ff1_down_w,
            b.ff1_down_b.as_deref(),
            t_valid,
            d_ff,
            &mut state.gate,
            &mut state.up,
            &mut state.sw,
            &mut state.proj_out,
        );
        kernels::add_scaled_inplace(&mut state.x, &state.proj_out, hp.enc_ffn_scale);

        // 2. Self-attention with Q/K RMSNorm and NeoX RoPE
        kernels::rms_norm_rows(
            &state.x,
            &b.norm_attn_w,
            hp.enc_rms_eps,
            t_valid,
            d,
            &mut state.h,
        );
        if b.attn_q_w.needs_q8_activation()
            || b.attn_k_w.needs_q8_activation()
            || b.attn_v_w.needs_q8_activation()
        {
            kernels::quantize_matrix_q8_0(pool, &state.h, t_valid, d, &mut state.xq);
        }
        b.attn_q_w
            .linear(file, pool, &state.h, &state.xq, None, t_valid, &mut state.q);
        b.attn_k_w
            .linear(file, pool, &state.h, &state.xq, None, t_valid, &mut state.k);
        b.attn_v_w
            .linear(file, pool, &state.h, &state.xq, None, t_valid, &mut state.v);

        kernels::rms_norm_heads_inplace(&mut state.q, &b.attn_q_norm, hp.enc_rms_eps, t_valid, nh, hd);
        kernels::rms_norm_heads_inplace(&mut state.k, &b.attn_k_norm, hp.enc_rms_eps, t_valid, nh, hd);
        kernels::apply_rope_neox_inplace(
            &mut state.q,
            &state.rope_cos,
            &state.rope_sin,
            t_valid,
            nh,
            hd,
        );
        kernels::apply_rope_neox_inplace(
            &mut state.k,
            &state.rope_cos,
            &state.rope_sin,
            t_valid,
            nh,
            hd,
        );
        kernels::encoder_mha(
            pool,
            &state.q,
            &state.k,
            &state.v,
            t_valid,
            t_valid,
            nh,
            hd,
            &mut state.attn_out,
        );
        if b.attn_out_w.needs_q8_activation() {
            kernels::quantize_matrix_q8_0(pool, &state.attn_out, t_valid, d, &mut state.xq);
        }
        b.attn_out_w.linear(
            file,
            pool,
            &state.attn_out,
            &state.xq,
            b.attn_out_b.as_deref(),
            t_valid,
            &mut state.proj_out,
        );
        kernels::add_scaled_inplace(&mut state.x, &state.proj_out, 1.0);

        // 3. Conformer depthwise convolution module with folded BatchNorm + SiLU
        kernels::rms_norm_rows(
            &state.x,
            &b.norm_conv_w,
            hp.enc_rms_eps,
            t_valid,
            d,
            &mut state.h,
        );
        if b.conv_pw1_w.needs_q8_activation() {
            kernels::quantize_matrix_q8_0(pool, &state.h, t_valid, d, &mut state.xq);
        }
        b.conv_pw1_w.linear(
            file,
            pool,
            &state.h,
            &state.xq,
            b.conv_pw1_b.as_deref(),
            t_valid,
            &mut state.conv_pw1,
        );
        kernels::glu_rows(&state.conv_pw1, t_valid, d, &mut state.conv_glu);
        kernels::depthwise_conv1d_bn_silu(
            pool,
            &state.conv_glu,
            &b.conv_dw_w,
            &b.conv_dw_b,
            &b.conv_bn_alpha,
            &b.conv_bn_beta,
            t_valid,
            t_valid,
            d,
            hp.enc_conv_kernel,
            &mut state.conv_dw,
        );
        if b.conv_pw2_w.needs_q8_activation() {
            kernels::quantize_matrix_q8_0(pool, &state.conv_dw, t_valid, d, &mut state.xq);
        }
        b.conv_pw2_w.linear(
            file,
            pool,
            &state.conv_dw,
            &state.xq,
            b.conv_pw2_b.as_deref(),
            t_valid,
            &mut state.conv_pw2,
        );
        kernels::add_scaled_inplace(&mut state.x, &state.conv_pw2, 1.0);

        // 4. Half-step SwiGLU FFN 2
        kernels::rms_norm_rows(
            &state.x,
            &b.norm_ff2_w,
            hp.enc_rms_eps,
            t_valid,
            d,
            &mut state.h,
        );
        if b.ff2_gate_w.needs_q8_activation() || b.ff2_up_w.needs_q8_activation() {
            kernels::quantize_matrix_q8_0(pool, &state.h, t_valid, d, &mut state.xq);
        }
        run_swiglu_ffn(
            file,
            pool,
            &state.h,
            &state.xq,
            &mut state.xq_ff,
            &b.ff2_gate_w,
            &b.ff2_up_w,
            b.ff2_gate_b.as_deref(),
            b.ff2_up_b.as_deref(),
            &b.ff2_down_w,
            b.ff2_down_b.as_deref(),
            t_valid,
            d_ff,
            &mut state.gate,
            &mut state.up,
            &mut state.sw,
            &mut state.proj_out,
        );
        kernels::add_scaled_inplace(&mut state.x, &state.proj_out, hp.enc_ffn_scale);

        if let Some(obs) = observer.as_deref_mut() {
            let name = format!("encoder_layer_{il}");
            obs.observe(&name, &[t_valid, d], &state.x[..t_valid * d]);
        }
    }

    // Final norm -> encoder-decoder projection (no bias).
    kernels::rms_norm_rows(
        &state.x,
        &w.enc_final_norm,
        hp.enc_rms_eps,
        t_valid,
        d,
        &mut state.h,
    );
    out_enc.resize(t_valid * hp.dec_d_model, 0.0);
    if w.enc_dec_proj.needs_q8_activation() {
        kernels::quantize_matrix_q8_0(pool, &state.h, t_valid, d, &mut state.xq);
    }
    w.enc_dec_proj.linear(
        file,
        pool,
        &state.h,
        &state.xq,
        None,
        t_valid,
        out_enc,
    );

    if let Some(obs) = observer {
        obs.observe(
            "encoder_out",
            &[t_valid, hp.dec_d_model],
            &out_enc[..t_valid * hp.dec_d_model],
        );
    }

    Ok(t_valid)
}
