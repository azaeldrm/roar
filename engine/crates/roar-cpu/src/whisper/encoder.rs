use roar_core::cancel::CancelCheck;
use roar_core::gguf::GgufFile;
use roar_core::{LayerObserver, RoarError, RoarResult};

use crate::kernels::{self, QuantizedMatrix};
use crate::pool::CpuPool;

use super::ops::{conv1d_cf_to_tf, gelu_erf_inplace, layer_norm_rows, add_inplace, LAYER_NORM_EPS};
use super::weights::{WhisperHParams, WhisperWeights};

/// Reusable scratch buffers for the Whisper encoder.
#[derive(Default)]
pub struct EncoderState {
    im2col: Vec<f32>,
    stem_a: Vec<f32>,
    conv0_cf: Vec<f32>,
    x: Vec<f32>,
    h: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    ff: Vec<f32>,
    xq: QuantizedMatrix,
    xq_ff: QuantizedMatrix,
}

/// Run the Whisper encoder on a single mel window `[n_mels, n_mel_frames]` (channel-first).
/// Writes `[t_enc, d_model]` (`t_enc = n_mel_frames / 2`) into `out_enc`.
#[allow(clippy::too_many_arguments)]
pub fn run_encoder(
    file: &GgufFile,
    pool: &CpuPool,
    hp: &WhisperHParams,
    w: &WhisperWeights,
    mel_cf: &[f32],
    n_mel_frames: usize,
    state: &mut EncoderState,
    out_enc: &mut Vec<f32>,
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
            "whisper: n_mel_frames ({n_mel_frames}) must be positive and even"
        )));
    }
    let t_enc = n_mel_frames / 2;
    if t_enc > hp.enc_max_source_positions {
        return Err(RoarError::input_too_long(format!(
            "whisper: t_enc ({t_enc}) exceeds max_source_positions ({})",
            hp.enc_max_source_positions
        )));
    }
    if mel_cf.len() < n_mels * n_mel_frames {
        return Err(RoarError::invalid_arg("whisper: mel buffer too short"));
    }

    // Conv1d stem 0: [n_mels, n_mel_frames] -> [n_mel_frames, d] (k=3, s=1, p=1) + GELU(erf)
    state.stem_a.resize(n_mel_frames * d, 0.0);
    conv1d_cf_to_tf(
        pool,
        mel_cf,
        n_mels,
        n_mel_frames,
        &w.conv0_w,
        &w.conv0_b,
        d,
        3,
        1,
        1,
        &mut state.im2col,
        &mut state.stem_a,
    );
    gelu_erf_inplace(pool, &mut state.stem_a[..n_mel_frames * d]);

    if cancel.is_cancelled() {
        return Err(RoarError::cancelled());
    }

    // Transpose [n_mel_frames, d] -> [d, n_mel_frames] for conv1.
    state.conv0_cf.resize(d * n_mel_frames, 0.0);
    let stem_ptr = state.stem_a.as_ptr() as usize;
    let cf_ptr = state.conv0_cf.as_mut_ptr() as usize;
    pool.parallel_for(d, 16, |c0, c1| {
        let src = unsafe { std::slice::from_raw_parts(stem_ptr as *const f32, n_mel_frames * d) };
        for c in c0..c1 {
            let dst = unsafe {
                std::slice::from_raw_parts_mut((cf_ptr as *mut f32).add(c * n_mel_frames), n_mel_frames)
            };
            for t in 0..n_mel_frames {
                dst[t] = src[t * d + c];
            }
        }
    });

    // Conv1d stem 1: [d, n_mel_frames] -> [t_enc, d] (k=3, s=2, p=1) + GELU(erf)
    let td = t_enc * d;
    state.x.resize(td, 0.0);
    conv1d_cf_to_tf(
        pool,
        &state.conv0_cf[..d * n_mel_frames],
        d,
        n_mel_frames,
        &w.conv1_w,
        &w.conv1_b,
        d,
        3,
        2,
        1,
        &mut state.im2col,
        &mut state.x[..td],
    );
    gelu_erf_inplace(pool, &mut state.x[..td]);

    // Add learned positional embedding [t_enc, d].
    add_inplace(&mut state.x[..td], &w.enc_pos_emb[..td]);

    if let Some(obs) = observer.as_deref_mut() {
        obs.observe("encoder_stem", &[t_enc, d], &state.x[..td]);
    }

    state.h.resize(td, 0.0);
    state.q.resize(td, 0.0);
    state.k.resize(td, 0.0);
    state.v.resize(td, 0.0);
    state.attn_out.resize(td, 0.0);
    state.proj_out.resize(td, 0.0);
    state.ff.resize(t_enc * d_ff, 0.0);

    for (li, block) in w.enc_blocks.iter().enumerate() {
        if cancel.is_cancelled() {
            return Err(RoarError::cancelled());
        }

        // Pre-LN self-attention
        layer_norm_rows(
            pool,
            &state.x[..td],
            &block.norm_attn_w,
            &block.norm_attn_b,
            LAYER_NORM_EPS,
            t_enc,
            d,
            &mut state.h[..td],
        );
        if block.attn_q_w.needs_q8_activation()
            || block.attn_k_w.needs_q8_activation()
            || block.attn_v_w.needs_q8_activation()
        {
            kernels::quantize_matrix_q8_0(pool, &state.h[..td], t_enc, d, &mut state.xq);
        }
        block.attn_q_w.linear(
            file,
            pool,
            &state.h[..td],
            &state.xq,
            Some(&block.attn_q_b),
            t_enc,
            &mut state.q[..td],
        );
        block.attn_k_w.linear(
            file,
            pool,
            &state.h[..td],
            &state.xq,
            None, // Whisper K has no bias
            t_enc,
            &mut state.k[..td],
        );
        block.attn_v_w.linear(
            file,
            pool,
            &state.h[..td],
            &state.xq,
            Some(&block.attn_v_b),
            t_enc,
            &mut state.v[..td],
        );

        kernels::encoder_mha(
            pool,
            &state.q[..td],
            &state.k[..td],
            &state.v[..td],
            t_enc,
            t_enc,
            n_heads,
            head_dim,
            &mut state.attn_out[..td],
        );

        if block.attn_out_w.needs_q8_activation() {
            kernels::quantize_matrix_q8_0(pool, &state.attn_out[..td], t_enc, d, &mut state.xq);
        }
        block.attn_out_w.linear(
            file,
            pool,
            &state.attn_out[..td],
            &state.xq,
            Some(&block.attn_out_b),
            t_enc,
            &mut state.proj_out[..td],
        );
        add_inplace(&mut state.x[..td], &state.proj_out[..td]);

        // Pre-LN FFN: fc2(GELU_erf(fc1(LN(x))))
        layer_norm_rows(
            pool,
            &state.x[..td],
            &block.norm_ffn_w,
            &block.norm_ffn_b,
            LAYER_NORM_EPS,
            t_enc,
            d,
            &mut state.h[..td],
        );
        if block.ffn_fc1_w.needs_q8_activation() {
            kernels::quantize_matrix_q8_0(pool, &state.h[..td], t_enc, d, &mut state.xq);
        }
        block.ffn_fc1_w.linear(
            file,
            pool,
            &state.h[..td],
            &state.xq,
            Some(&block.ffn_fc1_b),
            t_enc,
            &mut state.ff[..t_enc * d_ff],
        );
        gelu_erf_inplace(pool, &mut state.ff[..t_enc * d_ff]);
        if block.ffn_fc2_w.needs_q8_activation() {
            kernels::quantize_matrix_q8_0(pool, &state.ff[..t_enc * d_ff], t_enc, d_ff, &mut state.xq_ff);
        }
        block.ffn_fc2_w.linear(
            file,
            pool,
            &state.ff[..t_enc * d_ff],
            &state.xq_ff,
            Some(&block.ffn_fc2_b),
            t_enc,
            &mut state.proj_out[..td],
        );
        add_inplace(&mut state.x[..td], &state.proj_out[..td]);

        if let Some(obs) = observer.as_deref_mut() {
            let name = format!("encoder_layer_{li}");
            obs.observe(&name, &[t_enc, d], &state.x[..td]);
        }
    }

    // Final LayerNorm
    out_enc.resize(td, 0.0);
    layer_norm_rows(
        pool,
        &state.x[..td],
        &w.enc_final_norm_w,
        &w.enc_final_norm_b,
        LAYER_NORM_EPS,
        t_enc,
        d,
        &mut out_enc[..td],
    );

    if let Some(obs) = observer {
        obs.observe("encoder_out", &[t_enc, d], &out_enc[..td]);
    }

    Ok(t_enc)
}
