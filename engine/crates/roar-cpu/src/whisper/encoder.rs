use roar_core::cancel::CancelCheck;
use roar_core::gguf::GgufFile;
use roar_core::{LayerObserver, RoarError, RoarResult};

use crate::kernels::{self, QuantizedMatrix};
use crate::pool::CpuPool;

use super::ops::{
    add_inplace, add_layer_norm_rows, conv1d_cf_to_tf, conv1d_tf_stride2_pad1, gelu_erf_inplace,
    layer_norm_rows, LAYER_NORM_EPS,
};
use super::weights::{WhisperHParams, WhisperWeights};

/// Reusable scratch buffers for the Whisper encoder.
#[derive(Default)]
pub struct EncoderState {
    im2col: Vec<f32>,
    stem_a: Vec<f32>,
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

    // Conv1d stem 0: [n_mels, n_mel_frames] -> padded [n_mel_frames + 2, d] (k=3, s=1, p=1) + GELU(erf)
    // Frame 0 and frame n_mel_frames + 1 stay zero so conv1 reads straight from time-first layout.
    let stem_len = n_mel_frames * d;
    let padded_len = (n_mel_frames + 2) * d;
    state.stem_a.resize(padded_len, 0.0);
    state.stem_a[..d].fill(0.0);
    state.stem_a[d + stem_len..padded_len].fill(0.0);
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
        &mut state.stem_a[d..d + stem_len],
    );
    gelu_erf_inplace(pool, &mut state.stem_a[d..d + stem_len]);

    if cancel.is_cancelled() {
        return Err(RoarError::cancelled());
    }

    // Conv1d stem 1: padded [n_mel_frames + 2, d] -> [t_enc, d] (k=3, s=2, p=1) + GELU(erf)
    let td = t_enc * d;
    state.x.resize(td, 0.0);
    conv1d_tf_stride2_pad1(
        pool,
        &state.stem_a[..padded_len],
        d,
        n_mel_frames,
        &w.conv1_w_tci,
        &w.conv1_b,
        d,
        &mut state.x[..td],
    );
    gelu_erf_inplace(pool, &mut state.x[..td]);

    state.h.resize(td, 0.0);
    if w.enc_blocks.is_empty() {
        add_inplace(&mut state.x[..td], &w.enc_pos_emb[..td]);
        if let Some(obs) = observer.as_deref_mut() {
            obs.observe("encoder_stem", &[t_enc, d], &state.x[..td]);
        }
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
        return Ok(t_enc);
    }

    // Fuse learned positional embedding add + block 0 attn LayerNorm.
    add_layer_norm_rows(
        pool,
        &mut state.x[..td],
        &w.enc_pos_emb[..td],
        &w.enc_blocks[0].norm_attn_w,
        &w.enc_blocks[0].norm_attn_b,
        LAYER_NORM_EPS,
        t_enc,
        d,
        &mut state.h[..td],
    );

    if let Some(obs) = observer.as_deref_mut() {
        obs.observe("encoder_stem", &[t_enc, d], &state.x[..td]);
    }

    state.q.resize(td, 0.0);
    state.k.resize(td, 0.0);
    state.v.resize(td, 0.0);
    state.attn_out.resize(td, 0.0);
    state.proj_out.resize(td, 0.0);
    state.ff.resize(t_enc * d_ff, 0.0);

    let last_li = w.enc_blocks.len() - 1;
    for (li, block) in w.enc_blocks.iter().enumerate() {
        if cancel.is_cancelled() {
            return Err(RoarError::cancelled());
        }

        // state.h already contains LN_attn(state.x).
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

        // Fuse residual add + Pre-LN FFN norm.
        add_layer_norm_rows(
            pool,
            &mut state.x[..td],
            &state.proj_out[..td],
            &block.norm_ffn_w,
            &block.norm_ffn_b,
            LAYER_NORM_EPS,
            t_enc,
            d,
            &mut state.h[..td],
        );

        // FFN: fc2(GELU_erf(fc1(LN(x))))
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

        // Fuse post-FFN residual add + next block's attn norm (or final norm).
        if li < last_li {
            let next = &w.enc_blocks[li + 1];
            add_layer_norm_rows(
                pool,
                &mut state.x[..td],
                &state.proj_out[..td],
                &next.norm_attn_w,
                &next.norm_attn_b,
                LAYER_NORM_EPS,
                t_enc,
                d,
                &mut state.h[..td],
            );
        } else {
            out_enc.resize(td, 0.0);
            add_layer_norm_rows(
                pool,
                &mut state.x[..td],
                &state.proj_out[..td],
                &w.enc_final_norm_w,
                &w.enc_final_norm_b,
                LAYER_NORM_EPS,
                t_enc,
                d,
                &mut out_enc[..td],
            );
        }

        if let Some(obs) = observer.as_deref_mut() {
            let name = format!("encoder_layer_{li}");
            obs.observe(&name, &[t_enc, d], &state.x[..td]);
        }
    }

    if let Some(obs) = observer {
        obs.observe("encoder_out", &[t_enc, d], &out_enc[..td]);
    }

    Ok(t_enc)
}
