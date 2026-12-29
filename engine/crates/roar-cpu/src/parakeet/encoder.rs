//! FastConformer encoder for Parakeet TDT (`parakeet110m` & `parakeetUltra`).

use roar_core::cancel::CancelCheck;
use roar_core::gguf::GgufFile;
use roar_core::{LayerObserver, RoarError, RoarResult};

use crate::kernels::{self, QuantizedMatrix};
use crate::pool::CpuPool;

use super::weights::{
    ConformerBlockWeights, ConvNormType, HParams, LinearRef, ParakeetWeights, NORM_EPS,
};

#[derive(Clone, Copy)]
struct SendConstPtr<T>(*const T);
unsafe impl<T> Send for SendConstPtr<T> {}
unsafe impl<T> Sync for SendConstPtr<T> {}
impl<T> SendConstPtr<T> {
    #[inline]
    fn as_ptr(&self) -> *const T {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SendMutPtr<T>(*mut T);
unsafe impl<T> Send for SendMutPtr<T> {}
unsafe impl<T> Sync for SendMutPtr<T> {}
impl<T> SendMutPtr<T> {
    #[inline]
    fn as_ptr(&self) -> *mut T {
        self.0
    }
}

/// Reusable scratch buffers for the Parakeet FastConformer encoder.
#[derive(Default)]
pub struct EncoderState {
    // Subsampling ping-pong buffers
    mel_t: Vec<f32>,
    sub_a: Vec<f32>,
    sub_b: Vec<f32>,
    stem_flat: Vec<f32>,

    // Residual & block scratch
    x: Vec<f32>,
    h: Vec<f32>,
    ff_mid: Vec<f32>,
    ff_out: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    pos_emb: Vec<f32>,
    p_proj: Vec<f32>,
    attn_ctx: Vec<f32>,
    proj_out: Vec<f32>,
    conv_pw1: Vec<f32>,
    conv_glu: Vec<f32>,
    conv_dw: Vec<f32>,
    conv_pw2: Vec<f32>,

    // Quantized activation scratch
    xq: QuantizedMatrix,
    xq_ff: QuantizedMatrix,
}

#[inline]
pub fn relu_inplace(buf: &mut [f32]) {
    for v in buf.iter_mut() {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
}

/// LayerNorm with affine: `y = gamma * (x - mean) / sqrt(var + eps) + beta`.
/// Uses `f64` mean/variance accumulation to match `ggml_norm`.
pub fn layer_norm_rows(
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
    rows: usize,
    dim: usize,
    out: &mut [f32],
) {
    assert!(x.len() >= rows * dim);
    assert!(gamma.len() >= dim);
    assert!(beta.len() >= dim);
    assert!(out.len() >= rows * dim);
    let inv_dim = 1.0 / (dim as f64);
    for r in 0..rows {
        let row_in = &x[r * dim..(r + 1) * dim];
        let row_out = &mut out[r * dim..(r + 1) * dim];
        let mut sum = 0.0f64;
        for &v in row_in {
            sum += f64::from(v);
        }
        let mean = sum * inv_dim;
        let mut var_sum = 0.0f64;
        for &v in row_in {
            let d = f64::from(v) - mean;
            var_sum += d * d;
        }
        let inv_std = (1.0 / ((var_sum * inv_dim) + f64::from(eps)).sqrt()) as f32;
        let mean_f = mean as f32;
        for c in 0..dim {
            row_out[c] = ((row_in[c] - mean_f) * inv_std) * gamma[c] + beta[c];
        }
    }
}

/// Sinusoidal relative positional embedding matching `parakeet/model.cpp:1504-1518`.
/// Output layout: `[pos_len, d_model]`, where row `i` encodes offset `zero_index - i`.
pub fn fill_rel_pos_emb(d_model: usize, pos_len: usize, zero_index: usize, out: &mut Vec<f32>) {
    out.resize(pos_len * d_model, 0.0);
    let half = d_model / 2;
    let ln_10000 = 10000.0f32.ln();
    let mut div_term = vec![0.0f32; half];
    for (k, slot) in div_term.iter_mut().enumerate() {
        *slot = ((2 * k) as f32 * (-ln_10000 / d_model as f32)).exp();
    }
    let zi = zero_index as isize;
    for i in 0..pos_len {
        let pos = (zi - i as isize) as f32;
        let row = &mut out[i * d_model..(i + 1) * d_model];
        for (k, &div) in div_term.iter().enumerate() {
            let angle = pos * div;
            row[2 * k] = angle.sin();
            row[2 * k + 1] = angle.cos();
        }
    }
}

/// Reference `rel_shift` helper on a `[t_q, pos_len]` score matrix (row-major).
/// Maps `out[q, k] = scores[q, k - q + t_q - 1]` for `k in 0..t_kv` (assuming `pos_len == t_q + t_kv - 1`).
#[cfg(test)]
pub fn rel_shift_2d(scores: &[f32], pos_len: usize, t_q: usize, t_kv: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; t_q * t_kv];
    for q in 0..t_q {
        for k in 0..t_kv {
            let idx = (k as isize - q as isize + t_q as isize - 1) as usize;
            debug_assert!(idx < pos_len);
            out[q * t_kv + k] = scores[q * pos_len + idx];
        }
    }
    out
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
fn run_ffn_silu(
    file: &GgufFile,
    pool: &CpuPool,
    h: &[f32],
    xq_h: &QuantizedMatrix,
    xq_ff: &mut QuantizedMatrix,
    lin1_w: &LinearRef,
    lin1_b: Option<&[f32]>,
    lin2_w: &LinearRef,
    lin2_b: Option<&[f32]>,
    t: usize,
    d_ff: usize,
    mid: &mut [f32],
    out: &mut [f32],
) {
    lin1_w.linear(file, pool, h, xq_h, lin1_b, t, mid);
    kernels::silu_inplace(&mut mid[..t * d_ff]);
    if lin2_w.needs_q8_activation() {
        kernels::quantize_matrix_q8_0(pool, mid, t, d_ff, xq_ff);
    }
    lin2_w.linear(file, pool, mid, xq_ff, lin2_b, t, out);
}

#[allow(clippy::too_many_arguments)]
fn run_rel_pos_mhsa(
    pool: &CpuPool,
    q: &[f32],       // [t_enc, d_model]
    k: &[f32],       // [t_enc, d_model]
    v: &[f32],       // [t_enc, d_model]
    p: &[f32],       // [pos_len, d_model]
    pos_u: &[f32],   // [n_heads, head_dim]
    pos_v: &[f32],   // [n_heads, head_dim]
    t_enc: usize,
    t_valid: usize,
    pos_len: usize,
    n_heads: usize,
    head_dim: usize,
    local_window: Option<(usize, usize)>, // Some((left, right)) when local band active
    out: &mut [f32], // [t_enc, d_model]
) {
    let d_model = n_heads * head_dim;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let tv = t_valid.min(t_enc);

    let q_ptr = SendConstPtr(q.as_ptr());
    let k_ptr = SendConstPtr(k.as_ptr());
    let v_ptr = SendConstPtr(v.as_ptr());
    let p_ptr = SendConstPtr(p.as_ptr());
    let u_ptr = SendConstPtr(pos_u.as_ptr());
    let pv_ptr = SendConstPtr(pos_v.as_ptr());
    let out_ptr = SendMutPtr(out.as_mut_ptr());

    // Parallelize over heads.
    pool.parallel_for(n_heads, 1, |h0, h1| {
        let mut qu = vec![0.0f32; head_dim];
        let mut qv = vec![0.0f32; head_dim];
        let mut pos_scores = vec![0.0f32; pos_len];
        let mut scores = vec![0.0f32; t_enc];
        let mut acc = vec![0.0f32; head_dim];

        for head in h0..h1 {
            let h_off = head * head_dim;
            let u_row = unsafe { std::slice::from_raw_parts(u_ptr.as_ptr().add(h_off), head_dim) };
            let pv_row = unsafe { std::slice::from_raw_parts(pv_ptr.as_ptr().add(h_off), head_dim) };

            for qi in 0..t_enc {
                let q_row = unsafe {
                    std::slice::from_raw_parts(q_ptr.as_ptr().add(qi * d_model + h_off), head_dim)
                };
                for c in 0..head_dim {
                    qu[c] = q_row[c] + u_row[c];
                    qv[c] = q_row[c] + pv_row[c];
                }

                // Determine relative-position offset indexing for full vs local attention.
                // Full attention: pos_len = 2*t_enc - 1, zero_index = t_enc - 1,
                //   rel offset (qi - ki) maps to pos index (t_enc - 1) + (ki - qi).
                // Local attention: pos_len = w_left + w_right + 1, zero_index = w_left,
                //   rel offset (qi - ki) maps to pos index w_left + (ki - qi) when in band.
                let k_start = match local_window {
                    Some((w_left, _)) => qi.saturating_sub(w_left),
                    None => 0,
                };
                let k_end = match local_window {
                    Some((_, w_right)) => (qi + w_right + 1).min(tv),
                    None => tv,
                };

                if let Some((w_left, w_right)) = local_window {
                    let lo = w_left as isize;
                    let ro = w_right as isize;
                    scores.fill(f32::NEG_INFINITY);
                    if k_start < k_end {
                        for ki in k_start..k_end {
                            let rel = ki as isize - qi as isize; // in [-w_left, w_right]
                            if rel < -lo || rel > ro {
                                continue;
                            }
                            let pi = (w_left as isize + rel) as usize;
                            let k_row = unsafe {
                                std::slice::from_raw_parts(
                                    k_ptr.as_ptr().add(ki * d_model + h_off),
                                    head_dim,
                                )
                            };
                            let p_row = unsafe {
                                std::slice::from_raw_parts(
                                    p_ptr.as_ptr().add(pi * d_model + h_off),
                                    head_dim,
                                )
                            };
                            let mut content = 0.0f32;
                            let mut pos_s = 0.0f32;
                            for c in 0..head_dim {
                                content += qu[c] * k_row[c];
                                pos_s += qv[c] * p_row[c];
                            }
                            scores[ki] = (content + pos_s) * scale;
                        }
                    }
                } else {
                    // Precompute position scores only for the reachable range [t_enc-1-qi, t_enc-1+tv-1-qi]
                    let p_base = t_enc - 1;
                    let p_lo = p_base - qi;
                    let p_hi = (p_base + tv.saturating_sub(1)).saturating_sub(qi) + 1;
                    for pi in p_lo..p_hi.min(pos_len) {
                        let p_row = unsafe {
                            std::slice::from_raw_parts(
                                p_ptr.as_ptr().add(pi * d_model + h_off),
                                head_dim,
                            )
                        };
                        let mut s = 0.0f32;
                        for c in 0..head_dim {
                            s += qv[c] * p_row[c];
                        }
                        pos_scores[pi] = s;
                    }
                    scores.fill(f32::NEG_INFINITY);
                    for ki in 0..tv {
                        let k_row = unsafe {
                            std::slice::from_raw_parts(
                                k_ptr.as_ptr().add(ki * d_model + h_off),
                                head_dim,
                            )
                        };
                        let mut content = 0.0f32;
                        for c in 0..head_dim {
                            content += qu[c] * k_row[c];
                        }
                        let pi = p_base + ki - qi;
                        scores[ki] = (content + pos_scores[pi]) * scale;
                    }
                }

                // Softmax over active keys 0..tv (if tv == 0, output zeros).
                let out_row = unsafe {
                    std::slice::from_raw_parts_mut(
                        out_ptr.as_ptr().add(qi * d_model + h_off),
                        head_dim,
                    )
                };
                if tv == 0 || k_start >= k_end {
                    out_row.fill(0.0);
                    continue;
                }
                kernels::softmax_inplace(&mut scores[..tv]);

                acc.fill(0.0);
                for (ki, &w) in scores[k_start..k_end].iter().enumerate() {
                    if w == 0.0 {
                        continue;
                    }
                    let v_row = unsafe {
                        std::slice::from_raw_parts(
                            v_ptr.as_ptr().add((k_start + ki) * d_model + h_off),
                            head_dim,
                        )
                    };
                    for c in 0..head_dim {
                        acc[c] += w * v_row[c];
                    }
                }
                out_row.copy_from_slice(&acc);
            }
        }
    });
}

/// Time-major depthwise 1D conv + per-channel LayerNorm + SiLU (for streaming variants).
#[allow(clippy::too_many_arguments)]
fn depthwise_conv1d_ln_silu(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    ln_w: &[f32],
    ln_b: &[f32],
    t_len: usize,
    t_valid: usize,
    channels: usize,
    kernel_size: usize,
    out: &mut [f32],
) {
    let pad = (kernel_size - 1) / 2;
    let tv = t_valid.min(t_len);
    for t in 0..t_len {
        if t >= tv {
            out[t * channels..(t + 1) * channels].fill(0.0);
            continue;
        }
        for c in 0..channels {
            let mut acc = bias[c];
            let w_row = &weight[c * kernel_size..(c + 1) * kernel_size];
            for (ki, &wv) in w_row.iter().enumerate() {
                let ti = t as isize + ki as isize - pad as isize;
                if ti >= 0 && (ti as usize) < tv {
                    acc += input[(ti as usize) * channels + c] * wv;
                }
            }
            out[t * channels + c] = acc;
        }
        let row = &mut out[t * channels..(t + 1) * channels];
        let inv_c = 1.0 / channels as f64;
        let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() * inv_c;
        let var = row
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            * inv_c;
        let inv_std = (1.0 / (var + f64::from(NORM_EPS)).sqrt()) as f32;
        let mean_f = mean as f32;
        for c in 0..channels {
            let y = ((row[c] - mean_f) * inv_std) * ln_w[c] + ln_b[c];
            row[c] = y / (1.0 + (-y).exp());
        }
    }
}

/// Run the 8x DwStriding Conv2d subsampling stem (`ReLU` activation) + linear projection.
/// Returns `(t_full, t_valid)`.
#[allow(clippy::too_many_arguments)]
fn run_subsampling_stem(
    file: &GgufFile,
    pool: &CpuPool,
    hp: &HParams,
    w: &ParakeetWeights,
    mel: &[f32],
    n_mel_frames: usize,
    n_samples: usize,
    state: &mut EncoderState,
) -> RoarResult<(usize, usize)> {
    let sc = hp.enc_subsampling_channels;
    let n_mels = hp.fe_num_mels;
    let lens = hp.pre_encode_stage_lengths(n_samples, n_mel_frames);
    let mask_after_stride = hp.kestrel_length_masking && !hp.mask_after_pointwise;

    // Transpose mel [n_mels, n_mel_frames] -> NCHW [1, H = n_mel_frames, W = n_mels].
    state.mel_t.resize(n_mel_frames * n_mels, 0.0);
    for m in 0..n_mels {
        let row = &mel[m * n_mel_frames..(m + 1) * n_mel_frames];
        for t in 0..n_mel_frames {
            state.mel_t[t * n_mels + m] = row[t];
        }
    }

    // Stage 0: conv0 (k=3, s=2, p=1) -> bias -> ReLU -> optional valid mask
    let mut t_full = HParams::subsampling_stage_out(n_mel_frames);
    let mut f_cur = HParams::subsampling_stage_out(n_mels);
    if t_full == 0 || lens[3] == 0 {
        return Err(RoarError::invalid_arg(
            "parakeet: audio too short for encoder",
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
        n_mels,
        sc,
        3,
        3,
        2,
        1,
        &mut state.sub_a,
    );
    relu_inplace(&mut state.sub_a);
    if hp.kestrel_length_masking {
        zero_padded_nchw(&mut state.sub_a, sc, t_full, lens[1], f_cur);
    }

    // Stages 1 & 2: dw (k=3, s=2, p=1) -> [mask if kestrel] -> pw (1x1) -> ReLU -> [mask if transformers]
    let stages = [
        (&w.pre_encode.conv2_w, &w.pre_encode.conv2_b, &w.pre_encode.conv3_w, &w.pre_encode.conv3_b, lens[2]),
        (&w.pre_encode.conv5_w, &w.pre_encode.conv5_b, &w.pre_encode.conv6_w, &w.pre_encode.conv6_b, lens[3]),
    ];
    for (dw_w, dw_b, pw_w, pw_b, stage_valid) in stages {
        let t_in = t_full;
        let f_in = f_cur;
        t_full = HParams::subsampling_stage_out(t_full);
        f_cur = HParams::subsampling_stage_out(f_cur);
        let len = sc * t_full * f_cur;

        state.sub_b.resize(len, 0.0);
        kernels::conv2d_dw_f32_nchw(
            pool,
            &state.sub_a[..sc * t_in * f_in],
            dw_w,
            Some(dw_b),
            sc,
            t_in,
            f_in,
            3,
            3,
            2,
            1,
            &mut state.sub_b[..len],
        );
        if mask_after_stride {
            zero_padded_nchw(&mut state.sub_b[..len], sc, t_full, stage_valid, f_cur);
        }

        state.sub_a.resize(len, 0.0);
        kernels::conv2d_pw1x1_f32_nchw(
            pool,
            &state.sub_b[..len],
            pw_w,
            Some(pw_b),
            sc,
            t_full,
            f_cur,
            sc,
            &mut state.sub_a[..len],
        );
        relu_inplace(&mut state.sub_a[..len]);
        if hp.kestrel_length_masking && !mask_after_stride {
            zero_padded_nchw(&mut state.sub_a[..len], sc, t_full, stage_valid, f_cur);
        }
    }

    // Flatten [sc, t_full, f_cur] -> [t_full, sc * f_cur] (C slow, F' fast).
    let flat_dim = sc * f_cur;
    let tf = t_full * f_cur;
    state.stem_flat.resize(t_full * flat_dim, 0.0);
    for t in 0..t_full {
        let dst = &mut state.stem_flat[t * flat_dim..(t + 1) * flat_dim];
        for c in 0..sc {
            let src_off = c * tf + t * f_cur;
            dst[c * f_cur..(c + 1) * f_cur].copy_from_slice(&state.sub_a[src_off..src_off + f_cur]);
        }
    }

    let d = hp.enc_d_model;
    state.x.resize(t_full * d, 0.0);
    if w.pre_encode.out_w.needs_q8_activation() {
        kernels::quantize_matrix_q8_0(pool, &state.stem_flat, t_full, flat_dim, &mut state.xq);
    }
    w.pre_encode.out_w.linear(
        file,
        pool,
        &state.stem_flat,
        &state.xq,
        Some(&w.pre_encode.out_b),
        t_full,
        &mut state.x,
    );

    if hp.enc_xscaling {
        let scale = (d as f32).sqrt();
        for v in &mut state.x {
            *v *= scale;
        }
    }

    let t_valid = if hp.kestrel_length_masking {
        lens[3].min(t_full)
    } else {
        t_full
    };
    Ok((t_full, t_valid))
}

#[allow(clippy::too_many_arguments)]
fn run_conformer_block(
    file: &GgufFile,
    pool: &CpuPool,
    hp: &HParams,
    blk: &ConformerBlockWeights,
    zero_d: &[f32],
    t_enc: usize,
    t_valid: usize,
    pos_len: usize,
    local_window: Option<(usize, usize)>,
    state: &mut EncoderState,
) {
    let d = hp.enc_d_model;
    let d_ff = hp.enc_d_ff;
    let nh = hp.enc_n_heads;
    let hd = hp.enc_head_dim;

    // 1. Macaron FF1: x += 0.5 * FF1(LN_ff1(x))
    layer_norm_rows(
        &state.x,
        &blk.norm_ff1_w,
        &blk.norm_ff1_b,
        NORM_EPS,
        t_enc,
        d,
        &mut state.h,
    );
    if blk.ff1_lin1_w.needs_q8_activation() {
        kernels::quantize_matrix_q8_0(pool, &state.h, t_enc, d, &mut state.xq);
    }
    run_ffn_silu(
        file,
        pool,
        &state.h,
        &state.xq,
        &mut state.xq_ff,
        &blk.ff1_lin1_w,
        blk.ff1_lin1_b.as_deref(),
        &blk.ff1_lin2_w,
        blk.ff1_lin2_b.as_deref(),
        t_enc,
        d_ff,
        &mut state.ff_mid,
        &mut state.ff_out,
    );
    kernels::add_scaled_inplace(&mut state.x[..t_enc * d], &state.ff_out[..t_enc * d], 0.5);

    // 2. RelPosMHSA: x += Out(RelPosMHSA(Q, K, V, P))
    layer_norm_rows(
        &state.x,
        &blk.norm_attn_w,
        &blk.norm_attn_b,
        NORM_EPS,
        t_enc,
        d,
        &mut state.h,
    );
    if blk.attn_q_w.needs_q8_activation()
        || blk.attn_k_w.needs_q8_activation()
        || blk.attn_v_w.needs_q8_activation()
    {
        kernels::quantize_matrix_q8_0(pool, &state.h, t_enc, d, &mut state.xq);
    }
    blk.attn_q_w.linear(
        file,
        pool,
        &state.h,
        &state.xq,
        blk.attn_q_b.as_deref(),
        t_enc,
        &mut state.q,
    );
    blk.attn_k_w.linear(
        file,
        pool,
        &state.h,
        &state.xq,
        blk.attn_k_b.as_deref(),
        t_enc,
        &mut state.k,
    );
    blk.attn_v_w.linear(
        file,
        pool,
        &state.h,
        &state.xq,
        blk.attn_v_b.as_deref(),
        t_enc,
        &mut state.v,
    );
    if blk.attn_pos_w.needs_q8_activation() {
        kernels::quantize_matrix_q8_0(pool, &state.pos_emb, pos_len, d, &mut state.xq_ff);
    }
    blk.attn_pos_w.linear(
        file,
        pool,
        &state.pos_emb,
        &state.xq_ff,
        None,
        pos_len,
        &mut state.p_proj,
    );
    run_rel_pos_mhsa(
        pool,
        &state.q[..t_enc * d],
        &state.k[..t_enc * d],
        &state.v[..t_enc * d],
        &state.p_proj[..pos_len * d],
        &blk.attn_pos_u,
        &blk.attn_pos_v,
        t_enc,
        t_valid,
        pos_len,
        nh,
        hd,
        local_window,
        &mut state.attn_ctx[..t_enc * d],
    );
    if blk.attn_out_w.needs_q8_activation() {
        kernels::quantize_matrix_q8_0(pool, &state.attn_ctx, t_enc, d, &mut state.xq);
    }
    blk.attn_out_w.linear(
        file,
        pool,
        &state.attn_ctx,
        &state.xq,
        blk.attn_out_b.as_deref(),
        t_enc,
        &mut state.proj_out,
    );
    kernels::add_scaled_inplace(&mut state.x[..t_enc * d], &state.proj_out[..t_enc * d], 1.0);

    // 3. Conv module: x += PW2(SiLU(BN/LN(DW(GLU(PW1(LN_conv(x)))))))
    layer_norm_rows(
        &state.x,
        &blk.norm_conv_w,
        &blk.norm_conv_b,
        NORM_EPS,
        t_enc,
        d,
        &mut state.h,
    );
    if blk.conv_pw1_w.needs_q8_activation() {
        kernels::quantize_matrix_q8_0(pool, &state.h, t_enc, d, &mut state.xq);
    }
    blk.conv_pw1_w.linear(
        file,
        pool,
        &state.h,
        &state.xq,
        blk.conv_pw1_b.as_deref(),
        t_enc,
        &mut state.conv_pw1,
    );
    kernels::glu_rows(&state.conv_pw1[..t_enc * 2 * d], t_enc, d, &mut state.conv_glu[..t_enc * d]);
    let dw_bias = blk.conv_dw_b.as_deref().unwrap_or(zero_d);
    if hp.enc_conv_norm_type == ConvNormType::BatchNorm {
        kernels::depthwise_conv1d_bn_silu(
            pool,
            &state.conv_glu[..t_enc * d],
            &blk.conv_dw_w,
            dw_bias,
            &blk.conv_bn_alpha,
            &blk.conv_bn_beta,
            t_enc,
            t_valid,
            d,
            hp.enc_conv_kernel,
            &mut state.conv_dw[..t_enc * d],
        );
    } else {
        depthwise_conv1d_ln_silu(
            &state.conv_glu[..t_enc * d],
            &blk.conv_dw_w,
            dw_bias,
            &blk.conv_bn_alpha,
            &blk.conv_bn_beta,
            t_enc,
            t_valid,
            d,
            hp.enc_conv_kernel,
            &mut state.conv_dw[..t_enc * d],
        );
    }
    if blk.conv_pw2_w.needs_q8_activation() {
        kernels::quantize_matrix_q8_0(pool, &state.conv_dw, t_enc, d, &mut state.xq);
    }
    blk.conv_pw2_w.linear(
        file,
        pool,
        &state.conv_dw,
        &state.xq,
        blk.conv_pw2_b.as_deref(),
        t_enc,
        &mut state.conv_pw2,
    );
    kernels::add_scaled_inplace(&mut state.x[..t_enc * d], &state.conv_pw2[..t_enc * d], 1.0);

    // 4. Macaron FF2: x += 0.5 * FF2(LN_ff2(x))
    layer_norm_rows(
        &state.x,
        &blk.norm_ff2_w,
        &blk.norm_ff2_b,
        NORM_EPS,
        t_enc,
        d,
        &mut state.h,
    );
    if blk.ff2_lin1_w.needs_q8_activation() {
        kernels::quantize_matrix_q8_0(pool, &state.h, t_enc, d, &mut state.xq);
    }
    run_ffn_silu(
        file,
        pool,
        &state.h,
        &state.xq,
        &mut state.xq_ff,
        &blk.ff2_lin1_w,
        blk.ff2_lin1_b.as_deref(),
        &blk.ff2_lin2_w,
        blk.ff2_lin2_b.as_deref(),
        t_enc,
        d_ff,
        &mut state.ff_mid,
        &mut state.ff_out,
    );
    kernels::add_scaled_inplace(&mut state.x[..t_enc * d], &state.ff_out[..t_enc * d], 0.5);

    // 5. Final per-block LayerNorm (norm_out)
    state.h.copy_from_slice(&state.x[..t_enc * d]);
    layer_norm_rows(
        &state.h,
        &blk.norm_out_w,
        &blk.norm_out_b,
        NORM_EPS,
        t_enc,
        d,
        &mut state.x[..t_enc * d],
    );
}

/// Runs the Parakeet subsampling stem + FastConformer encoder.
/// Copies the valid `[t_valid, d_model]` rows into `out_enc` and returns `t_valid`.
#[allow(clippy::too_many_arguments)]
pub fn run_encoder(
    file: &GgufFile,
    pool: &CpuPool,
    hp: &HParams,
    w: &ParakeetWeights,
    mel: &[f32],
    n_mel_frames: usize,
    n_samples: usize,
    state: &mut EncoderState,
    out_enc: &mut Vec<f32>,
    cancel: CancelCheck<'_>,
    mut observer: Option<&mut (dyn LayerObserver + '_)>,
) -> RoarResult<usize> {
    let d = hp.enc_d_model;
    let d_ff = hp.enc_d_ff;

    if mel.len() < hp.fe_num_mels * n_mel_frames {
        return Err(RoarError::invalid_arg("parakeet: mel buffer too short"));
    }

    let (t_enc, t_valid) =
        run_subsampling_stem(file, pool, hp, w, mel, n_mel_frames, n_samples, state)?;

    if let Some(obs) = observer.as_deref_mut() {
        obs.observe("encoder_stem", &[t_enc, d], &state.x[..t_enc * d]);
    }

    // Decide full vs local-window attention (matches parakeet/encoder.cpp:477-527).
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
    fill_rel_pos_emb(d, pos_len, zero_index, &mut state.pos_emb);

    // Resize per-block scratch buffers once.
    state.h.resize(t_enc * d, 0.0);
    state.ff_mid.resize(t_enc * d_ff, 0.0);
    state.ff_out.resize(t_enc * d, 0.0);
    state.q.resize(t_enc * d, 0.0);
    state.k.resize(t_enc * d, 0.0);
    state.v.resize(t_enc * d, 0.0);
    state.p_proj.resize(pos_len * d, 0.0);
    state.attn_ctx.resize(t_enc * d, 0.0);
    state.proj_out.resize(t_enc * d, 0.0);
    state.conv_pw1.resize(t_enc * 2 * d, 0.0);
    state.conv_glu.resize(t_enc * d, 0.0);
    state.conv_dw.resize(t_enc * d, 0.0);
    state.conv_pw2.resize(t_enc * d, 0.0);

    for (li, blk) in w.blocks.iter().enumerate() {
        if cancel.is_cancelled() {
            return Err(RoarError::cancelled());
        }
        run_conformer_block(
            file,
            pool,
            hp,
            blk,
            &w.zero_d,
            t_enc,
            t_valid,
            pos_len,
            local_window,
            state,
        );
        if let Some(obs) = observer.as_deref_mut() {
            let name = format!("encoder_layer_{li}");
            obs.observe(&name, &[t_enc, d], &state.x[..t_enc * d]);
        }
    }

    let valid_elems = t_valid * d;
    out_enc.resize(valid_elems, 0.0);
    out_enc.copy_from_slice(&state.x[..valid_elems]);

    if let Some(obs) = observer {
        obs.observe("encoder_out", &[t_valid, d], &out_enc[..valid_elems]);
    }

    Ok(t_valid)
}

/// Runs the VAD head on a scan block (used for long-form > 30 s clips on `parakeetUltra`).
pub fn run_vad_block(
    file: &GgufFile,
    pool: &CpuPool,
    hp: &HParams,
    w: &ParakeetWeights,
    mel: &[f32],
    n_mel_frames: usize,
    n_samples: usize,
    state: &mut EncoderState,
) -> RoarResult<Vec<f32>> {
    let vad = w
        .vad
        .as_ref()
        .ok_or_else(|| RoarError::bad_file("parakeet: missing VAD head"))?;
    let (t_enc, t_valid) =
        run_subsampling_stem(file, pool, hp, w, mel, n_mel_frames, n_samples, state)?;
    let d = hp.enc_d_model;
    let vh = hp.vad_hidden;
    let vk = hp.vad_context_kernel;
    let pad = vk / 2;

    // proj: [t_enc, d] @ [vh, d]^T + b -> SiLU
    let mut h = vec![0.0f32; t_enc * vh];
    kernels::linear_f32(pool, &state.x[..t_enc * d], &vad.proj_w, Some(&vad.proj_b), t_enc, d, vh, &mut h);
    kernels::silu_inplace(&mut h);

    // ctx: Conv1d(vh -> vh, k=vk, pad=vk/2) + b -> SiLU
    let mut c = vec![0.0f32; t_enc * vh];
    for t in 0..t_enc {
        for oc in 0..vh {
            let mut acc = vad.ctx_b[oc];
            let w_oc = &vad.ctx_w[oc * vh * vk..(oc + 1) * vh * vk];
            for ic in 0..vh {
                let w_ic = &w_oc[ic * vk..(ic + 1) * vk];
                for (ki, &wv) in w_ic.iter().enumerate() {
                    let ti = t as isize + ki as isize - pad as isize;
                    if ti >= 0 && (ti as usize) < t_enc {
                        acc += h[(ti as usize) * vh + ic] * wv;
                    }
                }
            }
            c[t * vh + oc] = acc;
        }
    }
    kernels::silu_inplace(&mut c);

    // out: sigmoid(dot(c[t], out_w) + out_b) for valid frames
    let mut probs = Vec::with_capacity(t_valid);
    for t in 0..t_valid {
        let row = &c[t * vh..(t + 1) * vh];
        let mut dot = vad.out_b;
        for i in 0..vh {
            dot += row[i] * vad.out_w[i];
        }
        probs.push(1.0 / (1.0 + (-dot).exp()));
    }
    Ok(probs)
}
