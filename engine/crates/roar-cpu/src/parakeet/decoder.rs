//! Parakeet TDT predictor LSTM, joint network, and greedy duration decoder.
//! 1:1 port of `parakeet/decoder.cpp`.

use roar_core::cancel::CancelCheck;
use roar_core::text::PhraseBoost;
use roar_core::{LayerObserver, RoarError, RoarResult};

use crate::kernels::QuantizedMatrix;
use crate::pool::CpuPool;

use super::weights::{HParams, JointWeights, LstmLayerWeights, PredictorWeights};

/// Maximum number of decode steps dumped to `LayerObserver` (`tdt_logits_step_k`).
const MAX_OBSERVED_DECODE_STEPS: usize = 32;

/// Multi-layer LSTM state (`[n_layers][hidden]`).
#[derive(Debug, Clone)]
pub struct LstmState {
    pub h: Vec<Vec<f32>>,
    pub c: Vec<Vec<f32>>,
}

impl LstmState {
    pub fn zeros(n_layers: usize, hidden: usize) -> Self {
        Self {
            h: vec![vec![0.0f32; hidden]; n_layers],
            c: vec![vec![0.0f32; hidden]; n_layers],
        }
    }
}

/// Output token emitted by the TDT decoder.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TdtToken {
    pub id: i32,
    pub step_at_emit: usize,
    pub duration_frames: i32,
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn apply_activation(buf: &mut [f32], activation: &str) {
    match activation {
        "relu" => {
            for v in buf.iter_mut() {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }
        }
        "sigmoid" => {
            for v in buf.iter_mut() {
                *v = sigmoid(*v);
            }
        }
        "tanh" => {
            for v in buf.iter_mut() {
                *v = v.tanh();
            }
        }
        _ => {}
    }
}

/// One LSTM layer cell step with gate order `[i, f, g, o]`.
#[allow(clippy::too_many_arguments)]
pub fn lstm_layer_step(
    pool: &CpuPool,
    w: &LstmLayerWeights,
    x: &[f32],
    prev_h: &[f32],
    prev_c: &[f32],
    hidden: usize,
    gates_x: &mut [f32],
    gates_h: &mut [f32],
    new_h: &mut [f32],
    new_c: &mut [f32],
) {
    let mut xq = QuantizedMatrix::new();
    lstm_layer_step_with_scratch(
        pool, w, x, prev_h, prev_c, hidden, &mut xq, gates_x, gates_h, new_h, new_c,
    );
}

#[allow(clippy::too_many_arguments)]
fn lstm_layer_step_with_scratch(
    pool: &CpuPool,
    w: &LstmLayerWeights,
    x: &[f32],
    prev_h: &[f32],
    prev_c: &[f32],
    hidden: usize,
    xq: &mut QuantizedMatrix,
    gates_x: &mut [f32],
    gates_h: &mut [f32],
    new_h: &mut [f32],
    new_c: &mut [f32],
) {
    w.wx.linear(pool, x, xq, None, 1, gates_x);
    w.wh.linear(pool, prev_h, xq, Some(&w.b), 1, gates_h);
    for k in 0..hidden {
        let i = sigmoid(gates_x[k] + gates_h[k]);
        let f = sigmoid(gates_x[hidden + k] + gates_h[hidden + k]);
        let g = (gates_x[2 * hidden + k] + gates_h[2 * hidden + k]).tanh();
        let o = sigmoid(gates_x[3 * hidden + k] + gates_h[3 * hidden + k]);
        let c = f * prev_c[k] + i * g;
        new_c[k] = c;
        new_h[k] = o * c.tanh();
    }
}

/// Run one full multi-layer predictor step (`last_token < 0` -> zero input embedding).
#[allow(clippy::too_many_arguments)]
fn predictor_step(
    pool: &CpuPool,
    pred: &PredictorWeights,
    last_token: i32,
    hidden: usize,
    prev_state: &LstmState,
    next_state: &mut LstmState,
    xq: &mut QuantizedMatrix,
    embed_buf: &mut [f32],
    gates_x: &mut [f32],
    gates_h: &mut [f32],
) {
    if last_token < 0 {
        embed_buf[..hidden].fill(0.0);
    } else {
        let off = last_token as usize * hidden;
        embed_buf[..hidden].copy_from_slice(&pred.embed_w[off..off + hidden]);
    }
    for (l, lw) in pred.lstm.iter().enumerate() {
        let (prev_layers, cur_layers) = next_state.h.split_at_mut(l);
        let inp = if l == 0 {
            &embed_buf[..hidden]
        } else {
            &prev_layers[l - 1][..hidden]
        };
        lstm_layer_step_with_scratch(
            pool,
            lw,
            inp,
            &prev_state.h[l],
            &prev_state.c[l],
            hidden,
            xq,
            gates_x,
            gates_h,
            &mut cur_layers[0],
            &mut next_state.c[l],
        );
    }
}

#[inline]
fn argmax(data: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = data[0];
    for (i, &v) in data.iter().enumerate().skip(1) {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

/// Matches `biased_argmax` in `parakeet/decoder.cpp`:
/// Only re-rank non-blank tokens when the model's OWN argmax is non-blank,
/// and mask `blank_id` to `-inf` so biasing cannot turn speech into blank or silence into speech.
#[inline]
fn biased_argmax(
    token_logits: &[f32],
    blank_id: usize,
    boost: Option<&PhraseBoost>,
    boost_state: usize,
    scratch: &mut Vec<f32>,
) -> usize {
    let unbiased = argmax(token_logits);
    let Some(b) = boost.filter(|b| !b.is_empty()) else {
        return unbiased;
    };
    if unbiased == blank_id {
        return unbiased;
    }
    scratch.clear();
    scratch.extend_from_slice(token_logits);
    b.apply(boost_state, scratch, blank_id as i32);
    if blank_id < scratch.len() {
        scratch[blank_id] = f32::NEG_INFINITY;
    }
    argmax(scratch)
}

/// Pure TDT advance rule (separated for unit testing both per-frame and global budget modes).
#[inline]
pub fn tdt_advance(
    step: &mut usize,
    new_symbols: &mut i32,
    steps_remaining: &mut i64,
    iter: &mut usize,
    max_iters: usize,
    is_blank: bool,
    duration: i32,
    max_symbols: i32,
    global_budget: bool,
) {
    if global_budget {
        *step += if is_blank && duration == 0 {
            1
        } else {
            duration as usize
        };
        *steps_remaining -= 1;
        return;
    }

    *step += duration as usize;
    *new_symbols += 1;
    if duration != 0 {
        *new_symbols = 0;
    } else if max_symbols > 0 && *new_symbols >= max_symbols {
        *step += 1;
        *new_symbols = 0;
    } else if is_blank && max_symbols > 0 {
        // Fast-forward repeated blank + duration==0 no-op iterations.
        let skip = (max_symbols - *new_symbols) as usize;
        if skip > 0 && *iter + skip < max_iters {
            *iter += skip;
            *step += 1;
            *new_symbols = 0;
        }
    }
}

/// Runs the TDT greedy decode loop on encoder output `[t_enc, d_enc]`.
#[allow(clippy::too_many_arguments)]
pub fn decode_tdt_greedy(
    pool: &CpuPool,
    hp: &HParams,
    pred: &PredictorWeights,
    joint: &JointWeights,
    enc_out: &[f32],
    t_enc: usize,
    boost: Option<&PhraseBoost>,
    cancel: CancelCheck<'_>,
    mut observer: Option<&mut (dyn LayerObserver + '_)>,
) -> RoarResult<Vec<TdtToken>> {
    if t_enc == 0 {
        return Ok(Vec::new());
    }
    let d_enc = hp.enc_d_model;
    let ph = hp.pred_hidden;
    let jh = hp.joint_hidden;
    let jn = hp.joint_n_classes();
    let n_token_cls = hp.pred_vocab;
    let blank_id = hp.blank_id();
    let n_dur = hp.tdt_durations.len();
    let n_layers = pred.lstm.len();

    let any_q8 = joint.enc_w.is_q8_0()
        || joint.pred_w.is_q8_0()
        || joint.out_w.is_q8_0()
        || pred
            .lstm
            .iter()
            .any(|lw| lw.wx.is_q8_0() || lw.wh.is_q8_0());
    let mut xq_scratch = if any_q8 {
        QuantizedMatrix::with_capacity(t_enc.max(1), d_enc.max(ph).max(jh))
    } else {
        QuantizedMatrix::new()
    };

    // One-shot encoder projection: enc_proj[t_enc, jh] = enc_out @ enc_w^T + enc_b
    let mut enc_proj_all = vec![0.0f32; t_enc * jh];
    joint.enc_w.linear(
        pool,
        enc_out,
        &mut xq_scratch,
        Some(&joint.enc_b),
        t_enc,
        &mut enc_proj_all,
    );
    if let Some(obs) = observer.as_deref_mut() {
        obs.observe("joint_enc_proj", &[t_enc, jh], &enc_proj_all);
    }

    let is_relu = hp.joint_activation == "relu";
    let mut state = LstmState::zeros(n_layers, ph);
    let mut next_state = LstmState::zeros(n_layers, ph);
    let mut embed_buf = vec![0.0f32; ph];
    let mut gates_x = vec![0.0f32; 4 * ph];
    let mut gates_h = vec![0.0f32; 4 * ph];
    let mut pred_proj = vec![0.0f32; jh];
    let mut summed = vec![0.0f32; jh];
    let mut logits = vec![0.0f32; jn];
    let mut boost_scratch = Vec::new();

    let mut out_tokens = Vec::new();
    let mut last_token: i32 = -1;
    let mut step = 0usize;
    let mut new_symbols = 0i32;
    let mut predictor_dirty = true;
    let mut boost_state = PhraseBoost::K_START;

    let max_iters = 16 * t_enc + 1024;
    let mut iter = 0usize;
    let global_budget = hp.tdt_global_symbol_budget;
    let mut steps_remaining = hp.tdt_max_symbols as i64 * t_enc as i64;

    while step < t_enc && iter < max_iters && (!global_budget || steps_remaining > 0) {
        if cancel.is_cancelled() {
            return Err(RoarError::cancelled());
        }
        let step_iter = iter;
        iter += 1;

        // Predictor (skipped on blank emissions; cached in next_state & pred_proj).
        if predictor_dirty {
            predictor_step(
                pool,
                pred,
                last_token,
                ph,
                &state,
                &mut next_state,
                &mut xq_scratch,
                &mut embed_buf,
                &mut gates_x,
                &mut gates_h,
            );
            let dec_out = &next_state.h[n_layers - 1];
            joint.pred_w.linear(
                pool,
                dec_out,
                &mut xq_scratch,
                Some(&joint.pred_b),
                1,
                &mut pred_proj,
            );
            predictor_dirty = false;
        }

        // Joint step: z = act(enc_proj[step] + pred_proj), logits = out_w @ z + out_b
        let enc_proj = &enc_proj_all[step * jh..(step + 1) * jh];
        if is_relu {
            for i in 0..jh {
                let s = enc_proj[i] + pred_proj[i];
                summed[i] = if s < 0.0 { 0.0 } else { s };
            }
        } else {
            for i in 0..jh {
                summed[i] = enc_proj[i] + pred_proj[i];
            }
            apply_activation(&mut summed, &hp.joint_activation);
        }
        joint.out_w.linear(
            pool,
            &summed,
            &mut xq_scratch,
            Some(&joint.out_b),
            1,
            &mut logits,
        );

        if step_iter < MAX_OBSERVED_DECODE_STEPS
            && let Some(obs) = observer.as_deref_mut()
        {
            let name = format!("tdt_logits_step_{step_iter}");
            obs.observe(&name, &[jn], &logits);
        }

        let token_logits = &logits[..n_token_cls];
        let dur_logits = &logits[n_token_cls..n_token_cls + n_dur];
        let pred_token = biased_argmax(token_logits, blank_id, boost, boost_state, &mut boost_scratch);
        let decision = argmax(dur_logits);
        let duration = hp.tdt_durations[decision];
        let is_blank = pred_token == blank_id;

        if !is_blank {
            out_tokens.push(TdtToken {
                id: pred_token as i32,
                step_at_emit: step,
                duration_frames: duration,
            });
            last_token = pred_token as i32;
            std::mem::swap(&mut state, &mut next_state);
            predictor_dirty = true;
            if let Some(b) = boost {
                boost_state = b.next(boost_state, pred_token as i32);
            }
        }

        tdt_advance(
            &mut step,
            &mut new_symbols,
            &mut steps_remaining,
            &mut iter,
            max_iters,
            is_blank,
            duration,
            hp.tdt_max_symbols,
            global_budget,
        );
    }

    if iter >= max_iters && !global_budget {
        return Err(RoarError::backend(format!(
            "parakeet decoder: hit iteration cap ({max_iters})"
        )));
    }

    Ok(out_tokens)
}
