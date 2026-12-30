use roar_core::cancel::CancelCheck;
use roar_core::gguf::GgufFile;
use roar_core::text::{stop_on_loop, trim_loop, PhraseBoost};
use roar_core::{LayerObserver, RoarError, RoarResult};

use crate::kernels::{self, QuantizedMatrix};
use crate::pool::CpuPool;

use super::weights::{CohereWeights, HParams};

/// Outcome of one chunk's greedy autoregressive decode.
#[derive(Debug, Default)]
pub struct DecodeResult {
    pub tokens: Vec<i32>,
    pub hit_eos: bool,
    pub truncated: bool,
    pub repetition: bool,
}

/// Reusable KV caches and scratch buffers for the Cohere decoder.
pub struct DecoderState {
    max_ctx: usize,
    cross_cap: usize,
    kv_dim: usize,
    dm: usize,

    // Per-layer head-major caches:
    // self_k/v[l]: [n_kv_heads, max_ctx, head_dim]
    // cross_k/v[l]: [n_heads, cross_cap, head_dim]
    self_k: Vec<Vec<f32>>,
    self_v: Vec<Vec<f32>>,
    cross_k: Vec<Vec<f32>>,
    cross_v: Vec<Vec<f32>>,

    // Scratch buffers reused across prefill and step calls.
    cross_tmp: Vec<f32>,
    x: Vec<f32>,
    h: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    sw: Vec<f32>,
    logits: Vec<f32>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    xq: QuantizedMatrix,
    xq_ff: QuantizedMatrix,
}

impl DecoderState {
    pub fn new(hp: &HParams, max_cross_frames: usize) -> Self {
        let max_ctx = hp.gen_max_length;
        let dm = hp.dec_d_model;
        let nh = hp.dec_n_heads;
        let n_kv = hp.dec_n_kv_heads;
        let hd = hp.dec_head_dim;
        let kv_dim = n_kv * hd;
        let n_layers = hp.dec_n_layers;
        let cross_cap = max_cross_frames.max(1);

        let self_k = (0..n_layers)
            .map(|_| vec![0.0f32; n_kv * max_ctx * hd])
            .collect();
        let self_v = (0..n_layers)
            .map(|_| vec![0.0f32; n_kv * max_ctx * hd])
            .collect();
        let cross_k = (0..n_layers)
            .map(|_| vec![0.0f32; nh * cross_cap * hd])
            .collect();
        let cross_v = (0..n_layers)
            .map(|_| vec![0.0f32; nh * cross_cap * hd])
            .collect();

        Self {
            max_ctx,
            cross_cap,
            kv_dim,
            dm,
            self_k,
            self_v,
            cross_k,
            cross_v,
            cross_tmp: Vec::new(),
            x: Vec::new(),
            h: Vec::new(),
            q: Vec::new(),
            k: Vec::new(),
            v: Vec::new(),
            attn_out: Vec::new(),
            proj_out: Vec::new(),
            gate: Vec::new(),
            up: Vec::new(),
            sw: Vec::new(),
            logits: vec![0.0f32; hp.vocab_size],
            rope_cos: Vec::new(),
            rope_sin: Vec::new(),
            xq: QuantizedMatrix::new(),
            xq_ff: QuantizedMatrix::new(),
        }
    }

    fn ensure_cross_cap(&mut self, t_valid: usize) {
        if t_valid > self.cross_cap {
            self.cross_cap = t_valid;
            let need = self.cross_cap * self.dm;
            for ck in &mut self.cross_k {
                ck.resize(need, 0.0);
            }
            for cv in &mut self.cross_v {
                cv.resize(need, 0.0);
            }
        }
        let tmp_need = t_valid * self.dm;
        if self.cross_tmp.len() < tmp_need {
            self.cross_tmp.resize(tmp_need, 0.0);
        }
    }

    fn ensure_token_scratch(&mut self, n_tok: usize, hp: &HParams) {
        let dm = hp.dec_d_model;
        let d_ff = hp.dec_d_ff;
        let kv_dim = self.kv_dim;
        self.x.resize(n_tok * dm, 0.0);
        self.h.resize(n_tok * dm, 0.0);
        self.q.resize(n_tok * dm, 0.0);
        self.k.resize(n_tok * kv_dim, 0.0);
        self.v.resize(n_tok * kv_dim, 0.0);
        self.attn_out.resize(n_tok * dm, 0.0);
        self.proj_out.resize(n_tok * dm, 0.0);
        self.gate.resize(n_tok * d_ff, 0.0);
        self.up.resize(n_tok * d_ff, 0.0);
        self.sw.resize(n_tok * d_ff, 0.0);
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

fn pack_head_major(
    src: &[f32],
    dst: &mut [f32],
    n_tok: usize,
    tok_offset: usize,
    n_heads: usize,
    head_cap: usize,
    head_dim: usize,
) {
    let row_stride = n_heads * head_dim;
    let head_mat = head_cap * head_dim;
    for t in 0..n_tok {
        let src_row = &src[t * row_stride..(t + 1) * row_stride];
        let dst_t_off = (tok_offset + t) * head_dim;
        for h in 0..n_heads {
            let s = h * head_dim;
            let d = h * head_mat + dst_t_off;
            dst[d..d + head_dim].copy_from_slice(&src_row[s..s + head_dim]);
        }
    }
}

fn prepare_cross_kv(
    file: &GgufFile,
    pool: &CpuPool,
    hp: &HParams,
    w: &CohereWeights,
    enc_dec: &[f32],
    t_valid: usize,
    state: &mut DecoderState,
) {
    state.ensure_cross_cap(t_valid);
    let dm = hp.dec_d_model;
    let nh = hp.dec_n_heads;
    let hd = hp.dec_head_dim;
    let eps = hp.dec_rms_eps;
    let cross_cap = state.cross_cap;

    let any_q8 = w
        .dec_blocks
        .iter()
        .any(|b| b.cross_k_w.needs_q8_activation() || b.cross_v_w.needs_q8_activation());
    if any_q8 {
        kernels::quantize_matrix_q8_0(pool, enc_dec, t_valid, dm, &mut state.xq);
    }

    let need = t_valid * dm;
    for (l, b) in w.dec_blocks.iter().enumerate() {
        let tmp = &mut state.cross_tmp[..need];
        b.cross_k_w
            .linear(file, pool, enc_dec, &state.xq, None, t_valid, tmp);
        kernels::rms_norm_heads_inplace(tmp, &b.cross_k_norm, eps, t_valid, nh, hd);
        pack_head_major(tmp, &mut state.cross_k[l], t_valid, 0, nh, cross_cap, hd);

        b.cross_v_w
            .linear(file, pool, enc_dec, &state.xq, None, t_valid, tmp);
        pack_head_major(tmp, &mut state.cross_v[l], t_valid, 0, nh, cross_cap, hd);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_decoder_forward(
    file: &GgufFile,
    pool: &CpuPool,
    hp: &HParams,
    w: &CohereWeights,
    tokens: &[i32],
    past_len: usize,
    t_valid: usize,
    state: &mut DecoderState,
) -> RoarResult<()> {
    let n_tok = tokens.len();
    let dm = hp.dec_d_model;
    let d_ff = hp.dec_d_ff;
    let nh = hp.dec_n_heads;
    let n_kv = hp.dec_n_kv_heads;
    let hd = hp.dec_head_dim;
    let eps = hp.dec_rms_eps;

    state.ensure_token_scratch(n_tok, hp);

    for (t, &tok) in tokens.iter().enumerate() {
        let idx = usize::try_from(tok).map_err(|_| RoarError::invalid_arg("cohere: negative token"))?;
        if idx >= hp.vocab_size {
            return Err(RoarError::invalid_arg(format!(
                "cohere: token id {idx} exceeds vocab {}",
                hp.vocab_size
            )));
        }
        w.dec_embed
            .embed_lookup(file, idx, &mut state.x[t * dm..(t + 1) * dm]);
    }

    kernels::fill_rope_tables(
        hp.dec_rope_theta,
        hd,
        past_len,
        n_tok,
        &mut state.rope_cos,
        &mut state.rope_sin,
    );

    let max_ctx = state.max_ctx;
    let cross_cap = state.cross_cap;

    for (l, b) in w.dec_blocks.iter().enumerate() {
        // 1. Causal self-attention (GQA)
        kernels::rms_norm_rows(&state.x, &b.norm_self_w, eps, n_tok, dm, &mut state.h);
        if b.self_q_w.needs_q8_activation()
            || b.self_k_w.needs_q8_activation()
            || b.self_v_w.needs_q8_activation()
        {
            kernels::quantize_matrix_q8_0(pool, &state.h, n_tok, dm, &mut state.xq);
        }
        b.self_q_w
            .linear(file, pool, &state.h, &state.xq, None, n_tok, &mut state.q);
        b.self_k_w
            .linear(file, pool, &state.h, &state.xq, None, n_tok, &mut state.k);
        b.self_v_w
            .linear(file, pool, &state.h, &state.xq, None, n_tok, &mut state.v);

        kernels::rms_norm_heads_inplace(&mut state.q, &b.self_q_norm, eps, n_tok, nh, hd);
        kernels::rms_norm_heads_inplace(&mut state.k, &b.self_k_norm, eps, n_tok, n_kv, hd);
        kernels::apply_rope_neox_inplace(
            &mut state.q,
            &state.rope_cos,
            &state.rope_sin,
            n_tok,
            nh,
            hd,
        );
        kernels::apply_rope_neox_inplace(
            &mut state.k,
            &state.rope_cos,
            &state.rope_sin,
            n_tok,
            n_kv,
            hd,
        );

        pack_head_major(
            &state.k,
            &mut state.self_k[l],
            n_tok,
            past_len,
            n_kv,
            max_ctx,
            hd,
        );
        pack_head_major(
            &state.v,
            &mut state.self_v[l],
            n_tok,
            past_len,
            n_kv,
            max_ctx,
            hd,
        );

        kernels::decoder_self_attn_head_major_f32(
            pool,
            &state.q,
            &state.self_k[l],
            &state.self_v[l],
            max_ctx,
            n_tok,
            past_len,
            nh,
            n_kv,
            hd,
            &mut state.attn_out,
        );
        if b.self_out_w.needs_q8_activation() {
            kernels::quantize_matrix_q8_0(pool, &state.attn_out, n_tok, dm, &mut state.xq);
        }
        b.self_out_w.linear(
            file,
            pool,
            &state.attn_out,
            &state.xq,
            None,
            n_tok,
            &mut state.proj_out,
        );
        kernels::add_scaled_inplace(&mut state.x, &state.proj_out, 1.0);

        // 2. Cross-attention over cached encoder keys/values
        kernels::rms_norm_rows(&state.x, &b.norm_cross_w, eps, n_tok, dm, &mut state.h);
        if b.cross_q_w.needs_q8_activation() {
            kernels::quantize_matrix_q8_0(pool, &state.h, n_tok, dm, &mut state.xq);
        }
        b.cross_q_w
            .linear(file, pool, &state.h, &state.xq, None, n_tok, &mut state.q);
        kernels::rms_norm_heads_inplace(&mut state.q, &b.cross_q_norm, eps, n_tok, nh, hd);
        kernels::decoder_cross_attn_head_major_f32(
            pool,
            &state.q,
            &state.cross_k[l],
            &state.cross_v[l],
            cross_cap,
            n_tok,
            t_valid,
            nh,
            hd,
            &mut state.attn_out,
        );
        if b.cross_out_w.needs_q8_activation() {
            kernels::quantize_matrix_q8_0(pool, &state.attn_out, n_tok, dm, &mut state.xq);
        }
        b.cross_out_w.linear(
            file,
            pool,
            &state.attn_out,
            &state.xq,
            None,
            n_tok,
            &mut state.proj_out,
        );
        kernels::add_scaled_inplace(&mut state.x, &state.proj_out, 1.0);

        // 3. SwiGLU MLP (no bias)
        kernels::rms_norm_rows(&state.x, &b.norm_ff_w, eps, n_tok, dm, &mut state.h);
        if b.ff_gate_w.needs_q8_activation() || b.ff_up_w.needs_q8_activation() {
            kernels::quantize_matrix_q8_0(pool, &state.h, n_tok, dm, &mut state.xq);
        }
        b.ff_gate_w
            .linear(file, pool, &state.h, &state.xq, None, n_tok, &mut state.gate);
        b.ff_up_w
            .linear(file, pool, &state.h, &state.xq, None, n_tok, &mut state.up);
        kernels::swiglu_split_into(
            &state.gate[..n_tok * d_ff],
            &state.up[..n_tok * d_ff],
            &mut state.sw[..n_tok * d_ff],
        );
        if b.ff_down_w.needs_q8_activation() {
            kernels::quantize_matrix_q8_0(pool, &state.sw, n_tok, d_ff, &mut state.xq_ff);
        }
        b.ff_down_w.linear(
            file,
            pool,
            &state.sw,
            &state.xq_ff,
            None,
            n_tok,
            &mut state.proj_out,
        );
        kernels::add_scaled_inplace(&mut state.x, &state.proj_out, 1.0);
    }

    // Final RMSNorm on last token only -> tied LM head.
    let last_in = &state.x[(n_tok - 1) * dm..n_tok * dm];
    kernels::rms_norm_rows(last_in, &w.dec_final_norm, eps, 1, dm, &mut state.h[..dm]);
    if w.dec_embed.needs_q8_activation() {
        kernels::quantize_matrix_q8_0(pool, &state.h[..dm], 1, dm, &mut state.xq);
    }
    state.logits.resize(hp.vocab_size, 0.0);
    w.dec_embed.linear(
        file,
        pool,
        &state.h[..dm],
        &state.xq,
        None,
        1,
        &mut state.logits,
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn decode(
    file: &GgufFile,
    pool: &CpuPool,
    hp: &HParams,
    w: &CohereWeights,
    enc_dec: &[f32],
    t_valid: usize,
    prompt: &[i32],
    boost: Option<&PhraseBoost>,
    state: &mut DecoderState,
    cancel: CancelCheck<'_>,
    mut observer: Option<&mut (dyn LayerObserver + '_)>,
) -> RoarResult<DecodeResult> {
    let mut result = DecodeResult::default();
    let p_len = prompt.len();
    if p_len == 0 || p_len + 1 > state.max_ctx {
        return Err(RoarError::invalid_arg("cohere: invalid prompt length"));
    }

    prepare_cross_kv(file, pool, hp, w, enc_dec, t_valid, state);

    let mut boost_state = PhraseBoost::K_START;

    // Prompt prefill (step 0).
    run_decoder_forward(file, pool, hp, w, prompt, 0, t_valid, state)?;
    if let Some(obs) = observer.as_deref_mut() {
        obs.observe("decoder_logits_step_0", &[hp.vocab_size], &state.logits);
    }

    let first_tok = pick_token(&mut state.logits, hp.eos_id, boost, &mut boost_state);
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
        run_decoder_forward(file, pool, hp, w, &[cur_tok], n_past, t_valid, state)?;
        if let Some(obs) = observer.as_deref_mut() {
            let name = format!("decoder_logits_step_{step_idx}");
            obs.observe(&name, &[hp.vocab_size], &state.logits);
        }

        let chosen = pick_token(&mut state.logits, hp.eos_id, boost, &mut boost_state);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_major_kv_pack_matches_token_major_attention() {
        let pool = CpuPool::new(2);
        let nh = 4usize;
        let n_kv = 2usize;
        let hd = 8usize;
        let dm = nh * hd;
        let kv_dim = n_kv * hd;
        let past_len = 3usize;
        let n_q = 2usize;
        let max_ctx = 10usize;
        let t_valid = 5usize;
        let cross_cap = 9usize;

        let val = |idx: usize| -> f32 { ((idx * 17 + 5) % 29) as f32 * 0.05 - 0.7 };

        let q: Vec<f32> = (0..n_q * dm).map(val).collect();
        let self_k_tok: Vec<f32> = (0..(past_len + n_q) * kv_dim)
            .map(|i| val(i + 11))
            .collect();
        let self_v_tok: Vec<f32> = (0..(past_len + n_q) * kv_dim)
            .map(|i| val(i + 23))
            .collect();

        let mut self_k_hm = vec![f32::NAN; n_kv * max_ctx * hd];
        let mut self_v_hm = vec![f32::NAN; n_kv * max_ctx * hd];
        // Pack past tokens then current step tokens, matching run_decoder_forward.
        pack_head_major(
            &self_k_tok[..past_len * kv_dim],
            &mut self_k_hm,
            past_len,
            0,
            n_kv,
            max_ctx,
            hd,
        );
        pack_head_major(
            &self_k_tok[past_len * kv_dim..],
            &mut self_k_hm,
            n_q,
            past_len,
            n_kv,
            max_ctx,
            hd,
        );
        pack_head_major(
            &self_v_tok[..past_len * kv_dim],
            &mut self_v_hm,
            past_len,
            0,
            n_kv,
            max_ctx,
            hd,
        );
        pack_head_major(
            &self_v_tok[past_len * kv_dim..],
            &mut self_v_hm,
            n_q,
            past_len,
            n_kv,
            max_ctx,
            hd,
        );

        let mut out_ref = vec![0.0f32; n_q * dm];
        let mut out_hm = vec![0.0f32; n_q * dm];
        kernels::decoder_self_attn_gqa(
            &pool,
            &q,
            &self_k_tok,
            &self_v_tok,
            n_q,
            past_len,
            nh,
            n_kv,
            hd,
            &mut out_ref,
        );
        kernels::decoder_self_attn_head_major_f32(
            &pool,
            &q,
            &self_k_hm,
            &self_v_hm,
            max_ctx,
            n_q,
            past_len,
            nh,
            n_kv,
            hd,
            &mut out_hm,
        );
        for (a, b) in out_ref.iter().zip(out_hm.iter()) {
            assert!((a - b).abs() < 1e-6, "self attn mismatch: {a} vs {b}");
        }

        let cross_k_tok: Vec<f32> = (0..t_valid * dm).map(|i| val(i + 37)).collect();
        let cross_v_tok: Vec<f32> = (0..t_valid * dm).map(|i| val(i + 53)).collect();
        let mut cross_k_hm = vec![f32::NAN; nh * cross_cap * hd];
        let mut cross_v_hm = vec![f32::NAN; nh * cross_cap * hd];
        pack_head_major(&cross_k_tok, &mut cross_k_hm, t_valid, 0, nh, cross_cap, hd);
        pack_head_major(&cross_v_tok, &mut cross_v_hm, t_valid, 0, nh, cross_cap, hd);

        kernels::decoder_cross_attn(
            &pool,
            &q,
            &cross_k_tok,
            &cross_v_tok,
            n_q,
            t_valid,
            nh,
            hd,
            &mut out_ref,
        );
        kernels::decoder_cross_attn_head_major_f32(
            &pool,
            &q,
            &cross_k_hm,
            &cross_v_hm,
            cross_cap,
            n_q,
            t_valid,
            nh,
            hd,
            &mut out_hm,
        );
        for (a, b) in out_ref.iter().zip(out_hm.iter()) {
            assert!((a - b).abs() < 1e-6, "cross attn mismatch: {a} vs {b}");
        }
    }
}
