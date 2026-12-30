//! DSP-resident Whisper encode, language detection, chunked greedy decode, and
//! rare `T > 0` temperature-fallback sampling helpers.

use std::time::Instant;

use roar_core::cancel::CancelCheck;
use roar_core::{LayerObserver, RoarError, RoarResult};
use roar_cpu::whisper::fallback::{
    logprob_of_token, sample_from_logits, suppress_tokens_inplace, Mt19937,
};
use roar_cpu::whisper::weights::WhisperHParams;

use crate::cohere_dsp::session::ensure_slab;
use crate::fastrpc::{as_bytes, as_bytes_mut, copy_bytes_to_f32, DspSlab, DspTransport};
use crate::wire::{
    RoarWhisperDecodeBatchIn, RoarWhisperDecodeBatchOut, RoarWhisperDecodeIn,
    RoarWhisperDecodeOut, RoarWhisperEncodeIn, RoarWhisperEncodeOut, RoarWhisperModelDesc,
    ROAR_DSP_MAX_DECODE_CHUNK, ROAR_DSP_MAX_WHISPER_BEGIN_SUPPRESS, ROAR_DSP_MAX_WHISPER_LANES,
    ROAR_DSP_MAX_WHISPER_PROMPT, ROAR_DSP_MAX_WHISPER_SUPPRESS,
    ROAR_DSP_METHOD_WHISPER_DECODE_BATCH, ROAR_DSP_METHOD_WHISPER_DECODE_CHUNK,
    ROAR_DSP_METHOD_WHISPER_ENCODE, ROAR_ENC_FLAG_DUMP_LAYERS, ROAR_WDEC_FLAG_ALLOW_HMX,
    ROAR_WDEC_FLAG_DUMP_LOGITS, ROAR_WDEC_FLAG_FIRST_CHUNK, ROAR_WDEC_FLAG_RETURN_LOGITS_ONLY,
};

pub const MAX_OBSERVED_DECODE_STEPS: usize = 64;

#[derive(Debug, Default)]
pub struct WhisperEncodeResult {
    pub t_enc: u32,
    pub stem_us: u32,
    pub enc_us: u32,
    pub cross_kv_us: u32,
    pub hmx_used: u32,
}

#[derive(Debug, Default)]
pub struct WhisperTierResult {
    pub gen_ids: Vec<i32>,
    pub gen_text_ids: Vec<i32>,
    pub hit_eos: bool,
    pub sum_logprob: f64,
    pub n_logprob_samples: usize,
    pub sot_no_speech_prob: f32,
    pub logits_dump: Vec<Vec<f32>>,
}

/// Per-lane inputs for [`run_whisper_decode_batch_greedy`].
pub struct WhisperBatchLaneInput<'a> {
    /// `None` binds Lane 0 (`session_slab` KV); `Some((va, bytes))` binds a per-lane KV slab.
    pub lane_kv: Option<(u64, u32)>,
    pub t_enc: u32,
    pub active_prompt: &'a [i32],
    pub capture_sot_row: Option<usize>,
}

fn fill_suppress(dec_in: &mut RoarWhisperDecodeIn, hp: &WhisperHParams) {
    let n_sup = hp.suppress_tokens.len().min(ROAR_DSP_MAX_WHISPER_SUPPRESS);
    dec_in.n_suppress = n_sup as u32;
    dec_in.suppress_tokens[..n_sup].copy_from_slice(&hp.suppress_tokens[..n_sup]);

    let n_bsup = hp
        .begin_suppress_tokens
        .len()
        .min(ROAR_DSP_MAX_WHISPER_BEGIN_SUPPRESS);
    dec_in.n_begin_suppress = n_bsup as u32;
    dec_in.begin_suppress_tokens[..n_bsup].copy_from_slice(&hp.begin_suppress_tokens[..n_bsup]);
}

fn fill_suppress_batch(dec_in: &mut RoarWhisperDecodeBatchIn, hp: &WhisperHParams) {
    let n_sup = hp.suppress_tokens.len().min(ROAR_DSP_MAX_WHISPER_SUPPRESS);
    dec_in.n_suppress = n_sup as u32;
    dec_in.suppress_tokens[..n_sup].copy_from_slice(&hp.suppress_tokens[..n_sup]);

    let n_bsup = hp
        .begin_suppress_tokens
        .len()
        .min(ROAR_DSP_MAX_WHISPER_BEGIN_SUPPRESS);
    dec_in.n_begin_suppress = n_bsup as u32;
    dec_in.begin_suppress_tokens[..n_bsup].copy_from_slice(&hp.begin_suppress_tokens[..n_bsup]);
}

/// Runs Method 9 (`roar_op_whisper_encode`): 2x Conv1d stem + encoder + one-shot Cross-KV.
#[allow(clippy::too_many_arguments)]
pub fn run_whisper_encode(
    transport: &dyn DspTransport,
    desc: &RoarWhisperModelDesc,
    hp: &WhisperHParams,
    mel_cf: &[f32],
    n_mel_frames: usize,
    lane_kv: Option<(u64, u32)>,
    mel_slab: &mut Option<Box<dyn DspSlab>>,
    dump_slab: &mut Option<Box<dyn DspSlab>>,
    observer: Option<&mut (dyn LayerObserver + '_)>,
) -> RoarResult<(WhisperEncodeResult, f64)> {
    let t0 = Instant::now();
    let mel_nbytes = std::mem::size_of_val(mel_cf);
    ensure_slab(transport, mel_slab, mel_nbytes)?;
    let mel_buf = mel_slab.as_mut().expect("ensured").as_mut_slice();
    unsafe {
        std::ptr::copy_nonoverlapping(mel_cf.as_ptr().cast::<u8>(), mel_buf.as_mut_ptr(), mel_nbytes);
    }

    let (lane_kv_va, lane_kv_bytes) = lane_kv.unwrap_or((0, 0));
    let mut enc_in = RoarWhisperEncodeIn {
        n_mel_frames: n_mel_frames as u32,
        lane_kv_bytes,
        lane_kv_va,
        ..RoarWhisperEncodeIn::default()
    };
    enc_in.flags |= crate::fastrpc::read_enc_hmx_mode_flag();

    let want_dump = observer.is_some();
    if want_dump {
        let t_enc = n_mel_frames / 2;
        let dump_floats = t_enc
            .saturating_mul(hp.enc_d_model)
            .saturating_mul(2 + hp.enc_n_layers);
        ensure_slab(transport, dump_slab, dump_floats.saturating_mul(4).max(128))?;
        let ds = dump_slab.as_ref().expect("ensured");
        enc_in.dump_va = ds.dsp_va();
        enc_in.dump_cap_bytes = ds.len() as u64;
        enc_in.flags |= ROAR_ENC_FLAG_DUMP_LAYERS;
    }

    let mut enc_out = RoarWhisperEncodeOut::default();
    let mel_slice = &mel_slab.as_ref().expect("ensured").as_slice()[..mel_nbytes];
    transport.invoke(
        ROAR_DSP_METHOD_WHISPER_ENCODE,
        &[as_bytes(&enc_in), as_bytes(desc), mel_slice],
        &mut [as_bytes_mut(&mut enc_out)],
    )?;
    let encode_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if std::env::var("ROAR_HEXAGON_DEBUG").is_ok_and(|v| v == "1") {
        eprintln!(
            "roar-hexagon whisper enc: t_enc={} stem={:.1}ms enc={:.1}ms (qkv={:.1} attn={:.1} ffn={:.1} norm={:.1}) cross_kv={:.1}ms hmx_used={} wall={:.1}ms",
            enc_out.t_enc,
            enc_out.stem_us as f64 / 1000.0,
            enc_out.enc_us as f64 / 1000.0,
            enc_out.qkv_us as f64 / 1000.0,
            enc_out.attn_us as f64 / 1000.0,
            enc_out.ffn_us as f64 / 1000.0,
            enc_out.norm_us as f64 / 1000.0,
            enc_out.cross_kv_us as f64 / 1000.0,
            enc_out.hmx_used,
            encode_ms
        );
    }

    if enc_out.status != 0 {
        return Err(RoarError::backend(format!(
            "whisper-dsp: op_whisper_encode failed with status {}",
            enc_out.status
        )));
    }
    if enc_out.t_enc == 0 {
        return Err(RoarError::backend(
            "whisper-dsp: op_whisper_encode returned t_enc=0",
        ));
    }

    if let Some(obs) = observer
        && let Some(ds) = dump_slab.as_ref()
    {
        let t_enc = enc_out.t_enc as usize;
        let layer_elems = t_enc * hp.enc_d_model;
        let layer_bytes = layer_elems * 4;
        let expected_bytes = (2 + hp.enc_n_layers) * layer_bytes;
        if (enc_out.dump_written_bytes as usize) >= expected_bytes {
            let raw = ds.as_slice();
            let mut tmp = vec![0.0f32; layer_elems];
            let mut off = 0usize;

            copy_bytes_to_f32(&raw[off..off + layer_bytes], &mut tmp);
            obs.observe("encoder_stem", &[t_enc, hp.enc_d_model], &tmp);
            off += layer_bytes;

            for il in 0..hp.enc_n_layers {
                copy_bytes_to_f32(&raw[off..off + layer_bytes], &mut tmp);
                obs.observe(&format!("encoder_layer_{il}"), &[t_enc, hp.enc_d_model], &tmp);
                off += layer_bytes;
            }

            copy_bytes_to_f32(&raw[off..off + layer_bytes], &mut tmp);
            obs.observe("encoder_out", &[t_enc, hp.enc_d_model], &tmp);
        }
    }

    Ok((
        WhisperEncodeResult {
            t_enc: enc_out.t_enc,
            stem_us: enc_out.stem_us,
            enc_us: enc_out.enc_us,
            cross_kv_us: enc_out.cross_kv_us,
            hmx_used: enc_out.hmx_used,
        },
        encode_ms,
    ))
}

/// Runs a 1-step `RETURN_LOGITS_ONLY` pass on `[SOT]` against the precomputed DSP Cross-KV.
#[allow(clippy::too_many_arguments)]
pub fn run_whisper_detect_language(
    transport: &dyn DspTransport,
    desc: &RoarWhisperModelDesc,
    hp: &WhisperHParams,
    t_enc: u32,
    lane_kv: Option<(u64, u32)>,
    lang_codes: &[String],
    lang_token_ids: &[i32],
    raw_logits_buf: &mut [f32],
) -> RoarResult<(i32, String)> {
    let vocab_size = hp.dec_vocab_size;
    if raw_logits_buf.len() < vocab_size {
        return Err(RoarError::invalid_arg("whisper-dsp: logits buffer too small"));
    }
    let (lane_kv_va, lane_kv_bytes) = lane_kv.unwrap_or((0, 0));
    let mut dec_in = RoarWhisperDecodeIn {
        lane_kv_va,
        lane_kv_bytes,
        t_enc,
        n_past: 0,
        max_steps: 0,
        flags: ROAR_WDEC_FLAG_FIRST_CHUNK | ROAR_WDEC_FLAG_RETURN_LOGITS_ONLY,
        prompt_len: 1,
        sot_row_idx: -1,
        eos_id: desc.eos_id,
        no_speech_id: desc.no_speech_id,
        ..RoarWhisperDecodeIn::default()
    };
    dec_in.prompt_tokens[0] = hp.decoder_start_token_id;

    let mut dec_out = RoarWhisperDecodeOut::default();
    let out_bytes = unsafe {
        std::slice::from_raw_parts_mut(raw_logits_buf.as_mut_ptr().cast::<u8>(), vocab_size * 4)
    };
    transport.invoke(
        ROAR_DSP_METHOD_WHISPER_DECODE_CHUNK,
        &[as_bytes(&dec_in), as_bytes(desc)],
        &mut [as_bytes_mut(&mut dec_out), out_bytes],
    )?;
    if dec_out.status != 0 {
        return Err(RoarError::backend(format!(
            "whisper-dsp: detect_language failed with status {}",
            dec_out.status
        )));
    }

    let mut best_val = f32::NEG_INFINITY;
    let mut best_idx: Option<usize> = None;
    for (i, &id) in lang_token_ids.iter().enumerate() {
        if id >= 0 && (id as usize) < vocab_size {
            let v = raw_logits_buf[id as usize];
            if v > best_val {
                best_val = v;
                best_idx = Some(i);
            }
        }
    }
    let idx = best_idx.ok_or_else(|| {
        RoarError::failed("whisper-dsp: could not resolve a decoder language token")
    })?;
    Ok((lang_token_ids[idx], lang_codes[idx].clone()))
}

/// Runs a `T == 0` greedy Whisper decode tier 100% inside DSP in chunks of `chunk_size` (`1..=16`).
#[allow(clippy::too_many_arguments)]
pub fn run_whisper_decode_tier_greedy(
    transport: &dyn DspTransport,
    desc: &RoarWhisperModelDesc,
    hp: &WhisperHParams,
    t_enc: u32,
    lane_kv: Option<(u64, u32)>,
    active_prompt: &[i32],
    eos_id: i32,
    timestamp_begin: i32,
    max_new_tokens: usize,
    capture_sot_row: Option<usize>,
    chunk_size: usize,
    record_logits: bool,
    logits_slab: &mut Option<Box<dyn DspSlab>>,
    cancel: CancelCheck<'_>,
) -> RoarResult<WhisperTierResult> {
    if active_prompt.is_empty() || active_prompt.len() > ROAR_DSP_MAX_WHISPER_PROMPT {
        return Err(RoarError::invalid_arg("whisper-dsp: invalid prompt length"));
    }
    let max_ctx = hp.dec_max_target_positions;
    if active_prompt.len() + 1 > max_ctx {
        return Err(RoarError::invalid_arg(
            "whisper-dsp: prefix length exceeds decoder context",
        ));
    }

    let k = chunk_size.clamp(1, ROAR_DSP_MAX_DECODE_CHUNK);
    let vocab_size = hp.dec_vocab_size;
    if record_logits {
        ensure_slab(transport, logits_slab, k * vocab_size * 4)?;
    }

    let (lane_kv_va, lane_kv_bytes) = lane_kv.unwrap_or((0, 0));
    let mut res = WhisperTierResult {
        gen_ids: Vec::with_capacity(128),
        gen_text_ids: Vec::with_capacity(64),
        ..WhisperTierResult::default()
    };
    let mut n_past = 0usize;
    let mut first_chunk = true;
    // Allow sampling EOS on the final step after max_new_tokens generated tokens (matching roar-cpu).
    let max_total_samples = max_new_tokens + 1;

    loop {
        if cancel.is_cancelled() {
            return Err(RoarError::cancelled());
        }
        let samples_left = max_total_samples.saturating_sub(res.n_logprob_samples);
        if samples_left == 0 {
            break;
        }
        let ctx_left = if first_chunk {
            max_ctx.saturating_sub(active_prompt.len()) + 1
        } else {
            max_ctx.saturating_sub(n_past)
        };
        if ctx_left == 0 {
            break;
        }
        let req_steps = k.min(samples_left).min(ctx_left).max(1);

        let mut dec_in = RoarWhisperDecodeIn {
            lane_kv_va,
            lane_kv_bytes,
            t_enc,
            n_past: n_past as u32,
            max_steps: req_steps as u32,
            eos_id,
            no_speech_id: desc.no_speech_id,
            sot_row_idx: if first_chunk {
                capture_sot_row.map_or(-1, |idx| idx as i32)
            } else {
                -1
            },
            is_begin_step: u32::from(first_chunk),
            ..RoarWhisperDecodeIn::default()
        };
        fill_suppress(&mut dec_in, hp);

        if first_chunk {
            dec_in.flags |= ROAR_WDEC_FLAG_FIRST_CHUNK;
            dec_in.prompt_len = active_prompt.len() as u32;
            dec_in.prompt_tokens[..active_prompt.len()].copy_from_slice(active_prompt);
        } else {
            dec_in.prompt_len = 1;
            dec_in.prompt_tokens[0] = *res.gen_ids.last().expect("non-empty gen_ids");
        }

        if record_logits && let Some(ls) = logits_slab.as_ref() {
            dec_in.logits_dump_va = ls.dsp_va();
            dec_in.logits_dump_cap = ls.len() as u64;
            dec_in.flags |= ROAR_WDEC_FLAG_DUMP_LOGITS;
        }

        let mut dec_out = RoarWhisperDecodeOut::default();
        transport.invoke(
            ROAR_DSP_METHOD_WHISPER_DECODE_CHUNK,
            &[as_bytes(&dec_in), as_bytes(desc)],
            &mut [as_bytes_mut(&mut dec_out)],
        )?;
        if dec_out.status != 0 {
            return Err(RoarError::backend(format!(
                "whisper-dsp: op_whisper_decode_chunk failed with status {}",
                dec_out.status
            )));
        }
        if first_chunk && capture_sot_row.is_some() {
            res.sot_no_speech_prob = dec_out.sot_no_speech_prob;
        }

        if record_logits && let Some(ls) = logits_slab.as_ref() {
            let raw = ls.as_slice();
            let vbytes = vocab_size * 4;
            let n_steps = (dec_out.logits_written_steps as usize).min(k);
            for s in 0..n_steps {
                if res.logits_dump.len() >= MAX_OBSERVED_DECODE_STEPS {
                    break;
                }
                let off = s * vbytes;
                if off + vbytes <= raw.len() {
                    let mut row = vec![0.0f32; vocab_size];
                    copy_bytes_to_f32(&raw[off..off + vbytes], &mut row);
                    res.logits_dump.push(row);
                }
            }
        }

        let n_gen = (dec_out.n_generated as usize).min(ROAR_DSP_MAX_DECODE_CHUNK);
        for i in 0..n_gen {
            let tok = dec_out.tokens[i];
            let lp = dec_out.token_logprobs[i];
            res.sum_logprob += f64::from(lp);
            res.n_logprob_samples += 1;
            if tok == eos_id {
                res.hit_eos = true;
                break;
            }
            if res.gen_ids.len() >= max_new_tokens {
                break;
            }
            res.gen_ids.push(tok);
            if tok >= 0 && tok < eos_id && tok < timestamp_begin {
                res.gen_text_ids.push(tok);
            }
        }

        n_past = dec_out.new_n_past as usize;
        first_chunk = false;

        if res.hit_eos || res.gen_ids.len() >= max_new_tokens || n_past >= max_ctx || n_gen == 0 {
            break;
        }
    }

    Ok(res)
}

/// Runs Method 11 (`roar_op_whisper_decode_batch`): lockstep multi-lane greedy decode (`1..=8` lanes).
///
/// Returns `(per_lane_results, any_hmx_used)`.
#[allow(clippy::too_many_arguments)]
pub fn run_whisper_decode_batch_greedy(
    transport: &dyn DspTransport,
    desc: &RoarWhisperModelDesc,
    hp: &WhisperHParams,
    lanes: &[WhisperBatchLaneInput<'_>],
    eos_id: i32,
    timestamp_begin: i32,
    max_new_tokens: usize,
    chunk_size: usize,
    allow_hmx: bool,
    cancel: CancelCheck<'_>,
) -> RoarResult<(Vec<WhisperTierResult>, bool)> {
    let n_lanes = lanes.len();
    if n_lanes == 0 || n_lanes > ROAR_DSP_MAX_WHISPER_LANES {
        return Err(RoarError::invalid_arg(format!(
            "whisper-dsp: invalid batch lane count {n_lanes} (expected 1..={ROAR_DSP_MAX_WHISPER_LANES})"
        )));
    }
    let max_ctx = hp.dec_max_target_positions;
    for lane in lanes {
        if lane.active_prompt.is_empty() || lane.active_prompt.len() > ROAR_DSP_MAX_WHISPER_PROMPT {
            return Err(RoarError::invalid_arg("whisper-dsp: invalid batch prompt length"));
        }
        if lane.active_prompt.len() + 1 > max_ctx {
            return Err(RoarError::invalid_arg(
                "whisper-dsp: batch prefix length exceeds decoder context",
            ));
        }
    }

    let k = chunk_size.clamp(1, ROAR_DSP_MAX_DECODE_CHUNK);
    let max_total_samples = max_new_tokens + 1;
    let mut results: Vec<WhisperTierResult> = (0..n_lanes)
        .map(|_| WhisperTierResult {
            gen_ids: Vec::with_capacity(128),
            gen_text_ids: Vec::with_capacity(64),
            ..WhisperTierResult::default()
        })
        .collect();
    let mut n_past = [0usize; ROAR_DSP_MAX_WHISPER_LANES];
    let mut active_mask: u32 = if n_lanes == 32 {
        u32::MAX
    } else {
        (1u32 << n_lanes) - 1
    };
    let mut first_chunk = true;
    let mut any_hmx_used = false;
    let mut dec_in = Box::new(RoarWhisperDecodeBatchIn::default());

    loop {
        if cancel.is_cancelled() {
            return Err(RoarError::cancelled());
        }

        let mut max_rem = 0usize;
        for (b, lane) in lanes.iter().enumerate() {
            if (active_mask & (1u32 << b)) == 0 {
                continue;
            }
            let samples_left = max_total_samples.saturating_sub(results[b].n_logprob_samples);
            let ctx_left = if first_chunk {
                max_ctx.saturating_sub(lane.active_prompt.len()) + 1
            } else {
                max_ctx.saturating_sub(n_past[b])
            };
            let rem = samples_left.min(ctx_left);
            if rem == 0 {
                active_mask &= !(1u32 << b);
            } else {
                max_rem = max_rem.max(rem);
            }
        }
        if active_mask == 0 {
            break;
        }
        let req_steps = k.min(max_rem).max(1);

        *dec_in = RoarWhisperDecodeBatchIn::default();
        dec_in.lane_active_mask = active_mask;
        dec_in.n_lanes = n_lanes as u32;
        dec_in.max_steps = req_steps as u32;
        dec_in.eos_id = eos_id;
        dec_in.no_speech_id = desc.no_speech_id;
        if first_chunk {
            dec_in.flags |= ROAR_WDEC_FLAG_FIRST_CHUNK;
        }
        if allow_hmx {
            dec_in.flags |= ROAR_WDEC_FLAG_ALLOW_HMX;
        }
        fill_suppress_batch(&mut dec_in, hp);

        for (b, lane) in lanes.iter().enumerate() {
            if (active_mask & (1u32 << b)) == 0 {
                continue;
            }
            let (va, bytes) = lane.lane_kv.unwrap_or((0, 0));
            dec_in.lane_kv_va[b] = va;
            dec_in.lane_kv_bytes[b] = bytes;
            dec_in.t_enc[b] = lane.t_enc;
            dec_in.n_past[b] = n_past[b] as u32;
            dec_in.is_begin_step[b] = u32::from(first_chunk);
            if first_chunk {
                dec_in.sot_row_idx[b] = lane.capture_sot_row.map_or(-1, |idx| idx as i32);
                dec_in.prompt_len[b] = lane.active_prompt.len() as u32;
                dec_in.prompt_tokens[b][..lane.active_prompt.len()]
                    .copy_from_slice(lane.active_prompt);
            } else {
                dec_in.sot_row_idx[b] = -1;
                dec_in.prompt_len[b] = 1;
                dec_in.prompt_tokens[b][0] =
                    *results[b].gen_ids.last().expect("non-empty gen_ids");
            }
        }

        let mut dec_out = RoarWhisperDecodeBatchOut::default();
        transport.invoke(
            ROAR_DSP_METHOD_WHISPER_DECODE_BATCH,
            &[as_bytes(dec_in.as_ref()), as_bytes(desc)],
            &mut [as_bytes_mut(&mut dec_out)],
        )?;
        if dec_out.status != 0 {
            return Err(RoarError::backend(format!(
                "whisper-dsp: op_whisper_decode_batch failed with status {}",
                dec_out.status
            )));
        }
        if dec_out.hmx_used != 0 {
            any_hmx_used = true;
        }

        for (b, lane) in lanes.iter().enumerate() {
            if (active_mask & (1u32 << b)) == 0 {
                continue;
            }
            let res = &mut results[b];
            if first_chunk && lane.capture_sot_row.is_some() {
                res.sot_no_speech_prob = dec_out.sot_no_speech_prob[b];
            }
            let n_gen = (dec_out.n_generated[b] as usize).min(ROAR_DSP_MAX_DECODE_CHUNK);
            for i in 0..n_gen {
                if res.n_logprob_samples >= max_total_samples {
                    break;
                }
                let tok = dec_out.tokens[b][i];
                let lp = dec_out.token_logprobs[b][i];
                res.sum_logprob += f64::from(lp);
                res.n_logprob_samples += 1;
                if tok == eos_id {
                    res.hit_eos = true;
                    break;
                }
                if res.gen_ids.len() >= max_new_tokens {
                    break;
                }
                res.gen_ids.push(tok);
                if tok >= 0 && tok < eos_id && tok < timestamp_begin {
                    res.gen_text_ids.push(tok);
                }
            }
            n_past[b] = dec_out.new_n_past[b] as usize;
            if res.hit_eos
                || res.gen_ids.len() >= max_new_tokens
                || n_past[b] >= max_ctx
                || res.n_logprob_samples >= max_total_samples
                || n_gen == 0
            {
                active_mask &= !(1u32 << b);
            }
        }

        first_chunk = false;
        if active_mask == 0 {
            break;
        }
    }

    Ok((results, any_hmx_used))
}

/// Runs a rare `T > 0` temperature-fallback tier using `RETURN_LOGITS_ONLY` per step,
/// reusing the already-computed DSP encoder & Cross-KV cache.
#[allow(clippy::too_many_arguments)]
pub fn run_whisper_decode_tier_sampled(
    transport: &dyn DspTransport,
    desc: &RoarWhisperModelDesc,
    hp: &WhisperHParams,
    t_enc: u32,
    lane_kv: Option<(u64, u32)>,
    active_prompt: &[i32],
    eos_id: i32,
    timestamp_begin: i32,
    temperature: f32,
    max_new_tokens: usize,
    capture_sot_row: Option<usize>,
    record_logits: bool,
    raw_logits_buf: &mut [f32],
    rng: &mut Mt19937,
    sample_scratch: &mut Vec<f64>,
    cancel: CancelCheck<'_>,
) -> RoarResult<WhisperTierResult> {
    if active_prompt.is_empty() || active_prompt.len() > ROAR_DSP_MAX_WHISPER_PROMPT {
        return Err(RoarError::invalid_arg("whisper-dsp: invalid prompt length"));
    }
    let max_ctx = hp.dec_max_target_positions;
    if active_prompt.len() + 1 > max_ctx {
        return Err(RoarError::invalid_arg(
            "whisper-dsp: prefix length exceeds decoder context",
        ));
    }
    let vocab_size = hp.dec_vocab_size;
    if raw_logits_buf.len() < vocab_size {
        return Err(RoarError::invalid_arg("whisper-dsp: logits buffer too small"));
    }

    let (lane_kv_va, lane_kv_bytes) = lane_kv.unwrap_or((0, 0));
    let mut res = WhisperTierResult {
        gen_ids: Vec::with_capacity(128),
        gen_text_ids: Vec::with_capacity(64),
        ..WhisperTierResult::default()
    };

    // Prefill pass returning raw logits for step 0
    let mut dec_in = RoarWhisperDecodeIn {
        lane_kv_va,
        lane_kv_bytes,
        t_enc,
        n_past: 0,
        max_steps: 0,
        flags: ROAR_WDEC_FLAG_FIRST_CHUNK | ROAR_WDEC_FLAG_RETURN_LOGITS_ONLY,
        prompt_len: active_prompt.len() as u32,
        sot_row_idx: capture_sot_row.map_or(-1, |idx| idx as i32),
        eos_id,
        no_speech_id: desc.no_speech_id,
        ..RoarWhisperDecodeIn::default()
    };
    dec_in.prompt_tokens[..active_prompt.len()].copy_from_slice(active_prompt);

    let mut dec_out = RoarWhisperDecodeOut::default();
    let out_bytes = unsafe {
        std::slice::from_raw_parts_mut(raw_logits_buf.as_mut_ptr().cast::<u8>(), vocab_size * 4)
    };
    transport.invoke(
        ROAR_DSP_METHOD_WHISPER_DECODE_CHUNK,
        &[as_bytes(&dec_in), as_bytes(desc)],
        &mut [as_bytes_mut(&mut dec_out), out_bytes],
    )?;
    if dec_out.status != 0 {
        return Err(RoarError::backend(format!(
            "whisper-dsp: sampled prefill failed with status {}",
            dec_out.status
        )));
    }
    if capture_sot_row.is_some() {
        res.sot_no_speech_prob = dec_out.sot_no_speech_prob;
    }
    if record_logits {
        res.logits_dump.push(raw_logits_buf[..vocab_size].to_vec());
    }

    suppress_tokens_inplace(&mut raw_logits_buf[..vocab_size], &hp.suppress_tokens);
    suppress_tokens_inplace(&mut raw_logits_buf[..vocab_size], &hp.begin_suppress_tokens);
    let mut next_id = sample_from_logits(
        &raw_logits_buf[..vocab_size],
        temperature,
        rng,
        sample_scratch,
    );
    let first_lp = logprob_of_token(&raw_logits_buf[..vocab_size], next_id as usize);
    res.sum_logprob += f64::from(first_lp);
    res.n_logprob_samples += 1;

    for (n_past, step) in (active_prompt.len()..).zip(0..max_new_tokens) {
        if next_id == eos_id {
            res.hit_eos = true;
            break;
        }
        if cancel.is_cancelled() {
            return Err(RoarError::cancelled());
        }
        res.gen_ids.push(next_id);
        if next_id >= 0 && next_id < eos_id && next_id < timestamp_begin {
            res.gen_text_ids.push(next_id);
        }
        if n_past + 1 > max_ctx {
            break;
        }

        let mut step_in = RoarWhisperDecodeIn {
            lane_kv_va,
            lane_kv_bytes,
            t_enc,
            n_past: n_past as u32,
            max_steps: 0,
            flags: ROAR_WDEC_FLAG_RETURN_LOGITS_ONLY,
            prompt_len: 1,
            sot_row_idx: -1,
            eos_id,
            no_speech_id: desc.no_speech_id,
            ..RoarWhisperDecodeIn::default()
        };
        step_in.prompt_tokens[0] = next_id;

        let mut step_out = RoarWhisperDecodeOut::default();
        let out_bytes = unsafe {
            std::slice::from_raw_parts_mut(raw_logits_buf.as_mut_ptr().cast::<u8>(), vocab_size * 4)
        };
        transport.invoke(
            ROAR_DSP_METHOD_WHISPER_DECODE_CHUNK,
            &[as_bytes(&step_in), as_bytes(desc)],
            &mut [as_bytes_mut(&mut step_out), out_bytes],
        )?;
        if step_out.status != 0 {
            return Err(RoarError::backend(format!(
                "whisper-dsp: sampled step failed with status {}",
                step_out.status
            )));
        }
        if record_logits && (step + 1) < MAX_OBSERVED_DECODE_STEPS {
            res.logits_dump.push(raw_logits_buf[..vocab_size].to_vec());
        }

        suppress_tokens_inplace(&mut raw_logits_buf[..vocab_size], &hp.suppress_tokens);
        let id = sample_from_logits(
            &raw_logits_buf[..vocab_size],
            temperature,
            rng,
            sample_scratch,
        );
        let lp = logprob_of_token(&raw_logits_buf[..vocab_size], id as usize);
        next_id = id;
        res.sum_logprob += f64::from(lp);
        res.n_logprob_samples += 1;
    }

    Ok(res)
}
