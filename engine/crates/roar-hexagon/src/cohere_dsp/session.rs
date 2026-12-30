//! DSP-resident encode + chunked autoregressive decode session helpers for Cohere Transcribe 2.

use std::time::Instant;

use roar_core::cancel::CancelCheck;
use roar_core::text::{stop_on_loop, trim_loop};
use roar_core::{LayerObserver, RoarError, RoarResult};
use roar_cpu::cohere::weights::HParams;

use crate::fastrpc::{as_bytes, as_bytes_mut, copy_bytes_to_f32, DspSlab, DspTransport};
use crate::wire::{
    RoarCohereDecodeIn, RoarCohereDecodeOut, RoarCohereEncodeIn, RoarCohereEncodeOut,
    RoarCohereModelDesc, ROAR_DEC_FLAG_DUMP_LOGITS, ROAR_DEC_FLAG_FIRST_CHUNK,
    ROAR_DEC_FLAG_UPLOAD_BOOST, ROAR_DEC_FLAG_USE_BOOST, ROAR_DSP_MAX_DECODE_CHUNK,
    ROAR_DSP_MAX_PROMPT_LEN, ROAR_DSP_METHOD_COHERE_DECODE_CHUNK,
    ROAR_DSP_METHOD_COHERE_ENCODE, ROAR_ENC_FLAG_DUMP_LAYERS,
};

#[derive(Debug, Default)]
pub struct DspDecodeResult {
    pub tokens: Vec<i32>,
    pub hit_eos: bool,
    pub truncated: bool,
    pub repetition: bool,
}

#[derive(Debug, Default)]
pub struct DspEncodeResult {
    pub t_valid: u32,
    pub stem_us: u32,
    pub enc_us: u32,
    pub cross_kv_us: u32,
    pub hmx_used: u32,
}

/// Ensures `slot` holds a slab of at least `needed` bytes, allocating from `transport` only on growth.
pub fn ensure_slab(
    transport: &dyn DspTransport,
    slot: &mut Option<Box<dyn DspSlab>>,
    needed: usize,
) -> RoarResult<()> {
    let have = slot.as_ref().map_or(0, |s| s.len());
    if have >= needed {
        return Ok(());
    }
    let slab = transport.alloc_slab(needed)?;
    *slot = Some(slab);
    Ok(())
}

/// Runs Method 3 (`op_cohere_encode`): stem + Conformer encoder + `enc_dec_proj` + Cross-KV precompute.
#[allow(clippy::too_many_arguments)]
pub fn run_dsp_encode(
    transport: &dyn DspTransport,
    desc: &RoarCohereModelDesc,
    hp: &HParams,
    mel_data: &[f32],
    n_mel_frames: usize,
    n_mel_valid: usize,
    mel_slab: &mut Option<Box<dyn DspSlab>>,
    dump_slab: &mut Option<Box<dyn DspSlab>>,
    observer: Option<&mut (dyn LayerObserver + '_)>,
) -> RoarResult<(DspEncodeResult, f64)> {
    let t0 = Instant::now();
    let mel_nbytes = std::mem::size_of_val(mel_data);
    ensure_slab(transport, mel_slab, mel_nbytes)?;
    let mel_buf = mel_slab.as_mut().expect("ensured").as_mut_slice();
    unsafe {
        std::ptr::copy_nonoverlapping(mel_data.as_ptr().cast::<u8>(), mel_buf.as_mut_ptr(), mel_nbytes);
    }

    let mut enc_in = RoarCohereEncodeIn {
        n_mel_frames: n_mel_frames as u32,
        n_mel_valid: n_mel_valid as u32,
        ..RoarCohereEncodeIn::default()
    };
    enc_in.flags |= crate::fastrpc::read_enc_hmx_mode_flag();

    let want_dump = observer.is_some();
    if want_dump {
        let max_enc = desc.max_enc_frames as usize;
        let enc_floats = max_enc
            .saturating_mul(hp.enc_d_model)
            .saturating_mul(1 + hp.enc_n_layers);
        let out_floats = max_enc.saturating_mul(hp.dec_d_model);
        let dump_bytes = enc_floats.saturating_add(out_floats).saturating_mul(4);
        ensure_slab(transport, dump_slab, dump_bytes.max(128))?;
        let ds = dump_slab.as_ref().expect("ensured");
        enc_in.dump_va = ds.dsp_va();
        enc_in.dump_cap_bytes = ds.len() as u64;
        enc_in.flags |= ROAR_ENC_FLAG_DUMP_LAYERS;
    }

    let mut enc_out = RoarCohereEncodeOut::default();
    let mel_slice = &mel_slab.as_ref().expect("ensured").as_slice()[..mel_nbytes];
    transport.invoke(
        ROAR_DSP_METHOD_COHERE_ENCODE,
        &[as_bytes(&enc_in), as_bytes(desc), mel_slice],
        &mut [as_bytes_mut(&mut enc_out)],
    )?;
    let encode_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if std::env::var("ROAR_HEXAGON_DEBUG").is_ok_and(|v| v == "1") {
        eprintln!(
            "roar-hexagon enc: t_valid={} stem={:.1}ms enc={:.1}ms (qkv={:.1} attn={:.1} conv={:.1} ffn={:.1} norm={:.1} other={:.1}) cross_kv={:.1}ms hmx_used={} wall={:.1}ms",
            enc_out.t_valid,
            enc_out.stem_us as f64 / 1000.0,
            enc_out.enc_us as f64 / 1000.0,
            enc_out.qkv_us as f64 / 1000.0,
            enc_out.attn_us as f64 / 1000.0,
            enc_out.conv_us as f64 / 1000.0,
            enc_out.ffn_us as f64 / 1000.0,
            enc_out.norm_us as f64 / 1000.0,
            enc_out.other_us as f64 / 1000.0,
            enc_out.cross_kv_us as f64 / 1000.0,
            enc_out.hmx_used,
            encode_ms
        );
    }

    if enc_out.status != 0 {
        return Err(RoarError::backend(format!(
            "hexagon: op_cohere_encode failed with status {}",
            enc_out.status
        )));
    }
    if enc_out.t_valid == 0 {
        return Err(RoarError::backend("hexagon: op_cohere_encode returned t_valid=0"));
    }

    if let Some(obs) = observer
        && let Some(ds) = dump_slab.as_ref()
    {
        let t_valid = enc_out.t_valid as usize;
        let enc_layer_elems = t_valid * hp.enc_d_model;
        let enc_out_elems = t_valid * hp.dec_d_model;
        let expected_bytes =
            (enc_layer_elems * (1 + hp.enc_n_layers) + enc_out_elems) * std::mem::size_of::<f32>();
        if (enc_out.dump_written_bytes as usize) >= expected_bytes {
            let raw = ds.as_slice();
            let mut tmp = vec![0.0f32; enc_layer_elems.max(enc_out_elems)];
            let mut off = 0usize;

            let nbytes = enc_layer_elems * 4;
            copy_bytes_to_f32(&raw[off..off + nbytes], &mut tmp[..enc_layer_elems]);
            obs.observe("encoder_stem", &[t_valid, hp.enc_d_model], &tmp[..enc_layer_elems]);
            off += nbytes;

            for il in 0..hp.enc_n_layers {
                copy_bytes_to_f32(&raw[off..off + nbytes], &mut tmp[..enc_layer_elems]);
                obs.observe(
                    &format!("encoder_layer_{il}"),
                    &[t_valid, hp.enc_d_model],
                    &tmp[..enc_layer_elems],
                );
                off += nbytes;
            }

            let out_bytes = enc_out_elems * 4;
            copy_bytes_to_f32(&raw[off..off + out_bytes], &mut tmp[..enc_out_elems]);
            obs.observe("encoder_out", &[t_valid, hp.dec_d_model], &tmp[..enc_out_elems]);
        }
    }

    Ok((
        DspEncodeResult {
            t_valid: enc_out.t_valid,
            stem_us: enc_out.stem_us,
            enc_us: enc_out.enc_us,
            cross_kv_us: enc_out.cross_kv_us,
            hmx_used: enc_out.hmx_used,
        },
        encode_ms,
    ))
}

/// Runs Method 4 (`op_cohere_decode_chunk`) in chunks of `chunk_size` (`1..=16`) tokens,
/// checking cancellation before every RPC and matching `roar-cpu` stop/loop/EOS semantics 1:1.
#[allow(clippy::too_many_arguments)]
pub fn run_dsp_decode(
    transport: &dyn DspTransport,
    desc: &RoarCohereModelDesc,
    hp: &HParams,
    t_valid: u32,
    prompt: &[i32],
    boost_wire: Option<&[u8]>,
    chunk_size: usize,
    logits_slab: &mut Option<Box<dyn DspSlab>>,
    cancel: CancelCheck<'_>,
    mut observer: Option<&mut (dyn LayerObserver + '_)>,
) -> RoarResult<(DspDecodeResult, f64)> {
    let t0 = Instant::now();
    let max_ctx = hp.gen_max_length;
    if prompt.is_empty() || prompt.len() > ROAR_DSP_MAX_PROMPT_LEN || prompt.len() + 1 > max_ctx {
        return Err(RoarError::invalid_arg("hexagon: invalid prompt length"));
    }

    let k = chunk_size.clamp(1, ROAR_DSP_MAX_DECODE_CHUNK);
    let want_logits = observer.is_some();
    if want_logits {
        ensure_slab(transport, logits_slab, k * hp.vocab_size * 4)?;
    }
    let mut logits_tmp = if want_logits {
        vec![0.0f32; hp.vocab_size]
    } else {
        Vec::new()
    };

    let mut result = DspDecodeResult::default();
    let mut n_past = 0usize;
    let mut boost_state = 0u32;
    let mut step_base = 0usize;
    let mut first_chunk = true;

    loop {
        if cancel.is_cancelled() {
            return Err(RoarError::cancelled());
        }

        let mut dec_in = RoarCohereDecodeIn {
            t_valid,
            n_past: n_past as u32,
            boost_state,
            eos_id: hp.eos_id,
            max_ctx: max_ctx as u32,
            ..RoarCohereDecodeIn::default()
        };

        let avail = if first_chunk {
            dec_in.flags |= ROAR_DEC_FLAG_FIRST_CHUNK;
            dec_in.prompt_len = prompt.len() as u32;
            dec_in.prompt_tokens[..prompt.len()].copy_from_slice(prompt);
            max_ctx.saturating_sub(prompt.len()).max(1)
        } else {
            dec_in.prompt_len = 1;
            dec_in.prompt_tokens[0] = *result.tokens.last().expect("non-empty tokens");
            max_ctx.saturating_sub(n_past).max(1)
        };
        dec_in.max_steps = k.min(avail) as u32;

        if boost_wire.is_some() {
            dec_in.flags |= ROAR_DEC_FLAG_USE_BOOST;
            if first_chunk {
                dec_in.flags |= ROAR_DEC_FLAG_UPLOAD_BOOST;
            }
        }

        if want_logits && let Some(ls) = logits_slab.as_ref() {
            dec_in.logits_dump_va = ls.dsp_va();
            dec_in.logits_dump_cap = ls.len() as u64;
            dec_in.flags |= ROAR_DEC_FLAG_DUMP_LOGITS;
        }

        let mut dec_out = RoarCohereDecodeOut::default();
        let desc_bytes = as_bytes(desc);
        let in_bytes = as_bytes(&dec_in);
        if first_chunk && let Some(bw) = boost_wire {
            transport.invoke(
                ROAR_DSP_METHOD_COHERE_DECODE_CHUNK,
                &[in_bytes, desc_bytes, bw],
                &mut [as_bytes_mut(&mut dec_out)],
            )?;
        } else {
            transport.invoke(
                ROAR_DSP_METHOD_COHERE_DECODE_CHUNK,
                &[in_bytes, desc_bytes],
                &mut [as_bytes_mut(&mut dec_out)],
            )?;
        }

        if dec_out.status != 0 {
            return Err(RoarError::backend(format!(
                "hexagon: op_cohere_decode_chunk failed with status {}",
                dec_out.status
            )));
        }

        if let Some(obs) = observer.as_deref_mut()
            && let Some(ls) = logits_slab.as_ref()
        {
            let raw = ls.as_slice();
            let vocab_bytes = hp.vocab_size * 4;
            let n_steps = (dec_out.logits_written_steps as usize).min(k);
            for s in 0..n_steps {
                let off = s * vocab_bytes;
                if off + vocab_bytes <= raw.len() {
                    copy_bytes_to_f32(&raw[off..off + vocab_bytes], &mut logits_tmp);
                    obs.observe(
                        &format!("decoder_logits_step_{}", step_base + s),
                        &[hp.vocab_size],
                        &logits_tmp,
                    );
                }
            }
            step_base += n_steps;
        }

        let n_gen = (dec_out.n_generated as usize).min(ROAR_DSP_MAX_DECODE_CHUNK);
        let mut stopped = false;
        for &tok in &dec_out.tokens[..n_gen] {
            result.tokens.push(tok);
            if stop_on_loop(&mut result.tokens) {
                result.repetition = true;
                stopped = true;
                break;
            }
        }
        if stopped {
            break;
        }

        n_past = dec_out.new_n_past as usize;
        boost_state = dec_out.new_boost_state;
        first_chunk = false;

        if dec_out.eos_hit != 0 {
            result.hit_eos = true;
            break;
        }
        if n_past + 1 >= max_ctx {
            trim_loop(&mut result.tokens);
            result.truncated = true;
            break;
        }
        if n_gen == 0 {
            result.hit_eos = true;
            break;
        }
    }

    let decode_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((result, decode_ms))
}
