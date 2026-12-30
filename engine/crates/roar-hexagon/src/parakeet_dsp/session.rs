//! DSP Method 8 (`op_parakeet_encode`) invocation helper.

use std::time::Instant;

use roar_core::{LayerObserver, RoarError, RoarResult};
use roar_cpu::parakeet::weights::HParams;

use crate::cohere_dsp::session::ensure_slab;
use crate::fastrpc::{as_bytes, as_bytes_mut, copy_bytes_to_f32, DspSlab, DspTransport};
use crate::wire::{
    RoarParakeetEncodeIn, RoarParakeetEncodeOut, RoarParakeetModelDesc,
    ROAR_DSP_METHOD_PARAKEET_ENCODE, ROAR_ENC_FLAG_DUMP_LAYERS,
};

#[derive(Debug, Default)]
pub struct ParakeetDspEncodeResult {
    pub t_full: u32,
    pub t_valid: u32,
    pub stem_us: u32,
    pub enc_us: u32,
    pub hmx_used: u32,
}

/// Runs Method 8 (`op_parakeet_encode`) and copies `[t_valid, d_model]` encoder features into `enc_buf`.
#[allow(clippy::too_many_arguments)]
pub fn run_parakeet_dsp_encode(
    transport: &dyn DspTransport,
    desc: &RoarParakeetModelDesc,
    hp: &HParams,
    mel_data: &[f32],
    n_mel_frames: usize,
    n_samples: usize,
    mel_slab: &mut Option<Box<dyn DspSlab>>,
    enc_out_slab: &mut Option<Box<dyn DspSlab>>,
    dump_slab: &mut Option<Box<dyn DspSlab>>,
    enc_buf: &mut Vec<f32>,
    observer: Option<&mut (dyn LayerObserver + '_)>,
) -> RoarResult<(ParakeetDspEncodeResult, f64)> {
    let t0 = Instant::now();
    let d = hp.enc_d_model;
    let lens = hp.pre_encode_stage_lengths(n_samples, n_mel_frames);
    let t_full_est = HParams::subsampling_stage_out(HParams::subsampling_stage_out(
        HParams::subsampling_stage_out(n_mel_frames),
    ));
    let t_valid_est = if hp.kestrel_length_masking {
        lens[3].min(t_full_est)
    } else {
        t_full_est
    };
    if t_full_est == 0 || t_valid_est == 0 {
        return Err(RoarError::invalid_arg("parakeet: audio too short for encoder"));
    }

    let mel_nbytes = std::mem::size_of_val(mel_data);
    ensure_slab(transport, mel_slab, mel_nbytes.max(128))?;
    let mel_buf = mel_slab.as_mut().expect("ensured").as_mut_slice();
    unsafe {
        std::ptr::copy_nonoverlapping(
            mel_data.as_ptr().cast::<u8>(),
            mel_buf.as_mut_ptr(),
            mel_nbytes,
        );
    }

    let out_elems = t_valid_est.saturating_mul(d);
    let out_bytes = out_elems.saturating_mul(4);
    ensure_slab(transport, enc_out_slab, out_bytes.max(128))?;

    let mut enc_in = RoarParakeetEncodeIn {
        n_mel_frames: n_mel_frames as u32,
        stage_valid_len: [
            lens[0] as u32,
            lens[1] as u32,
            lens[2] as u32,
            lens[3] as u32,
        ],
        ..RoarParakeetEncodeIn::default()
    };
    enc_in.flags |= crate::fastrpc::read_enc_hmx_mode_flag();

    let want_dump = observer.is_some();
    if want_dump {
        let layer_floats = t_full_est
            .saturating_mul(d)
            .saturating_mul(1 + hp.enc_n_layers);
        let dump_bytes = layer_floats.saturating_add(out_elems).saturating_mul(4);
        ensure_slab(transport, dump_slab, dump_bytes.max(128))?;
        let ds = dump_slab.as_ref().expect("ensured");
        enc_in.dump_va = ds.dsp_va();
        enc_in.dump_cap_bytes = ds.len() as u64;
        enc_in.flags |= ROAR_ENC_FLAG_DUMP_LAYERS;
    }

    let mut enc_out = RoarParakeetEncodeOut::default();
    let mel_slice = &mel_slab.as_ref().expect("ensured").as_slice()[..mel_nbytes];
    let out_buf = &mut enc_out_slab.as_mut().expect("ensured").as_mut_slice()[..out_bytes];
    transport.invoke(
        ROAR_DSP_METHOD_PARAKEET_ENCODE,
        &[as_bytes(&enc_in), as_bytes(desc), mel_slice],
        &mut [as_bytes_mut(&mut enc_out), out_buf],
    )?;
    let encode_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if std::env::var("ROAR_HEXAGON_DEBUG").is_ok_and(|v| v == "1") {
        eprintln!(
            "roar-hexagon parakeet enc: t_full={} t_valid={} stem={:.1}ms enc={:.1}ms (qkv={:.1} attn={:.1} conv={:.1} ffn={:.1} norm={:.1} other={:.1}) hmx_used={} wall={:.1}ms",
            enc_out.t_full,
            enc_out.t_valid,
            enc_out.stem_us as f64 / 1000.0,
            enc_out.enc_us as f64 / 1000.0,
            enc_out.qkv_us as f64 / 1000.0,
            enc_out.attn_us as f64 / 1000.0,
            enc_out.conv_us as f64 / 1000.0,
            enc_out.ffn_us as f64 / 1000.0,
            enc_out.norm_us as f64 / 1000.0,
            enc_out.other_us as f64 / 1000.0,
            enc_out.hmx_used,
            encode_ms
        );
    }

    if enc_out.status != 0 {
        return Err(RoarError::backend(format!(
            "hexagon: op_parakeet_encode failed with status {}",
            enc_out.status
        )));
    }
    if enc_out.t_valid == 0 || enc_out.t_full == 0 {
        return Err(RoarError::backend(
            "hexagon: op_parakeet_encode returned zero frames",
        ));
    }

    let t_valid = enc_out.t_valid as usize;
    let t_full = enc_out.t_full as usize;
    let actual_elems = t_valid * d;
    let actual_bytes = actual_elems * 4;
    enc_buf.resize(actual_elems, 0.0);
    copy_bytes_to_f32(
        &enc_out_slab.as_ref().expect("ensured").as_slice()[..actual_bytes],
        &mut enc_buf[..actual_elems],
    );

    if let Some(obs) = observer
        && let Some(ds) = dump_slab.as_ref()
    {
        let layer_elems = t_full * d;
        let expected_bytes =
            (layer_elems * (1 + hp.enc_n_layers) + actual_elems) * std::mem::size_of::<f32>();
        if (enc_out.dump_written_bytes as usize) >= expected_bytes {
            let raw = ds.as_slice();
            let mut tmp = vec![0.0f32; layer_elems.max(actual_elems)];
            let mut off = 0usize;
            let nbytes = layer_elems * 4;

            copy_bytes_to_f32(&raw[off..off + nbytes], &mut tmp[..layer_elems]);
            obs.observe("encoder_stem", &[t_full, d], &tmp[..layer_elems]);
            off += nbytes;

            for il in 0..hp.enc_n_layers {
                copy_bytes_to_f32(&raw[off..off + nbytes], &mut tmp[..layer_elems]);
                obs.observe(
                    &format!("encoder_layer_{il}"),
                    &[t_full, d],
                    &tmp[..layer_elems],
                );
                off += nbytes;
            }

            copy_bytes_to_f32(&raw[off..off + actual_bytes], &mut tmp[..actual_elems]);
            obs.observe("encoder_out", &[t_valid, d], &tmp[..actual_elems]);
        }
    }

    Ok((
        ParakeetDspEncodeResult {
            t_full: enc_out.t_full,
            t_valid: enc_out.t_valid,
            stem_us: enc_out.stem_us,
            enc_us: enc_out.enc_us,
            hmx_used: enc_out.hmx_used,
        },
        encode_ms,
    ))
}
