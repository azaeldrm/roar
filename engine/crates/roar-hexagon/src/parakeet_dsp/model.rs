//! `ParakeetDspModel`: Hexagon DSP FastConformer encoder + pure-Rust CPU LSTM/TDT decoder.

use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Instant;

use roar_core::audio::{drop_padding_frame, read_mel_config, Mel, MelFrontend, MelPad};
use roar_core::gguf::GgufFile;
use roar_core::text::{build_for_vocabulary, PhraseBoost, Tokenizer};
use roar_core::{
    BackendKind, DetailCode, LeaseStats, ModelCapabilities, RoarError, RoarResult, RunOptions,
    SpeechModel, Timings, TranscribeOutput,
};
use roar_cpu::parakeet::decoder::decode_tdt_greedy;
use roar_cpu::parakeet::encoder::{run_vad_block, EncoderState};
use roar_cpu::parakeet::longform::{fits_one_segment, pause_segments, speech_regions, LongformParams};
use roar_cpu::parakeet::normalize_transcript_whitespace;
use roar_cpu::parakeet::weights::{read_hparams, HParams, ParakeetWeights};
use roar_cpu::pool::CpuPool;

use crate::fastrpc::{
    read_hmx_flags_env, read_udma_mode_env, AcquireOpts, DspLeaseGuard, DspResourceLease,
    DspSlab, DspTransport,
};
use crate::wire::{RoarDspInitIn, RoarParakeetModelDesc};

use super::pack::{
    compute_parakeet_session_slab_bytes, max_parakeet_enc_frames, pack_parakeet_weights,
};
use super::session::run_parakeet_dsp_encode;

const PHRASE_BOOST_SCORE: f32 = 3.0;
const REQ_VTCM_BYTES: u32 = 8 * 1024 * 1024;
const REQ_DSP_THREADS: u32 = 4;

fn is_lang_tag_piece(p: &str) -> bool {
    let b = p.as_bytes();
    if b.len() < 7 || b[0] != b'<' || b[b.len() - 1] != b'>' {
        return false;
    }
    let end = b.len() - 1;
    let mut i = 1usize;
    let lang0 = i;
    while i < end && b[i].is_ascii_lowercase() {
        i += 1;
    }
    let lang_len = i - lang0;
    if !(2..=3).contains(&lang_len) || i >= end || b[i] != b'-' {
        return false;
    }
    i += 1;
    let reg0 = i;
    while i < end && b[i].is_ascii_alphabetic() {
        i += 1;
    }
    let reg_len = i - reg0;
    (2..=4).contains(&reg_len) && i == end
}

fn is_strippable_special(tok: &Tokenizer, id: i32) -> bool {
    tok.is_special(id) || is_lang_tag_piece(tok.piece(id))
}

/// Parakeet TDT model with Hexagon DSP FastConformer encoder and pure-Rust CPU LSTM/TDT decoder.
///
/// **CRITICAL DROP ORDER:** All slab fields (`_weight_slabs`, `session_slab`, `mel_slab`,
/// `enc_out_slab`, `dump_slab`) are declared **before** `transport` so Rust drops and unmaps
/// every slab while the FastRPC handle is still open.
pub struct ParakeetDspModel {
    gguf: Option<GgufFile>,
    hp: HParams,
    mel: MelFrontend,
    tokenizer: Tokenizer,
    pool: CpuPool,
    cpu_weights: ParakeetWeights,
    desc: RoarParakeetModelDesc,
    mel_buf: Mel,
    enc_buf: Vec<f32>,
    enc_state: EncoderState,
    pub(crate) lease: DspResourceLease,

    // Slabs MUST be declared before `transport` for strict unmap-before-close drop order!
    _weight_slabs: Vec<Box<dyn DspSlab>>,
    session_slab: Box<dyn DspSlab>,
    mel_slab: Option<Box<dyn DspSlab>>,
    enc_out_slab: Option<Box<dyn DspSlab>>,
    dump_slab: Option<Box<dyn DspSlab>>,

    transport: Arc<dyn DspTransport>,
}

impl Drop for ParakeetDspModel {
    fn drop(&mut self) {
        self.lease.force_shutdown(&self.transport);
    }
}

impl ParakeetDspModel {
    pub fn load(
        gguf: GgufFile,
        transport: Arc<dyn DspTransport>,
        threads: usize,
    ) -> RoarResult<Self> {
        let hp = read_hparams(&gguf)?;
        let mut mel_cfg = read_mel_config(&gguf)?;
        mel_cfg.pad = MelPad::Zero;
        let mel = MelFrontend::new(mel_cfg)?;
        let tokenizer = Tokenizer::from_meta(&gguf)?;
        let cpu_weights = ParakeetWeights::load(&gguf, &hp)?;
        let pool = CpuPool::new(threads);

        let init_req = RoarDspInitIn {
            req_threads: REQ_DSP_THREADS,
            req_vtcm_bytes: REQ_VTCM_BYTES,
            udma_mode: read_udma_mode_env(),
            hmx_flags: read_hmx_flags_env(),
            reserved: [0; 4],
        };
        let lease = DspResourceLease::new(init_req, false);
        let _probe = lease.probe_with_watchdog(&transport)?;
        let init_out = lease.validate_at_load(&transport)?;
        if std::env::var("ROAR_HEXAGON_DEBUG").is_ok_and(|v| v == "1") {
            match init_out {
                Some(out) => eprintln!(
                    "roar-hexagon parakeet init: arch=v{} vtcm={} threads={} udma_ok={} hmx_ok={}",
                    transport.dsp_arch(),
                    out.vtcm_bytes,
                    out.n_threads,
                    out.udma_ok,
                    out.hmx_ok,
                ),
                None => eprintln!(
                    "roar-hexagon parakeet init: arch=v{} busy at load; keeping NPU untried for first job",
                    transport.dsp_arch()
                ),
            }
        }

        let packed = match pack_parakeet_weights(&gguf, &hp, transport.as_ref()) {
            Ok(p) => p,
            Err(e) => {
                lease.force_shutdown(&transport);
                return Err(e);
            }
        };

        let max_enc_frames = max_parakeet_enc_frames(&hp);
        let max_mel_frames = max_enc_frames * 8 + 16;
        let session_bytes = compute_parakeet_session_slab_bytes(&hp, max_enc_frames, max_mel_frames);
        let session_slab = match transport.alloc_slab(session_bytes) {
            Ok(s) => s,
            Err(e) => {
                lease.force_shutdown(&transport);
                drop(packed);
                return Err(e);
            }
        };
        let session_va = session_slab.dsp_va();
        if session_va == 0 {
            lease.force_shutdown(&transport);
            drop(session_slab);
            drop(packed);
            return Err(RoarError::backend(
                "parakeet hexagon: session slab has null DSP VA",
            ));
        }

        let mut desc = packed.desc;
        desc.session_slab_va = session_va;
        desc.session_slab_bytes = session_slab.len() as u32;

        // Keep GGUF mmap only when the model has a VAD head (needed by long-form `run_vad_block`).
        let gguf = if hp.has_vad_head { Some(gguf) } else { None };

        Ok(Self {
            gguf,
            hp,
            mel,
            tokenizer,
            pool,
            cpu_weights,
            desc,
            mel_buf: Mel::default(),
            enc_buf: Vec::new(),
            enc_state: EncoderState::default(),
            lease,
            _weight_slabs: packed.slabs,
            session_slab,
            mel_slab: None,
            enc_out_slab: None,
            dump_slab: None,
            transport,
        })
    }

    pub fn is_dsp_active(&self) -> bool {
        self.lease.is_active()
    }

    fn validate_language(&self, language: Option<&str>) -> RoarResult<()> {
        let Some(lang) = language.filter(|s| !s.is_empty()) else {
            return Ok(());
        };
        if !self.hp.languages.is_empty() && !self.hp.languages.iter().any(|l| l == lang) {
            return Err(RoarError::unsupported_language(format!(
                "unsupported language '{lang}'"
            )));
        }
        Ok(())
    }

    fn ensure_session_capacity_raw(
        transport: &dyn DspTransport,
        hp: &HParams,
        desc: &mut RoarParakeetModelDesc,
        session_slab: &mut Box<dyn DspSlab>,
        n_mel_frames: usize,
    ) -> RoarResult<()> {
        let t_full = HParams::subsampling_stage_out(HParams::subsampling_stage_out(
            HParams::subsampling_stage_out(n_mel_frames),
        ));
        if t_full <= desc.max_enc_frames as usize {
            return Ok(());
        }
        let new_max_enc = (t_full + 31) & !31;
        let new_bytes =
            compute_parakeet_session_slab_bytes(hp, new_max_enc, n_mel_frames + 16);
        let new_slab = transport.alloc_slab(new_bytes)?;
        let new_va = new_slab.dsp_va();
        if new_va == 0 {
            return Err(RoarError::backend(
                "parakeet hexagon: resized session slab has null DSP VA",
            ));
        }
        desc.max_enc_frames = new_max_enc as u32;
        desc.session_slab_va = new_va;
        desc.session_slab_bytes = new_slab.len() as u32;
        *session_slab = new_slab;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_one_shot_with_lease<'a>(
        transport: &'a Arc<dyn DspTransport>,
        lease: &'a DspResourceLease,
        lease_guard: &mut Option<DspLeaseGuard<'a>>,
        hp: &HParams,
        mel: &MelFrontend,
        tokenizer: &Tokenizer,
        pool: &CpuPool,
        cpu_weights: &ParakeetWeights,
        desc: &mut RoarParakeetModelDesc,
        mel_buf: &mut Mel,
        enc_buf: &mut Vec<f32>,
        session_slab: &mut Box<dyn DspSlab>,
        mel_slab: &mut Option<Box<dyn DspSlab>>,
        enc_out_slab: &mut Option<Box<dyn DspSlab>>,
        dump_slab: &mut Option<Box<dyn DspSlab>>,
        samples: &[f32],
        boost: Option<&PhraseBoost>,
        opts: &mut RunOptions<'_>,
        timings: &mut Timings,
    ) -> RoarResult<(String, Vec<i32>)> {
        let t_mel0 = Instant::now();
        mel.compute_into(samples, pool.num_threads(), mel_buf)?;
        timings.mel_ms += t_mel0.elapsed().as_secs_f64() * 1000.0;

        if !hp.kestrel_length_masking {
            drop_padding_frame(mel_buf, samples.len(), hp.fe_hop_length);
        }
        let n_mels = mel_buf.n_mels;
        let n_frames = mel_buf.n_frames;

        if let Some(obs) = opts.observer.as_deref_mut() {
            obs.observe("mel", &[n_mels, n_frames], &mel_buf.data);
        }

        Self::ensure_session_capacity_raw(transport.as_ref(), hp, desc, session_slab, n_frames)?;

        if lease_guard.is_none() {
            let yield_flag: Option<&AtomicBool> = opts.yield_requested;
            let mut acq_opts = AcquireOpts {
                npu_wait_ms: opts.npu_wait_ms,
                cancel: opts.cancel,
                yield_requested: yield_flag,
                on_waiting: opts.on_npu_waiting.as_deref_mut(),
                per_job_rule8_handled: opts.per_job_rule8_handled,
            };
            match lease.acquire_guard_with_opts(transport, &mut acq_opts) {
                Ok((guard, meta)) => {
                    if let Some(stats) = opts.lease_stats.as_deref_mut() {
                        stats.hardware_wait_ms += meta.hardware_wait_ms;
                        stats.npu_dropped |= meta.npu_dropped;
                        stats.saw_contention |= meta.saw_contention;
                    }
                    *lease_guard = Some(guard);
                }
                Err((err, meta)) => {
                    if let Some(stats) = opts.lease_stats.as_deref_mut() {
                        let s: &mut LeaseStats = stats;
                        s.hardware_wait_ms += meta.hardware_wait_ms;
                        s.npu_dropped |= meta.npu_dropped;
                        s.saw_contention |= meta.saw_contention;
                        s.all_tries_free_full_wait =
                            meta.all_tries_free_full_wait && !s.saw_contention;
                    }
                    return Err(err);
                }
            }
        }

        let (enc_res, enc_ms) = run_parakeet_dsp_encode(
            transport.as_ref(),
            desc,
            hp,
            &mel_buf.data,
            n_frames,
            samples.len(),
            mel_slab,
            enc_out_slab,
            dump_slab,
            enc_buf,
            opts.observer.as_deref_mut(),
        )?;
        timings.encode_ms += enc_ms;

        if opts.cancel.is_cancelled() {
            return Err(RoarError::cancelled());
        }

        let t_valid = enc_res.t_valid as usize;
        let t_dec0 = Instant::now();
        let raw_tokens = decode_tdt_greedy(
            pool,
            hp,
            &cpu_weights.predictor,
            &cpu_weights.joint,
            &enc_buf[..t_valid * hp.enc_d_model],
            t_valid,
            boost,
            opts.cancel,
            opts.observer.as_deref_mut(),
        )?;
        timings.decode_ms += t_dec0.elapsed().as_secs_f64() * 1000.0;

        let filtered: Vec<i32> = raw_tokens
            .iter()
            .map(|t| t.id)
            .filter(|&id| !is_strippable_special(tokenizer, id))
            .collect();
        let text = if filtered.is_empty() {
            String::new()
        } else {
            normalize_transcript_whitespace(&tokenizer.decode(&filtered))
        };
        Ok((text, filtered))
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts_for_test(
        hp: HParams,
        mel: MelFrontend,
        tokenizer: Tokenizer,
        cpu_weights: ParakeetWeights,
        desc: RoarParakeetModelDesc,
        weight_slabs: Vec<Box<dyn DspSlab>>,
        session_slab: Box<dyn DspSlab>,
        transport: Arc<dyn DspTransport>,
    ) -> Self {
        Self {
            gguf: None,
            hp,
            mel,
            tokenizer,
            pool: CpuPool::new(1),
            cpu_weights,
            desc,
            mel_buf: Mel::default(),
            enc_buf: Vec::new(),
            enc_state: EncoderState::default(),
            lease: DspResourceLease::new(RoarDspInitIn::default(), false),
            _weight_slabs: weight_slabs,
            session_slab,
            mel_slab: None,
            enc_out_slab: None,
            dump_slab: None,
            transport,
        }
    }
}

impl SpeechModel for ParakeetDspModel {
    fn arch_name(&self) -> &str {
        "parakeet"
    }

    fn backend(&self) -> BackendKind {
        BackendKind::Hexagon
    }

    fn decoder_backend(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn memory_bytes(&self) -> u64 {
        let w: u64 = self._weight_slabs.iter().map(|s| s.len() as u64).sum();
        w.saturating_add(self.session_slab.len() as u64)
    }

    fn capabilities(&self) -> ModelCapabilities {
        ModelCapabilities {
            supports_vocabulary: true,
            supports_prompt: false,
            supports_lang_detect: self.hp.supports_lang_detect,
            is_whisper: false,
        }
    }

    fn transcribe(
        &mut self,
        samples: &[f32],
        opts: &mut RunOptions<'_>,
    ) -> RoarResult<TranscribeOutput> {
        let t_total0 = Instant::now();
        if samples.is_empty() {
            return Err(RoarError::input("empty audio"));
        }
        if opts.cancel.is_cancelled() {
            return Err(RoarError::cancelled());
        }
        self.validate_language(opts.language)?;

        let boost = if opts.vocabulary.is_empty() {
            None
        } else {
            let b = build_for_vocabulary(&self.tokenizer, opts.vocabulary, PHRASE_BOOST_SCORE);
            if b.is_empty() { None } else { Some(b) }
        };

        let mut timings = Timings::default();
        let mut _lease_guard: Option<DspLeaseGuard<'_>> = None;
        let lp = LongformParams::from_hparams(&self.hp);
        let needs_longform = self.hp.has_vad_head && !fits_one_segment(samples.len(), &lp);

        let (text, all_tokens) = if needs_longform {
            let t_vad0 = Instant::now();
            let rate = lp.sample_rate as f64;
            let gguf = self
                .gguf
                .as_ref()
                .ok_or_else(|| RoarError::backend("parakeet hexagon: missing GGUF for VAD"))?;
            let segments = pause_segments(samples.len(), &lp, |start, len| {
                let dur = len as f64 / rate;
                if len < lp.min_feature_samples {
                    return Ok(vec![(0.0, dur)]);
                }
                if opts.cancel.is_cancelled() {
                    return Err(RoarError::cancelled());
                }
                let block = &samples[start..start + len];
                self.mel
                    .compute_into(block, self.pool.num_threads(), &mut self.mel_buf)?;
                let probs = run_vad_block(
                    gguf,
                    &self.pool,
                    &self.hp,
                    &self.cpu_weights,
                    &self.mel_buf.data,
                    self.mel_buf.n_frames,
                    len,
                    &mut self.enc_state,
                )?;
                Ok(speech_regions(&probs, &lp)
                    .into_iter()
                    .map(|(s, e)| (s, e.min(dur)))
                    .collect())
            })?;
            timings.encode_ms += t_vad0.elapsed().as_secs_f64() * 1000.0;

            let mut texts = Vec::new();
            let mut toks = Vec::new();
            for seg in segments {
                if opts.cancel.is_cancelled() {
                    return Err(RoarError::cancelled());
                }
                let chunk = &samples[seg.start..seg.start + seg.n_samples];
                let (t, ids) = Self::run_one_shot_with_lease(
                    &self.transport,
                    &self.lease,
                    &mut _lease_guard,
                    &self.hp,
                    &self.mel,
                    &self.tokenizer,
                    &self.pool,
                    &self.cpu_weights,
                    &mut self.desc,
                    &mut self.mel_buf,
                    &mut self.enc_buf,
                    &mut self.session_slab,
                    &mut self.mel_slab,
                    &mut self.enc_out_slab,
                    &mut self.dump_slab,
                    chunk,
                    boost.as_ref(),
                    opts,
                    &mut timings,
                )?;
                if !t.is_empty() {
                    texts.push(t);
                }
                toks.extend_from_slice(&ids);
            }
            (texts.join(" "), toks)
        } else {
            Self::run_one_shot_with_lease(
                &self.transport,
                &self.lease,
                &mut _lease_guard,
                &self.hp,
                &self.mel,
                &self.tokenizer,
                &self.pool,
                &self.cpu_weights,
                &mut self.desc,
                &mut self.mel_buf,
                &mut self.enc_buf,
                &mut self.session_slab,
                &mut self.mel_slab,
                &mut self.enc_out_slab,
                &mut self.dump_slab,
                samples,
                boost.as_ref(),
                opts,
                &mut timings,
            )?
        };

        timings.total_ms = t_total0.elapsed().as_secs_f64() * 1000.0;
        Ok(TranscribeOutput {
            text,
            language: opts.language.filter(|s| !s.is_empty()).map(str::to_string),
            detail: DetailCode::Ok,
            timings,
            token_ids: all_tokens,
        })
    }
}
