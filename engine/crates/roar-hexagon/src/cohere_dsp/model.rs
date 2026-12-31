//! `CohereDspModel`: 100% DSP-resident Cohere Transcribe 2 model implementing [`SpeechModel`].

use std::sync::Arc;
use std::time::Instant;

use roar_core::audio::{read_mel_config, Mel, MelFrontend};
use roar_core::gguf::GgufFile;
use roar_core::text::{build_for_vocabulary, Tokenizer};
use roar_core::{
    BackendKind, DetailCode, ModelCapabilities, RoarError, RoarResult, RunOptions, SpeechModel,
    Timings, TranscribeOutput,
};
use roar_cpu::cohere::weights::{read_hparams, HParams};
use roar_cpu::cohere::{is_cjk_dominant, strip_unicode_space};

use crate::fastrpc::{
    read_decode_chunk_env, read_hmx_flags_env, read_udma_mode_env, AcquireOpts, DspLeaseGuard,
    DspResourceLease, DspSlab, DspTransport,
};
use crate::pack::{
    compute_session_slab_bytes, max_encoder_frames_for_chunk, pack_cohere_weights,
    serialize_phrase_boost,
};
use crate::wire::{RoarCohereModelDesc, RoarDspInitIn};

use super::session::{run_dsp_decode, run_dsp_encode};

const PHRASE_BOOST_SCORE: f32 = 5.0;
const REQ_VTCM_BYTES: u32 = 8 * 1024 * 1024;
const REQ_DSP_THREADS: u32 = 4;

#[derive(Debug, Clone, Copy)]
struct ChunkSpan {
    start: usize,
    end: usize,
}

fn fits_single_pass(count: usize, hp: &HParams) -> bool {
    let dur_s = count as f64 / hp.fe_sample_rate as f64;
    let limit_s = (hp.chunk_max_audio_clip_s as f64 - hp.chunk_overlap_s as f64).max(0.0);
    dur_s <= limit_s
}

fn find_quietest_split(pcm: &[f32], start: usize, end: usize, window: usize) -> usize {
    let seg_len = end - start;
    if seg_len <= window {
        return (start + end) / 2;
    }
    let mut best_energy = f32::INFINITY;
    let mut best_idx = start;
    let upper = seg_len - window;
    let mut i = 0usize;
    while i < upper {
        let w = &pcm[start + i..start + i + window];
        let mut acc = 0.0f64;
        for &s in w {
            acc += f64::from(s * s);
        }
        let energy = ((acc / window as f64) as f32).sqrt();
        if energy < best_energy {
            best_energy = energy;
            best_idx = start + i;
        }
        i += window;
    }
    best_idx
}

fn split_chunks_energy(pcm: &[f32], hp: &HParams) -> Vec<ChunkSpan> {
    let count = pcm.len();
    let chunk_size = ((hp.chunk_max_audio_clip_s as f64 * hp.fe_sample_rate as f64).round_ties_even()
        as usize)
        .max(1);
    let overlap = ((hp.chunk_overlap_s as f64 * hp.fe_sample_rate as f64).round_ties_even()
        as usize)
        .max(1);
    let window = hp.chunk_energy_window.max(1);

    if count <= chunk_size {
        return vec![ChunkSpan {
            start: 0,
            end: count,
        }];
    }
    let mut out = Vec::new();
    let mut idx = 0usize;
    while idx < count {
        if idx + chunk_size >= count {
            out.push(ChunkSpan {
                start: idx,
                end: count,
            });
            break;
        }
        let search_start = if chunk_size > overlap {
            idx + chunk_size - overlap
        } else {
            idx
        };
        let search_end = (idx + chunk_size).min(count);
        let split = if search_end <= search_start {
            idx + chunk_size
        } else {
            find_quietest_split(pcm, search_start, search_end, window)
        };
        let split = split.max(idx + 1).min(count);
        out.push(ChunkSpan {
            start: idx,
            end: split,
        });
        idx = split;
    }
    out
}

/// 100% DSP-resident Cohere Transcribe 2 model backed by any [`DspTransport`].
///
/// **CRITICAL DROP ORDER:** All slab fields (`_weight_slabs`, `_session_slab`, `mel_slab`,
/// `dump_slab`, `logits_slab`) are intentionally declared **before** `transport` so Rust drops
/// and unmaps every slab while the FastRPC handle is still open.
pub struct CohereDspModel {
    hp: HParams,
    mel: MelFrontend,
    tokenizer: Tokenizer,
    mel_threads: usize,
    decode_chunk: usize,
    desc: RoarCohereModelDesc,
    mel_buf: Mel,
    pub(crate) lease: DspResourceLease,

    // Slabs MUST be declared before `transport` for strict unmap-before-close drop order!
    _weight_slabs: Vec<Box<dyn DspSlab>>,
    _session_slab: Box<dyn DspSlab>,
    mel_slab: Option<Box<dyn DspSlab>>,
    dump_slab: Option<Box<dyn DspSlab>>,
    logits_slab: Option<Box<dyn DspSlab>>,

    transport: Arc<dyn DspTransport>,
}

impl Drop for CohereDspModel {
    fn drop(&mut self) {
        self.lease.force_shutdown(&self.transport);
    }
}

impl CohereDspModel {
    pub fn load(
        gguf: GgufFile,
        transport: Arc<dyn DspTransport>,
        threads: usize,
    ) -> RoarResult<Self> {
        let hp = read_hparams(&gguf)?;
        let mel_cfg = read_mel_config(&gguf)?;
        let mel = MelFrontend::new(mel_cfg)?;
        let tokenizer = Tokenizer::from_meta(&gguf)?;
        if tokenizer.size() != hp.vocab_size {
            return Err(RoarError::bad_file("cohere: tokenizer size mismatch"));
        }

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
                    "roar-hexagon init: arch=v{} vtcm={} threads={} pwr_mask=0x{:x} udma_ok={} udma_rc={} hmx_ok={} hmx_step={} hmx_rc={}",
                    transport.dsp_arch(),
                    out.vtcm_bytes,
                    out.n_threads,
                    out.pwr_mask,
                    out.udma_ok,
                    out.udma_rc,
                    out.hmx_ok,
                    out.hmx_step,
                    out.hmx_rc
                ),
                None => eprintln!(
                    "roar-hexagon init: arch=v{} busy at load; keeping NPU untried for first job",
                    transport.dsp_arch()
                ),
            }
        }

        let packed = match pack_cohere_weights(&gguf, &hp, transport.as_ref()) {
            Ok(p) => p,
            Err(e) => {
                lease.force_shutdown(&transport);
                return Err(e);
            }
        };

        let max_enc_frames = max_encoder_frames_for_chunk(&hp);
        let session_bytes = compute_session_slab_bytes(&hp, max_enc_frames);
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
                "hexagon: session slab has null DSP VA",
            ));
        }

        let mut desc = packed.desc;
        desc.session_slab_va = session_va;
        desc.session_slab_bytes = session_slab.len() as u32;

        // Release GGUF mmap immediately after repacking to minimize host RSS.
        drop(gguf);

        Ok(Self {
            hp,
            mel,
            tokenizer,
            mel_threads: threads.clamp(1, 8),
            decode_chunk: read_decode_chunk_env(),
            desc,
            mel_buf: Mel::default(),
            lease,
            _weight_slabs: packed.slabs,
            _session_slab: session_slab,
            mel_slab: None,
            dump_slab: None,
            logits_slab: None,
            transport,
        })
    }

    pub fn is_dsp_active(&self) -> bool {
        self.lease.is_active()
    }

    pub fn build_prompt(&self, language: Option<&str>) -> RoarResult<Vec<i32>> {
        let mut prompt = self.hp.prompt_prefix_ids.clone();
        let mut style_id = -1i32;
        for (name, &id) in self
            .hp
            .prompt_styles
            .iter()
            .zip(self.hp.prompt_style_ids.iter())
        {
            if name == &self.hp.prompt_default_style {
                style_id = id;
            }
        }
        if style_id < 0 {
            return Err(RoarError::invalid_arg(
                "cohere: missing default prompt style",
            ));
        }
        prompt.push(style_id);

        match language.filter(|s| !s.is_empty()) {
            None => prompt.push(self.hp.prompt_auto_language_id),
            Some(lang) => {
                let mut lang_id = -1i32;
                for (name, &id) in self
                    .hp
                    .prompt_languages
                    .iter()
                    .zip(self.hp.prompt_language_ids.iter())
                {
                    if name == lang {
                        lang_id = id;
                    }
                }
                if lang_id < 0 {
                    return Err(RoarError::unsupported_language(format!(
                        "unsupported language '{lang}'"
                    )));
                }
                prompt.push(lang_id);
            }
        }

        if prompt.len() + 1 > self.hp.gen_max_length {
            return Err(RoarError::invalid_arg("cohere: prompt exceeds max length"));
        }
        Ok(prompt)
    }

    #[cfg(test)]
    pub(crate) fn from_parts_for_test(
        hp: HParams,
        mel: MelFrontend,
        tokenizer: Tokenizer,
        decode_chunk: usize,
        desc: RoarCohereModelDesc,
        weight_slabs: Vec<Box<dyn DspSlab>>,
        session_slab: Box<dyn DspSlab>,
        transport: Arc<dyn DspTransport>,
    ) -> Self {
        Self {
            hp,
            mel,
            tokenizer,
            mel_threads: 1,
            decode_chunk,
            desc,
            mel_buf: Mel::default(),
            lease: DspResourceLease::new(RoarDspInitIn::default(), false),
            _weight_slabs: weight_slabs,
            _session_slab: session_slab,
            mel_slab: None,
            dump_slab: None,
            logits_slab: None,
            transport,
        }
    }
}

impl SpeechModel for CohereDspModel {
    fn arch_name(&self) -> &str {
        "cohere_v2"
    }

    fn backend(&self) -> BackendKind {
        BackendKind::Hexagon
    }

    fn decoder_backend(&self) -> BackendKind {
        BackendKind::Hexagon
    }

    fn memory_bytes(&self) -> u64 {
        let w: u64 = self._weight_slabs.iter().map(|s| s.len() as u64).sum();
        w.saturating_add(self._session_slab.len() as u64)
    }

    fn capabilities(&self) -> ModelCapabilities {
        ModelCapabilities {
            supports_vocabulary: true,
            supports_prompt: false,
            supports_lang_detect: true,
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

        // Fail fast on unsupported language before touching DSP.
        let prompt = self.build_prompt(opts.language)?;

        let boost_wire = if opts.vocabulary.is_empty() {
            None
        } else {
            let boost = build_for_vocabulary(&self.tokenizer, opts.vocabulary, PHRASE_BOOST_SCORE);
            if boost.is_empty() {
                None
            } else {
                Some(serialize_phrase_boost(&boost, self.hp.eos_id)?)
            }
        };

        let single_pass = fits_single_pass(samples.len(), &self.hp);
        let spans = if single_pass {
            vec![ChunkSpan {
                start: 0,
                end: samples.len(),
            }]
        } else {
            split_chunks_energy(samples, &self.hp)
        };
        let min_samples = 2 * self.hp.fe_hop_length;

        let mut timings = Timings::default();
        let mut texts: Vec<String> = Vec::with_capacity(spans.len());
        let mut concat = String::new();
        let mut all_tokens: Vec<i32> = Vec::new();
        let mut any_truncated = false;
        let mut any_repetition = false;
        let mut _lease_guard: Option<DspLeaseGuard<'_>> = None;

        for (ci, sp) in spans.iter().enumerate() {
            if opts.cancel.is_cancelled() {
                return Err(RoarError::cancelled());
            }
            let chunk = &samples[sp.start..sp.end];
            if chunk.len() < min_samples {
                if !single_pass && ci > 0 {
                    continue;
                }
                return Err(RoarError::input("audio too short"));
            }

            let t_mel0 = Instant::now();
            self.mel
                .compute_into(chunk, self.mel_threads, &mut self.mel_buf)?;
            timings.mel_ms += t_mel0.elapsed().as_secs_f64() * 1000.0;

            let n_mel_valid = chunk.len() / self.hp.fe_hop_length;
            if self.mel_buf.n_mels != self.hp.n_mels || self.mel_buf.n_frames != n_mel_valid + 1 {
                return Err(RoarError::backend("cohere: unexpected mel shape"));
            }

            if let Some(obs) = opts.observer.as_deref_mut() {
                let mut valid_mel = Vec::with_capacity(self.hp.n_mels * n_mel_valid);
                for m in 0..self.hp.n_mels {
                    let row = &self.mel_buf.data
                        [m * self.mel_buf.n_frames..(m + 1) * self.mel_buf.n_frames];
                    valid_mel.extend_from_slice(&row[..n_mel_valid]);
                }
                obs.observe("mel", &[self.hp.n_mels, n_mel_valid], &valid_mel);
            }

            if _lease_guard.is_none() {
                let mut acq_opts = AcquireOpts {
                    npu_wait_ms: opts.npu_wait_ms,
                    cancel: opts.cancel,
                    yield_requested: opts.yield_requested,
                    on_waiting: opts.on_npu_waiting.as_deref_mut(),
                    per_job_rule8_handled: opts.per_job_rule8_handled,
                };
                match self
                    .lease
                    .acquire_guard_with_opts(&self.transport, &mut acq_opts)
                {
                    Ok((guard, meta)) => {
                        if let Some(stats) = opts.lease_stats.as_deref_mut() {
                            stats.hardware_wait_ms += meta.hardware_wait_ms;
                            stats.npu_dropped |= meta.npu_dropped;
                            stats.saw_contention |= meta.saw_contention;
                        }
                        _lease_guard = Some(guard);
                    }
                    Err((err, meta)) => {
                        if let Some(stats) = opts.lease_stats.as_deref_mut() {
                            stats.hardware_wait_ms += meta.hardware_wait_ms;
                            stats.npu_dropped |= meta.npu_dropped;
                            stats.saw_contention |= meta.saw_contention;
                            stats.all_tries_free_full_wait =
                                meta.all_tries_free_full_wait && !stats.saw_contention;
                        }
                        return Err(err);
                    }
                }
            }

            let (enc_res, enc_ms) = run_dsp_encode(
                self.transport.as_ref(),
                &self.desc,
                &self.hp,
                &self.mel_buf.data,
                self.mel_buf.n_frames,
                n_mel_valid,
                &mut self.mel_slab,
                &mut self.dump_slab,
                opts.observer.as_deref_mut(),
            )?;
            timings.encode_ms += enc_ms;

            if opts.cancel.is_cancelled() {
                return Err(RoarError::cancelled());
            }

            let (dec_res, dec_ms) = run_dsp_decode(
                self.transport.as_ref(),
                &self.desc,
                &self.hp,
                enc_res.t_valid,
                &prompt,
                boost_wire.as_deref(),
                self.decode_chunk,
                &mut self.logits_slab,
                opts.cancel,
                opts.observer.as_deref_mut(),
            )?;
            timings.decode_ms += dec_ms;

            if dec_res.truncated {
                any_truncated = true;
            }
            if dec_res.repetition {
                any_repetition = true;
            }

            all_tokens.extend_from_slice(&dec_res.tokens);
            let decoded = self.tokenizer.decode(&dec_res.tokens);
            let piece = strip_unicode_space(&decoded);
            if !piece.is_empty() {
                concat.push_str(piece);
                texts.push(piece.to_string());
            }
        }

        let no_space = match opts.language.filter(|s| !s.is_empty()) {
            None => is_cjk_dominant(&concat),
            Some(lang) => self.hp.no_space_languages.iter().any(|l| l == lang),
        };

        let mut text = String::new();
        for (i, piece) in texts.iter().enumerate() {
            if i != 0 && !no_space {
                text.push(' ');
            }
            text.push_str(piece);
        }

        let detail = if any_repetition {
            DetailCode::OutputRepetition
        } else if any_truncated {
            DetailCode::OutputTruncated
        } else {
            DetailCode::Ok
        };

        timings.total_ms = t_total0.elapsed().as_secs_f64() * 1000.0;

        Ok(TranscribeOutput {
            text,
            language: opts.language.filter(|s| !s.is_empty()).map(str::to_string),
            detail,
            timings,
            token_ids: all_tokens,
        })
    }
}
