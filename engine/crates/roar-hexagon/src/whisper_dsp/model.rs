//! `WhisperDspModel`: 100% DSP-resident OpenAI Whisper engine (`whisperSmall` & `whisper` Turbo)
//! implementing [`SpeechModel`] with ZERO Vulkan dependency.

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use roar_core::audio::{read_mel_config, Mel, MelFrontend};
use roar_core::gguf::GgufFile;
use roar_core::text::Tokenizer;
use roar_core::{
    BackendKind, DetailCode, ModelCapabilities, RoarError, RoarResult, RunOptions, SpeechModel,
    Timings, TranscribeOutput,
};
use roar_cpu::whisper::fallback::{
    build_fallback_tiers, compute_compression_ratio_hf, is_better_candidate, FallbackConfig,
    Mt19937,
};
use roar_cpu::whisper::weights::{load_lang_table, read_hparams, WhisperHParams};

use crate::fastrpc::{
    read_decode_chunk_env, read_hmx_flags_env, read_udma_mode_env, DspSlab, DspTransport,
};
use crate::wire::{
    RoarDspInitIn, RoarWhisperModelDesc, ROAR_DSP_MAX_WHISPER_BEGIN_SUPPRESS,
    ROAR_DSP_MAX_WHISPER_SUPPRESS,
};

use super::pack::{compute_whisper_session_slab_bytes, pack_whisper_weights};
use super::session::{
    run_whisper_decode_tier_greedy, run_whisper_decode_tier_sampled, run_whisper_detect_language,
    run_whisper_encode,
};

const REQ_VTCM_BYTES: u32 = 8 * 1024 * 1024;
const REQ_DSP_THREADS: u32 = 4;

fn trim_ascii_ws(s: &str) -> &str {
    s.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\n' | '\r'))
}

fn default_seed() -> u32 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos() ^ (d.as_secs() as u32))
        .unwrap_or(0x9E37_79B9);
    if nanos == 0 { 1 } else { nanos }
}

/// 100% DSP-resident OpenAI Whisper model backed by any [`DspTransport`].
///
/// **CRITICAL DROP ORDER:** All slab fields (`_weight_slabs`, `_session_slab`, `mel_slab`,
/// `dump_slab`, `logits_slab`) are declared **before** `transport` so every slab is unmapped
/// while the FastRPC handle is still open.
pub struct WhisperDspModel {
    hp: WhisperHParams,
    mel: MelFrontend,
    tokenizer: Tokenizer,
    mel_threads: usize,
    decode_chunk: usize,
    lang_codes: Vec<String>,
    lang_token_ids: Vec<i32>,
    is_multilingual: bool,
    eos_id: i32,
    fallback_cfg: FallbackConfig,
    desc: RoarWhisperModelDesc,

    mel_buf: Mel,
    chunk_mel: Vec<f32>,
    pcm_pad: Vec<f32>,
    raw_logits_buf: Vec<f32>,
    sample_scratch: Vec<f64>,

    // Slabs MUST be declared before `transport` for strict unmap-before-close drop order!
    _weight_slabs: Vec<Box<dyn DspSlab>>,
    _session_slab: Box<dyn DspSlab>,
    mel_slab: Option<Box<dyn DspSlab>>,
    dump_slab: Option<Box<dyn DspSlab>>,
    logits_slab: Option<Box<dyn DspSlab>>,

    transport: Box<dyn DspTransport>,
}

impl Drop for WhisperDspModel {
    fn drop(&mut self) {
        self.transport.shutdown_dsp();
    }
}

impl WhisperDspModel {
    pub fn load(
        gguf: GgufFile,
        transport: Box<dyn DspTransport>,
        threads: usize,
    ) -> RoarResult<Self> {
        let hp = read_hparams(&gguf)?;
        if hp.suppress_tokens.len() > ROAR_DSP_MAX_WHISPER_SUPPRESS {
            return Err(RoarError::bad_file(format!(
                "whisper-dsp: suppress_tokens len {} exceeds {}",
                hp.suppress_tokens.len(),
                ROAR_DSP_MAX_WHISPER_SUPPRESS
            )));
        }
        if hp.begin_suppress_tokens.len() > ROAR_DSP_MAX_WHISPER_BEGIN_SUPPRESS {
            return Err(RoarError::bad_file(format!(
                "whisper-dsp: begin_suppress_tokens len {} exceeds {}",
                hp.begin_suppress_tokens.len(),
                ROAR_DSP_MAX_WHISPER_BEGIN_SUPPRESS
            )));
        }

        let mel_cfg = read_mel_config(&gguf)?;
        let mel = MelFrontend::new(mel_cfg)?;
        let tokenizer = Tokenizer::from_meta(&gguf)?;
        let is_multilingual = hp.cap_lang_detect;
        let (lang_codes, lang_token_ids) = load_lang_table(&gguf, &tokenizer, is_multilingual)?;
        let eos_id = tokenizer.eos().unwrap_or(50257);

        let _probe = transport.probe()?;
        let init_req = RoarDspInitIn {
            req_threads: REQ_DSP_THREADS,
            req_vtcm_bytes: REQ_VTCM_BYTES,
            udma_mode: read_udma_mode_env(),
            hmx_flags: read_hmx_flags_env(),
            reserved: [0; 4],
        };
        let init_out = transport.init_dsp(&init_req)?;
        if std::env::var("ROAR_HEXAGON_DEBUG").is_ok_and(|v| v == "1") {
            eprintln!(
                "roar-hexagon whisper init: arch=v{} vtcm={} threads={} udma_ok={} hmx_ok={} hmx_rc={}",
                transport.dsp_arch(),
                init_out.vtcm_bytes,
                init_out.n_threads,
                init_out.udma_ok,
                init_out.hmx_ok,
                init_out.hmx_rc
            );
        }

        let packed = match pack_whisper_weights(&gguf, &hp, eos_id, transport.as_ref()) {
            Ok(p) => p,
            Err(e) => {
                transport.shutdown_dsp();
                return Err(e);
            }
        };

        let session_bytes = compute_whisper_session_slab_bytes(&hp);
        let session_slab = match transport.alloc_slab(session_bytes) {
            Ok(s) => s,
            Err(e) => {
                drop(packed);
                transport.shutdown_dsp();
                return Err(e);
            }
        };
        let session_va = session_slab.dsp_va();
        if session_va == 0 {
            drop(session_slab);
            drop(packed);
            transport.shutdown_dsp();
            return Err(RoarError::backend(
                "whisper-dsp: session slab has null DSP VA",
            ));
        }

        let mut desc = packed.desc;
        desc.session_slab_va = session_va;
        desc.session_slab_bytes = session_slab.len() as u32;

        // Release GGUF mmap immediately after repacking to minimize host RSS.
        drop(gguf);

        let vocab_size = hp.dec_vocab_size;
        Ok(Self {
            hp,
            mel,
            tokenizer,
            mel_threads: threads.clamp(1, 8),
            decode_chunk: read_decode_chunk_env(),
            lang_codes,
            lang_token_ids,
            is_multilingual,
            eos_id,
            fallback_cfg: FallbackConfig::default(),
            desc,
            mel_buf: Mel::default(),
            chunk_mel: Vec::new(),
            pcm_pad: Vec::new(),
            raw_logits_buf: vec![0.0f32; vocab_size],
            sample_scratch: Vec::new(),
            _weight_slabs: packed.slabs,
            _session_slab: session_slab,
            mel_slab: None,
            dump_slab: None,
            logits_slab: None,
            transport,
        })
    }

    pub fn set_fallback_config(&mut self, cfg: FallbackConfig) {
        self.fallback_cfg = cfg;
    }

    pub fn lookup_language_token(&self, code: &str) -> Option<i32> {
        for (c, &id) in self.lang_codes.iter().zip(self.lang_token_ids.iter()) {
            if c == code {
                return Some(id);
            }
        }
        None
    }

    pub fn supported_languages(&self) -> &[String] {
        &self.lang_codes
    }

    fn resolve_explicit_language(&self, lang: &str) -> RoarResult<i32> {
        if !self.is_multilingual {
            if lang != "en" {
                return Err(RoarError::unsupported_language(format!(
                    "language '{lang}' is not supported by this non-multilingual model"
                )));
            }
            return Ok(-1);
        }
        self.lookup_language_token(lang).ok_or_else(|| {
            RoarError::unsupported_language(format!("unsupported language '{lang}'"))
        })
    }

    fn encode_prompt_tokens(&self, prompt: Option<&str>) -> RoarResult<Vec<i32>> {
        let Some(raw) = prompt else {
            return Ok(Vec::new());
        };
        let stripped = trim_ascii_ws(raw);
        if stripped.is_empty() {
            return Ok(Vec::new());
        }
        let text = format!(" {stripped}");

        let bytes = text.as_bytes();
        let mut i = 0usize;
        while i + 1 < bytes.len() {
            if bytes[i] == b'<'
                && bytes[i + 1] == b'|'
                && let Some(rel_end) = text[i + 2..].find("|>")
            {
                let close = i + 2 + rel_end + 2;
                let piece = &text[i..close];
                if let Some(id) = self.tokenizer.find(piece)
                    && id >= self.eos_id
                {
                    return Err(RoarError::invalid_arg(format!(
                        "whisper-dsp: prompt contains disallowed special token '{piece}'"
                    )));
                }
                i = close;
                continue;
            }
            i += 1;
        }

        let ids = self.tokenizer.encode(&text);
        if ids.iter().any(|&id| id >= self.eos_id) {
            return Err(RoarError::invalid_arg(
                "whisper-dsp: prompt encodes to special token id",
            ));
        }

        let cap = self.fallback_cfg.max_prev_context_tokens;
        let keep = ids.len().min(cap);
        Ok(ids[ids.len() - keep..].to_vec())
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts_for_test(
        hp: WhisperHParams,
        mel: MelFrontend,
        tokenizer: Tokenizer,
        lang_codes: Vec<String>,
        lang_token_ids: Vec<i32>,
        eos_id: i32,
        decode_chunk: usize,
        desc: RoarWhisperModelDesc,
        weight_slabs: Vec<Box<dyn DspSlab>>,
        session_slab: Box<dyn DspSlab>,
        transport: Box<dyn DspTransport>,
    ) -> Self {
        let vocab_size = hp.dec_vocab_size;
        Self {
            is_multilingual: hp.cap_lang_detect,
            hp,
            mel,
            tokenizer,
            mel_threads: 1,
            decode_chunk,
            lang_codes,
            lang_token_ids,
            eos_id,
            fallback_cfg: FallbackConfig::default(),
            desc,
            mel_buf: Mel::default(),
            chunk_mel: Vec::new(),
            pcm_pad: Vec::new(),
            raw_logits_buf: vec![0.0f32; vocab_size],
            sample_scratch: Vec::new(),
            _weight_slabs: weight_slabs,
            _session_slab: session_slab,
            mel_slab: None,
            dump_slab: None,
            logits_slab: None,
            transport,
        }
    }
}

impl SpeechModel for WhisperDspModel {
    fn arch_name(&self) -> &str {
        "whisper"
    }

    fn backend(&self) -> BackendKind {
        BackendKind::Hexagon
    }

    fn decoder_backend(&self) -> BackendKind {
        BackendKind::Hexagon
    }

    fn capabilities(&self) -> ModelCapabilities {
        ModelCapabilities {
            supports_vocabulary: false,
            supports_prompt: true,
            supports_lang_detect: true,
            is_whisper: true,
        }
    }

    fn transcribe(
        &mut self,
        samples: &[f32],
        opts: &mut RunOptions<'_>,
    ) -> RoarResult<TranscribeOutput> {
        let t_total0 = Instant::now();
        if samples.is_empty() {
            return Err(RoarError::invalid_arg("empty audio"));
        }
        if opts.cancel.is_cancelled() {
            return Err(RoarError::cancelled());
        }

        // Fail fast on unsupported language before touching DSP.
        let explicit_lang = opts.language.filter(|s| !s.is_empty());
        let mut lang_token: i32 = match explicit_lang {
            Some(lang) => self.resolve_explicit_language(lang)?,
            None => -1,
        };
        let mut resolved_lang: Option<String> = explicit_lang.map(str::to_string);

        // Encode initial prompt (HF " " + strip(prompt)).
        let prompt_text_ids = self.encode_prompt_tokens(opts.prompt)?;
        let prev_sot_id = if self.hp.prev_sot_token_id >= 0 {
            self.hp.prev_sot_token_id
        } else {
            self.tokenizer.find("<|startofprev|>").unwrap_or(-1)
        };
        let mut prev_tokens: Vec<i32> = Vec::new();
        if !prompt_text_ids.is_empty() && prev_sot_id >= 0 {
            prev_tokens.push(prev_sot_id);
            prev_tokens.extend_from_slice(&prompt_text_ids);
        }

        let n_mels = self.hp.enc_num_mel_bins;
        let frames_per_chunk = self.hp.fe_nb_max_frames;
        let samples_per_chunk = self.hp.fe_n_samples;
        let is_short_form = samples.len() <= samples_per_chunk;

        let t_mel0 = Instant::now();
        let pcm_in: &[f32] = if is_short_form {
            self.pcm_pad.clear();
            self.pcm_pad.resize(samples_per_chunk, 0.0);
            let n_copy = samples.len().min(samples_per_chunk);
            self.pcm_pad[..n_copy].copy_from_slice(&samples[..n_copy]);
            &self.pcm_pad
        } else {
            samples
        };
        self.mel
            .compute_into(pcm_in, self.mel_threads, &mut self.mel_buf)?;
        let mel_ms = t_mel0.elapsed().as_secs_f64() * 1000.0;

        if self.mel_buf.n_mels != n_mels {
            return Err(RoarError::backend("whisper-dsp: unexpected mel bin count"));
        }
        let total_mel_frames = self.mel_buf.n_frames;
        if total_mel_frames == 0 {
            return Err(RoarError::backend("whisper-dsp: empty mel spectrogram"));
        }
        if is_short_form && total_mel_frames != frames_per_chunk {
            return Err(RoarError::backend(format!(
                "whisper-dsp: short-form mel has {total_mel_frames} frames, expected {frames_per_chunk}"
            )));
        }

        let task_token = if self.is_multilingual {
            if self.hp.transcribe_token_id < 0 {
                return Err(RoarError::bad_file("whisper-dsp: missing transcribe_token_id"));
            }
            self.hp.transcribe_token_id
        } else {
            -1
        };
        let timestamp_begin = self.hp.no_timestamps_token_id + 1;
        let vocab_size = self.hp.dec_vocab_size;
        let max_ctx = self.hp.dec_max_target_positions;
        let k_max_new_tokens = self.fallback_cfg.max_new_tokens;
        let seed = if self.fallback_cfg.seed != 0 {
            self.fallback_cfg.seed
        } else {
            default_seed()
        };
        let mut rng = Mt19937::new(seed);

        let mut encode_ms = 0.0f64;
        let mut decode_ms = 0.0f64;
        let mut all_text_ids: Vec<i32> = Vec::new();
        let mut any_truncated = false;

        let mut seek = 0usize;
        let mut chunk_idx = 0usize;
        while seek < total_mel_frames {
            if opts.cancel.is_cancelled() {
                return Err(RoarError::cancelled());
            }
            let is_first_chunk = chunk_idx == 0;
            let avail_frames = (total_mel_frames - seek).min(frames_per_chunk);

            // Slice channel-first [n_mels, frames_per_chunk] (zero-padded on right if short).
            self.chunk_mel.clear();
            self.chunk_mel.resize(n_mels * frames_per_chunk, 0.0);
            for m in 0..n_mels {
                let src_base = m * total_mel_frames + seek;
                let dst_base = m * frames_per_chunk;
                self.chunk_mel[dst_base..dst_base + avail_frames]
                    .copy_from_slice(&self.mel_buf.data[src_base..src_base + avail_frames]);
            }

            if is_first_chunk
                && let Some(obs) = opts.observer.as_deref_mut()
            {
                obs.observe("mel", &[n_mels, frames_per_chunk], &self.chunk_mel);
            }

            // 1. DSP Encode + one-shot Cross-KV precomputation (reused across lang-detect & ALL fallback tiers!)
            let (enc_res, enc_ms) = run_whisper_encode(
                self.transport.as_ref(),
                &self.desc,
                &self.hp,
                &self.chunk_mel,
                frames_per_chunk,
                &mut self.mel_slab,
                &mut self.dump_slab,
                if is_first_chunk {
                    opts.observer.as_deref_mut()
                } else {
                    None
                },
            )?;
            encode_ms += enc_ms;

            let t_dec0 = Instant::now();

            // 2. Language detection (first chunk only, when no explicit language was given).
            if is_first_chunk && self.is_multilingual && lang_token < 0 && !self.lang_token_ids.is_empty() {
                let (lid, code) = run_whisper_detect_language(
                    self.transport.as_ref(),
                    &self.desc,
                    &self.hp,
                    enc_res.t_enc,
                    &self.lang_codes,
                    &self.lang_token_ids,
                    &mut self.raw_logits_buf,
                )?;
                lang_token = lid;
                resolved_lang = Some(code);
            }
            if self.is_multilingual && lang_token < 0 {
                return Err(RoarError::failed("whisper-dsp: missing language token"));
            }

            // 3. Assemble prompt prefix: prev_tokens (first chunk only) + [SOT, lang?, task?, no_timestamps].
            let active_prev = if is_first_chunk {
                prev_tokens.as_slice()
            } else {
                &[]
            };
            let mut prompt_ids = Vec::with_capacity(active_prev.len() + 4);
            prompt_ids.extend_from_slice(active_prev);
            prompt_ids.push(self.hp.decoder_start_token_id);
            if self.is_multilingual {
                prompt_ids.push(lang_token);
                prompt_ids.push(task_token);
            }
            prompt_ids.push(self.hp.no_timestamps_token_id);
            let sot_index = active_prev.len();
            if prompt_ids.len() + 1 > max_ctx {
                return Err(RoarError::invalid_arg(
                    "whisper-dsp: prefix length exceeds decoder context",
                ));
            }
            let prompt_no_prev = &prompt_ids[sot_index..];

            let tiers = build_fallback_tiers(&self.fallback_cfg, !active_prev.is_empty());
            let record_logits = is_first_chunk && opts.observer.is_some();

            let mut accepted_ids: Vec<i32> = Vec::new();
            let mut accepted_text_ids: Vec<i32> = Vec::new();
            let mut accepted_comp_ratio = f32::INFINITY;
            let mut accepted_avg_lp = f32::NEG_INFINITY;
            let mut accepted_comp_ok = false;
            let mut accepted_hit_eos = false;
            let mut have_accepted = false;
            let mut accepted_logits_dump: Vec<Vec<f32>> = Vec::new();

            let mut captured_no_speech_prob = 0.0f32;
            let mut no_speech_captured = false;
            let mut no_speech_from_drop_prev = false;
            let mut no_speech_fired = false;

            for (ti, tier) in tiers.iter().enumerate() {
                if opts.cancel.is_cancelled() {
                    return Err(RoarError::cancelled());
                }
                let active_prompt = if tier.drop_prev {
                    prompt_no_prev
                } else {
                    prompt_ids.as_slice()
                };
                let active_sot_index = if tier.drop_prev { 0 } else { sot_index };
                let capture_ns = (!no_speech_captured && ti == 0)
                    || (tier.drop_prev && !no_speech_from_drop_prev);

                let tier_res = if tier.temperature <= 0.0 {
                    run_whisper_decode_tier_greedy(
                        self.transport.as_ref(),
                        &self.desc,
                        &self.hp,
                        enc_res.t_enc,
                        active_prompt,
                        self.eos_id,
                        timestamp_begin,
                        k_max_new_tokens,
                        capture_ns.then_some(active_sot_index),
                        self.decode_chunk,
                        record_logits,
                        &mut self.logits_slab,
                        opts.cancel,
                    )?
                } else {
                    run_whisper_decode_tier_sampled(
                        self.transport.as_ref(),
                        &self.desc,
                        &self.hp,
                        enc_res.t_enc,
                        active_prompt,
                        self.eos_id,
                        timestamp_begin,
                        tier.temperature,
                        k_max_new_tokens,
                        capture_ns.then_some(active_sot_index),
                        record_logits,
                        &mut self.raw_logits_buf,
                        &mut rng,
                        &mut self.sample_scratch,
                        opts.cancel,
                    )?
                };

                if capture_ns {
                    captured_no_speech_prob = tier_res.sot_no_speech_prob;
                    no_speech_captured = true;
                    if tier.drop_prev {
                        no_speech_from_drop_prev = true;
                    }
                }

                let mut comp_tail = Vec::with_capacity(tier_res.gen_ids.len() + 1);
                comp_tail.extend_from_slice(&tier_res.gen_ids);
                if tier_res.hit_eos {
                    comp_tail.push(self.eos_id);
                }
                let comp_ratio = compute_compression_ratio_hf(&comp_tail, vocab_size);
                let avg_lp = if tier_res.n_logprob_samples > 0 {
                    (tier_res.sum_logprob / tier_res.n_logprob_samples as f64) as f32
                } else {
                    f32::NEG_INFINITY
                };

                let comp_ok = comp_ratio <= self.fallback_cfg.compression_ratio_thold;
                let lp_ok = avg_lp >= self.fallback_cfg.logprob_thold;
                let should_skip = captured_no_speech_prob > self.fallback_cfg.no_speech_thold
                    && avg_lp < self.fallback_cfg.logprob_thold;

                let commit = |acc_ids: &mut Vec<i32>,
                              acc_text: &mut Vec<i32>,
                              acc_comp: &mut f32,
                              acc_lp: &mut f32,
                              acc_ok: &mut bool,
                              acc_eos: &mut bool,
                              acc_have: &mut bool,
                              acc_dump: &mut Vec<Vec<f32>>| {
                    *acc_ids = tier_res.gen_ids;
                    *acc_text = tier_res.gen_text_ids;
                    *acc_comp = comp_ratio;
                    *acc_lp = avg_lp;
                    *acc_ok = comp_ok;
                    *acc_eos = tier_res.hit_eos;
                    *acc_have = true;
                    if record_logits {
                        *acc_dump = tier_res.logits_dump;
                    }
                };

                if should_skip {
                    commit(
                        &mut accepted_ids,
                        &mut accepted_text_ids,
                        &mut accepted_comp_ratio,
                        &mut accepted_avg_lp,
                        &mut accepted_comp_ok,
                        &mut accepted_hit_eos,
                        &mut have_accepted,
                        &mut accepted_logits_dump,
                    );
                    no_speech_fired = true;
                    break;
                }
                if comp_ok && lp_ok {
                    commit(
                        &mut accepted_ids,
                        &mut accepted_text_ids,
                        &mut accepted_comp_ratio,
                        &mut accepted_avg_lp,
                        &mut accepted_comp_ok,
                        &mut accepted_hit_eos,
                        &mut have_accepted,
                        &mut accepted_logits_dump,
                    );
                    break;
                }
                if is_better_candidate(
                    have_accepted,
                    accepted_comp_ok,
                    accepted_avg_lp,
                    accepted_comp_ratio,
                    comp_ok,
                    avg_lp,
                    comp_ratio,
                ) {
                    commit(
                        &mut accepted_ids,
                        &mut accepted_text_ids,
                        &mut accepted_comp_ratio,
                        &mut accepted_avg_lp,
                        &mut accepted_comp_ok,
                        &mut accepted_hit_eos,
                        &mut have_accepted,
                        &mut accepted_logits_dump,
                    );
                }
            }

            decode_ms += t_dec0.elapsed().as_secs_f64() * 1000.0;

            if record_logits
                && let Some(obs) = opts.observer.as_deref_mut()
            {
                for (step, row) in accepted_logits_dump.iter().enumerate() {
                    obs.observe(&format!("decoder_logits_step_{step}"), &[vocab_size], row);
                }
            }

            if !no_speech_fired {
                if !accepted_hit_eos && accepted_ids.len() >= k_max_new_tokens {
                    any_truncated = true;
                }
                all_text_ids.extend_from_slice(&accepted_text_ids);
            }

            seek += avail_frames;
            chunk_idx += 1;
        }

        let text = if all_text_ids.is_empty() {
            String::new()
        } else {
            trim_ascii_ws(&self.tokenizer.decode(&all_text_ids)).to_string()
        };

        let detail = if any_truncated {
            DetailCode::OutputTruncated
        } else {
            DetailCode::Ok
        };

        let total_ms = t_total0.elapsed().as_secs_f64() * 1000.0;
        Ok(TranscribeOutput {
            text,
            language: resolved_lang,
            detail,
            timings: Timings {
                mel_ms,
                encode_ms,
                decode_ms,
                total_ms,
            },
            token_ids: all_text_ids,
        })
    }
}
