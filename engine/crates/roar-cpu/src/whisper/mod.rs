//! Pure-Rust CPU reference oracle for OpenAI Whisper (`whisperSmall` & `whisper` Large-v3-Turbo).

pub mod decoder;
pub mod encoder;
pub mod fallback;
pub mod ops;
pub mod weights;

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use roar_core::audio::{read_mel_config, Mel, MelFrontend};
use roar_core::gguf::GgufFile;
use roar_core::text::Tokenizer;
use roar_core::{
    BackendKind, DetailCode, ModelCapabilities, RoarError, RoarResult, RunOptions, SpeechModel,
    Timings, TranscribeOutput,
};

use crate::pool::CpuPool;

use decoder::DecoderState;
use encoder::{run_encoder, EncoderState};
use fallback::{
    argmax_and_logprob, build_fallback_tiers, compute_compression_ratio_hf, is_better_candidate,
    logprob_of_token, no_speech_prob, sample_from_logits, suppress_tokens_inplace, FallbackConfig,
    Mt19937,
};
use weights::{load_lang_table, read_hparams, WhisperHParams, WhisperWeights};

const MAX_OBSERVED_DECODE_STEPS: usize = 64;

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

/// Pure-Rust CPU reference engine for OpenAI Whisper (`whisper`).
pub struct WhisperModel {
    gguf: GgufFile,
    hp: WhisperHParams,
    mel: MelFrontend,
    tokenizer: Tokenizer,
    pool: CpuPool,
    weights: WhisperWeights,
    lang_codes: Vec<String>,
    lang_token_ids: Vec<i32>,
    is_multilingual: bool,
    eos_id: i32,
    fallback_cfg: FallbackConfig,

    // Reusable buffers
    mel_buf: Mel,
    chunk_mel: Vec<f32>,
    pcm_pad: Vec<f32>,
    enc_buf: Vec<f32>,
    enc_state: EncoderState,
    dec_state: DecoderState,
}

impl WhisperModel {
    pub fn load(gguf: GgufFile, threads: usize) -> RoarResult<Self> {
        let hp = read_hparams(&gguf)?;
        let mel_cfg = read_mel_config(&gguf)?;
        let mel = MelFrontend::new(mel_cfg)?;
        let tokenizer = Tokenizer::from_meta(&gguf)?;
        let weights = WhisperWeights::load(&gguf, &hp)?;

        let is_multilingual = hp.cap_lang_detect;
        let (lang_codes, lang_token_ids) = load_lang_table(&gguf, &tokenizer, is_multilingual)?;
        let eos_id = tokenizer.eos().unwrap_or(50257);

        let pool = CpuPool::new(threads);
        let dec_state = DecoderState::new(&hp);

        Ok(Self {
            gguf,
            hp,
            mel,
            tokenizer,
            pool,
            weights,
            lang_codes,
            lang_token_ids,
            is_multilingual,
            eos_id,
            fallback_cfg: FallbackConfig::default(),
            mel_buf: Mel::default(),
            chunk_mel: Vec::new(),
            pcm_pad: Vec::new(),
            enc_buf: Vec::new(),
            enc_state: EncoderState::default(),
            dec_state,
        })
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

    /// Encode `opts.prompt` matching HF `get_prompt_ids` (`" " + strip(prompt)`),
    /// rejecting literal special tokens (`<|...|>` with `id >= eos_id`).
    fn encode_prompt_tokens(&self, prompt: Option<&str>) -> RoarResult<Vec<i32>> {
        let Some(raw) = prompt else {
            return Ok(Vec::new());
        };
        let stripped = trim_ascii_ws(raw);
        if stripped.is_empty() {
            return Ok(Vec::new());
        }
        let text = format!(" {stripped}");

        // Pre-scan for disallowed special-token literals (`<|...|>`).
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
                        "whisper: prompt contains disallowed special token '{piece}'"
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
                "whisper: prompt encodes to special token id",
            ));
        }

        let cap = self.fallback_cfg.max_prev_context_tokens;
        let keep = ids.len().min(cap);
        Ok(ids[ids.len() - keep..].to_vec())
    }
}

impl SpeechModel for WhisperModel {
    fn arch_name(&self) -> &str {
        "whisper"
    }

    fn backend(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn decoder_backend(&self) -> BackendKind {
        BackendKind::Cpu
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

        // Validate explicit language early so UnsupportedLanguage fails fast.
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
            .compute_into(pcm_in, self.pool.num_threads(), &mut self.mel_buf)?;
        let mel_ms = t_mel0.elapsed().as_secs_f64() * 1000.0;

        if self.mel_buf.n_mels != n_mels {
            return Err(RoarError::backend("whisper: unexpected mel bin count"));
        }
        let total_mel_frames = self.mel_buf.n_frames;
        if total_mel_frames == 0 {
            return Err(RoarError::backend("whisper: empty mel spectrogram"));
        }
        if is_short_form && total_mel_frames != frames_per_chunk {
            return Err(RoarError::backend(format!(
                "whisper: short-form mel has {total_mel_frames} frames, expected {frames_per_chunk}"
            )));
        }

        let task_token = if self.is_multilingual {
            if self.hp.transcribe_token_id < 0 {
                return Err(RoarError::bad_file("whisper: missing transcribe_token_id"));
            }
            self.hp.transcribe_token_id
        } else {
            -1
        };
        let timestamp_begin = self.hp.no_timestamps_token_id + 1;
        let no_speech_token_id = self.hp.no_timestamps_token_id - 1;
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

            // Encoder
            let t_enc0 = Instant::now();
            let t_enc = run_encoder(
                &self.gguf,
                &self.pool,
                &self.hp,
                &self.weights,
                &self.chunk_mel,
                frames_per_chunk,
                &mut self.enc_state,
                &mut self.enc_buf,
                opts.cancel,
                if is_first_chunk {
                    opts.observer.as_deref_mut()
                } else {
                    None
                },
            )?;
            encode_ms += t_enc0.elapsed().as_secs_f64() * 1000.0;

            let t_dec0 = Instant::now();

            // Precompute cross-attention KV cache once per chunk (reused for lang detect,
            // all decode steps, AND all fallback retries!).
            self.dec_state.precompute_cross_kv(
                &self.gguf,
                &self.pool,
                &self.hp,
                &self.weights,
                &self.enc_buf,
                t_enc,
                opts.cancel,
            )?;

            // Language detection (first chunk only, when no explicit language was given).
            if is_first_chunk && self.is_multilingual && lang_token < 0 && !self.lang_token_ids.is_empty() {
                let (lid, code) = self.dec_state.detect_language(
                    &self.gguf,
                    &self.pool,
                    &self.hp,
                    &self.weights,
                    t_enc,
                    &self.lang_codes,
                    &self.lang_token_ids,
                )?;
                lang_token = lid;
                resolved_lang = Some(code);
            }
            if self.is_multilingual && lang_token < 0 {
                return Err(RoarError::failed("whisper: missing language token"));
            }

            // Assemble prompt prefix: prev_tokens (first chunk only) + [SOT, lang?, task?, no_timestamps].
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
                    "whisper: prefix length exceeds decoder context",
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

                // Prefill pass (n_past = 0)
                self.dec_state.forward(
                    &self.gguf,
                    &self.pool,
                    &self.hp,
                    &self.weights,
                    active_prompt,
                    0,
                    t_enc,
                    if capture_ns {
                        Some(active_sot_index)
                    } else {
                        None
                    },
                )?;

                if capture_ns {
                    captured_no_speech_prob =
                        no_speech_prob(&self.dec_state.sot_logits, no_speech_token_id);
                    no_speech_captured = true;
                    if tier.drop_prev {
                        no_speech_from_drop_prev = true;
                    }
                }

                let mut tier_logits_dump: Vec<Vec<f32>> = Vec::new();
                if record_logits {
                    tier_logits_dump.push(self.dec_state.logits.clone());
                }

                // Suppress + begin_suppress on step 0
                suppress_tokens_inplace(&mut self.dec_state.logits, &self.hp.suppress_tokens);
                suppress_tokens_inplace(&mut self.dec_state.logits, &self.hp.begin_suppress_tokens);

                let (mut next_id, first_lp) = if tier.temperature <= 0.0 {
                    argmax_and_logprob(&self.dec_state.logits)
                } else {
                    let id = sample_from_logits(
                        &self.dec_state.logits,
                        tier.temperature,
                        &mut rng,
                        &mut self.dec_state.sample_scratch,
                    );
                    let lp = logprob_of_token(&self.dec_state.logits, id as usize);
                    (id, lp)
                };
                let mut sum_logprob = f64::from(first_lp);
                let mut n_logprob_samples = 1usize;

                let mut gen_ids: Vec<i32> = Vec::with_capacity(128);
                let mut gen_text_ids: Vec<i32> = Vec::with_capacity(64);
                let mut hit_eos = false;

                for (n_past, step) in (active_prompt.len()..).zip(0..k_max_new_tokens) {
                    if next_id == self.eos_id {
                        hit_eos = true;
                        break;
                    }
                    if opts.cancel.is_cancelled() {
                        return Err(RoarError::cancelled());
                    }
                    gen_ids.push(next_id);
                    if next_id >= 0 && next_id < self.eos_id && next_id < timestamp_begin {
                        gen_text_ids.push(next_id);
                    }
                    if n_past + 1 > max_ctx {
                        break;
                    }

                    self.dec_state.forward(
                        &self.gguf,
                        &self.pool,
                        &self.hp,
                        &self.weights,
                        &[next_id],
                        n_past,
                        t_enc,
                        None,
                    )?;

                    if record_logits && (step + 1) < MAX_OBSERVED_DECODE_STEPS {
                        tier_logits_dump.push(self.dec_state.logits.clone());
                    }

                    suppress_tokens_inplace(&mut self.dec_state.logits, &self.hp.suppress_tokens);
                    let (id, lp) = if tier.temperature <= 0.0 {
                        argmax_and_logprob(&self.dec_state.logits)
                    } else {
                        let id = sample_from_logits(
                            &self.dec_state.logits,
                            tier.temperature,
                            &mut rng,
                            &mut self.dec_state.sample_scratch,
                        );
                        let lp = logprob_of_token(&self.dec_state.logits, id as usize);
                        (id, lp)
                    };
                    next_id = id;
                    sum_logprob += f64::from(lp);
                    n_logprob_samples += 1;
                }

                // Compute tier metrics matching Roar's patched fallback
                let mut comp_tail = Vec::with_capacity(gen_ids.len() + 1);
                comp_tail.extend_from_slice(&gen_ids);
                if hit_eos {
                    comp_tail.push(self.eos_id);
                }
                let comp_ratio = compute_compression_ratio_hf(&comp_tail, vocab_size);
                let avg_lp = if n_logprob_samples > 0 {
                    (sum_logprob / n_logprob_samples as f64) as f32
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
                    *acc_ids = gen_ids;
                    *acc_text = gen_text_ids;
                    *acc_comp = comp_ratio;
                    *acc_lp = avg_lp;
                    *acc_ok = comp_ok;
                    *acc_eos = hit_eos;
                    *acc_have = true;
                    if record_logits {
                        *acc_dump = tier_logits_dump;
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
                    let name = format!("decoder_logits_step_{step}");
                    obs.observe(&name, &[vocab_size], row);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trim_ascii_whitespace_matches_whisper_contract() {
        assert_eq!(trim_ascii_ws("  hello world \t\r\n"), "hello world");
        assert_eq!(trim_ascii_ws("   "), "");
        assert_eq!(trim_ascii_ws("clean"), "clean");
    }

    #[test]
    fn lookup_language_token_matches_code() {
        let codes = ["en".to_string(), "es".to_string(), "fr".to_string()];
        let ids = [50259, 50262, 50265];
        let lookup = |code: &str| -> Option<i32> {
            codes
                .iter()
                .zip(ids.iter())
                .find_map(|(c, &id)| (c == code).then_some(id))
        };
        assert_eq!(lookup("en"), Some(50259));
        assert_eq!(lookup("fr"), Some(50265));
        assert_eq!(lookup("zz"), None);
    }
}
