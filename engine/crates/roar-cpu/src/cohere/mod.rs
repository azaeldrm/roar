pub mod decoder;
pub mod encoder;
pub mod weights;

use std::time::Instant;

use roar_core::audio::{read_mel_config, Mel, MelFrontend};
use roar_core::gguf::GgufFile;
use roar_core::text::{build_for_vocabulary, Tokenizer};
use roar_core::{
    BackendKind, DetailCode, ModelCapabilities, RoarError, RoarResult, RunOptions, SpeechModel,
    Timings, TranscribeOutput,
};

use crate::pool::CpuPool;

use decoder::{decode, DecoderState};
use encoder::{run_encoder, EncoderState};
use weights::{read_hparams, subsample_length, CohereWeights, HParams};

const PHRASE_BOOST_SCORE: f32 = 5.0;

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
            let sq = s * s;
            acc += f64::from(sq);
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
        return vec![ChunkSpan { start: 0, end: count }];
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

fn max_encoder_frames_for_chunk(hp: &HParams) -> usize {
    let max_samples = ((hp.chunk_max_audio_clip_s as f64 * hp.fe_sample_rate as f64)
        .round_ties_even() as usize)
        .max(1);
    let max_mel_valid = max_samples / hp.fe_hop_length;
    subsample_length(max_mel_valid, hp) + 2
}

fn is_unicode_space(cp: u32) -> bool {
    matches!(
        cp,
        0x0009..=0x000D
            | 0x001C..=0x0020
            | 0x0085
            | 0x00A0
            | 0x1680
            | 0x2000..=0x200A
            | 0x2028
            | 0x2029
            | 0x202F
            | 0x205F
            | 0x3000
    )
}

fn is_cjk_or_kana(cp: u32) -> bool {
    matches!(
        cp,
        0x3040..=0x30FF
            | 0x31F0..=0x31FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0xFF66..=0xFF9F
            | 0x20000..=0x2CEAF
    )
}

fn is_letter_rough(cp: u32) -> bool {
    matches!(cp, 0x0041..=0x005A | 0x0061..=0x007A)
        || (0x00C0..=0x02AF).contains(&cp) && cp != 0x00D7 && cp != 0x00F7
        || matches!(cp, 0x0370..=0x052F | 0x0600..=0x06FF | 0x0900..=0x0DFF | 0xAC00..=0xD7AF)
        || is_cjk_or_kana(cp)
}

pub fn strip_unicode_space(s: &str) -> &str {
    s.trim_matches(|c: char| is_unicode_space(c as u32))
}

pub fn is_cjk_dominant(s: &str) -> bool {
    let mut letters = 0usize;
    let mut cjk = 0usize;
    for ch in s.chars() {
        let cp = ch as u32;
        if is_letter_rough(cp) {
            letters += 1;
            if is_cjk_or_kana(cp) {
                cjk += 1;
            }
        }
    }
    2 * cjk > letters
}

/// Pure-Rust CPU engine for Cohere Transcribe 2 (`cohere_v2`).
pub struct CohereV2Model {
    gguf: GgufFile,
    hp: HParams,
    mel: MelFrontend,
    tokenizer: Tokenizer,
    pool: CpuPool,
    weights: CohereWeights,
    mel_buf: Mel,
    enc_buf: Vec<f32>,
    enc_state: EncoderState,
    dec_state: DecoderState,
}

impl CohereV2Model {
    pub fn load(gguf: GgufFile, threads: usize) -> RoarResult<Self> {
        let hp = read_hparams(&gguf)?;
        let mel_cfg = read_mel_config(&gguf)?;
        let mel = MelFrontend::new(mel_cfg)?;
        let tokenizer = Tokenizer::from_meta(&gguf)?;
        if tokenizer.size() != hp.vocab_size {
            return Err(RoarError::bad_file("cohere: tokenizer size mismatch"));
        }
        let weights = CohereWeights::load(&gguf, &hp)?;
        let max_cross = max_encoder_frames_for_chunk(&hp);
        let pool = CpuPool::new(threads);
        let dec_state = DecoderState::new(&hp, max_cross);

        Ok(Self {
            gguf,
            hp,
            mel,
            tokenizer,
            pool,
            weights,
            mel_buf: Mel::default(),
            enc_buf: Vec::new(),
            enc_state: EncoderState::default(),
            dec_state,
        })
    }

    fn build_prompt(&self, language: Option<&str>) -> RoarResult<Vec<i32>> {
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
            return Err(RoarError::invalid_arg("cohere: missing default prompt style"));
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
}

impl SpeechModel for CohereV2Model {
    fn arch_name(&self) -> &str {
        "cohere_v2"
    }

    fn backend(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn decoder_backend(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn capabilities(&self) -> ModelCapabilities {
        ModelCapabilities {
            supports_vocabulary: true,
            supports_prompt: false,
            supports_lang_detect: false,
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
            return Err(RoarError::invalid_arg("empty audio"));
        }
        if opts.cancel.is_cancelled() {
            return Err(RoarError::cancelled());
        }

        // Build prompt before running encoder so UnsupportedLanguage fails fast.
        let prompt = self.build_prompt(opts.language)?;

        let boost = if opts.vocabulary.is_empty() {
            None
        } else {
            let b = build_for_vocabulary(&self.tokenizer, opts.vocabulary, PHRASE_BOOST_SCORE);
            if b.is_empty() { None } else { Some(b) }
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

        for (ci, sp) in spans.iter().enumerate() {
            if opts.cancel.is_cancelled() {
                return Err(RoarError::cancelled());
            }
            let chunk = &samples[sp.start..sp.end];
            if chunk.len() < min_samples {
                if !single_pass && ci > 0 {
                    continue;
                }
                return Err(RoarError::invalid_arg("audio too short"));
            }

            let t_mel0 = Instant::now();
            self.mel
                .compute_into(chunk, self.pool.num_threads(), &mut self.mel_buf)?;
            timings.mel_ms += t_mel0.elapsed().as_secs_f64() * 1000.0;

            let n_mel_valid = chunk.len() / self.hp.fe_hop_length;
            if self.mel_buf.n_mels != self.hp.n_mels || self.mel_buf.n_frames != n_mel_valid + 1 {
                return Err(RoarError::backend("cohere: unexpected mel shape"));
            }

            if let Some(obs) = opts.observer.as_deref_mut() {
                // Observe the valid mel frames [n_mels, n_mel_valid].
                let mut valid_mel = Vec::with_capacity(self.hp.n_mels * n_mel_valid);
                for m in 0..self.hp.n_mels {
                    let row = &self.mel_buf.data
                        [m * self.mel_buf.n_frames..(m + 1) * self.mel_buf.n_frames];
                    valid_mel.extend_from_slice(&row[..n_mel_valid]);
                }
                obs.observe("mel", &[self.hp.n_mels, n_mel_valid], &valid_mel);
            }

            let t_enc0 = Instant::now();
            let enc_res = run_encoder(
                &self.gguf,
                &self.pool,
                &self.hp,
                &self.weights,
                &self.mel_buf.data,
                self.mel_buf.n_frames,
                n_mel_valid,
                &mut self.enc_state,
                &mut self.enc_buf,
                opts.cancel,
                opts.observer.as_deref_mut(),
            );
            timings.encode_ms += t_enc0.elapsed().as_secs_f64() * 1000.0;
            let t_valid = enc_res?;

            if opts.cancel.is_cancelled() {
                return Err(RoarError::cancelled());
            }

            let t_dec0 = Instant::now();
            let dec_res = decode(
                &self.gguf,
                &self.pool,
                &self.hp,
                &self.weights,
                &self.enc_buf,
                t_valid,
                &prompt,
                boost.as_ref(),
                &mut self.dec_state,
                opts.cancel,
                opts.observer.as_deref_mut(),
            );
            timings.decode_ms += t_dec0.elapsed().as_secs_f64() * 1000.0;
            let dr = dec_res?;

            if dr.truncated {
                any_truncated = true;
            }
            if dr.repetition {
                any_repetition = true;
            }

            all_tokens.extend_from_slice(&dr.tokens);
            let decoded = self.tokenizer.decode(&dr.tokens);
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
