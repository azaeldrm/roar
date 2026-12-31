pub mod decoder;
pub mod encoder;
pub mod ops;
pub mod weights;

use std::time::Instant;

use roar_core::audio::{read_mel_config, Mel, MelFrontend};
use roar_core::gguf::GgufFile;
use roar_core::text::{build_for_vocabulary, Tokenizer};
use roar_core::{
    BackendKind, DetailCode, ModelCapabilities, RoarError, RoarResult, RunOptions, SpeechModel,
    Timings, TranscribeOutput,
};
use roar_cpu::cohere::decoder::{decode as cpu_decode, DecoderState as CpuDecoderState};
use roar_cpu::cohere::weights::{read_hparams, subsample_length, CohereWeights as CpuCohereWeights, HParams};
use roar_cpu::cohere::{is_cjk_dominant, strip_unicode_space, CohereV2Model};
use roar_cpu::pool::CpuPool;

use crate::vk::{VkContext, VkTier, VK_QUIESCE_WAIT};
use crate::VulkanConfig;

use decoder::{decode_gpu, GpuDecoderState};
use encoder::{run_encoder_gpu, GpuEncoderState};
use weights::{load_cohere_weights_gpu, GpuCohereWeights};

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

struct HybridCpuDecoder {
    pool: CpuPool,
    weights: CpuCohereWeights,
    state: CpuDecoderState,
    enc_buf: Vec<f32>,
}

/// Zero-SDK Vulkan 1.1 engine for Cohere Transcribe 2 (`cohere_v2`).
/// Supports full Vulkan (enc + dec), hybrid (Vulkan enc + CPU dec), and seamless
/// thermal `VK_ERROR_DEVICE_LOST` CPU fallback via `roar-cpu`.
pub struct CohereVulkanModel {
    gguf: Option<GgufFile>,
    threads: usize,
    hp: HParams,
    mel: MelFrontend,
    tokenizer: Tokenizer,
    mel_buf: Mel,

    ctx: Option<VkContext>,
    gpu_weights: Option<GpuCohereWeights>,
    enc_state: Option<GpuEncoderState>,
    dec_state: Option<GpuDecoderState>,

    hybrid_cpu_dec: Option<HybridCpuDecoder>,
    cpu_fallback: Option<CohereV2Model>,
    active_decoder_backend: BackendKind,
}

impl CohereVulkanModel {
    pub fn load(gguf: GgufFile, threads: usize, config: &VulkanConfig) -> RoarResult<Self> {
        let hp = read_hparams(&gguf)?;
        let mel_cfg = read_mel_config(&gguf)?;
        let mel = MelFrontend::new(mel_cfg)?;
        let tokenizer = Tokenizer::from_meta(&gguf)?;
        if tokenizer.size() != hp.vocab_size {
            return Err(RoarError::bad_file("cohere-vk: tokenizer size mismatch"));
        }

        let mut ctx = VkContext::acquire(config.pipeline_cache_dir.clone(), config.low_priority)?;

        let use_cpu_decoder = match config.decoder_backend {
            BackendKind::Cpu => true,
            BackendKind::Auto => ctx.tier == VkTier::MaliValhall,
            _ => false,
        };
        let active_decoder_backend = if use_cpu_decoder {
            BackendKind::Cpu
        } else {
            BackendKind::Vulkan
        };

        let gpu_weights = load_cohere_weights_gpu(&mut ctx, &gguf, &hp, !use_cpu_decoder)?;
        let max_cross = max_encoder_frames_for_chunk(&hp);

        let dec_state = if use_cpu_decoder {
            None
        } else {
            Some(GpuDecoderState::new(&ctx, &hp, max_cross)?)
        };

        let hybrid_cpu_dec = if use_cpu_decoder {
            let weights = CpuCohereWeights::load(&gguf, &hp)?;
            let pool = CpuPool::new(threads);
            let state = CpuDecoderState::new(&hp, max_cross);
            Some(HybridCpuDecoder {
                pool,
                weights,
                state,
                enc_buf: Vec::new(),
            })
        } else {
            None
        };

        Ok(Self {
            gguf: Some(gguf),
            threads,
            hp,
            mel,
            tokenizer,
            mel_buf: Mel::default(),
            ctx: Some(ctx),
            gpu_weights: Some(gpu_weights),
            enc_state: Some(GpuEncoderState::default()),
            dec_state,
            hybrid_cpu_dec,
            cpu_fallback: None,
            active_decoder_backend,
        })
    }

    /// Expose the active Vulkan dispatch tier (for diagnostics & tests).
    pub fn vk_tier(&self) -> Option<VkTier> {
        self.ctx.as_ref().map(|c| c.tier)
    }

    /// Simulate a thermal `VK_ERROR_DEVICE_LOST` event (used in unit/integration tests).
    pub fn simulate_device_lost(&self) {
        if let Some(ctx) = &self.ctx {
            ctx.latch_device_lost();
        }
    }

    fn activate_cpu_fallback(&mut self) -> RoarResult<&mut CohereV2Model> {
        if self.cpu_fallback.is_none() {
            // Release GPU resources before bringing up CPU model.
            self.hybrid_cpu_dec = None;
            let mut reason = "device_lost";
            if let Some(ctx) = self.ctx.take() {
                let quiesced = ctx.try_quiesce_in_flight(VK_QUIESCE_WAIT);
                reason = ctx.fallback_reason(quiesced);
                if quiesced {
                    if let Some(ds) = self.dec_state.take() {
                        ds.free(&ctx);
                    }
                    if let Some(es) = self.enc_state.take() {
                        es.free(&ctx);
                    }
                    if let Some(w) = self.gpu_weights.take() {
                        w.free(&ctx);
                    }
                } else {
                    // Abandon handles without freeing while GPU work may still be in flight.
                    let _ = self.dec_state.take();
                    let _ = self.enc_state.take();
                    let _ = self.gpu_weights.take();
                }
                drop(ctx);
            }
            roar_core::log::warn(&format!(
                "vulkan_device_lost -> cpu_fallback: model=cohere_v2 reason={reason}"
            ));
            let gguf = self
                .gguf
                .take()
                .ok_or_else(|| RoarError::backend("VK_ERROR_DEVICE_LOST and no GGUF for CPU fallback"))?;
            self.cpu_fallback = Some(CohereV2Model::load(gguf, self.threads)?);
            self.active_decoder_backend = BackendKind::Cpu;
        }
        Ok(self.cpu_fallback.as_mut().unwrap())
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
            return Err(RoarError::invalid_arg("cohere-vk: missing default prompt style"));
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
            return Err(RoarError::invalid_arg("cohere-vk: prompt exceeds max length"));
        }
        Ok(prompt)
    }

    fn transcribe_vk(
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
                .compute_into(chunk, self.threads, &mut self.mel_buf)?;
            timings.mel_ms += t_mel0.elapsed().as_secs_f64() * 1000.0;

            let n_mel_valid = chunk.len() / self.hp.fe_hop_length;
            if self.mel_buf.n_mels != self.hp.n_mels || self.mel_buf.n_frames != n_mel_valid + 1 {
                return Err(RoarError::backend("cohere-vk: unexpected mel shape"));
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

            let cancel = opts.cancel;
            let ctx = self.ctx.as_mut().expect("vk ctx alive");
            let gw = self.gpu_weights.as_ref().expect("gpu weights alive");
            let es = self.enc_state.as_mut().expect("enc state alive");

            let dr = ctx.with_cancel(cancel, |ctx| -> RoarResult<_> {
                let t_enc0 = Instant::now();
                let enc_res = if let Some(hc) = self.hybrid_cpu_dec.as_mut() {
                    run_encoder_gpu(
                        ctx,
                        &self.hp,
                        gw,
                        &self.mel_buf.data,
                        self.mel_buf.n_frames,
                        n_mel_valid,
                        es,
                        Some(&mut hc.enc_buf),
                        opts.cancel,
                        opts.observer.as_deref_mut(),
                    )
                } else {
                    run_encoder_gpu(
                        ctx,
                        &self.hp,
                        gw,
                        &self.mel_buf.data,
                        self.mel_buf.n_frames,
                        n_mel_valid,
                        es,
                        None,
                        opts.cancel,
                        opts.observer.as_deref_mut(),
                    )
                };
                timings.encode_ms += t_enc0.elapsed().as_secs_f64() * 1000.0;
                let t_valid = enc_res?;

                if opts.cancel.is_cancelled() {
                    return Err(RoarError::cancelled());
                }

                let t_dec0 = Instant::now();
                let dr = if let Some(hc) = self.hybrid_cpu_dec.as_mut() {
                    let gguf = self.gguf.as_ref().expect("gguf alive for hybrid cpu dec");
                    cpu_decode(
                        gguf,
                        &hc.pool,
                        &self.hp,
                        &hc.weights,
                        &hc.enc_buf,
                        t_valid,
                        &prompt,
                        boost.as_ref(),
                        &mut hc.state,
                        opts.cancel,
                        opts.observer.as_deref_mut(),
                    )?
                } else {
                    let ds = self.dec_state.as_mut().expect("gpu dec state alive");
                    decode_gpu(
                        ctx,
                        &self.hp,
                        gw,
                        es.enc_out_buf(),
                        t_valid,
                        &prompt,
                        boost.as_ref(),
                        ds,
                        opts.cancel,
                        opts.observer.as_deref_mut(),
                    )?
                };
                timings.decode_ms += t_dec0.elapsed().as_secs_f64() * 1000.0;
                Ok(dr)
            })?;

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

impl Drop for CohereVulkanModel {
    fn drop(&mut self) {
        if let Some(mut ctx) = self.ctx.take() {
            if ctx.try_quiesce_in_flight(VK_QUIESCE_WAIT) {
                ctx.wait_idle();
                if let Some(ds) = self.dec_state.take() {
                    ds.free(&ctx);
                }
                if let Some(es) = self.enc_state.take() {
                    es.free(&ctx);
                }
                if let Some(w) = self.gpu_weights.take() {
                    w.free(&ctx);
                }
                ctx.recycle();
            } else {
                let _ = self.dec_state.take();
                let _ = self.enc_state.take();
                let _ = self.gpu_weights.take();
                drop(ctx);
            }
        }
    }
}

impl SpeechModel for CohereVulkanModel {
    fn arch_name(&self) -> &str {
        "cohere_v2"
    }

    fn backend(&self) -> BackendKind {
        if self.cpu_fallback.is_some() {
            BackendKind::Cpu
        } else {
            BackendKind::Vulkan
        }
    }

    fn decoder_backend(&self) -> BackendKind {
        self.active_decoder_backend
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
        if let Some(cpu) = self.cpu_fallback.as_mut() {
            return cpu.transcribe(samples, opts);
        }
        if self.ctx.as_ref().is_some_and(VkContext::is_device_lost) {
            let cpu = self.activate_cpu_fallback()?;
            return cpu.transcribe(samples, opts);
        }
        match self.transcribe_vk(samples, opts) {
            Ok(out) => Ok(out),
            Err(e) => {
                if e.detail == DetailCode::Cancelled {
                    return Err(e);
                }
                if self.ctx.as_ref().is_some_and(VkContext::is_device_lost) {
                    let cpu = self.activate_cpu_fallback()?;
                    cpu.transcribe(samples, opts)
                } else {
                    Err(e)
                }
            }
        }
    }
}
