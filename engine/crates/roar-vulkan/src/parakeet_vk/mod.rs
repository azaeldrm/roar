pub mod encoder;
pub mod ops;
pub mod weights;

use std::time::Instant;

use roar_core::audio::{drop_padding_frame, read_mel_config, Mel, MelFrontend, MelPad};
use roar_core::gguf::GgufFile;
use roar_core::text::{build_for_vocabulary, Tokenizer};
use roar_core::{
    BackendKind, DetailCode, ModelCapabilities, RoarError, RoarResult, RunOptions, SpeechModel,
    Timings, TranscribeOutput,
};
use roar_cpu::parakeet::decoder::decode_tdt_greedy;
use roar_cpu::parakeet::encoder::{run_vad_block, EncoderState as CpuEncoderState};
use roar_cpu::parakeet::longform::{fits_one_segment, pause_segments, speech_regions, LongformParams};
use roar_cpu::parakeet::weights::{read_hparams, HParams, ParakeetWeights as CpuParakeetWeights};
use roar_cpu::parakeet::{normalize_transcript_whitespace, ParakeetModel};
use roar_cpu::pool::CpuPool;

use crate::vk::{VkContext, VkTier, VK_QUIESCE_WAIT};
use crate::VulkanConfig;

use encoder::{run_encoder_gpu, GpuParakeetEncoderState};
use weights::{load_parakeet_weights_gpu, GpuParakeetWeights};

const PHRASE_BOOST_SCORE: f32 = 3.0;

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

/// Zero-SDK Vulkan 1.1 hybrid engine for Parakeet TDT (`parakeet110m` & `parakeetUltra`):
/// FastConformer encoder runs on Vulkan (with F16 PW1/PW2 via `rk_f16_gemm`),
/// LSTM+TDT decoder and VAD long-form segmenter run on pure-Rust CPU (`roar-cpu`).
/// Transparently falls back to `roar_cpu::parakeet::ParakeetModel` on `VK_ERROR_DEVICE_LOST`.
pub struct ParakeetVulkanModel {
    gguf: Option<GgufFile>,
    threads: usize,
    hp: HParams,
    mel: MelFrontend,
    tokenizer: Tokenizer,
    pool: CpuPool,
    cpu_weights: Option<CpuParakeetWeights>,
    cpu_enc_state: CpuEncoderState,
    mel_buf: Mel,
    enc_buf: Vec<f32>,

    ctx: Option<VkContext>,
    gpu_weights: Option<GpuParakeetWeights>,
    gpu_enc_state: Option<GpuParakeetEncoderState>,

    cpu_fallback: Option<ParakeetModel>,
}

impl ParakeetVulkanModel {
    pub fn load(gguf: GgufFile, threads: usize, config: &VulkanConfig) -> RoarResult<Self> {
        let hp = read_hparams(&gguf)?;
        let mut mel_cfg = read_mel_config(&gguf)?;
        mel_cfg.pad = MelPad::Zero;
        let mel = MelFrontend::new(mel_cfg)?;
        let tokenizer = Tokenizer::from_meta(&gguf)?;

        let mut ctx = VkContext::acquire(config.pipeline_cache_dir.clone(), config.low_priority)?;
        let gpu_weights = load_parakeet_weights_gpu(&mut ctx, &gguf, &hp)?;
        let cpu_weights = CpuParakeetWeights::load(&gguf, &hp)?;
        let pool = CpuPool::new(threads);

        Ok(Self {
            gguf: Some(gguf),
            threads,
            hp,
            mel,
            tokenizer,
            pool,
            cpu_weights: Some(cpu_weights),
            cpu_enc_state: CpuEncoderState::default(),
            mel_buf: Mel::default(),
            enc_buf: Vec::new(),
            ctx: Some(ctx),
            gpu_weights: Some(gpu_weights),
            gpu_enc_state: Some(GpuParakeetEncoderState::default()),
            cpu_fallback: None,
        })
    }

    pub fn vk_tier(&self) -> Option<VkTier> {
        self.ctx.as_ref().map(|c| c.tier)
    }

    pub fn simulate_device_lost(&self) {
        if let Some(ctx) = &self.ctx {
            ctx.latch_device_lost();
        }
    }

    fn activate_cpu_fallback(&mut self) -> RoarResult<&mut ParakeetModel> {
        if self.cpu_fallback.is_none() {
            self.cpu_weights = None;
            let mut reason = "device_lost";
            if let Some(ctx) = self.ctx.take() {
                let quiesced = ctx.try_quiesce_in_flight(VK_QUIESCE_WAIT);
                reason = ctx.fallback_reason(quiesced);
                if quiesced {
                    if let Some(es) = self.gpu_enc_state.take() {
                        es.free(&ctx);
                    }
                    if let Some(w) = self.gpu_weights.take() {
                        w.free(&ctx);
                    }
                } else {
                    // Abandon handles without freeing while GPU work may still be in flight.
                    let _ = self.gpu_enc_state.take();
                    let _ = self.gpu_weights.take();
                }
                drop(ctx);
            }
            roar_core::log::warn(&format!(
                "vulkan_device_lost -> cpu_fallback: model=parakeet reason={reason}"
            ));
            let gguf = self.gguf.take().ok_or_else(|| {
                RoarError::backend("VK_ERROR_DEVICE_LOST and no GGUF for CPU fallback")
            })?;
            self.cpu_fallback = Some(ParakeetModel::load(gguf, self.threads)?);
        }
        Ok(self.cpu_fallback.as_mut().unwrap())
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

    fn run_one_shot_vk(
        &mut self,
        samples: &[f32],
        boost: Option<&roar_core::text::PhraseBoost>,
        opts: &mut RunOptions<'_>,
        timings: &mut Timings,
    ) -> RoarResult<(String, Vec<i32>)> {
        let t_mel0 = Instant::now();
        self.mel
            .compute_into(samples, self.pool.num_threads(), &mut self.mel_buf)?;
        timings.mel_ms += t_mel0.elapsed().as_secs_f64() * 1000.0;

        if !self.hp.kestrel_length_masking {
            drop_padding_frame(&mut self.mel_buf, samples.len(), self.hp.fe_hop_length);
        }
        let n_mels = self.mel_buf.n_mels;
        let n_frames = self.mel_buf.n_frames;

        if let Some(obs) = opts.observer.as_deref_mut() {
            obs.observe("mel", &[n_mels, n_frames], &self.mel_buf.data);
        }

        let cancel = opts.cancel;
        let ctx = self.ctx.as_mut().expect("vk ctx alive");
        let gw = self.gpu_weights.as_ref().expect("gpu weights alive");
        let es = self.gpu_enc_state.as_mut().expect("gpu enc state alive");

        let t_enc0 = Instant::now();
        let t_valid = ctx.with_cancel(cancel, |ctx| {
            run_encoder_gpu(
                ctx,
                &self.hp,
                gw,
                &self.mel_buf.data,
                n_frames,
                samples.len(),
                es,
                &mut self.enc_buf,
                opts.cancel,
                opts.observer.as_deref_mut(),
            )
        })?;
        timings.encode_ms += t_enc0.elapsed().as_secs_f64() * 1000.0;

        if opts.cancel.is_cancelled() {
            return Err(RoarError::cancelled());
        }

        let cw = self.cpu_weights.as_ref().expect("cpu decoder weights alive");
        let t_dec0 = Instant::now();
        let raw_tokens = decode_tdt_greedy(
            &self.pool,
            &self.hp,
            &cw.predictor,
            &cw.joint,
            &self.enc_buf[..t_valid * self.hp.enc_d_model],
            t_valid,
            boost,
            opts.cancel,
            opts.observer.as_deref_mut(),
        )?;
        timings.decode_ms += t_dec0.elapsed().as_secs_f64() * 1000.0;

        let filtered: Vec<i32> = raw_tokens
            .iter()
            .map(|t| t.id)
            .filter(|&id| !is_strippable_special(&self.tokenizer, id))
            .collect();
        let text = if filtered.is_empty() {
            String::new()
        } else {
            normalize_transcript_whitespace(&self.tokenizer.decode(&filtered))
        };
        Ok((text, filtered))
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
        self.validate_language(opts.language)?;

        let boost = if opts.vocabulary.is_empty() {
            None
        } else {
            let b = build_for_vocabulary(&self.tokenizer, opts.vocabulary, PHRASE_BOOST_SCORE);
            if b.is_empty() { None } else { Some(b) }
        };

        let mut timings = Timings::default();
        let lp = LongformParams::from_hparams(&self.hp);
        let needs_longform = self.hp.has_vad_head && !fits_one_segment(samples.len(), &lp);

        let (text, all_tokens) = if needs_longform {
            let t_vad0 = Instant::now();
            let rate = lp.sample_rate as f64;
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
                let gguf = self.gguf.as_ref().expect("gguf alive");
                let cw = self.cpu_weights.as_ref().expect("cpu weights alive");
                let probs = run_vad_block(
                    gguf,
                    &self.pool,
                    &self.hp,
                    cw,
                    &self.mel_buf.data,
                    self.mel_buf.n_frames,
                    len,
                    &mut self.cpu_enc_state,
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
                let (t, ids) = self.run_one_shot_vk(chunk, boost.as_ref(), opts, &mut timings)?;
                if !t.is_empty() {
                    texts.push(t);
                }
                toks.extend_from_slice(&ids);
            }
            (texts.join(" "), toks)
        } else {
            self.run_one_shot_vk(samples, boost.as_ref(), opts, &mut timings)?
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

impl Drop for ParakeetVulkanModel {
    fn drop(&mut self) {
        if let Some(mut ctx) = self.ctx.take() {
            if ctx.try_quiesce_in_flight(VK_QUIESCE_WAIT) {
                ctx.wait_idle();
                if let Some(es) = self.gpu_enc_state.take() {
                    es.free(&ctx);
                }
                if let Some(w) = self.gpu_weights.take() {
                    w.free(&ctx);
                }
                ctx.recycle();
            } else {
                let _ = self.gpu_enc_state.take();
                let _ = self.gpu_weights.take();
                drop(ctx);
            }
        }
    }
}

impl SpeechModel for ParakeetVulkanModel {
    fn arch_name(&self) -> &str {
        "parakeet"
    }

    fn backend(&self) -> BackendKind {
        if self.cpu_fallback.is_some() {
            BackendKind::Cpu
        } else {
            BackendKind::Vulkan
        }
    }

    fn decoder_backend(&self) -> BackendKind {
        BackendKind::Cpu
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
