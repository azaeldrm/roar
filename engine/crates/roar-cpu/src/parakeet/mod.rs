//! Pure-Rust CPU reference oracle for Parakeet TDT (`parakeetUltra` & `parakeet110m`).

pub mod decoder;
pub mod encoder;
pub mod longform;
pub mod weights;

use std::time::Instant;

use roar_core::audio::{drop_padding_frame, read_mel_config, Mel, MelFrontend, MelPad};
use roar_core::gguf::GgufFile;
use roar_core::text::{build_for_vocabulary, Tokenizer};
use roar_core::{
    BackendKind, DetailCode, ModelCapabilities, RoarError, RoarResult, RunOptions, SpeechModel,
    Timings, TranscribeOutput,
};

use crate::pool::CpuPool;

use decoder::decode_tdt_greedy;
use encoder::{run_encoder, run_vad_block, EncoderState};
use longform::{fits_one_segment, pause_segments, speech_regions, LongformParams};
use weights::{read_hparams, HParams, ParakeetWeights};

/// Vocabulary boost logit bonus (`parakeet/model.cpp:922`).
const PHRASE_BOOST_SCORE: f32 = 3.0;

/// True for multilingual language-tag SentencePiece pieces like `<en-US>`.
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

/// Collapse runs of ASCII spaces to one and trim both ends (`parakeet/model.cpp:818`).
pub fn normalize_transcript_whitespace(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = false;
    for ch in s.chars() {
        let is_space = ch == ' ';
        if is_space && prev_space {
            continue;
        }
        out.push(ch);
        prev_space = is_space;
    }
    out.trim_matches(' ').to_string()
}

/// Pure-Rust CPU engine for Parakeet TDT (`parakeet110m` & `parakeetUltra`).
pub struct ParakeetModel {
    gguf: GgufFile,
    hp: HParams,
    mel: MelFrontend,
    tokenizer: Tokenizer,
    pool: CpuPool,
    weights: ParakeetWeights,
    mel_buf: Mel,
    enc_buf: Vec<f32>,
    enc_state: EncoderState,
}

impl ParakeetModel {
    pub fn load(gguf: GgufFile, threads: usize) -> RoarResult<Self> {
        let hp = read_hparams(&gguf)?;
        let mut mel_cfg = read_mel_config(&gguf)?;
        // parakeet/model.cpp:635 overrides pad_mode to "constant" (zero padding).
        mel_cfg.pad = MelPad::Zero;
        let mel = MelFrontend::new(mel_cfg)?;
        let tokenizer = Tokenizer::from_meta(&gguf)?;
        let weights = ParakeetWeights::load(&gguf, &hp)?;
        let pool = CpuPool::new(threads);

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
        })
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

    fn run_one_shot(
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

        let t_enc0 = Instant::now();
        let t_valid = run_encoder(
            &self.gguf,
            &self.pool,
            &self.hp,
            &self.weights,
            &self.mel_buf.data,
            n_frames,
            samples.len(),
            &mut self.enc_state,
            &mut self.enc_buf,
            opts.cancel,
            opts.observer.as_deref_mut(),
        )?;
        timings.encode_ms += t_enc0.elapsed().as_secs_f64() * 1000.0;

        if opts.cancel.is_cancelled() {
            return Err(RoarError::cancelled());
        }

        let t_dec0 = Instant::now();
        let raw_tokens = decode_tdt_greedy(
            &self.pool,
            &self.hp,
            &self.weights.predictor,
            &self.weights.joint,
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
}

impl SpeechModel for ParakeetModel {
    fn arch_name(&self) -> &str {
        "parakeet"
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
                let probs = run_vad_block(
                    &self.gguf,
                    &self.pool,
                    &self.hp,
                    &self.weights,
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
                let (t, ids) = self.run_one_shot(chunk, boost.as_ref(), opts, &mut timings)?;
                if !t.is_empty() {
                    texts.push(t);
                }
                toks.extend_from_slice(&ids);
            }
            (texts.join(" "), toks)
        } else {
            self.run_one_shot(samples, boost.as_ref(), opts, &mut timings)?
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

#[cfg(test)]
mod tests {
    use super::decoder::{lstm_layer_step, tdt_advance};
    use super::encoder::{fill_rel_pos_emb, layer_norm_rows, rel_shift_2d};
    use super::longform::{next_cut, pauses_from_speech, speech_regions, LongformParams};
    use super::weights::{fold_batch_norm, linear_f16_fast, LstmLayerWeights, OwnedLinear};
    use super::{is_lang_tag_piece, normalize_transcript_whitespace};
    use crate::pool::CpuPool;
    use roar_core::gguf::quant::{f16_to_f32, f32_to_f16};

    #[test]
    fn layer_norm_matches_reference() {
        let x = [1.0f32, 2.0, 3.0, 4.0, -2.0, 0.0, 2.0, 4.0];
        let g = [1.0f32, 2.0, 0.5, -1.0];
        let b = [0.1f32, -0.2, 0.3, 0.4];
        let mut out = [0.0f32; 8];
        layer_norm_rows(&x, &g, &b, 1e-5, 2, 4, &mut out);

        // Row 0: mean=2.5, var=1.25
        let mean0 = 2.5f64;
        let inv0 = 1.0 / (1.25f64 + 1e-5).sqrt();
        for c in 0..4 {
            let exp = ((f64::from(x[c]) - mean0) * inv0) as f32 * g[c] + b[c];
            assert!((out[c] - exp).abs() < 1e-5, "c={c}: {} vs {exp}", out[c]);
        }
    }

    #[test]
    fn sinusoidal_rel_pos_and_rel_shift() {
        let mut pos = Vec::new();
        fill_rel_pos_emb(8, 5, 2, &mut pos);
        // Center row (i=2, offset=0): sin(0)=0, cos(0)=1 repeated.
        for k in 0..4 {
            assert!((pos[2 * 8 + 2 * k] - 0.0).abs() < 1e-6);
            assert!((pos[2 * 8 + 2 * k + 1] - 1.0).abs() < 1e-6);
        }
        // Antisymmetry of sin and symmetry of cos for +1 vs -1.
        for k in 0..4 {
            assert!((pos[8 + 2 * k] + pos[3 * 8 + 2 * k]).abs() < 1e-6);
            assert!((pos[8 + 2 * k + 1] - pos[3 * 8 + 2 * k + 1]).abs() < 1e-6);
        }

        // rel_shift_2d for T_q = T_kv = 3, pos_len = 5:
        // out[q, k] = in[q, k - q + 2]
        let scores: Vec<f32> = (0..15).map(|i| i as f32).collect();
        let shifted = rel_shift_2d(&scores, 5, 3, 3);
        assert_eq!(shifted, vec![2.0, 3.0, 4.0, 6.0, 7.0, 8.0, 10.0, 11.0, 12.0]);
    }

    #[test]
    fn fast_linear_f16_matches_scalar() {
        let pool = CpuPool::new(4);
        let (m, k, n) = (7usize, 37usize, 13usize);
        let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.13).sin()).collect();
        let mut w_bytes = Vec::with_capacity(n * k * 2);
        let mut w_f32 = Vec::with_capacity(n * k);
        for i in 0..n * k {
            let bits = f32_to_f16(((i as f32) * 0.07).cos());
            w_bytes.extend_from_slice(&bits.to_le_bytes());
            w_f32.push(f16_to_f32(bits));
        }
        let bias: Vec<f32> = (0..n).map(|i| (i as f32 - 6.0) * 0.1).collect();

        let mut fast = vec![0.0f32; m * n];
        linear_f16_fast(&pool, &x, &w_bytes, Some(&bias), m, k, n, &mut fast);

        for mi in 0..m {
            for ni in 0..n {
                let mut acc = bias[ni];
                for ki in 0..k {
                    acc += x[mi * k + ki] * w_f32[ni * k + ki];
                }
                assert!(
                    (fast[mi * n + ni] - acc).abs() < 1e-4,
                    "({mi},{ni}): {} vs {acc}",
                    fast[mi * n + ni]
                );
            }
        }
    }

    #[test]
    fn batch_norm_folding_matches_eval() {
        let w = [2.0f32, -0.5];
        let b = [0.3f32, 1.0];
        let rm = [1.0f32, -2.0];
        let rv = [3.0f32, 8.0];
        let eps = 1e-5;
        let (alpha, beta) = fold_batch_norm(&w, &b, &rm, &rv, eps);
        for c in 0..2 {
            let x = 4.2f32;
            let eval = (x - rm[c]) / (rv[c] + eps).sqrt() * w[c] + b[c];
            let folded = x * alpha[c] + beta[c];
            assert!((eval - folded).abs() < 1e-5);
        }
    }

    #[test]
    fn lstm_cell_step_matches_formula() {
        let pool = CpuPool::new(1);
        let h = 2usize;
        let wx = vec![0.1f32; 4 * h * h];
        let wh = vec![-0.05f32; 4 * h * h];
        let lw = LstmLayerWeights {
            wx: OwnedLinear::from_f32(wx.clone(), h, 4 * h),
            wh: OwnedLinear::from_f32(wh.clone(), h, 4 * h),
            b: vec![0.2, -0.1, 0.3, 0.0, 0.4, 0.5, -0.2, 0.1],
        };
        let x = [0.5f32, -0.3];
        let ph = [0.2f32, 0.7];
        let pc = [-0.4f32, 0.6];
        let mut gx = [0.0f32; 8];
        let mut gh = [0.0f32; 8];
        let mut nh = [0.0f32; 2];
        let mut nc = [0.0f32; 2];
        lstm_layer_step(&pool, &lw, &x, &ph, &pc, h, &mut gx, &mut gh, &mut nh, &mut nc);

        let sig = |v: f32| 1.0 / (1.0 + (-v).exp());
        for k in 0..h {
            let gate = |g: usize| {
                let r = g * h + k;
                let mut s = lw.b[r];
                for j in 0..h {
                    s += wx[r * h + j] * x[j] + wh[r * h + j] * ph[j];
                }
                s
            };
            let exp_c = sig(gate(1)) * pc[k] + sig(gate(0)) * gate(2).tanh();
            let exp_h = sig(gate(3)) * exp_c.tanh();
            assert!((nc[k] - exp_c).abs() < 1e-6);
            assert!((nh[k] - exp_h).abs() < 1e-6);
        }
    }

    #[test]
    fn tdt_advance_per_frame_and_global() {
        // Per-frame: blank + duration 0 fast-forwards by max_symbols - 1.
        let (mut step, mut nsym, mut rem, mut iter) = (0usize, 0i32, 0i64, 1usize);
        tdt_advance(&mut step, &mut nsym, &mut rem, &mut iter, 1000, true, 0, 10, false);
        assert_eq!((step, nsym, iter), (1, 0, 10));

        // Per-frame: non-blank + duration 2 resets nsym and advances step by 2.
        nsym = 5;
        tdt_advance(&mut step, &mut nsym, &mut rem, &mut iter, 1000, false, 2, 10, false);
        assert_eq!((step, nsym), (3, 0));

        // Global budget: blank + duration 0 advances step by 1 and decrements budget.
        let (mut step, mut nsym, mut rem, mut iter) = (0usize, 0i32, 50i64, 1usize);
        tdt_advance(&mut step, &mut nsym, &mut rem, &mut iter, 1000, true, 0, 10, true);
        assert_eq!((step, rem), (1, 49));
        // Global budget: non-blank + duration 0 stays on frame and decrements budget.
        tdt_advance(&mut step, &mut nsym, &mut rem, &mut iter, 1000, false, 0, 10, true);
        assert_eq!((step, rem), (1, 48));
    }

    #[test]
    fn longform_and_text_helpers() {
        let lp = LongformParams {
            sample_rate: 16000,
            frame_seconds: 0.08,
            speech_threshold: 0.5,
            min_speech_seconds: 0.1,
            min_gap_seconds: 0.1,
            max_segment_seconds: 30.0,
            min_segment_seconds: 1.0,
            min_pause_seconds: 0.2,
            scan_block_seconds: 120.0,
            boundary_window_secs: 0.1,
            min_tail_seconds: 0.5,
            min_feature_samples: 320,
        };
        let mut probs = vec![0.0f32; 20];
        probs[2..5].fill(0.9);
        probs[10..15].fill(0.8);
        let speech = speech_regions(&probs, &lp);
        assert_eq!(speech.len(), 2);
        let pauses = pauses_from_speech(speech, 1.6, &lp);
        assert_eq!(pauses.len(), 2);
        let cut = next_cut(&pauses, &lp);
        assert!((cut - 1.4).abs() < 1e-6);

        assert!(is_lang_tag_piece("<en-US>"));
        assert!(!is_lang_tag_piece("<unk>"));
        assert_eq!(normalize_transcript_whitespace("  hello   world  "), "hello world");
    }
}
