//! 100% Hexagon DSP-resident OpenAI Whisper engine (`whisperSmall` & `whisper` Turbo).

pub mod model;
pub mod pack;
pub mod session;

pub use model::WhisperDspModel;

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use roar_core::audio::{MelConfig, MelFrontend, MelNormalize, MelPad};
    use roar_core::cancel::CancelCheck;
    use roar_core::gguf::{GgufArray, GgufMeta, GgufValue};
    use roar_core::text::Tokenizer;
    use roar_core::{
        BackendKind, Canceller, DetailCode, RoarResult, RunOptions, SpeechModel,
    };
    use roar_cpu::whisper::fallback::FallbackConfig;
    use roar_cpu::whisper::weights::WhisperHParams;

    use crate::fastrpc::{as_bytes, DspSlab, DspTransport};
    use crate::wire::{
        RoarDspInitIn, RoarDspInitOut, RoarWhisperDecodeBatchIn, RoarWhisperDecodeBatchOut,
        RoarWhisperDecodeIn, RoarWhisperDecodeOut, RoarWhisperEncodeIn, RoarWhisperEncodeOut,
        RoarWhisperModelDesc, ROAR_DSP_METHOD_INIT, ROAR_DSP_METHOD_SHUTDOWN,
        ROAR_DSP_METHOD_WHISPER_DECODE_BATCH, ROAR_DSP_METHOD_WHISPER_DECODE_CHUNK,
        ROAR_DSP_METHOD_WHISPER_ENCODE, ROAR_WDEC_FLAG_ALLOW_HMX, ROAR_WDEC_FLAG_FIRST_CHUNK,
        ROAR_WDEC_FLAG_RETURN_LOGITS_ONLY,
    };

    use super::WhisperDspModel;

    struct MapMeta(HashMap<String, GgufValue>);
    impl GgufMeta for MapMeta {
        fn get_kv(&self, key: &str) -> Option<&GgufValue> {
            self.0.get(key)
        }
    }

    struct MockSlab {
        data: Vec<u8>,
        log: Arc<Mutex<Vec<&'static str>>>,
        tag: &'static str,
    }

    impl DspSlab for MockSlab {
        fn as_slice(&self) -> &[u8] {
            &self.data
        }
        fn as_mut_slice(&mut self) -> &mut [u8] {
            &mut self.data
        }
        fn dsp_va(&self) -> u64 {
            self.data.as_ptr() as u64
        }
        fn len(&self) -> usize {
            self.data.len()
        }
    }

    impl Drop for MockSlab {
        fn drop(&mut self) {
            self.log.lock().unwrap().push(self.tag);
        }
    }

    #[derive(Default)]
    struct MockState {
        init_calls: usize,
        shutdown_calls: usize,
        fail_encode: bool,
        encode_calls: usize,
        encode_lane_vas: Vec<u64>,
        decode_calls: usize,
        decode_lane_vas: Vec<u64>,
        batch_calls: usize,
        batch_lane_vas: Vec<Vec<u64>>,
        batch_flags: Vec<u32>,
        logits_only_calls: usize,
        saw_drop_prev: bool,
        force_low_lp_first_tier: bool,
        batch_low_lp_lane: Option<usize>,
        batch_silence_lane: Option<usize>,
        batch_truncate_lane: Option<usize>,
        batch_report_hmx: bool,
        batch_lane_tokens: Vec<i32>,
        fail_lane_kv_bytes: Option<usize>,
        max_alloc_lane_slabs: Option<usize>,
        alloc_lane_slab_count: usize,
        cancel_after_first_decode: Option<Arc<Canceller>>,
    }

    struct MockTransport {
        state: Arc<Mutex<MockState>>,
        drop_log: Arc<Mutex<Vec<&'static str>>>,
    }

    impl Drop for MockTransport {
        fn drop(&mut self) {
            self.drop_log.lock().unwrap().push("transport");
        }
    }

    impl DspTransport for MockTransport {
        fn alloc_slab(&self, bytes: usize) -> RoarResult<Box<dyn DspSlab>> {
            let mut st = self.state.lock().unwrap();
            let is_lane_kv = st.fail_lane_kv_bytes == Some(bytes);
            if is_lane_kv
                && let Some(limit) = st.max_alloc_lane_slabs
                && st.alloc_lane_slab_count >= limit
            {
                return Err(roar_core::RoarError::new(
                    DetailCode::OutOfMemory,
                    "mock OOM",
                ));
            }
            if is_lane_kv {
                st.alloc_lane_slab_count += 1;
            }
            drop(st);
            Ok(Box::new(MockSlab {
                data: vec![0u8; bytes.max(128)],
                log: self.drop_log.clone(),
                tag: if is_lane_kv { "extra_lane_slab" } else { "slab" },
            }))
        }

        fn invoke(&self, method: u32, ins: &[&[u8]], outs: &mut [&mut [u8]]) -> RoarResult<()> {
            match method {
                ROAR_DSP_METHOD_INIT => {
                    self.state.lock().unwrap().init_calls += 1;
                    let req_vtcm = ins
                        .first()
                        .filter(|b| b.len() >= std::mem::size_of::<RoarDspInitIn>())
                        .map(|b| unsafe {
                            std::ptr::read_unaligned(b.as_ptr().cast::<RoarDspInitIn>())
                                .req_vtcm_bytes
                        })
                        .unwrap_or(0);
                    let out = RoarDspInitOut {
                        status: 0,
                        vtcm_bytes: req_vtcm.max(8 * 1024 * 1024),
                        n_threads: 4,
                        hmx_ok: 1,
                        udma_ok: 1,
                        ..RoarDspInitOut::default()
                    };
                    let bytes = as_bytes(&out);
                    outs[0][..bytes.len()].copy_from_slice(bytes);
                    Ok(())
                }
                ROAR_DSP_METHOD_SHUTDOWN => {
                    self.state.lock().unwrap().shutdown_calls += 1;
                    self.drop_log.lock().unwrap().push("shutdown");
                    Ok(())
                }
                ROAR_DSP_METHOD_WHISPER_ENCODE => {
                    let enc_in = unsafe {
                        std::ptr::read_unaligned(ins[0].as_ptr().cast::<RoarWhisperEncodeIn>())
                    };
                    let mut st = self.state.lock().unwrap();
                    if st.fail_encode {
                        return Err(roar_core::RoarError::backend("mock encode failure"));
                    }
                    st.encode_calls += 1;
                    st.encode_lane_vas.push(enc_in.lane_kv_va);
                    let out = RoarWhisperEncodeOut {
                        status: 0,
                        t_enc: 1500,
                        ..RoarWhisperEncodeOut::default()
                    };
                    let bytes = as_bytes(&out);
                    outs[0][..bytes.len()].copy_from_slice(bytes);
                    Ok(())
                }
                ROAR_DSP_METHOD_WHISPER_DECODE_BATCH => {
                    let dec_in = unsafe {
                        std::ptr::read_unaligned(ins[0].as_ptr().cast::<RoarWhisperDecodeBatchIn>())
                    };
                    let mut st = self.state.lock().unwrap();
                    st.batch_calls += 1;
                    st.batch_flags.push(dec_in.flags);
                    let n_lanes = dec_in.n_lanes as usize;
                    let mut vas = Vec::with_capacity(n_lanes);
                    for b in 0..n_lanes {
                        vas.push(dec_in.lane_kv_va[b]);
                    }
                    st.batch_lane_vas.push(vas);

                    let mut out = RoarWhisperDecodeBatchOut {
                        status: 0,
                        hmx_used: u32::from(st.batch_report_hmx),
                        ..RoarWhisperDecodeBatchOut::default()
                    };
                    let is_first = (dec_in.flags & ROAR_WDEC_FLAG_FIRST_CHUNK) != 0;
                    for b in 0..n_lanes {
                        if (dec_in.lane_active_mask & (1u32 << b)) == 0 {
                            continue;
                        }
                        if st.batch_truncate_lane == Some(b) {
                            let step_count = dec_in.max_steps.min(16) as usize;
                            let tok = st.batch_lane_tokens.get(b).copied().unwrap_or(3);
                            for s in 0..step_count {
                                out.tokens[b][s] = tok;
                                out.token_logprobs[b][s] = -0.1;
                            }
                            out.n_generated[b] = step_count as u32;
                            out.new_n_past[b] = dec_in.n_past[b]
                                + if is_first {
                                    dec_in.prompt_len[b] + (step_count.saturating_sub(1)) as u32
                                } else {
                                    step_count as u32
                                };
                            out.eos_hit[b] = 0;
                            out.sot_no_speech_prob[b] = 0.05;
                            continue;
                        }

                        let tok = st.batch_lane_tokens.get(b).copied().unwrap_or(3);
                        let is_low_lp = st.batch_low_lp_lane == Some(b);
                        let is_silence = st.batch_silence_lane == Some(b);
                        out.tokens[b][0] = tok;
                        out.token_logprobs[b][0] = if is_low_lp || is_silence { -2.5 } else { -0.1 };
                        out.tokens[b][1] = 6;
                        out.token_logprobs[b][1] = if is_low_lp || is_silence { -2.5 } else { -0.1 };
                        out.n_generated[b] = 2;
                        out.new_n_past[b] = dec_in.n_past[b] + dec_in.prompt_len[b] + 1;
                        out.eos_hit[b] = 1;
                        out.sot_no_speech_prob[b] = if is_silence { 0.95 } else { 0.05 };
                    }
                    let bytes = as_bytes(&out);
                    outs[0][..bytes.len()].copy_from_slice(bytes);
                    Ok(())
                }
                ROAR_DSP_METHOD_WHISPER_DECODE_CHUNK => {
                    let dec_in = unsafe {
                        std::ptr::read_unaligned(ins[0].as_ptr().cast::<RoarWhisperDecodeIn>())
                    };
                    let mut st = self.state.lock().unwrap();
                    st.decode_calls += 1;
                    st.decode_lane_vas.push(dec_in.lane_kv_va);
                    let is_first = (dec_in.flags & ROAR_WDEC_FLAG_FIRST_CHUNK) != 0;
                    if is_first && dec_in.prompt_len == 4 && dec_in.sot_row_idx == 0 {
                        st.saw_drop_prev = true;
                    }
                    if (dec_in.flags & ROAR_WDEC_FLAG_RETURN_LOGITS_ONLY) != 0 {
                        st.logits_only_calls += 1;
                        let out = RoarWhisperDecodeOut {
                            status: 0,
                            new_n_past: dec_in.n_past + dec_in.prompt_len,
                            logits_written_steps: 1,
                            ..RoarWhisperDecodeOut::default()
                        };
                        let bytes = as_bytes(&out);
                        outs[0][..bytes.len()].copy_from_slice(bytes);
                        // Return highest logit for "en" (token 8) during lang detect,
                        // token 4 on sampled fallback with lane_kv_va != 0,
                        // token 3 on lane 0 sampled prefill, or EOS (token 6) on step >= 1.
                        let mut logits = [0.0f32; 16];
                        if dec_in.prompt_len == 1 && is_first {
                            logits[8] = 10.0;
                        } else if is_first && dec_in.lane_kv_va != 0 {
                            logits[4] = 10.0;
                        } else if is_first {
                            logits[3] = 10.0;
                        } else {
                            logits[6] = 10.0;
                        }
                        let raw = unsafe {
                            std::slice::from_raw_parts(logits.as_ptr().cast::<u8>(), logits.len() * 4)
                        };
                        outs[1][..raw.len()].copy_from_slice(raw);
                        return Ok(());
                    }

                    let mut out = RoarWhisperDecodeOut {
                        status: 0,
                        n_generated: 2,
                        new_n_past: dec_in.n_past + dec_in.prompt_len + 1,
                        eos_hit: 1,
                        sot_no_speech_prob: 0.05,
                        ..RoarWhisperDecodeOut::default()
                    };
                    if st.force_low_lp_first_tier && !st.saw_drop_prev {
                        out.tokens[0] = 3;
                        out.token_logprobs[0] = -2.5;
                        out.tokens[1] = 6;
                        out.token_logprobs[1] = -2.5;
                    } else {
                        let tok = if dec_in.lane_kv_va != 0 { 4 } else { 3 };
                        out.tokens[0] = tok;
                        out.token_logprobs[0] = -0.1;
                        out.tokens[1] = 6;
                        out.token_logprobs[1] = -0.1;
                    }
                    if st.decode_calls == 1
                        && let Some(ref c) = st.cancel_after_first_decode
                    {
                        c.cancel(9);
                    }
                    let bytes = as_bytes(&out);
                    outs[0][..bytes.len()].copy_from_slice(bytes);
                    Ok(())
                }
                _ => Ok(()),
            }
        }

        fn is_host_sim(&self) -> bool {
            true
        }

        fn dsp_arch(&self) -> u32 {
            75
        }
    }

    fn make_mock_model(
        force_low_lp_first_tier: bool,
        cancel_after_first_decode: Option<Arc<Canceller>>,
    ) -> (WhisperDspModel, Arc<Mutex<MockState>>, Arc<Mutex<Vec<&'static str>>>) {
        let mut map = HashMap::new();
        map.insert("tokenizer.ggml.model".into(), GgufValue::String("gpt2".into()));
        map.insert(
            "tokenizer.ggml.tokens".into(),
            GgufValue::Array(GgufArray::String(vec![
                "!".into(),
                "Ġ".into(),
                "h".into(),
                "Ġhello".into(),
                "Ġworld".into(),
                "<|startofprev|>".into(),
                "<|endoftext|>".into(),
                "<|startoftranscript|>".into(),
                "<|en|>".into(),
                "<|transcribe|>".into(),
                "<|nospeech|>".into(),
                "<|notimestamps|>".into(),
                "<|0.00|>".into(),
                "a".into(),
                "b".into(),
                "c".into(),
            ])),
        );
        map.insert("tokenizer.ggml.merges".into(), GgufValue::Array(GgufArray::String(vec![])));
        map.insert("tokenizer.ggml.eos_token_id".into(), GgufValue::I32(6));
        let tokenizer = Tokenizer::from_meta(&MapMeta(map)).unwrap();

        let mel = MelFrontend::new(MelConfig {
            n_mels: 80,
            n_fft: 400,
            win_length: 400,
            hop_length: 160,
            pre_emphasis: 0.0,
            f_min: 0.0,
            f_max: 8000.0,
            periodic_window: true,
            normalize: MelNormalize::WhisperLogMel,
            pad: MelPad::Reflect,
            filterbank: Vec::new(),
            window: Vec::new(),
        })
        .unwrap();

        let hp = WhisperHParams {
            enc_n_layers: 1,
            enc_d_model: 32,
            enc_n_heads: 2,
            enc_head_dim: 16,
            enc_ffn_dim: 64,
            enc_num_mel_bins: 80,
            enc_max_source_positions: 1500,
            dec_n_layers: 1,
            dec_d_model: 32,
            dec_n_heads: 2,
            dec_head_dim: 16,
            dec_ffn_dim: 64,
            dec_max_target_positions: 64,
            dec_vocab_size: 16,
            decoder_start_token_id: 7,
            no_timestamps_token_id: 11,
            sot_token_id: 7,
            transcribe_token_id: 9,
            translate_token_id: 9,
            prev_sot_token_id: 5,
            suppress_tokens: vec![],
            begin_suppress_tokens: vec![],
            cap_lang_detect: true,
            cap_translate: false,
            fe_num_mels: 80,
            fe_sample_rate: 16000,
            fe_n_fft: 400,
            fe_win_length: 400,
            fe_hop_length: 160,
            fe_n_samples: 480_000,
            fe_nb_max_frames: 3000,
        };

        let drop_log = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::new(Mutex::new(MockState {
            force_low_lp_first_tier,
            cancel_after_first_decode,
            ..MockState::default()
        }));
        let transport: Arc<dyn DspTransport> = Arc::new(MockTransport {
            state: state.clone(),
            drop_log: drop_log.clone(),
        });
        let w_slab = Box::new(MockSlab {
            data: vec![0u8; 128],
            log: drop_log.clone(),
            tag: "weight_slab",
        });
        let s_slab = Box::new(MockSlab {
            data: vec![0u8; 128],
            log: drop_log.clone(),
            tag: "session_slab",
        });
        let desc = RoarWhisperModelDesc {
            eos_id: 6,
            no_speech_id: 10,
            timestamp_begin: 12,
            ..RoarWhisperModelDesc::default()
        };

        let model = WhisperDspModel::from_parts_for_test(
            hp,
            mel,
            tokenizer,
            vec!["en".into()],
            vec![8],
            6,
            16,
            desc,
            vec![w_slab],
            s_slab,
            transport,
        );
        (model, state, drop_log)
    }

    #[test]
    fn capabilities_lang_validation_prompt_fallback_and_drop_order() {
        let (mut model, state, drop_log) = make_mock_model(true, None);
        model.lease.set_keep_npu_override(Some(false));
        assert_eq!(model.backend(), BackendKind::Hexagon);
        assert_eq!(model.decoder_backend(), BackendKind::Hexagon);
        assert!(model.capabilities().supports_prompt);
        assert!(model.capabilities().supports_lang_detect);
        assert!(model.capabilities().is_whisper);
        assert!(!model.capabilities().supports_vocabulary);

        let pcm = vec![0.05f32; 1600];

        // Invalid language fails fast before touching DSP.
        let mut bad_opts = RunOptions {
            language: Some("zz"),
            ..RunOptions::default()
        };
        assert_eq!(
            model.transcribe(&pcm, &mut bad_opts).unwrap_err().detail,
            DetailCode::UnsupportedLanguage
        );
        assert_eq!(state.lock().unwrap().encode_calls, 0);

        // Prompt triggers drop_prev fallback tier while reusing the single encode/Cross-KV.
        let mut opts = RunOptions {
            prompt: Some("hello"),
            ..RunOptions::default()
        };
        let out = model.transcribe(&pcm, &mut opts).unwrap();
        assert_eq!(out.detail, DetailCode::Ok);
        assert_eq!(out.language.as_deref(), Some("en"));
        assert_eq!(out.token_ids, vec![3]);
        assert!(!model.lease.is_active());
        {
            let st = state.lock().unwrap();
            assert_eq!(st.encode_calls, 1, "cross-KV must be reused across retries");
            assert_eq!(st.logits_only_calls, 1, "lang detect uses 1-step logits-only");
            assert!(st.saw_drop_prev, "must retry with prompt-free tier");
            assert_eq!(st.init_calls, 1);
            assert_eq!(st.shutdown_calls, 1);
        }

        // Strict drop order: shutdown -> slabs -> transport.
        drop(model);
        let events = drop_log.lock().unwrap().clone();
        assert_eq!(events.first().copied(), Some("shutdown"));
        assert_eq!(events.last().copied(), Some("transport"));
        let transport_pos = events.iter().position(|&e| e == "transport").unwrap();
        for (i, &e) in events.iter().enumerate() {
            if e.ends_with("slab") {
                assert!(i < transport_pos, "slab dropped after transport: {events:?}");
            }
        }
    }

    #[test]
    fn sampled_temperature_tier_and_cancellation() {
        let (mut model, state, _) = make_mock_model(false, None);
        model.lease.set_keep_npu_override(Some(false));
        model.set_fallback_config(FallbackConfig {
            temperature: 0.4,
            temperature_inc: 0.0,
            seed: 42,
            ..FallbackConfig::default()
        });
        let pcm = vec![0.05f32; 1600];
        let mut opts = RunOptions {
            language: Some("en"),
            ..RunOptions::default()
        };
        let out = model.transcribe(&pcm, &mut opts).unwrap();
        assert_eq!(out.token_ids, vec![3]);
        assert!(state.lock().unwrap().logits_only_calls >= 2);

        let canceller = Arc::new(Canceller::new());
        let (mut model2, _, _) = make_mock_model(false, Some(canceller.clone()));
        model2.lease.set_keep_npu_override(Some(false));
        let mut opts2 = RunOptions {
            language: Some("en"),
            cancel: CancelCheck::new(Some(canceller.as_ref()), 9),
            ..RunOptions::default()
        };
        // First chunk calls decode once (cancelling) and succeeds if EOS hit on first chunk;
        // verify pre-cancelled token always fails fast.
        canceller.cancel(9);
        assert_eq!(
            model2.transcribe(&pcm, &mut opts2).unwrap_err().detail,
            DetailCode::Cancelled
        );
    }

    #[test]
    fn multilane_batch_stitching_silence_truncation_and_drop_order() {
        let (mut model, state, drop_log) = make_mock_model(false, None);
        model.lease.set_keep_npu_override(Some(false));
        let lane_kv_bytes = super::pack::compute_whisper_lane_kv_slab_bytes(&WhisperHParams {
            enc_n_layers: 1,
            enc_d_model: 32,
            enc_n_heads: 2,
            enc_head_dim: 16,
            enc_ffn_dim: 64,
            enc_num_mel_bins: 80,
            enc_max_source_positions: 1500,
            dec_n_layers: 1,
            dec_d_model: 32,
            dec_n_heads: 2,
            dec_head_dim: 16,
            dec_ffn_dim: 64,
            dec_max_target_positions: 64,
            dec_vocab_size: 16,
            decoder_start_token_id: 7,
            no_timestamps_token_id: 11,
            sot_token_id: 7,
            transcribe_token_id: 9,
            translate_token_id: 9,
            prev_sot_token_id: 5,
            suppress_tokens: vec![],
            begin_suppress_tokens: vec![],
            cap_lang_detect: true,
            cap_translate: false,
            fe_num_mels: 80,
            fe_sample_rate: 16000,
            fe_n_fft: 400,
            fe_win_length: 400,
            fe_hop_length: 160,
            fe_n_samples: 480_000,
            fe_nb_max_frames: 3000,
        });
        model.set_max_lanes(4);
        model.set_batch_hmx(true);
        model.set_fallback_config(FallbackConfig {
            max_new_tokens: 4,
            ..FallbackConfig::default()
        });
        {
            let mut st = state.lock().unwrap();
            // All tokens < eos_id (6) and < timestamp_begin (12) so they survive text filtering.
            st.batch_lane_tokens = vec![0, 1, 2, 3];
            st.batch_silence_lane = Some(1);
            st.batch_truncate_lane = Some(2);
            st.batch_report_hmx = true;
            st.fail_lane_kv_bytes = Some(lane_kv_bytes);
        }

        // 100 s audio -> 4 pause-cut windows (10,000 frames / 2750 target = 4 windows).
        let pcm = vec![0.05f32; 16_000 * 100];
        let mut opts = RunOptions {
            language: Some("en"),
            ..RunOptions::default()
        };
        let out = model.transcribe(&pcm, &mut opts).unwrap();
        assert_eq!(out.detail, DetailCode::OutputTruncated);
        // Lane 0 -> [0], Lane 1 -> skipped (silence), Lane 2 -> [2; 4] (truncated), Lane 3 -> [3].
        assert_eq!(out.token_ids, vec![0, 2, 2, 2, 2, 3]);

        {
            let st = state.lock().unwrap();
            assert_eq!(st.encode_calls, 4);
            assert_eq!(st.encode_lane_vas[0], 0, "lane 0 uses session_slab");
            for slot in 1..4 {
                assert_ne!(
                    st.encode_lane_vas[slot], 0,
                    "lane {slot} must use non-zero extra lane slab VA"
                );
            }
            assert_eq!(st.batch_calls, 1);
            assert_eq!(st.batch_lane_vas[0][0], 0);
            for slot in 1..4 {
                assert_eq!(st.batch_lane_vas[0][slot], st.encode_lane_vas[slot]);
            }
            assert_ne!(
                st.batch_flags[0] & ROAR_WDEC_FLAG_ALLOW_HMX,
                0,
                "batch_hmx=true must set ROAR_WDEC_FLAG_ALLOW_HMX"
            );
            assert_eq!(st.decode_calls, 0, "no fallback retries expected");
        }

        // Strict drop order: shutdown -> extra_lane_slab(s)/slabs -> transport.
        drop(model);
        let events = drop_log.lock().unwrap().clone();
        assert_eq!(events.first().copied(), Some("shutdown"));
        assert_eq!(events.last().copied(), Some("transport"));
        let transport_pos = events.iter().position(|&e| e == "transport").unwrap();
        let extra_drops = events
            .iter()
            .enumerate()
            .filter(|&(_, &e)| e == "extra_lane_slab")
            .count();
        assert_eq!(extra_drops, 3, "expected 3 extra lane slabs dropped: {events:?}");
        for (i, &e) in events.iter().enumerate() {
            if e.ends_with("slab") {
                assert!(i < transport_pos, "slab dropped after transport: {events:?}");
            }
        }
    }

    #[test]
    fn multilane_per_lane_fallback_targets_lane_kv_without_reencode() {
        let (mut model, state, _) = make_mock_model(false, None);
        model.lease.set_keep_npu_override(Some(false));
        model.set_max_lanes(4);
        model.set_fallback_config(FallbackConfig {
            temperature: 0.0,
            temperature_inc: 0.2,
            seed: 42,
            ..FallbackConfig::default()
        });
        {
            let mut st = state.lock().unwrap();
            st.batch_lane_tokens = vec![0, 1, 2, 3];
            st.batch_low_lp_lane = Some(2);
        }

        let pcm = vec![0.05f32; 16_000 * 100];
        let mut opts = RunOptions {
            language: Some("en"),
            ..RunOptions::default()
        };
        let out = model.transcribe(&pcm, &mut opts).unwrap();
        assert_eq!(out.detail, DetailCode::Ok);
        // Lane 2 retries via sampled tier (RETURN_LOGITS_ONLY) returning token 4 when lane_kv_va != 0.
        assert_eq!(out.token_ids, vec![0, 1, 4, 3]);

        let st = state.lock().unwrap();
        assert_eq!(st.encode_calls, 4, "zero re-encodes on per-lane fallback retry");
        assert_eq!(st.batch_calls, 1);
        assert_eq!(st.decode_calls, 2, "only failing lane 2 should retry (prefill + EOS step)");
        assert_eq!(st.decode_lane_vas[0], st.encode_lane_vas[2]);
        assert_eq!(st.decode_lane_vas[1], st.encode_lane_vas[2]);
    }

    #[test]
    fn multilane_oom_caps_batch_and_falls_back_gracefully() {
        let lane_kv_bytes = super::pack::compute_whisper_lane_kv_slab_bytes(&WhisperHParams {
            enc_n_layers: 1,
            enc_d_model: 32,
            enc_n_heads: 2,
            enc_head_dim: 16,
            enc_ffn_dim: 64,
            enc_num_mel_bins: 80,
            enc_max_source_positions: 1500,
            dec_n_layers: 1,
            dec_d_model: 32,
            dec_n_heads: 2,
            dec_head_dim: 16,
            dec_ffn_dim: 64,
            dec_max_target_positions: 64,
            dec_vocab_size: 16,
            decoder_start_token_id: 7,
            no_timestamps_token_id: 11,
            sot_token_id: 7,
            transcribe_token_id: 9,
            translate_token_id: 9,
            prev_sot_token_id: 5,
            suppress_tokens: vec![],
            begin_suppress_tokens: vec![],
            cap_lang_detect: true,
            cap_translate: false,
            fe_num_mels: 80,
            fe_sample_rate: 16000,
            fe_n_fft: 400,
            fe_win_length: 400,
            fe_hop_length: 160,
            fe_n_samples: 480_000,
            fe_nb_max_frames: 3000,
        });

        // Case A: only 1 extra lane slab succeeds -> caps to B=2 (2 waves for 4 windows).
        let (mut model_b2, state_b2, _) = make_mock_model(false, None);
        model_b2.lease.set_keep_npu_override(Some(false));
        model_b2.set_max_lanes(4);
        {
            let mut st = state_b2.lock().unwrap();
            st.fail_lane_kv_bytes = Some(lane_kv_bytes);
            st.max_alloc_lane_slabs = Some(1);
            st.batch_lane_tokens = vec![0, 1, 2, 3];
        }
        let pcm = vec![0.05f32; 16_000 * 100];
        let mut opts = RunOptions {
            language: Some("en"),
            ..RunOptions::default()
        };
        let out_b2 = model_b2.transcribe(&pcm, &mut opts).unwrap();
        assert_eq!(out_b2.detail, DetailCode::Ok);
        assert_eq!(out_b2.token_ids, vec![0, 1, 0, 1]);
        assert_eq!(state_b2.lock().unwrap().batch_calls, 2);

        // Case B: 0 extra lane slabs succeed -> falls back cleanly to single-lane loop.
        let (mut model_b1, state_b1, _) = make_mock_model(false, None);
        model_b1.lease.set_keep_npu_override(Some(false));
        model_b1.set_max_lanes(4);
        {
            let mut st = state_b1.lock().unwrap();
            st.fail_lane_kv_bytes = Some(lane_kv_bytes);
            st.max_alloc_lane_slabs = Some(0);
        }
        let out_b1 = model_b1.transcribe(&pcm, &mut opts).unwrap();
        assert_eq!(out_b1.detail, DetailCode::Ok);
        let st = state_b1.lock().unwrap();
        assert_eq!(st.batch_calls, 0, "must fall back to single-lane when no extra slab");
        assert!(st.decode_calls >= 1);
    }

    #[test]
    fn lease_yield_cycles_fast_fail_error_and_keep_npu() {
        let (mut model, state, _) = make_mock_model(false, None);
        model.lease.set_keep_npu_override(Some(false));
        let pcm = vec![0.05f32; 1600];

        // Empty PCM and pre-cancelled fast-fail do not wake NPU.
        let mut opts = RunOptions {
            language: Some("en"),
            ..RunOptions::default()
        };
        assert!(model.transcribe(&[], &mut opts).is_err());
        let canceller = Canceller::new();
        canceller.cancel(5);
        let mut cancel_opts = RunOptions {
            language: Some("en"),
            cancel: CancelCheck::new(Some(&canceller), 5),
            ..RunOptions::default()
        };
        assert_eq!(
            model.transcribe(&pcm, &mut cancel_opts).unwrap_err().detail,
            DetailCode::Cancelled
        );
        assert_eq!(state.lock().unwrap().init_calls, 0);
        assert!(!model.lease.is_active());

        // Two consecutive calls acquire and yield each cycle.
        for cycle in 1..=2 {
            let out = model.transcribe(&pcm, &mut opts).unwrap();
            assert_eq!(out.token_ids, vec![3]);
            assert!(!model.lease.is_active());
            let st = state.lock().unwrap();
            assert_eq!(st.init_calls, cycle);
            assert_eq!(st.shutdown_calls, cycle);
        }

        // Encode failure still yields.
        state.lock().unwrap().fail_encode = true;
        assert!(model.transcribe(&pcm, &mut opts).is_err());
        assert!(!model.lease.is_active());
        assert_eq!(state.lock().unwrap().init_calls, 3);
        assert_eq!(state.lock().unwrap().shutdown_calls, 3);
        state.lock().unwrap().fail_encode = false;

        // keep_npu=true stays active across calls and shuts down on Drop.
        model.lease.set_keep_npu_override(Some(true));
        model.transcribe(&pcm, &mut opts).unwrap();
        assert!(model.lease.is_active());
        model.transcribe(&pcm, &mut opts).unwrap();
        assert!(model.lease.is_active());
        assert_eq!(state.lock().unwrap().init_calls, 4);
        assert_eq!(state.lock().unwrap().shutdown_calls, 3);
        drop(model);
        assert_eq!(state.lock().unwrap().shutdown_calls, 4);
    }
}
