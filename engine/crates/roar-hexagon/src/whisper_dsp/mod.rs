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
        RoarWhisperDecodeIn, RoarWhisperDecodeOut, RoarWhisperEncodeOut, RoarWhisperModelDesc,
        ROAR_DSP_METHOD_SHUTDOWN, ROAR_DSP_METHOD_WHISPER_DECODE_CHUNK,
        ROAR_DSP_METHOD_WHISPER_ENCODE, ROAR_WDEC_FLAG_FIRST_CHUNK,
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

    struct MockState {
        encode_calls: usize,
        decode_calls: usize,
        logits_only_calls: usize,
        saw_drop_prev: bool,
        force_low_lp_first_tier: bool,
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
            Ok(Box::new(MockSlab {
                data: vec![0u8; bytes.max(128)],
                log: self.drop_log.clone(),
                tag: "slab",
            }))
        }

        fn invoke(&self, method: u32, ins: &[&[u8]], outs: &mut [&mut [u8]]) -> RoarResult<()> {
            match method {
                ROAR_DSP_METHOD_SHUTDOWN => {
                    self.drop_log.lock().unwrap().push("shutdown");
                    Ok(())
                }
                ROAR_DSP_METHOD_WHISPER_ENCODE => {
                    self.state.lock().unwrap().encode_calls += 1;
                    let out = RoarWhisperEncodeOut {
                        status: 0,
                        t_enc: 1500,
                        ..RoarWhisperEncodeOut::default()
                    };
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
                        // Return highest logit for "en" (token 8) during lang detect or EOS (token 6) during sampling
                        let mut logits = [0.0f32; 16];
                        if dec_in.prompt_len == 1 && is_first {
                            logits[8] = 10.0;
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
                        out.tokens[0] = 3;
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
            encode_calls: 0,
            decode_calls: 0,
            logits_only_calls: 0,
            saw_drop_prev: false,
            force_low_lp_first_tier,
            cancel_after_first_decode,
        }));
        let transport = Box::new(MockTransport {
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
        {
            let st = state.lock().unwrap();
            assert_eq!(st.encode_calls, 1, "cross-KV must be reused across retries");
            assert_eq!(st.logits_only_calls, 1, "lang detect uses 1-step logits-only");
            assert!(st.saw_drop_prev, "must retry with prompt-free tier");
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
}
