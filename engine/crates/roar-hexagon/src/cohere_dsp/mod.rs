pub mod model;
pub mod session;

pub use model::CohereDspModel;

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
    use roar_cpu::cohere::weights::HParams;

    use crate::fastrpc::{DspSlab, DspTransport};
    use crate::wire::{
        RoarCohereDecodeIn, RoarCohereDecodeOut, RoarCohereEncodeOut, RoarCohereModelDesc,
        RoarDspInitIn, RoarDspInitOut, ROAR_DEC_FLAG_FIRST_CHUNK, ROAR_DEC_FLAG_UPLOAD_BOOST,
        ROAR_DEC_FLAG_USE_BOOST, ROAR_DSP_METHOD_COHERE_DECODE_CHUNK,
        ROAR_DSP_METHOD_COHERE_ENCODE, ROAR_DSP_METHOD_INIT, ROAR_DSP_METHOD_SHUTDOWN,
    };

    use super::CohereDspModel;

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
        init_calls: usize,
        shutdown_calls: usize,
        decode_calls: usize,
        fail_encode: bool,
        saw_first_chunk: bool,
        saw_boost_upload: bool,
        saw_boost_use: bool,
        cancel_after_first: Option<Arc<Canceller>>,
        chunks: Vec<(Vec<i32>, bool)>, // (tokens, eos_hit)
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
                    let bytes = crate::fastrpc::as_bytes(&out);
                    outs[0][..bytes.len()].copy_from_slice(bytes);
                    Ok(())
                }
                ROAR_DSP_METHOD_SHUTDOWN => {
                    self.state.lock().unwrap().shutdown_calls += 1;
                    self.drop_log.lock().unwrap().push("shutdown");
                    Ok(())
                }
                ROAR_DSP_METHOD_COHERE_ENCODE => {
                    if self.state.lock().unwrap().fail_encode {
                        return Err(roar_core::RoarError::backend("mock encode failure"));
                    }
                    let out = RoarCohereEncodeOut {
                        status: 0,
                        t_valid: 16,
                        ..RoarCohereEncodeOut::default()
                    };
                    let bytes = crate::fastrpc::as_bytes(&out);
                    outs[0][..bytes.len()].copy_from_slice(bytes);
                    Ok(())
                }
                ROAR_DSP_METHOD_COHERE_DECODE_CHUNK => {
                    let dec_in = unsafe {
                        std::ptr::read_unaligned(ins[0].as_ptr().cast::<RoarCohereDecodeIn>())
                    };
                    let mut st = self.state.lock().unwrap();
                    let idx = st.decode_calls;
                    st.decode_calls += 1;
                    if dec_in.flags & ROAR_DEC_FLAG_FIRST_CHUNK != 0 {
                        st.saw_first_chunk = true;
                    }
                    if dec_in.flags & ROAR_DEC_FLAG_UPLOAD_BOOST != 0 {
                        st.saw_boost_upload = true;
                        assert_eq!(ins.len(), 3, "expected PhraseBoost trie in ins[2]");
                        assert!(ins[2].len() >= 16);
                    }
                    if dec_in.flags & ROAR_DEC_FLAG_USE_BOOST != 0 {
                        st.saw_boost_use = true;
                    }
                    let (toks, eos) = st.chunks.get(idx).cloned().unwrap_or((vec![], true));
                    let mut dec_out = RoarCohereDecodeOut {
                        status: 0,
                        n_generated: toks.len() as u32,
                        new_n_past: dec_in.n_past
                            + if dec_in.flags & ROAR_DEC_FLAG_FIRST_CHUNK != 0 {
                                dec_in.prompt_len + toks.len() as u32
                            } else {
                                1 + toks.len() as u32
                            },
                        new_boost_state: (idx + 1) as u32,
                        eos_hit: u32::from(eos),
                        ..RoarCohereDecodeOut::default()
                    };
                    for (i, &t) in toks.iter().enumerate() {
                        dec_out.tokens[i] = t;
                    }
                    if idx == 0
                        && let Some(ref c) = st.cancel_after_first
                    {
                        c.cancel(7);
                    }
                    let bytes = crate::fastrpc::as_bytes(&dec_out);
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

    fn make_test_model(
        chunks: Vec<(Vec<i32>, bool)>,
        cancel_after_first: Option<Arc<Canceller>>,
    ) -> (CohereDspModel, Arc<Mutex<MockState>>, Arc<Mutex<Vec<&'static str>>>) {
        let mut map = HashMap::new();
        map.insert("tokenizer.ggml.model".into(), GgufValue::String("bpe".into()));
        map.insert(
            "tokenizer.ggml.tokens".into(),
            GgufValue::Array(GgufArray::String(vec![
                "<unk>".into(),
                "<eos>".into(),
                "▁".into(),
                "▁hello".into(),
                "▁world".into(),
                "r".into(),
                "o".into(),
                "a".into(),
                "R".into(),
                "▁ro".into(),
                "ar".into(),
            ])),
        );
        map.insert(
            "tokenizer.ggml.merges".into(),
            GgufValue::Array(GgufArray::String(vec!["a r".into()])),
        );
        map.insert("tokenizer.ggml.unknown_token_id".into(), GgufValue::I32(0));
        map.insert("tokenizer.ggml.add_space_prefix".into(), GgufValue::Bool(true));
        let tokenizer = Tokenizer::from_meta(&MapMeta(map)).unwrap();

        let mel = MelFrontend::new(MelConfig {
            n_mels: 128,
            n_fft: 512,
            win_length: 400,
            hop_length: 160,
            pre_emphasis: 0.97,
            f_min: 0.0,
            f_max: 8000.0,
            periodic_window: false,
            normalize: MelNormalize::PerFeature,
            pad: MelPad::Reflect,
            filterbank: Vec::new(),
            window: Vec::new(),
        })
        .unwrap();

        let hp = HParams {
            enc_n_layers: 1,
            enc_d_model: 32,
            enc_n_heads: 2,
            enc_head_dim: 16,
            enc_d_ff: 64,
            enc_mlp_bias: false,
            enc_ffn_scale: 0.5,
            enc_rms_eps: 1e-5,
            enc_attn_out_bias: false,
            enc_rope_theta: 10000.0,
            enc_max_pos: 256,
            enc_conv_kernel: 9,
            enc_conv_bias: false,
            enc_bn_eps: 1e-5,
            sub_factor: 8,
            sub_n_stages: 3,
            sub_channels: 16,
            sub_kernel: 3,
            sub_stride: 2,
            n_mels: 128,
            dec_n_layers: 1,
            dec_d_model: 32,
            dec_n_heads: 2,
            dec_n_kv_heads: 2,
            dec_head_dim: 16,
            dec_d_ff: 64,
            dec_rms_eps: 1e-5,
            dec_rope_theta: 10000.0,
            dec_max_pos: 64,
            vocab_size: 11,
            decoder_start_token_id: 2,
            gen_max_length: 64,
            eos_id: 1,
            bos_id: 2,
            pad_id: 0,
            unk_id: 0,
            prompt_prefix_ids: vec![2],
            prompt_languages: vec!["en".into()],
            prompt_language_ids: vec![3],
            prompt_auto_language_id: 3,
            prompt_styles: vec!["default".into()],
            prompt_style_ids: vec![4],
            prompt_default_style: "default".into(),
            no_space_languages: vec!["ja".into()],
            chunk_max_audio_clip_s: 35.0,
            chunk_overlap_s: 5.0,
            chunk_energy_window: 160,
            fe_sample_rate: 16000,
            fe_hop_length: 160,
        };

        let drop_log = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::new(Mutex::new(MockState {
            init_calls: 0,
            shutdown_calls: 0,
            decode_calls: 0,
            fail_encode: false,
            saw_first_chunk: false,
            saw_boost_upload: false,
            saw_boost_use: false,
            cancel_after_first,
            chunks,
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
        let desc = RoarCohereModelDesc {
            max_enc_frames: 32,
            ..RoarCohereModelDesc::default()
        };

        let model = CohereDspModel::from_parts_for_test(
            hp,
            mel,
            tokenizer,
            4,
            desc,
            vec![w_slab],
            s_slab,
            transport,
        );
        (model, state, drop_log)
    }

    #[test]
    fn chunked_decode_phrase_boost_lang_check_and_drop_order() {
        let (mut model, state, drop_log) = make_test_model(
            vec![(vec![3], false), (vec![4], true)],
            None,
        );
        model.lease.set_keep_npu_override(Some(false));
        assert_eq!(model.backend(), BackendKind::Hexagon);
        assert_eq!(model.decoder_backend(), BackendKind::Hexagon);
        assert!(model.capabilities().supports_vocabulary);
        assert!(model.capabilities().supports_lang_detect);

        let pcm = vec![0.05f32; 3200];

        // Unsupported language fails fast without invoking DSP decode.
        let mut bad_opts = RunOptions {
            language: Some("zz"),
            ..RunOptions::default()
        };
        let err = model.transcribe(&pcm, &mut bad_opts).unwrap_err();
        assert_eq!(err.detail, DetailCode::UnsupportedLanguage);
        assert_eq!(state.lock().unwrap().decode_calls, 0);

        // Multi-chunk decode with PhraseBoost upload.
        let vocab = vec!["roar".to_string()];
        let mut opts = RunOptions {
            language: Some("en"),
            vocabulary: &vocab,
            ..RunOptions::default()
        };
        let out = model.transcribe(&pcm, &mut opts).unwrap();
        assert_eq!(out.detail, DetailCode::Ok);
        assert_eq!(out.token_ids, vec![3, 4]);
        {
            let st = state.lock().unwrap();
            assert_eq!(st.decode_calls, 2);
            assert!(st.saw_first_chunk);
            assert!(st.saw_boost_upload);
            assert!(st.saw_boost_use);
        }

        // Verify strict drop order: shutdown -> slabs -> transport.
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
    fn cancellation_between_decode_chunks() {
        let canceller = Arc::new(Canceller::new());
        let (mut model, state, _) = make_test_model(
            vec![(vec![3], false), (vec![4], true)],
            Some(canceller.clone()),
        );
        model.lease.set_keep_npu_override(Some(false));
        let pcm = vec![0.05f32; 3200];
        let mut opts = RunOptions {
            language: Some("en"),
            cancel: CancelCheck::new(Some(canceller.as_ref()), 7),
            ..RunOptions::default()
        };
        let err = model.transcribe(&pcm, &mut opts).unwrap_err();
        assert_eq!(err.detail, DetailCode::Cancelled);
        assert_eq!(state.lock().unwrap().decode_calls, 1);
        assert!(!model.lease.is_active());
        assert_eq!(state.lock().unwrap().init_calls, 1);
        assert_eq!(state.lock().unwrap().shutdown_calls, 1);
    }

    #[test]
    fn lease_yield_cycles_fast_fail_error_and_keep_npu() {
        let (mut model, state, _) = make_test_model(vec![(vec![3], true)], None);
        model.lease.set_keep_npu_override(Some(false));
        let pcm = vec![0.05f32; 3200];

        // Empty PCM and pre-cancelled fast-fail do not wake NPU.
        let mut opts = RunOptions {
            language: Some("en"),
            ..RunOptions::default()
        };
        assert!(model.transcribe(&[], &mut opts).is_err());
        let canceller = Canceller::new();
        canceller.cancel(1);
        let mut cancel_opts = RunOptions {
            language: Some("en"),
            cancel: CancelCheck::new(Some(&canceller), 1),
            ..RunOptions::default()
        };
        assert_eq!(
            model.transcribe(&pcm, &mut cancel_opts).unwrap_err().detail,
            DetailCode::Cancelled
        );
        assert_eq!(state.lock().unwrap().init_calls, 0);
        assert!(!model.lease.is_active());

        // Two consecutive runs acquire and yield each cycle.
        for cycle in 1..=2 {
            state.lock().unwrap().decode_calls = 0;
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
        state.lock().unwrap().decode_calls = 0;
        model.transcribe(&pcm, &mut opts).unwrap();
        assert!(model.lease.is_active());
        state.lock().unwrap().decode_calls = 0;
        model.transcribe(&pcm, &mut opts).unwrap();
        assert!(model.lease.is_active());
        assert_eq!(state.lock().unwrap().init_calls, 4);
        assert_eq!(state.lock().unwrap().shutdown_calls, 3);
        drop(model);
        assert_eq!(state.lock().unwrap().shutdown_calls, 4);
    }
}
