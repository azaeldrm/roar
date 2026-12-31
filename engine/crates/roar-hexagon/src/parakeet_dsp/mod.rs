//! Hexagon DSP FastConformer encoder + pure-Rust CPU LSTM/TDT decoder for Parakeet TDT.

pub mod model;
pub mod pack;
pub mod session;

pub use model::ParakeetDspModel;

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use roar_core::audio::{MelConfig, MelFrontend, MelNormalize, MelPad};
    use roar_core::cancel::CancelCheck;
    use roar_core::gguf::quant::{f16_to_f32, f32_to_f16};
    use roar_core::gguf::{GgufArray, GgufMeta, GgufValue};
    use roar_core::text::Tokenizer;
    use roar_core::{
        BackendKind, Canceller, DetailCode, RoarResult, RunOptions, SpeechModel,
    };
    use roar_cpu::parakeet::weights::{
        AttContextStyle, ConvNormType, HParams, HeadKind, JointWeights, LinearRef,
        LstmLayerWeights, OwnedLinear, ParakeetWeights, PreEncodeWeights, PredictorWeights,
    };

    use crate::fastrpc::{as_bytes, DspSlab, DspTransport};
    use crate::pack::{align_up, ALIGN_128};
    use crate::wire::{
        RoarDspInitIn, RoarDspInitOut, RoarParakeetEncodeIn, RoarParakeetEncodeOut,
        RoarParakeetModelDesc, ROAR_DSP_METHOD_INIT, ROAR_DSP_METHOD_PARAKEET_ENCODE,
        ROAR_DSP_METHOD_SHUTDOWN,
    };

    use super::pack::repack_f16_to_q8_0_soa;
    use super::ParakeetDspModel;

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

    struct MockTransport {
        drop_log: Arc<Mutex<Vec<&'static str>>>,
        init_calls: Arc<Mutex<usize>>,
        shutdown_calls: Arc<Mutex<usize>>,
        encode_calls: Arc<Mutex<usize>>,
        fail_encode: Arc<Mutex<bool>>,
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
                    *self.init_calls.lock().unwrap() += 1;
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
                    *self.shutdown_calls.lock().unwrap() += 1;
                    self.drop_log.lock().unwrap().push("shutdown");
                    Ok(())
                }
                ROAR_DSP_METHOD_PARAKEET_ENCODE => {
                    if *self.fail_encode.lock().unwrap() {
                        return Err(roar_core::RoarError::backend("mock encode failure"));
                    }
                    *self.encode_calls.lock().unwrap() += 1;
                    let pin = unsafe {
                        std::ptr::read_unaligned(ins[0].as_ptr().cast::<RoarParakeetEncodeIn>())
                    };
                    let out = RoarParakeetEncodeOut {
                        status: 0,
                        t_full: pin.stage_valid_len[3].max(1),
                        t_valid: pin.stage_valid_len[3].max(1),
                        ..RoarParakeetEncodeOut::default()
                    };
                    let bytes = as_bytes(&out);
                    outs[0][..bytes.len()].copy_from_slice(bytes);
                    outs[1].fill(0);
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

    #[test]
    fn repack_f16_to_q8_0_soa_roundtrip() {
        let rows = 3usize;
        let cols = 64usize;
        let mut src = Vec::with_capacity(rows * cols * 2);
        let mut orig = Vec::with_capacity(rows * cols);
        for i in 0..rows * cols {
            let v = ((i as f32) * 0.17).sin() * 2.5;
            let bits = f32_to_f16(v);
            src.extend_from_slice(&bits.to_le_bytes());
            orig.push(f16_to_f32(bits));
        }

        let rs = align_up(cols, ALIGN_128);
        let ss = align_up((cols / 32) * 2, ALIGN_128);
        let mut qs = vec![0xAAu8; rows * rs];
        let mut sc = vec![0xBBu8; rows * ss];
        repack_f16_to_q8_0_soa(&src, rows, cols, &mut qs, &mut sc, rs, ss).unwrap();

        let mut max_err = 0.0f32;
        for r in 0..rows {
            for c in 0..cols {
                let b = c / 32;
                let s_bits = u16::from_le_bytes([sc[r * ss + 2 * b], sc[r * ss + 2 * b + 1]]);
                let q = qs[r * rs + c] as i8;
                let recon = f16_to_f32(s_bits) * f32::from(q);
                max_err = max_err.max((recon - orig[r * cols + c]).abs());
            }
            assert!(qs[r * rs + cols..r * rs + rs].iter().all(|&b| b == 0));
            assert!(sc[r * ss + 4..r * ss + ss].iter().all(|&b| b == 0));
        }
        assert!(max_err < 0.03, "F16->Q8_0 max error too high: {max_err}");
    }

    #[test]
    fn mock_lang_cancel_and_drop_order() {
        let mut map = HashMap::new();
        map.insert("tokenizer.ggml.model".into(), GgufValue::String("bpe".into()));
        map.insert(
            "tokenizer.ggml.tokens".into(),
            GgufValue::Array(GgufArray::String(vec![
                "<unk>".into(),
                "▁hi".into(),
                "<blank>".into(),
            ])),
        );
        map.insert(
            "tokenizer.ggml.merges".into(),
            GgufValue::Array(GgufArray::String(vec![])),
        );
        map.insert("tokenizer.ggml.unknown_token_id".into(), GgufValue::I32(0));
        let tokenizer = Tokenizer::from_meta(&MapMeta(map)).unwrap();

        let mel = MelFrontend::new(MelConfig {
            n_mels: 80,
            n_fft: 512,
            win_length: 400,
            hop_length: 160,
            pre_emphasis: 0.97,
            f_min: 0.0,
            f_max: 8000.0,
            periodic_window: false,
            normalize: MelNormalize::PerFeature,
            pad: MelPad::Zero,
            filterbank: Vec::new(),
            window: Vec::new(),
        })
        .unwrap();

        let hp = HParams {
            head_kind: HeadKind::Tdt,
            enc_n_layers: 1,
            enc_d_model: 32,
            enc_n_heads: 1,
            enc_head_dim: 32,
            enc_d_ff: 64,
            enc_conv_kernel: 9,
            enc_subsampling_factor: 8,
            enc_subsampling_channels: 16,
            enc_pos_emb_max_len: 500,
            enc_use_bias: false,
            enc_xscaling: false,
            enc_att_context_left: -1,
            enc_att_context_right: -1,
            enc_att_context_style: AttContextStyle::Regular,
            enc_conv_context_left: 4,
            enc_conv_context_right: 4,
            enc_conv_norm_type: ConvNormType::BatchNorm,
            kestrel_length_masking: false,
            mask_after_pointwise: false,
            pred_hidden: 8,
            pred_n_layers: 1,
            pred_vocab: 3,
            joint_hidden: 8,
            joint_num_extra_outputs: 2,
            joint_activation: "relu".into(),
            tdt_durations: vec![0, 1],
            tdt_max_symbols: 10,
            tdt_global_symbol_budget: false,
            has_vad_head: false,
            vad_hidden: 0,
            vad_context_kernel: 0,
            vad_speech_threshold: 0.5,
            vad_min_speech_seconds: 0.1,
            vad_min_gap_seconds: 0.1,
            seg_max_segment_seconds: 30.0,
            seg_min_segment_seconds: 1.0,
            seg_min_pause_seconds: 0.2,
            seg_scan_block_seconds: 120.0,
            fe_num_mels: 80,
            fe_sample_rate: 16000,
            fe_n_fft: 512,
            fe_win_length: 400,
            fe_hop_length: 160,
            languages: vec!["en".into()],
            supports_lang_detect: false,
        };

        let dummy_lin = LinearRef {
            name: String::new(),
            dtype: roar_core::gguf::GgmlType::F32,
            k: 1,
            n: 1,
        };
        let cpu_weights = ParakeetWeights {
            pre_encode: PreEncodeWeights {
                conv0_w: vec![],
                conv0_b: vec![],
                conv2_w: vec![],
                conv2_b: vec![],
                conv3_w: vec![],
                conv3_b: vec![],
                conv5_w: vec![],
                conv5_b: vec![],
                conv6_w: vec![],
                conv6_b: vec![],
                out_w: dummy_lin,
                out_b: vec![],
            },
            blocks: vec![],
            predictor: PredictorWeights {
                embed_w: vec![0.0; 3 * 8],
                lstm: vec![LstmLayerWeights {
                    wx: OwnedLinear::from_f32(vec![0.0; 32 * 8], 8, 32),
                    wh: OwnedLinear::from_f32(vec![0.0; 32 * 8], 8, 32),
                    b: vec![0.0; 32],
                }],
            },
            joint: JointWeights {
                enc_w: OwnedLinear::from_f32(vec![0.0; 8 * 32], 32, 8),
                enc_b: vec![0.0; 8],
                pred_w: OwnedLinear::from_f32(vec![0.0; 8 * 8], 8, 8),
                pred_b: vec![0.0; 8],
                out_w: OwnedLinear::from_f32(vec![0.0; 5 * 8], 8, 5),
                out_b: vec![0.0, 0.0, 10.0, 0.0, 10.0], // always blank, duration=1
            },
            vad: None,
            zero_d: vec![0.0; 32],
        };

        let drop_log = Arc::new(Mutex::new(Vec::new()));
        let init_calls = Arc::new(Mutex::new(0usize));
        let shutdown_calls = Arc::new(Mutex::new(0usize));
        let encode_calls = Arc::new(Mutex::new(0usize));
        let fail_encode = Arc::new(Mutex::new(false));
        let transport: Arc<dyn DspTransport> = Arc::new(MockTransport {
            drop_log: drop_log.clone(),
            init_calls: init_calls.clone(),
            shutdown_calls: shutdown_calls.clone(),
            encode_calls: encode_calls.clone(),
            fail_encode: fail_encode.clone(),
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
        let desc = RoarParakeetModelDesc {
            max_enc_frames: 64,
            ..RoarParakeetModelDesc::default()
        };

        let mut model = ParakeetDspModel::from_parts_for_test(
            hp,
            mel,
            tokenizer,
            cpu_weights,
            desc,
            vec![w_slab],
            s_slab,
            transport,
        );
        model.lease.set_keep_npu_override(Some(false));
        assert_eq!(model.backend(), BackendKind::Hexagon);
        assert_eq!(model.decoder_backend(), BackendKind::Cpu);
        assert!(model.capabilities().supports_vocabulary);

        let pcm = vec![0.01f32; 3200];

        let mut bad_opts = RunOptions {
            language: Some("fr"),
            ..RunOptions::default()
        };
        let err = model.transcribe(&pcm, &mut bad_opts).unwrap_err();
        assert_eq!(err.detail, DetailCode::UnsupportedLanguage);
        assert_eq!(*encode_calls.lock().unwrap(), 0);
        assert_eq!(*init_calls.lock().unwrap(), 0);

        let canceller = Canceller::new();
        canceller.cancel(1);
        let mut cancel_opts = RunOptions {
            cancel: CancelCheck::new(Some(&canceller), 1),
            ..RunOptions::default()
        };
        let err = model.transcribe(&pcm, &mut cancel_opts).unwrap_err();
        assert_eq!(err.detail, DetailCode::Cancelled);
        assert_eq!(*encode_calls.lock().unwrap(), 0);
        assert_eq!(*init_calls.lock().unwrap(), 0);

        // Empty PCM fast-fail does not wake NPU.
        let mut opts = RunOptions {
            language: Some("en"),
            ..RunOptions::default()
        };
        assert!(model.transcribe(&[], &mut opts).is_err());
        assert_eq!(*init_calls.lock().unwrap(), 0);

        let out = model.transcribe(&pcm, &mut opts).unwrap();
        assert_eq!(out.detail, DetailCode::Ok);
        assert_eq!(out.text, "");
        assert_eq!(*encode_calls.lock().unwrap(), 1);
        assert!(!model.lease.is_active());
        assert_eq!(*init_calls.lock().unwrap(), 1);
        assert_eq!(*shutdown_calls.lock().unwrap(), 1);

        // Second cycle re-acquires and yields again.
        let out2 = model.transcribe(&pcm, &mut opts).unwrap();
        assert_eq!(out2.detail, DetailCode::Ok);
        assert!(!model.lease.is_active());
        assert_eq!(*init_calls.lock().unwrap(), 2);
        assert_eq!(*shutdown_calls.lock().unwrap(), 2);

        // Failed encode still yields.
        *fail_encode.lock().unwrap() = true;
        assert!(model.transcribe(&pcm, &mut opts).is_err());
        assert!(!model.lease.is_active());
        assert_eq!(*init_calls.lock().unwrap(), 3);
        assert_eq!(*shutdown_calls.lock().unwrap(), 3);
        *fail_encode.lock().unwrap() = false;

        // keep_npu=true stays active across calls and shuts down on Drop.
        model.lease.set_keep_npu_override(Some(true));
        model.transcribe(&pcm, &mut opts).unwrap();
        assert!(model.lease.is_active());
        model.transcribe(&pcm, &mut opts).unwrap();
        assert!(model.lease.is_active());
        assert_eq!(*init_calls.lock().unwrap(), 4);
        assert_eq!(*shutdown_calls.lock().unwrap(), 3);

        drop(model);
        assert_eq!(*shutdown_calls.lock().unwrap(), 4);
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
}
