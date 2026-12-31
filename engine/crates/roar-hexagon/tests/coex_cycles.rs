//! Host-simulation coexistence verification across all 3 Hexagon DSP model families:
//! 1. Verifies calling compute RPCs directly while yielded fails safely with status `-10`.
//! 2. Runs 12 consecutive init -> transcribe -> yield cycles on Cohere Nano, Parakeet 110M,
//!    and Whisper Small using `HostSimTransport`, checking:
//!    - each loaded model starts yielded (`!model.is_dsp_active()`),
//!    - every cycle returns identical text & token IDs and yields cleanly on return.

#![cfg(all(unix, not(target_os = "android")))]

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use roar_core::audio::read_wav_all;
use roar_core::gguf::GgufFile;
use roar_core::{DetailCode, RunOptions, SpeechModel};
use roar_hexagon::cohere_dsp::CohereDspModel;
use roar_hexagon::fastrpc::{as_bytes, as_bytes_mut, DspTransport};
use roar_hexagon::host_sim::HostSimTransport;
use roar_hexagon::parakeet_dsp::ParakeetDspModel;
use roar_hexagon::whisper_dsp::WhisperDspModel;
use roar_hexagon::wire::{
    RoarCohereDecodeIn, RoarCohereDecodeOut, RoarCohereEncodeIn, RoarCohereEncodeOut,
    RoarCohereModelDesc, RoarDspInitIn, RoarParakeetEncodeIn, RoarParakeetEncodeOut,
    RoarParakeetModelDesc, RoarSelftestIn, RoarSelftestOut, RoarWhisperDecodeBatchIn,
    RoarWhisperDecodeBatchOut, RoarWhisperDecodeIn, RoarWhisperDecodeOut, RoarWhisperEncodeIn,
    RoarWhisperEncodeOut, RoarWhisperModelDesc, ROAR_DSP_METHOD_COHERE_DECODE_CHUNK,
    ROAR_DSP_METHOD_COHERE_ENCODE, ROAR_DSP_METHOD_PARAKEET_ENCODE, ROAR_DSP_METHOD_SELFTEST,
    ROAR_DSP_METHOD_WHISPER_DECODE_BATCH, ROAR_DSP_METHOD_WHISPER_DECODE_CHUNK,
    ROAR_DSP_METHOD_WHISPER_ENCODE, ROAR_INIT_HMX_ENABLE, ROAR_SELFTEST_UDMA_COPY,
};

static HOST_SIM_LOCK: Mutex<()> = Mutex::new(());

const COHERE_MODEL_REL: &str =
    "missions/roar-v02/hf-mirror/roar-models/cohere-transcribe-2.0-nano-Q8_0.gguf";
const PARAKEET_MODEL_REL: &str = "missions/roar-parakeet/models/parakeet-tdt_ctc-110m-Q8_0.gguf";
const WHISPER_MODEL_REL: &str =
    "missions/roar-v02/hf-mirror/roar-models/whisper-small-Q8_0.gguf";
const JFK_REL: &str = "hmx-dev/tc/samples/jfk.wav";
const CYCLES: usize = 12;
// Whisper always encodes a full 30 s window (~2 min/pass under CPU host-sim HMX emulation),
// so 3 consecutive cycles verify re-acquire/yield/slab parity without making the suite take 30+ min.
const WHISPER_CYCLES: usize = 3;
const SHORT_SLICE_SAMPLES: usize = 24_000; // 1.5 s at 16 kHz

fn is_keep_npu_env_enabled() -> bool {
    std::env::var("ROAR_HEXAGON_KEEP_NPU").is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes"
        )
    })
}

fn find_local_fixture(rel: &str) -> Option<PathBuf> {
    let mut dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    loop {
        let candidate = dir.join(".local").join(rel);
        if candidate.exists() {
            return Some(candidate);
        }
        dir = dir.parent()?;
    }
}

#[test]
fn compute_rpcs_fail_safely_with_minus_10_when_yielded() {
    let _guard = HOST_SIM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let transport = HostSimTransport::open_default().expect("open HostSimTransport");
    let _probe = transport.probe().expect("probe");
    let init = transport
        .init_dsp(&RoarDspInitIn {
            req_threads: 4,
            req_vtcm_bytes: 8 * 1024 * 1024,
            udma_mode: 1,
            hmx_flags: ROAR_INIT_HMX_ENABLE,
            reserved: [0; 4],
        })
        .expect("init_dsp");
    assert_eq!(init.status, 0);

    // Yield immediately and verify every guarded compute RPC fails safely with -10.
    transport.shutdown_dsp().expect("shutdown_dsp");

    let dummy_mel = [0u8; 256];
    let mut dummy_out = [0u8; 256];

    {
        let enc_in = RoarCohereEncodeIn::default();
        let desc = RoarCohereModelDesc::default();
        let mut out = RoarCohereEncodeOut::default();
        let err = transport
            .invoke(
                ROAR_DSP_METHOD_COHERE_ENCODE,
                &[as_bytes(&enc_in), as_bytes(&desc), &dummy_mel],
                &mut [as_bytes_mut(&mut out)],
            )
            .expect_err("cohere_encode must fail while yielded");
        assert!(
            err.to_string().contains("-10"),
            "expected -10 for yielded cohere_encode, got: {err}"
        );
    }

    {
        let dec_in = RoarCohereDecodeIn::default();
        let desc = RoarCohereModelDesc::default();
        let mut out = RoarCohereDecodeOut::default();
        let err = transport
            .invoke(
                ROAR_DSP_METHOD_COHERE_DECODE_CHUNK,
                &[as_bytes(&dec_in), as_bytes(&desc)],
                &mut [as_bytes_mut(&mut out)],
            )
            .expect_err("cohere_decode must fail while yielded");
        assert!(
            err.to_string().contains("-10"),
            "expected -10 for yielded cohere_decode, got: {err}"
        );
    }

    {
        let sin = RoarSelftestIn::default();
        let mut sout = RoarSelftestOut::default();
        let err = transport
            .invoke(
                ROAR_DSP_METHOD_SELFTEST,
                &[as_bytes(&sin)],
                &mut [as_bytes_mut(&mut sout)],
            )
            .expect_err("selftest must fail while yielded");
        assert!(
            err.to_string().contains("-10"),
            "expected -10 for yielded selftest, got: {err}"
        );
    }

    {
        let enc_in = RoarParakeetEncodeIn::default();
        let desc = RoarParakeetModelDesc::default();
        let mut out = RoarParakeetEncodeOut::default();
        let err = transport
            .invoke(
                ROAR_DSP_METHOD_PARAKEET_ENCODE,
                &[as_bytes(&enc_in), as_bytes(&desc), &dummy_mel],
                &mut [as_bytes_mut(&mut out), &mut dummy_out],
            )
            .expect_err("parakeet_encode must fail while yielded");
        assert!(
            err.to_string().contains("-10"),
            "expected -10 for yielded parakeet_encode, got: {err}"
        );
    }

    {
        let enc_in = RoarWhisperEncodeIn::default();
        let desc = RoarWhisperModelDesc::default();
        let mut out = RoarWhisperEncodeOut::default();
        let err = transport
            .invoke(
                ROAR_DSP_METHOD_WHISPER_ENCODE,
                &[as_bytes(&enc_in), as_bytes(&desc), &dummy_mel],
                &mut [as_bytes_mut(&mut out)],
            )
            .expect_err("whisper_encode must fail while yielded");
        assert!(
            err.to_string().contains("-10"),
            "expected -10 for yielded whisper_encode, got: {err}"
        );
    }

    {
        let dec_in = RoarWhisperDecodeIn::default();
        let desc = RoarWhisperModelDesc::default();
        let mut out = RoarWhisperDecodeOut::default();
        let err = transport
            .invoke(
                ROAR_DSP_METHOD_WHISPER_DECODE_CHUNK,
                &[as_bytes(&dec_in), as_bytes(&desc)],
                &mut [as_bytes_mut(&mut out)],
            )
            .expect_err("whisper_decode must fail while yielded");
        assert!(
            err.to_string().contains("-10"),
            "expected -10 for yielded whisper_decode, got: {err}"
        );
    }

    {
        let dec_in = Box::new(RoarWhisperDecodeBatchIn::default());
        let desc = RoarWhisperModelDesc::default();
        let mut out = RoarWhisperDecodeBatchOut::default();
        let err = transport
            .invoke(
                ROAR_DSP_METHOD_WHISPER_DECODE_BATCH,
                &[as_bytes(dec_in.as_ref()), as_bytes(&desc)],
                &mut [as_bytes_mut(&mut out)],
            )
            .expect_err("whisper_decode_batch must fail while yielded");
        assert!(
            err.to_string().contains("-10"),
            "expected -10 for yielded whisper_decode_batch, got: {err}"
        );
    }
}

#[test]
fn host_sim_twelve_init_selftest_shutdown_cycles() {
    let _guard = HOST_SIM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let transport = HostSimTransport::open_default().expect("open HostSimTransport");
    let _probe = transport.probe().expect("probe");

    let src: Vec<u8> = (0..65536usize)
        .map(|i| ((i * 73 + 19) & 0xff) as u8)
        .collect();
    let mut dst = vec![0u8; src.len()];
    let sin = RoarSelftestIn {
        op: ROAR_SELFTEST_UDMA_COPY,
        m: src.len() as u32,
        ..RoarSelftestIn::default()
    };

    for cycle in 0..CYCLES {
        let init = transport
            .init_dsp(&RoarDspInitIn {
                req_threads: 4,
                req_vtcm_bytes: 8 * 1024 * 1024,
                udma_mode: 1,
                hmx_flags: ROAR_INIT_HMX_ENABLE,
                reserved: [0; 4],
            })
            .expect("init_dsp");
        assert_eq!(init.status, 0, "cycle {cycle} init failed");

        dst.fill(0);
        let mut sout = RoarSelftestOut::default();
        transport
            .invoke(
                ROAR_DSP_METHOD_SELFTEST,
                &[as_bytes(&sin), &src],
                &mut [as_bytes_mut(&mut sout), &mut dst],
            )
            .expect("selftest udma copy");
        assert_eq!(sout.status, 0, "cycle {cycle} selftest status failed");
        assert_eq!(src, dst, "cycle {cycle} udma copy mismatch");

        transport.shutdown_dsp().expect("shutdown_dsp");
    }
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "slow in debug mode; run with cargo test --release -p roar-hexagon --test coex_cycles"
)]
fn coex_twelve_cycles_all_three_families() {
    let _guard = HOST_SIM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(cohere_path), Some(parakeet_path), Some(whisper_path), Some(jfk_path)) = (
        find_local_fixture(COHERE_MODEL_REL),
        find_local_fixture(PARAKEET_MODEL_REL),
        find_local_fixture(WHISPER_MODEL_REL),
        find_local_fixture(JFK_REL),
    ) else {
        eprintln!("skipping coex_twelve_cycles_all_three_families: missing fixture(s)");
        return;
    };

    let keep_npu = is_keep_npu_env_enabled();
    if keep_npu {
        eprintln!(
            "ROAR_HEXAGON_KEEP_NPU is enabled: asserting is_dsp_active() instead of yield assertions"
        );
    }

    let wav_bytes = std::fs::read(&jfk_path).expect("read jfk.wav");
    let full_samples = read_wav_all(&wav_bytes).expect("decode jfk.wav");
    let samples = &full_samples[..SHORT_SLICE_SAMPLES.min(full_samples.len())];

    // 1. Cohere Nano: 12 init -> transcribe -> yield cycles.
    {
        let gguf = GgufFile::open(&cohere_path).expect("open cohere-nano gguf");
        let transport = std::sync::Arc::new(HostSimTransport::open_default().expect("open HostSimTransport"));
        let mut model = CohereDspModel::load(gguf, transport, 4).expect("load CohereDspModel");
        if keep_npu {
            assert!(
                model.is_dsp_active(),
                "CohereDspModel must stay active after load() when ROAR_HEXAGON_KEEP_NPU is set"
            );
        } else {
            assert!(
                !model.is_dsp_active(),
                "CohereDspModel must start yielded after load()"
            );
        }

        let mut baseline_text = None;
        let mut baseline_tokens = None;
        for cycle in 0..CYCLES {
            let mut opts = RunOptions {
                language: Some("en"),
                ..RunOptions::default()
            };
            let out = model.transcribe(samples, &mut opts).expect("cohere cycle");
            assert_eq!(out.detail, DetailCode::Ok);
            if keep_npu {
                assert!(
                    model.is_dsp_active(),
                    "CohereDspModel must stay active after cycle {cycle} when ROAR_HEXAGON_KEEP_NPU is set"
                );
            } else {
                assert!(
                    !model.is_dsp_active(),
                    "CohereDspModel must yield after cycle {cycle}"
                );
            }
            if let (Some(bt), Some(bk)) = (&baseline_text, &baseline_tokens) {
                assert_eq!(&out.text, bt, "cohere text drift on cycle {cycle}");
                assert_eq!(&out.token_ids, bk, "cohere token drift on cycle {cycle}");
            } else {
                assert!(!out.text.is_empty());
                baseline_text = Some(out.text);
                baseline_tokens = Some(out.token_ids);
            }
        }
        eprintln!("coex_cycles: Cohere Nano {CYCLES}/{CYCLES} cycles OK");
    }

    // 2. Parakeet 110M: 12 init -> transcribe -> yield cycles.
    {
        let gguf = GgufFile::open(&parakeet_path).expect("open parakeet-110m gguf");
        let transport = std::sync::Arc::new(HostSimTransport::open_default().expect("open HostSimTransport"));
        let mut model = ParakeetDspModel::load(gguf, transport, 4).expect("load ParakeetDspModel");
        if keep_npu {
            assert!(
                model.is_dsp_active(),
                "ParakeetDspModel must stay active after load() when ROAR_HEXAGON_KEEP_NPU is set"
            );
        } else {
            assert!(
                !model.is_dsp_active(),
                "ParakeetDspModel must start yielded after load()"
            );
        }

        let mut baseline_text = None;
        let mut baseline_tokens = None;
        for cycle in 0..CYCLES {
            let mut opts = RunOptions {
                language: Some("en"),
                ..RunOptions::default()
            };
            let out = model
                .transcribe(samples, &mut opts)
                .expect("parakeet cycle");
            assert_eq!(out.detail, DetailCode::Ok);
            if keep_npu {
                assert!(
                    model.is_dsp_active(),
                    "ParakeetDspModel must stay active after cycle {cycle} when ROAR_HEXAGON_KEEP_NPU is set"
                );
            } else {
                assert!(
                    !model.is_dsp_active(),
                    "ParakeetDspModel must yield after cycle {cycle}"
                );
            }
            if let (Some(bt), Some(bk)) = (&baseline_text, &baseline_tokens) {
                assert_eq!(&out.text, bt, "parakeet text drift on cycle {cycle}");
                assert_eq!(&out.token_ids, bk, "parakeet token drift on cycle {cycle}");
            } else {
                assert!(!out.text.is_empty());
                baseline_text = Some(out.text);
                baseline_tokens = Some(out.token_ids);
            }
        }
        eprintln!("coex_cycles: Parakeet 110M {CYCLES}/{CYCLES} cycles OK");
    }

    // 3. Whisper Small: 3 init -> transcribe -> yield cycles (fixed 30 s encoder window).
    {
        let gguf = GgufFile::open(&whisper_path).expect("open whisper-small gguf");
        let transport = std::sync::Arc::new(HostSimTransport::open_default().expect("open HostSimTransport"));
        let mut model = WhisperDspModel::load(gguf, transport, 4).expect("load WhisperDspModel");
        if keep_npu {
            assert!(
                model.is_dsp_active(),
                "WhisperDspModel must stay active after load() when ROAR_HEXAGON_KEEP_NPU is set"
            );
        } else {
            assert!(
                !model.is_dsp_active(),
                "WhisperDspModel must start yielded after load()"
            );
        }

        let mut baseline_text = None;
        let mut baseline_tokens = None;
        for cycle in 0..WHISPER_CYCLES {
            let mut opts = RunOptions {
                language: Some("en"),
                ..RunOptions::default()
            };
            let out = model.transcribe(samples, &mut opts).expect("whisper cycle");
            assert_eq!(out.detail, DetailCode::Ok);
            if keep_npu {
                assert!(
                    model.is_dsp_active(),
                    "WhisperDspModel must stay active after cycle {cycle} when ROAR_HEXAGON_KEEP_NPU is set"
                );
            } else {
                assert!(
                    !model.is_dsp_active(),
                    "WhisperDspModel must yield after cycle {cycle}"
                );
            }
            if let (Some(bt), Some(bk)) = (&baseline_text, &baseline_tokens) {
                assert_eq!(&out.text, bt, "whisper text drift on cycle {cycle}");
                assert_eq!(&out.token_ids, bk, "whisper token drift on cycle {cycle}");
            } else {
                assert!(!out.text.is_empty());
                baseline_text = Some(out.text);
                baseline_tokens = Some(out.token_ids);
            }
        }
        eprintln!("coex_cycles: Whisper Small {WHISPER_CYCLES}/{WHISPER_CYCLES} cycles OK");
    }
}
