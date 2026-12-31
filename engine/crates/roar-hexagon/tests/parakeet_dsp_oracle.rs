//! Full x86_64 PC host-simulation verification of `roar_parakeet_enc.inc` + `ParakeetDspModel`:
//! 1. `parakeetUltra` 11 s JFK compared layer-by-layer against ALL 60 golden oracle layers
//!    (`missions/roar-rust-s3/oracle/parakeet-ultra-jfk/`), verifying `corr >= 0.999` on every
//!    layer and exact JFK transcript.
//! 2. `parakeet110m` 11 s JFK exact transcript.
//! 3. Silence -> `""`, PhraseBoost vocabulary hints, language validation, cancellation, and
//!    clean `op_shutdown` / re-open on BOTH models.

#![cfg(all(unix, not(target_os = "android")))]

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use roar_core::audio::read_wav_all;
use roar_core::cancel::CancelCheck;
use roar_core::gguf::GgufFile;
use roar_core::{
    BackendKind, Canceller, DetailCode, RunOptions, SpeechModel, VecLayerObserver,
};
use roar_hexagon::host_sim::HostSimTransport;
use roar_hexagon::parakeet_dsp::ParakeetDspModel;

static HOST_SIM_LOCK: Mutex<()> = Mutex::new(());

const MODEL_110M_REL: &str = "missions/roar-parakeet/models/parakeet-tdt_ctc-110m-Q8_0.gguf";
const MODEL_ULTRA_REL: &str = "missions/roar-parakeet/models/parakeet-ultra-Q8_0.gguf";
const ORACLE_ULTRA_REL: &str = "missions/roar-rust-s3/oracle/parakeet-ultra-jfk";
const JFK_REL: &str = "hmx-dev/tc/samples/jfk.wav";

const EXPECTED_110M_JFK: &str = "And so my fellow Americans, ask not what your country can do for you. Ask what you can do for your country.";
const EXPECTED_ULTRA_JFK: &str = "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.";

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

fn read_f32_bin(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(
        bytes.len() % 4,
        0,
        "oracle bin size not divisible by 4: {}",
        path.display()
    );
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn pearson_corr(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "length mismatch: {} vs {}", a.len(), b.len());
    let n = a.len() as f64;
    if n == 0.0 {
        return 1.0;
    }
    let mean_a = a.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let mean_b = b.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let mut num = 0.0f64;
    let mut da2 = 0.0f64;
    let mut db2 = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let dx = f64::from(x) - mean_a;
        let dy = f64::from(y) - mean_b;
        num += dx * dy;
        da2 += dx * dx;
        db2 += dy * dy;
    }
    let den = (da2 * db2).sqrt();
    if den == 0.0 {
        if da2 == 0.0 && db2 == 0.0 { 1.0 } else { 0.0 }
    } else {
        num / den
    }
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = f64::from(x) - f64::from(y);
        num += d * d;
        den += f64::from(y) * f64::from(y);
    }
    if den == 0.0 { num.sqrt() } else { (num / den).sqrt() }
}

fn expected_oracle_layers() -> Vec<(usize, String)> {
    let mut v = Vec::with_capacity(60);
    v.push((0, "mel".to_string()));
    v.push((1, "encoder_stem".to_string()));
    for i in 0..24 {
        v.push((2 + i, format!("encoder_layer_{i}")));
    }
    v.push((26, "encoder_out".to_string()));
    v.push((27, "joint_enc_proj".to_string()));
    for s in 0..32 {
        v.push((28 + s, format!("tdt_logits_step_{s}")));
    }
    v
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "slow in debug mode; run with cargo test --release -p roar-hexagon --test parakeet_dsp_oracle"
)]
fn parakeet_ultra_dsp_60_layer_oracle_and_e2e() {
    let _guard = HOST_SIM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(model_path), Some(oracle_dir), Some(jfk_wav)) = (
        find_local_fixture(MODEL_ULTRA_REL),
        find_local_fixture(ORACLE_ULTRA_REL),
        find_local_fixture(JFK_REL),
    ) else {
        eprintln!("skipping parakeet_ultra_dsp_60_layer_oracle_and_e2e: missing fixture(s)");
        return;
    };

    let wav_bytes = std::fs::read(&jfk_wav).expect("read jfk.wav");
    let samples = read_wav_all(&wav_bytes).expect("parse jfk.wav");

    let transport = std::sync::Arc::new(HostSimTransport::open_default().expect("open HostSimTransport"));
    let gguf = GgufFile::open(&model_path).expect("open parakeetUltra gguf");
    let mut model = ParakeetDspModel::load(gguf, transport, 4).expect("load ParakeetDspModel Ultra");

    assert_eq!(model.arch_name(), "parakeet");
    assert_eq!(model.backend(), BackendKind::Hexagon);
    assert_eq!(model.decoder_backend(), BackendKind::Cpu);
    assert!(model.capabilities().supports_vocabulary);
    assert!(model.capabilities().supports_lang_detect);
    assert!(!model.capabilities().supports_prompt);
    assert!(!model.capabilities().is_whisper);

    // Language validation
    let mut bad_lang = RunOptions {
        language: Some("xx-invalid"),
        ..RunOptions::default()
    };
    assert_eq!(
        model.transcribe(&samples, &mut bad_lang).unwrap_err().detail,
        DetailCode::UnsupportedLanguage
    );

    // Cancellation
    let canceller = Canceller::new();
    canceller.cancel(5);
    let mut cancel_opts = RunOptions {
        cancel: CancelCheck::new(Some(&canceller), 5),
        ..RunOptions::default()
    };
    assert_eq!(
        model.transcribe(&samples, &mut cancel_opts).unwrap_err().detail,
        DetailCode::Cancelled
    );

    // Silence -> ""
    let silence = vec![0.0f32; 16000 * 2];
    let mut sil_opts = RunOptions::default();
    let sil_out = model.transcribe(&silence, &mut sil_opts).expect("silence");
    assert_eq!(sil_out.detail, DetailCode::Ok);
    assert_eq!(sil_out.text, "");

    // JFK with 60-layer oracle dump
    let mut observer = VecLayerObserver::new();
    let mut opts = RunOptions {
        language: Some("en"),
        observer: Some(&mut observer),
        ..RunOptions::default()
    };
    let out = model.transcribe(&samples, &mut opts).expect("jfk ultra");
    eprintln!(
        "parakeetUltra DSP JFK: mel={:.1}ms enc={:.1}ms dec={:.1}ms total={:.1}ms tokens={} dumps={}",
        out.timings.mel_ms,
        out.timings.encode_ms,
        out.timings.decode_ms,
        out.timings.total_ms,
        out.token_ids.len(),
        observer.dumps.len()
    );
    assert_eq!(out.detail, DetailCode::Ok);
    assert_eq!(out.text, EXPECTED_ULTRA_JFK);

    let mut corrs = Vec::with_capacity(60);
    let mut worst = (1.0f64, String::new(), 0.0f64);
    for (idx, name) in expected_oracle_layers() {
        let golden_path = oracle_dir.join(format!("{idx}_{name}.bin"));
        let golden = read_f32_bin(&golden_path);
        let dump = observer
            .dumps
            .iter()
            .find(|d| d.name == name)
            .unwrap_or_else(|| panic!("missing dump '{name}'"));
        assert_eq!(
            dump.data.len(),
            golden.len(),
            "layer '{name}' len mismatch: got {} vs golden {}",
            dump.data.len(),
            golden.len()
        );
        assert!(
            dump.data.iter().all(|v| v.is_finite()),
            "non-finite value in '{name}'"
        );
        let r = pearson_corr(&dump.data, &golden);
        let l2 = rel_l2(&dump.data, &golden);
        corrs.push(r);
        if r < worst.0 {
            worst = (r, name.clone(), l2);
        }
        eprintln!("  oracle {idx:2} {name:<20}: corr={r:.6} rel_l2={l2:.6}");
        assert!(
            r >= 0.999,
            "oracle layer '{name}' corr={r:.6} < 0.999 (rel_l2={l2:.6})"
        );
    }

    corrs.sort_by(|a, b| a.total_cmp(b));
    let median = corrs[corrs.len() / 2];
    eprintln!(
        "parakeetUltra 60-layer summary: min={:.6} ({}, rel_l2={:.6}) median={:.6}",
        worst.0, worst.1, worst.2, median
    );

    // PhraseBoost hints path (speech + silence blank protection)
    let vocab = vec!["Americans".to_string(), "Postgres".to_string()];
    let mut hint_opts = RunOptions {
        vocabulary: &vocab,
        ..RunOptions::default()
    };
    let hint_out = model.transcribe(&samples, &mut hint_opts).expect("jfk hints");
    assert_eq!(hint_out.detail, DetailCode::Ok);
    assert_eq!(hint_out.text, EXPECTED_ULTRA_JFK);

    let mut sil_hint_opts = RunOptions {
        vocabulary: &vocab,
        ..RunOptions::default()
    };
    let sil_hint_out = model.transcribe(&silence, &mut sil_hint_opts).expect("silence hints");
    assert_eq!(sil_hint_out.text, "");

    // Clean shutdown + re-open check
    drop(model);
    let transport2 = std::sync::Arc::new(HostSimTransport::open_default().expect("re-open HostSimTransport"));
    let gguf2 = GgufFile::open(&model_path).expect("re-open gguf");
    let mut model2 = ParakeetDspModel::load(gguf2, transport2, 4).expect("re-load Ultra");
    let mut opts2 = RunOptions::default();
    let sil2 = model2.transcribe(&silence, &mut opts2).expect("re-opened silence");
    assert_eq!(sil2.text, "");
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "slow in debug mode; run with cargo test --release -p roar-hexagon --test parakeet_dsp_oracle"
)]
fn parakeet_110m_dsp_e2e_and_lifecycle() {
    let _guard = HOST_SIM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(model_path), Some(jfk_wav)) = (
        find_local_fixture(MODEL_110M_REL),
        find_local_fixture(JFK_REL),
    ) else {
        eprintln!("skipping parakeet_110m_dsp_e2e_and_lifecycle: missing fixture(s)");
        return;
    };

    let wav_bytes = std::fs::read(&jfk_wav).expect("read jfk.wav");
    let samples = read_wav_all(&wav_bytes).expect("parse jfk.wav");

    let transport = std::sync::Arc::new(HostSimTransport::open_default().expect("open HostSimTransport"));
    let gguf = GgufFile::open(&model_path).expect("open parakeet110m gguf");
    let mut model = ParakeetDspModel::load(gguf, transport, 4).expect("load ParakeetDspModel 110M");

    assert_eq!(model.arch_name(), "parakeet");
    assert_eq!(model.backend(), BackendKind::Hexagon);
    assert_eq!(model.decoder_backend(), BackendKind::Cpu);
    assert!(model.capabilities().supports_vocabulary);
    assert!(!model.capabilities().supports_prompt);
    assert!(!model.capabilities().is_whisper);

    // Language validation
    let mut bad_lang = RunOptions {
        language: Some("fr"),
        ..RunOptions::default()
    };
    assert_eq!(
        model.transcribe(&samples, &mut bad_lang).unwrap_err().detail,
        DetailCode::UnsupportedLanguage
    );

    // Cancellation
    let canceller = Canceller::new();
    canceller.cancel(3);
    let mut cancel_opts = RunOptions {
        cancel: CancelCheck::new(Some(&canceller), 3),
        ..RunOptions::default()
    };
    assert_eq!(
        model.transcribe(&samples, &mut cancel_opts).unwrap_err().detail,
        DetailCode::Cancelled
    );

    // Silence -> ""
    let silence = vec![0.0f32; 16000 * 2];
    let mut sil_opts = RunOptions::default();
    let sil_out = model.transcribe(&silence, &mut sil_opts).expect("silence 110m");
    assert_eq!(sil_out.detail, DetailCode::Ok);
    assert_eq!(sil_out.text, "");

    // JFK
    let mut observer = VecLayerObserver::new();
    let mut opts = RunOptions {
        language: Some("en"),
        observer: Some(&mut observer),
        ..RunOptions::default()
    };
    let out = model.transcribe(&samples, &mut opts).expect("jfk 110m");
    eprintln!(
        "parakeet110m DSP JFK: mel={:.1}ms enc={:.1}ms dec={:.1}ms total={:.1}ms tokens={} dumps={}",
        out.timings.mel_ms,
        out.timings.encode_ms,
        out.timings.decode_ms,
        out.timings.total_ms,
        out.token_ids.len(),
        observer.dumps.len()
    );
    assert_eq!(out.detail, DetailCode::Ok);
    assert_eq!(out.text, EXPECTED_110M_JFK);

    // PhraseBoost hints path (speech + silence blank protection)
    let vocab = vec!["Americans".to_string(), "Postgres".to_string()];
    let mut hint_opts = RunOptions {
        vocabulary: &vocab,
        ..RunOptions::default()
    };
    let hint_out = model.transcribe(&samples, &mut hint_opts).expect("110m hints");
    assert_eq!(hint_out.detail, DetailCode::Ok);
    assert_eq!(hint_out.text, EXPECTED_110M_JFK);

    let mut sil_hint_opts = RunOptions {
        vocabulary: &vocab,
        ..RunOptions::default()
    };
    let sil_hint_out = model.transcribe(&silence, &mut sil_hint_opts).expect("110m silence hints");
    assert_eq!(sil_hint_out.text, "");

    // Clean shutdown + re-open check
    drop(model);
    let transport2 = std::sync::Arc::new(HostSimTransport::open_default().expect("re-open HostSimTransport"));
    let gguf2 = GgufFile::open(&model_path).expect("re-open 110m gguf");
    let mut model2 = ParakeetDspModel::load(gguf2, transport2, 4).expect("re-load 110m");
    let mut opts2 = RunOptions::default();
    let sil2 = model2.transcribe(&silence, &mut opts2).expect("re-opened 110m silence");
    assert_eq!(sil2.text, "");
}
