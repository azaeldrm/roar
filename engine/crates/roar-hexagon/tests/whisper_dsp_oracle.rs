//! End-to-end x86_64 PC host-simulation oracle verification for 100% DSP-resident
//! OpenAI Whisper (`whisperSmall` 41-layer golden oracle + `whisper` Large-v3-Turbo E2E).

#![cfg(all(unix, not(target_os = "android")))]

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use roar_core::audio::read_wav_all;
use roar_core::cancel::CancelCheck;
use roar_core::gguf::GgufFile;
use roar_core::{
    BackendKind, Canceller, DetailCode, RunOptions, SpeechModel, VecLayerObserver,
};
use roar_cpu::whisper::fallback::FallbackConfig;
use roar_hexagon::host_sim::HostSimTransport;
use roar_hexagon::whisper_dsp::WhisperDspModel;

static HOST_SIM_LOCK: Mutex<()> = Mutex::new(());

const SMALL_MODEL_REL: &str =
    "missions/roar-v02/hf-mirror/roar-models/whisper-small-Q8_0.gguf";
const TURBO_MODEL_REL: &str =
    "missions/roar-v02/hf-mirror/roar-models/whisper-large-v3-turbo-Q8_0.gguf";
const JFK_REL: &str = "hmx-dev/tc/samples/jfk.wav";
const ORACLE_REL: &str = "missions/roar-rust-s3/oracle/whisper-small-jfk";
const EXPECTED_SMALL_JFK: &str =
    "And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.";
const EXPECTED_TURBO_JFK: &str =
    "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.";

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
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn pearson_corr(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let n = a.len() as f64;
    let ma: f64 = a.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let mb: f64 = b.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let mut cov = 0.0f64;
    let mut va = 0.0f64;
    let mut vb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let dx = f64::from(x) - ma;
        let dy = f64::from(y) - mb;
        cov += dx * dy;
        va += dx * dx;
        vb += dy * dy;
    }
    if va == 0.0 || vb == 0.0 {
        0.0
    } else {
        cov / (va.sqrt() * vb.sqrt())
    }
}

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = f64::from(x) - f64::from(y);
        num += d * d;
        den += f64::from(y) * f64::from(y);
    }
    if den == 0.0 {
        num.sqrt()
    } else {
        (num / den).sqrt()
    }
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "slow in debug mode; run with cargo test --release -p roar-hexagon --test whisper_dsp_oracle"
)]
fn whisper_small_41_layer_golden_oracle_and_features() {
    let _guard = HOST_SIM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let model_path = find_local_fixture(SMALL_MODEL_REL).expect("missing whisper-small GGUF");
    let jfk_path = find_local_fixture(JFK_REL).expect("missing jfk.wav");
    let oracle_dir = find_local_fixture(ORACLE_REL).expect("missing whisper-small oracle dir");

    let t_load = Instant::now();
    let gguf = GgufFile::open(&model_path).expect("open whisper-small GGUF");
    let transport = HostSimTransport::open_default().expect("open HostSimTransport");
    let mut model = WhisperDspModel::load(gguf, Box::new(transport), 4).expect("load WhisperDspModel");
    eprintln!("whisper-small load: {:.2}s", t_load.elapsed().as_secs_f64());

    assert_eq!(model.arch_name(), "whisper");
    assert_eq!(model.backend(), BackendKind::Hexagon);
    assert_eq!(model.decoder_backend(), BackendKind::Hexagon);
    let caps = model.capabilities();
    assert!(!caps.supports_vocabulary);
    assert!(caps.supports_prompt);
    assert!(caps.supports_lang_detect);
    assert!(caps.is_whisper);

    let jfk_bytes = std::fs::read(&jfk_path).expect("read jfk.wav bytes");
    let samples = read_wav_all(&jfk_bytes).expect("decode jfk.wav");

    // 1. 41-layer golden oracle check (auto lang detect)
    let mut obs = VecLayerObserver::default();
    let mut opts = RunOptions {
        observer: Some(&mut obs),
        ..RunOptions::default()
    };
    let t_run = Instant::now();
    let out = model.transcribe(&samples, &mut opts).expect("whisper-small transcribe");
    eprintln!(
        "whisper-small JFK (oracle run): wall={:.2}s mel={:.1}ms enc={:.1}ms dec={:.1}ms lang={:?} text={:?}",
        t_run.elapsed().as_secs_f64(),
        out.timings.mel_ms,
        out.timings.encode_ms,
        out.timings.decode_ms,
        out.language,
        out.text
    );
    assert_eq!(out.detail, DetailCode::Ok);
    assert_eq!(out.language.as_deref(), Some("en"));
    assert_eq!(out.text, EXPECTED_SMALL_JFK);

    let manifest_txt = std::fs::read_to_string(oracle_dir.join("manifest.json")).expect("read manifest");
    // Parse each {"name":"...","shape":[...],"file":"..."} line from manifest.json
    let mut expected_layers: Vec<(String, String)> = Vec::new();
    for line in manifest_txt.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with("{\"name\":\"") {
            continue;
        }
        let name = trimmed
            .split("\"name\":\"")
            .nth(1)
            .unwrap()
            .split('"')
            .next()
            .unwrap()
            .to_string();
        let file = trimmed
            .split("\"file\":\"")
            .nth(1)
            .unwrap()
            .split('"')
            .next()
            .unwrap()
            .to_string();
        expected_layers.push((name, file));
    }
    assert_eq!(expected_layers.len(), 41, "expected 41 oracle layers");

    let mut corrs: Vec<f64> = Vec::with_capacity(41);
    let mut worst_name = String::new();
    let mut worst_corr = 1.0f64;
    let mut worst_rl2 = 0.0f64;

    for (name, file) in &expected_layers {
        let gold = read_f32_bin(&oracle_dir.join(file));
        let got = obs
            .dumps
            .iter()
            .find(|l| l.name == *name)
            .unwrap_or_else(|| panic!("missing observed layer '{name}'"));
        assert_eq!(got.data.len(), gold.len(), "layer '{name}' length mismatch");
        let c = pearson_corr(&got.data, &gold);
        let r = rel_l2(&got.data, &gold);
        corrs.push(c);
        if c < worst_corr {
            worst_corr = c;
            worst_name = name.clone();
            worst_rl2 = r;
        }
        eprintln!("  [{name:<24}] corr={c:.6} rel_l2={r:.6}");
        let min_corr = if name.starts_with("encoder_layer_") || name == "encoder_out" {
            0.9985
        } else {
            0.999
        };
        assert!(
            c >= min_corr,
            "layer '{name}' corr {c:.6} < {min_corr} (rel_l2={r:.6})"
        );
    }

    corrs.sort_by(|a, b| a.total_cmp(b));
    let median_corr = corrs[corrs.len() / 2];
    eprintln!(
        "WHISPER-SMALL 41-LAYER ORACLE PASS: min={worst_corr:.6} ({worst_name}, rel_l2={worst_rl2:.6}) median={median_corr:.6}"
    );

    // 2. Explicit language vs invalid language
    let mut en_opts = RunOptions {
        language: Some("en"),
        ..RunOptions::default()
    };
    let out_en = model.transcribe(&samples, &mut en_opts).expect("explicit en");
    assert_eq!(out_en.language.as_deref(), Some("en"));
    assert_eq!(out_en.text, EXPECTED_SMALL_JFK);

    let mut bad_opts = RunOptions {
        language: Some("zz"),
        ..RunOptions::default()
    };
    assert_eq!(
        model.transcribe(&samples, &mut bad_opts).unwrap_err().detail,
        DetailCode::UnsupportedLanguage
    );

    // 3. Prompt hints
    let mut prompt_opts = RunOptions {
        language: Some("en"),
        prompt: Some("fellow Americans, country"),
        ..RunOptions::default()
    };
    let out_p = model.transcribe(&samples, &mut prompt_opts).expect("prompt hint");
    eprintln!("whisper-small prompt hint: {:?}", out_p.text);
    assert_eq!(out_p.detail, DetailCode::Ok);
    assert!(
        out_p.text.contains("Americans") && out_p.text.contains("country"),
        "unexpected prompt-hint transcript: {:?}",
        out_p.text
    );

    // 4. Silence clip
    let silence = vec![0.0f32; 16_000 * 3];
    let mut sil_opts = RunOptions::default();
    let out_sil = model.transcribe(&silence, &mut sil_opts).expect("silence");
    eprintln!("whisper-small silence: detail={:?} text={:?}", out_sil.detail, out_sil.text);
    assert_eq!(out_sil.detail, DetailCode::Ok);

    // 5. Cancellation (pre-cancelled)
    let canceller = Canceller::new();
    canceller.cancel(1);
    let mut cancel_opts = RunOptions {
        cancel: CancelCheck::new(Some(&canceller), 1),
        ..RunOptions::default()
    };
    assert_eq!(
        model.transcribe(&samples, &mut cancel_opts).unwrap_err().detail,
        DetailCode::Cancelled
    );

    // 6. Temperature fallback path (T > 0 via RETURN_LOGITS_ONLY reusing DSP Cross-KV)
    model.set_fallback_config(FallbackConfig {
        temperature: 0.2,
        temperature_inc: 0.0,
        seed: 42,
        ..FallbackConfig::default()
    });
    let mut temp_opts = RunOptions {
        language: Some("en"),
        ..RunOptions::default()
    };
    let out_t = model.transcribe(&samples, &mut temp_opts).expect("T=0.2 fallback path");
    eprintln!("whisper-small T=0.2: detail={:?} text={:?}", out_t.detail, out_t.text);
    assert_eq!(out_t.detail, DetailCode::Ok);
    assert!(
        out_t.text.contains("Americans") && out_t.text.contains("country"),
        "unexpected T=0.2 transcript: {:?}",
        out_t.text
    );
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "slow in debug mode; run with cargo test --release -p roar-hexagon --test whisper_dsp_oracle"
)]
fn whisper_turbo_jfk_end_to_end() {
    let _guard = HOST_SIM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let model_path = find_local_fixture(TURBO_MODEL_REL).expect("missing whisper-turbo GGUF");
    let jfk_path = find_local_fixture(JFK_REL).expect("missing jfk.wav");

    let t_load = Instant::now();
    let gguf = GgufFile::open(&model_path).expect("open whisper-turbo GGUF");
    let transport = HostSimTransport::open_default().expect("open HostSimTransport");
    let mut model = WhisperDspModel::load(gguf, Box::new(transport), 4).expect("load turbo");
    eprintln!("whisper-turbo load: {:.2}s", t_load.elapsed().as_secs_f64());

    let jfk_bytes = std::fs::read(&jfk_path).expect("read jfk.wav bytes");
    let samples = read_wav_all(&jfk_bytes).expect("decode jfk.wav");

    let mut opts = RunOptions::default();
    let t_run = Instant::now();
    let out = model.transcribe(&samples, &mut opts).expect("whisper-turbo transcribe");
    eprintln!(
        "whisper-turbo JFK: wall={:.2}s mel={:.1}ms enc={:.1}ms dec={:.1}ms lang={:?} text={:?}",
        t_run.elapsed().as_secs_f64(),
        out.timings.mel_ms,
        out.timings.encode_ms,
        out.timings.decode_ms,
        out.language,
        out.text
    );
    assert_eq!(out.detail, DetailCode::Ok);
    assert_eq!(out.language.as_deref(), Some("en"));
    assert_eq!(out.text, EXPECTED_TURBO_JFK);
}
