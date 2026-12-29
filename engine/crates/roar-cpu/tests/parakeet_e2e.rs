use std::path::{Path, PathBuf};

use roar_core::audio::read_wav_all;
use roar_core::cancel::CancelCheck;
use roar_core::gguf::GgufFile;
use roar_core::{
    BackendKind, Canceller, DetailCode, RunOptions, SpeechModel, VecLayerObserver,
};
use roar_cpu::parakeet::ParakeetModel;

const MODEL_110M_REL: &str = "missions/roar-parakeet/models/parakeet-tdt_ctc-110m-Q8_0.gguf";
const MODEL_ULTRA_REL: &str = "missions/roar-parakeet/models/parakeet-ultra-Q8_0.gguf";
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

fn check_observer_dumps(observer: &VecLayerObserver, n_layers: usize) {
    let names: Vec<&str> = observer.dumps.iter().map(|d| d.name.as_str()).collect();
    assert!(names.contains(&"mel"), "missing mel dump");
    assert!(names.contains(&"encoder_stem"), "missing encoder_stem dump");
    for i in 0..n_layers {
        let lname = format!("encoder_layer_{i}");
        assert!(names.contains(&lname.as_str()), "missing {lname} dump");
    }
    assert!(names.contains(&"encoder_out"), "missing encoder_out dump");
    assert!(
        names.contains(&"joint_enc_proj"),
        "missing joint_enc_proj dump"
    );
    assert!(
        names.contains(&"tdt_logits_step_0"),
        "missing tdt_logits_step_0 dump"
    );

    for dump in &observer.dumps {
        let expected_len: usize = dump.shape.iter().product();
        assert_eq!(
            dump.data.len(),
            expected_len,
            "shape mismatch for {}",
            dump.name
        );
        assert!(
            dump.data.iter().all(|v| v.is_finite()),
            "non-finite value in {}",
            dump.name
        );
    }
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "slow in debug mode; run with cargo test --release -p roar-cpu --test parakeet_e2e"
)]
fn parakeet_110m_jfk_silence_lang_and_cancel() {
    let (Some(model_path), Some(jfk_wav)) =
        (find_local_fixture(MODEL_110M_REL), find_local_fixture(JFK_REL))
    else {
        eprintln!("skipping parakeet_110m_jfk_silence_lang_and_cancel: missing fixture(s)");
        return;
    };

    let wav_bytes = std::fs::read(&jfk_wav).expect("read jfk.wav");
    let samples = read_wav_all(&wav_bytes).expect("parse jfk.wav");
    assert!(!samples.is_empty());

    let gguf = GgufFile::open(&model_path).expect("open parakeet110m gguf");
    let mut model = ParakeetModel::load(gguf, 6).expect("load parakeet110m");

    assert_eq!(model.arch_name(), "parakeet");
    assert_eq!(model.backend(), BackendKind::Cpu);
    assert_eq!(model.decoder_backend(), BackendKind::Cpu);
    assert!(model.capabilities().supports_vocabulary);
    assert!(!model.capabilities().supports_prompt);
    assert!(!model.capabilities().is_whisper);

    // Language validation: "en" ok, "fr" unsupported on English-only 110m.
    let mut bad_lang = RunOptions {
        language: Some("fr"),
        ..RunOptions::default()
    };
    let err = model
        .transcribe(&samples, &mut bad_lang)
        .expect_err("fr should be unsupported on 110m");
    assert_eq!(err.detail, DetailCode::UnsupportedLanguage);

    // Cancellation.
    let canceller = Canceller::new();
    canceller.cancel(3);
    let mut cancel_opts = RunOptions {
        cancel: CancelCheck::new(Some(&canceller), 3),
        ..RunOptions::default()
    };
    let cancel_err = model
        .transcribe(&samples, &mut cancel_opts)
        .expect_err("cancelled run should abort");
    assert_eq!(cancel_err.detail, DetailCode::Cancelled);

    // Silence -> empty string.
    let silence = vec![0.0f32; 16000 * 2];
    let mut sil_opts = RunOptions::default();
    let sil_out = model
        .transcribe(&silence, &mut sil_opts)
        .expect("transcribe silence");
    assert_eq!(sil_out.detail, DetailCode::Ok);
    assert_eq!(sil_out.text, "");

    // JFK with valid language="en" and LayerObserver.
    let mut observer = VecLayerObserver::new();
    let mut opts = RunOptions {
        language: Some("en"),
        observer: Some(&mut observer),
        ..RunOptions::default()
    };
    let out = model.transcribe(&samples, &mut opts).expect("transcribe jfk");
    eprintln!(
        "parakeet110m jfk (6t): mel={:.1}ms encode={:.1}ms decode={:.1}ms total={:.1}ms tokens={}",
        out.timings.mel_ms,
        out.timings.encode_ms,
        out.timings.decode_ms,
        out.timings.total_ms,
        out.token_ids.len()
    );
    assert_eq!(out.detail, DetailCode::Ok);
    assert_eq!(out.text, EXPECTED_110M_JFK);
    check_observer_dumps(&observer, 17);
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "slow in debug mode; run with cargo test --release -p roar-cpu --test parakeet_e2e"
)]
fn parakeet_ultra_jfk_silence_hints_observer_and_lang() {
    let (Some(model_path), Some(jfk_wav)) = (
        find_local_fixture(MODEL_ULTRA_REL),
        find_local_fixture(JFK_REL),
    ) else {
        eprintln!(
            "skipping parakeet_ultra_jfk_silence_hints_observer_and_lang: missing fixture(s)"
        );
        return;
    };

    let wav_bytes = std::fs::read(&jfk_wav).expect("read jfk.wav");
    let samples = read_wav_all(&wav_bytes).expect("parse jfk.wav");
    assert!(!samples.is_empty());

    let gguf = GgufFile::open(&model_path).expect("open parakeetUltra gguf");
    let mut model = ParakeetModel::load(gguf, 6).expect("load parakeetUltra");

    assert_eq!(model.arch_name(), "parakeet");
    assert_eq!(model.backend(), BackendKind::Cpu);
    assert_eq!(model.decoder_backend(), BackendKind::Cpu);
    assert!(model.capabilities().supports_vocabulary);
    assert!(model.capabilities().supports_lang_detect);
    assert!(!model.capabilities().supports_prompt);
    assert!(!model.capabilities().is_whisper);

    // Language validation.
    let mut bad_lang = RunOptions {
        language: Some("xx-invalid"),
        ..RunOptions::default()
    };
    let err = model
        .transcribe(&samples, &mut bad_lang)
        .expect_err("invalid lang should fail");
    assert_eq!(err.detail, DetailCode::UnsupportedLanguage);

    // Silence -> empty string.
    let silence = vec![0.0f32; 16000 * 2];
    let mut sil_opts = RunOptions::default();
    let sil_out = model
        .transcribe(&silence, &mut sil_opts)
        .expect("transcribe silence");
    assert_eq!(sil_out.detail, DetailCode::Ok);
    assert_eq!(sil_out.text, "");

    // JFK plain + LayerObserver.
    let mut observer = VecLayerObserver::new();
    let mut opts = RunOptions {
        language: Some("en"),
        observer: Some(&mut observer),
        ..RunOptions::default()
    };
    let out = model.transcribe(&samples, &mut opts).expect("transcribe jfk");
    eprintln!(
        "parakeetUltra jfk (6t): mel={:.1}ms encode={:.1}ms decode={:.1}ms total={:.1}ms tokens={} dumps={}",
        out.timings.mel_ms,
        out.timings.encode_ms,
        out.timings.decode_ms,
        out.timings.total_ms,
        out.token_ids.len(),
        observer.dumps.len()
    );
    assert_eq!(out.detail, DetailCode::Ok);
    assert_eq!(out.text, EXPECTED_ULTRA_JFK);
    check_observer_dumps(&observer, 24);

    // PhraseBoost hints path executes cleanly without breaking silence or speech.
    let vocab = vec!["Americans".to_string(), "Postgres".to_string()];
    let mut hint_opts = RunOptions {
        vocabulary: &vocab,
        ..RunOptions::default()
    };
    let hint_out = model
        .transcribe(&samples, &mut hint_opts)
        .expect("transcribe jfk with hints");
    assert_eq!(hint_out.detail, DetailCode::Ok);
    assert_eq!(hint_out.text, EXPECTED_ULTRA_JFK);

    // Silence with hints must still emit empty string (blank protection).
    let mut sil_hint_opts = RunOptions {
        vocabulary: &vocab,
        ..RunOptions::default()
    };
    let sil_hint_out = model
        .transcribe(&silence, &mut sil_hint_opts)
        .expect("transcribe silence with hints");
    assert_eq!(sil_hint_out.text, "");
}
