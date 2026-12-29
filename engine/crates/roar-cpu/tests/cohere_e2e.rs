use std::path::Path;

use roar_core::audio::read_wav_all;
use roar_core::cancel::CancelCheck;
use roar_core::gguf::GgufFile;
use roar_core::{
    BackendKind, Canceller, DetailCode, RunOptions, SpeechBackend, VecLayerObserver,
};
use roar_cpu::cohere::{is_cjk_dominant, strip_unicode_space};
use roar_cpu::CpuBackend;

const MODEL_REL: &str =
    "missions/roar-v02/hf-mirror/roar-models/cohere-transcribe-2.0-nano-Q8_0.gguf";
const JFK_REL: &str = "hmx-dev/tc/samples/jfk.wav";
const EXPECTED_JFK: &str = "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.";

fn find_local_fixture(rel: &str) -> Option<std::path::PathBuf> {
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
fn unicode_and_cjk_helpers() {
    assert_eq!(strip_unicode_space(" \u{00A0}\u{3000}hello\t\n "), "hello");
    assert_eq!(strip_unicode_space("   "), "");
    assert!(is_cjk_dominant("こんにちは世界"));
    assert!(!is_cjk_dominant("Hello world"));
    assert!(!is_cjk_dominant(""));
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "slow in debug mode; run with cargo test --release -p roar-cpu --test cohere_e2e"
)]
fn cohere_nano_jfk_e2e_observer_and_cancel() {
    let (Some(model_path), Some(jfk_wav)) =
        (find_local_fixture(MODEL_REL), find_local_fixture(JFK_REL))
    else {
        eprintln!("skipping cohere_nano_jfk_e2e_observer_and_cancel: missing fixture(s)");
        return;
    };

    let wav_bytes = std::fs::read(&jfk_wav).expect("read jfk.wav");
    let samples = read_wav_all(&wav_bytes).expect("parse jfk.wav");
    assert!(!samples.is_empty());

    let gguf = GgufFile::open(&model_path).expect("open cohere nano gguf");
    let backend = CpuBackend;
    let mut model = backend.load_gguf(gguf, 6).expect("load cohere nano");

    assert_eq!(model.arch_name(), "cohere_v2");
    assert_eq!(model.backend(), BackendKind::Cpu);
    assert_eq!(model.decoder_backend(), BackendKind::Cpu);

    // Unsupported language fails fast.
    let mut bad_lang_opts = RunOptions {
        language: Some("xx-invalid"),
        ..RunOptions::default()
    };
    let bad_err = model
        .transcribe(&samples, &mut bad_lang_opts)
        .expect_err("invalid language should fail");
    assert_eq!(bad_err.detail, DetailCode::UnsupportedLanguage);

    // Pre-cancelled run aborts cleanly.
    let canceller = Canceller::new();
    canceller.cancel(7);
    let mut cancel_opts = RunOptions {
        cancel: CancelCheck::new(Some(&canceller), 7),
        ..RunOptions::default()
    };
    let cancel_err = model
        .transcribe(&samples, &mut cancel_opts)
        .expect_err("cancelled run should abort");
    assert_eq!(cancel_err.detail, DetailCode::Cancelled);

    // Full transcription with LayerObserver.
    let mut observer = VecLayerObserver::new();
    let mut opts = RunOptions {
        observer: Some(&mut observer),
        ..RunOptions::default()
    };
    let out = model
        .transcribe(&samples, &mut opts)
        .expect("transcribe jfk.wav");

    eprintln!(
        "cohere_nano jfk (6t): mel={:.1}ms encode={:.1}ms decode={:.1}ms total={:.1}ms detail={:?} tokens={}",
        out.timings.mel_ms,
        out.timings.encode_ms,
        out.timings.decode_ms,
        out.timings.total_ms,
        out.detail,
        out.token_ids.len()
    );
    eprintln!("transcript: {:?}", out.text);

    assert_eq!(out.detail, DetailCode::Ok);
    assert_eq!(out.text, EXPECTED_JFK);

    // Verify LayerObserver captured all expected layers with finite values.
    let names: Vec<&str> = observer.dumps.iter().map(|d| d.name.as_str()).collect();
    assert!(names.contains(&"mel"), "missing mel dump");
    assert!(names.contains(&"encoder_stem"), "missing encoder_stem dump");
    for i in 0..24 {
        let lname = format!("encoder_layer_{i}");
        assert!(
            names.contains(&lname.as_str()),
            "missing {lname} dump"
        );
    }
    assert!(names.contains(&"encoder_out"), "missing encoder_out dump");
    assert!(
        names.contains(&"decoder_logits_step_0"),
        "missing decoder_logits_step_0 dump"
    );
    let n_logit_steps = names
        .iter()
        .filter(|n| n.starts_with("decoder_logits_step_"))
        .count();
    assert_eq!(
        n_logit_steps,
        out.token_ids.len() + 1,
        "expected one logits dump per generated token plus EOS"
    );

    for dump in &observer.dumps {
        let expected_len: usize = dump.shape.iter().product();
        assert_eq!(dump.data.len(), expected_len, "shape mismatch for {}", dump.name);
        assert!(
            dump.data.iter().all(|v| v.is_finite()),
            "non-finite value in {}",
            dump.name
        );
    }
}
