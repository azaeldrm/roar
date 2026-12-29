use std::path::{Path, PathBuf};

use roar_core::audio::read_wav_all;
use roar_core::gguf::GgufFile;
use roar_core::{DetailCode, RunOptions, SpeechModel, VecLayerObserver};
use roar_cpu::whisper::WhisperModel;

const WHISPER_SMALL_REL: &str =
    "missions/roar-v02/hf-mirror/roar-models/whisper-small-Q8_0.gguf";
const WHISPER_TURBO_REL: &str =
    "missions/roar-v02/hf-mirror/roar-models/whisper-large-v3-turbo-Q8_0.gguf";
const JFK_REL: &str = "hmx-dev/tc/samples/jfk.wav";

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

const EXPECTED_SMALL_JFK: &str =
    "And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.";
const EXPECTED_SMALL_JFK_HINTED: &str =
    "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.";
const EXPECTED_TURBO_JFK: &str =
    "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.";
// Matches v0.3.0 (pk-bench-host) verbatim on 5s pure-zero PCM (Whisper's high-logprob hallucination).
const EXPECTED_V030_SILENCE_5S: &str = "you";

fn load_jfk(wav_path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(wav_path).expect("read jfk.wav");
    read_wav_all(&bytes).expect("parse jfk.wav")
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "slow in debug mode; run with cargo test --release -p roar-cpu --test whisper_e2e"
)]
fn whisper_small_jfk_silence_hints_observer_and_lang() {
    let (Some(model_path), Some(jfk_path)) = (
        find_local_fixture(WHISPER_SMALL_REL),
        find_local_fixture(JFK_REL),
    ) else {
        eprintln!("skipping whisper_small_jfk test: model or wav missing");
        return;
    };

    let gguf = GgufFile::open(&model_path).expect("open whisper-small");
    let mut model = WhisperModel::load(gguf, 8).expect("load whisper-small");
    assert_eq!(model.arch_name(), "whisper");
    assert!(model.capabilities().is_whisper);
    assert!(model.capabilities().supports_prompt);
    assert!(model.capabilities().supports_lang_detect);

    let pcm = load_jfk(&jfk_path);

    // 1. Auto-detect JFK + LayerObserver oracle capture
    let mut obs = VecLayerObserver::new();
    let mut opts = RunOptions {
        observer: Some(&mut obs),
        ..Default::default()
    };
    let out = model.transcribe(&pcm, &mut opts).expect("transcribe jfk");
    eprintln!(
        "[whisper-small] jfk: lang={:?} detail={:?} tokens={} mel={:.1}ms enc={:.1}ms dec={:.1}ms total={:.1}ms",
        out.language,
        out.detail,
        out.token_ids.len(),
        out.timings.mel_ms,
        out.timings.encode_ms,
        out.timings.decode_ms,
        out.timings.total_ms
    );
    assert_eq!(out.language.as_deref(), Some("en"));
    assert_eq!(out.detail, DetailCode::Ok);
    assert_eq!(out.text, EXPECTED_SMALL_JFK);

    // Check observer captured all expected oracle layers with exact shapes
    let shape_of = |target: &str| -> Option<&[usize]> {
        obs.dumps
            .iter()
            .find(|d| d.name == target)
            .map(|d| d.shape.as_slice())
    };
    assert_eq!(shape_of("mel"), Some(&[80, 3000][..]));
    assert_eq!(shape_of("encoder_stem"), Some(&[1500, 768][..]));
    assert_eq!(shape_of("encoder_layer_0"), Some(&[1500, 768][..]));
    assert_eq!(shape_of("encoder_layer_11"), Some(&[1500, 768][..]));
    assert_eq!(shape_of("encoder_out"), Some(&[1500, 768][..]));
    assert_eq!(shape_of("decoder_logits_step_0"), Some(&[51865][..]));
    assert!(
        obs.dumps.iter().all(|d| !d.data.is_empty()),
        "observer dump had empty tensor"
    );

    // 2. Explicit language ("en")
    let mut opts_en = RunOptions {
        language: Some("en"),
        ..Default::default()
    };
    let out_en = model.transcribe(&pcm, &mut opts_en).expect("explicit en");
    assert_eq!(out_en.language.as_deref(), Some("en"));
    assert_eq!(out_en.text, EXPECTED_SMALL_JFK);

    // 3. Invalid explicit language -> UnsupportedLanguage
    let mut opts_bad = RunOptions {
        language: Some("zz_invalid"),
        ..Default::default()
    };
    let err = model
        .transcribe(&pcm, &mut opts_bad)
        .expect_err("expected UnsupportedLanguage");
    assert_eq!(err.detail, DetailCode::UnsupportedLanguage);

    // 4. Prompt hints (matches v0.3.0 pk-bench-host --hints "Fellow Americans." verbatim)
    let mut opts_prompt = RunOptions {
        language: Some("en"),
        prompt: Some("Fellow Americans."),
        ..Default::default()
    };
    let out_prompt = model.transcribe(&pcm, &mut opts_prompt).expect("prompt hint");
    assert_eq!(out_prompt.detail, DetailCode::Ok);
    assert_eq!(out_prompt.text, EXPECTED_SMALL_JFK_HINTED);

    // 5. Silence (5s pure digital zero) — matches v0.3.0 pk-bench-host verbatim
    let silence = vec![0.0f32; 16_000 * 5];
    let mut opts_sil = RunOptions::default();
    let out_sil = model.transcribe(&silence, &mut opts_sil).expect("silence");
    eprintln!(
        "[whisper-small] silence: len={} lang={:?} total={:.1}ms",
        out_sil.text.len(),
        out_sil.language,
        out_sil.timings.total_ms
    );
    assert_eq!(out_sil.text, EXPECTED_V030_SILENCE_5S);
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "slow in debug mode; run with cargo test --release -p roar-cpu --test whisper_e2e"
)]
fn whisper_turbo_jfk_and_silence() {
    let (Some(model_path), Some(jfk_path)) = (
        find_local_fixture(WHISPER_TURBO_REL),
        find_local_fixture(JFK_REL),
    ) else {
        eprintln!("skipping whisper_turbo_jfk test: model or wav missing");
        return;
    };

    let gguf = GgufFile::open(&model_path).expect("open whisper-turbo");
    let mut model = WhisperModel::load(gguf, 8).expect("load whisper-turbo");
    assert_eq!(model.arch_name(), "whisper");

    let pcm = load_jfk(&jfk_path);

    // 1. Auto-detect JFK
    let mut opts = RunOptions::default();
    let out = model.transcribe(&pcm, &mut opts).expect("transcribe jfk turbo");
    eprintln!(
        "[whisper-turbo] jfk: lang={:?} detail={:?} tokens={} mel={:.1}ms enc={:.1}ms dec={:.1}ms total={:.1}ms",
        out.language,
        out.detail,
        out.token_ids.len(),
        out.timings.mel_ms,
        out.timings.encode_ms,
        out.timings.decode_ms,
        out.timings.total_ms
    );
    assert_eq!(out.language.as_deref(), Some("en"));
    assert_eq!(out.detail, DetailCode::Ok);
    assert_eq!(out.text, EXPECTED_TURBO_JFK);

    // 2. Silence (5s pure digital zero) — matches v0.3.0 pk-bench-host verbatim
    let silence = vec![0.0f32; 16_000 * 5];
    let mut opts_sil = RunOptions::default();
    let out_sil = model.transcribe(&silence, &mut opts_sil).expect("silence turbo");
    eprintln!(
        "[whisper-turbo] silence: len={} lang={:?} total={:.1}ms",
        out_sil.text.len(),
        out_sil.language,
        out_sil.timings.total_ms
    );
    assert_eq!(out_sil.text, EXPECTED_V030_SILENCE_5S);
}
