use std::fs;
use std::path::{Path, PathBuf};

use roar_core::cancel::CancelCheck;
use roar_core::gguf::GgufFile;
use roar_core::{
    BackendKind, Canceller, DetailCode, RunOptions, SpeechBackend, SpeechModel, VecLayerObserver,
};
use roar_vulkan::{VulkanBackend, VulkanConfig, WhisperVulkanModel};

const WSMALL_REL: &str = "missions/roar-v02/hf-mirror/roar-models/whisper-small-Q8_0.gguf";
const WTURBO_REL: &str = "missions/roar-v02/hf-mirror/roar-models/whisper-large-v3-turbo-Q8_0.gguf";
const JFK_REL: &str = "hmx-dev/tc/samples/jfk.wav";
const ORACLE_SMALL_REL: &str = "missions/roar-rust-s3/oracle/whisper-small-jfk";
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

fn load_wav_mono_f32(path: &Path) -> Vec<f32> {
    let bytes = fs::read(path).expect("read wav");
    assert!(&bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE");
    let mut pos = 12usize;
    let mut channels = 1u16;
    let mut bits_per_sample = 16u16;
    let mut audio_format = 1u16;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]])
            as usize;
        pos += 8;
        if id == b"fmt " {
            audio_format = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]);
            bits_per_sample = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
        } else if id == b"data" {
            let data = &bytes[pos..(pos + sz).min(bytes.len())];
            if audio_format == 1 && bits_per_sample == 16 {
                let frames = (data.len() / 2) / channels as usize;
                let mut out = Vec::with_capacity(frames);
                for f in 0..frames {
                    let mut sum = 0.0f32;
                    for c in 0..channels as usize {
                        let o = (f * channels as usize + c) * 2;
                        sum += i16::from_le_bytes([data[o], data[o + 1]]) as f32 / 32768.0;
                    }
                    out.push(sum / channels as f32);
                }
                return out;
            } else if audio_format == 3 && bits_per_sample == 32 {
                let frames = (data.len() / 4) / channels as usize;
                let mut out = Vec::with_capacity(frames);
                for f in 0..frames {
                    let mut sum = 0.0f32;
                    for c in 0..channels as usize {
                        let o = (f * channels as usize + c) * 4;
                        sum += f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
                    }
                    out.push(sum / channels as f32);
                }
                return out;
            } else {
                panic!("unsupported wav format={audio_format} bps={bits_per_sample}");
            }
        }
        pos += sz + (sz & 1);
    }
    panic!("wav data chunk not found");
}

fn read_f32_bin(path: &Path) -> Vec<f32> {
    let bytes = fs::read(path).expect("read oracle bin");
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
    let ma: f64 = a.iter().map(|&x| x as f64).sum::<f64>() / n;
    let mb: f64 = b.iter().map(|&x| x as f64).sum::<f64>() / n;
    let mut num = 0.0f64;
    let mut da = 0.0f64;
    let mut db = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xa = x as f64 - ma;
        let yb = y as f64 - mb;
        num += xa * yb;
        da += xa * xa;
        db += yb * yb;
    }
    let den = (da * db).sqrt();
    if den == 0.0 {
        if da == 0.0 && db == 0.0 { 1.0 } else { 0.0 }
    } else {
        num / den
    }
}

fn parse_manifest_entries(json: &str) -> Vec<(String, String)> {
    let mut entries = Vec::new();
    for line in json.lines() {
        let t = line.trim();
        if !t.starts_with("{\"name\":\"") {
            continue;
        }
        let name_start = "{\"name\":\"".len();
        let name_end = t[name_start..].find('"').unwrap() + name_start;
        let name = t[name_start..name_end].to_string();

        let file_key = "\"file\":\"";
        let fs_pos = t.find(file_key).unwrap() + file_key.len();
        let fe_pos = t[fs_pos..].find('"').unwrap() + fs_pos;
        let file = t[fs_pos..fe_pos].to_string();
        entries.push((name, file));
    }
    entries
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "slow in debug mode; run with cargo test --release -p roar-vulkan --test whisper_vk_oracle"
)]
fn whisper_small_41_layer_oracle_and_timings() {
    if !VulkanBackend::is_available() {
        eprintln!("SKIP: Vulkan not available on this host");
        return;
    }
    let (Some(model_path), Some(jfk_path), Some(oracle_dir)) = (
        find_local_fixture(WSMALL_REL),
        find_local_fixture(JFK_REL),
        find_local_fixture(ORACLE_SMALL_REL),
    ) else {
        eprintln!("SKIP: local whisperSmall/jfk/oracle fixtures missing");
        return;
    };

    let backend = VulkanBackend::new(VulkanConfig::default());
    let gguf = GgufFile::open(&model_path).expect("open whisperSmall gguf");
    let mut model = backend.load_gguf(gguf, 6).expect("load whisperSmall vk");
    assert_eq!(model.arch_name(), "whisper");
    assert_eq!(model.backend(), BackendKind::Vulkan);
    assert_eq!(model.decoder_backend(), BackendKind::Vulkan);

    let pcm = load_wav_mono_f32(&jfk_path);

    let mut obs = VecLayerObserver::new();
    let mut opts = RunOptions {
        observer: Some(&mut obs),
        ..Default::default()
    };
    let out = model.transcribe(&pcm, &mut opts).expect("whisperSmall oracle");
    assert_eq!(out.language.as_deref(), Some("en"), "expected detected lang 'en'");
    assert_eq!(out.text, EXPECTED_SMALL_JFK, "whisperSmall JFK mismatch");

    let manifest = fs::read_to_string(oracle_dir.join("manifest.json")).expect("read manifest");
    let oracle_entries = parse_manifest_entries(&manifest);
    assert_eq!(oracle_entries.len(), 41, "expected 41 oracle layers");
    assert_eq!(
        obs.dumps.len(),
        41,
        "expected 41 observed layers, got {}",
        obs.dumps.len()
    );

    let mut corrs = Vec::with_capacity(41);
    let mut worst_layer = String::new();
    let mut worst_corr = 2.0f64;
    for (dump, (exp_name, exp_file)) in obs.dumps.iter().zip(oracle_entries.iter()) {
        assert_eq!(&dump.name, exp_name, "layer name mismatch");
        let golden = read_f32_bin(&oracle_dir.join(exp_file));
        let c = pearson_corr(&dump.data, &golden);
        if c < worst_corr {
            worst_corr = c;
            worst_layer = dump.name.clone();
        }
        corrs.push(c);
        // BaselineVk11/MaliValhall multiply FP32 activations * Q8_0 weights (more accurate than
        // roar-cpu's Q8_0-quantized activations), so layers 6-11 differ slightly (~0.9988) while
        // Dp4aVk13 matches Q8_0 activations (~0.99995). Assert strict >= 0.999 on encoder_out,
        // stem, mel, and every decoder logit step, and >= 0.9985 on every intermediate layer.
        let min_thresh = if dump.name.starts_with("encoder_layer_") {
            0.9985
        } else {
            0.999
        };
        assert!(
            c >= min_thresh,
            "layer {} corr={:.6} < {min_thresh} (first4 vk={:?} ref={:?})",
            dump.name,
            c,
            &dump.data[..4.min(dump.data.len())],
            &golden[..4.min(golden.len())]
        );
    }
    corrs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "WHISPER SMALL 41-LAYER ORACLE PASS: min={:.6} ({worst_layer}), median={:.6}, max={:.6}, text='{}'",
        corrs[0],
        corrs[corrs.len() / 2],
        corrs[corrs.len() - 1],
        out.text
    );

    // Timed run (no observer).
    let mut opts_fast = RunOptions::default();
    let fast = model.transcribe(&pcm, &mut opts_fast).expect("whisperSmall fast");
    assert_eq!(fast.text, out.text);
    println!(
        "WHISPER SMALL RTX TIMINGS: mel={:.2}ms enc={:.2}ms dec={:.2}ms total={:.2}ms",
        fast.timings.mel_ms, fast.timings.encode_ms, fast.timings.decode_ms, fast.timings.total_ms
    );
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "slow in debug mode; run with cargo test --release -p roar-vulkan --test whisper_vk_oracle"
)]
fn whisper_turbo_features_and_device_lost_fallback() {
    if !VulkanBackend::is_available() {
        eprintln!("SKIP: Vulkan not available on this host");
        return;
    }
    let (Some(model_path), Some(jfk_path)) =
        (find_local_fixture(WTURBO_REL), find_local_fixture(JFK_REL))
    else {
        eprintln!("SKIP: local whisper turbo/jfk fixtures missing");
        return;
    };

    let gguf = GgufFile::open(&model_path).expect("open whisper turbo gguf");
    let mut model =
        WhisperVulkanModel::load(gguf, 6, &VulkanConfig::default()).expect("load whisper turbo vk");
    let pcm = load_wav_mono_f32(&jfk_path);

    // 1. Exact JFK + auto lang detect = "en".
    let mut opts = RunOptions::default();
    let out = model.transcribe(&pcm, &mut opts).expect("whisper turbo jfk");
    assert_eq!(out.language.as_deref(), Some("en"));
    assert_eq!(out.text, EXPECTED_TURBO_JFK, "whisper turbo JFK mismatch");
    println!(
        "WHISPER TURBO RTX TIMINGS: mel={:.2}ms enc={:.2}ms dec={:.2}ms total={:.2}ms text='{}'",
        out.timings.mel_ms, out.timings.encode_ms, out.timings.decode_ms, out.timings.total_ms, out.text
    );

    // 2. Prompt hints (<|startofprev|>).
    let mut opts_p = RunOptions {
        prompt: Some("fellow Americans"),
        ..Default::default()
    };
    let prompted = model.transcribe(&pcm, &mut opts_p).expect("whisper turbo prompt");
    assert!(!prompted.text.is_empty());

    // 3. Language validation (unsupported language fails fast).
    let mut opts_bad_lang = RunOptions {
        language: Some("zz_invalid"),
        ..Default::default()
    };
    let err = model.transcribe(&pcm, &mut opts_bad_lang).unwrap_err();
    assert_eq!(err.detail, DetailCode::UnsupportedLanguage);

    // 4. Silence runs cleanly (empty or no-speech).
    let silence = vec![0.0f32; 16000 * 2];
    let mut opts_sil = RunOptions::default();
    let sil = model.transcribe(&silence, &mut opts_sil).expect("whisper turbo silence");
    println!("WHISPER TURBO SILENCE: text={:?} lang={:?}", sil.text, sil.language);

    // 5. Cancellation.
    let canceller = Canceller::new();
    canceller.cancel(5);
    let mut opts_cancel = RunOptions {
        cancel: CancelCheck::new(Some(&canceller), 5),
        ..Default::default()
    };
    let err_c = model.transcribe(&pcm, &mut opts_cancel).unwrap_err();
    assert_eq!(err_c.detail, DetailCode::Cancelled);

    // 6. Simulated VK_ERROR_DEVICE_LOST -> seamless CPU fallback.
    model.simulate_device_lost();
    let mut opts_fb = RunOptions::default();
    let fb = model.transcribe(&pcm, &mut opts_fb).expect("whisper turbo fallback");
    assert_eq!(fb.text, out.text);
    assert_eq!(model.backend(), BackendKind::Cpu);
    assert_eq!(model.decoder_backend(), BackendKind::Cpu);
    println!("WHISPER TURBO DEVICE_LOST CPU FALLBACK PASS");
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "slow in debug mode; run with cargo test --release -p roar-vulkan --test whisper_vk_oracle"
)]
fn whisper_turbo_mid_encode_cancel_keeps_gpu_healthy() {
    use std::sync::Arc;
    use std::time::Duration;

    if !VulkanBackend::is_available() {
        eprintln!("SKIP: Vulkan not available on this host");
        return;
    }
    let (Some(model_path), Some(jfk_path)) =
        (find_local_fixture(WTURBO_REL), find_local_fixture(JFK_REL))
    else {
        eprintln!("SKIP: local whisper turbo/jfk fixtures missing");
        return;
    };

    let gguf = GgufFile::open(&model_path).expect("open whisper turbo gguf");
    let mut model =
        WhisperVulkanModel::load(gguf, 6, &VulkanConfig::default()).expect("load whisper turbo vk");
    let pcm = load_wav_mono_f32(&jfk_path);
    assert_eq!(model.backend(), BackendKind::Vulkan);
    assert_eq!(model.decoder_backend(), BackendKind::Vulkan);

    // 1. Mid-encode cancel via background thread during active GPU fence wait (~40 ms into ~400 ms encode).
    let canceller = Arc::new(Canceller::new());
    let canceller_bg = Arc::clone(&canceller);
    let cancel_thread = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(40));
        canceller_bg.cancel(77);
    });
    let mut opts_mid = RunOptions {
        cancel: CancelCheck::new(Some(&canceller), 77),
        ..Default::default()
    };
    let err_mid = model
        .transcribe(&pcm, &mut opts_mid)
        .expect_err("mid-encode cancel must return Cancelled");
    cancel_thread.join().unwrap();
    assert_eq!(err_mid.detail, DetailCode::Cancelled);
    assert_eq!(model.backend(), BackendKind::Vulkan, "cancel must not downgrade GPU to CPU");
    assert_eq!(model.decoder_backend(), BackendKind::Vulkan);

    // 2. Next job on the exact same model (no reload) must run on Vulkan GPU and match JFK.
    let mut opts_next = RunOptions::default();
    let out_next = model
        .transcribe(&pcm, &mut opts_next)
        .expect("post-cancel GPU run must succeed");
    assert_eq!(out_next.text, EXPECTED_TURBO_JFK);
    assert_eq!(model.backend(), BackendKind::Vulkan, "post-cancel job must stay on Vulkan");
    assert_eq!(model.decoder_backend(), BackendKind::Vulkan);

    // 3. Deterministic cancel right inside encoder layer observer (exercises open-batch abort) ->
    //    following job still runs cleanly on Vulkan GPU.
    struct CancelAtLayerObserver {
        canceller: Arc<Canceller>,
        job: i64,
    }
    impl roar_core::LayerObserver for CancelAtLayerObserver {
        fn observe(&mut self, name: &str, _shape: &[usize], _data: &[f32]) {
            if name == "encoder_layer_2" {
                self.canceller.cancel(self.job);
            }
        }
    }
    let mut obs = CancelAtLayerObserver {
        canceller: Arc::clone(&canceller),
        job: 88,
    };
    let mut opts_obs_cancel = RunOptions {
        cancel: CancelCheck::new(Some(&canceller), 88),
        observer: Some(&mut obs),
        ..Default::default()
    };
    let err_obs = model
        .transcribe(&pcm, &mut opts_obs_cancel)
        .expect_err("layer-observer cancel must return Cancelled");
    assert_eq!(err_obs.detail, DetailCode::Cancelled);
    assert_eq!(model.backend(), BackendKind::Vulkan);

    let mut opts_after_obs = RunOptions::default();
    let out_after_obs = model
        .transcribe(&pcm, &mut opts_after_obs)
        .expect("post-observer-cancel GPU run must succeed");
    assert_eq!(out_after_obs.text, EXPECTED_TURBO_JFK);
    assert_eq!(model.backend(), BackendKind::Vulkan);
    assert_eq!(model.decoder_backend(), BackendKind::Vulkan);
    println!(
        "WHISPER TURBO MID-ENCODE CANCEL PASS: post_cancel_total={:.2}ms backend={:?}",
        out_next.timings.total_ms,
        model.backend()
    );
}
