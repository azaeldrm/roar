use std::fs;
use std::path::{Path, PathBuf};

use roar_core::cancel::CancelCheck;
use roar_core::gguf::GgufFile;
use roar_core::{
    BackendKind, Canceller, DetailCode, RunOptions, SpeechBackend, SpeechModel, VecLayerObserver,
};
use roar_vulkan::{CohereVulkanModel, VulkanBackend, VulkanConfig};

const NANO_REL: &str =
    "missions/roar-v02/hf-mirror/roar-models/cohere-transcribe-2.0-nano-Q8_0.gguf";
const TWO_B_REL: &str =
    "missions/roar-v02/hf-mirror/roar-models/cohere-transcribe-2.0-Q8_0.gguf";
const JFK_REL: &str = "hmx-dev/tc/samples/jfk.wav";
const ORACLE_REL: &str = "missions/roar-rust-s1/oracle/cohere-nano-jfk";
const EXPECTED_JFK: &str =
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
                let n = data.len() / 2;
                let frames = n / channels as usize;
                let mut out = Vec::with_capacity(frames);
                for f in 0..frames {
                    let mut sum = 0.0f32;
                    for c in 0..channels as usize {
                        let o = (f * channels as usize + c) * 2;
                        let s = i16::from_le_bytes([data[o], data[o + 1]]);
                        sum += s as f32 / 32768.0;
                    }
                    out.push(sum / channels as f32);
                }
                return out;
            } else if audio_format == 3 && bits_per_sample == 32 {
                let n = data.len() / 4;
                let frames = n / channels as usize;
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
    ignore = "slow in debug mode; run with cargo test --release -p roar-vulkan --test cohere_vk_oracle"
)]
fn cohere_nano_54_layer_oracle_and_features() {
    if !VulkanBackend::is_available() {
        eprintln!("SKIP: Vulkan not available on this host");
        return;
    }
    let cache_dir = std::env::temp_dir().join(format!("roar_vk_oracle_cache_{}", std::process::id()));
    let _ = fs::remove_dir_all(&cache_dir);

    let (Some(nano_path), Some(jfk_path), Some(oracle_dir)) = (
        find_local_fixture(NANO_REL),
        find_local_fixture(JFK_REL),
        find_local_fixture(ORACLE_REL),
    ) else {
        eprintln!("SKIP: local nano/jfk/oracle fixtures missing");
        return;
    };

    let cfg = VulkanConfig {
        pipeline_cache_dir: Some(cache_dir.clone()),
        low_priority: true,
        decoder_backend: BackendKind::Vulkan,
    };
    let backend = VulkanBackend::new(cfg);
    let gguf = GgufFile::open(&nano_path).expect("open nano gguf");
    let mut model = backend.load_gguf(gguf, 4).expect("load nano vk");
    assert_eq!(model.backend(), BackendKind::Vulkan);
    assert_eq!(model.decoder_backend(), BackendKind::Vulkan);

    let pcm = load_wav_mono_f32(&jfk_path);

    // 1. 54-layer golden oracle comparison.
    let mut obs = VecLayerObserver::new();
    let mut opts = RunOptions {
        observer: Some(&mut obs),
        ..Default::default()
    };
    let out = model.transcribe(&pcm, &mut opts).expect("nano oracle transcribe");
    assert_eq!(out.text, EXPECTED_JFK, "nano JFK transcript mismatch");

    let manifest = fs::read_to_string(oracle_dir.join("manifest.json"))
        .expect("read oracle manifest");
    let oracle_entries = parse_manifest_entries(&manifest);
    assert_eq!(oracle_entries.len(), 54, "expected 54 oracle layers");
    assert_eq!(
        obs.dumps.len(),
        54,
        "expected 54 observed layers, got {}",
        obs.dumps.len()
    );

    let mut corrs = Vec::with_capacity(54);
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
        assert!(
            c >= 0.999,
            "layer {} corr={:.6} < 0.999 (first4 vk={:?} ref={:?})",
            dump.name,
            c,
            &dump.data[..4.min(dump.data.len())],
            &golden[..4.min(golden.len())]
        );
    }
    corrs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let min_c = corrs[0];
    let med_c = corrs[corrs.len() / 2];
    println!(
        "NANO 54-LAYER ORACLE PASS: min={min_c:.6} ({worst_layer}), median={med_c:.6}, max={:.6}",
        corrs[corrs.len() - 1]
    );

    // 2. Fast-path timing run (no observer).
    let mut opts_fast = RunOptions::default();
    let fast_out = model.transcribe(&pcm, &mut opts_fast).expect("nano fast transcribe");
    assert_eq!(fast_out.text, EXPECTED_JFK);
    println!(
        "NANO RTX TIMINGS: mel={:.2}ms enc={:.2}ms dec={:.2}ms total={:.2}ms",
        fast_out.timings.mel_ms,
        fast_out.timings.encode_ms,
        fast_out.timings.decode_ms,
        fast_out.timings.total_ms
    );

    // 3. PhraseBoost check.
    let vocab = vec!["Americans".to_string(), "country".to_string()];
    let mut opts_boost = RunOptions {
        vocabulary: &vocab,
        ..Default::default()
    };
    let boost_out = model.transcribe(&pcm, &mut opts_boost).expect("nano phraseboost");
    assert!(!boost_out.text.is_empty());

    // 4. Silent audio check.
    let silence = vec![0.0f32; 16000 * 2];
    let mut opts_sil = RunOptions::default();
    let sil_out = model.transcribe(&silence, &mut opts_sil).expect("nano silence");
    assert_eq!(sil_out.text, "", "expected empty transcript for silence");

    // 5. Cancellation check.
    let canceller = Canceller::new();
    canceller.cancel(7);
    let mut opts_cancel = RunOptions {
        cancel: CancelCheck::new(Some(&canceller), 7),
        ..Default::default()
    };
    let err = model.transcribe(&pcm, &mut opts_cancel).unwrap_err();
    assert_eq!(err.detail, DetailCode::Cancelled);

    // 6. Verify pipeline cache was written atomically to disk.
    let cache_files: Vec<_> = fs::read_dir(&cache_dir)
        .expect("read cache dir")
        .flatten()
        .collect();
    assert!(!cache_files.is_empty(), "expected persisted pipeline cache file");
    println!("Pipeline cache files created: {}", cache_files.len());
    let _ = fs::remove_dir_all(&cache_dir);
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "slow in debug mode; run with cargo test --release -p roar-vulkan --test cohere_vk_oracle"
)]
fn cohere_2b_jfk_exact_and_timings() {
    if !VulkanBackend::is_available() {
        eprintln!("SKIP: Vulkan not available on this host");
        return;
    }
    let (Some(two_b_path), Some(jfk_path)) =
        (find_local_fixture(TWO_B_REL), find_local_fixture(JFK_REL))
    else {
        eprintln!("SKIP: local 2b/jfk fixtures missing");
        return;
    };
    let backend = VulkanBackend::new(VulkanConfig {
        decoder_backend: BackendKind::Vulkan,
        ..Default::default()
    });
    let gguf = GgufFile::open(&two_b_path).expect("open 2b gguf");
    let mut model = backend.load_gguf(gguf, 4).expect("load 2b vk");
    let pcm = load_wav_mono_f32(&jfk_path);

    // Warmup + timed run.
    let mut opts = RunOptions::default();
    let out = model.transcribe(&pcm, &mut opts).expect("2b jfk transcribe");
    assert_eq!(out.text, EXPECTED_JFK, "Cohere 2B JFK transcript mismatch");
    println!(
        "2B RTX TIMINGS: mel={:.2}ms enc={:.2}ms dec={:.2}ms total={:.2}ms",
        out.timings.mel_ms, out.timings.encode_ms, out.timings.decode_ms, out.timings.total_ms
    );
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "slow in debug mode; run with cargo test --release -p roar-vulkan --test cohere_vk_oracle"
)]
fn cohere_nano_hybrid_cpu_decoder_and_device_lost_fallback() {
    if !VulkanBackend::is_available() {
        eprintln!("SKIP: Vulkan not available on this host");
        return;
    }
    let (Some(nano_path), Some(jfk_path)) =
        (find_local_fixture(NANO_REL), find_local_fixture(JFK_REL))
    else {
        eprintln!("SKIP: local nano/jfk fixtures missing");
        return;
    };
    let pcm = load_wav_mono_f32(&jfk_path);

    // Hybrid: Vulkan encoder + CPU decoder.
    let cfg = VulkanConfig {
        pipeline_cache_dir: None,
        low_priority: false,
        decoder_backend: BackendKind::Cpu,
    };
    let gguf = GgufFile::open(&nano_path).expect("open nano gguf");
    let mut model = CohereVulkanModel::load(gguf, 4, &cfg).expect("load hybrid nano");
    assert_eq!(model.decoder_backend(), BackendKind::Cpu);
    let mut opts = RunOptions::default();
    let out = model.transcribe(&pcm, &mut opts).expect("hybrid transcribe");
    assert_eq!(out.text, EXPECTED_JFK);
    println!(
        "HYBRID NANO (VK enc + CPU dec): enc={:.2}ms dec={:.2}ms total={:.2}ms",
        out.timings.encode_ms, out.timings.decode_ms, out.timings.total_ms
    );

    // Simulated thermal VK_ERROR_DEVICE_LOST -> seamless CPU fallback.
    model.simulate_device_lost();
    let mut opts2 = RunOptions::default();
    let out2 = model.transcribe(&pcm, &mut opts2).expect("device_lost fallback");
    assert_eq!(out2.text, EXPECTED_JFK);
    assert_eq!(model.backend(), BackendKind::Cpu);
    assert_eq!(model.decoder_backend(), BackendKind::Cpu);
    println!("DEVICE_LOST CPU FALLBACK PASS: text len={}", out2.text.len());
}
