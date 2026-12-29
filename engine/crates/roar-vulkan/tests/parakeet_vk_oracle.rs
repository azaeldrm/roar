use std::fs;
use std::path::{Path, PathBuf};

use roar_core::cancel::CancelCheck;
use roar_core::gguf::GgufFile;
use roar_core::{
    BackendKind, Canceller, DetailCode, RunOptions, SpeechBackend, SpeechModel, VecLayerObserver,
};
use roar_vulkan::{ParakeetVulkanModel, VulkanBackend, VulkanConfig};

const P110M_REL: &str = "missions/roar-parakeet/models/parakeet-tdt_ctc-110m-Q8_0.gguf";
const PULTRA_REL: &str = "missions/roar-parakeet/models/parakeet-ultra-Q8_0.gguf";
const JFK_REL: &str = "hmx-dev/tc/samples/jfk.wav";
const ORACLE_ULTRA_REL: &str = "missions/roar-rust-s3/oracle/parakeet-ultra-jfk";
const EXPECTED_110M_JFK: &str =
    "And so my fellow Americans, ask not what your country can do for you. Ask what you can do for your country.";
const EXPECTED_ULTRA_JFK: &str =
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
    ignore = "slow in debug mode; run with cargo test --release -p roar-vulkan --test parakeet_vk_oracle"
)]
fn parakeet_ultra_60_layer_oracle_and_timings() {
    if !VulkanBackend::is_available() {
        eprintln!("SKIP: Vulkan not available on this host");
        return;
    }
    let (Some(model_path), Some(jfk_path), Some(oracle_dir)) = (
        find_local_fixture(PULTRA_REL),
        find_local_fixture(JFK_REL),
        find_local_fixture(ORACLE_ULTRA_REL),
    ) else {
        eprintln!("SKIP: local parakeetUltra/jfk/oracle fixtures missing");
        return;
    };

    let backend = VulkanBackend::new(VulkanConfig::default());
    let gguf = GgufFile::open(&model_path).expect("open parakeetUltra gguf");
    let mut model = backend.load_gguf(gguf, 6).expect("load parakeetUltra vk");
    assert_eq!(model.arch_name(), "parakeet");
    assert_eq!(model.backend(), BackendKind::Vulkan);
    assert_eq!(model.decoder_backend(), BackendKind::Cpu);

    let pcm = load_wav_mono_f32(&jfk_path);

    let mut obs = VecLayerObserver::new();
    let mut opts = RunOptions {
        observer: Some(&mut obs),
        ..Default::default()
    };
    let out = model.transcribe(&pcm, &mut opts).expect("parakeetUltra oracle");
    assert_eq!(out.text, EXPECTED_ULTRA_JFK, "parakeetUltra JFK mismatch");

    let manifest = fs::read_to_string(oracle_dir.join("manifest.json")).expect("read manifest");
    let oracle_entries = parse_manifest_entries(&manifest);
    assert_eq!(oracle_entries.len(), 60, "expected 60 oracle layers");
    assert_eq!(
        obs.dumps.len(),
        60,
        "expected 60 observed layers, got {}",
        obs.dumps.len()
    );

    let mut corrs = Vec::with_capacity(60);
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
    println!(
        "PARAKEET ULTRA 60-LAYER ORACLE PASS: min={:.6} ({worst_layer}), median={:.6}, max={:.6}",
        corrs[0],
        corrs[corrs.len() / 2],
        corrs[corrs.len() - 1]
    );

    // Warmup + repeated determinism checks (catches cross-submit / barrier races).
    let mut prev_out = None::<Vec<f32>>;
    for rep in 0..4 {
        let mut rep_obs = VecLayerObserver::new();
        let mut opts_rep = RunOptions {
            observer: if rep == 0 || rep == 1 {
                Some(&mut rep_obs)
            } else {
                None
            },
            ..Default::default()
        };
        let fast = model.transcribe(&pcm, &mut opts_rep).expect("parakeetUltra repeat");
        assert_eq!(fast.text, EXPECTED_ULTRA_JFK, "parakeetUltra repeat {rep} mismatch");
        if rep == 0 {
            prev_out = rep_obs
                .dumps
                .iter()
                .find(|d| d.name == "encoder_out")
                .map(|d| d.data.clone());
        } else if rep == 1
            && let (Some(a), Some(b)) = (
                prev_out.as_ref(),
                rep_obs.dumps.iter().find(|d| d.name == "encoder_out"),
            )
        {
            assert_eq!(a.len(), b.data.len());
            for (idx, (&x, &y)) in a.iter().zip(b.data.iter()).enumerate() {
                assert_eq!(
                    x.to_bits(),
                    y.to_bits(),
                    "non-deterministic encoder_out at idx {idx}: {x} vs {y}"
                );
            }
        }
        if rep == 3 {
            println!(
                "PARAKEET ULTRA RTX TIMINGS: mel={:.2}ms enc={:.2}ms dec={:.2}ms total={:.2}ms",
                fast.timings.mel_ms,
                fast.timings.encode_ms,
                fast.timings.decode_ms,
                fast.timings.total_ms
            );
        }
    }
}

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "slow in debug mode; run with cargo test --release -p roar-vulkan --test parakeet_vk_oracle"
)]
fn parakeet_110m_features_and_device_lost_fallback() {
    if !VulkanBackend::is_available() {
        eprintln!("SKIP: Vulkan not available on this host");
        return;
    }
    let (Some(model_path), Some(jfk_path)) =
        (find_local_fixture(P110M_REL), find_local_fixture(JFK_REL))
    else {
        eprintln!("SKIP: local parakeet110m/jfk fixtures missing");
        return;
    };

    let gguf = GgufFile::open(&model_path).expect("open parakeet110m gguf");
    let mut model =
        ParakeetVulkanModel::load(gguf, 6, &VulkanConfig::default()).expect("load parakeet110m vk");
    let pcm = load_wav_mono_f32(&jfk_path);

    // 1. Exact JFK.
    let mut opts = RunOptions::default();
    let out = model.transcribe(&pcm, &mut opts).expect("parakeet110m jfk");
    assert_eq!(out.text, EXPECTED_110M_JFK, "parakeet110m JFK mismatch");
    println!(
        "PARAKEET 110M RTX TIMINGS: mel={:.2}ms enc={:.2}ms dec={:.2}ms total={:.2}ms",
        out.timings.mel_ms, out.timings.encode_ms, out.timings.decode_ms, out.timings.total_ms
    );

    // 2. Silence -> "".
    let silence = vec![0.0f32; 16000 * 2];
    let mut opts_sil = RunOptions::default();
    let sil = model.transcribe(&silence, &mut opts_sil).expect("parakeet110m silence");
    assert_eq!(sil.text, "", "expected empty transcript for silence");

    // 3. PhraseBoost.
    let vocab = vec!["Americans".to_string(), "country".to_string()];
    let mut opts_boost = RunOptions {
        vocabulary: &vocab,
        ..Default::default()
    };
    let boosted = model.transcribe(&pcm, &mut opts_boost).expect("parakeet110m boost");
    assert!(!boosted.text.is_empty());

    // 4. Cancellation.
    let canceller = Canceller::new();
    canceller.cancel(3);
    let mut opts_cancel = RunOptions {
        cancel: CancelCheck::new(Some(&canceller), 3),
        ..Default::default()
    };
    let err = model.transcribe(&pcm, &mut opts_cancel).unwrap_err();
    assert_eq!(err.detail, DetailCode::Cancelled);

    // 5. Simulated VK_ERROR_DEVICE_LOST -> seamless CPU fallback.
    model.simulate_device_lost();
    let mut opts_fb = RunOptions::default();
    let fb = model.transcribe(&pcm, &mut opts_fb).expect("parakeet110m fallback");
    assert_eq!(fb.text, EXPECTED_110M_JFK);
    assert_eq!(model.backend(), BackendKind::Cpu);
    assert_eq!(model.decoder_backend(), BackendKind::Cpu);
    println!("PARAKEET 110M DEVICE_LOST CPU FALLBACK PASS");
}
