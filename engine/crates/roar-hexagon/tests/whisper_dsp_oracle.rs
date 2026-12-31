//! End-to-end x86_64 PC host-simulation oracle verification for 100% DSP-resident
//! OpenAI Whisper (`whisperSmall` 41-layer golden oracle + `whisper` Large-v3-Turbo E2E).

#![cfg(all(unix, not(target_os = "android")))]

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use roar_core::audio::lanes::{
    frame_energies_f32, plan_window_cuts, slice_mel_window, WHISPER_HOP_SAMPLES,
    WHISPER_TARGET_WINDOW_FRAMES, WHISPER_WIN_FRAMES,
};
use roar_core::audio::{read_mel_config, read_wav_all, Mel, MelFrontend};
use roar_core::cancel::CancelCheck;
use roar_core::gguf::GgufFile;
use roar_core::text::Tokenizer;
use roar_core::{
    BackendKind, Canceller, DetailCode, RunOptions, SpeechModel, VecLayerObserver,
};
use roar_cpu::whisper::fallback::FallbackConfig;
use roar_cpu::whisper::weights::{load_lang_table, read_hparams};
use roar_hexagon::fastrpc::{read_decode_chunk_env, read_hmx_flags_env, read_udma_mode_env, DspTransport};
use roar_hexagon::host_sim::HostSimTransport;
use roar_hexagon::whisper_dsp::pack::{
    compute_whisper_lane_kv_slab_bytes, compute_whisper_session_slab_bytes, pack_whisper_weights,
};
use roar_hexagon::whisper_dsp::session::{
    run_whisper_decode_batch_greedy, run_whisper_decode_tier_greedy, run_whisper_detect_language,
    run_whisper_encode, WhisperBatchLaneInput,
};
use roar_hexagon::whisper_dsp::WhisperDspModel;
use roar_hexagon::wire::RoarDspInitIn;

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
    let mut model = WhisperDspModel::load(gguf, std::sync::Arc::new(transport), 4).expect("load WhisperDspModel");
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
    let mut model = WhisperDspModel::load(gguf, std::sync::Arc::new(transport), 4).expect("load turbo");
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

#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "slow in debug mode; run with cargo test --release -p roar-hexagon --test whisper_dsp_oracle"
)]
fn whisper_small_long_audio_multilane_parity() {
    let _guard = HOST_SIM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let model_path = find_local_fixture(SMALL_MODEL_REL).expect("missing whisper-small GGUF");

    let clip_rels = [
        "bench-build/push/clips/jfk.wav",
        "bench-build/push/clips/libri-8224-274381-0009.wav",
        "bench-build/push/clips/libri-4992-23283-0004.wav",
        "bench-build/push/clips/dict-web-07-af_nicole.wav",
        "bench-build/push/clips/dict-ml-07-am_fenrir.wav",
        "bench-build/push/clips/dict-infra-06-am_fenrir.wav",
        "bench-build/push/clips/dict-infra-06-bf_emma.wav",
    ];
    let pause = vec![0.0f32; 8_000]; // 500 ms at 16 kHz
    let mut long_pcm: Vec<f32> = Vec::new();
    for (i, rel) in clip_rels.iter().enumerate() {
        let p = find_local_fixture(rel).unwrap_or_else(|| panic!("missing clip {rel}"));
        let bytes = std::fs::read(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
        let wav = read_wav_all(&bytes).unwrap_or_else(|e| panic!("decode {}: {e}", p.display()));
        if i > 0 {
            long_pcm.extend_from_slice(&pause);
        }
        long_pcm.extend_from_slice(&wav);
    }
    let dur_s = long_pcm.len() as f64 / 16_000.0;
    eprintln!("long-audio clip: {dur_s:.2}s ({} samples)", long_pcm.len());
    assert!(dur_s > 90.0 && dur_s < 120.0, "unexpected clip duration {dur_s:.2}s");

    let gguf = GgufFile::open(&model_path).expect("open whisper-small GGUF");
    let hp = read_hparams(&gguf).expect("read hparams");
    let mel_cfg = read_mel_config(&gguf).expect("read mel config");
    let mel_fe = MelFrontend::new(mel_cfg).expect("init mel frontend");
    let tokenizer = Tokenizer::from_meta(&gguf).expect("load tokenizer");
    let (lang_codes, lang_token_ids) =
        load_lang_table(&gguf, &tokenizer, hp.cap_lang_detect).expect("load lang table");
    let eos_id = tokenizer.eos().unwrap_or(50257);
    let timestamp_begin = hp.no_timestamps_token_id + 1;
    let fallback_cfg = FallbackConfig::default();

    let transport = HostSimTransport::open_default().expect("open HostSimTransport");
    transport.probe().expect("probe DSP");
    transport
        .init_dsp(&RoarDspInitIn {
            req_threads: 4,
            req_vtcm_bytes: 8 * 1024 * 1024,
            udma_mode: read_udma_mode_env(),
            hmx_flags: read_hmx_flags_env(),
            reserved: [0; 4],
        })
        .expect("init DSP");

    let packed = pack_whisper_weights(&gguf, &hp, eos_id, &transport).expect("pack weights");
    let session_slab = transport
        .alloc_slab(compute_whisper_session_slab_bytes(&hp))
        .expect("alloc session slab");
    let mut desc = packed.desc;
    desc.session_slab_va = session_slab.dsp_va();
    desc.session_slab_bytes = session_slab.len() as u32;
    drop(gguf);

    let mut mel_buf = Mel::default();
    mel_fe
        .compute_into(&long_pcm, 4, &mut mel_buf)
        .expect("compute full-clip mel");
    let mut energies = frame_energies_f32(&long_pcm, WHISPER_HOP_SAMPLES);
    if energies.len() < mel_buf.n_frames {
        energies.resize(mel_buf.n_frames, 0);
    } else {
        energies.truncate(mel_buf.n_frames);
    }
    let cuts = plan_window_cuts(&energies, WHISPER_WIN_FRAMES, WHISPER_TARGET_WINDOW_FRAMES);
    let n_windows = cuts.len() - 1;
    eprintln!("pause cuts ({n_windows} windows): {cuts:?}");
    assert!(cuts.len() > 3, "expected at least 3 pause-cut windows");

    let lane_kv_bytes = compute_whisper_lane_kv_slab_bytes(&hp);
    let mut extra_slabs = Vec::with_capacity(n_windows - 1);
    for _ in 1..n_windows {
        extra_slabs.push(transport.alloc_slab(lane_kv_bytes).expect("alloc lane kv slab"));
    }

    // 1. Encode all pause-cut windows ONCE into their per-lane KV slabs (identical mel slices).
    let mut mel_slab = None;
    let mut dump_slab = None;
    let mut logits_slab = None;
    let mut chunk_mel = Vec::new();
    let mut t_encs = Vec::with_capacity(n_windows);
    let mut lane_kv_meta = Vec::with_capacity(n_windows);
    let mut total_enc_ms = 0.0f64;
    for (slot, w) in cuts.windows(2).enumerate() {
        let lane_kv = if slot == 0 {
            None
        } else {
            let s = &extra_slabs[slot - 1];
            Some((s.dsp_va(), s.len() as u32))
        };
        lane_kv_meta.push(lane_kv);
        slice_mel_window(
            &mel_buf,
            w[0],
            w[1] - w[0],
            hp.fe_nb_max_frames,
            &mut chunk_mel,
        );
        let (enc_res, enc_ms) = run_whisper_encode(
            &transport,
            &desc,
            &hp,
            &chunk_mel,
            hp.fe_nb_max_frames,
            lane_kv,
            &mut mel_slab,
            &mut dump_slab,
            None,
        )
        .expect("encode window");
        t_encs.push(enc_res.t_enc);
        total_enc_ms += enc_ms;
    }

    let mut raw_logits_buf = vec![0.0f32; hp.dec_vocab_size];
    let (lang_token, lang_code) = run_whisper_detect_language(
        &transport,
        &desc,
        &hp,
        t_encs[0],
        None,
        &lang_codes,
        &lang_token_ids,
        &mut raw_logits_buf,
    )
    .expect("detect language");
    assert_eq!(lang_code, "en");
    let prompt = [
        hp.decoder_start_token_id,
        lang_token,
        hp.transcribe_token_id,
        hp.no_timestamps_token_id,
    ];
    let decode_chunk = read_decode_chunk_env();

    // 2. Decode all windows batched via Method 11 (B = n_windows).
    let batch_inputs: Vec<WhisperBatchLaneInput<'_>> = (0..n_windows)
        .map(|slot| WhisperBatchLaneInput {
            lane_kv: lane_kv_meta[slot],
            t_enc: t_encs[slot],
            active_prompt: &prompt,
            capture_sot_row: Some(0),
        })
        .collect();
    let t_b = Instant::now();
    let (batch_res, hmx_used) = run_whisper_decode_batch_greedy(
        &transport,
        &desc,
        &hp,
        &batch_inputs,
        eos_id,
        timestamp_begin,
        fallback_cfg.max_new_tokens,
        decode_chunk,
        false,
        CancelCheck::none(),
    )
    .expect("Method 11 batch decode");
    let batch_dec_ms = t_b.elapsed().as_secs_f64() * 1000.0;

    // 3. Decode the EXACT same already-encoded KV slabs sequentially via Method 10 (B = 1).
    let t_s = Instant::now();
    let mut seq_res = Vec::with_capacity(n_windows);
    for slot in 0..n_windows {
        let r = run_whisper_decode_tier_greedy(
            &transport,
            &desc,
            &hp,
            t_encs[slot],
            lane_kv_meta[slot],
            &prompt,
            eos_id,
            timestamp_begin,
            fallback_cfg.max_new_tokens,
            Some(0),
            decode_chunk,
            false,
            &mut logits_slab,
            CancelCheck::none(),
        )
        .expect("Method 10 sequential decode");
        seq_res.push(r);
    }
    let seq_dec_ms = t_s.elapsed().as_secs_f64() * 1000.0;

    // Verify 100% bit-exact parity across every lane.
    let mut batch_ids = Vec::new();
    let mut seq_ids = Vec::new();
    for slot in 0..n_windows {
        assert_eq!(
            batch_res[slot].hit_eos, seq_res[slot].hit_eos,
            "lane {slot} hit_eos mismatch"
        );
        assert_eq!(
            batch_res[slot].gen_ids, seq_res[slot].gen_ids,
            "lane {slot} gen_ids mismatch"
        );
        assert_eq!(
            batch_res[slot].gen_text_ids, seq_res[slot].gen_text_ids,
            "lane {slot} gen_text_ids mismatch"
        );
        batch_ids.extend_from_slice(&batch_res[slot].gen_text_ids);
        seq_ids.extend_from_slice(&seq_res[slot].gen_text_ids);
    }
    let batch_text = tokenizer.decode(&batch_ids).trim().to_string();
    let seq_text = tokenizer.decode(&seq_ids).trim().to_string();
    assert_eq!(batch_text, seq_text);
    for needle in [
        "fellow Americans",
        "Montrose",
        "Argyle",
        "behavior",
        "tailwind",
        "quantization",
        "Ansible",
    ] {
        assert!(
            batch_text.contains(needle),
            "missing expected fixture marker (len={})",
            batch_text.len()
        );
    }
    eprintln!(
        "LONG-AUDIO METHOD-11 vs METHOD-10 EXACT PARITY PASS: windows={n_windows} tokens={} text_bytes={} enc={total_enc_ms:.1}ms batch_dec={batch_dec_ms:.1}ms seq_dec={seq_dec_ms:.1}ms hmx_used={hmx_used}",
        batch_ids.len(),
        batch_text.len()
    );

    // Explicit unmap-before-close teardown.
    drop(logits_slab);
    drop(dump_slab);
    drop(mel_slab);
    drop(extra_slabs);
    drop(session_slab);
    drop(packed);
    transport.shutdown_dsp().expect("shutdown_dsp");
}
