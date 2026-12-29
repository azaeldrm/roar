use std::f32::consts::TAU;

use roar::{
    abi_version, check_abi, merge_texts, model_at, model_count, model_find, models, pcm16_to_float,
    piece_samples, split, status_name, threads_for, wav, Backend, Canceller, Chunker,
    ChunkerOptions, CutReason, Engine, EngineOptions, ErrorKind, FinishKind, Pieces, Timings,
    Transcript, ABI_VERSION, MIN_PIECE_SAMPLES, SAMPLE_RATE,
};

fn assert_send<T: Send>() {}
fn assert_sync<T: Sync>() {}
fn assert_clone<T: Clone>() {}

#[test]
fn trait_bounds() {
    assert_send::<Engine>();
    assert_send::<Chunker>();
    assert_send::<Pieces<'static>>();
    assert_send::<Canceller>();
    assert_sync::<Canceller>();
    assert_clone::<Canceller>();
}

#[test]
fn abi_version_is_expected() {
    assert_eq!(ABI_VERSION, 2);
    assert_eq!(abi_version(), 2);
    check_abi().expect("ABI version matches");
}

#[test]
fn backend_preserves_unknown_values() {
    assert_eq!(Backend::from_raw(roar_sys::ROAR_BACKEND_CPU), Backend::Cpu);
    assert_eq!(
        Backend::from_raw(roar_sys::ROAR_BACKEND_AUTO),
        Backend::Auto
    );
    let unknown = Backend::from_raw(4242);
    assert_eq!(unknown, Backend::Unknown(4242));
    assert_eq!(unknown.to_raw(), 4242);
}

#[test]
fn opencl_backend_returns_backend_error() {
    let err = EngineOptions::new("definitely-missing.gguf")
        .backend(Backend::OpenCl)
        .load()
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Backend);
}

#[test]
fn status_names_cover_known_and_unknown() {
    assert_eq!(status_name(roar_sys::ROAR_OK), "ok");
    assert_eq!(status_name(roar_sys::ROAR_ERR_INVALID_ARG), "invalid_arg");
    assert_eq!(status_name(roar_sys::ROAR_ERR_OOM), "oom");
    assert_eq!(status_name(roar_sys::ROAR_ERR_LOAD), "load");
    assert_eq!(status_name(roar_sys::ROAR_ERR_BACKEND), "backend");
    assert_eq!(status_name(roar_sys::ROAR_ERR_CANCELLED), "cancelled");
    assert_eq!(status_name(roar_sys::ROAR_ERR_FAILED), "failed");
    assert_eq!(status_name(roar_sys::ROAR_ERR_FORMAT), "format");
    assert_eq!(status_name(9999), "unknown");
}

#[test]
fn catalog_lists_and_finds_models() {
    assert_eq!(model_count().unwrap(), 6);
    let all = models().unwrap();
    assert_eq!(all.len(), 6);

    for (i, info) in all.iter().enumerate() {
        assert_eq!(model_at(i).unwrap(), *info);
        assert!(!info.id.is_empty());
        assert!(!info.name.is_empty());
        assert!(!info.file_name.is_empty());
        assert!(info.size > 0);
        assert!(!info.sha256.is_empty());
        assert!(!info.url.is_empty());

        let found = model_find(info.id).unwrap();
        assert_eq!(found, *info);
    }

    assert!(model_find("whisper").is_ok());

    let missing = model_find("does-not-exist").unwrap_err();
    assert_eq!(missing.kind(), ErrorKind::InvalidArg);

    let oob = model_at(100).unwrap_err();
    assert_eq!(oob.kind(), ErrorKind::InvalidArg);
}

#[test]
fn wav_roundtrip_and_bad_wav_error() {
    let n = 4000;
    let input: Vec<f32> = (0..n)
        .map(|i| 0.5 * (TAU * 440.0 * (i as f32) / (SAMPLE_RATE as f32)).sin())
        .collect();

    let encoded = wav::write_pcm16(&input).unwrap();
    assert_eq!(wav::samples(&encoded).unwrap(), n);

    let decoded = wav::read(&encoded).unwrap();
    assert_eq!(decoded.len(), n);
    for (a, b) in input.iter().zip(decoded.iter()) {
        assert!((a - b).abs() < 1e-3, "sample mismatch: {a} vs {b}");
    }

    let bad = wav::read(b"not a wav file at all").unwrap_err();
    assert_eq!(bad.kind(), ErrorKind::Format);
    assert!(
        bad.detail().is_some_and(|d| !d.is_empty()),
        "expected diagnostic error message for invalid WAV"
    );
}

fn synth_tone_pcm16(seconds: f32, amp: f32) -> Vec<i16> {
    let n = (seconds * SAMPLE_RATE as f32) as usize;
    (0..n)
        .map(|i| {
            let s = amp * (TAU * 300.0 * (i as f32) / (SAMPLE_RATE as f32)).sin();
            (s * 32767.0) as i16
        })
        .collect()
}

fn synth_tone_f32(seconds: f32, amp: f32) -> Vec<f32> {
    let n = (seconds * SAMPLE_RATE as f32) as usize;
    (0..n)
        .map(|i| amp * (TAU * 300.0 * (i as f32) / (SAMPLE_RATE as f32)).sin())
        .collect()
}

#[test]
fn chunker_silent_single_streamed_span_describe_and_close() {
    // 1. Silent finish + muted detection after 1 s of exact zeros.
    let mut silent = Chunker::new().unwrap();
    let block_len = (SAMPLE_RATE / 20) as usize; // 50 ms blocks
    let zeros = vec![0_i16; block_len];
    let mut saw_muted = false;
    for _ in 0..25 {
        let b = silent.capture(&zeros).unwrap();
        if b.muted {
            saw_muted = true;
        }
    }
    assert!(saw_muted, "expected muted flag after 1 s of exact zeros");
    let fin = silent.finish(false).unwrap();
    assert_eq!(fin.kind, FinishKind::Silent);

    // 2. Single finish (short voiced recording without a cut).
    let mut single = Chunker::new().unwrap();
    let speech = synth_tone_pcm16(2.0, 0.35);
    for chunk in speech.chunks(block_len) {
        let b = single.capture(chunk).unwrap();
        assert!(!b.muted);
        assert!(b.rms > 0.1);
        assert!(b.level > 0.0);
        assert!(b.piece.is_none());
    }
    let span = single.speech_span(false).unwrap();
    assert!(span.is_some());
    let (s0, s1) = span.unwrap();
    assert!(s0 < s1 && s1 <= single.pcm().len());
    let desc = single.describe().unwrap();
    assert!(!desc.is_empty());

    let fin_single = single.finish(false).unwrap();
    assert_eq!(fin_single.kind, FinishKind::Single);
    assert!(fin_single.start < fin_single.end);
    assert!(fin_single.audio_ms > 0);
    let single_audio = single
        .range_audio(fin_single.start, fin_single.end)
        .unwrap();
    assert!(single_audio.len() >= MIN_PIECE_SAMPLES);

    // 3. Streamed finish via `capture`: > 12 s loud speech + pause -> pause cut + tail.
    let mut streamed = Chunker::new().unwrap();
    let loud = synth_tone_pcm16(13.0, 0.35);
    let quiet = vec![5_i16; (SAMPLE_RATE as usize) * 2]; // very quiet non-zero pause
    let tail_loud = synth_tone_pcm16(2.0, 0.35);

    let mut cut_pieces = Vec::new();
    for chunk in loud
        .chunks(block_len)
        .chain(quiet.chunks(block_len))
        .chain(tail_loud.chunks(block_len))
    {
        let b = streamed.capture(chunk).unwrap();
        if let Some(p) = b.piece {
            let audio = streamed.piece_audio(&p).unwrap();
            assert!(audio.len() >= MIN_PIECE_SAMPLES);
            cut_pieces.push(p);
        }
    }
    assert!(
        !cut_pieces.is_empty(),
        "expected at least one cut during capture"
    );
    assert_eq!(cut_pieces[0].reason, CutReason::Pause);

    let fin_streamed = streamed.finish(false).unwrap();
    assert_eq!(fin_streamed.kind, FinishKind::Streamed);
    assert!(fin_streamed.tail.is_some());
    assert!(fin_streamed.audio_ms > 0);
    assert!(!streamed.describe().unwrap().is_empty());

    // 4. Direct `feed` triggers a cut as well.
    let mut fed = Chunker::new().unwrap();
    let mut fed_cut = None;
    for chunk in loud.chunks(block_len) {
        if let Some(p) = fed.feed(chunk, 0.25).unwrap() {
            fed_cut = Some(p);
        }
    }
    for chunk in quiet.chunks(block_len) {
        if let Some(p) = fed.feed(chunk, 0.0005).unwrap() {
            fed_cut = Some(p);
            break;
        }
    }
    let fed_piece = fed_cut.expect("expected a cut from Chunker::feed");
    assert!(fed_piece.start < fed_piece.end);

    // 5. Close, double-close, and use-after-close on Chunker.
    fed.close();
    assert!(fed.is_closed());
    fed.close();
    assert_eq!(fed.capture(&zeros).unwrap_err().kind(), ErrorKind::Closed);
    assert_eq!(fed.finish(false).unwrap_err().kind(), ErrorKind::Closed);
}

#[test]
fn chunker_rejects_bad_params() {
    assert_eq!(
        Chunker::with_options(&ChunkerOptions::new().rate(0))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArg
    );
    assert_eq!(
        Chunker::with_options(&ChunkerOptions::new().min_ms(40_000).max_ms(10_000))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArg
    );
    assert_eq!(
        Chunker::with_options(&ChunkerOptions::new().voice_rms(-1.0))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArg
    );
}

#[test]
fn split_over_30s_produces_multiple_pieces_with_audio() {
    // 18 s speech + 1 s silence + 18 s speech = 37 s (> 30 s max piece).
    let mut audio = synth_tone_f32(18.0, 0.35);
    audio.extend(std::iter::repeat_n(0.0_f32, SAMPLE_RATE as usize));
    audio.extend(synth_tone_f32(18.0, 0.35));

    let pieces = split(&audio, false).unwrap();
    assert!(
        pieces.len() >= 2,
        "expected >= 2 pieces for 37 s audio, got {}",
        pieces.len()
    );
    assert!(!pieces.is_empty());

    let collected: Vec<_> = pieces.iter().collect();
    assert_eq!(collected.len(), pieces.len());
    for (i, sp) in collected.iter().enumerate() {
        assert_eq!(sp.piece.index, i as i32);
        assert!(sp.piece.start < sp.piece.end);
        assert!(sp.samples.len() >= MIN_PIECE_SAMPLES);
        let max_abs = sp
            .samples
            .iter()
            .copied()
            .map(f32::abs)
            .fold(0.0_f32, f32::max);
        assert!(max_abs > 0.1, "piece {i} unexpectedly silent");
    }
    assert!(pieces.get(pieces.len()).is_none());
}

#[test]
fn merge_texts_with_and_without_overlap() {
    let no_overlap = merge_texts("hello world", "how are you", false, None).unwrap();
    assert!(no_overlap.contains("hello world"));
    assert!(no_overlap.contains("how are you"));

    let with_overlap = merge_texts(
        "the quick brown fox",
        "brown fox jumps over the lazy dog",
        true,
        None,
    )
    .unwrap();
    assert_eq!(
        with_overlap.matches("brown fox").count(),
        1,
        "overlap should align without duplicating 'brown fox': got {with_overlap:?}"
    );

    let without_hints = merge_texts("testing", "Roar bindings", false, None).unwrap();
    assert!(without_hints.contains("roar bindings"));
    let with_hints = merge_texts("testing", "Roar bindings", false, Some("Roar")).unwrap();
    assert!(with_hints.contains("Roar bindings"));
}

#[test]
fn threads_for_clusters_and_clamping() {
    let big_little = [
        1_800_000, 1_800_000, 1_800_000, 1_800_000, 2_400_000, 2_400_000, 2_800_000, 3_200_000,
    ];
    assert_eq!(threads_for(&big_little, 8).unwrap(), 4);
    assert_eq!(threads_for(&[], 8).unwrap(), 4);
    assert_eq!(threads_for(&[], 1).unwrap(), 2);
    assert_eq!(threads_for(&[], 32).unwrap(), 6);
}

#[test]
fn pcm16_to_float_converts_and_pads() {
    let pcm = [16_384_i16, -16_384_i16, 0_i16, 8_192_i16];
    assert_eq!(piece_samples(0, pcm.len()).unwrap(), MIN_PIECE_SAMPLES);

    let out = pcm16_to_float(&pcm, 0, pcm.len()).unwrap();
    assert_eq!(out.len(), MIN_PIECE_SAMPLES);
    assert!((out[0] - 0.5).abs() < 1e-6);
    assert!((out[1] + 0.5).abs() < 1e-6);
    assert_eq!(out[2], 0.0);
    assert!((out[3] - 0.25).abs() < 1e-6);
    assert!(out[pcm.len()..].iter().all(|&x| x == 0.0));

    // Out-of-bounds range is rejected safely.
    assert_eq!(
        pcm16_to_float(&pcm, 0, pcm.len() + 1).unwrap_err().kind(),
        ErrorKind::InvalidArg
    );
}

#[test]
fn engine_load_missing_file_returns_load_error_with_detail() {
    let err = EngineOptions::new("nonexistent-model-file-for-test.gguf")
        .backend(Backend::Cpu)
        .threads(2)
        .load()
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Load);
    assert!(
        err.detail().is_some_and(|d| !d.is_empty()),
        "expected detail string on missing-file load error"
    );
}

#[test]
fn interior_nul_strings_are_rejected() {
    assert_eq!(
        model_find("whi\0sper").unwrap_err().kind(),
        ErrorKind::InvalidArg
    );
    assert_eq!(
        merge_texts("a\0b", "c", false, None).unwrap_err().kind(),
        ErrorKind::InvalidArg
    );
    assert_eq!(
        merge_texts("a", "b\0c", false, None).unwrap_err().kind(),
        ErrorKind::InvalidArg
    );
    assert_eq!(
        merge_texts("a", "b", false, Some("h\0i"))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArg
    );
    assert_eq!(
        EngineOptions::new("bad\0model.gguf")
            .load()
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArg
    );
    assert_eq!(
        EngineOptions::new("model.gguf")
            .dsp_lib_dir("bad\0dsp")
            .load()
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArg
    );
    assert_eq!(
        EngineOptions::new("model.gguf")
            .pipeline_cache_dir("bad\0cache")
            .load()
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArg
    );
}

#[test]
fn transcript_debug_hides_spoken_words() {
    let sentinel = "PRIVATE_SENTINEL_SPOKEN_WORDS";
    let t = Transcript {
        text: sentinel.to_owned(),
        language: Some("en".to_owned()),
        timings: Timings {
            mel_ms: 1.0,
            encode_ms: 2.0,
            decode_ms: 3.0,
            total_ms: 6.0,
        },
        detail: Some("ok".to_owned()),
    };
    let dbg = format!("{t:?}");
    assert!(!dbg.contains(sentinel), "Transcript Debug leaked text");
    assert!(dbg.contains("text_len"));
}

#[test]
fn split_empty_and_short_contract_matches_native_behavior() {
    // Empty input returns 0 pieces.
    let empty = split(&[], false).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert!(empty.get(0).is_none());

    let empty_strict = split(&[], true).unwrap();
    assert!(empty_strict.is_empty());

    // Input shorter than 1.1 s (MIN_PIECE_SAMPLES) is zero-padded to MIN_PIECE_SAMPLES.
    let short = vec![0.25_f32; 16_000];
    let pieces = split(&short, false).unwrap();
    assert_eq!(pieces.len(), 1);
    let sp0 = pieces.get(0).unwrap();
    assert_eq!(sp0.piece.start, 0);
    assert_eq!(sp0.piece.end, 16_000);
    assert_eq!(sp0.samples.len(), MIN_PIECE_SAMPLES);
    assert!((sp0.samples[0] - 0.25).abs() < 1e-6);
    assert!(sp0.samples[16_000..].iter().all(|&x| x == 0.0));

    // Input > 30 s also pads any short sub-piece/tail to MIN_PIECE_SAMPLES.
    let mut long = synth_tone_f32(15.0, 0.35);
    long.extend(std::iter::repeat_n(0.0_f32, SAMPLE_RATE as usize));
    long.extend(synth_tone_f32(15.0, 0.35));
    long.extend(std::iter::repeat_n(0.0_f32, SAMPLE_RATE as usize));
    long.extend(synth_tone_f32(0.5, 0.35)); // 0.5 s tail (< 1.1 s)
    let long_pieces = split(&long, false).unwrap();
    assert!(long_pieces.len() >= 2);
    for sp in &long_pieces {
        assert!(
            sp.samples.len() >= MIN_PIECE_SAMPLES,
            "sub-pieces of >30 s audio are padded to MIN_PIECE_SAMPLES"
        );
    }
}

#[test]
fn file_options_and_error_kind_labels() {
    let nano = model_find("nano").unwrap();
    let nano_opts = roar::FileOptions::for_model(&nano);
    assert_eq!(nano_opts.is_strict(), nano.strict);
    assert_eq!(nano_opts.model_accepts_hints(), nano.hints);
    assert!(nano_opts.is_strict());
    assert!(!nano_opts.model_accepts_hints());

    let whisper = model_find("whisper").unwrap();
    let whisper_opts = roar::FileOptions::for_model(&whisper);
    assert!(!whisper_opts.is_strict());
    assert!(whisper_opts.model_accepts_hints());

    assert_eq!(ErrorKind::Muted.as_str(), "muted");
    assert_eq!(ErrorKind::Silent.as_str(), "silent");
    assert_eq!(ErrorKind::Io.as_str(), "io");
}
