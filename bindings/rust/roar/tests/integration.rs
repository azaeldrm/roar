use std::f32::consts::TAU;

use roar::{
    abi_version, check_abi, merge_texts, model_at, model_count, model_find, models, next_job,
    pcm16_to_float, piece_samples, split, status_name, threads_for, wav, Chunker, ChunkerOptions,
    CutReason, Engine, ErrorKind, FinishKind, Pieces, RoarOptions, Route, TranscribeResult,
    ABI_VERSION, CURRENT_JOB, MIN_PIECE_SAMPLES, SAMPLE_RATE,
};

fn assert_send<T: Send>() {}
fn assert_sync<T: Sync>() {}

#[test]
fn trait_bounds() {
    assert_send::<Engine>();
    assert_sync::<Engine>();
    assert_send::<Chunker>();
    assert_send::<Pieces<'static>>();
}

#[test]
fn abi_version_is_expected() {
    assert_eq!(ABI_VERSION, 1);
    assert_eq!(abi_version(), 1);
    check_abi().expect("ABI version matches");
}

#[test]
fn next_job_is_monotonic_and_below_js_safe_int() {
    assert_eq!(CURRENT_JOB, 0);
    let a = next_job();
    let b = next_job();
    assert!(a >= 1);
    assert!(b > a);
    assert!(b < (1_i64 << 53));
}

#[test]
fn route_roundtrip() {
    assert_eq!(Route::from_raw(roar_sys::ROAR_ROUTE_AUTO), Route::Auto);
    assert_eq!(Route::from_raw(roar_sys::ROAR_ROUTE_NPU), Route::Npu);
    assert_eq!(Route::from_raw(roar_sys::ROAR_ROUTE_GPU), Route::Gpu);
    assert_eq!(Route::from_raw(roar_sys::ROAR_ROUTE_CPU), Route::Cpu);
    assert_eq!(Route::Auto.to_raw(), 0);
    assert_eq!(Route::Npu.to_raw(), 1);
    assert_eq!(Route::Gpu.to_raw(), 2);
    assert_eq!(Route::Cpu.to_raw(), 3);
    assert!(Engine::is_supported(Route::Cpu, None));
}

#[test]
fn status_names_and_retryable_match_contract() {
    assert_eq!(status_name(roar_sys::ROAR_OK), "OK");
    assert_eq!(status_name(roar_sys::ROAR_ERR_INVALID_USE), "INVALID_USE");
    assert_eq!(status_name(roar_sys::ROAR_ERR_OUT_OF_MEMORY), "OUT_OF_MEMORY");
    assert_eq!(status_name(roar_sys::ROAR_ERR_MODEL_INVALID), "MODEL_INVALID");
    assert_eq!(status_name(roar_sys::ROAR_ERR_HARDWARE_FAILED), "HARDWARE_FAILED");
    assert_eq!(status_name(roar_sys::ROAR_ERR_NPU_BUSY), "NPU_BUSY");
    assert_eq!(status_name(roar_sys::ROAR_ERR_ENGINE_BUSY), "ENGINE_BUSY");
    assert_eq!(status_name(roar_sys::ROAR_ERR_CANCELLED), "CANCELLED");
    assert_eq!(status_name(roar_sys::ROAR_ERR_TIMEOUT), "TIMEOUT");
    assert_eq!(status_name(roar_sys::ROAR_ERR_INPUT), "INPUT");
    assert_eq!(status_name(roar_sys::ROAR_ERR_INPUT_TOO_LONG), "INPUT_TOO_LONG");
    assert_eq!(status_name(roar_sys::ROAR_ERR_PERMISSION), "PERMISSION");
    assert_eq!(status_name(roar_sys::ROAR_ERR_INTERNAL), "INTERNAL");
    assert_eq!(status_name(9999), "UNKNOWN");

    assert!(ErrorKind::NpuBusy.is_retryable());
    assert!(ErrorKind::EngineBusy.is_retryable());
    assert!(!ErrorKind::InvalidUse.is_retryable());
    assert!(!ErrorKind::Cancelled.is_retryable());
    assert!(!ErrorKind::Timeout.is_retryable());
    assert!(!ErrorKind::Internal.is_retryable());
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
        assert_eq!(model_find(&info.id).unwrap(), *info);
    }

    assert!(model_find("whisper").is_ok());
    assert_eq!(
        model_find("does-not-exist").unwrap_err().kind(),
        ErrorKind::InvalidUse
    );
    assert_eq!(model_at(100).unwrap_err().kind(), ErrorKind::InvalidUse);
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
    assert_eq!(bad.kind(), ErrorKind::Input);
    assert!(!bad.detail().is_empty());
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
    let mut silent = Chunker::new().unwrap();
    let block_len = (SAMPLE_RATE / 20) as usize;
    let zeros = vec![0_i16; block_len];
    let mut saw_muted = false;
    for _ in 0..25 {
        let b = silent.capture(&zeros).unwrap();
        if b.muted {
            saw_muted = true;
        }
    }
    assert!(saw_muted);
    assert_eq!(silent.finish(false).unwrap().kind, FinishKind::Silent);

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
    assert!(!single.describe().unwrap().is_empty());

    let fin_single = single.finish(false).unwrap();
    assert_eq!(fin_single.kind, FinishKind::Single);
    assert!(fin_single.start < fin_single.end);
    assert!(fin_single.audio_ms > 0);
    assert!(
        single
            .range_audio(fin_single.start, fin_single.end)
            .unwrap()
            .len()
            >= MIN_PIECE_SAMPLES
    );

    let mut streamed = Chunker::new().unwrap();
    let loud = synth_tone_pcm16(13.0, 0.35);
    let quiet = vec![5_i16; (SAMPLE_RATE as usize) * 2];
    let tail_loud = synth_tone_pcm16(2.0, 0.35);
    let mut cut_pieces = Vec::new();
    for chunk in loud
        .chunks(block_len)
        .chain(quiet.chunks(block_len))
        .chain(tail_loud.chunks(block_len))
    {
        if let Some(p) = streamed.capture(chunk).unwrap().piece {
            assert!(streamed.piece_audio(&p).unwrap().len() >= MIN_PIECE_SAMPLES);
            cut_pieces.push(p);
        }
    }
    assert!(!cut_pieces.is_empty());
    assert_eq!(cut_pieces[0].reason, CutReason::Pause);
    let fin_streamed = streamed.finish(false).unwrap();
    assert_eq!(fin_streamed.kind, FinishKind::Streamed);
    assert!(fin_streamed.tail.is_some());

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

    fed.close();
    assert!(fed.is_closed());
    fed.close();
    assert_eq!(fed.capture(&zeros).unwrap_err().kind(), ErrorKind::InvalidUse);
    assert_eq!(fed.finish(false).unwrap_err().kind(), ErrorKind::InvalidUse);
}

#[test]
fn chunker_rejects_bad_params() {
    assert_eq!(
        Chunker::with_options(&ChunkerOptions::new().rate(0))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidUse
    );
    assert_eq!(
        Chunker::with_options(&ChunkerOptions::new().min_ms(40_000).max_ms(10_000))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidUse
    );
    assert_eq!(
        Chunker::with_options(&ChunkerOptions::new().voice_rms(-1.0))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidUse
    );
}

#[test]
fn split_over_30s_produces_multiple_pieces_with_audio() {
    let mut audio = synth_tone_f32(18.0, 0.35);
    audio.extend(std::iter::repeat_n(0.0_f32, SAMPLE_RATE as usize));
    audio.extend(synth_tone_f32(18.0, 0.35));

    let pieces = split(&audio, false).unwrap();
    assert!(pieces.len() >= 2);
    for (i, sp) in pieces.iter().enumerate() {
        assert_eq!(sp.piece.index, i as i32);
        assert!(sp.piece.start < sp.piece.end);
        assert!(sp.samples.len() >= MIN_PIECE_SAMPLES);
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
    assert_eq!(with_overlap.matches("brown fox").count(), 1);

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

    assert_eq!(
        pcm16_to_float(&pcm, 0, pcm.len() + 1).unwrap_err().kind(),
        ErrorKind::InvalidUse
    );
}

#[test]
fn engine_load_and_verify_missing_file_return_model_invalid_with_detail() {
    let err = RoarOptions::new("nonexistent-model-file-for-test.gguf")
        .route(Route::Cpu)
        .threads(2)
        .load()
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::ModelInvalid);
    assert!(!err.detail().is_empty());

    let verr = Engine::verify_model("nonexistent-model-file-for-test.gguf").unwrap_err();
    assert_eq!(verr.kind(), ErrorKind::ModelInvalid);
    assert!(!verr.detail().is_empty());
}

#[test]
fn interior_nul_strings_are_rejected() {
    assert_eq!(
        model_find("whi\0sper").unwrap_err().kind(),
        ErrorKind::InvalidUse
    );
    assert_eq!(
        merge_texts("a\0b", "c", false, None).unwrap_err().kind(),
        ErrorKind::InvalidUse
    );
    assert_eq!(
        RoarOptions::new("bad\0model.gguf").load().unwrap_err().kind(),
        ErrorKind::InvalidUse
    );
    assert_eq!(
        RoarOptions::new("model.gguf")
            .dsp_lib_dir("bad\0dsp")
            .load()
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidUse
    );
    assert_eq!(
        RoarOptions::new("model.gguf")
            .pipeline_cache_dir("bad\0cache")
            .load()
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidUse
    );
}

#[test]
fn skip_routes_validation_rejects_auto_and_all_routes() {
    assert_eq!(
        RoarOptions::new("nonexistent-model-file-for-test.gguf")
            .route(Route::Auto)
            .skip_route(Route::Auto)
            .load()
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidUse
    );
    assert_eq!(
        RoarOptions::new("nonexistent-model-file-for-test.gguf")
            .route(Route::Auto)
            .skip_routes([Route::Npu, Route::Gpu, Route::Cpu])
            .load()
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidUse
    );
    // Fixed route ignores skip_routes, so load proceeds to model file check (ModelInvalid).
    assert_eq!(
        RoarOptions::new("nonexistent-model-file-for-test.gguf")
            .route(Route::Cpu)
            .skip_routes([Route::Npu, Route::Gpu, Route::Cpu])
            .load()
            .unwrap_err()
            .kind(),
        ErrorKind::ModelInvalid
    );
}

#[test]
fn transcribe_result_debug_hides_spoken_words() {
    let sentinel = "PRIVATE_SENTINEL_SPOKEN_WORDS";
    let r = TranscribeResult {
        job: 1,
        route: Route::Cpu,
        fell_back: false,
        fallback_reason: None,
        hardware_wait_ms: 0.0,
        first_output_ms: 6.0,
        total_ms: 6.0,
        stopped: false,
        text: sentinel.to_owned(),
        language: Some("en".to_owned()),
        route_detail: "CPU".to_owned(),
        audio_ms: 1000,
        mel_ms: 1.0,
        encode_ms: 2.0,
        decode_ms: 3.0,
        swap_ms: 0.0,
    };
    let dbg = format!("{r:?}");
    assert!(!dbg.contains(sentinel));
    assert!(dbg.contains("text_len"));
}

#[test]
fn split_empty_and_short_contract_matches_native_behavior() {
    let empty = split(&[], false).unwrap();
    assert!(empty.is_empty());
    let short = vec![0.25_f32; 16_000];
    let pieces = split(&short, false).unwrap();
    assert_eq!(pieces.len(), 1);
    assert_eq!(pieces.get(0).unwrap().samples.len(), MIN_PIECE_SAMPLES);
}

#[test]
fn file_options_match_catalog() {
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
}
