use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use roar::{
    model_find, transcribe_file, wav, Backend, Canceller, DictationEvent, DictationOptions,
    DictationSession, EngineOptions, ErrorKind, FileOptions, RunOptions, SharedEngine, SAMPLE_RATE,
};

// Serialize real-model tests so plain `cargo test` stays within 4 CPU threads and cancel timings
// are not skewed by concurrent Whisper runs.
static MODEL_LOCK: Mutex<()> = Mutex::new(());

fn test_assets(test_name: &str) -> Option<(PathBuf, Vec<f32>)> {
    let model = env::var_os("ROAR_TEST_MODEL").filter(|v| !v.is_empty());
    let wav_path = env::var_os("ROAR_TEST_WAV").filter(|v| !v.is_empty());
    let (Some(model), Some(wav_path)) = (model, wav_path) else {
        eprintln!("SKIP {test_name}: ROAR_TEST_MODEL and ROAR_TEST_WAV must both be set");
        return None;
    };
    let wav_bytes = fs::read(&wav_path).expect("read ROAR_TEST_WAV");
    let samples = wav::read(&wav_bytes).expect("decode ROAR_TEST_WAV");
    Some((PathBuf::from(model), samples))
}

#[test]
fn real_model_transcribe_timings_backend_nul_and_close() {
    let _guard = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((model, samples)) = test_assets("real_model_transcribe_timings_backend_nul_and_close")
    else {
        return;
    };

    let mut engine = EngineOptions::new(&model)
        .backend(Backend::Cpu)
        .threads(4)
        .load()
        .expect("load CPU engine");

    assert_eq!(engine.backend(), Backend::Cpu);
    assert_eq!(engine.decoder_backend(), Backend::Cpu);

    // Interior NUL in RunOptions must be rejected without running inference.
    assert_eq!(
        engine
            .transcribe(&samples, &RunOptions::new().hints("bad\0hint"))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArg
    );
    assert_eq!(
        engine
            .transcribe(&samples, &RunOptions::new().language("e\0n"))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArg
    );

    let transcript = engine
        .transcribe(&samples, &RunOptions::new())
        .expect("transcribe single piece");

    assert!(!transcript.text.trim().is_empty());
    assert!(transcript.timings.mel_ms > 0.0);
    assert!(transcript.timings.encode_ms > 0.0);
    assert!(transcript.timings.decode_ms > 0.0);
    assert!(transcript.timings.total_ms > 0.0);

    // Verify Debug output never contains any recognized words.
    let dbg = format!("{transcript:?}");
    let first_word = transcript.text.split_whitespace().next().unwrap_or("");
    assert!(!first_word.is_empty());
    assert!(!dbg.contains(first_word));

    // Close, double-close, and use-after-close must return an error rather than crash.
    engine.close();
    assert!(engine.is_closed());
    engine.close();
    assert!(engine.is_closed());

    let after_close = engine.transcribe(&samples, &RunOptions::new()).unwrap_err();
    assert_eq!(after_close.kind(), ErrorKind::Closed);

    let after_close_long = engine
        .transcribe_long(&samples, false, &RunOptions::new())
        .unwrap_err();
    assert_eq!(after_close_long.kind(), ErrorKind::Closed);
}

#[test]
fn real_model_transcribe_long() {
    let _guard = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((model, samples)) = test_assets("real_model_transcribe_long") else {
        return;
    };

    let mut engine = EngineOptions::new(&model)
        .backend(Backend::Cpu)
        .threads(4)
        .load()
        .expect("load CPU engine");

    // Loop audio 4x (~44 s) so transcribe_long splits into multiple pieces and merges them.
    let mut long_samples = Vec::with_capacity(samples.len() * 4);
    for _ in 0..4 {
        long_samples.extend_from_slice(&samples);
    }

    let transcript = engine
        .transcribe_long(&long_samples, false, &RunOptions::new())
        .expect("transcribe_long");

    assert!(!transcript.text.trim().is_empty());
    assert!(transcript.timings.mel_ms > 0.0);
    assert!(transcript.timings.encode_ms > 0.0);
    assert!(transcript.timings.decode_ms > 0.0);
    assert!(transcript.timings.total_ms > 0.0);
}

#[test]
fn real_model_cancel_before_during_and_reuse() {
    let _guard = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((model, samples)) = test_assets("real_model_cancel_before_during_and_reuse") else {
        return;
    };

    let mut engine = EngineOptions::new(&model)
        .backend(Backend::Cpu)
        .threads(4)
        .load()
        .expect("load CPU engine");

    // Baseline single-clip duration so we can verify mid-run cancel finishes well before a full run.
    let t_base = Instant::now();
    let baseline = engine
        .transcribe(&samples, &RunOptions::new())
        .expect("baseline transcribe");
    let single_elapsed = t_base.elapsed();
    assert!(!baseline.text.trim().is_empty());

    let canceller = Canceller::new().expect("create canceller");

    // 0. Canceller attached with job == 0 must be rejected as InvalidArg (silently un-cancellable otherwise).
    assert_eq!(
        engine
            .transcribe(&samples, &RunOptions::new().canceller(&canceller, 0))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArg
    );
    assert_eq!(
        engine
            .transcribe_long(&samples, false, &RunOptions::new().canceller(&canceller, 0))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArg
    );

    // 1. Cancel before start.
    let pre_job = canceller.next_job();
    canceller.cancel(pre_job);
    let pre_err = engine
        .transcribe(&samples, &RunOptions::new().canceller(&canceller, pre_job))
        .unwrap_err();
    assert_eq!(pre_err.kind(), ErrorKind::Cancelled);

    // 2. Cancel from another thread during a long multi-piece run.
    let loops = 8;
    let mut long_samples = Vec::with_capacity(samples.len() * loops);
    for _ in 0..loops {
        long_samples.extend_from_slice(&samples);
    }

    let mid_job = canceller.next_job();
    let cancel_thread_handle = {
        let c = canceller.clone();
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(80));
            c.cancel(mid_job);
        })
    };

    let t_cancel = Instant::now();
    let mid_err = engine
        .transcribe_long(
            &long_samples,
            false,
            &RunOptions::new().canceller(&canceller, mid_job),
        )
        .unwrap_err();
    let cancel_elapsed = t_cancel.elapsed();
    cancel_thread_handle.join().expect("cancel thread panicked");

    assert_eq!(mid_err.kind(), ErrorKind::Cancelled);
    // An 8x looped clip has 3+ pieces (~3x+ of a single clip); cancelling at 80 ms must finish
    // well before a full run would.
    let max_expected = single_elapsed.mul_f64(2.5).max(Duration::from_secs(2));
    assert!(
        cancel_elapsed < max_expected,
        "mid-run cancel took {cancel_elapsed:?}, expected well below full run (1x took {single_elapsed:?})"
    );

    // 3. Engine remains usable after a cancel.
    let after_job = canceller.next_job();
    let recovered = engine
        .transcribe(
            &samples,
            &RunOptions::new().canceller(&canceller, after_job),
        )
        .expect("engine should remain usable after cancel");
    assert!(!recovered.text.trim().is_empty());
}

fn float_to_pcm16(samples: &[f32]) -> Vec<i16> {
    samples
        .iter()
        .map(|&s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16)
        .collect()
}

#[test]
fn real_model_transcribe_file_and_explicit_language_contract() {
    let _guard = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((model, samples)) =
        test_assets("real_model_transcribe_file_and_explicit_language_contract")
    else {
        return;
    };
    let wav_path = env::var_os("ROAR_TEST_WAV").unwrap();
    let info = model_find("whisperSmall").expect("catalog whisperSmall");

    let mut engine = EngineOptions::new(&model)
        .backend(Backend::Cpu)
        .threads(4)
        .load()
        .expect("load CPU engine");

    // 1. Short WAV (<= 30 s) via transcribe_file with auto language detection.
    let t_auto = transcribe_file(&mut engine, &wav_path, &FileOptions::for_model(&info))
        .expect("transcribe_file short");
    assert!(!t_auto.text.trim().is_empty());
    assert_eq!(t_auto.language.as_deref(), Some("en"));
    assert!(t_auto.timings.total_ms > 0.0);

    // 2. Explicit language returns the language used by the model ("en").
    let t_explicit = transcribe_file(
        &mut engine,
        &wav_path,
        &FileOptions::for_model(&info)
            .language("en")
            .hints("country, Americans"),
    )
    .expect("transcribe_file explicit language");
    assert!(!t_explicit.text.trim().is_empty());
    assert_eq!(
        t_explicit.language.as_deref(),
        Some("en"),
        "result language returns the passed language when the model used it"
    );

    // 3. Long WAV (> 30 s) via SharedEngine::transcribe_file.
    let mut long_samples = Vec::with_capacity(samples.len() * 3 + (SAMPLE_RATE as usize) * 2);
    for i in 0..3 {
        if i > 0 {
            long_samples.extend(std::iter::repeat_n(0.0_f32, SAMPLE_RATE as usize));
        }
        long_samples.extend_from_slice(&samples);
    }
    let long_wav = wav::write_pcm16(&long_samples).expect("encode long wav");
    let tmp_wav = env::temp_dir().join(format!("roar-long-file-{}.wav", std::process::id()));
    fs::write(&tmp_wav, &long_wav).expect("write temp long wav");

    let shared = SharedEngine::new(engine);

    // SharedEngine::backend(), decoder_backend(), and DictationSession::start() must not block
    // while another thread holds the engine mutex.
    {
        let (locked_tx, locked_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let holder = {
            let s = shared.clone();
            thread::spawn(move || {
                s.with_engine(|_| {
                    locked_tx.send(()).unwrap();
                    let _ = release_rx.recv_timeout(Duration::from_secs(2));
                });
            })
        };
        locked_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("holder acquired mutex");

        let t0 = Instant::now();
        assert_eq!(shared.backend(), Backend::Cpu);
        assert_eq!(shared.decoder_backend(), Backend::Cpu);
        let mut s = DictationSession::start(shared.clone(), DictationOptions::for_model(&info))
            .expect("start while mutex held");
        assert!(
            t0.elapsed() < Duration::from_millis(50),
            "DictationSession::start blocked for {:?} while engine mutex was held",
            t0.elapsed()
        );
        s.cancel();
        let _ = release_tx.send(());
        holder.join().expect("holder thread");
    }

    let t_long = shared
        .transcribe_file(&tmp_wav, &FileOptions::for_model(&info))
        .expect("transcribe_file long");
    let _ = fs::remove_file(&tmp_wav);

    assert!(!t_long.text.trim().is_empty());
    assert!(t_long.timings.total_ms > 0.0);
}

#[test]
fn real_model_dictation_streamed_compares_with_long_form_and_reuses_engine() {
    let _guard = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((model, samples)) =
        test_assets("real_model_dictation_streamed_compares_with_long_form_and_reuses_engine")
    else {
        return;
    };
    let info = model_find("whisperSmall").expect("catalog whisperSmall");

    let shared = SharedEngine::load(&EngineOptions::new(&model).backend(Backend::Cpu).threads(4))
        .expect("load SharedEngine");

    // Loop test WAV past 30 s with 1 s silences between repeats (~35 s total).
    let mut long_f32 = Vec::with_capacity(samples.len() * 3 + (SAMPLE_RATE as usize) * 2);
    for i in 0..3 {
        if i > 0 {
            long_f32.extend(std::iter::repeat_n(0.0_f32, SAMPLE_RATE as usize));
        }
        long_f32.extend_from_slice(&samples);
    }
    let long_pcm = float_to_pcm16(&long_f32);

    // Feed in realistic microphone-sized blocks (1024 samples = 64 ms), faster than real time.
    let (mut session, events) = DictationSession::start_with_events(
        shared.clone(),
        DictationOptions::for_model(&info).min_ms(12_000),
    )
    .expect("start dictation");

    for chunk in long_pcm.chunks(1024) {
        session.feed_pcm(chunk).expect("feed_pcm");
    }
    let dictated = session.finish().expect("finish dictation");

    assert!(!dictated.text.trim().is_empty());
    assert!(
        dictated.pieces >= 2,
        "expected streamed multi-piece dictation"
    );
    assert_eq!(dictated.language.as_deref(), Some("en"));
    assert!(dictated.audio_ms >= 30_000);
    assert!(dictated.timings.total_ms > 0.0);

    // Debug output must never include spoken words.
    let first_word = dictated.text.split_whitespace().next().unwrap_or("");
    assert!(!first_word.is_empty());
    assert!(!format!("{dictated:?}").contains(first_word));

    // Verify events arrived cleanly and channel closed.
    let all_events: Vec<_> = events.into_iter().collect();
    let level_count = all_events
        .iter()
        .filter(|e| matches!(e, DictationEvent::Level { .. }))
        .count();
    let piece_count = all_events
        .iter()
        .filter(|e| matches!(e, DictationEvent::PieceDone { .. }))
        .count();
    assert!(
        level_count >= 600,
        "expected ~700 50ms level events, got {level_count}"
    );
    assert_eq!(piece_count, dictated.pieces);

    // Compare against transcribe_long on the same audio without printing either transcript.
    let long_form = shared
        .transcribe_long(&long_f32, info.strict, &RunOptions::new())
        .expect("transcribe_long");
    let dictated_words = dictated.text.split_whitespace().count();
    let long_words = long_form.text.split_whitespace().count();
    assert!(
        dictated_words > 0 && long_words > 0,
        "both paths must produce non-empty transcripts"
    );
    let diff = dictated_words.abs_diff(long_words);
    assert!(
        diff <= long_words / 2 + 5,
        "streamed word count ({dictated_words}) diverged unexpectedly from long form ({long_words})"
    );

    // Reuse the same SharedEngine for a follow-up single-piece dictation session.
    let short_pcm = float_to_pcm16(&samples);
    let mut session2 = DictationSession::start(
        shared.clone(),
        DictationOptions::for_model(&info).language("en"),
    )
    .expect("start second dictation");
    session2.feed_pcm(&short_pcm).expect("feed second");
    let res2 = session2.finish().expect("finish second");
    assert!(!res2.text.trim().is_empty());
    assert_eq!(res2.language.as_deref(), Some("en"));
}

#[test]
fn real_model_dictation_cancel_rounds_and_recovery() {
    let _guard = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((model, samples)) = test_assets("real_model_dictation_cancel_rounds_and_recovery")
    else {
        return;
    };
    let info = model_find("whisperSmall").expect("catalog whisperSmall");

    let shared = SharedEngine::load(&EngineOptions::new(&model).backend(Backend::Cpu).threads(4))
        .expect("load SharedEngine");

    let mut long_f32 = Vec::with_capacity(samples.len() * 4 + (SAMPLE_RATE as usize) * 3);
    for i in 0..4 {
        if i > 0 {
            long_f32.extend(std::iter::repeat_n(0.0_f32, SAMPLE_RATE as usize));
        }
        long_f32.extend_from_slice(&samples);
    }
    let long_pcm = float_to_pcm16(&long_f32);
    let short_pcm = float_to_pcm16(&samples);

    for round in 0..3 {
        let mut session = DictationSession::start(
            shared.clone(),
            DictationOptions::for_model(&info).min_ms(12_000),
        )
        .expect("start session");
        let cancel_handle = session.cancel_handle();
        let delay_ms = 50 + round * 100;
        let cancel_thread = thread::spawn(move || {
            thread::sleep(Duration::from_millis(delay_ms));
            cancel_handle.cancel();
        });

        let feed_res = session.feed_pcm(&long_pcm);
        let fin_res = session.finish();
        cancel_thread.join().expect("cancel thread");

        if let Err(err) = feed_res {
            assert_eq!(err.kind(), ErrorKind::Cancelled);
        } else {
            assert_eq!(fin_res.unwrap_err().kind(), ErrorKind::Cancelled);
        }

        // Engine remains immediately usable on the next dictation session.
        let mut recovery =
            DictationSession::start(shared.clone(), DictationOptions::for_model(&info))
                .expect("start recovery");
        recovery.feed_pcm(&short_pcm).expect("feed recovery");
        let ok = recovery.finish().expect("recovery finish");
        assert!(!ok.text.trim().is_empty());
    }
}
