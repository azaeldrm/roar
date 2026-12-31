use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use roar::{
    model_find, next_job, transcribe_file, wav, DictationOptions, DictationSession, ErrorKind,
    FileOptions, RoarOptions, Route, SharedEngine, TranscribeOptions, SAMPLE_RATE,
};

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
fn real_model_transcribe_timings_route_nul_and_close() {
    let _guard = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((model, samples)) = test_assets("real_model_transcribe_timings_route_nul_and_close")
    else {
        return;
    };

    let engine = RoarOptions::new(&model)
        .route(Route::Cpu)
        .threads(4)
        .load()
        .expect("load CPU engine");

    assert_eq!(engine.route(), Route::Cpu);
    let info = engine.model_info().expect("model_info");
    assert!(!info.id.is_empty());

    assert_eq!(
        engine
            .transcribe(
                &samples,
                &TranscribeOptions::new().hints("bad\0hint"),
                None
            )
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidUse
    );

    let result = engine
        .transcribe(&samples, &TranscribeOptions::new(), None)
        .expect("transcribe single piece");

    assert!(!result.text.trim().is_empty());
    assert!(result.mel_ms > 0.0);
    assert!(result.encode_ms > 0.0);
    assert!(result.decode_ms > 0.0);
    assert!(result.total_ms > 0.0);
    assert_eq!(result.route, Route::Cpu);

    let dbg = format!("{result:?}");
    let first_word = result.text.split_whitespace().next().unwrap_or("");
    assert!(!first_word.is_empty());
    assert!(!dbg.contains(first_word));

    engine.close();
    assert!(engine.is_closed());
    engine.close();
    assert_eq!(
        engine
            .transcribe(&samples, &TranscribeOptions::new(), None)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidUse
    );
}

#[test]
fn real_model_cancel_and_reuse() {
    let _guard = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((model, samples)) = test_assets("real_model_cancel_and_reuse") else {
        return;
    };

    let engine = std::sync::Arc::new(
        RoarOptions::new(&model)
            .route(Route::Cpu)
            .threads(4)
            .load()
            .expect("load CPU engine"),
    );

    let baseline = engine
        .transcribe(&samples, &TranscribeOptions::new(), None)
        .expect("baseline transcribe");
    assert!(!baseline.text.trim().is_empty());

    let mut long_samples = Vec::with_capacity(samples.len() * 8);
    for _ in 0..8 {
        long_samples.extend_from_slice(&samples);
    }

    let mid_job = next_job();
    let e_cancel = std::sync::Arc::clone(&engine);
    let cancel_thread = thread::spawn(move || {
        thread::sleep(Duration::from_millis(80));
        e_cancel.cancel(mid_job);
    });

    let err = engine
        .transcribe(
            &long_samples,
            &TranscribeOptions::new().job(mid_job),
            None,
        )
        .unwrap_err();
    cancel_thread.join().unwrap();
    assert_eq!(err.kind(), ErrorKind::Cancelled);

    let recovered = engine
        .transcribe(&samples, &TranscribeOptions::new(), None)
        .expect("engine remains usable after cancel");
    assert!(!recovered.text.trim().is_empty());
}

#[test]
fn real_model_transcribe_file_and_dictation() {
    let _guard = MODEL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some((model, samples)) = test_assets("real_model_transcribe_file_and_dictation") else {
        return;
    };
    let wav_path = env::var_os("ROAR_TEST_WAV").unwrap();
    let info = model_find("whisperSmall").expect("catalog whisperSmall");

    let engine = RoarOptions::new(&model)
        .route(Route::Cpu)
        .threads(4)
        .load()
        .expect("load CPU engine");

    let t0 = Instant::now();
    let r = transcribe_file(&engine, &wav_path, &FileOptions::for_model(&info))
        .expect("transcribe_file");
    assert!(!r.text.trim().is_empty());
    assert!(r.total_ms > 0.0);
    let _ = t0.elapsed();

    let shared = SharedEngine::new(engine);
    let pcm16: Vec<i16> = samples
        .iter()
        .map(|&s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16)
        .collect();
    let mut session =
        DictationSession::start(shared, DictationOptions::for_model(&info)).expect("start");
    for chunk in pcm16.chunks((SAMPLE_RATE / 20) as usize) {
        session.feed_pcm(chunk).expect("feed");
    }
    let res = session.finish().expect("finish");
    assert!(!res.text.trim().is_empty());
}
