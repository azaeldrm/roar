use std::f32::consts::TAU;
use std::sync::{Arc, Mutex};

use roar::{
    wav, Backend, Canceller, DictationEvent, DictationOptions, DictationSession, EngineOptions,
    ErrorKind, Live, LiveOptions, SharedEngine, SAMPLE_RATE,
};

fn assert_send<T: Send>() {}
fn assert_sync<T: Sync>() {}

fn synth_tone_pcm16(seconds: f32, amp: f32) -> Vec<i16> {
    let n = (seconds * SAMPLE_RATE as f32) as usize;
    (0..n)
        .map(|i| {
            let s = amp * (TAU * 300.0 * (i as f32) / (SAMPLE_RATE as f32)).sin();
            (s * 32767.0) as i16
        })
        .collect()
}

#[test]
fn live_is_send_and_sync() {
    assert_send::<Live>();
    assert_sync::<Live>();
}

#[test]
fn live_low_level_next_accept_and_redacted_debug() {
    assert_eq!(
        Live::with_options(&LiveOptions::new().max_ms(30_001))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArg
    );
    assert_eq!(
        Live::with_options(&LiveOptions::new().hints("a\0b"))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidArg
    );

    let mut live = Live::new().unwrap();
    let loud = synth_tone_pcm16(1.0, 0.35);
    let fed = live.feed_pcm(&loud).unwrap();
    assert!(fed.ready && !fed.muted);

    let job = live.next().unwrap().expect("expected guess job");
    assert!(!job.final_phrase);
    let dbg_job = format!("{job:?}");
    assert!(!dbg_job.contains("secret"));

    let audio = live.audio(job.samples).unwrap();
    assert_eq!(audio.len(), job.samples);
    live.accept(Some("Hello."), Some("en"), 100.0, Backend::Cpu)
        .unwrap();

    let upd = live.text().unwrap();
    assert_eq!(upd.committed, "");
    assert_eq!(upd.partial, "Hello");
    assert!(upd.changed && !upd.done);
    let dbg_upd = format!("{upd:?}");
    assert!(!dbg_upd.contains("Hello"));
    assert!(dbg_upd.contains("partial_len"));

    // Feed float32 speech + pause to lock a phrase.
    let loud_f: Vec<f32> = synth_tone_pcm16(2.0, 0.35)
        .into_iter()
        .map(|s| s as f32 / 32768.0)
        .collect();
    live.feed_float(&loud_f).unwrap();
    let quiet = vec![5_i16; SAMPLE_RATE as usize];
    live.feed_pcm(&quiet).unwrap();

    let job2 = live.next().unwrap().expect("expected final phrase job");
    assert!(job2.final_phrase);
    live.accept(Some("Hello world."), Some("en"), 120.0, Backend::Cpu)
        .unwrap();

    live.finish(None).unwrap();
    assert_eq!(
        live.feed_pcm(&loud).unwrap_err().kind(),
        ErrorKind::InvalidArg
    );
    assert!(live.next().unwrap().is_none());
    let final_upd = live.text().unwrap();
    assert!(final_upd.done);
    assert_eq!(final_upd.partial, "");
    assert_eq!(final_upd.committed, "Hello world.");

    live.close();
    assert!(live.is_closed());
    live.close();
    assert_eq!(live.feed_pcm(&loud).unwrap_err().kind(), ErrorKind::Closed);
    assert_eq!(live.text().unwrap_err().kind(), ErrorKind::Closed);
}

#[test]
fn live_real_model_step_and_session() {
    let model_path =
        match std::env::var("ROAR_LIVE_TEST_MODEL").or_else(|_| std::env::var("ROAR_TEST_MODEL")) {
            Ok(p) if !p.is_empty() => p,
            _ => return,
        };
    let wav_path = match std::env::var("ROAR_TEST_WAV") {
        Ok(p) if !p.is_empty() => p,
        _ => return,
    };
    let wav_bytes = std::fs::read(&wav_path).expect("read test wav");
    let samples = wav::read(&wav_bytes).expect("decode test wav");
    let pcm16: Vec<i16> = samples
        .iter()
        .map(|&v| (v.clamp(-1.0, 1.0) * 32767.0).round() as i16)
        .collect();

    let mut engine = EngineOptions::new(&model_path)
        .backend(Backend::Cpu)
        .threads(4)
        .load()
        .expect("load model");

    // 1. Low-level Live::step with Canceller.
    let live = Live::new().unwrap();
    let canceller = Canceller::new().unwrap();
    live.feed_pcm(&pcm16).unwrap();
    live.finish(None).unwrap();
    let last_upd = loop {
        let upd = live
            .step(&mut engine, Some(&canceller), canceller.next_job())
            .expect("live step");
        if upd.done {
            break upd;
        }
    };
    assert!(!last_upd.committed.trim().is_empty());
    assert!(last_upd.partial.is_empty());

    // 2. Real live DictationSession.
    let shared = SharedEngine::new(engine);
    let prev = Arc::new(Mutex::new(String::new()));
    let prev_cl = Arc::clone(&prev);
    let last_ev = Arc::new(Mutex::new(None::<(String, String)>));
    let last_ev_cl = Arc::clone(&last_ev);
    let count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let count_cl = Arc::clone(&count);

    let mut session = DictationSession::start(
        shared,
        DictationOptions::new().live(true).on_event(move |ev| {
            if let DictationEvent::Transcript { committed, partial } = ev {
                let mut p = prev_cl.lock().unwrap();
                assert!(
                    committed.starts_with(p.as_str()),
                    "real live committed shrank: {} -> {}",
                    p.len(),
                    committed.len()
                );
                *p = committed.clone();
                *last_ev_cl.lock().unwrap() = Some((committed, partial));
                count_cl.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        }),
    )
    .expect("start live session");

    for chunk in pcm16.chunks((SAMPLE_RATE / 20) as usize) {
        session.feed_pcm(chunk).expect("feed pcm");
    }
    let result = session.finish().expect("finish live session");
    assert!(!result.text.trim().is_empty());
    assert!(result.pieces >= 1);
    assert!(result.timings.total_ms > 0.0);

    let updates = count.load(std::sync::atomic::Ordering::SeqCst);
    let (final_committed, final_partial) =
        last_ev.lock().unwrap().clone().expect("transcript event");
    assert!(updates >= 1);
    assert!(final_partial.is_empty());
    assert_eq!(final_committed, result.text);
    eprintln!(
        "rust real live session ok: updates={updates} pieces={} text_bytes={} total_ms={:.1} wait_ms={:.1} lang={:?}",
        result.pieces,
        result.text.len(),
        result.timings.total_ms,
        result.wait_after_stop_ms,
        result.language
    );
}
