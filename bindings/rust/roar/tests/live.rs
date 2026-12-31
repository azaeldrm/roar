use std::f32::consts::TAU;
use std::sync::{Arc, Mutex};

use roar::{
    next_job, wav, DictationEvent, DictationOptions, DictationSession, ErrorKind, Live,
    LiveOptions, RoarOptions, Route, SharedEngine, SAMPLE_RATE,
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
        ErrorKind::InvalidUse
    );
    assert_eq!(
        Live::with_options(&LiveOptions::new().hints("a\0b"))
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidUse
    );

    let mut live = Live::new().unwrap();
    let loud = synth_tone_pcm16(1.0, 0.35);
    let fed = live.feed_pcm(&loud).unwrap();
    assert!(fed.ready && !fed.muted);

    let job = live.next().unwrap().expect("expected guess job");
    assert!(!job.final_phrase);

    let audio = live.audio(job.samples).unwrap();
    assert_eq!(audio.len(), job.samples);
    live.accept(Some("Hello."), Some("en"), 100.0, Route::Cpu)
        .unwrap();

    let upd = live.text().unwrap();
    assert_eq!(upd.committed, "");
    assert_eq!(upd.partial, "Hello");
    assert!(upd.changed && !upd.done);
    let dbg_upd = format!("{upd:?}");
    assert!(!dbg_upd.contains("Hello"));
    assert!(dbg_upd.contains("partial_len"));

    let loud_f: Vec<f32> = synth_tone_pcm16(2.0, 0.35)
        .into_iter()
        .map(|s| s as f32 / 32768.0)
        .collect();
    live.feed_float(&loud_f).unwrap();
    let quiet = vec![5_i16; SAMPLE_RATE as usize];
    live.feed_pcm(&quiet).unwrap();

    let job2 = live.next().unwrap().expect("expected final phrase job");
    assert!(job2.final_phrase);
    live.accept(Some("Hello world."), Some("en"), 120.0, Route::Cpu)
        .unwrap();

    live.finish(None).unwrap();
    assert_eq!(
        live.feed_pcm(&loud).unwrap_err().kind(),
        ErrorKind::InvalidUse
    );
    assert!(live.next().unwrap().is_none());
    let final_upd = live.text().unwrap();
    assert!(final_upd.done);
    assert_eq!(final_upd.partial, "");
    assert_eq!(final_upd.committed, "Hello world.");

    live.close();
    assert!(live.is_closed());
    live.close();
    assert_eq!(
        live.feed_pcm(&loud).unwrap_err().kind(),
        ErrorKind::InvalidUse
    );
    assert_eq!(live.text().unwrap_err().kind(), ErrorKind::InvalidUse);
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

    let engine = RoarOptions::new(&model_path)
        .route(Route::Cpu)
        .threads(4)
        .load()
        .expect("load model");

    let live = Live::new().unwrap();
    live.feed_pcm(&pcm16).unwrap();
    live.finish(None).unwrap();
    let last_upd = loop {
        let upd = live.step(&engine, next_job()).expect("live step");
        if upd.done {
            break upd;
        }
    };
    assert!(!last_upd.committed.trim().is_empty());
    assert!(last_upd.partial.is_empty());

    let shared = SharedEngine::new(engine);
    let prev = Arc::new(Mutex::new(String::new()));
    let prev_cl = Arc::clone(&prev);
    let last_ev = Arc::new(Mutex::new(None::<(String, String)>));
    let last_ev_cl = Arc::clone(&last_ev);

    let mut session = DictationSession::start(
        shared,
        DictationOptions::new().live(true).on_event(move |ev| {
            if let DictationEvent::Transcript { committed, partial } = ev {
                let mut p = prev_cl.lock().unwrap();
                assert!(committed.starts_with(p.as_str()));
                *p = committed.clone();
                *last_ev_cl.lock().unwrap() = Some((committed, partial));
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
    let (final_committed, final_partial) =
        last_ev.lock().unwrap().clone().expect("transcript event");
    assert!(final_partial.is_empty());
    assert_eq!(final_committed, result.text);
}
