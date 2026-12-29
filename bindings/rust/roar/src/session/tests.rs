use super::*;
use crate::engine::{RunOptions, Timings, Transcript};
use crate::error::ErrorKind;
use std::f32::consts::TAU;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Duration;

fn tone_pcm16(seconds: f32, amp: f32) -> Vec<i16> {
    let n = (seconds * SAMPLE_RATE as f32) as usize;
    (0..n)
        .map(|i| {
            let s = amp * (TAU * 300.0 * (i as f32) / (SAMPLE_RATE as f32)).sin();
            (s * 32767.0) as i16
        })
        .collect()
}

struct FakeBackend {
    cpu: bool,
    delay: Duration,
    fail_on_call: Option<usize>,
    return_empty: bool,
    detected_lang: Option<String>,
    calls: Arc<AtomicUsize>,
    seen_hints: Arc<Mutex<Vec<Option<String>>>>,
    seen_langs: Arc<Mutex<Vec<Option<String>>>>,
}

impl FakeBackend {
    fn new() -> Self {
        Self {
            cpu: false,
            delay: Duration::from_millis(0),
            fail_on_call: None,
            return_empty: false,
            detected_lang: Some("en".to_owned()),
            calls: Arc::new(AtomicUsize::new(0)),
            seen_hints: Arc::new(Mutex::new(Vec::new())),
            seen_langs: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

impl PieceBackend for FakeBackend {
    fn encodes_on_cpu(&self) -> bool {
        self.cpu
    }

    fn transcribe(
        &self,
        _samples: &[f32],
        options: &RunOptions,
        stop: &AtomicBool,
    ) -> Result<Transcript> {
        if stop.load(Ordering::SeqCst) {
            return Err(Error::cancelled("fake backend cancelled"));
        }
        let idx = self.calls.fetch_add(1, Ordering::SeqCst);
        self.seen_hints
            .lock()
            .unwrap()
            .push(options.hints_ref().map(str::to_owned));
        self.seen_langs
            .lock()
            .unwrap()
            .push(options.language_ref().map(str::to_owned));
        if !self.delay.is_zero() {
            thread::sleep(self.delay);
        }
        if self.fail_on_call == Some(idx) {
            return Err(Error::failed("synthetic piece failure"));
        }
        let text = if self.return_empty {
            String::new()
        } else {
            format!("piece_{idx}")
        };
        let lang = options
            .language_ref()
            .map(str::to_owned)
            .or_else(|| self.detected_lang.clone());
        Ok(Transcript {
            text,
            language: lang,
            timings: Timings {
                mel_ms: 1.0,
                encode_ms: 2.0,
                decode_ms: 3.0,
                total_ms: 6.0,
            },
            detail: Some("ok".to_owned()),
        })
    }

    fn transcribe_long(
        &self,
        samples: &[f32],
        _strict: bool,
        options: &RunOptions,
        stop: &AtomicBool,
    ) -> Result<Transcript> {
        self.transcribe(samples, options, stop)
    }
}

#[test]
fn fake_backend_regroups_arbitrary_blocks_and_streams_events() {
    let fb = FakeBackend::new();
    let calls = Arc::clone(&fb.calls);
    let (tx, rx) = mpsc::channel();
    let cb_count = Arc::new(AtomicUsize::new(0));
    let cb_count_cl = Arc::clone(&cb_count);

    let opts = DictationOptions::new()
        .min_ms(12_000)
        .event_sender(tx)
        .on_event(move |_| {
            cb_count_cl.fetch_add(1, Ordering::SeqCst);
        });
    let mut session = DictationSession::start_with_backend(Box::new(fb), opts).unwrap();

    // 13 s loud + 1 s quiet + 2 s loud, fed in odd block sizes (137, 1, 2500, 333).
    let mut pcm = tone_pcm16(13.0, 0.35);
    pcm.extend(std::iter::repeat_n(5_i16, SAMPLE_RATE as usize));
    pcm.extend(tone_pcm16(2.0, 0.35));

    let sizes = [137, 1, 2500, 333, 799, 801];
    let mut pos = 0;
    let mut si = 0;
    while pos < pcm.len() {
        let take = sizes[si % sizes.len()].min(pcm.len() - pos);
        session.feed_pcm(&pcm[pos..pos + take]).unwrap();
        pos += take;
        si += 1;
    }

    let result = session.finish().unwrap();
    assert!(result.pieces >= 2);
    assert_eq!(calls.load(Ordering::SeqCst), result.pieces);
    assert_eq!(result.language.as_deref(), Some("en"));
    assert!(result.audio_ms > 0);
    assert!(result.timings.total_ms >= 12.0);
    // Debug must hide text.
    let dbg = format!("{result:?}");
    assert!(!dbg.contains("piece_0"));
    assert!(dbg.contains("text_len"));

    // Channel should close cleanly after finish even while session is still alive.
    let events: Vec<_> = rx.into_iter().collect();
    let level_events = events
        .iter()
        .filter(|e| matches!(e, DictationEvent::Level { .. }))
        .count();
    let piece_events = events
        .iter()
        .filter(|e| matches!(e, DictationEvent::PieceDone { .. }))
        .count();
    assert!(
        level_events >= 300,
        "expected ~320 50ms level events, got {level_events}"
    );
    assert_eq!(piece_events, result.pieces);
    assert_eq!(cb_count.load(Ordering::SeqCst), events.len());

    // Double finish must return Closed, not hang.
    assert_eq!(session.finish().unwrap_err().kind(), ErrorKind::Closed);
}

#[test]
fn fake_backend_muted_reports_at_once_and_on_finish() {
    let fb = FakeBackend::new();
    let (tx, rx) = mpsc::channel();
    let mut session = DictationSession::start_with_backend(
        Box::new(fb),
        DictationOptions::new().event_sender(tx),
    )
    .unwrap();

    let zeros = vec![0_i16; SAMPLE_RATE as usize * 2];
    let err = session.feed_pcm(&zeros).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Muted);

    // Subsequent feed and finish also report Muted.
    assert_eq!(
        session.feed_pcm(&[1, 2, 3]).unwrap_err().kind(),
        ErrorKind::Muted
    );
    assert_eq!(session.finish().unwrap_err().kind(), ErrorKind::Muted);

    let events: Vec<_> = rx.into_iter().collect();
    assert!(events.iter().any(|e| matches!(e, DictationEvent::Muted)));
}

#[test]
fn fake_backend_silent_returns_silent_error() {
    let fb = FakeBackend::new();
    let mut session =
        DictationSession::start_with_backend(Box::new(fb), DictationOptions::new()).unwrap();
    // Low-level non-zero noise below voice_rms threshold.
    let quiet = vec![5_i16; SAMPLE_RATE as usize];
    session.feed_pcm(&quiet).unwrap();
    assert_eq!(session.finish().unwrap_err().kind(), ErrorKind::Silent);
}

#[test]
fn fake_backend_failed_piece_stops_later_ones_and_emits_error() {
    let mut fb = FakeBackend::new();
    fb.fail_on_call = Some(0);
    let calls = Arc::clone(&fb.calls);
    let (tx, rx) = mpsc::channel();
    let mut session = DictationSession::start_with_backend(
        Box::new(fb),
        DictationOptions::new().min_ms(12_000).event_sender(tx),
    )
    .unwrap();

    let mut pcm = tone_pcm16(13.0, 0.35);
    pcm.extend(std::iter::repeat_n(5_i16, SAMPLE_RATE as usize));
    pcm.extend(tone_pcm16(13.0, 0.35));
    pcm.extend(std::iter::repeat_n(5_i16, SAMPLE_RATE as usize));
    pcm.extend(tone_pcm16(2.0, 0.35));
    session.feed_pcm(&pcm).unwrap();

    let err = session.finish().unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Failed);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "later pieces must be skipped after failure"
    );

    let events: Vec<_> = rx.into_iter().collect();
    assert!(events
        .iter()
        .any(|e| matches!(e, DictationEvent::Error(e) if e.kind() == ErrorKind::Failed)));
}

#[test]
fn fake_backend_panicking_callback_and_callback_cancel_do_not_deadlock() {
    // 1. Panicking callback does not break the session.
    let fb = FakeBackend::new();
    let mut session = DictationSession::start_with_backend(
        Box::new(fb),
        DictationOptions::new().on_event(|_| {
            panic!("user callback panic");
        }),
    )
    .unwrap();
    session.feed_pcm(&tone_pcm16(2.0, 0.35)).unwrap();
    let res = session.finish().unwrap();
    assert_eq!(res.pieces, 1);

    // 2. Callback calling cancel_handle.cancel() does not deadlock.
    let fb2 = FakeBackend::new();
    let handle_slot: Arc<Mutex<Option<DictationCancelHandle>>> = Arc::new(Mutex::new(None));
    let slot_cl = Arc::clone(&handle_slot);
    let mut session2 = DictationSession::start_with_backend(
        Box::new(fb2),
        DictationOptions::new().on_event(move |ev| {
            if matches!(ev, DictationEvent::Level { .. }) {
                if let Some(h) = slot_cl.lock().unwrap().as_ref() {
                    h.cancel();
                }
            }
        }),
    )
    .unwrap();
    *handle_slot.lock().unwrap() = Some(session2.cancel_handle());
    let feed_res = session2.feed_pcm(&tone_pcm16(1.0, 0.35));
    assert_eq!(feed_res.unwrap_err().kind(), ErrorKind::Cancelled);
    assert_eq!(session2.finish().unwrap_err().kind(), ErrorKind::Cancelled);
}

#[test]
fn fake_backend_concurrency_stress_30_rounds() {
    let mut pcm = tone_pcm16(13.0, 0.35);
    pcm.extend(std::iter::repeat_n(5_i16, SAMPLE_RATE as usize));
    pcm.extend(tone_pcm16(2.0, 0.35));

    for round in 0..30 {
        let mut fb = FakeBackend::new();
        fb.delay = Duration::from_millis(5);
        let mut session = DictationSession::start_with_backend(
            Box::new(fb),
            DictationOptions::new().min_ms(12_000),
        )
        .unwrap();
        let cancel_h = session.cancel_handle();
        let cancel_thread = thread::spawn(move || {
            thread::sleep(Duration::from_millis((round % 7) as u64));
            cancel_h.cancel();
        });
        let _ = session.feed_pcm(&pcm);
        match round % 3 {
            0 => {
                let res = session.finish();
                assert!(
                    res.is_ok() || matches!(res.as_ref().unwrap_err().kind(), ErrorKind::Cancelled)
                );
            }
            1 => {
                session.cancel();
                assert_eq!(session.finish().unwrap_err().kind(), ErrorKind::Cancelled);
            }
            _ => {
                // Drop unfinished session while cancel thread races.
                drop(session);
            }
        }
        cancel_thread.join().unwrap();
    }
}

#[test]
fn fake_backend_explicit_language_and_hints_respected() {
    // 1. Explicit language is passed to every piece and returned in DictationResult even when
    //    the engine returns language: None. Hints are suppressed when accepts_hints == false.
    let fb = FakeBackend::new();
    let seen_hints = Arc::clone(&fb.seen_hints);
    let seen_langs = Arc::clone(&fb.seen_langs);
    let mut session = DictationSession::start_with_backend(
        Box::new(fb),
        DictationOptions::new()
            .min_ms(12_000)
            .accepts_hints(false)
            .hints("Roar, Whisper")
            .language("  ES "),
    )
    .unwrap();
    let mut pcm = tone_pcm16(13.0, 0.35);
    pcm.extend(std::iter::repeat_n(5_i16, SAMPLE_RATE as usize));
    pcm.extend(tone_pcm16(2.0, 0.35));
    session.feed_pcm(&pcm).unwrap();
    let res = session.finish().unwrap();
    assert_eq!(res.language.as_deref(), Some("es"));
    assert!(res.pieces >= 2);
    let hints = seen_hints.lock().unwrap();
    assert!(hints.iter().all(Option::is_none));
    let langs = seen_langs.lock().unwrap();
    assert!(langs.iter().all(|l| l.as_deref() == Some("es")));

    // 2. Without explicit language, piece 0 detects "en" and piece 1 receives "en".
    let fb2 = FakeBackend::new();
    let seen_hints2 = Arc::clone(&fb2.seen_hints);
    let seen_langs2 = Arc::clone(&fb2.seen_langs);
    let mut session2 = DictationSession::start_with_backend(
        Box::new(fb2),
        DictationOptions::new()
            .min_ms(12_000)
            .accepts_hints(true)
            .hints("Roar"),
    )
    .unwrap();
    session2.feed_pcm(&pcm).unwrap();
    let res2 = session2.finish().unwrap();
    assert_eq!(res2.language.as_deref(), Some("en"));
    assert!(res2.pieces >= 2);
    let langs2 = seen_langs2.lock().unwrap();
    assert_eq!(langs2[0], None);
    assert_eq!(langs2[1].as_deref(), Some("en"));
    let hints2 = seen_hints2.lock().unwrap();
    assert!(hints2.iter().all(|h| h.as_deref() == Some("Roar")));

    // 3. Default min_ms: CPU backend defaults to 30_000 ms (no pause cut at 13 s).
    let mut fb_cpu = FakeBackend::new();
    fb_cpu.cpu = true;
    let mut session_cpu =
        DictationSession::start_with_backend(Box::new(fb_cpu), DictationOptions::new()).unwrap();
    session_cpu.feed_pcm(&pcm).unwrap();
    let res_cpu = session_cpu.finish().unwrap();
    assert_eq!(
        res_cpu.pieces, 1,
        "CPU default min_ms=30000 should keep 16 s as single piece"
    );
}

#[test]
fn fake_backend_processes_partial_last_block_on_finish() {
    let fb = FakeBackend::new();
    let mut session =
        DictationSession::start_with_backend(Box::new(fb), DictationOptions::new()).unwrap();
    // 1.5 s + 321 samples (not a multiple of 800).
    let mut pcm = tone_pcm16(1.5, 0.35);
    pcm.extend_from_slice(&tone_pcm16(0.05, 0.35)[..321]);
    session.feed_pcm(&pcm).unwrap();
    assert_eq!(session.pending.len(), 321);
    let res = session.finish().unwrap();
    assert_eq!(res.pieces, 1);
    assert!(session.pending.is_empty());
}

/// Fake backend sharing a mutex across multiple sessions (mirroring `SharedEngine`).
#[derive(Clone)]
struct SharedFakeBackend {
    mutex: Arc<Mutex<()>>,
    cpu: bool,
    delay: Duration,
    calls: Arc<AtomicUsize>,
    on_lock_acquired: Option<Arc<Mutex<Option<mpsc::Sender<()>>>>>,
}

impl PieceBackend for SharedFakeBackend {
    fn encodes_on_cpu(&self) -> bool {
        // Mirrors `SharedEngine::encodes_on_cpu`: reads cached flag without acquiring `mutex`.
        self.cpu
    }

    fn transcribe(
        &self,
        _samples: &[f32],
        _options: &RunOptions,
        stop: &AtomicBool,
    ) -> Result<Transcript> {
        let _guard = self.mutex.lock().unwrap_or_else(|e| e.into_inner());
        if stop.load(Ordering::SeqCst) {
            return Err(Error::cancelled("cancelled while waiting for engine mutex"));
        }
        if let Some(slot) = &self.on_lock_acquired {
            if let Some(tx) = slot.lock().unwrap().take() {
                let _ = tx.send(());
            }
        }
        let idx = self.calls.fetch_add(1, Ordering::SeqCst);
        if !self.delay.is_zero() {
            thread::sleep(self.delay);
        }
        Ok(Transcript {
            text: format!("shared_{idx}"),
            language: Some("en".to_owned()),
            timings: Timings {
                mel_ms: 1.0,
                encode_ms: 2.0,
                decode_ms: 3.0,
                total_ms: 6.0,
            },
            detail: Some("ok".to_owned()),
        })
    }

    fn transcribe_long(
        &self,
        samples: &[f32],
        _strict: bool,
        options: &RunOptions,
        stop: &AtomicBool,
    ) -> Result<Transcript> {
        self.transcribe(samples, options, stop)
    }
}

#[test]
fn finish_error_aborts_queued_work_and_preserves_original_error() {
    let mut fb = FakeBackend::new();
    // Slow enough that piece 0 is still running when piece 1 and piece 2 are queued.
    fb.delay = Duration::from_millis(80);
    let calls = Arc::clone(&fb.calls);
    let mut session =
        DictationSession::start_with_backend(Box::new(fb), DictationOptions::new().min_ms(12_000))
            .unwrap();
    let cancel_h = session.cancel_handle();

    // Feed audio that cuts 3 pieces into the worker queue.
    let mut pcm = tone_pcm16(13.0, 0.35);
    pcm.extend(std::iter::repeat_n(5_i16, SAMPLE_RATE as usize));
    pcm.extend(tone_pcm16(13.0, 0.35));
    pcm.extend(std::iter::repeat_n(5_i16, SAMPLE_RATE as usize));
    pcm.extend(tone_pcm16(13.0, 0.35));
    pcm.extend(std::iter::repeat_n(5_i16, SAMPLE_RATE as usize));
    session.feed_pcm(&pcm).unwrap();

    // Force `chunker.finish()` to fail with `ErrorKind::Closed`.
    session.chunker.as_mut().unwrap().close();
    let err = session.finish().unwrap_err();

    // Original error must surface (not Cancelled), and queued pieces must be skipped.
    assert_eq!(err.kind(), ErrorKind::Closed);
    assert!(
        !cancel_h.is_cancelled(),
        "internal abort must not mark the session as user-cancelled"
    );
    assert!(
        calls.load(Ordering::SeqCst) <= 1,
        "queued pieces must be skipped when finish() fails, got {} calls",
        calls.load(Ordering::SeqCst)
    );
}

#[test]
fn start_returns_quickly_while_engine_mutex_is_held_and_cancel_isolates_sessions() {
    let shared_mutex = Arc::new(Mutex::new(()));
    let (locked_tx, locked_rx) = mpsc::channel();

    let calls_a = Arc::new(AtomicUsize::new(0));
    let calls_b = Arc::new(AtomicUsize::new(0));

    let backend_a = SharedFakeBackend {
        mutex: Arc::clone(&shared_mutex),
        cpu: false,
        delay: Duration::from_millis(200),
        calls: Arc::clone(&calls_a),
        on_lock_acquired: Some(Arc::new(Mutex::new(Some(locked_tx)))),
    };
    let backend_b = SharedFakeBackend {
        mutex: Arc::clone(&shared_mutex),
        cpu: false,
        delay: Duration::from_millis(200),
        calls: Arc::clone(&calls_b),
        on_lock_acquired: None,
    };

    // Audio that cuts one background piece immediately.
    let mut cut_pcm = tone_pcm16(13.0, 0.35);
    cut_pcm.extend(std::iter::repeat_n(5_i16, SAMPLE_RATE as usize));

    // 1. Start session A and let its worker acquire the shared engine mutex.
    let mut session_a = DictationSession::start_with_backend(
        Box::new(backend_a),
        DictationOptions::new().min_ms(12_000),
    )
    .unwrap();
    session_a.feed_pcm(&cut_pcm).unwrap();
    locked_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("session A should acquire engine mutex");

    // 2. While session A holds the engine mutex, starting session B must not block.
    let t_start = Instant::now();
    let mut session_b = DictationSession::start_with_backend(
        Box::new(backend_b),
        DictationOptions::new().min_ms(12_000),
    )
    .unwrap();
    assert!(
        t_start.elapsed() < Duration::from_millis(50),
        "DictationSession::start blocked for {:?} while engine mutex was held",
        t_start.elapsed()
    );

    // 3. Queue a piece on session B so its worker blocks waiting for session A's mutex,
    //    then cancel session B from another thread while session A is still inside the mutex.
    session_b.feed_pcm(&cut_pcm).unwrap();
    // Give session B's worker a brief moment to enter `mutex.lock()`.
    thread::sleep(Duration::from_millis(20));

    let cancel_b_thread = thread::spawn(move || {
        session_b.cancel();
        assert_eq!(session_b.finish().unwrap_err().kind(), ErrorKind::Cancelled);
    });

    // 4. Session A must finish completely normally, unaffected by session B's cancel.
    let res_a = session_a.finish().expect("session A must succeed");
    cancel_b_thread.join().expect("session B cancel thread");

    assert!(res_a.pieces >= 1);
    assert_eq!(res_a.language.as_deref(), Some("en"));
    assert!(calls_a.load(Ordering::SeqCst) >= 1);
    assert_eq!(
        calls_b.load(Ordering::SeqCst),
        0,
        "cancelled session B must not run its queued piece once mutex is released"
    );
}

#[test]
fn live_session_committed_grows_and_equals_final() {
    let fb = FakeBackend::new();
    let (tx, rx) = mpsc::channel();
    let mut session = DictationSession::start_with_backend(
        Box::new(fb),
        DictationOptions::new()
            .live(true)
            .hints("Roar")
            .event_sender(tx),
    )
    .unwrap();

    let loud = tone_pcm16(0.05, 0.35);
    let quiet = vec![5_i16; (SAMPLE_RATE / 20) as usize];
    for _ in 0..50 {
        session.feed_pcm(&loud).unwrap();
        thread::sleep(Duration::from_millis(2));
    }
    for _ in 0..20 {
        session.feed_pcm(&quiet).unwrap();
    }
    for _ in 0..50 {
        session.feed_pcm(&loud).unwrap();
        thread::sleep(Duration::from_millis(2));
    }

    let result = session.finish().unwrap();
    assert!(!result.text.is_empty());
    assert!(result.pieces >= 2);
    assert_eq!(result.language.as_deref(), Some("en"));
    assert!(result.audio_ms > 0);
    assert!(result.timings.total_ms > 0.0);

    let mut prev_committed = String::new();
    let mut transcripts = Vec::new();
    for ev in rx {
        if let DictationEvent::Transcript { committed, partial } = ev {
            let dbg = format!(
                "{:?}",
                DictationEvent::Transcript {
                    committed: committed.clone(),
                    partial: partial.clone(),
                }
            );
            assert!(!dbg.contains("piece_"), "Transcript Debug leaked words");
            assert!(
                committed.starts_with(&prev_committed),
                "committed shrank from {prev_committed:?} to {committed:?}"
            );
            prev_committed = committed.clone();
            transcripts.push((committed, partial));
        }
    }
    assert!(!transcripts.is_empty());
    let (final_committed, final_partial) = transcripts.last().unwrap();
    assert!(final_partial.is_empty());
    assert_eq!(final_committed, &result.text);
}

#[test]
fn live_session_silence_muted_failed_phrase_cancel_and_live_off() {
    // 1. Silence -> Silent
    let mut silent_s = DictationSession::start_with_backend(
        Box::new(FakeBackend::new()),
        DictationOptions::new().live(true),
    )
    .unwrap();
    let quiet = vec![5_i16; SAMPLE_RATE as usize];
    silent_s.feed_pcm(&quiet).unwrap();
    assert_eq!(silent_s.finish().unwrap_err().kind(), ErrorKind::Silent);

    // 2. Muted -> Muted
    let mut muted_s = DictationSession::start_with_backend(
        Box::new(FakeBackend::new()),
        DictationOptions::new().live(true),
    )
    .unwrap();
    let zeros = vec![0_i16; SAMPLE_RATE as usize * 2];
    assert_eq!(
        muted_s.feed_pcm(&zeros).unwrap_err().kind(),
        ErrorKind::Muted
    );
    assert_eq!(muted_s.finish().unwrap_err().kind(), ErrorKind::Muted);

    // 3. Failed final phrase fails the session
    struct AlwaysFailBackend;
    impl PieceBackend for AlwaysFailBackend {
        fn encodes_on_cpu(&self) -> bool {
            true
        }
        fn transcribe(
            &self,
            _samples: &[f32],
            _options: &RunOptions,
            _stop: &AtomicBool,
        ) -> Result<Transcript> {
            Err(Error::failed("boom"))
        }
        fn transcribe_long(
            &self,
            samples: &[f32],
            _strict: bool,
            options: &RunOptions,
            stop: &AtomicBool,
        ) -> Result<Transcript> {
            self.transcribe(samples, options, stop)
        }
    }
    let mut fail_s = DictationSession::start_with_backend(
        Box::new(AlwaysFailBackend),
        DictationOptions::new().live(true),
    )
    .unwrap();
    fail_s.feed_pcm(&tone_pcm16(2.5, 0.35)).unwrap();
    fail_s.feed_pcm(&quiet).unwrap();
    assert_eq!(fail_s.finish().unwrap_err().kind(), ErrorKind::Failed);

    // 4. Cancel from inside on_event does not deadlock and stops further updates
    let fb = FakeBackend::new();
    let handle_slot: Arc<Mutex<Option<DictationCancelHandle>>> = Arc::new(Mutex::new(None));
    let slot_cl = Arc::clone(&handle_slot);
    let transcript_count = Arc::new(AtomicUsize::new(0));
    let count_cl = Arc::clone(&transcript_count);
    let mut cancel_s = DictationSession::start_with_backend(
        Box::new(fb),
        DictationOptions::new().live(true).on_event(move |ev| {
            if matches!(ev, DictationEvent::Transcript { .. }) {
                count_cl.fetch_add(1, Ordering::SeqCst);
                if let Some(h) = slot_cl.lock().unwrap().as_ref() {
                    h.cancel();
                }
            }
        }),
    )
    .unwrap();
    *handle_slot.lock().unwrap() = Some(cancel_s.cancel_handle());
    let _ = cancel_s.feed_pcm(&tone_pcm16(2.5, 0.35));
    let _ = cancel_s.feed_pcm(&quiet);
    assert_eq!(cancel_s.finish().unwrap_err().kind(), ErrorKind::Cancelled);
    assert_eq!(transcript_count.load(Ordering::SeqCst), 1);

    // 5. Live off emits no Transcript events
    let (tx, rx) = mpsc::channel();
    let mut off_s = DictationSession::start_with_backend(
        Box::new(FakeBackend::new()),
        DictationOptions::new().live(false).event_sender(tx),
    )
    .unwrap();
    off_s.feed_pcm(&tone_pcm16(2.5, 0.35)).unwrap();
    off_s.finish().unwrap();
    assert!(rx
        .into_iter()
        .all(|ev| !matches!(ev, DictationEvent::Transcript { .. })));
}
