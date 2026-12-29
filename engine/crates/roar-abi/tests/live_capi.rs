//! C ABI integration tests for `roar_live_*`.

use std::ffi::{CStr, CString};
use std::mem::{offset_of, size_of};
use std::ptr;
use std::sync::{Arc, Mutex};

use roar::engine::{
    engine_from_model, roar_cancel, roar_canceller_create, roar_canceller_free, roar_engine_free,
};
use roar::live::{
    roar_live_accept, roar_live_audio, roar_live_create, roar_live_fed_init, roar_live_feed,
    roar_live_feed_float, roar_live_finish, roar_live_free, roar_live_job_init, roar_live_next,
    roar_live_params_init_sized, roar_live_step, roar_live_text, roar_live_update_init,
};
use roar::{
    RoarFinish, RoarLiveFed, RoarLiveJob, RoarLiveParams, RoarLiveUpdate, ROAR_BACKEND_CPU,
    ROAR_BACKEND_HEXAGON, ROAR_ERR_CANCELLED, ROAR_ERR_FAILED, ROAR_ERR_INVALID_ARG,
    ROAR_FINISH_SILENT, ROAR_FINISH_STREAMED, ROAR_OK, ROAR_SAMPLE_RATE,
};
use roar_core::{
    BackendKind, DetailCode, ModelCapabilities, RoarError, RoarResult, RunOptions, SpeechModel,
    Timings, TranscribeOutput,
};

const K_MS: usize = (ROAR_SAMPLE_RATE / 1000) as usize;

fn tone(ms: usize) -> Vec<i16> {
    (0..ms * K_MS)
        .map(|i| {
            (32767.0 * 0.3 * (2.0 * std::f64::consts::PI * 440.0 * (i as f64) / 16000.0).sin())
                as i16
        })
        .collect()
}

fn quiet(ms: usize) -> Vec<i16> {
    (0..ms * K_MS)
        .map(|i| if i % 2 != 0 { 3 } else { -3 })
        .collect()
}

unsafe fn read_cstr(p: *const std::ffi::c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

struct FakeModel {
    backend: BackendKind,
    replies: Arc<Mutex<Vec<RoarResult<TranscribeOutput>>>>,
    calls: Arc<Mutex<Vec<(usize, Option<String>, Option<String>)>>>,
}

impl SpeechModel for FakeModel {
    fn arch_name(&self) -> &str {
        "fake-whisper"
    }

    fn backend(&self) -> BackendKind {
        self.backend
    }

    fn decoder_backend(&self) -> BackendKind {
        self.backend
    }

    fn capabilities(&self) -> ModelCapabilities {
        ModelCapabilities {
            supports_vocabulary: false,
            supports_prompt: true,
            supports_lang_detect: true,
            is_whisper: true,
        }
    }

    fn transcribe(&mut self, pcm: &[f32], opts: &mut RunOptions<'_>) -> RoarResult<TranscribeOutput> {
        if opts.cancel.is_cancelled() {
            return Err(RoarError::new(DetailCode::Cancelled, "cancelled"));
        }
        self.calls.lock().unwrap().push((
            pcm.len(),
            opts.prompt.map(str::to_string),
            opts.language.map(str::to_string),
        ));
        let mut q = self.replies.lock().unwrap();
        if q.is_empty() {
            Ok(TranscribeOutput {
                text: String::new(),
                language: None,
                token_ids: Vec::new(),
                timings: Timings::default(),
                detail: DetailCode::Ok,
            })
        } else {
            q.remove(0)
        }
    }
}

fn make_fake_engine(
    backend: BackendKind,
    replies: Vec<RoarResult<TranscribeOutput>>,
) -> (*mut roar::RoarEngine, Arc<Mutex<Vec<(usize, Option<String>, Option<String>)>>>) {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let model = FakeModel {
        backend,
        replies: Arc::new(Mutex::new(replies)),
        calls: Arc::clone(&calls),
    };
    (engine_from_model(Box::new(model)), calls)
}

#[test]
fn capi_params_sized_init_and_invalid_args() {
    unsafe {
        // Short buffer (< sizeof(size_t)) is zeroed safely and rejected by create.
        let mut tiny = [0xAAu8; 4];
        roar_live_params_init_sized(tiny.as_mut_ptr() as *mut RoarLiveParams, tiny.len());
        assert_eq!(tiny, [0, 0, 0, 0]);

        let mut p = RoarLiveParams::default();
        roar_live_params_init_sized(&mut p, size_of::<RoarLiveParams>());
        assert_eq!(p.struct_size, size_of::<RoarLiveParams>());
        assert_eq!(p.first_ms, 800);
        assert_eq!(p.interval_ms, 0);
        assert_eq!(p.min_ms, 2000);
        assert_eq!(p.max_ms, 20000);
        assert_eq!(p.pause_ms, 700);
        assert_eq!(p.strict, 0);
        assert!(p.hints.is_null());
        assert!(p.language.is_null());

        p.max_ms = 30001;
        assert!(roar_live_create(&p).is_null());

        roar_live_params_init_sized(&mut p, size_of::<RoarLiveParams>());
        p.first_ms = 0;
        assert!(roar_live_create(&p).is_null());

        p.struct_size = 1;
        assert!(roar_live_create(&p).is_null());

        // Caller knows only fields before `hints`: bogus pointer must NOT be read.
        roar_live_params_init_sized(&mut p, size_of::<RoarLiveParams>());
        p.struct_size = offset_of!(RoarLiveParams, hints);
        p.hints = ptr::dangling::<std::ffi::c_char>();
        let live = roar_live_create(&p);
        assert!(!live.is_null());

        let one = 1i16;
        assert_eq!(
            roar_live_feed(ptr::null_mut(), &one, 1, ptr::null_mut()),
            ROAR_ERR_INVALID_ARG
        );
        assert_eq!(
            roar_live_feed(live, ptr::null(), 1, ptr::null_mut()),
            ROAR_ERR_INVALID_ARG
        );
        assert_eq!(
            roar_live_feed(live, ptr::null(), 0, ptr::null_mut()),
            ROAR_OK
        );
        assert_eq!(
            roar_live_feed_float(live, ptr::null(), 1, ptr::null_mut()),
            ROAR_ERR_INVALID_ARG
        );
        assert_eq!(
            roar_live_feed_float(live, ptr::null(), 0, ptr::null_mut()),
            ROAR_OK
        );

        let bad_size = RoarLiveFed {
            struct_size: 1,
            ..Default::default()
        };
        let mut bad_fed = bad_size;
        assert_eq!(roar_live_feed(live, &one, 1, &mut bad_fed), ROAR_ERR_INVALID_ARG);

        let x = CString::new("x").unwrap();
        assert_eq!(
            roar_live_accept(live, x.as_ptr(), ptr::null(), 1.0, ROAR_BACKEND_CPU),
            ROAR_ERR_INVALID_ARG
        );

        let mut f = 0.0f32;
        assert_eq!(roar_live_audio(live, &mut f, 1), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_live_next(live, ptr::null_mut()), 0);

        let mut bad_job = RoarLiveJob {
            struct_size: 1,
            ..Default::default()
        };
        assert_eq!(roar_live_next(live, &mut bad_job), 0);

        let mut bad_update = RoarLiveUpdate {
            struct_size: 1,
            ..Default::default()
        };
        assert_eq!(roar_live_text(live, &mut bad_update), ROAR_ERR_INVALID_ARG);

        let mut fin = RoarFinish {
            struct_size: size_of::<RoarFinish>(),
            ..Default::default()
        };
        assert_eq!(roar_live_finish(live, ptr::null(), &mut fin), ROAR_OK);
        assert_eq!(fin.kind, ROAR_FINISH_SILENT);
        assert_eq!(roar_live_finish(live, ptr::null(), ptr::null_mut()), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_live_feed(live, &one, 1, ptr::null_mut()), ROAR_ERR_INVALID_ARG);

        roar_live_free(live);
        roar_live_free(ptr::null_mut());
    }
}

#[test]
fn capi_next_audio_accept_text_roundtrip() {
    unsafe {
        let hints = CString::new("Roar").unwrap();
        let mut p = RoarLiveParams::default();
        roar_live_params_init_sized(&mut p, size_of::<RoarLiveParams>());
        p.hints = hints.as_ptr();
        let live = roar_live_create(&p);
        assert!(!live.is_null());

        let speech = tone(2500);
        let pause = quiet(800);
        let mut fed = RoarLiveFed::default();
        roar_live_fed_init(&mut fed);
        assert_eq!(roar_live_feed(live, speech.as_ptr(), speech.len(), &mut fed), ROAR_OK);
        assert_eq!(fed.ready, 1);

        let mut job = RoarLiveJob::default();
        roar_live_job_init(&mut job);
        assert_eq!(roar_live_next(live, &mut job), 1);
        assert_eq!(job.final_phrase, 0);
        assert_eq!(read_cstr(job.hints), "Roar");
        assert!(job.language.is_null());

        let mut audio = vec![0.0f32; job.samples];
        assert_eq!(roar_live_audio(live, audio.as_mut_ptr(), audio.len() - 1), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_live_audio(live, audio.as_mut_ptr(), audio.len()), ROAR_OK);

        let guess = CString::new("Hello there.").unwrap();
        assert_eq!(
            roar_live_accept(live, guess.as_ptr(), ptr::null(), 100.0, ROAR_BACKEND_HEXAGON),
            ROAR_OK
        );

        let mut u = RoarLiveUpdate::default();
        roar_live_update_init(&mut u);
        assert_eq!(roar_live_text(live, &mut u), ROAR_OK);
        assert_eq!(read_cstr(u.committed), "");
        assert_eq!(read_cstr(u.partial), "Hello there");
        assert_eq!(u.changed, 1);
        assert_eq!(u.done, 0);

        // Pause locks phrase.
        assert_eq!(roar_live_feed(live, pause.as_ptr(), pause.len(), &mut fed), ROAR_OK);
        roar_live_job_init(&mut job);
        assert_eq!(roar_live_next(live, &mut job), 1);
        assert_eq!(job.final_phrase, 1);

        let phrase = CString::new("Hello there friend.").unwrap();
        let lang = CString::new("en").unwrap();
        assert_eq!(
            roar_live_accept(live, phrase.as_ptr(), lang.as_ptr(), 100.0, ROAR_BACKEND_HEXAGON),
            ROAR_OK
        );

        let mut fin = RoarFinish {
            struct_size: size_of::<RoarFinish>(),
            ..Default::default()
        };
        let new_hints = CString::new("Madrid").unwrap();
        assert_eq!(roar_live_finish(live, new_hints.as_ptr(), &mut fin), ROAR_OK);
        assert_eq!(fin.kind, ROAR_FINISH_STREAMED);
        assert_eq!(roar_live_next(live, &mut job), 0);

        roar_live_update_init(&mut u);
        assert_eq!(roar_live_text(live, &mut u), ROAR_OK);
        assert_eq!(read_cstr(u.committed), "Hello there friend.");
        assert_eq!(read_cstr(u.partial), "");
        assert_eq!(read_cstr(u.language), "en");
        assert_eq!(u.done, 1);

        roar_live_free(live);
    }
}

#[test]
fn capi_step_runs_engine_and_handles_failures_and_cancel() {
    unsafe {
        let hints = CString::new("Roar").unwrap();
        let mut p = RoarLiveParams::default();
        roar_live_params_init_sized(&mut p, size_of::<RoarLiveParams>());
        p.hints = hints.as_ptr();
        let live = roar_live_create(&p);
        assert!(!live.is_null());

        let (engine, calls) = make_fake_engine(
            BackendKind::Hexagon,
            vec![
                // Guess 1: ok
                Ok(TranscribeOutput {
                    text: "Hello world.".into(),
                    language: Some("pt".into()), // guess must not lock language
                    token_ids: Vec::new(),
                    timings: Timings::default(),
                    detail: DetailCode::Ok,
                }),
                // Final phrase 1 (attempt 1): failure -> stays due and returns error
                Err(RoarError::new(DetailCode::Failed, "boom")),
                // Final phrase 1 (attempt 2): ok
                Ok(TranscribeOutput {
                    text: "Hello world.".into(),
                    language: Some("en".into()),
                    token_ids: Vec::new(),
                    timings: Timings::default(),
                    detail: DetailCode::Ok,
                }),
            ],
        );

        let mut u = RoarLiveUpdate::default();
        roar_live_update_init(&mut u);

        // Null checks.
        assert_eq!(
            roar_live_step(ptr::null_mut(), engine, ptr::null_mut(), 0, &mut u),
            ROAR_ERR_INVALID_ARG
        );
        assert_eq!(
            roar_live_step(live, ptr::null_mut(), ptr::null_mut(), 0, &mut u),
            ROAR_ERR_INVALID_ARG
        );
        assert_eq!(
            roar_live_step(live, engine, ptr::null_mut(), 0, ptr::null_mut()),
            ROAR_ERR_INVALID_ARG
        );

        // Nothing due yet.
        assert_eq!(roar_live_step(live, engine, ptr::null_mut(), 0, &mut u), ROAR_OK);
        assert_eq!(u.ran, 0);
        assert_eq!(u.done, 0);

        // Feed speech -> guess runs.
        let speech = tone(2500);
        let pause = quiet(800);
        assert_eq!(roar_live_feed(live, speech.as_ptr(), speech.len(), ptr::null_mut()), ROAR_OK);
        roar_live_update_init(&mut u);
        assert_eq!(roar_live_step(live, engine, ptr::null_mut(), 1, &mut u), ROAR_OK);
        assert_eq!(u.ran, 1);
        assert_eq!(read_cstr(u.partial), "Hello world");
        assert_eq!(read_cstr(u.committed), "");
        assert!(u.language.is_null());

        // Feed pause -> final phrase cut. First try cancelled -> returns ROAR_ERR_CANCELLED and phrase stays due.
        assert_eq!(roar_live_feed(live, pause.as_ptr(), pause.len(), ptr::null_mut()), ROAR_OK);
        let canceller = roar_canceller_create();
        roar_cancel(canceller, 42);
        roar_live_update_init(&mut u);
        assert_eq!(roar_live_step(live, engine, canceller, 42, &mut u), ROAR_ERR_CANCELLED);
        assert_eq!(u.ran, 1);
        assert_eq!(read_cstr(u.committed), "");
        roar_canceller_free(canceller);

        // Second try fails -> returns ROAR_ERR_FAILED and phrase stays due.
        roar_live_update_init(&mut u);
        assert_eq!(roar_live_step(live, engine, ptr::null_mut(), 0, &mut u), ROAR_ERR_FAILED);
        assert_eq!(u.ran, 1);
        assert_eq!(read_cstr(u.committed), "");

        // Third try succeeds and locks phrase + language.
        roar_live_update_init(&mut u);
        assert_eq!(roar_live_step(live, engine, ptr::null_mut(), 0, &mut u), ROAR_OK);
        assert_eq!(u.ran, 1);
        assert_eq!(read_cstr(u.committed), "Hello world");
        assert_eq!(read_cstr(u.partial), "");
        assert_eq!(read_cstr(u.language), "en");

        // Finish -> step completes with done=1 and final period.
        assert_eq!(roar_live_finish(live, ptr::null(), ptr::null_mut()), ROAR_OK);
        roar_live_update_init(&mut u);
        assert_eq!(roar_live_step(live, engine, ptr::null_mut(), 0, &mut u), ROAR_OK);
        assert_eq!(u.ran, 0);
        assert_eq!(u.done, 1);
        assert_eq!(read_cstr(u.committed), "Hello world.");
        assert_eq!(read_cstr(u.partial), "");

        // Verify Whisper prompt formatting passed through roar_transcribe.
        let recorded = calls.lock().unwrap();
        assert_eq!(recorded.len(), 3);
        assert_eq!(recorded[0].1.as_deref(), Some("Roar."));
        assert_eq!(recorded[0].2, None);

        roar_engine_free(engine);
        roar_live_free(live);
    }
}
