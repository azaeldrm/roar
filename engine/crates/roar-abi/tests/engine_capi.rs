use std::collections::VecDeque;
use std::ffi::{c_char, c_void, CStr, CString};
use std::mem::{offset_of, size_of};
use std::ptr;
use std::sync::{Arc, Mutex};

use roar::engine::*;
use roar::log::roar_log_set;
use roar::*;
use roar_core::{
    BackendKind, DetailCode, ModelCapabilities, RoarError, RoarResult, RunOptions, SpeechModel,
    Timings, TranscribeOutput,
};

fn cstr(ptr: *const c_char) -> &'static str {
    assert!(!ptr.is_null());
    unsafe { CStr::from_ptr(ptr).to_str().unwrap() }
}

#[derive(Clone, Default)]
struct RecordedCall {
    language: Option<String>,
    prompt: Option<String>,
    vocab: Vec<String>,
}

struct Plan {
    result: RoarResult<TranscribeOutput>,
    before_cancel_check: Option<Box<dyn FnOnce() + Send>>,
    after_run: Option<Box<dyn FnOnce() + Send>>,
}

impl Plan {
    fn ok(text: &str, lang: Option<&str>, mel: f64, enc: f64, dec: f64) -> Self {
        Self {
            result: Ok(TranscribeOutput {
                text: text.to_string(),
                language: lang.map(String::from),
                detail: DetailCode::Ok,
                timings: Timings {
                    mel_ms: mel,
                    encode_ms: enc,
                    decode_ms: dec,
                    total_ms: 0.0,
                },
                token_ids: Vec::new(),
            }),
            before_cancel_check: None,
            after_run: None,
        }
    }

    fn ok_detail(detail: DetailCode, text: &str, lang: Option<&str>) -> Self {
        Self {
            result: Ok(TranscribeOutput {
                text: text.to_string(),
                language: lang.map(String::from),
                detail,
                timings: Timings {
                    mel_ms: 1.0,
                    encode_ms: 2.0,
                    decode_ms: 3.0,
                    total_ms: 0.0,
                },
                token_ids: Vec::new(),
            }),
            before_cancel_check: None,
            after_run: None,
        }
    }

    fn err(detail: DetailCode) -> Self {
        Self {
            result: Err(RoarError::new(detail, "mock")),
            before_cancel_check: None,
            after_run: None,
        }
    }
}

struct FakeModel {
    caps: ModelCapabilities,
    plans: Arc<Mutex<VecDeque<Plan>>>,
    calls: Arc<Mutex<Vec<RecordedCall>>>,
}

impl SpeechModel for FakeModel {
    fn arch_name(&self) -> &str {
        if self.caps.is_whisper {
            "whisper"
        } else {
            "cohere_v2"
        }
    }

    fn backend(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn decoder_backend(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn capabilities(&self) -> ModelCapabilities {
        self.caps
    }

    fn transcribe(
        &mut self,
        _samples: &[f32],
        opts: &mut RunOptions<'_>,
    ) -> RoarResult<TranscribeOutput> {
        self.calls.lock().unwrap().push(RecordedCall {
            language: opts.language.map(String::from),
            prompt: opts.prompt.map(String::from),
            vocab: opts.vocabulary.to_vec(),
        });
        let plan = self
            .plans
            .lock()
            .unwrap()
            .pop_front()
            .expect("no fake plan queued");
        if let Some(h) = plan.before_cancel_check {
            h();
        }
        let out = if opts.cancel.is_cancelled() {
            Err(RoarError::cancelled())
        } else {
            plan.result
        };
        if let Some(h) = plan.after_run {
            h();
        }
        out
    }
}

fn make_fake_engine(
    vocab: bool,
    is_whisper: bool,
) -> (
    *mut RoarEngine,
    Arc<Mutex<VecDeque<Plan>>>,
    Arc<Mutex<Vec<RecordedCall>>>,
) {
    let plans = Arc::new(Mutex::new(VecDeque::new()));
    let calls = Arc::new(Mutex::new(Vec::new()));
    let model = FakeModel {
        caps: ModelCapabilities {
            supports_vocabulary: vocab,
            supports_prompt: !vocab || is_whisper,
            supports_lang_detect: true,
            is_whisper,
        },
        plans: plans.clone(),
        calls: calls.clone(),
    };
    (engine_from_model(Box::new(model)), plans, calls)
}

fn make_speech(samples: usize) -> Vec<f32> {
    (0..samples)
        .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin())
        .collect()
}

static LOG_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn null_and_struct_size_and_backend_validation() {
    let _log_guard = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        roar_engine_params_init(ptr::null_mut());
        roar_engine_params_init_sized(ptr::null_mut(), size_of::<RoarEngineParams>());
        roar_run_params_init(ptr::null_mut());
        roar_engine_free(ptr::null_mut());
        roar_canceller_free(ptr::null_mut());
        roar_cancel(ptr::null_mut(), 1);
        roar_result_free(ptr::null_mut());
        assert_eq!(roar_engine_backend(ptr::null()), ROAR_BACKEND_CPU);
        assert_eq!(roar_engine_decoder_backend(ptr::null()), ROAR_BACKEND_CPU);
        assert!(roar_result_text(ptr::null()).is_null());
        assert!(roar_result_language(ptr::null()).is_null());
        assert!(roar_result_detail(ptr::null()).is_null());
        assert_eq!(roar_result_timings(ptr::null()), RoarTimings::default());

        let mut eng: *mut RoarEngine = ptr::null_mut();
        let mut detail: *const c_char = ptr::null();
        assert_eq!(roar_engine_load(ptr::null(), &mut eng, &mut detail), ROAR_ERR_INVALID_ARG);
        assert!(eng.is_null());
        assert_eq!(cstr(detail), "invalid argument");

        let mut p = RoarEngineParams::default();
        roar_engine_params_init_sized(&mut p, size_of::<RoarEngineParams>());
        assert_eq!(p.struct_size, size_of::<RoarEngineParams>());
        let model_path = CString::new("/tmp/nonexistent-roar-test.gguf").unwrap();
        p.model_path = model_path.as_ptr();
        assert_eq!(roar_engine_load(&p, ptr::null_mut(), &mut detail), ROAR_ERR_INVALID_ARG);

        p.struct_size = 0;
        assert_eq!(roar_engine_load(&p, &mut eng, &mut detail), ROAR_ERR_INVALID_ARG);
        p.struct_size = size_of::<usize>() - 1;
        assert_eq!(roar_engine_load(&p, &mut eng, &mut detail), ROAR_ERR_INVALID_ARG);
        p.struct_size = size_of::<usize>();
        assert_eq!(roar_engine_load(&p, &mut eng, &mut detail), ROAR_ERR_INVALID_ARG);

        // v0.1.0 canary check on roar_engine_params_init.
        #[repr(C)]
        struct V010EngineParams {
            struct_size: usize,
            model_path: *const c_char,
            backend: i32,
            threads: i32,
            decoder_backend: i32,
            dsp_lib_dir: *const c_char,
        }
        #[repr(C)]
        struct V010WithCanary {
            params: V010EngineParams,
            canary: [u8; 32],
        }
        let mut legacy = V010WithCanary {
            params: std::mem::zeroed(),
            canary: [0xCC; 32],
        };
        roar_engine_params_init(&mut legacy.params as *mut V010EngineParams as *mut RoarEngineParams);
        assert_eq!(legacy.params.struct_size, size_of::<V010EngineParams>());
        assert_eq!(legacy.params.backend, ROAR_BACKEND_CPU);
        assert_eq!(legacy.params.threads, 4);
        assert_eq!(legacy.params.decoder_backend, ROAR_BACKEND_CPU);
        assert!(legacy.canary.iter().all(|&b| b == 0xCC));

        // OpenCL is permanently removed; disabled backends return ROAR_ERR_BACKEND.
        roar_engine_params_init_sized(&mut p, size_of::<RoarEngineParams>());
        p.model_path = model_path.as_ptr();
        p.backend = ROAR_BACKEND_OPENCL;
        assert_eq!(roar_engine_load(&p, &mut eng, &mut detail), ROAR_ERR_BACKEND);
        assert!(eng.is_null());
        assert_eq!(cstr(detail), "backend error");

        #[cfg(not(feature = "hexagon"))]
        {
            p.backend = ROAR_BACKEND_HEXAGON;
            assert_eq!(roar_engine_load(&p, &mut eng, &mut detail), ROAR_ERR_BACKEND);
            assert!(eng.is_null());
            assert_eq!(cstr(detail), "backend error");
        }

        #[cfg(not(feature = "vulkan"))]
        for b in [ROAR_BACKEND_GPU, ROAR_BACKEND_VULKAN] {
            p.backend = b;
            assert_eq!(roar_engine_load(&p, &mut eng, &mut detail), ROAR_ERR_BACKEND);
            assert!(eng.is_null());
            assert_eq!(cstr(detail), "backend error");
        }

        #[cfg(feature = "vulkan")]
        for b in [ROAR_BACKEND_GPU, ROAR_BACKEND_VULKAN] {
            p.backend = b;
            let st = roar_engine_load(&p, &mut eng, &mut detail);
            assert!(eng.is_null());
            assert!(
                st == ROAR_ERR_LOAD || st == ROAR_ERR_BACKEND,
                "expected ROAR_ERR_LOAD or ROAR_ERR_BACKEND for missing file, got {st}"
            );
        }

        // Invalid backend and decoder_backend values rejected.
        for bad in [-1, 6, 99] {
            p.backend = bad;
            p.decoder_backend = ROAR_BACKEND_CPU;
            assert_eq!(roar_engine_load(&p, &mut eng, &mut detail), ROAR_ERR_INVALID_ARG);
            assert_eq!(cstr(detail), "invalid argument");
        }
        p.backend = ROAR_BACKEND_CPU;
        for bad_dec in [-1, 6, 99] {
            p.decoder_backend = bad_dec;
            assert_eq!(roar_engine_load(&p, &mut eng, &mut detail), ROAR_ERR_INVALID_ARG);
            assert_eq!(cstr(detail), "invalid argument");
        }

        // Missing model file returns ROAR_ERR_LOAD with detail "file not found".
        p.backend = ROAR_BACKEND_CPU;
        p.decoder_backend = ROAR_BACKEND_CPU;
        assert_eq!(roar_engine_load(&p, &mut eng, &mut detail), ROAR_ERR_LOAD);
        assert_eq!(cstr(detail), "file not found");

        // Partial roar_run_params must never read past struct_size.
        let (fake_eng, plans, calls) = make_fake_engine(false, true);
        let hints = CString::new("Roar").unwrap();
        let partial_rp = RoarRunParams {
            struct_size: offset_of!(RoarRunParams, language),
            hints: hints.as_ptr(),
            language: ptr::dangling::<c_char>(),
            canceller: ptr::dangling_mut::<RoarCanceller>(),
            job: 999,
        };
        let buf = [0.1f32, 0.2, 0.3, 0.4];
        plans.lock().unwrap().push_back(Plan::ok("ok", Some("en"), 1.0, 2.0, 3.0));
        let mut res: *mut RoarResultHandle = ptr::null_mut();
        assert_eq!(roar_transcribe(fake_eng, buf.as_ptr(), 4, &partial_rp, &mut res), ROAR_OK);
        assert_eq!(cstr(roar_result_text(res)), "ok");
        {
            let recorded = calls.lock().unwrap();
            assert_eq!(recorded.len(), 1);
            assert_eq!(recorded[0].prompt.as_deref(), Some("Roar."));
            assert!(recorded[0].language.is_none());
        }
        roar_result_free(res);

        // Bad transcribe arguments.
        assert_eq!(roar_transcribe(ptr::null_mut(), buf.as_ptr(), 4, ptr::null(), &mut res), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_transcribe(fake_eng, ptr::null(), 4, ptr::null(), &mut res), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_transcribe(fake_eng, buf.as_ptr(), 0, ptr::null(), &mut res), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_transcribe(fake_eng, buf.as_ptr(), 4, ptr::null(), ptr::null_mut()), ROAR_ERR_INVALID_ARG);
        let zero_rp = RoarRunParams {
            struct_size: 0,
            ..Default::default()
        };
        assert_eq!(roar_transcribe(fake_eng, buf.as_ptr(), 4, &zero_rp, &mut res), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_transcribe_long(fake_eng, buf.as_ptr(), 4, 0, &zero_rp, &mut res), ROAR_ERR_INVALID_ARG);
        roar_engine_free(fake_eng);
    }
}

#[test]
fn prompt_vs_vocabulary_and_privacy_of_logs() {
    let _log_guard = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe extern "C" fn collect(_lvl: i32, line: *const c_char, user: *mut c_void) {
        let v = unsafe { &mut *(user as *mut Vec<String>) };
        v.push(unsafe { CStr::from_ptr(line).to_string_lossy().into_owned() });
    }

    let mut logs: Vec<String> = Vec::new();
    let audio = [0.0f32; 160];
    unsafe {
        roar_log_set(Some(collect), &mut logs as *mut Vec<String> as *mut c_void);

        let hints = CString::new("Alice, Bob, Roar").unwrap();
        let mut rp = RoarRunParams::default();
        roar_run_params_init(&mut rp);
        rp.hints = hints.as_ptr();

        // Whisper-style model uses prompt even when supports_vocabulary is true.
        let (eng, plans, calls) = make_fake_engine(true, true);
        plans.lock().unwrap().push_back(Plan::ok("SECRET_SPOKEN_WORDS", Some("en"), 1.5, 10.0, 20.0));
        let mut res = ptr::null_mut();
        assert_eq!(roar_transcribe(eng, audio.as_ptr(), audio.len(), &rp, &mut res), ROAR_OK);
        assert_eq!(cstr(roar_result_text(res)), "SECRET_SPOKEN_WORDS");
        assert_eq!(cstr(roar_result_language(res)), "en");
        assert_eq!(cstr(roar_result_detail(res)), "ok");
        let tm = roar_result_timings(res);
        assert!((tm.mel_ms - 1.5).abs() < 1e-6);
        assert!((tm.encode_ms - 10.0).abs() < 1e-6);
        assert!((tm.decode_ms - 20.0).abs() < 1e-6);
        assert!(tm.total_ms >= 0.0);
        {
            let recorded = calls.lock().unwrap();
            assert_eq!(recorded.len(), 1);
            assert_eq!(recorded[0].prompt.as_deref(), Some("Alice, Bob, Roar."));
            assert!(recorded[0].vocab.is_empty());
        }
        roar_result_free(res);

        // Prompt punctuation preservation & whitespace-only hints dropped.
        calls.lock().unwrap().clear();
        plans.lock().unwrap().push_back(Plan::ok("ok1", Some("en"), 0.0, 0.0, 0.0));
        plans.lock().unwrap().push_back(Plan::ok("ok2", Some("en"), 0.0, 0.0, 0.0));
        plans.lock().unwrap().push_back(Plan::ok("ok3", Some("en"), 0.0, 0.0, 0.0));
        for h in ["Already ended.", "Question?  ", "   \t  "] {
            let hc = CString::new(h).unwrap();
            rp.hints = hc.as_ptr();
            assert_eq!(roar_transcribe(eng, audio.as_ptr(), audio.len(), &rp, &mut res), ROAR_OK);
            roar_result_free(res);
        }
        {
            let recorded = calls.lock().unwrap();
            assert_eq!(recorded[0].prompt.as_deref(), Some("Already ended."));
            assert_eq!(recorded[1].prompt.as_deref(), Some("Question?"));
            assert!(recorded[2].prompt.is_none());
        }
        roar_engine_free(eng);

        // Cohere-style model splits hints into vocabulary terms.
        rp.hints = hints.as_ptr();
        let (eng2, plans2, calls2) = make_fake_engine(true, false);
        plans2.lock().unwrap().push_back(Plan::ok("MORE_SECRET_WORDS", None, 2.0, 5.0, 8.0));
        assert_eq!(roar_transcribe(eng2, audio.as_ptr(), audio.len(), &rp, &mut res), ROAR_OK);
        assert!(roar_result_language(res).is_null());
        {
            let recorded = calls2.lock().unwrap();
            assert!(recorded[0].prompt.is_none());
            assert_eq!(recorded[0].vocab, vec!["Alice", "Bob", "Roar"]);
        }
        roar_result_free(res);
        roar_engine_free(eng2);

        roar_log_set(None, ptr::null_mut());
    }

    assert!(!logs.is_empty());
    let mut saw_prompt_bytes = false;
    let mut saw_vocab_terms = false;
    for l in &logs {
        assert!(!l.contains("SECRET_SPOKEN_WORDS"));
        assert!(!l.contains("MORE_SECRET_WORDS"));
        if l.contains("prompt_bytes=17") {
            saw_prompt_bytes = true;
        }
        if l.contains("vocab_terms=3") {
            saw_vocab_terms = true;
        }
    }
    assert!(saw_prompt_bytes);
    assert!(saw_vocab_terms);
}

#[test]
fn hint_and_language_retries_truncated_repetition_and_cancellation() {
    let audio = [0.0f32; 160];
    unsafe {
        let (eng, plans, calls) = make_fake_engine(false, true);
        let mut res = ptr::null_mut();

        // Hints refused, then language refused.
        let bad_h = CString::new("<|bad|>").unwrap();
        let bad_l = CString::new("zz").unwrap();
        let mut rp = RoarRunParams::default();
        roar_run_params_init(&mut rp);
        rp.hints = bad_h.as_ptr();
        rp.language = bad_l.as_ptr();
        plans.lock().unwrap().push_back(Plan::err(DetailCode::InvalidArg));
        plans.lock().unwrap().push_back(Plan::err(DetailCode::UnsupportedLanguage));
        plans.lock().unwrap().push_back(Plan::ok("recovered both", Some("fr"), 1.0, 2.0, 3.0));
        assert_eq!(roar_transcribe(eng, audio.as_ptr(), audio.len(), &rp, &mut res), ROAR_OK);
        assert_eq!(cstr(roar_result_text(res)), "recovered both");
        assert_eq!(cstr(roar_result_language(res)), "fr");
        {
            let recorded = calls.lock().unwrap();
            assert_eq!(recorded.len(), 3);
            assert!(recorded[0].prompt.is_some() && recorded[0].language.is_some());
            assert!(recorded[1].prompt.is_none() && recorded[1].language.is_some());
            assert!(recorded[2].prompt.is_none() && recorded[2].language.is_none());
        }
        roar_result_free(res);

        // Truncated & repetition outputs return ROAR_OK with text and detail preserved.
        plans.lock().unwrap().push_back(Plan::ok_detail(DetailCode::OutputTruncated, "partial", Some("en")));
        assert_eq!(roar_transcribe(eng, audio.as_ptr(), audio.len(), ptr::null(), &mut res), ROAR_OK);
        assert_eq!(cstr(roar_result_text(res)), "partial");
        assert!(cstr(roar_result_detail(res)).contains("output truncated"));
        roar_result_free(res);

        plans.lock().unwrap().push_back(Plan::ok_detail(DetailCode::OutputRepetition, "trimmed", Some("de")));
        assert_eq!(roar_transcribe(eng, audio.as_ptr(), audio.len(), ptr::null(), &mut res), ROAR_OK);
        assert_eq!(cstr(roar_result_text(res)), "trimmed");
        assert!(cstr(roar_result_detail(res)).contains("output repetition"));
        roar_result_free(res);

        // Cancel before, other job, during, and between pieces of roar_transcribe_long.
        let canceller = roar_canceller_create();
        roar_cancel(canceller, 42);
        roar_run_params_init(&mut rp);
        rp.canceller = canceller;
        rp.job = 42;
        calls.lock().unwrap().clear();
        assert_eq!(roar_transcribe(eng, audio.as_ptr(), audio.len(), &rp, &mut res), ROAR_ERR_CANCELLED);
        assert!(roar_result_text(res).is_null());
        assert_eq!(cstr(roar_result_detail(res)), "aborted by callback");
        assert_eq!(calls.lock().unwrap().len(), 0);
        roar_result_free(res);

        // Other job runs normally.
        rp.job = 43;
        plans.lock().unwrap().push_back(Plan::ok("alive", Some("en"), 1.0, 1.0, 1.0));
        assert_eq!(roar_transcribe(eng, audio.as_ptr(), audio.len(), &rp, &mut res), ROAR_OK);
        assert_eq!(cstr(roar_result_text(res)), "alive");
        roar_result_free(res);

        // Cancel during transcribe.
        rp.job = 44;
        let c_addr_during = canceller as usize;
        plans.lock().unwrap().push_back(Plan {
            result: Ok(TranscribeOutput {
                text: "should be aborted".to_string(),
                language: Some("en".to_string()),
                detail: DetailCode::Ok,
                timings: Timings::default(),
                token_ids: Vec::new(),
            }),
            before_cancel_check: Some(Box::new(move || {
                roar_cancel(c_addr_during as *mut RoarCanceller, 44);
            })),
            after_run: None,
        });
        assert_eq!(roar_transcribe(eng, audio.as_ptr(), audio.len(), &rp, &mut res), ROAR_ERR_CANCELLED);
        assert!(roar_result_text(res).is_null());
        assert_eq!(cstr(roar_result_detail(res)), "aborted by callback");
        roar_result_free(res);

        // Long recording: cancel between pieces.
        let mut long_audio = make_speech(45 * 16000);
        for s in &mut long_audio[20 * 16000..20 * 16000 + 9600] {
            *s = 0.0;
        }
        let c_addr = canceller as usize;
        rp.job = 55;
        calls.lock().unwrap().clear();
        plans.lock().unwrap().push_back(Plan {
            result: Ok(TranscribeOutput {
                text: "First piece.".to_string(),
                language: Some("en".to_string()),
                detail: DetailCode::Ok,
                timings: Timings {
                    mel_ms: 2.0,
                    encode_ms: 5.0,
                    decode_ms: 8.0,
                    total_ms: 0.0,
                },
                token_ids: Vec::new(),
            }),
            before_cancel_check: None,
            after_run: Some(Box::new(move || {
                roar_cancel(c_addr as *mut RoarCanceller, 55);
            })),
        });
        assert_eq!(
            roar_transcribe_long(eng, long_audio.as_ptr(), long_audio.len(), 0, &rp, &mut res),
            ROAR_ERR_CANCELLED
        );
        assert!(roar_result_text(res).is_null());
        assert_eq!(cstr(roar_result_detail(res)), "aborted by callback");
        assert_eq!(calls.lock().unwrap().len(), 1);
        assert!((roar_result_timings(res).encode_ms - 5.0).abs() < 1e-6);
        roar_result_free(res);

        // Long recording: language carried & overlap merged.
        let continuous = make_speech(45 * 16000);
        let hints = CString::new("Roar").unwrap();
        roar_run_params_init(&mut rp);
        rp.hints = hints.as_ptr();
        calls.lock().unwrap().clear();
        plans.lock().unwrap().push_back(Plan::ok("Hello world from the first", Some("en"), 1.0, 10.0, 20.0));
        plans.lock().unwrap().push_back(Plan::ok("from the first half to the end.", Some("fr"), 2.0, 15.0, 25.0));
        assert_eq!(
            roar_transcribe_long(eng, continuous.as_ptr(), continuous.len(), 0, &rp, &mut res),
            ROAR_OK
        );
        {
            let recorded = calls.lock().unwrap();
            assert_eq!(recorded.len(), 2);
            assert!(recorded[0].language.is_none());
            assert_eq!(recorded[1].language.as_deref(), Some("en"));
            assert_eq!(recorded[0].prompt.as_deref(), Some("Roar."));
            assert_eq!(recorded[1].prompt.as_deref(), Some("Roar."));
        }
        assert_eq!(cstr(roar_result_language(res)), "en");
        assert_eq!(cstr(roar_result_text(res)), "Hello world from the first half to the end.");
        let tm = roar_result_timings(res);
        assert!((tm.mel_ms - 3.0).abs() < 1e-6);
        assert!((tm.encode_ms - 25.0).abs() < 1e-6);
        assert!((tm.decode_ms - 45.0).abs() < 1e-6);
        roar_result_free(res);

        roar_canceller_free(canceller);
        roar_engine_free(eng);
    }
}

#[test]
fn result_language_is_the_one_used_and_reverse_retry_order() {
    let audio = [0.0f32; 160];
    unsafe {
        let (eng, plans, calls) = make_fake_engine(false, true);
        let lang_es = CString::new("es").unwrap();
        let mut rp = RoarRunParams::default();
        roar_run_params_init(&mut rp);
        rp.language = lang_es.as_ptr();
        let mut res = ptr::null_mut();

        // Passed and used when model detects nothing.
        plans.lock().unwrap().push_back(Plan::ok("hola", None, 1.0, 2.0, 3.0));
        assert_eq!(roar_transcribe(eng, audio.as_ptr(), audio.len(), &rp, &mut res), ROAR_OK);
        assert_eq!(cstr(roar_result_language(res)), "es");
        roar_result_free(res);

        // Refused and nothing detected -> language is NULL.
        plans.lock().unwrap().push_back(Plan::err(DetailCode::UnsupportedLanguage));
        plans.lock().unwrap().push_back(Plan::ok("hello", None, 1.0, 2.0, 3.0));
        assert_eq!(roar_transcribe(eng, audio.as_ptr(), audio.len(), &rp, &mut res), ROAR_OK);
        assert!(roar_result_language(res).is_null());
        roar_result_free(res);

        // Reverse refusal order: UnsupportedLanguage first, then InvalidArg.
        let bad_h = CString::new("<|bad|>").unwrap();
        let bad_l = CString::new("zz").unwrap();
        rp.hints = bad_h.as_ptr();
        rp.language = bad_l.as_ptr();
        calls.lock().unwrap().clear();
        plans.lock().unwrap().push_back(Plan::err(DetailCode::UnsupportedLanguage));
        plans.lock().unwrap().push_back(Plan::err(DetailCode::InvalidArg));
        plans.lock().unwrap().push_back(Plan::ok("ok", Some("fr"), 1.0, 2.0, 3.0));
        assert_eq!(roar_transcribe(eng, audio.as_ptr(), audio.len(), &rp, &mut res), ROAR_OK);
        {
            let recorded = calls.lock().unwrap();
            assert_eq!(recorded.len(), 3);
            assert!(recorded[1].prompt.is_some() && recorded[1].language.is_none());
            assert!(recorded[2].prompt.is_none() && recorded[2].language.is_none());
        }
        roar_result_free(res);

        // Only one hint retry when retry still fails with InvalidArg.
        rp.language = ptr::null();
        calls.lock().unwrap().clear();
        plans.lock().unwrap().push_back(Plan::err(DetailCode::InvalidArg));
        plans.lock().unwrap().push_back(Plan::err(DetailCode::InvalidArg));
        assert_eq!(roar_transcribe(eng, audio.as_ptr(), audio.len(), &rp, &mut res), ROAR_ERR_INVALID_ARG);
        assert!(roar_result_text(res).is_null());
        assert_eq!(cstr(roar_result_detail(res)), "invalid argument");
        assert_eq!(calls.lock().unwrap().len(), 2);
        roar_result_free(res);

        roar_engine_free(eng);
    }
}
