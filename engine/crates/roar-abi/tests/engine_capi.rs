use std::collections::VecDeque;
use std::ffi::{c_char, c_void, CStr, CString};
use std::mem::{offset_of, size_of};
use std::path::Path;
use std::ptr;
use std::sync::{Arc, Mutex};

use roar::catalog::roar_model_info_init;
use roar::engine::*;
use roar::log::roar_log_set;
use roar::*;
use roar_core::{
    BackendKind, DetailCode, ModelCapabilities, RoarError, RoarResult as CoreResult, Route,
    RunOptions, SpeechModel, Timings, TranscribeOutput,
};

fn cstr(ptr: *const c_char) -> &'static str {
    assert!(!ptr.is_null());
    unsafe { CStr::from_ptr(ptr).to_str().unwrap() }
}

fn cstr_opt(ptr: *const c_char) -> Option<&'static str> {
    if ptr.is_null() {
        None
    } else {
        Some(unsafe { CStr::from_ptr(ptr).to_str().unwrap() })
    }
}

#[derive(Clone, Default)]
struct RecordedCall {
    language: Option<String>,
    prompt: Option<String>,
    vocab: Vec<String>,
}

struct Plan {
    result: CoreResult<TranscribeOutput>,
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
    ) -> CoreResult<TranscribeOutput> {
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

struct FakeFactory {
    caps: ModelCapabilities,
    plans: Arc<Mutex<VecDeque<Plan>>>,
    calls: Arc<Mutex<Vec<RecordedCall>>>,
}

impl ModelFactory for FakeFactory {
    fn load(&self, route: Route, _threads: usize) -> CoreResult<Box<dyn SpeechModel>> {
        if route != Route::Cpu {
            return Err(RoarError::not_supported("cpu only in fake factory"));
        }
        Ok(Box::new(FakeModel {
            caps: self.caps,
            plans: self.plans.clone(),
            calls: self.calls.clone(),
        }))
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
    let factory = Arc::new(FakeFactory {
        caps: ModelCapabilities {
            supports_vocabulary: vocab,
            supports_prompt: !vocab || is_whisper,
            supports_lang_detect: true,
            is_whisper,
        },
        plans: plans.clone(),
        calls: calls.clone(),
    });
    let eng = engine_load_with_factory(
        factory,
        Path::new("/tmp/custom-fake-model.gguf"),
        Route::Cpu,
        2,
        250,
        -1,
        None,
    )
    .expect("load fake engine");
    (Box::into_raw(eng), plans, calls)
}

fn make_speech(samples: usize) -> Vec<f32> {
    (0..samples)
        .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin())
        .collect()
}

static LOG_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn null_struct_size_verify_and_model_info() {
    let _log_guard = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe {
        roar_options_init(ptr::null_mut(), size_of::<RoarOptions>());
        roar_transcribe_params_init(ptr::null_mut(), size_of::<RoarTranscribeParams>());
        roar_result_init(ptr::null_mut(), size_of::<RoarResult>());
        roar_result_free(ptr::null_mut());
        roar_unload(ptr::null_mut());
        roar_cancel(ptr::null_mut(), 1);
        assert_eq!(roar_active_route(ptr::null()), ROAR_ROUTE_CPU);
        assert_eq!(roar_is_hardware_yielded(ptr::null()), 0);
        assert_eq!(roar_is_supported(ROAR_ROUTE_CPU, ptr::null()), 1);
        assert_eq!(roar_is_supported(ROAR_ROUTE_AUTO, ptr::null()), 1);

        let mut eng: *mut RoarEngine = ptr::null_mut();
        assert_eq!(roar_load(ptr::null(), &mut eng), ROAR_ERR_INVALID_USE);
        assert!(eng.is_null());
        assert!(!cstr(roar_last_error()).is_empty());

        let mut opts = RoarOptions::default();
        roar_options_init(&mut opts, size_of::<RoarOptions>());
        assert_eq!(opts.struct_size, size_of::<RoarOptions>());
        assert_eq!(opts.route, ROAR_ROUTE_AUTO);
        assert_eq!(opts.threads, 0);
        assert_eq!(opts.low_priority, 1);
        assert_eq!(opts.npu_wait_ms, 250);
        assert_eq!(opts.strict, -1);
        assert_eq!(opts.disable_vulkan, 0);

        let missing = CString::new("/tmp/nonexistent-roar-test-contract.gguf").unwrap();
        opts.model_path = missing.as_ptr();
        assert_eq!(roar_load(&opts, ptr::null_mut()), ROAR_ERR_INVALID_USE);

        // Missing file fails verification and load with ROAR_ERR_MODEL_INVALID.
        assert_eq!(roar_verify_model(ptr::null()), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_verify_model(missing.as_ptr()), ROAR_ERR_MODEL_INVALID);
        assert_eq!(roar_load(&opts, &mut eng), ROAR_ERR_MODEL_INVALID);
        assert!(eng.is_null());

        // Invalid route / npu_wait_ms / strict rejected.
        opts.route = 99;
        assert_eq!(roar_load(&opts, &mut eng), ROAR_ERR_INVALID_USE);
        opts.route = ROAR_ROUTE_CPU;
        opts.npu_wait_ms = -1;
        assert_eq!(roar_load(&opts, &mut eng), ROAR_ERR_INVALID_USE);
        opts.npu_wait_ms = 250;
        opts.strict = 2;
        assert_eq!(roar_load(&opts, &mut eng), ROAR_ERR_INVALID_USE);

        // Struct size checks.
        opts.struct_size = 0;
        opts.strict = -1;
        assert_eq!(roar_load(&opts, &mut eng), ROAR_ERR_INVALID_USE);

        // Non-catalog model info uses file stem as id/name and empty license.
        let (fake_eng, plans, calls) = make_fake_engine(false, true);
        let mut info = RoarModelInfo::default();
        roar_model_info_init(&mut info, size_of::<RoarModelInfo>());
        assert_eq!(roar_get_model_info(fake_eng, &mut info), ROAR_OK);
        assert_eq!(cstr(info.id), "custom-fake-model");
        assert_eq!(cstr(info.name), "custom-fake-model");
        assert_eq!(cstr(info.family), "whisper");
        assert_eq!(cstr(info.license), "");

        // Partial roar_transcribe_params must never read past struct_size.
        let buf = [0.1f32, 0.2, 0.3, 0.4];
        let partial_tp = RoarTranscribeParams {
            struct_size: offset_of!(RoarTranscribeParams, hints),
            samples: buf.as_ptr(),
            sample_count: buf.len(),
            job: 0,
            listener: None,
            listener_user: ptr::null_mut(),
            hints: ptr::dangling::<c_char>(),
            language: ptr::dangling::<c_char>(),
            strict: 99,
        };
        let mut res = RoarResult::default();
        roar_result_init(&mut res, size_of::<RoarResult>());
        plans.lock().unwrap().push_back(Plan::ok("ok", Some("en"), 1.0, 2.0, 3.0));
        assert_eq!(roar_transcribe(fake_eng, &partial_tp, &mut res), ROAR_OK);
        assert_eq!(cstr(res.text), "ok");
        assert_eq!(res.route, ROAR_ROUTE_CPU);
        assert_eq!(cstr(res.route_detail), "CPU");
        assert_eq!(res.first_output_ms, res.total_ms);
        assert_eq!(calls.lock().unwrap().len(), 1);
        roar_result_free(&mut res);

        // Empty and NaN audio return ROAR_ERR_INPUT.
        let mut tp = RoarTranscribeParams::default();
        roar_transcribe_params_init(&mut tp, size_of::<RoarTranscribeParams>());
        tp.samples = buf.as_ptr();
        tp.sample_count = 0;
        roar_result_init(&mut res, size_of::<RoarResult>());
        assert_eq!(roar_transcribe(fake_eng, &tp, &mut res), ROAR_ERR_INPUT);

        let nan_buf = [0.1f32, f32::NAN, 0.3];
        tp.samples = nan_buf.as_ptr();
        tp.sample_count = nan_buf.len();
        assert_eq!(roar_transcribe(fake_eng, &tp, &mut res), ROAR_ERR_INPUT);

        // Bad pointer / struct_size.
        assert_eq!(roar_transcribe(ptr::null_mut(), &tp, &mut res), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_transcribe(fake_eng, ptr::null(), &mut res), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_transcribe(fake_eng, &tp, ptr::null_mut()), ROAR_ERR_INVALID_USE);

        roar_unload(fake_eng);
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
        let mut tp = RoarTranscribeParams::default();
        roar_transcribe_params_init(&mut tp, size_of::<RoarTranscribeParams>());
        tp.samples = audio.as_ptr();
        tp.sample_count = audio.len();
        tp.hints = hints.as_ptr();

        let (eng, plans, calls) = make_fake_engine(true, true);
        plans.lock().unwrap().push_back(Plan::ok("SECRET_SPOKEN_WORDS", Some("en"), 1.5, 10.0, 20.0));
        let mut res = RoarResult::default();
        roar_result_init(&mut res, size_of::<RoarResult>());
        assert_eq!(roar_transcribe(eng, &tp, &mut res), ROAR_OK);
        assert_eq!(cstr(res.text), "SECRET_SPOKEN_WORDS");
        assert_eq!(cstr(res.language), "en");
        assert!((res.mel_ms - 1.5).abs() < 1e-6);
        assert!((res.encode_ms - 10.0).abs() < 1e-6);
        assert!((res.decode_ms - 20.0).abs() < 1e-6);
        assert!(res.total_ms >= 0.0);
        assert_eq!(res.first_output_ms, res.total_ms);
        assert_eq!(calls.lock().unwrap()[0].prompt.as_deref(), Some("Alice, Bob, Roar."));
        roar_result_free(&mut res);
        roar_unload(eng);

        // Cohere-style model splits hints into vocabulary terms.
        let (eng2, plans2, calls2) = make_fake_engine(true, false);
        plans2.lock().unwrap().push_back(Plan::ok("MORE_SECRET_WORDS", None, 2.0, 5.0, 8.0));
        roar_result_init(&mut res, size_of::<RoarResult>());
        assert_eq!(roar_transcribe(eng2, &tp, &mut res), ROAR_OK);
        assert_eq!(cstr_opt(res.language), None);
        {
            let recorded = calls2.lock().unwrap();
            assert!(recorded[0].prompt.is_none());
            assert_eq!(recorded[0].vocab, vec!["Alice", "Bob", "Roar"]);
        }
        roar_result_free(&mut res);
        roar_unload(eng2);

        roar_log_set(None, ptr::null_mut());
    }

    assert!(!logs.is_empty());
    for l in &logs {
        assert!(!l.contains("SECRET_SPOKEN_WORDS"));
        assert!(!l.contains("MORE_SECRET_WORDS"));
    }
}

#[test]
fn hint_language_retries_listener_stop_and_cancellation() {
    let audio = [0.0f32; 160];
    unsafe {
        let (eng, plans, calls) = make_fake_engine(false, true);
        let mut res = RoarResult::default();
        let mut tp = RoarTranscribeParams::default();

        // Hints refused, then language refused.
        let bad_h = CString::new("<|bad|>").unwrap();
        let bad_l = CString::new("zz").unwrap();
        roar_transcribe_params_init(&mut tp, size_of::<RoarTranscribeParams>());
        tp.samples = audio.as_ptr();
        tp.sample_count = audio.len();
        tp.hints = bad_h.as_ptr();
        tp.language = bad_l.as_ptr();
        plans.lock().unwrap().push_back(Plan::err(DetailCode::InvalidUse));
        plans.lock().unwrap().push_back(Plan::err(DetailCode::UnsupportedLanguage));
        plans.lock().unwrap().push_back(Plan::ok("recovered both", Some("fr"), 1.0, 2.0, 3.0));
        roar_result_init(&mut res, size_of::<RoarResult>());
        assert_eq!(roar_transcribe(eng, &tp, &mut res), ROAR_OK);
        assert_eq!(cstr(res.text), "recovered both");
        assert_eq!(cstr(res.language), "fr");
        {
            let recorded = calls.lock().unwrap();
            assert_eq!(recorded.len(), 3);
            assert!(recorded[0].prompt.is_some() && recorded[0].language.is_some());
            assert!(recorded[1].prompt.is_none() && recorded[1].language.is_some());
            assert!(recorded[2].prompt.is_none() && recorded[2].language.is_none());
        }
        roar_result_free(&mut res);

        // Truncated output returns ROAR_OK with text preserved.
        roar_transcribe_params_init(&mut tp, size_of::<RoarTranscribeParams>());
        tp.samples = audio.as_ptr();
        tp.sample_count = audio.len();
        plans.lock().unwrap().push_back(Plan::ok_detail(DetailCode::OutputTruncated, "partial", Some("en")));
        roar_result_init(&mut res, size_of::<RoarResult>());
        assert_eq!(roar_transcribe(eng, &tp, &mut res), ROAR_OK);
        assert_eq!(cstr(res.text), "partial");
        roar_result_free(&mut res);

        // Listener returning 0 produces normal ROAR_OK with stopped=1.
        unsafe extern "C" fn stop_cb(
            _committed: *const c_char,
            _partial: *const c_char,
            user: *mut c_void,
        ) -> i32 {
            let calls = unsafe { &mut *(user as *mut usize) };
            *calls += 1;
            0
        }
        let mut cb_calls = 0usize;
        tp.listener = Some(stop_cb);
        tp.listener_user = &mut cb_calls as *mut usize as *mut c_void;
        let long_audio = make_speech(45 * 16000);
        tp.samples = long_audio.as_ptr();
        tp.sample_count = long_audio.len();
        plans.lock().unwrap().push_back(Plan::ok("First piece.", Some("en"), 1.0, 2.0, 3.0));
        plans.lock().unwrap().push_back(Plan::ok("Second piece.", Some("en"), 1.0, 2.0, 3.0));
        roar_result_init(&mut res, size_of::<RoarResult>());
        assert_eq!(roar_transcribe(eng, &tp, &mut res), ROAR_OK);
        assert_eq!(res.stopped, 1);
        assert_eq!(cb_calls, 1);
        assert_eq!(cstr(res.text), "First piece.");
        roar_result_free(&mut res);
        plans.lock().unwrap().clear();

        // Pre-cancelled job returns ROAR_ERR_CANCELLED.
        tp.listener = None;
        tp.samples = audio.as_ptr();
        tp.sample_count = audio.len();
        tp.job = 42;
        roar_cancel(eng, 42);
        calls.lock().unwrap().clear();
        roar_result_init(&mut res, size_of::<RoarResult>());
        assert_eq!(roar_transcribe(eng, &tp, &mut res), ROAR_ERR_CANCELLED);
        assert_eq!(calls.lock().unwrap().len(), 0);
        roar_result_free(&mut res);

        // Other job runs normally.
        tp.job = 43;
        plans.lock().unwrap().push_back(Plan::ok("alive", Some("en"), 1.0, 1.0, 1.0));
        roar_result_init(&mut res, size_of::<RoarResult>());
        assert_eq!(roar_transcribe(eng, &tp, &mut res), ROAR_OK);
        assert_eq!(cstr(res.text), "alive");
        roar_result_free(&mut res);

        // Cancel during transcribe.
        tp.job = 44;
        let eng_addr = eng as usize;
        plans.lock().unwrap().push_back(Plan {
            result: Ok(TranscribeOutput {
                text: "should be aborted".to_string(),
                language: Some("en".to_string()),
                detail: DetailCode::Ok,
                timings: Timings::default(),
                token_ids: Vec::new(),
            }),
            before_cancel_check: Some(Box::new(move || {
                roar_cancel(eng_addr as *mut RoarEngine, 44);
            })),
            after_run: None,
        });
        roar_result_init(&mut res, size_of::<RoarResult>());
        assert_eq!(roar_transcribe(eng, &tp, &mut res), ROAR_ERR_CANCELLED);
        roar_result_free(&mut res);

        // Long recording: language carried & overlap merged.
        let continuous = make_speech(45 * 16000);
        let hints = CString::new("Roar").unwrap();
        roar_transcribe_params_init(&mut tp, size_of::<RoarTranscribeParams>());
        tp.samples = continuous.as_ptr();
        tp.sample_count = continuous.len();
        tp.hints = hints.as_ptr();
        calls.lock().unwrap().clear();
        plans.lock().unwrap().push_back(Plan::ok("Hello world from the first", Some("en"), 1.0, 10.0, 20.0));
        plans.lock().unwrap().push_back(Plan::ok("from the first half to the end.", Some("fr"), 2.0, 15.0, 25.0));
        roar_result_init(&mut res, size_of::<RoarResult>());
        assert_eq!(roar_transcribe(eng, &tp, &mut res), ROAR_OK);
        {
            let recorded = calls.lock().unwrap();
            assert_eq!(recorded.len(), 2);
            assert!(recorded[0].language.is_none());
            assert_eq!(recorded[1].language.as_deref(), Some("en"));
        }
        assert_eq!(cstr(res.language), "en");
        assert_eq!(cstr(res.text), "Hello world from the first half to the end.");
        assert!((res.mel_ms - 3.0).abs() < 1e-6);
        assert!((res.encode_ms - 25.0).abs() < 1e-6);
        assert!((res.decode_ms - 45.0).abs() < 1e-6);
        roar_result_free(&mut res);

        roar_unload(eng);
    }
}

#[test]
fn multi_piece_emits_piece_info_logs_without_spoken_words() {
    use roar::types::ROAR_LOG_INFO;

    let _log_guard = LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe extern "C" fn collect(lvl: i32, line: *const c_char, user: *mut c_void) {
        let v = unsafe { &mut *(user as *mut Vec<(i32, String)>) };
        v.push((lvl, unsafe { CStr::from_ptr(line).to_string_lossy().into_owned() }));
    }

    let mut logs: Vec<(i32, String)> = Vec::new();
    let continuous = make_speech(45 * 16000);
    unsafe {
        roar_log_set(Some(collect), &mut logs as *mut Vec<(i32, String)> as *mut c_void);

        let (eng, plans, calls) = make_fake_engine(true, true);
        plans.lock().unwrap().push_back(Plan::ok(
            "TOP_SECRET_PIECE_ONE",
            Some("en"),
            1.2,
            10.3,
            20.4,
        ));
        plans.lock().unwrap().push_back(Plan::ok(
            "TOP_SECRET_PIECE_TWO",
            Some("en"),
            2.1,
            15.5,
            25.6,
        ));

        let mut tp = RoarTranscribeParams::default();
        roar_transcribe_params_init(&mut tp, size_of::<RoarTranscribeParams>());
        tp.samples = continuous.as_ptr();
        tp.sample_count = continuous.len();
        let mut res = RoarResult::default();
        roar_result_init(&mut res, size_of::<RoarResult>());
        assert_eq!(roar_transcribe(eng, &tp, &mut res), ROAR_OK);
        assert_eq!(calls.lock().unwrap().len(), 2);
        roar_result_free(&mut res);
        roar_unload(eng);

        // Also confirm roar_core::log forwards through the C log sink wired by roar_log_set.
        roar_core::log::warn("vulkan_device_lost -> cpu_fallback: model=whisper reason=fence_timeout");

        roar_log_set(None, ptr::null_mut());
    }

    assert!(logs.iter().any(|(lvl, msg)| {
        *lvl == ROAR_LOG_INFO
            && msg.starts_with("engine load:")
            && msg.contains("threads=")
            && msg.contains("cpu_simd=")
            && msg.contains("model=")
            && msg.contains("family=")
    }));
    assert!(logs.iter().any(|(lvl, msg)| {
        *lvl == ROAR_LOG_INFO && msg.starts_with("transcribe:") && msg.contains("threads=")
    }));
    assert!(logs.iter().any(|(lvl, msg)| {
        *lvl == ROAR_LOG_INFO
            && msg.starts_with("piece=1/2 route=")
            && msg.contains("mel_ms=1.2")
            && msg.contains("enc_ms=10.3")
            && msg.contains("dec_ms=20.4")
    }));
    assert!(logs.iter().any(|(lvl, msg)| {
        *lvl == ROAR_LOG_INFO
            && msg.starts_with("piece=2/2 route=")
            && msg.contains("mel_ms=2.1")
            && msg.contains("enc_ms=15.5")
            && msg.contains("dec_ms=25.6")
    }));
    assert!(logs.iter().any(|(lvl, msg)| {
        *lvl == roar::types::ROAR_LOG_WARN
            && msg.contains("vulkan_device_lost -> cpu_fallback: model=whisper reason=fence_timeout")
    }));
    for (_, msg) in &logs {
        assert!(!msg.contains("TOP_SECRET_PIECE_ONE"));
        assert!(!msg.contains("TOP_SECRET_PIECE_TWO"));
    }
}

#[test]
fn sysfs_cpu_topology_probe_priority_and_fallback() {
    use roar::engine::{default_threads_from, probe_cpu_topology_from};
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let base = std::env::temp_dir().join(format!("roar_sysfs_test_{}_{}", std::process::id(), nonce));
    let _ = fs::remove_dir_all(&base);

    let write_metric = |root: &Path, rel: &str, vals: &[i64]| {
        for (i, &v) in vals.iter().enumerate() {
            let p = root.join(format!("cpu{i}")).join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, format!("{v}\n")).unwrap();
        }
    };

    // 1. cpuinfo_max_freq takes top priority (Snapdragon 8 Gen 3: 2 little + 5 mid + 1 prime -> 6).
    let d1 = base.join("case1");
    let freqs = [2265600, 2265600, 2956800, 2956800, 3148800, 3148800, 3148800, 3398400];
    let caps = [256, 256, 512, 512, 512, 512, 512, 1024];
    write_metric(&d1, "cpufreq/cpuinfo_max_freq", &freqs);
    write_metric(&d1, "cpu_capacity", &caps);
    let (m1, src1) = probe_cpu_topology_from(&d1, 8);
    assert_eq!(src1, "cpuinfo_max_freq");
    assert_eq!(m1, freqs);
    assert_eq!(default_threads_from(&d1, 8), (6, "cpuinfo_max_freq"));

    // 2. Partial/denied cpuinfo_max_freq falls back cleanly to scaling_max_freq without mixing.
    let d2 = base.join("case2");
    write_metric(&d2, "cpufreq/cpuinfo_max_freq", &freqs[..4]); // incomplete!
    let scaling = [1800000, 1800000, 2400000, 2400000, 2400000, 2400000, 2400000, 3000000];
    write_metric(&d2, "cpufreq/scaling_max_freq", &scaling);
    write_metric(&d2, "cpu_capacity", &caps);
    let (m2, src2) = probe_cpu_topology_from(&d2, 8);
    assert_eq!(src2, "scaling_max_freq");
    assert_eq!(m2, scaling);
    assert_eq!(default_threads_from(&d2, 8), (6, "scaling_max_freq"));

    // 3. Both cpufreq files unavailable -> falls back to world-readable cpu_capacity -> 6 threads.
    let d3 = base.join("case3");
    write_metric(&d3, "cpu_capacity", &caps);
    let (m3, src3) = probe_cpu_topology_from(&d3, 8);
    assert_eq!(src3, "cpu_capacity");
    assert_eq!(m3, caps);
    assert_eq!(default_threads_from(&d3, 8), (6, "cpu_capacity"));

    // 4. Zero/invalid value in cpu_capacity rejects that source -> falls back cleanly.
    let d4 = base.join("case4");
    let bad_caps = [0, 256, 512, 512, 512, 512, 512, 1024];
    write_metric(&d4, "cpu_capacity", &bad_caps);
    assert_eq!(probe_cpu_topology_from(&d4, 8), (Vec::new(), "none"));
    assert_eq!(default_threads_from(&d4, 8), (6, "fallback"));

    // 5. All sysfs sources absent -> fallback clamps available cores to 2..=6.
    let d5 = base.join("case5_missing");
    assert_eq!(probe_cpu_topology_from(&d5, 8), (Vec::new(), "none"));
    assert_eq!(default_threads_from(&d5, 8), (6, "fallback"));
    assert_eq!(default_threads_from(&d5, 4), (4, "fallback"));

    // 6. Active SIMD tier is one of the known non-empty identifiers.
    let simd = roar_cpu::active_simd_name();
    assert!(matches!(simd, "i8mm" | "dotprod" | "neon" | "avx2" | "scalar"));

    let _ = fs::remove_dir_all(&base);
}
