//! Draft 6 Section 8 checklist tests (a)–(k) driven through the C ABI + simulated NPU.

use std::collections::VecDeque;
use std::ffi::{c_char, c_void, CStr};
use std::mem::size_of;
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use roar::engine::{
    engine_load_with_factory, engine_load_with_factory_and_cooldown,
    engine_load_with_factory_full, roar_cancel,
    roar_active_route, roar_hardware_listener_set, roar_is_hardware_yielded, roar_load,
    roar_options_init, roar_resume, roar_result_free, roar_result_init, roar_transcribe,
    roar_transcribe_params_init, roar_unload, roar_verify_model, roar_yield, ModelFactory,
    RoarEngine,
};
use roar::log::{log_info, log_warn, roar_log_set};
use roar::*;
use roar_core::{
    BackendKind, DetailCode, ModelCapabilities, RoarError, RoarResult as CoreResult, Route,
    RunOptions, SpeechModel, Timings, TranscribeOutput,
};

static LOG_TEST_LOCK: Mutex<()> = Mutex::new(());

#[derive(Debug, Clone, PartialEq)]
struct CapturedEvent {
    event_type: i32,
    route: i32,
    reason: i32,
    job: i64,
    waited_ms: f64,
}

#[derive(Default)]
struct EventRecorder {
    events: Mutex<Vec<CapturedEvent>>,
    delay_ms: AtomicUsize,
    panic_on_event: AtomicBool,
    after_unload_flag: AtomicBool,
    fired_after_unload: AtomicBool,
}

impl EventRecorder {
    fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn install(self: &Arc<Self>, engine: *mut RoarEngine) {
        let ptr = Arc::as_ptr(self) as *mut c_void;
        unsafe {
            roar_hardware_listener_set(engine, Some(event_trampoline), ptr);
        }
    }

    fn snapshot(&self) -> Vec<CapturedEvent> {
        self.events.lock().unwrap().clone()
    }

    fn wait_for(&self, pred: impl Fn(&[CapturedEvent]) -> bool, timeout: Duration) -> Vec<CapturedEvent> {
        let deadline = Instant::now() + timeout;
        loop {
            let snap = self.snapshot();
            if pred(&snap) || Instant::now() >= deadline {
                return snap;
            }
            thread::sleep(Duration::from_millis(5));
        }
    }
}

unsafe extern "C" fn event_trampoline(ev: *const RoarHardwareEvent, user: *mut c_void) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let rec = unsafe { &*(user as *const EventRecorder) };
        if rec.after_unload_flag.load(Ordering::Acquire) {
            rec.fired_after_unload.store(true, Ordering::Release);
        }
        let delay = rec.delay_ms.load(Ordering::Acquire);
        if delay > 0 {
            thread::sleep(Duration::from_millis(delay as u64));
        }
        let e = unsafe { &*ev };
        rec.events.lock().unwrap().push(CapturedEvent {
            event_type: e.event_type,
            route: e.route,
            reason: e.reason,
            job: e.job,
            waited_ms: e.waited_ms,
        });
        if rec.panic_on_event.load(Ordering::Acquire) {
            panic!("simulated throwing hardware listener");
        }
    }));
}

#[derive(Debug, Clone)]
enum TakeOutcome {
    Ready,
    PartialNoHmx,
    PartialLowVtcm,
    AllFreeBusy,
    HmxLockFailed,
    PowerVoteFailed,
    HardwareFailed,
    Hung(Duration),
}

struct SimNpuState {
    outcomes: Mutex<VecDeque<TakeOutcome>>,
    active_holds: AtomicUsize,
    peak_holds: AtomicUsize,
    released_partial: AtomicUsize,
    npu_loads: AtomicUsize,
    gpu_loads: AtomicUsize,
    cpu_loads: AtomicUsize,
    npu_runs: AtomicUsize,
    gpu_runs: AtomicUsize,
    cpu_runs: AtomicUsize,
    piece_delay_ms: AtomicUsize,
    busy_at_load: AtomicBool,
    npu_unavailable: AtomicBool,
    gpu_unavailable: AtomicBool,
    watchdog: Duration,
    piece_started_tx: Mutex<Option<mpsc::Sender<()>>>,
    piece_gate_rx: Mutex<Option<mpsc::Receiver<()>>>,
    piece_texts: Mutex<VecDeque<String>>,
    /// If true, keep only one model alive in memory at a time (verifies drop-before-load).
    live_models: AtomicUsize,
    peak_live_models: AtomicUsize,
    npu_free_probe: AtomicBool,
    probe_calls: AtomicUsize,
    gpu_piece_delays: Mutex<VecDeque<Duration>>,
    load_delay_ms: AtomicUsize,
    gpu_piece_encode_ms: AtomicUsize,
}

impl SimNpuState {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            outcomes: Mutex::new(VecDeque::new()),
            active_holds: AtomicUsize::new(0),
            peak_holds: AtomicUsize::new(0),
            released_partial: AtomicUsize::new(0),
            npu_loads: AtomicUsize::new(0),
            gpu_loads: AtomicUsize::new(0),
            cpu_loads: AtomicUsize::new(0),
            npu_runs: AtomicUsize::new(0),
            gpu_runs: AtomicUsize::new(0),
            cpu_runs: AtomicUsize::new(0),
            piece_delay_ms: AtomicUsize::new(0),
            busy_at_load: AtomicBool::new(false),
            npu_unavailable: AtomicBool::new(false),
            gpu_unavailable: AtomicBool::new(false),
            watchdog: Duration::from_millis(80),
            piece_started_tx: Mutex::new(None),
            piece_gate_rx: Mutex::new(None),
            piece_texts: Mutex::new(VecDeque::new()),
            live_models: AtomicUsize::new(0),
            peak_live_models: AtomicUsize::new(0),
            npu_free_probe: AtomicBool::new(true),
            probe_calls: AtomicUsize::new(0),
            gpu_piece_delays: Mutex::new(VecDeque::new()),
            load_delay_ms: AtomicUsize::new(0),
            gpu_piece_encode_ms: AtomicUsize::new(4),
        })
    }

    fn push_outcomes(&self, list: impl IntoIterator<Item = TakeOutcome>) {
        self.outcomes.lock().unwrap().extend(list);
    }

    fn pop_outcome(&self) -> TakeOutcome {
        self.outcomes
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or(TakeOutcome::Ready)
    }

    fn next_text(&self, default: &str) -> String {
        self.piece_texts
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| default.to_string())
    }
}

struct SimModel {
    route: Route,
    state: Arc<SimNpuState>,
}

impl Drop for SimModel {
    fn drop(&mut self) {
        self.state.live_models.fetch_sub(1, Ordering::AcqRel);
    }
}

impl SpeechModel for SimModel {
    fn arch_name(&self) -> &str {
        "whisper"
    }

    fn backend(&self) -> BackendKind {
        match self.route {
            Route::Npu => BackendKind::Hexagon,
            Route::Gpu => BackendKind::Vulkan,
            Route::Cpu | Route::Auto => BackendKind::Cpu,
        }
    }

    fn decoder_backend(&self) -> BackendKind {
        self.backend()
    }

    fn memory_bytes(&self) -> u64 {
        128 * 1024 * 1024
    }

    fn capabilities(&self) -> ModelCapabilities {
        ModelCapabilities {
            supports_vocabulary: false,
            supports_prompt: true,
            supports_lang_detect: true,
            is_whisper: true,
        }
    }

    fn transcribe(
        &mut self,
        _samples: &[f32],
        opts: &mut RunOptions<'_>,
    ) -> CoreResult<TranscribeOutput> {
        if let Some(tx) = self.state.piece_started_tx.lock().unwrap().take() {
            let _ = tx.send(());
        }
        if let Some(rx) = self.state.piece_gate_rx.lock().unwrap().take() {
            let _ = rx.recv_timeout(Duration::from_secs(2));
        }

        if self.route == Route::Npu {
            let start = Instant::now();
            let budget = Duration::from_millis(opts.npu_wait_ms as u64);
            let mut waited = false;
            loop {
                if opts.cancel.is_cancelled() {
                    if waited && let Some(ls) = opts.lease_stats.as_deref_mut() {
                        ls.hardware_wait_ms = start.elapsed().as_secs_f64() * 1000.0;
                    }
                    return Err(RoarError::cancelled());
                }
                if opts.is_yield_requested() {
                    if waited && let Some(ls) = opts.lease_stats.as_deref_mut() {
                        ls.hardware_wait_ms = start.elapsed().as_secs_f64() * 1000.0;
                    }
                    return Err(RoarError::npu_busy("yield requested while waiting"));
                }

                let outcome = self.state.pop_outcome();
                match outcome {
                    TakeOutcome::Ready => {
                        let h = self.state.active_holds.fetch_add(1, Ordering::AcqRel) + 1;
                        self.state.peak_holds.fetch_max(h, Ordering::AcqRel);
                        if waited && let Some(ls) = opts.lease_stats.as_deref_mut() {
                            ls.hardware_wait_ms = start.elapsed().as_secs_f64() * 1000.0;
                        }
                        let delay = self.state.piece_delay_ms.load(Ordering::Acquire);
                        if delay > 0 {
                            thread::sleep(Duration::from_millis(delay as u64));
                        }
                        self.state.npu_runs.fetch_add(1, Ordering::AcqRel);
                        self.state.active_holds.fetch_sub(1, Ordering::AcqRel);
                        if opts.cancel.is_cancelled() {
                            return Err(RoarError::cancelled());
                        }
                        return Ok(TranscribeOutput {
                            text: self.state.next_text("npu ok"),
                            language: Some("en".into()),
                            detail: DetailCode::Ok,
                            timings: Timings {
                                mel_ms: 1.0,
                                encode_ms: 5.0,
                                decode_ms: 3.0,
                                total_ms: 9.0,
                            },
                            token_ids: Vec::new(),
                        });
                    }
                    TakeOutcome::HardwareFailed => {
                        if let Some(ls) = opts.lease_stats.as_deref_mut() {
                            ls.hardware_wait_ms = start.elapsed().as_secs_f64() * 1000.0;
                            ls.npu_dropped = true;
                        }
                        return Err(RoarError::hardware_failed("simulated NPU fatal failure"));
                    }
                    TakeOutcome::Hung(dur) => {
                        let (tx, rx) = mpsc::channel();
                        thread::spawn(move || {
                            thread::sleep(dur);
                            let _ = tx.send(());
                        });
                        if rx.recv_timeout(self.state.watchdog).is_err() {
                            if let Some(ls) = opts.lease_stats.as_deref_mut() {
                                ls.hardware_wait_ms = start.elapsed().as_secs_f64() * 1000.0;
                                ls.npu_dropped = true;
                            }
                            return Err(RoarError::timeout("simulated NPU start hung"));
                        }
                    }
                    TakeOutcome::PartialNoHmx
                    | TakeOutcome::PartialLowVtcm
                    | TakeOutcome::AllFreeBusy
                    | TakeOutcome::HmxLockFailed
                    | TakeOutcome::PowerVoteFailed => {
                        // Release partial grant immediately before retrying or reporting BUSY.
                        self.state.released_partial.fetch_add(1, Ordering::AcqRel);
                        if start.elapsed() >= budget {
                            if let Some(ls) = opts.lease_stats.as_deref_mut() {
                                ls.hardware_wait_ms = start.elapsed().as_secs_f64() * 1000.0;
                                match outcome {
                                    TakeOutcome::AllFreeBusy => {
                                        ls.all_tries_free_full_wait = budget > Duration::ZERO;
                                        ls.saw_contention = false;
                                    }
                                    TakeOutcome::PartialLowVtcm => {
                                        ls.all_tries_free_full_wait = false;
                                        ls.saw_contention = true;
                                    }
                                    _ => {}
                                }
                            }
                            return Err(RoarError::npu_busy("simulated NPU busy"));
                        }
                        if !waited {
                            waited = true;
                            if let Some(cb) = opts.on_npu_waiting.as_deref_mut() {
                                cb();
                            }
                        }
                        thread::sleep(Duration::from_millis(10));
                    }
                }
            }
        }

        let delay = self.state.piece_delay_ms.load(Ordering::Acquire);
        if delay > 0 {
            thread::sleep(Duration::from_millis(delay as u64));
        }
        if self.route == Route::Gpu
            && let Some(d) = self.state.gpu_piece_delays.lock().unwrap().pop_front()
        {
            thread::sleep(d);
        }
        if opts.cancel.is_cancelled() {
            return Err(RoarError::cancelled());
        }
        let label = match self.route {
            Route::Gpu => {
                self.state.gpu_runs.fetch_add(1, Ordering::AcqRel);
                "gpu ok"
            }
            _ => {
                self.state.cpu_runs.fetch_add(1, Ordering::AcqRel);
                "cpu ok"
            }
        };
        let enc_ms = self.state.gpu_piece_encode_ms.load(Ordering::Acquire) as f64;
        Ok(TranscribeOutput {
            text: self.state.next_text(label),
            language: Some("en".into()),
            detail: DetailCode::Ok,
            timings: Timings {
                mel_ms: 1.0,
                encode_ms: enc_ms,
                decode_ms: 2.0,
                total_ms: 3.0 + enc_ms,
            },
            token_ids: Vec::new(),
        })
    }
}

struct SimFactory {
    state: Arc<SimNpuState>,
}

impl ModelFactory for SimFactory {
    fn load(&self, route: Route, _threads: usize) -> CoreResult<Box<dyn SpeechModel>> {
        match route {
            Route::Npu => {
                self.state.npu_loads.fetch_add(1, Ordering::AcqRel);
                if self.state.busy_at_load.swap(false, Ordering::AcqRel) {
                    return Err(RoarError::npu_busy("simulated NPU busy at load"));
                }
                if self.state.npu_unavailable.load(Ordering::Acquire) {
                    return Err(RoarError::not_supported("simulated NPU unavailable"));
                }
            }
            Route::Gpu => {
                self.state.gpu_loads.fetch_add(1, Ordering::AcqRel);
                if self.state.gpu_unavailable.load(Ordering::Acquire) {
                    return Err(RoarError::not_supported("simulated GPU unavailable"));
                }
            }
            Route::Cpu => {
                self.state.cpu_loads.fetch_add(1, Ordering::AcqRel);
            }
            Route::Auto => return Err(RoarError::invalid_use("auto passed to factory")),
        }
        let load_delay = self.state.load_delay_ms.load(Ordering::Acquire);
        if load_delay > 0 {
            thread::sleep(Duration::from_millis(load_delay as u64));
        }
        let cur = self.state.live_models.fetch_add(1, Ordering::AcqRel) + 1;
        self.state.peak_live_models.fetch_max(cur, Ordering::AcqRel);
        Ok(Box::new(SimModel {
            route,
            state: Arc::clone(&self.state),
        }))
    }

    fn is_npu_free(&self) -> bool {
        self.state.probe_calls.fetch_add(1, Ordering::AcqRel);
        self.state.npu_free_probe.load(Ordering::Acquire)
    }
}

fn load_sim_engine(
    state: Arc<SimNpuState>,
    route: Route,
    npu_wait_ms: u32,
) -> *mut RoarEngine {
    let eng = engine_load_with_factory(
        Arc::new(SimFactory { state }),
        Path::new("/tmp/sim-whisper.gguf"),
        route,
        2,
        npu_wait_ms,
        -1,
        None,
    )
    .expect("load sim engine");
    Box::into_raw(eng)
}

fn speech(samples: usize) -> Vec<f32> {
    (0..samples)
        .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin())
        .collect()
}

fn run_clip(engine: *mut RoarEngine, pcm: &[f32]) -> (i32, RoarResult) {
    let mut tp = RoarTranscribeParams::default();
    let mut res = RoarResult::default();
    unsafe {
        roar_transcribe_params_init(&mut tp, size_of::<RoarTranscribeParams>());
        roar_result_init(&mut res, size_of::<RoarResult>());
        tp.samples = pcm.as_ptr();
        tp.sample_count = pcm.len();
        let st = roar_transcribe(engine, &tp, &mut res);
        (st, res)
    }
}

fn cstr_owned(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

#[test]
fn checklist_a_partial_grant_without_hmx_releases_and_retries() {
    let state = SimNpuState::new();
    state.push_outcomes([TakeOutcome::PartialNoHmx, TakeOutcome::Ready]);
    let eng = load_sim_engine(state.clone(), Route::Auto, 100);
    let rec = EventRecorder::new();
    rec.install(eng);

    let (st, mut res) = run_clip(eng, &speech(1600));
    assert_eq!(st, ROAR_OK);
    assert_eq!(res.route, ROAR_ROUTE_NPU);
    assert_eq!(res.fell_back, 0);
    assert!(res.hardware_wait_ms > 0.0);
    assert_eq!(state.released_partial.load(Ordering::Acquire), 1);
    let evs = rec.wait_for(|e| !e.is_empty(), Duration::from_millis(200));
    assert_eq!(evs[0].event_type, ROAR_EVENT_WAITING);
    assert_eq!(evs[0].route, ROAR_ROUTE_NPU);
    assert_eq!(evs[0].reason, ROAR_REASON_NPU_BUSY);

    unsafe {
        roar_result_free(&mut res);
        roar_unload(eng);
    }
}

#[test]
fn checklist_b_partial_vtcm_hmx_lock_and_power_vote_release_and_retry() {
    let state = SimNpuState::new();
    state.push_outcomes([
        TakeOutcome::PartialLowVtcm,
        TakeOutcome::HmxLockFailed,
        TakeOutcome::PowerVoteFailed,
        TakeOutcome::Ready,
    ]);
    let eng = load_sim_engine(state.clone(), Route::Auto, 200);
    let (st, mut res) = run_clip(eng, &speech(1600));
    assert_eq!(st, ROAR_OK);
    assert_eq!(res.route, ROAR_ROUTE_NPU);
    assert_eq!(res.fell_back, 0);
    assert_eq!(state.released_partial.load(Ordering::Acquire), 3);
    unsafe {
        roar_result_free(&mut res);
        roar_unload(eng);
    }
}

#[test]
fn checklist_c_busy_shorter_than_wait_emits_waiting_and_succeeds_on_npu() {
    let state = SimNpuState::new();
    state.push_outcomes([
        TakeOutcome::PartialLowVtcm,
        TakeOutcome::PartialLowVtcm,
        TakeOutcome::Ready,
    ]);
    let eng = load_sim_engine(state.clone(), Route::Auto, 200);
    let rec = EventRecorder::new();
    rec.install(eng);

    let (st, mut res) = run_clip(eng, &speech(1600));
    assert_eq!(st, ROAR_OK);
    assert_eq!(res.route, ROAR_ROUTE_NPU);
    assert_eq!(res.fell_back, 0);
    assert!(res.hardware_wait_ms > 0.0);
    let evs = rec.wait_for(|e| !e.is_empty(), Duration::from_millis(200));
    assert_eq!(evs.len(), 1);
    assert_eq!(evs[0].event_type, ROAR_EVENT_WAITING);
    unsafe {
        roar_result_free(&mut res);
        roar_unload(eng);
    }
}

#[test]
fn checklist_d_busy_past_wait_falls_back_then_next_job_returns_to_npu_without_reload() {
    // AUTO: job 1 falls back to GPU, route stays NPU, peak live models == 1 (drop before load);
    // job 2 swaps back and runs on NPU, emitting RETURNED!
    let state = SimNpuState::new();
    state.push_outcomes([
        TakeOutcome::PartialLowVtcm,
        TakeOutcome::PartialLowVtcm,
        TakeOutcome::PartialLowVtcm,
        TakeOutcome::PartialLowVtcm,
    ]);
    let eng = load_sim_engine(state.clone(), Route::Auto, 25);
    let rec = EventRecorder::new();
    rec.install(eng);

    let (st1, mut res1) = run_clip(eng, &speech(1600));
    assert_eq!(st1, ROAR_OK);
    assert_eq!(res1.route, ROAR_ROUTE_GPU);
    assert_eq!(res1.fell_back, 1);
    assert_eq!(res1.fallback_reason, ROAR_REASON_NPU_BUSY);
    assert_eq!(unsafe { roar_active_route(eng) }, ROAR_ROUTE_NPU);
    assert_eq!(state.peak_live_models.load(Ordering::Acquire), 1);

    // Next job finds NPU free and returns automatically without app reloading.
    state.outcomes.lock().unwrap().clear();
    let (st2, mut res2) = run_clip(eng, &speech(1600));
    assert_eq!(st2, ROAR_OK);
    assert_eq!(res2.route, ROAR_ROUTE_NPU);
    assert_eq!(res2.fell_back, 0);
    assert_eq!(unsafe { roar_active_route(eng) }, ROAR_ROUTE_NPU);
    assert_eq!(state.peak_live_models.load(Ordering::Acquire), 1);

    let evs = rec.wait_for(
        |e| e.iter().any(|x| x.event_type == ROAR_EVENT_RETURNED),
        Duration::from_millis(300),
    );
    let types: Vec<i32> = evs.iter().map(|e| e.event_type).collect();
    assert!(types.contains(&ROAR_EVENT_WAITING), "got {types:?}");
    assert!(types.contains(&ROAR_EVENT_FELL_BACK), "got {types:?}");
    assert!(types.contains(&ROAR_EVENT_RETURNED), "got {types:?}");
    let fb = evs.iter().find(|e| e.event_type == ROAR_EVENT_FELL_BACK).unwrap();
    assert_eq!(fb.route, ROAR_ROUTE_GPU);
    assert_eq!(fb.reason, ROAR_REASON_NPU_BUSY);
    let ret = evs.iter().find(|e| e.event_type == ROAR_EVENT_RETURNED).unwrap();
    assert_eq!(ret.route, ROAR_ROUTE_NPU);
    assert_eq!(ret.reason, ROAR_REASON_NONE);
    unsafe {
        roar_result_free(&mut res1);
        roar_result_free(&mut res2);
        roar_unload(eng);
    }

    // Pinned NPU: job 1 fails with ROAR_ERR_NPU_BUSY, job 2 succeeds on NPU.
    let state_p = SimNpuState::new();
    state_p.push_outcomes([
        TakeOutcome::PartialNoHmx,
        TakeOutcome::PartialNoHmx,
        TakeOutcome::PartialNoHmx,
    ]);
    let eng_p = load_sim_engine(state_p.clone(), Route::Npu, 20);
    let (stp1, mut resp1) = run_clip(eng_p, &speech(1600));
    assert_eq!(stp1, ROAR_ERR_NPU_BUSY);
    assert_eq!(unsafe { roar_active_route(eng_p) }, ROAR_ROUTE_NPU);
    state_p.outcomes.lock().unwrap().clear();
    let (stp2, mut resp2) = run_clip(eng_p, &speech(1600));
    assert_eq!(stp2, ROAR_OK);
    assert_eq!(resp2.route, ROAR_ROUTE_NPU);
    unsafe {
        roar_result_free(&mut resp1);
        roar_result_free(&mut resp2);
        roar_unload(eng_p);
    }
}

#[test]
fn checklist_e_hang_over_watchdog_drops_npu_auto_and_pinned() {
    // AUTO: emits NPU_DROPPED with new route GPU, updates roar_active_route, finishes job on GPU.
    let state = SimNpuState::new();
    state.push_outcomes([TakeOutcome::Hung(Duration::from_millis(400))]);
    let eng = load_sim_engine(state.clone(), Route::Auto, 250);
    let rec = EventRecorder::new();
    rec.install(eng);

    let (st, mut res) = run_clip(eng, &speech(1600));
    assert_eq!(st, ROAR_OK);
    assert_eq!(res.route, ROAR_ROUTE_GPU);
    assert_eq!(res.fell_back, 1);
    assert_eq!(res.fallback_reason, ROAR_REASON_NPU_FAILED);
    assert_eq!(unsafe { roar_active_route(eng) }, ROAR_ROUTE_GPU);

    let evs = rec.wait_for(
        |e| e.iter().any(|x| x.event_type == ROAR_EVENT_NPU_DROPPED),
        Duration::from_millis(300),
    );
    let dropped = evs.iter().find(|e| e.event_type == ROAR_EVENT_NPU_DROPPED).unwrap();
    assert_eq!(dropped.route, ROAR_ROUTE_GPU);
    assert_eq!(dropped.reason, ROAR_REASON_NPU_FAILED);
    unsafe {
        roar_result_free(&mut res);
        roar_unload(eng);
    }

    // Pinned NPU: emits NPU_DROPPED with route=NPU, returns TIMEOUT, and subsequent jobs fail with HARDWARE_FAILED.
    let state_p = SimNpuState::new();
    state_p.push_outcomes([TakeOutcome::Hung(Duration::from_millis(400))]);
    let eng_p = load_sim_engine(state_p, Route::Npu, 250);
    let rec_p = EventRecorder::new();
    rec_p.install(eng_p);

    let (stp1, mut resp1) = run_clip(eng_p, &speech(1600));
    assert_eq!(stp1, ROAR_ERR_TIMEOUT);
    assert_eq!(unsafe { roar_active_route(eng_p) }, ROAR_ROUTE_NPU);
    let evs_p = rec_p.wait_for(
        |e| e.iter().any(|x| x.event_type == ROAR_EVENT_NPU_DROPPED),
        Duration::from_millis(300),
    );
    let dp = evs_p.iter().find(|e| e.event_type == ROAR_EVENT_NPU_DROPPED).unwrap();
    assert_eq!(dp.route, ROAR_ROUTE_NPU);
    assert_eq!(dp.reason, ROAR_REASON_NPU_FAILED);

    let (stp2, mut resp2) = run_clip(eng_p, &speech(1600));
    assert_eq!(stp2, ROAR_ERR_HARDWARE_FAILED);
    unsafe {
        roar_result_free(&mut resp1);
        roar_result_free(&mut resp2);
        roar_unload(eng_p);
    }
}

#[test]
fn checklist_f_busy_at_load_succeeds_holds_nothing_and_first_job_uses_npu() {
    // AUTO: factory.load(Npu) genuinely returns NpuBusy -> engine loads fallback model,
    // keeps route == NPU (npu_dropped=false), and job 1 swaps to NPU!
    let state = SimNpuState::new();
    state.busy_at_load.store(true, Ordering::Release);
    let eng = load_sim_engine(state.clone(), Route::Auto, 200);
    assert_eq!(unsafe { roar_active_route(eng) }, ROAR_ROUTE_NPU);
    assert_eq!(state.npu_loads.load(Ordering::Acquire), 1);
    assert_eq!(state.gpu_loads.load(Ordering::Acquire), 1);
    assert_eq!(state.active_holds.load(Ordering::Acquire), 0);
    assert_eq!(state.peak_holds.load(Ordering::Acquire), 0);

    let rec = EventRecorder::new();
    rec.install(eng);
    let (st, mut res) = run_clip(eng, &speech(1600));
    assert_eq!(st, ROAR_OK);
    assert_eq!(res.route, ROAR_ROUTE_NPU);
    assert_eq!(state.npu_loads.load(Ordering::Acquire), 2);
    assert_eq!(state.npu_runs.load(Ordering::Acquire), 1);
    assert_eq!(state.peak_live_models.load(Ordering::Acquire), 1);
    assert_eq!(state.active_holds.load(Ordering::Acquire), 0);
    let evs = rec.wait_for(
        |e| e.iter().any(|x| x.event_type == ROAR_EVENT_RETURNED),
        Duration::from_millis(300),
    );
    assert!(evs.iter().any(|e| e.event_type == ROAR_EVENT_RETURNED));
    unsafe {
        roar_result_free(&mut res);
        roar_unload(eng);
    }

    // Pinned NPU: busy at load returns ROAR_ERR_NPU_BUSY cleanly.
    let state_p = SimNpuState::new();
    state_p.busy_at_load.store(true, Ordering::Release);
    let err = engine_load_with_factory(
        Arc::new(SimFactory { state: state_p }),
        Path::new("/tmp/sim-whisper.gguf"),
        Route::Npu,
        2,
        200,
        -1,
        None,
    )
    .err()
    .expect("pinned NPU busy at load must return error");
    assert_eq!(err.detail, DetailCode::NpuBusy);
}

#[test]
fn checklist_g_yield_idle_midjob_twice_and_inside_listener() {
    // 1. Yield while idle + yield twice (idempotent, single resume, no duplicate YIELDED).
    let state = SimNpuState::new();
    let eng = load_sim_engine(state.clone(), Route::Auto, 200);
    let rec = EventRecorder::new();
    rec.install(eng);

    unsafe {
        assert_eq!(roar_yield(eng, -1), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_yield(eng, 100), ROAR_OK);
        assert_eq!(roar_is_hardware_yielded(eng), 1);
        assert_eq!(roar_yield(eng, 100), ROAR_OK);
        assert_eq!(roar_is_hardware_yielded(eng), 1);
        assert_eq!(roar_resume(eng), ROAR_OK);
        assert_eq!(roar_is_hardware_yielded(eng), 0);
    }
    let evs = rec.wait_for(|e| e.len() >= 2, Duration::from_millis(300));
    assert_eq!(evs.len(), 2);
    assert_eq!(evs[0].event_type, ROAR_EVENT_YIELDED);
    assert_eq!(evs[1].event_type, ROAR_EVENT_RESUMED);

    // 2. Inside job listener: yield(100) -> INVALID_USE; yield(0) -> TIMEOUT then YIELDED after return;
    //    multi-piece job pauses cleanly between pieces and finishes with no lost/repeated words.
    struct ListenerCtx {
        engine: usize,
        call_count: AtomicUsize,
        nonzero_rc: AtomicUsize,
        zero_rc: AtomicUsize,
        paused_tx: Mutex<Option<mpsc::Sender<()>>>,
    }
    unsafe extern "C" fn listener_cb(
        _committed: *const c_char,
        _partial: *const c_char,
        user: *mut c_void,
    ) -> i32 {
        let ctx = unsafe { &*(user as *const ListenerCtx) };
        if ctx.call_count.fetch_add(1, Ordering::AcqRel) == 0 {
            let eng_ptr = ctx.engine as *mut RoarEngine;
            let rc_nz = unsafe { roar_yield(eng_ptr, 100) };
            ctx.nonzero_rc.store(rc_nz as usize, Ordering::Release);
            let rc_z = unsafe { roar_yield(eng_ptr, 0) };
            ctx.zero_rc.store(rc_z as usize, Ordering::Release);
            if let Some(tx) = ctx.paused_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
        }
        1
    }

    let (paused_tx, paused_rx) = mpsc::channel();
    let ctx = Arc::new(ListenerCtx {
        engine: eng as usize,
        call_count: AtomicUsize::new(0),
        nonzero_rc: AtomicUsize::new(999),
        zero_rc: AtomicUsize::new(999),
        paused_tx: Mutex::new(Some(paused_tx)),
    });
    state.piece_texts.lock().unwrap().push_back("first part".into());
    state.piece_texts.lock().unwrap().push_back("second part".into());

    let long_pcm = speech(45 * 16000);
    let eng_addr = eng as usize;
    let ctx_t = Arc::clone(&ctx);
    let job_thread = thread::spawn(move || {
        let mut tp = RoarTranscribeParams::default();
        let mut res = RoarResult::default();
        unsafe {
            roar_transcribe_params_init(&mut tp, size_of::<RoarTranscribeParams>());
            roar_result_init(&mut res, size_of::<RoarResult>());
            tp.samples = long_pcm.as_ptr();
            tp.sample_count = long_pcm.len();
            tp.listener = Some(listener_cb);
            tp.listener_user = Arc::as_ptr(&ctx_t) as *mut c_void;
            let st = roar_transcribe(eng_addr as *mut RoarEngine, &tp, &mut res);
            let text = cstr_owned(res.text);
            roar_result_free(&mut res);
            (st, text)
        }
    });

    paused_rx.recv_timeout(Duration::from_secs(2)).expect("listener reached");
    // Wait until the safe point between piece 1 and piece 2 reports hardware yielded.
    let deadline = Instant::now() + Duration::from_secs(2);
    while unsafe { roar_is_hardware_yielded(eng) } == 0 {
        assert!(Instant::now() < deadline, "engine did not yield between pieces");
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(state.npu_runs.load(Ordering::Acquire), 1);
    assert_eq!(ctx.nonzero_rc.load(Ordering::Acquire), ROAR_ERR_INVALID_USE as usize);
    assert_eq!(ctx.zero_rc.load(Ordering::Acquire), ROAR_ERR_TIMEOUT as usize);

    // Resume and verify piece 2 completes with both parts concatenated.
    assert_eq!(unsafe { roar_resume(eng) }, ROAR_OK);
    let (st, text) = job_thread.join().unwrap();
    assert_eq!(st, ROAR_OK);
    assert_eq!(text, "first part second part");
    assert_eq!(state.npu_runs.load(Ordering::Acquire), 2);
    unsafe {
        roar_unload(eng);
    }

    // 3. External-thread roar_yield(1000) mid-job waits for safe point and returns OK with YIELDED.
    let state3 = SimNpuState::new();
    let (started_tx, started_rx) = mpsc::channel();
    let (gate_tx, gate_rx) = mpsc::channel();
    *state3.piece_started_tx.lock().unwrap() = Some(started_tx);
    *state3.piece_gate_rx.lock().unwrap() = Some(gate_rx);
    let eng3 = load_sim_engine(state3.clone(), Route::Auto, 200);
    let rec3 = EventRecorder::new();
    rec3.install(eng3);
    let eng3_addr = eng3 as usize;
    let pcm3 = speech(1600);
    let job3 = thread::spawn(move || {
        let mut tp = RoarTranscribeParams::default();
        let mut res = RoarResult::default();
        unsafe {
            roar_transcribe_params_init(&mut tp, size_of::<RoarTranscribeParams>());
            roar_result_init(&mut res, size_of::<RoarResult>());
            tp.samples = pcm3.as_ptr();
            tp.sample_count = pcm3.len();
            let st = roar_transcribe(eng3_addr as *mut RoarEngine, &tp, &mut res);
            roar_result_free(&mut res);
            st
        }
    });
    started_rx.recv_timeout(Duration::from_secs(2)).expect("job started");
    let yield_thread = thread::spawn(move || unsafe { roar_yield(eng3_addr as *mut RoarEngine, 1000) });
    thread::sleep(Duration::from_millis(25));
    let _ = gate_tx.send(());
    assert_eq!(yield_thread.join().unwrap(), ROAR_OK);
    assert_eq!(unsafe { roar_is_hardware_yielded(eng3) }, 1);
    let evs3 = rec3.wait_for(
        |e| e.iter().any(|x| x.event_type == ROAR_EVENT_YIELDED),
        Duration::from_millis(300),
    );
    assert!(evs3.iter().any(|e| e.event_type == ROAR_EVENT_YIELDED));
    // Resume so the yielded job finishes cleanly.
    assert_eq!(unsafe { roar_resume(eng3) }, ROAR_OK);
    assert_eq!(job3.join().unwrap(), ROAR_OK);
    unsafe {
        roar_unload(eng3);
    }

    // 4. Job cancelled while external roar_yield(1000) is waiting immediately emits YIELDED and unblocks yield (P1-1).
    let state4 = SimNpuState::new();
    let (started_tx4, started_rx4) = mpsc::channel();
    let (gate_tx4, gate_rx4) = mpsc::channel();
    *state4.piece_started_tx.lock().unwrap() = Some(started_tx4);
    *state4.piece_gate_rx.lock().unwrap() = Some(gate_rx4);
    let eng4 = load_sim_engine(state4, Route::Auto, 200);
    let rec4 = EventRecorder::new();
    rec4.install(eng4);
    let cancel_id = unsafe { roar_next_job() };
    let eng4_addr = eng4 as usize;
    let pcm4 = speech(1600);
    let job4 = thread::spawn(move || {
        let mut tp = RoarTranscribeParams::default();
        let mut res = RoarResult::default();
        unsafe {
            roar_transcribe_params_init(&mut tp, size_of::<RoarTranscribeParams>());
            roar_result_init(&mut res, size_of::<RoarResult>());
            tp.samples = pcm4.as_ptr();
            tp.sample_count = pcm4.len();
            tp.job = cancel_id;
            let st = roar_transcribe(eng4_addr as *mut RoarEngine, &tp, &mut res);
            roar_result_free(&mut res);
            st
        }
    });
    started_rx4.recv_timeout(Duration::from_secs(2)).expect("job 4 started");
    let yield_t0 = Instant::now();
    let yield_thread4 = thread::spawn(move || unsafe { roar_yield(eng4_addr as *mut RoarEngine, 1000) });
    thread::sleep(Duration::from_millis(25));
    unsafe {
        roar_cancel(eng4, cancel_id);
    }
    let _ = gate_tx4.send(());
    assert_eq!(yield_thread4.join().unwrap(), ROAR_OK);
    assert!(yield_t0.elapsed() < Duration::from_millis(500), "yield waited for timeout instead of completing on cancel");
    assert_eq!(job4.join().unwrap(), ROAR_ERR_CANCELLED);
    assert_eq!(unsafe { roar_is_hardware_yielded(eng4) }, 1);
    let evs4 = rec4.wait_for(
        |e| e.iter().any(|x| x.event_type == ROAR_EVENT_YIELDED),
        Duration::from_millis(300),
    );
    assert_eq!(
        evs4.iter().filter(|e| e.event_type == ROAR_EVENT_YIELDED).count(),
        1
    );
    unsafe {
        roar_unload(eng4);
    }
}

#[test]
fn checklist_h_cancel_while_yielded_keeps_engine_yielded() {
    let state = SimNpuState::new();
    let eng = load_sim_engine(state, Route::Auto, 200);
    unsafe {
        assert_eq!(roar_yield(eng, 100), ROAR_OK);
        assert_eq!(roar_is_hardware_yielded(eng), 1);
    }
    let job_id = unsafe { roar_next_job() };
    let eng_addr = eng as usize;
    let pcm = speech(1600);
    let handle = thread::spawn(move || {
        let mut tp = RoarTranscribeParams::default();
        let mut res = RoarResult::default();
        unsafe {
            roar_transcribe_params_init(&mut tp, size_of::<RoarTranscribeParams>());
            roar_result_init(&mut res, size_of::<RoarResult>());
            tp.samples = pcm.as_ptr();
            tp.sample_count = pcm.len();
            tp.job = job_id;
            let st = roar_transcribe(eng_addr as *mut RoarEngine, &tp, &mut res);
            roar_result_free(&mut res);
            st
        }
    });

    thread::sleep(Duration::from_millis(25));
    // Also verify a second concurrent job returns ENGINE_BUSY while first is paused in yield.
    let (busy_st, mut busy_res) = run_clip(eng, &speech(1600));
    assert_eq!(busy_st, ROAR_ERR_ENGINE_BUSY);
    unsafe {
        roar_result_free(&mut busy_res);
        roar_cancel(eng, job_id);
    }
    let st = handle.join().unwrap();
    assert_eq!(st, ROAR_ERR_CANCELLED);
    assert_eq!(unsafe { roar_is_hardware_yielded(eng) }, 1);
    unsafe {
        roar_unload(eng);
    }
}

#[test]
fn checklist_i_close_while_yielded_or_waiting_unblocks_and_emits_no_events_after_unload() {
    // 1. Unload while a job is waiting in yield.
    let state = SimNpuState::new();
    let eng = load_sim_engine(state, Route::Auto, 500);
    let rec = EventRecorder::new();
    rec.install(eng);
    assert_eq!(unsafe { roar_yield(eng, 100) }, ROAR_OK);

    let eng_addr = eng as usize;
    let pcm = speech(1600);
    let t = thread::spawn(move || {
        let mut tp = RoarTranscribeParams::default();
        let mut res = RoarResult::default();
        unsafe {
            roar_transcribe_params_init(&mut tp, size_of::<RoarTranscribeParams>());
            roar_result_init(&mut res, size_of::<RoarResult>());
            tp.samples = pcm.as_ptr();
            tp.sample_count = pcm.len();
            let st = roar_transcribe(eng_addr as *mut RoarEngine, &tp, &mut res);
            roar_result_free(&mut res);
            st
        }
    });
    thread::sleep(Duration::from_millis(20));
    unsafe {
        roar_unload(eng);
    }
    rec.after_unload_flag.store(true, Ordering::Release);
    assert_eq!(t.join().unwrap(), ROAR_ERR_CANCELLED);
    thread::sleep(Duration::from_millis(30));
    assert!(!rec.fired_after_unload.load(Ordering::Acquire));

    // 2. Unload while a job is busy-waiting on NPU.
    let state2 = SimNpuState::new();
    for _ in 0..100 {
        state2.push_outcomes([TakeOutcome::PartialNoHmx]);
    }
    let eng2 = load_sim_engine(state2, Route::Npu, 5000);
    let rec2 = EventRecorder::new();
    rec2.install(eng2);
    let eng2_addr = eng2 as usize;
    let pcm2 = speech(1600);
    let t2 = thread::spawn(move || {
        let mut tp = RoarTranscribeParams::default();
        let mut res = RoarResult::default();
        unsafe {
            roar_transcribe_params_init(&mut tp, size_of::<RoarTranscribeParams>());
            roar_result_init(&mut res, size_of::<RoarResult>());
            tp.samples = pcm2.as_ptr();
            tp.sample_count = pcm2.len();
            let st = roar_transcribe(eng2_addr as *mut RoarEngine, &tp, &mut res);
            roar_result_free(&mut res);
            st
        }
    });
    thread::sleep(Duration::from_millis(25));
    let t_unload = Instant::now();
    unsafe {
        roar_unload(eng2);
    }
    rec2.after_unload_flag.store(true, Ordering::Release);
    assert!(t_unload.elapsed() < Duration::from_secs(1));
    assert_eq!(t2.join().unwrap(), ROAR_ERR_CANCELLED);
    thread::sleep(Duration::from_millis(30));
    assert!(!rec2.fired_after_unload.load(Ordering::Acquire));
}

#[test]
fn checklist_j_slow_and_throwing_hardware_listener_never_blocks_or_breaks_job() {
    let state = SimNpuState::new();
    state.push_outcomes([TakeOutcome::PartialNoHmx, TakeOutcome::Ready]);
    let eng = load_sim_engine(state, Route::Auto, 200);
    let rec = EventRecorder::new();
    rec.delay_ms.store(60, Ordering::Release);
    rec.panic_on_event.store(true, Ordering::Release);
    rec.install(eng);

    let t0 = Instant::now();
    let (st, mut res) = run_clip(eng, &speech(1600));
    assert_eq!(st, ROAR_OK);
    assert!(t0.elapsed() < Duration::from_millis(55), "slow listener blocked job");

    // Trigger additional events while listener panics on every call.
    assert_eq!(unsafe { roar_yield(eng, 100) }, ROAR_OK);
    assert_eq!(unsafe { roar_resume(eng) }, ROAR_OK);
    let evs = rec.wait_for(|e| e.len() >= 3, Duration::from_millis(500));
    assert_eq!(evs.len(), 3);
    assert_eq!(evs[0].event_type, ROAR_EVENT_WAITING);
    assert_eq!(evs[1].event_type, ROAR_EVENT_YIELDED);
    assert_eq!(evs[2].event_type, ROAR_EVENT_RESUMED);

    unsafe {
        roar_result_free(&mut res);
        roar_unload(eng);
    }
    rec.after_unload_flag.store(true, Ordering::Release);
    thread::sleep(Duration::from_millis(30));
    assert!(!rec.fired_after_unload.load(Ordering::Acquire));
}

#[test]
fn checklist_k_every_status_has_exact_name_and_log_set_is_race_free() {
    let expected = [
        (ROAR_OK, "OK"),
        (ROAR_ERR_INVALID_USE, "INVALID_USE"),
        (ROAR_ERR_OUT_OF_MEMORY, "OUT_OF_MEMORY"),
        (ROAR_ERR_MODEL_INVALID, "MODEL_INVALID"),
        (ROAR_ERR_HARDWARE_FAILED, "HARDWARE_FAILED"),
        (ROAR_ERR_NPU_BUSY, "NPU_BUSY"),
        (ROAR_ERR_ENGINE_BUSY, "ENGINE_BUSY"),
        (ROAR_ERR_CANCELLED, "CANCELLED"),
        (ROAR_ERR_TIMEOUT, "TIMEOUT"),
        (ROAR_ERR_INPUT, "INPUT"),
        (ROAR_ERR_INPUT_TOO_LONG, "INPUT_TOO_LONG"),
        (ROAR_ERR_PERMISSION, "PERMISSION"),
        (ROAR_ERR_INTERNAL, "INTERNAL"),
    ];
    for (idx, (val, name)) in expected.iter().enumerate() {
        assert_eq!(*val, idx as i32);
        let got = cstr_owned(unsafe { roar_status_name(*val) });
        assert_eq!(got, *name);
    }
    assert_eq!(cstr_owned(unsafe { roar_status_name(99) }), "UNKNOWN");

    // Stress concurrent roar_log_set swapping vs log_info/log_warn to confirm zero data race.
    {
        let _log_guard = LOG_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        unsafe extern "C" fn log_cb(_lvl: i32, _line: *const c_char, user: *mut c_void) {
            let counter = unsafe { &*(user as *const AtomicUsize) };
            counter.fetch_add(1, Ordering::Relaxed);
        }

        let counter = Arc::new(AtomicUsize::new(0));
        let done = Arc::new(AtomicBool::new(false));
        let done_w = Arc::clone(&done);
        let writer = thread::spawn(move || {
            while !done_w.load(Ordering::Acquire) {
                log_info("stress info");
                log_warn("stress warn");
            }
        });

        for _ in 0..50 {
            unsafe {
                roar_log_set(Some(log_cb), Arc::as_ptr(&counter) as *mut c_void);
            }
            thread::yield_now();
            unsafe {
                roar_log_set(None, ptr::null_mut());
            }
        }
        done.store(true, Ordering::Release);
        writer.join().unwrap();
        // Ensure counter is alive until after roar_log_set(None, null) returned above.
        let _ = counter.load(Ordering::Acquire);
    }

    // Exercise real engine error paths for core status codes.
    unsafe {
        // INVALID_USE
        let bad_path = std::ffi::CString::new("").unwrap();
        let mut opts = RoarOptions::default();
        roar_options_init(&mut opts, size_of::<RoarOptions>());
        opts.model_path = bad_path.as_ptr();
        let mut out_eng: *mut RoarEngine = ptr::null_mut();
        assert_eq!(roar_load(&opts, &mut out_eng), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_verify_model(ptr::null()), ROAR_ERR_INVALID_USE);

        // MODEL_INVALID
        let missing = std::ffi::CString::new("/tmp/roar-nonexistent-model-xyz.gguf").unwrap();
        assert_eq!(roar_verify_model(missing.as_ptr()), ROAR_ERR_MODEL_INVALID);
    }

    // INPUT (empty audio)
    let state_in = SimNpuState::new();
    let eng_in = load_sim_engine(state_in, Route::Cpu, 100);
    let (st_in, mut res_in) = run_clip(eng_in, &[]);
    assert_eq!(st_in, ROAR_ERR_INPUT);
    unsafe {
        roar_result_free(&mut res_in);
        roar_unload(eng_in);
    }

    // NPU_BUSY (pinned NPU exhausted wait)
    let state_busy = SimNpuState::new();
    for _ in 0..20 {
        state_busy.push_outcomes([TakeOutcome::PartialLowVtcm]);
    }
    let eng_busy = load_sim_engine(state_busy, Route::Npu, 20);
    let (st_busy, mut res_busy) = run_clip(eng_busy, &speech(1600));
    assert_eq!(st_busy, ROAR_ERR_NPU_BUSY);
    unsafe {
        roar_result_free(&mut res_busy);
        roar_unload(eng_busy);
    }

    // TIMEOUT followed by HARDWARE_FAILED on pinned NPU
    let state_to = SimNpuState::new();
    state_to.push_outcomes([TakeOutcome::Hung(Duration::from_millis(300))]);
    let eng_to = load_sim_engine(state_to, Route::Npu, 100);
    let (st_to, mut res_to) = run_clip(eng_to, &speech(1600));
    assert_eq!(st_to, ROAR_ERR_TIMEOUT);
    let (st_hf, mut res_hf) = run_clip(eng_to, &speech(1600));
    assert_eq!(st_hf, ROAR_ERR_HARDWARE_FAILED);
    unsafe {
        roar_result_free(&mut res_to);
        roar_result_free(&mut res_hf);
        roar_unload(eng_to);
    }

    // ENGINE_BUSY + CANCELLED
    let state_eb = SimNpuState::new();
    let (started_tx, started_rx) = mpsc::channel();
    let (gate_tx, gate_rx) = mpsc::channel();
    *state_eb.piece_started_tx.lock().unwrap() = Some(started_tx);
    *state_eb.piece_gate_rx.lock().unwrap() = Some(gate_rx);
    let eng_eb = load_sim_engine(state_eb, Route::Cpu, 100);
    let eb_job = unsafe { roar_next_job() };
    let eb_addr = eng_eb as usize;
    let eb_pcm = speech(1600);
    let eb_t = thread::spawn(move || {
        let mut tp = RoarTranscribeParams::default();
        let mut res = RoarResult::default();
        unsafe {
            roar_transcribe_params_init(&mut tp, size_of::<RoarTranscribeParams>());
            roar_result_init(&mut res, size_of::<RoarResult>());
            tp.samples = eb_pcm.as_ptr();
            tp.sample_count = eb_pcm.len();
            tp.job = eb_job;
            let st = roar_transcribe(eb_addr as *mut RoarEngine, &tp, &mut res);
            roar_result_free(&mut res);
            st
        }
    });
    started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    let (st_eb, mut res_eb) = run_clip(eng_eb, &speech(1600));
    assert_eq!(st_eb, ROAR_ERR_ENGINE_BUSY);
    unsafe {
        roar_cancel(eng_eb, eb_job);
    }
    let _ = gate_tx.send(());
    assert_eq!(eb_t.join().unwrap(), ROAR_ERR_CANCELLED);
    unsafe {
        roar_result_free(&mut res_eb);
        roar_unload(eng_eb);
    }
}

#[test]
fn regression_p0_1_listener_self_update_inside_callback() {
    struct SelfUpdateCtx {
        engine: usize,
        first_calls: AtomicUsize,
        second_calls: AtomicUsize,
        replace_with_second: bool,
    }
    unsafe extern "C" fn second_cb(_ev: *const RoarHardwareEvent, user: *mut c_void) {
        let ctx = unsafe { &*(user as *const SelfUpdateCtx) };
        ctx.second_calls.fetch_add(1, Ordering::AcqRel);
    }
    unsafe extern "C" fn first_cb(_ev: *const RoarHardwareEvent, user: *mut c_void) {
        let ctx = unsafe { &*(user as *const SelfUpdateCtx) };
        if ctx.first_calls.fetch_add(1, Ordering::AcqRel) == 0 {
            let eng = ctx.engine as *mut RoarEngine;
            if ctx.replace_with_second {
                unsafe {
                    roar_hardware_listener_set(eng, Some(second_cb), user);
                }
            } else {
                unsafe {
                    roar_hardware_listener_set(eng, None, ptr::null_mut());
                }
            }
        }
    }

    // 1. Replace self inside onEvent -> subsequent events route to new listener.
    let eng = load_sim_engine(SimNpuState::new(), Route::Auto, 100);
    let ctx = Arc::new(SelfUpdateCtx {
        engine: eng as usize,
        first_calls: AtomicUsize::new(0),
        second_calls: AtomicUsize::new(0),
        replace_with_second: true,
    });
    unsafe {
        roar_hardware_listener_set(eng, Some(first_cb), Arc::as_ptr(&ctx) as *mut c_void);
        assert_eq!(roar_yield(eng, 100), ROAR_OK);
        assert_eq!(roar_resume(eng), ROAR_OK);
    }
    let deadline = Instant::now() + Duration::from_millis(500);
    while ctx.second_calls.load(Ordering::Acquire) < 1 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(ctx.first_calls.load(Ordering::Acquire), 1);
    assert_eq!(ctx.second_calls.load(Ordering::Acquire), 1);
    unsafe {
        roar_unload(eng);
    }

    // 2. Clear self inside onEvent -> subsequent events invoke neither listener.
    let eng2 = load_sim_engine(SimNpuState::new(), Route::Auto, 100);
    let ctx2 = Arc::new(SelfUpdateCtx {
        engine: eng2 as usize,
        first_calls: AtomicUsize::new(0),
        second_calls: AtomicUsize::new(0),
        replace_with_second: false,
    });
    unsafe {
        roar_hardware_listener_set(eng2, Some(first_cb), Arc::as_ptr(&ctx2) as *mut c_void);
        assert_eq!(roar_yield(eng2, 100), ROAR_OK);
        assert_eq!(roar_resume(eng2), ROAR_OK);
    }
    thread::sleep(Duration::from_millis(50));
    assert_eq!(ctx2.first_calls.load(Ordering::Acquire), 1);
    assert_eq!(ctx2.second_calls.load(Ordering::Acquire), 0);
    unsafe {
        roar_unload(eng2);
    }
}

#[test]
fn regression_p1_1_log_set_inside_log_callback_no_deadlock() {
    let _log_guard = LOG_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    struct LogCtx {
        calls: AtomicUsize,
    }
    unsafe extern "C" fn self_clearing_log_cb(
        _lvl: i32,
        _line: *const c_char,
        user: *mut c_void,
    ) {
        let ctx = unsafe { &*(user as *const LogCtx) };
        ctx.calls.fetch_add(1, Ordering::AcqRel);
        unsafe {
            roar_log_set(None, ptr::null_mut());
        }
    }

    let ctx = Arc::new(LogCtx {
        calls: AtomicUsize::new(0),
    });
    unsafe {
        roar_log_set(
            Some(self_clearing_log_cb),
            Arc::as_ptr(&ctx) as *mut c_void,
        );
    }
    log_info("trigger self-clear");
    log_info("must not invoke cleared callback");
    assert_eq!(ctx.calls.load(Ordering::Acquire), 1);
}

#[test]
fn regression_p1_2_rule8_per_job_across_auto_swaps() {
    // Build a 3-piece recording (75 s with pauses at 20 s and 45 s).
    let mut long_pcm = speech(75 * 16000);
    for s in &mut long_pcm[20 * 16000..20 * 16000 + 9600] {
        *s = 0.0;
    }
    for s in &mut long_pcm[45 * 16000..45 * 16000 + 9600] {
        *s = 0.0;
    }

    // (a) Single 3-piece job on AUTO that retries NPU mid-job after cooldown (hitting AllFreeBusy
    //     multiple times within the SAME public job) must count as 1 job and NOT drop NPU.
    let state_single = SimNpuState::new();
    // Slow fallback GPU piece cost so cost-based Rule 7 triggers mid-job NPU retry.
    state_single.gpu_piece_encode_ms.store(5000, Ordering::Release);
    for _ in 0..200 {
        state_single.push_outcomes([TakeOutcome::AllFreeBusy]);
    }
    state_single
        .gpu_piece_delays
        .lock()
        .unwrap()
        .extend([Duration::from_millis(40), Duration::from_millis(40)]);
    let eng_single = Box::into_raw(
        engine_load_with_factory_and_cooldown(
            Arc::new(SimFactory {
                state: Arc::clone(&state_single),
            }),
            Path::new("/tmp/sim-rule8-single.gguf"),
            Route::Auto,
            2,
            20,
            Duration::from_millis(20),
            -1,
            None,
        )
        .expect("load sim engine"),
    );
    let rec_single = EventRecorder::new();
    rec_single.install(eng_single);
    let (st_s, mut res_s) = run_clip(eng_single, &long_pcm);
    assert_eq!(st_s, ROAR_OK);
    assert_eq!(res_s.route, ROAR_ROUTE_GPU);
    assert_eq!(unsafe { roar_active_route(eng_single) }, ROAR_ROUTE_NPU);
    assert!(
        state_single.npu_loads.load(Ordering::Acquire) >= 2,
        "expected mid-job retry to hit NPU again within the single job"
    );
    thread::sleep(Duration::from_millis(30));
    assert!(
        !rec_single
            .snapshot()
            .iter()
            .any(|e| e.event_type == ROAR_EVENT_NPU_DROPPED),
        "single job must not trigger Rule 8 NPU_DROPPED"
    );
    unsafe {
        roar_result_free(&mut res_s);
        roar_unload(eng_single);
    }

    // (b) 3 separate jobs on AUTO (with NPU->GPU->NPU model swaps between jobs!)
    //     drop NPU on job 3 with NPU_DROPPED.
    let state_auto = SimNpuState::new();
    for _ in 0..500 {
        state_auto.push_outcomes([TakeOutcome::AllFreeBusy]);
    }
    let eng_auto = load_sim_engine(state_auto.clone(), Route::Auto, 20);
    let rec_auto = EventRecorder::new();
    rec_auto.install(eng_auto);

    // Job 1: all-free busy -> falls back to GPU (count = 1), NOT dropped.
    let (st1, mut res1) = run_clip(eng_auto, &speech(1600));
    assert_eq!(st1, ROAR_OK);
    assert_eq!(res1.route, ROAR_ROUTE_GPU);
    assert_eq!(unsafe { roar_active_route(eng_auto) }, ROAR_ROUTE_NPU);
    // Job 2: swaps back to NPU, all-free busy -> falls back to GPU (count = 2), NOT dropped.
    let (st2, mut res2) = run_clip(eng_auto, &speech(1600));
    assert_eq!(st2, ROAR_OK);
    assert_eq!(res2.route, ROAR_ROUTE_GPU);
    assert_eq!(unsafe { roar_active_route(eng_auto) }, ROAR_ROUTE_NPU);
    thread::sleep(Duration::from_millis(20));
    assert!(
        !rec_auto
            .snapshot()
            .iter()
            .any(|e| e.event_type == ROAR_EVENT_NPU_DROPPED),
        "must not drop after only 2 jobs"
    );
    // Job 3: swaps back to NPU, all-free busy -> count = 3 -> NPU_DROPPED!
    let (st3, mut res3) = run_clip(eng_auto, &speech(1600));
    assert_eq!(st3, ROAR_OK);
    assert_eq!(res3.route, ROAR_ROUTE_GPU);
    assert_eq!(unsafe { roar_active_route(eng_auto) }, ROAR_ROUTE_GPU);
    let evs = rec_auto.wait_for(
        |e| e.iter().any(|x| x.event_type == ROAR_EVENT_NPU_DROPPED),
        Duration::from_millis(300),
    );
    assert!(evs.iter().any(|e| e.event_type == ROAR_EVENT_NPU_DROPPED));
    let npu_loads_after_drop = state_auto.npu_loads.load(Ordering::Acquire);
    // Job 4: runs directly on GPU without reloading NPU.
    let (st4, mut res4) = run_clip(eng_auto, &speech(1600));
    assert_eq!(st4, ROAR_OK);
    assert_eq!(res4.route, ROAR_ROUTE_GPU);
    assert_eq!(state_auto.npu_loads.load(Ordering::Acquire), npu_loads_after_drop);
    unsafe {
        roar_result_free(&mut res1);
        roar_result_free(&mut res2);
        roar_result_free(&mut res3);
        roar_result_free(&mut res4);
        roar_unload(eng_auto);
    }
}

#[test]
fn regression_p1_5_stale_cancel_does_not_uncancel_active_job() {
    let state = SimNpuState::new();
    let (started_tx, started_rx) = mpsc::channel();
    let (gate_tx, gate_rx) = mpsc::channel();
    *state.piece_started_tx.lock().unwrap() = Some(started_tx);
    *state.piece_gate_rx.lock().unwrap() = Some(gate_rx);
    let eng = load_sim_engine(state, Route::Cpu, 100);
    let active_job = unsafe { roar_next_job() };
    let stale_job = unsafe { roar_next_job() };
    let eng_addr = eng as usize;
    let pcm = speech(1600);
    let handle = thread::spawn(move || {
        let mut tp = RoarTranscribeParams::default();
        let mut res = RoarResult::default();
        unsafe {
            roar_transcribe_params_init(&mut tp, size_of::<RoarTranscribeParams>());
            roar_result_init(&mut res, size_of::<RoarResult>());
            tp.samples = pcm.as_ptr();
            tp.sample_count = pcm.len();
            tp.job = active_job;
            let st = roar_transcribe(eng_addr as *mut RoarEngine, &tp, &mut res);
            roar_result_free(&mut res);
            st
        }
    });

    started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    unsafe {
        roar_cancel(eng, active_job);
        roar_cancel(eng, stale_job);
    }
    let _ = gate_tx.send(());
    assert_eq!(handle.join().unwrap(), ROAR_ERR_CANCELLED);

    // Reusing the same job ID in a later standalone job must NOT be pre-cancelled.
    let mut tp = RoarTranscribeParams::default();
    let mut res = RoarResult::default();
    let st_reuse = unsafe {
        roar_transcribe_params_init(&mut tp, size_of::<RoarTranscribeParams>());
        roar_result_init(&mut res, size_of::<RoarResult>());
        let pcm2 = speech(1600);
        tp.samples = pcm2.as_ptr();
        tp.sample_count = pcm2.len();
        tp.job = active_job;
        let st = roar_transcribe(eng, &tp, &mut res);
        roar_result_free(&mut res);
        st
    };
    assert_eq!(st_reuse, ROAR_OK);
    unsafe {
        roar_unload(eng);
    }
}

#[test]
fn checklist_h2_long_job_midjob_npu_retry_after_cooldown() {
    // 75 s clip with pauses at 20 s and 45 s -> 3 pieces.
    let mut long_pcm = speech(75 * 16000);
    for s in &mut long_pcm[20 * 16000..20 * 16000 + 9600] {
        *s = 0.0;
    }
    for s in &mut long_pcm[45 * 16000..45 * 16000 + 9600] {
        *s = 0.0;
    }

    // 1. Piece 0 falls back due to BUSY and runs >= cooldown with Whisper-Small-like GPU cost
    //    (3000 ms/piece); with 2 pieces left (6000 ms stay vs ~2005 ms return), it probes free,
    //    drops GPU, loads NPU, emits RETURNED, and runs pieces 1 and 2 on NPU!
    let state = SimNpuState::new();
    state.load_delay_ms.store(5, Ordering::Release);
    state.gpu_piece_encode_ms.store(3000, Ordering::Release);
    for _ in 0..10 {
        state.push_outcomes([TakeOutcome::PartialLowVtcm]);
    }
    state.piece_texts.lock().unwrap().extend([
        "alpha one".to_string(),
        "beta two".to_string(),
        "gamma three".to_string(),
    ]);
    // Piece 0 on GPU sleeps 80 ms so cooldown (60 ms) has expired before piece 1!
    state
        .gpu_piece_delays
        .lock()
        .unwrap()
        .extend([Duration::from_millis(80)]);

    let eng = Box::into_raw(
        engine_load_with_factory_and_cooldown(
            Arc::new(SimFactory {
                state: Arc::clone(&state),
            }),
            Path::new("/tmp/sim-long-whisper.gguf"),
            Route::Auto,
            2,
            20,
            Duration::from_millis(60),
            -1,
            None,
        )
        .expect("load sim engine"),
    );
    let rec = EventRecorder::new();
    rec.install(eng);

    // Clear remaining busy outcomes right after piece 0 by using a listener hook.
    struct ClearCtx {
        state: Arc<SimNpuState>,
        calls: AtomicUsize,
    }
    unsafe extern "C" fn clear_after_first(
        _committed: *const c_char,
        _partial: *const c_char,
        user: *mut c_void,
    ) -> i32 {
        let ctx = unsafe { &*(user as *const ClearCtx) };
        if ctx.calls.fetch_add(1, Ordering::AcqRel) == 0 {
            ctx.state.outcomes.lock().unwrap().clear();
        }
        1
    }
    let clear_ctx = Arc::new(ClearCtx {
        state: Arc::clone(&state),
        calls: AtomicUsize::new(0),
    });

    let mut tp = RoarTranscribeParams::default();
    let mut res = RoarResult::default();
    let st = unsafe {
        roar_transcribe_params_init(&mut tp, size_of::<RoarTranscribeParams>());
        roar_result_init(&mut res, size_of::<RoarResult>());
        tp.samples = long_pcm.as_ptr();
        tp.sample_count = long_pcm.len();
        tp.listener = Some(clear_after_first);
        tp.listener_user = Arc::as_ptr(&clear_ctx) as *mut c_void;
        roar_transcribe(eng, &tp, &mut res)
    };
    let text = cstr_owned(res.text);
    assert_eq!(st, ROAR_OK);
    assert_eq!(text, "alpha one beta two gamma three");
    assert_eq!(res.fell_back, 1);
    assert_eq!(res.fallback_reason, ROAR_REASON_NPU_BUSY);
    assert_eq!(res.route, ROAR_ROUTE_NPU);
    assert!(res.swap_ms > 0.0, "expected positive swap_ms, got {}", res.swap_ms);
    assert_eq!(unsafe { roar_active_route(eng) }, ROAR_ROUTE_NPU);
    assert_eq!(state.gpu_runs.load(Ordering::Acquire), 1);
    assert_eq!(state.npu_runs.load(Ordering::Acquire), 2);
    assert_eq!(state.probe_calls.load(Ordering::Acquire), 1);
    assert_eq!(state.peak_live_models.load(Ordering::Acquire), 1);

    let evs = rec.wait_for(
        |e| e.iter().any(|x| x.event_type == ROAR_EVENT_RETURNED),
        Duration::from_millis(300),
    );
    let types: Vec<i32> = evs.iter().map(|e| e.event_type).collect();
    assert_eq!(
        types,
        vec![ROAR_EVENT_WAITING, ROAR_EVENT_FELL_BACK, ROAR_EVENT_RETURNED],
        "unexpected event sequence: {evs:?}"
    );
    unsafe {
        roar_result_free(&mut res);
        roar_unload(eng);
    }

    // 2. When non-destructive probe says NPU is still busy after cooldown, stay on fallback
    //    without dropping/reloading the fallback model (zero thrash).
    let state2 = SimNpuState::new();
    state2.load_delay_ms.store(5, Ordering::Release);
    state2.gpu_piece_encode_ms.store(3000, Ordering::Release);
    for _ in 0..10 {
        state2.push_outcomes([TakeOutcome::PartialLowVtcm]);
    }
    state2.npu_free_probe.store(false, Ordering::Release);
    state2
        .gpu_piece_delays
        .lock()
        .unwrap()
        .extend([Duration::from_millis(40), Duration::from_millis(40)]);
    let eng2 = Box::into_raw(
        engine_load_with_factory_and_cooldown(
            Arc::new(SimFactory {
                state: Arc::clone(&state2),
            }),
            Path::new("/tmp/sim-long-whisper2.gguf"),
            Route::Auto,
            2,
            20,
            Duration::from_millis(25),
            -1,
            None,
        )
        .expect("load sim engine 2"),
    );
    let (st2, mut res2) = run_clip(eng2, &long_pcm);
    assert_eq!(st2, ROAR_OK);
    assert_eq!(res2.route, ROAR_ROUTE_GPU);
    assert_eq!(res2.fell_back, 1);
    assert!(res2.swap_ms > 0.0, "expected positive swap_ms, got {}", res2.swap_ms);
    assert_eq!(state2.gpu_loads.load(Ordering::Acquire), 1);
    assert_eq!(state2.npu_loads.load(Ordering::Acquire), 1);
    assert_eq!(state2.gpu_runs.load(Ordering::Acquire), 3);
    assert!(state2.probe_calls.load(Ordering::Acquire) >= 1);
    unsafe {
        roar_result_free(&mut res2);
        roar_unload(eng2);
    }
}

#[test]
fn checklist_h2_two_piece_clip_stays_on_fallback_without_mid_job_return() {
    let _log_guard = LOG_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    unsafe extern "C" fn capture_log(lvl: i32, line: *const c_char, user: *mut c_void) {
        let v = unsafe { &*(user as *const Mutex<Vec<(i32, String)>>) };
        v.lock().unwrap().push((
            lvl,
            unsafe { CStr::from_ptr(line).to_string_lossy().into_owned() },
        ));
    }
    let captured_logs = Arc::new(Mutex::new(Vec::<(i32, String)>::new()));
    unsafe {
        roar_log_set(
            Some(capture_log),
            Arc::as_ptr(&captured_logs) as *mut c_void,
        );
    }

    // 43 s clip with a pause at 20 s -> 2 pieces.
    let mut two_piece_pcm = speech(43 * 16000);
    for s in &mut two_piece_pcm[20 * 16000..20 * 16000 + 9600] {
        *s = 0.0;
    }

    let state = SimNpuState::new();
    // Use a 50 ms load delay > 20 ms npu_wait_ms so we also prove hardware_wait_ms excludes swap_ms.
    state.load_delay_ms.store(50, Ordering::Release);
    // Whisper Small 43 s GPU cost (~2600 ms/piece) vs 2200 ms NPU load + 450 ms NPU piece -> stay!
    state.gpu_piece_encode_ms.store(2600, Ordering::Release);
    for _ in 0..10 {
        state.push_outcomes([TakeOutcome::PartialLowVtcm]);
    }
    state.npu_free_probe.store(true, Ordering::Release);
    state.piece_texts.lock().unwrap().extend([
        "first piece".to_string(),
        "second piece".to_string(),
    ]);
    // Piece 0 on GPU sleeps longer than cooldown (20 ms) so cost model (not cooldown) decides stay.
    state
        .gpu_piece_delays
        .lock()
        .unwrap()
        .extend([Duration::from_millis(50)]);

    let eng_box = engine_load_with_factory_and_cooldown(
        Arc::new(SimFactory {
            state: Arc::clone(&state),
        }),
        Path::new("/tmp/sim-two-piece.gguf"),
        Route::Auto,
        2,
        20,
        Duration::from_millis(20),
        -1,
        None,
    )
    .expect("load sim engine");
    eng_box.set_npu_cost_estimates_for_test(Some(2200.0), Some(450.0));
    let eng = Box::into_raw(eng_box);
    let rec = EventRecorder::new();
    rec.install(eng);

    struct ClearCtx {
        state: Arc<SimNpuState>,
        calls: AtomicUsize,
    }
    unsafe extern "C" fn clear_after_first(
        _committed: *const c_char,
        _partial: *const c_char,
        user: *mut c_void,
    ) -> i32 {
        let ctx = unsafe { &*(user as *const ClearCtx) };
        if ctx.calls.fetch_add(1, Ordering::AcqRel) == 0 {
            ctx.state.outcomes.lock().unwrap().clear();
        }
        1
    }
    let clear_ctx = Arc::new(ClearCtx {
        state: Arc::clone(&state),
        calls: AtomicUsize::new(0),
    });

    let mut tp = RoarTranscribeParams::default();
    let mut res = RoarResult::default();
    let st = unsafe {
        roar_transcribe_params_init(&mut tp, size_of::<RoarTranscribeParams>());
        roar_result_init(&mut res, size_of::<RoarResult>());
        tp.samples = two_piece_pcm.as_ptr();
        tp.sample_count = two_piece_pcm.len();
        tp.listener = Some(clear_after_first);
        tp.listener_user = Arc::as_ptr(&clear_ctx) as *mut c_void;
        roar_transcribe(eng, &tp, &mut res)
    };
    let text = cstr_owned(res.text);
    assert_eq!(st, ROAR_OK);
    assert_eq!(text, "first piece second piece");
    assert_eq!(res.route, ROAR_ROUTE_GPU);
    assert_eq!(res.fell_back, 1);
    assert_eq!(res.fallback_reason, ROAR_REASON_NPU_BUSY);
    assert_eq!(state.gpu_runs.load(Ordering::Acquire), 2);
    assert_eq!(state.npu_runs.load(Ordering::Acquire), 0);
    assert_eq!(state.probe_calls.load(Ordering::Acquire), 0);
    assert_eq!(unsafe { roar_active_route(eng) }, ROAR_ROUTE_NPU);
    assert!(
        res.swap_ms >= 45.0,
        "expected swap_ms >= 45.0, got {}",
        res.swap_ms
    );
    assert!(
        res.hardware_wait_ms > 0.0 && res.hardware_wait_ms < res.swap_ms,
        "hardware_wait_ms ({}) must be pure wait time excluding swap_ms ({})",
        res.hardware_wait_ms,
        res.swap_ms
    );
    thread::sleep(Duration::from_millis(30));
    assert!(
        !rec.snapshot()
            .iter()
            .any(|e| e.event_type == ROAR_EVENT_RETURNED),
        "must not emit RETURNED mid-job on 2-piece clip"
    );

    // Job 2 immediately afterward still swaps back to NPU and emits RETURNED.
    let (st2, mut res2) = run_clip(eng, &speech(1600));
    assert_eq!(st2, ROAR_OK);
    assert_eq!(res2.route, ROAR_ROUTE_NPU);
    assert_eq!(res2.fell_back, 0);
    assert!(
        res2.swap_ms >= 45.0,
        "expected positive swap_ms on return, got {}",
        res2.swap_ms
    );
    let evs = rec.wait_for(
        |e| e.iter().any(|x| x.event_type == ROAR_EVENT_RETURNED),
        Duration::from_millis(300),
    );
    assert!(evs.iter().any(|e| e.event_type == ROAR_EVENT_RETURNED));
    unsafe {
        roar_result_free(&mut res);
        roar_result_free(&mut res2);
        roar_unload(eng);
    }

    // 2. Whisper Turbo 43 s (2 pieces): GPU takes 6000 ms/piece while unmeasured NPU defaults
    //    (2000 ms load + 1000 ms piece + 750 ms margin = 3750 ms < 6000 ms) -> MUST return to NPU
    //    mid-job even with only 1 remaining piece!
    let state_turbo = SimNpuState::new();
    state_turbo.load_delay_ms.store(10, Ordering::Release);
    state_turbo.gpu_piece_encode_ms.store(6000, Ordering::Release);
    for _ in 0..10 {
        state_turbo.push_outcomes([TakeOutcome::PartialLowVtcm]);
    }
    state_turbo.npu_free_probe.store(true, Ordering::Release);
    state_turbo.piece_texts.lock().unwrap().extend([
        "turbo one".to_string(),
        "turbo two".to_string(),
    ]);
    state_turbo
        .gpu_piece_delays
        .lock()
        .unwrap()
        .extend([Duration::from_millis(40)]);

    let eng_turbo_box = engine_load_with_factory_and_cooldown(
        Arc::new(SimFactory {
            state: Arc::clone(&state_turbo),
        }),
        Path::new("/tmp/sim-turbo-two-piece.gguf"),
        Route::Auto,
        2,
        20,
        Duration::from_millis(20),
        -1,
        None,
    )
    .expect("load sim turbo engine");
    // Unmeasured defaults (None, None) -> 2000 ms load + 1000 ms piece.
    eng_turbo_box.set_npu_cost_estimates_for_test(None, None);
    let eng_turbo = Box::into_raw(eng_turbo_box);
    let rec_turbo = EventRecorder::new();
    rec_turbo.install(eng_turbo);
    let clear_turbo = Arc::new(ClearCtx {
        state: Arc::clone(&state_turbo),
        calls: AtomicUsize::new(0),
    });

    let mut tp_t = RoarTranscribeParams::default();
    let mut res_t = RoarResult::default();
    let st_t = unsafe {
        roar_transcribe_params_init(&mut tp_t, size_of::<RoarTranscribeParams>());
        roar_result_init(&mut res_t, size_of::<RoarResult>());
        tp_t.samples = two_piece_pcm.as_ptr();
        tp_t.sample_count = two_piece_pcm.len();
        tp_t.listener = Some(clear_after_first);
        tp_t.listener_user = Arc::as_ptr(&clear_turbo) as *mut c_void;
        roar_transcribe(eng_turbo, &tp_t, &mut res_t)
    };
    assert_eq!(st_t, ROAR_OK);
    assert_eq!(cstr_owned(res_t.text), "turbo one turbo two");
    assert_eq!(res_t.route, ROAR_ROUTE_NPU);
    assert_eq!(res_t.fell_back, 1);
    assert_eq!(state_turbo.gpu_runs.load(Ordering::Acquire), 1);
    assert_eq!(state_turbo.npu_runs.load(Ordering::Acquire), 1);
    assert_eq!(state_turbo.probe_calls.load(Ordering::Acquire), 1);
    let evs_t = rec_turbo.wait_for(
        |e| e.iter().any(|x| x.event_type == ROAR_EVENT_RETURNED),
        Duration::from_millis(300),
    );
    assert!(evs_t.iter().any(|e| e.event_type == ROAR_EVENT_RETURNED));
    unsafe {
        roar_result_free(&mut res_t);
        roar_unload(eng_turbo);
        roar_log_set(None, ptr::null_mut());
    }

    let logs = captured_logs.lock().unwrap();
    assert!(
        logs.iter().any(|(lvl, msg)| {
            *lvl == ROAR_LOG_INFO
                && msg.starts_with("npu_return_check:")
                && msg.contains("remaining=1")
                && msg.contains("decision=stay")
        }),
        "expected npu_return_check stay log, got: {logs:?}"
    );
    assert!(
        logs.iter().any(|(lvl, msg)| {
            *lvl == ROAR_LOG_INFO
                && msg.starts_with("npu_return_check:")
                && msg.contains("remaining=1")
                && msg.contains("decision=return")
        }),
        "expected npu_return_check return log, got: {logs:?}"
    );
    for (_, msg) in logs.iter() {
        assert!(!msg.contains("first piece"));
        assert!(!msg.contains("turbo one"));
    }
}

#[test]
fn rule7_cost_based_npu_return_s24_scenarios() {
    use roar::engine::{
        estimate_npu_return, remaining_piece_weight, DEFAULT_NPU_RETURN_MARGIN_MS,
    };

    // 1. Whisper Small 43 s (1 piece left, GPU 2.5-3.0 s, NPU 0.45 s, swap 2.0-2.5 s) -> STAY.
    let w_small_43 = remaining_piece_weight(true, &[13 * 16000], 30 * 16000);
    assert!((w_small_43 - 1.0).abs() < 1e-9);
    for &gpu_ms in &[2500.0, 2800.0, 3000.0] {
        for &swap_ms in &[2000.0, 2250.0, 2500.0] {
            let est = estimate_npu_return(
                w_small_43,
                gpu_ms,
                Some(swap_ms),
                Some(450.0),
                DEFAULT_NPU_RETURN_MARGIN_MS,
            );
            assert!(
                !est.should_return,
                "Whisper Small 43s should stay (gpu={gpu_ms}, swap={swap_ms}, est={est:?})"
            );
        }
    }

    // 2. Whisper Turbo 43 s (1 piece left, GPU 5.0-12.0 s, NPU 1.0 s, swap 0.6-1.4 s AND default 2.0 s) -> RETURN.
    let w_turbo_43 = remaining_piece_weight(true, &[13 * 16000], 30 * 16000);
    assert!((w_turbo_43 - 1.0).abs() < 1e-9);
    for &gpu_ms in &[5000.0, 8000.0, 12000.0] {
        for &swap_opt in &[Some(600.0), Some(1400.0), None] {
            let est = estimate_npu_return(
                w_turbo_43,
                gpu_ms,
                swap_opt,
                Some(1000.0),
                DEFAULT_NPU_RETURN_MARGIN_MS,
            );
            assert!(
                est.should_return,
                "Whisper Turbo 43s should return (gpu={gpu_ms}, swap={swap_opt:?}, est={est:?})"
            );
        }
        // Also when BOTH load & piece are unmeasured defaults (2000 ms + 1000 ms).
        let est_default = estimate_npu_return(
            w_turbo_43,
            gpu_ms,
            None,
            None,
            DEFAULT_NPU_RETURN_MARGIN_MS,
        );
        assert!(
            est_default.should_return,
            "Whisper Turbo 43s unmeasured defaults should return (gpu={gpu_ms}, est={est_default:?})"
        );
    }

    // 3. Whisper Small 90 s (2 pieces left, GPU 2.5-3.0 s, NPU 0.45 s, swap 2.5 s) -> RETURN.
    let w_small_90 = remaining_piece_weight(true, &[30 * 16000, 30 * 16000], 30 * 16000);
    assert!((w_small_90 - 2.0).abs() < 1e-9);
    for &gpu_ms in &[2500.0, 3000.0] {
        let est = estimate_npu_return(
            w_small_90,
            gpu_ms,
            Some(2500.0),
            Some(450.0),
            DEFAULT_NPU_RETURN_MARGIN_MS,
        );
        assert!(
            est.should_return,
            "Whisper Small 90s should return (gpu={gpu_ms}, est={est:?})"
        );
    }

    // 4. Fast non-Whisper model (Parakeet 110M, GPU 0.2 s, NPU 0.1 s, 1 piece left) -> STAY.
    //    Also verify non-Whisper sample-count weighting applies the 0.5x floor.
    let w_parakeet_short = remaining_piece_weight(false, &[3 * 16000], 30 * 16000);
    assert!((w_parakeet_short - 0.5).abs() < 1e-9);
    let w_parakeet_full = remaining_piece_weight(false, &[30 * 16000], 30 * 16000);
    assert!((w_parakeet_full - 1.0).abs() < 1e-9);
    let est_fast = estimate_npu_return(
        w_parakeet_full,
        200.0,
        Some(500.0),
        Some(100.0),
        DEFAULT_NPU_RETURN_MARGIN_MS,
    );
    assert!(
        !est_fast.should_return,
        "Fast model 1-piece should stay (est={est_fast:?})"
    );
}

#[test]
fn draft14_skip_routes_auto_skip_gpu_busy_returns_next_and_midjob() {
    let skip_gpu = 1 << ROAR_ROUTE_GPU;

    // 1a. Short job: busy NPU -> straight to CPU (FELL_BACK(CPU)), GPU loads == 0, next job returns to NPU.
    let state = SimNpuState::new();
    state.push_outcomes([
        TakeOutcome::PartialLowVtcm,
        TakeOutcome::PartialLowVtcm,
        TakeOutcome::PartialLowVtcm,
        TakeOutcome::PartialLowVtcm,
    ]);
    let eng = Box::into_raw(
        engine_load_with_factory_full(
            Arc::new(SimFactory {
                state: Arc::clone(&state),
            }),
            Path::new("/tmp/sim-skip-gpu.gguf"),
            Route::Auto,
            2,
            25,
            Duration::from_millis(20),
            -1,
            None,
            skip_gpu,
        )
        .expect("load sim engine with skip_gpu"),
    );
    let rec = EventRecorder::new();
    rec.install(eng);

    let (st1, mut res1) = run_clip(eng, &speech(1600));
    assert_eq!(st1, ROAR_OK);
    assert_eq!(res1.route, ROAR_ROUTE_CPU);
    assert_eq!(res1.fell_back, 1);
    assert_eq!(res1.fallback_reason, ROAR_REASON_NPU_BUSY);
    assert_eq!(unsafe { roar_active_route(eng) }, ROAR_ROUTE_NPU);
    assert_eq!(state.gpu_loads.load(Ordering::Acquire), 0);
    assert_eq!(state.cpu_loads.load(Ordering::Acquire), 1);
    assert_eq!(state.peak_live_models.load(Ordering::Acquire), 1);

    state.outcomes.lock().unwrap().clear();
    let (st2, mut res2) = run_clip(eng, &speech(1600));
    assert_eq!(st2, ROAR_OK);
    assert_eq!(res2.route, ROAR_ROUTE_NPU);
    assert_eq!(res2.fell_back, 0);
    assert_eq!(state.gpu_loads.load(Ordering::Acquire), 0);

    let evs = rec.wait_for(
        |e| e.iter().any(|x| x.event_type == ROAR_EVENT_RETURNED),
        Duration::from_millis(300),
    );
    let fb = evs.iter().find(|e| e.event_type == ROAR_EVENT_FELL_BACK).unwrap();
    assert_eq!(fb.route, ROAR_ROUTE_CPU);
    assert_eq!(fb.reason, ROAR_REASON_NPU_BUSY);
    let ret = evs.iter().find(|e| e.event_type == ROAR_EVENT_RETURNED).unwrap();
    assert_eq!(ret.route, ROAR_ROUTE_NPU);
    assert_eq!(ret.reason, ROAR_REASON_NONE);
    unsafe {
        roar_result_free(&mut res1);
        roar_result_free(&mut res2);
        roar_unload(eng);
    }

    // 1b. Long multi-piece job: busy NPU -> straight to CPU, then mid-job RETURNED(NPU) after cooldown;
    //     GPU loads == 0 throughout.
    let mut long_pcm = speech(75 * 16000);
    for s in &mut long_pcm[20 * 16000..20 * 16000 + 9600] {
        *s = 0.0;
    }
    for s in &mut long_pcm[45 * 16000..45 * 16000 + 9600] {
        *s = 0.0;
    }
    let state_l = SimNpuState::new();
    state_l.load_delay_ms.store(5, Ordering::Release);
    state_l.gpu_piece_encode_ms.store(3000, Ordering::Release);
    for _ in 0..10 {
        state_l.push_outcomes([TakeOutcome::PartialLowVtcm]);
    }
    state_l.piece_texts.lock().unwrap().extend([
        "one".to_string(),
        "two".to_string(),
        "three".to_string(),
    ]);
    let eng_l = Box::into_raw(
        engine_load_with_factory_full(
            Arc::new(SimFactory {
                state: Arc::clone(&state_l),
            }),
            Path::new("/tmp/sim-skip-gpu-long.gguf"),
            Route::Auto,
            2,
            20,
            Duration::from_millis(20),
            -1,
            None,
            skip_gpu,
        )
        .expect("load sim engine long skip_gpu"),
    );
    let rec_l = EventRecorder::new();
    rec_l.install(eng_l);

    struct ClearCtx {
        state: Arc<SimNpuState>,
        calls: AtomicUsize,
    }
    unsafe extern "C" fn clear_after_first(
        _committed: *const c_char,
        _partial: *const c_char,
        user: *mut c_void,
    ) -> i32 {
        let ctx = unsafe { &*(user as *const ClearCtx) };
        if ctx.calls.fetch_add(1, Ordering::AcqRel) == 0 {
            thread::sleep(Duration::from_millis(35));
            ctx.state.outcomes.lock().unwrap().clear();
        }
        1
    }
    let clear_ctx = Arc::new(ClearCtx {
        state: Arc::clone(&state_l),
        calls: AtomicUsize::new(0),
    });

    let mut tp = RoarTranscribeParams::default();
    let mut res_l = RoarResult::default();
    let st_l = unsafe {
        roar_transcribe_params_init(&mut tp, size_of::<RoarTranscribeParams>());
        roar_result_init(&mut res_l, size_of::<RoarResult>());
        tp.samples = long_pcm.as_ptr();
        tp.sample_count = long_pcm.len();
        tp.listener = Some(clear_after_first);
        tp.listener_user = Arc::as_ptr(&clear_ctx) as *mut c_void;
        roar_transcribe(eng_l, &tp, &mut res_l)
    };
    assert_eq!(st_l, ROAR_OK);
    assert_eq!(cstr_owned(res_l.text), "one two three");
    assert_eq!(res_l.fell_back, 1);
    assert_eq!(res_l.fallback_reason, ROAR_REASON_NPU_BUSY);
    assert_eq!(res_l.route, ROAR_ROUTE_NPU);
    assert_eq!(state_l.gpu_loads.load(Ordering::Acquire), 0);
    assert_eq!(state_l.cpu_runs.load(Ordering::Acquire), 1);
    assert_eq!(state_l.npu_runs.load(Ordering::Acquire), 2);
    assert_eq!(state_l.probe_calls.load(Ordering::Acquire), 1);
    let evs_l = rec_l.wait_for(
        |e| e.iter().any(|x| x.event_type == ROAR_EVENT_RETURNED),
        Duration::from_millis(300),
    );
    let types_l: Vec<i32> = evs_l.iter().map(|e| e.event_type).collect();
    assert_eq!(
        types_l,
        vec![ROAR_EVENT_WAITING, ROAR_EVENT_FELL_BACK, ROAR_EVENT_RETURNED]
    );
    assert_eq!(evs_l[1].route, ROAR_ROUTE_CPU);
    assert_eq!(evs_l[2].route, ROAR_ROUTE_NPU);
    unsafe {
        roar_result_free(&mut res_l);
        roar_unload(eng_l);
    }
}

#[test]
fn draft14_skip_routes_auto_skip_gpu_npu_dropped_goes_to_cpu() {
    let skip_gpu = 1 << ROAR_ROUTE_GPU;
    let state = SimNpuState::new();
    state.push_outcomes([TakeOutcome::HardwareFailed]);
    let eng = Box::into_raw(
        engine_load_with_factory_full(
            Arc::new(SimFactory {
                state: Arc::clone(&state),
            }),
            Path::new("/tmp/sim-skip-gpu-drop.gguf"),
            Route::Auto,
            2,
            100,
            Duration::from_millis(20),
            -1,
            None,
            skip_gpu,
        )
        .expect("load sim engine"),
    );
    let rec = EventRecorder::new();
    rec.install(eng);

    let (st, mut res) = run_clip(eng, &speech(1600));
    assert_eq!(st, ROAR_OK);
    assert_eq!(res.route, ROAR_ROUTE_CPU);
    assert_eq!(res.fell_back, 1);
    assert_eq!(res.fallback_reason, ROAR_REASON_NPU_FAILED);
    assert_eq!(unsafe { roar_active_route(eng) }, ROAR_ROUTE_CPU);
    assert_eq!(state.gpu_loads.load(Ordering::Acquire), 0);
    assert_eq!(state.cpu_loads.load(Ordering::Acquire), 1);

    let evs = rec.wait_for(
        |e| e.iter().any(|x| x.event_type == ROAR_EVENT_NPU_DROPPED),
        Duration::from_millis(300),
    );
    let dropped = evs.iter().find(|e| e.event_type == ROAR_EVENT_NPU_DROPPED).unwrap();
    assert_eq!(dropped.route, ROAR_ROUTE_CPU);
    assert_eq!(dropped.reason, ROAR_REASON_NPU_FAILED);
    unsafe {
        roar_result_free(&mut res);
        roar_unload(eng);
    }
}

#[test]
fn draft14_skip_routes_auto_skip_gpu_and_cpu_busy_and_dropped() {
    let skip_gpu_cpu = (1 << ROAR_ROUTE_GPU) | (1 << ROAR_ROUTE_CPU);

    // Busy NPU fails with ROAR_ERR_NPU_BUSY (no fallback).
    let state_b = SimNpuState::new();
    for _ in 0..10 {
        state_b.push_outcomes([TakeOutcome::PartialLowVtcm]);
    }
    let eng_b = Box::into_raw(
        engine_load_with_factory_full(
            Arc::new(SimFactory {
                state: Arc::clone(&state_b),
            }),
            Path::new("/tmp/sim-skip-gc-busy.gguf"),
            Route::Auto,
            2,
            20,
            Duration::from_millis(20),
            -1,
            None,
            skip_gpu_cpu,
        )
        .expect("load sim engine"),
    );
    let (stb, mut resb) = run_clip(eng_b, &speech(1600));
    assert_eq!(stb, ROAR_ERR_NPU_BUSY);
    assert_eq!(state_b.gpu_loads.load(Ordering::Acquire), 0);
    assert_eq!(state_b.cpu_loads.load(Ordering::Acquire), 0);
    // Model was NOT dropped on busy; next job runs on NPU.
    state_b.outcomes.lock().unwrap().clear();
    let (stb2, mut resb2) = run_clip(eng_b, &speech(1600));
    assert_eq!(stb2, ROAR_OK);
    assert_eq!(resb2.route, ROAR_ROUTE_NPU);
    assert_eq!(state_b.npu_loads.load(Ordering::Acquire), 1);
    unsafe {
        roar_result_free(&mut resb);
        roar_result_free(&mut resb2);
        roar_unload(eng_b);
    }

    // NPU_DROPPED emits NPU_DROPPED(NPU) and fails with ROAR_ERR_HARDWARE_FAILED;
    // subsequent job also fails fast with ROAR_ERR_HARDWARE_FAILED.
    let state_d = SimNpuState::new();
    state_d.push_outcomes([TakeOutcome::HardwareFailed]);
    let eng_d = Box::into_raw(
        engine_load_with_factory_full(
            Arc::new(SimFactory {
                state: Arc::clone(&state_d),
            }),
            Path::new("/tmp/sim-skip-gc-drop.gguf"),
            Route::Auto,
            2,
            100,
            Duration::from_millis(20),
            -1,
            None,
            skip_gpu_cpu,
        )
        .expect("load sim engine"),
    );
    let rec_d = EventRecorder::new();
    rec_d.install(eng_d);

    let (std1, mut resd1) = run_clip(eng_d, &speech(1600));
    assert_eq!(std1, ROAR_ERR_HARDWARE_FAILED);
    assert_eq!(state_d.gpu_loads.load(Ordering::Acquire), 0);
    assert_eq!(state_d.cpu_loads.load(Ordering::Acquire), 0);
    let evs_d = rec_d.wait_for(
        |e| e.iter().any(|x| x.event_type == ROAR_EVENT_NPU_DROPPED),
        Duration::from_millis(300),
    );
    let dp = evs_d.iter().find(|e| e.event_type == ROAR_EVENT_NPU_DROPPED).unwrap();
    assert_eq!(dp.route, ROAR_ROUTE_NPU);
    assert_eq!(dp.reason, ROAR_REASON_NPU_FAILED);

    let (std2, mut resd2) = run_clip(eng_d, &speech(1600));
    assert_eq!(std2, ROAR_ERR_HARDWARE_FAILED);
    assert_eq!(state_d.npu_runs.load(Ordering::Acquire), 0);
    assert_eq!(state_d.gpu_loads.load(Ordering::Acquire), 0);
    assert_eq!(state_d.cpu_loads.load(Ordering::Acquire), 0);
    unsafe {
        roar_result_free(&mut resd1);
        roar_result_free(&mut resd2);
        roar_unload(eng_d);
    }
}

#[test]
fn draft14_skip_routes_auto_skip_npu_loads_gpu_or_cpu_no_probe() {
    let skip_npu = 1 << ROAR_ROUTE_NPU;

    // GPU available -> loads GPU, zero NPU loads and zero probe_calls.
    let state_g = SimNpuState::new();
    let eng_g = Box::into_raw(
        engine_load_with_factory_full(
            Arc::new(SimFactory {
                state: Arc::clone(&state_g),
            }),
            Path::new("/tmp/sim-skip-npu-gpu.gguf"),
            Route::Auto,
            2,
            100,
            Duration::from_millis(20),
            -1,
            None,
            skip_npu,
        )
        .expect("load sim engine"),
    );
    assert_eq!(unsafe { roar_active_route(eng_g) }, ROAR_ROUTE_GPU);
    let (stg, mut resg) = run_clip(eng_g, &speech(1600));
    assert_eq!(stg, ROAR_OK);
    assert_eq!(resg.route, ROAR_ROUTE_GPU);
    assert_eq!(resg.fell_back, 0);
    assert_eq!(state_g.npu_loads.load(Ordering::Acquire), 0);
    assert_eq!(state_g.probe_calls.load(Ordering::Acquire), 0);
    assert_eq!(state_g.gpu_loads.load(Ordering::Acquire), 1);
    unsafe {
        roar_result_free(&mut resg);
        roar_unload(eng_g);
    }

    // GPU unavailable -> loads CPU, zero NPU loads and zero probe_calls.
    let state_c = SimNpuState::new();
    state_c.gpu_unavailable.store(true, Ordering::Release);
    let eng_c = Box::into_raw(
        engine_load_with_factory_full(
            Arc::new(SimFactory {
                state: Arc::clone(&state_c),
            }),
            Path::new("/tmp/sim-skip-npu-cpu.gguf"),
            Route::Auto,
            2,
            100,
            Duration::from_millis(20),
            -1,
            None,
            skip_npu,
        )
        .expect("load sim engine"),
    );
    assert_eq!(unsafe { roar_active_route(eng_c) }, ROAR_ROUTE_CPU);
    let (stc, mut resc) = run_clip(eng_c, &speech(1600));
    assert_eq!(stc, ROAR_OK);
    assert_eq!(resc.route, ROAR_ROUTE_CPU);
    assert_eq!(resc.fell_back, 0);
    assert_eq!(state_c.npu_loads.load(Ordering::Acquire), 0);
    assert_eq!(state_c.probe_calls.load(Ordering::Acquire), 0);
    assert_eq!(state_c.gpu_loads.load(Ordering::Acquire), 1);
    assert_eq!(state_c.cpu_loads.load(Ordering::Acquire), 1);
    unsafe {
        roar_result_free(&mut resc);
        roar_unload(eng_c);
    }
}

#[test]
fn draft14_skip_routes_fixed_npu_ignores_skip_routes() {
    for &mask in &[1 << ROAR_ROUTE_GPU, 1 << ROAR_ROUTE_NPU] {
        let state = SimNpuState::new();
        for _ in 0..10 {
            state.push_outcomes([TakeOutcome::PartialLowVtcm]);
        }
        let eng = Box::into_raw(
            engine_load_with_factory_full(
                Arc::new(SimFactory {
                    state: Arc::clone(&state),
                }),
                Path::new("/tmp/sim-fixed-npu-skip.gguf"),
                Route::Npu,
                2,
                20,
                Duration::from_millis(20),
                -1,
                None,
                mask,
            )
            .expect("fixed NPU must ignore skip_routes"),
        );
        assert_eq!(unsafe { roar_active_route(eng) }, ROAR_ROUTE_NPU);
        let (st1, mut res1) = run_clip(eng, &speech(1600));
        assert_eq!(st1, ROAR_ERR_NPU_BUSY);
        assert_eq!(state.gpu_loads.load(Ordering::Acquire), 0);
        assert_eq!(state.cpu_loads.load(Ordering::Acquire), 0);

        state.outcomes.lock().unwrap().clear();
        let (st2, mut res2) = run_clip(eng, &speech(1600));
        assert_eq!(st2, ROAR_OK);
        assert_eq!(res2.route, ROAR_ROUTE_NPU);
        assert_eq!(state.gpu_loads.load(Ordering::Acquire), 0);
        assert_eq!(state.cpu_loads.load(Ordering::Acquire), 0);
        unsafe {
            roar_result_free(&mut res1);
            roar_result_free(&mut res2);
            roar_unload(eng);
        }
    }
}

#[test]
fn draft14_skip_routes_validation_rejects_invalid_masks() {
    let invalid_cases = [
        (Route::Auto, 1 << ROAR_ROUTE_AUTO),
        (Route::Auto, 1 << 4),
        (Route::Auto, -1),
        (
            Route::Auto,
            (1 << ROAR_ROUTE_NPU) | (1 << ROAR_ROUTE_GPU) | (1 << ROAR_ROUTE_CPU),
        ),
        (Route::Npu, 1 << ROAR_ROUTE_AUTO),
        (Route::Npu, 1 << 4),
        (Route::Npu, -1),
    ];
    for (route, mask) in invalid_cases {
        let state = SimNpuState::new();
        let err = engine_load_with_factory_full(
            Arc::new(SimFactory {
                state: Arc::clone(&state),
            }),
            Path::new("/tmp/sim-invalid-skip.gguf"),
            route,
            2,
            100,
            Duration::from_millis(20),
            -1,
            None,
            mask,
        )
        .err()
        .expect("invalid skip_routes must fail at load");
        assert_eq!(err.detail, DetailCode::InvalidUse, "route={route:?} mask=0x{mask:x}");
        assert_eq!(state.npu_loads.load(Ordering::Acquire), 0);
        assert_eq!(state.gpu_loads.load(Ordering::Acquire), 0);
        assert_eq!(state.cpu_loads.load(Ordering::Acquire), 0);
    }

    // Also verify C ABI roar_load rejects invalid skip_routes with ROAR_ERR_INVALID_USE.
    unsafe {
        let path = std::ffi::CString::new("/tmp/nonexistent.gguf").unwrap();
        let mut opts = RoarOptions::default();
        roar_options_init(&mut opts, size_of::<RoarOptions>());
        assert_eq!(opts.skip_routes, 0);
        opts.model_path = path.as_ptr();
        opts.route = ROAR_ROUTE_AUTO;
        opts.skip_routes = ROAR_SKIP_ROUTES_VALID_MASK;
        let mut out_eng: *mut RoarEngine = ptr::null_mut();
        assert_eq!(roar_load(&opts, &mut out_eng), ROAR_ERR_INVALID_USE);
        assert!(out_eng.is_null());
    }
}

#[test]
fn draft14_skip_routes_default_zero_preserves_npu_gpu_cpu_order() {
    // When NPU is unavailable and skip_routes == 0, AUTO tries NPU -> GPU first.
    let state_g = SimNpuState::new();
    state_g.npu_unavailable.store(true, Ordering::Release);
    let eng_g = Box::into_raw(
        engine_load_with_factory_full(
            Arc::new(SimFactory {
                state: Arc::clone(&state_g),
            }),
            Path::new("/tmp/sim-default-gpu.gguf"),
            Route::Auto,
            2,
            100,
            Duration::from_millis(20),
            -1,
            None,
            0,
        )
        .expect("load sim engine"),
    );
    assert_eq!(unsafe { roar_active_route(eng_g) }, ROAR_ROUTE_GPU);
    assert_eq!(state_g.npu_loads.load(Ordering::Acquire), 1);
    assert_eq!(state_g.gpu_loads.load(Ordering::Acquire), 1);
    assert_eq!(state_g.cpu_loads.load(Ordering::Acquire), 0);
    unsafe {
        roar_unload(eng_g);
    }

    // When both NPU and GPU are unavailable and skip_routes == 0, AUTO tries NPU -> GPU -> CPU.
    let state_c = SimNpuState::new();
    state_c.npu_unavailable.store(true, Ordering::Release);
    state_c.gpu_unavailable.store(true, Ordering::Release);
    let eng_c = Box::into_raw(
        engine_load_with_factory_full(
            Arc::new(SimFactory {
                state: Arc::clone(&state_c),
            }),
            Path::new("/tmp/sim-default-cpu.gguf"),
            Route::Auto,
            2,
            100,
            Duration::from_millis(20),
            -1,
            None,
            0,
        )
        .expect("load sim engine"),
    );
    assert_eq!(unsafe { roar_active_route(eng_c) }, ROAR_ROUTE_CPU);
    assert_eq!(state_c.npu_loads.load(Ordering::Acquire), 1);
    assert_eq!(state_c.gpu_loads.load(Ordering::Acquire), 1);
    assert_eq!(state_c.cpu_loads.load(Ordering::Acquire), 1);
    unsafe {
        roar_unload(eng_c);
    }
}
