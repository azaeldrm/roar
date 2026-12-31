use std::collections::VecDeque;
use std::ffi::{c_char, c_void, CStr, CString};
use std::mem::{offset_of, size_of};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

use roar_core::audio::{merge_chunk_texts, split_offline};
use roar_core::cancel::CancelCheck;
use roar_core::catalog::{model_find_by_file_name, model_find_by_size};
use roar_core::gguf::{verify_gguf, GgufFile, GgufSummary};
use roar_core::{
    Canceller, DetailCode, LeaseStats, RoarError, RoarResult, Route, RunOptions, SpeechBackend,
    SpeechModel,
};
#[cfg(feature = "vulkan")]
use roar_core::BackendKind;
use roar_cpu::CpuBackend;

use crate::log::{log_info, log_warn};
use crate::types::{
    copy_field_if_present, init_sized_with_default, write_sized_struct, RoarHardwareEvent,
    RoarHardwareFn, RoarModelInfo, RoarOptions, RoarResult as CRoarResult, RoarTranscribeParams,
    ROAR_ERR_CANCELLED, ROAR_ERR_ENGINE_BUSY, ROAR_ERR_HARDWARE_FAILED, ROAR_ERR_INPUT,
    ROAR_ERR_INTERNAL, ROAR_ERR_INVALID_USE, ROAR_ERR_NPU_BUSY,
    ROAR_ERR_TIMEOUT, ROAR_EVENT_FELL_BACK, ROAR_EVENT_NPU_DROPPED, ROAR_EVENT_RESUMED,
    ROAR_EVENT_RETURNED, ROAR_EVENT_WAITING, ROAR_EVENT_YIELDED, ROAR_MAX_PIECE_SAMPLES, ROAR_OK,
    ROAR_REASON_APP_REQUEST, ROAR_REASON_NONE, ROAR_REASON_NOT_SUPPORTED, ROAR_REASON_NPU_BUSY,
    ROAR_REASON_NPU_FAILED, ROAR_ROUTE_AUTO, ROAR_ROUTE_CPU, ROAR_ROUTE_GPU, ROAR_ROUTE_NPU,
    ROAR_SAMPLE_RATE, ROAR_SKIP_ROUTES_VALID_MASK,
};
use crate::{clear_last_error, roar_next_job, sanitize_cstring, set_last_error};

/* ---- Model Factory Abstraction (production + simulated-NPU tests) ---- */

/// Default cooldown before a long multi-piece job that fell back from a busy NPU
/// retries returning to the NPU (Draft 7 Section 6 Rule 7).
pub const DEFAULT_NPU_RETRY_COOLDOWN: Duration = Duration::from_secs(5);

pub trait ModelFactory: Send + Sync {
    /// Loads a model for the concrete route (`Npu`, `Gpu`, or `Cpu`). Never called with `Auto`.
    fn load(&self, route: Route, threads: usize) -> RoarResult<Box<dyn SpeechModel>>;

    /// Optional non-destructive probe before swapping back to NPU mid-job.
    /// Returns `true` if NPU appears free to try (default: always try).
    fn is_npu_free(&self) -> bool {
        true
    }
}

struct ProductionModelFactory {
    model_path: PathBuf,
    dsp_lib_dir: Option<PathBuf>,
    #[cfg(feature = "vulkan")]
    pipeline_cache_dir: Option<PathBuf>,
    #[cfg(feature = "vulkan")]
    low_priority: bool,
    disable_vulkan: bool,
}

impl ModelFactory for ProductionModelFactory {
    fn load(&self, route: Route, threads: usize) -> RoarResult<Box<dyn SpeechModel>> {
        match route {
            Route::Cpu => {
                let gguf = GgufFile::open(&self.model_path)?;
                CpuBackend.load_gguf(gguf, threads)
            }
            Route::Gpu => {
                if self.disable_vulkan {
                    return Err(RoarError::not_supported("vulkan disabled by crash guard"));
                }
                #[cfg(feature = "vulkan")]
                {
                    if !roar_vulkan::VulkanBackend::is_available() {
                        return Err(RoarError::not_supported("vulkan unavailable"));
                    }
                    let gguf = GgufFile::open(&self.model_path)?;
                    let vk_cfg = roar_vulkan::VulkanConfig {
                        pipeline_cache_dir: self.pipeline_cache_dir.clone(),
                        low_priority: self.low_priority,
                        decoder_backend: BackendKind::Auto,
                    };
                    roar_vulkan::VulkanBackend::new(vk_cfg).load_gguf(gguf, threads)
                }
                #[cfg(not(feature = "vulkan"))]
                {
                    Err(RoarError::not_supported("vulkan backend not compiled in"))
                }
            }
            Route::Npu => {
                #[cfg(feature = "hexagon")]
                {
                    let transport = roar_hexagon::FastRpcTransport::open(
                        self.dsp_lib_dir.as_deref(),
                    )?;
                    let gguf = GgufFile::open(&self.model_path)?;
                    roar_hexagon::HexagonBackend::new(self.dsp_lib_dir.clone())
                        .load_with_transport(gguf, Arc::new(transport), threads)
                }
                #[cfg(not(feature = "hexagon"))]
                {
                    let _ = &self.dsp_lib_dir;
                    Err(RoarError::not_supported("hexagon backend not compiled in"))
                }
            }
            Route::Auto => Err(RoarError::invalid_use("ModelFactory::load called with Auto")),
        }
    }
    fn is_npu_free(&self) -> bool {
        #[cfg(feature = "hexagon")]
        {
            roar_hexagon::fastrpc::probe_npu_free(self.dsp_lib_dir.as_deref())
        }
        #[cfg(not(feature = "hexagon"))]
        {
            false
        }
    }
}

/* ---- Dedicated Hardware Event Dispatcher Thread (Section 4) ---- */

#[derive(Default)]
struct ListenerInner {
    func: Option<RoarHardwareFn>,
    user: usize,
    in_callback: bool,
}

struct ListenerState {
    inner: Mutex<ListenerInner>,
    cv: Condvar,
}

struct EventQueue {
    items: VecDeque<RoarHardwareEvent>,
    closed: bool,
}

struct EventDispatcher {
    queue: Arc<(Mutex<EventQueue>, Condvar)>,
    listener: Arc<ListenerState>,
    thread_id: Arc<OnceLock<ThreadId>>,
    handle: Mutex<Option<roar_core::raw_thread::RawThread>>,
}

struct ListenerCallbackGuard<'a>(&'a ListenerState);

impl Drop for ListenerCallbackGuard<'_> {
    fn drop(&mut self) {
        let mut lg = self.0.inner.lock().unwrap_or_else(|p| p.into_inner());
        lg.in_callback = false;
        self.0.cv.notify_all();
    }
}

impl EventDispatcher {
    fn new() -> RoarResult<Self> {
        let queue = Arc::new((
            Mutex::new(EventQueue {
                items: VecDeque::new(),
                closed: false,
            }),
            Condvar::new(),
        ));
        let listener = Arc::new(ListenerState {
            inner: Mutex::new(ListenerInner::default()),
            cv: Condvar::new(),
        });
        let thread_id = Arc::new(OnceLock::new());

        let q = Arc::clone(&queue);
        let l = Arc::clone(&listener);
        let tid_slot = Arc::clone(&thread_id);
        let handle = roar_core::raw_thread::RawThread::spawn(move || {
            let _ = tid_slot.set(thread::current().id());
            let (lock, cv) = &*q;
            loop {
                let event = {
                    let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
                    while guard.items.is_empty() && !guard.closed {
                        guard = cv.wait(guard).unwrap_or_else(|p| p.into_inner());
                    }
                    if guard.closed {
                        break;
                    }
                    guard.items.pop_front()
                };
                let Some(ev) = event else {
                    continue;
                };
                let (func, user) = {
                    let mut lg = l.inner.lock().unwrap_or_else(|p| p.into_inner());
                    let Some(f) = lg.func else {
                        continue;
                    };
                    lg.in_callback = true;
                    (f, lg.user)
                };
                let _cb_guard = ListenerCallbackGuard(&l);
                let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
                    func(&ev, user as *mut c_void);
                }));
            }
        })
        .map_err(|e| {
            RoarError::internal(format!("failed to spawn hardware event thread: {e}"))
        })?;

        Ok(Self {
            queue,
            listener,
            thread_id,
            handle: Mutex::new(Some(handle)),
        })
    }

    fn swap_listener(&self, func: Option<RoarHardwareFn>, user: *mut c_void) -> usize {
        let on_event_thread = self.thread_id.get() == Some(&thread::current().id());
        let mut lg = self.listener.inner.lock().unwrap_or_else(|p| p.into_inner());
        let prev_user = lg.user;
        lg.func = func;
        lg.user = user as usize;
        if !on_event_thread {
            while lg.in_callback {
                lg = self.listener.cv.wait(lg).unwrap_or_else(|p| p.into_inner());
            }
        }
        prev_user
    }

    fn set_listener(&self, func: Option<RoarHardwareFn>, user: *mut c_void) {
        let _ = self.swap_listener(func, user);
    }

    fn emit(&self, event_type: i32, route: Route, reason: i32, job: i64, waited_ms: f64) {
        let ev = RoarHardwareEvent {
            struct_size: size_of::<RoarHardwareEvent>(),
            event_type,
            route: route as i32,
            reason,
            job,
            waited_ms,
        };
        let (lock, cv) = &*self.queue;
        let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
        if !guard.closed {
            guard.items.push_back(ev);
            cv.notify_one();
        }
    }

    fn shutdown(&self) {
        let (lock, cv) = &*self.queue;
        {
            let mut guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            guard.closed = true;
            guard.items.clear();
            cv.notify_all();
        }
        if self.thread_id.get() == Some(&thread::current().id()) {
            if let Some(h) = self.handle.lock().unwrap_or_else(|p| p.into_inner()).take() {
                h.detach();
            }
            return;
        }
        let handle = self.handle.lock().unwrap_or_else(|p| p.into_inner()).take();
        if let Some(h) = handle {
            h.join();
        }
    }
}

/* ---- Owned ModelInfo storage ---- */

struct OwnedModelInfo {
    id: CString,
    name: CString,
    family: CString,
    license: CString,
    file_name: CString,
    sha256: CString,
    url: CString,
    memory_bytes: i64,
    size: u64,
    gpu: i32,
    hints: i32,
    strict: i32,
    npu: i32,
}

impl OwnedModelInfo {
    fn from_path_and_summary(
        model_path: &Path,
        summary: Option<&GgufSummary>,
        model_mem: u64,
        arch_name: &str,
        supports_vocab: bool,
        is_whisper: bool,
    ) -> Self {
        let file_name_str = model_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("");
        let stem = model_path
            .file_stem()
            .and_then(|n| n.to_str())
            .unwrap_or("model");

        let catalog_entry = model_find_by_file_name(file_name_str).or_else(|| {
            summary.and_then(|s| model_find_by_size(s.file_size))
        });

        let memory_bytes_u64 = if model_mem > 0 {
            model_mem
        } else {
            summary.map_or(0, |s| s.estimated_memory_bytes)
        };
        let memory_bytes = i64::try_from(memory_bytes_u64).unwrap_or(i64::MAX);

        if let Some(entry) = catalog_entry {
            Self {
                id: sanitize_cstring(entry.id),
                name: sanitize_cstring(entry.name),
                family: sanitize_cstring(entry.family),
                license: sanitize_cstring(entry.license),
                file_name: sanitize_cstring(entry.file_name),
                sha256: sanitize_cstring(entry.sha256),
                url: sanitize_cstring(entry.url),
                memory_bytes,
                size: entry.size,
                gpu: entry.gpu,
                hints: entry.hints,
                strict: entry.strict,
                npu: entry.npu,
            }
        } else {
            let family_str = summary.map_or_else(
                || match arch_name {
                    "whisper" => "whisper",
                    "cohere_v2" => "cohere",
                    "parakeet" => "parakeet",
                    other => other,
                },
                |s| s.family,
            );
            let file_size = summary
                .map(|s| s.file_size)
                .or_else(|| std::fs::metadata(model_path).ok().map(|m| m.len()))
                .unwrap_or(0);
            Self {
                id: sanitize_cstring(stem),
                name: sanitize_cstring(stem),
                family: sanitize_cstring(family_str),
                license: sanitize_cstring(""),
                file_name: sanitize_cstring(file_name_str),
                sha256: sanitize_cstring(""),
                url: sanitize_cstring(""),
                memory_bytes,
                size: file_size,
                gpu: 1,
                hints: i32::from(supports_vocab || is_whisper),
                strict: 0,
                npu: 0,
            }
        }
    }

    fn as_c(&self) -> RoarModelInfo {
        RoarModelInfo {
            struct_size: size_of::<RoarModelInfo>(),
            id: self.id.as_ptr(),
            name: self.name.as_ptr(),
            family: self.family.as_ptr(),
            license: self.license.as_ptr(),
            memory_bytes: self.memory_bytes,
            file_name: self.file_name.as_ptr(),
            size: self.size,
            sha256: self.sha256.as_ptr(),
            url: self.url.as_ptr(),
            gpu: self.gpu,
            hints: self.hints,
            strict: self.strict,
            npu: self.npu,
        }
    }
}

/* ---- RoarEngine State Machine ---- */

const ALL_FREE_BUSY_JOBS_TO_DROP: u32 = 3;

struct EngineState {
    closing: bool,
    active_job: i64,
    active_holds_hw: bool,
    active_route: Route,
    yield_requested: bool,
    hardware_yielded: bool,
    in_flight_yields: u32,
    consecutive_all_free_busy_jobs: u32,
    current_route: Route,
    was_fell_back: bool,
    npu_dropped: bool,
    listener_thread: Option<ThreadId>,
    last_npu_load_ms: Option<f64>,
    last_npu_piece_ms: Option<f64>,
}

struct LoadedModel {
    route: Route,
    model: Box<dyn SpeechModel>,
}

/// Default assumed NPU load/swap cost (ms) before any NPU load has been measured.
pub const DEFAULT_NPU_LOAD_MS: f64 = 2000.0;
/// Default assumed NPU per-piece inference cost (ms) before any NPU piece has completed.
pub const DEFAULT_NPU_PIECE_MS: f64 = 1000.0;
/// Hysteresis margin (ms) so borderline cases stay on fallback and clear wins return to NPU.
pub const DEFAULT_NPU_RETURN_MARGIN_MS: f64 = 750.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NpuReturnEstimate {
    pub remaining_weight: f64,
    pub stay_ms: f64,
    pub return_ms: f64,
    pub should_return: bool,
}

/// Estimates remaining piece work weight relative to a measured fallback piece.
/// - Whisper pads every piece to a full 30 s window, so each remaining piece has weight 1.0.
/// - Non-Whisper models scale with sample count relative to the measured piece with a 0.5x floor.
pub fn remaining_piece_weight(
    is_whisper: bool,
    remaining_sample_counts: &[usize],
    measured_piece_samples: usize,
) -> f64 {
    if remaining_sample_counts.is_empty() {
        return 0.0;
    }
    if is_whisper {
        return remaining_sample_counts.len() as f64;
    }
    let denom = measured_piece_samples.max(1) as f64;
    remaining_sample_counts
        .iter()
        .map(|&n| ((n as f64) / denom).max(0.5))
        .sum()
}

/// Cost-based Section 6 Rule 7 mid-job NPU return decision.
/// Returns `should_return = true` only when `stay_ms > return_ms + margin_ms`.
pub fn estimate_npu_return(
    remaining_weight: f64,
    fallback_piece_ms: f64,
    last_npu_load_ms: Option<f64>,
    last_npu_piece_ms: Option<f64>,
    margin_ms: f64,
) -> NpuReturnEstimate {
    if remaining_weight <= 0.0 || !fallback_piece_ms.is_finite() || fallback_piece_ms <= 0.0 {
        return NpuReturnEstimate {
            remaining_weight: remaining_weight.max(0.0),
            stay_ms: 0.0,
            return_ms: 0.0,
            should_return: false,
        };
    }
    let est_load = last_npu_load_ms
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(DEFAULT_NPU_LOAD_MS);
    let est_npu_piece = last_npu_piece_ms
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(DEFAULT_NPU_PIECE_MS);
    let stay_ms = remaining_weight * fallback_piece_ms;
    let return_ms = est_load + remaining_weight * est_npu_piece;
    let should_return = stay_ms > return_ms + margin_ms.max(0.0);
    NpuReturnEstimate {
        remaining_weight,
        stay_ms,
        return_ms,
        should_return,
    }
}

/// Opaque loaded engine handle implementing the Draft 6 state machine.
pub struct RoarEngine {
    factory: Arc<dyn ModelFactory>,
    requested_route: Route,
    skip_routes: i32,
    threads: usize,
    npu_wait_ms: u32,
    npu_retry_cooldown: Duration,
    npu_return_margin_ms: f64,
    is_whisper: bool,
    default_strict: bool,
    use_vocab: bool,
    model_info: OwnedModelInfo,
    model: Mutex<Option<LoadedModel>>,
    state: Mutex<EngineState>,
    cv: Condvar,
    canceller: Canceller,
    yield_flag: Arc<AtomicBool>,
    events: EventDispatcher,
}

unsafe impl Send for RoarEngine {}
unsafe impl Sync for RoarEngine {}

struct ActiveJobGuard<'a> {
    engine: &'a RoarEngine,
}

impl Drop for ActiveJobGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.engine.state.lock().unwrap_or_else(|p| p.into_inner());
        let job = st.active_job;
        let release_route = st.active_route;
        st.active_job = 0;
        st.active_holds_hw = false;
        st.listener_thread = None;
        if st.yield_requested && !st.hardware_yielded && !st.closing {
            st.hardware_yielded = true;
            self.engine.events.emit(
                ROAR_EVENT_YIELDED,
                release_route,
                ROAR_REASON_APP_REQUEST,
                job,
                0.0,
            );
        }
        self.engine.canceller.clear(job);
        self.engine.cv.notify_all();
    }
}

struct YieldWaitGuard<'a> {
    engine: &'a RoarEngine,
}

impl Drop for YieldWaitGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.engine.state.lock().unwrap_or_else(|p| p.into_inner());
        st.in_flight_yields = st.in_flight_yields.saturating_sub(1);
        self.engine.cv.notify_all();
    }
}

struct ListenerThreadGuard<'a> {
    engine: &'a RoarEngine,
}

impl Drop for ListenerThreadGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.engine.state.lock().unwrap_or_else(|p| p.into_inner());
        st.listener_thread = None;
    }
}

fn elapsed_ms(t0: Instant) -> f64 {
    t0.elapsed().as_secs_f64() * 1000.0
}

fn split_hints(hints: &str) -> Vec<String> {
    let mut terms = Vec::new();
    let mut at = 0usize;
    while at < hints.len() {
        let end = hints[at..].find(", ").map_or(hints.len(), |rel| at + rel);
        if end > at {
            terms.push(hints[at..end].to_string());
        }
        if end == hints.len() {
            break;
        }
        at = end + 2;
    }
    terms
}

fn format_whisper_prompt(hints: &str) -> Option<String> {
    let trimmed = hints.trim_end();
    if trimmed.is_empty() {
        return None;
    }
    let last = trimmed.as_bytes()[trimmed.len() - 1];
    if last == b'.' || last == b'!' || last == b'?' {
        Some(trimmed.to_string())
    } else {
        let mut out = String::with_capacity(trimmed.len() + 1);
        out.push_str(trimmed);
        out.push('.');
        Some(out)
    }
}

const SYSFS_CPU_METRICS: &[(&str, &str)] = &[
    ("cpuinfo_max_freq", "cpufreq/cpuinfo_max_freq"),
    ("scaling_max_freq", "cpufreq/scaling_max_freq"),
    ("cpu_capacity", "cpu_capacity"),
];

/// Probes Linux/Android sysfs per-core topology metrics directly (`cpu0..cpu{cores-1}`,
/// never listing `/sys/devices/system/cpu`) in priority order so metrics are never mixed:
///   1. `cpufreq/cpuinfo_max_freq`
///   2. `cpufreq/scaling_max_freq`
///   3. `cpu_capacity` (world-readable ARM EAS capacity)
pub fn probe_cpu_topology_from(cpu_root: &Path, cores: usize) -> (Vec<i64>, &'static str) {
    if cores == 0 {
        return (Vec::new(), "none");
    }
    for &(source, rel_path) in SYSFS_CPU_METRICS {
        let mut vals = Vec::with_capacity(cores);
        let mut all_ok = true;
        for i in 0..cores {
            let path = cpu_root.join(format!("cpu{i}")).join(rel_path);
            let parsed = std::fs::read_to_string(&path)
                .ok()
                .and_then(|s| s.trim().parse::<i64>().ok())
                .filter(|&v| v > 0);
            if let Some(v) = parsed {
                vals.push(v);
            } else {
                all_ok = false;
                break;
            }
        }
        if all_ok && vals.len() == cores {
            return (vals, source);
        }
    }
    (Vec::new(), "none")
}

/// Resolves default thread count from a sysfs CPU directory, falling back to
/// `cores.clamp(2, 6)` when no consistent per-core metric source is readable.
pub fn default_threads_from(cpu_root: &Path, cores: usize) -> (usize, &'static str) {
    if cores == 0 {
        return (4, "fallback");
    }
    let (metrics, source) = probe_cpu_topology_from(cpu_root, cores);
    if !metrics.is_empty() {
        let t = roar_core::audio::threads_for(&metrics, cores as i32);
        (t.max(1) as usize, source)
    } else {
        (cores.clamp(2, 6), "fallback")
    }
}

fn default_threads() -> (usize, &'static str) {
    let cores = thread::available_parallelism().map_or(0, |n| n.get());
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        default_threads_from(Path::new("/sys/devices/system/cpu"), cores)
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        if cores == 0 {
            (4, "fallback")
        } else {
            (cores.clamp(2, 6), "fallback")
        }
    }
}

fn validate_skip_routes(requested_route: Route, skip_routes: i32) -> RoarResult<i32> {
    if (skip_routes & !ROAR_SKIP_ROUTES_VALID_MASK) != 0 {
        return Err(RoarError::invalid_use(
            "skip_routes contains AUTO or unknown route bits",
        ));
    }
    if requested_route == Route::Auto {
        if skip_routes == ROAR_SKIP_ROUTES_VALID_MASK {
            return Err(RoarError::invalid_use(
                "skip_routes cannot skip all routes under AUTO",
            ));
        }
        Ok(skip_routes)
    } else {
        Ok(0)
    }
}

fn is_route_skipped(skip_routes: i32, r: Route) -> bool {
    let bit = 1_i32 << (r as i32);
    (skip_routes & bit) != 0
}

fn auto_candidates(skip_routes: i32) -> Vec<Route> {
    [Route::Npu, Route::Gpu, Route::Cpu]
        .into_iter()
        .filter(|&r| !is_route_skipped(skip_routes, r))
        .collect()
}

fn fallback_candidates(from: Route, skip_routes: i32) -> Vec<Route> {
    let base: &[Route] = match from {
        Route::Npu => &[Route::Gpu, Route::Cpu],
        Route::Gpu => &[Route::Cpu],
        Route::Cpu | Route::Auto => &[],
    };
    base.iter()
        .copied()
        .filter(|&r| !is_route_skipped(skip_routes, r))
        .collect()
}

fn load_fallback_chain(
    factory: &dyn ModelFactory,
    from: Route,
    threads: usize,
    skip_routes: i32,
) -> RoarResult<(Route, Box<dyn SpeechModel>)> {
    let candidates = fallback_candidates(from, skip_routes);
    let mut last_err = RoarError::hardware_failed("no usable fallback route available");
    for r in candidates {
        match factory.load(r, threads) {
            Ok(m) => return Ok((r, m)),
            Err(e) => {
                log_info(&format!("fallback route {:?} unavailable: {}", r, e.message));
                last_err = e;
            }
        }
    }
    Err(last_err)
}

/// Internal constructor used by tests to wrap a custom `ModelFactory` (e.g. simulated NPU)
/// as a `RoarEngine`. Hidden from `libroar.so` exports by `roar.map`.
pub fn engine_load_with_factory(
    factory: Arc<dyn ModelFactory>,
    model_path: &Path,
    requested_route: Route,
    threads: usize,
    npu_wait_ms: u32,
    strict_opt: i32,
    summary: Option<GgufSummary>,
) -> RoarResult<Box<RoarEngine>> {
    engine_load_with_factory_and_cooldown(
        factory,
        model_path,
        requested_route,
        threads,
        npu_wait_ms,
        DEFAULT_NPU_RETRY_COOLDOWN,
        strict_opt,
        summary,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn engine_load_with_factory_and_cooldown(
    factory: Arc<dyn ModelFactory>,
    model_path: &Path,
    requested_route: Route,
    threads: usize,
    npu_wait_ms: u32,
    npu_retry_cooldown: Duration,
    strict_opt: i32,
    summary: Option<GgufSummary>,
) -> RoarResult<Box<RoarEngine>> {
    engine_load_with_factory_full(
        factory,
        model_path,
        requested_route,
        threads,
        npu_wait_ms,
        npu_retry_cooldown,
        strict_opt,
        summary,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn engine_load_with_factory_full(
    factory: Arc<dyn ModelFactory>,
    model_path: &Path,
    requested_route: Route,
    threads: usize,
    npu_wait_ms: u32,
    npu_retry_cooldown: Duration,
    strict_opt: i32,
    summary: Option<GgufSummary>,
    skip_routes: i32,
) -> RoarResult<Box<RoarEngine>> {
    let effective_skip = validate_skip_routes(requested_route, skip_routes)?;
    let t0 = Instant::now();
    let (threads, thread_source) = if threads == 0 {
        default_threads()
    } else {
        (threads.clamp(1, 8), "explicit")
    };

    let (current_route, loaded_route, loaded_model, npu_dropped, was_fell_back, initial_npu_load_ms) =
        match requested_route {
            Route::Auto => {
                let candidates = auto_candidates(effective_skip);
                debug_assert!(!candidates.is_empty());
                if candidates[0] == Route::Npu {
                    let t_npu = Instant::now();
                    match factory.load(Route::Npu, threads) {
                        Ok(m) => (
                            Route::Npu,
                            Route::Npu,
                            m,
                            false,
                            false,
                            Some(elapsed_ms(t_npu)),
                        ),
                        Err(err) => {
                            let rest = &candidates[1..];
                            if rest.is_empty() {
                                return Err(err);
                            }
                            let is_busy = err.detail == DetailCode::NpuBusy;
                            let npu_dropped = !is_busy;
                            log_info(&format!(
                                "AUTO load: NPU unavailable ({:?}: {}); trying {:?}",
                                err.detail, err.message, rest
                            ));
                            let mut loaded = None;
                            let mut last_err = err;
                            for &r in rest {
                                match factory.load(r, threads) {
                                    Ok(m) => {
                                        loaded = Some((r, m));
                                        break;
                                    }
                                    Err(fb_err) => {
                                        log_info(&format!(
                                            "AUTO load: {:?} unavailable ({}); trying next",
                                            r, fb_err.message
                                        ));
                                        last_err = fb_err;
                                    }
                                }
                            }
                            let Some((fb_route, fb_model)) = loaded else {
                                return Err(last_err);
                            };
                            let cur = if is_busy { Route::Npu } else { fb_route };
                            (cur, fb_route, fb_model, npu_dropped, is_busy, None)
                        }
                    }
                } else {
                    let mut loaded = None;
                    let mut last_err =
                        RoarError::hardware_failed("no usable route available under AUTO");
                    for &r in &candidates {
                        match factory.load(r, threads) {
                            Ok(m) => {
                                loaded = Some((r, m));
                                break;
                            }
                            Err(fb_err) => {
                                log_info(&format!(
                                    "AUTO load: {:?} unavailable ({}); trying next",
                                    r, fb_err.message
                                ));
                                last_err = fb_err;
                            }
                        }
                    }
                    let Some((fb_route, fb_model)) = loaded else {
                        return Err(last_err);
                    };
                    (fb_route, fb_route, fb_model, false, false, None)
                }
            }
            Route::Npu => {
                let t_npu = Instant::now();
                match factory.load(Route::Npu, threads) {
                    Ok(m) => (
                        Route::Npu,
                        Route::Npu,
                        m,
                        false,
                        false,
                        Some(elapsed_ms(t_npu)),
                    ),
                    Err(err) => {
                        // On pinned NPU, NotSupported maps to HARDWARE_FAILED; Timeout stays TIMEOUT.
                        return Err(err);
                    }
                }
            }
            Route::Gpu => {
                let m = factory.load(Route::Gpu, threads)?;
                (Route::Gpu, Route::Gpu, m, false, false, None)
            }
            Route::Cpu => {
                let m = factory.load(Route::Cpu, threads)?;
                (Route::Cpu, Route::Cpu, m, false, false, None)
            }
        };

    let caps = loaded_model.capabilities();
    let use_vocab = !caps.is_whisper && caps.supports_vocabulary;
    let model_info = OwnedModelInfo::from_path_and_summary(
        model_path,
        summary.as_ref(),
        loaded_model.memory_bytes(),
        loaded_model.arch_name(),
        caps.supports_vocabulary,
        caps.is_whisper,
    );
    let default_strict = match strict_opt {
        0 => false,
        1 => true,
        _ => model_info.strict != 0,
    };

    let cpu_simd = roar_cpu::active_simd_name();
    log_info(&format!(
        "engine load: load_ms={:.1} model={} family={} requested={:?} route={:?} loaded={:?} detail={} threads={} topology={} cpu_simd={} npu_dropped={} vocab={} skip_routes=0x{:x}",
        elapsed_ms(t0),
        model_info.id.to_str().unwrap_or(""),
        model_info.family.to_str().unwrap_or(""),
        requested_route,
        current_route,
        loaded_route,
        loaded_model.route_detail(),
        threads,
        thread_source,
        cpu_simd,
        npu_dropped,
        i32::from(use_vocab),
        effective_skip
    ));

    let events = EventDispatcher::new()?;

    Ok(Box::new(RoarEngine {
        factory,
        requested_route,
        skip_routes: effective_skip,
        threads,
        npu_wait_ms,
        npu_retry_cooldown,
        npu_return_margin_ms: DEFAULT_NPU_RETURN_MARGIN_MS,
        is_whisper: caps.is_whisper,
        default_strict,
        use_vocab,
        model_info,
        model: Mutex::new(Some(LoadedModel {
            route: loaded_route,
            model: loaded_model,
        })),
        state: Mutex::new(EngineState {
            closing: false,
            active_job: 0,
            active_holds_hw: false,
            active_route: loaded_route,
            yield_requested: false,
            hardware_yielded: false,
            in_flight_yields: 0,
            consecutive_all_free_busy_jobs: 0,
            current_route,
            was_fell_back,
            npu_dropped,
            listener_thread: None,
            last_npu_load_ms: initial_npu_load_ms,
            last_npu_piece_ms: None,
        }),
        cv: Condvar::new(),
        canceller: Canceller::new(),
        yield_flag: Arc::new(AtomicBool::new(false)),
        events,
    }))
}

impl RoarEngine {
    /// Test helper (hidden from C ABI exports) to seed measured NPU load/piece timings
    /// for deterministic cost-based Rule 7 tests without sleeping seconds.
    pub fn set_npu_cost_estimates_for_test(&self, load_ms: Option<f64>, piece_ms: Option<f64>) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.last_npu_load_ms = load_ms;
        st.last_npu_piece_ms = piece_ms;
    }

    /// Pauses cleanly at a safe point if `yield_requested` is true, emitting `YIELDED` once
    /// and waking any caller waiting inside `roar_yield`. Returns `Err(Cancelled)` if cancelled
    /// or closing while paused (leaving `yield_requested` and `hardware_yielded` intact).
    fn pause_if_yielded(&self, job: i64, release_route: Route) -> Result<(), i32> {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if st.yield_requested {
            if !st.hardware_yielded {
                st.hardware_yielded = true;
                st.active_holds_hw = false;
                let ev_route = release_route;
                self.events
                    .emit(ROAR_EVENT_YIELDED, ev_route, ROAR_REASON_APP_REQUEST, job, 0.0);
                self.cv.notify_all();
            }
            while st.yield_requested && !st.closing && !self.canceller.is_cancelled(job) {
                st = self.cv.wait(st).unwrap_or_else(|p| p.into_inner());
            }
            if st.closing || self.canceller.is_cancelled(job) {
                return Err(ROAR_ERR_CANCELLED);
            }
            return Ok(());
        }
        if st.closing || self.canceller.is_cancelled(job) {
            return Err(ROAR_ERR_CANCELLED);
        }
        Ok(())
    }

    /// Marks hardware yielded right after a job's final piece/listener completes if a yield
    /// request arrived mid-piece or via `yield(0)` inside the listener.
    fn finalize_yield_if_requested(&self, job: i64, release_route: Route) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if st.yield_requested && !st.hardware_yielded {
            st.hardware_yielded = true;
            st.active_holds_hw = false;
            self.events.emit(
                ROAR_EVENT_YIELDED,
                release_route,
                ROAR_REASON_APP_REQUEST,
                job,
                0.0,
            );
            self.cv.notify_all();
        }
    }

    fn run_piece_with_retries(
        &self,
        model: &mut dyn SpeechModel,
        samples: &[f32],
        hints_in: &str,
        lang_in: &str,
        job: i64,
    ) -> (
        std::result::Result<roar_core::TranscribeOutput, RoarError>,
        LeaseStats,
        usize,
    ) {
        let mut hint_str = hints_in.to_string();
        let mut lang_str = lang_in.to_string();
        let mut total_stats = LeaseStats::default();
        let cancel = CancelCheck::new(Some(&self.canceller), job);

        loop {
            let lang_opt = if lang_str.is_empty() {
                None
            } else {
                Some(lang_str.as_str())
            };
            let terms;
            let prompt_storage;
            let (vocab_slice, prompt_opt, hint_count): (&[String], Option<&str>, usize) =
                if self.use_vocab {
                    terms = split_hints(&hint_str);
                    let n = terms.len();
                    (terms.as_slice(), None, n)
                } else {
                    prompt_storage = format_whisper_prompt(&hint_str);
                    let n = prompt_storage.as_ref().map_or(0, String::len);
                    (&[], prompt_storage.as_deref(), n)
                };

            let mut piece_stats = LeaseStats::default();
            let mut on_waiting = || {
                self.events.emit(
                    ROAR_EVENT_WAITING,
                    Route::Npu,
                    ROAR_REASON_NPU_BUSY,
                    job,
                    0.0,
                );
            };
            let mut opts = RunOptions {
                language: lang_opt,
                vocabulary: vocab_slice,
                prompt: prompt_opt,
                cancel,
                observer: None,
                npu_wait_ms: self.npu_wait_ms,
                yield_requested: Some(&self.yield_flag),
                on_npu_waiting: Some(&mut on_waiting),
                lease_stats: Some(&mut piece_stats),
                per_job_rule8_handled: true,
            };
            let res = model.transcribe(samples, &mut opts);

            total_stats.hardware_wait_ms += piece_stats.hardware_wait_ms;
            total_stats.npu_dropped |= piece_stats.npu_dropped;
            total_stats.saw_contention |= piece_stats.saw_contention;
            total_stats.all_tries_free_full_wait =
                (total_stats.all_tries_free_full_wait || piece_stats.all_tries_free_full_wait)
                    && !total_stats.saw_contention;

            if self.canceller.is_cancelled(job) {
                return (res, total_stats, hint_count);
            }
            let retry_code = match &res {
                Ok(out) => out.detail,
                Err(err) => err.detail,
            };
            if retry_code == DetailCode::InvalidUse && !hint_str.is_empty() {
                hint_str.clear();
                continue;
            }
            if retry_code == DetailCode::UnsupportedLanguage && !lang_str.is_empty() {
                lang_str.clear();
                continue;
            }
            return (res, total_stats, hint_count);
        }
    }

    fn execute_transcribe(
        &self,
        samples: &[f32],
        job: i64,
        hints: &str,
        initial_lang: &str,
        strict_opt: i32,
        listener: Option<crate::types::RoarTranscribeFn>,
        listener_user: *mut c_void,
    ) -> (i32, CRoarResult) {
        let t0 = Instant::now();
        let audio_ms = (samples.len() as f64 * 1000.0 / f64::from(ROAR_SAMPLE_RATE)).round() as i64;
        let mut out = CRoarResult {
            job,
            audio_ms,
            ..CRoarResult::default()
        };

        // Acquire single-job slot (no hidden queue).
        let (initial_route, pinned_dropped) = {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if st.closing {
                set_last_error("engine is closing");
                return (ROAR_ERR_INVALID_USE, out);
            }
            if st.active_job != 0 {
                set_last_error("engine is already running a job");
                return (ROAR_ERR_ENGINE_BUSY, out);
            }
            st.active_job = job;
            let dropped = st.npu_dropped
                && (self.requested_route == Route::Npu
                    || (self.requested_route == Route::Auto
                        && fallback_candidates(Route::Npu, self.skip_routes).is_empty()));
            (st.current_route, dropped)
        };
        let _job_guard = ActiveJobGuard { engine: self };

        if pinned_dropped {
            set_last_error("NPU was dropped after a fatal error; reload the engine");
            return (ROAR_ERR_HARDWARE_FAILED, out);
        }

        // Wait if engine was yielded before this job started.
        if let Err(st_code) = self.pause_if_yielded(job, initial_route) {
            set_last_error("job cancelled");
            out.total_ms = elapsed_ms(t0);
            return (st_code, out);
        }

        let effective_strict = match strict_opt {
            0 => false,
            1 => true,
            _ => self.default_strict,
        };

        // Split recordings longer than 30 s; keep <= 30 s as a single piece so
        // listener fires once with first_output_ms == total_ms.
        let is_single = samples.len() <= ROAR_MAX_PIECE_SAMPLES as usize;
        if is_single {
            let single = [(false, std::borrow::Cow::Borrowed(samples))];
            self.run_pieces_loop(
                t0,
                audio_ms,
                job,
                hints,
                initial_lang,
                listener,
                listener_user,
                &single,
                true,
            )
        } else {
            let split: Vec<(bool, std::borrow::Cow<'_, [f32]>)> =
                split_offline(samples, effective_strict)
                    .into_iter()
                    .map(|sp| (sp.piece.has_overlap, sp.pcm))
                    .collect();
            self.run_pieces_loop(
                t0,
                audio_ms,
                job,
                hints,
                initial_lang,
                listener,
                listener_user,
                &split,
                false,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_pieces_loop<'a>(
        &self,
        t0: Instant,
        audio_ms: i64,
        job: i64,
        hints: &str,
        initial_lang: &str,
        listener: Option<crate::types::RoarTranscribeFn>,
        listener_user: *mut c_void,
        pieces: &[(bool, std::borrow::Cow<'a, [f32]>)],
        is_single: bool,
    ) -> (i32, CRoarResult) {
        let mut out = CRoarResult {
            job,
            audio_ms,
            ..CRoarResult::default()
        };

        let total_pieces = pieces.len();
        let mut merged = String::new();
        let mut first_lang = String::new();
        let mut carried_lang = initial_lang.to_string();
        let mut total_wait_ms = 0.0f64;
        let mut swap_ms = 0.0f64;
        let mut mel_ms = 0.0f64;
        let mut enc_ms = 0.0f64;
        let mut dec_ms = 0.0f64;
        let mut first_output_ms = -1.0f64;
        let mut last_route = Route::Cpu;
        let mut last_route_detail = "CPU".to_string();
        let mut fell_back = false;
        let mut job_use_loaded_fallback = false;
        let mut fell_back_due_to_busy = false;
        let mut last_npu_retry_at: Option<Instant> = None;
        let mut fallback_piece_ms_sum = 0.0f64;
        let mut fallback_piece_samples_sum = 0usize;
        let mut fallback_piece_count = 0usize;
        let mut fallback_reason = ROAR_REASON_NONE;
        let mut stopped = false;
        let mut job_counted_all_free = false;

        let mut model_guard = self.model.lock().unwrap_or_else(|p| p.into_inner());

        for (piece_idx, (has_overlap, pcm)) in pieces.iter().enumerate() {
            let has_overlap = *has_overlap;
            // Safe point between pieces (piece 0 already passed pause_if_yielded).
            let release_r = {
                let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                st.active_route
            };
            if piece_idx > 0
                && let Err(st_code) = self.pause_if_yielded(job, release_r)
            {
                set_last_error("job cancelled");
                out.total_ms = elapsed_ms(t0);
                out.hardware_wait_ms = total_wait_ms;
                out.swap_ms = swap_ms;
                return (st_code, out);
            }

            // Cost-based Section 6 Rule 7: after cooldown on a multi-piece job that fell back
            // due to BUSY, compare expected stay cost vs swap+NPU cost for remaining pieces.
            if piece_idx > 0
                && fallback_piece_count > 0
                && self.requested_route == Route::Auto
                && job_use_loaded_fallback
                && fell_back_due_to_busy
                && let Some(last_try) = last_npu_retry_at
                && last_try.elapsed() >= self.npu_retry_cooldown
            {
                let (npu_dropped_now, last_load_ms, last_piece_ms) = {
                    let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                    (st.npu_dropped, st.last_npu_load_ms, st.last_npu_piece_ms)
                };
                if !npu_dropped_now {
                    let avg_fb_ms = fallback_piece_ms_sum / fallback_piece_count as f64;
                    let avg_fb_samples = fallback_piece_samples_sum / fallback_piece_count;
                    let remaining_lens: Vec<usize> =
                        pieces[piece_idx..].iter().map(|(_, p)| p.len()).collect();
                    let rem_weight =
                        remaining_piece_weight(self.is_whisper, &remaining_lens, avg_fb_samples);
                    let est = estimate_npu_return(
                        rem_weight,
                        avg_fb_ms,
                        last_load_ms,
                        last_piece_ms,
                        self.npu_return_margin_ms,
                    );
                    let decision = if est.should_return { "return" } else { "stay" };
                    log_info(&format!(
                        "npu_return_check: remaining={} weight={:.2} stay_ms={:.1} return_ms={:.1} margin_ms={:.1} decision={}",
                        remaining_lens.len(),
                        est.remaining_weight,
                        est.stay_ms,
                        est.return_ms,
                        self.npu_return_margin_ms,
                        decision
                    ));
                    last_npu_retry_at = Some(Instant::now());
                    if est.should_return && self.factory.is_npu_free() {
                        job_use_loaded_fallback = false;
                    }
                }
            }

            // Inner loop allows retrying the exact same piece after yield/resume or fallback swap.
            loop {
                // Ensure the model loaded in memory matches `current_route` (Rule 7 swap-back).
                let (want_route, npu_dropped) = {
                    let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                    (st.current_route, st.npu_dropped)
                };
                let need_swap = if job_use_loaded_fallback {
                    model_guard.is_none()
                } else {
                    match model_guard.as_ref() {
                        Some(lm) => lm.route != want_route,
                        None => true,
                    }
                };
                if need_swap {
                    // Re-check yield before touching hardware for model load/swap (P1-4).
                    if let Err(st_code) = self.pause_if_yielded(job, want_route) {
                        set_last_error("job cancelled");
                        out.total_ms = elapsed_ms(t0);
                        out.hardware_wait_ms = total_wait_ms;
                        out.swap_ms = swap_ms;
                        return (st_code, out);
                    }
                    let prev_route = model_guard.as_ref().map(|lm| lm.route);
                    let t_swap = Instant::now();
                    // Drop the old copy FIRST so two copies never coexist in RAM.
                    *model_guard = None;
                    if want_route == Route::Npu
                        && npu_dropped
                        && (self.requested_route == Route::Npu
                            || (self.requested_route == Route::Auto
                                && fallback_candidates(Route::Npu, self.skip_routes).is_empty()))
                    {
                        set_last_error("NPU was dropped after a fatal error; reload the engine");
                        out.total_ms = elapsed_ms(t0);
                        out.hardware_wait_ms = total_wait_ms;
                        out.swap_ms = swap_ms;
                        return (ROAR_ERR_HARDWARE_FAILED, out);
                    }
                    // Mark hardware held BEFORE calling factory.load so yield_hardware never
                    // acknowledges YIELDED while a model is actively loading onto NPU/GPU (P1-4).
                    {
                        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                        if st.yield_requested {
                            continue;
                        }
                        st.active_route = want_route;
                        st.active_holds_hw = want_route == Route::Npu || want_route == Route::Gpu;
                    }
                    match self.factory.load(want_route, self.threads) {
                        Ok(m) => {
                            let dt = elapsed_ms(t_swap);
                            swap_ms += dt;
                            if want_route == Route::Npu {
                                let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                                st.last_npu_load_ms = Some(dt);
                            }
                            let from_route = prev_route.unwrap_or(want_route);
                            let reason = if want_route == Route::Npu {
                                "npu_return"
                            } else {
                                "route_reload"
                            };
                            log_info(&format!(
                                "route_swap: from={:?} to={:?} reason={} swap_ms={:.1}",
                                from_route, want_route, reason, dt
                            ));
                            *model_guard = Some(LoadedModel {
                                route: want_route,
                                model: m,
                            });
                        }
                        Err(load_err) => {
                            if want_route == Route::Npu
                                && self.requested_route == Route::Auto
                            {
                                let is_busy = load_err.detail == DetailCode::NpuBusy;
                                let is_not_sup = load_err.detail == DetailCode::NotSupported;
                                if fallback_candidates(Route::Npu, self.skip_routes).is_empty() {
                                    swap_ms += elapsed_ms(t_swap);
                                    if !is_busy {
                                        let reason = if is_not_sup {
                                            ROAR_REASON_NOT_SUPPORTED
                                        } else {
                                            ROAR_REASON_NPU_FAILED
                                        };
                                        let mut st =
                                            self.state.lock().unwrap_or_else(|p| p.into_inner());
                                        st.npu_dropped = true;
                                        self.events.emit(
                                            ROAR_EVENT_NPU_DROPPED,
                                            Route::Npu,
                                            reason,
                                            job,
                                            0.0,
                                        );
                                    }
                                    set_last_error(&load_err.message);
                                    out.total_ms = elapsed_ms(t0);
                                    out.hardware_wait_ms = total_wait_ms;
                                    out.swap_ms = swap_ms;
                                    let status = match load_err.detail {
                                        DetailCode::NpuBusy => ROAR_ERR_NPU_BUSY,
                                        DetailCode::Timeout => ROAR_ERR_TIMEOUT,
                                        _ => ROAR_ERR_HARDWARE_FAILED,
                                    };
                                    return (status, out);
                                }
                                let (fb_route, fb_model) = match load_fallback_chain(
                                    &*self.factory,
                                    Route::Npu,
                                    self.threads,
                                    self.skip_routes,
                                ) {
                                    Ok(pair) => pair,
                                    Err(fb_err) => {
                                        swap_ms += elapsed_ms(t_swap);
                                        set_last_error(&fb_err.message);
                                        out.total_ms = elapsed_ms(t0);
                                        out.hardware_wait_ms = total_wait_ms;
                                        out.swap_ms = swap_ms;
                                        return (ROAR_ERR_HARDWARE_FAILED, out);
                                    }
                                };
                                let dt = elapsed_ms(t_swap);
                                swap_ms += dt;
                                let swap_reason = if is_busy {
                                    "npu_busy"
                                } else if is_not_sup {
                                    "not_supported"
                                } else {
                                    "npu_failed"
                                };
                                log_info(&format!(
                                    "route_swap: from={:?} to={:?} reason={} swap_ms={:.1}",
                                    prev_route.unwrap_or(Route::Npu),
                                    fb_route,
                                    swap_reason,
                                    dt
                                ));
                                {
                                    let mut st =
                                        self.state.lock().unwrap_or_else(|p| p.into_inner());
                                    if is_busy {
                                        let was_already = st.was_fell_back;
                                        st.was_fell_back = true;
                                        fell_back = true;
                                        fell_back_due_to_busy = true;
                                        last_npu_retry_at = Some(Instant::now());
                                        fallback_reason = ROAR_REASON_NPU_BUSY;
                                        if !was_already {
                                            self.events.emit(
                                                ROAR_EVENT_FELL_BACK,
                                                fb_route,
                                                ROAR_REASON_NPU_BUSY,
                                                job,
                                                0.0,
                                            );
                                        }
                                    } else {
                                        st.npu_dropped = true;
                                        st.current_route = fb_route;
                                        st.was_fell_back = false;
                                        fell_back = true;
                                        fell_back_due_to_busy = false;
                                        last_npu_retry_at = None;
                                        fallback_reason = if is_not_sup {
                                            ROAR_REASON_NOT_SUPPORTED
                                        } else {
                                            ROAR_REASON_NPU_FAILED
                                        };
                                        self.events.emit(
                                            ROAR_EVENT_NPU_DROPPED,
                                            fb_route,
                                            fallback_reason,
                                            job,
                                            0.0,
                                        );
                                    }
                                }
                                *model_guard = Some(LoadedModel {
                                    route: fb_route,
                                    model: fb_model,
                                });
                                job_use_loaded_fallback = true;
                            } else {
                                swap_ms += elapsed_ms(t_swap);
                                if want_route == Route::Npu && load_err.detail != DetailCode::NpuBusy
                                {
                                    let mut st =
                                        self.state.lock().unwrap_or_else(|p| p.into_inner());
                                    st.npu_dropped = true;
                                    self.events.emit(
                                        ROAR_EVENT_NPU_DROPPED,
                                        Route::Npu,
                                        ROAR_REASON_NPU_FAILED,
                                        job,
                                        0.0,
                                    );
                                }
                                set_last_error(&load_err.message);
                                out.total_ms = elapsed_ms(t0);
                                out.hardware_wait_ms = total_wait_ms;
                                out.swap_ms = swap_ms;
                                let status = match load_err.detail {
                                    DetailCode::NpuBusy => ROAR_ERR_NPU_BUSY,
                                    DetailCode::Timeout => ROAR_ERR_TIMEOUT,
                                    _ => ROAR_ERR_HARDWARE_FAILED,
                                };
                                return (status, out);
                            }
                        }
                    }
                }

                let lm = model_guard.as_mut().expect("model loaded");
                let run_route = lm.route;
                let run_route_detail = lm.model.route_detail().to_string();
                {
                    let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                    if st.yield_requested {
                        drop(st);
                        if let Err(st_code) = self.pause_if_yielded(job, run_route) {
                            set_last_error("job cancelled");
                            out.total_ms = elapsed_ms(t0);
                            out.hardware_wait_ms = total_wait_ms;
                            out.swap_ms = swap_ms;
                            return (st_code, out);
                        }
                        continue;
                    }
                    st.active_route = run_route;
                    st.active_holds_hw = run_route != Route::Cpu;
                }

                let t_piece = Instant::now();
                let (res, stats, hint_count) = self.run_piece_with_retries(
                    lm.model.as_mut(),
                    pcm.as_ref(),
                    hints,
                    &carried_lang,
                    job,
                );
                let piece_wall_ms = elapsed_ms(t_piece);
                total_wait_ms += stats.hardware_wait_ms;

                match res {
                    Ok(piece_out) => {
                        let infer_ms = piece_out.timings.mel_ms
                            + piece_out.timings.encode_ms
                            + piece_out.timings.decode_ms;
                        let piece_ms = if infer_ms > 0.0 {
                            infer_ms
                        } else {
                            (piece_wall_ms - stats.hardware_wait_ms).max(0.0)
                        };
                        if run_route == Route::Npu {
                            let emit_returned = {
                                let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                                st.consecutive_all_free_busy_jobs = 0;
                                if piece_ms > 0.0 {
                                    st.last_npu_piece_ms = Some(piece_ms);
                                }
                                if st.was_fell_back {
                                    st.was_fell_back = false;
                                    true
                                } else {
                                    false
                                }
                            };
                            if emit_returned {
                                fell_back_due_to_busy = false;
                                last_npu_retry_at = None;
                                self.events.emit(
                                    ROAR_EVENT_RETURNED,
                                    Route::Npu,
                                    ROAR_REASON_NONE,
                                    job,
                                    stats.hardware_wait_ms,
                                );
                            }
                        } else if job_use_loaded_fallback && piece_ms > 0.0 {
                            fallback_piece_ms_sum += piece_ms;
                            fallback_piece_samples_sum += pcm.len();
                            fallback_piece_count += 1;
                        }

                        last_route = run_route;
                        last_route_detail = run_route_detail;
                        mel_ms += piece_out.timings.mel_ms;
                        enc_ms += piece_out.timings.encode_ms;
                        dec_ms += piece_out.timings.decode_ms;

                        if !is_single {
                            log_info(&format!(
                                "piece={}/{} route={:?} detail={} mel_ms={:.1} enc_ms={:.1} dec_ms={:.1}",
                                piece_idx + 1,
                                total_pieces,
                                run_route,
                                last_route_detail,
                                piece_out.timings.mel_ms,
                                piece_out.timings.encode_ms,
                                piece_out.timings.decode_ms
                            ));
                        }

                        if let Some(ref l) = piece_out.language
                            && !l.is_empty()
                            && first_lang.is_empty()
                        {
                            first_lang = l.clone();
                            carried_lang = l.clone();
                        }

                        if piece_idx == 0 {
                            merged = piece_out.text;
                        } else {
                            merged = merge_chunk_texts(&merged, &piece_out.text, has_overlap, hints);
                        }

                        if piece_out.detail != DetailCode::Ok {
                            log_warn(&format!(
                                "transcribe_run: {}, {} samples, hints {}",
                                piece_out.detail.as_str(),
                                pcm.len(),
                                hint_count
                            ));
                        }

                        let now_ms = elapsed_ms(t0);
                        if first_output_ms < 0.0 {
                            first_output_ms = now_ms;
                        }

                        if let Some(cb) = listener {
                            {
                                let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                                st.listener_thread = Some(thread::current().id());
                            }
                            let _lguard = ListenerThreadGuard { engine: self };
                            let committed_c = sanitize_cstring(&merged);
                            let empty_c = CString::new("").unwrap();
                            let cont = catch_unwind(AssertUnwindSafe(|| unsafe {
                                cb(committed_c.as_ptr(), empty_c.as_ptr(), listener_user)
                            }))
                            .unwrap_or(0);
                            if cont == 0 {
                                stopped = true;
                            }
                        }

                        if is_single || stopped {
                            self.finalize_yield_if_requested(job, run_route);
                        }
                        break; // piece succeeded
                    }
                    Err(err) => {
                        // Cancel/closing always wins over fallback.
                        let is_closing = self
                            .state
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .closing;
                        if is_closing
                            || err.detail == DetailCode::Cancelled
                            || self.canceller.is_cancelled(job)
                        {
                            set_last_error("job cancelled");
                            out.total_ms = elapsed_ms(t0);
                            out.hardware_wait_ms = total_wait_ms;
                            out.swap_ms = swap_ms;
                            return (ROAR_ERR_CANCELLED, out);
                        }

                        // Yield interrupted an NPU busy-wait: pause cleanly and retry this same piece.
                        if err.detail == DetailCode::NpuBusy
                            && self.yield_flag.load(Ordering::Acquire)
                        {
                            if let Err(st_code) = self.pause_if_yielded(job, run_route) {
                                set_last_error("job cancelled");
                                out.total_ms = elapsed_ms(t0);
                                out.hardware_wait_ms = total_wait_ms;
                                out.swap_ms = swap_ms;
                                return (st_code, out);
                            }
                            continue;
                        }

                        // Rule 8 engine-level 3-job all-free busy tracker (once per public job).
                        let mut rule8_escalated = false;
                        if run_route == Route::Npu && err.detail == DetailCode::NpuBusy {
                            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                            if stats.saw_contention {
                                st.consecutive_all_free_busy_jobs = 0;
                            } else if stats.all_tries_free_full_wait && !job_counted_all_free {
                                job_counted_all_free = true;
                                st.consecutive_all_free_busy_jobs += 1;
                                if st.consecutive_all_free_busy_jobs >= ALL_FREE_BUSY_JOBS_TO_DROP {
                                    rule8_escalated = true;
                                }
                            }
                        }

                        // NPU BROKEN / Timeout / NotSupported (or Rule 8 escalation).
                        if run_route == Route::Npu
                            && (stats.npu_dropped
                                || rule8_escalated
                                || matches!(
                                    err.detail,
                                    DetailCode::HardwareFailed
                                        | DetailCode::Timeout
                                        | DetailCode::NotSupported
                                ))
                        {
                            let reason = if err.detail == DetailCode::NotSupported {
                                ROAR_REASON_NOT_SUPPORTED
                            } else {
                                ROAR_REASON_NPU_FAILED
                            };
                            let can_fallback = self.requested_route == Route::Auto
                                && !fallback_candidates(Route::Npu, self.skip_routes).is_empty();
                            if can_fallback {
                                let t_swap = Instant::now();
                                *model_guard = None; // drop NPU copy first
                                let (fb_route, fb_model) = match load_fallback_chain(
                                    &*self.factory,
                                    Route::Npu,
                                    self.threads,
                                    self.skip_routes,
                                ) {
                                    Ok(pair) => pair,
                                    Err(fb_err) => {
                                        swap_ms += elapsed_ms(t_swap);
                                        {
                                            let mut st = self
                                                .state
                                                .lock()
                                                .unwrap_or_else(|p| p.into_inner());
                                            st.npu_dropped = true;
                                        }
                                        self.events.emit(
                                            ROAR_EVENT_NPU_DROPPED,
                                            Route::Npu,
                                            reason,
                                            job,
                                            stats.hardware_wait_ms,
                                        );
                                        set_last_error(&fb_err.message);
                                        out.total_ms = elapsed_ms(t0);
                                        out.hardware_wait_ms = total_wait_ms;
                                        out.swap_ms = swap_ms;
                                        return (ROAR_ERR_HARDWARE_FAILED, out);
                                    }
                                };
                                let dt = elapsed_ms(t_swap);
                                swap_ms += dt;
                                let swap_reason = if err.detail == DetailCode::NotSupported {
                                    "not_supported"
                                } else {
                                    "npu_failed"
                                };
                                log_info(&format!(
                                    "route_swap: from={:?} to={:?} reason={} swap_ms={:.1}",
                                    run_route, fb_route, swap_reason, dt
                                ));
                                {
                                    let mut st =
                                        self.state.lock().unwrap_or_else(|p| p.into_inner());
                                    st.npu_dropped = true;
                                    st.current_route = fb_route;
                                    st.was_fell_back = false;
                                }
                                fell_back = true;
                                fell_back_due_to_busy = false;
                                last_npu_retry_at = None;
                                fallback_reason = reason;
                                self.events.emit(
                                    ROAR_EVENT_NPU_DROPPED,
                                    fb_route,
                                    reason,
                                    job,
                                    stats.hardware_wait_ms,
                                );
                                *model_guard = Some(LoadedModel {
                                    route: fb_route,
                                    model: fb_model,
                                });
                                job_use_loaded_fallback = true;
                                continue; // retry this same piece on fallback
                            } else {
                                {
                                    let mut st =
                                        self.state.lock().unwrap_or_else(|p| p.into_inner());
                                    st.npu_dropped = true;
                                }
                                self.events.emit(
                                    ROAR_EVENT_NPU_DROPPED,
                                    Route::Npu,
                                    reason,
                                    job,
                                    stats.hardware_wait_ms,
                                );
                                set_last_error(&err.message);
                                out.total_ms = elapsed_ms(t0);
                                out.hardware_wait_ms = total_wait_ms;
                                out.swap_ms = swap_ms;
                                let status = if err.detail == DetailCode::Timeout {
                                    ROAR_ERR_TIMEOUT
                                } else {
                                    ROAR_ERR_HARDWARE_FAILED
                                };
                                return (status, out);
                            }
                        }

                        // NPU BUSY (wait limit exhausted).
                        if run_route == Route::Npu && err.detail == DetailCode::NpuBusy {
                            let can_fallback = self.requested_route == Route::Auto
                                && !fallback_candidates(Route::Npu, self.skip_routes).is_empty();
                            if can_fallback {
                                let t_swap = Instant::now();
                                *model_guard = None; // drop NPU copy first
                                let (fb_route, fb_model) = match load_fallback_chain(
                                    &*self.factory,
                                    Route::Npu,
                                    self.threads,
                                    self.skip_routes,
                                ) {
                                    Ok(pair) => pair,
                                    Err(fb_err) => {
                                        swap_ms += elapsed_ms(t_swap);
                                        set_last_error(&fb_err.message);
                                        out.total_ms = elapsed_ms(t0);
                                        out.hardware_wait_ms = total_wait_ms;
                                        out.swap_ms = swap_ms;
                                        return (ROAR_ERR_HARDWARE_FAILED, out);
                                    }
                                };
                                let dt = elapsed_ms(t_swap);
                                swap_ms += dt;
                                log_info(&format!(
                                    "route_swap: from={:?} to={:?} reason=npu_busy swap_ms={:.1}",
                                    run_route, fb_route, dt
                                ));
                                let emit_fb = {
                                    let mut st =
                                        self.state.lock().unwrap_or_else(|p| p.into_inner());
                                    // Rule 7: current_route STAYS Route::Npu!
                                    let was_already = st.was_fell_back;
                                    st.was_fell_back = true;
                                    !was_already
                                };
                                fell_back = true;
                                fell_back_due_to_busy = true;
                                last_npu_retry_at = Some(Instant::now());
                                fallback_reason = ROAR_REASON_NPU_BUSY;
                                if emit_fb {
                                    self.events.emit(
                                        ROAR_EVENT_FELL_BACK,
                                        fb_route,
                                        ROAR_REASON_NPU_BUSY,
                                        job,
                                        stats.hardware_wait_ms,
                                    );
                                }
                                *model_guard = Some(LoadedModel {
                                    route: fb_route,
                                    model: fb_model,
                                });
                                job_use_loaded_fallback = true;
                                continue; // retry this same piece on fallback
                            } else {
                                set_last_error(&err.message);
                                out.total_ms = elapsed_ms(t0);
                                out.hardware_wait_ms = total_wait_ms;
                                out.swap_ms = swap_ms;
                                return (ROAR_ERR_NPU_BUSY, out);
                            }
                        }

                        // Any other error.
                        set_last_error(&err.message);
                        out.total_ms = elapsed_ms(t0);
                        out.hardware_wait_ms = total_wait_ms;
                        out.swap_ms = swap_ms;
                        return (err.status() as i32, out);
                    }
                }
            }

            if stopped {
                break;
            }
        }

        // If multi-piece finished with a pending yield request, release & emit YIELDED now.
        if !is_single && !stopped {
            self.finalize_yield_if_requested(job, last_route);
        }

        let total_ms = elapsed_ms(t0);
        if is_single || first_output_ms < 0.0 {
            first_output_ms = total_ms;
        }

        let out_lang = if !first_lang.is_empty() {
            Some(first_lang)
        } else if !carried_lang.is_empty() {
            Some(carried_lang)
        } else {
            None
        };

        log_info(&format!(
            "transcribe: audio={:.2}s route={:?} detail={} threads={} fell_back={} wait_ms={:.1} swap_ms={:.1} mel_ms={:.1} enc_ms={:.1} dec_ms={:.1} total_ms={:.1} stopped={}",
            audio_ms as f64 / 1000.0,
            last_route,
            last_route_detail,
            self.threads,
            i32::from(fell_back),
            total_wait_ms,
            swap_ms,
            mel_ms,
            enc_ms,
            dec_ms,
            total_ms,
            i32::from(stopped)
        ));

        clear_last_error();
        out.route = last_route as i32;
        out.fell_back = i32::from(fell_back);
        out.fallback_reason = fallback_reason;
        out.hardware_wait_ms = total_wait_ms;
        out.first_output_ms = first_output_ms;
        out.total_ms = total_ms;
        out.stopped = i32::from(stopped);
        out.text = sanitize_cstring(&merged).into_raw();
        out.language = out_lang
            .as_deref()
            .filter(|s| !s.is_empty())
            .map_or(ptr::null_mut(), |s| sanitize_cstring(s).into_raw());
        out.route_detail = sanitize_cstring(&last_route_detail).into_raw();
        out.mel_ms = mel_ms;
        out.encode_ms = enc_ms;
        out.decode_ms = dec_ms;
        out.swap_ms = swap_ms;
        (ROAR_OK, out)
    }

    pub fn yield_hardware(&self, timeout_ms: i32) -> i32 {
        if timeout_ms < 0 {
            set_last_error("timeout_ms must be >= 0");
            return ROAR_ERR_INVALID_USE;
        }
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if st.closing {
            set_last_error("engine is closed");
            return ROAR_ERR_INVALID_USE;
        }

        // Re-entrant call from inside the engine's own job listener (Section 2).
        if st.listener_thread == Some(thread::current().id()) {
            if timeout_ms != 0 {
                set_last_error("yieldHardware with non-zero timeout is invalid inside job listener");
                return ROAR_ERR_INVALID_USE;
            }
            if st.hardware_yielded {
                clear_last_error();
                return ROAR_OK;
            }
            st.yield_requested = true;
            self.yield_flag.store(true, Ordering::Release);
            set_last_error("yield requested; hardware will be released at next safe point");
            return ROAR_ERR_TIMEOUT;
        }

        // Idempotent when already yielded (no duplicate YIELDED event).
        if st.hardware_yielded {
            clear_last_error();
            return ROAR_OK;
        }

        st.yield_requested = true;
        self.yield_flag.store(true, Ordering::Release);

        // Idle: free immediately (emit under state lock to preserve YIELDED/RESUMED ordering).
        if st.active_job == 0 {
            st.hardware_yielded = true;
            let ev_route = st.current_route;
            self.events
                .emit(ROAR_EVENT_YIELDED, ev_route, ROAR_REASON_APP_REQUEST, 0, 0.0);
            clear_last_error();
            return ROAR_OK;
        }

        // Running on CPU or already paused at a safe point (holds neither NPU nor GPU).
        if !st.active_holds_hw {
            st.hardware_yielded = true;
            let ev_route = st.active_route;
            let ev_job = st.active_job;
            self.events.emit(
                ROAR_EVENT_YIELDED,
                ev_route,
                ROAR_REASON_APP_REQUEST,
                ev_job,
                0.0,
            );
            clear_last_error();
            return ROAR_OK;
        }

        if timeout_ms == 0 {
            set_last_error("yield requested; hardware still busy");
            return ROAR_ERR_TIMEOUT;
        }

        st.in_flight_yields += 1;
        drop(st);
        let _yield_guard = YieldWaitGuard { engine: self };

        let deadline = Instant::now() + Duration::from_millis(timeout_ms as u64);
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        while !st.hardware_yielded && !st.closing {
            let now = Instant::now();
            if now >= deadline {
                set_last_error("timed out waiting for hardware to yield");
                return ROAR_ERR_TIMEOUT;
            }
            let (next_st, _) = self
                .cv
                .wait_timeout(st, deadline.saturating_duration_since(now))
                .unwrap_or_else(|p| p.into_inner());
            st = next_st;
        }
        if st.closing {
            set_last_error("engine closed while waiting to yield");
            return ROAR_ERR_INVALID_USE;
        }
        clear_last_error();
        ROAR_OK
    }

    pub fn resume_hardware(&self) -> i32 {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if st.closing {
            set_last_error("engine is closed");
            return ROAR_ERR_INVALID_USE;
        }
        let was_yielded = st.hardware_yielded;
        let was_requested = st.yield_requested;
        let ev_route = st.current_route;
        let ev_job = st.active_job;
        st.yield_requested = false;
        st.hardware_yielded = false;
        self.yield_flag.store(false, Ordering::Release);
        if was_requested || was_yielded {
            self.cv.notify_all();
        }
        // Emit under state lock to preserve YIELDED/RESUMED ordering.
        if was_yielded {
            self.events.emit(
                ROAR_EVENT_RESUMED,
                ev_route,
                ROAR_REASON_APP_REQUEST,
                ev_job,
                0.0,
            );
        }
        clear_last_error();
        ROAR_OK
    }

    pub fn cancel(&self, job: i64) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if st.active_job != 0 && (job == 0 || job == st.active_job) {
            self.canceller.cancel(st.active_job);
            self.cv.notify_all();
        } else if job != 0 {
            self.canceller.cancel(job);
        }
        let _ = &mut *st;
    }

    pub fn route(&self) -> Route {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .current_route
    }

    pub fn is_hardware_yielded(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .hardware_yielded
    }

    pub fn model_info_c(&self) -> RoarModelInfo {
        self.model_info.as_c()
    }

    pub fn model_info_owned(
        &self,
    ) -> (
        &str,
        &str,
        &str,
        &str,
        i64,
        &str,
        u64,
        &str,
        &str,
        bool,
        bool,
        bool,
        bool,
    ) {
        let m = &self.model_info;
        (
            m.id.to_str().unwrap_or(""),
            m.name.to_str().unwrap_or(""),
            m.family.to_str().unwrap_or(""),
            m.license.to_str().unwrap_or(""),
            m.memory_bytes,
            m.file_name.to_str().unwrap_or(""),
            m.size,
            m.sha256.to_str().unwrap_or(""),
            m.url.to_str().unwrap_or(""),
            m.gpu != 0,
            m.hints != 0,
            m.strict != 0,
            m.npu != 0,
        )
    }

    #[cfg(feature = "jni")]
    pub(crate) fn swap_hardware_listener(
        &self,
        func: Option<RoarHardwareFn>,
        user: *mut c_void,
    ) -> usize {
        self.events.swap_listener(func, user)
    }

    pub fn set_hardware_listener(&self, func: Option<RoarHardwareFn>, user: *mut c_void) {
        self.events.set_listener(func, user);
    }

    pub fn shutdown(&self) {
        {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.closing = true;
            if st.active_job != 0 {
                self.canceller.cancel(st.active_job);
            }
            self.cv.notify_all();
            let current = thread::current().id();
            while (st.active_job != 0 || st.in_flight_yields > 0)
                && st.listener_thread != Some(current)
            {
                st = self.cv.wait(st).unwrap_or_else(|p| p.into_inner());
            }
        }
        self.events.shutdown();
    }
}

/* ---- Struct unpacking helpers ---- */

fn unpack_options(src: *const RoarOptions) -> Option<RoarOptions> {
    if src.is_null() {
        return None;
    }
    let caller_size = unsafe { *(src as *const usize) };
    if caller_size < size_of::<usize>() {
        return None;
    }
    let mut dst = RoarOptions::default();
    let base = src as *const u8;
    unsafe {
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarOptions, model_path),
            &mut dst.model_path,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarOptions, route),
            &mut dst.route,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarOptions, threads),
            &mut dst.threads,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarOptions, low_priority),
            &mut dst.low_priority,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarOptions, npu_wait_ms),
            &mut dst.npu_wait_ms,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarOptions, dsp_lib_dir),
            &mut dst.dsp_lib_dir,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarOptions, pipeline_cache_dir),
            &mut dst.pipeline_cache_dir,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarOptions, strict),
            &mut dst.strict,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarOptions, disable_vulkan),
            &mut dst.disable_vulkan,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarOptions, skip_routes),
            &mut dst.skip_routes,
        );
    }
    dst.struct_size = size_of::<RoarOptions>();
    Some(dst)
}

fn unpack_transcribe_params(src: *const RoarTranscribeParams) -> Option<RoarTranscribeParams> {
    if src.is_null() {
        return None;
    }
    let caller_size = unsafe { *(src as *const usize) };
    if caller_size < size_of::<usize>() {
        return None;
    }
    let mut dst = RoarTranscribeParams::default();
    let base = src as *const u8;
    unsafe {
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarTranscribeParams, samples),
            &mut dst.samples,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarTranscribeParams, sample_count),
            &mut dst.sample_count,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarTranscribeParams, job),
            &mut dst.job,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarTranscribeParams, listener),
            &mut dst.listener,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarTranscribeParams, listener_user),
            &mut dst.listener_user,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarTranscribeParams, hints),
            &mut dst.hints,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarTranscribeParams, language),
            &mut dst.language,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarTranscribeParams, strict),
            &mut dst.strict,
        );
    }
    dst.struct_size = size_of::<RoarTranscribeParams>();
    Some(dst)
}

unsafe fn opt_cstr_to_pathbuf(p: *const c_char) -> Option<PathBuf> {
    if p.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(p) }
        .to_str()
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

/* ---- C ABI Functions ---- */

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_options_init(p: *mut RoarOptions, struct_size: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let defaults = RoarOptions::default();
        unsafe { init_sized_with_default(p, struct_size, &defaults) };
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_transcribe_params_init(
    p: *mut RoarTranscribeParams,
    struct_size: usize,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let defaults = RoarTranscribeParams::default();
        unsafe { init_sized_with_default(p, struct_size, &defaults) };
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_result_init(p: *mut CRoarResult, struct_size: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let defaults = CRoarResult::default();
        unsafe { init_sized_with_default(p, struct_size, &defaults) };
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_result_free(p: *mut CRoarResult) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if p.is_null() {
            return;
        }
        let sz = unsafe { (*p).struct_size };
        unsafe {
            if sz >= offset_of!(CRoarResult, text) + size_of::<*mut c_char>() && !(*p).text.is_null()
            {
                drop(CString::from_raw((*p).text));
                (*p).text = ptr::null_mut();
            }
            if sz >= offset_of!(CRoarResult, language) + size_of::<*mut c_char>()
                && !(*p).language.is_null()
            {
                drop(CString::from_raw((*p).language));
                (*p).language = ptr::null_mut();
            }
            if sz >= offset_of!(CRoarResult, route_detail) + size_of::<*mut c_char>()
                && !(*p).route_detail.is_null()
            {
                drop(CString::from_raw((*p).route_detail));
                (*p).route_detail = ptr::null_mut();
            }
        }
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_verify_model(model: *const c_char) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if model.is_null() {
            set_last_error("model path is NULL");
            return ROAR_ERR_INVALID_USE;
        }
        let c = unsafe { CStr::from_ptr(model) };
        let Ok(path_str) = c.to_str() else {
            set_last_error("model path is not valid UTF-8");
            return ROAR_ERR_INVALID_USE;
        };
        if path_str.is_empty() {
            set_last_error("model path is empty");
            return ROAR_ERR_INVALID_USE;
        }
        match verify_gguf(Path::new(path_str)) {
            Ok(_) => {
                clear_last_error();
                ROAR_OK
            }
            Err(err) => {
                set_last_error(&err.message);
                err.status() as i32
            }
        }
    }))
    .unwrap_or_else(|_| {
        set_last_error("unexpected internal error in roar_verify_model");
        ROAR_ERR_INTERNAL
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_load(
    p: *const RoarOptions,
    out: *mut *mut RoarEngine,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if !out.is_null() {
            unsafe {
                *out = ptr::null_mut();
            }
        }
        if out.is_null() {
            set_last_error("out pointer is NULL");
            return ROAR_ERR_INVALID_USE;
        }
        let Some(opts) = unpack_options(p) else {
            set_last_error("invalid options pointer or struct_size");
            return ROAR_ERR_INVALID_USE;
        };
        let Some(route) = Route::from_i32(opts.route) else {
            set_last_error("invalid route value");
            return ROAR_ERR_INVALID_USE;
        };
        if opts.npu_wait_ms < 0 {
            set_last_error("npu_wait_ms must be >= 0");
            return ROAR_ERR_INVALID_USE;
        }
        if !matches!(opts.strict, -1..=1) {
            set_last_error("strict must be -1, 0, or 1");
            return ROAR_ERR_INVALID_USE;
        }
        let effective_skip = match validate_skip_routes(route, opts.skip_routes) {
            Ok(v) => v,
            Err(err) => {
                set_last_error(&err.message);
                return err.status() as i32;
            }
        };
        if opts.model_path.is_null() {
            set_last_error("model_path is NULL");
            return ROAR_ERR_INVALID_USE;
        }
        let model_path_c = unsafe { CStr::from_ptr(opts.model_path) };
        let Ok(model_path_str) = model_path_c.to_str() else {
            set_last_error("model_path is not valid UTF-8");
            return ROAR_ERR_INVALID_USE;
        };
        if model_path_str.is_empty() {
            set_last_error("model_path is empty");
            return ROAR_ERR_INVALID_USE;
        }
        let model_path = PathBuf::from(model_path_str);
        let summary = match verify_gguf(&model_path) {
            Ok(s) => s,
            Err(err) => {
                log_warn(&format!("load failed: {}", err.detail.as_str()));
                set_last_error(&err.message);
                return err.status() as i32;
            }
        };

        let skip_gpu = route == Route::Auto && is_route_skipped(effective_skip, Route::Gpu);
        let skip_npu = route == Route::Auto && is_route_skipped(effective_skip, Route::Npu);
        let dsp_lib_dir = if skip_npu {
            None
        } else {
            unsafe { opt_cstr_to_pathbuf(opts.dsp_lib_dir) }
        };
        #[cfg(feature = "vulkan")]
        let pipeline_cache_dir = if skip_gpu {
            None
        } else {
            unsafe { opt_cstr_to_pathbuf(opts.pipeline_cache_dir) }
        };
        #[cfg(not(feature = "vulkan"))]
        let _ = unsafe { opt_cstr_to_pathbuf(opts.pipeline_cache_dir) };

        let factory = Arc::new(ProductionModelFactory {
            model_path: model_path.clone(),
            dsp_lib_dir,
            #[cfg(feature = "vulkan")]
            pipeline_cache_dir,
            #[cfg(feature = "vulkan")]
            low_priority: opts.low_priority != 0,
            disable_vulkan: opts.disable_vulkan != 0 || skip_gpu,
        });

        let wait_ms = opts.npu_wait_ms as u32;

        match engine_load_with_factory_full(
            factory,
            &model_path,
            route,
            opts.threads.max(0) as usize,
            wait_ms,
            DEFAULT_NPU_RETRY_COOLDOWN,
            opts.strict,
            Some(summary),
            effective_skip,
        ) {
            Ok(eng) => {
                clear_last_error();
                unsafe {
                    *out = Box::into_raw(eng);
                }
                ROAR_OK
            }
            Err(err) => {
                log_warn(&format!("load failed: {}", err.detail.as_str()));
                set_last_error(&err.message);
                err.status() as i32
            }
        }
    }))
    .unwrap_or_else(|_| {
        set_last_error("unexpected internal error in roar_load");
        ROAR_ERR_INTERNAL
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_unload(engine: *mut RoarEngine) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() {
            return;
        }
        let eng = unsafe { Box::from_raw(engine) };
        eng.shutdown();
        drop(eng);
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_get_model_info(
    engine: *const RoarEngine,
    out: *mut RoarModelInfo,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() || out.is_null() {
            set_last_error("null engine or model_info output buffer");
            return ROAR_ERR_INVALID_USE;
        }
        let info = unsafe { (*engine).model_info_c() };
        let st = unsafe { write_sized_struct(&info, out) };
        if st == ROAR_OK {
            clear_last_error();
        } else {
            set_last_error("invalid model_info struct_size");
        }
        st
    }))
    .unwrap_or_else(|_| {
        set_last_error("unexpected internal error in roar_get_model_info");
        ROAR_ERR_INTERNAL
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_transcribe(
    engine: *mut RoarEngine,
    p: *const RoarTranscribeParams,
    out: *mut CRoarResult,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() || out.is_null() {
            set_last_error("null engine or result output pointer");
            return ROAR_ERR_INVALID_USE;
        }
        let caller_out_size = unsafe { *(out as *const usize) };
        if caller_out_size < size_of::<usize>() {
            set_last_error("invalid result struct_size");
            return ROAR_ERR_INVALID_USE;
        }
        let Some(params) = unpack_transcribe_params(p) else {
            set_last_error("invalid transcribe params pointer or struct_size");
            return ROAR_ERR_INVALID_USE;
        };
        if params.sample_count > 0 && params.samples.is_null() {
            set_last_error("samples pointer is NULL with non-zero sample_count");
            return ROAR_ERR_INVALID_USE;
        }
        if params.sample_count == 0 {
            set_last_error("audio has 0 samples");
            return ROAR_ERR_INPUT;
        }
        if params.sample_count > i32::MAX as usize {
            set_last_error("sample_count exceeds maximum supported length");
            return ROAR_ERR_INPUT;
        }
        if !matches!(params.strict, -1..=1) {
            set_last_error("strict must be -1, 0, or 1");
            return ROAR_ERR_INVALID_USE;
        }
        let hints = if params.hints.is_null() {
            ""
        } else {
            match unsafe { CStr::from_ptr(params.hints).to_str() } {
                Ok(s) => s,
                Err(_) => {
                    set_last_error("hints is not valid UTF-8");
                    return ROAR_ERR_INVALID_USE;
                }
            }
        };
        let lang = if params.language.is_null() {
            ""
        } else {
            match unsafe { CStr::from_ptr(params.language).to_str() } {
                Ok(s) => s,
                Err(_) => {
                    set_last_error("language is not valid UTF-8");
                    return ROAR_ERR_INVALID_USE;
                }
            }
        };

        let samples = unsafe { slice::from_raw_parts(params.samples, params.sample_count) };
        if samples.iter().any(|x| x.is_nan()) {
            set_last_error("audio contains NaN samples");
            return ROAR_ERR_INPUT;
        }

        let job = if params.job == 0 {
            unsafe { roar_next_job() }
        } else {
            params.job
        };

        let eng = unsafe { &*engine };
        let (status, mut result) = eng.execute_transcribe(
            samples,
            job,
            hints,
            lang,
            params.strict,
            params.listener,
            params.listener_user,
        );

        let write_st = unsafe { write_sized_struct(&result, out) };
        if write_st != ROAR_OK {
            unsafe {
                roar_result_free(&mut result);
            }
            set_last_error("invalid result struct_size");
            return write_st;
        }
        // If caller passed a truncated struct that doesn't hold the owned string pointers,
        // free them so we never leak.
        unsafe {
            if caller_out_size < offset_of!(CRoarResult, text) + size_of::<*mut c_char>()
                && !result.text.is_null()
            {
                drop(CString::from_raw(result.text));
            }
            if caller_out_size < offset_of!(CRoarResult, language) + size_of::<*mut c_char>()
                && !result.language.is_null()
            {
                drop(CString::from_raw(result.language));
            }
            if caller_out_size < offset_of!(CRoarResult, route_detail) + size_of::<*mut c_char>()
                && !result.route_detail.is_null()
            {
                drop(CString::from_raw(result.route_detail));
            }
        }
        status
    }))
    .unwrap_or_else(|_| {
        set_last_error("unexpected internal error in roar_transcribe");
        ROAR_ERR_INTERNAL
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_cancel(engine: *mut RoarEngine, job: i64) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !engine.is_null() {
            unsafe {
                (*engine).cancel(job);
            }
        }
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_yield(engine: *mut RoarEngine, timeout_ms: i32) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() {
            set_last_error("engine is NULL");
            return ROAR_ERR_INVALID_USE;
        }
        unsafe { (*engine).yield_hardware(timeout_ms) }
    }))
    .unwrap_or_else(|_| {
        set_last_error("unexpected internal error in roar_yield");
        ROAR_ERR_INTERNAL
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_resume(engine: *mut RoarEngine) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() {
            set_last_error("engine is NULL");
            return ROAR_ERR_INVALID_USE;
        }
        unsafe { (*engine).resume_hardware() }
    }))
    .unwrap_or_else(|_| {
        set_last_error("unexpected internal error in roar_resume");
        ROAR_ERR_INTERNAL
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_hardware_listener_set(
    engine: *mut RoarEngine,
    func: Option<RoarHardwareFn>,
    user: *mut c_void,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !engine.is_null() {
            unsafe {
                (*engine).set_hardware_listener(func, user);
            }
        }
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_active_route(engine: *const RoarEngine) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() {
            ROAR_ROUTE_CPU
        } else {
            unsafe { (*engine).route() as i32 }
        }
    }))
    .unwrap_or(ROAR_ROUTE_CPU)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_is_hardware_yielded(engine: *const RoarEngine) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() {
            0
        } else {
            i32::from(unsafe { (*engine).is_hardware_yielded() })
        }
    }))
    .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_is_supported(route: i32, dsp_lib_dir: *const c_char) -> i32 {
    catch_unwind(AssertUnwindSafe(|| match route {
        ROAR_ROUTE_AUTO | ROAR_ROUTE_CPU => 1,
        ROAR_ROUTE_GPU => {
            #[cfg(feature = "vulkan")]
            {
                i32::from(roar_vulkan::VulkanBackend::is_available())
            }
            #[cfg(not(feature = "vulkan"))]
            {
                0
            }
        }
        ROAR_ROUTE_NPU => {
            #[cfg(feature = "hexagon")]
            {
                let dir = unsafe { opt_cstr_to_pathbuf(dsp_lib_dir) };
                i32::from(roar_hexagon::FastRpcTransport::open(dir.as_deref()).is_ok())
            }
            #[cfg(not(feature = "hexagon"))]
            {
                let _ = dsp_lib_dir;
                0
            }
        }
        _ => 0,
    }))
    .unwrap_or(0)
}
