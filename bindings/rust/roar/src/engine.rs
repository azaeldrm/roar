use core::ffi::{c_char, c_void, CStr};
use core::mem::{size_of, MaybeUninit};
use core::ptr::{self, NonNull};
use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};

use crate::catalog::ModelInfo;
use crate::check_abi;
use crate::error::{opt_cstr_to_string, path_to_cstring, to_cstring, Error, Result};

/// Sentinel job ID targeting the currently running job in [`Engine::cancel`].
pub const CURRENT_JOB: i64 = 0;

/// Returns a monotonic job identifier starting at `1`, staying below `2^53`. Thread-safe.
pub fn next_job() -> i64 {
    // SAFETY: `roar_next_job` takes no arguments and is thread-safe.
    unsafe { roar_sys::roar_next_job() }
}

/// Compute route selector (Draft 7 shared engine contract, Section 1 & 5a).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Route {
    /// Automatic selection (NPU, GPU, then CPU).
    Auto,
    /// Qualcomm Hexagon NPU.
    Npu,
    /// GPU (Vulkan).
    Gpu,
    /// CPU execution.
    Cpu,
}

impl Route {
    /// Converts a raw `roar_route` integer into a [`Route`].
    pub fn from_raw(raw: roar_sys::roar_route) -> Self {
        match raw {
            roar_sys::ROAR_ROUTE_AUTO => Self::Auto,
            roar_sys::ROAR_ROUTE_NPU => Self::Npu,
            roar_sys::ROAR_ROUTE_GPU => Self::Gpu,
            roar_sys::ROAR_ROUTE_CPU => Self::Cpu,
            _ => Self::Cpu,
        }
    }

    /// Converts this [`Route`] to its raw `roar_route` integer.
    pub fn to_raw(self) -> roar_sys::roar_route {
        match self {
            Self::Auto => roar_sys::ROAR_ROUTE_AUTO,
            Self::Npu => roar_sys::ROAR_ROUTE_NPU,
            Self::Gpu => roar_sys::ROAR_ROUTE_GPU,
            Self::Cpu => roar_sys::ROAR_ROUTE_CPU,
        }
    }
}

/// Hardware lifecycle event type (Draft 7, Section 4 & 5a).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HardwareEventType {
    /// Hardware is free after `yield_hardware` (including late completion).
    Yielded,
    /// `resume_hardware` took effect.
    Resumed,
    /// The NPU is busy and the engine has started to wait.
    Waiting,
    /// This job continues on another route.
    FellBack,
    /// A long job returned to the NPU after a fallback.
    Returned,
    /// The NPU is broken and will not be used again until the model is reloaded.
    NpuDropped,
}

impl HardwareEventType {
    fn from_raw(raw: roar_sys::roar_hardware_event_type) -> Option<Self> {
        match raw {
            roar_sys::ROAR_EVENT_YIELDED => Some(Self::Yielded),
            roar_sys::ROAR_EVENT_RESUMED => Some(Self::Resumed),
            roar_sys::ROAR_EVENT_WAITING => Some(Self::Waiting),
            roar_sys::ROAR_EVENT_FELL_BACK => Some(Self::FellBack),
            roar_sys::ROAR_EVENT_RETURNED => Some(Self::Returned),
            roar_sys::ROAR_EVENT_NPU_DROPPED => Some(Self::NpuDropped),
            _ => None,
        }
    }
}

/// Reason attached to a [`HardwareEvent`] or fallback [`TranscribeResult`] (Draft 7, Section 4 & 5a).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HardwareReason {
    /// Another program held the NPU.
    NpuBusy,
    /// NPU failed or hung.
    NpuFailed,
    /// Device or model does not support the route.
    NotSupported,
    /// Caller requested `yield_hardware` or `resume_hardware`.
    AppRequest,
}

impl HardwareReason {
    fn from_raw(raw: roar_sys::roar_hardware_reason) -> Option<Self> {
        match raw {
            roar_sys::ROAR_REASON_NONE => None,
            roar_sys::ROAR_REASON_NPU_BUSY => Some(Self::NpuBusy),
            roar_sys::ROAR_REASON_NPU_FAILED => Some(Self::NpuFailed),
            roar_sys::ROAR_REASON_NOT_SUPPORTED => Some(Self::NotSupported),
            roar_sys::ROAR_REASON_APP_REQUEST => Some(Self::AppRequest),
            _ => None,
        }
    }
}

/// Event delivered to [`Engine::set_hardware_listener`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HardwareEvent {
    /// Kind of lifecycle event.
    pub event_type: HardwareEventType,
    /// Relevant compute route for this event.
    pub route: Route,
    /// Optional reason for the transition.
    pub reason: Option<HardwareReason>,
    /// Time spent waiting on hardware in milliseconds.
    pub waited_ms: f64,
    /// Associated job ID (`0` when no job).
    pub job: i64,
}

/// Options for [`Engine::load`].
#[derive(Debug, Clone)]
pub struct RoarOptions {
    model_path: PathBuf,
    route: Route,
    threads: i32,
    low_priority: bool,
    npu_wait_ms: i32,
    dsp_lib_dir: Option<PathBuf>,
    pipeline_cache_dir: Option<PathBuf>,
    strict: Option<bool>,
    disable_vulkan: bool,
    skip_routes: Vec<Route>,
}

impl RoarOptions {
    /// Creates options targeting `model_path` with contract defaults:
    /// `route = Route::Auto`, `threads = 0`, `low_priority = true`, `npu_wait_ms = 250`.
    pub fn new(model_path: impl AsRef<Path>) -> Self {
        Self {
            model_path: model_path.as_ref().to_path_buf(),
            route: Route::Auto,
            threads: 0,
            low_priority: true,
            npu_wait_ms: 250,
            dsp_lib_dir: None,
            pipeline_cache_dir: None,
            strict: None,
            disable_vulkan: false,
            skip_routes: Vec::new(),
        }
    }

    /// Sets the requested compute route.
    pub fn route(mut self, route: Route) -> Self {
        self.route = route;
        self
    }

    /// Sets the CPU thread count (`0` lets the engine pick).
    pub fn threads(mut self, threads: i32) -> Self {
        self.threads = threads;
        self
    }

    /// Requests low GPU queue priority (best effort; default `true`).
    pub fn low_priority(mut self, low_priority: bool) -> Self {
        self.low_priority = low_priority;
        self
    }

    /// Sets how long (ms) a job waits for a busy NPU (default `250`).
    pub fn npu_wait_ms(mut self, npu_wait_ms: i32) -> Self {
        self.npu_wait_ms = npu_wait_ms;
        self
    }

    /// Sets the directory holding `libroar_dsp_skel_v*.so` for Hexagon execution.
    pub fn dsp_lib_dir(mut self, dir: impl AsRef<Path>) -> Self {
        self.dsp_lib_dir = Some(dir.as_ref().to_path_buf());
        self
    }

    /// Sets the directory for the Vulkan pipeline cache.
    pub fn pipeline_cache_dir(mut self, dir: impl AsRef<Path>) -> Self {
        self.pipeline_cache_dir = Some(dir.as_ref().to_path_buf());
        self
    }

    /// Overrides the engine's default strict speech detection setting (`None` = auto from model/catalog).
    pub fn strict(mut self, strict: bool) -> Self {
        self.strict = Some(strict);
        self
    }

    /// Disables Vulkan GPU acceleration (crash guard).
    pub fn disable_vulkan(mut self, disable_vulkan: bool) -> Self {
        self.disable_vulkan = disable_vulkan;
        self
    }

    /// Adds a concrete route to skip when `route` is [`Route::Auto`].
    pub fn skip_route(mut self, route: Route) -> Self {
        self.skip_routes.push(route);
        self
    }

    /// Replaces the routes skipped when `route` is [`Route::Auto`] (ignored for fixed routes).
    pub fn skip_routes(mut self, routes: impl IntoIterator<Item = Route>) -> Self {
        self.skip_routes = routes.into_iter().collect();
        self
    }

    /// Loads an [`Engine`] using these options.
    pub fn load(&self) -> Result<Engine> {
        Engine::load(self)
    }
}

/// Per-call options for [`Engine::transcribe`].
#[derive(Clone)]
pub struct TranscribeOptions {
    job: i64,
    hints: Option<String>,
    language: Option<String>,
    strict: Option<bool>,
}

impl fmt::Debug for TranscribeOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TranscribeOptions")
            .field("job", &self.job)
            .field("has_hints", &self.hints.is_some())
            .field("hints_bytes", &self.hints.as_ref().map_or(0, String::len))
            .field("language", &self.language)
            .field("strict", &self.strict)
            .finish()
    }
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl TranscribeOptions {
    /// Creates default transcription options with a fresh job ID from [`next_job()`].
    pub fn new() -> Self {
        Self {
            job: next_job(),
            hints: None,
            language: None,
            strict: None,
        }
    }

    /// Overrides the job identifier (`0` lets the engine allocate one via `roar_next_job`).
    pub fn job(mut self, job: i64) -> Self {
        self.job = job;
        self
    }

    /// Returns the configured job identifier.
    pub fn job_id(&self) -> i64 {
        self.job
    }

    /// Sets `", "`-separated hints (most important last).
    pub fn hints(mut self, hints: impl Into<String>) -> Self {
        self.hints = Some(hints.into());
        self
    }

    /// Sets a short language code (for example `"en"`), bypassing language detection.
    pub fn language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }

    /// Overrides whether strict speech detection is enabled for this call (`None` = engine default).
    pub fn strict(mut self, strict: bool) -> Self {
        self.strict = Some(strict);
        self
    }

    #[cfg(test)]
    pub(crate) fn hints_ref(&self) -> Option<&str> {
        self.hints.as_deref()
    }

    #[cfg(test)]
    pub(crate) fn language_ref(&self) -> Option<&str> {
        self.language.as_deref()
    }
}

/// Output of a successful transcription call (Draft 7 shared engine contract, Section 1).
///
/// [`fmt::Debug`] intentionally omits `text` and reports only `text_len` to avoid logging spoken words.
#[derive(Clone, PartialEq)]
pub struct TranscribeResult {
    /// Job ID that ran.
    pub job: i64,
    /// Primary compute route actually used.
    pub route: Route,
    /// `true` if this job fell back from its preferred route.
    pub fell_back: bool,
    /// Reason for fallback, if any.
    pub fallback_reason: Option<HardwareReason>,
    /// Time spent waiting for hardware in milliseconds.
    pub hardware_wait_ms: f64,
    /// Time from start until first listener output in milliseconds.
    pub first_output_ms: f64,
    /// End-to-end wall-clock duration in milliseconds.
    pub total_ms: f64,
    /// `true` if the listener returned `false` to stop early.
    pub stopped: bool,
    /// Recognized UTF-8 text.
    pub text: String,
    /// Language code detected or echoed, if any.
    pub language: Option<String>,
    /// Finer route description (for example `"NPU"`, `"NPU+Vulkan"`, `"Vulkan"`, `"CPU"`).
    pub route_detail: String,
    /// Audio duration in milliseconds.
    pub audio_ms: i64,
    /// Log-mel spectrogram time in milliseconds.
    pub mel_ms: f64,
    /// Encoder time in milliseconds.
    pub encode_ms: f64,
    /// Decoder time in milliseconds.
    pub decode_ms: f64,
    /// Runtime backend swap overhead in milliseconds.
    pub swap_ms: f64,
}

impl fmt::Debug for TranscribeResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TranscribeResult")
            .field("job", &self.job)
            .field("route", &self.route)
            .field("fell_back", &self.fell_back)
            .field("fallback_reason", &self.fallback_reason)
            .field("hardware_wait_ms", &self.hardware_wait_ms)
            .field("first_output_ms", &self.first_output_ms)
            .field("total_ms", &self.total_ms)
            .field("stopped", &self.stopped)
            .field("text_len", &self.text.len())
            .field("language", &self.language)
            .field("route_detail", &self.route_detail)
            .field("audio_ms", &self.audio_ms)
            .field("mel_ms", &self.mel_ms)
            .field("encode_ms", &self.encode_ms)
            .field("decode_ms", &self.decode_ms)
            .field("swap_ms", &self.swap_ms)
            .finish()
    }
}

struct ResultGuard {
    raw: roar_sys::roar_result,
}

impl ResultGuard {
    fn new() -> Self {
        let mut raw = MaybeUninit::<roar_sys::roar_result>::uninit();
        // SAFETY: `roar_result_init` initializes the full `roar_result` struct.
        let raw = unsafe {
            roar_sys::roar_result_init(raw.as_mut_ptr(), size_of::<roar_sys::roar_result>());
            raw.assume_init()
        };
        Self { raw }
    }

    fn into_result(self) -> TranscribeResult {
        // SAFETY: `self.raw` was populated by `roar_transcribe` and its owned strings stay valid
        // until `Drop` calls `roar_result_free`.
        let text = unsafe {
            if self.raw.text.is_null() {
                String::new()
            } else {
                CStr::from_ptr(self.raw.text).to_string_lossy().into_owned()
            }
        };
        let language = unsafe { opt_cstr_to_string(self.raw.language) };
        let route_detail = unsafe {
            if self.raw.route_detail.is_null() {
                String::new()
            } else {
                CStr::from_ptr(self.raw.route_detail)
                    .to_string_lossy()
                    .into_owned()
            }
        };
        TranscribeResult {
            job: self.raw.job,
            route: Route::from_raw(self.raw.route),
            fell_back: self.raw.fell_back != 0,
            fallback_reason: HardwareReason::from_raw(self.raw.fallback_reason),
            hardware_wait_ms: self.raw.hardware_wait_ms,
            first_output_ms: self.raw.first_output_ms,
            total_ms: self.raw.total_ms,
            stopped: self.raw.stopped != 0,
            text,
            language,
            route_detail,
            audio_ms: self.raw.audio_ms,
            mel_ms: self.raw.mel_ms,
            encode_ms: self.raw.encode_ms,
            decode_ms: self.raw.decode_ms,
            swap_ms: self.raw.swap_ms,
        }
    }
}

impl Drop for ResultGuard {
    fn drop(&mut self) {
        // SAFETY: `roar_result_free` releases any owned strings in `self.raw` and is safe on empty structs.
        unsafe { roar_sys::roar_result_free(&mut self.raw) };
    }
}

type HardwareCallback = Arc<dyn Fn(HardwareEvent) + Send + Sync + 'static>;

struct HardwareSlot {
    cb: RwLock<Option<HardwareCallback>>,
}

unsafe extern "C" fn hardware_trampoline(
    event: *const roar_sys::roar_hardware_event,
    user: *mut c_void,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if event.is_null() || user.is_null() {
            return;
        }
        // SAFETY: `user` points to `HardwareSlot` kept alive for the lifetime of the engine
        // and cleared before `roar_unload` finishes.
        let slot = unsafe { &*(user as *const HardwareSlot) };
        let ev = unsafe { &*event };
        let Some(event_type) = HardwareEventType::from_raw(ev.r#type) else {
            return;
        };
        let cb = {
            let guard = slot.cb.read().unwrap_or_else(|e| e.into_inner());
            guard.clone()
        };
        if let Some(cb) = cb {
            cb(HardwareEvent {
                event_type,
                route: Route::from_raw(ev.route),
                reason: HardwareReason::from_raw(ev.reason),
                waited_ms: ev.waited_ms,
                job: ev.job,
            });
        }
    }));
}

struct TranscribeTrampolineCtx<'a> {
    listener: &'a mut dyn FnMut(&str, &str) -> bool,
}

unsafe extern "C" fn transcribe_trampoline(
    committed: *const c_char,
    partial: *const c_char,
    user: *mut c_void,
) -> i32 {
    if user.is_null() {
        return 1;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `user` points to `TranscribeTrampolineCtx` valid for the duration of `roar_transcribe`.
        let ctx = unsafe { &mut *(user as *mut TranscribeTrampolineCtx<'_>) };
        let committed_s = if committed.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(committed) }
                .to_string_lossy()
                .into_owned()
        };
        let partial_s = if partial.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(partial) }
                .to_string_lossy()
                .into_owned()
        };
        if (ctx.listener)(&committed_s, &partial_s) {
            1
        } else {
            0
        }
    }));
    result.unwrap_or(0)
}

/// Loaded speech-to-text engine implementing the Draft 7 shared engine contract.
///
/// One job runs at a time per `Engine` (a concurrent `transcribe` returns
/// [`ErrorKind::EngineBusy`](crate::ErrorKind::EngineBusy)). [`Engine::cancel`],
/// [`Engine::yield_hardware`], [`Engine::resume_hardware`], [`Engine::is_hardware_yielded`],
/// [`Engine::route`], and [`Engine::set_hardware_listener`] are safe from any thread.
pub struct Engine {
    handle: RwLock<Option<NonNull<roar_sys::roar_engine>>>,
    closing: AtomicBool,
    hw_slot: Arc<HardwareSlot>,
}

// SAFETY: All thread-safe operations (`cancel`, `yield`, `resume`, `route`, `is_hardware_yielded`,
// `hardware_listener_set`) are safe concurrently per `roar.h`, and `handle`'s `RwLock` guarantees
// `roar_unload` waits until all in-flight calls complete. `roar_transcribe` itself serializes
// concurrent jobs with `ROAR_ERR_ENGINE_BUSY`.
unsafe impl Send for Engine {}
unsafe impl Sync for Engine {}

impl fmt::Debug for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Engine")
            .field("closed", &self.is_closed())
            .field("route", &self.route())
            .field("hardware_yielded", &self.is_hardware_yielded())
            .finish()
    }
}

impl Engine {
    /// Loads a model using the given [`RoarOptions`].
    pub fn load(options: &RoarOptions) -> Result<Self> {
        check_abi()?;

        let c_model_path = path_to_cstring(&options.model_path)?;
        let c_dsp_dir = options
            .dsp_lib_dir
            .as_deref()
            .map(path_to_cstring)
            .transpose()?;
        let c_cache_dir = options
            .pipeline_cache_dir
            .as_deref()
            .map(path_to_cstring)
            .transpose()?;

        let mut skip_routes_mask = 0i32;
        for r in &options.skip_routes {
            if *r == Route::Auto {
                return Err(Error::new(
                    crate::error::ErrorKind::InvalidUse,
                    Some("skip_routes must not contain Route::Auto".to_owned()),
                ));
            }
            skip_routes_mask |= 1 << r.to_raw();
        }
        if options.route != Route::Auto {
            skip_routes_mask = 0;
        } else if skip_routes_mask == roar_sys::ROAR_SKIP_ROUTES_VALID_MASK {
            return Err(Error::new(
                crate::error::ErrorKind::InvalidUse,
                Some("skip_routes cannot skip all routes under Route::Auto".to_owned()),
            ));
        }

        let mut raw_params = MaybeUninit::<roar_sys::roar_options>::uninit();
        // SAFETY: `roar_options_init` initializes the full `roar_options` struct and sets `struct_size`.
        let mut raw_params = unsafe {
            roar_sys::roar_options_init(raw_params.as_mut_ptr(), size_of::<roar_sys::roar_options>());
            raw_params.assume_init()
        };

        raw_params.model_path = c_model_path.as_ptr();
        raw_params.route = options.route.to_raw();
        raw_params.threads = options.threads;
        raw_params.low_priority = i32::from(options.low_priority);
        raw_params.npu_wait_ms = options.npu_wait_ms;
        raw_params.dsp_lib_dir = c_dsp_dir.as_ref().map_or(ptr::null(), |c| c.as_ptr());
        raw_params.pipeline_cache_dir = c_cache_dir.as_ref().map_or(ptr::null(), |c| c.as_ptr());
        raw_params.strict = options.strict.map_or(-1, i32::from);
        raw_params.disable_vulkan = i32::from(options.disable_vulkan);
        raw_params.skip_routes = skip_routes_mask;

        let mut engine_ptr: *mut roar_sys::roar_engine = ptr::null_mut();
        // SAFETY: All string pointers in `raw_params` outlive `roar_load`.
        let status = unsafe { roar_sys::roar_load(&raw_params, &mut engine_ptr) };
        if status != roar_sys::ROAR_OK {
            return Err(Error::from_status(status));
        }

        let ptr = NonNull::new(engine_ptr)
            .ok_or_else(|| Error::internal("roar_load succeeded but returned null"))?;
        Ok(Self {
            handle: RwLock::new(Some(ptr)),
            closing: AtomicBool::new(false),
            hw_slot: Arc::new(HardwareSlot {
                cb: RwLock::new(None),
            }),
        })
    }

    /// Verifies that `model` exists and is a valid model file without keeping it loaded.
    pub fn verify_model(model: impl AsRef<Path>) -> Result<()> {
        check_abi()?;
        let c_model = path_to_cstring(model.as_ref())?;
        // SAFETY: `c_model` is a valid NUL-terminated UTF-8 string.
        let status = unsafe { roar_sys::roar_verify_model(c_model.as_ptr()) };
        if status != roar_sys::ROAR_OK {
            return Err(Error::from_status(status));
        }
        Ok(())
    }

    /// Reports whether `route` is supported on this machine.
    pub fn is_supported(route: Route, dsp_lib_dir: Option<&Path>) -> bool {
        let c_dsp = match dsp_lib_dir.map(path_to_cstring).transpose() {
            Ok(v) => v,
            Err(_) => return false,
        };
        let dsp_ptr = c_dsp.as_ref().map_or(ptr::null(), |c| c.as_ptr());
        // SAFETY: `dsp_ptr` is either NULL or a valid NUL-terminated UTF-8 string.
        unsafe { roar_sys::roar_is_supported(route.to_raw(), dsp_ptr) != 0 }
    }

    /// Returns metadata describing the loaded model.
    pub fn model_info(&self) -> Result<ModelInfo> {
        let guard = self.handle.read().unwrap_or_else(|e| e.into_inner());
        let ptr = guard
            .ok_or_else(|| Error::invalid_use("engine is closed"))?
            .as_ptr()
            .cast_const();
        let mut raw = MaybeUninit::<roar_sys::roar_model_info>::uninit();
        // SAFETY: `roar_model_info_init` initializes all fields and sets `struct_size`.
        let mut raw = unsafe {
            roar_sys::roar_model_info_init(raw.as_mut_ptr(), size_of::<roar_sys::roar_model_info>());
            raw.assume_init()
        };
        // SAFETY: `ptr` is valid while `guard` is held.
        let status = unsafe { roar_sys::roar_get_model_info(ptr, &mut raw) };
        if status != roar_sys::ROAR_OK {
            return Err(Error::from_status(status));
        }
        ModelInfo::from_raw(&raw)
    }

    /// Returns the route the next job will try first.
    pub fn route(&self) -> Route {
        let guard = self.handle.read().unwrap_or_else(|e| e.into_inner());
        let ptr = guard.map_or(ptr::null(), |p| p.as_ptr().cast_const());
        // SAFETY: `roar_active_route` accepts a valid pointer or NULL (returning CPU).
        Route::from_raw(unsafe { roar_sys::roar_active_route(ptr) })
    }

    /// Returns `true` if [`Engine::close`] has been called.
    pub fn is_closed(&self) -> bool {
        self.closing.load(Ordering::SeqCst)
            || self.handle.read().unwrap_or_else(|e| e.into_inner()).is_none()
    }

    pub(crate) fn with_raw_ptr<R>(
        &self,
        f: impl FnOnce(*mut roar_sys::roar_engine) -> Result<R>,
    ) -> Result<R> {
        let guard = self.handle.read().unwrap_or_else(|e| e.into_inner());
        let ptr = guard
            .ok_or_else(|| Error::invalid_use("engine is closed"))?
            .as_ptr();
        f(ptr)
    }

    /// Cancels `job` (or the current job when `job == CURRENT_JOB`). Safe from any thread.
    pub fn cancel(&self, job: i64) {
        let guard = self.handle.read().unwrap_or_else(|e| e.into_inner());
        if let Some(ptr) = *guard {
            // SAFETY: `ptr` is valid while `guard` is held; `roar_cancel` is thread-safe.
            unsafe { roar_sys::roar_cancel(ptr.as_ptr(), job) };
        }
    }

    /// Requests that the engine pause at the next safe point and release NPU/GPU.
    ///
    /// Returns `Ok(true)` when hardware is free, or `Ok(false)` if `timeout_ms` elapsed
    /// (the yield request stays in force and `YIELDED` follows when it completes).
    pub fn yield_hardware(&self, timeout_ms: i32) -> Result<bool> {
        let guard = self.handle.read().unwrap_or_else(|e| e.into_inner());
        let ptr = guard
            .ok_or_else(|| Error::invalid_use("engine is closed"))?
            .as_ptr();
        // SAFETY: `ptr` is valid while `guard` is held; `roar_yield` is thread-safe.
        let status = unsafe { roar_sys::roar_yield(ptr, timeout_ms) };
        match status {
            roar_sys::ROAR_OK => Ok(true),
            roar_sys::ROAR_ERR_TIMEOUT => Ok(false),
            other => Err(Error::from_status(other)),
        }
    }

    /// Resumes hardware use after [`Engine::yield_hardware`]. Never blocks.
    pub fn resume_hardware(&self) -> Result<()> {
        let guard = self.handle.read().unwrap_or_else(|e| e.into_inner());
        let ptr = guard
            .ok_or_else(|| Error::invalid_use("engine is closed"))?
            .as_ptr();
        // SAFETY: `ptr` is valid while `guard` is held; `roar_resume` is thread-safe.
        let status = unsafe { roar_sys::roar_resume(ptr) };
        if status != roar_sys::ROAR_OK {
            return Err(Error::from_status(status));
        }
        Ok(())
    }

    /// Returns `true` if hardware is currently yielded.
    pub fn is_hardware_yielded(&self) -> bool {
        let guard = self.handle.read().unwrap_or_else(|e| e.into_inner());
        let ptr = guard.map_or(ptr::null(), |p| p.as_ptr().cast_const());
        // SAFETY: `roar_is_hardware_yielded` accepts a valid pointer or NULL.
        unsafe { roar_sys::roar_is_hardware_yielded(ptr) != 0 }
    }

    /// Installs or clears the hardware event listener. Safe from any thread.
    pub fn set_hardware_listener<F>(&self, listener: Option<F>)
    where
        F: Fn(HardwareEvent) + Send + Sync + 'static,
    {
        let prev = {
            let mut cb_guard = self.hw_slot.cb.write().unwrap_or_else(|e| e.into_inner());
            match listener {
                Some(f) => cb_guard.replace(Arc::new(f)),
                None => cb_guard.take(),
            }
        };
        let guard = self.handle.read().unwrap_or_else(|e| e.into_inner());
        if let Some(ptr) = *guard {
            let has_cb = self
                .hw_slot
                .cb
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .is_some();
            // SAFETY: `self.hw_slot` stays alive as long as `Engine` and is unregistered in `close()`.
            unsafe {
                if has_cb {
                    let user = Arc::as_ptr(&self.hw_slot) as *mut c_void;
                    roar_sys::roar_hardware_listener_set(ptr.as_ptr(), Some(hardware_trampoline), user);
                } else {
                    roar_sys::roar_hardware_listener_set(ptr.as_ptr(), None, ptr::null_mut());
                }
            }
        }
        drop(prev);
    }

    /// Cancels any active job, waits for in-flight calls to finish, clears the hardware listener,
    /// and unloads the native engine. May be called repeatedly from any thread.
    pub fn close(&self) {
        self.closing.store(true, Ordering::SeqCst);
        // Cancel any running job before waiting on the write lock so `close()` returns promptly.
        {
            let guard = self.handle.read().unwrap_or_else(|e| e.into_inner());
            if let Some(ptr) = *guard {
                unsafe { roar_sys::roar_cancel(ptr.as_ptr(), CURRENT_JOB) };
            }
        }
        let mut guard = self.handle.write().unwrap_or_else(|e| e.into_inner());
        if let Some(ptr) = guard.take() {
            // SAFETY: `write()` ensures no other call holds `ptr`; unregister listener before unloading.
            unsafe {
                roar_sys::roar_hardware_listener_set(ptr.as_ptr(), None, ptr::null_mut());
                roar_sys::roar_unload(ptr.as_ptr());
            }
        }
        let prev = self
            .hw_slot
            .cb
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        drop(prev);
    }

    /// Transcribes 16 kHz mono `f32` audio of any length.
    ///
    /// Longer recordings are split automatically inside the native engine. An optional `listener`
    /// receives `(committed, partial)` progress updates and returns `true` to continue or `false`
    /// to stop normally (`result.stopped == true`).
    #[allow(clippy::type_complexity)]
    pub fn transcribe(
        &self,
        samples: &[f32],
        options: &TranscribeOptions,
        listener: Option<&mut dyn FnMut(&str, &str) -> bool>,
    ) -> Result<TranscribeResult> {
        if self.closing.load(Ordering::SeqCst) {
            return Err(Error::invalid_use("engine is closed"));
        }
        let c_hints = options.hints.as_deref().map(to_cstring).transpose()?;
        let c_lang = options.language.as_deref().map(to_cstring).transpose()?;

        let mut raw_params = MaybeUninit::<roar_sys::roar_transcribe_params>::uninit();
        // SAFETY: `roar_transcribe_params_init` initializes all fields and sets `struct_size`.
        let mut raw_params = unsafe {
            roar_sys::roar_transcribe_params_init(
                raw_params.as_mut_ptr(),
                size_of::<roar_sys::roar_transcribe_params>(),
            );
            raw_params.assume_init()
        };
        raw_params.samples = if samples.is_empty() {
            ptr::null()
        } else {
            samples.as_ptr()
        };
        raw_params.sample_count = samples.len();
        raw_params.job = options.job;
        raw_params.hints = c_hints.as_ref().map_or(ptr::null(), |c| c.as_ptr());
        raw_params.language = c_lang.as_ref().map_or(ptr::null(), |c| c.as_ptr());
        raw_params.strict = options.strict.map_or(-1, i32::from);

        let mut ctx_storage = listener.map(|f| TranscribeTrampolineCtx { listener: f });
        if let Some(ctx) = ctx_storage.as_mut() {
            raw_params.listener = Some(transcribe_trampoline);
            raw_params.listener_user = (ctx as *mut TranscribeTrampolineCtx<'_>).cast::<c_void>();
        }

        let mut res_guard = ResultGuard::new();
        let guard = self.handle.read().unwrap_or_else(|e| e.into_inner());
        let ptr = guard
            .ok_or_else(|| Error::invalid_use("engine is closed"))?
            .as_ptr();
        // SAFETY: `ptr` is valid while `guard` is held; `samples`, `c_hints`, `c_lang`, and
        // `ctx_storage` all outlive `roar_transcribe`.
        let status = unsafe { roar_sys::roar_transcribe(ptr, &raw_params, &mut res_guard.raw) };
        if status != roar_sys::ROAR_OK {
            return Err(Error::from_status(status));
        }
        Ok(res_guard.into_result())
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transcribe_options_debug_redacts_hints() {
        let secret = "top-secret-vocabulary-phrase-9911";
        let opts = TranscribeOptions::new()
            .job(42)
            .hints(secret)
            .language("en")
            .strict(true);
        let dbg = format!("{opts:?}");
        assert!(!dbg.contains(secret), "Debug output leaked hints: {dbg}");
        assert!(dbg.contains("has_hints: true"), "missing has_hints: {dbg}");
        assert!(
            dbg.contains(&format!("hints_bytes: {}", secret.len())),
            "missing hints_bytes: {dbg}"
        );

        let empty = TranscribeOptions::new().job(43);
        let empty_dbg = format!("{empty:?}");
        assert!(empty_dbg.contains("has_hints: false"));
        assert!(empty_dbg.contains("hints_bytes: 0"));
    }
}
