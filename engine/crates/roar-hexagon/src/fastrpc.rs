//! Zero-SDK FastRPC runtime (`dlopen("libcdsprpc.so")`) and transport abstraction.
//!
//! Both `FastRpcTransport` (Android CDSP) and `HostSimTransport` (x86_64 PC host sim)
//! implement [`DspTransport`] so `cohere_dsp/` runs the exact same orchestration code.

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard, Once};
use std::time::{Duration, Instant};

use roar_core::{DetailCode, RoarError, RoarResult, DEFAULT_NPU_WAIT_MS};

use crate::wire::{
    RoarDspInitIn, RoarDspInitOut, RoarDspProbeOut, ROAR_DSP_MAGIC, ROAR_DSP_METHOD_INIT,
    ROAR_DSP_METHOD_L2_DRAIN, ROAR_DSP_METHOD_PROBE, ROAR_DSP_METHOD_SHUTDOWN, ROAR_DSP_WIRE_VER,
    ROAR_INIT_HMX_DISABLE_ATTN, ROAR_INIT_HMX_ENABLE,
};

pub const CDSP_DOMAIN_ID: c_int = 3;
pub const DSPRPC_CONTROL_LATENCY: c_uint = 1;
pub const DSPRPC_GET_DSP_INFO: c_uint = 2;
pub const DSPRPC_CONTROL_UNSIGNED_MODULE: c_uint = 2;
pub const RPC_POLL_QOS: u32 = 3;
pub const RPCMEM_HEAP_ID_SYSTEM: c_int = 25;
pub const RPCMEM_DEFAULT_FLAGS: u32 = 1;

// enum remote_dsp_attributes (qualcomm/fastrpc inc/remote.h @ cee3789f, BSD-3)
pub const REMOTE_DSP_ATTR_DOMAIN_SUPPORT: u32 = 0;
pub const REMOTE_DSP_ATTR_UNSIGNED_PD_SUPPORT: u32 = 1;
pub const REMOTE_DSP_ATTR_HVX_SUPPORT_128B: u32 = 3;
pub const REMOTE_DSP_ATTR_VTCM_PAGE: u32 = 4;
pub const REMOTE_DSP_ATTR_VTCM_COUNT: u32 = 5;
pub const REMOTE_DSP_ATTR_ARCH_VER: u32 = 6;
pub const REMOTE_DSP_ATTR_DSP_IMAGE_CONFIG: u32 = 14;
pub const DSP_IMAGE_CONFIG_AUDIO: u32 = 3;

pub const SUPPORTED_ARCHES: &[u32] = &[73, 75, 79];
pub const MIN_VTCM_BYTES: u64 = 8 * 1024 * 1024;
/// Shared engine contract Section 6 Rule 2: start-call hang watchdog (3 seconds).
pub const DEFAULT_START_WATCHDOG: Duration = Duration::from_millis(3000);
/// Shared engine contract Section 6 Rule 8: consecutive all-memory-free busy jobs before dropping NPU.
pub use roar_core::arch::ALL_FREE_BUSY_JOBS_TO_DROP;
const MAX_VTCM_RETRIES: u32 = 20;
const VTCM_RETRY_MS: u64 = 10;
const WAIT_POLL_SLICE_MS: u64 = 5;
const VTCM_RETRY_BUDGET: Duration = Duration::from_millis(DEFAULT_NPU_WAIT_MS as u64);

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;
const DSP_SYSTEM_DIRS: &[&str] = &["/vendor/dsp/cdsp", "/system/lib/rfsa/adsp"];

static DSP_ENV_LOCK: Mutex<()> = Mutex::new(());
static LAST_ROAR_DSP_DIR: Mutex<Option<PathBuf>> = Mutex::new(None);
static PROCESS_DSP_LOCK: Mutex<()> = Mutex::new(());
static NEXT_LEASE_ID: AtomicU64 = AtomicU64::new(1);
static ACTIVE_SHARED_LEASE_ID: AtomicU64 = AtomicU64::new(0);
#[cfg(unix)]
static RPCMEM_INIT_ONCE: Once = Once::new();

/// A mapped DDR buffer visible to both host CPU and Hexagon DSP.
pub trait DspSlab: Send {
    fn as_slice(&self) -> &[u8];
    fn as_mut_slice(&mut self) -> &mut [u8];
    fn dsp_va(&self) -> u64;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Transport abstraction implemented by Android FastRPC, x86_64 HostSim, and unit-test mocks.
pub trait DspTransport: Send + Sync {
    fn alloc_slab(&self, bytes: usize) -> RoarResult<Box<dyn DspSlab>>;
    fn invoke(&self, method: u32, ins: &[&[u8]], outs: &mut [&mut [u8]]) -> RoarResult<()>;
    fn is_host_sim(&self) -> bool;
    fn is_process_shared(&self) -> bool {
        false
    }
    fn dsp_arch(&self) -> u32;

    fn probe(&self) -> RoarResult<RoarDspProbeOut> {
        let mut out = RoarDspProbeOut::default();
        self.invoke(ROAR_DSP_METHOD_PROBE, &[], &mut [as_bytes_mut(&mut out)])?;
        if out.magic != ROAR_DSP_MAGIC {
            return Err(RoarError::hardware_failed(format!(
                "hexagon: unexpected DSP magic 0x{:08x} (expected 0x{:08x})",
                out.magic, ROAR_DSP_MAGIC
            )));
        }
        if out.wire_ver != ROAR_DSP_WIRE_VER {
            return Err(RoarError::hardware_failed(format!(
                "hexagon: wire version mismatch (got {}, expected {})",
                out.wire_ver, ROAR_DSP_WIRE_VER
            )));
        }
        Ok(out)
    }

    /// Single non-retrying `INIT` RPC call. All retry/lease policy lives in [`DspResourceLease`].
    fn init_dsp_once(&self, req: &RoarDspInitIn) -> RoarResult<RoarDspInitOut> {
        let mut out = RoarDspInitOut::default();
        self.invoke(
            ROAR_DSP_METHOD_INIT,
            &[as_bytes(req)],
            &mut [as_bytes_mut(&mut out)],
        )?;
        Ok(out)
    }

    fn init_dsp(&self, req: &RoarDspInitIn) -> RoarResult<RoarDspInitOut> {
        let want_hmx = (req.hmx_flags & ROAR_INIT_HMX_ENABLE) != 0;
        let start = Instant::now();
        for attempt in 0..=MAX_VTCM_RETRIES {
            let out = self.init_dsp_once(req)?;
            if out.status == 0 {
                let partial_vtcm = req.req_vtcm_bytes > 0 && out.vtcm_bytes < req.req_vtcm_bytes;
                let partial_hmx = want_hmx && out.hmx_ok == 0;
                if partial_vtcm || partial_hmx {
                    let _ = self.shutdown_dsp();
                    if let Some(sleep_for) = vtcm_retry_sleep(attempt, start.elapsed()) {
                        std::thread::sleep(sleep_for);
                        continue;
                    }
                    return Err(RoarError::npu_busy(format!(
                        "hexagon: DSP init returned partial grant (vtcm={} < requested {}, want_hmx={}, hmx_ok={}, hmx_step={}, hmx_rc={})",
                        out.vtcm_bytes, req.req_vtcm_bytes, want_hmx, out.hmx_ok, out.hmx_step, out.hmx_rc
                    )));
                }
                return Ok(out);
            }
            if out.status == 1 {
                if let Some(sleep_for) = vtcm_retry_sleep(attempt, start.elapsed()) {
                    std::thread::sleep(sleep_for);
                    continue;
                }
                return Err(RoarError::npu_busy(format!(
                    "hexagon: DSP init timed out waiting for VTCM (status {}, vtcm={}, hmx_ok={}, hmx_step={}, hmx_rc={})",
                    out.status, out.vtcm_bytes, out.hmx_ok, out.hmx_step, out.hmx_rc
                )));
            }
            if out.status == -4 {
                return Err(RoarError::not_supported(format!(
                    "hexagon: DSP init reports unsupported hardware (status -4, vtcm={}, hmx_ok={})",
                    out.vtcm_bytes, out.hmx_ok
                )));
            }
            return Err(RoarError::hardware_failed(format!(
                "hexagon: DSP init failed with status {} (vtcm={}, hmx_ok={}, hmx_step={}, hmx_rc={})",
                out.status, out.vtcm_bytes, out.hmx_ok, out.hmx_step, out.hmx_rc
            )));
        }
        Err(RoarError::npu_busy(
            "hexagon: DSP init timed out waiting for VTCM",
        ))
    }

    fn shutdown_dsp(&self) -> RoarResult<()> {
        self.invoke(ROAR_DSP_METHOD_SHUTDOWN, &[], &mut [])
    }

    fn l2_drain(&self) {
        let mut dummy = [0u8; 8];
        let _ = self.invoke(ROAR_DSP_METHOD_L2_DRAIN, &[], &mut [&mut dummy]);
    }
}

fn vtcm_retry_sleep(attempt: u32, elapsed: Duration) -> Option<Duration> {
    if attempt >= MAX_VTCM_RETRIES {
        return None;
    }
    if attempt == 0 || elapsed < VTCM_RETRY_BUDGET {
        let cap = Duration::from_millis(VTCM_RETRY_MS);
        let sleep = if elapsed < VTCM_RETRY_BUDGET {
            cap.min(VTCM_RETRY_BUDGET - elapsed)
        } else {
            cap
        };
        Some(sleep)
    } else {
        None
    }
}

#[inline]
pub fn as_bytes<T: Copy>(v: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((v as *const T).cast::<u8>(), std::mem::size_of::<T>()) }
}

#[inline]
pub fn as_bytes_mut<T: Copy>(v: &mut T) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut((v as *mut T).cast::<u8>(), std::mem::size_of::<T>()) }
}

#[inline]
pub fn f32_slice_as_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

#[inline]
pub fn copy_bytes_to_f32(src: &[u8], dst: &mut [f32]) {
    let nbytes = std::mem::size_of_val(dst);
    assert!(src.len() >= nbytes, "source slice too short for f32 copy");
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), nbytes);
    }
}

/// Packs a FastRPC scalar descriptor: `(method << 24) | (n_in << 16) | (n_out << 8)`.
#[inline]
pub const fn remote_scalars_make(method: u32, n_in: u32, n_out: u32) -> u32 {
    ((method & 0x1f) << 24) | ((n_in & 0xff) << 16) | ((n_out & 0xff) << 8)
}

/// Decodes BCD `ARCH_VER` returned by `DSPRPC_GET_DSP_INFO` (e.g. `0x8c75` -> `75`).
#[inline]
pub const fn decode_arch_ver_bcd(capability: u32) -> u32 {
    let b = capability & 0xff;
    (b >> 4) * 10 + (b & 0x0f)
}

/// Validates that the detected Hexagon architecture is in the supported set `{73, 75, 79}`.
/// Never clamps `< 73` down to `v73`.
pub fn validate_dsp_arch(arch: u32) -> RoarResult<u32> {
    if arch < 73 {
        return Err(RoarError::not_supported(format!(
            "hexagon: unsupported legacy DSP arch v{arch} (minimum v73)"
        )));
    }
    if SUPPORTED_ARCHES.contains(&arch) {
        Ok(arch)
    } else {
        Err(RoarError::not_supported(format!(
            "hexagon: unsupported DSP arch v{arch} (supported: {:?})",
            SUPPORTED_ARCHES
        )))
    }
}

pub fn skeleton_filename(arch: u32) -> String {
    format!("libroar_dsp_skel_v{arch}.so")
}

pub fn skeleton_uri(arch: u32) -> String {
    format!(
        "file:///{}?roar_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp",
        skeleton_filename(arch)
    )
}

pub fn read_udma_mode_env() -> u32 {
    match std::env::var("ROAR_HEXAGON_UDMA") {
        Ok(v) => match v.trim() {
            "0" => 0,
            "2" => 2,
            _ => 1,
        },
        Err(_) => 1,
    }
}

pub fn read_hmx_flags_env() -> u32 {
    let hmx_on = std::env::var("ROAR_HEXAGON_HMX")
        .map(|v| v.trim() != "0")
        .unwrap_or(true);
    if !hmx_on {
        return 0;
    }
    let attn_on = std::env::var("ROAR_HEXAGON_HMX_ATTN")
        .map(|v| v.trim() != "0")
        .unwrap_or(true);
    if attn_on {
        ROAR_INIT_HMX_ENABLE
    } else {
        ROAR_INIT_HMX_ENABLE | ROAR_INIT_HMX_DISABLE_ATTN
    }
}

/// Resolves encoder HMX mode flags from `ROAR_HEXAGON_HMX_MODE`.
/// Defaults to `0` (pure FP16 HMX). Set `ROAR_HEXAGON_HMX_MODE=hvx` (or `off`) to run HVX-only.
pub fn read_enc_hmx_mode_flag() -> u32 {
    match std::env::var("ROAR_HEXAGON_HMX_MODE")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("hvx" | "off") => crate::wire::ROAR_ENC_FLAG_FORCE_HVX,
        _ => 0,
    }
}

pub fn read_decode_chunk_env() -> usize {
    std::env::var("ROAR_HEXAGON_DECODE_CHUNK")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| n.clamp(1, crate::wire::ROAR_DSP_MAX_DECODE_CHUNK))
        .unwrap_or(12)
}

pub fn read_max_lanes_env(default_lanes: usize) -> usize {
    let fallback = default_lanes.clamp(1, crate::wire::ROAR_DSP_MAX_WHISPER_LANES);
    std::env::var("ROAR_HEXAGON_MAX_LANES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| n.clamp(1, crate::wire::ROAR_DSP_MAX_WHISPER_LANES))
        .unwrap_or(fallback)
}

/// Resolves optional FP16 HMX dispatch for batched Whisper decode (`n_act >= 4`).
/// Defaults to `true` (measured faster on S24 Ultra v75 on both Whisper Small and Turbo);
/// set `ROAR_HEXAGON_BATCH_HMX=0` (or `off`/`false`) to force HVX-only batched decode.
pub fn read_batch_hmx_env() -> bool {
    std::env::var("ROAR_HEXAGON_BATCH_HMX")
        .ok()
        .map(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false"
            )
        })
        .unwrap_or(true)
}

pub(crate) fn parse_keep_npu_env(val: Option<&str>) -> bool {
    val.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes"
        )
    })
}

pub(crate) fn read_keep_npu_env() -> bool {
    parse_keep_npu_env(std::env::var("ROAR_HEXAGON_KEEP_NPU").ok().as_deref())
}

fn is_debug_enabled() -> bool {
    std::env::var("ROAR_HEXAGON_DEBUG").is_ok_and(|v| v == "1")
}

/// Runs a blocking DSP start/shutdown call on a helper thread with a hard wall-clock watchdog.
///
/// Shared engine contract Section 6 Rule 2: a start call that hangs past the watchdog (3 s in production)
/// cannot be interrupted, so the caller gives up waiting immediately and treats the NPU as BROKEN.
pub(crate) fn run_with_watchdog<T: Send + 'static>(
    watchdog: Duration,
    f: impl FnOnce() -> RoarResult<T> + Send + 'static,
    timeout_msg: &'static str,
) -> RoarResult<T> {
    run_with_watchdog_cancelable(
        watchdog,
        roar_core::cancel::CancelCheck::none(),
        None,
        f,
        |_| {},
        timeout_msg,
    )
}

/// Runs a blocking DSP call on a helper thread with a wall-clock watchdog, polling every 25 ms
/// so `cancel` / `yield_requested` wake promptly without waiting the full watchdog.
///
/// If the helper finishes after the caller stopped listening (timeout, cancel, or yield),
/// `on_late_ok` is invoked immediately on the helper thread so late grants never leak DSP state.
pub(crate) fn run_with_watchdog_cancelable<T: Send + 'static>(
    watchdog: Duration,
    cancel: roar_core::cancel::CancelCheck<'_>,
    yield_requested: Option<&AtomicBool>,
    f: impl FnOnce() -> RoarResult<T> + Send + 'static,
    on_late_ok: impl FnOnce(&T) + Send + 'static,
    timeout_msg: &'static str,
) -> RoarResult<T> {
    let (tx, rx) = mpsc::channel();
    roar_core::raw_thread::RawThread::spawn_detached(move || {
        let res = f();
        if let Err(mpsc::SendError(Ok(val))) = tx.send(res) {
            on_late_ok(&val);
        }
    })
    .map_err(|e| {
        RoarError::hardware_failed(format!("hexagon: failed to spawn watchdog thread: {e}"))
    })?;
    let start = Instant::now();
    let slice = Duration::from_millis(25);
    loop {
        if cancel.is_cancelled() {
            drop(rx);
            return Err(RoarError::cancelled());
        }
        if yield_requested.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            drop(rx);
            return Err(RoarError::npu_busy(
                "hexagon: yield requested during DSP call",
            ));
        }
        let elapsed = start.elapsed();
        if elapsed >= watchdog {
            drop(rx);
            return Err(RoarError::timeout(timeout_msg));
        }
        let wait = watchdog.saturating_sub(elapsed).min(slice);
        match rx.recv_timeout(wait) {
            Ok(res) => return res,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                return Err(RoarError::hardware_failed(
                    "hexagon: DSP helper thread exited unexpectedly",
                ));
            }
        }
    }
}

/// Non-destructive check for whether the Hexagon NPU appears free without acquiring
/// VTCM/HMX/power. Returns `false` if unavailable, busy, errored, or timed out.
pub fn probe_npu_free(dsp_lib_dir: Option<&Path>) -> bool {
    let Ok(transport) = FastRpcTransport::open_with_watchdog(dsp_lib_dir, DEFAULT_START_WATCHDOG)
    else {
        return false;
    };
    let t = Arc::new(transport);
    match run_with_watchdog(
        DEFAULT_START_WATCHDOG,
        move || t.probe(),
        "hexagon: DSP probe hung > 3s",
    ) {
        Ok(out) => {
            out.vtcm_total_bytes >= MIN_VTCM_BYTES as u32
                && out.vtcm_avail_bytes >= MIN_VTCM_BYTES as u32
        }
        Err(_) => false,
    }
}

/// Optional options passed to [`DspResourceLease::acquire_guard_with_opts`].
#[derive(Default)]
pub(crate) struct AcquireOpts<'a, 'cb, 'f> {
    pub npu_wait_ms: u32,
    pub cancel: roar_core::cancel::CancelCheck<'a>,
    pub yield_requested: Option<&'a AtomicBool>,
    pub on_waiting: Option<&'cb mut (dyn FnMut() + Send + 'f)>,
    pub per_job_rule8_handled: bool,
}

/// Outcome metadata returned from [`DspResourceLease::acquire_guard_with_opts`].
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct AcquireMeta {
    pub hardware_wait_ms: f64,
    pub npu_dropped: bool,
    pub all_tries_free_full_wait: bool,
    pub saw_contention: bool,
}

enum TakeOutcome {
    Ready(RoarDspInitOut),
    Busy {
        reason: String,
        saw_vtcm_contention: bool,
        all_reported_full_free: bool,
    },
    Cancelled,
    Yielded,
    NotSupported(RoarError),
    Broken(RoarError),
}

#[derive(Debug, Clone, Copy)]
struct ProbeVtcmInfo {
    total: u32,
    avail: u32,
}

fn validate_probe_vtcm(probe: &RoarDspProbeOut, req_vtcm: u32) -> RoarResult<()> {
    if req_vtcm > 0 && probe.vtcm_total_bytes > 0 && probe.vtcm_total_bytes < req_vtcm {
        return Err(RoarError::not_supported(format!(
            "hexagon: total VTCM {} bytes is below required {} bytes",
            probe.vtcm_total_bytes, req_vtcm
        )));
    }
    Ok(())
}

/// Manages lazy acquisition, shared engine contract Section 6 contention rules, and automatic yield of
/// Hexagon DSP resources (VTCM / HMX / power votes).
pub(crate) struct DspResourceLease {
    lease_id: u64,
    active: AtomicBool,
    broken: AtomicBool,
    consecutive_all_free_busy_jobs: AtomicU32,
    watchdog: Duration,
    lock: Mutex<()>,
    init_req: RoarDspInitIn,
    #[cfg(test)]
    keep_npu_override: Option<bool>,
}

impl DspResourceLease {
    pub(crate) fn new(init_req: RoarDspInitIn, active: bool) -> Self {
        Self {
            lease_id: NEXT_LEASE_ID.fetch_add(1, Ordering::Relaxed),
            active: AtomicBool::new(active),
            broken: AtomicBool::new(false),
            consecutive_all_free_busy_jobs: AtomicU32::new(0),
            watchdog: DEFAULT_START_WATCHDOG,
            lock: Mutex::new(()),
            init_req,
            #[cfg(test)]
            keep_npu_override: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn set_watchdog(&mut self, watchdog: Duration) {
        self.watchdog = watchdog;
    }

    #[cfg(test)]
    pub(crate) fn set_keep_npu_override(&mut self, keep_npu: Option<bool>) {
        self.keep_npu_override = keep_npu;
    }

    #[cfg(test)]
    pub(crate) fn consecutive_all_free_busy_jobs(&self) -> u32 {
        self.consecutive_all_free_busy_jobs.load(Ordering::Acquire)
    }

    fn effective_keep_npu(&self) -> bool {
        #[cfg(test)]
        if let Some(v) = self.keep_npu_override {
            return v;
        }
        read_keep_npu_env()
    }

    pub(crate) fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    pub(crate) fn is_broken(&self) -> bool {
        self.broken.load(Ordering::Acquire)
    }

    fn lock_process(transport: &dyn DspTransport) -> Option<MutexGuard<'static, ()>> {
        if transport.is_process_shared() {
            Some(PROCESS_DSP_LOCK.lock().unwrap_or_else(|e| e.into_inner()))
        } else {
            None
        }
    }

    fn is_still_active_locked(&self, transport: &dyn DspTransport) -> bool {
        if transport.is_process_shared() {
            self.active.load(Ordering::Acquire)
                && ACTIVE_SHARED_LEASE_ID.load(Ordering::Acquire) == self.lease_id
        } else {
            self.active.load(Ordering::Acquire)
        }
    }

    /// Runs `probe()` under the 3 s start-call watchdog and checks total VTCM against requirement.
    pub(crate) fn probe_with_watchdog(
        &self,
        transport: &Arc<dyn DspTransport>,
    ) -> RoarResult<RoarDspProbeOut> {
        let t = Arc::clone(transport);
        let probe = run_with_watchdog(
            self.watchdog,
            move || t.probe(),
            "hexagon: DSP probe hung > 3s",
        );
        match probe {
            Ok(out) => {
                if let Err(e) = validate_probe_vtcm(&out, self.init_req.req_vtcm_bytes) {
                    self.broken.store(true, Ordering::Release);
                    return Err(e);
                }
                Ok(out)
            }
            Err(e) => {
                self.broken.store(true, Ordering::Release);
                Err(e)
            }
        }
    }

    /// Probes VTCM for Rule 8 contention evidence. Never turns a missing/unimplemented mock probe
    /// into a BROKEN error, but propagates Timeout (hung > 3 s), Cancelled, Yield, and
    /// NOT_SUPPORTED (total < need).
    fn probe_vtcm_for_contention(
        &self,
        transport: &Arc<dyn DspTransport>,
        cancel: roar_core::cancel::CancelCheck<'_>,
        yield_requested: Option<&AtomicBool>,
    ) -> Result<Option<ProbeVtcmInfo>, TakeOutcome> {
        let t = Arc::clone(transport);
        match run_with_watchdog_cancelable(
            self.watchdog,
            cancel,
            yield_requested,
            move || t.probe(),
            |_| {},
            "hexagon: DSP probe hung > 3s",
        ) {
            Ok(out) => {
                if let Err(e) = validate_probe_vtcm(&out, self.init_req.req_vtcm_bytes) {
                    return Err(TakeOutcome::NotSupported(e));
                }
                if out.vtcm_total_bytes == 0 {
                    Ok(None)
                } else {
                    Ok(Some(ProbeVtcmInfo {
                        total: out.vtcm_total_bytes,
                        avail: out.vtcm_avail_bytes,
                    }))
                }
            }
            Err(e) if e.detail == DetailCode::Cancelled => Err(TakeOutcome::Cancelled),
            Err(e) if e.detail == DetailCode::NpuBusy => Err(TakeOutcome::Yielded),
            Err(e) if e.detail == DetailCode::Timeout => Err(TakeOutcome::Broken(e)),
            Err(_) => Ok(None),
        }
    }

    fn try_take_once(
        &self,
        transport: &Arc<dyn DspTransport>,
        cancel: roar_core::cancel::CancelCheck<'_>,
        yield_requested: Option<&AtomicBool>,
    ) -> TakeOutcome {
        let pre_probe = match self.probe_vtcm_for_contention(transport, cancel, yield_requested) {
            Ok(info) => info,
            Err(outcome) => return outcome,
        };

        let req = self.init_req;
        let t = Arc::clone(transport);
        let t_late = Arc::clone(transport);
        let init_res = run_with_watchdog_cancelable(
            self.watchdog,
            cancel,
            yield_requested,
            move || t.init_dsp_once(&req),
            move |out| {
                // Late completion after timeout/cancel/yield: immediately release VTCM/HMX/power.
                if out.status == 0 {
                    let _ = t_late.shutdown_dsp();
                }
            },
            "hexagon: DSP init hung > 3s",
        );

        let out = match init_res {
            Ok(out) => out,
            Err(e) if e.detail == DetailCode::Cancelled => return TakeOutcome::Cancelled,
            Err(e) if e.detail == DetailCode::NpuBusy => return TakeOutcome::Yielded,
            Err(e) => return TakeOutcome::Broken(e),
        };

        let want_hmx = (req.hmx_flags & ROAR_INIT_HMX_ENABLE) != 0;

        if out.status == 0 {
            let partial_vtcm = req.req_vtcm_bytes > 0 && out.vtcm_bytes < req.req_vtcm_bytes;
            let partial_hmx = want_hmx && out.hmx_ok == 0;
            if partial_vtcm || partial_hmx {
                // Rule 6 partial-grant safety: release what was granted immediately.
                // Any rollback shutdown failure marks the lease BROKEN.
                let t_sd = Arc::clone(transport);
                if let Err(e) = run_with_watchdog(
                    self.watchdog,
                    move || t_sd.shutdown_dsp(),
                    "hexagon: DSP partial-grant shutdown hung > 3s",
                ) {
                    return TakeOutcome::Broken(e);
                }

                let post_probe =
                    match self.probe_vtcm_for_contention(transport, cancel, yield_requested) {
                        Ok(info) => info,
                        Err(outcome) => return outcome,
                    };
                let (all_free, saw_contention) = combine_probe_contention(pre_probe, post_probe);
                let reason = if partial_vtcm && partial_hmx {
                    format!(
                        "hexagon: partial grant (vtcm={} < {}, hmx_ok=0, hmx_rc={})",
                        out.vtcm_bytes, req.req_vtcm_bytes, out.hmx_rc
                    )
                } else if partial_vtcm {
                    format!(
                        "hexagon: partial VTCM grant ({} < {} bytes)",
                        out.vtcm_bytes, req.req_vtcm_bytes
                    )
                } else {
                    format!(
                        "hexagon: partial grant without HMX (hmx_ok=0, hmx_step={}, hmx_rc={})",
                        out.hmx_step, out.hmx_rc
                    )
                };
                return TakeOutcome::Busy {
                    reason,
                    saw_vtcm_contention: saw_contention,
                    all_reported_full_free: all_free,
                };
            }
            return TakeOutcome::Ready(out);
        }

        if out.status == 1 {
            let post_probe =
                match self.probe_vtcm_for_contention(transport, cancel, yield_requested) {
                    Ok(info) => info,
                    Err(outcome) => return outcome,
                };
            let (all_free, saw_contention) = combine_probe_contention(pre_probe, post_probe);
            return TakeOutcome::Busy {
                reason: format!(
                    "hexagon: DSP busy (status 1, vtcm={}, hmx_ok={}, hmx_step={}, hmx_rc={})",
                    out.vtcm_bytes, out.hmx_ok, out.hmx_step, out.hmx_rc
                ),
                saw_vtcm_contention: saw_contention,
                all_reported_full_free: all_free,
            };
        }

        if out.status == -4 {
            return TakeOutcome::NotSupported(RoarError::not_supported(format!(
                "hexagon: DSP reports unsupported hardware (status -4, vtcm={}, hmx_ok={})",
                out.vtcm_bytes, out.hmx_ok
            )));
        }

        TakeOutcome::Broken(RoarError::hardware_failed(format!(
            "hexagon: DSP init failed with status {} (vtcm={}, hmx_ok={}, hmx_step={}, hmx_rc={})",
            out.status, out.vtcm_bytes, out.hmx_ok, out.hmx_step, out.hmx_rc
        )))
    }

    fn mark_active_locked(&self, transport: &dyn DspTransport, out: &RoarDspInitOut, elapsed: Duration) {
        self.active.store(true, Ordering::Release);
        self.consecutive_all_free_busy_jobs
            .store(0, Ordering::Release);
        if transport.is_process_shared() {
            ACTIVE_SHARED_LEASE_ID.store(self.lease_id, Ordering::Release);
        }
        if is_debug_enabled() {
            eprintln!(
                "roar-hexagon lease ensure_active: elapsed_ms={:.2} hmx_present={} vtcm_kb={} n_workers={} udma_enabled={}",
                elapsed.as_secs_f64() * 1000.0,
                out.hmx_ok,
                out.vtcm_bytes / 1024,
                out.n_threads,
                out.udma_ok
            );
        }
    }

    fn yield_resources_inner(&self, transport: &Arc<dyn DspTransport>, keep_npu: bool) {
        if keep_npu || !self.active.load(Ordering::Acquire) {
            return;
        }
        let shared = transport.is_process_shared();
        if shared && ACTIVE_SHARED_LEASE_ID.load(Ordering::Acquire) != self.lease_id {
            // Another lease owns the module-wide g_ctx now; clear local flag without tearing it down.
            self.active.store(false, Ordering::Release);
            return;
        }
        let t0 = Instant::now();
        let t_sd = Arc::clone(transport);
        match run_with_watchdog(
            self.watchdog,
            move || t_sd.shutdown_dsp(),
            "hexagon: DSP shutdown hung > 3s",
        ) {
            Ok(()) => {
                self.active.store(false, Ordering::Release);
                if shared {
                    ACTIVE_SHARED_LEASE_ID.store(0, Ordering::Release);
                }
                if is_debug_enabled() {
                    eprintln!(
                        "roar-hexagon lease yield_resources: elapsed_ms={:.2}",
                        t0.elapsed().as_secs_f64() * 1000.0
                    );
                }
            }
            Err(e) if e.detail == DetailCode::Timeout => {
                // Bounded wait: never hang Drop/close() forever; mark broken & inactive.
                self.broken.store(true, Ordering::Release);
                self.active.store(false, Ordering::Release);
                if shared {
                    ACTIVE_SHARED_LEASE_ID.store(0, Ordering::Release);
                }
                if is_debug_enabled() {
                    eprintln!(
                        "roar-hexagon lease yield_resources timed out (marking broken): elapsed_ms={:.2} err={e}",
                        t0.elapsed().as_secs_f64() * 1000.0
                    );
                }
            }
            Err(e) => {
                if is_debug_enabled() {
                    eprintln!(
                        "roar-hexagon lease yield_resources failed (keeping active for retry): elapsed_ms={:.2} err={e}",
                        t0.elapsed().as_secs_f64() * 1000.0
                    );
                }
            }
        }
    }

    /// Single non-waiting check at model load (Checklist (f) + Rules 1, 2, 5).
    ///
    /// - `READY`: immediately releases resources (Rule 5) and returns `Ok(Some(out))`.
    /// - `BUSY`: does NOT fail load and does NOT drop NPU (Rule 1); returns `Ok(None)`.
    /// - `NOT_SUPPORTED` / `BROKEN` / `TIMEOUT`: marks `broken = true` and returns `Err`.
    pub(crate) fn validate_at_load(
        &self,
        transport: &Arc<dyn DspTransport>,
    ) -> RoarResult<Option<RoarDspInitOut>> {
        if self.is_broken() {
            return Err(RoarError::hardware_failed("hexagon: NPU already dropped"));
        }
        let _process_guard = Self::lock_process(transport.as_ref());
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.is_still_active_locked(transport.as_ref()) {
            return Ok(None);
        }
        let t0 = Instant::now();
        match self.try_take_once(transport, roar_core::cancel::CancelCheck::none(), None) {
            TakeOutcome::Ready(out) => {
                self.mark_active_locked(transport.as_ref(), &out, t0.elapsed());
                self.yield_resources_inner(transport, self.effective_keep_npu());
                Ok(Some(out))
            }
            TakeOutcome::Busy { reason, .. } => {
                if is_debug_enabled() {
                    eprintln!("roar-hexagon lease validate_at_load busy (keeping untried): {reason}");
                }
                Ok(None)
            }
            TakeOutcome::Cancelled => Err(RoarError::cancelled()),
            TakeOutcome::Yielded => Ok(None),
            TakeOutcome::NotSupported(e) => {
                self.broken.store(true, Ordering::Release);
                Err(e)
            }
            TakeOutcome::Broken(e) => {
                self.broken.store(true, Ordering::Release);
                Err(e)
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn ensure_active(
        &self,
        transport: &Arc<dyn DspTransport>,
    ) -> RoarResult<Option<RoarDspInitOut>> {
        if self.is_broken() {
            return Err(RoarError::hardware_failed("hexagon: NPU already dropped"));
        }
        let _process_guard = Self::lock_process(transport.as_ref());
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.is_still_active_locked(transport.as_ref()) {
            return Ok(None);
        }
        let t0 = Instant::now();
        match self.try_take_once(transport, roar_core::cancel::CancelCheck::none(), None) {
            TakeOutcome::Ready(out) => {
                self.mark_active_locked(transport.as_ref(), &out, t0.elapsed());
                Ok(Some(out))
            }
            TakeOutcome::Busy { reason, .. } => Err(RoarError::npu_busy(reason)),
            TakeOutcome::Cancelled => Err(RoarError::cancelled()),
            TakeOutcome::Yielded => Err(RoarError::npu_busy("hexagon: yield requested")),
            TakeOutcome::NotSupported(e) | TakeOutcome::Broken(e) => {
                self.broken.store(true, Ordering::Release);
                Err(e)
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn yield_resources_with_keep_npu(
        &self,
        transport: &Arc<dyn DspTransport>,
        keep_npu: bool,
    ) {
        if keep_npu {
            return;
        }
        let _process_guard = Self::lock_process(transport.as_ref());
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.yield_resources_inner(transport, keep_npu);
    }

    #[cfg(test)]
    pub(crate) fn yield_resources(&self, transport: &Arc<dyn DspTransport>) {
        self.yield_resources_with_keep_npu(transport, self.effective_keep_npu());
    }

    pub(crate) fn force_shutdown(&self, transport: &Arc<dyn DspTransport>) {
        if !self.active.load(Ordering::Acquire) {
            return;
        }
        let _process_guard = Self::lock_process(transport.as_ref());
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.yield_resources_inner(transport, false);
    }

    pub(crate) fn acquire_guard_with_opts<'a>(
        &'a self,
        transport: &'a Arc<dyn DspTransport>,
        opts: &mut AcquireOpts<'_, '_, '_>,
    ) -> Result<(DspLeaseGuard<'a>, AcquireMeta), (RoarError, AcquireMeta)> {
        let mut meta = AcquireMeta::default();
        if self.is_broken() {
            meta.npu_dropped = true;
            return Err((
                RoarError::hardware_failed("hexagon: NPU dropped for this model"),
                meta,
            ));
        }

        let start = Instant::now();
        let wait_budget = Duration::from_millis(opts.npu_wait_ms as u64);
        let mut waited = false;
        let mut emitted_waiting = false;
        let mut saw_any_vtcm_contention = false;
        let mut all_probes_reported_full_free = true;
        let mut last_busy_reason;

        loop {
            if opts.cancel.is_cancelled() {
                if waited {
                    meta.hardware_wait_ms = start.elapsed().as_secs_f64() * 1000.0;
                }
                return Err((RoarError::cancelled(), meta));
            }
            if opts
                .yield_requested
                .is_some_and(|f| f.load(Ordering::Acquire))
            {
                if waited {
                    meta.hardware_wait_ms = start.elapsed().as_secs_f64() * 1000.0;
                }
                return Err((
                    RoarError::npu_busy("hexagon: yield requested while waiting for NPU"),
                    meta,
                ));
            }

            let outcome = {
                let process_guard = Self::lock_process(transport.as_ref());
                let guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                if self.is_broken() {
                    meta.npu_dropped = true;
                    return Err((
                        RoarError::hardware_failed("hexagon: NPU dropped for this model"),
                        meta,
                    ));
                }
                if self.is_still_active_locked(transport.as_ref()) {
                    drop(guard);
                    if waited {
                        meta.hardware_wait_ms = start.elapsed().as_secs_f64() * 1000.0;
                    }
                    return Ok((
                        DspLeaseGuard {
                            lease: self,
                            transport: Arc::clone(transport),
                            _process_guard: process_guard,
                        },
                        meta,
                    ));
                }
                let take_t0 = Instant::now();
                let outcome = self.try_take_once(transport, opts.cancel, opts.yield_requested);
                match outcome {
                    TakeOutcome::Ready(out) => {
                        self.mark_active_locked(transport.as_ref(), &out, take_t0.elapsed());
                        drop(guard);
                        if waited {
                            meta.hardware_wait_ms = start.elapsed().as_secs_f64() * 1000.0;
                        }
                        return Ok((
                            DspLeaseGuard {
                                lease: self,
                                transport: Arc::clone(transport),
                                _process_guard: process_guard,
                            },
                            meta,
                        ));
                    }
                    other => other,
                }
            };

            match outcome {
                TakeOutcome::Ready(_) => unreachable!(),
                TakeOutcome::Cancelled => {
                    if waited {
                        meta.hardware_wait_ms = start.elapsed().as_secs_f64() * 1000.0;
                    }
                    return Err((RoarError::cancelled(), meta));
                }
                TakeOutcome::Yielded => {
                    if waited {
                        meta.hardware_wait_ms = start.elapsed().as_secs_f64() * 1000.0;
                    }
                    return Err((
                        RoarError::npu_busy("hexagon: yield requested while waiting for NPU"),
                        meta,
                    ));
                }
                TakeOutcome::NotSupported(e) => {
                    self.broken.store(true, Ordering::Release);
                    meta.npu_dropped = true;
                    if waited {
                        meta.hardware_wait_ms = start.elapsed().as_secs_f64() * 1000.0;
                    }
                    return Err((e, meta));
                }
                TakeOutcome::Broken(e) => {
                    self.broken.store(true, Ordering::Release);
                    meta.npu_dropped = true;
                    if waited {
                        meta.hardware_wait_ms = start.elapsed().as_secs_f64() * 1000.0;
                    }
                    return Err((e, meta));
                }
                TakeOutcome::Busy {
                    reason,
                    saw_vtcm_contention,
                    all_reported_full_free,
                } => {
                    if saw_vtcm_contention {
                        saw_any_vtcm_contention = true;
                    }
                    if !all_reported_full_free {
                        all_probes_reported_full_free = false;
                    }
                    last_busy_reason = reason;
                }
            }

            let elapsed = start.elapsed();
            if elapsed >= wait_budget {
                if waited {
                    meta.hardware_wait_ms = elapsed.as_secs_f64() * 1000.0;
                }
                meta.saw_contention = saw_any_vtcm_contention;
                meta.all_tries_free_full_wait = wait_budget > Duration::ZERO
                    && elapsed >= wait_budget
                    && all_probes_reported_full_free
                    && !saw_any_vtcm_contention;
                if saw_any_vtcm_contention {
                    self.consecutive_all_free_busy_jobs
                        .store(0, Ordering::Release);
                } else if !opts.per_job_rule8_handled && meta.all_tries_free_full_wait {
                    // Rule 8: all VTCM reported free on every try for the full wait limit.
                    let count = self
                        .consecutive_all_free_busy_jobs
                        .fetch_add(1, Ordering::AcqRel)
                        + 1;
                    if count >= ALL_FREE_BUSY_JOBS_TO_DROP {
                        self.broken.store(true, Ordering::Release);
                        meta.npu_dropped = true;
                        return Err((
                            RoarError::hardware_failed(format!(
                                "hexagon: NPU unavailable across {count} consecutive jobs with full VTCM reported free ({last_busy_reason})"
                            )),
                            meta,
                        ));
                    }
                }
                return Err((RoarError::npu_busy(last_busy_reason), meta));
            }

            waited = true;
            if !emitted_waiting {
                emitted_waiting = true;
                if let Some(cb) = opts.on_waiting.as_deref_mut() {
                    cb();
                }
            }

            let mut remaining = wait_budget.saturating_sub(elapsed);
            let mut to_sleep = remaining.min(Duration::from_millis(VTCM_RETRY_MS));
            while !to_sleep.is_zero() {
                if opts.cancel.is_cancelled() {
                    meta.hardware_wait_ms = start.elapsed().as_secs_f64() * 1000.0;
                    return Err((RoarError::cancelled(), meta));
                }
                if opts
                    .yield_requested
                    .is_some_and(|f| f.load(Ordering::Acquire))
                {
                    meta.hardware_wait_ms = start.elapsed().as_secs_f64() * 1000.0;
                    return Err((
                        RoarError::npu_busy("hexagon: yield requested while waiting for NPU"),
                        meta,
                    ));
                }
                let slice = to_sleep.min(Duration::from_millis(WAIT_POLL_SLICE_MS));
                std::thread::sleep(slice);
                remaining = wait_budget.saturating_sub(start.elapsed());
                to_sleep = to_sleep.saturating_sub(slice).min(remaining);
            }
        }
    }

    /// Acquires the DSP lease for a `SpeechModel::transcribe` run and accumulates wait/contention
    /// metadata into `opts.lease_stats` on both success and failure.
    pub(crate) fn acquire_for_run<'a>(
        &'a self,
        transport: &'a Arc<dyn DspTransport>,
        opts: &mut roar_core::RunOptions<'_>,
    ) -> RoarResult<DspLeaseGuard<'a>> {
        let mut acq_opts = AcquireOpts {
            npu_wait_ms: opts.npu_wait_ms,
            cancel: opts.cancel,
            yield_requested: opts.yield_requested,
            on_waiting: opts.on_npu_waiting.as_deref_mut(),
            per_job_rule8_handled: opts.per_job_rule8_handled,
        };
        match self.acquire_guard_with_opts(transport, &mut acq_opts) {
            Ok((guard, meta)) => {
                if let Some(stats) = opts.lease_stats.as_deref_mut() {
                    stats.hardware_wait_ms += meta.hardware_wait_ms;
                    stats.npu_dropped |= meta.npu_dropped;
                    stats.saw_contention |= meta.saw_contention;
                }
                Ok(guard)
            }
            Err((err, meta)) => {
                if let Some(stats) = opts.lease_stats.as_deref_mut() {
                    stats.hardware_wait_ms += meta.hardware_wait_ms;
                    stats.npu_dropped |= meta.npu_dropped;
                    stats.saw_contention |= meta.saw_contention;
                    stats.all_tries_free_full_wait =
                        meta.all_tries_free_full_wait && !stats.saw_contention;
                }
                Err(err)
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn acquire_guard<'a>(
        &'a self,
        transport: &'a Arc<dyn DspTransport>,
    ) -> RoarResult<DspLeaseGuard<'a>> {
        let mut opts = AcquireOpts::default();
        self.acquire_guard_with_opts(transport, &mut opts)
            .map(|(g, _)| g)
            .map_err(|(e, _)| e)
    }
}

fn combine_probe_contention(
    pre: Option<ProbeVtcmInfo>,
    post: Option<ProbeVtcmInfo>,
) -> (bool, bool) {
    // Returns (all_reported_full_free, saw_contention).
    let mut all_free = true;
    let mut saw_contention = false;
    for probe in [pre, post] {
        match probe {
            Some(info) if info.total > 0 => {
                if info.avail < info.total {
                    saw_contention = true;
                    all_free = false;
                }
            }
            _ => {
                all_free = false;
            }
        }
    }
    (all_free, saw_contention)
}

pub(crate) struct DspLeaseGuard<'a> {
    lease: &'a DspResourceLease,
    transport: Arc<dyn DspTransport>,
    _process_guard: Option<MutexGuard<'static, ()>>,
}

impl Drop for DspLeaseGuard<'_> {
    fn drop(&mut self) {
        // Yield strictly BEFORE `_process_guard` drops so PROCESS_DSP_LOCK serializes the entire
        // active window including shutdown on shared g_ctx transports.
        let _guard = self.lease.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.lease
            .yield_resources_inner(&self.transport, self.lease.effective_keep_npu());
    }
}

fn dir_has_roar_skeleton(dir: &Path) -> bool {
    SUPPORTED_ARCHES
        .iter()
        .any(|&arch| dir.join(skeleton_filename(arch)).is_file())
}

pub(crate) fn resolve_dsp_lib_dir_with(
    explicit: Option<&Path>,
    roar_env: Option<&str>,
    adsp_env: Option<&str>,
    dsp_env: Option<&str>,
    remembered: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(p) = explicit
        && !p.as_os_str().is_empty()
    {
        return Some(p.to_path_buf());
    }
    if let Some(v) = roar_env.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(PathBuf::from(v));
    }
    let mut first_non_empty: Option<PathBuf> = None;
    for env_val in [adsp_env, dsp_env].into_iter().flatten() {
        for seg in env_val.split(';') {
            let trimmed = seg.trim();
            if trimmed.is_empty() {
                continue;
            }
            let candidate = Path::new(trimmed);
            if first_non_empty.is_none() {
                first_non_empty = Some(candidate.to_path_buf());
            }
            if dir_has_roar_skeleton(candidate) {
                return Some(candidate.to_path_buf());
            }
        }
    }
    if let Some(rem) = remembered
        && !rem.as_os_str().is_empty()
        && dir_has_roar_skeleton(rem)
    {
        return Some(rem.to_path_buf());
    }
    for &sys_dir in DSP_SYSTEM_DIRS {
        let candidate = Path::new(sys_dir);
        if dir_has_roar_skeleton(candidate) {
            return Some(candidate.to_path_buf());
        }
    }
    first_non_empty
}

pub fn resolve_dsp_lib_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    let roar_env = std::env::var("ROAR_DSP_LIB_DIR").ok();
    let adsp_env = std::env::var("ADSP_LIBRARY_PATH").ok();
    let dsp_env = std::env::var("DSP_LIBRARY_PATH").ok();
    let remembered = LAST_ROAR_DSP_DIR
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let resolved = resolve_dsp_lib_dir_with(
        explicit,
        roar_env.as_deref(),
        adsp_env.as_deref(),
        dsp_env.as_deref(),
        remembered.as_deref(),
    );
    if let Some(ref dir) = resolved
        && dir_has_roar_skeleton(dir)
    {
        *LAST_ROAR_DSP_DIR.lock().unwrap_or_else(|e| e.into_inner()) = Some(dir.clone());
    }
    resolved
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RemoteBuf {
    pub pv: *mut c_void,
    pub n_len: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union RemoteArg {
    pub buf: RemoteBuf,
    pub h: u32,
    pub h64: u64,
}

#[repr(C)]
struct RemoteDspCapability {
    domain: u32,
    attribute_id: u32,
    capability: u32,
}

#[repr(C)]
struct RemoteRpcControlUnsignedModule {
    domain: c_int,
    enable: c_int,
}

#[repr(C)]
struct RemoteRpcControlLatency {
    enable: u32,
    latency: u32,
}

const _: () = {
    assert!(std::mem::size_of::<RemoteBuf>() == 2 * std::mem::size_of::<usize>());
    assert!(std::mem::size_of::<RemoteArg>() == std::mem::size_of::<RemoteBuf>());
    assert!(std::mem::size_of::<RemoteDspCapability>() == 12);
    assert!(std::mem::size_of::<RemoteRpcControlUnsignedModule>() == 8);
    assert!(std::mem::size_of::<RemoteRpcControlLatency>() == 8);
};

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
    fn setenv(name: *const c_char, value: *const c_char, overwrite: c_int) -> c_int;
}

type FnRemoteHandleControl = unsafe extern "C" fn(u32, *mut c_void, u32) -> c_int;
type FnRemoteSessionControl = unsafe extern "C" fn(u32, *mut c_void, u32) -> c_int;
type FnRemoteHandle64Open = unsafe extern "C" fn(*const c_char, *mut u64) -> c_int;
type FnRemoteHandle64Invoke = unsafe extern "C" fn(u64, u32, *mut RemoteArg) -> c_int;
type FnRemoteHandle64Close = unsafe extern "C" fn(u64) -> c_int;
type FnRemoteHandle64Control = unsafe extern "C" fn(u64, u32, *mut c_void, u32) -> c_int;
type FnRpcmemInit = unsafe extern "C" fn();
type FnRpcmemAlloc2 = unsafe extern "C" fn(c_int, u32, usize) -> *mut c_void;
type FnRpcmemAlloc = unsafe extern "C" fn(c_int, u32, c_int) -> *mut c_void;
type FnRpcmemFree = unsafe extern "C" fn(*mut c_void);
type FnRpcmemToFd = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnRemoteMemMap = unsafe extern "C" fn(c_int, c_int, c_int, u64, usize, *mut u64) -> c_int;
type FnRemoteMemUnmap = unsafe extern "C" fn(c_int, u64, usize) -> c_int;

#[cfg(unix)]
unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> RoarResult<T> {
    let c_name = CString::new(name).unwrap();
    let ptr = unsafe { dlsym(handle, c_name.as_ptr()) };
    if ptr.is_null() {
        Err(RoarError::backend(format!("hexagon: dlsym({name}) failed")))
    } else {
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
    }
}

pub(crate) fn merge_dsp_library_path(dir: &str, existing: Option<&str>) -> String {
    fn push_unique<'a>(parts: &mut Vec<&'a str>, raw: &'a str) {
        let seg = raw.trim();
        if !seg.is_empty() && !parts.contains(&seg) {
            parts.push(seg);
        }
    }
    let mut parts: Vec<&str> = Vec::new();
    push_unique(&mut parts, dir);
    if let Some(val) = existing {
        for seg in val.split(';') {
            push_unique(&mut parts, seg);
        }
    }
    for &sys_dir in DSP_SYSTEM_DIRS {
        push_unique(&mut parts, sys_dir);
    }
    parts.join(";")
}

#[cfg(any(unix, test))]
pub(crate) fn ensure_dsp_library_path_with(
    dsp_dir: Option<&Path>,
    cur_adsp: Option<&str>,
    cur_dsp: Option<&str>,
    mut set_env: impl FnMut(&str, &str),
) {
    let Some(dir_str) = dsp_dir
        .and_then(|p| p.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return;
    };
    let merged_adsp = merge_dsp_library_path(dir_str, cur_adsp);
    let dsp_base = cur_dsp.filter(|s| !s.trim().is_empty()).or(cur_adsp);
    let merged_dsp = merge_dsp_library_path(dir_str, dsp_base);
    if cur_adsp != Some(merged_adsp.as_str()) {
        set_env("ADSP_LIBRARY_PATH", &merged_adsp);
    }
    if cur_dsp != Some(merged_dsp.as_str()) {
        set_env("DSP_LIBRARY_PATH", &merged_dsp);
    }
}

#[cfg(unix)]
fn set_env_var(key: &str, val: &str) {
    if let (Ok(k), Ok(v)) = (CString::new(key), CString::new(val)) {
        unsafe {
            setenv(k.as_ptr(), v.as_ptr(), 1);
        }
    }
}

#[cfg(unix)]
pub(crate) fn ensure_dsp_library_path(dsp_dir: Option<&Path>) {
    let _guard = DSP_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cur_adsp = std::env::var("ADSP_LIBRARY_PATH").ok();
    let cur_dsp = std::env::var("DSP_LIBRARY_PATH").ok();
    ensure_dsp_library_path_with(
        dsp_dir,
        cur_adsp.as_deref(),
        cur_dsp.as_deref(),
        set_env_var,
    );
}

struct FastRpcApi {
    remote_handle_control: FnRemoteHandleControl,
    remote_session_control: FnRemoteSessionControl,
    remote_handle64_open: FnRemoteHandle64Open,
    remote_handle64_invoke: FnRemoteHandle64Invoke,
    remote_handle64_close: FnRemoteHandle64Close,
    remote_handle64_control: Option<FnRemoteHandle64Control>,
    rpcmem_alloc2: Option<FnRpcmemAlloc2>,
    rpcmem_alloc: FnRpcmemAlloc,
    rpcmem_free: FnRpcmemFree,
    rpcmem_to_fd: Option<FnRpcmemToFd>,
    remote_mem_map: Option<FnRemoteMemMap>,
    remote_mem_unmap: Option<FnRemoteMemUnmap>,
}

unsafe impl Send for FastRpcApi {}
unsafe impl Sync for FastRpcApi {}

impl FastRpcApi {
    #[cfg(unix)]
    fn load(dsp_dir: Option<&Path>) -> RoarResult<Self> {
        ensure_dsp_library_path(dsp_dir);

        let mut handle = unsafe { dlopen(c"libcdsprpc.so".as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        let mut last_err = String::new();
        if handle.is_null() {
            let e = unsafe { dlerror() };
            if !e.is_null() {
                last_err = unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned();
            }
            handle =
                unsafe { dlopen(c"/vendor/lib64/libcdsprpc.so".as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                let e2 = unsafe { dlerror() };
                if !e2.is_null() {
                    last_err = unsafe { CStr::from_ptr(e2) }.to_string_lossy().into_owned();
                }
            }
        }
        if handle.is_null() {
            return Err(RoarError::backend(format!(
                "hexagon: libcdsprpc.so unavailable: {last_err}"
            )));
        }

        let api = unsafe {
            Self {
                remote_handle_control: load_sym(handle, "remote_handle_control")?,
                remote_session_control: load_sym(handle, "remote_session_control")?,
                remote_handle64_open: load_sym(handle, "remote_handle64_open")?,
                remote_handle64_invoke: load_sym(handle, "remote_handle64_invoke")?,
                remote_handle64_close: load_sym(handle, "remote_handle64_close")?,
                remote_handle64_control: load_sym(handle, "remote_handle64_control").ok(),
                rpcmem_alloc2: load_sym(handle, "rpcmem_alloc2").ok(),
                rpcmem_alloc: load_sym(handle, "rpcmem_alloc")?,
                rpcmem_free: load_sym(handle, "rpcmem_free")?,
                rpcmem_to_fd: load_sym(handle, "rpcmem_to_fd").ok(),
                remote_mem_map: load_sym(handle, "remote_mem_map").ok(),
                remote_mem_unmap: load_sym(handle, "remote_mem_unmap").ok(),
            }
        };
        if let Ok(init) = unsafe { load_sym::<FnRpcmemInit>(handle, "rpcmem_init") } {
            RPCMEM_INIT_ONCE.call_once(|| unsafe {
                init();
            });
        }
        Ok(api)
    }

    fn query_attr(&self, attr_id: u32) -> Result<u32, c_int> {
        let mut cap = RemoteDspCapability {
            domain: CDSP_DOMAIN_ID as u32,
            attribute_id: attr_id,
            capability: 0,
        };
        let rc = unsafe {
            (self.remote_handle_control)(
                DSPRPC_GET_DSP_INFO,
                (&mut cap as *mut RemoteDspCapability).cast(),
                std::mem::size_of::<RemoteDspCapability>() as u32,
            )
        };
        if rc == 0 {
            Ok(cap.capability)
        } else {
            Err(rc)
        }
    }

    fn probe_cdsp_capabilities(&self, dsp_dir: Option<&Path>) -> RoarResult<u32> {
        // Note: on SM8650 libcdsprpc.so, attr 0 (DOMAIN_SUPPORT) can return 0 even when CDSP is
        // active; query ARCH_VER + UNSIGNED_PD_SUPPORT + HVX_128B + VTCM directly as the ground truth.
        let arch_raw = self.query_attr(REMOTE_DSP_ATTR_ARCH_VER).map_err(|rc| {
            RoarError::backend(format!(
                "hexagon: ARCH_VER query failed: 0x{:08x}",
                rc as u32
            ))
        })?;
        let arch = validate_dsp_arch(decode_arch_ver_bcd(arch_raw))?;

        let unsigned_pd = self
            .query_attr(REMOTE_DSP_ATTR_UNSIGNED_PD_SUPPORT)
            .map_err(|rc| {
                RoarError::not_supported(format!(
                    "hexagon: UNSIGNED_PD_SUPPORT query failed: 0x{:08x}",
                    rc as u32
                ))
            })?;
        if unsigned_pd == 0 {
            return Err(RoarError::not_supported(format!(
                "hexagon: unsigned PD unsupported (unsigned_pd={unsigned_pd}, arch=v{arch})"
            )));
        }

        let hvx_128 = self
            .query_attr(REMOTE_DSP_ATTR_HVX_SUPPORT_128B)
            .map_err(|rc| {
                RoarError::not_supported(format!(
                    "hexagon: HVX_SUPPORT_128B query failed: 0x{:08x}",
                    rc as u32
                ))
            })?;
        if hvx_128 < 1 {
            return Err(RoarError::not_supported(format!(
                "hexagon: no 128B HVX units available (hvx_128={hvx_128})"
            )));
        }

        let vtcm_page = self.query_attr(REMOTE_DSP_ATTR_VTCM_PAGE).unwrap_or(0) as u64;
        let vtcm_count = self.query_attr(REMOTE_DSP_ATTR_VTCM_COUNT).unwrap_or(0) as u64;
        let vtcm_bytes = vtcm_page.saturating_mul(vtcm_count);
        if vtcm_bytes < MIN_VTCM_BYTES {
            return Err(RoarError::not_supported(format!(
                "hexagon: insufficient VTCM (page={vtcm_page} count={vtcm_count} total={vtcm_bytes} < {MIN_VTCM_BYTES})"
            )));
        }

        if let Ok(img_cfg) = self.query_attr(REMOTE_DSP_ATTR_DSP_IMAGE_CONFIG)
            && img_cfg == DSP_IMAGE_CONFIG_AUDIO
        {
            return Err(RoarError::not_supported(
                "hexagon: CDSP reports audio-only DSP image",
            ));
        }

        if let Some(dir) = dsp_dir {
            let skel_path = dir.join(skeleton_filename(arch));
            if !skel_path.is_file() {
                return Err(RoarError::not_supported(format!(
                    "hexagon: missing DSP skeleton '{}'",
                    skel_path.display()
                )));
            }
        }
        Ok(arch)
    }

    fn enable_unsigned_pd(&self) -> RoarResult<()> {
        let mut cfg = RemoteRpcControlUnsignedModule {
            domain: CDSP_DOMAIN_ID,
            enable: 1,
        };
        let rc = unsafe {
            (self.remote_session_control)(
                DSPRPC_CONTROL_UNSIGNED_MODULE,
                (&mut cfg as *mut RemoteRpcControlUnsignedModule).cast(),
                std::mem::size_of::<RemoteRpcControlUnsignedModule>() as u32,
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(RoarError::backend(format!(
                "hexagon: enable_unsigned_pd failed: 0x{:08x}",
                rc as u32
            )))
        }
    }

    fn open(&self, uri: &str) -> RoarResult<u64> {
        let c_uri = CString::new(uri)
            .map_err(|_| RoarError::invalid_arg("hexagon: invalid skeleton URI"))?;
        let mut h = 0u64;
        let rc = unsafe { (self.remote_handle64_open)(c_uri.as_ptr(), &mut h) };
        if rc != 0 {
            return Err(RoarError::backend(format!(
                "hexagon: remote_handle64_open({uri}) failed: 0x{:08x}",
                rc as u32
            )));
        }
        if let Some(ctrl) = self.remote_handle64_control {
            let mut lc = RemoteRpcControlLatency {
                enable: RPC_POLL_QOS,
                latency: 1000,
            };
            let _ = unsafe {
                ctrl(
                    h,
                    DSPRPC_CONTROL_LATENCY,
                    (&mut lc as *mut RemoteRpcControlLatency).cast(),
                    std::mem::size_of::<RemoteRpcControlLatency>() as u32,
                )
            };
        }
        Ok(h)
    }

    fn alloc_rpcmem(&self, size: usize) -> RoarResult<*mut u8> {
        let ptr = if let Some(alloc2) = self.rpcmem_alloc2 {
            unsafe { alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, size) }
        } else {
            let sz = c_int::try_from(size).map_err(|_| {
                RoarError::backend(format!(
                    "hexagon: rpcmem_alloc({size}) overflows c_int without rpcmem_alloc2"
                ))
            })?;
            unsafe { (self.rpcmem_alloc)(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, sz) }
        };
        if ptr.is_null() {
            Err(RoarError::new(
                roar_core::DetailCode::OutOfMemory,
                format!("hexagon: rpcmem_alloc({size}) returned NULL"),
            ))
        } else {
            Ok(ptr.cast())
        }
    }

    fn to_fd(&self, ptr: *mut u8) -> RoarResult<c_int> {
        let f = self
            .rpcmem_to_fd
            .ok_or_else(|| RoarError::backend("hexagon: rpcmem_to_fd missing"))?;
        let fd = unsafe { f(ptr.cast()) };
        if fd < 0 {
            Err(RoarError::backend("hexagon: rpcmem_to_fd returned < 0"))
        } else {
            Ok(fd)
        }
    }

    fn map_static(&self, fd: c_int, vaddr: u64, size: usize) -> RoarResult<u64> {
        let f = self
            .remote_mem_map
            .ok_or_else(|| RoarError::backend("hexagon: remote_mem_map missing"))?;
        let mut rva = 0u64;
        // flags = 0 (REMOTE_MAP_MEM_STATIC, writeback cached).
        let rc = unsafe { f(CDSP_DOMAIN_ID, fd, 0, vaddr, size, &mut rva) };
        if rc == 0 {
            Ok(rva)
        } else {
            Err(RoarError::backend(format!(
                "hexagon: remote_mem_map(size={size}) failed: 0x{:08x}",
                rc as u32
            )))
        }
    }

    fn unmap_static(&self, rva: u64, size: usize) {
        if let Some(f) = self.remote_mem_unmap {
            unsafe {
                let _ = f(CDSP_DOMAIN_ID, rva, size);
            }
        }
    }

    fn free_rpcmem(&self, ptr: *mut u8) {
        if !ptr.is_null() {
            unsafe {
                (self.rpcmem_free)(ptr.cast());
            }
        }
    }
}

/// Shared handle wrapper guaranteeing `remote_handle64_close` runs strictly AFTER every
/// [`RpcmemSlab`] referencing it has executed `remote_mem_unmap` and `rpcmem_free`.
struct FastRpcHandle {
    api: FastRpcApi,
    handle: u64,
    arch: u32,
}

impl Drop for FastRpcHandle {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.remote_handle64_close)(self.handle);
        }
    }
}

struct RpcmemSlab {
    // Holds Arc<FastRpcHandle> so unmap + free ALWAYS happen while the handle is still open.
    core: Arc<FastRpcHandle>,
    ptr: *mut u8,
    len: usize,
    rva: u64,
}

unsafe impl Send for RpcmemSlab {}

impl DspSlab for RpcmemSlab {
    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    fn dsp_va(&self) -> u64 {
        self.rva
    }

    fn len(&self) -> usize {
        self.len
    }
}

impl Drop for RpcmemSlab {
    fn drop(&mut self) {
        if self.rva != 0 {
            self.core.api.unmap_static(self.rva, self.len);
            self.rva = 0;
        }
        if !self.ptr.is_null() {
            self.core.api.free_rpcmem(self.ptr);
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Production zero-SDK Android FastRPC transport backed by `dlopen("libcdsprpc.so")`.
pub struct FastRpcTransport {
    core: Arc<FastRpcHandle>,
}

impl FastRpcTransport {
    #[cfg(unix)]
    pub fn open(dsp_dir: Option<&Path>) -> RoarResult<Self> {
        Self::open_with_watchdog(dsp_dir, DEFAULT_START_WATCHDOG)
    }

    #[cfg(unix)]
    pub fn open_with_watchdog(dsp_dir: Option<&Path>, watchdog: Duration) -> RoarResult<Self> {
        let dir_owned = dsp_dir.map(Path::to_path_buf);
        run_with_watchdog(
            watchdog,
            move || Self::open_inner(dir_owned.as_deref()),
            "hexagon: FastRPC open hung > 3s",
        )
    }

    #[cfg(unix)]
    fn open_inner(dsp_dir: Option<&Path>) -> RoarResult<Self> {
        let resolved = resolve_dsp_lib_dir(dsp_dir);
        let api = FastRpcApi::load(resolved.as_deref())?;
        let arch = api.probe_cdsp_capabilities(resolved.as_deref())?;
        api.enable_unsigned_pd()?;
        let uri = skeleton_uri(arch);
        let handle = api.open(&uri)?;
        Ok(Self {
            core: Arc::new(FastRpcHandle { api, handle, arch }),
        })
    }

    #[cfg(not(unix))]
    pub fn open(_dsp_dir: Option<&Path>) -> RoarResult<Self> {
        Err(RoarError::not_supported(
            "hexagon: FastRPC is only available on Unix/Android targets",
        ))
    }

    #[cfg(not(unix))]
    pub fn open_with_watchdog(_dsp_dir: Option<&Path>, _watchdog: Duration) -> RoarResult<Self> {
        Self::open(None)
    }
}

impl DspTransport for FastRpcTransport {
    fn alloc_slab(&self, bytes: usize) -> RoarResult<Box<dyn DspSlab>> {
        let aligned = bytes.max(4096).next_multiple_of(4096);
        let ptr = self.core.api.alloc_rpcmem(aligned)?;
        let fd = match self.core.api.to_fd(ptr) {
            Ok(fd) => fd,
            Err(e) => {
                self.core.api.free_rpcmem(ptr);
                return Err(e);
            }
        };
        let rva = match self.core.api.map_static(fd, ptr as u64, aligned) {
            Ok(rva) => rva,
            Err(e) => {
                self.core.api.free_rpcmem(ptr);
                return Err(e);
            }
        };
        unsafe {
            std::ptr::write_bytes(ptr, 0, aligned);
        }
        Ok(Box::new(RpcmemSlab {
            core: Arc::clone(&self.core),
            ptr,
            len: aligned,
            rva,
        }))
    }

    fn invoke(&self, method: u32, ins: &[&[u8]], outs: &mut [&mut [u8]]) -> RoarResult<()> {
        if method > 0x1f {
            return Err(RoarError::invalid_arg(format!(
                "hexagon: method {method} exceeds 5-bit FastRPC scalar limit"
            )));
        }
        if ins.len() > 0xff || outs.len() > 0xff {
            return Err(RoarError::invalid_arg(format!(
                "hexagon: buffer counts ({}, {}) exceed 8-bit FastRPC limit",
                ins.len(),
                outs.len()
            )));
        }
        let mut args = Vec::with_capacity(ins.len() + outs.len());
        for buf in ins {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: buf.as_ptr() as *mut c_void,
                    n_len: buf.len(),
                },
            });
        }
        for buf in outs.iter_mut() {
            args.push(RemoteArg {
                buf: RemoteBuf {
                    pv: buf.as_mut_ptr().cast(),
                    n_len: buf.len(),
                },
            });
        }
        let sc = remote_scalars_make(method, ins.len() as u32, outs.len() as u32);
        let rc = unsafe {
            (self.core.api.remote_handle64_invoke)(self.core.handle, sc, args.as_mut_ptr())
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(RoarError::backend(format!(
                "hexagon: remote_handle64_invoke(method={method}) failed: 0x{:08x}",
                rc as u32
            )))
        }
    }

    fn is_host_sim(&self) -> bool {
        false
    }

    fn is_process_shared(&self) -> bool {
        true
    }

    fn dsp_arch(&self) -> u32 {
        self.core.arch
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arch_ver_bcd_decoding_and_validation() {
        assert_eq!(decode_arch_ver_bcd(0x8c75), 75);
        assert_eq!(decode_arch_ver_bcd(0x0073), 73);
        assert_eq!(decode_arch_ver_bcd(0x8c79), 79);
        assert_eq!(decode_arch_ver_bcd(0x8c68), 68);
        assert_eq!(decode_arch_ver_bcd(0x8c69), 69);

        assert_eq!(validate_dsp_arch(73).unwrap(), 73);
        assert_eq!(validate_dsp_arch(75).unwrap(), 75);
        assert_eq!(validate_dsp_arch(79).unwrap(), 79);
        assert!(validate_dsp_arch(68).is_err());
        assert!(validate_dsp_arch(69).is_err());
        assert!(validate_dsp_arch(72).is_err());
        assert!(validate_dsp_arch(81).is_err());
    }

    #[test]
    fn remote_scalars_packing() {
        assert_eq!(remote_scalars_make(0, 0, 1), 0x0000_0100);
        assert_eq!(remote_scalars_make(2, 1, 1), 0x0201_0100);
        assert_eq!(remote_scalars_make(3, 3, 1), 0x0303_0100);
        assert_eq!(remote_scalars_make(4, 3, 1), 0x0403_0100);
        assert_eq!(remote_scalars_make(5, 0, 0), 0x0500_0000);
        assert_eq!(remote_scalars_make(7, 1, 1), 0x0701_0100);
        assert_eq!(
            skeleton_uri(75),
            "file:///libroar_dsp_skel_v75.so?roar_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp"
        );
    }

    use std::sync::atomic::AtomicUsize;

    static SHARED_LEASE_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[cfg(unix)]
    static ENV_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[cfg(unix)]
    struct EnvGuard {
        saved: Vec<(String, Option<String>)>,
    }

    #[cfg(unix)]
    impl EnvGuard {
        fn capture(keys: &[&str]) -> Self {
            Self {
                saved: keys
                    .iter()
                    .map(|&k| (k.to_string(), std::env::var(k).ok()))
                    .collect(),
            }
        }
    }

    #[cfg(unix)]
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            for (k, v) in &self.saved {
                match v {
                    Some(val) => set_env_var(k, val),
                    None => unset_env_var(k),
                }
            }
        }
    }

    #[cfg(unix)]
    fn unset_env_var(key: &str) {
        if let Ok(ck) = CString::new(key) {
            unsafe extern "C" {
                fn unsetenv(name: *const c_char) -> c_int;
            }
            unsafe {
                unsetenv(ck.as_ptr());
            }
        }
    }

    struct LeaseMockTransport {
        probe_calls: AtomicUsize,
        init_calls: AtomicUsize,
        shutdown_calls: AtomicUsize,
        statuses: Mutex<Vec<i32>>,
        hmx_oks: Mutex<Vec<u32>>,
        vtcm_grants: Mutex<Vec<u32>>,
        probe_info: Mutex<Option<(u32, u32)>>,
        transport_err_on_init: AtomicBool,
        shutdown_err: AtomicBool,
        is_shared: AtomicBool,
        init_sleep: Mutex<Option<Duration>>,
        probe_sleep: Mutex<Option<Duration>>,
        vtcm_bytes_override: Mutex<Option<u32>>,
    }

    impl LeaseMockTransport {
        fn new(statuses: Vec<i32>) -> Self {
            Self {
                probe_calls: AtomicUsize::new(0),
                init_calls: AtomicUsize::new(0),
                shutdown_calls: AtomicUsize::new(0),
                statuses: Mutex::new(statuses),
                hmx_oks: Mutex::new(Vec::new()),
                vtcm_grants: Mutex::new(Vec::new()),
                probe_info: Mutex::new(None),
                transport_err_on_init: AtomicBool::new(false),
                shutdown_err: AtomicBool::new(false),
                is_shared: AtomicBool::new(false),
                init_sleep: Mutex::new(None),
                probe_sleep: Mutex::new(None),
                vtcm_bytes_override: Mutex::new(None),
            }
        }

        fn with_probe(self, total: u32, avail: u32) -> Self {
            *self.probe_info.lock().unwrap() = Some((total, avail));
            self
        }

        fn set_probe(&self, total: u32, avail: u32) {
            *self.probe_info.lock().unwrap() = Some((total, avail));
        }

        fn set_hmx_oks(&self, vals: Vec<u32>) {
            *self.hmx_oks.lock().unwrap() = vals;
        }

        fn set_vtcm_grants(&self, vals: Vec<u32>) {
            *self.vtcm_grants.lock().unwrap() = vals;
        }
    }

    impl DspTransport for LeaseMockTransport {
        fn alloc_slab(&self, _bytes: usize) -> RoarResult<Box<dyn DspSlab>> {
            Err(RoarError::hardware_failed("unused in lease mock"))
        }

        fn invoke(&self, method: u32, ins: &[&[u8]], outs: &mut [&mut [u8]]) -> RoarResult<()> {
            match method {
                ROAR_DSP_METHOD_PROBE => {
                    self.probe_calls.fetch_add(1, Ordering::SeqCst);
                    if let Some(d) = *self.probe_sleep.lock().unwrap() {
                        std::thread::sleep(d);
                    }
                    if let Some((total, avail)) = *self.probe_info.lock().unwrap() {
                        let out = RoarDspProbeOut {
                            magic: ROAR_DSP_MAGIC,
                            wire_ver: ROAR_DSP_WIRE_VER,
                            dsp_arch: 75,
                            vtcm_total_bytes: total,
                            vtcm_avail_bytes: avail,
                            hvx_units: 6,
                            hmx_compiled: 1,
                            reserved: 0,
                        };
                        let bytes = as_bytes(&out);
                        outs[0][..bytes.len()].copy_from_slice(bytes);
                    }
                    Ok(())
                }
                ROAR_DSP_METHOD_INIT => {
                    self.init_calls.fetch_add(1, Ordering::SeqCst);
                    if let Some(d) = *self.init_sleep.lock().unwrap() {
                        std::thread::sleep(d);
                    }
                    if self.transport_err_on_init.load(Ordering::SeqCst) {
                        return Err(RoarError::hardware_failed("mock transport error"));
                    }
                    let req_vtcm = ins
                        .first()
                        .filter(|b| b.len() >= std::mem::size_of::<RoarDspInitIn>())
                        .map(|b| unsafe {
                            std::ptr::read_unaligned(b.as_ptr().cast::<RoarDspInitIn>())
                                .req_vtcm_bytes
                        })
                        .unwrap_or(0);
                    let status = {
                        let mut st = self.statuses.lock().unwrap();
                        if st.is_empty() { 0 } else { st.remove(0) }
                    };
                    let vtcm_bytes = {
                        let mut g = self.vtcm_grants.lock().unwrap();
                        if !g.is_empty() {
                            g.remove(0)
                        } else {
                            self.vtcm_bytes_override
                                .lock()
                                .unwrap()
                                .unwrap_or_else(|| req_vtcm.max(MIN_VTCM_BYTES as u32))
                        }
                    };
                    let hmx_ok = {
                        let mut h = self.hmx_oks.lock().unwrap();
                        if h.is_empty() { 1 } else { h.remove(0) }
                    };
                    let out = RoarDspInitOut {
                        status,
                        vtcm_bytes,
                        n_threads: 4,
                        hmx_ok,
                        udma_ok: 1,
                        ..RoarDspInitOut::default()
                    };
                    let bytes = as_bytes(&out);
                    outs[0][..bytes.len()].copy_from_slice(bytes);
                    Ok(())
                }
                ROAR_DSP_METHOD_SHUTDOWN => {
                    self.shutdown_calls.fetch_add(1, Ordering::SeqCst);
                    if self.shutdown_err.load(Ordering::SeqCst) {
                        return Err(RoarError::hardware_failed("mock shutdown error"));
                    }
                    Ok(())
                }
                _ => Ok(()),
            }
        }

        fn is_host_sim(&self) -> bool {
            true
        }

        fn is_process_shared(&self) -> bool {
            self.is_shared.load(Ordering::SeqCst)
        }

        fn dsp_arch(&self) -> u32 {
            75
        }
    }

    #[test]
    fn merge_dsp_library_path_preserves_order_and_deduplicates() {
        assert_eq!(
            merge_dsp_library_path("/data/roar/dsp", None),
            "/data/roar/dsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
        );
        assert_eq!(
            merge_dsp_library_path("/data/roar/dsp", Some("/data/siren/dsp;/data/aegon/dsp")),
            "/data/roar/dsp;/data/siren/dsp;/data/aegon/dsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
        );
        assert_eq!(
            merge_dsp_library_path(
                "/data/roar/dsp",
                Some("/data/aegon/dsp;/data/siren/dsp;/vendor/dsp/cdsp")
            ),
            "/data/roar/dsp;/data/aegon/dsp;/data/siren/dsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
        );
        let once = merge_dsp_library_path("/data/roar/dsp", Some("/data/siren/dsp"));
        let twice = merge_dsp_library_path("/data/roar/dsp", Some(&once));
        assert_eq!(once, twice);
        assert_eq!(
            merge_dsp_library_path(
                " /data/roar/dsp ",
                Some(";; /foreign/one ; ; /foreign/two ; ; /foreign/two ;")
            ),
            "/data/roar/dsp;/foreign/one;/foreign/two;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
        );
    }

    #[test]
    fn ensure_dsp_library_path_with_per_var_merge_no_cross_pollination() {
        let mut updates: Vec<(String, String)> = Vec::new();
        ensure_dsp_library_path_with(
            Some(Path::new("/data/roar/dsp")),
            Some("/foreign/siren"),
            None,
            |k, v| updates.push((k.to_string(), v.to_string())),
        );
        let initial = "/data/roar/dsp;/foreign/siren;/vendor/dsp/cdsp;/system/lib/rfsa/adsp";
        assert_eq!(
            updates,
            vec![
                ("ADSP_LIBRARY_PATH".to_string(), initial.to_string()),
                ("DSP_LIBRARY_PATH".to_string(), initial.to_string()),
            ]
        );

        // External owner overwrites ADSP_LIBRARY_PATH (dropping /foreign/siren), while
        // DSP_LIBRARY_PATH still holds /foreign/siren. Per-var merge must NOT re-inject
        // /foreign/siren back into ADSP_LIBRARY_PATH, and must not rewrite unchanged DSP_LIBRARY_PATH.
        updates.clear();
        ensure_dsp_library_path_with(
            Some(Path::new("/data/roar/dsp")),
            Some("/foreign/aegon"),
            Some(initial),
            |k, v| updates.push((k.to_string(), v.to_string())),
        );
        assert_eq!(
            updates,
            vec![(
                "ADSP_LIBRARY_PATH".to_string(),
                "/data/roar/dsp;/foreign/aegon;/vendor/dsp/cdsp;/system/lib/rfsa/adsp".to_string(),
            )]
        );

        // No-op when both vars are already merged.
        updates.clear();
        ensure_dsp_library_path_with(
            Some(Path::new("/data/roar/dsp")),
            Some("/data/roar/dsp;/foreign/aegon;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"),
            Some(initial),
            |k, v| updates.push((k.to_string(), v.to_string())),
        );
        assert!(updates.is_empty());
    }

    #[test]
    #[cfg(unix)]
    fn ensure_dsp_library_path_remerges_after_overwrite() {
        let _lock = ENV_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _restore = EnvGuard::capture(&["ADSP_LIBRARY_PATH", "DSP_LIBRARY_PATH"]);

        set_env_var("ADSP_LIBRARY_PATH", "/foreign/siren");
        unset_env_var("DSP_LIBRARY_PATH");

        ensure_dsp_library_path(Some(Path::new("/data/roar/dsp")));
        let expected = "/data/roar/dsp;/foreign/siren;/vendor/dsp/cdsp;/system/lib/rfsa/adsp";
        assert_eq!(std::env::var("ADSP_LIBRARY_PATH").unwrap(), expected);
        assert_eq!(std::env::var("DSP_LIBRARY_PATH").unwrap(), expected);

        // Simulate another library overwriting ADSP_LIBRARY_PATH later in the process.
        set_env_var("ADSP_LIBRARY_PATH", "/foreign/aegon");
        ensure_dsp_library_path(Some(Path::new("/data/roar/dsp")));
        let remerged = std::env::var("ADSP_LIBRARY_PATH").unwrap();
        assert_eq!(
            remerged,
            "/data/roar/dsp;/foreign/aegon;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
        );
        assert_eq!(std::env::var("DSP_LIBRARY_PATH").unwrap(), expected);
    }

    #[test]
    fn resolve_dsp_lib_dir_multi_segment_and_fallback() {
        let unique = format!(
            "roar_hex_resolve_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let root = std::env::temp_dir().join(unique);
        let foreign = root.join("foreign");
        let roar_dir = root.join("roar");
        std::fs::create_dir_all(&foreign).unwrap();
        std::fs::create_dir_all(&roar_dir).unwrap();
        std::fs::write(roar_dir.join("libroar_dsp_skel_v75.so"), b"fake").unwrap();

        let explicit = root.join("explicit");
        assert_eq!(
            resolve_dsp_lib_dir_with(
                Some(&explicit),
                Some("/env/roar"),
                Some(roar_dir.to_str().unwrap()),
                None,
                None,
            ),
            Some(explicit)
        );

        let multi = format!("{};{}", foreign.display(), roar_dir.display());
        assert_eq!(
            resolve_dsp_lib_dir_with(None, None, Some(&multi), None, None),
            Some(roar_dir.clone())
        );

        assert_eq!(
            resolve_dsp_lib_dir_with(None, None, None, Some(&multi), None),
            Some(roar_dir.clone())
        );

        // Restores remembered Roar dir even after both env vars are wiped to foreign-only.
        assert_eq!(
            resolve_dsp_lib_dir_with(
                None,
                None,
                Some(foreign.to_str().unwrap()),
                Some(foreign.to_str().unwrap()),
                Some(&roar_dir),
            ),
            Some(roar_dir.clone())
        );

        // No skeleton file on disk -> falls back to first non-empty segment.
        assert_eq!(
            resolve_dsp_lib_dir_with(None, None, Some(";/synth/first;/synth/second"), None, None),
            Some(PathBuf::from("/synth/first"))
        );
        assert_eq!(
            resolve_dsp_lib_dir_with(None, None, Some(" ; ; "), Some("/synth/dsp_only"), None),
            Some(PathBuf::from("/synth/dsp_only"))
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn parse_keep_npu_env_values() {
        assert!(!parse_keep_npu_env(None));
        assert!(!parse_keep_npu_env(Some("")));
        assert!(!parse_keep_npu_env(Some("0")));
        assert!(!parse_keep_npu_env(Some("false")));
        assert!(!parse_keep_npu_env(Some("no")));
        assert!(parse_keep_npu_env(Some("1")));
        assert!(parse_keep_npu_env(Some(" true ")));
        assert!(parse_keep_npu_env(Some("YES")));
    }

    #[test]
    fn lease_ensure_yield_reacquire_and_guard() {
        let mock = Arc::new(LeaseMockTransport::new(vec![]));
        let transport: Arc<dyn DspTransport> = mock.clone();
        let mut lease = DspResourceLease::new(RoarDspInitIn::default(), false);
        lease.set_keep_npu_override(Some(false));

        assert!(!lease.is_active());
        assert!(lease.ensure_active(&transport).unwrap().is_some());
        assert!(lease.is_active());
        assert_eq!(mock.init_calls.load(Ordering::SeqCst), 1);

        // Second ensure_active is a no-op.
        assert!(lease.ensure_active(&transport).unwrap().is_none());
        assert_eq!(mock.init_calls.load(Ordering::SeqCst), 1);

        // Yield shuts down once; second yield is a no-op.
        lease.yield_resources(&transport);
        assert!(!lease.is_active());
        assert_eq!(mock.shutdown_calls.load(Ordering::SeqCst), 1);
        lease.yield_resources(&transport);
        assert_eq!(mock.shutdown_calls.load(Ordering::SeqCst), 1);

        // Re-acquire re-initializes DSP.
        assert!(lease.ensure_active(&transport).unwrap().is_some());
        assert!(lease.is_active());
        assert_eq!(mock.init_calls.load(Ordering::SeqCst), 2);
        lease.yield_resources(&transport);
        assert_eq!(mock.shutdown_calls.load(Ordering::SeqCst), 2);

        // DspLeaseGuard yields on normal exit.
        {
            let _g = lease.acquire_guard(&transport).unwrap();
            assert!(lease.is_active());
        }
        assert!(!lease.is_active());
        assert_eq!(mock.init_calls.load(Ordering::SeqCst), 3);
        assert_eq!(mock.shutdown_calls.load(Ordering::SeqCst), 3);

        // DspLeaseGuard yields on early `?` error exit.
        let res: RoarResult<()> = (|| {
            let _g = lease.acquire_guard(&transport)?;
            assert!(lease.is_active());
            Err(RoarError::hardware_failed("boom"))
        })();
        assert!(res.is_err());
        assert!(!lease.is_active());
        assert_eq!(mock.init_calls.load(Ordering::SeqCst), 4);
        assert_eq!(mock.shutdown_calls.load(Ordering::SeqCst), 4);

        // keep_npu=true skips yield_resources, but force_shutdown still shuts down.
        assert!(lease.ensure_active(&transport).unwrap().is_some());
        lease.yield_resources_with_keep_npu(&transport, true);
        assert!(lease.is_active());
        assert_eq!(mock.shutdown_calls.load(Ordering::SeqCst), 4);
        lease.force_shutdown(&transport);
        assert!(!lease.is_active());
        assert_eq!(mock.shutdown_calls.load(Ordering::SeqCst), 5);
    }

    #[test]
    fn failed_shutdown_keeps_lease_active_for_retry() {
        let mock = Arc::new(LeaseMockTransport::new(vec![]));
        mock.shutdown_err.store(true, Ordering::SeqCst);
        let transport: Arc<dyn DspTransport> = mock.clone();
        let mut lease = DspResourceLease::new(RoarDspInitIn::default(), false);
        lease.set_keep_npu_override(Some(false));

        assert!(lease.ensure_active(&transport).unwrap().is_some());
        assert!(lease.is_active());

        // Failed shutdown must keep lease active so subsequent yield/Drop retries cleanly.
        lease.yield_resources(&transport);
        assert!(lease.is_active());
        assert_eq!(mock.shutdown_calls.load(Ordering::SeqCst), 1);

        // Once shutdown succeeds, force_shutdown clears active flag.
        mock.shutdown_err.store(false, Ordering::SeqCst);
        lease.force_shutdown(&transport);
        assert!(!lease.is_active());
        assert_eq!(mock.shutdown_calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn shared_transport_tracks_active_lease_id_across_models() {
        let _lock = SHARED_LEASE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mock = Arc::new(LeaseMockTransport::new(vec![]));
        mock.is_shared.store(true, Ordering::SeqCst);
        let transport: Arc<dyn DspTransport> = mock.clone();

        let mut lease_a = DspResourceLease::new(RoarDspInitIn::default(), false);
        let mut lease_b = DspResourceLease::new(RoarDspInitIn::default(), false);
        lease_a.set_keep_npu_override(Some(true));
        lease_b.set_keep_npu_override(Some(true));

        lease_a.validate_at_load(&transport).unwrap();
        assert!(lease_a.is_active());
        assert_eq!(mock.init_calls.load(Ordering::SeqCst), 1);
        assert_eq!(mock.shutdown_calls.load(Ordering::SeqCst), 0);

        // Model B takes over shared g_ctx.
        lease_b.validate_at_load(&transport).unwrap();
        assert!(lease_b.is_active());
        assert_eq!(mock.init_calls.load(Ordering::SeqCst), 2);
        assert_eq!(mock.shutdown_calls.load(Ordering::SeqCst), 0);

        // Model A force_shutdown while Model B owns g_ctx must NOT shut down Model B's g_ctx.
        lease_a.force_shutdown(&transport);
        assert!(!lease_a.is_active());
        assert_eq!(mock.shutdown_calls.load(Ordering::SeqCst), 0);

        // Model B shuts down cleanly.
        lease_b.force_shutdown(&transport);
        assert!(!lease_b.is_active());
        assert_eq!(mock.shutdown_calls.load(Ordering::SeqCst), 1);

        // Re-validate Model A, then Model B takes over and shuts down.
        // Model A's next acquire_guard must detect ownership change and re-run init_dsp.
        lease_a.validate_at_load(&transport).unwrap();
        assert_eq!(mock.init_calls.load(Ordering::SeqCst), 3);
        lease_b.validate_at_load(&transport).unwrap();
        assert_eq!(mock.init_calls.load(Ordering::SeqCst), 4);
        lease_b.force_shutdown(&transport);
        assert_eq!(mock.shutdown_calls.load(Ordering::SeqCst), 2);
        {
            let _g = lease_a.acquire_guard(&transport).unwrap();
            assert_eq!(mock.init_calls.load(Ordering::SeqCst), 5);
        }
        lease_a.force_shutdown(&transport);
        assert_eq!(mock.shutdown_calls.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn init_dsp_vtcm_retry_and_fatal_error_semantics() {
        // Transient VTCM busy (status == 1) succeeds on attempt 3.
        let t_ok = LeaseMockTransport::new(vec![1, 1, 0]);
        assert!(t_ok.init_dsp(&RoarDspInitIn::default()).is_ok());
        assert_eq!(t_ok.init_calls.load(Ordering::SeqCst), 3);

        // Persistent VTCM busy fails cleanly within MAX_VTCM_RETRIES / VTCM_RETRY_BUDGET.
        let t_busy = LeaseMockTransport::new(vec![1; (MAX_VTCM_RETRIES + 5) as usize]);
        let start = Instant::now();
        let err = t_busy.init_dsp(&RoarDspInitIn::default()).unwrap_err();
        assert_eq!(err.detail, DetailCode::NpuBusy);
        assert!(err.to_string().contains("status 1"));
        let calls = t_busy.init_calls.load(Ordering::SeqCst);
        assert!(calls >= 1 && calls <= (MAX_VTCM_RETRIES + 1) as usize);
        assert!(start.elapsed() < Duration::from_secs(2));

        // Slow mock init (60 ms per status == 1) stops via VTCM_RETRY_BUDGET well below MAX_VTCM_RETRIES.
        let t_slow = LeaseMockTransport::new(vec![1; (MAX_VTCM_RETRIES + 5) as usize]);
        *t_slow.init_sleep.lock().unwrap() = Some(Duration::from_millis(60));
        let err = t_slow.init_dsp(&RoarDspInitIn::default()).unwrap_err();
        assert_eq!(err.detail, DetailCode::NpuBusy);
        assert!(err.to_string().contains("status 1"));
        let slow_calls = t_slow.init_calls.load(Ordering::SeqCst);
        assert!(
            (2..=10).contains(&slow_calls),
            "expected budget to stop slow retries early, got {slow_calls}"
        );

        // Slow cold DSP wake (>250 ms on attempt 0) still allows at least 1 retry.
        let t_cold = LeaseMockTransport::new(vec![1, 0]);
        *t_cold.init_sleep.lock().unwrap() = Some(Duration::from_millis(270));
        assert!(t_cold.init_dsp(&RoarDspInitIn::default()).is_ok());
        assert_eq!(t_cold.init_calls.load(Ordering::SeqCst), 2);

        // Partial VTCM (4 MiB granted for 8 MiB requested) calls shutdown_dsp and returns Err.
        let t_partial = LeaseMockTransport::new(vec![0; (MAX_VTCM_RETRIES + 2) as usize]);
        *t_partial.vtcm_bytes_override.lock().unwrap() = Some(4 * 1024 * 1024);
        let req = RoarDspInitIn {
            req_vtcm_bytes: 8 * 1024 * 1024,
            ..RoarDspInitIn::default()
        };
        let err = t_partial.init_dsp(&req).unwrap_err();
        assert_eq!(err.detail, DetailCode::NpuBusy);
        assert!(
            err.to_string().to_ascii_lowercase().contains("partial"),
            "unexpected error: {err}"
        );
        assert!(t_partial.shutdown_calls.load(Ordering::SeqCst) >= 1);
        assert_eq!(
            t_partial.shutdown_calls.load(Ordering::SeqCst),
            t_partial.init_calls.load(Ordering::SeqCst)
        );

        // Fatal status (status == 2) fails immediately without retry.
        let t_fatal = LeaseMockTransport::new(vec![2, 0, 0]);
        let err = t_fatal.init_dsp(&RoarDspInitIn::default()).unwrap_err();
        assert_eq!(err.detail, DetailCode::HardwareFailed);
        assert!(err.to_string().contains("status 2"));
        assert_eq!(t_fatal.init_calls.load(Ordering::SeqCst), 1);

        // Transport error fails immediately without retry.
        let t_err = LeaseMockTransport::new(vec![0]);
        t_err.transport_err_on_init.store(true, Ordering::SeqCst);
        assert!(t_err.init_dsp(&RoarDspInitIn::default()).is_err());
        assert_eq!(t_err.init_calls.load(Ordering::SeqCst), 1);
    }

    fn full_hmx_req() -> RoarDspInitIn {
        RoarDspInitIn {
            req_threads: 4,
            req_vtcm_bytes: MIN_VTCM_BYTES as u32,
            udma_mode: 1,
            hmx_flags: ROAR_INIT_HMX_ENABLE,
            reserved: [0; 4],
        }
    }

    #[test]
    fn checklist_a_partial_grant_without_hmx_releases_and_retries() {
        let mock = Arc::new(LeaseMockTransport::new(vec![0, 0, 0]).with_probe(
            MIN_VTCM_BYTES as u32,
            MIN_VTCM_BYTES as u32,
        ));
        // First 2 grants have full VTCM but hmx_ok=0; third succeeds with HMX.
        mock.set_hmx_oks(vec![0, 0, 1]);
        let transport: Arc<dyn DspTransport> = mock.clone();
        let mut lease = DspResourceLease::new(full_hmx_req(), false);
        lease.set_keep_npu_override(Some(false));

        let mut waiting_events = 0usize;
        let mut cb = || waiting_events += 1;
        let mut opts = AcquireOpts {
            npu_wait_ms: 250,
            on_waiting: Some(&mut cb),
            ..AcquireOpts::default()
        };
        let (guard, meta) = lease.acquire_guard_with_opts(&transport, &mut opts).unwrap();
        assert_eq!(mock.init_calls.load(Ordering::SeqCst), 3);
        // The 2 partial grants must each have called shutdown_dsp immediately.
        assert_eq!(mock.shutdown_calls.load(Ordering::SeqCst), 2);
        assert_eq!(waiting_events, 1);
        assert!(meta.hardware_wait_ms > 0.0);
        assert!(!meta.npu_dropped);
        assert!(lease.is_active());
        drop(guard);
        assert!(!lease.is_active());
        assert_eq!(mock.shutdown_calls.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn checklist_b_partial_vtcm_and_status_1_retry_as_busy() {
        let mock = Arc::new(
            LeaseMockTransport::new(vec![0, 1, 0]).with_probe(MIN_VTCM_BYTES as u32, 4 * 1024 * 1024),
        );
        // First call: status=0 with 4 MiB VTCM (partial grant -> shutdown_dsp!).
        // Second call: status=1 (power vote / hmx_lock failure from DSP).
        // Third call: status=0 with full 8 MiB VTCM + HMX.
        mock.set_vtcm_grants(vec![4 * 1024 * 1024, 0, MIN_VTCM_BYTES as u32]);
        mock.set_hmx_oks(vec![1, 0, 1]);
        let transport: Arc<dyn DspTransport> = mock.clone();
        let mut lease = DspResourceLease::new(full_hmx_req(), false);
        lease.set_keep_npu_override(Some(false));

        let mut opts = AcquireOpts {
            npu_wait_ms: 250,
            ..AcquireOpts::default()
        };
        let (guard, meta) = lease.acquire_guard_with_opts(&transport, &mut opts).unwrap();
        assert_eq!(mock.init_calls.load(Ordering::SeqCst), 3);
        // Only the status=0 partial grant needed shutdown_dsp (status=1 granted nothing).
        assert_eq!(mock.shutdown_calls.load(Ordering::SeqCst), 1);
        assert!(!meta.npu_dropped);
        assert!(meta.hardware_wait_ms > 0.0);
        drop(guard);
        assert!(!lease.is_active());
        assert_eq!(mock.shutdown_calls.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn checklist_c_busy_shorter_than_wait_emits_waiting_once_and_releases_on_drop() {
        let mock = Arc::new(
            LeaseMockTransport::new(vec![1, 1, 0]).with_probe(MIN_VTCM_BYTES as u32, 0),
        );
        let transport: Arc<dyn DspTransport> = mock.clone();
        let mut lease = DspResourceLease::new(full_hmx_req(), false);
        lease.set_keep_npu_override(Some(false));

        let mut waiting_events = 0usize;
        let mut cb = || waiting_events += 1;
        let mut opts = AcquireOpts {
            npu_wait_ms: 250,
            on_waiting: Some(&mut cb),
            ..AcquireOpts::default()
        };
        let (guard, meta) = lease.acquire_guard_with_opts(&transport, &mut opts).unwrap();
        assert_eq!(waiting_events, 1);
        assert!(meta.hardware_wait_ms > 0.0);
        assert!(!meta.npu_dropped);
        assert!(!lease.is_broken());
        drop(guard);
        assert!(!lease.is_active());
    }

    #[test]
    fn checklist_d_busy_past_wait_with_contention_does_not_drop_and_next_job_succeeds() {
        let mock = Arc::new(
            LeaseMockTransport::new(vec![1; 20]).with_probe(MIN_VTCM_BYTES as u32, 2 * 1024 * 1024),
        );
        let transport: Arc<dyn DspTransport> = mock.clone();
        let mut lease = DspResourceLease::new(full_hmx_req(), false);
        lease.set_keep_npu_override(Some(false));

        // Job 1 waits full budget, hits NPU_BUSY, does NOT drop NPU.
        let mut waiting_events = 0usize;
        let mut cb = || waiting_events += 1;
        let mut opts1 = AcquireOpts {
            npu_wait_ms: 35,
            on_waiting: Some(&mut cb),
            ..AcquireOpts::default()
        };
        let (err, meta1) = lease
            .acquire_guard_with_opts(&transport, &mut opts1)
            .err()
            .expect("job 1 must fail with NpuBusy");
        assert_eq!(err.detail, DetailCode::NpuBusy);
        assert_eq!(err.status(), roar_core::RoarStatus::NpuBusy);
        assert!(err.status().is_retryable());
        assert_eq!(waiting_events, 1);
        assert!(!meta1.npu_dropped);
        assert!(!lease.is_broken());
        assert_eq!(lease.consecutive_all_free_busy_jobs(), 0);

        // Other program releases NPU. Job 2 succeeds on NPU without reloading.
        mock.statuses.lock().unwrap().clear();
        mock.set_probe(MIN_VTCM_BYTES as u32, MIN_VTCM_BYTES as u32);
        let mut opts2 = AcquireOpts {
            npu_wait_ms: 35,
            ..AcquireOpts::default()
        };
        let (guard, meta2) = lease.acquire_guard_with_opts(&transport, &mut opts2).unwrap();
        assert_eq!(meta2.hardware_wait_ms, 0.0);
        assert!(!meta2.npu_dropped);
        drop(guard);
        assert!(!lease.is_active());
    }

    #[test]
    fn checklist_e_hung_start_or_probe_times_out_and_drops_npu() {
        // Hung init_dsp_once
        let mock_init = Arc::new(LeaseMockTransport::new(vec![0]));
        *mock_init.init_sleep.lock().unwrap() = Some(Duration::from_millis(500));
        let transport_init: Arc<dyn DspTransport> = mock_init;
        let mut lease_init = DspResourceLease::new(full_hmx_req(), false);
        lease_init.set_watchdog(Duration::from_millis(80));
        lease_init.set_keep_npu_override(Some(false));

        let t0 = Instant::now();
        let mut opts = AcquireOpts {
            npu_wait_ms: 250,
            ..AcquireOpts::default()
        };
        let (err, meta) = lease_init
            .acquire_guard_with_opts(&transport_init, &mut opts)
            .err()
            .expect("hung init must time out");
        assert!(
            t0.elapsed() < Duration::from_millis(350),
            "watchdog must give up promptly, took {:?}",
            t0.elapsed()
        );
        assert_eq!(err.detail, DetailCode::Timeout);
        assert_eq!(err.status(), roar_core::RoarStatus::Timeout);
        assert!(meta.npu_dropped);
        assert!(lease_init.is_broken());

        // Hung probe
        let mock_probe = Arc::new(LeaseMockTransport::new(vec![0]));
        *mock_probe.probe_sleep.lock().unwrap() = Some(Duration::from_millis(500));
        let transport_probe: Arc<dyn DspTransport> = mock_probe;
        let mut lease_probe = DspResourceLease::new(full_hmx_req(), false);
        lease_probe.set_watchdog(Duration::from_millis(80));
        let err = lease_probe
            .probe_with_watchdog(&transport_probe)
            .unwrap_err();
        assert_eq!(err.detail, DetailCode::Timeout);
        assert!(lease_probe.is_broken());
    }

    #[test]
    fn checklist_f_busy_at_load_keeps_npu_untried_and_idle() {
        let mock = Arc::new(
            LeaseMockTransport::new(vec![1, 0]).with_probe(MIN_VTCM_BYTES as u32, 0),
        );
        let transport: Arc<dyn DspTransport> = mock.clone();
        let mut lease = DspResourceLease::new(full_hmx_req(), false);
        lease.set_keep_npu_override(Some(false));

        // Load sees BUSY: returns Ok(None), NOT dropped, NOT active, counter still 0.
        let res = lease.validate_at_load(&transport).unwrap();
        assert!(res.is_none());
        assert!(!lease.is_active());
        assert!(!lease.is_broken());
        assert_eq!(lease.consecutive_all_free_busy_jobs(), 0);
        assert_eq!(mock.init_calls.load(Ordering::SeqCst), 1);

        // First job tries NPU and succeeds.
        mock.set_probe(MIN_VTCM_BYTES as u32, MIN_VTCM_BYTES as u32);
        let mut opts = AcquireOpts {
            npu_wait_ms: 50,
            ..AcquireOpts::default()
        };
        let (guard, meta) = lease.acquire_guard_with_opts(&transport, &mut opts).unwrap();
        assert_eq!(mock.init_calls.load(Ordering::SeqCst), 2);
        assert!(!meta.npu_dropped);
        assert!(lease.is_active());
        drop(guard);
        assert!(!lease.is_active());
    }

    #[test]
    fn rule8_total_vtcm_below_need_and_status_neg4_are_not_supported_at_once() {
        // Probe reports total VTCM = 4 MiB (< 8 MiB required): immediate NOT_SUPPORTED, 0 init calls.
        let mock = Arc::new(LeaseMockTransport::new(vec![0]).with_probe(4 * 1024 * 1024, 4 * 1024 * 1024));
        let transport: Arc<dyn DspTransport> = mock.clone();
        let lease = DspResourceLease::new(full_hmx_req(), false);
        let err = lease.probe_with_watchdog(&transport).unwrap_err();
        assert_eq!(err.detail, DetailCode::NotSupported);
        assert_eq!(err.status(), roar_core::RoarStatus::HardwareFailed);
        assert!(lease.is_broken());
        assert_eq!(mock.init_calls.load(Ordering::SeqCst), 0);

        // init_dsp_once returns status == -4: immediate NOT_SUPPORTED without retrying.
        let mock4 = Arc::new(
            LeaseMockTransport::new(vec![-4, 0]).with_probe(MIN_VTCM_BYTES as u32, MIN_VTCM_BYTES as u32),
        );
        let transport4: Arc<dyn DspTransport> = mock4.clone();
        let lease4 = DspResourceLease::new(full_hmx_req(), false);
        let mut opts = AcquireOpts {
            npu_wait_ms: 100,
            ..AcquireOpts::default()
        };
        let (err, meta) = lease4
            .acquire_guard_with_opts(&transport4, &mut opts)
            .err()
            .expect("status -4 must fail");
        assert_eq!(err.detail, DetailCode::NotSupported);
        assert!(meta.npu_dropped);
        assert!(lease4.is_broken());
        assert_eq!(mock4.init_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn rule8_all_free_escalates_on_third_job_and_resets_on_success_or_contention() {
        // Case 1: 3 consecutive jobs with full VTCM reported free -> job 1 NpuBusy, job 2 NpuBusy, job 3 BROKEN.
        let mock = Arc::new(
            LeaseMockTransport::new(vec![1; 100])
                .with_probe(MIN_VTCM_BYTES as u32, MIN_VTCM_BYTES as u32),
        );
        let transport: Arc<dyn DspTransport> = mock.clone();
        let mut lease = DspResourceLease::new(full_hmx_req(), false);
        lease.set_keep_npu_override(Some(false));

        let mut opts1 = AcquireOpts {
            npu_wait_ms: 25,
            ..AcquireOpts::default()
        };
        let (e1, m1) = lease.acquire_guard_with_opts(&transport, &mut opts1).err().unwrap();
        assert_eq!(e1.detail, DetailCode::NpuBusy);
        assert!(!m1.npu_dropped);
        assert!(!lease.is_broken());
        assert_eq!(lease.consecutive_all_free_busy_jobs(), 1);

        let mut opts2 = AcquireOpts {
            npu_wait_ms: 25,
            ..AcquireOpts::default()
        };
        let (e2, m2) = lease.acquire_guard_with_opts(&transport, &mut opts2).err().unwrap();
        assert_eq!(e2.detail, DetailCode::NpuBusy);
        assert!(!m2.npu_dropped);
        assert!(!lease.is_broken());
        assert_eq!(lease.consecutive_all_free_busy_jobs(), 2);

        let mut opts3 = AcquireOpts {
            npu_wait_ms: 25,
            ..AcquireOpts::default()
        };
        let (e3, m3) = lease.acquire_guard_with_opts(&transport, &mut opts3).err().unwrap();
        assert_eq!(e3.detail, DetailCode::HardwareFailed);
        assert!(m3.npu_dropped);
        assert!(lease.is_broken());

        // Case 2: 2 all-free jobs then success on job 3 -> NOT dropped, counter resets to 0.
        let mock2 = Arc::new(
            LeaseMockTransport::new(vec![1; 50])
                .with_probe(MIN_VTCM_BYTES as u32, MIN_VTCM_BYTES as u32),
        );
        let transport2: Arc<dyn DspTransport> = mock2.clone();
        let mut lease2 = DspResourceLease::new(full_hmx_req(), false);
        lease2.set_keep_npu_override(Some(false));

        for expected in [1, 2] {
            let mut o = AcquireOpts {
                npu_wait_ms: 25,
                ..AcquireOpts::default()
            };
            let (e, m) = lease2.acquire_guard_with_opts(&transport2, &mut o).err().unwrap();
            assert_eq!(e.detail, DetailCode::NpuBusy);
            assert!(!m.npu_dropped);
            assert_eq!(lease2.consecutive_all_free_busy_jobs(), expected);
        }
        mock2.statuses.lock().unwrap().clear();
        let mut o_ok = AcquireOpts {
            npu_wait_ms: 25,
            ..AcquireOpts::default()
        };
        let (g, _) = lease2.acquire_guard_with_opts(&transport2, &mut o_ok).unwrap();
        assert_eq!(lease2.consecutive_all_free_busy_jobs(), 0);
        drop(g);

        // Case 3: job 1 all-free (1), job 2 contention (resets to 0), job 3 all-free (1, not dropped).
        let mock3 = Arc::new(
            LeaseMockTransport::new(vec![1; 100])
                .with_probe(MIN_VTCM_BYTES as u32, MIN_VTCM_BYTES as u32),
        );
        let transport3: Arc<dyn DspTransport> = mock3.clone();
        let lease3 = DspResourceLease::new(full_hmx_req(), false);
        let mut o = AcquireOpts {
            npu_wait_ms: 25,
            ..AcquireOpts::default()
        };
        assert_eq!(lease3.acquire_guard_with_opts(&transport3, &mut o).err().unwrap().0.detail, DetailCode::NpuBusy);
        assert_eq!(lease3.consecutive_all_free_busy_jobs(), 1);
        mock3.set_probe(MIN_VTCM_BYTES as u32, 0);
        assert_eq!(lease3.acquire_guard_with_opts(&transport3, &mut o).err().unwrap().0.detail, DetailCode::NpuBusy);
        assert_eq!(lease3.consecutive_all_free_busy_jobs(), 0);
        mock3.set_probe(MIN_VTCM_BYTES as u32, MIN_VTCM_BYTES as u32);
        assert_eq!(lease3.acquire_guard_with_opts(&transport3, &mut o).err().unwrap().0.detail, DetailCode::NpuBusy);
        assert_eq!(lease3.consecutive_all_free_busy_jobs(), 1);
        assert!(!lease3.is_broken());
    }

    #[test]
    fn rule8_cancel_and_yield_during_wait_do_not_increment_counter() {
        let mock = Arc::new(
            LeaseMockTransport::new(vec![1; 50])
                .with_probe(MIN_VTCM_BYTES as u32, MIN_VTCM_BYTES as u32),
        );
        let transport: Arc<dyn DspTransport> = mock;
        let lease = DspResourceLease::new(full_hmx_req(), false);

        // Pre-cancelled / cancelled while waiting
        let canceller = roar_core::Canceller::new();
        canceller.cancel(7);
        let mut cancel_opts = AcquireOpts {
            npu_wait_ms: 100,
            cancel: roar_core::cancel::CancelCheck::new(Some(&canceller), 7),
            ..AcquireOpts::default()
        };
        let (err, meta) = lease
            .acquire_guard_with_opts(&transport, &mut cancel_opts)
            .err()
            .unwrap();
        assert_eq!(err.detail, DetailCode::Cancelled);
        assert!(!meta.npu_dropped);
        assert_eq!(lease.consecutive_all_free_busy_jobs(), 0);

        // Yield requested during wait
        let yield_flag = AtomicBool::new(true);
        let mut yield_opts = AcquireOpts {
            npu_wait_ms: 100,
            yield_requested: Some(&yield_flag),
            ..AcquireOpts::default()
        };
        let (err, meta) = lease
            .acquire_guard_with_opts(&transport, &mut yield_opts)
            .err()
            .unwrap();
        assert_eq!(err.detail, DetailCode::NpuBusy);
        assert!(!meta.npu_dropped);
        assert_eq!(lease.consecutive_all_free_busy_jobs(), 0);
    }

    #[test]
    fn rule3_wall_clock_wait_includes_slow_start_calls() {
        let mock = Arc::new(
            LeaseMockTransport::new(vec![1; 20]).with_probe(MIN_VTCM_BYTES as u32, 0),
        );
        *mock.init_sleep.lock().unwrap() = Some(Duration::from_millis(35));
        let transport: Arc<dyn DspTransport> = mock.clone();
        let lease = DspResourceLease::new(full_hmx_req(), false);

        let t0 = Instant::now();
        let mut opts = AcquireOpts {
            npu_wait_ms: 60,
            ..AcquireOpts::default()
        };
        let (err, meta) = lease
            .acquire_guard_with_opts(&transport, &mut opts)
            .err()
            .unwrap();
        let elapsed = t0.elapsed();
        assert_eq!(err.detail, DetailCode::NpuBusy);
        assert!(!meta.npu_dropped);
        assert_eq!(
            mock.init_calls.load(Ordering::SeqCst),
            2,
            "two 35 ms slow start calls must exhaust the 60 ms wall-clock budget"
        );
        assert!(elapsed < Duration::from_millis(160), "took too long: {elapsed:?}");
        assert!(meta.hardware_wait_ms >= 35.0);
    }
}
