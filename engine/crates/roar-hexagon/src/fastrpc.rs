//! Zero-SDK FastRPC runtime (`dlopen("libcdsprpc.so")`) and transport abstraction.
//!
//! Both `FastRpcTransport` (Android CDSP) and `HostSimTransport` (x86_64 PC host sim)
//! implement [`DspTransport`] so `cohere_dsp/` runs the exact same orchestration code.

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use roar_core::{RoarError, RoarResult};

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
const MAX_VTCM_RETRIES: u32 = 20;
const VTCM_RETRY_MS: u64 = 10;

const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;
const DSP_SEARCH_SUFFIX: &str = ";/vendor/dsp/cdsp;/system/lib/rfsa/adsp";

static FAST_RPC_DSP_DIR: OnceLock<Option<String>> = OnceLock::new();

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
pub trait DspTransport: Send {
    fn alloc_slab(&self, bytes: usize) -> RoarResult<Box<dyn DspSlab>>;
    fn invoke(&self, method: u32, ins: &[&[u8]], outs: &mut [&mut [u8]]) -> RoarResult<()>;
    fn is_host_sim(&self) -> bool;
    fn dsp_arch(&self) -> u32;

    fn probe(&self) -> RoarResult<RoarDspProbeOut> {
        let mut out = RoarDspProbeOut::default();
        self.invoke(ROAR_DSP_METHOD_PROBE, &[], &mut [as_bytes_mut(&mut out)])?;
        if out.magic != ROAR_DSP_MAGIC {
            return Err(RoarError::backend(format!(
                "hexagon: unexpected DSP magic 0x{:08x} (expected 0x{:08x})",
                out.magic, ROAR_DSP_MAGIC
            )));
        }
        if out.wire_ver != ROAR_DSP_WIRE_VER {
            return Err(RoarError::backend(format!(
                "hexagon: wire version mismatch (got {}, expected {})",
                out.wire_ver, ROAR_DSP_WIRE_VER
            )));
        }
        Ok(out)
    }

    fn init_dsp(&self, req: &RoarDspInitIn) -> RoarResult<RoarDspInitOut> {
        for attempt in 0..=MAX_VTCM_RETRIES {
            let mut out = RoarDspInitOut::default();
            self.invoke(
                ROAR_DSP_METHOD_INIT,
                &[as_bytes(req)],
                &mut [as_bytes_mut(&mut out)],
            )?;
            if out.status == 0 {
                return Ok(out);
            }
            if out.status == 1 && attempt < MAX_VTCM_RETRIES {
                std::thread::sleep(Duration::from_millis(VTCM_RETRY_MS));
                continue;
            }
            return Err(RoarError::backend(format!(
                "hexagon: DSP init failed with status {} (vtcm={}, hmx_ok={}, hmx_step={}, hmx_rc={})",
                out.status, out.vtcm_bytes, out.hmx_ok, out.hmx_step, out.hmx_rc
            )));
        }
        Err(RoarError::backend("hexagon: DSP init timed out waiting for VTCM"))
    }

    fn shutdown_dsp(&self) {
        let _ = self.invoke(ROAR_DSP_METHOD_SHUTDOWN, &[], &mut []);
    }

    fn l2_drain(&self) {
        let mut dummy = [0u8; 8];
        let _ = self.invoke(ROAR_DSP_METHOD_L2_DRAIN, &[], &mut [&mut dummy]);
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
        return Err(RoarError::backend(format!(
            "hexagon: unsupported legacy DSP arch v{arch} (minimum v73)"
        )));
    }
    if SUPPORTED_ARCHES.contains(&arch) {
        Ok(arch)
    } else {
        Err(RoarError::backend(format!(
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

pub fn resolve_dsp_lib_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = explicit
        && !p.as_os_str().is_empty()
    {
        return Some(p.to_path_buf());
    }
    if let Ok(v) = std::env::var("ROAR_DSP_LIB_DIR")
        && !v.trim().is_empty()
    {
        return Some(PathBuf::from(v.trim()));
    }
    if let Ok(v) = std::env::var("ADSP_LIBRARY_PATH") {
        for seg in v.split(';') {
            let trimmed = seg.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed));
            }
        }
    }
    None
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

fn init_dsp_library_path_once_with(
    slot: &OnceLock<Option<String>>,
    dsp_dir: Option<&str>,
    mut apply_env: impl FnMut(&str),
) {
    let requested = dsp_dir.filter(|d| !d.is_empty()).map(str::to_owned);
    let _ = slot.get_or_init(|| {
        if let Some(ref dir) = requested {
            let val = format!("{dir}{DSP_SEARCH_SUFFIX}");
            apply_env(&val);
        }
        requested.clone()
    });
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
        let dir_str = dsp_dir.and_then(|p| p.to_str());
        init_dsp_library_path_once_with(&FAST_RPC_DSP_DIR, dir_str, |val| {
            if let Ok(v) = CString::new(val) {
                for key in ["ADSP_LIBRARY_PATH", "DSP_LIBRARY_PATH"] {
                    let k = CString::new(key).unwrap();
                    unsafe {
                        setenv(k.as_ptr(), v.as_ptr(), 1);
                    }
                }
            }
        });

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
            unsafe {
                init();
            }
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
                RoarError::backend(format!(
                    "hexagon: UNSIGNED_PD_SUPPORT query failed: 0x{:08x}",
                    rc as u32
                ))
            })?;
        if unsigned_pd == 0 {
            return Err(RoarError::backend(format!(
                "hexagon: unsigned PD unsupported (unsigned_pd={unsigned_pd}, arch=v{arch})"
            )));
        }

        let hvx_128 = self
            .query_attr(REMOTE_DSP_ATTR_HVX_SUPPORT_128B)
            .map_err(|rc| {
                RoarError::backend(format!(
                    "hexagon: HVX_SUPPORT_128B query failed: 0x{:08x}",
                    rc as u32
                ))
            })?;
        if hvx_128 < 1 {
            return Err(RoarError::backend(format!(
                "hexagon: no 128B HVX units available (hvx_128={hvx_128})"
            )));
        }

        let vtcm_page = self.query_attr(REMOTE_DSP_ATTR_VTCM_PAGE).unwrap_or(0) as u64;
        let vtcm_count = self.query_attr(REMOTE_DSP_ATTR_VTCM_COUNT).unwrap_or(0) as u64;
        let vtcm_bytes = vtcm_page.saturating_mul(vtcm_count);
        if vtcm_bytes < MIN_VTCM_BYTES {
            return Err(RoarError::backend(format!(
                "hexagon: insufficient VTCM (page={vtcm_page} count={vtcm_count} total={vtcm_bytes} < {MIN_VTCM_BYTES})"
            )));
        }

        if let Ok(img_cfg) = self.query_attr(REMOTE_DSP_ATTR_DSP_IMAGE_CONFIG)
            && img_cfg == DSP_IMAGE_CONFIG_AUDIO
        {
            return Err(RoarError::backend(
                "hexagon: CDSP reports audio-only DSP image",
            ));
        }

        if let Some(dir) = dsp_dir {
            let skel_path = dir.join(skeleton_filename(arch));
            if !skel_path.is_file() {
                return Err(RoarError::backend(format!(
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
        Err(RoarError::backend(
            "hexagon: FastRPC is only available on Unix/Android targets",
        ))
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

    #[test]
    fn init_dsp_library_path_once_lock_semantics() {
        let slot: OnceLock<Option<String>> = OnceLock::new();
        let mut applied = Vec::new();
        init_dsp_library_path_once_with(&slot, Some("/data/app/dsp"), |v| {
            applied.push(v.to_string());
        });
        init_dsp_library_path_once_with(&slot, Some("/other/dsp"), |v| {
            applied.push(v.to_string());
        });
        assert_eq!(applied.len(), 1);
        assert_eq!(
            applied[0],
            "/data/app/dsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp"
        );
    }
}
