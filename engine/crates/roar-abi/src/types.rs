use std::ffi::{c_char, c_void};
use std::mem::size_of;
use std::ptr;

use roar_core::audio::{BlockResult, ChunkerParams, FinishResult, Piece};
use roar_core::{RoarStatus, Route, DEFAULT_NPU_WAIT_MS};

pub const ROAR_ABI_VERSION: i32 = 1;
pub const ROAR_SAMPLE_RATE: i32 = 16000;
pub const ROAR_MIN_PIECE_SAMPLES: i32 = 17600;
pub const ROAR_MAX_PIECE_SAMPLES: i32 = 480000;

pub const ROAR_OK: i32 = RoarStatus::Ok as i32;
pub const ROAR_ERR_INVALID_USE: i32 = RoarStatus::InvalidUse as i32;
pub const ROAR_ERR_OUT_OF_MEMORY: i32 = RoarStatus::OutOfMemory as i32;
pub const ROAR_ERR_MODEL_INVALID: i32 = RoarStatus::ModelInvalid as i32;
pub const ROAR_ERR_HARDWARE_FAILED: i32 = RoarStatus::HardwareFailed as i32;
pub const ROAR_ERR_NPU_BUSY: i32 = RoarStatus::NpuBusy as i32;
pub const ROAR_ERR_ENGINE_BUSY: i32 = RoarStatus::EngineBusy as i32;
pub const ROAR_ERR_CANCELLED: i32 = RoarStatus::Cancelled as i32;
pub const ROAR_ERR_TIMEOUT: i32 = RoarStatus::Timeout as i32;
pub const ROAR_ERR_INPUT: i32 = RoarStatus::Input as i32;
pub const ROAR_ERR_INPUT_TOO_LONG: i32 = RoarStatus::InputTooLong as i32;
pub const ROAR_ERR_PERMISSION: i32 = RoarStatus::Permission as i32;
pub const ROAR_ERR_INTERNAL: i32 = RoarStatus::Internal as i32;

pub const ROAR_ROUTE_AUTO: i32 = Route::Auto as i32;
pub const ROAR_ROUTE_NPU: i32 = Route::Npu as i32;
pub const ROAR_ROUTE_GPU: i32 = Route::Gpu as i32;
pub const ROAR_ROUTE_CPU: i32 = Route::Cpu as i32;

pub const ROAR_SKIP_ROUTES_VALID_MASK: i32 =
    (1 << ROAR_ROUTE_NPU) | (1 << ROAR_ROUTE_GPU) | (1 << ROAR_ROUTE_CPU);

pub const ROAR_LOG_INFO: i32 = 0;
pub const ROAR_LOG_WARN: i32 = 1;

pub const ROAR_EVENT_YIELDED: i32 = 0;
pub const ROAR_EVENT_RESUMED: i32 = 1;
pub const ROAR_EVENT_WAITING: i32 = 2;
pub const ROAR_EVENT_FELL_BACK: i32 = 3;
pub const ROAR_EVENT_RETURNED: i32 = 4;
pub const ROAR_EVENT_NPU_DROPPED: i32 = 5;

pub const ROAR_REASON_NONE: i32 = 0;
pub const ROAR_REASON_NPU_BUSY: i32 = 1;
pub const ROAR_REASON_NPU_FAILED: i32 = 2;
pub const ROAR_REASON_NOT_SUPPORTED: i32 = 3;
pub const ROAR_REASON_APP_REQUEST: i32 = 4;

pub const ROAR_CUT_PAUSE: i32 = 0;
pub const ROAR_CUT_EDGE: i32 = 1;
pub const ROAR_CUT_STOP: i32 = 2;

pub const ROAR_FINISH_SILENT: i32 = 0;
pub const ROAR_FINISH_SINGLE: i32 = 1;
pub const ROAR_FINISH_STREAMED: i32 = 2;

pub type RoarLogFn = unsafe extern "C" fn(level: i32, line: *const c_char, user: *mut c_void);
pub type RoarHardwareFn =
    unsafe extern "C" fn(event: *const RoarHardwareEvent, user: *mut c_void);
pub type RoarTranscribeFn =
    unsafe extern "C" fn(committed: *const c_char, partial: *const c_char, user: *mut c_void) -> i32;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoarHardwareEvent {
    pub struct_size: usize,
    pub event_type: i32,
    pub route: i32,
    pub reason: i32,
    pub job: i64,
    pub waited_ms: f64,
}

impl Default for RoarHardwareEvent {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            event_type: 0,
            route: ROAR_ROUTE_AUTO,
            reason: ROAR_REASON_NONE,
            job: 0,
            waited_ms: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RoarModelInfo {
    pub struct_size: usize,
    pub id: *const c_char,
    pub name: *const c_char,
    pub family: *const c_char,
    pub license: *const c_char,
    pub memory_bytes: i64,
    pub file_name: *const c_char,
    pub size: u64,
    pub sha256: *const c_char,
    pub url: *const c_char,
    pub gpu: i32,
    pub hints: i32,
    pub strict: i32,
    pub npu: i32,
}

impl Default for RoarModelInfo {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            id: ptr::null(),
            name: ptr::null(),
            family: ptr::null(),
            license: ptr::null(),
            memory_bytes: 0,
            file_name: ptr::null(),
            size: 0,
            sha256: ptr::null(),
            url: ptr::null(),
            gpu: 0,
            hints: 0,
            strict: 0,
            npu: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RoarOptions {
    pub struct_size: usize,
    pub model_path: *const c_char,
    pub route: i32,
    pub threads: i32,
    pub low_priority: i32,
    pub npu_wait_ms: i32,
    pub dsp_lib_dir: *const c_char,
    pub pipeline_cache_dir: *const c_char,
    pub strict: i32,
    pub disable_vulkan: i32,
    pub skip_routes: i32,
}

impl Default for RoarOptions {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            model_path: ptr::null(),
            route: ROAR_ROUTE_AUTO,
            threads: 0,
            low_priority: 1,
            npu_wait_ms: DEFAULT_NPU_WAIT_MS as i32,
            dsp_lib_dir: ptr::null(),
            pipeline_cache_dir: ptr::null(),
            strict: -1,
            disable_vulkan: 0,
            skip_routes: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RoarTranscribeParams {
    pub struct_size: usize,
    pub samples: *const f32,
    pub sample_count: usize,
    pub job: i64,
    pub listener: Option<RoarTranscribeFn>,
    pub listener_user: *mut c_void,
    pub hints: *const c_char,
    pub language: *const c_char,
    pub strict: i32,
}

impl Default for RoarTranscribeParams {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            samples: ptr::null(),
            sample_count: 0,
            job: 0,
            listener: None,
            listener_user: ptr::null_mut(),
            hints: ptr::null(),
            language: ptr::null(),
            strict: -1,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RoarResult {
    pub struct_size: usize,
    pub job: i64,
    pub route: i32,
    pub fell_back: i32,
    pub fallback_reason: i32,
    pub hardware_wait_ms: f64,
    pub first_output_ms: f64,
    pub total_ms: f64,
    pub stopped: i32,
    pub text: *mut c_char,
    pub language: *mut c_char,
    pub route_detail: *mut c_char,
    pub audio_ms: i64,
    pub mel_ms: f64,
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub swap_ms: f64,
}

impl Default for RoarResult {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            job: 0,
            route: ROAR_ROUTE_AUTO,
            fell_back: 0,
            fallback_reason: ROAR_REASON_NONE,
            hardware_wait_ms: 0.0,
            first_output_ms: 0.0,
            total_ms: 0.0,
            stopped: 0,
            text: ptr::null_mut(),
            language: ptr::null_mut(),
            route_detail: ptr::null_mut(),
            audio_ms: 0,
            mel_ms: 0.0,
            encode_ms: 0.0,
            decode_ms: 0.0,
            swap_ms: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RoarPiece {
    pub index: i32,
    pub start: i32,
    pub end: i32,
    pub has_overlap: i32,
    pub reason: i32,
}

impl From<Piece> for RoarPiece {
    fn from(p: Piece) -> Self {
        Self {
            index: p.index,
            start: p.start,
            end: p.end,
            has_overlap: i32::from(p.has_overlap),
            reason: p.reason as i32,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoarChunkerParams {
    pub struct_size: usize,
    pub rate: i32,
    pub min_ms: i32,
    pub max_ms: i32,
    pub pause_ms: i32,
    pub fallback_window_ms: i32,
    pub fallback_overlap_ms: i32,
    pub voice_rms: f64,
}

impl RoarChunkerParams {
    pub fn defaults() -> Self {
        Self::from_core(ChunkerParams::default())
    }

    pub fn from_core(p: ChunkerParams) -> Self {
        Self {
            struct_size: size_of::<Self>(),
            rate: p.rate,
            min_ms: p.min_ms,
            max_ms: p.max_ms,
            pause_ms: p.pause_ms,
            fallback_window_ms: p.fallback_window_ms,
            fallback_overlap_ms: p.fallback_overlap_ms,
            voice_rms: p.voice_rms,
        }
    }

    pub fn to_core(self) -> ChunkerParams {
        ChunkerParams {
            rate: self.rate,
            min_ms: self.min_ms,
            max_ms: self.max_ms,
            pause_ms: self.pause_ms,
            fallback_window_ms: self.fallback_window_ms,
            fallback_overlap_ms: self.fallback_overlap_ms,
            voice_rms: self.voice_rms,
        }
    }
}

impl Default for RoarChunkerParams {
    fn default() -> Self {
        Self::defaults()
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoarBlock {
    pub struct_size: usize,
    pub rms: f64,
    pub level: f32,
    pub muted: i32,
    pub has_piece: i32,
    pub piece: RoarPiece,
}

impl Default for RoarBlock {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            rms: 0.0,
            level: 0.0,
            muted: 0,
            has_piece: 0,
            piece: RoarPiece::default(),
        }
    }
}

impl From<BlockResult> for RoarBlock {
    fn from(b: BlockResult) -> Self {
        Self {
            struct_size: size_of::<Self>(),
            rms: b.rms,
            level: b.level,
            muted: i32::from(b.muted),
            has_piece: i32::from(b.has_piece),
            piece: RoarPiece::from(b.piece),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoarFinish {
    pub struct_size: usize,
    pub kind: i32,
    pub start: i32,
    pub end: i32,
    pub has_tail: i32,
    pub tail: RoarPiece,
    pub audio_ms: i64,
}

impl Default for RoarFinish {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            kind: 0,
            start: 0,
            end: 0,
            has_tail: 0,
            tail: RoarPiece::default(),
            audio_ms: 0,
        }
    }
}

impl From<FinishResult> for RoarFinish {
    fn from(f: FinishResult) -> Self {
        Self {
            struct_size: size_of::<Self>(),
            kind: f.kind as i32,
            start: f.start,
            end: f.end,
            has_tail: i32::from(f.has_tail),
            tail: RoarPiece::from(f.tail),
            audio_ms: f.audio_ms,
        }
    }
}

/// Opaque live chunker handle.
pub struct RoarChunker {
    pub(crate) inner: roar_core::audio::Chunker,
}

pub(crate) enum PieceAudio {
    Borrowed { ptr: *const f32, len: usize },
    Owned(Box<[f32]>),
}

/// Opaque split pieces handle.
pub struct RoarPieces {
    pub(crate) items: Vec<(RoarPiece, PieceAudio)>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RoarLiveParams {
    pub struct_size: usize,
    pub first_ms: i32,
    pub interval_ms: i32,
    pub min_ms: i32,
    pub max_ms: i32,
    pub pause_ms: i32,
    pub strict: i32,
    pub hints: *const c_char,
    pub language: *const c_char,
}

impl Default for RoarLiveParams {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            first_ms: 800,
            interval_ms: 0,
            min_ms: 2000,
            max_ms: 20000,
            pause_ms: 700,
            strict: 0,
            hints: ptr::null(),
            language: ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoarLiveFed {
    pub struct_size: usize,
    pub level: f32,
    pub muted: i32,
    pub ready: i32,
}

impl Default for RoarLiveFed {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            level: 0.0,
            muted: 0,
            ready: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RoarLiveUpdate {
    pub struct_size: usize,
    pub committed: *const c_char,
    pub partial: *const c_char,
    pub language: *const c_char,
    pub changed: i32,
    pub ran: i32,
    pub done: i32,
}

impl Default for RoarLiveUpdate {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            committed: ptr::null(),
            partial: ptr::null(),
            language: ptr::null(),
            changed: 0,
            ran: 0,
            done: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RoarLiveJob {
    pub struct_size: usize,
    pub final_phrase: i32,
    pub start: i32,
    pub end: i32,
    pub samples: usize,
    pub hints: *const c_char,
    pub language: *const c_char,
}

impl Default for RoarLiveJob {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            final_phrase: 0,
            start: 0,
            end: 0,
            samples: 0,
            hints: ptr::null(),
            language: ptr::null(),
        }
    }
}

// Initializes caller-provided struct memory with `defaults`, respecting `struct_size`.
pub(crate) unsafe fn init_sized_with_default<T: Copy>(
    out: *mut T,
    struct_size: usize,
    defaults: &T,
) {
    if out.is_null() || struct_size == 0 {
        return;
    }
    unsafe {
        ptr::write_bytes(out as *mut u8, 0, struct_size);
        if struct_size < size_of::<usize>() {
            return;
        }
        let n = struct_size.min(size_of::<T>());
        ptr::copy_nonoverlapping(defaults as *const T as *const u8, out as *mut u8, n);
        *(out as *mut usize) = struct_size;
    }
}

// Writes `src` into caller-provided `out` respecting `out->struct_size`.
// Only copies `min(out->struct_size, size_of::<T>())` bytes and updates `out->struct_size`.
pub(crate) unsafe fn write_sized_struct<T: Copy>(src: &T, out: *mut T) -> i32 {
    if out.is_null() {
        return ROAR_ERR_INVALID_USE;
    }
    let caller_size = unsafe { *(out as *const usize) };
    if caller_size < size_of::<usize>() {
        return ROAR_ERR_INVALID_USE;
    }
    let n = caller_size.min(size_of::<T>());
    let mut tmp = *src;
    unsafe {
        let dst_size_ptr = &mut tmp as *mut T as *mut usize;
        *dst_size_ptr = n;
        ptr::copy_nonoverlapping(&tmp as *const T as *const u8, out as *mut u8, n);
    }
    ROAR_OK
}

// Copies a field at `offset` with size `size_of::<T>()` from `src` (limited by `caller_size`) into `dst`.
pub(crate) unsafe fn copy_field_if_present<T: Copy>(
    src: *const u8,
    caller_size: usize,
    offset: usize,
    dst: &mut T,
) {
    let end = offset.saturating_add(size_of::<T>());
    if caller_size >= end {
        unsafe {
            ptr::copy_nonoverlapping(src.add(offset), dst as *mut T as *mut u8, size_of::<T>());
        }
    }
}
