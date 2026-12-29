use std::ffi::{c_char, c_void};
use std::mem::{offset_of, size_of};
use std::ptr;

use roar_core::audio::{BlockResult, ChunkerParams, FinishResult, Piece};

pub const ROAR_ABI_VERSION: i32 = 2;
pub const ROAR_SAMPLE_RATE: i32 = 16000;
pub const ROAR_MIN_PIECE_SAMPLES: i32 = 17600;
pub const ROAR_MAX_PIECE_SAMPLES: i32 = 480000;

pub const ROAR_OK: i32 = 0;
pub const ROAR_ERR_INVALID_ARG: i32 = 1;
pub const ROAR_ERR_OOM: i32 = 2;
pub const ROAR_ERR_LOAD: i32 = 3;
pub const ROAR_ERR_BACKEND: i32 = 4;
pub const ROAR_ERR_CANCELLED: i32 = 5;
pub const ROAR_ERR_FAILED: i32 = 6;
pub const ROAR_ERR_FORMAT: i32 = 7;

pub const ROAR_LOG_INFO: i32 = 0;
pub const ROAR_LOG_WARN: i32 = 1;

pub const ROAR_CUT_PAUSE: i32 = 0;
pub const ROAR_CUT_EDGE: i32 = 1;
pub const ROAR_CUT_STOP: i32 = 2;

pub const ROAR_FINISH_SILENT: i32 = 0;
pub const ROAR_FINISH_SINGLE: i32 = 1;
pub const ROAR_FINISH_STREAMED: i32 = 2;

pub const ROAR_BACKEND_CPU: i32 = 0;
pub const ROAR_BACKEND_GPU: i32 = 1;
pub const ROAR_BACKEND_HEXAGON: i32 = 2;
pub const ROAR_BACKEND_OPENCL: i32 = 3;
pub const ROAR_BACKEND_VULKAN: i32 = 4;
pub const ROAR_BACKEND_AUTO: i32 = 5;

pub type RoarLogFn = unsafe extern "C" fn(level: i32, line: *const c_char, user: *mut c_void);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RoarModelInfo {
    pub struct_size: usize,
    pub id: *const c_char,
    pub name: *const c_char,
    pub file_name: *const c_char,
    pub size: u64,
    pub sha256: *const c_char,
    pub url: *const c_char,
    pub gpu: i32,
    pub hints: i32,
    pub strict: i32,
    pub npu: i32,
    pub npu_decoder: i32,
    pub gpu_backend: i32,
}

impl Default for RoarModelInfo {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            id: ptr::null(),
            name: ptr::null(),
            file_name: ptr::null(),
            size: 0,
            sha256: ptr::null(),
            url: ptr::null(),
            gpu: 0,
            hints: 0,
            strict: 0,
            npu: 0,
            npu_decoder: 0,
            gpu_backend: 0,
        }
    }
}

pub const MODEL_INFO_V010_SIZE: usize = offset_of!(RoarModelInfo, gpu_backend);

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

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RoarEngineParams {
    pub struct_size: usize,
    pub model_path: *const c_char,
    pub backend: i32,
    pub threads: i32,
    pub decoder_backend: i32,
    pub dsp_lib_dir: *const c_char,
    pub pipeline_cache_dir: *const c_char,
    pub low_priority: i32,
}

impl Default for RoarEngineParams {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            model_path: ptr::null(),
            backend: ROAR_BACKEND_CPU,
            threads: 4,
            decoder_backend: ROAR_BACKEND_CPU,
            dsp_lib_dir: ptr::null(),
            pipeline_cache_dir: ptr::null(),
            low_priority: 0,
        }
    }
}

pub const ENGINE_PARAMS_V010_SIZE: usize = offset_of!(RoarEngineParams, pipeline_cache_dir);

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RoarRunParams {
    pub struct_size: usize,
    pub hints: *const c_char,
    pub language: *const c_char,
    pub canceller: *mut RoarCanceller,
    pub job: i64,
}

impl Default for RoarRunParams {
    fn default() -> Self {
        Self {
            struct_size: size_of::<Self>(),
            hints: ptr::null(),
            language: ptr::null(),
            canceller: ptr::null_mut(),
            job: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RoarTimings {
    pub mel_ms: f64,
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub total_ms: f64,
}

impl From<roar_core::Timings> for RoarTimings {
    fn from(t: roar_core::Timings) -> Self {
        Self {
            mel_ms: t.mel_ms,
            encode_ms: t.encode_ms,
            decode_ms: t.decode_ms,
            total_ms: t.total_ms,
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

/// Opaque thread-safe job canceller handle.
pub struct RoarCanceller {
    pub(crate) inner: roar_core::Canceller,
}

/// Opaque loaded engine handle.
pub struct RoarEngine {
    pub(crate) model: Box<dyn roar_core::SpeechModel>,
    pub(crate) use_vocab: bool,
    pub(crate) backend: i32,
    pub(crate) decoder_backend: i32,
}

/// Opaque transcription result handle.
pub struct RoarResultHandle {
    pub(crate) has_text: bool,
    pub(crate) text: std::ffi::CString,
    pub(crate) language: std::ffi::CString,
    pub(crate) detail: *const c_char,
    pub(crate) timings: RoarTimings,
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

// Writes `src` into caller-provided `out` respecting `out->struct_size`.
// Only copies `min(out->struct_size, size_of::<T>())` bytes and updates `out->struct_size`.
pub(crate) unsafe fn write_sized_struct<T: Copy>(src: &T, out: *mut T) -> i32 {
    if out.is_null() {
        return ROAR_ERR_INVALID_ARG;
    }
    let caller_size = unsafe { *(out as *const usize) };
    if caller_size < size_of::<usize>() {
        return ROAR_ERR_INVALID_ARG;
    }
    let n = caller_size.min(size_of::<T>());
    let mut tmp = *src;
    unsafe {
        let dst_size_ptr = &mut tmp as *mut T as *mut usize;
        *dst_size_ptr = n;
        ptr::copy_nonoverlapping(
            &tmp as *const T as *const u8,
            out as *mut u8,
            n,
        );
    }
    ROAR_OK
}

// Copies a field at `offset` with size `field_len` from `src` (limited by `caller_size`) into `dst`.
pub(crate) unsafe fn copy_field_if_present<T: Copy>(
    src: *const u8,
    caller_size: usize,
    offset: usize,
    dst: &mut T,
) {
    let end = offset.saturating_add(size_of::<T>());
    if caller_size >= end {
        unsafe {
            ptr::copy_nonoverlapping(
                src.add(offset),
                dst as *mut T as *mut u8,
                size_of::<T>(),
            );
        }
    }
}
