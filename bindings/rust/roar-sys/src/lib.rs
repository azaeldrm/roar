//! Raw C FFI bindings for Roar (`roar.h`, ABI version 2).
//!
//! All C enum types are represented as `i32` type aliases with associated
//! constants so an unrecognized discriminator returned from C never causes
//! undefined behavior.
//!
//! The legacy unsized `roar_engine_params_init` and `roar_model_info_init`
//! symbols are intentionally omitted; always use
//! [`roar_engine_params_init_sized`], [`roar_model_info_init_sized`], and
//! [`roar_live_params_init_sized`].

#![allow(non_camel_case_types)]

use core::ffi::{c_char, c_double, c_float, c_void};
use core::marker::{PhantomData, PhantomPinned};

/// Breaking ABI revision count expected by these bindings.
pub const ROAR_ABI_VERSION: i32 = 2;
/// Required audio sample rate in Hz (mono).
pub const ROAR_SAMPLE_RATE: i32 = 16_000;
/// Shortest buffer passed to a model (1.1 s at 16 kHz).
pub const ROAR_MIN_PIECE_SAMPLES: usize = 17_600;
/// Longest single piece passed to a model (30 s at 16 kHz).
pub const ROAR_MAX_PIECE_SAMPLES: usize = 480_000;

/// Status code returned by Roar C functions (`enum roar_status`).
pub type roar_status = i32;
pub const ROAR_OK: roar_status = 0;
pub const ROAR_ERR_INVALID_ARG: roar_status = 1;
pub const ROAR_ERR_OOM: roar_status = 2;
pub const ROAR_ERR_LOAD: roar_status = 3;
pub const ROAR_ERR_BACKEND: roar_status = 4;
pub const ROAR_ERR_CANCELLED: roar_status = 5;
pub const ROAR_ERR_FAILED: roar_status = 6;
pub const ROAR_ERR_FORMAT: roar_status = 7;

/// Log severity level (`enum roar_log_level`).
pub type roar_log_level = i32;
pub const ROAR_LOG_INFO: roar_log_level = 0;
pub const ROAR_LOG_WARN: roar_log_level = 1;

/// Log callback signature (`roar_log_fn`).
pub type roar_log_fn =
    Option<unsafe extern "C" fn(level: roar_log_level, line: *const c_char, user: *mut c_void)>;

/// Why the chunker cut a piece (`enum roar_cut_reason`).
pub type roar_cut_reason = i32;
pub const ROAR_CUT_PAUSE: roar_cut_reason = 0;
pub const ROAR_CUT_EDGE: roar_cut_reason = 1;
pub const ROAR_CUT_STOP: roar_cut_reason = 2;

/// Outcome of finishing a live recording (`enum roar_finish_kind`).
pub type roar_finish_kind = i32;
pub const ROAR_FINISH_SILENT: roar_finish_kind = 0;
pub const ROAR_FINISH_SINGLE: roar_finish_kind = 1;
pub const ROAR_FINISH_STREAMED: roar_finish_kind = 2;

/// Compute backend selector (`enum roar_backend`).
pub type roar_backend = i32;
pub const ROAR_BACKEND_CPU: roar_backend = 0;
pub const ROAR_BACKEND_GPU: roar_backend = 1;
pub const ROAR_BACKEND_HEXAGON: roar_backend = 2;
/// Deprecated: OpenCL was removed from Roar. Loading with this backend fails
/// with [`ROAR_ERR_BACKEND`]; use [`ROAR_BACKEND_VULKAN`] instead.
pub const ROAR_BACKEND_OPENCL: roar_backend = 3;
pub const ROAR_BACKEND_VULKAN: roar_backend = 4;
pub const ROAR_BACKEND_AUTO: roar_backend = 5;

/// Opaque live chunker handle.
#[repr(C)]
pub struct roar_chunker {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// Opaque offline split-pieces handle.
#[repr(C)]
pub struct roar_pieces {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// Opaque thread-safe job canceller handle.
#[repr(C)]
pub struct roar_canceller {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// Opaque loaded speech engine handle.
#[repr(C)]
pub struct roar_engine {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// Opaque transcription result handle.
#[repr(C)]
pub struct roar_result {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// Opaque live text handle.
#[repr(C)]
pub struct roar_live {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// Catalog entry describing one GGUF model.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct roar_model_info {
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

/// One slice of a recording to transcribe (`[start, end)`).
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct roar_piece {
    pub index: i32,
    pub start: i32,
    pub end: i32,
    pub has_overlap: i32,
    pub reason: i32,
}

/// Configuration for [`roar_chunker_create`].
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct roar_chunker_params {
    pub struct_size: usize,
    pub rate: i32,
    pub min_ms: i32,
    pub max_ms: i32,
    pub pause_ms: i32,
    pub fallback_window_ms: i32,
    pub fallback_overlap_ms: i32,
    pub voice_rms: c_double,
}

/// Measurement and optional cut produced by [`roar_chunker_capture`].
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct roar_block {
    pub struct_size: usize,
    pub rms: c_double,
    pub level: c_float,
    pub muted: i32,
    pub has_piece: i32,
    pub piece: roar_piece,
}

/// Summary produced by [`roar_chunker_finish`].
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct roar_finish {
    pub struct_size: usize,
    pub kind: i32,
    pub start: i32,
    pub end: i32,
    pub has_tail: i32,
    pub tail: roar_piece,
    pub audio_ms: i64,
}

/// Parameters for [`roar_engine_load`].
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct roar_engine_params {
    pub struct_size: usize,
    pub model_path: *const c_char,
    pub backend: i32,
    pub threads: i32,
    pub decoder_backend: i32,
    pub dsp_lib_dir: *const c_char,
    pub pipeline_cache_dir: *const c_char,
    pub low_priority: i32,
}

/// Per-call parameters for [`roar_transcribe`] and [`roar_transcribe_long`].
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct roar_run_params {
    pub struct_size: usize,
    pub hints: *const c_char,
    pub language: *const c_char,
    pub canceller: *mut roar_canceller,
    pub job: i64,
}

/// Timing breakdown (in milliseconds) for a transcription run.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct roar_timings {
    pub mel_ms: c_double,
    pub encode_ms: c_double,
    pub decode_ms: c_double,
    pub total_ms: c_double,
}

/// Configuration for [`roar_live_create`].
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct roar_live_params {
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

/// Outcome of feeding audio into [`roar_live_feed`] or [`roar_live_feed_float`].
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct roar_live_fed {
    pub struct_size: usize,
    pub level: c_float,
    pub muted: i32,
    pub ready: i32,
}

/// Text state reported by [`roar_live_step`] or [`roar_live_text`].
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct roar_live_update {
    pub struct_size: usize,
    pub committed: *const c_char,
    pub partial: *const c_char,
    pub language: *const c_char,
    pub changed: i32,
    pub ran: i32,
    pub done: i32,
}

/// Pending job descriptor returned by [`roar_live_next`].
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct roar_live_job {
    pub struct_size: usize,
    pub final_phrase: i32,
    pub start: i32,
    pub end: i32,
    pub samples: usize,
    pub hints: *const c_char,
    pub language: *const c_char,
}

extern "C" {
    pub fn roar_abi_version() -> i32;
    pub fn roar_status_name(status: roar_status) -> *const c_char;
    pub fn roar_string_free(s: *mut c_char);

    pub fn roar_log_set(fn_: roar_log_fn, user: *mut c_void);

    pub fn roar_model_count() -> i32;
    pub fn roar_model_at(index: i32, out: *mut roar_model_info) -> roar_status;
    pub fn roar_model_find(id: *const c_char, out: *mut roar_model_info) -> roar_status;
    pub fn roar_model_info_init_sized(info: *mut roar_model_info, struct_size: usize);

    pub fn roar_wav_samples(
        bytes: *const u8,
        size: usize,
        error: *mut c_char,
        error_size: usize,
    ) -> i64;
    pub fn roar_wav_read(
        bytes: *const u8,
        size: usize,
        out: *mut c_float,
        capacity: usize,
        error: *mut c_char,
        error_size: usize,
    ) -> roar_status;
    pub fn roar_wav_size_pcm16(count: usize) -> usize;
    pub fn roar_wav_write_pcm16(
        samples: *const c_float,
        count: usize,
        out: *mut u8,
        capacity: usize,
    ) -> roar_status;

    pub fn roar_chunker_params_init(params: *mut roar_chunker_params);
    pub fn roar_chunker_create(params: *const roar_chunker_params) -> *mut roar_chunker;
    pub fn roar_chunker_free(chunker: *mut roar_chunker);
    pub fn roar_chunker_feed(
        chunker: *mut roar_chunker,
        pcm: *const i16,
        offset: i32,
        count: i32,
        rms: c_double,
        piece: *mut roar_piece,
    ) -> i32;
    pub fn roar_block_init(block: *mut roar_block);
    pub fn roar_chunker_capture(
        chunker: *mut roar_chunker,
        pcm: *const i16,
        offset: i32,
        count: i32,
        out: *mut roar_block,
    ) -> roar_status;
    pub fn roar_finish_init(finish: *mut roar_finish);
    pub fn roar_chunker_finish(
        chunker: *mut roar_chunker,
        pcm: *const i16,
        strict: i32,
        out: *mut roar_finish,
    ) -> roar_status;
    pub fn roar_chunker_speech_span(
        chunker: *const roar_chunker,
        strict: i32,
        start: *mut i32,
        end: *mut i32,
    ) -> i32;
    pub fn roar_chunker_describe(chunker: *const roar_chunker) -> *mut c_char;

    pub fn roar_piece_samples(start: i32, end: i32) -> usize;
    pub fn roar_pcm16_to_float(
        pcm: *const i16,
        start: i32,
        end: i32,
        out: *mut c_float,
        capacity: usize,
    ) -> roar_status;

    pub fn roar_split(
        samples: *const c_float,
        count: usize,
        strict: i32,
        out: *mut *mut roar_pieces,
    ) -> roar_status;
    pub fn roar_pieces_count(pieces: *const roar_pieces) -> i32;
    pub fn roar_pieces_get(
        pieces: *const roar_pieces,
        index: i32,
        piece: *mut roar_piece,
        pcm: *mut *const c_float,
        count: *mut usize,
    ) -> roar_status;
    pub fn roar_pieces_free(pieces: *mut roar_pieces);

    pub fn roar_merge_texts(
        prev: *const c_char,
        next: *const c_char,
        has_overlap: i32,
        hints: *const c_char,
    ) -> *mut c_char;
    pub fn roar_threads_for(max_freqs: *const i64, count: i32, cores: i32) -> i32;

    pub fn roar_canceller_create() -> *mut roar_canceller;
    pub fn roar_cancel(canceller: *mut roar_canceller, job: i64);
    pub fn roar_canceller_free(canceller: *mut roar_canceller);

    pub fn roar_engine_params_init_sized(params: *mut roar_engine_params, struct_size: usize);
    pub fn roar_engine_load(
        params: *const roar_engine_params,
        out: *mut *mut roar_engine,
        detail: *mut *const c_char,
    ) -> roar_status;
    pub fn roar_engine_free(engine: *mut roar_engine);
    pub fn roar_engine_backend(engine: *const roar_engine) -> roar_backend;
    pub fn roar_engine_decoder_backend(engine: *const roar_engine) -> roar_backend;

    pub fn roar_run_params_init(params: *mut roar_run_params);
    pub fn roar_transcribe(
        engine: *mut roar_engine,
        samples: *const c_float,
        count: usize,
        params: *const roar_run_params,
        out: *mut *mut roar_result,
    ) -> roar_status;
    pub fn roar_transcribe_long(
        engine: *mut roar_engine,
        samples: *const c_float,
        count: usize,
        strict: i32,
        params: *const roar_run_params,
        out: *mut *mut roar_result,
    ) -> roar_status;

    pub fn roar_result_text(result: *const roar_result) -> *const c_char;
    pub fn roar_result_language(result: *const roar_result) -> *const c_char;
    pub fn roar_result_detail(result: *const roar_result) -> *const c_char;
    pub fn roar_result_timings(result: *const roar_result) -> roar_timings;
    pub fn roar_result_free(result: *mut roar_result);

    pub fn roar_live_params_init_sized(params: *mut roar_live_params, struct_size: usize);
    pub fn roar_live_create(params: *const roar_live_params) -> *mut roar_live;
    pub fn roar_live_free(live: *mut roar_live);
    pub fn roar_live_fed_init(fed: *mut roar_live_fed);
    pub fn roar_live_feed(
        live: *mut roar_live,
        pcm: *const i16,
        count: usize,
        out: *mut roar_live_fed,
    ) -> roar_status;
    pub fn roar_live_feed_float(
        live: *mut roar_live,
        samples: *const c_float,
        count: usize,
        out: *mut roar_live_fed,
    ) -> roar_status;
    pub fn roar_live_finish(
        live: *mut roar_live,
        hints: *const c_char,
        out: *mut roar_finish,
    ) -> roar_status;
    pub fn roar_live_update_init(update: *mut roar_live_update);
    pub fn roar_live_step(
        live: *mut roar_live,
        engine: *mut roar_engine,
        canceller: *mut roar_canceller,
        job: i64,
        out: *mut roar_live_update,
    ) -> roar_status;
    pub fn roar_live_job_init(job: *mut roar_live_job);
    pub fn roar_live_next(live: *mut roar_live, job: *mut roar_live_job) -> i32;
    pub fn roar_live_audio(live: *mut roar_live, out: *mut c_float, capacity: usize)
        -> roar_status;
    pub fn roar_live_accept(
        live: *mut roar_live,
        text: *const c_char,
        language: *const c_char,
        ms: c_double,
        backend: roar_backend,
    ) -> roar_status;
    pub fn roar_live_text(live: *mut roar_live, out: *mut roar_live_update) -> roar_status;
}
