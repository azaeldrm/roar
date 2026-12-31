//! Raw C FFI bindings for Roar (`roar.h`, Draft 7 shared engine contract, ABI version 1).
//!
//! All C enum types are represented as `i32` type aliases with associated
//! constants so an unrecognized discriminator returned from C never causes
//! undefined behavior.

#![allow(non_camel_case_types)]

use core::ffi::{c_char, c_double, c_float, c_void};
use core::marker::{PhantomData, PhantomPinned};

/// Shared engine contract C ABI version expected by these bindings.
pub const ROAR_ABI_VERSION: i32 = 1;
/// Required audio sample rate in Hz (mono).
pub const ROAR_SAMPLE_RATE: i32 = 16_000;
/// Shortest buffer passed to a model (1.1 s at 16 kHz).
pub const ROAR_MIN_PIECE_SAMPLES: usize = 17_600;
/// Longest single piece passed to a model (30 s at 16 kHz).
pub const ROAR_MAX_PIECE_SAMPLES: usize = 480_000;

/// Status code returned by Roar C functions (`enum roar_status`).
pub type roar_status = i32;
pub const ROAR_OK: roar_status = 0;
pub const ROAR_ERR_INVALID_USE: roar_status = 1;
pub const ROAR_ERR_OUT_OF_MEMORY: roar_status = 2;
pub const ROAR_ERR_MODEL_INVALID: roar_status = 3;
pub const ROAR_ERR_HARDWARE_FAILED: roar_status = 4;
pub const ROAR_ERR_NPU_BUSY: roar_status = 5;
pub const ROAR_ERR_ENGINE_BUSY: roar_status = 6;
pub const ROAR_ERR_CANCELLED: roar_status = 7;
pub const ROAR_ERR_TIMEOUT: roar_status = 8;
pub const ROAR_ERR_INPUT: roar_status = 9;
pub const ROAR_ERR_INPUT_TOO_LONG: roar_status = 10;
pub const ROAR_ERR_PERMISSION: roar_status = 11;
pub const ROAR_ERR_INTERNAL: roar_status = 12;

/// Compute route selector (`enum roar_route`).
pub type roar_route = i32;
pub const ROAR_ROUTE_AUTO: roar_route = 0;
pub const ROAR_ROUTE_NPU: roar_route = 1;
pub const ROAR_ROUTE_GPU: roar_route = 2;
pub const ROAR_ROUTE_CPU: roar_route = 3;

/// Bitmask flags for `roar_options.skip_routes` (`1 << roar_route`).
pub const ROAR_SKIP_ROUTE_NPU: i32 = 1 << ROAR_ROUTE_NPU;
pub const ROAR_SKIP_ROUTE_GPU: i32 = 1 << ROAR_ROUTE_GPU;
pub const ROAR_SKIP_ROUTE_CPU: i32 = 1 << ROAR_ROUTE_CPU;
pub const ROAR_SKIP_ROUTES_VALID_MASK: i32 =
    ROAR_SKIP_ROUTE_NPU | ROAR_SKIP_ROUTE_GPU | ROAR_SKIP_ROUTE_CPU;

/// Log severity level (`enum roar_log_level`).
pub type roar_log_level = i32;
pub const ROAR_LOG_INFO: roar_log_level = 0;
pub const ROAR_LOG_WARN: roar_log_level = 1;

/// Log callback signature (`roar_log_fn`).
pub type roar_log_fn =
    Option<unsafe extern "C" fn(level: i32, line: *const c_char, user: *mut c_void)>;

/// Hardware event kind (`enum roar_hardware_event_type`).
pub type roar_hardware_event_type = i32;
pub const ROAR_EVENT_YIELDED: roar_hardware_event_type = 0;
pub const ROAR_EVENT_RESUMED: roar_hardware_event_type = 1;
pub const ROAR_EVENT_WAITING: roar_hardware_event_type = 2;
pub const ROAR_EVENT_FELL_BACK: roar_hardware_event_type = 3;
pub const ROAR_EVENT_RETURNED: roar_hardware_event_type = 4;
pub const ROAR_EVENT_NPU_DROPPED: roar_hardware_event_type = 5;

/// Hardware event / fallback reason (`enum roar_hardware_reason`).
pub type roar_hardware_reason = i32;
pub const ROAR_REASON_NONE: roar_hardware_reason = 0;
pub const ROAR_REASON_NPU_BUSY: roar_hardware_reason = 1;
pub const ROAR_REASON_NPU_FAILED: roar_hardware_reason = 2;
pub const ROAR_REASON_NOT_SUPPORTED: roar_hardware_reason = 3;
pub const ROAR_REASON_APP_REQUEST: roar_hardware_reason = 4;

/// Hardware lifecycle event payload (`struct roar_hardware_event`).
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct roar_hardware_event {
    pub struct_size: usize,
    pub r#type: i32,
    pub route: i32,
    pub reason: i32,
    pub job: i64,
    pub waited_ms: c_double,
}

/// Hardware event callback signature (`roar_hardware_fn`).
pub type roar_hardware_fn =
    Option<unsafe extern "C" fn(event: *const roar_hardware_event, user: *mut c_void)>;

/// Progress listener signature (`roar_transcribe_fn`).
/// Returns `1` to continue, `0` to stop (normal return with `out->stopped = 1`).
pub type roar_transcribe_fn = Option<
    unsafe extern "C" fn(committed: *const c_char, partial: *const c_char, user: *mut c_void) -> i32,
>;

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

/// Opaque loaded speech engine handle.
#[repr(C)]
pub struct roar_engine {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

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

/// Opaque live text handle.
#[repr(C)]
pub struct roar_live {
    _data: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// Model catalog / loaded-model metadata (`struct roar_model_info`).
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct roar_model_info {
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

/// Options for [`roar_load`] (`struct roar_options`).
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct roar_options {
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

/// Per-call parameters for [`roar_transcribe`] (`struct roar_transcribe_params`).
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct roar_transcribe_params {
    pub struct_size: usize,
    pub samples: *const c_float,
    pub sample_count: usize,
    pub job: i64,
    pub listener: roar_transcribe_fn,
    pub listener_user: *mut c_void,
    pub hints: *const c_char,
    pub language: *const c_char,
    pub strict: i32,
}

/// Result populated by [`roar_transcribe`] (`struct roar_result`).
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct roar_result {
    pub struct_size: usize,
    pub job: i64,
    pub route: i32,
    pub fell_back: i32,
    pub fallback_reason: i32,
    pub hardware_wait_ms: c_double,
    pub first_output_ms: c_double,
    pub total_ms: c_double,
    pub stopped: i32,
    pub text: *mut c_char,
    pub language: *mut c_char,
    pub route_detail: *mut c_char,
    pub audio_ms: i64,
    pub mel_ms: c_double,
    pub encode_ms: c_double,
    pub decode_ms: c_double,
    pub swap_ms: c_double,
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

/// Summary produced by [`roar_chunker_finish`] or [`roar_live_finish`].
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
    pub fn roar_next_job() -> i64;
    pub fn roar_last_error() -> *const c_char;
    pub fn roar_log_set(fn_: roar_log_fn, user: *mut c_void);

    pub fn roar_model_info_init(p: *mut roar_model_info, struct_size: usize);
    pub fn roar_model_count() -> i32;
    pub fn roar_model_at(index: i32, out: *mut roar_model_info) -> roar_status;
    pub fn roar_model_find(id: *const c_char, out: *mut roar_model_info) -> roar_status;

    pub fn roar_options_init(p: *mut roar_options, struct_size: usize);
    pub fn roar_transcribe_params_init(p: *mut roar_transcribe_params, struct_size: usize);
    pub fn roar_result_init(p: *mut roar_result, struct_size: usize);
    pub fn roar_result_free(p: *mut roar_result);

    pub fn roar_load(p: *const roar_options, out: *mut *mut roar_engine) -> roar_status;
    pub fn roar_unload(engine: *mut roar_engine);
    pub fn roar_verify_model(model: *const c_char) -> roar_status;
    pub fn roar_get_model_info(engine: *const roar_engine, out: *mut roar_model_info)
        -> roar_status;
    pub fn roar_transcribe(
        engine: *mut roar_engine,
        p: *const roar_transcribe_params,
        out: *mut roar_result,
    ) -> roar_status;
    pub fn roar_cancel(engine: *mut roar_engine, job: i64);
    pub fn roar_yield(engine: *mut roar_engine, timeout_ms: i32) -> roar_status;
    pub fn roar_resume(engine: *mut roar_engine) -> roar_status;
    pub fn roar_hardware_listener_set(
        engine: *mut roar_engine,
        fn_: roar_hardware_fn,
        user: *mut c_void,
    );

    pub fn roar_active_route(engine: *const roar_engine) -> roar_route;
    pub fn roar_is_hardware_yielded(engine: *const roar_engine) -> i32;
    pub fn roar_is_supported(route: roar_route, dsp_lib_dir: *const c_char) -> i32;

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

    pub fn roar_chunker_params_init(p: *mut roar_chunker_params, struct_size: usize);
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
    pub fn roar_block_init(p: *mut roar_block, struct_size: usize);
    pub fn roar_chunker_capture(
        chunker: *mut roar_chunker,
        pcm: *const i16,
        offset: i32,
        count: i32,
        out: *mut roar_block,
    ) -> roar_status;
    pub fn roar_finish_init(p: *mut roar_finish, struct_size: usize);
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

    pub fn roar_live_params_init(p: *mut roar_live_params, struct_size: usize);
    pub fn roar_live_create(params: *const roar_live_params) -> *mut roar_live;
    pub fn roar_live_free(live: *mut roar_live);
    pub fn roar_live_fed_init(p: *mut roar_live_fed, struct_size: usize);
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
    pub fn roar_live_update_init(p: *mut roar_live_update, struct_size: usize);
    pub fn roar_live_step(
        live: *mut roar_live,
        engine: *mut roar_engine,
        job: i64,
        out: *mut roar_live_update,
    ) -> roar_status;
    pub fn roar_live_job_init(p: *mut roar_live_job, struct_size: usize);
    pub fn roar_live_next(live: *mut roar_live, job: *mut roar_live_job) -> i32;
    pub fn roar_live_audio(live: *mut roar_live, out: *mut c_float, capacity: usize)
        -> roar_status;
    pub fn roar_live_accept(
        live: *mut roar_live,
        text: *const c_char,
        language: *const c_char,
        ms: c_double,
        route: roar_route,
    ) -> roar_status;
    pub fn roar_live_text(live: *mut roar_live, out: *mut roar_live_update) -> roar_status;
}
