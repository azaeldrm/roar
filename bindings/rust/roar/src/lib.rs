//! Safe Rust bindings for the Roar on-device speech-to-text engine (Draft 7 contract, ABI-1).
//!
//! # High-level API
//!
//! - [`SharedEngine`] wraps an [`Engine`] for reuse across dictation sessions.
//! - [`DictationSession`] and [`DictationOptions`] stream live 16 kHz mono `i16` PCM, regroup
//!   into 50 ms blocks, emit live level/piece/mute events via callback or `mpsc`, transcribe cut
//!   pieces on one background worker thread, and merge overlaps on finish.
//! - [`transcribe_file`] and [`FileOptions`] read and transcribe a 16 kHz mono WAV file in one call.
//! - [`HintsBuilder`] constructs budget-trimmed, priority-ordered prompt hints.
//! - [`ModelStore`], [`CustomModel`], and [`recommended_model`] resolve catalog entries, verify
//!   local sizes and SHA-256 digests, support mirrors/custom models, and (with the `download`
//!   feature) download and resume models over HTTPS.
//!
//! # Low-level primitives
//!
//! - [`Engine`] and [`RoarOptions`] load a GGUF speech model, transcribe 16 kHz mono `f32` audio
//!   of any length, cancel jobs, pause/resume hardware (`yield_hardware`/`resume_hardware`), and
//!   receive [`HardwareEvent`] notifications.
//! - [`Chunker`] and [`ChunkerOptions`] split live 16-bit PCM microphone input into pieces while
//!   owning the underlying PCM buffer.
//! - [`Live`] and [`LiveOptions`] provide incremental `{ committed, partial }` live text while
//!   speaking, enforcing one feeding thread and one worker thread.
//! - [`split`] divides a finished `f32` recording into [`Pieces`] borrowing the input slice.
//! - [`wav`] reads and writes 16 kHz mono WAV audio.
//! - [`ModelInfo`], [`models`], [`model_count`], [`model_at`], and [`model_find`] inspect Roar's
//!   built-in model catalog.
//! - [`merge_texts`] merges consecutive piece transcripts and [`threads_for`] chooses thread counts.
//! - [`log::set_handler`] installs a panic-safe handler for Roar's status and timing logs.

mod catalog;
mod chunker;
mod engine;
mod error;
mod file;
mod hints;
mod live;
pub mod log;
mod session;
mod split;
mod store;
pub mod wav;

use core::ffi::CStr;
use core::ptr;
use std::sync::OnceLock;

pub use catalog::{model_at, model_count, model_find, models, ModelInfo};
pub use chunker::{
    pcm16_to_float, pcm16_to_float_into, piece_samples, Block, Chunker, ChunkerOptions, CutReason,
    Finish, FinishKind, Piece,
};
pub use engine::{
    next_job, Engine, HardwareEvent, HardwareEventType, HardwareReason, RoarOptions, Route,
    TranscribeOptions, TranscribeResult, CURRENT_JOB,
};
pub use error::{Error, ErrorKind, Result};
pub use file::{transcribe_file, FileOptions};
pub use hints::{tech_words, tokens_in, HintsBuilder, HINT_BUDGET};
pub use live::{Live, LiveFed, LiveJob, LiveOptions, LiveUpdate};
pub use session::{
    DictationCancelHandle, DictationEvent, DictationOptions, DictationResult, DictationSession,
    SharedEngine, Timings,
};
pub use split::{split, Pieces, PiecesIter, SplitPiece};
pub use store::{
    recommended_model, CustomModel, ModelStore, ResolvedModel, StoreError, StoreErrorKind,
    StoreResult,
};
#[cfg(feature = "download")]
pub use store::{
    DownloadCancelHandle, DownloadOptions, DownloadProgress, HopClient, HopResponse, UreqHopClient,
};

#[cfg(doctest)]
#[doc = include_str!("../../README.md")]
pub mod readme_doctests {}

/// Expected Roar C ABI version.
pub const ABI_VERSION: i32 = roar_sys::ROAR_ABI_VERSION;
/// Audio sample rate expected by Roar (16 kHz mono).
pub const SAMPLE_RATE: i32 = roar_sys::ROAR_SAMPLE_RATE;
/// Shortest audio buffer passed to a model (1.1 s at 16 kHz).
pub const MIN_PIECE_SAMPLES: usize = roar_sys::ROAR_MIN_PIECE_SAMPLES;
/// Longest single piece passed to a model (30 s at 16 kHz).
pub const MAX_PIECE_SAMPLES: usize = roar_sys::ROAR_MAX_PIECE_SAMPLES;

static CACHED_ABI: OnceLock<i32> = OnceLock::new();

/// Returns the runtime C ABI version reported by the linked `roar` library.
pub fn abi_version() -> i32 {
    *CACHED_ABI.get_or_init(|| {
        // SAFETY: `roar_abi_version` takes no arguments and returns a constant ABI version.
        unsafe { roar_sys::roar_abi_version() }
    })
}

/// Verifies that the linked native library matches [`ABI_VERSION`].
pub fn check_abi() -> Result<()> {
    let actual = abi_version();
    if actual == ABI_VERSION {
        Ok(())
    } else {
        Err(Error::internal(format!(
            "expected Roar ABI {ABI_VERSION}, found {actual}"
        )))
    }
}

/// Returns the static ASCII name of a raw `roar_status` code (for example `"OK"` or `"UNKNOWN"`).
pub fn status_name(status: roar_sys::roar_status) -> &'static str {
    // SAFETY: `roar_status_name` always returns a valid static NUL-terminated ASCII string.
    let ptr = unsafe { roar_sys::roar_status_name(status) };
    if ptr.is_null() {
        return "UNKNOWN";
    }
    // SAFETY: `ptr` is non-null and points to static ASCII storage inside `libroar`.
    unsafe { CStr::from_ptr(ptr) }.to_str().unwrap_or("UNKNOWN")
}

/// Joins the transcripts of two consecutive pieces.
///
/// When `has_overlap` is `true`, overlapping words across the seam are aligned.
/// `hints` (`", "`-separated) preserves capitalization of hinted terms.
pub fn merge_texts(
    prev: &str,
    next: &str,
    has_overlap: bool,
    hints: Option<&str>,
) -> Result<String> {
    check_abi()?;
    let c_prev = error::to_cstring(prev)?;
    let c_next = error::to_cstring(next)?;
    let c_hints = hints.map(error::to_cstring).transpose()?;
    let hints_ptr = c_hints.as_ref().map_or(ptr::null(), |c| c.as_ptr());

    // SAFETY: All C strings are NUL-terminated and live for the duration of `roar_merge_texts`.
    let raw = unsafe {
        roar_sys::roar_merge_texts(
            c_prev.as_ptr(),
            c_next.as_ptr(),
            i32::from(has_overlap),
            hints_ptr,
        )
    };
    // SAFETY: `raw` is heap-allocated by Roar and must be freed via `roar_string_free`.
    let owned = unsafe { error::OwnedCString::from_raw(raw) }
        .ok_or_else(|| Error::oom("roar_merge_texts returned null"))?;
    Ok(owned.to_string_lossy())
}

/// Computes the recommended thread count (clamped to `2..=6`) from per-core peak frequencies.
///
/// Pass an empty slice or `0` entries when frequencies are unknown.
pub fn threads_for(max_freqs: &[i64], cores: i32) -> Result<i32> {
    check_abi()?;
    let count = i32::try_from(max_freqs.len())
        .map_err(|_| Error::invalid_use("max_freqs length exceeds i32::MAX"))?;
    let ptr = if max_freqs.is_empty() {
        ptr::null()
    } else {
        max_freqs.as_ptr()
    };
    // SAFETY: `ptr` is either NULL with `count == 0` or points to `count` valid `i64` values.
    Ok(unsafe { roar_sys::roar_threads_for(ptr, count, cores) })
}
