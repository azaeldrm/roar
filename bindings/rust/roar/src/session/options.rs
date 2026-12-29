//! Session options, events, and results.

use std::fmt;
use std::sync::{mpsc, Arc};

use crate::catalog::ModelInfo;
use crate::chunker::CutReason;
use crate::engine::Timings;
use crate::error::Error;

/// Event emitted during a [`DictationSession`].
///
/// [`fmt::Debug`] never includes spoken transcript words.
#[derive(Clone, PartialEq)]
#[non_exhaustive]
pub enum DictationEvent {
    /// Live microphone level (`0.0..=1.0`) and elapsed recording duration in milliseconds (~20 Hz).
    Level {
        /// Normalized display level (`-60 dBFS` to `0 dBFS`).
        level: f32,
        /// Elapsed captured audio duration in milliseconds.
        elapsed_ms: u64,
    },
    /// A full second of exact zeros was received from the start (dead or muted microphone).
    Muted,
    /// One background piece finished transcribing (timings and metadata only, never spoken words).
    PieceDone {
        /// Zero-based sequential piece index.
        index: i32,
        /// Start sample index in the recording.
        start_sample: usize,
        /// End sample index in the recording.
        end_sample: usize,
        /// Whether this piece overlapped the previous piece's end.
        has_overlap: bool,
        /// Why the chunker cut this piece.
        reason: CutReason,
        /// Stage timings in milliseconds for this piece.
        timings: Timings,
        /// Language code detected for this piece, if reported by the model.
        language: Option<String>,
    },
    /// Incremental live text update when [`DictationOptions::live`] is `true`.
    ///
    /// `committed + partial`, joined directly with no separator, is the text so far.
    /// `partial` brings its own leading space when one belongs there (it may also start
    /// with `". "`). `committed` only ever grows; `partial` is a guess that may change,
    /// shrink, or become empty. At the end, `partial` is empty and `committed` equals
    /// [`DictationResult::text`].
    Transcript {
        /// Confirmed text that will not change during this dictation.
        committed: String,
        /// Current unconfirmed guess for the phrase in progress.
        partial: String,
    },
    /// A background transcription piece or live phrase failed; `finish()` returns this error.
    Error(Error),
}

impl fmt::Debug for DictationEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Level { level, elapsed_ms } => f
                .debug_struct("Level")
                .field("level", level)
                .field("elapsed_ms", elapsed_ms)
                .finish(),
            Self::Muted => f.write_str("Muted"),
            Self::PieceDone {
                index,
                start_sample,
                end_sample,
                has_overlap,
                reason,
                timings,
                language,
            } => f
                .debug_struct("PieceDone")
                .field("index", index)
                .field("start_sample", start_sample)
                .field("end_sample", end_sample)
                .field("has_overlap", has_overlap)
                .field("reason", reason)
                .field("timings", timings)
                .field("language", language)
                .finish(),
            Self::Transcript { committed, partial } => f
                .debug_struct("Transcript")
                .field("committed_len", &committed.len())
                .field("partial_len", &partial.len())
                .finish(),
            Self::Error(err) => f.debug_tuple("Error").field(err).finish(),
        }
    }
}

/// Final result returned by [`DictationSession::finish`].
///
/// To avoid accidentally leaking spoken words into logs, [`fmt::Debug`] omits `text` and reports
/// only `text_len`.
#[derive(Clone, PartialEq)]
pub struct DictationResult {
    /// Final merged UTF-8 transcript.
    pub text: String,
    /// Language used for the session (the caller's explicit language, or the language detected
    /// in the first piece that reported one).
    pub language: Option<String>,
    /// Speech duration (with margins) in milliseconds.
    pub audio_ms: u64,
    /// Total number of transcribed pieces.
    pub pieces: usize,
    /// Summed stage timings across all transcribed pieces in milliseconds
    /// (including intermediate guesses when `live` is `true`).
    pub timings: Timings,
    /// Wall-clock milliseconds waited after `finish()` was called.
    pub wait_after_stop_ms: f64,
}

impl fmt::Debug for DictationResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DictationResult")
            .field("text_len", &self.text.len())
            .field("language", &self.language)
            .field("audio_ms", &self.audio_ms)
            .field("pieces", &self.pieces)
            .field("timings", &self.timings)
            .field("wait_after_stop_ms", &self.wait_after_stop_ms)
            .finish()
    }
}

pub(super) type EventCallback = Arc<dyn Fn(DictationEvent) + Send + Sync + 'static>;

/// Builder for [`DictationSession::start`] and [`DictationSession::start_with_events`].
///
/// Use [`DictationOptions::for_model`] for built-in catalog models so `strict` and
/// `accepts_hints` match the catalog entry. For custom models, [`DictationOptions::new`]
/// defaults to `strict = false` and `accepts_hints = true`.
pub struct DictationOptions {
    pub(super) strict: bool,
    pub(super) accepts_hints: bool,
    pub(super) live: bool,
    pub(super) min_ms: Option<i32>,
    pub(super) hints: Option<String>,
    pub(super) language: Option<String>,
    pub(super) on_event: Option<EventCallback>,
    pub(super) event_sender: Option<mpsc::Sender<DictationEvent>>,
}

impl Default for DictationOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for DictationOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DictationOptions")
            .field("strict", &self.strict)
            .field("accepts_hints", &self.accepts_hints)
            .field("live", &self.live)
            .field("min_ms", &self.min_ms)
            .field("has_hints", &self.hints.is_some())
            .field("language", &self.language)
            .field("has_callback", &self.on_event.is_some())
            .field("has_sender", &self.event_sender.is_some())
            .finish()
    }
}

impl DictationOptions {
    /// Creates options for a custom model (`strict = false`, `accepts_hints = true`).
    pub fn new() -> Self {
        Self {
            strict: false,
            accepts_hints: true,
            live: false,
            min_ms: None,
            hints: None,
            language: None,
            on_event: None,
            event_sender: None,
        }
    }

    /// Creates options populated with `strict` and `accepts_hints` from a built-in [`ModelInfo`].
    pub fn for_model(info: &ModelInfo) -> Self {
        Self {
            strict: info.strict,
            accepts_hints: info.hints,
            ..Self::new()
        }
    }

    /// Overrides whether stricter speech detection is used on finish and long spans.
    pub fn strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    /// Overrides whether vocabulary/prompt hints are forwarded to the model.
    pub fn accepts_hints(mut self, accepts_hints: bool) -> Self {
        self.accepts_hints = accepts_hints;
        self
    }

    /// Enables incremental [`DictationEvent::Transcript`] updates using `roar_live`
    /// instead of the chunker (`false` by default).
    pub fn live(mut self, live: bool) -> Self {
        self.live = live;
        self
    }

    /// Overrides the minimum piece length in milliseconds before a pause cut may fire.
    ///
    /// Defaults to `30_000` when the engine encodes on CPU, and `12_000` on GPU or NPU.
    pub fn min_ms(mut self, min_ms: i32) -> Self {
        self.min_ms = Some(min_ms);
        self
    }

    /// Sets `", "`-separated hints (most important last).
    ///
    /// Hints are forwarded to the engine only when `accepts_hints` is `true`.
    pub fn hints(mut self, hints: impl Into<String>) -> Self {
        self.hints = Some(hints.into());
        self
    }

    /// Sets an explicit short language code (for example `"en"`) passed to every piece.
    pub fn language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }

    /// Installs an event callback invoked outside every internal lock.
    ///
    /// `Level` and `Muted` run on the feeding thread; `PieceDone` and `Error` run on the worker
    /// thread. Panics inside the callback are caught and do not break the session, and the
    /// callback may safely call [`DictationCancelHandle::cancel`] without deadlocking.
    pub fn on_event<F>(mut self, callback: F) -> Self
    where
        F: Fn(DictationEvent) + Send + Sync + 'static,
    {
        self.on_event = Some(Arc::new(callback));
        self
    }

    /// Sends every [`DictationEvent`] to the provided `mpsc::Sender`.
    pub fn event_sender(mut self, sender: mpsc::Sender<DictationEvent>) -> Self {
        self.event_sender = Some(sender);
        self
    }
}
