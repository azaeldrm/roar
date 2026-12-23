#![forbid(unsafe_code)]

//! Streaming dictation session and reusable shared engine handle.
//!
//! [`DictationSession`] feeds live 16 kHz mono `i16` PCM of any block size into Roar's
//! [`Chunker`], regroups it into 50 ms blocks, reports audio levels (~20 Hz) on the feeding
//! thread outside every lock, transcribes cut pieces in order on one background worker thread,
//! and merges the resulting pieces on [`DictationSession::finish`].
//!
//! Note on memory: Roar's live chunker indexes back into the recording's PCM buffer, so an
//! active session retains the full recording's 16-bit PCM in memory (~115 MB per hour at 16 kHz).

use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crate::cancel::Canceller;
use crate::catalog::ModelInfo;
use crate::chunker::{Chunker, ChunkerOptions, CutReason, FinishKind, Piece};
use crate::engine::{Backend, Engine, EngineOptions, RunOptions, Timings, Transcript};
use crate::error::{to_cstring, Error, ErrorKind, Result};
use crate::file::{normalize_language, transcribe_file, FileOptions};
use crate::{merge_texts, MAX_PIECE_SAMPLES, SAMPLE_RATE};

/// 50 ms block length at 16 kHz mono (800 samples).
const BLOCK_SAMPLES: usize = (SAMPLE_RATE / 20) as usize;
/// Default `min_ms` when the engine's encoder runs on CPU.
const DEFAULT_MIN_MS_CPU: i32 = 30_000;
/// Default `min_ms` when the engine's encoder runs on GPU or NPU.
const DEFAULT_MIN_MS_ACCEL: i32 = 12_000;

/// Cloneable, thread-safe wrapper around an [`Engine`] for reuse across [`DictationSession`]s.
///
/// Internally holds an `Arc<Mutex<Engine>>`. Only one transcription runs at a time, and when a
/// [`DictationSession`] finishes or is cancelled/dropped, the same `SharedEngine` is immediately
/// ready for the next session or file transcription.
#[derive(Clone)]
pub struct SharedEngine {
    inner: Arc<Mutex<Engine>>,
    backend: Backend,
    decoder_backend: Backend,
}

impl SharedEngine {
    /// Wraps an already loaded [`Engine`], caching its encoder and decoder backends so
    /// [`SharedEngine::backend`], [`SharedEngine::decoder_backend`], and
    /// [`DictationSession::start`] never block on an active transcription.
    pub fn new(engine: Engine) -> Self {
        let backend = engine.backend();
        let decoder_backend = engine.decoder_backend();
        Self {
            inner: Arc::new(Mutex::new(engine)),
            backend,
            decoder_backend,
        }
    }

    /// Loads an [`Engine`] from `options` and wraps it in a `SharedEngine`.
    pub fn load(options: &EngineOptions) -> Result<Self> {
        Engine::load(options).map(Self::new)
    }

    /// Runs a closure with exclusive access to the underlying [`Engine`].
    pub fn with_engine<R>(&self, f: impl FnOnce(&mut Engine) -> R) -> R {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut guard)
    }

    /// Returns the compute backend loaded for the encoder without acquiring the engine mutex.
    pub fn backend(&self) -> Backend {
        self.backend
    }

    /// Returns the compute backend loaded for the decoder without acquiring the engine mutex.
    pub fn decoder_backend(&self) -> Backend {
        self.decoder_backend
    }

    /// Returns `true` if [`SharedEngine::close`] has been called.
    pub fn is_closed(&self) -> bool {
        self.with_engine(|e| e.is_closed())
    }

    /// Explicitly frees the underlying native engine. Calling `close` multiple times is safe.
    pub fn close(&self) {
        self.with_engine(|e| e.close());
    }

    /// Transcribes one audio piece (up to 30 s) on the shared engine.
    pub fn transcribe(&self, samples: &[f32], options: &RunOptions) -> Result<Transcript> {
        self.with_engine(|e| e.transcribe(samples, options))
    }

    /// Transcribes a recording of any length on the shared engine.
    pub fn transcribe_long(
        &self,
        samples: &[f32],
        strict: bool,
        options: &RunOptions,
    ) -> Result<Transcript> {
        self.with_engine(|e| e.transcribe_long(samples, strict, options))
    }

    /// Reads a 16 kHz mono WAV file from `path` and transcribes it on the shared engine.
    pub fn transcribe_file(
        &self,
        path: impl AsRef<Path>,
        options: &FileOptions,
    ) -> Result<Transcript> {
        self.with_engine(|e| transcribe_file(e, path, options))
    }
}

impl From<Engine> for SharedEngine {
    fn from(engine: Engine) -> Self {
        Self::new(engine)
    }
}

impl fmt::Debug for SharedEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.inner.try_lock() {
            Ok(guard) => f
                .debug_struct("SharedEngine")
                .field("engine", &*guard)
                .finish(),
            Err(_) => f
                .debug_struct("SharedEngine")
                .field("backend", &self.backend)
                .field("decoder_backend", &self.decoder_backend)
                .field("state", &"busy")
                .finish(),
        }
    }
}

/// Internal abstraction allowing deterministic unit/concurrency tests without loading a GGUF.
pub(crate) trait PieceBackend: Send + 'static {
    fn encodes_on_cpu(&self) -> bool;
    fn transcribe(
        &self,
        samples: &[f32],
        options: &RunOptions,
        stop: &AtomicBool,
    ) -> Result<Transcript>;
    fn transcribe_long(
        &self,
        samples: &[f32],
        strict: bool,
        options: &RunOptions,
        stop: &AtomicBool,
    ) -> Result<Transcript>;
}

impl PieceBackend for SharedEngine {
    fn encodes_on_cpu(&self) -> bool {
        self.backend == Backend::Cpu
    }

    fn transcribe(
        &self,
        samples: &[f32],
        options: &RunOptions,
        stop: &AtomicBool,
    ) -> Result<Transcript> {
        self.with_engine(|e| {
            if stop.load(Ordering::SeqCst) {
                return Err(Error::cancelled("dictation session cancelled"));
            }
            e.transcribe(samples, options)
        })
    }

    fn transcribe_long(
        &self,
        samples: &[f32],
        strict: bool,
        options: &RunOptions,
        stop: &AtomicBool,
    ) -> Result<Transcript> {
        self.with_engine(|e| {
            if stop.load(Ordering::SeqCst) {
                return Err(Error::cancelled("dictation session cancelled"));
            }
            e.transcribe_long(samples, strict, options)
        })
    }
}

/// Event emitted during a [`DictationSession`].
///
/// Events never contain spoken transcript words.
#[derive(Debug, Clone, PartialEq)]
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
    /// A background transcription piece failed; later pieces are skipped and `finish()` returns this error.
    Error(Error),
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
    /// Summed stage timings across all transcribed pieces in milliseconds.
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

type EventCallback = Arc<dyn Fn(DictationEvent) + Send + Sync + 'static>;

/// Builder for [`DictationSession::start`] and [`DictationSession::start_with_events`].
///
/// Use [`DictationOptions::for_model`] for built-in catalog models so `strict` and
/// `accepts_hints` match the catalog entry. For custom models, [`DictationOptions::new`]
/// defaults to `strict = false` and `accepts_hints = true`.
pub struct DictationOptions {
    strict: bool,
    accepts_hints: bool,
    min_ms: Option<i32>,
    hints: Option<String>,
    language: Option<String>,
    on_event: Option<EventCallback>,
    event_sender: Option<mpsc::Sender<DictationEvent>>,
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

#[derive(Clone)]
struct EventEmitter {
    callback: Option<EventCallback>,
    sender: Option<mpsc::Sender<DictationEvent>>,
}

impl EventEmitter {
    fn emit(&self, event: DictationEvent) {
        if let Some(tx) = &self.sender {
            let _ = tx.send(event.clone());
        }
        if let Some(cb) = &self.callback {
            let _ = catch_unwind(AssertUnwindSafe(|| cb(event)));
        }
    }

    fn clear_sender(&mut self) {
        self.sender = None;
    }
}

struct SharedSessionState {
    /// Set by user cancellation (`cancel()`, `DictationCancelHandle::cancel()`, unfinished `Drop`).
    cancelled: AtomicBool,
    /// Set whenever the worker should stop immediately (user cancel or internal finish/mute abort).
    stop_worker: AtomicBool,
    active_job: AtomicI64,
    canceller: Canceller,
}

impl SharedSessionState {
    fn new(canceller: Canceller) -> Self {
        Self {
            cancelled: AtomicBool::new(false),
            stop_worker: AtomicBool::new(false),
            active_job: AtomicI64::new(0),
            canceller,
        }
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    fn should_stop(&self) -> bool {
        self.stop_worker.load(Ordering::SeqCst)
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        self.abort_worker();
    }

    /// Stops any active and queued work in this session's worker without marking the session as
    /// user-cancelled (so internal errors in `finish()` surface as the original error).
    fn abort_worker(&self) {
        self.stop_worker.store(true, Ordering::SeqCst);
        let job = self.active_job.load(Ordering::SeqCst);
        if job != 0 {
            self.canceller.cancel(job);
        }
    }
}

/// Cloneable, thread-safe handle to cancel a running [`DictationSession`] from any thread.
///
/// Safe to call before, during `feed_pcm`, during `finish`, or from inside an event callback.
#[derive(Clone)]
pub struct DictationCancelHandle {
    state: Arc<SharedSessionState>,
}

impl DictationCancelHandle {
    /// Requests cancellation of the associated session and aborts any in-flight piece.
    pub fn cancel(&self) {
        self.state.cancel();
    }

    /// Returns `true` if cancellation has been requested.
    pub fn is_cancelled(&self) -> bool {
        self.state.is_cancelled()
    }
}

impl fmt::Debug for DictationCancelHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DictationCancelHandle")
            .field("cancelled", &self.is_cancelled())
            .finish()
    }
}

enum WorkItem {
    Piece {
        piece: Piece,
        samples: Vec<f32>,
    },
    FinishSingle {
        samples: Vec<f32>,
        strict: bool,
        audio_ms: u64,
    },
    FinishStreamed {
        audio_ms: u64,
    },
}

struct WorkerConfig {
    hints: Option<String>,
    accepts_hints: bool,
    initial_language: Option<String>,
}

struct WorkerOutcome {
    text: String,
    language: Option<String>,
    audio_ms: u64,
    pieces: usize,
    timings: Timings,
    error: Option<Error>,
}

fn add_timings(acc: &mut Timings, t: Timings) {
    acc.mel_ms += t.mel_ms;
    acc.encode_ms += t.encode_ms;
    acc.decode_ms += t.decode_ms;
    acc.total_ms += t.total_ms;
}

fn build_piece_run_options(
    config: &WorkerConfig,
    language: Option<&str>,
    canceller: &Canceller,
    job: i64,
) -> RunOptions {
    let mut opts = RunOptions::new().canceller(canceller, job);
    if config.accepts_hints {
        if let Some(h) = config.hints.as_deref().filter(|s| !s.is_empty()) {
            opts = opts.hints(h);
        }
    }
    if let Some(lang) = language.filter(|s| !s.is_empty()) {
        opts = opts.language(lang);
    }
    opts
}

fn run_worker(
    backend: Box<dyn PieceBackend>,
    rx: mpsc::Receiver<WorkItem>,
    state: Arc<SharedSessionState>,
    emitter: EventEmitter,
    config: WorkerConfig,
) -> WorkerOutcome {
    let mut assembled = String::new();
    let mut used_language = config.initial_language.clone();
    let mut audio_ms: u64 = 0;
    let mut pieces: usize = 0;
    let mut timings = Timings::default();
    let mut first_error: Option<Error> = None;

    while let Ok(item) = rx.recv() {
        match item {
            WorkItem::Piece { piece, samples } => {
                if first_error.is_some() || state.should_stop() {
                    continue;
                }
                let job = state.canceller.next_job();
                state.active_job.store(job, Ordering::SeqCst);
                if state.should_stop() {
                    state.canceller.cancel(job);
                    state.active_job.store(0, Ordering::SeqCst);
                    continue;
                }
                let run_opts = build_piece_run_options(
                    &config,
                    used_language.as_deref(),
                    &state.canceller,
                    job,
                );
                let res = backend.transcribe(&samples, &run_opts, &state.stop_worker);
                state.active_job.store(0, Ordering::SeqCst);

                match res {
                    Ok(transcript) => {
                        if state.should_stop() {
                            continue;
                        }
                        if used_language.is_none() {
                            if let Some(det) =
                                transcript.language.as_deref().filter(|s| !s.is_empty())
                            {
                                used_language = Some(det.to_owned());
                            }
                        }
                        let piece_text = transcript.text.trim();
                        if assembled.is_empty() {
                            assembled = piece_text.to_owned();
                        } else if !piece_text.is_empty() {
                            let merge_hints = config.hints.as_deref().filter(|s| !s.is_empty());
                            match merge_texts(
                                &assembled,
                                piece_text,
                                piece.has_overlap,
                                merge_hints,
                            ) {
                                Ok(merged) => assembled = merged,
                                Err(err) => {
                                    first_error = Some(err.clone());
                                    emitter.emit(DictationEvent::Error(err));
                                    continue;
                                }
                            }
                        }
                        add_timings(&mut timings, transcript.timings);
                        pieces += 1;
                        emitter.emit(DictationEvent::PieceDone {
                            index: piece.index,
                            start_sample: piece.start,
                            end_sample: piece.end,
                            has_overlap: piece.has_overlap,
                            reason: piece.reason,
                            timings: transcript.timings,
                            language: transcript.language,
                        });
                    }
                    Err(err) => {
                        if state.should_stop() || err.kind() == ErrorKind::Cancelled {
                            continue;
                        }
                        first_error = Some(err.clone());
                        emitter.emit(DictationEvent::Error(err));
                    }
                }
            }
            WorkItem::FinishSingle {
                samples,
                strict,
                audio_ms: fin_audio_ms,
            } => {
                audio_ms = fin_audio_ms;
                if first_error.is_some() || state.should_stop() {
                    break;
                }
                let job = state.canceller.next_job();
                state.active_job.store(job, Ordering::SeqCst);
                if state.should_stop() {
                    state.canceller.cancel(job);
                    state.active_job.store(0, Ordering::SeqCst);
                    break;
                }
                let run_opts = build_piece_run_options(
                    &config,
                    used_language.as_deref(),
                    &state.canceller,
                    job,
                );
                let res = if samples.len() <= MAX_PIECE_SAMPLES {
                    backend.transcribe(&samples, &run_opts, &state.stop_worker)
                } else {
                    backend.transcribe_long(&samples, strict, &run_opts, &state.stop_worker)
                };
                state.active_job.store(0, Ordering::SeqCst);

                match res {
                    Ok(transcript) => {
                        if state.should_stop() {
                            break;
                        }
                        if used_language.is_none() {
                            if let Some(det) =
                                transcript.language.as_deref().filter(|s| !s.is_empty())
                            {
                                used_language = Some(det.to_owned());
                            }
                        }
                        assembled = transcript.text.trim().to_owned();
                        add_timings(&mut timings, transcript.timings);
                        pieces += 1;
                        emitter.emit(DictationEvent::PieceDone {
                            index: 0,
                            start_sample: 0,
                            end_sample: samples.len(),
                            has_overlap: false,
                            reason: CutReason::Stop,
                            timings: transcript.timings,
                            language: transcript.language,
                        });
                    }
                    Err(err) => {
                        if !(state.should_stop() || err.kind() == ErrorKind::Cancelled) {
                            first_error = Some(err.clone());
                            emitter.emit(DictationEvent::Error(err));
                        }
                    }
                }
                break;
            }
            WorkItem::FinishStreamed {
                audio_ms: fin_audio_ms,
            } => {
                audio_ms = fin_audio_ms;
                break;
            }
        }
    }

    WorkerOutcome {
        text: assembled,
        language: used_language,
        audio_ms,
        pieces,
        timings,
        error: first_error,
    }
}

/// Streaming dictation session.
///
/// Feed 16 kHz mono `i16` audio blocks of any size with [`DictationSession::feed_pcm`], then call
/// [`DictationSession::finish`] to obtain the merged [`DictationResult`]. Dropping an unfinished
/// session cancels any running piece and joins the background worker thread so the
/// [`SharedEngine`] stays immediately usable.
///
/// If another transcription or session currently holds the [`SharedEngine`] mutex while this
/// session's worker is waiting to acquire it, [`DictationSession::cancel`] and `Drop` cancel only
/// this session's own work (leaving the other job unaffected), and joining the worker waits until
/// the other job releases the mutex.
///
/// Memory usage: the live chunker retains the recording's 16-bit PCM buffer (~115 MB per hour)
/// until the session is dropped.
pub struct DictationSession {
    chunker: Chunker,
    pending: Vec<i16>,
    strict: bool,
    muted: bool,
    finished: bool,
    state: Arc<SharedSessionState>,
    emitter: EventEmitter,
    work_tx: Option<mpsc::Sender<WorkItem>>,
    worker: Option<JoinHandle<WorkerOutcome>>,
}

impl fmt::Debug for DictationSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DictationSession")
            .field("strict", &self.strict)
            .field("muted", &self.muted)
            .field("finished", &self.finished)
            .field("cancelled", &self.state.is_cancelled())
            .field("buffered_samples", &self.chunker.pcm().len())
            .finish()
    }
}

impl DictationSession {
    /// Starts a new streaming dictation session using `engine` and `options`.
    pub fn start(engine: SharedEngine, options: DictationOptions) -> Result<Self> {
        Self::start_with_backend(Box::new(engine), options)
    }

    /// Starts a new streaming dictation session and returns an `mpsc::Receiver` of
    /// [`DictationEvent`]s alongside it.
    pub fn start_with_events(
        engine: SharedEngine,
        options: DictationOptions,
    ) -> Result<(Self, mpsc::Receiver<DictationEvent>)> {
        let (tx, rx) = mpsc::channel();
        let session = Self::start(engine, options.event_sender(tx))?;
        Ok((session, rx))
    }

    pub(crate) fn start_with_backend(
        backend: Box<dyn PieceBackend>,
        options: DictationOptions,
    ) -> Result<Self> {
        // Validate strings upfront so interior NUL fails immediately in `start`.
        if let Some(h) = options.hints.as_deref() {
            let _ = to_cstring(h)?;
        }
        let initial_language = normalize_language(options.language.as_deref());
        if let Some(lang) = initial_language.as_deref() {
            let _ = to_cstring(lang)?;
        }

        let min_ms = options.min_ms.unwrap_or_else(|| {
            if backend.encodes_on_cpu() {
                DEFAULT_MIN_MS_CPU
            } else {
                DEFAULT_MIN_MS_ACCEL
            }
        });
        let chunker = Chunker::with_options(&ChunkerOptions::new().min_ms(min_ms))?;
        let canceller = Canceller::new()?;
        let state = Arc::new(SharedSessionState::new(canceller));

        let emitter = EventEmitter {
            callback: options.on_event,
            sender: options.event_sender,
        };
        let worker_emitter = emitter.clone();
        let worker_state = Arc::clone(&state);
        let worker_config = WorkerConfig {
            hints: options.hints,
            accepts_hints: options.accepts_hints,
            initial_language,
        };

        let (work_tx, work_rx) = mpsc::channel::<WorkItem>();
        let worker = thread::Builder::new()
            .name("roar-dictation".to_owned())
            .spawn(move || {
                run_worker(
                    backend,
                    work_rx,
                    worker_state,
                    worker_emitter,
                    worker_config,
                )
            })
            .map_err(|e| Error::failed(format!("failed to spawn dictation worker thread: {e}")))?;

        Ok(Self {
            chunker,
            pending: Vec::with_capacity(BLOCK_SAMPLES),
            strict: options.strict,
            muted: false,
            finished: false,
            state,
            emitter,
            work_tx: Some(work_tx),
            worker: Some(worker),
        })
    }

    /// Returns a cloneable, thread-safe handle to cancel this session from any thread.
    pub fn cancel_handle(&self) -> DictationCancelHandle {
        DictationCancelHandle {
            state: Arc::clone(&self.state),
        }
    }

    /// Feeds 16 kHz mono `i16` PCM samples of any length into the session.
    ///
    /// Samples are regrouped into 50 ms blocks (`800` samples). Each complete block reports its
    /// level on the calling thread outside every lock; cut pieces are queued asynchronously for
    /// the background worker without blocking.
    ///
    /// Returns [`ErrorKind::Muted`] immediately if a full second of exact zeros is seen from the
    /// start of the recording.
    pub fn feed_pcm(&mut self, samples: &[i16]) -> Result<()> {
        if self.finished {
            return Err(Error::closed("dictation session is already finished"));
        }
        if self.muted {
            return Err(Error::muted("microphone appears muted (1 s of zeros)"));
        }
        if self.state.is_cancelled() {
            return Err(Error::cancelled("dictation session cancelled"));
        }
        if samples.is_empty() {
            return Ok(());
        }

        let mut rest = samples;

        if !self.pending.is_empty() {
            let need = BLOCK_SAMPLES - self.pending.len();
            if rest.len() < need {
                self.pending.extend_from_slice(rest);
                return Ok(());
            }
            self.pending.extend_from_slice(&rest[..need]);
            rest = &rest[need..];
            let block = std::mem::take(&mut self.pending);
            self.capture_block(&block)?;
        }

        while rest.len() >= BLOCK_SAMPLES {
            let (block, tail) = rest.split_at(BLOCK_SAMPLES);
            self.capture_block(block)?;
            rest = tail;
        }

        if !rest.is_empty() {
            self.pending.extend_from_slice(rest);
        }

        Ok(())
    }

    fn capture_block(&mut self, block: &[i16]) -> Result<()> {
        if self.state.is_cancelled() {
            return Err(Error::cancelled("dictation session cancelled"));
        }
        let captured = self.chunker.capture(block)?;
        if captured.muted {
            self.muted = true;
            self.state.abort_worker();
            self.emitter.emit(DictationEvent::Muted);
            return Err(Error::muted("microphone appears muted (1 s of zeros)"));
        }
        let elapsed_ms = (self.chunker.pcm().len() as u64) * 1000 / (SAMPLE_RATE as u64);
        self.emitter.emit(DictationEvent::Level {
            level: captured.level,
            elapsed_ms,
        });
        if let Some(piece) = captured.piece {
            if !self.state.is_cancelled() {
                let audio = self.chunker.piece_audio(&piece)?;
                if let Some(tx) = &self.work_tx {
                    let _ = tx.send(WorkItem::Piece {
                        piece,
                        samples: audio,
                    });
                }
            }
        }
        Ok(())
    }

    /// Stops recording, processes any partial trailing block and queued pieces, and returns the
    /// merged [`DictationResult`].
    ///
    /// Calling `finish` a second time returns [`ErrorKind::Closed`] rather than hanging.
    pub fn finish(&mut self) -> Result<DictationResult> {
        let stop_started = Instant::now();
        if self.finished {
            return Err(Error::closed("dictation session is already finished"));
        }
        self.finished = true;

        if self.muted {
            self.state.abort_worker();
            self.shutdown_worker();
            return Err(Error::muted("microphone appears muted (1 s of zeros)"));
        }
        if self.state.is_cancelled() {
            self.state.abort_worker();
            self.shutdown_worker();
            return Err(Error::cancelled("dictation session cancelled"));
        }

        // Process partial trailing block (< 50 ms) if any.
        let leftover = std::mem::take(&mut self.pending);
        if !leftover.is_empty() {
            if let Err(err) = self.capture_block(&leftover) {
                self.state.abort_worker();
                self.shutdown_worker();
                return Err(err);
            }
        }
        if self.state.is_cancelled() {
            self.state.abort_worker();
            self.shutdown_worker();
            return Err(Error::cancelled("dictation session cancelled"));
        }

        let fin = match self.chunker.finish(self.strict) {
            Ok(f) => f,
            Err(err) => {
                self.state.abort_worker();
                self.shutdown_worker();
                return Err(err);
            }
        };

        match fin.kind {
            FinishKind::Silent => {
                self.state.abort_worker();
                self.shutdown_worker();
                if self.state.is_cancelled() {
                    return Err(Error::cancelled("dictation session cancelled"));
                }
                return Err(Error::silent("no speech heard"));
            }
            FinishKind::Single => {
                let samples = match self.chunker.range_audio(fin.start, fin.end) {
                    Ok(s) => s,
                    Err(err) => {
                        self.state.abort_worker();
                        self.shutdown_worker();
                        return Err(err);
                    }
                };
                let audio_ms = u64::try_from(fin.audio_ms).unwrap_or(0);
                if let Some(tx) = &self.work_tx {
                    let _ = tx.send(WorkItem::FinishSingle {
                        samples,
                        strict: self.strict,
                        audio_ms,
                    });
                }
            }
            FinishKind::Streamed => {
                if let Some(tail) = fin.tail {
                    let samples = match self.chunker.piece_audio(&tail) {
                        Ok(s) => s,
                        Err(err) => {
                            self.state.abort_worker();
                            self.shutdown_worker();
                            return Err(err);
                        }
                    };
                    if let Some(tx) = &self.work_tx {
                        let _ = tx.send(WorkItem::Piece {
                            piece: tail,
                            samples,
                        });
                    }
                }
                let audio_ms = u64::try_from(fin.audio_ms).unwrap_or(0);
                if let Some(tx) = &self.work_tx {
                    let _ = tx.send(WorkItem::FinishStreamed { audio_ms });
                }
            }
            FinishKind::Unknown(code) => {
                self.state.abort_worker();
                self.shutdown_worker();
                return Err(Error::failed(format!("unknown finish kind {code}")));
            }
        }

        // Close the work channel so the worker exits after finishing queued items.
        drop(self.work_tx.take());
        let outcome = self.join_worker()?;
        self.emitter.clear_sender();

        if self.state.is_cancelled() {
            return Err(Error::cancelled("dictation session cancelled"));
        }
        if let Some(err) = outcome.error {
            return Err(err);
        }
        if outcome.text.trim().is_empty() {
            return Err(Error::silent("no speech heard"));
        }

        let wait_after_stop_ms = stop_started.elapsed().as_secs_f64() * 1000.0;
        Ok(DictationResult {
            text: outcome.text,
            language: outcome.language,
            audio_ms: outcome.audio_ms,
            pieces: outcome.pieces,
            timings: outcome.timings,
            wait_after_stop_ms,
        })
    }

    /// Cancels the session immediately, aborts any running piece, and joins the worker thread.
    ///
    /// If another session or call currently holds the [`SharedEngine`] mutex while this session's
    /// worker is waiting for it, `cancel` cancels only this session's work and waits for the other
    /// job to release the mutex before returning.
    ///
    /// Calling `cancel` multiple times is safe. Subsequent `feed_pcm` or `finish` calls fail with
    /// [`ErrorKind::Cancelled`] (or [`ErrorKind::Closed`] if already finished).
    pub fn cancel(&mut self) {
        self.state.cancel();
        self.shutdown_worker();
    }

    fn shutdown_worker(&mut self) {
        drop(self.work_tx.take());
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        self.emitter.clear_sender();
    }

    fn join_worker(&mut self) -> Result<WorkerOutcome> {
        let Some(handle) = self.worker.take() else {
            return Err(Error::closed("dictation worker already stopped"));
        };
        handle
            .join()
            .map_err(|_| Error::failed("dictation worker thread panicked"))
    }
}

impl Drop for DictationSession {
    fn drop(&mut self) {
        if !self.finished {
            self.state.cancel();
        }
        self.shutdown_worker();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    fn tone_pcm16(seconds: f32, amp: f32) -> Vec<i16> {
        let n = (seconds * SAMPLE_RATE as f32) as usize;
        (0..n)
            .map(|i| {
                let s = amp * (TAU * 300.0 * (i as f32) / (SAMPLE_RATE as f32)).sin();
                (s * 32767.0) as i16
            })
            .collect()
    }

    struct FakeBackend {
        cpu: bool,
        delay: Duration,
        fail_on_call: Option<usize>,
        return_empty: bool,
        detected_lang: Option<String>,
        calls: Arc<AtomicUsize>,
        seen_hints: Arc<Mutex<Vec<Option<String>>>>,
        seen_langs: Arc<Mutex<Vec<Option<String>>>>,
    }

    impl FakeBackend {
        fn new() -> Self {
            Self {
                cpu: false,
                delay: Duration::from_millis(0),
                fail_on_call: None,
                return_empty: false,
                detected_lang: Some("en".to_owned()),
                calls: Arc::new(AtomicUsize::new(0)),
                seen_hints: Arc::new(Mutex::new(Vec::new())),
                seen_langs: Arc::new(Mutex::new(Vec::new())),
            }
        }
    }

    impl PieceBackend for FakeBackend {
        fn encodes_on_cpu(&self) -> bool {
            self.cpu
        }

        fn transcribe(
            &self,
            _samples: &[f32],
            options: &RunOptions,
            stop: &AtomicBool,
        ) -> Result<Transcript> {
            if stop.load(Ordering::SeqCst) {
                return Err(Error::cancelled("fake backend cancelled"));
            }
            let idx = self.calls.fetch_add(1, Ordering::SeqCst);
            self.seen_hints
                .lock()
                .unwrap()
                .push(options.hints_ref().map(str::to_owned));
            self.seen_langs
                .lock()
                .unwrap()
                .push(options.language_ref().map(str::to_owned));
            if !self.delay.is_zero() {
                thread::sleep(self.delay);
            }
            if self.fail_on_call == Some(idx) {
                return Err(Error::failed("synthetic piece failure"));
            }
            let text = if self.return_empty {
                String::new()
            } else {
                format!("piece_{idx}")
            };
            let lang = options
                .language_ref()
                .map(str::to_owned)
                .or_else(|| self.detected_lang.clone());
            Ok(Transcript {
                text,
                language: lang,
                timings: Timings {
                    mel_ms: 1.0,
                    encode_ms: 2.0,
                    decode_ms: 3.0,
                    total_ms: 6.0,
                },
                detail: Some("ok".to_owned()),
            })
        }

        fn transcribe_long(
            &self,
            samples: &[f32],
            _strict: bool,
            options: &RunOptions,
            stop: &AtomicBool,
        ) -> Result<Transcript> {
            self.transcribe(samples, options, stop)
        }
    }

    #[test]
    fn fake_backend_regroups_arbitrary_blocks_and_streams_events() {
        let fb = FakeBackend::new();
        let calls = Arc::clone(&fb.calls);
        let (tx, rx) = mpsc::channel();
        let cb_count = Arc::new(AtomicUsize::new(0));
        let cb_count_cl = Arc::clone(&cb_count);

        let opts = DictationOptions::new()
            .min_ms(12_000)
            .event_sender(tx)
            .on_event(move |_| {
                cb_count_cl.fetch_add(1, Ordering::SeqCst);
            });
        let mut session = DictationSession::start_with_backend(Box::new(fb), opts).unwrap();

        // 13 s loud + 1 s quiet + 2 s loud, fed in odd block sizes (137, 1, 2500, 333).
        let mut pcm = tone_pcm16(13.0, 0.35);
        pcm.extend(std::iter::repeat_n(5_i16, SAMPLE_RATE as usize));
        pcm.extend(tone_pcm16(2.0, 0.35));

        let sizes = [137, 1, 2500, 333, 799, 801];
        let mut pos = 0;
        let mut si = 0;
        while pos < pcm.len() {
            let take = sizes[si % sizes.len()].min(pcm.len() - pos);
            session.feed_pcm(&pcm[pos..pos + take]).unwrap();
            pos += take;
            si += 1;
        }

        let result = session.finish().unwrap();
        assert!(result.pieces >= 2);
        assert_eq!(calls.load(Ordering::SeqCst), result.pieces);
        assert_eq!(result.language.as_deref(), Some("en"));
        assert!(result.audio_ms > 0);
        assert!(result.timings.total_ms >= 12.0);
        // Debug must hide text.
        let dbg = format!("{result:?}");
        assert!(!dbg.contains("piece_0"));
        assert!(dbg.contains("text_len"));

        // Channel should close cleanly after finish even while session is still alive.
        let events: Vec<_> = rx.into_iter().collect();
        let level_events = events
            .iter()
            .filter(|e| matches!(e, DictationEvent::Level { .. }))
            .count();
        let piece_events = events
            .iter()
            .filter(|e| matches!(e, DictationEvent::PieceDone { .. }))
            .count();
        assert!(
            level_events >= 300,
            "expected ~320 50ms level events, got {level_events}"
        );
        assert_eq!(piece_events, result.pieces);
        assert_eq!(cb_count.load(Ordering::SeqCst), events.len());

        // Double finish must return Closed, not hang.
        assert_eq!(session.finish().unwrap_err().kind(), ErrorKind::Closed);
    }

    #[test]
    fn fake_backend_muted_reports_at_once_and_on_finish() {
        let fb = FakeBackend::new();
        let (tx, rx) = mpsc::channel();
        let mut session = DictationSession::start_with_backend(
            Box::new(fb),
            DictationOptions::new().event_sender(tx),
        )
        .unwrap();

        let zeros = vec![0_i16; SAMPLE_RATE as usize * 2];
        let err = session.feed_pcm(&zeros).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Muted);

        // Subsequent feed and finish also report Muted.
        assert_eq!(
            session.feed_pcm(&[1, 2, 3]).unwrap_err().kind(),
            ErrorKind::Muted
        );
        assert_eq!(session.finish().unwrap_err().kind(), ErrorKind::Muted);

        let events: Vec<_> = rx.into_iter().collect();
        assert!(events.iter().any(|e| matches!(e, DictationEvent::Muted)));
    }

    #[test]
    fn fake_backend_silent_returns_silent_error() {
        let fb = FakeBackend::new();
        let mut session =
            DictationSession::start_with_backend(Box::new(fb), DictationOptions::new()).unwrap();
        // Low-level non-zero noise below voice_rms threshold.
        let quiet = vec![5_i16; SAMPLE_RATE as usize];
        session.feed_pcm(&quiet).unwrap();
        assert_eq!(session.finish().unwrap_err().kind(), ErrorKind::Silent);
    }

    #[test]
    fn fake_backend_failed_piece_stops_later_ones_and_emits_error() {
        let mut fb = FakeBackend::new();
        fb.fail_on_call = Some(0);
        let calls = Arc::clone(&fb.calls);
        let (tx, rx) = mpsc::channel();
        let mut session = DictationSession::start_with_backend(
            Box::new(fb),
            DictationOptions::new().min_ms(12_000).event_sender(tx),
        )
        .unwrap();

        let mut pcm = tone_pcm16(13.0, 0.35);
        pcm.extend(std::iter::repeat_n(5_i16, SAMPLE_RATE as usize));
        pcm.extend(tone_pcm16(13.0, 0.35));
        pcm.extend(std::iter::repeat_n(5_i16, SAMPLE_RATE as usize));
        pcm.extend(tone_pcm16(2.0, 0.35));
        session.feed_pcm(&pcm).unwrap();

        let err = session.finish().unwrap_err();
        assert_eq!(err.kind(), ErrorKind::Failed);
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "later pieces must be skipped after failure"
        );

        let events: Vec<_> = rx.into_iter().collect();
        assert!(events
            .iter()
            .any(|e| matches!(e, DictationEvent::Error(e) if e.kind() == ErrorKind::Failed)));
    }

    #[test]
    fn fake_backend_panicking_callback_and_callback_cancel_do_not_deadlock() {
        // 1. Panicking callback does not break the session.
        let fb = FakeBackend::new();
        let mut session = DictationSession::start_with_backend(
            Box::new(fb),
            DictationOptions::new().on_event(|_| {
                panic!("user callback panic");
            }),
        )
        .unwrap();
        session.feed_pcm(&tone_pcm16(2.0, 0.35)).unwrap();
        let res = session.finish().unwrap();
        assert_eq!(res.pieces, 1);

        // 2. Callback calling cancel_handle.cancel() does not deadlock.
        let fb2 = FakeBackend::new();
        let handle_slot: Arc<Mutex<Option<DictationCancelHandle>>> = Arc::new(Mutex::new(None));
        let slot_cl = Arc::clone(&handle_slot);
        let mut session2 = DictationSession::start_with_backend(
            Box::new(fb2),
            DictationOptions::new().on_event(move |ev| {
                if matches!(ev, DictationEvent::Level { .. }) {
                    if let Some(h) = slot_cl.lock().unwrap().as_ref() {
                        h.cancel();
                    }
                }
            }),
        )
        .unwrap();
        *handle_slot.lock().unwrap() = Some(session2.cancel_handle());
        let feed_res = session2.feed_pcm(&tone_pcm16(1.0, 0.35));
        assert_eq!(feed_res.unwrap_err().kind(), ErrorKind::Cancelled);
        assert_eq!(session2.finish().unwrap_err().kind(), ErrorKind::Cancelled);
    }

    #[test]
    fn fake_backend_concurrency_stress_30_rounds() {
        let mut pcm = tone_pcm16(13.0, 0.35);
        pcm.extend(std::iter::repeat_n(5_i16, SAMPLE_RATE as usize));
        pcm.extend(tone_pcm16(2.0, 0.35));

        for round in 0..30 {
            let mut fb = FakeBackend::new();
            fb.delay = Duration::from_millis(5);
            let mut session = DictationSession::start_with_backend(
                Box::new(fb),
                DictationOptions::new().min_ms(12_000),
            )
            .unwrap();
            let cancel_h = session.cancel_handle();
            let cancel_thread = thread::spawn(move || {
                thread::sleep(Duration::from_millis((round % 7) as u64));
                cancel_h.cancel();
            });
            let _ = session.feed_pcm(&pcm);
            match round % 3 {
                0 => {
                    let res = session.finish();
                    assert!(
                        res.is_ok()
                            || matches!(res.as_ref().unwrap_err().kind(), ErrorKind::Cancelled)
                    );
                }
                1 => {
                    session.cancel();
                    assert_eq!(session.finish().unwrap_err().kind(), ErrorKind::Cancelled);
                }
                _ => {
                    // Drop unfinished session while cancel thread races.
                    drop(session);
                }
            }
            cancel_thread.join().unwrap();
        }
    }

    #[test]
    fn fake_backend_explicit_language_and_hints_respected() {
        // 1. Explicit language is passed to every piece and returned in DictationResult even when
        //    the engine returns language: None. Hints are suppressed when accepts_hints == false.
        let fb = FakeBackend::new();
        let seen_hints = Arc::clone(&fb.seen_hints);
        let seen_langs = Arc::clone(&fb.seen_langs);
        let mut session = DictationSession::start_with_backend(
            Box::new(fb),
            DictationOptions::new()
                .min_ms(12_000)
                .accepts_hints(false)
                .hints("Roar, Whisper")
                .language("  ES "),
        )
        .unwrap();
        let mut pcm = tone_pcm16(13.0, 0.35);
        pcm.extend(std::iter::repeat_n(5_i16, SAMPLE_RATE as usize));
        pcm.extend(tone_pcm16(2.0, 0.35));
        session.feed_pcm(&pcm).unwrap();
        let res = session.finish().unwrap();
        assert_eq!(res.language.as_deref(), Some("es"));
        assert!(res.pieces >= 2);
        let hints = seen_hints.lock().unwrap();
        assert!(hints.iter().all(Option::is_none));
        let langs = seen_langs.lock().unwrap();
        assert!(langs.iter().all(|l| l.as_deref() == Some("es")));

        // 2. Without explicit language, piece 0 detects "en" and piece 1 receives "en".
        let fb2 = FakeBackend::new();
        let seen_hints2 = Arc::clone(&fb2.seen_hints);
        let seen_langs2 = Arc::clone(&fb2.seen_langs);
        let mut session2 = DictationSession::start_with_backend(
            Box::new(fb2),
            DictationOptions::new()
                .min_ms(12_000)
                .accepts_hints(true)
                .hints("Roar"),
        )
        .unwrap();
        session2.feed_pcm(&pcm).unwrap();
        let res2 = session2.finish().unwrap();
        assert_eq!(res2.language.as_deref(), Some("en"));
        assert!(res2.pieces >= 2);
        let langs2 = seen_langs2.lock().unwrap();
        assert_eq!(langs2[0], None);
        assert_eq!(langs2[1].as_deref(), Some("en"));
        let hints2 = seen_hints2.lock().unwrap();
        assert!(hints2.iter().all(|h| h.as_deref() == Some("Roar")));

        // 3. Default min_ms: CPU backend defaults to 30_000 ms (no pause cut at 13 s).
        let mut fb_cpu = FakeBackend::new();
        fb_cpu.cpu = true;
        let mut session_cpu =
            DictationSession::start_with_backend(Box::new(fb_cpu), DictationOptions::new())
                .unwrap();
        session_cpu.feed_pcm(&pcm).unwrap();
        let res_cpu = session_cpu.finish().unwrap();
        assert_eq!(
            res_cpu.pieces, 1,
            "CPU default min_ms=30000 should keep 16 s as single piece"
        );
    }

    #[test]
    fn fake_backend_processes_partial_last_block_on_finish() {
        let fb = FakeBackend::new();
        let mut session =
            DictationSession::start_with_backend(Box::new(fb), DictationOptions::new()).unwrap();
        // 1.5 s + 321 samples (not a multiple of 800).
        let mut pcm = tone_pcm16(1.5, 0.35);
        pcm.extend_from_slice(&tone_pcm16(0.05, 0.35)[..321]);
        session.feed_pcm(&pcm).unwrap();
        assert_eq!(session.pending.len(), 321);
        let res = session.finish().unwrap();
        assert_eq!(res.pieces, 1);
        assert!(session.pending.is_empty());
    }

    /// Fake backend sharing a mutex across multiple sessions (mirroring `SharedEngine`).
    #[derive(Clone)]
    struct SharedFakeBackend {
        mutex: Arc<Mutex<()>>,
        cpu: bool,
        delay: Duration,
        calls: Arc<AtomicUsize>,
        on_lock_acquired: Option<Arc<Mutex<Option<mpsc::Sender<()>>>>>,
    }

    impl PieceBackend for SharedFakeBackend {
        fn encodes_on_cpu(&self) -> bool {
            // Mirrors `SharedEngine::encodes_on_cpu`: reads cached flag without acquiring `mutex`.
            self.cpu
        }

        fn transcribe(
            &self,
            _samples: &[f32],
            _options: &RunOptions,
            stop: &AtomicBool,
        ) -> Result<Transcript> {
            let _guard = self.mutex.lock().unwrap_or_else(|e| e.into_inner());
            if stop.load(Ordering::SeqCst) {
                return Err(Error::cancelled("cancelled while waiting for engine mutex"));
            }
            if let Some(slot) = &self.on_lock_acquired {
                if let Some(tx) = slot.lock().unwrap().take() {
                    let _ = tx.send(());
                }
            }
            let idx = self.calls.fetch_add(1, Ordering::SeqCst);
            if !self.delay.is_zero() {
                thread::sleep(self.delay);
            }
            Ok(Transcript {
                text: format!("shared_{idx}"),
                language: Some("en".to_owned()),
                timings: Timings {
                    mel_ms: 1.0,
                    encode_ms: 2.0,
                    decode_ms: 3.0,
                    total_ms: 6.0,
                },
                detail: Some("ok".to_owned()),
            })
        }

        fn transcribe_long(
            &self,
            samples: &[f32],
            _strict: bool,
            options: &RunOptions,
            stop: &AtomicBool,
        ) -> Result<Transcript> {
            self.transcribe(samples, options, stop)
        }
    }

    #[test]
    fn finish_error_aborts_queued_work_and_preserves_original_error() {
        let mut fb = FakeBackend::new();
        // Slow enough that piece 0 is still running when piece 1 and piece 2 are queued.
        fb.delay = Duration::from_millis(80);
        let calls = Arc::clone(&fb.calls);
        let mut session = DictationSession::start_with_backend(
            Box::new(fb),
            DictationOptions::new().min_ms(12_000),
        )
        .unwrap();
        let cancel_h = session.cancel_handle();

        // Feed audio that cuts 3 pieces into the worker queue.
        let mut pcm = tone_pcm16(13.0, 0.35);
        pcm.extend(std::iter::repeat_n(5_i16, SAMPLE_RATE as usize));
        pcm.extend(tone_pcm16(13.0, 0.35));
        pcm.extend(std::iter::repeat_n(5_i16, SAMPLE_RATE as usize));
        pcm.extend(tone_pcm16(13.0, 0.35));
        pcm.extend(std::iter::repeat_n(5_i16, SAMPLE_RATE as usize));
        session.feed_pcm(&pcm).unwrap();

        // Force `chunker.finish()` to fail with `ErrorKind::Closed`.
        session.chunker.close();
        let err = session.finish().unwrap_err();

        // Original error must surface (not Cancelled), and queued pieces must be skipped.
        assert_eq!(err.kind(), ErrorKind::Closed);
        assert!(
            !cancel_h.is_cancelled(),
            "internal abort must not mark the session as user-cancelled"
        );
        assert!(
            calls.load(Ordering::SeqCst) <= 1,
            "queued pieces must be skipped when finish() fails, got {} calls",
            calls.load(Ordering::SeqCst)
        );
    }

    #[test]
    fn start_returns_quickly_while_engine_mutex_is_held_and_cancel_isolates_sessions() {
        let shared_mutex = Arc::new(Mutex::new(()));
        let (locked_tx, locked_rx) = mpsc::channel();

        let calls_a = Arc::new(AtomicUsize::new(0));
        let calls_b = Arc::new(AtomicUsize::new(0));

        let backend_a = SharedFakeBackend {
            mutex: Arc::clone(&shared_mutex),
            cpu: false,
            delay: Duration::from_millis(200),
            calls: Arc::clone(&calls_a),
            on_lock_acquired: Some(Arc::new(Mutex::new(Some(locked_tx)))),
        };
        let backend_b = SharedFakeBackend {
            mutex: Arc::clone(&shared_mutex),
            cpu: false,
            delay: Duration::from_millis(200),
            calls: Arc::clone(&calls_b),
            on_lock_acquired: None,
        };

        // Audio that cuts one background piece immediately.
        let mut cut_pcm = tone_pcm16(13.0, 0.35);
        cut_pcm.extend(std::iter::repeat_n(5_i16, SAMPLE_RATE as usize));

        // 1. Start session A and let its worker acquire the shared engine mutex.
        let mut session_a = DictationSession::start_with_backend(
            Box::new(backend_a),
            DictationOptions::new().min_ms(12_000),
        )
        .unwrap();
        session_a.feed_pcm(&cut_pcm).unwrap();
        locked_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("session A should acquire engine mutex");

        // 2. While session A holds the engine mutex, starting session B must not block.
        let t_start = Instant::now();
        let mut session_b = DictationSession::start_with_backend(
            Box::new(backend_b),
            DictationOptions::new().min_ms(12_000),
        )
        .unwrap();
        assert!(
            t_start.elapsed() < Duration::from_millis(50),
            "DictationSession::start blocked for {:?} while engine mutex was held",
            t_start.elapsed()
        );

        // 3. Queue a piece on session B so its worker blocks waiting for session A's mutex,
        //    then cancel session B from another thread while session A is still inside the mutex.
        session_b.feed_pcm(&cut_pcm).unwrap();
        // Give session B's worker a brief moment to enter `mutex.lock()`.
        thread::sleep(Duration::from_millis(20));

        let cancel_b_thread = thread::spawn(move || {
            session_b.cancel();
            assert_eq!(session_b.finish().unwrap_err().kind(), ErrorKind::Cancelled);
        });

        // 4. Session A must finish completely normally, unaffected by session B's cancel.
        let res_a = session_a.finish().expect("session A must succeed");
        cancel_b_thread.join().expect("session B cancel thread");

        assert!(res_a.pieces >= 1);
        assert_eq!(res_a.language.as_deref(), Some("en"));
        assert!(calls_a.load(Ordering::SeqCst) >= 1);
        assert_eq!(
            calls_b.load(Ordering::SeqCst),
            0,
            "cancelled session B must not run its queued piece once mutex is released"
        );
    }
}
