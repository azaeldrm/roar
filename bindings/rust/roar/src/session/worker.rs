//! The background worker thread: its queue, cancellation state, and event delivery.

use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};

use super::engine::PieceBackend;
use super::options::{DictationEvent, EventCallback};
use crate::cancel::Canceller;
use crate::chunker::{CutReason, Piece};
use crate::engine::{RunOptions, Timings};
use crate::error::{Error, ErrorKind};
use crate::live::Live;
use crate::{merge_texts, MAX_PIECE_SAMPLES};

#[derive(Clone)]
pub(super) struct EventEmitter {
    pub(super) callback: Option<EventCallback>,
    pub(super) sender: Option<mpsc::Sender<DictationEvent>>,
}

impl EventEmitter {
    pub(super) fn emit(&self, event: DictationEvent) {
        if let Some(tx) = &self.sender {
            let _ = tx.send(event.clone());
        }
        if let Some(cb) = &self.callback {
            let _ = catch_unwind(AssertUnwindSafe(|| cb(event)));
        }
    }

    pub(super) fn clear_sender(&mut self) {
        self.sender = None;
    }
}

#[derive(Default)]
struct LiveSignalState {
    ready: bool,
    finished: bool,
    stopped: bool,
}

pub(super) struct LiveSignal {
    mu: Mutex<LiveSignalState>,
    cond: Condvar,
}

impl LiveSignal {
    pub(super) fn new() -> Self {
        Self {
            mu: Mutex::new(LiveSignalState::default()),
            cond: Condvar::new(),
        }
    }

    pub(super) fn notify_ready(&self) {
        let mut s = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        if !s.stopped {
            s.ready = true;
            self.cond.notify_one();
        }
    }

    pub(super) fn notify_finished(&self) {
        let mut s = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        s.finished = true;
        self.cond.notify_one();
    }

    pub(super) fn notify_stop(&self) {
        let mut s = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        s.stopped = true;
        self.cond.notify_all();
    }

    fn wait(&self) -> bool {
        let mut s = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        while !s.ready && !s.finished && !s.stopped {
            s = self.cond.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        let stopped = s.stopped;
        s.ready = false;
        stopped
    }
}

pub(super) struct SharedSessionState {
    /// Set by user cancellation (`cancel()`, `DictationCancelHandle::cancel()`, unfinished `Drop`).
    pub(super) cancelled: AtomicBool,
    /// Set whenever the worker should stop immediately (user cancel or internal finish/mute abort).
    pub(super) stop_worker: AtomicBool,
    pub(super) active_job: AtomicI64,
    pub(super) canceller: Canceller,
    pub(super) live_signal: Option<Arc<LiveSignal>>,
}

impl SharedSessionState {
    pub(super) fn new(canceller: Canceller, live_signal: Option<Arc<LiveSignal>>) -> Self {
        Self {
            cancelled: AtomicBool::new(false),
            stop_worker: AtomicBool::new(false),
            active_job: AtomicI64::new(0),
            canceller,
            live_signal,
        }
    }

    pub(super) fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    pub(super) fn should_stop(&self) -> bool {
        self.stop_worker.load(Ordering::SeqCst)
    }

    pub(super) fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        self.abort_worker();
    }

    /// Stops any active and queued work in this session's worker without marking the session as
    /// user-cancelled (so internal errors in `finish()` surface as the original error).
    pub(super) fn abort_worker(&self) {
        self.stop_worker.store(true, Ordering::SeqCst);
        if let Some(sig) = &self.live_signal {
            sig.notify_stop();
        }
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
    pub(super) state: Arc<SharedSessionState>,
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

pub(super) enum WorkItem {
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

pub(super) struct WorkerConfig {
    pub(super) hints: Option<String>,
    pub(super) accepts_hints: bool,
    pub(super) initial_language: Option<String>,
}

pub(super) struct WorkerOutcome {
    pub(super) text: String,
    pub(super) language: Option<String>,
    pub(super) audio_ms: u64,
    pub(super) pieces: usize,
    pub(super) timings: Timings,
    pub(super) error: Option<Error>,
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

pub(super) fn run_worker(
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

struct LiveStepState {
    committed: String,
    used_language: Option<String>,
    pieces: usize,
    timings: Timings,
    audio_buf: Vec<f32>,
}

fn drain_live(
    backend: &dyn PieceBackend,
    live: &Live,
    state: &SharedSessionState,
    emitter: &EventEmitter,
    accepts_hints: bool,
    step: &mut LiveStepState,
) -> (bool, Option<Error>) {
    loop {
        if state.should_stop() {
            return (true, None);
        }
        let upd = match live.text() {
            Ok(u) => u,
            Err(err) => return (true, Some(err)),
        };
        step.committed = upd.committed;
        if upd.language.is_some() {
            step.used_language = upd.language;
        }
        if upd.changed && !state.should_stop() {
            emitter.emit(DictationEvent::Transcript {
                committed: step.committed.clone(),
                partial: upd.partial,
            });
        }
        if upd.done {
            return (true, None);
        }

        let job = match live.next() {
            Ok(Some(j)) => j,
            Ok(None) => return (false, None),
            Err(err) => return (true, Some(err)),
        };

        if step.audio_buf.len() < job.samples {
            step.audio_buf.resize(job.samples, 0.0);
        }
        if let Err(err) = live.audio_into(&mut step.audio_buf[..job.samples]) {
            return (true, Some(err));
        }

        let job_id = state.canceller.next_job();
        state.active_job.store(job_id, Ordering::SeqCst);
        if state.should_stop() {
            state.canceller.cancel(job_id);
            state.active_job.store(0, Ordering::SeqCst);
            return (true, None);
        }

        let mut run_opts = RunOptions::new().canceller(&state.canceller, job_id);
        if accepts_hints {
            if let Some(h) = job.hints.as_deref().filter(|s| !s.is_empty()) {
                run_opts = run_opts.hints(h);
            }
        }
        if let Some(lang) = job.language.as_deref().filter(|s| !s.is_empty()) {
            run_opts = run_opts.language(lang);
        }

        let res = backend.transcribe(
            &step.audio_buf[..job.samples],
            &run_opts,
            &state.stop_worker,
        );
        state.active_job.store(0, Ordering::SeqCst);

        match res {
            Ok(transcript) => {
                if state.should_stop() {
                    return (true, None);
                }
                if let Err(err) = live.accept(
                    Some(&transcript.text),
                    transcript.language.as_deref(),
                    transcript.timings.total_ms,
                    backend.backend(),
                ) {
                    return (true, Some(err));
                }
                add_timings(&mut step.timings, transcript.timings);
                if job.final_phrase {
                    step.pieces += 1;
                }
            }
            Err(err) => {
                if state.should_stop() || err.kind() == ErrorKind::Cancelled {
                    return (true, None);
                }
                if !job.final_phrase {
                    let _ = live.accept(None, None, 0.0, backend.backend());
                    continue;
                }
                return (true, Some(err));
            }
        }
    }
}

pub(super) fn run_live_worker(
    backend: Box<dyn PieceBackend>,
    live: Arc<Live>,
    signal: Arc<LiveSignal>,
    state: Arc<SharedSessionState>,
    emitter: EventEmitter,
    accepts_hints: bool,
    initial_language: Option<String>,
) -> WorkerOutcome {
    let mut step = LiveStepState {
        committed: String::new(),
        used_language: initial_language,
        pieces: 0,
        timings: Timings::default(),
        audio_buf: Vec::new(),
    };
    let mut first_error: Option<Error> = None;
    let mut done = false;

    while !done {
        if signal.wait() || state.should_stop() {
            break;
        }
        let (is_done, err) = drain_live(
            backend.as_ref(),
            &live,
            &state,
            &emitter,
            accepts_hints,
            &mut step,
        );
        done = is_done;
        if let Some(err) = err {
            first_error = Some(err.clone());
            emitter.emit(DictationEvent::Error(err));
        }
    }

    WorkerOutcome {
        text: step.committed,
        language: step.used_language,
        audio_ms: 0,
        pieces: step.pieces,
        timings: step.timings,
        error: first_error,
    }
}
