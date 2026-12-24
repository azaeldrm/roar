//! The background worker thread: its queue, cancellation state, and event delivery.

use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{mpsc, Arc};

use super::engine::PieceBackend;
use super::options::{DictationEvent, EventCallback};
use crate::cancel::Canceller;
use crate::chunker::{CutReason, Piece};
use crate::engine::{RunOptions, Timings};
use crate::error::{Error, ErrorKind};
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

pub(super) struct SharedSessionState {
    /// Set by user cancellation (`cancel()`, `DictationCancelHandle::cancel()`, unfinished `Drop`).
    pub(super) cancelled: AtomicBool,
    /// Set whenever the worker should stop immediately (user cancel or internal finish/mute abort).
    pub(super) stop_worker: AtomicBool,
    pub(super) active_job: AtomicI64,
    pub(super) canceller: Canceller,
}

impl SharedSessionState {
    pub(super) fn new(canceller: Canceller) -> Self {
        Self {
            cancelled: AtomicBool::new(false),
            stop_worker: AtomicBool::new(false),
            active_job: AtomicI64::new(0),
            canceller,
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
