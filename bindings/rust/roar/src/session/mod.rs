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

mod engine;
mod options;
#[cfg(test)]
mod tests;
mod worker;

use std::fmt;
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crate::cancel::Canceller;
use crate::chunker::{Chunker, ChunkerOptions, FinishKind};
use crate::error::{to_cstring, Error, Result};
use crate::file::normalize_language;
use crate::live::{Live, LiveOptions};
use crate::SAMPLE_RATE;

pub use engine::SharedEngine;
pub use options::{DictationEvent, DictationOptions, DictationResult};
pub use worker::DictationCancelHandle;

use engine::PieceBackend;
use worker::{
    run_live_worker, run_worker, EventEmitter, LiveSignal, SharedSessionState, WorkItem,
    WorkerConfig, WorkerOutcome,
};

/// 50 ms block length at 16 kHz mono (800 samples).
const BLOCK_SAMPLES: usize = (SAMPLE_RATE / 20) as usize;
/// Default `min_ms` when the engine's encoder runs on CPU.
const DEFAULT_MIN_MS_CPU: i32 = 30_000;
/// Default `min_ms` when the engine's encoder runs on GPU or NPU.
const DEFAULT_MIN_MS_ACCEL: i32 = 12_000;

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
    chunker: Option<Chunker>,
    live: Option<Arc<Live>>,
    live_signal: Option<Arc<LiveSignal>>,
    fed_samples: u64,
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
        let buffered_samples = self
            .chunker
            .as_ref()
            .map_or(self.fed_samples, |c| c.pcm().len() as u64);
        f.debug_struct("DictationSession")
            .field("live", &self.live.is_some())
            .field("strict", &self.strict)
            .field("muted", &self.muted)
            .field("finished", &self.finished)
            .field("cancelled", &self.state.is_cancelled())
            .field("buffered_samples", &buffered_samples)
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

        let canceller = Canceller::new()?;
        let emitter = EventEmitter {
            callback: options.on_event,
            sender: options.event_sender,
        };
        let worker_emitter = emitter.clone();

        if options.live {
            let mut live_opts = LiveOptions::new().strict(options.strict);
            if let Some(min_ms) = options.min_ms {
                live_opts = live_opts.min_ms(min_ms);
            }
            if options.accepts_hints {
                if let Some(h) = options.hints.as_deref() {
                    live_opts = live_opts.hints(h);
                }
            }
            if let Some(lang) = initial_language.as_deref() {
                live_opts = live_opts.language(lang);
            }
            let live = Arc::new(Live::with_options(&live_opts)?);
            let live_signal = Arc::new(LiveSignal::new());
            let state = Arc::new(SharedSessionState::new(
                canceller,
                Some(Arc::clone(&live_signal)),
            ));
            let worker_state = Arc::clone(&state);
            let worker_live = Arc::clone(&live);
            let worker_signal = Arc::clone(&live_signal);
            let accepts_hints = options.accepts_hints;
            let worker = thread::Builder::new()
                .name("roar-dictation".to_owned())
                .spawn(move || {
                    run_live_worker(
                        backend,
                        worker_live,
                        worker_signal,
                        worker_state,
                        worker_emitter,
                        accepts_hints,
                        initial_language,
                    )
                })
                .map_err(|e| {
                    Error::failed(format!("failed to spawn dictation worker thread: {e}"))
                })?;

            return Ok(Self {
                chunker: None,
                live: Some(live),
                live_signal: Some(live_signal),
                fed_samples: 0,
                pending: Vec::with_capacity(BLOCK_SAMPLES),
                strict: options.strict,
                muted: false,
                finished: false,
                state,
                emitter,
                work_tx: None,
                worker: Some(worker),
            });
        }

        let min_ms = options.min_ms.unwrap_or_else(|| {
            if backend.encodes_on_cpu() {
                DEFAULT_MIN_MS_CPU
            } else {
                DEFAULT_MIN_MS_ACCEL
            }
        });
        let chunker = Chunker::with_options(&ChunkerOptions::new().min_ms(min_ms))?;
        let state = Arc::new(SharedSessionState::new(canceller, None));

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
            chunker: Some(chunker),
            live: None,
            live_signal: None,
            fed_samples: 0,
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
        if let Some(live) = &self.live {
            let fed = live.feed_pcm(block)?;
            if fed.muted {
                self.muted = true;
                self.state.abort_worker();
                self.emitter.emit(DictationEvent::Muted);
                return Err(Error::muted("microphone appears muted (1 s of zeros)"));
            }
            self.fed_samples += block.len() as u64;
            let elapsed_ms = self.fed_samples * 1000 / (SAMPLE_RATE as u64);
            self.emitter.emit(DictationEvent::Level {
                level: fed.level,
                elapsed_ms,
            });
            if fed.ready && !self.state.is_cancelled() {
                if let Some(sig) = &self.live_signal {
                    sig.notify_ready();
                }
            }
            return Ok(());
        }

        let Some(chunker) = self.chunker.as_mut() else {
            return Err(Error::closed("dictation session is closed"));
        };
        let captured = chunker.capture(block)?;
        if captured.muted {
            self.muted = true;
            self.state.abort_worker();
            self.emitter.emit(DictationEvent::Muted);
            return Err(Error::muted("microphone appears muted (1 s of zeros)"));
        }
        let elapsed_ms = (chunker.pcm().len() as u64) * 1000 / (SAMPLE_RATE as u64);
        self.emitter.emit(DictationEvent::Level {
            level: captured.level,
            elapsed_ms,
        });
        if let Some(piece) = captured.piece {
            if !self.state.is_cancelled() {
                let audio = chunker.piece_audio(&piece)?;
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

        if let Some(live) = self.live.clone() {
            let fin = match live.finish(None) {
                Ok(f) => f,
                Err(err) => {
                    self.state.abort_worker();
                    self.shutdown_worker();
                    return Err(err);
                }
            };
            if let Some(sig) = &self.live_signal {
                sig.notify_finished();
            }
            let outcome = self.join_worker()?;
            self.emitter.clear_sender();

            if self.state.is_cancelled() {
                return Err(Error::cancelled("dictation session cancelled"));
            }
            if let Some(err) = outcome.error {
                return Err(err);
            }
            if fin.kind == FinishKind::Silent || outcome.text.is_empty() {
                return Err(Error::silent("no speech heard"));
            }

            let wait_after_stop_ms = stop_started.elapsed().as_secs_f64() * 1000.0;
            return Ok(DictationResult {
                text: outcome.text,
                language: outcome.language,
                audio_ms: u64::try_from(fin.audio_ms).unwrap_or(0),
                pieces: outcome.pieces,
                timings: outcome.timings,
                wait_after_stop_ms,
            });
        }

        let Some(chunker) = self.chunker.as_mut() else {
            self.state.abort_worker();
            self.shutdown_worker();
            return Err(Error::closed("dictation session is closed"));
        };
        let fin = match chunker.finish(self.strict) {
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
                let samples = match chunker.range_audio(fin.start, fin.end) {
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
                    let samples = match chunker.piece_audio(&tail) {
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
