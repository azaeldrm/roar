//! [`SharedEngine`], the cloneable engine handle, and the backend trait sessions transcribe through.

use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::engine::{Engine, RoarOptions, Route, TranscribeOptions, TranscribeResult};
use crate::error::{Error, Result};
use crate::file::{transcribe_file, FileOptions};

/// Cloneable, thread-safe wrapper around an [`Engine`] for reuse across [`DictationSession`]s.
///
/// Serializes transcription jobs through an internal mutex while allowing [`SharedEngine::cancel`],
/// [`SharedEngine::yield_hardware`], [`SharedEngine::resume_hardware`], and [`SharedEngine::route`]
/// to run from any thread without waiting for an active transcription.
#[derive(Clone)]
pub struct SharedEngine {
    engine: Arc<Engine>,
    job_lock: Arc<Mutex<()>>,
    route: Route,
}

impl SharedEngine {
    /// Wraps an already loaded [`Engine`].
    pub fn new(engine: Engine) -> Self {
        let route = engine.route();
        Self {
            engine: Arc::new(engine),
            job_lock: Arc::new(Mutex::new(())),
            route,
        }
    }

    /// Loads an [`Engine`] from `options` and wraps it in a `SharedEngine`.
    pub fn load(options: &RoarOptions) -> Result<Self> {
        Engine::load(options).map(Self::new)
    }

    /// Runs a closure with exclusive job access to the underlying [`Engine`].
    pub fn with_engine<R>(&self, f: impl FnOnce(&Engine) -> R) -> R {
        let _guard = self.job_lock.lock().unwrap_or_else(|e| e.into_inner());
        f(&self.engine)
    }

    /// Returns the compute route cached when this `SharedEngine` was created.
    pub fn route(&self) -> Route {
        self.engine.route()
    }

    /// Returns the cached initial route without locking.
    pub fn cached_route(&self) -> Route {
        self.route
    }

    /// Returns `true` if [`SharedEngine::close`] has been called.
    pub fn is_closed(&self) -> bool {
        self.engine.is_closed()
    }

    /// Cancels `job` (or the current job when `job == 0`) without acquiring the job mutex.
    pub fn cancel(&self, job: i64) {
        self.engine.cancel(job);
    }

    /// Requests that the underlying engine yield hardware.
    pub fn yield_hardware(&self, timeout_ms: i32) -> Result<bool> {
        self.engine.yield_hardware(timeout_ms)
    }

    /// Resumes hardware use after [`SharedEngine::yield_hardware`].
    pub fn resume_hardware(&self) -> Result<()> {
        self.engine.resume_hardware()
    }

    /// Explicitly frees the underlying native engine. Calling `close` multiple times is safe.
    pub fn close(&self) {
        self.engine.close();
    }

    /// Transcribes audio of any length on the shared engine.
    pub fn transcribe(
        &self,
        samples: &[f32],
        options: &TranscribeOptions,
    ) -> Result<TranscribeResult> {
        self.with_engine(|e| e.transcribe(samples, options, None))
    }

    /// Reads a 16 kHz mono WAV file from `path` and transcribes it on the shared engine.
    pub fn transcribe_file(
        &self,
        path: impl AsRef<Path>,
        options: &FileOptions,
    ) -> Result<TranscribeResult> {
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
        f.debug_struct("SharedEngine")
            .field("route", &self.route)
            .field("closed", &self.is_closed())
            .finish()
    }
}

/// Internal abstraction allowing deterministic unit/concurrency tests without loading a GGUF.
pub(crate) trait PieceBackend: Send + Sync + 'static {
    fn encodes_on_cpu(&self) -> bool;
    fn route(&self) -> Route {
        if self.encodes_on_cpu() {
            Route::Cpu
        } else {
            Route::Gpu
        }
    }
    fn cancel(&self, job: i64);
    fn transcribe(
        &self,
        samples: &[f32],
        options: &TranscribeOptions,
        stop: &AtomicBool,
    ) -> Result<TranscribeResult>;
}

impl PieceBackend for SharedEngine {
    fn encodes_on_cpu(&self) -> bool {
        self.route == Route::Cpu
    }

    fn route(&self) -> Route {
        self.engine.route()
    }

    fn cancel(&self, job: i64) {
        self.engine.cancel(job);
    }

    fn transcribe(
        &self,
        samples: &[f32],
        options: &TranscribeOptions,
        stop: &AtomicBool,
    ) -> Result<TranscribeResult> {
        self.with_engine(|e| {
            if stop.load(Ordering::SeqCst) {
                return Err(Error::cancelled("dictation session cancelled"));
            }
            e.transcribe(samples, options, None)
        })
    }
}
