//! [`SharedEngine`], the cloneable engine handle, and the backend trait sessions transcribe through.

use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use crate::engine::{Backend, Engine, EngineOptions, RunOptions, Transcript};
use crate::error::{Error, Result};
use crate::file::{transcribe_file, FileOptions};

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
    fn backend(&self) -> Backend {
        if self.encodes_on_cpu() {
            Backend::Cpu
        } else {
            Backend::Vulkan
        }
    }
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

    fn backend(&self) -> Backend {
        self.backend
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
