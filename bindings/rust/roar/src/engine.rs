use core::ffi::{c_char, CStr};
use core::mem::{size_of, MaybeUninit};
use core::ptr::{self, NonNull};
use std::fmt;
use std::path::{Path, PathBuf};

use crate::cancel::Canceller;
use crate::check_abi;
use crate::error::{opt_cstr_to_string, path_to_cstring, to_cstring, Error, Result};

/// Compute backend used by Roar's encoder or decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Backend {
    /// CPU execution.
    Cpu,
    /// First hardware GPU backend found.
    Gpu,
    /// Qualcomm Hexagon NPU (zero-SDK HTP backend).
    Hexagon,
    /// Deprecated: OpenCL was removed from Roar.
    ///
    /// Retained for C ABI compatibility (`ROAR_BACKEND_OPENCL = 3`). Loading an engine
    /// with `Backend::OpenCl` fails with [`ErrorKind::Backend`](crate::ErrorKind::Backend);
    /// use [`Backend::Vulkan`] instead.
    OpenCl,
    /// Vulkan GPU backend.
    Vulkan,
    /// Automatic selection (Hexagon + GPU decoder, Hexagon + CPU decoder, GPU, then CPU).
    Auto,
    /// An unrecognized backend discriminator returned by a newer native library.
    Unknown(i32),
}

impl Backend {
    /// Converts a raw `roar_backend` integer into a [`Backend`], preserving unknown values safely.
    pub fn from_raw(raw: roar_sys::roar_backend) -> Self {
        match raw {
            roar_sys::ROAR_BACKEND_CPU => Self::Cpu,
            roar_sys::ROAR_BACKEND_GPU => Self::Gpu,
            roar_sys::ROAR_BACKEND_HEXAGON => Self::Hexagon,
            roar_sys::ROAR_BACKEND_OPENCL => Self::OpenCl,
            roar_sys::ROAR_BACKEND_VULKAN => Self::Vulkan,
            roar_sys::ROAR_BACKEND_AUTO => Self::Auto,
            other => Self::Unknown(other),
        }
    }

    /// Converts this [`Backend`] back to its raw `roar_backend` integer.
    pub fn to_raw(self) -> roar_sys::roar_backend {
        match self {
            Self::Cpu => roar_sys::ROAR_BACKEND_CPU,
            Self::Gpu => roar_sys::ROAR_BACKEND_GPU,
            Self::Hexagon => roar_sys::ROAR_BACKEND_HEXAGON,
            Self::OpenCl => roar_sys::ROAR_BACKEND_OPENCL,
            Self::Vulkan => roar_sys::ROAR_BACKEND_VULKAN,
            Self::Auto => roar_sys::ROAR_BACKEND_AUTO,
            Self::Unknown(v) => v,
        }
    }
}

/// Builder for [`Engine::load`].
#[derive(Debug, Clone)]
pub struct EngineOptions {
    model_path: PathBuf,
    backend: Backend,
    threads: i32,
    decoder_backend: Backend,
    dsp_lib_dir: Option<PathBuf>,
    pipeline_cache_dir: Option<PathBuf>,
    low_priority: bool,
}

impl EngineOptions {
    /// Creates engine options targeting the GGUF model at `model_path`.
    ///
    /// Defaults to [`Backend::Cpu`], `4` threads, and [`Backend::Cpu`] decoder backend.
    pub fn new(model_path: impl AsRef<Path>) -> Self {
        Self {
            model_path: model_path.as_ref().to_path_buf(),
            backend: Backend::Cpu,
            threads: 4,
            decoder_backend: Backend::Cpu,
            dsp_lib_dir: None,
            pipeline_cache_dir: None,
            low_priority: false,
        }
    }

    /// Sets the requested compute backend.
    pub fn backend(mut self, backend: Backend) -> Self {
        self.backend = backend;
        self
    }

    /// Sets the CPU thread count (clamped to `1..=8` by the native engine; `0` is raised to `1`).
    pub fn threads(mut self, threads: i32) -> Self {
        self.threads = threads;
        self
    }

    /// Sets the decoder backend used when [`Backend::Hexagon`] is selected.
    pub fn decoder_backend(mut self, decoder_backend: Backend) -> Self {
        self.decoder_backend = decoder_backend;
        self
    }

    /// Sets the directory holding `libroar_dsp_skel_v*.so` for Hexagon execution.
    pub fn dsp_lib_dir(mut self, dir: impl AsRef<Path>) -> Self {
        self.dsp_lib_dir = Some(dir.as_ref().to_path_buf());
        self
    }

    /// Sets the directory for the Vulkan pipeline cache (applies on first Vulkan load in process).
    pub fn pipeline_cache_dir(mut self, dir: impl AsRef<Path>) -> Self {
        self.pipeline_cache_dir = Some(dir.as_ref().to_path_buf());
        self
    }

    /// Requests low Vulkan GPU queue priority (applies on first Vulkan load in process).
    pub fn low_priority(mut self, low_priority: bool) -> Self {
        self.low_priority = low_priority;
        self
    }

    /// Loads an [`Engine`] using these options.
    pub fn load(&self) -> Result<Engine> {
        Engine::load(self)
    }
}

/// Per-call options for [`Engine::transcribe`] and [`Engine::transcribe_long`].
#[derive(Debug, Clone, Default)]
pub struct RunOptions {
    hints: Option<String>,
    language: Option<String>,
    canceller: Option<Canceller>,
    job: i64,
}

impl RunOptions {
    /// Creates default run options (no hints, auto-detect language, no canceller).
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets `", "`-separated hints (most important last).
    pub fn hints(mut self, hints: impl Into<String>) -> Self {
        self.hints = Some(hints.into());
        self
    }

    /// Sets a short language code (for example `"en"`), bypassing language detection.
    ///
    /// When the model uses this language, [`Transcript::language`] returns it (otherwise `None`).
    pub fn language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }

    /// Attaches a [`Canceller`] and non-zero `job` identifier to this transcription run.
    pub fn canceller(mut self, canceller: &Canceller, job: i64) -> Self {
        self.canceller = Some(canceller.clone());
        self.job = job;
        self
    }

    #[cfg(test)]
    pub(crate) fn hints_ref(&self) -> Option<&str> {
        self.hints.as_deref()
    }

    #[cfg(test)]
    pub(crate) fn language_ref(&self) -> Option<&str> {
        self.language.as_deref()
    }
}

/// Timing breakdown in milliseconds for a transcription run.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Timings {
    /// Log-mel spectrogram computation time in milliseconds.
    pub mel_ms: f64,
    /// Encoder execution time in milliseconds.
    pub encode_ms: f64,
    /// Decoder execution time in milliseconds.
    pub decode_ms: f64,
    /// End-to-end wall-clock time in milliseconds.
    pub total_ms: f64,
}

impl Timings {
    fn from_raw(raw: roar_sys::roar_timings) -> Self {
        Self {
            mel_ms: raw.mel_ms,
            encode_ms: raw.encode_ms,
            decode_ms: raw.decode_ms,
            total_ms: raw.total_ms,
        }
    }
}

/// Output of a successful transcription call.
///
/// To avoid accidentally leaking spoken words into logs, [`fmt::Debug`] intentionally omits
/// `text` and reports only `text_len`.
#[derive(Clone, PartialEq)]
pub struct Transcript {
    /// Recognized UTF-8 text.
    pub text: String,
    /// Language code detected by the model, or the language passed via [`RunOptions::language`]
    /// when the model used it; `None` when neither applies.
    pub language: Option<String>,
    /// Stage timings in milliseconds.
    pub timings: Timings,
    /// Engine diagnostic status string (for example `"ok"`).
    pub detail: Option<String>,
}

impl fmt::Debug for Transcript {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Transcript")
            .field("text_len", &self.text.len())
            .field("language", &self.language)
            .field("timings", &self.timings)
            .field("detail", &self.detail)
            .finish()
    }
}

struct ResultGuard {
    ptr: *mut roar_sys::roar_result,
}

impl ResultGuard {
    fn new(ptr: *mut roar_sys::roar_result) -> Self {
        Self { ptr }
    }

    fn detail(&self) -> Option<String> {
        if self.ptr.is_null() {
            return None;
        }
        // SAFETY: `self.ptr` is a valid `roar_result`; `roar_result_detail` returns a
        // NUL-terminated string valid for the lifetime of `self.ptr` (or NULL).
        unsafe { opt_cstr_to_string(roar_sys::roar_result_detail(self.ptr)) }
    }

    fn into_transcript(self) -> Result<Transcript> {
        if self.ptr.is_null() {
            return Err(Error::failed(
                "transcription succeeded but returned null result",
            ));
        }
        // SAFETY: `self.ptr` is non-null and kept alive until `self` drops at the end of this function.
        unsafe {
            let text_ptr = roar_sys::roar_result_text(self.ptr);
            if text_ptr.is_null() {
                return Err(Error::failed("transcription returned no text"));
            }
            let text = CStr::from_ptr(text_ptr).to_string_lossy().into_owned();
            let language = opt_cstr_to_string(roar_sys::roar_result_language(self.ptr));
            let detail = opt_cstr_to_string(roar_sys::roar_result_detail(self.ptr));
            let timings = Timings::from_raw(roar_sys::roar_result_timings(self.ptr));
            Ok(Transcript {
                text,
                language,
                timings,
                detail,
            })
        }
    }
}

impl Drop for ResultGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `roar_transcribe` / `roar_transcribe_long`
            // and is freed exactly once here (including on error paths).
            unsafe { roar_sys::roar_result_free(self.ptr) };
        }
    }
}

/// Loaded speech-to-text engine.
///
/// # Threading
///
/// `Engine` is [`Send`] (it may be moved between threads), but it is **not** [`Sync`]:
/// only one transcription may run at a time, enforced statically by `&mut self` on
/// [`Engine::transcribe`] and [`Engine::transcribe_long`].
///
/// Moving an `Engine` to another thread compiles (`Send`):
///
/// ```
/// fn assert_send<T: Send>() {}
/// assert_send::<roar::Engine>();
/// ```
///
/// Sharing an `Engine` across threads does not compile (`!Sync`):
///
/// ```compile_fail,E0277
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<roar::Engine>();
/// ```
pub struct Engine {
    ptr: Option<NonNull<roar_sys::roar_engine>>,
}

// SAFETY: `roar_engine` has no thread-local affinity and may safely move across threads
// as long as only one call runs at a time. `Engine` does not implement `Sync`, and all
// inference / teardown operations take `&mut self`, preventing concurrent use.
unsafe impl Send for Engine {}

impl fmt::Debug for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Engine")
            .field("closed", &self.ptr.is_none())
            .field("backend", &self.backend())
            .field("decoder_backend", &self.decoder_backend())
            .finish()
    }
}

impl Engine {
    /// Loads a model using the given [`EngineOptions`].
    pub fn load(options: &EngineOptions) -> Result<Self> {
        check_abi()?;

        let c_model_path = path_to_cstring(&options.model_path)?;
        let c_dsp_dir = options
            .dsp_lib_dir
            .as_deref()
            .map(path_to_cstring)
            .transpose()?;
        let c_cache_dir = options
            .pipeline_cache_dir
            .as_deref()
            .map(path_to_cstring)
            .transpose()?;

        let mut raw_params = MaybeUninit::<roar_sys::roar_engine_params>::uninit();
        // SAFETY: `roar_engine_params_init_sized` initializes the full `roar_engine_params`
        // struct and sets `struct_size` to `size_of::<roar_engine_params>()`.
        let mut raw_params = unsafe {
            roar_sys::roar_engine_params_init_sized(
                raw_params.as_mut_ptr(),
                size_of::<roar_sys::roar_engine_params>(),
            );
            raw_params.assume_init()
        };

        raw_params.model_path = c_model_path.as_ptr();
        raw_params.backend = options.backend.to_raw();
        raw_params.threads = options.threads;
        raw_params.decoder_backend = options.decoder_backend.to_raw();
        raw_params.dsp_lib_dir = c_dsp_dir.as_ref().map_or(ptr::null(), |c| c.as_ptr());
        raw_params.pipeline_cache_dir = c_cache_dir.as_ref().map_or(ptr::null(), |c| c.as_ptr());
        raw_params.low_priority = i32::from(options.low_priority);

        let mut engine_ptr: *mut roar_sys::roar_engine = ptr::null_mut();
        let mut detail_ptr: *const c_char = ptr::null();

        // SAFETY: All string pointers in `raw_params` live for the duration of `roar_engine_load`,
        // and `raw_params` was initialized via `roar_engine_params_init_sized`.
        let status =
            unsafe { roar_sys::roar_engine_load(&raw_params, &mut engine_ptr, &mut detail_ptr) };
        if status != roar_sys::ROAR_OK {
            // SAFETY: On failure `detail_ptr` is either NULL or a static NUL-terminated string.
            let detail = unsafe { opt_cstr_to_string(detail_ptr) };
            return Err(Error::from_status(status, detail));
        }

        let ptr = NonNull::new(engine_ptr)
            .ok_or_else(|| Error::failed("roar_engine_load succeeded but returned null"))?;
        Ok(Self { ptr: Some(ptr) })
    }

    /// Returns the compute backend actually loaded for the encoder.
    pub fn backend(&self) -> Backend {
        let ptr = self.ptr.map_or(ptr::null(), |p| p.as_ptr().cast_const());
        // SAFETY: `roar_engine_backend` accepts a valid engine pointer or NULL (returning CPU).
        Backend::from_raw(unsafe { roar_sys::roar_engine_backend(ptr) })
    }

    /// Returns the compute backend actually loaded for the decoder.
    pub fn decoder_backend(&self) -> Backend {
        let ptr = self.ptr.map_or(ptr::null(), |p| p.as_ptr().cast_const());
        // SAFETY: `roar_engine_decoder_backend` accepts a valid engine pointer or NULL (returning CPU).
        Backend::from_raw(unsafe { roar_sys::roar_engine_decoder_backend(ptr) })
    }

    /// Returns `true` if [`Engine::close`] has already been called.
    pub fn is_closed(&self) -> bool {
        self.ptr.is_none()
    }

    pub(crate) fn raw_ptr(&self) -> Result<*mut roar_sys::roar_engine> {
        self.ptr
            .map(NonNull::as_ptr)
            .ok_or_else(|| Error::closed("engine is closed"))
    }

    /// Explicitly frees the native engine. Calling `close` multiple times is a safe no-op.
    pub fn close(&mut self) {
        if let Some(ptr) = self.ptr.take() {
            // SAFETY: `ptr` was returned by `roar_engine_load` and is freed at most once.
            unsafe { roar_sys::roar_engine_free(ptr.as_ptr()) };
        }
    }

    /// Transcribes one audio piece (16 kHz mono `f32`, up to 30 seconds / [`MAX_PIECE_SAMPLES`](crate::MAX_PIECE_SAMPLES)).
    ///
    /// # Long audio warning
    ///
    /// Passing more than 30 seconds of audio to `transcribe` succeeds with `Ok` but silently
    /// drops speech past the 30-second window. Use [`Engine::transcribe_long`],
    /// [`transcribe_file`](crate::transcribe_file), or [`DictationSession`](crate::DictationSession)
    /// for recordings longer than 30 seconds.
    pub fn transcribe(&mut self, samples: &[f32], options: &RunOptions) -> Result<Transcript> {
        let ptr = self
            .ptr
            .map(NonNull::as_ptr)
            .ok_or_else(|| Error::closed("engine is closed"))?;

        let prepared = PreparedRunParams::new(options)?;

        let mut res_ptr: *mut roar_sys::roar_result = ptr::null_mut();
        // SAFETY: `ptr` is valid and exclusively borrowed via `&mut self`; `samples`, `prepared`
        // (which owns the C strings), and `options.canceller` all outlive the C call.
        let status = unsafe {
            roar_sys::roar_transcribe(
                ptr,
                samples.as_ptr(),
                samples.len(),
                &prepared.raw,
                &mut res_ptr,
            )
        };
        let guard = ResultGuard::new(res_ptr);
        if status != roar_sys::ROAR_OK {
            let detail = guard.detail();
            return Err(Error::from_status(status, detail));
        }
        guard.into_transcript()
    }

    /// Transcribes a recording of any length by splitting, carrying the detected language from
    /// the first piece to later pieces, and merging piece texts.
    ///
    /// `strict` enables stricter speech detection requiring a sustained stretch of voiced audio
    /// before treating a span as speech, preventing models that hallucinate on silence from
    /// emitting phantom words. Match the model's [`ModelInfo::strict`](crate::ModelInfo::strict)
    /// catalog flag (`false` for Whisper and Parakeet, `true` for Cohere models).
    pub fn transcribe_long(
        &mut self,
        samples: &[f32],
        strict: bool,
        options: &RunOptions,
    ) -> Result<Transcript> {
        let ptr = self
            .ptr
            .map(NonNull::as_ptr)
            .ok_or_else(|| Error::closed("engine is closed"))?;

        let prepared = PreparedRunParams::new(options)?;

        let mut res_ptr: *mut roar_sys::roar_result = ptr::null_mut();
        // SAFETY: `ptr` is valid and exclusively borrowed via `&mut self`; `samples`, `prepared`
        // (which owns the C strings), and `options.canceller` all outlive the C call.
        let status = unsafe {
            roar_sys::roar_transcribe_long(
                ptr,
                samples.as_ptr(),
                samples.len(),
                i32::from(strict),
                &prepared.raw,
                &mut res_ptr,
            )
        };
        let guard = ResultGuard::new(res_ptr);
        if status != roar_sys::ROAR_OK {
            let detail = guard.detail();
            return Err(Error::from_status(status, detail));
        }
        guard.into_transcript()
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.close();
    }
}

struct PreparedRunParams {
    _hints: Option<std::ffi::CString>,
    _language: Option<std::ffi::CString>,
    raw: roar_sys::roar_run_params,
}

impl PreparedRunParams {
    fn new(options: &RunOptions) -> Result<Self> {
        if options.canceller.is_some() && options.job == 0 {
            return Err(Error::invalid_arg(
                "RunOptions with a canceller requires a non-zero job id",
            ));
        }
        let c_hints = options.hints.as_deref().map(to_cstring).transpose()?;
        let c_lang = options.language.as_deref().map(to_cstring).transpose()?;

        let mut raw = MaybeUninit::<roar_sys::roar_run_params>::uninit();
        // SAFETY: `roar_run_params_init` initializes all fields and sets `struct_size`.
        let mut raw = unsafe {
            roar_sys::roar_run_params_init(raw.as_mut_ptr());
            raw.assume_init()
        };
        raw.hints = c_hints.as_ref().map_or(ptr::null(), |c| c.as_ptr());
        raw.language = c_lang.as_ref().map_or(ptr::null(), |c| c.as_ptr());
        raw.canceller = options
            .canceller
            .as_ref()
            .map_or(ptr::null_mut(), Canceller::as_raw);
        raw.job = options.job;

        Ok(Self {
            _hints: c_hints,
            _language: c_lang,
            raw,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ErrorKind;

    #[test]
    fn run_options_rejects_canceller_with_zero_job() {
        let canceller = Canceller::new().expect("create canceller");
        let err = match PreparedRunParams::new(&RunOptions::new().canceller(&canceller, 0)) {
            Ok(_) => panic!("expected InvalidArg when canceller is paired with job == 0"),
            Err(err) => err,
        };
        assert_eq!(err.kind(), ErrorKind::InvalidArg);

        assert!(PreparedRunParams::new(&RunOptions::new().canceller(&canceller, 1)).is_ok());
        assert!(PreparedRunParams::new(&RunOptions::new()).is_ok());
    }
}
