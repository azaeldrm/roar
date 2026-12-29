use core::ffi::CStr;
use core::mem::{size_of, MaybeUninit};
use core::ptr::{self, NonNull};
use std::fmt;
use std::sync::Mutex;

use crate::cancel::Canceller;
use crate::check_abi;
use crate::chunker::{Finish, FinishKind, Piece};
use crate::engine::{Backend, Engine};
use crate::error::{opt_cstr_to_string, to_cstring, Error, Result};

/// Builder for custom [`Live`] parameters.
///
/// Unspecified fields inherit the native library's defaults from `roar_live_params_init_sized`.
#[derive(Clone, Default)]
pub struct LiveOptions {
    first_ms: Option<i32>,
    interval_ms: Option<i32>,
    min_ms: Option<i32>,
    max_ms: Option<i32>,
    pause_ms: Option<i32>,
    strict: Option<bool>,
    hints: Option<String>,
    language: Option<String>,
}

impl fmt::Debug for LiveOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LiveOptions")
            .field("first_ms", &self.first_ms)
            .field("interval_ms", &self.interval_ms)
            .field("min_ms", &self.min_ms)
            .field("max_ms", &self.max_ms)
            .field("pause_ms", &self.pause_ms)
            .field("strict", &self.strict)
            .field("has_hints", &self.hints.is_some())
            .field("language", &self.language)
            .finish()
    }
}

impl LiveOptions {
    /// Creates an empty builder that uses Roar's default live parameters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the speech duration in ms needed before a phrase's first guess (default `800`).
    pub fn first_ms(mut self, first_ms: i32) -> Self {
        self.first_ms = Some(first_ms);
        self
    }

    /// Sets the minimum ms between guesses (`0` paces by the processor that ran last).
    pub fn interval_ms(mut self, interval_ms: i32) -> Self {
        self.interval_ms = Some(interval_ms);
        self
    }

    /// Sets the shortest phrase locked at a pause in ms (default `2000`).
    pub fn min_ms(mut self, min_ms: i32) -> Self {
        self.min_ms = Some(min_ms);
        self
    }

    /// Sets the longest phrase in ms (default `20000`, at most `30000`).
    pub fn max_ms(mut self, max_ms: i32) -> Self {
        self.max_ms = Some(max_ms);
        self
    }

    /// Sets the pause duration in ms that locks a phrase (default `700`).
    pub fn pause_ms(mut self, pause_ms: i32) -> Self {
        self.pause_ms = Some(pause_ms);
        self
    }

    /// Sets stricter speech detection matching [`ModelInfo::strict`](crate::ModelInfo::strict).
    pub fn strict(mut self, strict: bool) -> Self {
        self.strict = Some(strict);
        self
    }

    /// Sets `", "`-separated hints (most important last). Copied by [`Live::with_options`].
    pub fn hints(mut self, hints: impl Into<String>) -> Self {
        self.hints = Some(hints.into());
        self
    }

    /// Sets an explicit short language code (for example `"en"`). Copied by [`Live::with_options`].
    pub fn language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }
}

/// Outcome of [`Live::feed_pcm`] or [`Live::feed_float`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiveFed {
    /// Normalized display level in `0.0..=1.0` (`-60 dBFS` to `0 dBFS`).
    pub level: f32,
    /// `true` when a full second of exact zeros was seen from the start.
    pub muted: bool,
    /// `true` when there is work for the worker to run.
    pub ready: bool,
}

impl LiveFed {
    fn from_raw(raw: roar_sys::roar_live_fed) -> Self {
        Self {
            level: raw.level,
            muted: raw.muted != 0,
            ready: raw.ready != 0,
        }
    }
}

/// State returned by [`Live::step`] or [`Live::text`].
///
/// `committed + partial`, joined directly with no separator, is the text so far.
/// `partial` brings its own leading space when one belongs there (it may also start
/// with `". "`). `committed` only ever grows; `partial` is a guess that may change,
/// shrink, or become empty.
///
/// [`fmt::Debug`] omits spoken text and reports only `committed_len` and `partial_len`.
#[derive(Clone, PartialEq, Eq)]
pub struct LiveUpdate {
    /// Confirmed text that will not change during this dictation.
    pub committed: String,
    /// Current unconfirmed guess for the phrase in progress.
    pub partial: String,
    /// Carried language code, if any.
    pub language: Option<String>,
    /// `true` if `committed` or `partial` changed since the previous update.
    pub changed: bool,
    /// `true` if [`Live::step`] transcribed something (call again).
    pub ran: bool,
    /// `true` when finished: `committed` is the final text and `partial` is empty.
    pub done: bool,
}

impl fmt::Debug for LiveUpdate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LiveUpdate")
            .field("committed_len", &self.committed.len())
            .field("partial_len", &self.partial.len())
            .field("language", &self.language)
            .field("changed", &self.changed)
            .field("ran", &self.ran)
            .field("done", &self.done)
            .finish()
    }
}

impl LiveUpdate {
    fn from_raw(raw: &roar_sys::roar_live_update) -> Self {
        // SAFETY: `roar_live_step` and `roar_live_text` populate valid NUL-terminated
        // UTF-8 pointers (or NULL for `language`) that remain valid until the worker's
        // next call on this `roar_live`, while we hold `worker_mu`.
        unsafe {
            let committed = if raw.committed.is_null() {
                String::new()
            } else {
                CStr::from_ptr(raw.committed).to_string_lossy().into_owned()
            };
            let partial = if raw.partial.is_null() {
                String::new()
            } else {
                CStr::from_ptr(raw.partial).to_string_lossy().into_owned()
            };
            let language = opt_cstr_to_string(raw.language);
            Self {
                committed,
                partial,
                language,
                changed: raw.changed != 0,
                ran: raw.ran != 0,
                done: raw.done != 0,
            }
        }
    }
}

/// Pending job returned by [`Live::next`].
///
/// [`fmt::Debug`] omits `hints` and reports only `has_hints`.
#[derive(Clone, PartialEq, Eq)]
pub struct LiveJob {
    /// `false` for a guess (whose failure may be skipped), `true` for a final phrase.
    pub final_phrase: bool,
    /// Start sample index since the beginning of the recording.
    pub start: usize,
    /// End sample index since the beginning of the recording.
    pub end: usize,
    /// Number of `f32` samples written by [`Live::audio_into`] (including padding).
    pub samples: usize,
    /// Hints to pass to the engine, if any.
    pub hints: Option<String>,
    /// Language to pass to the engine, if any.
    pub language: Option<String>,
}

impl fmt::Debug for LiveJob {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LiveJob")
            .field("final_phrase", &self.final_phrase)
            .field("start", &self.start)
            .field("end", &self.end)
            .field("samples", &self.samples)
            .field("has_hints", &self.hints.is_some())
            .field("language", &self.language)
            .finish()
    }
}

/// Safe wrapper over `roar_live` for incremental speech-to-text while speaking.
///
/// One thread may call [`Live::feed_pcm`], [`Live::feed_float`], and [`Live::finish`]
/// while another calls [`Live::step`], [`Live::next`], [`Live::audio`],
/// [`Live::audio_into`], [`Live::accept`], and [`Live::text`]. Two separate mutexes
/// enforce this rule so feeding never waits for a transcription.
///
/// Calling [`Live::close`] (or dropping the handle) requires unique ownership (`&mut self`),
/// ensuring neither thread is using the native handle when `roar_live_free` runs.
pub struct Live {
    ptr: Option<NonNull<roar_sys::roar_live>>,
    feed_mu: Mutex<()>,
    worker_mu: Mutex<()>,
}

// SAFETY: `roar.h` explicitly allows one thread to call `roar_live_feed` / `roar_live_finish`
// while another calls the worker functions (`step`, `next`, `audio`, `accept`, `text`).
// `feed_mu` serializes all feeding/finish calls and `worker_mu` serializes all worker calls,
// while `close(&mut self)` / `Drop` require exclusive access.
unsafe impl Send for Live {}
unsafe impl Sync for Live {}

impl fmt::Debug for Live {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Live")
            .field("closed", &self.ptr.is_none())
            .finish()
    }
}

impl Live {
    /// Creates a new live transcription handle with Roar's default parameters.
    pub fn new() -> Result<Self> {
        check_abi()?;
        // SAFETY: Passing NULL requests the library's default parameters.
        let raw = unsafe { roar_sys::roar_live_create(ptr::null()) };
        let ptr = NonNull::new(raw).ok_or_else(|| Error::oom("roar_live_create failed"))?;
        Ok(Self {
            ptr: Some(ptr),
            feed_mu: Mutex::new(()),
            worker_mu: Mutex::new(()),
        })
    }

    /// Creates a new live transcription handle with custom [`LiveOptions`].
    pub fn with_options(options: &LiveOptions) -> Result<Self> {
        check_abi()?;
        let c_hints = options.hints.as_deref().map(to_cstring).transpose()?;
        let c_lang = options.language.as_deref().map(to_cstring).transpose()?;

        let mut params = MaybeUninit::<roar_sys::roar_live_params>::uninit();
        // SAFETY: `roar_live_params_init_sized` initializes every field of `roar_live_params`.
        let mut params = unsafe {
            roar_sys::roar_live_params_init_sized(
                params.as_mut_ptr(),
                size_of::<roar_sys::roar_live_params>(),
            );
            params.assume_init()
        };
        if let Some(v) = options.first_ms {
            params.first_ms = v;
        }
        if let Some(v) = options.interval_ms {
            params.interval_ms = v;
        }
        if let Some(v) = options.min_ms {
            params.min_ms = v;
        }
        if let Some(v) = options.max_ms {
            params.max_ms = v;
        }
        if let Some(v) = options.pause_ms {
            params.pause_ms = v;
        }
        if let Some(v) = options.strict {
            params.strict = i32::from(v);
        }
        params.hints = c_hints.as_ref().map_or(ptr::null(), |c| c.as_ptr());
        params.language = c_lang.as_ref().map_or(ptr::null(), |c| c.as_ptr());

        // SAFETY: `params` is initialized and any CString pointers outlive `roar_live_create`.
        let raw = unsafe { roar_sys::roar_live_create(&params) };
        let ptr = NonNull::new(raw)
            .ok_or_else(|| Error::invalid_arg("invalid live parameters or allocation failed"))?;
        Ok(Self {
            ptr: Some(ptr),
            feed_mu: Mutex::new(()),
            worker_mu: Mutex::new(()),
        })
    }

    /// Returns `true` if [`Live::close`] has already been called.
    pub fn is_closed(&self) -> bool {
        self.ptr.is_none()
    }

    /// Releases the native handle. Calling `close` more than once is safe.
    pub fn close(&mut self) {
        if let Some(ptr) = self.ptr.take() {
            // SAFETY: `ptr` was allocated by `roar_live_create`, and `&mut self`
            // guarantees no feeding or worker call is active.
            unsafe { roar_sys::roar_live_free(ptr.as_ptr()) };
        }
    }

    fn raw_ptr(&self) -> Result<*mut roar_sys::roar_live> {
        self.ptr
            .map(NonNull::as_ptr)
            .ok_or_else(|| Error::closed("live handle is closed"))
    }

    /// Appends 16 kHz mono `i16` PCM samples of any length. Never waits for a transcription.
    pub fn feed_pcm(&self, samples: &[i16]) -> Result<LiveFed> {
        let _guard = self.feed_mu.lock().unwrap_or_else(|e| e.into_inner());
        let ptr = self.raw_ptr()?;
        let mut raw_fed = MaybeUninit::<roar_sys::roar_live_fed>::uninit();
        // SAFETY: `roar_live_fed_init` initializes `raw_fed` and sets `struct_size`.
        let mut raw_fed = unsafe {
            roar_sys::roar_live_fed_init(raw_fed.as_mut_ptr());
            raw_fed.assume_init()
        };
        let data = if samples.is_empty() {
            ptr::null()
        } else {
            samples.as_ptr()
        };
        // SAFETY: `ptr` is valid, `feed_mu` serializes feeding, and `data` has `samples.len()` items.
        let status = unsafe { roar_sys::roar_live_feed(ptr, data, samples.len(), &mut raw_fed) };
        if status != roar_sys::ROAR_OK {
            return Err(Error::from_status(status, None));
        }
        Ok(LiveFed::from_raw(raw_fed))
    }

    /// Appends 16 kHz mono `f32` PCM samples of any length. Never waits for a transcription.
    pub fn feed_float(&self, samples: &[f32]) -> Result<LiveFed> {
        let _guard = self.feed_mu.lock().unwrap_or_else(|e| e.into_inner());
        let ptr = self.raw_ptr()?;
        let mut raw_fed = MaybeUninit::<roar_sys::roar_live_fed>::uninit();
        // SAFETY: `roar_live_fed_init` initializes `raw_fed` and sets `struct_size`.
        let mut raw_fed = unsafe {
            roar_sys::roar_live_fed_init(raw_fed.as_mut_ptr());
            raw_fed.assume_init()
        };
        let data = if samples.is_empty() {
            ptr::null()
        } else {
            samples.as_ptr()
        };
        // SAFETY: `ptr` is valid, `feed_mu` serializes feeding, and `data` has `samples.len()` items.
        let status =
            unsafe { roar_sys::roar_live_feed_float(ptr, data, samples.len(), &mut raw_fed) };
        if status != roar_sys::ROAR_OK {
            return Err(Error::from_status(status, None));
        }
        Ok(LiveFed::from_raw(raw_fed))
    }

    /// Marks the end of input audio. If `hints` is `Some`, it replaces earlier hints for what
    /// remains; `None` keeps them. Keep stepping until `update.done` is `true`, even when
    /// `kind` is [`FinishKind::Silent`]. `start`, `end`, and `tail` are unused for `Live`.
    pub fn finish(&self, hints: Option<&str>) -> Result<Finish> {
        let _guard = self.feed_mu.lock().unwrap_or_else(|e| e.into_inner());
        let ptr = self.raw_ptr()?;
        let c_hints = hints.map(to_cstring).transpose()?;
        let hints_ptr = c_hints.as_ref().map_or(ptr::null(), |c| c.as_ptr());

        let mut raw_finish = MaybeUninit::<roar_sys::roar_finish>::uninit();
        // SAFETY: `roar_finish_init` initializes `raw_finish` and sets `struct_size`.
        let mut raw_finish = unsafe {
            roar_sys::roar_finish_init(raw_finish.as_mut_ptr());
            raw_finish.assume_init()
        };
        // SAFETY: `ptr` is valid, `feed_mu` serializes finish, and `hints_ptr` outlives the call.
        let status = unsafe { roar_sys::roar_live_finish(ptr, hints_ptr, &mut raw_finish) };
        if status != roar_sys::ROAR_OK {
            return Err(Error::from_status(status, None));
        }
        Ok(Finish {
            kind: match raw_finish.kind {
                roar_sys::ROAR_FINISH_SILENT => FinishKind::Silent,
                roar_sys::ROAR_FINISH_SINGLE => FinishKind::Single,
                roar_sys::ROAR_FINISH_STREAMED => FinishKind::Streamed,
                other => FinishKind::Unknown(other),
            },
            start: usize::try_from(raw_finish.start).unwrap_or(0),
            end: usize::try_from(raw_finish.end).unwrap_or(0),
            tail: if raw_finish.has_tail != 0 {
                Some(Piece::from_raw(raw_finish.tail))
            } else {
                None
            },
            audio_ms: raw_finish.audio_ms,
        })
    }

    /// Transcribes the next due job on `engine`, if any, and returns the latest [`LiveUpdate`].
    ///
    /// A failed guess is skipped; a failed or cancelled final phrase returns its error while
    /// staying due. When `canceller` is `Some`, `job` must be non-zero.
    pub fn step(
        &self,
        engine: &mut Engine,
        canceller: Option<&Canceller>,
        job: i64,
    ) -> Result<LiveUpdate> {
        if canceller.is_some() && job == 0 {
            return Err(Error::invalid_arg(
                "Live::step with a canceller requires a non-zero job id",
            ));
        }
        let _guard = self.worker_mu.lock().unwrap_or_else(|e| e.into_inner());
        let ptr = self.raw_ptr()?;
        let eng_ptr = engine.raw_ptr()?;
        let canc_ptr = canceller.map_or(ptr::null_mut(), Canceller::as_raw);

        let mut raw_update = MaybeUninit::<roar_sys::roar_live_update>::uninit();
        // SAFETY: `roar_live_update_init` initializes `raw_update` and sets `struct_size`.
        let mut raw_update = unsafe {
            roar_sys::roar_live_update_init(raw_update.as_mut_ptr());
            raw_update.assume_init()
        };
        // SAFETY: `ptr` and `eng_ptr` are valid, `worker_mu` serializes worker calls,
        // `&mut Engine` guarantees exclusive engine access, and `canc_ptr` outlives the call.
        let status =
            unsafe { roar_sys::roar_live_step(ptr, eng_ptr, canc_ptr, job, &mut raw_update) };
        if status != roar_sys::ROAR_OK {
            return Err(Error::from_status(status, None));
        }
        Ok(LiveUpdate::from_raw(&raw_update))
    }

    /// Returns the next pending job, if any. A job not answered via [`Live::accept`] is dropped
    /// if it was a guess, and offered again if it was a final phrase.
    pub fn next(&self) -> Result<Option<LiveJob>> {
        let _guard = self.worker_mu.lock().unwrap_or_else(|e| e.into_inner());
        let ptr = self.raw_ptr()?;
        let mut raw_job = MaybeUninit::<roar_sys::roar_live_job>::uninit();
        // SAFETY: `roar_live_job_init` initializes `raw_job` and sets `struct_size`.
        let mut raw_job = unsafe {
            roar_sys::roar_live_job_init(raw_job.as_mut_ptr());
            raw_job.assume_init()
        };
        // SAFETY: `ptr` is valid and `worker_mu` serializes worker calls.
        let has_job = unsafe { roar_sys::roar_live_next(ptr, &mut raw_job) };
        if has_job == 0 {
            return Ok(None);
        }
        // SAFETY: `hints` and `language` remain valid while `worker_mu` is held.
        let hints = unsafe { opt_cstr_to_string(raw_job.hints) };
        let language = unsafe { opt_cstr_to_string(raw_job.language) };
        Ok(Some(LiveJob {
            final_phrase: raw_job.final_phrase != 0,
            start: usize::try_from(raw_job.start).unwrap_or(0),
            end: usize::try_from(raw_job.end).unwrap_or(0),
            samples: raw_job.samples,
            hints,
            language,
        }))
    }

    /// Writes the current job's padded `f32` audio into `out` (`out.len() >= job.samples`).
    pub fn audio_into(&self, out: &mut [f32]) -> Result<()> {
        let _guard = self.worker_mu.lock().unwrap_or_else(|e| e.into_inner());
        let ptr = self.raw_ptr()?;
        if out.is_empty() {
            return Err(Error::invalid_arg("output buffer must not be empty"));
        }
        // SAFETY: `ptr` is valid, `worker_mu` serializes worker calls, and `out` is writable.
        let status = unsafe { roar_sys::roar_live_audio(ptr, out.as_mut_ptr(), out.len()) };
        if status != roar_sys::ROAR_OK {
            return Err(Error::from_status(status, None));
        }
        Ok(())
    }

    /// Allocates and returns the current job's padded `f32` audio (`samples` from [`LiveJob::samples`]).
    pub fn audio(&self, samples: usize) -> Result<Vec<f32>> {
        let mut out = vec![0.0_f32; samples];
        self.audio_into(&mut out)?;
        Ok(out)
    }

    /// Records the outcome of the current job returned by [`Live::next`].
    ///
    /// Pass `text: None` when transcription failed. `ms` is the duration in milliseconds and
    /// `backend` is the encoder backend that ran the job.
    pub fn accept(
        &self,
        text: Option<&str>,
        language: Option<&str>,
        ms: f64,
        backend: Backend,
    ) -> Result<()> {
        let _guard = self.worker_mu.lock().unwrap_or_else(|e| e.into_inner());
        let ptr = self.raw_ptr()?;
        let c_text = text.map(to_cstring).transpose()?;
        let c_lang = language.map(to_cstring).transpose()?;
        let text_ptr = c_text.as_ref().map_or(ptr::null(), |c| c.as_ptr());
        let lang_ptr = c_lang.as_ref().map_or(ptr::null(), |c| c.as_ptr());
        // SAFETY: `ptr` is valid, `worker_mu` serializes worker calls, and C strings outlive the call.
        let status =
            unsafe { roar_sys::roar_live_accept(ptr, text_ptr, lang_ptr, ms, backend.to_raw()) };
        if status != roar_sys::ROAR_OK {
            return Err(Error::from_status(status, None));
        }
        Ok(())
    }

    /// Returns the latest text state with owned copies of `committed`, `partial`, and `language`.
    pub fn text(&self) -> Result<LiveUpdate> {
        let _guard = self.worker_mu.lock().unwrap_or_else(|e| e.into_inner());
        let ptr = self.raw_ptr()?;
        let mut raw_update = MaybeUninit::<roar_sys::roar_live_update>::uninit();
        // SAFETY: `roar_live_update_init` initializes `raw_update` and sets `struct_size`.
        let mut raw_update = unsafe {
            roar_sys::roar_live_update_init(raw_update.as_mut_ptr());
            raw_update.assume_init()
        };
        // SAFETY: `ptr` is valid and `worker_mu` serializes worker calls.
        let status = unsafe { roar_sys::roar_live_text(ptr, &mut raw_update) };
        if status != roar_sys::ROAR_OK {
            return Err(Error::from_status(status, None));
        }
        Ok(LiveUpdate::from_raw(&raw_update))
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        self.close();
    }
}
