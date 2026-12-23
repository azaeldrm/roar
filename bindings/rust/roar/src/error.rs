use core::ffi::{c_char, CStr};
use std::ffi::CString;
use std::fmt;
use std::path::Path;

/// Classification of an error returned by Roar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// An argument was invalid (for example, an interior NUL byte or out-of-range value).
    InvalidArg,
    /// Memory allocation failed.
    OutOfMemory,
    /// The model file could not be loaded.
    Load,
    /// The requested compute backend is not available.
    Backend,
    /// The transcription job was cancelled.
    Cancelled,
    /// Transcription or another native operation failed.
    Failed,
    /// The input is not a WAV file that Roar can read.
    Format,
    /// The linked native library reported an unexpected C ABI version.
    AbiMismatch,
    /// The handle was already closed.
    Closed,
    /// Microphone produced a full second of exact zeros from the start (dead or muted input).
    Muted,
    /// Recording contained no heard speech.
    Silent,
    /// Local filesystem I/O failed.
    Io,
    /// An unrecognized status code was returned by the native library.
    Unknown(i32),
}

impl ErrorKind {
    /// Returns a short, stable label for this error kind.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::InvalidArg => "invalid_arg",
            Self::OutOfMemory => "oom",
            Self::Load => "load",
            Self::Backend => "backend",
            Self::Cancelled => "cancelled",
            Self::Failed => "failed",
            Self::Format => "format",
            Self::AbiMismatch => "abi_mismatch",
            Self::Closed => "closed",
            Self::Muted => "muted",
            Self::Silent => "silent",
            Self::Io => "io",
            Self::Unknown(_) => "unknown",
        }
    }

    pub(crate) fn from_status(status: roar_sys::roar_status) -> Self {
        match status {
            roar_sys::ROAR_ERR_INVALID_ARG => Self::InvalidArg,
            roar_sys::ROAR_ERR_OOM => Self::OutOfMemory,
            roar_sys::ROAR_ERR_LOAD => Self::Load,
            roar_sys::ROAR_ERR_BACKEND => Self::Backend,
            roar_sys::ROAR_ERR_CANCELLED => Self::Cancelled,
            roar_sys::ROAR_ERR_FAILED => Self::Failed,
            roar_sys::ROAR_ERR_FORMAT => Self::Format,
            other => Self::Unknown(other),
        }
    }
}

/// Error returned by Roar operations.
///
/// Error details never include spoken transcript words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    kind: ErrorKind,
    detail: Option<String>,
}

impl Error {
    pub(crate) fn new(kind: ErrorKind, detail: Option<String>) -> Self {
        let detail = detail.filter(|s| !s.is_empty());
        Self { kind, detail }
    }

    pub(crate) fn from_status(status: roar_sys::roar_status, detail: Option<String>) -> Self {
        Self::new(ErrorKind::from_status(status), detail)
    }

    pub(crate) fn invalid_arg(detail: impl Into<String>) -> Self {
        Self::new(ErrorKind::InvalidArg, Some(detail.into()))
    }

    pub(crate) fn oom(detail: impl Into<String>) -> Self {
        Self::new(ErrorKind::OutOfMemory, Some(detail.into()))
    }

    pub(crate) fn closed(detail: impl Into<String>) -> Self {
        Self::new(ErrorKind::Closed, Some(detail.into()))
    }

    pub(crate) fn failed(detail: impl Into<String>) -> Self {
        Self::new(ErrorKind::Failed, Some(detail.into()))
    }

    pub(crate) fn cancelled(detail: impl Into<String>) -> Self {
        Self::new(ErrorKind::Cancelled, Some(detail.into()))
    }

    pub(crate) fn muted(detail: impl Into<String>) -> Self {
        Self::new(ErrorKind::Muted, Some(detail.into()))
    }

    pub(crate) fn silent(detail: impl Into<String>) -> Self {
        Self::new(ErrorKind::Silent, Some(detail.into()))
    }

    pub(crate) fn io(detail: impl Into<String>) -> Self {
        Self::new(ErrorKind::Io, Some(detail.into()))
    }

    /// Returns the error category.
    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

    /// Returns additional diagnostic detail from the native engine, if any.
    pub fn detail(&self) -> Option<&str> {
        self.detail.as_deref()
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (&self.kind, &self.detail) {
            (ErrorKind::Unknown(code), Some(d)) => write!(f, "roar error ({code}): {d}"),
            (ErrorKind::Unknown(code), None) => write!(f, "roar error ({code})"),
            (kind, Some(d)) => write!(f, "roar {} error: {d}", kind.as_str()),
            (kind, None) => write!(f, "roar {} error", kind.as_str()),
        }
    }
}

impl std::error::Error for Error {}

/// Result type alias for Roar operations.
pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn to_cstring(s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| Error::invalid_arg("string contains an interior NUL byte"))
}

pub(crate) fn path_to_cstring(path: &Path) -> Result<CString> {
    let s = path
        .to_str()
        .ok_or_else(|| Error::invalid_arg("path is not valid UTF-8"))?;
    to_cstring(s)
}

pub(crate) unsafe fn opt_cstr_to_string(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees `ptr` is non-null and points to a valid NUL-terminated C string.
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned();
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

/// RAII guard for heap-allocated `char *` strings owned by Roar and freed via `roar_string_free`.
pub(crate) struct OwnedCString {
    ptr: *mut c_char,
}

impl OwnedCString {
    pub(crate) unsafe fn from_raw(ptr: *mut c_char) -> Option<Self> {
        if ptr.is_null() {
            None
        } else {
            Some(Self { ptr })
        }
    }

    pub(crate) fn to_string_lossy(&self) -> String {
        // SAFETY: `self.ptr` is non-null and points to a NUL-terminated C string allocated by Roar.
        unsafe { CStr::from_ptr(self.ptr) }
            .to_string_lossy()
            .into_owned()
    }
}

impl Drop for OwnedCString {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was returned by a Roar C API function that transfers ownership
        // to be freed with `roar_string_free`.
        unsafe { roar_sys::roar_string_free(self.ptr) };
    }
}
