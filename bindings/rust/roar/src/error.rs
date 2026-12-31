use core::ffi::{c_char, CStr};
use std::ffi::CString;
use std::fmt;
use std::path::Path;

/// Classification of an error returned by Roar (Draft 7 shared engine contract, Section 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorKind {
    /// Wrong argument, wrong thread, or handle already closed (`ROAR_ERR_INVALID_USE = 1`).
    InvalidUse,
    /// Not enough memory (`ROAR_ERR_OUT_OF_MEMORY = 2`).
    OutOfMemory,
    /// Model file missing, damaged, or unsupported (`ROAR_ERR_MODEL_INVALID = 3`).
    ModelInvalid,
    /// No usable compute route works (`ROAR_ERR_HARDWARE_FAILED = 4`).
    HardwareFailed,
    /// Another program holds the NPU and no other route may be used (`ROAR_ERR_NPU_BUSY = 5`).
    NpuBusy,
    /// This engine object is already running a job (`ROAR_ERR_ENGINE_BUSY = 6`).
    EngineBusy,
    /// `cancel()` or `close()` ended the job (`ROAR_ERR_CANCELLED = 7`).
    Cancelled,
    /// Hardware stopped answering or yield did not finish within the timeout (`ROAR_ERR_TIMEOUT = 8`).
    Timeout,
    /// Nothing usable in the input (`ROAR_ERR_INPUT = 9`).
    Input,
    /// The input does not fit the model (`ROAR_ERR_INPUT_TOO_LONG = 10`).
    InputTooLong,
    /// The app lacks a required permission (`ROAR_ERR_PERMISSION = 11`).
    Permission,
    /// Any other internal error (`ROAR_ERR_INTERNAL = 12`).
    Internal,
}

impl ErrorKind {
    /// Returns a short, stable label for this error kind.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::InvalidUse => "invalid_use",
            Self::OutOfMemory => "out_of_memory",
            Self::ModelInvalid => "model_invalid",
            Self::HardwareFailed => "hardware_failed",
            Self::NpuBusy => "npu_busy",
            Self::EngineBusy => "engine_busy",
            Self::Cancelled => "cancelled",
            Self::Timeout => "timeout",
            Self::Input => "input",
            Self::InputTooLong => "input_too_long",
            Self::Permission => "permission",
            Self::Internal => "internal",
        }
    }

    /// Returns `true` when the same call can succeed later with no change by the caller.
    pub fn is_retryable(self) -> bool {
        matches!(self, Self::NpuBusy | Self::EngineBusy)
    }

    pub(crate) fn from_status(status: roar_sys::roar_status) -> Self {
        match status {
            roar_sys::ROAR_ERR_INVALID_USE => Self::InvalidUse,
            roar_sys::ROAR_ERR_OUT_OF_MEMORY => Self::OutOfMemory,
            roar_sys::ROAR_ERR_MODEL_INVALID => Self::ModelInvalid,
            roar_sys::ROAR_ERR_HARDWARE_FAILED => Self::HardwareFailed,
            roar_sys::ROAR_ERR_NPU_BUSY => Self::NpuBusy,
            roar_sys::ROAR_ERR_ENGINE_BUSY => Self::EngineBusy,
            roar_sys::ROAR_ERR_CANCELLED => Self::Cancelled,
            roar_sys::ROAR_ERR_TIMEOUT => Self::Timeout,
            roar_sys::ROAR_ERR_INPUT => Self::Input,
            roar_sys::ROAR_ERR_INPUT_TOO_LONG => Self::InputTooLong,
            roar_sys::ROAR_ERR_PERMISSION => Self::Permission,
            _ => Self::Internal,
        }
    }
}

/// Error returned by Roar operations.
///
/// Error details never include spoken transcript words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    kind: ErrorKind,
    retryable: bool,
    detail: String,
}

impl Error {
    /// Creates an [`Error`] with the given kind and optional diagnostic detail.
    pub fn new(kind: ErrorKind, detail: Option<String>) -> Self {
        Self {
            kind,
            retryable: kind.is_retryable(),
            detail: detail.unwrap_or_default(),
        }
    }

    /// Converts a failing `roar_status`, reading `roar_last_error()` immediately on the same thread.
    pub(crate) fn from_status(status: roar_sys::roar_status) -> Self {
        Self::new(ErrorKind::from_status(status), last_error())
    }

    pub(crate) fn from_status_with_detail(
        status: roar_sys::roar_status,
        detail: Option<String>,
    ) -> Self {
        let resolved = detail.filter(|s| !s.is_empty()).or_else(last_error);
        Self::new(ErrorKind::from_status(status), resolved)
    }

    pub(crate) fn invalid_use(detail: impl Into<String>) -> Self {
        Self::new(ErrorKind::InvalidUse, Some(detail.into()))
    }

    pub(crate) fn oom(detail: impl Into<String>) -> Self {
        Self::new(ErrorKind::OutOfMemory, Some(detail.into()))
    }

    pub(crate) fn internal(detail: impl Into<String>) -> Self {
        Self::new(ErrorKind::Internal, Some(detail.into()))
    }

    pub(crate) fn cancelled(detail: impl Into<String>) -> Self {
        Self::new(ErrorKind::Cancelled, Some(detail.into()))
    }

    pub(crate) fn input(detail: impl Into<String>) -> Self {
        Self::new(ErrorKind::Input, Some(detail.into()))
    }

    /// Returns the error category.
    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

    /// Returns `true` when the same call can succeed later without changes.
    pub fn retryable(&self) -> bool {
        self.retryable
    }

    /// Returns additional diagnostic detail from the native engine (empty string when none).
    pub fn detail(&self) -> &str {
        &self.detail
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.detail.is_empty() {
            write!(f, "roar {} error", self.kind.as_str())
        } else {
            write!(f, "roar {} error: {}", self.kind.as_str(), self.detail)
        }
    }
}

impl std::error::Error for Error {}

/// Result type alias for Roar operations.
pub type Result<T> = std::result::Result<T, Error>;

/// Reads this thread's last native error detail via `roar_last_error()`.
pub(crate) fn last_error() -> Option<String> {
    // SAFETY: `roar_last_error` returns a valid NUL-terminated UTF-8 pointer (never NULL)
    // valid until the next `roar_*` call on this thread.
    let ptr = unsafe { roar_sys::roar_last_error() };
    if ptr.is_null() {
        return None;
    }
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned();
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

pub(crate) fn to_cstring(s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| Error::invalid_use("string contains an interior NUL byte"))
}

pub(crate) fn path_to_cstring(path: &Path) -> Result<CString> {
    let s = path
        .to_str()
        .ok_or_else(|| Error::invalid_use("path is not valid UTF-8"))?;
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
