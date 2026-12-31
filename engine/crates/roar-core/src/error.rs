use std::fmt;

/// Public C ABI status codes (matches `roar_status` in `core/include/roar.h`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoarStatus {
    Ok = 0,
    InvalidArg = 1,
    Oom = 2,
    Load = 3,
    Backend = 4,
    Cancelled = 5,
    Failed = 6,
    Format = 7,
}

impl RoarStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::InvalidArg => "invalid_arg",
            Self::Oom => "oom",
            Self::Load => "load",
            Self::Backend => "backend",
            Self::Cancelled => "cancelled",
            Self::Failed => "failed",
            Self::Format => "format",
        }
    }
}

/// Internal engine outcome detail strings (matches Roar's `detail` strings for C ABI callers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetailCode {
    Ok,
    InvalidArg,
    FileNotFound,
    BadFile,
    UnsupportedModel,
    OutOfMemory,
    Backend,
    BackendBusy,
    Cancelled,
    UnsupportedLanguage,
    InputTooLong,
    OutputTruncated,
    OutputRepetition,
    Failed,
}

impl DetailCode {
    pub const fn as_cstr_bytes(self) -> &'static [u8] {
        match self {
            Self::Ok => b"ok\0",
            Self::InvalidArg => b"invalid argument\0",
            Self::FileNotFound => b"file not found\0",
            Self::BadFile => b"gguf load error\0",
            Self::UnsupportedModel => b"unsupported architecture\0",
            Self::OutOfMemory => b"out of memory\0",
            Self::Backend => b"backend error\0",
            Self::BackendBusy => b"npu_busy\0",
            Self::Cancelled => b"aborted by callback\0",
            Self::UnsupportedLanguage => b"unsupported language\0",
            Self::InputTooLong => b"input audio too long for model context\0",
            Self::OutputTruncated => {
                b"output truncated: decode hit the context/generation cap before end-of-stream\0"
            }
            Self::OutputRepetition => {
                b"output repetition: decode stopped when the output began repeating itself\0"
            }
            Self::Failed => b"unknown status\0",
        }
    }

    pub const fn as_str(self) -> &'static str {
        let bytes = self.as_cstr_bytes();
        let slice = bytes.split_at(bytes.len() - 1).0;
        match std::str::from_utf8(slice) {
            Ok(s) => s,
            Err(_) => "unknown status",
        }
    }

    pub const fn to_load_status(self) -> RoarStatus {
        match self {
            Self::Ok => RoarStatus::Ok,
            Self::OutOfMemory => RoarStatus::Oom,
            Self::Backend | Self::BackendBusy => RoarStatus::Backend,
            Self::InvalidArg => RoarStatus::InvalidArg,
            _ => RoarStatus::Load,
        }
    }

    pub const fn to_run_status(self) -> RoarStatus {
        match self {
            Self::Ok | Self::OutputTruncated | Self::OutputRepetition => RoarStatus::Ok,
            Self::OutOfMemory => RoarStatus::Oom,
            Self::Backend | Self::BackendBusy => RoarStatus::Backend,
            Self::Cancelled => RoarStatus::Cancelled,
            Self::InvalidArg => RoarStatus::InvalidArg,
            _ => RoarStatus::Failed,
        }
    }

    pub const fn is_file_error(self) -> bool {
        matches!(self, Self::FileNotFound | Self::BadFile | Self::InvalidArg)
    }
}

#[derive(Debug, Clone)]
pub struct RoarError {
    pub detail: DetailCode,
    pub message: String,
}

impl RoarError {
    pub fn new(detail: DetailCode, message: impl Into<String>) -> Self {
        Self {
            detail,
            message: message.into(),
        }
    }

    pub fn invalid_arg(msg: impl Into<String>) -> Self {
        Self::new(DetailCode::InvalidArg, msg)
    }

    pub fn file_not_found(msg: impl Into<String>) -> Self {
        Self::new(DetailCode::FileNotFound, msg)
    }

    pub fn bad_file(msg: impl Into<String>) -> Self {
        Self::new(DetailCode::BadFile, msg)
    }

    pub fn unsupported_model(msg: impl Into<String>) -> Self {
        Self::new(DetailCode::UnsupportedModel, msg)
    }

    pub fn backend(msg: impl Into<String>) -> Self {
        Self::new(DetailCode::Backend, msg)
    }

    pub fn backend_busy(msg: impl Into<String>) -> Self {
        Self::new(DetailCode::BackendBusy, msg)
    }

    pub fn cancelled() -> Self {
        Self::new(DetailCode::Cancelled, "cancelled")
    }

    pub fn unsupported_language(msg: impl Into<String>) -> Self {
        Self::new(DetailCode::UnsupportedLanguage, msg)
    }

    pub fn input_too_long(msg: impl Into<String>) -> Self {
        Self::new(DetailCode::InputTooLong, msg)
    }

    pub fn failed(msg: impl Into<String>) -> Self {
        Self::new(DetailCode::Failed, msg)
    }
}

impl fmt::Display for RoarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.detail.as_str(), self.message)
    }
}

impl std::error::Error for RoarError {}

pub type RoarResult<T> = Result<T, RoarError>;
