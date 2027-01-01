use std::fmt;

/// Public C ABI status codes (matches shared engine contract / C ABI v1).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoarStatus {
    Ok = 0,
    InvalidUse = 1,
    OutOfMemory = 2,
    ModelInvalid = 3,
    HardwareFailed = 4,
    NpuBusy = 5,
    EngineBusy = 6,
    Cancelled = 7,
    Timeout = 8,
    Input = 9,
    InputTooLong = 10,
    Permission = 11,
    Internal = 12,
}

impl RoarStatus {
    pub const fn as_cstr(self) -> &'static [u8] {
        match self {
            Self::Ok => b"OK\0",
            Self::InvalidUse => b"INVALID_USE\0",
            Self::OutOfMemory => b"OUT_OF_MEMORY\0",
            Self::ModelInvalid => b"MODEL_INVALID\0",
            Self::HardwareFailed => b"HARDWARE_FAILED\0",
            Self::NpuBusy => b"NPU_BUSY\0",
            Self::EngineBusy => b"ENGINE_BUSY\0",
            Self::Cancelled => b"CANCELLED\0",
            Self::Timeout => b"TIMEOUT\0",
            Self::Input => b"INPUT\0",
            Self::InputTooLong => b"INPUT_TOO_LONG\0",
            Self::Permission => b"PERMISSION\0",
            Self::Internal => b"INTERNAL\0",
        }
    }

    pub const fn as_str(self) -> &'static str {
        let bytes = self.as_cstr();
        let slice = bytes.split_at(bytes.len() - 1).0;
        match std::str::from_utf8(slice) {
            Ok(s) => s,
            Err(_) => "INTERNAL",
        }
    }

    pub const fn from_i32(v: i32) -> Option<Self> {
        match v {
            0 => Some(Self::Ok),
            1 => Some(Self::InvalidUse),
            2 => Some(Self::OutOfMemory),
            3 => Some(Self::ModelInvalid),
            4 => Some(Self::HardwareFailed),
            5 => Some(Self::NpuBusy),
            6 => Some(Self::EngineBusy),
            7 => Some(Self::Cancelled),
            8 => Some(Self::Timeout),
            9 => Some(Self::Input),
            10 => Some(Self::InputTooLong),
            11 => Some(Self::Permission),
            12 => Some(Self::Internal),
            _ => None,
        }
    }

    pub const fn is_retryable(self) -> bool {
        matches!(self, Self::NpuBusy | Self::EngineBusy)
    }
}

/// Internal engine outcome detail classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetailCode {
    Ok,
    InvalidUse,
    OutOfMemory,
    FileNotFound,
    BadFile,
    UnsupportedModel,
    /// Permanent hardware incapability (unsupported chip or total VTCM below requirement).
    NotSupported,
    /// Non-contention hardware failure (broken driver/DSP/GPU).
    HardwareFailed,
    /// Transient contention: another program holds VTCM and/or HMX.
    NpuBusy,
    EngineBusy,
    Cancelled,
    /// Hardware start call hung > 3 s or yield timed out.
    Timeout,
    /// Empty or unusable input audio / bad WAV.
    Input,
    InputTooLong,
    Permission,
    UnsupportedLanguage,
    OutputTruncated,
    OutputRepetition,
    Internal,
}

impl DetailCode {
    pub const fn as_cstr_bytes(self) -> &'static [u8] {
        match self {
            Self::Ok => b"ok\0",
            Self::InvalidUse => b"invalid use\0",
            Self::OutOfMemory => b"out of memory\0",
            Self::FileNotFound => b"file not found\0",
            Self::BadFile => b"gguf load error\0",
            Self::UnsupportedModel => b"unsupported architecture\0",
            Self::NotSupported => b"hardware not supported\0",
            Self::HardwareFailed => b"hardware failed\0",
            Self::NpuBusy => b"npu busy\0",
            Self::EngineBusy => b"engine busy\0",
            Self::Cancelled => b"cancelled\0",
            Self::Timeout => b"timeout\0",
            Self::Input => b"invalid input\0",
            Self::InputTooLong => b"input audio too long for model context\0",
            Self::Permission => b"permission denied\0",
            Self::UnsupportedLanguage => b"unsupported language\0",
            Self::OutputTruncated => {
                b"output truncated: decode hit the context/generation cap before end-of-stream\0"
            }
            Self::OutputRepetition => {
                b"output repetition: decode stopped when the output began repeating itself\0"
            }
            Self::Internal => b"internal error\0",
        }
    }

    pub const fn as_str(self) -> &'static str {
        let bytes = self.as_cstr_bytes();
        let slice = bytes.split_at(bytes.len() - 1).0;
        match std::str::from_utf8(slice) {
            Ok(s) => s,
            Err(_) => "internal error",
        }
    }

    pub const fn to_status(self) -> RoarStatus {
        match self {
            Self::Ok | Self::OutputTruncated | Self::OutputRepetition => RoarStatus::Ok,
            Self::InvalidUse => RoarStatus::InvalidUse,
            Self::OutOfMemory => RoarStatus::OutOfMemory,
            Self::FileNotFound | Self::BadFile | Self::UnsupportedModel => RoarStatus::ModelInvalid,
            Self::NotSupported | Self::HardwareFailed => RoarStatus::HardwareFailed,
            Self::NpuBusy => RoarStatus::NpuBusy,
            Self::EngineBusy => RoarStatus::EngineBusy,
            Self::Cancelled => RoarStatus::Cancelled,
            Self::Timeout => RoarStatus::Timeout,
            Self::Input => RoarStatus::Input,
            Self::InputTooLong => RoarStatus::InputTooLong,
            Self::Permission => RoarStatus::Permission,
            Self::Internal | Self::UnsupportedLanguage => RoarStatus::Internal,
        }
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

    pub fn invalid_use(msg: impl Into<String>) -> Self {
        Self::new(DetailCode::InvalidUse, msg)
    }

    pub fn out_of_memory(msg: impl Into<String>) -> Self {
        Self::new(DetailCode::OutOfMemory, msg)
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

    pub fn not_supported(msg: impl Into<String>) -> Self {
        Self::new(DetailCode::NotSupported, msg)
    }

    pub fn hardware_failed(msg: impl Into<String>) -> Self {
        Self::new(DetailCode::HardwareFailed, msg)
    }

    pub fn npu_busy(msg: impl Into<String>) -> Self {
        Self::new(DetailCode::NpuBusy, msg)
    }

    pub fn engine_busy(msg: impl Into<String>) -> Self {
        Self::new(DetailCode::EngineBusy, msg)
    }

    pub fn cancelled() -> Self {
        Self::new(DetailCode::Cancelled, "cancelled")
    }

    pub fn timeout(msg: impl Into<String>) -> Self {
        Self::new(DetailCode::Timeout, msg)
    }

    pub fn input(msg: impl Into<String>) -> Self {
        Self::new(DetailCode::Input, msg)
    }

    pub fn input_too_long(msg: impl Into<String>) -> Self {
        Self::new(DetailCode::InputTooLong, msg)
    }

    pub fn permission(msg: impl Into<String>) -> Self {
        Self::new(DetailCode::Permission, msg)
    }

    pub fn unsupported_language(msg: impl Into<String>) -> Self {
        Self::new(DetailCode::UnsupportedLanguage, msg)
    }

    pub fn internal(msg: impl Into<String>) -> Self {
        Self::new(DetailCode::Internal, msg)
    }

    pub fn status(&self) -> RoarStatus {
        self.detail.to_status()
    }

    // Internal crate shims for roar-cpu / roar-vulkan call sites.
    pub fn invalid_arg(msg: impl Into<String>) -> Self {
        Self::invalid_use(msg)
    }

    pub fn backend(msg: impl Into<String>) -> Self {
        Self::hardware_failed(msg)
    }

    pub fn failed(msg: impl Into<String>) -> Self {
        Self::internal(msg)
    }
}

impl fmt::Display for RoarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.detail.as_str(), self.message)
    }
}

impl std::error::Error for RoarError {}

pub type RoarResult<T> = Result<T, RoarError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roar_status_numbers_names_and_retryability() {
        let cases = [
            (RoarStatus::Ok, 0, "OK", false),
            (RoarStatus::InvalidUse, 1, "INVALID_USE", false),
            (RoarStatus::OutOfMemory, 2, "OUT_OF_MEMORY", false),
            (RoarStatus::ModelInvalid, 3, "MODEL_INVALID", false),
            (RoarStatus::HardwareFailed, 4, "HARDWARE_FAILED", false),
            (RoarStatus::NpuBusy, 5, "NPU_BUSY", true),
            (RoarStatus::EngineBusy, 6, "ENGINE_BUSY", true),
            (RoarStatus::Cancelled, 7, "CANCELLED", false),
            (RoarStatus::Timeout, 8, "TIMEOUT", false),
            (RoarStatus::Input, 9, "INPUT", false),
            (RoarStatus::InputTooLong, 10, "INPUT_TOO_LONG", false),
            (RoarStatus::Permission, 11, "PERMISSION", false),
            (RoarStatus::Internal, 12, "INTERNAL", false),
        ];
        for (status, num, name, retryable) in cases {
            assert_eq!(status as i32, num);
            assert_eq!(status.as_str(), name);
            assert_eq!(RoarStatus::from_i32(num), Some(status));
            assert_eq!(status.is_retryable(), retryable);
        }
        assert_eq!(RoarStatus::from_i32(-1), None);
        assert_eq!(RoarStatus::from_i32(13), None);
    }

    #[test]
    fn detail_code_maps_to_status() {
        assert_eq!(DetailCode::Ok.to_status(), RoarStatus::Ok);
        assert_eq!(DetailCode::OutputTruncated.to_status(), RoarStatus::Ok);
        assert_eq!(DetailCode::OutputRepetition.to_status(), RoarStatus::Ok);
        assert_eq!(DetailCode::InvalidUse.to_status(), RoarStatus::InvalidUse);
        assert_eq!(DetailCode::OutOfMemory.to_status(), RoarStatus::OutOfMemory);
        assert_eq!(DetailCode::FileNotFound.to_status(), RoarStatus::ModelInvalid);
        assert_eq!(DetailCode::BadFile.to_status(), RoarStatus::ModelInvalid);
        assert_eq!(
            DetailCode::UnsupportedModel.to_status(),
            RoarStatus::ModelInvalid
        );
        assert_eq!(
            DetailCode::NotSupported.to_status(),
            RoarStatus::HardwareFailed
        );
        assert_eq!(
            DetailCode::HardwareFailed.to_status(),
            RoarStatus::HardwareFailed
        );
        assert_eq!(DetailCode::NpuBusy.to_status(), RoarStatus::NpuBusy);
        assert_eq!(DetailCode::EngineBusy.to_status(), RoarStatus::EngineBusy);
        assert_eq!(DetailCode::Cancelled.to_status(), RoarStatus::Cancelled);
        assert_eq!(DetailCode::Timeout.to_status(), RoarStatus::Timeout);
        assert_eq!(DetailCode::Input.to_status(), RoarStatus::Input);
        assert_eq!(DetailCode::InputTooLong.to_status(), RoarStatus::InputTooLong);
        assert_eq!(DetailCode::Permission.to_status(), RoarStatus::Permission);
        assert_eq!(
            DetailCode::UnsupportedLanguage.to_status(),
            RoarStatus::Internal
        );
        assert_eq!(DetailCode::Internal.to_status(), RoarStatus::Internal);
    }
}
