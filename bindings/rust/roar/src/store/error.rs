//! [`StoreError`] and its kinds.

use std::fmt;

use crate::error::{Error, ErrorKind};

/// Classification of an error returned by [`ModelStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum StoreErrorKind {
    /// Unknown model ID, duplicate conflicting registration, or invalid model/URL specification.
    InvalidModel,
    /// The model file is not present on disk.
    NotFound,
    /// Network, DNS, TLS, timeout, or truncated-transfer error.
    Connection,
    /// Unexpected HTTP status, disallowed redirect/host, or invalid `Content-Range`.
    ServerStatus,
    /// Insufficient free disk space to store the model.
    NotEnoughSpace,
    /// File size or SHA-256 digest did not match the expected pin.
    Checksum,
    /// Download was cancelled (any `.part` file is kept on disk for resume).
    Cancelled,
    /// Local filesystem I/O error.
    Io,
    /// `roar-stt` was compiled without the optional `download` feature.
    DownloadDisabled,
}

impl StoreErrorKind {
    /// Returns a short, stable label for this error kind.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::InvalidModel => "invalid_model",
            Self::NotFound => "not_found",
            Self::Connection => "connection",
            Self::ServerStatus => "server_status",
            Self::NotEnoughSpace => "not_enough_space",
            Self::Checksum => "checksum",
            Self::Cancelled => "cancelled",
            Self::Io => "io",
            Self::DownloadDisabled => "download_disabled",
        }
    }
}

/// Typed error returned by [`ModelStore`] operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoreError {
    kind: StoreErrorKind,
    status_code: Option<u16>,
    detail: String,
}

impl StoreError {
    pub(crate) fn new(kind: StoreErrorKind, detail: impl Into<String>) -> Self {
        Self {
            kind,
            status_code: None,
            detail: detail.into(),
        }
    }

    #[cfg(feature = "download")]
    pub(crate) fn server_status(status_code: Option<u16>, detail: impl Into<String>) -> Self {
        Self {
            kind: StoreErrorKind::ServerStatus,
            status_code,
            detail: detail.into(),
        }
    }

    /// Returns the error category.
    pub fn kind(&self) -> StoreErrorKind {
        self.kind
    }

    /// Returns the HTTP status code for [`StoreErrorKind::ServerStatus`] errors, when available.
    pub fn status_code(&self) -> Option<u16> {
        self.status_code
    }

    /// Returns the human-readable diagnostic detail.
    pub fn detail(&self) -> &str {
        &self.detail
    }
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.status_code {
            Some(code) => write!(
                f,
                "roar model store {} error (HTTP {code}): {}",
                self.kind.as_str(),
                self.detail
            ),
            None => write!(
                f,
                "roar model store {} error: {}",
                self.kind.as_str(),
                self.detail
            ),
        }
    }
}

impl std::error::Error for StoreError {}

impl From<StoreError> for Error {
    fn from(err: StoreError) -> Self {
        let kind = match err.kind {
            StoreErrorKind::InvalidModel => ErrorKind::ModelInvalid,
            StoreErrorKind::NotFound | StoreErrorKind::Checksum => ErrorKind::ModelInvalid,
            StoreErrorKind::Cancelled => ErrorKind::Cancelled,
            StoreErrorKind::Io | StoreErrorKind::NotEnoughSpace => ErrorKind::Internal,
            StoreErrorKind::Connection
            | StoreErrorKind::ServerStatus
            | StoreErrorKind::DownloadDisabled => ErrorKind::Internal,
        };
        Error::new(kind, Some(err.to_string()))
    }
}

/// Result type alias for [`ModelStore`] operations.
pub type StoreResult<T> = std::result::Result<T, StoreError>;
