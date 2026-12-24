#![forbid(unsafe_code)]

//! Model catalog resolution, local SHA-256 verification, custom models, mirrors, and optional
//! resumable HTTPS downloads.
//!
//! Built-in model metadata (file name, URL, size, SHA-256, `strict`, `hints`) is always read at
//! runtime from Roar's C catalog ([`crate::models`] / [`crate::model_find`]).
//!
//! Enable the non-default `download` feature to download and resume models over HTTPS directly
//! from [`ModelStore`]. Without the `download` feature, [`ModelStore::ensure`] verifies locally
//! installed models and reports the exact URL and file name to fetch when a file is missing.

use std::collections::HashMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::catalog::{model_find, ModelInfo};
use crate::error::{Error, ErrorKind};
use crate::file::FileOptions;
use crate::session::DictationOptions;

#[cfg(feature = "download")]
use std::collections::HashSet;
#[cfg(feature = "download")]
use std::fs::OpenOptions;
#[cfg(feature = "download")]
use std::io::Write;
#[cfg(feature = "download")]
use std::panic::{catch_unwind, AssertUnwindSafe};
#[cfg(feature = "download")]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "download")]
use std::sync::{Arc, Condvar, Mutex, OnceLock};
#[cfg(feature = "download")]
use std::time::Duration;

/// Minimum free-space headroom required alongside a model download (8 MB).
#[cfg(feature = "download")]
const SPACE_MARGIN_BYTES: u64 = 8_000_000;
/// Maximum number of HTTP redirects followed for a single download request.
#[cfg(feature = "download")]
const MAX_REDIRECTS: usize = 6;
/// Connect timeout in seconds for model downloads.
#[cfg(feature = "download")]
const CONNECT_TIMEOUT_SECS: u64 = 15;
/// Per-read stall timeout in seconds for model downloads.
#[cfg(feature = "download")]
const STALL_TIMEOUT_SECS: u64 = 45;
/// User-Agent sent on model download requests (contains no personal/device information).
#[cfg(feature = "download")]
const DOWNLOAD_USER_AGENT: &str = "roar-model-download/1";
/// Buffer size for streaming SHA-256 hashing and downloads (128 KiB).
const IO_BUF_LEN: usize = 128 * 1024;

/// Returns the recommended built-in model ID for the device's hardware capabilities.
///
/// Returns `"whisper"` when an NPU or a desktop GPU is available (`has_accelerator == true`), and
/// `"nano"` otherwise. On a phone, pass `true` only for an NPU: Whisper Large-v3-Turbo takes
/// seconds on a phone's GPU.
pub fn recommended_model(has_accelerator: bool) -> &'static str {
    if has_accelerator {
        "whisper"
    } else {
        "nano"
    }
}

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
            StoreErrorKind::InvalidModel => ErrorKind::InvalidArg,
            StoreErrorKind::NotFound | StoreErrorKind::Checksum => ErrorKind::Load,
            StoreErrorKind::Cancelled => ErrorKind::Cancelled,
            StoreErrorKind::Io | StoreErrorKind::NotEnoughSpace => ErrorKind::Io,
            StoreErrorKind::Connection
            | StoreErrorKind::ServerStatus
            | StoreErrorKind::DownloadDisabled => ErrorKind::Failed,
        };
        Error::new(kind, Some(err.to_string()))
    }
}

/// Result type alias for [`ModelStore`] operations.
pub type StoreResult<T> = std::result::Result<T, StoreError>;

// ---- URL & validation helpers (zero external dependencies) ----

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedHttpsUrl {
    host: String,
    path_and_query: String,
}

impl ParsedHttpsUrl {
    fn as_url_string(&self) -> String {
        format!("https://{}{}", self.host, self.path_and_query)
    }
}

fn has_forbidden_url_chars(s: &str) -> bool {
    s.bytes()
        .any(|b| b <= 0x20 || b == 0x7F || b == b'\\' || b == b'#')
}

/// Parses and validates an HTTPS URL on the default port (443 or omitted) without credentials.
fn parse_safe_https_url(raw: &str) -> StoreResult<ParsedHttpsUrl> {
    if raw.is_empty() || has_forbidden_url_chars(raw) {
        return Err(StoreError::new(
            StoreErrorKind::InvalidModel,
            "URL must be a valid HTTPS address without whitespace or fragments",
        ));
    }
    let Some(scheme_end) = raw.find("://") else {
        return Err(StoreError::new(
            StoreErrorKind::InvalidModel,
            "URL must start with https://",
        ));
    };
    if !raw[..scheme_end].eq_ignore_ascii_case("https") {
        return Err(StoreError::new(
            StoreErrorKind::InvalidModel,
            "URL must use HTTPS",
        ));
    }
    let rest = &raw[scheme_end + 3..];
    let auth_end = rest.find(['/', '?']).unwrap_or(rest.len());
    let authority = &rest[..auth_end];
    let tail = &rest[auth_end..];

    if authority.is_empty() {
        return Err(StoreError::new(
            StoreErrorKind::InvalidModel,
            "URL must have a non-empty host",
        ));
    }
    if authority.contains('@') {
        return Err(StoreError::new(
            StoreErrorKind::InvalidModel,
            "URL must not contain credentials",
        ));
    }

    let (host_raw, port_raw) = if let Some(after_open) = authority.strip_prefix('[') {
        let Some(close_idx) = after_open.find(']') else {
            return Err(StoreError::new(
                StoreErrorKind::InvalidModel,
                "invalid IPv6 host in URL",
            ));
        };
        let host_part = &authority[..=close_idx + 1];
        let rem = &after_open[close_idx + 1..];
        if rem.is_empty() {
            (host_part, None)
        } else if let Some(p) = rem.strip_prefix(':') {
            (host_part, Some(p))
        } else {
            return Err(StoreError::new(
                StoreErrorKind::InvalidModel,
                "invalid authority in URL",
            ));
        }
    } else if let Some((h, p)) = authority.split_once(':') {
        (h, Some(p))
    } else {
        (authority, None)
    };

    if host_raw.is_empty() {
        return Err(StoreError::new(
            StoreErrorKind::InvalidModel,
            "URL must have a non-empty host",
        ));
    }
    if let Some(p) = port_raw {
        if p != "443" {
            return Err(StoreError::new(
                StoreErrorKind::InvalidModel,
                "URL must use the default HTTPS port (443)",
            ));
        }
    }
    // Basic host character check.
    if !host_raw
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'[' | b']' | b':'))
    {
        return Err(StoreError::new(
            StoreErrorKind::InvalidModel,
            "URL host contains invalid characters",
        ));
    }

    let host = host_raw.to_ascii_lowercase();
    let path_and_query = if tail.is_empty() {
        "/".to_owned()
    } else if tail.starts_with('?') {
        format!("/{tail}")
    } else {
        tail.to_owned()
    };

    Ok(ParsedHttpsUrl {
        host,
        path_and_query,
    })
}

/// Allowed hosts for built-in catalog downloads (matching `ModelPin.allowed`).
#[cfg(feature = "download")]
fn is_allowed_builtin_host(host: &str) -> bool {
    host == "huggingface.co"
        || host == "cas-bridge.xethub.hf.co"
        || (host.ends_with(".cdn.hf.co") && host.len() > ".cdn.hf.co".len())
}

#[cfg(feature = "download")]
fn resolve_redirect_url(base: &ParsedHttpsUrl, location: &str) -> StoreResult<ParsedHttpsUrl> {
    let loc = location.trim();
    if loc.is_empty() || has_forbidden_url_chars(loc) {
        return Err(StoreError::server_status(
            None,
            "redirect Location header is invalid",
        ));
    }
    if loc.contains("://") {
        return parse_safe_https_url(loc)
            .map_err(|e| StoreError::server_status(None, e.detail().to_owned()));
    }
    if let Some(rest) = loc.strip_prefix("//") {
        return parse_safe_https_url(&format!("https://{rest}"))
            .map_err(|e| StoreError::server_status(None, e.detail().to_owned()));
    }
    if loc.starts_with('/') {
        return Ok(ParsedHttpsUrl {
            host: base.host.clone(),
            path_and_query: loc.to_owned(),
        });
    }
    if loc.starts_with('?') {
        let base_path = base
            .path_and_query
            .split_once('?')
            .map_or(base.path_and_query.as_str(), |(p, _)| p);
        return Ok(ParsedHttpsUrl {
            host: base.host.clone(),
            path_and_query: format!("{base_path}{loc}"),
        });
    }
    // Relative path against base's directory.
    let base_path = base
        .path_and_query
        .split_once('?')
        .map_or(base.path_and_query.as_str(), |(p, _)| p);
    let dir = match base_path.rfind('/') {
        Some(idx) => &base_path[..=idx],
        None => "/",
    };
    Ok(ParsedHttpsUrl {
        host: base.host.clone(),
        path_and_query: format!("{dir}{loc}"),
    })
}

fn is_valid_model_id(id: &str) -> bool {
    let bytes = id.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 {
        return false;
    }
    if !bytes[0].is_ascii_alphabetic() {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

fn validate_sha256(sha: &str) -> StoreResult<String> {
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(StoreError::new(
            StoreErrorKind::InvalidModel,
            "SHA-256 must be 64 hexadecimal characters",
        ));
    }
    Ok(sha.to_ascii_lowercase())
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

fn sha256_file(path: &Path) -> io::Result<(u64, String)> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; IO_BUF_LEN];
    let mut total: u64 = 0;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((total, hex_encode(&hasher.finalize())))
}

#[cfg(feature = "download")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ContentRange {
    start: u64,
    end: u64,
    total: u64,
}

#[cfg(feature = "download")]
fn parse_content_range(header: &str) -> Option<ContentRange> {
    let rest = header.trim().strip_prefix("bytes ")?;
    let (range_part, total_part) = rest.split_once('/')?;
    let (start_part, end_part) = range_part.split_once('-')?;
    let start = start_part.parse::<u64>().ok()?;
    let end = end_part.parse::<u64>().ok()?;
    let total = total_part.parse::<u64>().ok()?;
    if end < start || total != end.checked_add(1)? {
        return None;
    }
    Some(ContentRange { start, end, total })
}

// ---- Custom models & resolved model metadata ----

#[derive(Debug, Clone, PartialEq, Eq)]
enum CustomSource {
    Url {
        url: String,
        sha256: String,
        size: Option<u64>,
    },
    LocalPath {
        path: PathBuf,
        sha256: Option<String>,
    },
}

/// Specification for a user-supplied custom model registered with [`ModelStore`].
///
/// Construct with [`CustomModel::from_url`] (requires an HTTPS URL and 64-char hex SHA-256;
/// size is optional) or [`CustomModel::from_path`] (caller-owned local GGUF file; SHA-256 is
/// optional). Defaults: `strict = false`, `hints = true`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomModel {
    id: String,
    name: Option<String>,
    strict: bool,
    hints: bool,
    source: CustomSource,
}

impl CustomModel {
    /// Creates a downloadable custom model backed by an HTTPS URL and expected SHA-256 digest.
    pub fn from_url(
        id: impl Into<String>,
        url: impl Into<String>,
        sha256: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            name: None,
            strict: false,
            hints: true,
            source: CustomSource::Url {
                url: url.into(),
                sha256: sha256.into(),
                size: None,
            },
        }
    }

    /// Creates a custom model backed by a caller-owned local file path.
    ///
    /// [`ModelStore`] never copies, overwrites, or deletes a local-path model.
    pub fn from_path(id: impl Into<String>, path: impl AsRef<Path>) -> Self {
        Self {
            id: id.into(),
            name: None,
            strict: false,
            hints: true,
            source: CustomSource::LocalPath {
                path: path.as_ref().to_path_buf(),
                sha256: None,
            },
        }
    }

    /// Sets a human-readable display name (defaults to `id`).
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Sets expected file size in bytes (for URL models; optional).
    pub fn size(mut self, size: u64) -> Self {
        if let CustomSource::Url {
            size: ref mut s, ..
        } = self.source
        {
            *s = Some(size);
        }
        self
    }

    /// Sets an optional expected 64-character hex SHA-256 digest (for local-path models).
    pub fn sha256(mut self, sha256: impl Into<String>) -> Self {
        match &mut self.source {
            CustomSource::LocalPath { sha256: s, .. } => *s = Some(sha256.into()),
            CustomSource::Url { sha256: s, .. } => *s = sha256.into(),
        }
        self
    }

    /// Sets whether this model requires strict speech gating (default `false`).
    pub fn strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    /// Sets whether this model accepts prompt/vocabulary hints (default `true`).
    pub fn hints(mut self, hints: bool) -> Self {
        self.hints = hints;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct NormalizedCustom {
    id: String,
    name: String,
    strict: bool,
    hints: bool,
    source: CustomSource,
}

/// Resolved metadata and target path for a built-in catalog model or registered custom model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedModel {
    /// Model identifier (for example `"whisper"`, `"nano"`, or a custom ID).
    pub id: String,
    /// Human-readable display name.
    pub name: String,
    /// Target file name in the store directory (or the file name of a local-path model).
    pub file_name: String,
    /// Full local file path where the model lives or will be stored.
    pub path: PathBuf,
    /// Effective HTTPS download URL (mirror URL if configured, otherwise catalog/custom URL),
    /// or `None` for caller-owned local-path models.
    pub url: Option<String>,
    /// Expected exact size in bytes, if pinned.
    pub size: Option<u64>,
    /// Expected lowercase 64-char hex SHA-256 digest, if pinned.
    pub sha256: Option<String>,
    /// Whether this model requires stricter speech detection.
    pub strict: bool,
    /// Whether this model accepts prompt/vocabulary hints.
    pub hints: bool,
    /// `true` if registered as a custom model rather than a built-in catalog model.
    pub is_custom: bool,
    /// `true` if backed by a caller-owned local path (never downloaded or deleted).
    pub is_local_path: bool,
    /// `true` if a mirror URL is currently active for this model.
    pub is_mirror: bool,
}

impl ResolvedModel {
    /// Creates [`FileOptions`] configured with this model's `strict` and `hints` flags.
    pub fn file_options(&self) -> FileOptions {
        FileOptions::new()
            .strict(self.strict)
            .accepts_hints(self.hints)
    }

    /// Creates [`DictationOptions`] configured with this model's `strict` and `hints` flags.
    pub fn dictation_options(&self) -> DictationOptions {
        DictationOptions::new()
            .strict(self.strict)
            .accepts_hints(self.hints)
    }
}

// ---- Optional download feature types & single-flight locking ----

/// Progress report emitted during a model download.
#[cfg(feature = "download")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DownloadProgress {
    /// Total bytes written (including any resumed prefix).
    pub bytes_done: u64,
    /// Total expected file size in bytes, when known.
    pub total_bytes: Option<u64>,
}

/// Cloneable, thread-safe handle to cancel an in-progress model download.
///
/// Cancelling keeps any `.part` file on disk so a later download can resume from where it stopped.
#[cfg(feature = "download")]
#[derive(Clone, Default)]
pub struct DownloadCancelHandle {
    cancelled: Arc<AtomicBool>,
}

#[cfg(feature = "download")]
impl DownloadCancelHandle {
    /// Creates a new uncancelled handle.
    pub fn new() -> Self {
        Self::default()
    }

    /// Requests cancellation of the download.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        // Wake any waiter blocked on an in-flight download lock so it notices cancellation promptly.
        let (_, cvar) = in_flight_registry();
        cvar.notify_all();
    }

    /// Returns `true` if [`DownloadCancelHandle::cancel`] has been called.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }
}

#[cfg(feature = "download")]
impl fmt::Debug for DownloadCancelHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DownloadCancelHandle")
            .field("cancelled", &self.is_cancelled())
            .finish()
    }
}

#[cfg(feature = "download")]
type ProgressCallback = Arc<dyn Fn(DownloadProgress) + Send + Sync + 'static>;

/// Options for [`ModelStore::download`].
#[cfg(feature = "download")]
#[derive(Default)]
pub struct DownloadOptions {
    on_progress: Option<ProgressCallback>,
    cancel: Option<DownloadCancelHandle>,
}

#[cfg(feature = "download")]
impl fmt::Debug for DownloadOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DownloadOptions")
            .field("has_progress", &self.on_progress.is_some())
            .field("has_cancel", &self.cancel.is_some())
            .finish()
    }
}

#[cfg(feature = "download")]
impl DownloadOptions {
    /// Creates default download options (no progress callback, no cancel handle).
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a progress callback receiving bytes done and total expected bytes.
    pub fn on_progress<F>(mut self, callback: F) -> Self
    where
        F: Fn(DownloadProgress) + Send + Sync + 'static,
    {
        self.on_progress = Some(Arc::new(callback));
        self
    }

    /// Attaches a [`DownloadCancelHandle`] to abort the download from another thread.
    pub fn cancel_handle(mut self, handle: &DownloadCancelHandle) -> Self {
        self.cancel = Some(handle.clone());
        self
    }

    fn is_cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(DownloadCancelHandle::is_cancelled)
    }

    fn emit_progress(&self, bytes_done: u64, total_bytes: Option<u64>) {
        if let Some(cb) = &self.on_progress {
            let _ = catch_unwind(AssertUnwindSafe(|| {
                cb(DownloadProgress {
                    bytes_done,
                    total_bytes,
                });
            }));
        }
    }
}

/// Single HTTP response returned by a [`HopClient`].
#[cfg(feature = "download")]
pub struct HopResponse {
    /// HTTP status code (for example 200, 206, 302, 416).
    pub status: u16,
    /// Value of the `Content-Range` header, if present.
    pub content_range: Option<String>,
    /// Parsed value of the `Content-Length` header, if present and valid.
    pub content_length: Option<u64>,
    /// Value of the `Location` header for redirect responses, if present.
    pub location: Option<String>,
    /// Streaming response body.
    pub body: Box<dyn Read + Send>,
}

/// Single-hop HTTPS client used by [`ModelStore`] when the `download` feature is enabled.
///
/// Implementations must NOT follow HTTP redirects automatically (redirect validation and hop
/// limits are enforced by [`ModelStore`]) and should honor the connect (15 s) and per-read
/// stall (45 s) timeouts along with `User-Agent: roar-model-download/1` and
/// `Accept-Encoding: identity`.
#[cfg(feature = "download")]
pub trait HopClient: Send + Sync {
    /// Issues one `GET` request to `url` with an optional `Range: bytes=<from>-` header.
    fn get_hop(&self, url: &str, range_from: Option<u64>) -> StoreResult<HopResponse>;
}

/// Default blocking HTTPS [`HopClient`] powered by `ureq` + `rustls`.
#[cfg(feature = "download")]
pub struct UreqHopClient {
    agent: ureq::Agent,
}

#[cfg(feature = "download")]
impl Default for UreqHopClient {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "download")]
impl UreqHopClient {
    /// Creates the default production client (15 s connect, 45 s per-read stall, 0 redirects).
    pub fn new() -> Self {
        let agent = ureq::AgentBuilder::new()
            .redirects(0)
            .timeout_connect(Duration::from_secs(CONNECT_TIMEOUT_SECS))
            .timeout_read(Duration::from_secs(STALL_TIMEOUT_SECS))
            .build();
        Self { agent }
    }

    /// Wraps a caller-configured `ureq::Agent` (for custom TLS roots or test resolvers).
    ///
    /// Callers should configure `redirects(0)` so [`ModelStore`] enforces its own hop rules.
    pub fn from_agent(agent: ureq::Agent) -> Self {
        Self { agent }
    }
}

#[cfg(feature = "download")]
impl HopClient for UreqHopClient {
    fn get_hop(&self, url: &str, range_from: Option<u64>) -> StoreResult<HopResponse> {
        let mut req = self
            .agent
            .get(url)
            .set("User-Agent", DOWNLOAD_USER_AGENT)
            .set("Accept-Encoding", "identity");
        if let Some(from) = range_from {
            req = req.set("Range", &format!("bytes={from}-"));
        }

        let resp = match req.call() {
            Ok(r) => r,
            Err(ureq::Error::Status(_, r)) => r,
            Err(ureq::Error::Transport(e)) => {
                return Err(StoreError::new(
                    StoreErrorKind::Connection,
                    format!("network transfer error: {e}"),
                ));
            }
        };

        let status = resp.status();
        let content_range = resp.header("Content-Range").map(str::to_owned);
        let content_length = resp
            .header("Content-Length")
            .and_then(|v| v.trim().parse::<u64>().ok());
        let location = resp.header("Location").map(str::to_owned);
        let body: Box<dyn Read + Send> = Box::new(resp.into_reader());

        Ok(HopResponse {
            status,
            content_range,
            content_length,
            location,
            body,
        })
    }
}

#[cfg(feature = "download")]
type SpaceChecker = Arc<dyn Fn(&Path) -> io::Result<u64> + Send + Sync>;

#[cfg(feature = "download")]
fn in_flight_registry() -> &'static (Mutex<HashSet<PathBuf>>, Condvar) {
    static REGISTRY: OnceLock<(Mutex<HashSet<PathBuf>>, Condvar)> = OnceLock::new();
    REGISTRY.get_or_init(|| (Mutex::new(HashSet::new()), Condvar::new()))
}

#[cfg(feature = "download")]
struct InFlightGuard {
    key: PathBuf,
}

#[cfg(feature = "download")]
impl InFlightGuard {
    fn acquire(key: PathBuf, options: &DownloadOptions) -> StoreResult<Self> {
        let (lock, cvar) = in_flight_registry();
        let mut active = lock.lock().unwrap_or_else(|e| e.into_inner());
        while active.contains(&key) {
            if options.is_cancelled() {
                return Err(StoreError::new(
                    StoreErrorKind::Cancelled,
                    "download cancelled while waiting for another download of the same file",
                ));
            }
            let (guard, _) = cvar
                .wait_timeout(active, Duration::from_millis(50))
                .unwrap_or_else(|e| e.into_inner());
            active = guard;
        }
        if options.is_cancelled() {
            return Err(StoreError::new(
                StoreErrorKind::Cancelled,
                "download cancelled",
            ));
        }
        active.insert(key.clone());
        Ok(Self { key })
    }
}

#[cfg(feature = "download")]
impl Drop for InFlightGuard {
    fn drop(&mut self) {
        let (lock, cvar) = in_flight_registry();
        let mut active = lock.lock().unwrap_or_else(|e| e.into_inner());
        active.remove(&self.key);
        cvar.notify_all();
    }
}

#[cfg(feature = "download")]
fn is_out_of_space_error(err: &io::Error) -> bool {
    if err.kind() == io::ErrorKind::StorageFull {
        return true;
    }
    #[cfg(unix)]
    if matches!(err.raw_os_error(), Some(28) | Some(122)) {
        // ENOSPC (28) / EDQUOT (122) on Linux/Unix.
        return true;
    }
    #[cfg(windows)]
    if matches!(err.raw_os_error(), Some(39) | Some(112)) {
        // ERROR_HANDLE_DISK_FULL (39) / ERROR_DISK_FULL (112) on Windows.
        return true;
    }
    false
}

/// Manages local model files, catalog resolution, SHA-256 verification, custom models, mirrors,
/// and (with the `download` feature) resumable HTTPS downloads.
pub struct ModelStore {
    dir: PathBuf,
    mirrors: HashMap<String, String>,
    custom: HashMap<String, NormalizedCustom>,
    #[cfg(feature = "download")]
    client: Arc<dyn HopClient>,
    #[cfg(feature = "download")]
    space_checker: SpaceChecker,
}

impl fmt::Debug for ModelStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelStore")
            .field("dir", &self.dir)
            .field("mirrors", &self.mirrors.len())
            .field("custom", &self.custom.len())
            .finish()
    }
}

impl ModelStore {
    /// Creates a new model store targeting `dir` for built-in and downloadable custom models.
    pub fn new(dir: impl AsRef<Path>) -> Self {
        Self {
            dir: dir.as_ref().to_path_buf(),
            mirrors: HashMap::new(),
            custom: HashMap::new(),
            #[cfg(feature = "download")]
            client: Arc::new(UreqHopClient::new()),
            #[cfg(feature = "download")]
            space_checker: Arc::new(|p: &Path| fs4::available_space(p)),
        }
    }

    /// Replaces the single-hop HTTPS client used for downloads (useful for custom TLS roots,
    /// proxies, or deterministic local-TLS testing).
    #[cfg(feature = "download")]
    pub fn with_hop_client(mut self, client: Arc<dyn HopClient>) -> Self {
        self.client = client;
        self
    }

    #[cfg(all(feature = "download", test))]
    pub(crate) fn with_space_checker(mut self, checker: SpaceChecker) -> Self {
        self.space_checker = checker;
        self
    }

    /// Returns the directory where this store places managed model files.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Registers a custom model (HTTPS URL or local path) in this store.
    ///
    /// Re-registering an identical specification is idempotent. Conflicting IDs (including
    /// built-in catalog IDs) or invalid URLs/hashes return [`StoreErrorKind::InvalidModel`].
    pub fn register_custom(&mut self, model: CustomModel) -> StoreResult<()> {
        if !is_valid_model_id(&model.id) {
            return Err(StoreError::new(
                StoreErrorKind::InvalidModel,
                format!("invalid custom model id: '{}'", model.id),
            ));
        }
        if model_find(&model.id).is_ok() {
            return Err(StoreError::new(
                StoreErrorKind::InvalidModel,
                format!(
                    "model id '{}' conflicts with a built-in catalog model",
                    model.id
                ),
            ));
        }

        let name = model
            .name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&model.id)
            .to_owned();

        let source = match model.source {
            CustomSource::Url { url, sha256, size } => {
                let parsed = parse_safe_https_url(&url)?;
                let hash = validate_sha256(&sha256)?;
                if size == Some(0) {
                    return Err(StoreError::new(
                        StoreErrorKind::InvalidModel,
                        "custom model size must be greater than zero",
                    ));
                }
                CustomSource::Url {
                    url: parsed.as_url_string(),
                    sha256: hash,
                    size,
                }
            }
            CustomSource::LocalPath { path, sha256 } => {
                if path.as_os_str().is_empty() {
                    return Err(StoreError::new(
                        StoreErrorKind::InvalidModel,
                        "local model path must not be empty",
                    ));
                }
                let hash = sha256.as_deref().map(validate_sha256).transpose()?;
                CustomSource::LocalPath { path, sha256: hash }
            }
        };

        let normalized = NormalizedCustom {
            id: model.id.clone(),
            name,
            strict: model.strict,
            hints: model.hints,
            source,
        };

        if let Some(existing) = self.custom.get(&model.id) {
            if existing == &normalized {
                return Ok(());
            }
            return Err(StoreError::new(
                StoreErrorKind::InvalidModel,
                format!(
                    "custom model '{}' is already registered with different settings",
                    model.id
                ),
            ));
        }

        self.custom.insert(model.id, normalized);
        Ok(())
    }

    /// Removes a previously registered custom model from this store.
    ///
    /// Never deletes caller-owned local files. Refuses built-in catalog model IDs.
    pub fn unregister_custom(&mut self, id: &str) -> StoreResult<()> {
        if model_find(id).is_ok() {
            return Err(StoreError::new(
                StoreErrorKind::InvalidModel,
                format!("cannot unregister built-in catalog model '{id}'"),
            ));
        }
        self.custom.remove(id);
        self.mirrors.remove(id);
        Ok(())
    }

    /// Sets or clears (`None`) an HTTPS mirror URL for a built-in or custom URL model.
    ///
    /// A mirror never alters a built-in model's pinned file name, expected size, or SHA-256.
    pub fn set_mirror(&mut self, id: &str, url: Option<&str>) -> StoreResult<()> {
        let resolved = self.resolve(id)?;
        if resolved.is_local_path {
            return Err(StoreError::new(
                StoreErrorKind::InvalidModel,
                format!("local-path model '{id}' cannot use a mirror URL"),
            ));
        }
        match url {
            Some(raw) => {
                let parsed = parse_safe_https_url(raw)?;
                self.mirrors.insert(id.to_owned(), parsed.as_url_string());
            }
            None => {
                self.mirrors.remove(id);
            }
        }
        Ok(())
    }

    /// Resolves a built-in catalog model or registered custom model to its metadata and path.
    pub fn resolve(&self, id: &str) -> StoreResult<ResolvedModel> {
        if let Ok(info) = model_find(id) {
            return Ok(self.resolve_builtin(&info));
        }
        if let Some(custom) = self.custom.get(id) {
            return Ok(self.resolve_custom(custom));
        }
        Err(StoreError::new(
            StoreErrorKind::InvalidModel,
            format!("unknown model id '{id}'"),
        ))
    }

    /// Returns the local path where model `id` lives or should be placed.
    pub fn local_path(&self, id: &str) -> StoreResult<PathBuf> {
        Ok(self.resolve(id)?.path)
    }

    /// Verifies that model `id` exists on disk and matches its expected size and SHA-256 digest.
    pub fn verify(&self, id: &str) -> StoreResult<PathBuf> {
        let model = self.resolve(id)?;
        self.verify_resolved(&model)?;
        Ok(model.path)
    }

    /// Ensures model `id` is present and verified on disk, returning its path.
    ///
    /// - If the file is already installed and passes size + SHA-256 verification, returns its
    ///   path immediately without network access.
    /// - For local-path custom models, verifies the caller's file (never downloads).
    /// - When compiled with the `download` feature, downloads (or resumes) the model over HTTPS.
    /// - When compiled without the `download` feature, returns [`StoreErrorKind::DownloadDisabled`]
    ///   with a message naming the exact URL and file name to fetch manually.
    pub fn ensure(&self, id: &str) -> StoreResult<PathBuf> {
        let model = self.resolve(id)?;
        if model.is_local_path {
            self.verify_resolved(&model)?;
            return Ok(model.path);
        }
        if model.path.is_file() && self.verify_resolved(&model).is_ok() {
            return Ok(model.path);
        }

        #[cfg(feature = "download")]
        {
            self.download(id, &DownloadOptions::new())
        }

        #[cfg(not(feature = "download"))]
        {
            let url = model.url.as_deref().unwrap_or("<no url>");
            Err(StoreError::new(
                StoreErrorKind::DownloadDisabled,
                format!(
                    "download feature is not enabled; fetch {url} and save it as {} in {} (or enable the 'download' feature)",
                    model.file_name,
                    self.dir.display()
                ),
            ))
        }
    }

    /// Downloads (or resumes) model `id` over HTTPS, verifies its exact size and SHA-256 digest,
    /// fsyncs the temporary `.part` file, and atomically renames it into place.
    #[cfg(feature = "download")]
    pub fn download(&self, id: &str, options: &DownloadOptions) -> StoreResult<PathBuf> {
        let model = self.resolve(id)?;
        if model.is_local_path {
            return Err(StoreError::new(
                StoreErrorKind::InvalidModel,
                format!("local-path model '{id}' cannot be downloaded"),
            ));
        }
        let target_url = model.url.as_deref().ok_or_else(|| {
            StoreError::new(
                StoreErrorKind::InvalidModel,
                format!("model '{id}' has no download URL"),
            )
        })?;
        let expected_sha = model.sha256.as_deref().ok_or_else(|| {
            StoreError::new(
                StoreErrorKind::InvalidModel,
                format!("model '{id}' has no expected SHA-256"),
            )
        })?;

        fs::create_dir_all(&self.dir).map_err(|e| {
            StoreError::new(
                StoreErrorKind::Io,
                format!("failed to create model directory: {e}"),
            )
        })?;

        // Single-flight per canonical target path so parallel calls never write together.
        let lock_key = fs::canonicalize(&self.dir)
            .unwrap_or_else(|_| self.dir.clone())
            .join(&model.file_name);
        let _guard = InFlightGuard::acquire(lock_key, options)?;

        // Re-check after acquiring the in-flight lock: a parallel caller may have just finished it.
        if model.path.is_file() {
            if self.verify_resolved(&model).is_ok() {
                return Ok(model.path);
            }
            // Corrupt installed target file: remove before re-downloading.
            let _ = fs::remove_file(&model.path);
        }

        let part_path = self.dir.join(format!("{}.part", model.file_name));
        let strict_builtin_hosts = !model.is_custom && !model.is_mirror;

        let had_part_before = part_path
            .metadata()
            .map(|m| m.is_file() && m.len() > 0)
            .unwrap_or(false);

        match self.transfer_once(
            &model,
            target_url,
            expected_sha,
            strict_builtin_hosts,
            &part_path,
            options,
        ) {
            Ok(()) => Ok(model.path),
            Err(err) if err.kind() == StoreErrorKind::Checksum && had_part_before => {
                // Resumed file had a wrong hash: `.part` was already deleted by `transfer_once`;
                // download once more from zero.
                self.transfer_once(
                    &model,
                    target_url,
                    expected_sha,
                    strict_builtin_hosts,
                    &part_path,
                    options,
                )?;
                Ok(model.path)
            }
            Err(err) => Err(err),
        }
    }

    #[cfg(feature = "download")]
    fn check_free_space(&self, remaining: Option<u64>) -> StoreResult<()> {
        let needed = remaining.unwrap_or(0).saturating_add(SPACE_MARGIN_BYTES);
        match (self.space_checker)(&self.dir) {
            Ok(avail) if avail < needed => Err(StoreError::new(
                StoreErrorKind::NotEnoughSpace,
                format!("need at least {needed} bytes free, only {avail} available"),
            )),
            Ok(_) => Ok(()),
            // If the platform cannot report free space, fall back to ENOSPC detection on write.
            Err(_) => Ok(()),
        }
    }

    #[cfg(feature = "download")]
    fn open_with_redirects(
        &self,
        raw_url: &str,
        range_from: Option<u64>,
        strict_builtin_hosts: bool,
        options: &DownloadOptions,
    ) -> StoreResult<HopResponse> {
        let mut current = parse_safe_https_url(raw_url)?;

        for hop in 0..=MAX_REDIRECTS {
            if options.is_cancelled() {
                return Err(StoreError::new(
                    StoreErrorKind::Cancelled,
                    "download cancelled",
                ));
            }
            if strict_builtin_hosts && !is_allowed_builtin_host(&current.host) {
                return Err(StoreError::server_status(
                    None,
                    format!("host '{}' is not allowed for built-in models", current.host),
                ));
            }

            let resp = self.client.get_hop(&current.as_url_string(), range_from)?;
            match resp.status {
                200 | 206 | 416 => return Ok(resp),
                301 | 302 | 303 | 307 | 308 => {
                    if hop == MAX_REDIRECTS {
                        return Err(StoreError::server_status(
                            Some(resp.status),
                            format!("exceeded maximum of {MAX_REDIRECTS} redirects"),
                        ));
                    }
                    let loc = resp.location.as_deref().ok_or_else(|| {
                        StoreError::server_status(
                            Some(resp.status),
                            "redirect response missing Location header",
                        )
                    })?;
                    current = resolve_redirect_url(&current, loc)?;
                }
                code => {
                    return Err(StoreError::server_status(
                        Some(code),
                        format!("unexpected HTTP status {code}"),
                    ));
                }
            }
        }

        Err(StoreError::server_status(
            None,
            format!("exceeded maximum of {MAX_REDIRECTS} redirects"),
        ))
    }

    #[cfg(feature = "download")]
    fn transfer_once(
        &self,
        model: &ResolvedModel,
        target_url: &str,
        expected_sha: &str,
        strict_builtin_hosts: bool,
        part_path: &Path,
        options: &DownloadOptions,
    ) -> StoreResult<()> {
        if options.is_cancelled() {
            return Err(StoreError::new(
                StoreErrorKind::Cancelled,
                "download cancelled",
            ));
        }

        let pinned_size = model.size;
        let mut resume_from: u64 = match fs::metadata(part_path) {
            Ok(meta) if meta.is_file() => meta.len(),
            _ => 0,
        };

        if let Some(sz) = pinned_size {
            if resume_from > sz {
                let _ = fs::remove_file(part_path);
                resume_from = 0;
            }
            self.check_free_space(Some(sz.saturating_sub(resume_from)))?;
        } else {
            self.check_free_space(None)?;
        }

        // Re-hash any existing partial file on disk before resuming.
        let mut hasher = Sha256::new();
        if resume_from > 0 {
            let mut existing = File::open(part_path).map_err(|e| {
                StoreError::new(StoreErrorKind::Io, format!("failed to read part file: {e}"))
            })?;
            let mut buf = vec![0_u8; IO_BUF_LEN];
            let mut hashed: u64 = 0;
            loop {
                if options.is_cancelled() {
                    return Err(StoreError::new(
                        StoreErrorKind::Cancelled,
                        "download cancelled",
                    ));
                }
                let n = existing.read(&mut buf).map_err(|e| {
                    StoreError::new(StoreErrorKind::Io, format!("failed to hash part file: {e}"))
                })?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
                hashed += n as u64;
            }
            resume_from = hashed;
        }

        let mut resp = self.open_with_redirects(
            target_url,
            (resume_from > 0).then_some(resume_from),
            strict_builtin_hosts,
            options,
        )?;

        if resume_from > 0 {
            let bad_resume = match resp.status {
                416 => pinned_size.is_some_and(|sz| resume_from < sz),
                206 => Self::validate_resume_range(
                    resp.content_range.as_deref(),
                    resume_from,
                    pinned_size,
                )
                .is_err(),
                _ => false,
            };
            if bad_resume {
                drop(resp);
                let _ = fs::remove_file(part_path);
                resume_from = 0;
                hasher = Sha256::new();
                resp = self.open_with_redirects(target_url, None, strict_builtin_hosts, options)?;
            }
        }

        let mut done: u64;
        let expected_total: Option<u64>;
        let append_mode: bool;

        match resp.status {
            416 => {
                if resume_from == 0 {
                    return Err(StoreError::server_status(
                        Some(416),
                        "server returned 416 with no local partial file",
                    ));
                }
                // File on disk is already complete; verify SHA-256, fsync, and rename.
                let actual_sha = hex_encode(&hasher.finalize());
                if actual_sha != expected_sha {
                    let _ = fs::remove_file(part_path);
                    return Err(StoreError::new(
                        StoreErrorKind::Checksum,
                        "resumed file SHA-256 mismatch after 416",
                    ));
                }
                {
                    let f = OpenOptions::new()
                        .write(true)
                        .open(part_path)
                        .map_err(|e| {
                            StoreError::new(
                                StoreErrorKind::Io,
                                format!("failed to open part file for fsync: {e}"),
                            )
                        })?;
                    f.sync_all().map_err(|e| {
                        StoreError::new(StoreErrorKind::Io, format!("fsync failed: {e}"))
                    })?;
                }
                fs::rename(part_path, &model.path).map_err(|e| {
                    StoreError::new(
                        StoreErrorKind::Io,
                        format!("atomic rename into place failed: {e}"),
                    )
                })?;
                options.emit_progress(resume_from, Some(resume_from));
                return Ok(());
            }
            200 => {
                // Full response: even if we asked to resume, restart cleanly from zero.
                done = 0;
                hasher = Sha256::new();
                append_mode = false;
                if let Some(sz) = pinned_size {
                    if let Some(cl) = resp.content_length {
                        if cl != sz {
                            return Err(StoreError::server_status(
                                Some(200),
                                format!("Content-Length {cl} does not match pinned size {sz}"),
                            ));
                        }
                    }
                    expected_total = Some(sz);
                } else {
                    expected_total = resp.content_length.filter(|&cl| cl > 0);
                }
            }
            206 => {
                if resume_from == 0 {
                    return Err(StoreError::server_status(
                        Some(206),
                        "received unexpected 206 Partial Content without a Range request",
                    ));
                }
                let total = Self::validate_resume_range(
                    resp.content_range.as_deref(),
                    resume_from,
                    pinned_size,
                )?;
                expected_total = Some(total);
                done = resume_from;
                append_mode = true;
            }
            code => {
                return Err(StoreError::server_status(
                    Some(code),
                    format!("unexpected HTTP status {code}"),
                ));
            }
        }

        if let Some(total) = expected_total {
            self.check_free_space(Some(total.saturating_sub(done)))?;
        }

        let mut out_file = if append_mode {
            OpenOptions::new().append(true).open(part_path)
        } else {
            OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(part_path)
        }
        .map_err(|e| {
            let kind = if is_out_of_space_error(&e) {
                StoreErrorKind::NotEnoughSpace
            } else {
                StoreErrorKind::Io
            };
            StoreError::new(kind, format!("failed to open part file: {e}"))
        })?;

        let mut buf = vec![0_u8; IO_BUF_LEN];
        loop {
            if options.is_cancelled() {
                let _ = out_file.flush();
                return Err(StoreError::new(
                    StoreErrorKind::Cancelled,
                    "download cancelled",
                ));
            }
            let n = match resp.body.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    let _ = out_file.flush();
                    return Err(StoreError::new(
                        StoreErrorKind::Connection,
                        format!("download read failed: {e}"),
                    ));
                }
            };

            let next_done = done.saturating_add(n as u64);
            if let Some(total) = expected_total {
                if next_done > total {
                    return Err(StoreError::server_status(
                        Some(resp.status),
                        format!("response body exceeded expected size of {total} bytes"),
                    ));
                }
            }

            if let Err(e) = out_file.write_all(&buf[..n]) {
                let kind = if is_out_of_space_error(&e) {
                    StoreErrorKind::NotEnoughSpace
                } else {
                    StoreErrorKind::Io
                };
                return Err(StoreError::new(
                    kind,
                    format!("failed to write part file: {e}"),
                ));
            }
            hasher.update(&buf[..n]);
            done = next_done;
            options.emit_progress(done, expected_total);
        }

        if options.is_cancelled() {
            let _ = out_file.flush();
            return Err(StoreError::new(
                StoreErrorKind::Cancelled,
                "download cancelled",
            ));
        }

        if done == 0 || expected_total.is_some_and(|total| done < total) {
            let _ = out_file.flush();
            return Err(StoreError::new(
                StoreErrorKind::Connection,
                format!(
                    "download ended early at {done} bytes (expected {:?})",
                    expected_total
                ),
            ));
        }

        out_file.sync_all().map_err(|e| {
            let kind = if is_out_of_space_error(&e) {
                StoreErrorKind::NotEnoughSpace
            } else {
                StoreErrorKind::Io
            };
            StoreError::new(kind, format!("failed to fsync part file: {e}"))
        })?;
        drop(out_file);

        if let Some(sz) = pinned_size {
            if done != sz {
                let _ = fs::remove_file(part_path);
                return Err(StoreError::new(
                    StoreErrorKind::Checksum,
                    format!("downloaded size {done} does not match expected {sz}"),
                ));
            }
        }
        let actual_sha = hex_encode(&hasher.finalize());
        if actual_sha != expected_sha {
            let _ = fs::remove_file(part_path);
            return Err(StoreError::new(
                StoreErrorKind::Checksum,
                "downloaded file SHA-256 digest mismatch",
            ));
        }

        fs::rename(part_path, &model.path).map_err(|e| {
            StoreError::new(
                StoreErrorKind::Io,
                format!("atomic rename into place failed: {e}"),
            )
        })?;

        Ok(())
    }

    #[cfg(feature = "download")]
    fn validate_resume_range(
        content_range: Option<&str>,
        resume_from: u64,
        pinned_size: Option<u64>,
    ) -> StoreResult<u64> {
        let cr_header = content_range.ok_or_else(|| {
            StoreError::server_status(
                Some(206),
                "206 Partial Content response missing Content-Range header",
            )
        })?;
        let cr = parse_content_range(cr_header).ok_or_else(|| {
            StoreError::server_status(
                Some(206),
                format!("malformed Content-Range header: '{cr_header}'"),
            )
        })?;
        if cr.start != resume_from {
            return Err(StoreError::server_status(
                Some(206),
                format!(
                    "Content-Range start {} does not match requested offset {resume_from}",
                    cr.start
                ),
            ));
        }
        if let Some(sz) = pinned_size {
            if cr.total != sz {
                return Err(StoreError::server_status(
                    Some(206),
                    format!(
                        "Content-Range total {} does not match pinned size {sz}",
                        cr.total
                    ),
                ));
            }
            Ok(sz)
        } else if cr.total <= resume_from {
            Err(StoreError::server_status(
                Some(206),
                format!(
                    "Content-Range total {} is not greater than offset {resume_from}",
                    cr.total
                ),
            ))
        } else {
            Ok(cr.total)
        }
    }

    fn resolve_builtin(&self, info: &ModelInfo) -> ResolvedModel {
        let mirror = self.mirrors.get(info.id).cloned();
        let is_mirror = mirror.is_some();
        let url = mirror.unwrap_or_else(|| info.url.to_owned());
        ResolvedModel {
            id: info.id.to_owned(),
            name: info.name.to_owned(),
            file_name: info.file_name.to_owned(),
            path: self.dir.join(info.file_name),
            url: Some(url),
            size: Some(info.size),
            sha256: Some(info.sha256.to_ascii_lowercase()),
            strict: info.strict,
            hints: info.hints,
            is_custom: false,
            is_local_path: false,
            is_mirror,
        }
    }

    fn resolve_custom(&self, custom: &NormalizedCustom) -> ResolvedModel {
        match &custom.source {
            CustomSource::Url { url, sha256, size } => {
                let file_name = format!("custom-{}-{}.gguf", custom.id, &sha256[..16]);
                let mirror = self.mirrors.get(&custom.id).cloned();
                let is_mirror = mirror.is_some();
                let effective_url = mirror.unwrap_or_else(|| url.clone());
                ResolvedModel {
                    id: custom.id.clone(),
                    name: custom.name.clone(),
                    path: self.dir.join(&file_name),
                    file_name,
                    url: Some(effective_url),
                    size: *size,
                    sha256: Some(sha256.clone()),
                    strict: custom.strict,
                    hints: custom.hints,
                    is_custom: true,
                    is_local_path: false,
                    is_mirror,
                }
            }
            CustomSource::LocalPath { path, sha256 } => {
                let file_name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(&custom.id)
                    .to_owned();
                ResolvedModel {
                    id: custom.id.clone(),
                    name: custom.name.clone(),
                    file_name,
                    path: path.clone(),
                    url: None,
                    size: None,
                    sha256: sha256.clone(),
                    strict: custom.strict,
                    hints: custom.hints,
                    is_custom: true,
                    is_local_path: true,
                    is_mirror: false,
                }
            }
        }
    }

    fn verify_resolved(&self, model: &ResolvedModel) -> StoreResult<()> {
        let meta = match fs::metadata(&model.path) {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                let hint = match &model.url {
                    Some(u) => format!(
                        "model '{}' not found at {} (fetch {u} and save as {})",
                        model.id,
                        model.path.display(),
                        model.file_name
                    ),
                    None => format!(
                        "local model '{}' not found at {}",
                        model.id,
                        model.path.display()
                    ),
                };
                return Err(StoreError::new(StoreErrorKind::NotFound, hint));
            }
            Err(e) => {
                return Err(StoreError::new(
                    StoreErrorKind::Io,
                    format!("cannot read model metadata: {e}"),
                ));
            }
        };

        if !meta.is_file() {
            return Err(StoreError::new(
                StoreErrorKind::InvalidModel,
                format!("model path is not a regular file: {}", model.path.display()),
            ));
        }

        let file_len = meta.len();
        if let Some(expected_size) = model.size {
            if file_len != expected_size {
                return Err(StoreError::new(
                    StoreErrorKind::Checksum,
                    format!(
                        "size mismatch for '{}': found {file_len} bytes, expected {expected_size}",
                        model.id
                    ),
                ));
            }
        } else if file_len == 0 {
            return Err(StoreError::new(
                StoreErrorKind::Checksum,
                format!("model file '{}' is empty", model.id),
            ));
        }

        if let Some(expected_sha) = &model.sha256 {
            let (read_len, actual_sha) = sha256_file(&model.path).map_err(|e| {
                StoreError::new(
                    StoreErrorKind::Io,
                    format!("failed to hash model file: {e}"),
                )
            })?;
            if let Some(expected_size) = model.size {
                if read_len != expected_size {
                    return Err(StoreError::new(
                        StoreErrorKind::Checksum,
                        format!(
                            "size mismatch for '{}': read {read_len} bytes, expected {expected_size}",
                            model.id
                        ),
                    ));
                }
            }
            if actual_sha != *expected_sha {
                return Err(StoreError::new(
                    StoreErrorKind::Checksum,
                    format!("SHA-256 mismatch for model '{}'", model.id),
                ));
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_validation_enforces_https_default_port_no_creds() {
        assert!(parse_safe_https_url("https://huggingface.co/a/b.gguf").is_ok());
        assert!(parse_safe_https_url("https://huggingface.co:443/a/b.gguf").is_ok());
        assert!(parse_safe_https_url("http://huggingface.co/a/b.gguf").is_err());
        assert!(parse_safe_https_url("https://huggingface.co:8443/a/b.gguf").is_err());
        assert!(parse_safe_https_url("https://user:pass@huggingface.co/a/b.gguf").is_err());
        assert!(parse_safe_https_url("https://user@huggingface.co/a/b.gguf").is_err());
        assert!(parse_safe_https_url("https:///no-host").is_err());
        assert!(parse_safe_https_url("ftp://example.com/a").is_err());
    }

    #[cfg(feature = "download")]
    #[test]
    fn space_check_returns_not_enough_space_error() {
        let dir = std::env::temp_dir().join(format!(
            "roar-space-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::create_dir_all(&dir);
        let mut store = ModelStore::new(&dir).with_space_checker(Arc::new(|_| Ok(1024)));
        let hash = "a".repeat(64);
        store
            .register_custom(
                CustomModel::from_url("space-model", "https://mirror.example.com/m.gguf", hash)
                    .size(4096),
            )
            .unwrap();
        let err = store
            .download("space-model", &DownloadOptions::new())
            .unwrap_err();
        assert_eq!(err.kind(), StoreErrorKind::NotEnoughSpace);
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "download")]
    #[test]
    fn allowed_builtin_hosts_match_model_pin() {
        assert!(is_allowed_builtin_host("huggingface.co"));
        assert!(is_allowed_builtin_host("cas-bridge.xethub.hf.co"));
        assert!(is_allowed_builtin_host("cdn-lfs.cdn.hf.co"));
        assert!(!is_allowed_builtin_host(".cdn.hf.co"));
        assert!(!is_allowed_builtin_host("evil.example.com"));
        assert!(!is_allowed_builtin_host("huggingface.co.evil.com"));
    }
}
