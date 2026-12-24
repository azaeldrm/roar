//! Download options, progress, cancellation, and the single-hop HTTPS client.

use std::fmt;
use std::io::Read;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use super::download::in_flight_registry;
use super::error::{StoreError, StoreErrorKind, StoreResult};

/// Connect timeout in seconds for model downloads.
const CONNECT_TIMEOUT_SECS: u64 = 15;
/// Per-read stall timeout in seconds for model downloads.
const STALL_TIMEOUT_SECS: u64 = 45;
/// User-Agent sent on model download requests (contains no personal/device information).
pub(super) const DOWNLOAD_USER_AGENT: &str = "roar-model-download/1";

/// Progress report emitted during a model download.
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
#[derive(Clone, Default)]
pub struct DownloadCancelHandle {
    cancelled: Arc<AtomicBool>,
}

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

impl fmt::Debug for DownloadCancelHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DownloadCancelHandle")
            .field("cancelled", &self.is_cancelled())
            .finish()
    }
}

type ProgressCallback = Arc<dyn Fn(DownloadProgress) + Send + Sync + 'static>;

/// Options for [`ModelStore::download`].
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

    pub(super) fn is_cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(DownloadCancelHandle::is_cancelled)
    }

    pub(super) fn emit_progress(&self, bytes_done: u64, total_bytes: Option<u64>) {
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
pub trait HopClient: Send + Sync {
    /// Issues one `GET` request to `url` with an optional `Range: bytes=<from>-` header.
    fn get_hop(&self, url: &str, range_from: Option<u64>) -> StoreResult<HopResponse>;
}

/// Default blocking HTTPS [`HopClient`] powered by `ureq` + `rustls`.
pub struct UreqHopClient {
    agent: ureq::Agent,
}

impl Default for UreqHopClient {
    fn default() -> Self {
        Self::new()
    }
}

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
