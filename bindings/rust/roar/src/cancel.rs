use core::ptr::NonNull;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;

use crate::check_abi;
use crate::error::{Error, Result};

struct CancellerInner {
    ptr: NonNull<roar_sys::roar_canceller>,
    next_id: AtomicI64,
}

// SAFETY: `roar_canceller` uses an internal atomic job id; `roar.h` explicitly allows
// calling `roar_cancel` from any thread while a transcription runs, and `Arc` guarantees
// `roar_canceller_free` is called only after the last reference is dropped.
unsafe impl Send for CancellerInner {}
// SAFETY: Shared references only call `roar_cancel` (thread-safe per `roar.h`) and touch
// `next_id` (an `AtomicI64`). Destruction happens exclusively in `Drop` when the last `Arc` ends.
unsafe impl Sync for CancellerInner {}

impl Drop for CancellerInner {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was created by `roar_canceller_create` and this `Drop` runs
        // only once the last `Arc<CancellerInner>` (including any active run) has been released.
        unsafe { roar_sys::roar_canceller_free(self.ptr.as_ptr()) };
    }
}

/// Thread-safe handle used to cancel a numbered transcription job.
///
/// Cloning a `Canceller` produces another handle to the same underlying native
/// canceller, so one clone can be passed to [`RunOptions::canceller`](crate::RunOptions::canceller)
/// while another is moved to a different thread to call [`Canceller::cancel`].
///
/// # Responsiveness
///
/// Cancellation is polled between encoder and decoder steps, not inside the encoder pass.
/// Cancelling before a run starts returns immediately, and cancelling during decoding returns
/// in milliseconds; cancelling early in a piece on CPU typically takes 2 to 3 seconds (up to
/// about 6 seconds on a busy machine) while the active encoder pass completes.
///
/// Note that the native canceller remembers only the most recently cancelled job number.
/// Use distinct non-zero job numbers (or [`Canceller::next_job`]) and do not share one
/// canceller across concurrent runs that might overwrite each other's cancelled job id.
#[derive(Clone)]
pub struct Canceller {
    inner: Arc<CancellerInner>,
}

impl std::fmt::Debug for Canceller {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Canceller").finish_non_exhaustive()
    }
}

impl Canceller {
    /// Allocates a new native canceller.
    pub fn new() -> Result<Self> {
        check_abi()?;
        // SAFETY: `roar_canceller_create` takes no arguments and returns a newly allocated
        // `roar_canceller` or null on OOM.
        let raw = unsafe { roar_sys::roar_canceller_create() };
        let ptr = NonNull::new(raw).ok_or_else(|| Error::oom("roar_canceller_create failed"))?;
        Ok(Self {
            inner: Arc::new(CancellerInner {
                ptr,
                next_id: AtomicI64::new(1),
            }),
        })
    }

    /// Generates a fresh, non-zero job number for this canceller.
    pub fn next_job(&self) -> i64 {
        let mut id = self.inner.next_id.fetch_add(1, Ordering::Relaxed);
        if id == 0 {
            id = self.inner.next_id.fetch_add(1, Ordering::Relaxed);
        }
        id
    }

    /// Requests cancellation of the given non-zero `job`.
    ///
    /// May be called from any thread before or during a transcription run.
    /// Passing `0` has no effect (job numbers are never `0`).
    pub fn cancel(&self, job: i64) {
        // SAFETY: `self.inner.ptr` is kept alive by `self.inner: Arc<CancellerInner>` and
        // `roar_cancel` is documented as thread-safe in `roar.h`.
        unsafe { roar_sys::roar_cancel(self.inner.ptr.as_ptr(), job) };
    }

    pub(crate) fn as_raw(&self) -> *mut roar_sys::roar_canceller {
        self.inner.ptr.as_ptr()
    }
}
