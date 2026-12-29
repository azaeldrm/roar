//! Native logging hook for Roar status and timing messages.
//!
//! Roar never passes spoken transcript words to its log callback.

use core::ffi::{c_char, c_void, CStr};
use core::ptr;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex, RwLock};

use crate::check_abi;
use crate::error::Result;

/// Severity level of a Roar log line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LogLevel {
    /// Informational status or timing message.
    Info,
    /// Warning or recoverable failure message.
    Warn,
    /// An unrecognized log level returned by a newer native library.
    Unknown(i32),
}

impl LogLevel {
    fn from_raw(raw: roar_sys::roar_log_level) -> Self {
        match raw {
            roar_sys::ROAR_LOG_INFO => Self::Info,
            roar_sys::ROAR_LOG_WARN => Self::Warn,
            other => Self::Unknown(other),
        }
    }
}

type LogCallback = Arc<dyn Fn(LogLevel, &str) + Send + Sync + 'static>;

/// Serializes `set_handler` and `clear_handler` so updates to `HANDLER` and `roar_log_set`
/// cannot interleave. Never acquired by `log_trampoline`.
static SET_LOCK: Mutex<()> = Mutex::new(());
static HANDLER: RwLock<Option<LogCallback>> = RwLock::new(None);

unsafe extern "C" fn log_trampoline(
    level: roar_sys::roar_log_level,
    line: *const c_char,
    _user: *mut c_void,
) {
    // Catch all panics so unwinding never crosses the C ABI boundary.
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if line.is_null() {
            return;
        }
        // SAFETY: `line` is a non-null NUL-terminated C string valid for this callback call.
        let message = unsafe { CStr::from_ptr(line) }.to_string_lossy();
        let cb = {
            let guard = HANDLER.read().unwrap_or_else(|e| e.into_inner());
            guard.clone()
        };
        if let Some(cb) = cb {
            cb(LogLevel::from_raw(level), &message);
        }
    }));
}

/// Installs a process-wide handler for Roar's log lines.
///
/// Because Roar invokes the registered function pointer outside its internal lock,
/// this wrapper installs a static trampoline with `user = NULL` and keeps the Rust
/// callback alive via an `Arc` for the full duration of any in-flight call.
/// Panics inside `handler` are caught and suppressed before returning to C.
pub fn set_handler<F>(handler: F) -> Result<()>
where
    F: Fn(LogLevel, &str) + Send + Sync + 'static,
{
    check_abi()?;
    let new_cb: LogCallback = Arc::new(handler);
    let prev = {
        let _set_guard = SET_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = {
            let mut guard = HANDLER.write().unwrap_or_else(|e| e.into_inner());
            guard.replace(new_cb)
        };
        // SAFETY: `log_trampoline` has static lifetime, catches all panics, and expects `user = NULL`.
        unsafe { roar_sys::roar_log_set(Some(log_trampoline), ptr::null_mut()) };
        prev
    };
    drop(prev);
    Ok(())
}

/// Removes any installed log handler so native log lines are dropped.
pub fn clear_handler() -> Result<()> {
    check_abi()?;
    let prev = {
        let _set_guard = SET_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: Clearing the callback with `None` and `NULL` is documented as safe in `roar.h`.
        unsafe { roar_sys::roar_log_set(None, ptr::null_mut()) };
        let mut guard = HANDLER.write().unwrap_or_else(|e| e.into_inner());
        guard.take()
    };
    drop(prev);
    Ok(())
}
