use std::cell::Cell;
use std::ffi::{c_void, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

use crate::types::{RoarLogFn, ROAR_LOG_INFO, ROAR_LOG_WARN};

struct LogInner {
    func: Option<RoarLogFn>,
    user: usize,
    active_callbacks: usize,
}

struct LogState {
    inner: Mutex<LogInner>,
    cv: Condvar,
}

thread_local! {
    static LOG_CALLBACK_DEPTH: Cell<u32> = const { Cell::new(0) };
}

// Leaked OnceLock<LogState> never runs `Drop` on process teardown.
// Re-entrant calls to `roar_log_set` from inside a log callback update immediately without
// deadlocking, while external callers wait until in-flight callbacks complete.
static LOG_ENABLED: AtomicBool = AtomicBool::new(false);

fn log_state() -> &'static LogState {
    static LOG_STATE: OnceLock<LogState> = OnceLock::new();
    LOG_STATE.get_or_init(|| LogState {
        inner: Mutex::new(LogInner {
            func: None,
            user: 0,
            active_callbacks: 0,
        }),
        cv: Condvar::new(),
    })
}

struct CallbackGuard;

impl Drop for CallbackGuard {
    fn drop(&mut self) {
        LOG_CALLBACK_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        let st = log_state();
        let mut guard = st.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.active_callbacks = guard.active_callbacks.saturating_sub(1);
        if guard.active_callbacks == 0 {
            st.cv.notify_all();
        }
    }
}

#[inline]
pub fn log_enabled() -> bool {
    LOG_ENABLED.load(Ordering::Acquire)
}

pub fn log_line(level: i32, msg: &str) {
    if !log_enabled() {
        return;
    }
    let Ok(cstr) = CString::new(msg.replace('\0', " ")) else {
        return;
    };
    let (func, user) = {
        let mut guard = log_state().inner.lock().unwrap_or_else(|p| p.into_inner());
        let Some(f) = guard.func else {
            return;
        };
        guard.active_callbacks += 1;
        (f, guard.user)
    };
    LOG_CALLBACK_DEPTH.with(|d| d.set(d.get() + 1));
    let _guard = CallbackGuard;
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        func(level, cstr.as_ptr(), user as *mut c_void);
    }));
}

#[inline]
pub fn log_info(msg: &str) {
    if log_enabled() {
        log_line(ROAR_LOG_INFO, msg);
    }
}

#[inline]
pub fn log_warn(msg: &str) {
    if log_enabled() {
        log_line(ROAR_LOG_WARN, msg);
    }
}

/// Atomically swaps the global log listener, returning the previous `user` token.
pub(crate) fn swap_log_listener(func: Option<RoarLogFn>, user: *mut c_void) -> usize {
    roar_core::log::register_sink(log_line);
    let st = log_state();
    let mut guard = st.inner.lock().unwrap_or_else(|p| p.into_inner());
    let prev_user = guard.user;
    guard.func = func;
    guard.user = user as usize;
    LOG_ENABLED.store(func.is_some(), Ordering::Release);
    if LOG_CALLBACK_DEPTH.with(Cell::get) == 0 {
        while guard.active_callbacks > 0 {
            guard = st.cv.wait(guard).unwrap_or_else(|p| p.into_inner());
        }
    }
    prev_user
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_log_set(func: Option<RoarLogFn>, user: *mut c_void) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let _ = swap_log_listener(func, user);
    }));
}
