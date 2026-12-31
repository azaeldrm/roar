use std::ffi::{c_void, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{OnceLock, RwLock};

use crate::types::{RoarLogFn, ROAR_LOG_INFO, ROAR_LOG_WARN};

struct LogState {
    func: Option<RoarLogFn>,
    user: usize,
}

// Leaked OnceLock<RwLock<LogState>> never runs `Drop` on process teardown.
// Holding the read guard across the callback guarantees `roar_log_set` waits for any
// in-flight callback before returning, eliminating stack `user` pointer races.
static LOG_ENABLED: AtomicBool = AtomicBool::new(false);

fn log_state() -> &'static RwLock<LogState> {
    static LOG_STATE: OnceLock<RwLock<LogState>> = OnceLock::new();
    LOG_STATE.get_or_init(|| RwLock::new(LogState { func: None, user: 0 }))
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
    let guard = match log_state().read() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let Some(f) = guard.func else {
        return;
    };
    let user = guard.user;
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        f(level, cstr.as_ptr(), user as *mut c_void);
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

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_log_set(func: Option<RoarLogFn>, user: *mut c_void) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let mut guard = match log_state().write() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.func = func;
        guard.user = user as usize;
        LOG_ENABLED.store(func.is_some(), Ordering::Release);
    }));
}
