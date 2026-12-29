use std::ffi::{c_void, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use crate::types::{RoarLogFn, ROAR_LOG_INFO, ROAR_LOG_WARN};

struct LogState {
    func: Option<RoarLogFn>,
    user: usize,
}

// Rust statics never run `Drop`, so this mutex is never destroyed on process teardown.
static LOG_ENABLED: AtomicBool = AtomicBool::new(false);
static LOG_STATE: Mutex<LogState> = Mutex::new(LogState {
    func: None,
    user: 0,
});

#[inline]
pub fn log_enabled() -> bool {
    LOG_ENABLED.load(Ordering::Acquire)
}

pub fn log_line(level: i32, msg: &str) {
    if !log_enabled() {
        return;
    }
    let (func, user) = match LOG_STATE.lock() {
        Ok(guard) => (guard.func, guard.user),
        Err(poisoned) => {
            let guard = poisoned.into_inner();
            (guard.func, guard.user)
        }
    };
    let Some(f) = func else {
        return;
    };
    let Ok(cstr) = CString::new(msg.replace('\0', " ")) else {
        return;
    };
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
        let mut guard = match LOG_STATE.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.func = func;
        guard.user = user as usize;
        LOG_ENABLED.store(func.is_some(), Ordering::Release);
    }));
}
