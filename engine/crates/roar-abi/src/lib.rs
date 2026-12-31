//! Platform-neutral C ABI (`ROAR_ABI_VERSION = 1`, Draft 6 engine contract) matching `core/include/roar.h`.

pub mod audio;
pub mod catalog;
pub mod engine;
#[cfg(feature = "jni")]
pub mod jni;
pub mod live;
pub mod log;
pub mod types;

use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicI64, Ordering};

pub use engine::{
    roar_active_route, roar_cancel, roar_get_model_info, roar_hardware_listener_set,
    roar_is_hardware_yielded, roar_is_supported, roar_load, roar_options_init, roar_result_free,
    roar_result_init, roar_resume, roar_transcribe, roar_transcribe_params_init, roar_unload,
    roar_verify_model, roar_yield, RoarEngine,
};
pub use live::RoarLive;
pub use types::*;

const MAX_JS_EXACT_JOB: i64 = (1i64 << 53) - 1;
static NEXT_JOB: AtomicI64 = AtomicI64::new(1);

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

pub(crate) fn sanitize_cstring(s: &str) -> CString {
    CString::new(s).unwrap_or_else(|_| CString::new(s.replace('\0', " ")).unwrap())
}

pub(crate) fn set_last_error(msg: impl AsRef<str>) {
    let cs = sanitize_cstring(msg.as_ref());
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = cs;
    });
}

pub(crate) fn clear_last_error() {
    LAST_ERROR.with(|slot| {
        let mut s = slot.borrow_mut();
        if !s.as_bytes().is_empty() {
            *s = CString::new("").unwrap();
        }
    });
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_abi_version() -> i32 {
    ROAR_ABI_VERSION
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_status_name(status: i32) -> *const c_char {
    let bytes: &'static [u8] = match status {
        ROAR_OK => b"OK\0",
        ROAR_ERR_INVALID_USE => b"INVALID_USE\0",
        ROAR_ERR_OUT_OF_MEMORY => b"OUT_OF_MEMORY\0",
        ROAR_ERR_MODEL_INVALID => b"MODEL_INVALID\0",
        ROAR_ERR_HARDWARE_FAILED => b"HARDWARE_FAILED\0",
        ROAR_ERR_NPU_BUSY => b"NPU_BUSY\0",
        ROAR_ERR_ENGINE_BUSY => b"ENGINE_BUSY\0",
        ROAR_ERR_CANCELLED => b"CANCELLED\0",
        ROAR_ERR_TIMEOUT => b"TIMEOUT\0",
        ROAR_ERR_INPUT => b"INPUT\0",
        ROAR_ERR_INPUT_TOO_LONG => b"INPUT_TOO_LONG\0",
        ROAR_ERR_PERMISSION => b"PERMISSION\0",
        ROAR_ERR_INTERNAL => b"INTERNAL\0",
        _ => b"UNKNOWN\0",
    };
    bytes.as_ptr() as *const c_char
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_string_free(s: *mut c_char) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !s.is_null() {
            unsafe {
                drop(CString::from_raw(s));
            }
        }
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_next_job() -> i64 {
    catch_unwind(AssertUnwindSafe(|| {
        NEXT_JOB
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                if cur >= MAX_JS_EXACT_JOB || cur <= 0 {
                    Some(1)
                } else {
                    Some(cur + 1)
                }
            })
            .unwrap_or(1)
    }))
    .unwrap_or(1)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_last_error() -> *const c_char {
    catch_unwind(AssertUnwindSafe(|| {
        LAST_ERROR.with(|slot| slot.borrow().as_ptr())
    }))
    .unwrap_or(c"".as_ptr())
}
