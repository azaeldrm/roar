//! Platform-neutral C ABI (`ABI-2`) matching `core/include/roar.h`.

pub mod audio;
pub mod catalog;
pub mod engine;
#[cfg(feature = "jni")]
pub mod jni;
pub mod live;
pub mod log;
pub mod types;

use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};

pub use live::RoarLive;
pub use types::*;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_abi_version() -> i32 {
    ROAR_ABI_VERSION
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_status_name(status: i32) -> *const c_char {
    let bytes: &'static [u8] = match status {
        ROAR_OK => b"ok\0",
        ROAR_ERR_INVALID_ARG => b"invalid_arg\0",
        ROAR_ERR_OOM => b"oom\0",
        ROAR_ERR_LOAD => b"load\0",
        ROAR_ERR_BACKEND => b"backend\0",
        ROAR_ERR_CANCELLED => b"cancelled\0",
        ROAR_ERR_FAILED => b"failed\0",
        ROAR_ERR_FORMAT => b"format\0",
        _ => b"unknown\0",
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
