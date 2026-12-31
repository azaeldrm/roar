//! Pure-Rust zero-dependency JNI bridge (`--features jni`).

pub mod core;
pub mod engine;
pub mod sys;

use std::cell::RefCell;
use std::ffi::{c_char, c_void, CStr, CString};
use std::mem::align_of;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::OnceLock;

use crate::log::swap_log_listener;
#[cfg(not(target_os = "android"))]
use crate::types::ROAR_LOG_WARN;
use sys::{
    jboolean, jbyte, jbyteArray, jint, jlong, jobject, jsize, jstring, table, throw_iae, throw_oom,
    throw_runtime, JNIEnv, JavaVM, JNI_EDETACHED, JNI_OK, JNI_VERSION_1_6,
};

static JAVA_VM: OnceLock<usize> = OnceLock::new();

struct DetachGuard {
    vm: JavaVM,
}

impl Drop for DetachGuard {
    fn drop(&mut self) {
        if !self.vm.is_null() {
            unsafe {
                let vt = &**self.vm;
                let _ = (vt.DetachCurrentThread)(self.vm);
            }
        }
    }
}

thread_local! {
    static DETACH_ON_EXIT: RefCell<Option<DetachGuard>> = const { RefCell::new(None) };
}

pub(crate) fn java_vm() -> Option<JavaVM> {
    let raw = *JAVA_VM.get()?;
    if raw == 0 {
        None
    } else {
        Some(raw as JavaVM)
    }
}

/// Obtains a `JNIEnv` for the current thread, attaching native threads as daemon threads
/// with a thread-local guard that calls `DetachCurrentThread` when the thread exits.
pub(crate) unsafe fn get_env_for_thread() -> Option<JNIEnv> {
    let vm = java_vm()?;
    unsafe {
        let vt = &**vm;
        let mut penv: *mut c_void = ptr::null_mut();
        let rc = (vt.GetEnv)(vm, &mut penv, JNI_VERSION_1_6);
        if rc == JNI_OK && !penv.is_null() {
            return Some(penv as JNIEnv);
        }
        if rc == JNI_EDETACHED {
            let arc = (vt.AttachCurrentThreadAsDaemon)(vm, &mut penv, ptr::null_mut());
            if arc == JNI_OK && !penv.is_null() {
                DETACH_ON_EXIT.with(|slot| {
                    let mut guard = slot.borrow_mut();
                    if guard.is_none() {
                        *guard = Some(DetachGuard { vm });
                    }
                });
                return Some(penv as JNIEnv);
            }
        }
        None
    }
}

/// Stores a `jstring` into `out[0]` if `out` is non-null and has length >= 1.
pub(crate) unsafe fn set_string_array_0(env: JNIEnv, out: sys::jobjectArray, s: &str) {
    if out.is_null() {
        return;
    }
    unsafe {
        let t = table(env);
        if (t.GetArrayLength)(env, out) < 1 {
            return;
        }
        let c = cstring_from_bytes(s.as_bytes());
        let js = (t.NewStringUTF)(env, c.as_ptr());
        if !js.is_null() {
            (t.SetObjectArrayElement)(env, out, 0, js);
            (t.DeleteLocalRef)(env, js);
        }
    }
}

/// Clears `out[0]` to `null` if `out` is non-null and has length >= 1.
pub(crate) unsafe fn clear_string_array_0(env: JNIEnv, out: sys::jobjectArray) {
    if out.is_null() {
        return;
    }
    unsafe {
        let t = table(env);
        if (t.GetArrayLength)(env, out) < 1 {
            return;
        }
        (t.SetObjectArrayElement)(env, out, 0, ptr::null_mut());
    }
}

/// Restores the default platform logger (logcat `"Roar"` on Android, stderr on host),
/// returning the previously installed `user` token.
pub(crate) unsafe fn install_default_logger() -> usize {
    #[cfg(target_os = "android")]
    {
        swap_log_listener(Some(android_log::callback), ptr::null_mut())
    }
    #[cfg(not(target_os = "android"))]
    {
        swap_log_listener(Some(host_log_callback), ptr::null_mut())
    }
}

/// Runs a JNI entry point inside `catch_unwind`, converting panics into `RuntimeException`
/// so unwinding never crosses an `extern "system"` boundary.
#[inline]
pub(crate) unsafe fn jni_guard<R>(env: JNIEnv, fallback: R, f: impl FnOnce() -> R) -> R {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(val) => val,
        Err(_) => {
            if !env.is_null() && unsafe { !(*env).is_null() } {
                unsafe {
                    throw_runtime(env, c"unexpected native exception");
                }
            }
            fallback
        }
    }
}

/// Converts a NUL-terminated UTF-8 byte sequence (stopping at the first NUL byte to match
/// C++ `std::string::c_str()`) into an owned `CString`.
pub(crate) fn cstring_from_bytes(bytes: &[u8]) -> CString {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    // `bytes[..end]` contains no interior NUL bytes.
    CString::new(&bytes[..end]).expect("slice has no interior NUL")
}

/// Reads a `jbyteArray` into `Vec<u8>`. Returns `false` if a Java exception was thrown.
pub(crate) unsafe fn read_bytes(env: JNIEnv, arr: jbyteArray, out: &mut Vec<u8>) -> bool {
    unsafe {
        let t = table(env);
        let len = (t.GetArrayLength)(env, arr);
        if len < 0 {
            return false;
        }
        out.clear();
        out.resize(len as usize, 0);
        if len > 0 {
            (t.GetByteArrayRegion)(env, arr, 0, len, out.as_mut_ptr().cast::<jbyte>());
            if sys::exception_check(env) {
                return false;
            }
        }
        true
    }
}

/// Allocates a Java `byte[]` populated from a byte slice.
pub(crate) unsafe fn bytes_to_java(env: JNIEnv, bytes: &[u8]) -> jbyteArray {
    unsafe {
        if bytes.len() > i32::MAX as usize {
            throw_oom(env, c"text too large");
            return std::ptr::null_mut();
        }
        let t = table(env);
        let out = (t.NewByteArray)(env, bytes.len() as jsize);
        if !out.is_null() && !bytes.is_empty() {
            (t.SetByteArrayRegion)(
                env,
                out,
                0,
                bytes.len() as jsize,
                bytes.as_ptr().cast::<jbyte>(),
            );
        }
        out
    }
}

/// Allocates a Java `byte[]` from a nullable C string pointer.
pub(crate) unsafe fn cstr_to_java_bytes(env: JNIEnv, s: *const c_char) -> jbyteArray {
    if s.is_null() {
        return std::ptr::null_mut();
    }
    let bytes = unsafe { CStr::from_ptr(s).to_bytes() };
    unsafe { bytes_to_java(env, bytes) }
}

/// RAII guard calling `ReleaseStringUTFChars` on drop.
pub(crate) struct UtfCharsGuard {
    env: JNIEnv,
    str_obj: jstring,
    chars: *const c_char,
}

impl UtfCharsGuard {
    pub(crate) unsafe fn get(env: JNIEnv, str_obj: jstring) -> Option<Self> {
        let chars = unsafe { (table(env).GetStringUTFChars)(env, str_obj, std::ptr::null_mut()) };
        if chars.is_null() {
            return None;
        }
        Some(Self {
            env,
            str_obj,
            chars,
        })
    }

    pub(crate) fn as_ptr(&self) -> *const c_char {
        self.chars
    }

    pub(crate) fn is_empty(&self) -> bool {
        unsafe { *self.chars == 0 }
    }
}

impl Drop for UtfCharsGuard {
    fn drop(&mut self) {
        if !self.chars.is_null() {
            unsafe {
                (table(self.env).ReleaseStringUTFChars)(self.env, self.str_obj, self.chars);
            }
        }
    }
}

static EMPTY_I16: i16 = 0;
static EMPTY_F32: f32 = 0.0;

pub(crate) unsafe fn direct_pcm16(env: JNIEnv, buf: jobject) -> Option<(*const i16, jlong)> {
    unsafe {
        if buf.is_null() {
            throw_iae(env, c"null pcm buffer");
            return None;
        }
        let t = table(env);
        let cap = (t.GetDirectBufferCapacity)(env, buf);
        if cap < 0 {
            throw_iae(env, c"pcm must be a direct ByteBuffer");
            return None;
        }
        if cap == 0 {
            return Some((&EMPTY_I16, 0));
        }
        let addr = (t.GetDirectBufferAddress)(env, buf);
        if addr.is_null() {
            throw_iae(env, c"pcm must be a direct ByteBuffer");
            return None;
        }
        if !(addr as usize).is_multiple_of(align_of::<i16>()) {
            throw_iae(env, c"unaligned pcm buffer");
            return None;
        }
        Some((addr.cast::<i16>(), cap / 2))
    }
}

pub(crate) unsafe fn direct_float_ro(env: JNIEnv, buf: jobject) -> Option<(*const f32, jlong)> {
    unsafe {
        if buf.is_null() {
            throw_iae(env, c"null float buffer");
            return None;
        }
        let t = table(env);
        let cap = (t.GetDirectBufferCapacity)(env, buf);
        if cap < 0 {
            throw_iae(env, c"buffer must be a direct FloatBuffer");
            return None;
        }
        if cap == 0 {
            return Some((&EMPTY_F32, 0));
        }
        let addr = (t.GetDirectBufferAddress)(env, buf);
        if addr.is_null() {
            throw_iae(env, c"buffer must be a direct FloatBuffer");
            return None;
        }
        if !(addr as usize).is_multiple_of(align_of::<f32>()) {
            throw_iae(env, c"unaligned float buffer");
            return None;
        }
        Some((addr.cast::<f32>(), cap))
    }
}

pub(crate) unsafe fn direct_float_rw(env: JNIEnv, buf: jobject) -> Option<(*mut f32, jlong)> {
    unsafe {
        if buf.is_null() {
            throw_iae(env, c"null float buffer");
            return None;
        }
        let t = table(env);
        let cap = (t.GetDirectBufferCapacity)(env, buf);
        if cap < 0 {
            throw_iae(env, c"buffer must be a direct FloatBuffer");
            return None;
        }
        if cap == 0 {
            return Some((std::ptr::NonNull::<f32>::dangling().as_ptr(), 0));
        }
        let addr = (t.GetDirectBufferAddress)(env, buf);
        if addr.is_null() {
            throw_iae(env, c"buffer must be a direct FloatBuffer");
            return None;
        }
        if !(addr as usize).is_multiple_of(align_of::<f32>()) {
            throw_iae(env, c"unaligned float buffer");
            return None;
        }
        Some((addr.cast::<f32>(), cap))
    }
}

#[inline]
pub(crate) fn to_jbool(b: bool) -> jboolean {
    if b {
        sys::JNI_TRUE
    } else {
        sys::JNI_FALSE
    }
}

#[cfg(target_os = "android")]
mod android_log {
    use std::ffi::c_char;

    const ANDROID_LOG_INFO: i32 = 4;
    const ANDROID_LOG_WARN: i32 = 5;

    #[link(name = "log")]
    unsafe extern "C" {
        fn __android_log_write(prio: i32, tag: *const c_char, text: *const c_char) -> i32;
    }

    pub unsafe extern "C" fn callback(
        level: i32,
        line: *const c_char,
        _user: *mut std::ffi::c_void,
    ) {
        let prio = if level == crate::types::ROAR_LOG_WARN {
            ANDROID_LOG_WARN
        } else {
            ANDROID_LOG_INFO
        };
        let text = if line.is_null() { c"".as_ptr() } else { line };
        unsafe {
            __android_log_write(prio, c"Roar".as_ptr(), text);
        }
    }
}

#[cfg(not(target_os = "android"))]
unsafe extern "C" fn host_log_callback(level: i32, line: *const c_char, _user: *mut c_void) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let tag = if level == ROAR_LOG_WARN {
            "WARN"
        } else {
            "INFO"
        };
        let msg = if line.is_null() {
            ""
        } else {
            unsafe { CStr::from_ptr(line) }.to_str().unwrap_or("")
        };
        eprintln!("[roar:{tag}] {msg}");
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn JNI_OnLoad(vm: *mut c_void, _reserved: *mut c_void) -> jint {
    catch_unwind(AssertUnwindSafe(|| {
        if !vm.is_null() {
            let _ = JAVA_VM.set(vm as usize);
        }
        unsafe {
            install_default_logger();
        }
        JNI_VERSION_1_6
    }))
    .unwrap_or(JNI_VERSION_1_6)
}
