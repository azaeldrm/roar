//! Per-instance JNI bindings for `dev.azaeldrm.roar.Core` (Draft 6 engine contract).

use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr};
use std::mem::size_of;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::engine::{
    roar_active_route, roar_cancel, roar_is_hardware_yielded, roar_is_supported, roar_load,
    roar_options_init, roar_result_free, roar_result_init, roar_resume, roar_transcribe,
    roar_transcribe_params_init, roar_unload, roar_verify_model, roar_yield, RoarEngine,
};
use crate::log::swap_log_listener;
use crate::types::{
    RoarHardwareEvent, RoarOptions, RoarResult, RoarTranscribeParams, ROAR_ERR_INTERNAL,
    ROAR_ERR_INVALID_USE, ROAR_OK,
};
use crate::{roar_abi_version, roar_last_error, roar_next_job};

use super::sys::{
    exception_check, exception_clear, jboolean, jdouble, jdoubleArray, jfloat, jfloatArray, jint,
    jintArray, jlong, jlongArray, jmethodID, jobject, jobjectArray, jstring, jvalue, table,
    JNIEnv, JNI_ABORT, JNI_FALSE,
};
use super::{
    clear_string_array_0, cstring_from_bytes, get_env_for_thread, install_default_logger,
    jni_guard, set_string_array_0, to_jbool, UtfCharsGuard,
};

struct GlobalCallback {
    obj: jobject,
    method: jmethodID,
}

unsafe impl Send for GlobalCallback {}
unsafe impl Sync for GlobalCallback {}

impl Drop for GlobalCallback {
    fn drop(&mut self) {
        if self.obj.is_null() {
            return;
        }
        unsafe {
            if let Some(env) = get_env_for_thread() {
                (table(env).DeleteGlobalRef)(env, self.obj);
            }
        }
    }
}

static NEXT_CALLBACK_ID: AtomicU64 = AtomicU64::new(1);

fn log_listeners() -> &'static Mutex<HashMap<u64, Arc<GlobalCallback>>> {
    static MAP: OnceLock<Mutex<HashMap<u64, Arc<GlobalCallback>>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

fn hw_listeners() -> &'static Mutex<HashMap<u64, Arc<GlobalCallback>>> {
    static MAP: OnceLock<Mutex<HashMap<u64, Arc<GlobalCallback>>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

unsafe fn resolve_callback(
    env: JNIEnv,
    listener: jobject,
    method_name: &CStr,
    sig: &CStr,
) -> Option<GlobalCallback> {
    if listener.is_null() {
        return None;
    }
    unsafe {
        let t = table(env);
        let cls = (t.GetObjectClass)(env, listener);
        if cls.is_null() {
            exception_clear(env);
            return None;
        }
        if exception_check(env) {
            (t.DeleteLocalRef)(env, cls);
            exception_clear(env);
            return None;
        }
        let mid = (t.GetMethodID)(env, cls, method_name.as_ptr(), sig.as_ptr());
        (t.DeleteLocalRef)(env, cls);
        if mid.is_null() || exception_check(env) {
            exception_clear(env);
            return None;
        }
        let gref = (t.NewGlobalRef)(env, listener);
        if gref.is_null() {
            return None;
        }
        Some(GlobalCallback {
            obj: gref,
            method: mid,
        })
    }
}

unsafe extern "C" fn jni_log_trampoline(level: i32, line: *const c_char, user: *mut c_void) {
    let id = user as usize as u64;
    if id == 0 {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let cb = {
            let guard = log_listeners().lock().unwrap_or_else(|p| p.into_inner());
            guard.get(&id).cloned()
        };
        let Some(cb) = cb else {
            return;
        };
        unsafe {
            let Some(env) = get_env_for_thread() else {
                return;
            };
            let t = table(env);
            let msg = if line.is_null() { c"".as_ptr() } else { line };
            let jmsg = (t.NewStringUTF)(env, msg);
            if jmsg.is_null() {
                exception_clear(env);
                return;
            }
            if exception_check(env) {
                (t.DeleteLocalRef)(env, jmsg);
                exception_clear(env);
                return;
            }
            let args = [jvalue::int(level), jvalue::obj(jmsg)];
            (t.CallVoidMethodA)(env, cb.obj, cb.method, args.as_ptr());
            (t.DeleteLocalRef)(env, jmsg);
            exception_clear(env);
        }
    }));
}

unsafe extern "C" fn jni_hardware_event_trampoline(
    event: *const RoarHardwareEvent,
    user: *mut c_void,
) {
    if event.is_null() || user.is_null() {
        return;
    }
    let id = user as usize as u64;
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        let cb = {
            let guard = hw_listeners().lock().unwrap_or_else(|p| p.into_inner());
            guard.get(&id).cloned()
        };
        let Some(cb) = cb else {
            return;
        };
        let Some(env) = get_env_for_thread() else {
            return;
        };
        let ev = &*event;
        let t = table(env);
        let args = [
            jvalue::int(ev.event_type),
            jvalue::int(ev.route),
            jvalue::int(ev.reason),
            jvalue::long(ev.job),
            jvalue::double(ev.waited_ms),
        ];
        (t.CallVoidMethodA)(env, cb.obj, cb.method, args.as_ptr());
        exception_clear(env);
    }));
}

struct TranscribeCallbackCtx {
    env: JNIEnv,
    obj: jobject,
    method: jmethodID,
    threw: bool,
}

unsafe extern "C" fn jni_transcribe_trampoline(
    committed: *const c_char,
    partial: *const c_char,
    user: *mut c_void,
) -> i32 {
    if user.is_null() {
        return 1;
    }
    catch_unwind(AssertUnwindSafe(|| unsafe {
        let ctx = &mut *(user as *mut TranscribeCallbackCtx);
        if ctx.threw {
            return 0;
        }
        let t = table(ctx.env);
        let c_ptr = if committed.is_null() {
            c"".as_ptr()
        } else {
            committed
        };
        let p_ptr = if partial.is_null() {
            c"".as_ptr()
        } else {
            partial
        };
        let jc = (t.NewStringUTF)(ctx.env, c_ptr);
        if jc.is_null() {
            ctx.threw = true;
            return 0;
        }
        if exception_check(ctx.env) {
            (t.DeleteLocalRef)(ctx.env, jc);
            ctx.threw = true;
            return 0;
        }
        let jp = (t.NewStringUTF)(ctx.env, p_ptr);
        if jp.is_null() {
            (t.DeleteLocalRef)(ctx.env, jc);
            ctx.threw = true;
            return 0;
        }
        if exception_check(ctx.env) {
            (t.DeleteLocalRef)(ctx.env, jc);
            (t.DeleteLocalRef)(ctx.env, jp);
            ctx.threw = true;
            return 0;
        }
        let args = [jvalue::obj(jc), jvalue::obj(jp)];
        let cont = (t.CallBooleanMethodA)(ctx.env, ctx.obj, ctx.method, args.as_ptr());
        (t.DeleteLocalRef)(ctx.env, jc);
        (t.DeleteLocalRef)(ctx.env, jp);
        if exception_check(ctx.env) {
            ctx.threw = true;
            return 0;
        }
        if cont != JNI_FALSE {
            1
        } else {
            0
        }
    }))
    .unwrap_or(0)
}

unsafe fn last_error_str() -> String {
    unsafe {
        let p = roar_last_error();
        if p.is_null() {
            String::new()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

unsafe fn set_opt_string_slot(env: JNIEnv, arr: jobjectArray, index: i32, s: *const c_char) {
    if arr.is_null() || s.is_null() {
        return;
    }
    unsafe {
        if exception_check(env) {
            return;
        }
        let t = table(env);
        let js = (t.NewStringUTF)(env, s);
        if js.is_null() {
            return;
        }
        if exception_check(env) {
            (t.DeleteLocalRef)(env, js);
            return;
        }
        (t.SetObjectArrayElement)(env, arr, index, js);
        (t.DeleteLocalRef)(env, js);
    }
}

unsafe fn set_str_slot(env: JNIEnv, arr: jobjectArray, index: i32, s: &str) {
    let c = cstring_from_bytes(s.as_bytes());
    unsafe {
        set_opt_string_slot(env, arr, index, c.as_ptr());
    }
}

struct FloatArrayElementsGuard {
    env: JNIEnv,
    arr: jfloatArray,
    raw: *mut jfloat,
}

impl Drop for FloatArrayElementsGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                (table(self.env).ReleaseFloatArrayElements)(
                    self.env, self.arr, self.raw, JNI_ABORT,
                );
            }
        }
    }
}

struct ResultGuard(RoarResult);

impl Drop for ResultGuard {
    fn drop(&mut self) {
        unsafe {
            roar_result_free(&mut self.0);
        }
    }
}

/* ---- 16 per-instance JNI methods on dev.azaeldrm.roar.Core ---- */

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_nativeAbiVersion(
    env: JNIEnv,
    _thiz: jobject,
) -> jint {
    unsafe { jni_guard(env, 0, || roar_abi_version()) }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_nativeNextJob(
    env: JNIEnv,
    _thiz: jobject,
) -> jlong {
    unsafe { jni_guard(env, 1, || roar_next_job()) }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_nativeVerifyModel(
    env: JNIEnv,
    _thiz: jobject,
    path: jstring,
    out_error: jobjectArray,
) -> jint {
    unsafe {
        jni_guard(env, ROAR_ERR_INTERNAL, || {
            clear_string_array_0(env, out_error);
            if path.is_null() {
                set_string_array_0(env, out_error, "model path is null");
                return ROAR_ERR_INVALID_USE;
            }
            let Some(pg) = UtfCharsGuard::get(env, path) else {
                set_string_array_0(env, out_error, "failed to read model path");
                return ROAR_ERR_INVALID_USE;
            };
            let st = roar_verify_model(pg.as_ptr());
            drop(pg);
            if st != ROAR_OK {
                let msg = last_error_str();
                set_string_array_0(env, out_error, &msg);
            }
            st
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_nativeIsSupported(
    env: JNIEnv,
    _thiz: jobject,
    route: jint,
    dsp_lib_dir: jstring,
) -> jboolean {
    unsafe {
        jni_guard(env, JNI_FALSE, || {
            let dsp_guard = if !dsp_lib_dir.is_null() {
                UtfCharsGuard::get(env, dsp_lib_dir)
            } else {
                None
            };
            let dsp_ptr = dsp_guard
                .as_ref()
                .filter(|g| !g.is_empty())
                .map_or(ptr::null(), UtfCharsGuard::as_ptr);
            let ok = roar_is_supported(route, dsp_ptr) != 0;
            drop(dsp_guard);
            to_jbool(ok)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_nativeProbeGpu(
    env: JNIEnv,
    _thiz: jobject,
) -> jintArray {
    unsafe {
        jni_guard(env, ptr::null_mut(), || {
            #[cfg(feature = "vulkan")]
            {
                let Some(facts) = roar_vulkan::VulkanBackend::probe_gpu() else {
                    return ptr::null_mut();
                };
                let t = table(env);
                let out = (t.NewIntArray)(env, 3);
                if !out.is_null() {
                    (t.SetIntArrayRegion)(env, out, 0, 3, facts.as_ptr());
                }
                out
            }
            #[cfg(not(feature = "vulkan"))]
            {
                ptr::null_mut()
            }
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_nativeSetLogger(
    env: JNIEnv,
    _thiz: jobject,
    listener: jobject,
) {
    unsafe {
        jni_guard(env, (), || {
            if listener.is_null() {
                let old_id = install_default_logger() as u64;
                if old_id != 0 {
                    let old = log_listeners()
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .remove(&old_id);
                    drop(old);
                }
                return;
            }
            let Some(cb) = resolve_callback(env, listener, c"onLog", c"(ILjava/lang/String;)V")
            else {
                return;
            };
            let id = NEXT_CALLBACK_ID.fetch_add(1, Ordering::Relaxed);
            log_listeners()
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .insert(id, Arc::new(cb));
            let old_id = swap_log_listener(Some(jni_log_trampoline), id as usize as *mut c_void) as u64;
            if old_id != 0 && old_id != id {
                let old = log_listeners()
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .remove(&old_id);
                drop(old);
            }
        });
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_nativeEngineLoad(
    env: JNIEnv,
    _thiz: jobject,
    model_path: jstring,
    route: jint,
    threads: jint,
    low_priority: jboolean,
    npu_wait_ms: jint,
    dsp_lib_dir: jstring,
    pipeline_cache_dir: jstring,
    strict: jint,
    disable_vulkan: jboolean,
    skip_routes: jint,
    out_status: jintArray,
    out_error: jobjectArray,
) -> jlong {
    unsafe {
        jni_guard(env, 0, || {
            clear_string_array_0(env, out_error);
            let write_status = |st: i32| {
                if !out_status.is_null() && (table(env).GetArrayLength)(env, out_status) >= 1 {
                    let s: jint = st;
                    (table(env).SetIntArrayRegion)(env, out_status, 0, 1, &s);
                }
            };
            if model_path.is_null() {
                write_status(ROAR_ERR_INVALID_USE);
                set_string_array_0(env, out_error, "model path is null");
                return 0;
            }
            let Some(path_guard) = UtfCharsGuard::get(env, model_path) else {
                write_status(ROAR_ERR_INVALID_USE);
                set_string_array_0(env, out_error, "failed to read model path");
                return 0;
            };
            let dsp_guard = if !dsp_lib_dir.is_null() {
                UtfCharsGuard::get(env, dsp_lib_dir)
            } else {
                None
            };
            let cache_guard = if !pipeline_cache_dir.is_null() {
                UtfCharsGuard::get(env, pipeline_cache_dir)
            } else {
                None
            };

            let mut opts = RoarOptions::default();
            roar_options_init(&mut opts, size_of::<RoarOptions>());
            opts.model_path = path_guard.as_ptr();
            opts.route = route;
            opts.threads = threads;
            opts.low_priority = i32::from(low_priority != JNI_FALSE);
            opts.npu_wait_ms = npu_wait_ms;
            opts.dsp_lib_dir = dsp_guard
                .as_ref()
                .filter(|g| !g.is_empty())
                .map_or(ptr::null(), UtfCharsGuard::as_ptr);
            opts.pipeline_cache_dir = cache_guard
                .as_ref()
                .filter(|g| !g.is_empty())
                .map_or(ptr::null(), UtfCharsGuard::as_ptr);
            opts.strict = strict;
            opts.disable_vulkan = i32::from(disable_vulkan != JNI_FALSE);
            opts.skip_routes = skip_routes;

            let mut engine: *mut RoarEngine = ptr::null_mut();
            let st = roar_load(&opts, &mut engine);
            drop((cache_guard, dsp_guard, path_guard));

            write_status(st);
            if st != ROAR_OK || engine.is_null() {
                let msg = last_error_str();
                set_string_array_0(env, out_error, &msg);
                return 0;
            }
            engine as usize as jlong
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_nativeEngineUnload(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
) {
    unsafe {
        jni_guard(env, (), || {
            if handle == 0 {
                return;
            }
            let engine = handle as usize as *mut RoarEngine;
            let old_id = (&*engine).swap_hardware_listener(None, ptr::null_mut()) as u64;
            roar_unload(engine);
            // Event thread is already joined by roar_unload; drop GlobalRef safely now.
            if old_id != 0 {
                let old = hw_listeners()
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .remove(&old_id);
                drop(old);
            }
        });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_nativeEngineRoute(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
) -> jint {
    unsafe {
        jni_guard(env, 0, || {
            if handle == 0 {
                return 0;
            }
            roar_active_route(handle as usize as *const RoarEngine)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_nativeEngineIsHardwareYielded(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
) -> jboolean {
    unsafe {
        jni_guard(env, JNI_FALSE, || {
            if handle == 0 {
                return JNI_FALSE;
            }
            to_jbool(roar_is_hardware_yielded(handle as usize as *const RoarEngine) != 0)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_nativeEngineModelInfo(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
    out_strings: jobjectArray,
    out_longs: jlongArray,
    out_bools: jintArray,
) -> jint {
    unsafe {
        jni_guard(env, ROAR_ERR_INTERNAL, || {
            if handle == 0 {
                return ROAR_ERR_INVALID_USE;
            }
            let t = table(env);
            if out_strings.is_null()
                || (t.GetArrayLength)(env, out_strings) < 7
                || out_longs.is_null()
                || (t.GetArrayLength)(env, out_longs) < 2
                || out_bools.is_null()
                || (t.GetArrayLength)(env, out_bools) < 4
            {
                return ROAR_ERR_INVALID_USE;
            }
            let eng = &*(handle as usize as *const RoarEngine);
            let (id, name, family, license, mem_bytes, file_name, size, sha256, url, gpu, hints, strict, npu) =
                eng.model_info_owned();
            set_str_slot(env, out_strings, 0, id);
            set_str_slot(env, out_strings, 1, name);
            set_str_slot(env, out_strings, 2, family);
            set_str_slot(env, out_strings, 3, license);
            set_str_slot(env, out_strings, 4, file_name);
            set_str_slot(env, out_strings, 5, sha256);
            set_str_slot(env, out_strings, 6, url);
            let longs: [jlong; 2] = [mem_bytes as jlong, size as jlong];
            (t.SetLongArrayRegion)(env, out_longs, 0, 2, longs.as_ptr());
            let bools: [jint; 4] = [
                i32::from(gpu),
                i32::from(hints),
                i32::from(strict),
                i32::from(npu),
            ];
            (t.SetIntArrayRegion)(env, out_bools, 0, 4, bools.as_ptr());
            ROAR_OK
        })
    }
}

#[allow(clippy::too_many_arguments)]
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_nativeEngineTranscribe(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
    samples: jfloatArray,
    job: jlong,
    hints: jstring,
    language: jstring,
    strict: jint,
    listener: jobject,
    out_strings: jobjectArray,
    out_longs: jlongArray,
    out_doubles: jdoubleArray,
    out_ints: jintArray,
) -> jint {
    unsafe {
        jni_guard(env, ROAR_ERR_INTERNAL, || {
            if handle == 0 {
                set_str_slot(env, out_strings, 3, "engine handle is closed");
                return ROAR_ERR_INVALID_USE;
            }
            let t = table(env);
            if out_strings.is_null()
                || (t.GetArrayLength)(env, out_strings) < 4
                || out_longs.is_null()
                || (t.GetArrayLength)(env, out_longs) < 2
                || out_doubles.is_null()
                || (t.GetArrayLength)(env, out_doubles) < 7
                || out_ints.is_null()
                || (t.GetArrayLength)(env, out_ints) < 4
            {
                return ROAR_ERR_INVALID_USE;
            }
            if samples.is_null() {
                set_str_slot(env, out_strings, 3, "samples array is null");
                return ROAR_ERR_INVALID_USE;
            }
            let len = (t.GetArrayLength)(env, samples);
            let elem_guard = if len > 0 {
                let raw = (t.GetFloatArrayElements)(env, samples, ptr::null_mut());
                if raw.is_null() {
                    return ROAR_ERR_INTERNAL;
                }
                Some(FloatArrayElementsGuard {
                    env,
                    arr: samples,
                    raw,
                })
            } else {
                None
            };

            let hints_guard = if !hints.is_null() {
                UtfCharsGuard::get(env, hints)
            } else {
                None
            };
            let lang_guard = if !language.is_null() {
                UtfCharsGuard::get(env, language)
            } else {
                None
            };

            let mut cb_ctx = if !listener.is_null() {
                let cls = (t.GetObjectClass)(env, listener);
                if cls.is_null() {
                    exception_clear(env);
                    None
                } else if exception_check(env) {
                    (t.DeleteLocalRef)(env, cls);
                    exception_clear(env);
                    None
                } else {
                    let mid = (t.GetMethodID)(
                        env,
                        cls,
                        c"onText".as_ptr(),
                        c"(Ljava/lang/String;Ljava/lang/String;)Z".as_ptr(),
                    );
                    (t.DeleteLocalRef)(env, cls);
                    if mid.is_null() || exception_check(env) {
                        exception_clear(env);
                        None
                    } else {
                        Some(TranscribeCallbackCtx {
                            env,
                            obj: listener,
                            method: mid,
                            threw: false,
                        })
                    }
                }
            } else {
                None
            };

            let mut params = RoarTranscribeParams::default();
            roar_transcribe_params_init(&mut params, size_of::<RoarTranscribeParams>());
            params.samples = elem_guard
                .as_ref()
                .map_or(ptr::null(), |g| g.raw.cast_const());
            params.sample_count = len.max(0) as usize;
            params.job = job;
            params.hints = hints_guard
                .as_ref()
                .filter(|g| !g.is_empty())
                .map_or(ptr::null(), UtfCharsGuard::as_ptr);
            params.language = lang_guard
                .as_ref()
                .filter(|g| !g.is_empty())
                .map_or(ptr::null(), UtfCharsGuard::as_ptr);
            params.strict = strict;
            if let Some(ref mut ctx) = cb_ctx {
                params.listener = Some(jni_transcribe_trampoline);
                params.listener_user = ctx as *mut TranscribeCallbackCtx as *mut c_void;
            }

            let mut result = RoarResult::default();
            roar_result_init(&mut result, size_of::<RoarResult>());
            let st = roar_transcribe(handle as usize as *mut RoarEngine, &params, &mut result);
            let res_guard = ResultGuard(result);

            let listener_threw = cb_ctx.as_ref().is_some_and(|c| c.threw);
            drop((lang_guard, hints_guard, elem_guard));

            // If listener or any JNI call threw a Java exception, leave it pending and skip further JNI calls.
            let _ = listener_threw;
            if exception_check(env) {
                return ROAR_ERR_INTERNAL;
            }

            let r = &res_guard.0;
            let err_detail = if st == ROAR_OK {
                String::new()
            } else {
                last_error_str()
            };
            (t.SetObjectArrayElement)(env, out_strings, 0, ptr::null_mut());
            (t.SetObjectArrayElement)(env, out_strings, 1, ptr::null_mut());
            (t.SetObjectArrayElement)(env, out_strings, 2, ptr::null_mut());
            (t.SetObjectArrayElement)(env, out_strings, 3, ptr::null_mut());
            set_opt_string_slot(env, out_strings, 0, r.text);
            set_opt_string_slot(env, out_strings, 1, r.language);
            set_opt_string_slot(env, out_strings, 2, r.route_detail);
            if !err_detail.is_empty() {
                set_str_slot(env, out_strings, 3, &err_detail);
            }
            if exception_check(env) {
                return ROAR_ERR_INTERNAL;
            }

            let longs: [jlong; 2] = [r.job, r.audio_ms];
            (t.SetLongArrayRegion)(env, out_longs, 0, 2, longs.as_ptr());
            if exception_check(env) {
                return ROAR_ERR_INTERNAL;
            }

            let doubles: [jdouble; 7] = [
                r.hardware_wait_ms,
                r.first_output_ms,
                r.total_ms,
                r.mel_ms,
                r.encode_ms,
                r.decode_ms,
                r.swap_ms,
            ];
            (t.SetDoubleArrayRegion)(env, out_doubles, 0, 7, doubles.as_ptr());
            if exception_check(env) {
                return ROAR_ERR_INTERNAL;
            }

            let ints: [jint; 4] = [r.route, r.fell_back, r.fallback_reason, r.stopped];
            (t.SetIntArrayRegion)(env, out_ints, 0, 4, ints.as_ptr());
            st
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_nativeEngineCancel(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
    job: jlong,
) {
    unsafe {
        jni_guard(env, (), || {
            if handle != 0 {
                roar_cancel(handle as usize as *mut RoarEngine, job);
            }
        });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_nativeEngineYield(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
    timeout_ms: jint,
    out_error: jobjectArray,
) -> jint {
    unsafe {
        jni_guard(env, ROAR_ERR_INTERNAL, || {
            clear_string_array_0(env, out_error);
            if handle == 0 {
                set_string_array_0(env, out_error, "engine handle is closed");
                return ROAR_ERR_INVALID_USE;
            }
            let st = roar_yield(handle as usize as *mut RoarEngine, timeout_ms);
            if st != ROAR_OK {
                let msg = last_error_str();
                set_string_array_0(env, out_error, &msg);
            }
            st
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_nativeEngineResume(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
    out_error: jobjectArray,
) -> jint {
    unsafe {
        jni_guard(env, ROAR_ERR_INTERNAL, || {
            clear_string_array_0(env, out_error);
            if handle == 0 {
                set_string_array_0(env, out_error, "engine handle is closed");
                return ROAR_ERR_INVALID_USE;
            }
            let st = roar_resume(handle as usize as *mut RoarEngine);
            if st != ROAR_OK {
                let msg = last_error_str();
                set_string_array_0(env, out_error, &msg);
            }
            st
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_nativeEngineSetHardwareListener(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
    listener: jobject,
) {
    unsafe {
        jni_guard(env, (), || {
            if handle == 0 {
                return;
            }
            let engine = &*(handle as usize as *mut RoarEngine);
            if listener.is_null() {
                // Swap atomically under listener mutex; external threads wait for any in-flight
                // callback, and trampolines hold their own Arc clone so dropping here is UAF-free.
                let old_id = engine.swap_hardware_listener(None, ptr::null_mut()) as u64;
                if old_id != 0 {
                    let old = hw_listeners()
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .remove(&old_id);
                    drop(old);
                }
                return;
            }
            let Some(cb) = resolve_callback(env, listener, c"onEvent", c"(IIIJD)V") else {
                return;
            };
            let id = NEXT_CALLBACK_ID.fetch_add(1, Ordering::Relaxed);
            hw_listeners()
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .insert(id, Arc::new(cb));
            let old_id = engine.swap_hardware_listener(
                Some(jni_hardware_event_trampoline),
                id as usize as *mut c_void,
            ) as u64;
            if old_id != 0 && old_id != id {
                let old = hw_listeners()
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .remove(&old_id);
                drop(old);
            }
        });
    }
}
