//! JNI bindings for `SpeechCpu`, `SpeechVulkan`, and `SpeechHexagon`.
//!
//! Each class owns its own process-lifetime (leaked via `Box::leak` / `OnceLock`) state and
//! canceller so process teardown never destroys a mutex or global handle while a worker exits.

use std::ffi::CStr;
use std::mem::{align_of, size_of};
use std::ptr;
use std::sync::{Mutex, OnceLock};

use crate::engine::{
    roar_cancel, roar_canceller_create, roar_engine_free, roar_engine_load,
    roar_engine_params_init_sized, roar_result_detail, roar_result_free, roar_result_language,
    roar_result_text, roar_result_timings, roar_run_params_init, roar_transcribe,
};
use crate::roar_status_name;
use crate::types::{
    RoarCanceller, RoarEngine, RoarEngineParams, RoarResultHandle, RoarRunParams,
    ROAR_BACKEND_CPU, ROAR_BACKEND_HEXAGON, ROAR_BACKEND_VULKAN, ROAR_ERR_OOM, ROAR_OK,
};

use super::sys::{
    jboolean, jbyteArray, jdouble, jint, jintArray, jlong, jobject, jstring, table, throw_iae,
    JNIEnv, JNI_FALSE, JNI_TRUE,
};
use super::{cstr_to_java_bytes, cstring_from_bytes, jni_guard, read_bytes, UtfCharsGuard};

struct LastState {
    status: String,
    lang: String,
    last_oom: bool,
    last_enc_us: i64,
    last_dec_us: i64,
}

impl Default for LastState {
    fn default() -> Self {
        Self {
            status: "ok".to_string(),
            lang: String::new(),
            last_oom: false,
            last_enc_us: 0,
            last_dec_us: 0,
        }
    }
}

struct BackendJniState {
    canceller: *mut RoarCanceller,
    last: Mutex<LastState>,
}

// `RoarCanceller` wraps `roar_core::Canceller`, which is thread-safe for concurrent cancel/check.
unsafe impl Send for BackendJniState {}
unsafe impl Sync for BackendJniState {}

impl BackendJniState {
    fn new_leaked() -> &'static Self {
        let canceller = unsafe { roar_canceller_create() };
        Box::leak(Box::new(Self {
            canceller,
            last: Mutex::new(LastState::default()),
        }))
    }

    fn lock_last(&self) -> std::sync::MutexGuard<'_, LastState> {
        self.last.lock().unwrap_or_else(|p| p.into_inner())
    }
}

fn cpu_state() -> &'static BackendJniState {
    static STATE: OnceLock<&'static BackendJniState> = OnceLock::new();
    STATE.get_or_init(BackendJniState::new_leaked)
}

fn vulkan_state() -> &'static BackendJniState {
    static STATE: OnceLock<&'static BackendJniState> = OnceLock::new();
    STATE.get_or_init(BackendJniState::new_leaked)
}

fn hexagon_state() -> &'static BackendJniState {
    static STATE: OnceLock<&'static BackendJniState> = OnceLock::new();
    STATE.get_or_init(BackendJniState::new_leaked)
}

struct ResultGuard(*mut RoarResultHandle);

impl Drop for ResultGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                roar_result_free(self.0);
            }
        }
    }
}

unsafe fn load_engine(
    env: JNIEnv,
    state: &'static BackendJniState,
    file: jstring,
    threads: jint,
    backend: i32,
    decoder_backend: i32,
    dsp_lib_dir: jstring,
    pipeline_cache_dir: jstring,
    low_priority: jboolean,
) -> jlong {
    unsafe {
        if file.is_null() {
            throw_iae(env, c"null model path");
            return 0;
        }
        let Some(path_guard) = UtfCharsGuard::get(env, file) else {
            state.lock_last().last_oom = true;
            return 0;
        };
        let dsp_guard = if !dsp_lib_dir.is_null() {
            match UtfCharsGuard::get(env, dsp_lib_dir) {
                Some(g) => Some(g),
                None => {
                    state.lock_last().last_oom = true;
                    return 0;
                }
            }
        } else {
            None
        };
        let cache_guard = if !pipeline_cache_dir.is_null() {
            match UtfCharsGuard::get(env, pipeline_cache_dir) {
                Some(g) => Some(g),
                None => {
                    state.lock_last().last_oom = true;
                    return 0;
                }
            }
        } else {
            None
        };

        let mut params = RoarEngineParams::default();
        roar_engine_params_init_sized(&mut params, size_of::<RoarEngineParams>());
        params.model_path = path_guard.as_ptr();
        params.backend = backend;
        params.threads = threads;
        params.decoder_backend = decoder_backend;
        params.dsp_lib_dir = dsp_guard
            .as_ref()
            .filter(|g| !g.is_empty())
            .map_or(ptr::null(), UtfCharsGuard::as_ptr);
        params.pipeline_cache_dir = cache_guard
            .as_ref()
            .filter(|g| !g.is_empty())
            .map_or(ptr::null(), UtfCharsGuard::as_ptr);
        params.low_priority = i32::from(low_priority != 0);

        let mut engine: *mut RoarEngine = ptr::null_mut();
        let mut detail: *const std::ffi::c_char = ptr::null();
        let st = roar_engine_load(&params, &mut engine, &mut detail);
        drop((cache_guard, dsp_guard, path_guard));

        let status_ptr = if !detail.is_null() && *detail != 0 {
            detail
        } else {
            roar_status_name(st)
        };
        let status_str = CStr::from_ptr(status_ptr).to_string_lossy().into_owned();
        {
            let mut last = state.lock_last();
            last.last_oom = st == ROAR_ERR_OOM;
            last.status = status_str;
        }
        if st != ROAR_OK || engine.is_null() {
            return 0;
        }
        engine as usize as jlong
    }
}

unsafe fn transcribe_common(
    env: JNIEnv,
    state: &'static BackendJniState,
    handle: jlong,
    pcm: jobject,
    count: jint,
    hints: jbyteArray,
    language: jstring,
    job: jlong,
) -> jbyteArray {
    unsafe {
        if handle == 0 {
            throw_iae(env, c"null engine handle");
            return ptr::null_mut();
        }
        if pcm.is_null() {
            throw_iae(env, c"null pcm buffer");
            return ptr::null_mut();
        }
        let t = table(env);
        let cap = (t.GetDirectBufferCapacity)(env, pcm);
        let addr = (t.GetDirectBufferAddress)(env, pcm);
        if cap < 0 || addr.is_null() {
            throw_iae(env, c"pcm must be a direct FloatBuffer");
            return ptr::null_mut();
        }
        if !(addr as usize).is_multiple_of(align_of::<f32>()) {
            throw_iae(env, c"unaligned pcm buffer");
            return ptr::null_mut();
        }
        if count < 1 || i64::from(count) > cap {
            throw_iae(env, c"pcm count out of bounds");
            return ptr::null_mut();
        }

        let hints_c = if !hints.is_null() {
            let mut hints_b = Vec::new();
            if !read_bytes(env, hints, &mut hints_b) {
                return ptr::null_mut();
            }
            Some(cstring_from_bytes(&hints_b))
        } else {
            None
        };
        let lang_c = if !language.is_null() {
            let Some(guard) = UtfCharsGuard::get(env, language) else {
                return ptr::null_mut();
            };
            Some(cstring_from_bytes(guard.to_bytes()))
        } else {
            None
        };

        let mut params = RoarRunParams::default();
        roar_run_params_init(&mut params);
        params.hints = hints_c
            .as_ref()
            .filter(|c| !c.is_empty())
            .map_or(ptr::null(), |c| c.as_ptr());
        params.language = lang_c
            .as_ref()
            .filter(|c| !c.is_empty())
            .map_or(ptr::null(), |c| c.as_ptr());
        params.canceller = state.canceller;
        params.job = job;

        let engine = handle as usize as *mut RoarEngine;
        let mut res: *mut RoarResultHandle = ptr::null_mut();
        let st = roar_transcribe(engine, addr.cast::<f32>(), count as usize, &params, &mut res);

        if !res.is_null() {
            let guard = ResultGuard(res);
            let tm = roar_result_timings(guard.0);
            let detail = roar_result_detail(guard.0);
            let status_ptr = if !detail.is_null() && *detail != 0 {
                detail
            } else {
                roar_status_name(st)
            };
            let status_str = CStr::from_ptr(status_ptr).to_string_lossy().into_owned();
            let lang = roar_result_language(guard.0);
            let lang_str = if !lang.is_null() && *lang != 0 {
                CStr::from_ptr(lang).to_string_lossy().into_owned()
            } else {
                String::new()
            };
            {
                let mut last = state.lock_last();
                last.last_enc_us = (tm.encode_ms * 1000.0) as i64;
                last.last_dec_us = (tm.decode_ms * 1000.0) as i64;
                last.status = status_str;
                last.lang = lang_str;
            }
            let text = roar_result_text(guard.0);
            return cstr_to_java_bytes(env, text);
        }

        {
            let mut last = state.lock_last();
            last.last_enc_us = 0;
            last.last_dec_us = 0;
            last.status = CStr::from_ptr(roar_status_name(st))
                .to_string_lossy()
                .into_owned();
            last.lang.clear();
        }
        ptr::null_mut()
    }
}

unsafe fn out_of_memory(state: &'static BackendJniState) -> jboolean {
    if state.lock_last().last_oom {
        JNI_TRUE
    } else {
        JNI_FALSE
    }
}

unsafe fn free_engine(handle: jlong) {
    unsafe {
        roar_engine_free(handle as usize as *mut RoarEngine);
    }
}

unsafe fn abort_job(state: &'static BackendJniState, job: jlong) {
    unsafe {
        roar_cancel(state.canceller, job);
    }
}

unsafe fn last_status(env: JNIEnv, state: &'static BackendJniState) -> jstring {
    let copy = state.lock_last().status.clone();
    let c = cstring_from_bytes(copy.as_bytes());
    unsafe { (table(env).NewStringUTF)(env, c.as_ptr()) }
}

unsafe fn last_detected_language(env: JNIEnv, state: &'static BackendJniState) -> jstring {
    let copy = state.lock_last().lang.clone();
    if copy.is_empty() {
        return ptr::null_mut();
    }
    let c = cstring_from_bytes(copy.as_bytes());
    unsafe { (table(env).NewStringUTF)(env, c.as_ptr()) }
}

unsafe fn last_enc_ms(state: &'static BackendJniState) -> jdouble {
    state.lock_last().last_enc_us as f64 / 1000.0
}

unsafe fn last_dec_ms(state: &'static BackendJniState) -> jdouble {
    state.lock_last().last_dec_us as f64 / 1000.0
}

/* ---- SpeechCpu (9) ---- */

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechCpu_nativeLoad(
    env: JNIEnv,
    _thiz: jobject,
    file: jstring,
    threads: jint,
) -> jlong {
    unsafe {
        jni_guard(env, 0, || {
            load_engine(
                env,
                cpu_state(),
                file,
                threads,
                ROAR_BACKEND_CPU,
                ROAR_BACKEND_CPU,
                ptr::null_mut(),
                ptr::null_mut(),
                JNI_FALSE,
            )
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechCpu_nativeOutOfMemory(
    env: JNIEnv,
    _thiz: jobject,
) -> jboolean {
    unsafe { jni_guard(env, JNI_FALSE, || out_of_memory(cpu_state())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechCpu_nativeFree(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
) {
    unsafe {
        jni_guard(env, (), || free_engine(handle));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechCpu_nativeTranscribe(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
    pcm: jobject,
    count: jint,
    hints: jbyteArray,
    language: jstring,
    job: jlong,
) -> jbyteArray {
    unsafe {
        jni_guard(env, ptr::null_mut(), || {
            transcribe_common(env, cpu_state(), handle, pcm, count, hints, language, job)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechCpu_nativeLastDetectedLanguage(
    env: JNIEnv,
    _thiz: jobject,
) -> jstring {
    unsafe { jni_guard(env, ptr::null_mut(), || last_detected_language(env, cpu_state())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechCpu_nativeLastEncMs(
    env: JNIEnv,
    _thiz: jobject,
) -> jdouble {
    unsafe { jni_guard(env, 0.0, || last_enc_ms(cpu_state())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechCpu_nativeLastDecMs(
    env: JNIEnv,
    _thiz: jobject,
) -> jdouble {
    unsafe { jni_guard(env, 0.0, || last_dec_ms(cpu_state())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechCpu_abort(
    env: JNIEnv,
    _thiz: jobject,
    job: jlong,
) {
    unsafe {
        jni_guard(env, (), || abort_job(cpu_state(), job));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechCpu_lastStatus(
    env: JNIEnv,
    _thiz: jobject,
) -> jstring {
    unsafe { jni_guard(env, ptr::null_mut(), || last_status(env, cpu_state())) }
}

/* ---- SpeechVulkan (10) ---- */

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechVulkan_nativeProbeGpu(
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
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechVulkan_nativeLoad(
    env: JNIEnv,
    _thiz: jobject,
    file: jstring,
    threads: jint,
    pipeline_cache_dir: jstring,
    low_priority: jboolean,
) -> jlong {
    unsafe {
        jni_guard(env, 0, || {
            load_engine(
                env,
                vulkan_state(),
                file,
                threads,
                ROAR_BACKEND_VULKAN,
                ROAR_BACKEND_CPU,
                ptr::null_mut(),
                pipeline_cache_dir,
                low_priority,
            )
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechVulkan_nativeOutOfMemory(
    env: JNIEnv,
    _thiz: jobject,
) -> jboolean {
    unsafe { jni_guard(env, JNI_FALSE, || out_of_memory(vulkan_state())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechVulkan_nativeFree(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
) {
    unsafe {
        jni_guard(env, (), || free_engine(handle));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechVulkan_nativeTranscribe(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
    pcm: jobject,
    count: jint,
    hints: jbyteArray,
    language: jstring,
    job: jlong,
) -> jbyteArray {
    unsafe {
        jni_guard(env, ptr::null_mut(), || {
            transcribe_common(
                env,
                vulkan_state(),
                handle,
                pcm,
                count,
                hints,
                language,
                job,
            )
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechVulkan_nativeLastDetectedLanguage(
    env: JNIEnv,
    _thiz: jobject,
) -> jstring {
    unsafe { jni_guard(env, ptr::null_mut(), || last_detected_language(env, vulkan_state())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechVulkan_nativeLastEncMs(
    env: JNIEnv,
    _thiz: jobject,
) -> jdouble {
    unsafe { jni_guard(env, 0.0, || last_enc_ms(vulkan_state())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechVulkan_nativeLastDecMs(
    env: JNIEnv,
    _thiz: jobject,
) -> jdouble {
    unsafe { jni_guard(env, 0.0, || last_dec_ms(vulkan_state())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechVulkan_abort(
    env: JNIEnv,
    _thiz: jobject,
    job: jlong,
) {
    unsafe {
        jni_guard(env, (), || abort_job(vulkan_state(), job));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechVulkan_lastStatus(
    env: JNIEnv,
    _thiz: jobject,
) -> jstring {
    unsafe { jni_guard(env, ptr::null_mut(), || last_status(env, vulkan_state())) }
}

/* ---- SpeechHexagon (9) ---- */

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechHexagon_nativeLoad(
    env: JNIEnv,
    _thiz: jobject,
    file: jstring,
    threads: jint,
    gpu_decoder: jboolean,
    dsp_lib_dir: jstring,
) -> jlong {
    unsafe {
        jni_guard(env, 0, || {
            let decoder_backend = if gpu_decoder != 0 {
                ROAR_BACKEND_VULKAN
            } else {
                ROAR_BACKEND_CPU
            };
            load_engine(
                env,
                hexagon_state(),
                file,
                threads,
                ROAR_BACKEND_HEXAGON,
                decoder_backend,
                dsp_lib_dir,
                ptr::null_mut(),
                JNI_FALSE,
            )
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechHexagon_nativeOutOfMemory(
    env: JNIEnv,
    _thiz: jobject,
) -> jboolean {
    unsafe { jni_guard(env, JNI_FALSE, || out_of_memory(hexagon_state())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechHexagon_nativeFree(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
) {
    unsafe {
        jni_guard(env, (), || free_engine(handle));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechHexagon_nativeTranscribe(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
    pcm: jobject,
    count: jint,
    hints: jbyteArray,
    language: jstring,
    job: jlong,
) -> jbyteArray {
    unsafe {
        jni_guard(env, ptr::null_mut(), || {
            transcribe_common(
                env,
                hexagon_state(),
                handle,
                pcm,
                count,
                hints,
                language,
                job,
            )
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechHexagon_nativeLastDetectedLanguage(
    env: JNIEnv,
    _thiz: jobject,
) -> jstring {
    unsafe { jni_guard(env, ptr::null_mut(), || last_detected_language(env, hexagon_state())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechHexagon_nativeLastEncMs(
    env: JNIEnv,
    _thiz: jobject,
) -> jdouble {
    unsafe { jni_guard(env, 0.0, || last_enc_ms(hexagon_state())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechHexagon_nativeLastDecMs(
    env: JNIEnv,
    _thiz: jobject,
) -> jdouble {
    unsafe { jni_guard(env, 0.0, || last_dec_ms(hexagon_state())) }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechHexagon_abort(
    env: JNIEnv,
    _thiz: jobject,
    job: jlong,
) {
    unsafe {
        jni_guard(env, (), || abort_job(hexagon_state(), job));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_SpeechHexagon_lastStatus(
    env: JNIEnv,
    _thiz: jobject,
) -> jstring {
    unsafe { jni_guard(env, ptr::null_mut(), || last_status(env, hexagon_state())) }
}
