use std::ffi::{c_char, CStr, CString};
use std::mem::{offset_of, size_of};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::ptr;
use std::slice;
use std::time::Instant;

use roar_core::audio::{merge_chunk_texts, split_offline};
use roar_core::cancel::CancelCheck;
use roar_core::gguf::GgufFile;
use roar_core::{
    BackendKind, Canceller, DetailCode, RunOptions, SpeechBackend, SpeechModel,
};
use roar_cpu::CpuBackend;

use crate::log::{log_info, log_warn};
use crate::types::{
    copy_field_if_present, RoarCanceller, RoarEngine, RoarEngineParams, RoarResultHandle,
    RoarRunParams, RoarTimings, ENGINE_PARAMS_V010_SIZE, ROAR_BACKEND_AUTO, ROAR_BACKEND_CPU,
    ROAR_BACKEND_GPU, ROAR_BACKEND_HEXAGON, ROAR_BACKEND_OPENCL, ROAR_BACKEND_VULKAN,
    ROAR_ERR_BACKEND, ROAR_ERR_CANCELLED, ROAR_ERR_FAILED, ROAR_ERR_INVALID_ARG, ROAR_OK,
    ROAR_SAMPLE_RATE,
};

fn detail_cptr(code: DetailCode) -> *const c_char {
    code.as_cstr_bytes().as_ptr() as *const c_char
}

unsafe fn set_detail(detail: *mut *const c_char, code: DetailCode) {
    if !detail.is_null() {
        unsafe {
            *detail = detail_cptr(code);
        }
    }
}

fn unpack_engine_params(src: *const RoarEngineParams) -> Option<RoarEngineParams> {
    if src.is_null() {
        return None;
    }
    let caller_size = unsafe { *(src as *const usize) };
    if caller_size < size_of::<usize>() {
        return None;
    }
    let mut dst = RoarEngineParams::default();
    let base = src as *const u8;
    unsafe {
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarEngineParams, model_path),
            &mut dst.model_path,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarEngineParams, backend),
            &mut dst.backend,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarEngineParams, threads),
            &mut dst.threads,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarEngineParams, decoder_backend),
            &mut dst.decoder_backend,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarEngineParams, dsp_lib_dir),
            &mut dst.dsp_lib_dir,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarEngineParams, pipeline_cache_dir),
            &mut dst.pipeline_cache_dir,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarEngineParams, low_priority),
            &mut dst.low_priority,
        );
    }
    dst.struct_size = size_of::<RoarEngineParams>();
    Some(dst)
}

fn unpack_run_params(src: *const RoarRunParams) -> Option<RoarRunParams> {
    let mut dst = RoarRunParams::default();
    if src.is_null() {
        return Some(dst);
    }
    let caller_size = unsafe { *(src as *const usize) };
    if caller_size < size_of::<usize>() {
        return None;
    }
    let base = src as *const u8;
    unsafe {
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarRunParams, hints),
            &mut dst.hints,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarRunParams, language),
            &mut dst.language,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarRunParams, canceller),
            &mut dst.canceller,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarRunParams, job),
            &mut dst.job,
        );
    }
    dst.struct_size = size_of::<RoarRunParams>();
    Some(dst)
}

fn split_hints(hints: &str) -> Vec<String> {
    let mut terms = Vec::new();
    let mut at = 0usize;
    while at < hints.len() {
        let end = hints[at..]
            .find(", ")
            .map_or(hints.len(), |rel| at + rel);
        if end > at {
            terms.push(hints[at..end].to_string());
        }
        if end == hints.len() {
            break;
        }
        at = end + 2;
    }
    terms
}

// Terminates a Whisper prompt with sentence-ending punctuation so Whisper does not treat a bare
// comma-separated identifier list as an unfinished list.
fn format_whisper_prompt(hints: &str) -> Option<String> {
    let trimmed = hints.trim_end();
    if trimmed.is_empty() {
        return None;
    }
    let last = trimmed.as_bytes()[trimmed.len() - 1];
    if last == b'.' || last == b'!' || last == b'?' {
        Some(trimmed.to_string())
    } else {
        let mut out = String::with_capacity(trimmed.len() + 1);
        out.push_str(trimmed);
        out.push('.');
        Some(out)
    }
}

fn empty_cstring() -> CString {
    CString::new("").unwrap()
}

fn make_cstring(s: &str) -> CString {
    CString::new(s).unwrap_or_else(|_| CString::new(s.replace('\0', " ")).unwrap())
}

fn elapsed_ms(t0: Instant) -> f64 {
    t0.elapsed().as_secs_f64() * 1000.0
}

/// Internal constructor used by tests to wrap any `SpeechModel` as a `RoarEngine`.
/// Not exported from the shared library (`core/cmake/roar.map` hides non-`roar_*` symbols).
pub fn engine_from_model(model: Box<dyn SpeechModel>) -> *mut RoarEngine {
    let caps = model.capabilities();
    let use_vocab = !caps.is_whisper && caps.supports_vocabulary;
    let backend = model.backend() as i32;
    let decoder_backend = model.decoder_backend() as i32;
    Box::into_raw(Box::new(RoarEngine {
        model,
        use_vocab,
        backend,
        decoder_backend,
    }))
}

fn run_once(
    eng: &mut RoarEngine,
    samples: &[f32],
    hints: &str,
    language: &str,
    cancel: CancelCheck<'_>,
) -> (Result<roar_core::TranscribeOutput, roar_core::RoarError>, usize) {
    let lang_opt = if language.is_empty() {
        None
    } else {
        Some(language)
    };
    let terms;
    let prompt_storage;
    let (vocab_slice, prompt_opt, hint_count): (&[String], Option<&str>, usize) = if eng.use_vocab {
        terms = split_hints(hints);
        let n = terms.len();
        (terms.as_slice(), None, n)
    } else {
        prompt_storage = format_whisper_prompt(hints);
        let n = prompt_storage.as_ref().map_or(0, String::len);
        (&[], prompt_storage.as_deref(), n)
    };
    let mut opts = RunOptions {
        language: lang_opt,
        vocabulary: vocab_slice,
        prompt: prompt_opt,
        cancel,
        observer: None,
    };
    let res = eng.model.transcribe(samples, &mut opts);
    (res, hint_count)
}

fn transcribe_inner(
    eng: &mut RoarEngine,
    samples: &[f32],
    hints_in: &str,
    lang_in: &str,
    canceller: Option<&Canceller>,
    job: i64,
) -> (i32, Box<RoarResultHandle>) {
    let t0 = Instant::now();
    let cancel = if job != 0 {
        CancelCheck::new(canceller, job)
    } else {
        CancelCheck::none()
    };

    if canceller.is_some_and(|c| c.is_cancelled(job)) {
        let hint_count = if eng.use_vocab {
            split_hints(hints_in).len()
        } else {
            hints_in.len()
        };
        log_warn(&format!(
            "transcribe_run: {} (cancelled), {} samples, hints {}",
            DetailCode::Cancelled.as_str(),
            samples.len(),
            hint_count
        ));
        return (
            ROAR_ERR_CANCELLED,
            Box::new(RoarResultHandle {
                has_text: false,
                text: empty_cstring(),
                language: empty_cstring(),
                detail: detail_cptr(DetailCode::Cancelled),
                timings: RoarTimings {
                    total_ms: elapsed_ms(t0),
                    ..RoarTimings::default()
                },
            }),
        );
    }

    let mut hint_str = hints_in.to_string();
    let mut lang_str = lang_in.to_string();

    let (mut result, mut hint_count) = run_once(eng, samples, &hint_str, &lang_str, cancel);

    // Hints the model refuses, or a carried language it doesn't have, shouldn't cost the words:
    // run again without them. Each is dropped at most once, in whichever order they come.
    while !canceller.is_some_and(|c| c.is_cancelled(job)) {
        let retry_code = match &result {
            Ok(out) => out.detail,
            Err(err) => err.detail,
        };
        if retry_code == DetailCode::InvalidArg && !hint_str.is_empty() {
            hint_str.clear();
        } else if retry_code == DetailCode::UnsupportedLanguage && !lang_str.is_empty() {
            lang_str.clear();
        } else {
            break;
        }
        let next = run_once(eng, samples, &hint_str, &lang_str, cancel);
        result = next.0;
        hint_count = next.1;
    }

    let total_ms = elapsed_ms(t0);
    let (status_code, has_text, text, out_lang, tm) = match result {
        Ok(out) => {
            let mut tm = RoarTimings::from(out.timings);
            tm.total_ms = total_ms;
            let lang = match out.language {
                Some(ref l) if !l.is_empty() => l.clone(),
                _ => lang_str.clone(),
            };
            let ok = matches!(
                out.detail,
                DetailCode::Ok | DetailCode::OutputTruncated | DetailCode::OutputRepetition
            );
            (out.detail, ok, out.text, lang, tm)
        }
        Err(err) => {
            let tm = RoarTimings {
                total_ms,
                ..RoarTimings::default()
            };
            (err.detail, false, String::new(), lang_str.clone(), tm)
        }
    };

    if status_code != DetailCode::Ok {
        log_warn(&format!(
            "transcribe_run: {}, {} samples, hints {}",
            status_code.as_str(),
            samples.len(),
            hint_count
        ));
    } else {
        log_info(&format!(
            "transcribe: audio={:.2}s mel_ms={:.1} enc_ms={:.1} dec_ms={:.1} total_ms={:.1} {}={}",
            (samples.len() as f64) / (ROAR_SAMPLE_RATE as f64),
            tm.mel_ms,
            tm.encode_ms,
            tm.decode_ms,
            tm.total_ms,
            if eng.use_vocab {
                "vocab_terms"
            } else {
                "prompt_bytes"
            },
            hint_count
        ));
    }

    let roar_status = status_code.to_run_status() as i32;
    let handle = Box::new(RoarResultHandle {
        has_text,
        text: if has_text {
            make_cstring(&text)
        } else {
            empty_cstring()
        },
        language: make_cstring(&out_lang),
        detail: detail_cptr(status_code),
        timings: tm,
    });
    (roar_status, handle)
}

/* ---- Canceller ---- */

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_canceller_create() -> *mut RoarCanceller {
    catch_unwind(AssertUnwindSafe(|| {
        Box::into_raw(Box::new(RoarCanceller {
            inner: Canceller::new(),
        }))
    }))
    .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_cancel(canceller: *mut RoarCanceller, job: i64) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !canceller.is_null() {
            unsafe {
                (*canceller).inner.cancel(job);
            }
        }
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_canceller_free(canceller: *mut RoarCanceller) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !canceller.is_null() {
            unsafe {
                drop(Box::from_raw(canceller));
            }
        }
    }));
}

/* ---- Engine ---- */

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_engine_params_init_sized(
    params: *mut RoarEngineParams,
    struct_size: usize,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if params.is_null() || struct_size == 0 {
            return;
        }
        unsafe {
            ptr::write_bytes(params as *mut u8, 0, struct_size);
            if struct_size < size_of::<usize>() {
                return;
            }
            let defaults = RoarEngineParams {
                struct_size,
                ..RoarEngineParams::default()
            };
            let dst = params as *mut u8;
            let src = &defaults as *const RoarEngineParams as *const u8;
            let fields = [
                (offset_of!(RoarEngineParams, struct_size), size_of::<usize>()),
                (offset_of!(RoarEngineParams, backend), size_of::<i32>()),
                (offset_of!(RoarEngineParams, threads), size_of::<i32>()),
                (
                    offset_of!(RoarEngineParams, decoder_backend),
                    size_of::<i32>(),
                ),
            ];
            for (off, sz) in fields {
                if struct_size >= off + sz {
                    ptr::copy_nonoverlapping(src.add(off), dst.add(off), sz);
                }
            }
        }
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_engine_params_init(params: *mut RoarEngineParams) {
    unsafe {
        roar_engine_params_init_sized(params, ENGINE_PARAMS_V010_SIZE);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_engine_load(
    params: *const RoarEngineParams,
    out: *mut *mut RoarEngine,
    detail: *mut *const c_char,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        unsafe {
            if !out.is_null() {
                *out = ptr::null_mut();
            }
            if !detail.is_null() {
                *detail = ptr::null();
            }
        }
        if out.is_null() {
            unsafe {
                set_detail(detail, DetailCode::InvalidArg);
            }
            return ROAR_ERR_INVALID_ARG;
        }
        let Some(full) = unpack_engine_params(params) else {
            unsafe {
                set_detail(detail, DetailCode::InvalidArg);
            }
            return ROAR_ERR_INVALID_ARG;
        };
        if full.model_path.is_null() {
            unsafe {
                set_detail(detail, DetailCode::InvalidArg);
            }
            return ROAR_ERR_INVALID_ARG;
        }
        let model_path_c = unsafe { CStr::from_ptr(full.model_path) };
        if model_path_c.to_bytes().is_empty() {
            unsafe {
                set_detail(detail, DetailCode::InvalidArg);
            }
            return ROAR_ERR_INVALID_ARG;
        }
        let Ok(model_path) = model_path_c.to_str() else {
            unsafe {
                set_detail(detail, DetailCode::InvalidArg);
            }
            return ROAR_ERR_INVALID_ARG;
        };
        if BackendKind::from_i32(full.backend).is_none()
            || !BackendKind::is_valid_decoder(full.decoder_backend)
        {
            unsafe {
                set_detail(detail, DetailCode::InvalidArg);
            }
            return ROAR_ERR_INVALID_ARG;
        }

        let t0 = Instant::now();
        let threads = full.threads.clamp(1, 8) as usize;
        let dsp_lib_dir = if full.dsp_lib_dir.is_null() {
            None
        } else {
            unsafe { CStr::from_ptr(full.dsp_lib_dir) }
                .to_str()
                .ok()
                .filter(|s| !s.is_empty())
                .map(std::path::PathBuf::from)
        };
        let pipeline_cache_dir = if full.pipeline_cache_dir.is_null() {
            None
        } else {
            unsafe { CStr::from_ptr(full.pipeline_cache_dir) }
                .to_str()
                .ok()
                .filter(|s| !s.is_empty())
                .map(std::path::PathBuf::from)
        };
        #[cfg(feature = "vulkan")]
        let vk_config = roar_vulkan::VulkanConfig {
            pipeline_cache_dir: pipeline_cache_dir.clone(),
            low_priority: full.low_priority != 0,
            decoder_backend: BackendKind::from_i32(full.decoder_backend)
                .unwrap_or(BackendKind::Auto),
        };
        #[cfg(not(feature = "vulkan"))]
        let _ = &pipeline_cache_dir;

        let model = match full.backend {
            ROAR_BACKEND_CPU => {
                let _ = &dsp_lib_dir;
                let gguf = match GgufFile::open(Path::new(model_path)) {
                    Ok(g) => g,
                    Err(err) => {
                        unsafe {
                            set_detail(detail, err.detail);
                        }
                        log_warn(&format!("transcribe_open: {}", err.detail.as_str()));
                        return err.detail.to_load_status() as i32;
                    }
                };
                CpuBackend.load_gguf(gguf, threads)
            }
            #[cfg(feature = "hexagon")]
            ROAR_BACKEND_HEXAGON => {
                match roar_hexagon::FastRpcTransport::open(dsp_lib_dir.as_deref()) {
                    Ok(transport) => match GgufFile::open(Path::new(model_path)) {
                        Ok(gguf) => roar_hexagon::HexagonBackend::new(dsp_lib_dir)
                            .load_with_transport(gguf, Box::new(transport), threads),
                        Err(err) => {
                            unsafe {
                                set_detail(detail, err.detail);
                            }
                            log_warn(&format!("transcribe_open: {}", err.detail.as_str()));
                            return err.detail.to_load_status() as i32;
                        }
                    },
                    Err(err) => Err(err),
                }
            }
            #[cfg(not(feature = "hexagon"))]
            ROAR_BACKEND_HEXAGON => {
                let _ = dsp_lib_dir;
                unsafe {
                    set_detail(detail, DetailCode::Backend);
                }
                return ROAR_ERR_BACKEND;
            }
            #[cfg(feature = "vulkan")]
            ROAR_BACKEND_GPU | ROAR_BACKEND_VULKAN => {
                let _ = &dsp_lib_dir;
                if !roar_vulkan::VulkanBackend::is_available() {
                    unsafe {
                        set_detail(detail, DetailCode::Backend);
                    }
                    return ROAR_ERR_BACKEND;
                }
                let gguf = match GgufFile::open(Path::new(model_path)) {
                    Ok(g) => g,
                    Err(err) => {
                        unsafe {
                            set_detail(detail, err.detail);
                        }
                        log_warn(&format!("transcribe_open: {}", err.detail.as_str()));
                        return err.detail.to_load_status() as i32;
                    }
                };
                roar_vulkan::VulkanBackend::new(vk_config).load_gguf(gguf, threads)
            }
            #[cfg(not(feature = "vulkan"))]
            ROAR_BACKEND_GPU | ROAR_BACKEND_VULKAN => {
                let _ = dsp_lib_dir;
                unsafe {
                    set_detail(detail, DetailCode::Backend);
                }
                return ROAR_ERR_BACKEND;
            }
            ROAR_BACKEND_OPENCL => {
                let _ = dsp_lib_dir;
                unsafe {
                    set_detail(detail, DetailCode::Backend);
                }
                return ROAR_ERR_BACKEND;
            }
            ROAR_BACKEND_AUTO => {
                // Resolution order: Hexagon (enc+dec) -> Vulkan -> CPU.
                #[allow(unused_mut)]
                let mut resolved: Option<roar_core::RoarResult<Box<dyn SpeechModel>>> = None;

                #[cfg(feature = "hexagon")]
                {
                    match roar_hexagon::FastRpcTransport::open(dsp_lib_dir.as_deref()) {
                        Ok(transport) => match GgufFile::open(Path::new(model_path)) {
                            Ok(gguf) => {
                                let hex = roar_hexagon::HexagonBackend::new(dsp_lib_dir.clone());
                                match hex.load_with_transport(gguf, Box::new(transport), threads) {
                                    Ok(m) => resolved = Some(Ok(m)),
                                    Err(err)
                                        if err.detail == DetailCode::Backend
                                            || err.detail == DetailCode::BackendBusy
                                            || err.detail == DetailCode::UnsupportedModel =>
                                    {
                                        log_info(&format!(
                                            "hexagon load failed ({}); trying next backend",
                                            err.message
                                        ));
                                    }
                                    Err(err) => resolved = Some(Err(err)),
                                }
                            }
                            Err(err) => {
                                unsafe {
                                    set_detail(detail, err.detail);
                                }
                                log_warn(&format!("transcribe_open: {}", err.detail.as_str()));
                                return err.detail.to_load_status() as i32;
                            }
                        },
                        Err(err) => {
                            log_info(&format!(
                                "hexagon unavailable ({}); trying next backend",
                                err.message
                            ));
                        }
                    }
                }
                #[cfg(not(feature = "hexagon"))]
                let _ = &dsp_lib_dir;

                #[cfg(feature = "vulkan")]
                if resolved.is_none() {
                    if roar_vulkan::VulkanBackend::is_available() {
                        match GgufFile::open(Path::new(model_path)) {
                            Ok(gguf) => {
                                match roar_vulkan::VulkanBackend::new(vk_config)
                                    .load_gguf(gguf, threads)
                                {
                                    Ok(m) => resolved = Some(Ok(m)),
                                    Err(err)
                                        if err.detail == DetailCode::Backend
                                            || err.detail == DetailCode::BackendBusy
                                            || err.detail == DetailCode::UnsupportedModel =>
                                    {
                                        log_info(&format!(
                                            "vulkan load failed ({}); falling back to CPU backend",
                                            err.message
                                        ));
                                    }
                                    Err(err) => resolved = Some(Err(err)),
                                }
                            }
                            Err(err) => {
                                unsafe {
                                    set_detail(detail, err.detail);
                                }
                                log_warn(&format!("transcribe_open: {}", err.detail.as_str()));
                                return err.detail.to_load_status() as i32;
                            }
                        }
                    } else {
                        log_info("vulkan unavailable; falling back to CPU backend");
                    }
                }

                match resolved {
                    Some(res) => res,
                    None => match GgufFile::open(Path::new(model_path)) {
                        Ok(gguf) => CpuBackend.load_gguf(gguf, threads),
                        Err(err) => {
                            unsafe {
                                set_detail(detail, err.detail);
                            }
                            log_warn(&format!("transcribe_open: {}", err.detail.as_str()));
                            return err.detail.to_load_status() as i32;
                        }
                    },
                }
            }
            _ => {
                unsafe {
                    set_detail(detail, DetailCode::InvalidArg);
                }
                return ROAR_ERR_INVALID_ARG;
            }
        };

        let model = match model {
            Ok(m) => m,
            Err(err) => {
                unsafe {
                    set_detail(detail, err.detail);
                }
                log_warn(&format!(
                    "transcribe_open: {} ({})",
                    err.detail.as_str(),
                    err.message
                ));
                return err.detail.to_load_status() as i32;
            }
        };

        let eng_ptr = engine_from_model(model);
        let eng = unsafe { &*eng_ptr };
        unsafe {
            set_detail(detail, DetailCode::Ok);
            *out = eng_ptr;
        }
        log_info(&format!(
            "engine load: load_ms={:.1} backend={} decoder={} vocab={}",
            elapsed_ms(t0),
            eng.backend,
            eng.decoder_backend,
            i32::from(eng.use_vocab)
        ));
        ROAR_OK
    }))
    .unwrap_or(ROAR_ERR_FAILED)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_engine_free(engine: *mut RoarEngine) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !engine.is_null() {
            unsafe {
                drop(Box::from_raw(engine));
            }
        }
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_engine_backend(engine: *const RoarEngine) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() {
            ROAR_BACKEND_CPU
        } else {
            unsafe { (*engine).backend }
        }
    }))
    .unwrap_or(ROAR_BACKEND_CPU)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_engine_decoder_backend(engine: *const RoarEngine) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() {
            ROAR_BACKEND_CPU
        } else {
            unsafe { (*engine).decoder_backend }
        }
    }))
    .unwrap_or(ROAR_BACKEND_CPU)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_run_params_init(params: *mut RoarRunParams) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if params.is_null() {
            return;
        }
        unsafe {
            ptr::write_bytes(params as *mut u8, 0, size_of::<RoarRunParams>());
            (*params).struct_size = size_of::<RoarRunParams>();
        }
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_transcribe(
    engine: *mut RoarEngine,
    samples: *const f32,
    count: usize,
    params: *const RoarRunParams,
    out: *mut *mut RoarResultHandle,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if !out.is_null() {
            unsafe {
                *out = ptr::null_mut();
            }
        }
        if engine.is_null()
            || samples.is_null()
            || count == 0
            || count > i32::MAX as usize
            || out.is_null()
        {
            return ROAR_ERR_INVALID_ARG;
        }
        let Some(rp) = unpack_run_params(params) else {
            return ROAR_ERR_INVALID_ARG;
        };
        let hints = if rp.hints.is_null() {
            ""
        } else {
            match unsafe { CStr::from_ptr(rp.hints).to_str() } {
                Ok(s) => s,
                Err(_) => return ROAR_ERR_INVALID_ARG,
            }
        };
        let lang = if rp.language.is_null() {
            ""
        } else {
            match unsafe { CStr::from_ptr(rp.language).to_str() } {
                Ok(s) => s,
                Err(_) => return ROAR_ERR_INVALID_ARG,
            }
        };
        let canceller = if rp.canceller.is_null() {
            None
        } else {
            Some(unsafe { &(*rp.canceller).inner })
        };
        let eng = unsafe { &mut *engine };
        let pcm = unsafe { slice::from_raw_parts(samples, count) };
        let (st, res) = transcribe_inner(eng, pcm, hints, lang, canceller, rp.job);
        unsafe {
            *out = Box::into_raw(res);
        }
        st
    }))
    .unwrap_or(ROAR_ERR_FAILED)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_transcribe_long(
    engine: *mut RoarEngine,
    samples: *const f32,
    count: usize,
    strict: i32,
    params: *const RoarRunParams,
    out: *mut *mut RoarResultHandle,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if !out.is_null() {
            unsafe {
                *out = ptr::null_mut();
            }
        }
        if engine.is_null() || samples.is_null() || count == 0 || out.is_null() {
            return ROAR_ERR_INVALID_ARG;
        }
        if count > i32::MAX as usize {
            return ROAR_ERR_INVALID_ARG;
        }
        let Some(rp) = unpack_run_params(params) else {
            return ROAR_ERR_INVALID_ARG;
        };
        let hints = if rp.hints.is_null() {
            ""
        } else {
            match unsafe { CStr::from_ptr(rp.hints).to_str() } {
                Ok(s) => s,
                Err(_) => return ROAR_ERR_INVALID_ARG,
            }
        };
        let mut carried_lang = if rp.language.is_null() {
            String::new()
        } else {
            match unsafe { CStr::from_ptr(rp.language).to_str() } {
                Ok(s) => s.to_string(),
                Err(_) => return ROAR_ERR_INVALID_ARG,
            }
        };
        let canceller = if rp.canceller.is_null() {
            None
        } else {
            Some(unsafe { &(*rp.canceller).inner })
        };
        let job = rp.job;
        let t0 = Instant::now();

        if canceller.is_some_and(|c| c.is_cancelled(job)) {
            let res = Box::new(RoarResultHandle {
                has_text: false,
                text: empty_cstring(),
                language: empty_cstring(),
                detail: detail_cptr(DetailCode::Cancelled),
                timings: RoarTimings {
                    total_ms: elapsed_ms(t0),
                    ..RoarTimings::default()
                },
            });
            unsafe {
                *out = Box::into_raw(res);
            }
            return ROAR_ERR_CANCELLED;
        }

        let eng = unsafe { &mut *engine };
        let pcm = unsafe { slice::from_raw_parts(samples, count) };
        let pieces = split_offline(pcm, strict != 0);

        let mut sum_tm = RoarTimings::default();
        let mut merged = String::new();
        let mut first_lang = String::new();
        let mut last_detail = detail_cptr(DetailCode::Ok);

        for (i, sp) in pieces.iter().enumerate() {
            if canceller.is_some_and(|c| c.is_cancelled(job)) {
                let res = Box::new(RoarResultHandle {
                    has_text: false,
                    text: empty_cstring(),
                    language: make_cstring(&first_lang),
                    detail: detail_cptr(DetailCode::Cancelled),
                    timings: RoarTimings {
                        mel_ms: sum_tm.mel_ms,
                        encode_ms: sum_tm.encode_ms,
                        decode_ms: sum_tm.decode_ms,
                        total_ms: elapsed_ms(t0),
                    },
                });
                unsafe {
                    *out = Box::into_raw(res);
                }
                return ROAR_ERR_CANCELLED;
            }

            let (pst, piece_res) = transcribe_inner(
                eng,
                sp.pcm.as_ref(),
                hints,
                &carried_lang,
                canceller,
                job,
            );
            sum_tm.mel_ms += piece_res.timings.mel_ms;
            sum_tm.encode_ms += piece_res.timings.encode_ms;
            sum_tm.decode_ms += piece_res.timings.decode_ms;
            if !piece_res.detail.is_null() {
                last_detail = piece_res.detail;
            }
            let piece_lang = piece_res.language.to_str().unwrap_or("");
            if !piece_lang.is_empty() && first_lang.is_empty() {
                first_lang = piece_lang.to_string();
                carried_lang = piece_lang.to_string();
            }

            if pst != ROAR_OK {
                let res = Box::new(RoarResultHandle {
                    has_text: false,
                    text: empty_cstring(),
                    language: make_cstring(&first_lang),
                    detail: last_detail,
                    timings: RoarTimings {
                        mel_ms: sum_tm.mel_ms,
                        encode_ms: sum_tm.encode_ms,
                        decode_ms: sum_tm.decode_ms,
                        total_ms: elapsed_ms(t0),
                    },
                });
                unsafe {
                    *out = Box::into_raw(res);
                }
                return pst;
            }

            let pt = if piece_res.has_text {
                piece_res.text.to_str().unwrap_or("")
            } else {
                ""
            };
            if i == 0 {
                merged = pt.to_string();
            } else {
                merged = merge_chunk_texts(&merged, pt, sp.piece.has_overlap, hints);
            }
        }

        let res = Box::new(RoarResultHandle {
            has_text: true,
            text: make_cstring(&merged),
            language: make_cstring(&first_lang),
            detail: last_detail,
            timings: RoarTimings {
                mel_ms: sum_tm.mel_ms,
                encode_ms: sum_tm.encode_ms,
                decode_ms: sum_tm.decode_ms,
                total_ms: elapsed_ms(t0),
            },
        });
        unsafe {
            *out = Box::into_raw(res);
        }
        ROAR_OK
    }))
    .unwrap_or(ROAR_ERR_FAILED)
}

/* ---- Result accessors ---- */

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_result_text(result: *const RoarResultHandle) -> *const c_char {
    catch_unwind(AssertUnwindSafe(|| {
        if result.is_null() {
            return ptr::null();
        }
        let r = unsafe { &*result };
        if r.has_text {
            r.text.as_ptr()
        } else {
            ptr::null()
        }
    }))
    .unwrap_or(ptr::null())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_result_language(result: *const RoarResultHandle) -> *const c_char {
    catch_unwind(AssertUnwindSafe(|| {
        if result.is_null() {
            return ptr::null();
        }
        let r = unsafe { &*result };
        if r.language.as_bytes().is_empty() {
            ptr::null()
        } else {
            r.language.as_ptr()
        }
    }))
    .unwrap_or(ptr::null())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_result_detail(result: *const RoarResultHandle) -> *const c_char {
    catch_unwind(AssertUnwindSafe(|| {
        if result.is_null() {
            return ptr::null();
        }
        unsafe { (*result).detail }
    }))
    .unwrap_or(ptr::null())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_result_timings(result: *const RoarResultHandle) -> RoarTimings {
    catch_unwind(AssertUnwindSafe(|| {
        if result.is_null() {
            RoarTimings::default()
        } else {
            unsafe { (*result).timings }
        }
    }))
    .unwrap_or_default()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_result_free(result: *mut RoarResultHandle) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !result.is_null() {
            unsafe {
                drop(Box::from_raw(result));
            }
        }
    }));
}
