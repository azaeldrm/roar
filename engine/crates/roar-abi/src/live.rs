//! C ABI bindings for `roar_live_*` matching `core/include/roar.h`.

use std::ffi::{c_char, CStr, CString};
use std::mem::{offset_of, size_of};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use roar_core::audio::{Live, LiveParams, LiveUpdate};
use roar_core::BackendKind;

use crate::engine::{
    roar_engine_backend, roar_result_free, roar_result_language, roar_result_text,
    roar_result_timings, roar_run_params_init, roar_transcribe,
};
use crate::types::{
    copy_field_if_present, write_sized_struct, RoarCanceller, RoarEngine, RoarFinish, RoarLiveFed,
    RoarLiveJob, RoarLiveParams, RoarLiveUpdate, RoarResultHandle, RoarRunParams,
    ROAR_ERR_CANCELLED, ROAR_ERR_FAILED, ROAR_ERR_INVALID_ARG, ROAR_OK,
};

pub struct RoarLive {
    inner: Live,
    // Worker-thread-only buffers so returned `*const c_char` pointers live until the worker's
    // next call on this `RoarLive`, and `feed`/`finish` never contend with them.
    step_audio: Vec<f32>,
    job_hints: Option<CString>,
    job_language: Option<CString>,
    update_committed: CString,
    update_partial: CString,
    update_language: Option<CString>,
}

impl RoarLive {
    fn new(params: LiveParams) -> Self {
        Self {
            inner: Live::new(params),
            step_audio: Vec::new(),
            job_hints: None,
            job_language: None,
            update_committed: CString::new("").unwrap(),
            update_partial: CString::new("").unwrap(),
            update_language: None,
        }
    }

    fn store_update(&mut self, u: LiveUpdate, ran: bool) -> RoarLiveUpdate {
        self.update_committed = to_cstring(&u.committed);
        self.update_partial = to_cstring(&u.partial);
        self.update_language = u.language.as_deref().map(to_cstring);
        RoarLiveUpdate {
            struct_size: size_of::<RoarLiveUpdate>(),
            committed: self.update_committed.as_ptr(),
            partial: self.update_partial.as_ptr(),
            language: self
                .update_language
                .as_deref()
                .map_or(ptr::null(), CStr::as_ptr),
            changed: i32::from(u.changed),
            ran: i32::from(ran),
            done: i32::from(u.done),
        }
    }
}

fn to_cstring(s: &str) -> CString {
    CString::new(s).unwrap_or_else(|_| CString::new(s.replace('\0', " ")).unwrap())
}

unsafe fn cstr_to_opt_string(p: *const c_char) -> Option<String> {
    if p.is_null() {
        None
    } else {
        Some(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
    }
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

fn unpack_live_params(src: *const RoarLiveParams) -> Option<RoarLiveParams> {
    let mut dst = RoarLiveParams::default();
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
            offset_of!(RoarLiveParams, first_ms),
            &mut dst.first_ms,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarLiveParams, interval_ms),
            &mut dst.interval_ms,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarLiveParams, min_ms),
            &mut dst.min_ms,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarLiveParams, max_ms),
            &mut dst.max_ms,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarLiveParams, pause_ms),
            &mut dst.pause_ms,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarLiveParams, strict),
            &mut dst.strict,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarLiveParams, hints),
            &mut dst.hints,
        );
        copy_field_if_present(
            base,
            caller_size,
            offset_of!(RoarLiveParams, language),
            &mut dst.language,
        );
    }
    dst.struct_size = size_of::<RoarLiveParams>();
    Some(dst)
}

unsafe fn init_sized_zero<T>(p: *mut T) {
    if p.is_null() {
        return;
    }
    unsafe {
        ptr::write_bytes(p as *mut u8, 0, size_of::<T>());
        *(p as *mut usize) = size_of::<T>();
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_live_params_init_sized(
    params: *mut RoarLiveParams,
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
            let defaults = RoarLiveParams::default();
            let copy_n = struct_size.min(size_of::<RoarLiveParams>());
            ptr::copy_nonoverlapping(
                &defaults as *const RoarLiveParams as *const u8,
                params as *mut u8,
                copy_n,
            );
            (*params).struct_size = struct_size;
        }
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_live_create(params: *const RoarLiveParams) -> *mut RoarLive {
    catch_unwind(AssertUnwindSafe(|| {
        let Some(full) = unpack_live_params(params) else {
            return ptr::null_mut();
        };
        let core_params = LiveParams {
            first_ms: full.first_ms,
            interval_ms: full.interval_ms,
            min_ms: full.min_ms,
            max_ms: full.max_ms,
            pause_ms: full.pause_ms,
            strict: full.strict != 0,
            hints: unsafe { cstr_to_opt_string(full.hints) }.unwrap_or_default(),
            language: unsafe { cstr_to_opt_string(full.language) }.unwrap_or_default(),
        };
        if !Live::valid_params(&core_params) {
            return ptr::null_mut();
        }
        Box::into_raw(Box::new(RoarLive::new(core_params)))
    }))
    .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_live_free(live: *mut RoarLive) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !live.is_null() {
            unsafe {
                drop(Box::from_raw(live));
            }
        }
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_live_fed_init(fed: *mut RoarLiveFed) {
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        init_sized_zero(fed);
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_live_update_init(update: *mut RoarLiveUpdate) {
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        init_sized_zero(update);
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_live_job_init(job: *mut RoarLiveJob) {
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        init_sized_zero(job);
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_live_feed(
    live: *mut RoarLive,
    pcm: *const i16,
    count: usize,
    out: *mut RoarLiveFed,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if live.is_null()
            || (count > 0 && pcm.is_null())
            || (!out.is_null() && unsafe { *(out as *const usize) } < size_of::<usize>())
        {
            return ROAR_ERR_INVALID_ARG;
        }
        let samples = if count == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(pcm, count) }
        };
        let fed = match unsafe { (*live).inner.feed(samples) } {
            Ok(f) => f,
            Err(status) => return status as i32,
        };
        if out.is_null() {
            return ROAR_OK;
        }
        let c_fed = RoarLiveFed {
            struct_size: size_of::<RoarLiveFed>(),
            level: fed.level,
            muted: i32::from(fed.muted),
            ready: i32::from(fed.ready),
        };
        unsafe { write_sized_struct(&c_fed, out) }
    }))
    .unwrap_or(ROAR_ERR_FAILED)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_live_feed_float(
    live: *mut RoarLive,
    samples: *const f32,
    count: usize,
    out: *mut RoarLiveFed,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if live.is_null()
            || (count > 0 && samples.is_null())
            || (!out.is_null() && unsafe { *(out as *const usize) } < size_of::<usize>())
        {
            return ROAR_ERR_INVALID_ARG;
        }
        let slice = if count == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(samples, count) }
        };
        let fed = match unsafe { (*live).inner.feed_float(slice) } {
            Ok(f) => f,
            Err(status) => return status as i32,
        };
        if out.is_null() {
            return ROAR_OK;
        }
        let c_fed = RoarLiveFed {
            struct_size: size_of::<RoarLiveFed>(),
            level: fed.level,
            muted: i32::from(fed.muted),
            ready: i32::from(fed.ready),
        };
        unsafe { write_sized_struct(&c_fed, out) }
    }))
    .unwrap_or(ROAR_ERR_FAILED)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_live_finish(
    live: *mut RoarLive,
    hints: *const c_char,
    out: *mut RoarFinish,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if live.is_null()
            || (!out.is_null() && unsafe { *(out as *const usize) } < size_of::<usize>())
        {
            return ROAR_ERR_INVALID_ARG;
        }
        let hints_opt = unsafe { cstr_to_opt_string(hints) };
        let finish = match unsafe { (*live).inner.finish(hints_opt.as_deref()) } {
            Ok(f) => f,
            Err(status) => return status as i32,
        };
        if out.is_null() {
            return ROAR_OK;
        }
        let c_finish = RoarFinish::from(finish);
        unsafe { write_sized_struct(&c_finish, out) }
    }))
    .unwrap_or(ROAR_ERR_FAILED)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_live_next(live: *mut RoarLive, job: *mut RoarLiveJob) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if live.is_null() || job.is_null() || unsafe { *(job as *const usize) } < size_of::<usize>()
        {
            return 0;
        }
        let l = unsafe { &mut *live };
        let Some(due) = l.inner.next() else {
            return 0;
        };
        l.job_hints = due.hints.as_deref().map(to_cstring);
        l.job_language = due.language.as_deref().map(to_cstring);
        let c_job = RoarLiveJob {
            struct_size: size_of::<RoarLiveJob>(),
            final_phrase: i32::from(due.final_phrase),
            start: due.start,
            end: due.end,
            samples: due.samples,
            hints: l.job_hints.as_deref().map_or(ptr::null(), CStr::as_ptr),
            language: l
                .job_language
                .as_deref()
                .map_or(ptr::null(), CStr::as_ptr),
        };
        if unsafe { write_sized_struct(&c_job, job) } == ROAR_OK {
            1
        } else {
            0
        }
    }))
    .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_live_audio(
    live: *mut RoarLive,
    out: *mut f32,
    capacity: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if live.is_null() || out.is_null() {
            return ROAR_ERR_INVALID_ARG;
        }
        let buf = if capacity == 0 {
            &mut []
        } else {
            unsafe { slice::from_raw_parts_mut(out, capacity) }
        };
        if unsafe { (*live).inner.audio(buf) } {
            ROAR_OK
        } else {
            ROAR_ERR_INVALID_ARG
        }
    }))
    .unwrap_or(ROAR_ERR_FAILED)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_live_accept(
    live: *mut RoarLive,
    text: *const c_char,
    language: *const c_char,
    ms: f64,
    backend: i32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if live.is_null() {
            return ROAR_ERR_INVALID_ARG;
        }
        let text_opt = unsafe { cstr_to_opt_string(text) };
        let lang_opt = unsafe { cstr_to_opt_string(language) };
        let kind = BackendKind::from_i32(backend).unwrap_or(BackendKind::Cpu);
        unsafe { (*live).inner.accept(text_opt.as_deref(), lang_opt.as_deref(), ms, kind) as i32 }
    }))
    .unwrap_or(ROAR_ERR_FAILED)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_live_text(
    live: *mut RoarLive,
    out: *mut RoarLiveUpdate,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if live.is_null() || out.is_null() || unsafe { *(out as *const usize) } < size_of::<usize>()
        {
            return ROAR_ERR_INVALID_ARG;
        }
        let l = unsafe { &mut *live };
        let update = l.inner.text();
        let c_update = l.store_update(update, false);
        unsafe { write_sized_struct(&c_update, out) }
    }))
    .unwrap_or(ROAR_ERR_FAILED)
}

unsafe fn live_step_inner(
    l: &mut RoarLive,
    engine: *mut RoarEngine,
    canceller: *mut RoarCanceller,
    job: i64,
    ran: &mut bool,
) -> i32 {
    let Some(due) = l.inner.next() else {
        return ROAR_OK;
    };
    *ran = true;
    l.step_audio.resize(due.samples, 0.0);
    if !l.inner.audio(&mut l.step_audio[..due.samples]) {
        return ROAR_ERR_FAILED;
    }

    let hints_c = due.hints.as_deref().map(to_cstring);
    let lang_c = due.language.as_deref().map(to_cstring);
    let mut run = RoarRunParams::default();
    unsafe {
        roar_run_params_init(&mut run);
    }
    run.hints = hints_c.as_deref().map_or(ptr::null(), CStr::as_ptr);
    run.language = lang_c.as_deref().map_or(ptr::null(), CStr::as_ptr);
    run.canceller = canceller;
    run.job = job;

    let mut raw: *mut RoarResultHandle = ptr::null_mut();
    let status = unsafe {
        roar_transcribe(engine, l.step_audio.as_ptr(), due.samples, &run, &mut raw)
    };
    let _guard = ResultGuard(raw);
    if status == ROAR_ERR_CANCELLED {
        return status;
    }
    let text_opt = if status == ROAR_OK {
        unsafe { cstr_to_opt_string(roar_result_text(raw)) }
    } else {
        None
    };
    let lang_opt = unsafe { cstr_to_opt_string(roar_result_language(raw)) };
    let total_ms = unsafe { roar_result_timings(raw).total_ms };
    let backend =
        BackendKind::from_i32(unsafe { roar_engine_backend(engine) }).unwrap_or(BackendKind::Cpu);
    let accepted = l
        .inner
        .accept(text_opt.as_deref(), lang_opt.as_deref(), total_ms, backend)
        as i32;
    if status != ROAR_OK && due.final_phrase {
        status
    } else {
        accepted
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_live_step(
    live: *mut RoarLive,
    engine: *mut RoarEngine,
    canceller: *mut RoarCanceller,
    job: i64,
    out: *mut RoarLiveUpdate,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if live.is_null()
            || engine.is_null()
            || out.is_null()
            || unsafe { *(out as *const usize) } < size_of::<usize>()
        {
            return ROAR_ERR_INVALID_ARG;
        }
        let l = unsafe { &mut *live };
        let mut ran = false;
        let status = unsafe { live_step_inner(l, engine, canceller, job, &mut ran) };
        let update = l.inner.text();
        let c_update = l.store_update(update, ran);
        let written = unsafe { write_sized_struct(&c_update, out) };
        if status != ROAR_OK {
            status
        } else {
            written
        }
    }))
    .unwrap_or(ROAR_ERR_FAILED)
}
