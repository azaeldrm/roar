//! JNI bindings for `dev.azaeldrm.roar.Core` (28 methods matching `core_jni.cpp`).

use std::mem::size_of;
use std::ptr;

use crate::audio::{
    roar_block_init, roar_chunker_capture, roar_chunker_create, roar_chunker_describe,
    roar_chunker_feed, roar_chunker_finish, roar_chunker_free, roar_chunker_params_init,
    roar_chunker_speech_span, roar_finish_init, roar_merge_texts, roar_pcm16_to_float,
    roar_pieces_count, roar_pieces_free, roar_pieces_get, roar_split, roar_threads_for,
    roar_wav_read, roar_wav_samples, roar_wav_size_pcm16, roar_wav_write_pcm16,
};
use crate::live::{
    roar_live_accept, roar_live_audio, roar_live_create, roar_live_fed_init, roar_live_feed,
    roar_live_feed_float, roar_live_finish, roar_live_free, roar_live_job_init, roar_live_next,
    roar_live_params_init, roar_live_text, roar_live_update_init, RoarLive,
};
use crate::roar_status_name;
use crate::roar_string_free;
use crate::types::{
    RoarBlock, RoarChunker, RoarChunkerParams, RoarFinish, RoarLiveFed, RoarLiveJob,
    RoarLiveParams, RoarLiveUpdate, RoarPiece, RoarPieces, ROAR_ERR_INVALID_USE, ROAR_ERR_OUT_OF_MEMORY,
    ROAR_OK,
};

use super::sys::{
    exception_check, jboolean, jbyte, jbyteArray, jdouble, jfloat, jfloatArray, jint, jintArray,
    jlong, jlongArray, jobject, jobjectArray, jshort, jshortArray, jstring, table,
    throw_iae, throw_iae_ptr, throw_oom, throw_oom_ptr, JNIEnv, JNI_ABORT, JNI_FALSE, JNI_TRUE,
};
use super::{
    bytes_to_java, cstr_to_java_bytes, cstring_from_bytes, direct_float_ro, direct_float_rw,
    direct_pcm16, jni_guard, read_bytes, to_jbool,
};

struct ChunkerHandle {
    chunker: *mut RoarChunker,
    max_end: i32,
}

static EMPTY_I16: i16 = 0;
static EMPTY_F32: f32 = 0.0;
static EMPTY_U8: u8 = 0;

unsafe fn check_piece_array(env: JNIEnv, arr: jintArray) -> bool {
    unsafe {
        if arr.is_null() || (table(env).GetArrayLength)(env, arr) < 5 {
            throw_iae(env, c"piece array needs at least 5 ints");
            return false;
        }
        true
    }
}

unsafe fn write_piece(env: JNIEnv, arr: jintArray, p: &RoarPiece) {
    let vals: [jint; 5] = [
        p.index,
        p.start,
        p.end,
        i32::from(p.has_overlap != 0),
        p.reason,
    ];
    unsafe {
        (table(env).SetIntArrayRegion)(env, arr, 0, 5, vals.as_ptr());
    }
}

unsafe fn as_chunker(env: JNIEnv, handle: jlong) -> *mut ChunkerHandle {
    if handle == 0 {
        unsafe {
            throw_iae(env, c"null chunker handle");
        }
        return ptr::null_mut();
    }
    handle as usize as *mut ChunkerHandle
}

unsafe fn as_pieces(env: JNIEnv, handle: jlong) -> *mut RoarPieces {
    if handle == 0 {
        unsafe {
            throw_iae(env, c"null pieces handle");
        }
        return ptr::null_mut();
    }
    handle as usize as *mut RoarPieces
}

unsafe fn as_live(env: JNIEnv, handle: jlong) -> *mut RoarLive {
    if handle == 0 {
        unsafe {
            throw_iae(env, c"null live handle");
        }
        return ptr::null_mut();
    }
    handle as usize as *mut RoarLive
}

unsafe fn check_live_fed_arrays(env: JNIEnv, level: jfloatArray, out: jintArray) -> bool {
    unsafe {
        let t = table(env);
        if level.is_null() || (t.GetArrayLength)(env, level) < 1 {
            throw_iae(env, c"level array needs at least 1 float");
            return false;
        }
        if out.is_null() || (t.GetArrayLength)(env, out) < 2 {
            throw_iae(env, c"out array needs at least 2 ints");
            return false;
        }
        true
    }
}

unsafe fn write_live_fed(
    env: JNIEnv,
    st: i32,
    fed: &RoarLiveFed,
    level: jfloatArray,
    out: jintArray,
) -> jboolean {
    unsafe {
        if st == ROAR_ERR_OUT_OF_MEMORY {
            throw_oom_ptr(env, roar_status_name(st));
            return JNI_FALSE;
        }
        if st == ROAR_ERR_INVALID_USE {
            return JNI_FALSE;
        }
        if st != ROAR_OK {
            throw_iae_ptr(env, roar_status_name(st));
            return JNI_FALSE;
        }
        let t = table(env);
        let lv: jfloat = fed.level;
        (t.SetFloatArrayRegion)(env, level, 0, 1, &lv);
        let flags: [jint; 2] = [i32::from(fed.muted != 0), i32::from(fed.ready != 0)];
        (t.SetIntArrayRegion)(env, out, 0, 2, flags.as_ptr());
        JNI_TRUE
    }
}

/* ---- Chunker (7) ---- */

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_chunkerCreate(
    env: JNIEnv,
    _thiz: jobject,
    min_ms: jint,
) -> jlong {
    unsafe {
        jni_guard(env, 0, || {
            let mut params = RoarChunkerParams::default();
            roar_chunker_params_init(&mut params, size_of::<RoarChunkerParams>());
            params.min_ms = min_ms;
            let c = roar_chunker_create(&params);
            if c.is_null() {
                if min_ms <= 0 || min_ms > params.max_ms {
                    throw_iae(env, c"invalid minMs");
                } else {
                    throw_oom(env, c"chunker create failed");
                }
                return 0;
            }
            let h = Box::new(ChunkerHandle {
                chunker: c,
                max_end: 0,
            });
            Box::into_raw(h) as usize as jlong
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_chunkerFree(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
) {
    unsafe {
        jni_guard(env, (), || {
            if handle == 0 {
                return;
            }
            let h = Box::from_raw(handle as usize as *mut ChunkerHandle);
            roar_chunker_free(h.chunker);
        });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_chunkerFeed(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
    pcm: jobject,
    offset: jint,
    count: jint,
    rms: jdouble,
    piece: jintArray,
) -> jboolean {
    unsafe {
        jni_guard(env, JNI_FALSE, || {
            let h = as_chunker(env, handle);
            if h.is_null() {
                return JNI_FALSE;
            }
            let Some((ptr, cap_samples)) = direct_pcm16(env, pcm) else {
                return JNI_FALSE;
            };
            if !check_piece_array(env, piece) {
                return JNI_FALSE;
            }
            let end = i64::from(offset) + i64::from(count);
            if offset < 0 || count < 0 || end > cap_samples || end > i64::from(i32::MAX) {
                throw_iae(env, c"pcm range out of bounds");
                return JNI_FALSE;
            }
            if end as i32 > (*h).max_end {
                (*h).max_end = end as i32;
            }
            let mut p = RoarPiece::default();
            let fired = roar_chunker_feed((*h).chunker, ptr, offset, count, rms, &mut p);
            if fired != 0 {
                write_piece(env, piece, &p);
                return JNI_TRUE;
            }
            JNI_FALSE
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_chunkerCapture(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
    pcm: jobject,
    offset: jint,
    count: jint,
    level: jfloatArray,
    piece: jintArray,
) -> jint {
    unsafe {
        jni_guard(env, 0, || {
            let h = as_chunker(env, handle);
            if h.is_null() {
                return 0;
            }
            let Some((ptr, cap_samples)) = direct_pcm16(env, pcm) else {
                return 0;
            };
            if level.is_null() || (table(env).GetArrayLength)(env, level) < 1 {
                throw_iae(env, c"level array needs at least 1 float");
                return 0;
            }
            if !check_piece_array(env, piece) {
                return 0;
            }
            let end = i64::from(offset) + i64::from(count);
            if offset < 0 || count < 0 || end > cap_samples || end > i64::from(i32::MAX) {
                throw_iae(env, c"pcm range out of bounds");
                return 0;
            }
            let mut blk = RoarBlock::default();
            roar_block_init(&mut blk, size_of::<RoarBlock>());
            let st = roar_chunker_capture((*h).chunker, ptr, offset, count, &mut blk);
            if st != ROAR_OK {
                throw_iae_ptr(env, roar_status_name(st));
                return 0;
            }
            if blk.muted != 0 {
                return 2;
            }
            if end as i32 > (*h).max_end {
                (*h).max_end = end as i32;
            }
            let lv: jfloat = blk.level;
            (table(env).SetFloatArrayRegion)(env, level, 0, 1, &lv);
            if blk.has_piece != 0 {
                write_piece(env, piece, &blk.piece);
                return 1;
            }
            0
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_chunkerFinish(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
    pcm: jobject,
    strict: jboolean,
    span: jintArray,
    audio_ms: jlongArray,
    piece: jintArray,
) -> jint {
    unsafe {
        jni_guard(env, 0, || {
            let h = as_chunker(env, handle);
            if h.is_null() {
                return 0;
            }
            let Some((ptr, cap_samples)) = direct_pcm16(env, pcm) else {
                return 0;
            };
            if cap_samples < i64::from((*h).max_end) {
                throw_iae(env, c"pcm buffer smaller than fed audio");
                return 0;
            }
            let t = table(env);
            if span.is_null() || (t.GetArrayLength)(env, span) < 3 {
                throw_iae(env, c"span array needs at least 3 ints");
                return 0;
            }
            if audio_ms.is_null() || (t.GetArrayLength)(env, audio_ms) < 1 {
                throw_iae(env, c"audioMs array needs at least 1 long");
                return 0;
            }
            if !check_piece_array(env, piece) {
                return 0;
            }
            let mut fin = RoarFinish::default();
            roar_finish_init(&mut fin, size_of::<RoarFinish>());
            let st = roar_chunker_finish((*h).chunker, ptr, i32::from(strict != 0), &mut fin);
            if st != ROAR_OK {
                throw_iae_ptr(env, roar_status_name(st));
                return 0;
            }
            let sp: [jint; 3] = [fin.start, fin.end, i32::from(fin.has_tail != 0)];
            (t.SetIntArrayRegion)(env, span, 0, 3, sp.as_ptr());
            let ams: jlong = fin.audio_ms;
            (t.SetLongArrayRegion)(env, audio_ms, 0, 1, &ams);
            if fin.has_tail != 0 {
                write_piece(env, piece, &fin.tail);
            }
            fin.kind
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_chunkerSpeechSpan(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
    strict: jboolean,
    span: jintArray,
) -> jboolean {
    unsafe {
        jni_guard(env, JNI_FALSE, || {
            let h = as_chunker(env, handle);
            if h.is_null() {
                return JNI_FALSE;
            }
            let t = table(env);
            if span.is_null() || (t.GetArrayLength)(env, span) < 2 {
                throw_iae(env, c"span array needs at least 2 ints");
                return JNI_FALSE;
            }
            let mut s: i32 = 0;
            let mut e: i32 = 0;
            if roar_chunker_speech_span((*h).chunker, i32::from(strict != 0), &mut s, &mut e) == 0 {
                return JNI_FALSE;
            }
            let sp: [jint; 2] = [s, e];
            (t.SetIntArrayRegion)(env, span, 0, 2, sp.as_ptr());
            JNI_TRUE
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_chunkerDescribe(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
) -> jstring {
    unsafe {
        jni_guard(env, ptr::null_mut(), || {
            let h = as_chunker(env, handle);
            if h.is_null() {
                return ptr::null_mut();
            }
            let desc = roar_chunker_describe((*h).chunker);
            if desc.is_null() {
                throw_oom(env, c"chunkerDescribe failed");
                return ptr::null_mut();
            }
            let out = (table(env).NewStringUTF)(env, desc);
            roar_string_free(desc);
            out
        })
    }
}

/* ---- Audio / Pieces / Merge / WAV / Threads (11) ---- */

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_pcmToFloat(
    env: JNIEnv,
    _thiz: jobject,
    pcm: jobject,
    start: jint,
    end: jint,
    out: jobject,
) {
    unsafe {
        jni_guard(env, (), || {
            let Some((in_ptr, in_cap)) = direct_pcm16(env, pcm) else {
                return;
            };
            let Some((out_ptr, out_cap)) = direct_float_rw(env, out) else {
                return;
            };
            if start < 0 || end < start || i64::from(end) > in_cap {
                throw_iae(env, c"pcm range out of bounds");
                return;
            }
            let st = roar_pcm16_to_float(in_ptr, start, end, out_ptr, out_cap as usize);
            if st != ROAR_OK {
                throw_iae_ptr(env, roar_status_name(st));
            }
        });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_split(
    env: JNIEnv,
    _thiz: jobject,
    audio: jobject,
    count: jint,
    strict: jboolean,
) -> jlong {
    unsafe {
        jni_guard(env, 0, || {
            let Some((ptr, cap)) = direct_float_ro(env, audio) else {
                return 0;
            };
            if count < 0 || i64::from(count) > cap {
                throw_iae(env, c"audio count out of bounds");
                return 0;
            }
            let mut pieces: *mut RoarPieces = ptr::null_mut();
            let st = roar_split(ptr, count as usize, i32::from(strict != 0), &mut pieces);
            if st == ROAR_ERR_OUT_OF_MEMORY {
                throw_oom_ptr(env, roar_status_name(st));
                return 0;
            }
            if st != ROAR_OK {
                throw_iae_ptr(env, roar_status_name(st));
                return 0;
            }
            pieces as usize as jlong
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_piecesCount(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
) -> jint {
    unsafe {
        jni_guard(env, 0, || {
            let p = as_pieces(env, handle);
            if p.is_null() {
                return 0;
            }
            roar_pieces_count(p)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_piecesGet(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
    index: jint,
    piece: jintArray,
) -> jint {
    unsafe {
        jni_guard(env, 0, || {
            let ps = as_pieces(env, handle);
            if ps.is_null() {
                return 0;
            }
            if !check_piece_array(env, piece) {
                return 0;
            }
            let mut p = RoarPiece::default();
            let mut pcm: *const f32 = ptr::null();
            let mut count: usize = 0;
            let st = roar_pieces_get(ps, index, &mut p, &mut pcm, &mut count);
            if st != ROAR_OK {
                throw_iae_ptr(env, roar_status_name(st));
                return 0;
            }
            write_piece(env, piece, &p);
            count as jint
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_piecesCopy(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
    index: jint,
    out: jobject,
) {
    unsafe {
        jni_guard(env, (), || {
            let ps = as_pieces(env, handle);
            if ps.is_null() {
                return;
            }
            let Some((out_ptr, out_cap)) = direct_float_rw(env, out) else {
                return;
            };
            let mut p = RoarPiece::default();
            let mut pcm: *const f32 = ptr::null();
            let mut count: usize = 0;
            let st = roar_pieces_get(ps, index, &mut p, &mut pcm, &mut count);
            if st != ROAR_OK {
                throw_iae_ptr(env, roar_status_name(st));
                return;
            }
            if (out_cap as usize) < count {
                throw_iae(env, c"output FloatBuffer too small");
                return;
            }
            if count > 0 && !pcm.is_null() {
                ptr::copy_nonoverlapping(pcm, out_ptr, count);
            }
        });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_piecesFree(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
) {
    unsafe {
        jni_guard(env, (), || {
            roar_pieces_free(handle as usize as *mut RoarPieces);
        });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_mergeTexts(
    env: JNIEnv,
    _thiz: jobject,
    prev: jbyteArray,
    next: jbyteArray,
    overlap: jboolean,
    hints: jbyteArray,
) -> jbyteArray {
    unsafe {
        jni_guard(env, ptr::null_mut(), || {
            if prev.is_null() || next.is_null() {
                throw_iae(env, c"null text bytes");
                return ptr::null_mut();
            }
            let mut prev_b = Vec::new();
            let mut next_b = Vec::new();
            if !read_bytes(env, prev, &mut prev_b) || !read_bytes(env, next, &mut next_b) {
                return ptr::null_mut();
            }
            let prev_c = cstring_from_bytes(&prev_b);
            let next_c = cstring_from_bytes(&next_b);
            let hints_c = if !hints.is_null() {
                let mut hints_b = Vec::new();
                if !read_bytes(env, hints, &mut hints_b) {
                    return ptr::null_mut();
                }
                Some(cstring_from_bytes(&hints_b))
            } else {
                None
            };
            let hints_ptr = hints_c.as_ref().map_or(ptr::null(), |c| c.as_ptr());
            let merged = roar_merge_texts(
                prev_c.as_ptr(),
                next_c.as_ptr(),
                i32::from(overlap != 0),
                hints_ptr,
            );
            if merged.is_null() {
                throw_oom(env, c"mergeTexts failed");
                return ptr::null_mut();
            }
            let out = cstr_to_java_bytes(env, merged);
            roar_string_free(merged);
            out
        })
    }
}

struct ByteArrayElementsGuard {
    env: JNIEnv,
    arr: jbyteArray,
    raw: *mut jbyte,
}

impl Drop for ByteArrayElementsGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                (table(self.env).ReleaseByteArrayElements)(self.env, self.arr, self.raw, JNI_ABORT);
            }
        }
    }
}

struct ShortArrayElementsGuard {
    env: JNIEnv,
    arr: jshortArray,
    raw: *mut jshort,
}

impl Drop for ShortArrayElementsGuard {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                (table(self.env).ReleaseShortArrayElements)(
                    self.env, self.arr, self.raw, JNI_ABORT,
                );
            }
        }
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

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_wavSamples(
    env: JNIEnv,
    _thiz: jobject,
    bytes: jbyteArray,
) -> jint {
    unsafe {
        jni_guard(env, 0, || {
            if bytes.is_null() {
                throw_iae(env, c"null wav bytes");
                return 0;
            }
            let t = table(env);
            let len = (t.GetArrayLength)(env, bytes);
            let guard = if len > 0 {
                let raw = (t.GetByteArrayElements)(env, bytes, ptr::null_mut());
                if raw.is_null() {
                    return 0;
                }
                Some(ByteArrayElementsGuard {
                    env,
                    arr: bytes,
                    raw,
                })
            } else {
                None
            };
            let ptr = guard
                .as_ref()
                .map_or(&EMPTY_U8 as *const u8, |g| g.raw.cast::<u8>());
            let mut err = [0 as std::ffi::c_char; 256];
            let n = roar_wav_samples(ptr, len.max(0) as usize, err.as_mut_ptr(), err.len());
            drop(guard);
            if n < 0 {
                let msg = if err[0] != 0 {
                    err.as_ptr()
                } else {
                    c"invalid WAV".as_ptr()
                };
                throw_iae_ptr(env, msg);
                return 0;
            }
            if n > i64::from(i32::MAX) {
                throw_iae(env, c"WAV too large");
                return 0;
            }
            n as jint
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_wavRead(
    env: JNIEnv,
    _thiz: jobject,
    bytes: jbyteArray,
    out: jobject,
) {
    unsafe {
        jni_guard(env, (), || {
            if bytes.is_null() {
                throw_iae(env, c"null wav bytes");
                return;
            }
            let Some((out_ptr, out_cap)) = direct_float_rw(env, out) else {
                return;
            };
            let t = table(env);
            let len = (t.GetArrayLength)(env, bytes);
            let guard = if len > 0 {
                let raw = (t.GetByteArrayElements)(env, bytes, ptr::null_mut());
                if raw.is_null() {
                    return;
                }
                Some(ByteArrayElementsGuard {
                    env,
                    arr: bytes,
                    raw,
                })
            } else {
                None
            };
            let ptr = guard
                .as_ref()
                .map_or(&EMPTY_U8 as *const u8, |g| g.raw.cast::<u8>());
            let mut err = [0 as std::ffi::c_char; 256];
            let st = roar_wav_read(
                ptr,
                len.max(0) as usize,
                out_ptr,
                out_cap as usize,
                err.as_mut_ptr(),
                err.len(),
            );
            drop(guard);
            if st != ROAR_OK {
                let msg = if err[0] != 0 {
                    err.as_ptr()
                } else {
                    roar_status_name(st)
                };
                throw_iae_ptr(env, msg);
            }
        });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_wavEncode(
    env: JNIEnv,
    _thiz: jobject,
    samples: jobject,
    count: jint,
) -> jbyteArray {
    unsafe {
        jni_guard(env, ptr::null_mut(), || {
            let Some((ptr, cap)) = direct_float_ro(env, samples) else {
                return ptr::null_mut();
            };
            if count < 0 || i64::from(count) > cap {
                throw_iae(env, c"sample count out of bounds");
                return ptr::null_mut();
            }
            let sz = roar_wav_size_pcm16(count as usize);
            if sz == 0 || sz > i32::MAX as usize {
                throw_iae(env, c"WAV too large");
                return ptr::null_mut();
            }
            let mut buf = vec![0u8; sz];
            let st = roar_wav_write_pcm16(ptr, count as usize, buf.as_mut_ptr(), buf.len());
            if st != ROAR_OK {
                throw_iae_ptr(env, roar_status_name(st));
                return ptr::null_mut();
            }
            bytes_to_java(env, &buf)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_threadsFor(
    env: JNIEnv,
    _thiz: jobject,
    max_freqs: jlongArray,
    cores: jint,
) -> jint {
    unsafe {
        jni_guard(env, 0, || {
            if max_freqs.is_null() {
                throw_iae(env, c"null maxFreqs");
                return 0;
            }
            let t = table(env);
            let len = (t.GetArrayLength)(env, max_freqs);
            let mut freqs = vec![0i64; len.max(0) as usize];
            if len > 0 {
                (t.GetLongArrayRegion)(env, max_freqs, 0, len, freqs.as_mut_ptr());
                if exception_check(env) {
                    return 0;
                }
            }
            let ptr = if freqs.is_empty() {
                ptr::null()
            } else {
                freqs.as_ptr()
            };
            roar_threads_for(ptr, freqs.len() as i32, cores)
        })
    }
}

/* ---- Live transcription (10) ---- */

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_liveCreate(
    env: JNIEnv,
    _thiz: jobject,
    hints: jbyteArray,
    language: jbyteArray,
    strict: jboolean,
) -> jlong {
    unsafe {
        jni_guard(env, 0, || {
            let mut params = RoarLiveParams::default();
            roar_live_params_init(&mut params, size_of::<RoarLiveParams>());
            params.strict = i32::from(strict != 0);
            let hints_c = if !hints.is_null() {
                let mut hints_b = Vec::new();
                if !read_bytes(env, hints, &mut hints_b) {
                    return 0;
                }
                let c = cstring_from_bytes(&hints_b);
                params.hints = c.as_ptr();
                Some(c)
            } else {
                None
            };
            let lang_c = if !language.is_null() {
                let mut lang_b = Vec::new();
                if !read_bytes(env, language, &mut lang_b) {
                    return 0;
                }
                let c = cstring_from_bytes(&lang_b);
                params.language = c.as_ptr();
                Some(c)
            } else {
                None
            };
            let live = roar_live_create(&params);
            drop((hints_c, lang_c));
            if live.is_null() {
                throw_oom(env, c"live create failed");
                return 0;
            }
            live as usize as jlong
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_liveFree(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
) {
    unsafe {
        jni_guard(env, (), || {
            roar_live_free(handle as usize as *mut RoarLive);
        });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_liveFeed(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
    pcm: jshortArray,
    offset: jint,
    count: jint,
    level: jfloatArray,
    out: jintArray,
) -> jboolean {
    unsafe {
        jni_guard(env, JNI_FALSE, || {
            let live = as_live(env, handle);
            if live.is_null() {
                return JNI_FALSE;
            }
            if pcm.is_null() {
                throw_iae(env, c"null pcm array");
                return JNI_FALSE;
            }
            if !check_live_fed_arrays(env, level, out) {
                return JNI_FALSE;
            }
            let t = table(env);
            let len = (t.GetArrayLength)(env, pcm);
            let end = i64::from(offset) + i64::from(count);
            if offset < 0 || count < 0 || end > i64::from(len) {
                throw_iae(env, c"pcm range out of bounds");
                return JNI_FALSE;
            }
            let guard = if count > 0 {
                let raw = (t.GetShortArrayElements)(env, pcm, ptr::null_mut());
                if raw.is_null() {
                    return JNI_FALSE;
                }
                Some(ShortArrayElementsGuard {
                    env,
                    arr: pcm,
                    raw,
                })
            } else {
                None
            };
            let ptr = guard
                .as_ref()
                .map_or(&EMPTY_I16 as *const i16, |g| g.raw.add(offset as usize));
            let mut fed = RoarLiveFed::default();
            roar_live_fed_init(&mut fed, size_of::<RoarLiveFed>());
            let st = roar_live_feed(live, ptr, count as usize, &mut fed);
            drop(guard);
            write_live_fed(env, st, &fed, level, out)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_liveFeedFloat(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
    samples: jfloatArray,
    offset: jint,
    count: jint,
    level: jfloatArray,
    out: jintArray,
) -> jboolean {
    unsafe {
        jni_guard(env, JNI_FALSE, || {
            let live = as_live(env, handle);
            if live.is_null() {
                return JNI_FALSE;
            }
            if samples.is_null() {
                throw_iae(env, c"null samples array");
                return JNI_FALSE;
            }
            if !check_live_fed_arrays(env, level, out) {
                return JNI_FALSE;
            }
            let t = table(env);
            let len = (t.GetArrayLength)(env, samples);
            let end = i64::from(offset) + i64::from(count);
            if offset < 0 || count < 0 || end > i64::from(len) {
                throw_iae(env, c"samples range out of bounds");
                return JNI_FALSE;
            }
            let guard = if count > 0 {
                let raw = (t.GetFloatArrayElements)(env, samples, ptr::null_mut());
                if raw.is_null() {
                    return JNI_FALSE;
                }
                Some(FloatArrayElementsGuard {
                    env,
                    arr: samples,
                    raw,
                })
            } else {
                None
            };
            let ptr = guard
                .as_ref()
                .map_or(&EMPTY_F32 as *const f32, |g| g.raw.add(offset as usize));
            let mut fed = RoarLiveFed::default();
            roar_live_fed_init(&mut fed, size_of::<RoarLiveFed>());
            let st = roar_live_feed_float(live, ptr, count as usize, &mut fed);
            drop(guard);
            write_live_fed(env, st, &fed, level, out)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_liveFeedBuffer(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
    pcm: jobject,
    offset: jint,
    count: jint,
    level: jfloatArray,
    out: jintArray,
) -> jboolean {
    unsafe {
        jni_guard(env, JNI_FALSE, || {
            let live = as_live(env, handle);
            if live.is_null() {
                return JNI_FALSE;
            }
            let Some((ptr, cap_samples)) = direct_pcm16(env, pcm) else {
                return JNI_FALSE;
            };
            if !check_live_fed_arrays(env, level, out) {
                return JNI_FALSE;
            }
            let end = i64::from(offset) + i64::from(count);
            if offset < 0 || count < 0 || end > cap_samples {
                throw_iae(env, c"pcm range out of bounds");
                return JNI_FALSE;
            }
            let slice_ptr = if count > 0 {
                ptr.add(offset as usize)
            } else {
                &EMPTY_I16
            };
            let mut fed = RoarLiveFed::default();
            roar_live_fed_init(&mut fed, size_of::<RoarLiveFed>());
            let st = roar_live_feed(live, slice_ptr, count as usize, &mut fed);
            write_live_fed(env, st, &fed, level, out)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_liveFinish(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
    hints: jbyteArray,
    audio_ms: jlongArray,
) -> jint {
    unsafe {
        jni_guard(env, -1, || {
            let live = as_live(env, handle);
            if live.is_null() {
                return -1;
            }
            let t = table(env);
            if audio_ms.is_null() || (t.GetArrayLength)(env, audio_ms) < 1 {
                throw_iae(env, c"audioMs array needs at least 1 long");
                return -1;
            }
            let hints_c = if !hints.is_null() {
                let mut hints_b = Vec::new();
                if !read_bytes(env, hints, &mut hints_b) {
                    return -1;
                }
                Some(cstring_from_bytes(&hints_b))
            } else {
                None
            };
            let hints_ptr = hints_c.as_ref().map_or(ptr::null(), |c| c.as_ptr());
            let mut fin = RoarFinish::default();
            roar_finish_init(&mut fin, size_of::<RoarFinish>());
            let st = roar_live_finish(live, hints_ptr, &mut fin);
            if st == ROAR_ERR_OUT_OF_MEMORY {
                throw_oom_ptr(env, roar_status_name(st));
                return -1;
            }
            if st == ROAR_ERR_INVALID_USE {
                return -1;
            }
            if st != ROAR_OK {
                throw_iae_ptr(env, roar_status_name(st));
                return -1;
            }
            let ams: jlong = fin.audio_ms;
            (t.SetLongArrayRegion)(env, audio_ms, 0, 1, &ams);
            fin.kind
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_liveNext(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
    info: jintArray,
    meta: jobjectArray,
) -> jboolean {
    unsafe {
        jni_guard(env, JNI_FALSE, || {
            let live = as_live(env, handle);
            if live.is_null() {
                return JNI_FALSE;
            }
            let t = table(env);
            if info.is_null() || (t.GetArrayLength)(env, info) < 4 {
                throw_iae(env, c"info array needs at least 4 ints");
                return JNI_FALSE;
            }
            if meta.is_null() || (t.GetArrayLength)(env, meta) < 2 {
                throw_iae(env, c"meta array needs at least 2 byte arrays");
                return JNI_FALSE;
            }
            let mut job = RoarLiveJob::default();
            roar_live_job_init(&mut job, size_of::<RoarLiveJob>());
            if roar_live_next(live, &mut job) == 0 {
                return JNI_FALSE;
            }
            if job.samples > i32::MAX as usize {
                throw_oom(env, c"live job too large");
                return JNI_FALSE;
            }
            let vals: [jint; 4] = [
                i32::from(job.final_phrase != 0),
                job.start,
                job.end,
                job.samples as jint,
            ];
            (t.SetIntArrayRegion)(env, info, 0, 4, vals.as_ptr());
            let h_bytes = cstr_to_java_bytes(env, job.hints);
            if exception_check(env) {
                return JNI_FALSE;
            }
            let l_bytes = cstr_to_java_bytes(env, job.language);
            if exception_check(env) {
                if !h_bytes.is_null() {
                    (t.DeleteLocalRef)(env, h_bytes);
                }
                return JNI_FALSE;
            }
            (t.SetObjectArrayElement)(env, meta, 0, h_bytes);
            (t.SetObjectArrayElement)(env, meta, 1, l_bytes);
            if !h_bytes.is_null() {
                (t.DeleteLocalRef)(env, h_bytes);
            }
            if !l_bytes.is_null() {
                (t.DeleteLocalRef)(env, l_bytes);
            }
            to_jbool(true)
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_liveAudio(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
    out: jobject,
) {
    unsafe {
        jni_guard(env, (), || {
            let live = as_live(env, handle);
            if live.is_null() {
                return;
            }
            let Some((out_ptr, out_cap)) = direct_float_rw(env, out) else {
                return;
            };
            let st = roar_live_audio(live, out_ptr, out_cap as usize);
            if st != ROAR_OK {
                throw_iae_ptr(env, roar_status_name(st));
            }
        });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_liveAccept(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
    text: jbyteArray,
    language: jbyteArray,
    ms: jdouble,
    route: jint,
) {
    unsafe {
        jni_guard(env, (), || {
            let live = as_live(env, handle);
            if live.is_null() {
                return;
            }
            let text_c = if !text.is_null() {
                let mut text_b = Vec::new();
                if !read_bytes(env, text, &mut text_b) {
                    return;
                }
                Some(cstring_from_bytes(&text_b))
            } else {
                None
            };
            let lang_c = if !language.is_null() {
                let mut lang_b = Vec::new();
                if !read_bytes(env, language, &mut lang_b) {
                    return;
                }
                Some(cstring_from_bytes(&lang_b))
            } else {
                None
            };
            let text_ptr = text_c.as_ref().map_or(ptr::null(), |c| c.as_ptr());
            let lang_ptr = lang_c.as_ref().map_or(ptr::null(), |c| c.as_ptr());
            let st = roar_live_accept(live, text_ptr, lang_ptr, ms, route);
            if st == ROAR_ERR_OUT_OF_MEMORY {
                throw_oom_ptr(env, roar_status_name(st));
            } else if st != ROAR_OK {
                throw_iae_ptr(env, roar_status_name(st));
            }
        });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_dev_azaeldrm_roar_Core_liveText(
    env: JNIEnv,
    _thiz: jobject,
    handle: jlong,
    text: jobjectArray,
    flags: jintArray,
) {
    unsafe {
        jni_guard(env, (), || {
            let live = as_live(env, handle);
            if live.is_null() {
                return;
            }
            let t = table(env);
            if text.is_null() || (t.GetArrayLength)(env, text) < 3 {
                throw_iae(env, c"text array needs at least 3 byte arrays");
                return;
            }
            if flags.is_null() || (t.GetArrayLength)(env, flags) < 2 {
                throw_iae(env, c"flags array needs at least 2 ints");
                return;
            }
            let mut u = RoarLiveUpdate::default();
            roar_live_update_init(&mut u, size_of::<RoarLiveUpdate>());
            let st = roar_live_text(live, &mut u);
            if st != ROAR_OK {
                throw_iae_ptr(env, roar_status_name(st));
                return;
            }
            let c_ptr = if u.committed.is_null() {
                c"".as_ptr()
            } else {
                u.committed
            };
            let c_bytes = cstr_to_java_bytes(env, c_ptr);
            if exception_check(env) {
                return;
            }
            let p_ptr = if u.partial.is_null() {
                c"".as_ptr()
            } else {
                u.partial
            };
            let p_bytes = cstr_to_java_bytes(env, p_ptr);
            if exception_check(env) {
                if !c_bytes.is_null() {
                    (t.DeleteLocalRef)(env, c_bytes);
                }
                return;
            }
            let l_bytes = cstr_to_java_bytes(env, u.language);
            if exception_check(env) {
                if !c_bytes.is_null() {
                    (t.DeleteLocalRef)(env, c_bytes);
                }
                if !p_bytes.is_null() {
                    (t.DeleteLocalRef)(env, p_bytes);
                }
                return;
            }
            (t.SetObjectArrayElement)(env, text, 0, c_bytes);
            (t.SetObjectArrayElement)(env, text, 1, p_bytes);
            (t.SetObjectArrayElement)(env, text, 2, l_bytes);
            if !c_bytes.is_null() {
                (t.DeleteLocalRef)(env, c_bytes);
            }
            if !p_bytes.is_null() {
                (t.DeleteLocalRef)(env, p_bytes);
            }
            if !l_bytes.is_null() {
                (t.DeleteLocalRef)(env, l_bytes);
            }
            let f: [jint; 2] = [i32::from(u.changed != 0), i32::from(u.done != 0)];
            (t.SetIntArrayRegion)(env, flags, 0, 2, f.as_ptr());
        });
    }
}
