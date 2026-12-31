use std::borrow::Cow;
use std::ffi::{c_char, CStr, CString};
use std::mem::size_of;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use roar_core::audio::merge::merge_chunk_bytes;
use roar_core::audio::{
    parse_wav, pcm16_to_float, piece_samples, read_wav_samples, split_offline, threads_for,
    wav_size_pcm16, write_wav_pcm16, Chunker,
};

use crate::types::{
    copy_field_if_present, init_sized_with_default, write_sized_struct, PieceAudio, RoarBlock,
    RoarChunker, RoarChunkerParams, RoarFinish, RoarPiece, RoarPieces, ROAR_ERR_INPUT,
    ROAR_ERR_INTERNAL, ROAR_ERR_INVALID_USE, ROAR_OK,
};
use crate::{clear_last_error, set_last_error};

unsafe fn copy_error(msg: &str, error: *mut c_char, error_size: usize) {
    if error.is_null() || error_size == 0 {
        return;
    }
    let bytes = msg.as_bytes();
    let n = bytes.len().min(error_size - 1);
    unsafe {
        if n > 0 {
            ptr::copy_nonoverlapping(bytes.as_ptr(), error.cast::<u8>(), n);
        }
        *error.add(n) = 0;
    }
}

unsafe fn clear_error(error: *mut c_char, error_size: usize) {
    if !error.is_null() && error_size > 0 {
        unsafe {
            *error = 0;
        }
    }
}

/* ---- WAV ---- */

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_wav_samples(
    bytes: *const u8,
    size: usize,
    error: *mut c_char,
    error_size: usize,
) -> i64 {
    catch_unwind(AssertUnwindSafe(|| {
        unsafe {
            clear_error(error, error_size);
        }
        let slice = if bytes.is_null() {
            &[]
        } else {
            unsafe { slice::from_raw_parts(bytes, size) }
        };
        match parse_wav(slice) {
            Ok(info) => {
                clear_last_error();
                info.sample_count as i64
            }
            Err(err) => {
                set_last_error(&err);
                unsafe {
                    copy_error(&err, error, error_size);
                }
                -1
            }
        }
    }))
    .unwrap_or_else(|_| {
        set_last_error("unexpected internal error in roar_wav_samples");
        -1
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_wav_read(
    bytes: *const u8,
    size: usize,
    out: *mut f32,
    capacity: usize,
    error: *mut c_char,
    error_size: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        unsafe {
            clear_error(error, error_size);
        }
        if bytes.is_null() || out.is_null() {
            set_last_error("null bytes or output buffer");
            return ROAR_ERR_INVALID_USE;
        }
        let slice = unsafe { slice::from_raw_parts(bytes, size) };
        let info = match parse_wav(slice) {
            Ok(i) => i,
            Err(err) => {
                set_last_error(&err);
                unsafe {
                    copy_error(&err, error, error_size);
                }
                return ROAR_ERR_INPUT;
            }
        };
        if capacity < info.sample_count {
            set_last_error("output buffer smaller than WAV sample count");
            return ROAR_ERR_INVALID_USE;
        }
        let out_slice = unsafe { slice::from_raw_parts_mut(out, capacity) };
        if !read_wav_samples(slice, &info, out_slice) {
            set_last_error("failed to decode WAV samples");
            return ROAR_ERR_INPUT;
        }
        clear_last_error();
        ROAR_OK
    }))
    .unwrap_or_else(|_| {
        set_last_error("unexpected internal error in roar_wav_read");
        ROAR_ERR_INTERNAL
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_wav_size_pcm16(count: usize) -> usize {
    catch_unwind(AssertUnwindSafe(|| wav_size_pcm16(count))).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_wav_write_pcm16(
    samples: *const f32,
    count: usize,
    out: *mut u8,
    capacity: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out.is_null() || (count > 0 && samples.is_null()) {
            set_last_error("null samples or output buffer");
            return ROAR_ERR_INVALID_USE;
        }
        let src = if count == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(samples, count) }
        };
        let dst = unsafe { slice::from_raw_parts_mut(out, capacity) };
        if write_wav_pcm16(src, dst) {
            clear_last_error();
            ROAR_OK
        } else {
            set_last_error("output buffer too small for WAV");
            ROAR_ERR_INVALID_USE
        }
    }))
    .unwrap_or_else(|_| {
        set_last_error("unexpected internal error in roar_wav_write_pcm16");
        ROAR_ERR_INTERNAL
    })
}

/* ---- Live chunking ---- */

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_chunker_params_init(
    p: *mut RoarChunkerParams,
    struct_size: usize,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let defaults = RoarChunkerParams::defaults();
        unsafe { init_sized_with_default(p, struct_size, &defaults) };
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_chunker_create(params: *const RoarChunkerParams) -> *mut RoarChunker {
    catch_unwind(AssertUnwindSafe(|| {
        let mut full = RoarChunkerParams::defaults();
        if !params.is_null() {
            let caller_size = unsafe { *(params as *const usize) };
            if caller_size < size_of::<usize>() {
                set_last_error("invalid chunker_params struct_size");
                return ptr::null_mut();
            }
            let src = params as *const u8;
            unsafe {
                copy_field_if_present(
                    src,
                    caller_size,
                    std::mem::offset_of!(RoarChunkerParams, rate),
                    &mut full.rate,
                );
                copy_field_if_present(
                    src,
                    caller_size,
                    std::mem::offset_of!(RoarChunkerParams, min_ms),
                    &mut full.min_ms,
                );
                copy_field_if_present(
                    src,
                    caller_size,
                    std::mem::offset_of!(RoarChunkerParams, max_ms),
                    &mut full.max_ms,
                );
                copy_field_if_present(
                    src,
                    caller_size,
                    std::mem::offset_of!(RoarChunkerParams, pause_ms),
                    &mut full.pause_ms,
                );
                copy_field_if_present(
                    src,
                    caller_size,
                    std::mem::offset_of!(RoarChunkerParams, fallback_window_ms),
                    &mut full.fallback_window_ms,
                );
                copy_field_if_present(
                    src,
                    caller_size,
                    std::mem::offset_of!(RoarChunkerParams, fallback_overlap_ms),
                    &mut full.fallback_overlap_ms,
                );
                copy_field_if_present(
                    src,
                    caller_size,
                    std::mem::offset_of!(RoarChunkerParams, voice_rms),
                    &mut full.voice_rms,
                );
            }
            full.struct_size = size_of::<RoarChunkerParams>();
        }
        let core_p = full.to_core();
        if !Chunker::valid_params(&core_p) {
            set_last_error("invalid chunker parameters");
            return ptr::null_mut();
        }
        clear_last_error();
        Box::into_raw(Box::new(RoarChunker {
            inner: Chunker::new(core_p),
        }))
    }))
    .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_chunker_free(chunker: *mut RoarChunker) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !chunker.is_null() {
            unsafe {
                drop(Box::from_raw(chunker));
            }
        }
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_chunker_feed(
    chunker: *mut RoarChunker,
    pcm: *const i16,
    offset: i32,
    count: i32,
    rms: f64,
    piece: *mut RoarPiece,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if chunker.is_null() || pcm.is_null() || piece.is_null() {
            return 0;
        }
        if offset < 0 || count <= 0 || offset > i32::MAX - count {
            return 0;
        }
        let total = (offset + count) as usize;
        let buf = unsafe { slice::from_raw_parts(pcm, total) };
        let ch = unsafe { &mut *chunker };
        match ch.inner.feed(buf, offset, count, rms) {
            Some(p) => {
                unsafe {
                    *piece = RoarPiece::from(p);
                }
                1
            }
            None => 0,
        }
    }))
    .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_block_init(p: *mut RoarBlock, struct_size: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let defaults = RoarBlock::default();
        unsafe { init_sized_with_default(p, struct_size, &defaults) };
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_chunker_capture(
    chunker: *mut RoarChunker,
    pcm: *const i16,
    offset: i32,
    count: i32,
    out: *mut RoarBlock,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if chunker.is_null() || out.is_null() {
            set_last_error("null chunker or output block");
            return ROAR_ERR_INVALID_USE;
        }
        let caller_size = unsafe { *(out as *const usize) };
        if caller_size < size_of::<usize>() {
            set_last_error("invalid block struct_size");
            return ROAR_ERR_INVALID_USE;
        }
        if offset < 0 || count < 0 || offset > i32::MAX - count {
            set_last_error("pcm range out of bounds");
            return ROAR_ERR_INVALID_USE;
        }
        if count > 0 && pcm.is_null() {
            set_last_error("null pcm buffer");
            return ROAR_ERR_INVALID_USE;
        }
        let ch = unsafe { &mut *chunker };
        let res = if count == 0 {
            ch.inner.capture(&[], 0, 0)
        } else {
            let total = (offset + count) as usize;
            let buf = unsafe { slice::from_raw_parts(pcm, total) };
            ch.inner.capture(buf, offset, count)
        };
        let blk = RoarBlock::from(res);
        let st = unsafe { write_sized_struct(&blk, out) };
        if st == ROAR_OK {
            clear_last_error();
        }
        st
    }))
    .unwrap_or(ROAR_ERR_INVALID_USE)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_finish_init(p: *mut RoarFinish, struct_size: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let defaults = RoarFinish::default();
        unsafe { init_sized_with_default(p, struct_size, &defaults) };
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_chunker_finish(
    chunker: *mut RoarChunker,
    pcm: *const i16,
    strict: i32,
    out: *mut RoarFinish,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if chunker.is_null() || out.is_null() {
            set_last_error("null chunker or output finish");
            return ROAR_ERR_INVALID_USE;
        }
        let caller_size = unsafe { *(out as *const usize) };
        if caller_size < size_of::<usize>() {
            set_last_error("invalid finish struct_size");
            return ROAR_ERR_INVALID_USE;
        }
        let ch = unsafe { &mut *chunker };
        if pcm.is_null() && ch.inner.total_samples() > 0 {
            set_last_error("null pcm buffer with recorded samples");
            return ROAR_ERR_INVALID_USE;
        }
        let fin = RoarFinish::from(ch.inner.finish(strict != 0));
        let st = unsafe { write_sized_struct(&fin, out) };
        if st == ROAR_OK {
            clear_last_error();
        }
        st
    }))
    .unwrap_or(ROAR_ERR_INVALID_USE)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_chunker_speech_span(
    chunker: *const RoarChunker,
    strict: i32,
    start: *mut i32,
    end: *mut i32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if chunker.is_null() || start.is_null() || end.is_null() {
            return 0;
        }
        let ch = unsafe { &*chunker };
        match ch.inner.speech_span(strict != 0) {
            Some((s, e)) => {
                unsafe {
                    *start = s;
                    *end = e;
                }
                1
            }
            None => 0,
        }
    }))
    .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_chunker_describe(chunker: *const RoarChunker) -> *mut c_char {
    catch_unwind(AssertUnwindSafe(|| {
        if chunker.is_null() {
            return ptr::null_mut();
        }
        let ch = unsafe { &*chunker };
        let desc = ch.inner.describe();
        CString::new(desc).map_or(ptr::null_mut(), CString::into_raw)
    }))
    .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_piece_samples(start: i32, end: i32) -> usize {
    catch_unwind(AssertUnwindSafe(|| piece_samples(start, end))).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_pcm16_to_float(
    pcm: *const i16,
    start: i32,
    end: i32,
    out: *mut f32,
    capacity: usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if pcm.is_null() || out.is_null() || start < 0 || end < start {
            set_last_error("invalid pcm16_to_float arguments");
            return ROAR_ERR_INVALID_USE;
        }
        let src_len = end as usize;
        let src = unsafe { slice::from_raw_parts(pcm, src_len) };
        let dst = unsafe { slice::from_raw_parts_mut(out, capacity) };
        if pcm16_to_float(src, start, end, dst) {
            clear_last_error();
            ROAR_OK
        } else {
            set_last_error("output buffer too small for piece");
            ROAR_ERR_INVALID_USE
        }
    }))
    .unwrap_or(ROAR_ERR_INVALID_USE)
}

/* ---- Splitting a finished recording ---- */

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_split(
    samples: *const f32,
    count: usize,
    strict: i32,
    out: *mut *mut RoarPieces,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if out.is_null() {
            set_last_error("null output pointer");
            return ROAR_ERR_INVALID_USE;
        }
        unsafe {
            *out = ptr::null_mut();
        }
        if count > 0 && samples.is_null() {
            set_last_error("null samples with non-zero count");
            return ROAR_ERR_INVALID_USE;
        }
        if count > i32::MAX as usize {
            set_last_error("sample count exceeds i32::MAX");
            return ROAR_ERR_INVALID_USE;
        }
        let src = if count == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(samples, count) }
        };
        let split = split_offline(src, strict != 0);
        let mut items = Vec::with_capacity(split.len());
        for sp in split {
            let rp = RoarPiece::from(sp.piece);
            let audio = match sp.pcm {
                Cow::Borrowed(s) => PieceAudio::Borrowed {
                    ptr: s.as_ptr(),
                    len: s.len(),
                },
                Cow::Owned(v) => PieceAudio::Owned(v.into_boxed_slice()),
            };
            items.push((rp, audio));
        }
        unsafe {
            *out = Box::into_raw(Box::new(RoarPieces { items }));
        }
        clear_last_error();
        ROAR_OK
    }))
    .unwrap_or_else(|_| {
        set_last_error("unexpected internal error in roar_split");
        ROAR_ERR_INTERNAL
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_pieces_count(pieces: *const RoarPieces) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if pieces.is_null() {
            return 0;
        }
        unsafe { (*pieces).items.len() as i32 }
    }))
    .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_pieces_get(
    pieces: *const RoarPieces,
    index: i32,
    piece: *mut RoarPiece,
    pcm: *mut *const f32,
    count: *mut usize,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if pieces.is_null() || index < 0 {
            set_last_error("null pieces or negative index");
            return ROAR_ERR_INVALID_USE;
        }
        let ps = unsafe { &*pieces };
        let Some((rp, audio)) = ps.items.get(index as usize) else {
            set_last_error("piece index out of range");
            return ROAR_ERR_INVALID_USE;
        };
        let (ptr, len) = match audio {
            PieceAudio::Borrowed { ptr, len } => (*ptr, *len),
            PieceAudio::Owned(buf) => (buf.as_ptr(), buf.len()),
        };
        unsafe {
            if !piece.is_null() {
                *piece = *rp;
            }
            if !pcm.is_null() {
                *pcm = ptr;
            }
            if !count.is_null() {
                *count = len;
            }
        }
        clear_last_error();
        ROAR_OK
    }))
    .unwrap_or(ROAR_ERR_INVALID_USE)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_pieces_free(pieces: *mut RoarPieces) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !pieces.is_null() {
            unsafe {
                drop(Box::from_raw(pieces));
            }
        }
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_merge_texts(
    prev: *const c_char,
    next: *const c_char,
    has_overlap: i32,
    hints: *const c_char,
) -> *mut c_char {
    catch_unwind(AssertUnwindSafe(|| {
        if prev.is_null() || next.is_null() {
            return ptr::null_mut();
        }
        let prev_b = unsafe { CStr::from_ptr(prev).to_bytes() };
        let next_b = unsafe { CStr::from_ptr(next).to_bytes() };
        let hints_b = if hints.is_null() {
            &[]
        } else {
            unsafe { CStr::from_ptr(hints).to_bytes() }
        };
        let merged = merge_chunk_bytes(prev_b, next_b, has_overlap != 0, hints_b);
        CString::new(merged).map_or(ptr::null_mut(), CString::into_raw)
    }))
    .unwrap_or(ptr::null_mut())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_threads_for(
    max_freqs: *const i64,
    count: i32,
    cores: i32,
) -> i32 {
    catch_unwind(AssertUnwindSafe(|| {
        if count <= 0 || max_freqs.is_null() {
            return threads_for(&[], cores);
        }
        let slice = unsafe { slice::from_raw_parts(max_freqs, count as usize) };
        threads_for(slice, cores)
    }))
    .unwrap_or(2)
}
