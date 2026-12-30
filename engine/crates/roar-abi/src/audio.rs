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
    copy_field_if_present, write_sized_struct, PieceAudio, RoarBlock, RoarChunker,
    RoarChunkerParams, RoarFinish, RoarPiece, RoarPieces, ROAR_ERR_FAILED, ROAR_ERR_FORMAT,
    ROAR_ERR_INVALID_ARG, ROAR_OK,
};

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
            Ok(info) => info.sample_count as i64,
            Err(err) => {
                unsafe {
                    copy_error(&err, error, error_size);
                }
                -1
            }
        }
    }))
    .unwrap_or(-1)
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
            return ROAR_ERR_INVALID_ARG;
        }
        let slice = unsafe { slice::from_raw_parts(bytes, size) };
        let info = match parse_wav(slice) {
            Ok(i) => i,
            Err(err) => {
                unsafe {
                    copy_error(&err, error, error_size);
                }
                return ROAR_ERR_FORMAT;
            }
        };
        if capacity < info.sample_count {
            return ROAR_ERR_INVALID_ARG;
        }
        let out_slice = unsafe { slice::from_raw_parts_mut(out, capacity) };
        if !read_wav_samples(slice, &info, out_slice) {
            return ROAR_ERR_INVALID_ARG;
        }
        ROAR_OK
    }))
    .unwrap_or(ROAR_ERR_FAILED)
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
            return ROAR_ERR_INVALID_ARG;
        }
        let src = if count == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(samples, count) }
        };
        let dst = unsafe { slice::from_raw_parts_mut(out, capacity) };
        if write_wav_pcm16(src, dst) {
            ROAR_OK
        } else {
            ROAR_ERR_INVALID_ARG
        }
    }))
    .unwrap_or(ROAR_ERR_INVALID_ARG)
}

/* ---- Live chunking ---- */

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_chunker_params_init(params: *mut RoarChunkerParams) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if params.is_null() {
            return;
        }
        unsafe {
            *params = RoarChunkerParams::defaults();
        }
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_chunker_create(params: *const RoarChunkerParams) -> *mut RoarChunker {
    catch_unwind(AssertUnwindSafe(|| {
        let mut full = RoarChunkerParams::defaults();
        if !params.is_null() {
            let caller_size = unsafe { *(params as *const usize) };
            if caller_size < size_of::<usize>() {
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
            return ptr::null_mut();
        }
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
pub unsafe extern "C" fn roar_block_init(block: *mut RoarBlock) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if block.is_null() {
            return;
        }
        unsafe {
            ptr::write_bytes(block as *mut u8, 0, size_of::<RoarBlock>());
            (*block).struct_size = size_of::<RoarBlock>();
        }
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
            return ROAR_ERR_INVALID_ARG;
        }
        let caller_size = unsafe { *(out as *const usize) };
        if caller_size < size_of::<usize>() {
            return ROAR_ERR_INVALID_ARG;
        }
        if offset < 0 || count < 0 || offset > i32::MAX - count {
            return ROAR_ERR_INVALID_ARG;
        }
        if count > 0 && pcm.is_null() {
            return ROAR_ERR_INVALID_ARG;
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
        unsafe { write_sized_struct(&blk, out) }
    }))
    .unwrap_or(ROAR_ERR_INVALID_ARG)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn roar_finish_init(finish: *mut RoarFinish) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if finish.is_null() {
            return;
        }
        unsafe {
            ptr::write_bytes(finish as *mut u8, 0, size_of::<RoarFinish>());
            (*finish).struct_size = size_of::<RoarFinish>();
        }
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
            return ROAR_ERR_INVALID_ARG;
        }
        let caller_size = unsafe { *(out as *const usize) };
        if caller_size < size_of::<usize>() {
            return ROAR_ERR_INVALID_ARG;
        }
        let ch = unsafe { &mut *chunker };
        if pcm.is_null() && ch.inner.total_samples() > 0 {
            return ROAR_ERR_INVALID_ARG;
        }
        let fin = RoarFinish::from(ch.inner.finish(strict != 0));
        unsafe { write_sized_struct(&fin, out) }
    }))
    .unwrap_or(ROAR_ERR_INVALID_ARG)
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
            return ROAR_ERR_INVALID_ARG;
        }
        let src_len = end as usize;
        let src = unsafe { slice::from_raw_parts(pcm, src_len) };
        let dst = unsafe { slice::from_raw_parts_mut(out, capacity) };
        if pcm16_to_float(src, start, end, dst) {
            ROAR_OK
        } else {
            ROAR_ERR_INVALID_ARG
        }
    }))
    .unwrap_or(ROAR_ERR_INVALID_ARG)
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
            return ROAR_ERR_INVALID_ARG;
        }
        unsafe {
            *out = ptr::null_mut();
        }
        if count > 0 && samples.is_null() {
            return ROAR_ERR_INVALID_ARG;
        }
        if count > i32::MAX as usize {
            return ROAR_ERR_INVALID_ARG;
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
        ROAR_OK
    }))
    .unwrap_or(ROAR_ERR_FAILED)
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
            return ROAR_ERR_INVALID_ARG;
        }
        let ps = unsafe { &*pieces };
        let Some((rp, audio)) = ps.items.get(index as usize) else {
            return ROAR_ERR_INVALID_ARG;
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
        ROAR_OK
    }))
    .unwrap_or(ROAR_ERR_INVALID_ARG)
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
