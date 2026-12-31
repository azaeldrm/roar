use std::ffi::{c_char, c_void, CStr, CString};
use std::mem::{offset_of, size_of};
use std::ptr;

use roar::audio::*;
use roar::catalog::*;
use roar::log::*;
use roar::*;

fn cstr(ptr: *const c_char) -> &'static str {
    assert!(!ptr.is_null());
    unsafe { CStr::from_ptr(ptr).to_str().unwrap() }
}

fn cstr_owned_free(ptr: *mut c_char) -> String {
    assert!(!ptr.is_null());
    let s = unsafe { CStr::from_ptr(ptr).to_string_lossy().into_owned() };
    unsafe { roar_string_free(ptr) };
    s
}

#[test]
fn abi_version_status_names_and_string_free() {
    unsafe {
        assert_eq!(ROAR_ABI_VERSION, 1);
        assert_eq!(roar_abi_version(), 1);
        assert_eq!(cstr(roar_status_name(ROAR_OK)), "OK");
        assert_eq!(cstr(roar_status_name(ROAR_ERR_INVALID_USE)), "INVALID_USE");
        assert_eq!(cstr(roar_status_name(ROAR_ERR_OUT_OF_MEMORY)), "OUT_OF_MEMORY");
        assert_eq!(cstr(roar_status_name(ROAR_ERR_MODEL_INVALID)), "MODEL_INVALID");
        assert_eq!(cstr(roar_status_name(ROAR_ERR_HARDWARE_FAILED)), "HARDWARE_FAILED");
        assert_eq!(cstr(roar_status_name(ROAR_ERR_NPU_BUSY)), "NPU_BUSY");
        assert_eq!(cstr(roar_status_name(ROAR_ERR_ENGINE_BUSY)), "ENGINE_BUSY");
        assert_eq!(cstr(roar_status_name(ROAR_ERR_CANCELLED)), "CANCELLED");
        assert_eq!(cstr(roar_status_name(ROAR_ERR_TIMEOUT)), "TIMEOUT");
        assert_eq!(cstr(roar_status_name(ROAR_ERR_INPUT)), "INPUT");
        assert_eq!(cstr(roar_status_name(ROAR_ERR_INPUT_TOO_LONG)), "INPUT_TOO_LONG");
        assert_eq!(cstr(roar_status_name(ROAR_ERR_PERMISSION)), "PERMISSION");
        assert_eq!(cstr(roar_status_name(ROAR_ERR_INTERNAL)), "INTERNAL");
        assert_eq!(cstr(roar_status_name(-1)), "UNKNOWN");
        assert_eq!(cstr(roar_status_name(13)), "UNKNOWN");
        assert_eq!(cstr(roar_status_name(999)), "UNKNOWN");
        roar_string_free(ptr::null_mut());

        // roar_next_job starts >= 1 and increments monotonically below 2^53.
        let j1 = roar_next_job();
        let j2 = roar_next_job();
        assert!(j1 >= 1 && j2 == j1 + 1 && j2 < (1i64 << 53));
    }
}

#[test]
fn log_callback_receives_lines_and_null_drops() {
    struct Sink {
        lines: Vec<(i32, String)>,
    }

    unsafe extern "C" fn cb(lvl: i32, line: *const c_char, user: *mut c_void) {
        let s = unsafe { &mut *(user as *mut Sink) };
        let msg = unsafe { CStr::from_ptr(line).to_string_lossy().into_owned() };
        s.lines.push((lvl, msg));
    }

    let mut sink = Sink { lines: Vec::new() };
    unsafe {
        roar_log_set(None, ptr::null_mut());
        log_info("dropped 1");
        assert_eq!(sink.lines.len(), 0);

        roar_log_set(Some(cb), &mut sink as *mut Sink as *mut c_void);
        log_info("hello 42");
        log_warn("warn test");
        roar_log_set(None, ptr::null_mut());
        log_info("dropped again");
    }

    assert_eq!(sink.lines.len(), 2);
    assert_eq!(sink.lines[0], (ROAR_LOG_INFO, "hello 42".to_string()));
    assert_eq!(sink.lines[1], (ROAR_LOG_WARN, "warn test".to_string()));
}

#[test]
fn catalog_lists_and_finds_models_and_respects_struct_size() {
    unsafe {
        let n = roar_model_count();
        assert_eq!(n, 6);

        for i in 0..n {
            let mut m = RoarModelInfo::default();
            roar_model_info_init(&mut m, size_of::<RoarModelInfo>());
            assert_eq!(roar_model_at(i, &mut m), ROAR_OK);
            assert!(!m.url.is_null() && !cstr(m.url).is_empty());
            assert!(!m.family.is_null() && !cstr(m.family).is_empty());
            assert!(!m.license.is_null() && !cstr(m.license).is_empty());
        }

        let mut info = RoarModelInfo::default();
        roar_model_info_init(&mut info, size_of::<RoarModelInfo>());
        assert_eq!(info.struct_size, size_of::<RoarModelInfo>());
        assert_eq!(roar_model_at(0, &mut info), ROAR_OK);
        assert_eq!(cstr(info.id), "whisper");
        assert_eq!(cstr(info.family), "whisper");
        assert_eq!(cstr(info.license), "MIT");
        assert_eq!(info.gpu, 1);
        assert_eq!(info.hints, 1);
        assert_eq!(info.strict, 0);
        assert_eq!(info.npu, 1);

        let id_nano = CString::new("nano").unwrap();
        let mut nano = RoarModelInfo::default();
        roar_model_info_init(&mut nano, size_of::<RoarModelInfo>());
        assert_eq!(roar_model_find(id_nano.as_ptr(), &mut nano), ROAR_OK);
        assert_eq!(cstr(nano.family), "cohere");
        assert_eq!(cstr(nano.license), "Apache-2.0");
        assert_eq!(nano.strict, 1);
        assert_eq!(nano.hints, 0);

        let id_p110 = CString::new("parakeet110m").unwrap();
        let mut p110 = RoarModelInfo::default();
        roar_model_info_init(&mut p110, size_of::<RoarModelInfo>());
        assert_eq!(roar_model_find(id_p110.as_ptr(), &mut p110), ROAR_OK);
        assert_eq!(cstr(p110.family), "parakeet");
        assert_eq!(cstr(p110.license), "CC-BY-4.0");

        let id_nope = CString::new("nope").unwrap();
        assert_eq!(roar_model_at(-1, &mut info), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_model_at(n, &mut info), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_model_find(id_nope.as_ptr(), &mut info), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_model_find(ptr::null(), &mut info), ROAR_ERR_INVALID_USE);

        roar_model_info_init(ptr::null_mut(), size_of::<RoarModelInfo>());
        let mut zero = RoarModelInfo::default();
        roar_model_info_init(&mut zero, 0);
        zero.struct_size = 0;
        assert_eq!(roar_model_at(0, &mut zero), ROAR_ERR_INVALID_USE);

        // Partial struct_size preserves fields past struct_size.
        let mut partial = RoarModelInfo {
            struct_size: offset_of!(RoarModelInfo, size),
            size: 0xDEADBEEF,
            ..Default::default()
        };
        assert_eq!(roar_model_at(0, &mut partial), ROAR_OK);
        assert_eq!(cstr(partial.id), "whisper");
        assert_eq!(partial.size, 0xDEADBEEF);
    }
}

#[test]
fn capi_validates_null_ranges_overflows_and_struct_sizes() {
    unsafe {
        let mut bad_p = RoarChunkerParams {
            struct_size: 0,
            ..Default::default()
        };
        assert!(roar_chunker_create(&bad_p).is_null());

        roar_chunker_params_init(&mut bad_p, size_of::<RoarChunkerParams>());
        bad_p.rate = 0;
        assert!(roar_chunker_create(&bad_p).is_null());

        roar_chunker_params_init(&mut bad_p, size_of::<RoarChunkerParams>());
        bad_p.min_ms = 40000;
        bad_p.max_ms = 30000;
        assert!(roar_chunker_create(&bad_p).is_null());

        let partial_in = RoarChunkerParams {
            struct_size: offset_of!(RoarChunkerParams, min_ms),
            rate: 16000,
            min_ms: -999,
            ..Default::default()
        };
        let c = roar_chunker_create(&partial_in);
        assert!(!c.is_null());

        let buf = [0i16; 16];
        let mut piece = RoarPiece::default();
        assert_eq!(roar_chunker_feed(ptr::null_mut(), buf.as_ptr(), 0, 16, 0.1, &mut piece), 0);
        assert_eq!(roar_chunker_feed(c, ptr::null(), 0, 16, 0.1, &mut piece), 0);
        assert_eq!(roar_chunker_feed(c, buf.as_ptr(), 0, 16, 0.1, ptr::null_mut()), 0);
        assert_eq!(roar_chunker_feed(c, buf.as_ptr(), -1, 16, 0.1, &mut piece), 0);
        assert_eq!(roar_chunker_feed(c, buf.as_ptr(), 0, -5, 0.1, &mut piece), 0);
        assert_eq!(roar_chunker_feed(c, buf.as_ptr(), i32::MAX - 5, 10, 0.1, &mut piece), 0);

        let mut blk = RoarBlock::default();
        roar_block_init(&mut blk, size_of::<RoarBlock>());
        assert_eq!(roar_chunker_capture(ptr::null_mut(), buf.as_ptr(), 0, 16, &mut blk), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_chunker_capture(c, ptr::null(), 0, 16, &mut blk), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_chunker_capture(c, buf.as_ptr(), -1, 16, &mut blk), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_chunker_capture(c, buf.as_ptr(), 0, -1, &mut blk), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_chunker_capture(c, buf.as_ptr(), i32::MAX - 5, 10, &mut blk), ROAR_ERR_INVALID_USE);
        let mut zero_blk = RoarBlock {
            struct_size: 0,
            ..Default::default()
        };
        assert_eq!(roar_chunker_capture(c, buf.as_ptr(), 0, 16, &mut zero_blk), ROAR_ERR_INVALID_USE);

        let mut partial_blk = RoarBlock {
            struct_size: offset_of!(RoarBlock, muted),
            muted: 77,
            ..Default::default()
        };
        assert_eq!(roar_chunker_capture(c, buf.as_ptr(), 0, 16, &mut partial_blk), ROAR_OK);
        assert_eq!(partial_blk.muted, 77);

        let mut fin = RoarFinish {
            struct_size: 0,
            ..Default::default()
        };
        assert_eq!(roar_chunker_finish(c, buf.as_ptr(), 0, &mut fin), ROAR_ERR_INVALID_USE);
        roar_finish_init(&mut fin, size_of::<RoarFinish>());
        assert_eq!(roar_chunker_finish(ptr::null_mut(), buf.as_ptr(), 0, &mut fin), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_chunker_finish(c, ptr::null(), 0, &mut fin), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_chunker_finish(c, buf.as_ptr(), 0, &mut fin), ROAR_OK);
        assert_eq!(fin.kind, ROAR_FINISH_SILENT);

        let mut s = 0;
        let mut e = 0;
        assert_eq!(roar_chunker_speech_span(ptr::null(), 0, &mut s, &mut e), 0);
        assert_eq!(roar_chunker_speech_span(c, 0, ptr::null_mut(), &mut e), 0);
        assert_eq!(roar_chunker_speech_span(c, 0, &mut s, &mut e), 1);
        assert_eq!(s, 0);
        assert_eq!(e, 16);

        assert!(roar_chunker_describe(ptr::null()).is_null());
        let desc = cstr_owned_free(roar_chunker_describe(c));
        assert!(desc.contains("recorded="));
        roar_chunker_free(c);
        roar_chunker_free(ptr::null_mut());

        assert_eq!(roar_piece_samples(-1, 10), 0);
        assert_eq!(roar_piece_samples(10, 5), 0);
        assert_eq!(roar_piece_samples(0, 100), ROAR_MIN_PIECE_SAMPLES as usize);
        let mut fbuf = [0.0f32; 4];
        assert_eq!(roar_pcm16_to_float(buf.as_ptr(), 5, 2, fbuf.as_mut_ptr(), 4), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_pcm16_to_float(buf.as_ptr(), -1, 2, fbuf.as_mut_ptr(), 4), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_pcm16_to_float(ptr::null(), 0, 2, fbuf.as_mut_ptr(), 4), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_pcm16_to_float(buf.as_ptr(), 0, 5, fbuf.as_mut_ptr(), 4), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_pcm16_to_float(buf.as_ptr(), 0, 2, ptr::null_mut(), 4), ROAR_ERR_INVALID_USE);

        let mut ps: *mut RoarPieces = ptr::null_mut();
        assert_eq!(roar_split(ptr::null(), 10, 0, &mut ps), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_split(fbuf.as_ptr(), 4, 0, ptr::null_mut()), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_pieces_count(ptr::null()), 0);
        assert_eq!(roar_pieces_get(ptr::null(), 0, &mut piece, ptr::null_mut(), ptr::null_mut()), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_split(fbuf.as_ptr(), 4, 0, &mut ps), ROAR_OK);
        assert_eq!(roar_pieces_count(ps), 1);
        assert_eq!(roar_pieces_get(ps, -1, &mut piece, ptr::null_mut(), ptr::null_mut()), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_pieces_get(ps, 1, &mut piece, ptr::null_mut(), ptr::null_mut()), ROAR_ERR_INVALID_USE);
        let mut padded = 0usize;
        let mut pcm_ptr: *const f32 = ptr::null();
        assert_eq!(roar_pieces_get(ps, 0, &mut piece, &mut pcm_ptr, &mut padded), ROAR_OK);
        assert_eq!(piece.end, 4);
        assert_eq!(padded, ROAR_MIN_PIECE_SAMPLES as usize);
        assert!(!pcm_ptr.is_null());
        roar_pieces_free(ps);

        let big = vec![0.1f32; ROAR_MIN_PIECE_SAMPLES as usize];
        assert_eq!(roar_split(big.as_ptr(), big.len(), 0, &mut ps), ROAR_OK);
        assert_eq!(roar_pieces_count(ps), 1);
        assert_eq!(roar_pieces_get(ps, 0, &mut piece, &mut pcm_ptr, &mut padded), ROAR_OK);
        assert_eq!(pcm_ptr, big.as_ptr());
        assert_eq!(padded, big.len());
        roar_pieces_free(ps);

        assert_eq!(roar_split(ptr::null(), 0, 0, &mut ps), ROAR_OK);
        assert_eq!(roar_pieces_count(ps), 0);
        roar_pieces_free(ps);
        roar_pieces_free(ptr::null_mut());

        let a = CString::new("a").unwrap();
        let b = CString::new("b").unwrap();
        assert!(roar_merge_texts(ptr::null(), b.as_ptr(), 0, ptr::null()).is_null());
        assert!(roar_merge_texts(a.as_ptr(), ptr::null(), 0, ptr::null()).is_null());
        let p = CString::new("hello,").unwrap();
        let n = CString::new("World").unwrap();
        assert_eq!(cstr_owned_free(roar_merge_texts(p.as_ptr(), n.as_ptr(), 0, ptr::null())), "hello, world");

        let freqs = [2265600i64, 2265600, 2956800, 2956800, 2956800, 3148800, 3148800, 3398400];
        assert_eq!(roar_threads_for(freqs.as_ptr(), freqs.len() as i32, 8), 6);
        assert_eq!(roar_threads_for(ptr::null(), -1, 8), 4);

        assert_eq!(roar_wav_read(ptr::null(), 0, fbuf.as_mut_ptr(), 4, ptr::null_mut(), 0), ROAR_ERR_INVALID_USE);
        let mut out_bytes = [0u8; 100];
        assert_eq!(roar_wav_write_pcm16(ptr::null(), 4, out_bytes.as_mut_ptr(), 100), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_wav_write_pcm16(fbuf.as_ptr(), 4, ptr::null_mut(), 100), ROAR_ERR_INVALID_USE);
        assert_eq!(roar_wav_write_pcm16(fbuf.as_ptr(), 4, out_bytes.as_mut_ptr(), 10), ROAR_ERR_INVALID_USE);
        let wav_sz = roar_wav_size_pcm16(4);
        assert_eq!(wav_sz, 52);
        let src = [0.0f32, 0.5, -0.5, 1.0];
        assert_eq!(roar_wav_write_pcm16(src.as_ptr(), 4, out_bytes.as_mut_ptr(), out_bytes.len()), ROAR_OK);
        let mut err_buf = [0u8; 128];
        assert_eq!(roar_wav_samples(out_bytes.as_ptr(), wav_sz, err_buf.as_mut_ptr() as *mut c_char, err_buf.len()), 4);
        assert_eq!(roar_wav_read(out_bytes.as_ptr(), wav_sz, fbuf.as_mut_ptr(), 4, err_buf.as_mut_ptr() as *mut c_char, err_buf.len()), ROAR_OK);
        assert!((fbuf[1] - 0.5).abs() < 1e-3);
        assert!((fbuf[2] + 0.5).abs() < 1e-3);

        // Invalid WAV bytes return ROAR_ERR_INPUT and populate roar_last_error().
        let junk = [1u8, 2, 3, 4];
        assert_eq!(roar_wav_read(junk.as_ptr(), junk.len(), fbuf.as_mut_ptr(), 4, err_buf.as_mut_ptr() as *mut c_char, err_buf.len()), ROAR_ERR_INPUT);
        assert!(!cstr(roar_last_error()).is_empty());
    }
}
