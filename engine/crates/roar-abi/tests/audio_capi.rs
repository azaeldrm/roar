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
        assert_eq!(ROAR_ABI_VERSION, 2);
        assert_eq!(roar_abi_version(), ROAR_ABI_VERSION);
        assert_eq!(cstr(roar_status_name(ROAR_OK)), "ok");
        assert_eq!(cstr(roar_status_name(ROAR_ERR_INVALID_ARG)), "invalid_arg");
        assert_eq!(cstr(roar_status_name(ROAR_ERR_OOM)), "oom");
        assert_eq!(cstr(roar_status_name(ROAR_ERR_LOAD)), "load");
        assert_eq!(cstr(roar_status_name(ROAR_ERR_BACKEND)), "backend");
        assert_eq!(cstr(roar_status_name(ROAR_ERR_CANCELLED)), "cancelled");
        assert_eq!(cstr(roar_status_name(ROAR_ERR_FAILED)), "failed");
        assert_eq!(cstr(roar_status_name(ROAR_ERR_FORMAT)), "format");
        assert_eq!(cstr(roar_status_name(999)), "unknown");
        roar_string_free(ptr::null_mut());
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
            roar_model_info_init_sized(&mut m, size_of::<RoarModelInfo>());
            assert_eq!(roar_model_at(i, &mut m), ROAR_OK);
            assert!(!m.url.is_null() && !cstr(m.url).is_empty());
        }

        let mut info = RoarModelInfo::default();
        roar_model_info_init_sized(&mut info, size_of::<RoarModelInfo>());
        assert_eq!(info.struct_size, size_of::<RoarModelInfo>());
        assert_eq!(roar_model_at(0, &mut info), ROAR_OK);
        assert_eq!(cstr(info.id), "whisper");
        assert_eq!(info.gpu, 1);
        assert_eq!(info.hints, 1);
        assert_eq!(info.strict, 0);
        assert_eq!(info.npu, 1);
        assert_eq!(info.npu_decoder, ROAR_BACKEND_GPU);
        assert_eq!(info.gpu_backend, ROAR_BACKEND_VULKAN);

        let id_wsmall = CString::new("whisperSmall").unwrap();
        let mut wsmall = RoarModelInfo::default();
        roar_model_info_init_sized(&mut wsmall, size_of::<RoarModelInfo>());
        assert_eq!(roar_model_find(id_wsmall.as_ptr(), &mut wsmall), ROAR_OK);
        assert_eq!(wsmall.gpu, 1);
        assert_eq!(wsmall.hints, 1);
        assert_eq!(wsmall.strict, 0);
        assert_eq!(wsmall.npu, 1);
        assert_eq!(wsmall.npu_decoder, ROAR_BACKEND_GPU);
        assert_eq!(wsmall.gpu_backend, ROAR_BACKEND_VULKAN);

        let id_nano = CString::new("nano").unwrap();
        let mut nano = RoarModelInfo::default();
        roar_model_info_init_sized(&mut nano, size_of::<RoarModelInfo>());
        assert_eq!(roar_model_find(id_nano.as_ptr(), &mut nano), ROAR_OK);
        assert_eq!(nano.gpu, 1);
        assert_eq!(nano.hints, 0);
        assert_eq!(nano.strict, 1);
        assert_eq!(nano.npu, 1);
        assert_eq!(nano.npu_decoder, ROAR_BACKEND_GPU);
        assert_eq!(nano.gpu_backend, ROAR_BACKEND_VULKAN);

        let id_cohere = CString::new("cohere2b").unwrap();
        let mut cohere = RoarModelInfo::default();
        roar_model_info_init_sized(&mut cohere, size_of::<RoarModelInfo>());
        assert_eq!(roar_model_find(id_cohere.as_ptr(), &mut cohere), ROAR_OK);
        assert!(!cstr(cohere.url).is_empty());
        assert_eq!(cohere.gpu, 1);
        assert_eq!(cohere.hints, 1);
        assert_eq!(cohere.strict, 1);
        assert_eq!(cohere.npu, 1);
        assert_eq!(cohere.npu_decoder, ROAR_BACKEND_GPU);
        assert_eq!(cohere.gpu_backend, ROAR_BACKEND_VULKAN);

        for id in ["parakeetUltra", "parakeet110m"] {
            let cid = CString::new(id).unwrap();
            let mut parakeet = RoarModelInfo::default();
            roar_model_info_init_sized(&mut parakeet, size_of::<RoarModelInfo>());
            assert_eq!(roar_model_find(cid.as_ptr(), &mut parakeet), ROAR_OK);
            assert_eq!(parakeet.gpu, 1);
            assert_eq!(parakeet.hints, 1);
            assert_eq!(parakeet.strict, 0);
            assert_eq!(parakeet.npu, 1);
            assert_eq!(parakeet.npu_decoder, ROAR_BACKEND_CPU);
            assert_eq!(parakeet.gpu_backend, ROAR_BACKEND_VULKAN);
        }

        let id_nope = CString::new("nope").unwrap();
        assert_eq!(roar_model_at(-1, &mut info), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_model_at(n, &mut info), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_model_find(id_nope.as_ptr(), &mut info), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_model_find(ptr::null(), &mut info), ROAR_ERR_INVALID_ARG);

        // Zero struct_size rejected; NULL/0 init are safe no-ops.
        roar_model_info_init(ptr::null_mut());
        roar_model_info_init_sized(ptr::null_mut(), size_of::<RoarModelInfo>());
        let mut zero = RoarModelInfo::default();
        roar_model_info_init_sized(&mut zero, 0);
        zero.struct_size = 0;
        assert_eq!(roar_model_at(0, &mut zero), ROAR_ERR_INVALID_ARG);

        // Legacy unsized roar_model_info_init initializes only v0.1.0 prefix and leaves trailing bytes intact.
        #[repr(C)]
        struct V010ModelInfo {
            struct_size: usize,
            id: *const c_char,
            name: *const c_char,
            file_name: *const c_char,
            size: u64,
            sha256: *const c_char,
            url: *const c_char,
            gpu: i32,
            hints: i32,
            strict: i32,
            npu: i32,
            npu_decoder: i32,
        }
        #[repr(C)]
        struct V010WithCanary {
            info: V010ModelInfo,
            canary: [u8; 16],
        }
        let mut legacy = V010WithCanary {
            info: std::mem::zeroed(),
            canary: [0xA5; 16],
        };
        roar_model_info_init(&mut legacy.info as *mut V010ModelInfo as *mut RoarModelInfo);
        assert_eq!(legacy.info.struct_size, offset_of!(RoarModelInfo, gpu_backend));
        assert_eq!(
            roar_model_at(0, &mut legacy.info as *mut V010ModelInfo as *mut RoarModelInfo),
            ROAR_OK
        );
        assert_eq!(cstr(legacy.info.id), "whisper");
        assert_eq!(legacy.info.npu_decoder, ROAR_BACKEND_GPU);
        assert!(legacy.canary.iter().all(|&b| b == 0xA5));

        // gpu_backend slot untouched by legacy unsized init & read.
        let mut v010_slot = RoarModelInfo {
            gpu_backend: 0x5A5A5A5A,
            ..Default::default()
        };
        roar_model_info_init(&mut v010_slot);
        assert_eq!(v010_slot.gpu_backend, 0x5A5A5A5A);
        assert_eq!(roar_model_at(0, &mut v010_slot), ROAR_OK);
        assert_eq!(v010_slot.gpu_backend, 0x5A5A5A5A);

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
        // Chunker params validation
        let mut bad_p = RoarChunkerParams {
            struct_size: 0,
            ..Default::default()
        };
        assert!(roar_chunker_create(&bad_p).is_null());

        roar_chunker_params_init(&mut bad_p);
        bad_p.rate = 0;
        assert!(roar_chunker_create(&bad_p).is_null());

        roar_chunker_params_init(&mut bad_p);
        bad_p.min_ms = 40000;
        bad_p.max_ms = 30000;
        assert!(roar_chunker_create(&bad_p).is_null());

        // Partial input struct_size: uses defaults for omitted fields.
        let partial_in = RoarChunkerParams {
            struct_size: offset_of!(RoarChunkerParams, min_ms),
            rate: 16000,
            min_ms: -999, // past struct_size: must be ignored!
            ..Default::default()
        };
        let c = roar_chunker_create(&partial_in);
        assert!(!c.is_null());

        // Feed validation
        let buf = [0i16; 16];
        let mut piece = RoarPiece::default();
        assert_eq!(roar_chunker_feed(ptr::null_mut(), buf.as_ptr(), 0, 16, 0.1, &mut piece), 0);
        assert_eq!(roar_chunker_feed(c, ptr::null(), 0, 16, 0.1, &mut piece), 0);
        assert_eq!(roar_chunker_feed(c, buf.as_ptr(), 0, 16, 0.1, ptr::null_mut()), 0);
        assert_eq!(roar_chunker_feed(c, buf.as_ptr(), -1, 16, 0.1, &mut piece), 0);
        assert_eq!(roar_chunker_feed(c, buf.as_ptr(), 0, -5, 0.1, &mut piece), 0);
        assert_eq!(roar_chunker_feed(c, buf.as_ptr(), i32::MAX - 5, 10, 0.1, &mut piece), 0);

        // Capture validation
        let mut blk = RoarBlock::default();
        roar_block_init(&mut blk);
        assert_eq!(roar_chunker_capture(ptr::null_mut(), buf.as_ptr(), 0, 16, &mut blk), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_chunker_capture(c, ptr::null(), 0, 16, &mut blk), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_chunker_capture(c, buf.as_ptr(), -1, 16, &mut blk), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_chunker_capture(c, buf.as_ptr(), 0, -1, &mut blk), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_chunker_capture(c, buf.as_ptr(), i32::MAX - 5, 10, &mut blk), ROAR_ERR_INVALID_ARG);
        let mut zero_blk = RoarBlock {
            struct_size: 0,
            ..Default::default()
        };
        assert_eq!(roar_chunker_capture(c, buf.as_ptr(), 0, 16, &mut zero_blk), ROAR_ERR_INVALID_ARG);

        // Partial output block struct_size preserves canary.
        let mut partial_blk = RoarBlock {
            struct_size: offset_of!(RoarBlock, muted),
            muted: 77,
            ..Default::default()
        };
        assert_eq!(roar_chunker_capture(c, buf.as_ptr(), 0, 16, &mut partial_blk), ROAR_OK);
        assert_eq!(partial_blk.muted, 77);

        // Finish & speech_span & describe validation
        let mut fin = RoarFinish {
            struct_size: 0,
            ..Default::default()
        };
        assert_eq!(roar_chunker_finish(c, buf.as_ptr(), 0, &mut fin), ROAR_ERR_INVALID_ARG);
        roar_finish_init(&mut fin);
        assert_eq!(roar_chunker_finish(ptr::null_mut(), buf.as_ptr(), 0, &mut fin), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_chunker_finish(c, ptr::null(), 0, &mut fin), ROAR_ERR_INVALID_ARG);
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

        // pcm16_to_float & piece_samples
        assert_eq!(roar_piece_samples(-1, 10), 0);
        assert_eq!(roar_piece_samples(10, 5), 0);
        assert_eq!(roar_piece_samples(0, 100), ROAR_MIN_PIECE_SAMPLES as usize);
        let mut fbuf = [0.0f32; 4];
        assert_eq!(roar_pcm16_to_float(buf.as_ptr(), 5, 2, fbuf.as_mut_ptr(), 4), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_pcm16_to_float(buf.as_ptr(), -1, 2, fbuf.as_mut_ptr(), 4), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_pcm16_to_float(ptr::null(), 0, 2, fbuf.as_mut_ptr(), 4), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_pcm16_to_float(buf.as_ptr(), 0, 5, fbuf.as_mut_ptr(), 4), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_pcm16_to_float(buf.as_ptr(), 0, 2, ptr::null_mut(), 4), ROAR_ERR_INVALID_ARG);

        // split & pieces
        let mut ps: *mut RoarPieces = ptr::null_mut();
        assert_eq!(roar_split(ptr::null(), 10, 0, &mut ps), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_split(fbuf.as_ptr(), 4, 0, ptr::null_mut()), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_pieces_count(ptr::null()), 0);
        assert_eq!(roar_pieces_get(ptr::null(), 0, &mut piece, ptr::null_mut(), ptr::null_mut()), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_split(fbuf.as_ptr(), 4, 0, &mut ps), ROAR_OK);
        assert_eq!(roar_pieces_count(ps), 1);
        assert_eq!(roar_pieces_get(ps, -1, &mut piece, ptr::null_mut(), ptr::null_mut()), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_pieces_get(ps, 1, &mut piece, ptr::null_mut(), ptr::null_mut()), ROAR_ERR_INVALID_ARG);
        let mut padded = 0usize;
        let mut pcm_ptr: *const f32 = ptr::null();
        assert_eq!(roar_pieces_get(ps, 0, &mut piece, &mut pcm_ptr, &mut padded), ROAR_OK);
        assert_eq!(piece.end, 4);
        assert_eq!(padded, ROAR_MIN_PIECE_SAMPLES as usize);
        assert!(!pcm_ptr.is_null());
        roar_pieces_free(ps);

        // Borrowed slice points into caller's samples when >= MIN_PIECE_SAMPLES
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

        // merge_texts
        let a = CString::new("a").unwrap();
        let b = CString::new("b").unwrap();
        assert!(roar_merge_texts(ptr::null(), b.as_ptr(), 0, ptr::null()).is_null());
        assert!(roar_merge_texts(a.as_ptr(), ptr::null(), 0, ptr::null()).is_null());
        let p = CString::new("hello,").unwrap();
        let n = CString::new("World").unwrap();
        assert_eq!(cstr_owned_free(roar_merge_texts(p.as_ptr(), n.as_ptr(), 0, ptr::null())), "hello, world");

        // threads_for
        let freqs = [2265600i64, 2265600, 2956800, 2956800, 2956800, 3148800, 3148800, 3398400];
        assert_eq!(roar_threads_for(freqs.as_ptr(), freqs.len() as i32, 8), 6);
        assert_eq!(roar_threads_for(ptr::null(), -1, 8), 4);

        // wav round-trip & NULL / small capacity
        assert_eq!(roar_wav_read(ptr::null(), 0, fbuf.as_mut_ptr(), 4, ptr::null_mut(), 0), ROAR_ERR_INVALID_ARG);
        let mut out_bytes = [0u8; 100];
        assert_eq!(roar_wav_write_pcm16(ptr::null(), 4, out_bytes.as_mut_ptr(), 100), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_wav_write_pcm16(fbuf.as_ptr(), 4, ptr::null_mut(), 100), ROAR_ERR_INVALID_ARG);
        assert_eq!(roar_wav_write_pcm16(fbuf.as_ptr(), 4, out_bytes.as_mut_ptr(), 10), ROAR_ERR_INVALID_ARG);
        let wav_sz = roar_wav_size_pcm16(4);
        assert_eq!(wav_sz, 52);
        let src = [0.0f32, 0.5, -0.5, 1.0];
        assert_eq!(roar_wav_write_pcm16(src.as_ptr(), 4, out_bytes.as_mut_ptr(), out_bytes.len()), ROAR_OK);
        let mut err_buf = [0u8; 128];
        assert_eq!(roar_wav_samples(out_bytes.as_ptr(), wav_sz, err_buf.as_mut_ptr() as *mut c_char, err_buf.len()), 4);
        assert_eq!(roar_wav_read(out_bytes.as_ptr(), wav_sz, fbuf.as_mut_ptr(), 4, err_buf.as_mut_ptr() as *mut c_char, err_buf.len()), ROAR_OK);
        assert!((fbuf[1] - 0.5).abs() < 1e-3);
        assert!((fbuf[2] + 0.5).abs() < 1e-3);
    }
}
