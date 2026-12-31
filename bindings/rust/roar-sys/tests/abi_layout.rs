use std::collections::BTreeMap;
use std::mem::{align_of, offset_of, size_of};

const LAYOUT_JSON: &str = include_str!("data/layout-lp64.json");

#[derive(Debug)]
struct LayoutDoc {
    abi_version: i32,
    structs: BTreeMap<String, StructLayout>,
}

#[derive(Debug)]
struct StructLayout {
    size: usize,
    align: usize,
    fields: BTreeMap<String, (usize, usize)>,
}

/// Minimal parser for `layout-lp64.json` so tests need zero external crates.
struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn expect(&mut self, ch: u8) {
        self.skip_ws();
        assert!(
            self.pos < self.bytes.len() && self.bytes[self.pos] == ch,
            "expected '{}' at byte {}",
            ch as char,
            self.pos
        );
        self.pos += 1;
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_string(&mut self) -> String {
        self.expect(b'"');
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos] != b'"' {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .expect("valid UTF-8")
            .to_owned();
        self.expect(b'"');
        s
    }

    fn parse_usize(&mut self) -> usize {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        std::str::from_utf8(&self.bytes[start..self.pos])
            .expect("digits")
            .parse()
            .expect("valid usize")
    }

    fn parse_doc(&mut self) -> LayoutDoc {
        self.expect(b'{');
        let mut abi_version = None;
        let mut structs = None;
        loop {
            if self.peek() == Some(b'}') {
                self.expect(b'}');
                break;
            }
            let key = self.parse_string();
            self.expect(b':');
            match key.as_str() {
                "abi_version" => abi_version = Some(self.parse_usize() as i32),
                "structs" => structs = Some(self.parse_structs()),
                other => panic!("unexpected top-level key: {other}"),
            }
            if self.peek() == Some(b',') {
                self.expect(b',');
            }
        }
        LayoutDoc {
            abi_version: abi_version.expect("abi_version"),
            structs: structs.expect("structs"),
        }
    }

    fn parse_structs(&mut self) -> BTreeMap<String, StructLayout> {
        self.expect(b'{');
        let mut map = BTreeMap::new();
        loop {
            if self.peek() == Some(b'}') {
                self.expect(b'}');
                break;
            }
            let name = self.parse_string();
            self.expect(b':');
            let layout = self.parse_struct_layout();
            map.insert(name, layout);
            if self.peek() == Some(b',') {
                self.expect(b',');
            }
        }
        map
    }

    fn parse_struct_layout(&mut self) -> StructLayout {
        self.expect(b'{');
        let mut size = None;
        let mut align = None;
        let mut fields = None;
        loop {
            if self.peek() == Some(b'}') {
                self.expect(b'}');
                break;
            }
            let key = self.parse_string();
            self.expect(b':');
            match key.as_str() {
                "size" => size = Some(self.parse_usize()),
                "align" => align = Some(self.parse_usize()),
                "fields" => fields = Some(self.parse_fields()),
                other => panic!("unexpected struct key: {other}"),
            }
            if self.peek() == Some(b',') {
                self.expect(b',');
            }
        }
        StructLayout {
            size: size.expect("size"),
            align: align.expect("align"),
            fields: fields.expect("fields"),
        }
    }

    fn parse_fields(&mut self) -> BTreeMap<String, (usize, usize)> {
        self.expect(b'{');
        let mut map = BTreeMap::new();
        loop {
            if self.peek() == Some(b'}') {
                self.expect(b'}');
                break;
            }
            let name = self.parse_string();
            self.expect(b':');
            self.expect(b'[');
            let off = self.parse_usize();
            self.expect(b',');
            let sz = self.parse_usize();
            self.expect(b']');
            map.insert(name, (off, sz));
            if self.peek() == Some(b',') {
                self.expect(b',');
            }
        }
        map
    }
}

fn check_struct(
    doc: &LayoutDoc,
    name: &str,
    rust_size: usize,
    rust_align: usize,
    rust_fields: &[(&str, usize, usize)],
) {
    let expected = doc
        .structs
        .get(name)
        .unwrap_or_else(|| panic!("missing struct {name} in layout-lp64.json"));
    assert_eq!(rust_size, expected.size, "{name}: size mismatch");
    assert_eq!(rust_align, expected.align, "{name}: align mismatch");
    assert_eq!(
        rust_fields.len(),
        expected.fields.len(),
        "{name}: field count mismatch"
    );
    for &(field, off, sz) in rust_fields {
        let &(exp_off, exp_sz) = expected
            .fields
            .get(field)
            .unwrap_or_else(|| panic!("{name}: missing field {field} in layout-lp64.json"));
        assert_eq!(off, exp_off, "{name}.{field}: offset mismatch");
        assert_eq!(sz, exp_sz, "{name}.{field}: size mismatch");
    }
}

#[test]
fn abi_version_matches_native_and_layout() {
    let doc = Parser::new(LAYOUT_JSON).parse_doc();
    assert_eq!(roar_sys::ROAR_ABI_VERSION, 1);
    assert_eq!(roar_sys::ROAR_ABI_VERSION, doc.abi_version);
    // SAFETY: `roar_abi_version` takes no arguments and returns a constant ABI version.
    let runtime_abi = unsafe { roar_sys::roar_abi_version() };
    assert_eq!(runtime_abi, doc.abi_version);
}

#[cfg(all(target_pointer_width = "64", not(windows)))]
#[test]
fn struct_layouts_match_lp64_json() {
    use core::ffi::{c_char, c_double, c_float, c_void};
    use roar_sys::*;

    let doc = Parser::new(LAYOUT_JSON).parse_doc();
    assert_eq!(doc.structs.len(), 13);

    check_struct(
        &doc,
        "roar_hardware_event",
        size_of::<roar_hardware_event>(),
        align_of::<roar_hardware_event>(),
        &[
            (
                "struct_size",
                offset_of!(roar_hardware_event, struct_size),
                size_of::<usize>(),
            ),
            (
                "type",
                offset_of!(roar_hardware_event, r#type),
                size_of::<i32>(),
            ),
            (
                "route",
                offset_of!(roar_hardware_event, route),
                size_of::<i32>(),
            ),
            (
                "reason",
                offset_of!(roar_hardware_event, reason),
                size_of::<i32>(),
            ),
            (
                "job",
                offset_of!(roar_hardware_event, job),
                size_of::<i64>(),
            ),
            (
                "waited_ms",
                offset_of!(roar_hardware_event, waited_ms),
                size_of::<c_double>(),
            ),
        ],
    );

    check_struct(
        &doc,
        "roar_model_info",
        size_of::<roar_model_info>(),
        align_of::<roar_model_info>(),
        &[
            (
                "struct_size",
                offset_of!(roar_model_info, struct_size),
                size_of::<usize>(),
            ),
            (
                "id",
                offset_of!(roar_model_info, id),
                size_of::<*const c_char>(),
            ),
            (
                "name",
                offset_of!(roar_model_info, name),
                size_of::<*const c_char>(),
            ),
            (
                "family",
                offset_of!(roar_model_info, family),
                size_of::<*const c_char>(),
            ),
            (
                "license",
                offset_of!(roar_model_info, license),
                size_of::<*const c_char>(),
            ),
            (
                "memory_bytes",
                offset_of!(roar_model_info, memory_bytes),
                size_of::<u64>(),
            ),
            (
                "file_name",
                offset_of!(roar_model_info, file_name),
                size_of::<*const c_char>(),
            ),
            ("size", offset_of!(roar_model_info, size), size_of::<u64>()),
            (
                "sha256",
                offset_of!(roar_model_info, sha256),
                size_of::<*const c_char>(),
            ),
            (
                "url",
                offset_of!(roar_model_info, url),
                size_of::<*const c_char>(),
            ),
            ("gpu", offset_of!(roar_model_info, gpu), size_of::<i32>()),
            (
                "hints",
                offset_of!(roar_model_info, hints),
                size_of::<i32>(),
            ),
            (
                "strict",
                offset_of!(roar_model_info, strict),
                size_of::<i32>(),
            ),
            ("npu", offset_of!(roar_model_info, npu), size_of::<i32>()),
        ],
    );

    check_struct(
        &doc,
        "roar_options",
        size_of::<roar_options>(),
        align_of::<roar_options>(),
        &[
            (
                "struct_size",
                offset_of!(roar_options, struct_size),
                size_of::<usize>(),
            ),
            (
                "model_path",
                offset_of!(roar_options, model_path),
                size_of::<*const c_char>(),
            ),
            ("route", offset_of!(roar_options, route), size_of::<i32>()),
            (
                "threads",
                offset_of!(roar_options, threads),
                size_of::<i32>(),
            ),
            (
                "low_priority",
                offset_of!(roar_options, low_priority),
                size_of::<i32>(),
            ),
            (
                "npu_wait_ms",
                offset_of!(roar_options, npu_wait_ms),
                size_of::<i32>(),
            ),
            (
                "dsp_lib_dir",
                offset_of!(roar_options, dsp_lib_dir),
                size_of::<*const c_char>(),
            ),
            (
                "pipeline_cache_dir",
                offset_of!(roar_options, pipeline_cache_dir),
                size_of::<*const c_char>(),
            ),
            ("strict", offset_of!(roar_options, strict), size_of::<i32>()),
            (
                "disable_vulkan",
                offset_of!(roar_options, disable_vulkan),
                size_of::<i32>(),
            ),
            (
                "skip_routes",
                offset_of!(roar_options, skip_routes),
                size_of::<i32>(),
            ),
        ],
    );

    check_struct(
        &doc,
        "roar_transcribe_params",
        size_of::<roar_transcribe_params>(),
        align_of::<roar_transcribe_params>(),
        &[
            (
                "struct_size",
                offset_of!(roar_transcribe_params, struct_size),
                size_of::<usize>(),
            ),
            (
                "samples",
                offset_of!(roar_transcribe_params, samples),
                size_of::<*const c_float>(),
            ),
            (
                "sample_count",
                offset_of!(roar_transcribe_params, sample_count),
                size_of::<usize>(),
            ),
            (
                "job",
                offset_of!(roar_transcribe_params, job),
                size_of::<i64>(),
            ),
            (
                "listener",
                offset_of!(roar_transcribe_params, listener),
                size_of::<roar_transcribe_fn>(),
            ),
            (
                "listener_user",
                offset_of!(roar_transcribe_params, listener_user),
                size_of::<*mut c_void>(),
            ),
            (
                "hints",
                offset_of!(roar_transcribe_params, hints),
                size_of::<*const c_char>(),
            ),
            (
                "language",
                offset_of!(roar_transcribe_params, language),
                size_of::<*const c_char>(),
            ),
            (
                "strict",
                offset_of!(roar_transcribe_params, strict),
                size_of::<i32>(),
            ),
        ],
    );

    check_struct(
        &doc,
        "roar_result",
        size_of::<roar_result>(),
        align_of::<roar_result>(),
        &[
            (
                "struct_size",
                offset_of!(roar_result, struct_size),
                size_of::<usize>(),
            ),
            ("job", offset_of!(roar_result, job), size_of::<i64>()),
            ("route", offset_of!(roar_result, route), size_of::<i32>()),
            (
                "fell_back",
                offset_of!(roar_result, fell_back),
                size_of::<i32>(),
            ),
            (
                "fallback_reason",
                offset_of!(roar_result, fallback_reason),
                size_of::<i32>(),
            ),
            (
                "hardware_wait_ms",
                offset_of!(roar_result, hardware_wait_ms),
                size_of::<c_double>(),
            ),
            (
                "first_output_ms",
                offset_of!(roar_result, first_output_ms),
                size_of::<c_double>(),
            ),
            (
                "total_ms",
                offset_of!(roar_result, total_ms),
                size_of::<c_double>(),
            ),
            (
                "stopped",
                offset_of!(roar_result, stopped),
                size_of::<i32>(),
            ),
            (
                "text",
                offset_of!(roar_result, text),
                size_of::<*mut c_char>(),
            ),
            (
                "language",
                offset_of!(roar_result, language),
                size_of::<*mut c_char>(),
            ),
            (
                "route_detail",
                offset_of!(roar_result, route_detail),
                size_of::<*mut c_char>(),
            ),
            (
                "audio_ms",
                offset_of!(roar_result, audio_ms),
                size_of::<i64>(),
            ),
            (
                "mel_ms",
                offset_of!(roar_result, mel_ms),
                size_of::<c_double>(),
            ),
            (
                "encode_ms",
                offset_of!(roar_result, encode_ms),
                size_of::<c_double>(),
            ),
            (
                "decode_ms",
                offset_of!(roar_result, decode_ms),
                size_of::<c_double>(),
            ),
            (
                "swap_ms",
                offset_of!(roar_result, swap_ms),
                size_of::<c_double>(),
            ),
        ],
    );

    check_struct(
        &doc,
        "roar_piece",
        size_of::<roar_piece>(),
        align_of::<roar_piece>(),
        &[
            ("index", offset_of!(roar_piece, index), size_of::<i32>()),
            ("start", offset_of!(roar_piece, start), size_of::<i32>()),
            ("end", offset_of!(roar_piece, end), size_of::<i32>()),
            (
                "has_overlap",
                offset_of!(roar_piece, has_overlap),
                size_of::<i32>(),
            ),
            ("reason", offset_of!(roar_piece, reason), size_of::<i32>()),
        ],
    );

    check_struct(
        &doc,
        "roar_chunker_params",
        size_of::<roar_chunker_params>(),
        align_of::<roar_chunker_params>(),
        &[
            (
                "struct_size",
                offset_of!(roar_chunker_params, struct_size),
                size_of::<usize>(),
            ),
            (
                "rate",
                offset_of!(roar_chunker_params, rate),
                size_of::<i32>(),
            ),
            (
                "min_ms",
                offset_of!(roar_chunker_params, min_ms),
                size_of::<i32>(),
            ),
            (
                "max_ms",
                offset_of!(roar_chunker_params, max_ms),
                size_of::<i32>(),
            ),
            (
                "pause_ms",
                offset_of!(roar_chunker_params, pause_ms),
                size_of::<i32>(),
            ),
            (
                "fallback_window_ms",
                offset_of!(roar_chunker_params, fallback_window_ms),
                size_of::<i32>(),
            ),
            (
                "fallback_overlap_ms",
                offset_of!(roar_chunker_params, fallback_overlap_ms),
                size_of::<i32>(),
            ),
            (
                "voice_rms",
                offset_of!(roar_chunker_params, voice_rms),
                size_of::<c_double>(),
            ),
        ],
    );

    check_struct(
        &doc,
        "roar_block",
        size_of::<roar_block>(),
        align_of::<roar_block>(),
        &[
            (
                "struct_size",
                offset_of!(roar_block, struct_size),
                size_of::<usize>(),
            ),
            ("rms", offset_of!(roar_block, rms), size_of::<c_double>()),
            (
                "level",
                offset_of!(roar_block, level),
                size_of::<c_float>(),
            ),
            ("muted", offset_of!(roar_block, muted), size_of::<i32>()),
            (
                "has_piece",
                offset_of!(roar_block, has_piece),
                size_of::<i32>(),
            ),
            (
                "piece",
                offset_of!(roar_block, piece),
                size_of::<roar_piece>(),
            ),
        ],
    );

    check_struct(
        &doc,
        "roar_finish",
        size_of::<roar_finish>(),
        align_of::<roar_finish>(),
        &[
            (
                "struct_size",
                offset_of!(roar_finish, struct_size),
                size_of::<usize>(),
            ),
            ("kind", offset_of!(roar_finish, kind), size_of::<i32>()),
            ("start", offset_of!(roar_finish, start), size_of::<i32>()),
            ("end", offset_of!(roar_finish, end), size_of::<i32>()),
            (
                "has_tail",
                offset_of!(roar_finish, has_tail),
                size_of::<i32>(),
            ),
            (
                "tail",
                offset_of!(roar_finish, tail),
                size_of::<roar_piece>(),
            ),
            (
                "audio_ms",
                offset_of!(roar_finish, audio_ms),
                size_of::<i64>(),
            ),
        ],
    );

    check_struct(
        &doc,
        "roar_live_params",
        size_of::<roar_live_params>(),
        align_of::<roar_live_params>(),
        &[
            (
                "struct_size",
                offset_of!(roar_live_params, struct_size),
                size_of::<usize>(),
            ),
            (
                "first_ms",
                offset_of!(roar_live_params, first_ms),
                size_of::<i32>(),
            ),
            (
                "interval_ms",
                offset_of!(roar_live_params, interval_ms),
                size_of::<i32>(),
            ),
            (
                "min_ms",
                offset_of!(roar_live_params, min_ms),
                size_of::<i32>(),
            ),
            (
                "max_ms",
                offset_of!(roar_live_params, max_ms),
                size_of::<i32>(),
            ),
            (
                "pause_ms",
                offset_of!(roar_live_params, pause_ms),
                size_of::<i32>(),
            ),
            (
                "strict",
                offset_of!(roar_live_params, strict),
                size_of::<i32>(),
            ),
            (
                "hints",
                offset_of!(roar_live_params, hints),
                size_of::<*const c_char>(),
            ),
            (
                "language",
                offset_of!(roar_live_params, language),
                size_of::<*const c_char>(),
            ),
        ],
    );

    check_struct(
        &doc,
        "roar_live_fed",
        size_of::<roar_live_fed>(),
        align_of::<roar_live_fed>(),
        &[
            (
                "struct_size",
                offset_of!(roar_live_fed, struct_size),
                size_of::<usize>(),
            ),
            (
                "level",
                offset_of!(roar_live_fed, level),
                size_of::<c_float>(),
            ),
            ("muted", offset_of!(roar_live_fed, muted), size_of::<i32>()),
            ("ready", offset_of!(roar_live_fed, ready), size_of::<i32>()),
        ],
    );

    check_struct(
        &doc,
        "roar_live_update",
        size_of::<roar_live_update>(),
        align_of::<roar_live_update>(),
        &[
            (
                "struct_size",
                offset_of!(roar_live_update, struct_size),
                size_of::<usize>(),
            ),
            (
                "committed",
                offset_of!(roar_live_update, committed),
                size_of::<*const c_char>(),
            ),
            (
                "partial",
                offset_of!(roar_live_update, partial),
                size_of::<*const c_char>(),
            ),
            (
                "language",
                offset_of!(roar_live_update, language),
                size_of::<*const c_char>(),
            ),
            (
                "changed",
                offset_of!(roar_live_update, changed),
                size_of::<i32>(),
            ),
            ("ran", offset_of!(roar_live_update, ran), size_of::<i32>()),
            ("done", offset_of!(roar_live_update, done), size_of::<i32>()),
        ],
    );

    check_struct(
        &doc,
        "roar_live_job",
        size_of::<roar_live_job>(),
        align_of::<roar_live_job>(),
        &[
            (
                "struct_size",
                offset_of!(roar_live_job, struct_size),
                size_of::<usize>(),
            ),
            (
                "final_phrase",
                offset_of!(roar_live_job, final_phrase),
                size_of::<i32>(),
            ),
            ("start", offset_of!(roar_live_job, start), size_of::<i32>()),
            ("end", offset_of!(roar_live_job, end), size_of::<i32>()),
            (
                "samples",
                offset_of!(roar_live_job, samples),
                size_of::<usize>(),
            ),
            (
                "hints",
                offset_of!(roar_live_job, hints),
                size_of::<*const c_char>(),
            ),
            (
                "language",
                offset_of!(roar_live_job, language),
                size_of::<*const c_char>(),
            ),
        ],
    );
}

#[test]
fn all_62_symbols_link() {
    use roar_sys::*;

    // Force the linker to resolve all 62 bound C ABI symbols.
    let addrs: [usize; 62] = [
        roar_abi_version as *const () as usize,
        roar_status_name as *const () as usize,
        roar_string_free as *const () as usize,
        roar_next_job as *const () as usize,
        roar_last_error as *const () as usize,
        roar_log_set as *const () as usize,
        roar_model_info_init as *const () as usize,
        roar_model_count as *const () as usize,
        roar_model_at as *const () as usize,
        roar_model_find as *const () as usize,
        roar_options_init as *const () as usize,
        roar_transcribe_params_init as *const () as usize,
        roar_result_init as *const () as usize,
        roar_result_free as *const () as usize,
        roar_load as *const () as usize,
        roar_unload as *const () as usize,
        roar_verify_model as *const () as usize,
        roar_get_model_info as *const () as usize,
        roar_transcribe as *const () as usize,
        roar_cancel as *const () as usize,
        roar_yield as *const () as usize,
        roar_resume as *const () as usize,
        roar_hardware_listener_set as *const () as usize,
        roar_active_route as *const () as usize,
        roar_is_hardware_yielded as *const () as usize,
        roar_is_supported as *const () as usize,
        roar_wav_samples as *const () as usize,
        roar_wav_read as *const () as usize,
        roar_wav_size_pcm16 as *const () as usize,
        roar_wav_write_pcm16 as *const () as usize,
        roar_chunker_params_init as *const () as usize,
        roar_chunker_create as *const () as usize,
        roar_chunker_free as *const () as usize,
        roar_chunker_feed as *const () as usize,
        roar_block_init as *const () as usize,
        roar_chunker_capture as *const () as usize,
        roar_finish_init as *const () as usize,
        roar_chunker_finish as *const () as usize,
        roar_chunker_speech_span as *const () as usize,
        roar_chunker_describe as *const () as usize,
        roar_piece_samples as *const () as usize,
        roar_pcm16_to_float as *const () as usize,
        roar_split as *const () as usize,
        roar_pieces_count as *const () as usize,
        roar_pieces_get as *const () as usize,
        roar_pieces_free as *const () as usize,
        roar_merge_texts as *const () as usize,
        roar_threads_for as *const () as usize,
        roar_live_params_init as *const () as usize,
        roar_live_create as *const () as usize,
        roar_live_free as *const () as usize,
        roar_live_fed_init as *const () as usize,
        roar_live_feed as *const () as usize,
        roar_live_feed_float as *const () as usize,
        roar_live_finish as *const () as usize,
        roar_live_update_init as *const () as usize,
        roar_live_step as *const () as usize,
        roar_live_job_init as *const () as usize,
        roar_live_next as *const () as usize,
        roar_live_audio as *const () as usize,
        roar_live_accept as *const () as usize,
        roar_live_text as *const () as usize,
    ];
    for addr in addrs {
        assert_ne!(addr, 0);
    }
}
