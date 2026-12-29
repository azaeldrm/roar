use std::collections::BTreeMap;
use std::env;
use std::ffi::{c_char, c_void, CStr, CString};
use std::fs;
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;
use std::ptr;
use std::time::Instant;

use roar::audio::{roar_wav_read, roar_wav_samples};
use roar::engine::{
    roar_engine_backend, roar_engine_decoder_backend, roar_engine_free, roar_engine_load,
    roar_engine_params_init_sized, roar_result_detail, roar_result_free, roar_result_language,
    roar_result_text, roar_result_timings, roar_run_params_init, roar_transcribe,
    roar_transcribe_long,
};
use roar::log::roar_log_set;
use roar::{
    roar_status_name, RoarEngineParams, RoarRunParams, ROAR_BACKEND_AUTO, ROAR_BACKEND_CPU,
    ROAR_BACKEND_HEXAGON, ROAR_BACKEND_VULKAN, ROAR_OK, ROAR_SAMPLE_RATE,
};
use roar_core::audio::read_wav_all;
use roar_core::gguf::{GgmlType, GgufArray, GgufFile, GgufMeta, GgufValue};
use roar_core::{RunOptions, SpeechBackend, VecLayerObserver};
use roar_cpu::CpuBackend;

fn proc_status_kb(key: &str) -> i64 {
    let Ok(content) = fs::read_to_string("/proc/self/status") else {
        return -1;
    };
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            return rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<i64>().ok())
                .unwrap_or(-1);
        }
    }
    -1
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 32 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn backend_from_str(s: &str) -> i32 {
    match s {
        "cpu" => ROAR_BACKEND_CPU,
        "vulkan" => ROAR_BACKEND_VULKAN,
        "hexagon" => ROAR_BACKEND_HEXAGON,
        _ => ROAR_BACKEND_AUTO,
    }
}

unsafe extern "C" fn stderr_log_cb(_level: i32, line: *const c_char, _user: *mut c_void) {
    if !line.is_null() {
        let s = unsafe { CStr::from_ptr(line) }.to_string_lossy();
        let _ = writeln!(io::stderr(), "{s}");
    }
}

fn cstr_to_string(ptr: *const c_char) -> String {
    if ptr.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
    }
}

fn dtype_name(dt: GgmlType) -> String {
    match dt {
        GgmlType::F32 => "F32".to_string(),
        GgmlType::F16 => "F16".to_string(),
        GgmlType::Q4_0 => "Q4_0".to_string(),
        GgmlType::Q4_1 => "Q4_1".to_string(),
        GgmlType::Q5_0 => "Q5_0".to_string(),
        GgmlType::Q5_1 => "Q5_1".to_string(),
        GgmlType::Q8_0 => "Q8_0".to_string(),
        GgmlType::Q8_1 => "Q8_1".to_string(),
        GgmlType::Q2K => "Q2_K".to_string(),
        GgmlType::Q3K => "Q3_K".to_string(),
        GgmlType::Q4K => "Q4_K".to_string(),
        GgmlType::Q5K => "Q5_K".to_string(),
        GgmlType::Q6K => "Q6_K".to_string(),
        GgmlType::IQ4NL => "IQ4_NL".to_string(),
        GgmlType::IQ4XS => "IQ4_XS".to_string(),
        GgmlType::BF16 => "BF16".to_string(),
        GgmlType::Unknown(id) => format!("UNKNOWN({id})"),
    }
}

fn format_kv_value(v: &GgufValue) -> String {
    match v {
        GgufValue::U8(x) => x.to_string(),
        GgufValue::I8(x) => x.to_string(),
        GgufValue::U16(x) => x.to_string(),
        GgufValue::I16(x) => x.to_string(),
        GgufValue::U32(x) => x.to_string(),
        GgufValue::I32(x) => x.to_string(),
        GgufValue::F32(x) => format!("{x}"),
        GgufValue::Bool(x) => x.to_string(),
        GgufValue::String(s) => {
            if s.len() > 80 {
                format!("{:?} (len={})", &s[..80], s.len())
            } else {
                format!("{s:?}")
            }
        }
        GgufValue::U64(x) => x.to_string(),
        GgufValue::I64(x) => x.to_string(),
        GgufValue::F64(x) => format!("{x}"),
        GgufValue::Array(arr) => {
            let (ty, len) = match arr {
                GgufArray::U8(a) => ("u8", a.len()),
                GgufArray::I8(a) => ("i8", a.len()),
                GgufArray::U16(a) => ("u16", a.len()),
                GgufArray::I16(a) => ("i16", a.len()),
                GgufArray::U32(a) => ("u32", a.len()),
                GgufArray::I32(a) => ("i32", a.len()),
                GgufArray::F32(a) => ("f32", a.len()),
                GgufArray::Bool(a) => ("bool", a.len()),
                GgufArray::String(a) => ("str", a.len()),
                GgufArray::U64(a) => ("u64", a.len()),
                GgufArray::I64(a) => ("i64", a.len()),
                GgufArray::F64(a) => ("f64", a.len()),
                GgufArray::Nested(a) => ("array", a.len()),
            };
            format!("[{ty}; {len}]")
        }
    }
}

fn cmd_inspect(args: &[String]) -> ExitCode {
    if args.len() != 1 {
        eprintln!("usage: roar-cli inspect <model.gguf>");
        return ExitCode::from(2);
    }
    let path = Path::new(&args[0]);
    let gguf = match GgufFile::open(path) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    let arch = gguf.kv_str("general.architecture").unwrap_or("<unknown>");
    println!("path: {}", path.display());
    println!("file_bytes: {}", gguf.file_len());
    println!("gguf_version: {}", gguf.version());
    println!("alignment: {}", gguf.alignment());
    println!("architecture: {arch}");
    println!("kv_count: {}", gguf.kv_keys().len());
    println!("tensor_count: {}", gguf.tensors().len());
    println!();
    println!("metadata (general.*, stt.*):");
    for key in gguf.kv_keys() {
        if (key.starts_with("general.") || key.starts_with("stt."))
            && let Some(val) = gguf.get_kv(key)
        {
            println!("  {key} = {}", format_kv_value(val));
        }
    }

    let mut by_dtype: BTreeMap<String, (usize, u64)> = BTreeMap::new();
    let mut total_bytes: u64 = 0;
    for t in gguf.tensors() {
        let name = dtype_name(t.dtype);
        let entry = by_dtype.entry(name).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += t.nbytes as u64;
        total_bytes += t.nbytes as u64;
    }
    println!();
    println!("tensors by dtype (total {total_bytes} bytes):");
    for (dt, (cnt, bytes)) in by_dtype {
        println!("  {dt:<10} count={cnt:<5} bytes={bytes}");
    }
    ExitCode::SUCCESS
}

fn load_wav_via_capi(path: &str) -> Result<Vec<f32>, String> {
    let bytes = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let mut err_buf = [0u8; 256];
    let n = unsafe {
        roar_wav_samples(
            bytes.as_ptr(),
            bytes.len(),
            err_buf.as_mut_ptr() as *mut c_char,
            err_buf.len(),
        )
    };
    if n < 0 {
        let msg = cstr_to_string(err_buf.as_ptr() as *const c_char);
        return Err(format!("{path}: {msg}"));
    }
    let count = n as usize;
    let mut pcm = vec![0.0f32; count];
    if count > 0 {
        let st = unsafe {
            roar_wav_read(
                bytes.as_ptr(),
                bytes.len(),
                pcm.as_mut_ptr(),
                pcm.len(),
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len(),
            )
        };
        if st != ROAR_OK {
            let msg = cstr_to_string(err_buf.as_ptr() as *const c_char);
            return Err(format!("{path}: read failed: {msg}"));
        }
    }
    Ok(pcm)
}

fn cmd_transcribe(args: &[String]) -> ExitCode {
    let mut model = String::new();
    let mut wav = String::new();
    let mut lang = String::new();
    let mut hints = String::new();
    let mut backend = "cpu".to_string();
    let mut decoder = "cpu".to_string();
    let mut dsp_dir = String::new();
    let mut pipeline_cache_dir = String::new();
    let mut low_priority = 0i32;
    let mut threads: i32 = 4;
    let mut long_mode = false;
    let mut strict = 0i32;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |i: &mut usize| -> Result<String, ()> {
            *i += 1;
            args.get(*i).cloned().ok_or(())
        };
        let parsed = match flag {
            "--model" => next(&mut i).map(|v| model = v),
            "--wav" => next(&mut i).map(|v| wav = v),
            "--lang" => next(&mut i).map(|v| lang = v),
            "--hints" => next(&mut i).map(|v| hints = v),
            "--backend" => next(&mut i).map(|v| backend = v),
            "--decoder" => next(&mut i).map(|v| decoder = v),
            "--dsp-dir" => next(&mut i).map(|v| dsp_dir = v),
            "--pipeline-cache-dir" => next(&mut i).map(|v| pipeline_cache_dir = v),
            "--low-priority" => {
                low_priority = 1;
                Ok(())
            }
            "--threads" => next(&mut i).and_then(|v| v.parse::<i32>().map(|n| threads = n).map_err(|_| ())),
            "--long" => {
                long_mode = true;
                Ok(())
            }
            "--strict" => {
                strict = 1;
                Ok(())
            }
            _ => {
                eprintln!("unknown flag: {flag}");
                return ExitCode::from(2);
            }
        };
        if parsed.is_err() {
            eprintln!("invalid or missing value for {flag}");
            return ExitCode::from(2);
        }
        i += 1;
    }

    if model.is_empty() || wav.is_empty() {
        eprintln!("usage: roar-cli transcribe --model <path> --wav <path> [--backend cpu|vulkan|hexagon|auto] [--decoder cpu|vulkan|hexagon|auto] [--dsp-dir <dir>] [--pipeline-cache-dir <dir>] [--low-priority] [--threads N] [--lang XX] [--hints \"a, b\"] [--long] [--strict]");
        return ExitCode::from(2);
    }

    let pcm = match load_wav_via_capi(&wav) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    if pcm.is_empty() {
        eprintln!("error: wav has 0 samples");
        return ExitCode::from(1);
    }

    let Ok(model_c) = CString::new(model.as_str()) else {
        eprintln!("error: invalid model path");
        return ExitCode::from(2);
    };
    let lang_c = if lang.is_empty() {
        None
    } else {
        CString::new(lang.as_str()).ok()
    };
    let hints_c = if hints.is_empty() {
        None
    } else {
        CString::new(hints.as_str()).ok()
    };
    let dsp_dir_c = if dsp_dir.is_empty() {
        None
    } else {
        CString::new(dsp_dir.as_str()).ok()
    };
    let cache_dir_c = if pipeline_cache_dir.is_empty() {
        None
    } else {
        CString::new(pipeline_cache_dir.as_str()).ok()
    };

    unsafe {
        roar_log_set(Some(stderr_log_cb), ptr::null_mut());
        let mut ep = RoarEngineParams::default();
        roar_engine_params_init_sized(&mut ep, std::mem::size_of::<RoarEngineParams>());
        ep.model_path = model_c.as_ptr();
        ep.backend = backend_from_str(&backend);
        ep.decoder_backend = backend_from_str(&decoder);
        if let Some(ref d) = dsp_dir_c {
            ep.dsp_lib_dir = d.as_ptr();
        }
        if let Some(ref c) = cache_dir_c {
            ep.pipeline_cache_dir = c.as_ptr();
        }
        ep.low_priority = low_priority;
        ep.threads = threads;

        let mut engine = ptr::null_mut();
        let mut detail = ptr::null();
        let st = roar_engine_load(&ep, &mut engine, &mut detail);
        if st != ROAR_OK {
            eprintln!(
                "load: {} {}",
                cstr_to_string(roar_status_name(st)),
                cstr_to_string(detail)
            );
            return ExitCode::from(4);
        }

        let mut rp = RoarRunParams::default();
        roar_run_params_init(&mut rp);
        if let Some(ref h) = hints_c {
            rp.hints = h.as_ptr();
        }
        if let Some(ref l) = lang_c {
            rp.language = l.as_ptr();
        }

        let mut res = ptr::null_mut();
        let t0 = Instant::now();
        let run_st = if long_mode {
            roar_transcribe_long(engine, pcm.as_ptr(), pcm.len(), strict, &rp, &mut res)
        } else {
            roar_transcribe(engine, pcm.as_ptr(), pcm.len(), &rp, &mut res)
        };
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let text = if !res.is_null() {
            cstr_to_string(roar_result_text(res))
        } else {
            String::new()
        };
        let out_lang = if !res.is_null() {
            cstr_to_string(roar_result_language(res))
        } else {
            String::new()
        };
        let out_detail = if !res.is_null() {
            cstr_to_string(roar_result_detail(res))
        } else {
            String::new()
        };
        let tm = if !res.is_null() {
            roar_result_timings(res)
        } else {
            Default::default()
        };

        println!("{text}");
        println!(
            "{{\"status\":\"{}\",\"detail\":\"{}\",\"lang\":\"{}\",\"backend\":{},\"decoder_backend\":{},\"audio_s\":{:.3},\"mel_ms\":{:.1},\"encode_ms\":{:.1},\"decode_ms\":{:.1},\"total_ms\":{:.1}}}",
            cstr_to_string(roar_status_name(run_st)),
            json_escape(&out_detail),
            json_escape(&out_lang),
            roar_engine_backend(engine),
            roar_engine_decoder_backend(engine),
            pcm.len() as f64 / ROAR_SAMPLE_RATE as f64,
            tm.mel_ms,
            tm.encode_ms,
            tm.decode_ms,
            wall_ms
        );

        roar_result_free(res);
        roar_engine_free(engine);
        if run_st == ROAR_OK {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        }
    }
}

fn cmd_bench(args: &[String]) -> ExitCode {
    let mut model = String::new();
    let mut list = String::new();
    let mut lang = String::new();
    let mut backend = "cpu".to_string();
    let mut decoder = "cpu".to_string();
    let mut dsp_dir = String::new();
    let mut pipeline_cache_dir = String::new();
    let mut low_priority = 0i32;
    let mut threads: i32 = 6;
    let mut iters: i32 = 1;
    let mut warmup: i32 = 0;
    let mut hints = false;
    let mut long_mode = false;
    let mut strict = 0i32;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |i: &mut usize| -> Result<String, ()> {
            *i += 1;
            args.get(*i).cloned().ok_or(())
        };
        let parsed = match flag {
            "--model" => next(&mut i).map(|v| model = v),
            "--list" => next(&mut i).map(|v| list = v),
            "--lang" => next(&mut i).map(|v| lang = v),
            "--backend" => next(&mut i).map(|v| backend = v),
            "--decoder" => next(&mut i).map(|v| decoder = v),
            "--dsp-dir" => next(&mut i).map(|v| dsp_dir = v),
            "--pipeline-cache-dir" => next(&mut i).map(|v| pipeline_cache_dir = v),
            "--low-priority" => {
                low_priority = 1;
                Ok(())
            }
            "--threads" => next(&mut i).and_then(|v| v.parse::<i32>().map(|n| threads = n).map_err(|_| ())),
            "--iters" => next(&mut i).and_then(|v| v.parse::<i32>().map(|n| iters = n).map_err(|_| ())),
            "--warmup" => next(&mut i).and_then(|v| v.parse::<i32>().map(|n| warmup = n).map_err(|_| ())),
            "--hints" => {
                hints = true;
                Ok(())
            }
            "--long" => {
                long_mode = true;
                Ok(())
            }
            "--strict" => {
                strict = 1;
                Ok(())
            }
            _ => {
                eprintln!("unknown {flag}");
                return ExitCode::from(2);
            }
        };
        if parsed.is_err() {
            eprintln!("invalid or missing value for {flag}");
            return ExitCode::from(2);
        }
        i += 1;
    }

    if model.is_empty() || list.is_empty() {
        eprintln!("usage: roar-cli bench --model <path> --list <tsv> [--backend cpu|vulkan|hexagon|auto] [--decoder cpu|vulkan|hexagon|auto] [--dsp-dir <dir>] [--pipeline-cache-dir <dir>] [--low-priority] [--threads N] [--iters N] [--warmup N] [--hints] [--lang XX] [--long] [--strict]");
        return ExitCode::from(2);
    }

    let Ok(model_c) = CString::new(model.as_str()) else {
        eprintln!("invalid model path");
        return ExitCode::from(2);
    };
    let lang_c = if lang.is_empty() {
        None
    } else {
        CString::new(lang.as_str()).ok()
    };
    let dsp_dir_c = if dsp_dir.is_empty() {
        None
    } else {
        CString::new(dsp_dir.as_str()).ok()
    };
    let cache_dir_c = if pipeline_cache_dir.is_empty() {
        None
    } else {
        CString::new(pipeline_cache_dir.as_str()).ok()
    };

    unsafe {
        roar_log_set(Some(stderr_log_cb), ptr::null_mut());
        let mut ep = RoarEngineParams::default();
        roar_engine_params_init_sized(&mut ep, std::mem::size_of::<RoarEngineParams>());
        ep.model_path = model_c.as_ptr();
        ep.backend = backend_from_str(&backend);
        ep.decoder_backend = backend_from_str(&decoder);
        if let Some(ref d) = dsp_dir_c {
            ep.dsp_lib_dir = d.as_ptr();
        }
        if let Some(ref c) = cache_dir_c {
            ep.pipeline_cache_dir = c.as_ptr();
        }
        ep.low_priority = low_priority;
        ep.threads = threads;

        let mut engine = ptr::null_mut();
        let mut detail = ptr::null();
        let t0 = Instant::now();
        let st = roar_engine_load(&ep, &mut engine, &mut detail);
        if st != ROAR_OK {
            eprintln!(
                "load: {} {}",
                cstr_to_string(roar_status_name(st)),
                cstr_to_string(detail)
            );
            return ExitCode::from(4);
        }
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let model_name = Path::new(&model)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&model);

        println!(
            "{{\"event\":\"load\",\"model\":\"{}\",\"backend\":{},\"decoder\":{},\"threads\":{},\"load_ms\":{:.1},\"rss_kb\":{},\"peak_kb\":{}}}",
            json_escape(model_name),
            roar_engine_backend(engine),
            roar_engine_decoder_backend(engine),
            threads,
            load_ms,
            proc_status_kb("VmRSS:"),
            proc_status_kb("VmHWM:")
        );
        let _ = io::stdout().flush();

        let list_text = match fs::read_to_string(&list) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("{list}: {e}");
                roar_engine_free(engine);
                return ExitCode::from(1);
            }
        };

        let mut bad = 0usize;
        for line in list_text.lines() {
            if line.is_empty() {
                continue;
            }
            let mut cols = line.split('\t');
            let id = cols.next().unwrap_or("");
            let path = cols.next().unwrap_or("");
            let hint = cols.next().unwrap_or("");

            let pcm = match load_wav_via_capi(path) {
                Ok(p) if !p.is_empty() => p,
                Ok(_) => {
                    eprintln!("{path}: empty wav");
                    bad += 1;
                    continue;
                }
                Err(e) => {
                    eprintln!("{e}");
                    bad += 1;
                    continue;
                }
            };

            let hint_c = if hints && !hint.is_empty() {
                CString::new(hint).ok()
            } else {
                None
            };

            for k in -warmup..iters {
                let mut rp = RoarRunParams::default();
                roar_run_params_init(&mut rp);
                if let Some(ref h) = hint_c {
                    rp.hints = h.as_ptr();
                }
                if let Some(ref l) = lang_c {
                    rp.language = l.as_ptr();
                }

                let mut res = ptr::null_mut();
                let t = Instant::now();
                let run_st = if long_mode {
                    roar_transcribe_long(engine, pcm.as_ptr(), pcm.len(), strict, &rp, &mut res)
                } else {
                    roar_transcribe(engine, pcm.as_ptr(), pcm.len(), &rp, &mut res)
                };
                let wall_ms = t.elapsed().as_secs_f64() * 1000.0;
                if run_st != ROAR_OK {
                    bad += 1;
                }

                let tm = if !res.is_null() {
                    roar_result_timings(res)
                } else {
                    Default::default()
                };
                let status_str = if run_st == ROAR_OK {
                    "ok".to_string()
                } else {
                    cstr_to_string(roar_status_name(run_st))
                };
                let det = if !res.is_null() {
                    cstr_to_string(roar_result_detail(res))
                } else {
                    String::new()
                };
                let out_lang = if !res.is_null() {
                    cstr_to_string(roar_result_language(res))
                } else {
                    String::new()
                };
                let text = if !res.is_null() {
                    cstr_to_string(roar_result_text(res))
                } else {
                    String::new()
                };

                println!(
                    "{{\"event\":\"run\",\"model\":\"{}\",\"id\":\"{}\",\"iter\":{},\"audio_s\":{:.3},\"wall_ms\":{:.1},\"mel_ms\":{:.1},\"encode_ms\":{:.1},\"decode_ms\":{:.1},\"status\":\"{}\",\"detail\":\"{}\",\"lang\":\"{}\",\"peak_kb\":{},\"text\":\"{}\"}}",
                    json_escape(model_name),
                    json_escape(id),
                    k,
                    pcm.len() as f64 / ROAR_SAMPLE_RATE as f64,
                    wall_ms,
                    tm.mel_ms,
                    tm.encode_ms,
                    tm.decode_ms,
                    json_escape(&status_str),
                    json_escape(&det),
                    json_escape(&out_lang),
                    proc_status_kb("VmHWM:"),
                    json_escape(&text)
                );
                let _ = io::stdout().flush();
                roar_result_free(res);
            }
        }

        roar_engine_free(engine);
        if bad > 0 {
            ExitCode::from(1)
        } else {
            ExitCode::SUCCESS
        }
    }
}

fn sanitize_filename(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn cmd_dump_layers(args: &[String]) -> ExitCode {
    let mut model_path = String::new();
    let mut wav_path = String::new();
    let mut out_dir = String::new();
    let mut lang = String::new();
    let mut hints = String::new();
    let mut threads: usize = 4;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |i: &mut usize| -> Result<String, ()> {
            *i += 1;
            args.get(*i).cloned().ok_or(())
        };
        let parsed = match flag {
            "--model" => next(&mut i).map(|v| model_path = v),
            "--wav" => next(&mut i).map(|v| wav_path = v),
            "--out" => next(&mut i).map(|v| out_dir = v),
            "--lang" => next(&mut i).map(|v| lang = v),
            "--hints" => next(&mut i).map(|v| hints = v),
            "--threads" => {
                next(&mut i).and_then(|v| v.parse::<usize>().map(|n| threads = n).map_err(|_| ()))
            }
            _ => {
                eprintln!("unknown flag: {flag}");
                return ExitCode::from(2);
            }
        };
        if parsed.is_err() {
            eprintln!("invalid or missing value for {flag}");
            return ExitCode::from(2);
        }
        i += 1;
    }

    if model_path.is_empty() || wav_path.is_empty() || out_dir.is_empty() {
        eprintln!("usage: roar-cli dump-layers --model <path> --wav <path> --out <dir> [--threads N] [--lang XX] [--hints \"a, b\"]");
        return ExitCode::from(2);
    }

    let wav_bytes = match fs::read(&wav_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("{wav_path}: {e}");
            return ExitCode::from(1);
        }
    };
    let pcm = match read_wav_all(&wav_bytes) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{wav_path}: {e}");
            return ExitCode::from(1);
        }
    };

    let gguf = match GgufFile::open(Path::new(&model_path)) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("load gguf: {e}");
            return ExitCode::from(4);
        }
    };
    let mut model = match CpuBackend.load_gguf(gguf, threads.clamp(1, 8)) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("load model: {e}");
            return ExitCode::from(4);
        }
    };

    let vocab: Vec<String> = if model.capabilities().supports_vocabulary && !hints.is_empty() {
        hints
            .split(", ")
            .filter(|s| !s.is_empty())
            .map(String::from)
            .collect()
    } else {
        Vec::new()
    };
    let prompt_str = if !model.capabilities().supports_vocabulary && !hints.is_empty() {
        let t = hints.trim_end();
        if t.ends_with(['.', '!', '?']) {
            Some(t.to_string())
        } else {
            Some(format!("{t}."))
        }
    } else {
        None
    };

    let mut observer = VecLayerObserver::new();
    let mut opts = RunOptions {
        language: if lang.is_empty() { None } else { Some(&lang) },
        vocabulary: &vocab,
        prompt: prompt_str.as_deref(),
        cancel: Default::default(),
        observer: Some(&mut observer),
    };

    let output = match model.transcribe(&pcm, &mut opts) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("transcribe: {e}");
            return ExitCode::from(1);
        }
    };

    let dir = Path::new(&out_dir);
    if let Err(e) = fs::create_dir_all(dir) {
        eprintln!("mkdir {}: {e}", dir.display());
        return ExitCode::from(1);
    }

    let mut manifest = String::from("{\n  \"layers\": [\n");
    for (idx, dump) in observer.dumps.iter().enumerate() {
        let fname = format!("{idx}_{}.bin", sanitize_filename(&dump.name));
        let fpath = dir.join(&fname);
        let mut raw = Vec::with_capacity(dump.data.len() * 4);
        for &v in &dump.data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        if let Err(e) = fs::write(&fpath, raw) {
            eprintln!("write {}: {e}", fpath.display());
            return ExitCode::from(1);
        }

        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        for &v in &dump.data {
            let vf = f64::from(v);
            if vf < min_v {
                min_v = vf;
            }
            if vf > max_v {
                max_v = vf;
            }
            sum += vf;
            sum_sq += vf * vf;
        }
        let n = dump.data.len();
        let (min_out, max_out, mean_out, l2_out) = if n == 0 {
            (0.0, 0.0, 0.0, 0.0)
        } else {
            (min_v, max_v, sum / n as f64, sum_sq.sqrt())
        };
        let shape_json = dump
            .shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let first8_json = dump
            .data
            .iter()
            .take(8)
            .map(|v| format!("{v:.6}"))
            .collect::<Vec<_>>()
            .join(", ");

        if idx > 0 {
            manifest.push_str(",\n");
        }
        manifest.push_str(&format!(
            "    {{\"name\":\"{}\",\"shape\":[{shape_json}],\"file\":\"{}\",\"min\":{min_out:.6},\"max\":{max_out:.6},\"mean\":{mean_out:.6},\"l2_norm\":{l2_out:.6},\"first8\":[{first8_json}]}}",
            json_escape(&dump.name),
            json_escape(&fname)
        ));
    }
    manifest.push_str("\n  ],\n");
    manifest.push_str(&format!(
        "  \"language\":\"{}\",\n  \"text\":\"{}\",\n  \"timings\":{{\"mel_ms\":{:.1},\"encode_ms\":{:.1},\"decode_ms\":{:.1},\"total_ms\":{:.1}}}\n}}\n",
        json_escape(output.language.as_deref().unwrap_or("")),
        json_escape(&output.text),
        output.timings.mel_ms,
        output.timings.encode_ms,
        output.timings.decode_ms,
        output.timings.total_ms
    ));

    let manifest_path = dir.join("manifest.json");
    if let Err(e) = fs::write(&manifest_path, manifest) {
        eprintln!("write {}: {e}", manifest_path.display());
        return ExitCode::from(1);
    }
    println!(
        "dumped {} layers to {}",
        observer.dumps.len(),
        dir.display()
    );
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("usage: roar-cli <inspect|transcribe|bench|dump-layers> ...");
        return ExitCode::from(2);
    }
    match args[0].as_str() {
        "inspect" => cmd_inspect(&args[1..]),
        "transcribe" => cmd_transcribe(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        "dump-layers" => cmd_dump_layers(&args[1..]),
        other => {
            eprintln!("unknown subcommand: {other}");
            ExitCode::from(2)
        }
    }
}
