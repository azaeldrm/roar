use std::mem::{offset_of, size_of};
use std::path::PathBuf;
use std::process::Command;

use roar::*;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../..")
        .canonicalize()
        .expect("repo root")
}

#[test]
fn c_header_struct_layouts_match_rust() {
    let header = repo_root().join("core/include");
    let out_dir =
        PathBuf::from(std::env::var("CARGO_TARGET_TMPDIR").unwrap_or_else(|_| "/tmp".into()));
    let c_src = out_dir.join("roar_layout_check.c");
    let c_bin = out_dir.join("roar_layout_check");

    let program = format!(
        r#"
#include <stddef.h>
#include <stdio.h>
#include "roar.h"

#define CHECK_SIZE(T, expected) do {{ \
    if (sizeof(T) != (expected)) {{ \
        fprintf(stderr, "sizeof(%s): C=%zu Rust=%zu\n", #T, sizeof(T), (size_t)(expected)); \
        return 1; \
    }} \
}} while (0)

#define CHECK_OFF(T, f, expected) do {{ \
    if (offsetof(T, f) != (expected)) {{ \
        fprintf(stderr, "offsetof(%s, %s): C=%zu Rust=%zu\n", #T, #f, offsetof(T, f), (size_t)(expected)); \
        return 1; \
    }} \
}} while (0)

#define CHECK_VAL(name, expected) do {{ \
    if ((int64_t)(name) != (int64_t)(expected)) {{ \
        fprintf(stderr, "const %s: C=%lld Rust=%lld\n", #name, (long long)(name), (long long)(expected)); \
        return 1; \
    }} \
}} while (0)

int main(void) {{
    CHECK_VAL(ROAR_ABI_VERSION, 1);
    CHECK_VAL(ROAR_OK, 0);
    CHECK_VAL(ROAR_ERR_INVALID_USE, 1);
    CHECK_VAL(ROAR_ERR_OUT_OF_MEMORY, 2);
    CHECK_VAL(ROAR_ERR_MODEL_INVALID, 3);
    CHECK_VAL(ROAR_ERR_HARDWARE_FAILED, 4);
    CHECK_VAL(ROAR_ERR_NPU_BUSY, 5);
    CHECK_VAL(ROAR_ERR_ENGINE_BUSY, 6);
    CHECK_VAL(ROAR_ERR_CANCELLED, 7);
    CHECK_VAL(ROAR_ERR_TIMEOUT, 8);
    CHECK_VAL(ROAR_ERR_INPUT, 9);
    CHECK_VAL(ROAR_ERR_INPUT_TOO_LONG, 10);
    CHECK_VAL(ROAR_ERR_PERMISSION, 11);
    CHECK_VAL(ROAR_ERR_INTERNAL, 12);

    CHECK_VAL(ROAR_ROUTE_AUTO, 0);
    CHECK_VAL(ROAR_ROUTE_NPU, 1);
    CHECK_VAL(ROAR_ROUTE_GPU, 2);
    CHECK_VAL(ROAR_ROUTE_CPU, 3);

    CHECK_VAL(ROAR_LOG_INFO, 0);
    CHECK_VAL(ROAR_LOG_WARN, 1);

    CHECK_VAL(ROAR_EVENT_YIELDED, 0);
    CHECK_VAL(ROAR_EVENT_RESUMED, 1);
    CHECK_VAL(ROAR_EVENT_WAITING, 2);
    CHECK_VAL(ROAR_EVENT_FELL_BACK, 3);
    CHECK_VAL(ROAR_EVENT_RETURNED, 4);
    CHECK_VAL(ROAR_EVENT_NPU_DROPPED, 5);

    CHECK_VAL(ROAR_REASON_NONE, 0);
    CHECK_VAL(ROAR_REASON_NPU_BUSY, 1);
    CHECK_VAL(ROAR_REASON_NPU_FAILED, 2);
    CHECK_VAL(ROAR_REASON_NOT_SUPPORTED, 3);
    CHECK_VAL(ROAR_REASON_APP_REQUEST, 4);

    CHECK_SIZE(roar_hardware_event, {he_sz});
    CHECK_OFF(roar_hardware_event, struct_size, {he_struct_size});
    CHECK_OFF(roar_hardware_event, type, {he_type});
    CHECK_OFF(roar_hardware_event, route, {he_route});
    CHECK_OFF(roar_hardware_event, reason, {he_reason});
    CHECK_OFF(roar_hardware_event, job, {he_job});
    CHECK_OFF(roar_hardware_event, waited_ms, {he_waited_ms});

    CHECK_SIZE(roar_model_info, {mi_sz});
    CHECK_OFF(roar_model_info, struct_size, {mi_struct_size});
    CHECK_OFF(roar_model_info, id, {mi_id});
    CHECK_OFF(roar_model_info, name, {mi_name});
    CHECK_OFF(roar_model_info, family, {mi_family});
    CHECK_OFF(roar_model_info, license, {mi_license});
    CHECK_OFF(roar_model_info, memory_bytes, {mi_memory_bytes});
    CHECK_OFF(roar_model_info, file_name, {mi_file_name});
    CHECK_OFF(roar_model_info, size, {mi_size});
    CHECK_OFF(roar_model_info, sha256, {mi_sha256});
    CHECK_OFF(roar_model_info, url, {mi_url});
    CHECK_OFF(roar_model_info, gpu, {mi_gpu});
    CHECK_OFF(roar_model_info, hints, {mi_hints});
    CHECK_OFF(roar_model_info, strict, {mi_strict});
    CHECK_OFF(roar_model_info, npu, {mi_npu});

    CHECK_SIZE(roar_options, {op_sz});
    CHECK_OFF(roar_options, struct_size, {op_struct_size});
    CHECK_OFF(roar_options, model_path, {op_model_path});
    CHECK_OFF(roar_options, route, {op_route});
    CHECK_OFF(roar_options, threads, {op_threads});
    CHECK_OFF(roar_options, low_priority, {op_low_priority});
    CHECK_OFF(roar_options, npu_wait_ms, {op_npu_wait_ms});
    CHECK_OFF(roar_options, dsp_lib_dir, {op_dsp_lib_dir});
    CHECK_OFF(roar_options, pipeline_cache_dir, {op_pipeline_cache_dir});
    CHECK_OFF(roar_options, strict, {op_strict});
    CHECK_OFF(roar_options, disable_vulkan, {op_disable_vulkan});
    CHECK_OFF(roar_options, skip_routes, {op_skip_routes});

    CHECK_SIZE(roar_transcribe_params, {tp_sz});
    CHECK_OFF(roar_transcribe_params, struct_size, {tp_struct_size});
    CHECK_OFF(roar_transcribe_params, samples, {tp_samples});
    CHECK_OFF(roar_transcribe_params, sample_count, {tp_sample_count});
    CHECK_OFF(roar_transcribe_params, job, {tp_job});
    CHECK_OFF(roar_transcribe_params, listener, {tp_listener});
    CHECK_OFF(roar_transcribe_params, listener_user, {tp_listener_user});
    CHECK_OFF(roar_transcribe_params, hints, {tp_hints});
    CHECK_OFF(roar_transcribe_params, language, {tp_language});
    CHECK_OFF(roar_transcribe_params, strict, {tp_strict});

    CHECK_SIZE(roar_result, {r_sz});
    CHECK_OFF(roar_result, struct_size, {r_struct_size});
    CHECK_OFF(roar_result, job, {r_job});
    CHECK_OFF(roar_result, route, {r_route});
    CHECK_OFF(roar_result, fell_back, {r_fell_back});
    CHECK_OFF(roar_result, fallback_reason, {r_fallback_reason});
    CHECK_OFF(roar_result, hardware_wait_ms, {r_hardware_wait_ms});
    CHECK_OFF(roar_result, first_output_ms, {r_first_output_ms});
    CHECK_OFF(roar_result, total_ms, {r_total_ms});
    CHECK_OFF(roar_result, stopped, {r_stopped});
    CHECK_OFF(roar_result, text, {r_text});
    CHECK_OFF(roar_result, language, {r_language});
    CHECK_OFF(roar_result, route_detail, {r_route_detail});
    CHECK_OFF(roar_result, audio_ms, {r_audio_ms});
    CHECK_OFF(roar_result, mel_ms, {r_mel_ms});
    CHECK_OFF(roar_result, encode_ms, {r_encode_ms});
    CHECK_OFF(roar_result, decode_ms, {r_decode_ms});
    CHECK_OFF(roar_result, swap_ms, {r_swap_ms});

    CHECK_SIZE(roar_piece, {p_sz});
    CHECK_OFF(roar_piece, index, {p_index});
    CHECK_OFF(roar_piece, start, {p_start});
    CHECK_OFF(roar_piece, end, {p_end});
    CHECK_OFF(roar_piece, has_overlap, {p_has_overlap});
    CHECK_OFF(roar_piece, reason, {p_reason});

    CHECK_SIZE(roar_chunker_params, {cp_sz});
    CHECK_OFF(roar_chunker_params, struct_size, {cp_struct_size});
    CHECK_OFF(roar_chunker_params, rate, {cp_rate});
    CHECK_OFF(roar_chunker_params, min_ms, {cp_min_ms});
    CHECK_OFF(roar_chunker_params, max_ms, {cp_max_ms});
    CHECK_OFF(roar_chunker_params, pause_ms, {cp_pause_ms});
    CHECK_OFF(roar_chunker_params, fallback_window_ms, {cp_fb_win});
    CHECK_OFF(roar_chunker_params, fallback_overlap_ms, {cp_fb_ovl});
    CHECK_OFF(roar_chunker_params, voice_rms, {cp_voice_rms});

    CHECK_SIZE(roar_block, {b_sz});
    CHECK_OFF(roar_block, struct_size, {b_struct_size});
    CHECK_OFF(roar_block, rms, {b_rms});
    CHECK_OFF(roar_block, level, {b_level});
    CHECK_OFF(roar_block, muted, {b_muted});
    CHECK_OFF(roar_block, has_piece, {b_has_piece});
    CHECK_OFF(roar_block, piece, {b_piece});

    CHECK_SIZE(roar_finish, {f_sz});
    CHECK_OFF(roar_finish, struct_size, {f_struct_size});
    CHECK_OFF(roar_finish, kind, {f_kind});
    CHECK_OFF(roar_finish, start, {f_start});
    CHECK_OFF(roar_finish, end, {f_end});
    CHECK_OFF(roar_finish, has_tail, {f_has_tail});
    CHECK_OFF(roar_finish, tail, {f_tail});
    CHECK_OFF(roar_finish, audio_ms, {f_audio_ms});

    CHECK_SIZE(roar_live_params, {lp_sz});
    CHECK_OFF(roar_live_params, struct_size, {lp_struct_size});
    CHECK_OFF(roar_live_params, first_ms, {lp_first_ms});
    CHECK_OFF(roar_live_params, interval_ms, {lp_interval_ms});
    CHECK_OFF(roar_live_params, min_ms, {lp_min_ms});
    CHECK_OFF(roar_live_params, max_ms, {lp_max_ms});
    CHECK_OFF(roar_live_params, pause_ms, {lp_pause_ms});
    CHECK_OFF(roar_live_params, strict, {lp_strict});
    CHECK_OFF(roar_live_params, hints, {lp_hints});
    CHECK_OFF(roar_live_params, language, {lp_language});

    CHECK_SIZE(roar_live_fed, {lf_sz});
    CHECK_OFF(roar_live_fed, struct_size, {lf_struct_size});
    CHECK_OFF(roar_live_fed, level, {lf_level});
    CHECK_OFF(roar_live_fed, muted, {lf_muted});
    CHECK_OFF(roar_live_fed, ready, {lf_ready});

    CHECK_SIZE(roar_live_update, {lu_sz});
    CHECK_OFF(roar_live_update, struct_size, {lu_struct_size});
    CHECK_OFF(roar_live_update, committed, {lu_committed});
    CHECK_OFF(roar_live_update, partial, {lu_partial});
    CHECK_OFF(roar_live_update, language, {lu_language});
    CHECK_OFF(roar_live_update, changed, {lu_changed});
    CHECK_OFF(roar_live_update, ran, {lu_ran});
    CHECK_OFF(roar_live_update, done, {lu_done});

    CHECK_SIZE(roar_live_job, {lj_sz});
    CHECK_OFF(roar_live_job, struct_size, {lj_struct_size});
    CHECK_OFF(roar_live_job, final_phrase, {lj_final_phrase});
    CHECK_OFF(roar_live_job, start, {lj_start});
    CHECK_OFF(roar_live_job, end, {lj_end});
    CHECK_OFF(roar_live_job, samples, {lj_samples});
    CHECK_OFF(roar_live_job, hints, {lj_hints});
    CHECK_OFF(roar_live_job, language, {lj_language});

    {{
        roar_model_info mi_check;
        int64_t *mem_ptr = &mi_check.memory_bytes;
        roar_options op_check;
        int32_t *sr_ptr = &op_check.skip_routes;
        roar_result r_check;
        double *swap_ptr = &r_check.swap_ms;
        (void)mem_ptr;
        (void)sr_ptr;
        (void)swap_ptr;
        (void)sizeof(0 ? roar_active_route : (roar_route (*)(const roar_engine *))0);
        (void)sizeof(0 ? roar_is_hardware_yielded : (int32_t (*)(const roar_engine *))0);
    }}

    return 0;
}}
"#,
        he_sz = size_of::<RoarHardwareEvent>(),
        he_struct_size = offset_of!(RoarHardwareEvent, struct_size),
        he_type = offset_of!(RoarHardwareEvent, event_type),
        he_route = offset_of!(RoarHardwareEvent, route),
        he_reason = offset_of!(RoarHardwareEvent, reason),
        he_job = offset_of!(RoarHardwareEvent, job),
        he_waited_ms = offset_of!(RoarHardwareEvent, waited_ms),
        mi_sz = size_of::<RoarModelInfo>(),
        mi_struct_size = offset_of!(RoarModelInfo, struct_size),
        mi_id = offset_of!(RoarModelInfo, id),
        mi_name = offset_of!(RoarModelInfo, name),
        mi_family = offset_of!(RoarModelInfo, family),
        mi_license = offset_of!(RoarModelInfo, license),
        mi_memory_bytes = offset_of!(RoarModelInfo, memory_bytes),
        mi_file_name = offset_of!(RoarModelInfo, file_name),
        mi_size = offset_of!(RoarModelInfo, size),
        mi_sha256 = offset_of!(RoarModelInfo, sha256),
        mi_url = offset_of!(RoarModelInfo, url),
        mi_gpu = offset_of!(RoarModelInfo, gpu),
        mi_hints = offset_of!(RoarModelInfo, hints),
        mi_strict = offset_of!(RoarModelInfo, strict),
        mi_npu = offset_of!(RoarModelInfo, npu),
        op_sz = size_of::<RoarOptions>(),
        op_struct_size = offset_of!(RoarOptions, struct_size),
        op_model_path = offset_of!(RoarOptions, model_path),
        op_route = offset_of!(RoarOptions, route),
        op_threads = offset_of!(RoarOptions, threads),
        op_low_priority = offset_of!(RoarOptions, low_priority),
        op_npu_wait_ms = offset_of!(RoarOptions, npu_wait_ms),
        op_dsp_lib_dir = offset_of!(RoarOptions, dsp_lib_dir),
        op_pipeline_cache_dir = offset_of!(RoarOptions, pipeline_cache_dir),
        op_strict = offset_of!(RoarOptions, strict),
        op_disable_vulkan = offset_of!(RoarOptions, disable_vulkan),
        op_skip_routes = offset_of!(RoarOptions, skip_routes),
        tp_sz = size_of::<RoarTranscribeParams>(),
        tp_struct_size = offset_of!(RoarTranscribeParams, struct_size),
        tp_samples = offset_of!(RoarTranscribeParams, samples),
        tp_sample_count = offset_of!(RoarTranscribeParams, sample_count),
        tp_job = offset_of!(RoarTranscribeParams, job),
        tp_listener = offset_of!(RoarTranscribeParams, listener),
        tp_listener_user = offset_of!(RoarTranscribeParams, listener_user),
        tp_hints = offset_of!(RoarTranscribeParams, hints),
        tp_language = offset_of!(RoarTranscribeParams, language),
        tp_strict = offset_of!(RoarTranscribeParams, strict),
        r_sz = size_of::<RoarResult>(),
        r_struct_size = offset_of!(RoarResult, struct_size),
        r_job = offset_of!(RoarResult, job),
        r_route = offset_of!(RoarResult, route),
        r_fell_back = offset_of!(RoarResult, fell_back),
        r_fallback_reason = offset_of!(RoarResult, fallback_reason),
        r_hardware_wait_ms = offset_of!(RoarResult, hardware_wait_ms),
        r_first_output_ms = offset_of!(RoarResult, first_output_ms),
        r_total_ms = offset_of!(RoarResult, total_ms),
        r_stopped = offset_of!(RoarResult, stopped),
        r_text = offset_of!(RoarResult, text),
        r_language = offset_of!(RoarResult, language),
        r_route_detail = offset_of!(RoarResult, route_detail),
        r_audio_ms = offset_of!(RoarResult, audio_ms),
        r_mel_ms = offset_of!(RoarResult, mel_ms),
        r_encode_ms = offset_of!(RoarResult, encode_ms),
        r_decode_ms = offset_of!(RoarResult, decode_ms),
        r_swap_ms = offset_of!(RoarResult, swap_ms),
        p_sz = size_of::<RoarPiece>(),
        p_index = offset_of!(RoarPiece, index),
        p_start = offset_of!(RoarPiece, start),
        p_end = offset_of!(RoarPiece, end),
        p_has_overlap = offset_of!(RoarPiece, has_overlap),
        p_reason = offset_of!(RoarPiece, reason),
        cp_sz = size_of::<RoarChunkerParams>(),
        cp_struct_size = offset_of!(RoarChunkerParams, struct_size),
        cp_rate = offset_of!(RoarChunkerParams, rate),
        cp_min_ms = offset_of!(RoarChunkerParams, min_ms),
        cp_max_ms = offset_of!(RoarChunkerParams, max_ms),
        cp_pause_ms = offset_of!(RoarChunkerParams, pause_ms),
        cp_fb_win = offset_of!(RoarChunkerParams, fallback_window_ms),
        cp_fb_ovl = offset_of!(RoarChunkerParams, fallback_overlap_ms),
        cp_voice_rms = offset_of!(RoarChunkerParams, voice_rms),
        b_sz = size_of::<RoarBlock>(),
        b_struct_size = offset_of!(RoarBlock, struct_size),
        b_rms = offset_of!(RoarBlock, rms),
        b_level = offset_of!(RoarBlock, level),
        b_muted = offset_of!(RoarBlock, muted),
        b_has_piece = offset_of!(RoarBlock, has_piece),
        b_piece = offset_of!(RoarBlock, piece),
        f_sz = size_of::<RoarFinish>(),
        f_struct_size = offset_of!(RoarFinish, struct_size),
        f_kind = offset_of!(RoarFinish, kind),
        f_start = offset_of!(RoarFinish, start),
        f_end = offset_of!(RoarFinish, end),
        f_has_tail = offset_of!(RoarFinish, has_tail),
        f_tail = offset_of!(RoarFinish, tail),
        f_audio_ms = offset_of!(RoarFinish, audio_ms),
        lp_sz = size_of::<RoarLiveParams>(),
        lp_struct_size = offset_of!(RoarLiveParams, struct_size),
        lp_first_ms = offset_of!(RoarLiveParams, first_ms),
        lp_interval_ms = offset_of!(RoarLiveParams, interval_ms),
        lp_min_ms = offset_of!(RoarLiveParams, min_ms),
        lp_max_ms = offset_of!(RoarLiveParams, max_ms),
        lp_pause_ms = offset_of!(RoarLiveParams, pause_ms),
        lp_strict = offset_of!(RoarLiveParams, strict),
        lp_hints = offset_of!(RoarLiveParams, hints),
        lp_language = offset_of!(RoarLiveParams, language),
        lf_sz = size_of::<RoarLiveFed>(),
        lf_struct_size = offset_of!(RoarLiveFed, struct_size),
        lf_level = offset_of!(RoarLiveFed, level),
        lf_muted = offset_of!(RoarLiveFed, muted),
        lf_ready = offset_of!(RoarLiveFed, ready),
        lu_sz = size_of::<RoarLiveUpdate>(),
        lu_struct_size = offset_of!(RoarLiveUpdate, struct_size),
        lu_committed = offset_of!(RoarLiveUpdate, committed),
        lu_partial = offset_of!(RoarLiveUpdate, partial),
        lu_language = offset_of!(RoarLiveUpdate, language),
        lu_changed = offset_of!(RoarLiveUpdate, changed),
        lu_ran = offset_of!(RoarLiveUpdate, ran),
        lu_done = offset_of!(RoarLiveUpdate, done),
        lj_sz = size_of::<RoarLiveJob>(),
        lj_struct_size = offset_of!(RoarLiveJob, struct_size),
        lj_final_phrase = offset_of!(RoarLiveJob, final_phrase),
        lj_start = offset_of!(RoarLiveJob, start),
        lj_end = offset_of!(RoarLiveJob, end),
        lj_samples = offset_of!(RoarLiveJob, samples),
        lj_hints = offset_of!(RoarLiveJob, hints),
        lj_language = offset_of!(RoarLiveJob, language),
    );

    std::fs::write(&c_src, program).expect("write layout test C source");
    let cc = Command::new("cc")
        .arg("-Wall")
        .arg("-Wextra")
        .arg("-Werror")
        .arg("-I")
        .arg(&header)
        .arg("-o")
        .arg(&c_bin)
        .arg(&c_src)
        .output();

    let Ok(cc_out) = cc else {
        eprintln!("skipping C layout check: cc not found");
        return;
    };
    assert!(
        cc_out.status.success(),
        "cc failed: {}",
        String::from_utf8_lossy(&cc_out.stderr)
    );
    let run_out = Command::new(&c_bin)
        .output()
        .expect("run layout check binary");
    assert!(
        run_out.status.success(),
        "layout mismatch: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    let _ = std::fs::remove_file(&c_src);
    let _ = std::fs::remove_file(&c_bin);
}

#[cfg(target_os = "linux")]
#[test]
fn cdylib_exports_only_expected_roar_symbols() {
    use std::collections::BTreeSet;

    let exe = std::env::current_exe().expect("current_exe");
    let profile_dir = exe
        .parent()
        .and_then(|p| p.parent())
        .expect("profile dir");
    let so_path = profile_dir.join("libroar.so");
    if !so_path.exists() {
        eprintln!("skipping nm check: {} not built yet", so_path.display());
        return;
    }

    let nm_out = Command::new("nm")
        .args(["-D", "--defined-only"])
        .arg(&so_path)
        .output()
        .expect("run nm");
    assert!(nm_out.status.success(), "nm failed");

    let mut exported = BTreeSet::new();
    for line in String::from_utf8_lossy(&nm_out.stdout).lines() {
        let mut parts = line.split_whitespace();
        let Some(_addr) = parts.next() else { continue };
        let Some(kind) = parts.next() else { continue };
        let Some(sym) = parts.next() else { continue };
        if kind == "T" && sym.starts_with("roar_") {
            exported.insert(sym.to_string());
        }
    }

    let expected: BTreeSet<String> = [
        "roar_abi_version",
        "roar_status_name",
        "roar_string_free",
        "roar_next_job",
        "roar_last_error",
        "roar_log_set",
        "roar_model_info_init",
        "roar_model_count",
        "roar_model_at",
        "roar_model_find",
        "roar_options_init",
        "roar_transcribe_params_init",
        "roar_result_init",
        "roar_result_free",
        "roar_load",
        "roar_unload",
        "roar_verify_model",
        "roar_get_model_info",
        "roar_transcribe",
        "roar_cancel",
        "roar_yield",
        "roar_resume",
        "roar_hardware_listener_set",
        "roar_active_route",
        "roar_is_hardware_yielded",
        "roar_is_supported",
        "roar_wav_samples",
        "roar_wav_read",
        "roar_wav_size_pcm16",
        "roar_wav_write_pcm16",
        "roar_chunker_params_init",
        "roar_chunker_create",
        "roar_chunker_free",
        "roar_chunker_feed",
        "roar_block_init",
        "roar_chunker_capture",
        "roar_finish_init",
        "roar_chunker_finish",
        "roar_chunker_speech_span",
        "roar_chunker_describe",
        "roar_piece_samples",
        "roar_pcm16_to_float",
        "roar_split",
        "roar_pieces_count",
        "roar_pieces_get",
        "roar_pieces_free",
        "roar_merge_texts",
        "roar_threads_for",
        "roar_live_params_init",
        "roar_live_create",
        "roar_live_free",
        "roar_live_fed_init",
        "roar_live_feed",
        "roar_live_feed_float",
        "roar_live_finish",
        "roar_live_update_init",
        "roar_live_step",
        "roar_live_job_init",
        "roar_live_next",
        "roar_live_audio",
        "roar_live_accept",
        "roar_live_text",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    assert_eq!(expected.len(), 62);
    let missing: Vec<_> = expected.difference(&exported).collect();
    let extra: Vec<_> = exported.difference(&expected).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "export mismatch in {}: missing={missing:?} extra={extra:?}",
        so_path.display()
    );
}
