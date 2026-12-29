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
    let out_dir = PathBuf::from(std::env::var("CARGO_TARGET_TMPDIR").unwrap_or_else(|_| "/tmp".into()));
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

int main(void) {{
    CHECK_SIZE(roar_model_info, {mi_sz});
    CHECK_OFF(roar_model_info, struct_size, {mi_struct_size});
    CHECK_OFF(roar_model_info, id, {mi_id});
    CHECK_OFF(roar_model_info, name, {mi_name});
    CHECK_OFF(roar_model_info, file_name, {mi_file_name});
    CHECK_OFF(roar_model_info, size, {mi_size});
    CHECK_OFF(roar_model_info, sha256, {mi_sha256});
    CHECK_OFF(roar_model_info, url, {mi_url});
    CHECK_OFF(roar_model_info, gpu, {mi_gpu});
    CHECK_OFF(roar_model_info, hints, {mi_hints});
    CHECK_OFF(roar_model_info, strict, {mi_strict});
    CHECK_OFF(roar_model_info, npu, {mi_npu});
    CHECK_OFF(roar_model_info, npu_decoder, {mi_npu_decoder});
    CHECK_OFF(roar_model_info, gpu_backend, {mi_gpu_backend});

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

    CHECK_SIZE(roar_engine_params, {ep_sz});
    CHECK_OFF(roar_engine_params, struct_size, {ep_struct_size});
    CHECK_OFF(roar_engine_params, model_path, {ep_model_path});
    CHECK_OFF(roar_engine_params, backend, {ep_backend});
    CHECK_OFF(roar_engine_params, threads, {ep_threads});
    CHECK_OFF(roar_engine_params, decoder_backend, {ep_decoder_backend});
    CHECK_OFF(roar_engine_params, dsp_lib_dir, {ep_dsp_lib_dir});
    CHECK_OFF(roar_engine_params, pipeline_cache_dir, {ep_pipeline_cache_dir});
    CHECK_OFF(roar_engine_params, low_priority, {ep_low_priority});

    CHECK_SIZE(roar_run_params, {rp_sz});
    CHECK_OFF(roar_run_params, struct_size, {rp_struct_size});
    CHECK_OFF(roar_run_params, hints, {rp_hints});
    CHECK_OFF(roar_run_params, language, {rp_language});
    CHECK_OFF(roar_run_params, canceller, {rp_canceller});
    CHECK_OFF(roar_run_params, job, {rp_job});

    CHECK_SIZE(roar_timings, {t_sz});
    CHECK_OFF(roar_timings, mel_ms, {t_mel});
    CHECK_OFF(roar_timings, encode_ms, {t_enc});
    CHECK_OFF(roar_timings, decode_ms, {t_dec});
    CHECK_OFF(roar_timings, total_ms, {t_tot});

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

    return 0;
}}
"#,
        mi_sz = size_of::<RoarModelInfo>(),
        mi_struct_size = offset_of!(RoarModelInfo, struct_size),
        mi_id = offset_of!(RoarModelInfo, id),
        mi_name = offset_of!(RoarModelInfo, name),
        mi_file_name = offset_of!(RoarModelInfo, file_name),
        mi_size = offset_of!(RoarModelInfo, size),
        mi_sha256 = offset_of!(RoarModelInfo, sha256),
        mi_url = offset_of!(RoarModelInfo, url),
        mi_gpu = offset_of!(RoarModelInfo, gpu),
        mi_hints = offset_of!(RoarModelInfo, hints),
        mi_strict = offset_of!(RoarModelInfo, strict),
        mi_npu = offset_of!(RoarModelInfo, npu),
        mi_npu_decoder = offset_of!(RoarModelInfo, npu_decoder),
        mi_gpu_backend = offset_of!(RoarModelInfo, gpu_backend),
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
        ep_sz = size_of::<RoarEngineParams>(),
        ep_struct_size = offset_of!(RoarEngineParams, struct_size),
        ep_model_path = offset_of!(RoarEngineParams, model_path),
        ep_backend = offset_of!(RoarEngineParams, backend),
        ep_threads = offset_of!(RoarEngineParams, threads),
        ep_decoder_backend = offset_of!(RoarEngineParams, decoder_backend),
        ep_dsp_lib_dir = offset_of!(RoarEngineParams, dsp_lib_dir),
        ep_pipeline_cache_dir = offset_of!(RoarEngineParams, pipeline_cache_dir),
        ep_low_priority = offset_of!(RoarEngineParams, low_priority),
        rp_sz = size_of::<RoarRunParams>(),
        rp_struct_size = offset_of!(RoarRunParams, struct_size),
        rp_hints = offset_of!(RoarRunParams, hints),
        rp_language = offset_of!(RoarRunParams, language),
        rp_canceller = offset_of!(RoarRunParams, canceller),
        rp_job = offset_of!(RoarRunParams, job),
        t_sz = size_of::<RoarTimings>(),
        t_mel = offset_of!(RoarTimings, mel_ms),
        t_enc = offset_of!(RoarTimings, encode_ms),
        t_dec = offset_of!(RoarTimings, decode_ms),
        t_tot = offset_of!(RoarTimings, total_ms),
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
    let run_out = Command::new(&c_bin).output().expect("run layout check binary");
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

    // Locate libroar.so beside the test executable's deps/ dir.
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
        if kind == "T" {
            assert!(
                sym.starts_with("roar_"),
                "non-roar_* text symbol leaked in {}: {sym}",
                so_path.display()
            );
            exported.insert(sym.to_string());
        }
    }

    let expected: BTreeSet<String> = [
        "roar_abi_version",
        "roar_status_name",
        "roar_string_free",
        "roar_log_set",
        "roar_model_count",
        "roar_model_at",
        "roar_model_find",
        "roar_model_info_init",
        "roar_model_info_init_sized",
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
        "roar_canceller_create",
        "roar_cancel",
        "roar_canceller_free",
        "roar_engine_params_init",
        "roar_engine_params_init_sized",
        "roar_engine_load",
        "roar_engine_free",
        "roar_engine_backend",
        "roar_engine_decoder_backend",
        "roar_run_params_init",
        "roar_transcribe",
        "roar_transcribe_long",
        "roar_result_text",
        "roar_result_language",
        "roar_result_detail",
        "roar_result_timings",
        "roar_result_free",
        "roar_live_params_init_sized",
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

    let missing: Vec<_> = expected.difference(&exported).collect();
    let extra: Vec<_> = exported.difference(&expected).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "export mismatch in {}: missing={missing:?} extra={extra:?}",
        so_path.display()
    );
}
