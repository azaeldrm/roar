// Loads and frees an engine: device choice, the AUTO fallback order, model and session.
#include "engine_internal.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>

#include "log.h"
#include "transcribe/whisper.h"

#ifdef ROAR_HAS_HEXAGON
extern "C" void roar_hexagon_set_dsp_lib_dir(const char *dir);
#endif

namespace roar {
namespace {

void set_env_var(const char *name, const char *value) noexcept {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    ::setenv(name, value, 1);
#endif
}

bool may_use_vulkan(const roar_engine_params &params) noexcept {
    if (params.backend == ROAR_BACKEND_VULKAN ||
        params.backend == ROAR_BACKEND_GPU ||
        params.backend == ROAR_BACKEND_AUTO) {
        return true;
    }
    if (params.backend == ROAR_BACKEND_HEXAGON) {
        return params.decoder_backend == ROAR_BACKEND_VULKAN ||
               params.decoder_backend == ROAR_BACKEND_GPU ||
               params.decoder_backend == ROAR_BACKEND_AUTO;
    }
    return false;
}

void apply_vulkan_env(const roar_engine_params &params) noexcept {
    if (!may_use_vulkan(params)) return;
    if (params.pipeline_cache_dir && params.pipeline_cache_dir[0]) {
        set_env_var("GGML_VK_PIPELINE_CACHE_DIR", params.pipeline_cache_dir);
    }
    if (params.low_priority != 0) {
        set_env_var("GGML_VK_PRIORITY", "low");
    }
}

void safe_free_session(transcribe_session *session) noexcept {
    if (!session) return;
    try {
        transcribe_session_free(session);
    } catch (...) {
        log_warn("transcribe_session_free threw during teardown");
    }
}

void safe_free_model(transcribe_model *model) noexcept {
    if (!model) return;
    try {
        transcribe_model_free(model);
    } catch (...) {
        log_warn("transcribe_model_free threw during teardown");
    }
}

void silence_transcribe_logs() noexcept {
    // transcribe.cpp's log can contain recognized words; silence it once so no spoken words are ever logged.
    static const bool quiet = [] {
        transcribe_log_set([](transcribe_log_level, const char *, void *) {}, nullptr);
        return true;
    }();
    (void)quiet;
}

roar_status map_load_status(transcribe_status st) noexcept {
    switch (st) {
        case TRANSCRIBE_OK: return ROAR_OK;
        case TRANSCRIBE_ERR_OOM: return ROAR_ERR_OOM;
        case TRANSCRIBE_ERR_BACKEND: return ROAR_ERR_BACKEND;
        case TRANSCRIBE_ERR_INVALID_ARG:
        case TRANSCRIBE_ERR_BAD_STRUCT_SIZE:
            return ROAR_ERR_INVALID_ARG;
        default:
            return ROAR_ERR_LOAD;
    }
}

bool is_file_error(transcribe_status st) noexcept {
    return st == TRANSCRIBE_ERR_FILE_NOT_FOUND ||
           st == TRANSCRIBE_ERR_GGUF ||
           st == TRANSCRIBE_ERR_INVALID_ARG ||
           st == TRANSCRIBE_ERR_BAD_STRUCT_SIZE;
}

roar_status try_load_one(const char *model_path, int threads,
                         const transcribe_model_load_params &load,
                         roar_backend used_backend, roar_backend used_decoder,
                         std::chrono::steady_clock::time_point t0,
                         roar_engine **out, const char **detail,
                         transcribe_status *raw_status) noexcept {
    transcribe_session_params options;
    transcribe_session_params_init(&options);
    options.n_threads = std::clamp<int>(threads, 1, 8);

    transcribe_model *model = nullptr;
    transcribe_session *session = nullptr;
    transcribe_status status = TRANSCRIBE_ERR_BACKEND;
    bool use_vocab = false;
    try {
        status = transcribe_model_load_file(model_path, &load, &model);
        if (status == TRANSCRIBE_OK) {
            // Whisper advertises TRANSCRIBE_FEATURE_VOCABULARY too, but its vocabulary slot drops from the end over
            // budget whereas buildHints puts highest-priority terms last for Whisper's prompt slot (which keeps the end).
            const bool is_whisper = transcribe_model_accepts_ext_kind(
                model, TRANSCRIBE_EXT_SLOT_RUN, TRANSCRIBE_EXT_KIND_WHISPER_RUN);
            use_vocab = !is_whisper && transcribe_model_supports(model, TRANSCRIBE_FEATURE_VOCABULARY);
            // Parakeet's small decoder always runs on the CPU, whichever device was asked for.
            const char *arch = transcribe_model_arch_string(model);
            if (arch && std::strcmp(arch, "parakeet") == 0) used_decoder = ROAR_BACKEND_CPU;
            status = transcribe_session_init(model, &options, &session);
        }
    } catch (const std::bad_alloc &) {
        safe_free_session(session);
        safe_free_model(model);
        if (raw_status) *raw_status = TRANSCRIBE_ERR_OOM;
        if (detail) *detail = transcribe_status_string(TRANSCRIBE_ERR_OOM);
        return ROAR_ERR_OOM;
    } catch (...) {
        safe_free_session(session);
        safe_free_model(model);
        if (raw_status) *raw_status = TRANSCRIBE_ERR_BACKEND;
        if (detail) *detail = transcribe_status_string(TRANSCRIBE_ERR_BACKEND);
        return ROAR_ERR_LOAD;
    }

    if (raw_status) *raw_status = status;
    if (status != TRANSCRIBE_OK) {
        safe_free_session(session);
        safe_free_model(model);
        if (detail) *detail = transcribe_status_string(status);
        log_warn("transcribe_open: %s (%d)", transcribe_status_string(status), static_cast<int>(status));
        return map_load_status(status);
    }

    auto *eng = new (std::nothrow) roar_engine{model, session, use_vocab, used_backend, used_decoder};
    if (!eng) {
        safe_free_session(session);
        safe_free_model(model);
        if (raw_status) *raw_status = TRANSCRIBE_ERR_OOM;
        if (detail) *detail = transcribe_status_string(TRANSCRIBE_ERR_OOM);
        return ROAR_ERR_OOM;
    }

    if (detail) *detail = transcribe_status_string(TRANSCRIBE_OK);
    log_info("engine load: load_ms=%.1f backend=%d decoder=%d vocab=%d",
             elapsed_ms(t0), static_cast<int>(used_backend), static_cast<int>(used_decoder), use_vocab ? 1 : 0);
    *out = eng;
    return ROAR_OK;
}

// Loads with arguments engine_load has checked. May throw (device names and paths are strings); engine_load catches.
roar_status load_checked(const roar_engine_params &params, roar_engine **out, const char **detail) {
    silence_transcribe_logs();
    const auto t0 = std::chrono::steady_clock::now();

    apply_vulkan_env(params);

    if (params.backend == ROAR_BACKEND_AUTO) {
#ifdef ROAR_HAS_HEXAGON
        roar_hexagon_set_dsp_lib_dir(params.dsp_lib_dir);
#endif
        const FoundDevice hex = find_device(ROAR_BACKEND_HEXAGON);
        const FoundDevice gpu = find_device(ROAR_BACKEND_GPU);

        struct Candidate {
            transcribe_model_load_params load;
            roar_backend backend;
            roar_backend decoder;
        };
        std::vector<Candidate> candidates;
        if (hex.handle && gpu.handle) {
            Candidate c{};
            transcribe_model_load_params_init(&c.load);
            c.load.backend = TRANSCRIBE_BACKEND_AUTO;
            c.load.device = hex.handle;
            c.load.decoder_backend = TRANSCRIBE_BACKEND_AUTO;
            c.load.decoder_device = gpu.handle;
            c.backend = ROAR_BACKEND_HEXAGON;
            c.decoder = gpu.kind;
            candidates.push_back(c);
        }
        if (hex.handle) {
            Candidate c{};
            transcribe_model_load_params_init(&c.load);
            c.load.backend = TRANSCRIBE_BACKEND_AUTO;
            c.load.device = hex.handle;
            c.load.decoder_backend = TRANSCRIBE_BACKEND_CPU;
            c.load.decoder_device = nullptr;
            c.backend = ROAR_BACKEND_HEXAGON;
            c.decoder = ROAR_BACKEND_CPU;
            candidates.push_back(c);
        }
        if (gpu.handle) {
            Candidate c{};
            transcribe_model_load_params_init(&c.load);
            c.load.backend = TRANSCRIBE_BACKEND_AUTO;
            c.load.device = gpu.handle;
            c.backend = gpu.kind;
            c.decoder = gpu.kind;
            candidates.push_back(c);
        }
        {
            Candidate c{};
            transcribe_model_load_params_init(&c.load);
            c.load.backend = TRANSCRIBE_BACKEND_CPU;
            c.backend = ROAR_BACKEND_CPU;
            c.decoder = ROAR_BACKEND_CPU;
            candidates.push_back(c);
        }

        roar_status last_st = ROAR_ERR_LOAD;
        for (const Candidate &c : candidates) {
            transcribe_status raw = TRANSCRIBE_OK;
            last_st = try_load_one(params.model_path, params.threads, c.load, c.backend, c.decoder,
                                   t0, out, detail, &raw);
            if (last_st == ROAR_OK || is_file_error(raw)) return last_st;
        }
        return last_st;
    }

    transcribe_model_load_params load;
    transcribe_model_load_params_init(&load);
    load.backend = TRANSCRIBE_BACKEND_CPU;
    roar_backend used_backend = ROAR_BACKEND_CPU;
    roar_backend used_decoder = ROAR_BACKEND_CPU;

    // Deprecated: roar has no OpenCL engine any more, so find_device never matches ROAR_BACKEND_OPENCL.
    if (params.backend == ROAR_BACKEND_GPU ||
        params.backend == ROAR_BACKEND_VULKAN ||
        params.backend == ROAR_BACKEND_OPENCL) {
        const FoundDevice dev = find_device(static_cast<roar_backend>(params.backend));
        if (!dev.handle) {
            if (detail) *detail = transcribe_status_string(TRANSCRIBE_ERR_BACKEND);
            return ROAR_ERR_BACKEND;
        }
        load.device = dev.handle;
        load.backend = TRANSCRIBE_BACKEND_AUTO;
        used_backend = dev.kind;
        used_decoder = dev.kind;
    } else if (params.backend == ROAR_BACKEND_HEXAGON) {
#ifdef ROAR_HAS_HEXAGON
        roar_hexagon_set_dsp_lib_dir(params.dsp_lib_dir);
#endif
        const FoundDevice hex = find_device(ROAR_BACKEND_HEXAGON);
        if (!hex.handle) {
            if (detail) *detail = transcribe_status_string(TRANSCRIBE_ERR_BACKEND);
            return ROAR_ERR_BACKEND;
        }
        load.device = hex.handle;
        load.backend = TRANSCRIBE_BACKEND_AUTO;
        used_backend = ROAR_BACKEND_HEXAGON;

        if (params.decoder_backend == ROAR_BACKEND_CPU) {
            load.decoder_backend = TRANSCRIBE_BACKEND_CPU;
            load.decoder_device = nullptr;
            used_decoder = ROAR_BACKEND_CPU;
        } else if (params.decoder_backend == ROAR_BACKEND_AUTO) {
            const FoundDevice dec = find_device(ROAR_BACKEND_GPU);
            if (dec.handle) {
                load.decoder_backend = TRANSCRIBE_BACKEND_AUTO;
                load.decoder_device = dec.handle;
                used_decoder = dec.kind;
            } else {
                load.decoder_backend = TRANSCRIBE_BACKEND_CPU;
                load.decoder_device = nullptr;
                used_decoder = ROAR_BACKEND_CPU;
            }
        } else {
            const FoundDevice dec = find_device(static_cast<roar_backend>(params.decoder_backend));
            if (!dec.handle) {
                if (detail) *detail = transcribe_status_string(TRANSCRIBE_ERR_BACKEND);
                return ROAR_ERR_BACKEND;
            }
            load.decoder_backend = TRANSCRIBE_BACKEND_AUTO;
            load.decoder_device = dec.handle;
            used_decoder = dec.kind;
        }
    }

    return try_load_one(params.model_path, params.threads, load, used_backend, used_decoder,
                        t0, out, detail, nullptr);
}

}  // namespace

roar_status engine_load(const roar_engine_params *params, roar_engine **out, const char **detail) noexcept {
    if (out) *out = nullptr;
    if (detail) *detail = nullptr;

    roar_engine_params full{};
    if (!out || !unpack_engine_params(params, full)) {
        if (detail) *detail = transcribe_status_string(TRANSCRIBE_ERR_INVALID_ARG);
        return ROAR_ERR_INVALID_ARG;
    }
    if (!full.model_path || !full.model_path[0]) {
        if (detail) *detail = transcribe_status_string(TRANSCRIBE_ERR_INVALID_ARG);
        return ROAR_ERR_INVALID_ARG;
    }
    if (!valid_backend(full.backend) || !valid_decoder_backend(full.decoder_backend)) {
        if (detail) *detail = transcribe_status_string(TRANSCRIBE_ERR_INVALID_ARG);
        return ROAR_ERR_INVALID_ARG;
    }

    try {
        return load_checked(full, out, detail);
    } catch (const std::bad_alloc &) {
        if (detail) *detail = transcribe_status_string(TRANSCRIBE_ERR_OOM);
        return ROAR_ERR_OOM;
    } catch (...) {
        return ROAR_ERR_LOAD;
    }
}

void engine_free(roar_engine *engine) noexcept {
    if (!engine) return;
    safe_free_session(engine->session);
    safe_free_model(engine->model);
    delete engine;
}
}  // namespace roar
