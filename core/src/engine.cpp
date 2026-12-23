#include "engine.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <type_traits>
#include <vector>

#include "log.h"
#include "transcribe.h"
#include "transcribe/whisper.h"

#ifdef ROAR_HAS_HEXAGON
extern "C" void roar_hexagon_set_dsp_lib_dir(const char *dir);
#endif

namespace roar {
namespace {

#define ROAR_COPY_FIELD(src, sz, dst, field)                                                       \
    do {                                                                                           \
        if ((sz) >= offsetof(std::remove_reference_t<decltype(dst)>, field) + sizeof((dst).field)) \
            std::memcpy(&(dst).field,                                                              \
                        reinterpret_cast<const char *>(src) +                                      \
                            offsetof(std::remove_reference_t<decltype(dst)>, field),               \
                        sizeof((dst).field));                                                      \
    } while (0)

bool unpack_engine_params(const roar_engine_params *src, roar_engine_params &dst) noexcept {
    roar_engine_params_init_sized(&dst, sizeof(dst));
    if (!src || src->struct_size < sizeof(size_t)) return false;
    const size_t sz = src->struct_size;
    ROAR_COPY_FIELD(src, sz, dst, model_path);
    ROAR_COPY_FIELD(src, sz, dst, backend);
    ROAR_COPY_FIELD(src, sz, dst, threads);
    ROAR_COPY_FIELD(src, sz, dst, decoder_backend);
    ROAR_COPY_FIELD(src, sz, dst, dsp_lib_dir);
    ROAR_COPY_FIELD(src, sz, dst, pipeline_cache_dir);
    ROAR_COPY_FIELD(src, sz, dst, low_priority);
    return true;
}

bool unpack_run_params(const roar_run_params *src, roar_run_params &dst) noexcept {
    roar_run_params_init(&dst);
    if (!src) return true;
    if (src->struct_size < sizeof(size_t)) return false;
    const size_t sz = src->struct_size;
    ROAR_COPY_FIELD(src, sz, dst, hints);
    ROAR_COPY_FIELD(src, sz, dst, language);
    ROAR_COPY_FIELD(src, sz, dst, canceller);
    ROAR_COPY_FIELD(src, sz, dst, job);
    return true;
}

#undef ROAR_COPY_FIELD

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

std::string lower_ascii(const char *s) {
    std::string out;
    if (!s) return out;
    for (; *s; ++s) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*s))));
    return out;
}

bool is_gpu_type(const transcribe_device_info &info) noexcept {
    return info.device_type == TRANSCRIBE_DEVICE_TYPE_GPU ||
           info.device_type == TRANSCRIBE_DEVICE_TYPE_IGPU;
}

bool is_hexagon_device(const transcribe_device_info &info) {
    const std::string nm = lower_ascii(info.name);
    const std::string ds = lower_ascii(info.description);
    const std::string kd = lower_ascii(info.kind);
    return nm.rfind("htp", 0) == 0 || ds.find("hexagon") != std::string::npos || kd == "hexagon";
}

bool is_vulkan_device(const transcribe_device_info &info) {
    if (!is_gpu_type(info) || is_hexagon_device(info)) return false;
    const std::string kd = lower_ascii(info.kind);
    const std::string nm = lower_ascii(info.name);
    return kd == "vulkan" || nm.rfind("vulkan", 0) == 0;
}

bool is_opencl_device(const transcribe_device_info &info) {
    if (!is_gpu_type(info) || is_hexagon_device(info) || is_vulkan_device(info)) return false;
    const std::string kd = lower_ascii(info.kind);
    const std::string nm = lower_ascii(info.name);
    const std::string ds = lower_ascii(info.description);
    return kd == "opencl" || nm.find("opencl") != std::string::npos || ds.find("opencl") != std::string::npos;
}

roar_backend classify_gpu_backend(const transcribe_device_info &info) {
    if (is_vulkan_device(info)) return ROAR_BACKEND_VULKAN;
    if (is_opencl_device(info)) return ROAR_BACKEND_OPENCL;
    return ROAR_BACKEND_GPU;
}

struct FoundDevice {
    transcribe_device_t handle = nullptr;
    roar_backend kind = ROAR_BACKEND_CPU;
};

FoundDevice find_device(roar_backend want) {
    for (int i = 0; i < transcribe_device_count(); ++i) {
        transcribe_device_t device = transcribe_device_get(i);
        transcribe_device_info info;
        transcribe_device_info_init(&info);
        if (!device || transcribe_device_get_info(device, &info) != TRANSCRIBE_OK) continue;
        if (want == ROAR_BACKEND_HEXAGON) {
            if (is_hexagon_device(info)) return {device, ROAR_BACKEND_HEXAGON};
        } else if (want == ROAR_BACKEND_VULKAN) {
            if (is_vulkan_device(info)) return {device, ROAR_BACKEND_VULKAN};
        } else if (want == ROAR_BACKEND_OPENCL) {
            if (is_opencl_device(info)) return {device, ROAR_BACKEND_OPENCL};
        } else if (want == ROAR_BACKEND_GPU) {
            if (is_gpu_type(info) && !is_hexagon_device(info)) return {device, classify_gpu_backend(info)};
        }
    }
    return {};
}

double elapsed_ms(std::chrono::steady_clock::time_point start) noexcept {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now() - start).count();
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

roar_status map_run_status(transcribe_status st) noexcept {
    switch (st) {
        case TRANSCRIBE_OK: return ROAR_OK;
        case TRANSCRIBE_ERR_OOM: return ROAR_ERR_OOM;
        case TRANSCRIBE_ERR_BACKEND: return ROAR_ERR_BACKEND;
        case TRANSCRIBE_ERR_ABORTED: return ROAR_ERR_CANCELLED;
        case TRANSCRIBE_ERR_INVALID_ARG:
        case TRANSCRIBE_ERR_BAD_STRUCT_SIZE:
            return ROAR_ERR_INVALID_ARG;
        default:
            return ROAR_ERR_FAILED;
    }
}

std::vector<std::string> split_hints(const std::string &hints) {
    std::vector<std::string> terms;
    for (size_t at = 0; at < hints.size();) {
        size_t end = hints.find(", ", at);
        if (end == std::string::npos) end = hints.size();
        if (end > at) terms.push_back(hints.substr(at, end - at));
        if (end == hints.size()) break;
        at = end + 2;
    }
    return terms;
}

// Terminates a Whisper prompt with sentence-ending punctuation so Whisper Small does not treat a bare comma-separated
// identifier list in <|startofprev|> as an unfinished list and emit leading commas or prompt-token loops.
std::string format_whisper_prompt(const std::string &hints) {
    size_t end = hints.size();
    while (end > 0 && std::isspace(static_cast<unsigned char>(hints[end - 1]))) --end;
    if (end == 0) return {};
    std::string out = hints.substr(0, end);
    const char last = out.back();
    if (last != '.' && last != '!' && last != '?') {
        out.push_back('.');
    }
    return out;
}

transcribe_status run_once(const roar_engine *eng, const float *samples, size_t count,
                           const std::string &hints, const std::string &language, size_t &hint_count) {
    transcribe_run_params params;
    transcribe_run_params_init(&params);
    params.timestamps = TRANSCRIBE_TIMESTAMPS_NONE;
    params.language = !language.empty() ? language.c_str() : nullptr;

    std::vector<std::string> terms;
    std::vector<const char *> term_ptrs;
    std::string prompt;
    if (eng->use_vocab) {
        // Cohere Transcribe 2: vocabulary terms go to the decoder phrase boost (no context-text prompt).
        terms = split_hints(hints);
        term_ptrs.reserve(terms.size());
        for (const std::string &t : terms) term_ptrs.push_back(t.c_str());
        if (!term_ptrs.empty()) {
            params.vocabulary = term_ptrs.data();
            params.n_vocabulary = static_cast<int32_t>(term_ptrs.size());
        }
        hint_count = term_ptrs.size();
    } else {
        // Whisper's context slot: names and words the person is likely to say. Over the budget transcribe.cpp keeps
        // its end, so hints put what matters most last.
        prompt = format_whisper_prompt(hints);
        params.prompt = !prompt.empty() ? prompt.c_str() : nullptr;
        hint_count = prompt.size();
    }
    return transcribe_run(eng->session, samples, static_cast<int>(count), &params);
}

struct AbortCtx {
    roar_canceller *canceller;
    int64_t job;
};

bool abort_callback(void *user) {
    const auto *ctx = static_cast<const AbortCtx *>(user);
    return ctx->canceller->is_cancelled(ctx->job);
}

// Takes the callback off the session however the run ends: its context lives on the caller's stack.
struct AbortCallbackGuard {
    transcribe_session *session;
    ~AbortCallbackGuard() noexcept {
        try {
            transcribe_set_abort_callback(session, nullptr, nullptr);
        } catch (...) {
        }
    }
};

struct PiecesGuard {
    roar_pieces *ptr = nullptr;
    ~PiecesGuard() noexcept { roar_pieces_free(ptr); }
};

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

bool valid_backend(int32_t b) noexcept {
    return b == ROAR_BACKEND_CPU ||
           b == ROAR_BACKEND_GPU ||
           b == ROAR_BACKEND_HEXAGON ||
           b == ROAR_BACKEND_OPENCL ||
           b == ROAR_BACKEND_VULKAN ||
           b == ROAR_BACKEND_AUTO;
}

bool valid_decoder_backend(int32_t b) noexcept {
    return b == ROAR_BACKEND_CPU ||
           b == ROAR_BACKEND_GPU ||
           b == ROAR_BACKEND_OPENCL ||
           b == ROAR_BACKEND_VULKAN ||
           b == ROAR_BACKEND_AUTO;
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

roar_status engine_transcribe(roar_engine *engine, const float *samples, size_t count,
                              const roar_run_params *params, roar_result **out) noexcept {
    if (out) *out = nullptr;
    if (!engine || !engine->session || !samples || count == 0 || count > static_cast<size_t>(INT_MAX) || !out) {
        return ROAR_ERR_INVALID_ARG;
    }
    roar_run_params rp{};
    if (!unpack_run_params(params, rp)) {
        return ROAR_ERR_INVALID_ARG;
    }

    try {
        std::string hint_str = rp.hints ? rp.hints : "";
        std::string lang = rp.language ? rp.language : "";
        roar_canceller *canceller = rp.canceller;
        const int64_t job = rp.job;

        const auto t0 = std::chrono::steady_clock::now();

        if (canceller && canceller->is_cancelled(job)) {
            const size_t hint_count = engine->use_vocab ? split_hints(hint_str).size() : hint_str.size();
            log_warn("transcribe_run: %s (%d), %d samples, hints %zu",
                     transcribe_status_string(TRANSCRIBE_ERR_ABORTED),
                     static_cast<int>(TRANSCRIBE_ERR_ABORTED),
                     static_cast<int>(count), hint_count);
            auto res = std::make_unique<roar_result>();
            res->detail = transcribe_status_string(TRANSCRIBE_ERR_ABORTED);
            res->timings.total_ms = elapsed_ms(t0);
            *out = res.release();
            return ROAR_ERR_CANCELLED;
        }

        AbortCtx abort_ctx{canceller, job};
        const AbortCallbackGuard abort_guard{engine->session};
        if (canceller && job != 0) {
            transcribe_set_abort_callback(engine->session, abort_callback, &abort_ctx);
        } else {
            transcribe_set_abort_callback(engine->session, nullptr, nullptr);
        }

        size_t hint_count = 0;
        transcribe_status status = run_once(engine, samples, count, hint_str, lang, hint_count);
        // Hints the model refuses, or a carried language it doesn't have, shouldn't cost the words: run again without
        // them. Either can be reported first, so each is dropped at most once, in whichever order they come.
        while (!(canceller && canceller->is_cancelled(job))) {
            if (status == TRANSCRIBE_ERR_INVALID_ARG && !hint_str.empty()) {
                hint_str.clear();
            } else if (status == TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE && !lang.empty()) {
                lang.clear();
            } else {
                break;
            }
            status = run_once(engine, samples, count, hint_str, lang, hint_count);
        }

        const double total_ms = elapsed_ms(t0);
        transcribe_timings tm;
        transcribe_timings_init(&tm);
        transcribe_get_timings(engine->session, &tm);
        const char *dl = transcribe_detected_language(engine->session);

        if (status != TRANSCRIBE_OK) {
            log_warn("transcribe_run: %s (%d), %d samples, hints %zu",
                     transcribe_status_string(status), static_cast<int>(status),
                     static_cast<int>(count), hint_count);
        } else {
            log_info("transcribe: audio=%.2fs mel_ms=%.1f enc_ms=%.1f dec_ms=%.1f total_ms=%.1f %s=%zu",
                     static_cast<double>(count) / static_cast<double>(ROAR_SAMPLE_RATE),
                     tm.mel_ms, tm.encode_ms, tm.decode_ms, total_ms,
                     engine->use_vocab ? "vocab_terms" : "prompt_bytes", hint_count);
        }

        auto res = std::make_unique<roar_result>();
        res->detail = transcribe_status_string(status);
        res->timings = {tm.mel_ms, tm.encode_ms, tm.decode_ms, total_ms};
        // The engine reports a language only when it detected one; otherwise it used the caller's, unless refused above.
        res->language = dl && dl[0] ? dl : lang;

        // A decode cut at its token budget or stopped repeating itself still holds what it heard.
        if (status != TRANSCRIBE_OK &&
            status != TRANSCRIBE_ERR_OUTPUT_TRUNCATED &&
            status != TRANSCRIBE_ERR_OUTPUT_REPETITION) {
            *out = res.release();
            return map_run_status(status);
        }

        const char *text = transcribe_full_text(engine->session);
        if (!text) {
            log_warn("transcribe_run: no text");
            *out = res.release();
            return ROAR_ERR_FAILED;
        }
        res->text = text;
        res->has_text = true;
        *out = res.release();
        return ROAR_OK;
    } catch (const std::bad_alloc &) {
        return ROAR_ERR_OOM;
    } catch (...) {
        return ROAR_ERR_FAILED;
    }
}

roar_status engine_transcribe_long(roar_engine *engine, const float *samples, size_t count,
                                   int32_t strict, const roar_run_params *params,
                                   roar_result **out) noexcept {
    if (out) *out = nullptr;
    if (!engine || !engine->session || !samples || count == 0 || !out) {
        return ROAR_ERR_INVALID_ARG;
    }
    roar_run_params in_rp{};
    if (!unpack_run_params(params, in_rp)) {
        return ROAR_ERR_INVALID_ARG;
    }

    try {
        const char *hints = in_rp.hints;
        std::string carried_lang = in_rp.language ? in_rp.language : "";
        roar_canceller *canceller = in_rp.canceller;
        const int64_t job = in_rp.job;

        const auto t0 = std::chrono::steady_clock::now();

        if (canceller && canceller->is_cancelled(job)) {
            auto res = std::make_unique<roar_result>();
            res->detail = transcribe_status_string(TRANSCRIBE_ERR_ABORTED);
            res->timings.total_ms = elapsed_ms(t0);
            *out = res.release();
            return ROAR_ERR_CANCELLED;
        }

        PiecesGuard pieces;
        const roar_status split_st = roar_split(samples, count, strict, &pieces.ptr);
        if (split_st != ROAR_OK) return split_st;

        const int32_t n = roar_pieces_count(pieces.ptr);
        roar_timings sum_tm{0.0, 0.0, 0.0, 0.0};
        std::string merged;
        std::string first_lang;
        const char *last_detail = transcribe_status_string(TRANSCRIBE_OK);

        for (int32_t i = 0; i < n; ++i) {
            if (canceller && canceller->is_cancelled(job)) {
                auto res = std::make_unique<roar_result>();
                res->detail = transcribe_status_string(TRANSCRIBE_ERR_ABORTED);
                res->language = first_lang;
                res->timings = {sum_tm.mel_ms, sum_tm.encode_ms, sum_tm.decode_ms, elapsed_ms(t0)};
                *out = res.release();
                return ROAR_ERR_CANCELLED;
            }

            roar_piece p{};
            const float *pcm = nullptr;
            size_t pcm_count = 0;
            const roar_status gst = roar_pieces_get(pieces.ptr, i, &p, &pcm, &pcm_count);
            if (gst != ROAR_OK) return gst;

            roar_run_params rp;
            roar_run_params_init(&rp);
            rp.hints = hints;
            rp.language = carried_lang.empty() ? nullptr : carried_lang.c_str();
            rp.canceller = canceller;
            rp.job = job;

            roar_result *piece_res = nullptr;
            const roar_status pst = engine_transcribe(engine, pcm, pcm_count, &rp, &piece_res);
            std::unique_ptr<roar_result> piece_guard(piece_res);

            if (piece_guard) {
                sum_tm.mel_ms += piece_guard->timings.mel_ms;
                sum_tm.encode_ms += piece_guard->timings.encode_ms;
                sum_tm.decode_ms += piece_guard->timings.decode_ms;
                if (piece_guard->detail) last_detail = piece_guard->detail;
                if (!piece_guard->language.empty() && first_lang.empty()) {
                    first_lang = piece_guard->language;
                    carried_lang = piece_guard->language;
                }
            }

            if (pst != ROAR_OK) {
                auto res = std::make_unique<roar_result>();
                res->detail = last_detail;
                res->language = first_lang;
                res->timings = {sum_tm.mel_ms, sum_tm.encode_ms, sum_tm.decode_ms, elapsed_ms(t0)};
                *out = res.release();
                return pst;
            }

            const char *pt = piece_guard->has_text ? piece_guard->text.c_str() : "";
            if (i == 0) {
                merged = pt;
            } else {
                char *joined = roar_merge_texts(merged.c_str(), pt, p.has_overlap, hints);
                if (!joined) return ROAR_ERR_OOM;
                merged.assign(joined);
                roar_string_free(joined);
            }
        }

        auto res = std::make_unique<roar_result>();
        res->has_text = true;
        res->text = std::move(merged);
        res->language = std::move(first_lang);
        res->detail = last_detail;
        res->timings = {sum_tm.mel_ms, sum_tm.encode_ms, sum_tm.decode_ms, elapsed_ms(t0)};
        *out = res.release();
        return ROAR_OK;
    } catch (const std::bad_alloc &) {
        return ROAR_ERR_OOM;
    } catch (...) {
        return ROAR_ERR_FAILED;
    }
}

}  // namespace roar
