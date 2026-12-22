#include "engine.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "log.h"
#include "transcribe.h"
#include "transcribe/whisper.h"

#ifdef ROAR_HAS_HEXAGON
extern "C" void roar_hexagon_set_dsp_lib_dir(const char *dir);
#endif

namespace roar {
namespace {

std::string lower_ascii(const char *s) {
    std::string out;
    if (!s) return out;
    for (; *s; ++s) out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*s))));
    return out;
}

bool is_hexagon_device(const transcribe_device_info &info) {
    const std::string nm = lower_ascii(info.name);
    const std::string ds = lower_ascii(info.description);
    return nm.rfind("htp", 0) == 0 || ds.find("hexagon") != std::string::npos;
}

transcribe_device_t find_gpu_device() {
    for (int i = 0; i < transcribe_device_count(); ++i) {
        transcribe_device_t device = transcribe_device_get(i);
        transcribe_device_info info;
        transcribe_device_info_init(&info);
        if (!device || transcribe_device_get_info(device, &info) != TRANSCRIBE_OK) continue;
        if ((info.device_type == TRANSCRIBE_DEVICE_TYPE_GPU || info.device_type == TRANSCRIBE_DEVICE_TYPE_IGPU) &&
            !is_hexagon_device(info)) {
            return device;
        }
    }
    return nullptr;
}

transcribe_device_t find_hexagon_device() {
    for (int i = 0; i < transcribe_device_count(); ++i) {
        transcribe_device_t device = transcribe_device_get(i);
        transcribe_device_info info;
        transcribe_device_info_init(&info);
        if (!device || transcribe_device_get_info(device, &info) != TRANSCRIBE_OK) continue;
        if (is_hexagon_device(info)) return device;
    }
    return nullptr;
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
    ~AbortCallbackGuard() { transcribe_set_abort_callback(session, nullptr, nullptr); }
};

struct PiecesGuard {
    roar_pieces *ptr = nullptr;
    ~PiecesGuard() { roar_pieces_free(ptr); }
};

// Loads with arguments engine_load has checked. May throw (device names and paths are strings); engine_load catches.
roar_status load_checked(const roar_engine_params &params, roar_engine **out, const char **detail) {
    silence_transcribe_logs();
    const auto t0 = std::chrono::steady_clock::now();

    transcribe_model_load_params load;
    transcribe_model_load_params_init(&load);
    load.backend = TRANSCRIBE_BACKEND_CPU;

    if (params.backend == ROAR_BACKEND_GPU) {
        // Put the model on the first GPU device (e.g. Adreno through ggml's OpenCL backend); with a device handle,
        // AUTO means exactly that device. No GPU device fails so the caller can fall back to CPU explicitly.
        load.device = find_gpu_device();
        if (!load.device) {
            if (detail) *detail = transcribe_status_string(TRANSCRIBE_ERR_BACKEND);
            return ROAR_ERR_BACKEND;
        }
        load.backend = TRANSCRIBE_BACKEND_AUTO;
    } else if (params.backend == ROAR_BACKEND_HEXAGON) {
#ifdef ROAR_HAS_HEXAGON
        roar_hexagon_set_dsp_lib_dir(params.dsp_lib_dir);
#endif
        // Encoder runs on Hexagon HTP; decoder runs on CPU (default) or GPU (OpenCL) when asked.
        load.device = find_hexagon_device();
        if (!load.device) {
            if (detail) *detail = transcribe_status_string(TRANSCRIBE_ERR_BACKEND);
            return ROAR_ERR_BACKEND;
        }
        load.backend = TRANSCRIBE_BACKEND_AUTO;
        if (params.decoder_backend == ROAR_BACKEND_GPU) {
            load.decoder_device = find_gpu_device();
            if (!load.decoder_device) {
                if (detail) *detail = transcribe_status_string(TRANSCRIBE_ERR_BACKEND);
                return ROAR_ERR_BACKEND;
            }
            load.decoder_backend = TRANSCRIBE_BACKEND_AUTO;
        } else {
            load.decoder_backend = TRANSCRIBE_BACKEND_CPU;
            load.decoder_device = nullptr;
        }
    }

    transcribe_session_params options;
    transcribe_session_params_init(&options);
    options.n_threads = std::clamp<int>(params.threads, 1, 8);

    transcribe_model *model = nullptr;
    transcribe_session *session = nullptr;
    transcribe_status status = transcribe_model_load_file(params.model_path, &load, &model);
    bool use_vocab = false;
    if (status == TRANSCRIBE_OK) {
        // Whisper advertises TRANSCRIBE_FEATURE_VOCABULARY too, but its vocabulary slot drops from the end over
        // budget whereas buildHints puts highest-priority terms last for Whisper's prompt slot (which keeps the end).
        const bool is_whisper = transcribe_model_accepts_ext_kind(
            model, TRANSCRIBE_EXT_SLOT_RUN, TRANSCRIBE_EXT_KIND_WHISPER_RUN);
        use_vocab = !is_whisper && transcribe_model_supports(model, TRANSCRIBE_FEATURE_VOCABULARY);
        status = transcribe_session_init(model, &options, &session);
    }

    if (status != TRANSCRIBE_OK) {
        if (session) transcribe_session_free(session);
        if (model) transcribe_model_free(model);
        if (detail) *detail = transcribe_status_string(status);
        log_warn("transcribe_open: %s (%d)", transcribe_status_string(status), static_cast<int>(status));
        return map_load_status(status);
    }

    auto *eng = new (std::nothrow) roar_engine{model, session, use_vocab};
    if (!eng) {
        transcribe_session_free(session);
        transcribe_model_free(model);
        if (detail) *detail = transcribe_status_string(TRANSCRIBE_ERR_OOM);
        return ROAR_ERR_OOM;
    }

    if (detail) *detail = transcribe_status_string(TRANSCRIBE_OK);
    log_info("engine load: load_ms=%.1f vocab=%d", elapsed_ms(t0), use_vocab ? 1 : 0);
    *out = eng;
    return ROAR_OK;
}

}  // namespace

roar_status engine_load(const roar_engine_params *params, roar_engine **out, const char **detail) noexcept {
    if (out) *out = nullptr;
    if (detail) *detail = nullptr;

    if (!params || !out || params->struct_size < sizeof(roar_engine_params)) {
        if (detail) *detail = transcribe_status_string(TRANSCRIBE_ERR_INVALID_ARG);
        return ROAR_ERR_INVALID_ARG;
    }
    if (!params->model_path || !params->model_path[0]) {
        if (detail) *detail = transcribe_status_string(TRANSCRIBE_ERR_INVALID_ARG);
        return ROAR_ERR_INVALID_ARG;
    }
    if (params->backend != ROAR_BACKEND_CPU &&
        params->backend != ROAR_BACKEND_GPU &&
        params->backend != ROAR_BACKEND_HEXAGON) {
        if (detail) *detail = transcribe_status_string(TRANSCRIBE_ERR_INVALID_ARG);
        return ROAR_ERR_INVALID_ARG;
    }
    if (params->decoder_backend != ROAR_BACKEND_CPU && params->decoder_backend != ROAR_BACKEND_GPU) {
        if (detail) *detail = transcribe_status_string(TRANSCRIBE_ERR_INVALID_ARG);
        return ROAR_ERR_INVALID_ARG;
    }

    try {
        return load_checked(*params, out, detail);
    } catch (const std::bad_alloc &) {
        if (detail) *detail = transcribe_status_string(TRANSCRIBE_ERR_OOM);
        return ROAR_ERR_OOM;
    } catch (...) {
        return ROAR_ERR_LOAD;
    }
}

void engine_free(roar_engine *engine) noexcept {
    if (!engine) return;
    if (engine->session) transcribe_session_free(engine->session);
    if (engine->model) transcribe_model_free(engine->model);
    delete engine;
}

roar_status engine_transcribe(roar_engine *engine, const float *samples, size_t count,
                              const roar_run_params *params, roar_result **out) noexcept {
    if (out) *out = nullptr;
    if (!engine || !engine->session || !samples || count == 0 || count > static_cast<size_t>(INT_MAX) || !out) {
        return ROAR_ERR_INVALID_ARG;
    }
    if (params && params->struct_size < sizeof(roar_run_params)) {
        return ROAR_ERR_INVALID_ARG;
    }

    try {
        std::string hint_str = (params && params->hints) ? params->hints : "";
        std::string lang = (params && params->language) ? params->language : "";
        roar_canceller *canceller = params ? params->canceller : nullptr;
        const int64_t job = params ? params->job : 0;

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
        if (dl && dl[0]) res->language = dl;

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
    if (params && params->struct_size < sizeof(roar_run_params)) {
        return ROAR_ERR_INVALID_ARG;
    }

    try {
        const char *hints = params ? params->hints : nullptr;
        std::string carried_lang = (params && params->language) ? params->language : "";
        roar_canceller *canceller = params ? params->canceller : nullptr;
        const int64_t job = params ? params->job : 0;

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
