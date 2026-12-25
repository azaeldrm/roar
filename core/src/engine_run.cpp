// Transcribes samples: hints, cancellation, retries, and long recordings piece by piece.
#include "engine_internal.h"

#include <cctype>
#include <chrono>
#include <climits>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "log.h"

namespace roar {
namespace {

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
        // Cohere Transcribe 2 and Parakeet: vocabulary terms go to the decoder phrase boost (no context-text prompt).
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

}  // namespace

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
