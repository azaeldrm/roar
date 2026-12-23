#include "engine.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <new>

namespace {

constexpr size_t kEngineParamsV010Size = offsetof(roar_engine_params, pipeline_cache_dir);

}  // namespace

extern "C" {

ROAR_API roar_canceller *roar_canceller_create(void) {
    return new (std::nothrow) roar_canceller{};
}

ROAR_API void roar_cancel(roar_canceller *canceller, int64_t job) {
    if (canceller) canceller->cancel(job);
}

ROAR_API void roar_canceller_free(roar_canceller *canceller) {
    delete canceller;
}

ROAR_API void roar_engine_params_init_sized(roar_engine_params *params, size_t struct_size) {
    if (!params || struct_size == 0) return;
    std::memset(params, 0, struct_size);
    if (struct_size < sizeof(size_t)) return;
    roar_engine_params defaults{};
    defaults.struct_size = struct_size;
    defaults.backend = ROAR_BACKEND_CPU;
    defaults.threads = 4;
    defaults.decoder_backend = ROAR_BACKEND_CPU;
    auto copy_field = [&](size_t off, size_t sz) {
        if (struct_size >= off + sz) {
            std::memcpy(reinterpret_cast<char *>(params) + off,
                        reinterpret_cast<const char *>(&defaults) + off, sz);
        }
    };
    copy_field(offsetof(roar_engine_params, struct_size), sizeof(defaults.struct_size));
    copy_field(offsetof(roar_engine_params, backend), sizeof(defaults.backend));
    copy_field(offsetof(roar_engine_params, threads), sizeof(defaults.threads));
    copy_field(offsetof(roar_engine_params, decoder_backend), sizeof(defaults.decoder_backend));
}

ROAR_API void (roar_engine_params_init)(roar_engine_params *params) {
    roar_engine_params_init_sized(params, kEngineParamsV010Size);
}

ROAR_API roar_status roar_engine_load(const roar_engine_params *params, roar_engine **out, const char **detail) {
    return roar::engine_load(params, out, detail);
}

ROAR_API void roar_engine_free(roar_engine *engine) {
    roar::engine_free(engine);
}

ROAR_API roar_backend roar_engine_backend(const roar_engine *engine) {
    return engine ? engine->backend : ROAR_BACKEND_CPU;
}

ROAR_API roar_backend roar_engine_decoder_backend(const roar_engine *engine) {
    return engine ? engine->decoder_backend : ROAR_BACKEND_CPU;
}

ROAR_API void roar_run_params_init(roar_run_params *params) {
    if (!params) return;
    std::memset(params, 0, sizeof(*params));
    params->struct_size = sizeof(*params);
}

ROAR_API roar_status roar_transcribe(roar_engine *engine, const float *samples, size_t count,
                                     const roar_run_params *params, roar_result **out) {
    return roar::engine_transcribe(engine, samples, count, params, out);
}

ROAR_API roar_status roar_transcribe_long(roar_engine *engine, const float *samples, size_t count,
                                          int32_t strict, const roar_run_params *params,
                                          roar_result **out) {
    return roar::engine_transcribe_long(engine, samples, count, strict, params, out);
}

ROAR_API const char *roar_result_text(const roar_result *result) {
    if (!result || !result->has_text) return nullptr;
    return result->text.c_str();
}

ROAR_API const char *roar_result_language(const roar_result *result) {
    if (!result || result->language.empty()) return nullptr;
    return result->language.c_str();
}

ROAR_API const char *roar_result_detail(const roar_result *result) {
    if (!result) return nullptr;
    return result->detail;
}

ROAR_API roar_timings roar_result_timings(const roar_result *result) {
    if (!result) return roar_timings{0.0, 0.0, 0.0, 0.0};
    return result->timings;
}

ROAR_API void roar_result_free(roar_result *result) {
    delete result;
}

}  // extern "C"
