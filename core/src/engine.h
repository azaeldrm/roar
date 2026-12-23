#ifndef ROAR_ENGINE_H
#define ROAR_ENGINE_H

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

#include "roar.h"

struct transcribe_model;
struct transcribe_session;

struct roar_canceller {
    std::atomic<int64_t> abandoned{0};

    void cancel(int64_t job) noexcept {
        if (job != 0) abandoned.store(job, std::memory_order_release);
    }

    bool is_cancelled(int64_t job) const noexcept {
        return job != 0 && abandoned.load(std::memory_order_acquire) == job;
    }
};

struct roar_engine {
    transcribe_model *model = nullptr;
    transcribe_session *session = nullptr;
    bool use_vocab = false;
    roar_backend backend = ROAR_BACKEND_CPU;
    roar_backend decoder_backend = ROAR_BACKEND_CPU;
};

struct roar_result {
    bool has_text = false;
    std::string text;
    std::string language;
    const char *detail = nullptr;
    roar_timings timings{0.0, 0.0, 0.0, 0.0};
};

namespace roar {

roar_status engine_load(const roar_engine_params *params, roar_engine **out, const char **detail) noexcept;
void engine_free(roar_engine *engine) noexcept;

roar_status engine_transcribe(roar_engine *engine, const float *samples, size_t count,
                              const roar_run_params *params, roar_result **out) noexcept;
roar_status engine_transcribe_long(roar_engine *engine, const float *samples, size_t count,
                                   int32_t strict, const roar_run_params *params,
                                   roar_result **out) noexcept;

}  // namespace roar

#endif
