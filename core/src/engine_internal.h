// Shared by the engine_*.cpp files only; the engine's own interface is engine.h.
#ifndef ROAR_ENGINE_INTERNAL_H
#define ROAR_ENGINE_INTERNAL_H

#include <chrono>

#include "engine.h"
#include "transcribe.h"

namespace roar {

// engine_params.cpp
bool unpack_engine_params(const roar_engine_params *src, roar_engine_params &dst) noexcept;
bool unpack_run_params(const roar_run_params *src, roar_run_params &dst) noexcept;
bool valid_backend(int32_t b) noexcept;
bool valid_decoder_backend(int32_t b) noexcept;

// engine_device.cpp

struct FoundDevice {
    transcribe_device_t handle = nullptr;
    roar_backend kind = ROAR_BACKEND_CPU;
};

// An empty handle when the device is missing.
FoundDevice find_device(roar_backend want);

inline double elapsed_ms(std::chrono::steady_clock::time_point start) noexcept {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now() - start).count();
}
}  // namespace roar

#endif
