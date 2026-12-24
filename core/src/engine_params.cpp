// Reads caller-sized roar.h parameter structs into full ones and checks backend values.
#include "engine_internal.h"

#include <cstddef>
#include <cstring>
#include <type_traits>

namespace roar {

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
}  // namespace roar
