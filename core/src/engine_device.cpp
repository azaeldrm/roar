// Finds the transcribe.cpp device for a roar backend.
#include "engine_internal.h"

#include <cctype>
#include <string>

namespace roar {
namespace {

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

roar_backend classify_gpu_backend(const transcribe_device_info &info) {
    if (is_vulkan_device(info)) return ROAR_BACKEND_VULKAN;
    return ROAR_BACKEND_GPU;
}

}  // namespace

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
        } else if (want == ROAR_BACKEND_GPU) {
            if (is_gpu_type(info) && !is_hexagon_device(info)) return {device, classify_gpu_backend(info)};
        }
    }
    return {};
}
}  // namespace roar
