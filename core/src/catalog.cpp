#include "roar.h"

#include <algorithm>
#include <cstddef>
#include <cstring>

namespace {

constexpr size_t kModelInfoV010Size = offsetof(roar_model_info, gpu_backend);

constexpr roar_model_info kModels[] = {
#include "generated/catalog.inc"
};

constexpr int32_t kModelCount = static_cast<int32_t>(sizeof(kModels) / sizeof(kModels[0]));

roar_status write_model_info(const roar_model_info &src, roar_model_info *out) {
  if (!out || out->struct_size < sizeof(size_t)) return ROAR_ERR_INVALID_ARG;
  roar_model_info tmp = src;
  size_t n = std::min(out->struct_size, sizeof(roar_model_info));
  tmp.struct_size = n;
  std::memcpy(out, &tmp, n);
  return ROAR_OK;
}

} // namespace

extern "C" {

ROAR_API void roar_model_info_init_sized(roar_model_info *info, size_t struct_size) {
  if (!info || struct_size == 0) return;
  std::memset(info, 0, struct_size);
  if (struct_size >= sizeof(size_t)) {
    info->struct_size = struct_size;
  }
}

ROAR_API void (roar_model_info_init)(roar_model_info *info) {
  roar_model_info_init_sized(info, kModelInfoV010Size);
}

ROAR_API int32_t roar_model_count(void) {
  return kModelCount;
}

ROAR_API roar_status roar_model_at(int32_t index, roar_model_info *out) {
  if (index < 0 || index >= kModelCount) return ROAR_ERR_INVALID_ARG;
  return write_model_info(kModels[index], out);
}

ROAR_API roar_status roar_model_find(const char *id, roar_model_info *out) {
  if (!id || !out || out->struct_size < sizeof(size_t)) return ROAR_ERR_INVALID_ARG;
  for (int32_t i = 0; i < kModelCount; ++i) {
    if (std::strcmp(kModels[i].id, id) == 0) {
      return write_model_info(kModels[i], out);
    }
  }
  return ROAR_ERR_INVALID_ARG;
}

} // extern "C"
