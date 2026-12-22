#include "roar.h"

#include "audio/chunker.h"
#include "audio/merge.h"
#include "audio/wav.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>

struct roar_chunker {
  roar::Chunker impl;
  explicit roar_chunker(const roar_chunker_params &p) noexcept : impl(p) {}
};

struct roar_pieces {
  roar::SplitPieces impl;
  explicit roar_pieces(roar::SplitPieces &&p) noexcept : impl(std::move(p)) {}
};

namespace {

void copy_error(const std::string &msg, char *error, size_t error_size) noexcept {
  if (!error || error_size == 0) return;
  size_t n = std::min(msg.size(), error_size - 1);
  if (n > 0) std::memcpy(error, msg.data(), n);
  error[n] = '\0';
}

char *dup_string(const std::string &s) noexcept {
  char *out = static_cast<char *>(std::malloc(s.size() + 1));
  if (!out) return nullptr;
  if (!s.empty()) std::memcpy(out, s.data(), s.size());
  out[s.size()] = '\0';
  return out;
}

template <typename T>
roar_status write_sized_struct(const T &src, T *out) noexcept {
  if (!out || out->struct_size < sizeof(size_t)) return ROAR_ERR_INVALID_ARG;
  T tmp = src;
  size_t n = std::min(out->struct_size, sizeof(T));
  tmp.struct_size = n;
  std::memcpy(out, &tmp, n);
  return ROAR_OK;
}

} // namespace

extern "C" {

ROAR_API int32_t roar_abi_version(void) {
  return ROAR_ABI_VERSION;
}

ROAR_API const char *roar_status_name(roar_status status) {
  switch (status) {
    case ROAR_OK: return "ok";
    case ROAR_ERR_INVALID_ARG: return "invalid_arg";
    case ROAR_ERR_OOM: return "oom";
    case ROAR_ERR_LOAD: return "load";
    case ROAR_ERR_BACKEND: return "backend";
    case ROAR_ERR_CANCELLED: return "cancelled";
    case ROAR_ERR_FAILED: return "failed";
    case ROAR_ERR_FORMAT: return "format";
  }
  return "unknown";
}

ROAR_API void roar_string_free(char *s) {
  std::free(s);
}

/* ---- WAV ---- */

ROAR_API int64_t roar_wav_samples(const uint8_t *bytes, size_t size, char *error, size_t error_size) {
  if (error && error_size > 0) error[0] = '\0';
  try {
    roar::WavInfo info;
    std::string err;
    if (!roar::parse_wav(bytes, size, info, err)) {
      copy_error(err, error, error_size);
      return -1;
    }
    return static_cast<int64_t>(info.sample_count);
  } catch (...) {
    return -1;
  }
}

ROAR_API roar_status roar_wav_read(const uint8_t *bytes, size_t size, float *out, size_t capacity,
                                   char *error, size_t error_size) {
  if (error && error_size > 0) error[0] = '\0';
  if (!bytes || !out) return ROAR_ERR_INVALID_ARG;
  try {
    roar::WavInfo info;
    std::string err;
    if (!roar::parse_wav(bytes, size, info, err)) {
      copy_error(err, error, error_size);
      return ROAR_ERR_FORMAT;
    }
    if (capacity < info.sample_count) return ROAR_ERR_INVALID_ARG;
    if (!roar::read_wav_samples(bytes, info, out, capacity)) return ROAR_ERR_INVALID_ARG;
    return ROAR_OK;
  } catch (const std::bad_alloc &) {
    return ROAR_ERR_OOM;
  } catch (...) {
    return ROAR_ERR_FAILED;
  }
}

ROAR_API size_t roar_wav_size_pcm16(size_t count) {
  return roar::wav_size_pcm16(count);
}

ROAR_API roar_status roar_wav_write_pcm16(const float *samples, size_t count, uint8_t *out, size_t capacity) {
  if (!out || (count > 0 && !samples)) return ROAR_ERR_INVALID_ARG;
  if (!roar::write_wav_pcm16(samples, count, out, capacity)) return ROAR_ERR_INVALID_ARG;
  return ROAR_OK;
}

/* ---- Live chunking ---- */

ROAR_API void roar_chunker_params_init(roar_chunker_params *params) {
  if (!params) return;
  *params = roar::Chunker::default_params();
}

ROAR_API roar_chunker *roar_chunker_create(const roar_chunker_params *params) {
  try {
    roar_chunker_params full = roar::Chunker::default_params();
    if (params) {
      if (params->struct_size < sizeof(size_t)) return nullptr;
      size_t n = std::min(params->struct_size, sizeof(full));
      std::memcpy(&full, params, n);
      full.struct_size = sizeof(full);
    }
    if (!roar::Chunker::valid_params(full)) return nullptr;
    return new (std::nothrow) roar_chunker(full);
  } catch (...) {
    return nullptr;
  }
}

ROAR_API void roar_chunker_free(roar_chunker *chunker) {
  delete chunker;
}

ROAR_API int32_t roar_chunker_feed(roar_chunker *chunker, const int16_t *pcm, int32_t offset, int32_t count,
                                   double rms, roar_piece *piece) {
  if (!chunker || !pcm || !piece) return 0;
  if (offset < 0 || count <= 0 || offset > INT32_MAX - count) return 0;
  return chunker->impl.feed(pcm, offset, count, rms, *piece) ? 1 : 0;
}

ROAR_API void roar_block_init(roar_block *block) {
  if (!block) return;
  std::memset(block, 0, sizeof(*block));
  block->struct_size = sizeof(*block);
}

ROAR_API roar_status roar_chunker_capture(roar_chunker *chunker, const int16_t *pcm, int32_t offset, int32_t count,
                                          roar_block *out) {
  if (!chunker || !out || out->struct_size < sizeof(size_t)) return ROAR_ERR_INVALID_ARG;
  if (offset < 0 || count < 0 || offset > INT32_MAX - count) return ROAR_ERR_INVALID_ARG;
  if (count > 0 && !pcm) return ROAR_ERR_INVALID_ARG;
  roar_block tmp{};
  tmp.struct_size = sizeof(tmp);
  chunker->impl.capture(pcm, offset, count, tmp);
  return write_sized_struct(tmp, out);
}

ROAR_API void roar_finish_init(roar_finish *finish) {
  if (!finish) return;
  std::memset(finish, 0, sizeof(*finish));
  finish->struct_size = sizeof(*finish);
}

ROAR_API roar_status roar_chunker_finish(roar_chunker *chunker, const int16_t *pcm, int32_t strict,
                                         roar_finish *out) {
  if (!chunker || !out || out->struct_size < sizeof(size_t)) return ROAR_ERR_INVALID_ARG;
  if (!pcm && chunker->impl.total_samples() > 0) return ROAR_ERR_INVALID_ARG;
  roar_finish tmp{};
  tmp.struct_size = sizeof(tmp);
  chunker->impl.finish(strict != 0, tmp);
  return write_sized_struct(tmp, out);
}

ROAR_API int32_t roar_chunker_speech_span(const roar_chunker *chunker, int32_t strict, int32_t *start, int32_t *end) {
  if (!chunker || !start || !end) return 0;
  return chunker->impl.speech_span(strict != 0, *start, *end) ? 1 : 0;
}

ROAR_API char *roar_chunker_describe(const roar_chunker *chunker) {
  if (!chunker) return nullptr;
  try {
    return dup_string(chunker->impl.describe());
  } catch (...) {
    return nullptr;
  }
}

ROAR_API size_t roar_piece_samples(int32_t start, int32_t end) {
  return roar::piece_samples(start, end);
}

ROAR_API roar_status roar_pcm16_to_float(const int16_t *pcm, int32_t start, int32_t end, float *out,
                                         size_t capacity) {
  if (!roar::pcm16_to_float(pcm, start, end, out, capacity)) return ROAR_ERR_INVALID_ARG;
  return ROAR_OK;
}

/* ---- Splitting a finished recording ---- */

ROAR_API roar_status roar_split(const float *samples, size_t count, int32_t strict, roar_pieces **out) {
  if (!out) return ROAR_ERR_INVALID_ARG;
  *out = nullptr;
  if (count > 0 && !samples) return ROAR_ERR_INVALID_ARG;
  if (count > static_cast<size_t>(INT32_MAX)) return ROAR_ERR_INVALID_ARG;
  try {
    roar::SplitPieces split = roar::split_offline(samples, count, strict != 0);
    roar_pieces *res = new (std::nothrow) roar_pieces(std::move(split));
    if (!res) return ROAR_ERR_OOM;
    *out = res;
    return ROAR_OK;
  } catch (const std::bad_alloc &) {
    return ROAR_ERR_OOM;
  } catch (...) {
    return ROAR_ERR_FAILED;
  }
}

ROAR_API int32_t roar_pieces_count(const roar_pieces *pieces) {
  if (!pieces) return 0;
  return static_cast<int32_t>(pieces->impl.size());
}

ROAR_API roar_status roar_pieces_get(const roar_pieces *pieces, int32_t index, roar_piece *piece, const float **pcm,
                                     size_t *count) {
  if (!pieces || index < 0 || static_cast<size_t>(index) >= pieces->impl.size()) {
    return ROAR_ERR_INVALID_ARG;
  }
  const auto &item = pieces->impl.at(static_cast<size_t>(index));
  if (piece) *piece = item.piece;
  if (pcm) *pcm = item.pcm;
  if (count) *count = item.count;
  return ROAR_OK;
}

ROAR_API void roar_pieces_free(roar_pieces *pieces) {
  delete pieces;
}

ROAR_API char *roar_merge_texts(const char *prev, const char *next, int32_t has_overlap, const char *hints) {
  if (!prev || !next) return nullptr;
  try {
    std::string_view h = hints ? std::string_view(hints) : std::string_view{};
    return dup_string(roar::merge_chunk_texts(prev, next, has_overlap != 0, h));
  } catch (...) {
    return nullptr;
  }
}

ROAR_API int32_t roar_threads_for(const int64_t *max_freqs, int32_t count, int32_t cores) {
  if (count < 0) count = 0;
  return roar::threads_for(max_freqs, count, cores);
}

} // extern "C"
