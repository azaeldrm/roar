#ifndef ROAR_AUDIO_WAV_H
#define ROAR_AUDIO_WAV_H

#include <cstddef>
#include <cstdint>
#include <string>

namespace roar {

struct WavInfo {
  size_t data_offset = 0;
  size_t sample_count = 0;
  int32_t bits = 0;
};

/* Clamps to [-1, 1] and truncates toward zero (NaN -> 0), matching Kotlin's float-to-short conversion. */
inline int16_t float_to_pcm16(float x) noexcept {
  if (!(x == x)) return 0;
  if (x < -1.0f) x = -1.0f;
  else if (x > 1.0f) x = 1.0f;
  int32_t v = static_cast<int32_t>(x * 32767.0f);
  if (v < -32768) v = -32768;
  else if (v > 32767) v = 32767;
  return static_cast<int16_t>(v);
}

bool parse_wav(const uint8_t *bytes, size_t size, WavInfo &info, std::string &error);
bool read_wav_samples(const uint8_t *bytes, const WavInfo &info, float *out, size_t capacity) noexcept;
size_t wav_size_pcm16(size_t count) noexcept;
bool write_wav_pcm16(const float *samples, size_t count, uint8_t *out, size_t capacity) noexcept;

} // namespace roar

#endif
