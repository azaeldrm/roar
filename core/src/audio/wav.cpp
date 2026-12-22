#include "audio/wav.h"

#include "roar.h"

#include <cstring>

namespace roar {

namespace {

inline uint16_t read_u16_le(const uint8_t *p) noexcept {
  return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

inline int16_t read_i16_le(const uint8_t *p) noexcept {
  return static_cast<int16_t>(read_u16_le(p));
}

inline uint32_t read_u32_le(const uint8_t *p) noexcept {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline int32_t read_i32_le(const uint8_t *p) noexcept {
  return static_cast<int32_t>(read_u32_le(p));
}

inline void write_u16_le(uint8_t *p, uint16_t v) noexcept {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline void write_u32_le(uint8_t *p, uint32_t v) noexcept {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline bool tag_eq(const uint8_t *p, const char (&lit)[5]) noexcept {
  return std::memcmp(p, lit, 4) == 0;
}

std::string format_tag(const uint8_t *p) {
  std::string out;
  out.reserve(4);
  for (int i = 0; i < 4; ++i) {
    if (p[i] < 0x80) {
      out.push_back(static_cast<char>(p[i]));
    } else {
      out.append("\xEF\xBF\xBD"); // U+FFFD, matching Java Charsets.US_ASCII decoding
    }
  }
  return out;
}

} // namespace

bool parse_wav(const uint8_t *bytes, size_t size, WavInfo &info, std::string &error) {
  if (!bytes || size < 12 || !tag_eq(bytes, "RIFF") || !tag_eq(bytes + 8, "WAVE")) {
    error = "Not a WAV file";
    return false;
  }

  size_t at = 12;
  int32_t format = -1;
  int32_t channels = 0;
  int32_t rate = 0;
  int32_t bits = 0;

  while (at <= size && size - at >= 8) {
    const uint8_t *id = bytes + at;
    uint32_t chunk_size = read_u32_le(bytes + at + 4);
    size_t body = at + 8;
    size_t available = size - body;
    if (static_cast<uint64_t>(chunk_size) > static_cast<uint64_t>(available)) {
      error = "Truncated WAV chunk '" + format_tag(id) + "' (" +
              std::to_string(chunk_size) + " bytes, " +
              std::to_string(available) + " available)";
      return false;
    }

    if (tag_eq(id, "fmt ")) {
      if (chunk_size < 16u) {
        error = "WAV fmt chunk too short (" + std::to_string(chunk_size) + " bytes)";
        return false;
      }
      format = static_cast<int32_t>(read_u16_le(bytes + body));
      channels = static_cast<int32_t>(read_i16_le(bytes + body + 2));
      rate = read_i32_le(bytes + body + 4);
      bits = static_cast<int32_t>(read_i16_le(bytes + body + 14));
      // WAVE_FORMAT_EXTENSIBLE: real format is the subformat GUID's first two bytes.
      if (format == 0xFFFE && chunk_size >= 26u) {
        format = static_cast<int32_t>(read_u16_le(bytes + body + 24));
      }
    } else if (tag_eq(id, "data")) {
      if (!((format == 1 && bits == 16) || (format == 3 && bits == 32))) {
        error = "WAV must be 16-bit PCM or 32-bit float, not format " +
                std::to_string(format) + "/" + std::to_string(bits) + "-bit";
        return false;
      }
      if (!(channels == 1 && rate == ROAR_SAMPLE_RATE)) {
        error = "WAV must be 16 kHz mono, not " + std::to_string(rate) +
                " Hz with " + std::to_string(channels) + " channels";
        return false;
      }
      info.data_offset = body;
      info.bits = bits;
      info.sample_count = static_cast<size_t>(chunk_size) / static_cast<size_t>(bits / 8);
      return true;
    }

    uint64_t padded = static_cast<uint64_t>(chunk_size) + (chunk_size & 1u);
    if (padded > static_cast<uint64_t>(available)) break;
    at = body + static_cast<size_t>(padded);
  }

  error = "WAV has no audio";
  return false;
}

bool read_wav_samples(const uint8_t *bytes, const WavInfo &info, float *out, size_t capacity) noexcept {
  if (info.sample_count > capacity) return false;
  if (info.sample_count == 0) return true;
  if (!bytes || !out) return false;

  const uint8_t *src = bytes + info.data_offset;
  if (info.bits == 16) {
    for (size_t i = 0; i < info.sample_count; ++i) {
      int16_t s = read_i16_le(src + i * 2);
      out[i] = static_cast<float>(s) / 32768.0f;
    }
    return true;
  }
  if (info.bits == 32) {
    for (size_t i = 0; i < info.sample_count; ++i) {
      uint32_t bits = read_u32_le(src + i * 4);
      float f;
      std::memcpy(&f, &bits, sizeof(f));
      out[i] = f;
    }
    return true;
  }
  return false;
}

size_t wav_size_pcm16(size_t count) noexcept {
  constexpr uint64_t kMaxSamples = (0xFFFFFFFFULL - 44ULL) / 2ULL;
  if (static_cast<uint64_t>(count) > kMaxSamples) return 0;
  return 44u + count * 2u;
}

bool write_wav_pcm16(const float *samples, size_t count, uint8_t *out, size_t capacity) noexcept {
  size_t total = wav_size_pcm16(count);
  if (total == 0 || !out || capacity < total) return false;
  if (count > 0 && !samples) return false;

  uint32_t data_bytes = static_cast<uint32_t>(count * 2u);
  std::memcpy(out + 0, "RIFF", 4);
  write_u32_le(out + 4, 36u + data_bytes);
  std::memcpy(out + 8, "WAVE", 4);
  std::memcpy(out + 12, "fmt ", 4);
  write_u32_le(out + 16, 16u);
  write_u16_le(out + 20, 1u); // PCM
  write_u16_le(out + 22, 1u); // mono
  write_u32_le(out + 24, static_cast<uint32_t>(ROAR_SAMPLE_RATE));
  write_u32_le(out + 28, static_cast<uint32_t>(ROAR_SAMPLE_RATE * 2));
  write_u16_le(out + 32, 2u);
  write_u16_le(out + 34, 16u);
  std::memcpy(out + 36, "data", 4);
  write_u32_le(out + 40, data_bytes);

  uint8_t *dst = out + 44;
  for (size_t i = 0; i < count; ++i) {
    int16_t s = float_to_pcm16(samples[i]);
    write_u16_le(dst + i * 2, static_cast<uint16_t>(s));
  }
  return true;
}

} // namespace roar
