#include "test.h"

#include "audio/wav.h"
#include "roar.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

void push_u16(std::vector<uint8_t> &b, uint16_t v) {
  b.push_back(static_cast<uint8_t>(v & 0xFF));
  b.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
}

void push_u32(std::vector<uint8_t> &b, uint32_t v) {
  b.push_back(static_cast<uint8_t>(v & 0xFF));
  b.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
  b.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
  b.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
}

void push_str(std::vector<uint8_t> &b, const char *s) {
  for (size_t i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>(s[i]));
}

std::vector<uint8_t> make_wav(uint16_t format, uint16_t bits, uint32_t rate, uint16_t channels,
                              const std::vector<uint8_t> &samples) {
  std::vector<uint8_t> b;
  push_str(b, "RIFF");
  push_u32(b, static_cast<uint32_t>(36 + samples.size()));
  push_str(b, "WAVE");
  push_str(b, "fmt ");
  push_u32(b, 16);
  push_u16(b, format);
  push_u16(b, channels);
  push_u32(b, rate);
  push_u32(b, rate * channels * bits / 8);
  push_u16(b, static_cast<uint16_t>(channels * bits / 8));
  push_u16(b, bits);
  push_str(b, "data");
  push_u32(b, static_cast<uint32_t>(samples.size()));
  b.insert(b.end(), samples.begin(), samples.end());
  return b;
}

} // namespace

TEST(reads_a_16k_mono_wav) {
  std::vector<uint8_t> pcm;
  push_u16(pcm, static_cast<uint16_t>(16384));
  push_u16(pcm, static_cast<uint16_t>(-32768));
  auto w1 = make_wav(1, 16, 16000, 1, pcm);

  char err[128];
  CHECK_EQ(roar_wav_samples(w1.data(), w1.size(), err, sizeof(err)), 2);
  float out1[2] = {};
  CHECK_EQ(roar_wav_read(w1.data(), w1.size(), out1, 2, err, sizeof(err)), ROAR_OK);
  CHECK_EQ(out1[0], 0.5f);
  CHECK_EQ(out1[1], -1.0f);

  std::vector<uint8_t> flt(4);
  float v = 0.25f;
  std::memcpy(flt.data(), &v, 4);
  auto w2 = make_wav(3, 32, 16000, 1, flt);
  CHECK_EQ(roar_wav_samples(w2.data(), w2.size(), err, sizeof(err)), 1);
  float out2[1] = {};
  CHECK_EQ(roar_wav_read(w2.data(), w2.size(), out2, 1, err, sizeof(err)), ROAR_OK);
  CHECK_EQ(out2[0], 0.25f);
}

TEST(refuses_bad_wavs_with_exact_messages) {
  char err[256];

  // Not a WAV
  uint8_t junk[] = {'H', 'E', 'L', 'L', 'O'};
  CHECK_EQ(roar_wav_samples(junk, sizeof(junk), err, sizeof(err)), -1);
  CHECK_STREQ(err, "Not a WAV file");

  // Other rate
  auto bad_rate = make_wav(1, 16, 44100, 1, {0, 0, 0, 0});
  CHECK_EQ(roar_wav_samples(bad_rate.data(), bad_rate.size(), err, sizeof(err)), -1);
  CHECK_STREQ(err, "WAV must be 16 kHz mono, not 44100 Hz with 1 channels");

  // Stereo
  auto bad_ch = make_wav(1, 16, 16000, 2, {0, 0, 0, 0});
  CHECK_EQ(roar_wav_samples(bad_ch.data(), bad_ch.size(), err, sizeof(err)), -1);
  CHECK_STREQ(err, "WAV must be 16 kHz mono, not 16000 Hz with 2 channels");

  // Wrong format
  auto bad_fmt = make_wav(6, 8, 16000, 1, {0, 0, 0, 0});
  CHECK_EQ(roar_wav_samples(bad_fmt.data(), bad_fmt.size(), err, sizeof(err)), -1);
  CHECK_STREQ(err, "WAV must be 16-bit PCM or 32-bit float, not format 6/8-bit");

  // Overflowing chunk size (0xFFFFFFF8)
  std::vector<uint8_t> overflow;
  push_str(overflow, "RIFF");
  push_u32(overflow, 16);
  push_str(overflow, "WAVE");
  push_str(overflow, "JUNK");
  push_u32(overflow, 0xFFFFFFF8u);
  overflow.resize(24, 0);
  CHECK_EQ(roar_wav_samples(overflow.data(), overflow.size(), err, sizeof(err)), -1);
  CHECK_STREQ(err, "Truncated WAV chunk 'JUNK' (4294967288 bytes, 4 available)");

  // Truncated fmt chunk
  std::vector<uint8_t> short_fmt;
  push_str(short_fmt, "RIFF");
  push_u32(short_fmt, 20);
  push_str(short_fmt, "WAVE");
  push_str(short_fmt, "fmt ");
  push_u32(short_fmt, 8);
  short_fmt.resize(28, 0);
  CHECK_EQ(roar_wav_samples(short_fmt.data(), short_fmt.size(), err, sizeof(err)), -1);
  CHECK_STREQ(err, "WAV fmt chunk too short (8 bytes)");

  // No data chunk
  std::vector<uint8_t> no_data;
  push_str(no_data, "RIFF");
  push_u32(no_data, 28);
  push_str(no_data, "WAVE");
  push_str(no_data, "fmt ");
  push_u32(no_data, 16);
  no_data.resize(36, 0);
  CHECK_EQ(roar_wav_samples(no_data.data(), no_data.size(), err, sizeof(err)), -1);
  CHECK_STREQ(err, "WAV has no audio");
}

TEST(extensible_format_and_odd_chunk_padding) {
  std::vector<uint8_t> b;
  push_str(b, "RIFF");
  push_u32(b, 0);
  push_str(b, "WAVE");
  // Odd-sized JUNK chunk (3 bytes + 1 pad byte)
  push_str(b, "JUNK");
  push_u32(b, 3);
  b.push_back(1);
  b.push_back(2);
  b.push_back(3);
  b.push_back(0);
  // WAVE_FORMAT_EXTENSIBLE (0xFFFE) with subformat 1 (PCM 16-bit)
  push_str(b, "fmt ");
  push_u32(b, 40);
  push_u16(b, 0xFFFE);
  push_u16(b, 1);
  push_u32(b, 16000);
  push_u32(b, 32000);
  push_u16(b, 2);
  push_u16(b, 16);
  push_u16(b, 22);
  push_u16(b, 16);
  push_u32(b, 0);
  push_u16(b, 1); // subformat PCM
  for (int i = 0; i < 14; ++i) b.push_back(0);
  push_str(b, "data");
  push_u32(b, 2);
  push_u16(b, static_cast<uint16_t>(8192));

  char err[128];
  CHECK_EQ(roar_wav_samples(b.data(), b.size(), err, sizeof(err)), 1);
  float out = 0.0f;
  CHECK_EQ(roar_wav_read(b.data(), b.size(), &out, 1, err, sizeof(err)), ROAR_OK);
  CHECK_EQ(out, 0.25f);
}

TEST(encode_pcm16_round_trip_clamping_and_size_limit) {
  float in[] = {-2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f, std::numeric_limits<float>::quiet_NaN()};
  size_t sz = roar_wav_size_pcm16(8);
  CHECK_EQ(sz, 44u + 16u);
  std::vector<uint8_t> wav(sz);
  CHECK_EQ(roar_wav_write_pcm16(in, 8, wav.data(), wav.size()), ROAR_OK);

  float out[8] = {};
  CHECK_EQ(roar_wav_read(wav.data(), wav.size(), out, 8, nullptr, 0), ROAR_OK);
  CHECK_EQ(out[0], -32767.0f / 32768.0f);
  CHECK_EQ(out[1], -32767.0f / 32768.0f);
  CHECK_EQ(out[2], -16383.0f / 32768.0f); // truncates toward zero: (-0.5f * 32767f) = -16383.5 -> -16383
  CHECK_EQ(out[3], 0.0f);
  CHECK_EQ(out[4], 16383.0f / 32768.0f);
  CHECK_EQ(out[5], 32767.0f / 32768.0f);
  CHECK_EQ(out[6], 32767.0f / 32768.0f);
  CHECK_EQ(out[7], 0.0f); // NaN -> 0

  // 4 GB limit
  CHECK_EQ(roar_wav_size_pcm16(0), 44u);
  CHECK_EQ(roar_wav_size_pcm16(static_cast<size_t>(0xFFFFFFFFULL)), 0u);
}

ROAR_TEST_MAIN()
