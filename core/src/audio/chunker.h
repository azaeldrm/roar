#ifndef ROAR_AUDIO_CHUNKER_H
#define ROAR_AUDIO_CHUNKER_H

#include "roar.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace roar {

constexpr int32_t kRate = ROAR_SAMPLE_RATE;
constexpr int32_t kCapSamples = kRate * 60;
constexpr int32_t kMinPadSamples = ROAR_MIN_PIECE_SAMPLES;
constexpr int32_t kMaxPieceSamples = ROAR_MAX_PIECE_SAMPLES;
constexpr double kVoiceRms = 0.004;
constexpr int32_t kSpeechLeadMs = 300;
constexpr int32_t kSpeechTailMs = 500;
constexpr int32_t kSpeechGapMs = 300;
constexpr int32_t kSpeechMinMs = 120;
constexpr int32_t kSilencedMs = 1000;

std::pair<int32_t, int32_t> speech_span(int32_t first, int32_t last, int32_t count, int32_t rate = kRate) noexcept;
float level(double rms) noexcept;
double block_rms_short(const int16_t *pcm, int32_t start, int32_t count) noexcept;
int32_t find_split_energy(const int16_t *pcm, int32_t start, int32_t end, int32_t window = 1600) noexcept;
int32_t threads_for(const int64_t *max_freqs, int32_t count, int32_t cores) noexcept;
size_t piece_samples(int32_t start, int32_t end) noexcept;
bool pcm16_to_float(const int16_t *pcm, int32_t start, int32_t end, float *out, size_t capacity) noexcept;

class SpeechEdges {
public:
  explicit SpeechEdges(int32_t rate = kRate) noexcept : rate_(rate) {}

  void block(int32_t at, int32_t n, bool voiced) noexcept;
  bool has_speech(int32_t count, bool strict) const noexcept;
  bool heard(int32_t count, bool strict, int32_t &start, int32_t &end) const noexcept;

  int32_t first() const noexcept { return first_; }
  int32_t last() const noexcept { return last_; }
  int32_t voiced() const noexcept { return voiced_; }

private:
  int32_t rate_;
  int32_t first_ = -1;
  int32_t last_ = 0;
  int32_t voiced_ = 0;
  int32_t start_ = -1;
  int32_t end_ = 0;
  int32_t voice_ = 0;
};

class Chunker {
public:
  static roar_chunker_params default_params() noexcept;
  static bool valid_params(const roar_chunker_params &p) noexcept;

  explicit Chunker(const roar_chunker_params &p = default_params()) noexcept;

  bool feed(const int16_t *pcm, int32_t offset, int32_t count, double rms, roar_piece &piece) noexcept;
  void capture(const int16_t *pcm, int32_t offset, int32_t count, roar_block &out) noexcept;
  void finish(bool strict, roar_finish &out) noexcept;
  bool speech_span(bool strict, int32_t &start, int32_t &end) const noexcept;
  std::string describe() const;
  double quiet_threshold() const noexcept;

  int32_t total_samples() const noexcept { return total_samples_; }
  int32_t rate() const noexcept { return rate_; }

private:
  roar_piece emit(const int16_t *pcm, int32_t raw_cut, int32_t overlap_samples, roar_cut_reason reason) noexcept;

  int32_t rate_;
  int32_t min_ms_;
  int32_t max_ms_;
  int32_t pause_ms_;
  int32_t fallback_window_ms_;
  int32_t fallback_overlap_ms_;
  double voice_rms_;

  int32_t block_samples_;
  int32_t min_samples_;
  int32_t max_samples_;
  int32_t fb_samples_;
  int32_t fb_overlap_samples_;
  int32_t need_quiet_blocks_;

  SpeechEdges all_edges_;
  SpeechEdges chunk_edges_;
  int32_t total_samples_ = 0;
  int32_t chunk_start_ = 0;
  int32_t last_cut_end_ = 0;
  bool next_has_overlap_ = false;
  int32_t emitted_count_ = 0;
  int32_t quiet_run_ = 0;
  int32_t block_count_ = 0;
  double noise_rms_ = 0.004;
  double speech_rms_ = 0.05;
  int32_t pause_cuts_ = 0;
  int32_t edge_cuts_ = 0;
  int32_t longest_quiet_blocks_ = 0;
  int32_t eligible_blocks_ = 0;

  // Live capture muted-microphone detector state (matches Recorder.record).
  int64_t leading_zeros_ = 0;
  bool live_ = false;
};

struct SplitPieces {
  struct Item {
    roar_piece piece;
    const float *pcm;
    size_t count;
  };
  Item inline_item{};
  bool has_inline = false;
  std::vector<Item> extra;
  std::vector<std::unique_ptr<float[]>> owned;

  void push(const Item &it) {
    if (!has_inline) {
      inline_item = it;
      has_inline = true;
    } else {
      extra.push_back(it);
    }
  }

  size_t size() const noexcept { return (has_inline ? 1u : 0u) + extra.size(); }

  const Item &at(size_t index) const noexcept {
    return index == 0 ? inline_item : extra[index - 1];
  }
};

SplitPieces split_offline(const float *samples, size_t count, bool strict = false);

} // namespace roar

#endif
