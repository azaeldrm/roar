#include "audio/chunker.h"

#include "audio/wav.h"

#include <algorithm>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstring>
#include <limits>

namespace roar {

namespace {

std::string format_fixed_half_up(double x, int precision) {
  if (std::isnan(x)) return "NaN";
  if (std::isinf(x)) return x < 0.0 ? "-Infinity" : "Infinity";
  bool neg = std::signbit(x) && x != 0.0;
  if (x < 0.0) x = -x;
  if (x == 0.0) {
    std::string z = "0.";
    z.append(static_cast<size_t>(precision), '0');
    return z;
  }

  char buf[64];
  auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), x, std::chars_format::scientific);
  if (ec != std::errc{}) return "0";

  std::string digits;
  digits.reserve(24);
  const char *p = buf;
  while (p < ptr && *p != 'e' && *p != 'E') {
    if (*p >= '0' && *p <= '9') digits.push_back(*p);
    ++p;
  }
  int exp10 = 0;
  if (p < ptr && (*p == 'e' || *p == 'E')) {
    ++p;
    if (p < ptr && *p == '+') ++p;
    std::from_chars(p, ptr, exp10);
  }

  int keep = exp10 + precision + 1;
  std::string out;
  if (neg) out.push_back('-');

  if (keep < 0) {
    out.append("0.");
    out.append(static_cast<size_t>(precision), '0');
    return out;
  }
  if (keep == 0) {
    if (!digits.empty() && digits[0] >= '5') {
      if (precision == 0) {
        out.push_back('1');
      } else {
        out.append("0.");
        out.append(static_cast<size_t>(precision - 1), '0');
        out.push_back('1');
      }
    } else {
      out.append("0.");
      out.append(static_cast<size_t>(precision), '0');
    }
    return out;
  }

  std::string d(static_cast<size_t>(keep), '0');
  size_t copy_n = std::min(digits.size(), static_cast<size_t>(keep));
  for (size_t i = 0; i < copy_n; ++i) d[i] = digits[i];

  if (static_cast<size_t>(keep) < digits.size() && digits[static_cast<size_t>(keep)] >= '5') {
    int carry = 1;
    for (size_t i = d.size(); i > 0 && carry; --i) {
      int v = (d[i - 1] - '0') + carry;
      if (v >= 10) {
        d[i - 1] = '0';
        carry = 1;
      } else {
        d[i - 1] = static_cast<char>('0' + v);
        carry = 0;
      }
    }
    if (carry) d.insert(d.begin(), '1');
  }

  int frac_start = static_cast<int>(d.size()) - precision;
  if (frac_start <= 0) {
    out.append("0.");
    out.append(static_cast<size_t>(-frac_start), '0');
    out.append(d);
  } else {
    out.append(d.data(), static_cast<size_t>(frac_start));
    out.push_back('.');
    out.append(d.data() + frac_start, static_cast<size_t>(precision));
  }
  return out;
}

void add_float_slice(SplitPieces &out, const roar_piece &piece, const float *src, size_t src_len,
                     int32_t raw_start, int32_t raw_end) {
  int32_t max_len = static_cast<int32_t>(src_len);
  int32_t s0 = std::clamp(raw_start, 0, max_len);
  int32_t s1 = std::clamp(raw_end, s0, max_len);
  size_t kept = static_cast<size_t>(s1 - s0);
  if (kept >= static_cast<size_t>(kMinPadSamples)) {
    out.push({piece, src + s0, kept});
  } else {
    auto buf = std::make_unique<float[]>(static_cast<size_t>(kMinPadSamples));
    if (kept > 0) std::memcpy(buf.get(), src + s0, kept * sizeof(float));
    std::memset(buf.get() + kept, 0, (static_cast<size_t>(kMinPadSamples) - kept) * sizeof(float));
    const float *ptr = buf.get();
    out.owned.push_back(std::move(buf));
    out.push({piece, ptr, static_cast<size_t>(kMinPadSamples)});
  }
}

void append_fixed_windows(SplitPieces &out, const float *src, size_t src_len) {
  const int32_t total = static_cast<int32_t>(src_len);
  const int32_t max_w = kMaxPieceSamples;
  const int32_t overlap = kRate;
  int32_t start = 0;
  int32_t idx = 0;
  while (start < total) {
    int32_t end = std::min(total, start + max_w);
    int32_t has_overlap = idx > 0 ? 1 : 0;
    int32_t reason = end < total ? ROAR_CUT_EDGE : ROAR_CUT_STOP;
    roar_piece p{idx++, start, end, has_overlap, reason};
    add_float_slice(out, p, src, src_len, start, end);
    if (end >= total) break;
    start = std::max(start + 1, end - overlap);
  }
}

} // namespace

std::pair<int32_t, int32_t> speech_span(int32_t first, int32_t last, int32_t count, int32_t rate) noexcept {
  if (first < 0) return {0, count};
  int32_t lead = static_cast<int32_t>(static_cast<int64_t>(rate) * kSpeechLeadMs / 1000);
  int32_t tail = static_cast<int32_t>(static_cast<int64_t>(rate) * kSpeechTailMs / 1000);
  int32_t s0 = std::max<int32_t>(0, first - lead);
  int32_t s1 = std::min<int32_t>(count, last + tail);
  return {s0, s1};
}

float level(double rms) noexcept {
  if (!(rms > 0.0)) return 0.0f;
  double v = (20.0 * std::log10(rms) + 60.0) / 60.0;
  if (v < 0.0) v = 0.0;
  else if (v > 1.0) v = 1.0;
  return static_cast<float>(v);
}

double block_rms_short(const int16_t *pcm, int32_t start, int32_t count) noexcept {
  if (count <= 0 || !pcm) return 0.0;
  const int16_t *src = pcm + start;
  // For count <= 8,000,000, sum of squares <= 8e6 * 2^30 < 2^53: exact in both int64 and double.
  if (count <= 8000000) {
    int64_t energy = 0;
    for (int32_t i = 0; i < count; ++i) {
      int32_t s = src[i];
      energy += static_cast<int64_t>(s) * static_cast<int64_t>(s);
    }
    return std::sqrt(static_cast<double>(energy) / count) / 32768.0;
  }
  double energy = 0.0;
  for (int32_t i = 0; i < count; ++i) {
    double s = static_cast<double>(src[i]);
    energy += s * s;
  }
  return std::sqrt(energy / count) / 32768.0;
}

int32_t find_split_energy(const int16_t *pcm, int32_t start, int32_t end, int32_t window) noexcept {
  if (end <= start || window <= 0) return start;
  int32_t seg_len = end - start;
  if (seg_len <= window) return start + seg_len / 2;
  double min_e = std::numeric_limits<double>::infinity();
  int32_t best = start;
  int32_t upper = seg_len - window;
  int32_t i = 0;
  while (i < upper) {
    double e = block_rms_short(pcm, start + i, window);
    if (e < min_e) {
      min_e = e;
      best = start + i;
    }
    i += window;
  }
  return best;
}

int32_t threads_for(const int64_t *max_freqs, int32_t count, int32_t cores) noexcept {
  int32_t known = 0;
  int64_t min_f = std::numeric_limits<int64_t>::max();
  int64_t max_f = 0;
  int32_t min_count = 0;
  if (max_freqs && count > 0) {
    for (int32_t i = 0; i < count; ++i) {
      int64_t f = max_freqs[i];
      if (f <= 0) continue;
      ++known;
      if (f < min_f) {
        min_f = f;
        min_count = 1;
      } else if (f == min_f) {
        ++min_count;
      }
      if (f > max_f) max_f = f;
    }
  }
  int32_t fast = (known == cores && known > 0 && min_f != max_f) ? (known - min_count) : (cores / 2);
  if (fast < 2) return 2;
  if (fast > 6) return 6;
  return fast;
}

size_t piece_samples(int32_t start, int32_t end) noexcept {
  if (start < 0 || end < start) return 0;
  size_t kept = static_cast<size_t>(end - start);
  return std::max<size_t>(kept, static_cast<size_t>(kMinPadSamples));
}

bool pcm16_to_float(const int16_t *pcm, int32_t start, int32_t end, float *out, size_t capacity) noexcept {
  if (start < 0 || end < start || !out) return false;
  size_t kept = static_cast<size_t>(end - start);
  if (kept > capacity) return false;
  if (kept > 0 && !pcm) return false;
  const int16_t *src = pcm + start;
  constexpr float kInvScale = 1.0f / 32768.0f; // exact 2^-15: bit-identical to / 32768.0f
  for (size_t i = 0; i < kept; ++i) {
    out[i] = static_cast<float>(src[i]) * kInvScale;
  }
  if (capacity > kept) {
    std::memset(out + kept, 0, (capacity - kept) * sizeof(float));
  }
  return true;
}

void SpeechEdges::block(int32_t at, int32_t n, bool voiced) noexcept {
  if (!voiced) return;
  voiced_ += n;
  int64_t gap = static_cast<int64_t>(rate_) * kSpeechGapMs / 1000;
  if (start_ < 0 || static_cast<int64_t>(at) - end_ > gap) {
    start_ = at;
    voice_ = 0;
  }
  voice_ += n;
  end_ = at + n;
  int64_t min_voice = static_cast<int64_t>(rate_) * kSpeechMinMs / 1000;
  if (voice_ >= min_voice) {
    if (first_ < 0) first_ = start_;
    last_ = end_;
  }
}

bool SpeechEdges::has_speech(int32_t count, bool strict) const noexcept {
  return !(voiced_ < rate_ / 10 || count < rate_ / 4 || (strict && first_ < 0));
}

bool SpeechEdges::heard(int32_t count, bool strict, int32_t &start, int32_t &end) const noexcept {
  if (!has_speech(count, strict)) return false;
  auto span = speech_span(first_, last_, count, rate_);
  start = span.first;
  end = span.second;
  return true;
}

roar_chunker_params Chunker::default_params() noexcept {
  roar_chunker_params p{};
  p.struct_size = sizeof(roar_chunker_params);
  p.rate = kRate;
  p.min_ms = 12000;
  p.max_ms = 30000;
  p.pause_ms = 350;
  p.fallback_window_ms = 5000;
  p.fallback_overlap_ms = 1000;
  p.voice_rms = kVoiceRms;
  return p;
}

bool Chunker::valid_params(const roar_chunker_params &p) noexcept {
  if (p.rate < 20 || p.rate > 1000000) return false;
  if (p.min_ms < 0 || p.max_ms <= 0 || p.min_ms > p.max_ms) return false;
  if (p.pause_ms < 0 || p.fallback_window_ms < 0 || p.fallback_overlap_ms < 0) return false;
  if (p.fallback_overlap_ms >= p.max_ms) return false;
  if (!std::isfinite(p.voice_rms) || p.voice_rms < 0.0) return false;
  int64_t max_s = static_cast<int64_t>(p.max_ms) * p.rate / 1000;
  if (max_s <= 0 || max_s > INT32_MAX) return false;
  int64_t fb_s = static_cast<int64_t>(p.fallback_window_ms) * p.rate / 1000;
  if (fb_s > INT32_MAX) return false;
  return true;
}

Chunker::Chunker(const roar_chunker_params &p) noexcept
    : rate_(p.rate),
      min_ms_(p.min_ms),
      max_ms_(p.max_ms),
      pause_ms_(p.pause_ms),
      fallback_window_ms_(p.fallback_window_ms),
      fallback_overlap_ms_(p.fallback_overlap_ms),
      voice_rms_(p.voice_rms),
      block_samples_(p.rate / 20),
      min_samples_(static_cast<int32_t>(static_cast<int64_t>(p.min_ms) * p.rate / 1000)),
      max_samples_(static_cast<int32_t>(static_cast<int64_t>(p.max_ms) * p.rate / 1000)),
      fb_samples_(static_cast<int32_t>(static_cast<int64_t>(p.fallback_window_ms) * p.rate / 1000)),
      fb_overlap_samples_(static_cast<int32_t>(static_cast<int64_t>(p.fallback_overlap_ms) * p.rate / 1000)),
      need_quiet_blocks_(std::max<int32_t>(1, p.pause_ms / 50)),
      all_edges_(p.rate),
      chunk_edges_(p.rate) {}

double Chunker::quiet_threshold() const noexcept {
  double dyn = noise_rms_ + 0.18 * std::max(0.0, speech_rms_ - noise_rms_);
  double by_floor = noise_rms_ * 2.2 + 0.004;
  double v = std::min(dyn, by_floor);
  if (v < 0.010) return 0.010;
  if (v > 0.060) return 0.060;
  return v;
}

roar_piece Chunker::emit(const int16_t *pcm, int32_t raw_cut, int32_t overlap_samples,
                         roar_cut_reason reason) noexcept {
  int32_t cut = std::clamp(raw_cut, chunk_start_ + 1, total_samples_);
  roar_piece piece{emitted_count_++, chunk_start_, cut, next_has_overlap_ ? 1 : 0, static_cast<int32_t>(reason)};
  int32_t next_start = (overlap_samples > 0 && cut > chunk_start_ + overlap_samples) ? (cut - overlap_samples) : cut;
  chunk_start_ = next_start;
  last_cut_end_ = cut;
  next_has_overlap_ = next_start < cut;
  quiet_run_ = 0;

  // Recompute SpeechEdges over already-buffered samples in [chunk_start_, total_samples_) using fixed voice_rms_.
  chunk_edges_ = SpeechEdges(rate_);
  int32_t pos = chunk_start_;
  while (pos < total_samples_) {
    int32_t bn = std::min(block_samples_, total_samples_ - pos);
    chunk_edges_.block(pos - chunk_start_, bn, block_rms_short(pcm, pos, bn) > voice_rms_);
    pos += bn;
  }
  return piece;
}

bool Chunker::feed(const int16_t *pcm, int32_t offset, int32_t count, double rms, roar_piece &piece) noexcept {
  if (count <= 0) return false;
  if (block_count_ == 0) {
    noise_rms_ = std::min(rms, 0.03);
    speech_rms_ = std::max(rms, 0.03);
  } else {
    if (rms < noise_rms_) {
      noise_rms_ = 0.7 * noise_rms_ + 0.3 * rms;
    } else if (rms < noise_rms_ * 1.8 + 0.005) {
      noise_rms_ = 0.96 * noise_rms_ + 0.04 * rms;
    }
    if (rms > speech_rms_) {
      speech_rms_ = 0.8 * speech_rms_ + 0.2 * rms;
    } else if (rms > noise_rms_ * 2.5) {
      speech_rms_ = 0.985 * speech_rms_ + 0.015 * rms;
    }
  }
  ++block_count_;

  bool voiced = rms > voice_rms_;
  all_edges_.block(offset, count, voiced);
  chunk_edges_.block(offset - chunk_start_, count, voiced);
  total_samples_ = offset + count;

  int32_t cur_len = total_samples_ - chunk_start_;
  double quiet_thresh = quiet_threshold();

  bool has_real_speech = chunk_edges_.has_speech(cur_len, true);
  if (cur_len >= min_samples_ && has_real_speech) {
    ++eligible_blocks_;
    if (rms < quiet_thresh) {
      ++quiet_run_;
      longest_quiet_blocks_ = std::max(longest_quiet_blocks_, quiet_run_);
      if (quiet_run_ >= need_quiet_blocks_) {
        int32_t pause_samples = need_quiet_blocks_ * block_samples_;
        int32_t cut = total_samples_ - pause_samples / 2;
        ++pause_cuts_;
        piece = emit(pcm, cut, 0, ROAR_CUT_PAUSE);
        return true;
      }
    } else {
      quiet_run_ = 0;
    }
  } else {
    quiet_run_ = 0;
  }

  if (total_samples_ - chunk_start_ >= max_samples_) {
    if (!has_real_speech) {
      // Long silence before speech: slide chunk_start_ forward so speech after 30 s never emits a silent chunk.
      int32_t lead = static_cast<int32_t>(static_cast<int64_t>(rate_) * kSpeechLeadMs / 1000);
      chunk_start_ = std::max(chunk_start_, total_samples_ - lead);
      chunk_edges_ = SpeechEdges(rate_);
      quiet_run_ = 0;
      return false;
    }
    int32_t limit = chunk_start_ + max_samples_;
    int32_t cut;
    if (fb_samples_ > 0) {
      int32_t s0 = (limit > chunk_start_ + fb_samples_) ? (limit - fb_samples_) : chunk_start_;
      cut = find_split_energy(pcm, s0, limit, rate_ / 10);
    } else {
      cut = limit;
    }
    ++edge_cuts_;
    piece = emit(pcm, cut, fb_overlap_samples_, ROAR_CUT_EDGE);
    return true;
  }
  return false;
}

void Chunker::capture(const int16_t *pcm, int32_t offset, int32_t count, roar_block &out) noexcept {
  out.rms = 0.0;
  out.level = 0.0f;
  out.muted = 0;
  out.has_piece = 0;
  out.piece = {};
  if (count <= 0) return;

  double energy = 0.0;
  for (int32_t i = offset; i < offset + count; ++i) {
    int32_t s = pcm[i];
    if (s != 0) live_ = true;
    double sd = static_cast<double>(s);
    energy += sd * sd;
  }
  if (!live_) {
    leading_zeros_ += count;
    if (leading_zeros_ >= static_cast<int64_t>(rate_) * kSilencedMs / 1000) {
      out.muted = 1;
      return;
    }
  }
  double rms = std::sqrt(energy / count) / 32768.0;
  out.rms = rms;
  out.level = level(rms);
  if (feed(pcm, offset, count, rms, out.piece)) {
    out.has_piece = 1;
  }
}

void Chunker::finish(bool strict, roar_finish &out) noexcept {
  out.kind = ROAR_FINISH_SILENT;
  out.start = 0;
  out.end = 0;
  out.has_tail = 0;
  out.tail = {};
  out.audio_ms = 0;

  if (emitted_count_ == 0) {
    int32_t s0 = 0, s1 = 0;
    if (!all_edges_.heard(total_samples_, strict, s0, s1)) {
      out.kind = ROAR_FINISH_SILENT;
      return;
    }
    int32_t kept = s1 - s0;
    out.kind = ROAR_FINISH_SINGLE;
    out.start = s0;
    out.end = s1;
    out.audio_ms = static_cast<int64_t>(kept) * 1000 / rate_;
    return;
  }

  int32_t all_s0 = 0, all_s1 = 0;
  int64_t audio_ms = all_edges_.heard(total_samples_, strict, all_s0, all_s1)
                         ? (static_cast<int64_t>(all_s1 - all_s0) * 1000 / rate_)
                         : (static_cast<int64_t>(total_samples_) * 1000 / rate_);
  out.kind = ROAR_FINISH_STREAMED;
  out.audio_ms = audio_ms;

  int32_t rem = total_samples_ - chunk_start_;
  int32_t new_after_cut = total_samples_ - last_cut_end_;
  if (rem <= 0 || new_after_cut < rate_ / 10 || !chunk_edges_.has_speech(rem, true)) {
    out.has_tail = 0;
    return;
  }

  int32_t s0 = chunk_start_;
  int32_t s1 = total_samples_;
  if (chunk_edges_.first() >= 0) {
    int32_t tail_margin = static_cast<int32_t>(static_cast<int64_t>(rate_) * kSpeechTailMs / 1000);
    int32_t tail_end = std::min(total_samples_, chunk_start_ + chunk_edges_.last() + tail_margin);
    s1 = std::max(s0 + std::min(rem, rate_ / 4), tail_end);
  }
  out.has_tail = 1;
  out.tail = {emitted_count_++, s0, s1, next_has_overlap_ ? 1 : 0, ROAR_CUT_STOP};
}

bool Chunker::speech_span(bool strict, int32_t &start, int32_t &end) const noexcept {
  if (total_samples_ <= 0) return false;
  if (all_edges_.heard(total_samples_, strict, start, end)) return true;
  start = 0;
  end = total_samples_;
  return true;
}

std::string Chunker::describe() const {
  std::string rec_s = format_fixed_half_up(static_cast<double>(total_samples_) / rate_, 1);
  std::string stats = "recorded=" + rec_s + "s cuts=" + std::to_string(pause_cuts_ + edge_cuts_) +
                      " (pause=" + std::to_string(pause_cuts_) + " edge=" + std::to_string(edge_cuts_) +
                      ") longest_quiet_after_12s_ms=" + std::to_string(longest_quiet_blocks_ * 50) +
                      " need_ms=" + std::to_string(pause_ms_) +
                      " quiet_thresh=" + format_fixed_half_up(quiet_threshold(), 4) +
                      " noise_rms=" + format_fixed_half_up(noise_rms_, 4) +
                      " speech_rms=" + format_fixed_half_up(speech_rms_, 4);
  if (emitted_count_ > 0) return "background pieces: " + stats;

  std::string why;
  if (total_samples_ < min_samples_) {
    why = "shorter than " + std::to_string(min_ms_ / 1000) + " s";
  } else if (eligible_blocks_ == 0) {
    why = "no speech heard after " + std::to_string(min_ms_ / 1000) + " s";
  } else {
    why = "no pause of " + std::to_string(pause_ms_) + " ms after " + std::to_string(min_ms_ / 1000) + " s";
  }
  return "no background piece (" + why + "), whole recording at stop: " + stats;
}

SplitPieces split_offline(const float *samples, size_t count, bool strict) {
  SplitPieces out;
  if (count == 0) return out;  // nothing to transcribe
  if (count <= static_cast<size_t>(kMaxPieceSamples)) {
    const int32_t end = static_cast<int32_t>(count);
    add_float_slice(out, roar_piece{0, 0, end, 0, ROAR_CUT_STOP}, samples, count, 0, end);
    return out;
  }

  auto shorts = std::make_unique<int16_t[]>(count);
  Chunker chunker;
  const int32_t block = kRate / 20;
  const int32_t total = static_cast<int32_t>(count);
  int32_t pos = 0;
  while (pos < total) {
    int32_t n = std::min(block, total - pos);
    double energy = 0.0;
    for (int32_t i = pos; i < pos + n; ++i) {
      float f = samples[i];
      shorts[static_cast<size_t>(i)] = float_to_pcm16(f);
      double v = static_cast<double>(f);
      energy += v * v;
    }
    double rms = std::sqrt(energy / n);
    roar_piece p{};
    if (chunker.feed(shorts.get(), pos, n, rms, p)) {
      add_float_slice(out, p, samples, count, p.start, p.end);
    }
    pos += n;
  }

  roar_finish fin{};
  chunker.finish(strict, fin);
  if (fin.kind == ROAR_FINISH_STREAMED) {
    if (fin.has_tail) {
      add_float_slice(out, fin.tail, samples, count, fin.tail.start, fin.tail.end);
    }
  } else if (fin.kind == ROAR_FINISH_SINGLE) {
    // Keep Kotlin's exact Single behavior: audio is derived from the int16 buffer.
    size_t kept = static_cast<size_t>(std::max<int32_t>(0, fin.end - fin.start));
    size_t done_len = std::max<size_t>(kept, static_cast<size_t>(kMinPadSamples));
    auto done_pcm = std::make_unique<float[]>(done_len);
    pcm16_to_float(shorts.get(), fin.start, fin.end, done_pcm.get(), done_len);
    const float *done_ptr = done_pcm.get();
    out.owned.push_back(std::move(done_pcm));
    if (done_len <= static_cast<size_t>(kMaxPieceSamples)) {
      roar_piece p{0, 0, static_cast<int32_t>(done_len), 0, ROAR_CUT_STOP};
      out.push({p, done_ptr, done_len});
    } else {
      append_fixed_windows(out, done_ptr, done_len);
    }
  } else {
    if (out.size() == 0) {
      append_fixed_windows(out, samples, count);
    }
  }
  return out;
}

} // namespace roar
