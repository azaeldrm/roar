#include "test.h"

#include "audio/chunker.h"
#include "roar.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

void fill_tone(std::vector<int16_t> &buf, int32_t start_sample, int32_t end_sample, double rms) {
  double amp = std::min(rms * std::sqrt(2.0) * 32768.0, 32767.0);
  int32_t limit = std::min<int32_t>(end_sample, static_cast<int32_t>(buf.size()));
  for (int32_t i = start_sample; i < limit; ++i) {
    buf[static_cast<size_t>(i)] =
        static_cast<int16_t>(static_cast<int32_t>(std::sin(2.0 * kPi * 440.0 * i / roar::kRate) * amp));
  }
}

std::vector<roar_piece> feed_all(roar::Chunker &chunker, const std::vector<int16_t> &pcm,
                                 int32_t count = -1) {
  if (count < 0) count = static_cast<int32_t>(pcm.size());
  const int32_t block = roar::kRate / 20;
  std::vector<roar_piece> pieces;
  int32_t pos = 0;
  while (pos < count) {
    int32_t n = std::min(block, count - pos);
    double energy = 0.0;
    for (int32_t i = pos; i < pos + n; ++i) {
      double s = static_cast<double>(pcm[static_cast<size_t>(i)]);
      energy += s * s;
    }
    double rms = std::sqrt(energy / n) / 32768.0;
    roar_piece p{};
    if (chunker.feed(pcm.data(), pos, n, rms, p)) {
      pieces.push_back(p);
    }
    pos += n;
  }
  return pieces;
}

} // namespace

// ─── SpeechEdges, speechSpan, level, threadsFor (from ModelPinTest.kt AudioTest) ───

TEST(keeps_the_speech_and_its_margins) {
  auto s1 = roar::speech_span(-1, 0, 1000);
  CHECK_EQ(s1.first, 0);
  CHECK_EQ(s1.second, 1000);

  auto s2 = roar::speech_span(16000, 32000, 80000);
  CHECK_EQ(s2.first, 11200);
  CHECK_EQ(s2.second, 40000);
}

TEST(a_click_is_not_speech) {
  roar::SpeechEdges edges;
  edges.block(0, 800, true);
  CHECK_EQ(edges.first(), -1);
  for (int32_t i = 1; i <= 4; ++i) edges.block(16000 + i * 800, 800, true);
  CHECK_EQ(edges.first(), 16800);
}

TEST(a_recording_with_nothing_said_is_silent) {
  roar::SpeechEdges quiet;
  for (int32_t i = 0; i < 160; ++i) quiet.block(i * 800, 800, false);
  int32_t s = 0, e = 0;
  CHECK(!quiet.heard(128000, true, s, e));
  CHECK(!quiet.heard(128000, false, s, e));

  roar::SpeechEdges clicks;
  for (int32_t i = 0; i < 160; ++i) clicks.block(i * 800, 800, i % 40 == 0);
  CHECK(!clicks.heard(128000, true, s, e));
  CHECK(clicks.heard(128000, false, s, e));
  CHECK_EQ(s, 0);
  CHECK_EQ(e, 128000);
}

TEST(speech_reaches_both_models_alike) {
  roar::SpeechEdges edges;
  for (int32_t i = 0; i < 100; ++i) edges.block(i * 800, 800, i >= 20 && i < 40);
  int32_t s = 0, e = 0;
  for (bool strict : {false, true}) {
    CHECK(edges.heard(80000, strict, s, e));
    CHECK_EQ(s, 11200);
    CHECK_EQ(e, 40000);
  }
  roar::SpeechEdges short_edges;
  short_edges.block(0, 3200, true);
  CHECK(!short_edges.heard(3200, false, s, e));
}

TEST(level_runs_from_minus_60db_to_full_scale) {
  CHECK_EQ(roar::level(0.0), 0.0f);
  CHECK_EQ(roar::level(0.0005), 0.0f);
  CHECK_NEAR(roar::level(0.001 * 31.6227766), 0.5f, 0.001);
  CHECK_EQ(roar::level(1.0), 1.0f);
}

TEST(a_model_gets_the_faster_cores) {
  int64_t s24[] = {2265600, 2265600, 2956800, 2956800, 2956800, 3148800, 3148800, 3398400};
  CHECK_EQ(roar::threads_for(s24, 8, 8), 6);
  int64_t zeros[] = {0, 0, 0, 0, 0, 0, 0, 0};
  CHECK_EQ(roar::threads_for(zeros, 8, 8), 4);
  CHECK_EQ(roar::threads_for(nullptr, 0, 2), 2);
}

// ─── StreamChunker tests (from StreamTest.kt) ───

TEST(short_dictation_under_12s_takes_exact_single_shot_path_and_preserves_soft_edges) {
  std::vector<int16_t> pcm(roar::kRate * 8, 0);
  fill_tone(pcm, roar::kRate * 1, roar::kRate * 1 + roar::kRate / 2, 0.006);
  fill_tone(pcm, roar::kRate * 1 + roar::kRate / 2, roar::kRate * 5, 0.12);
  fill_tone(pcm, roar::kRate * 5, roar::kRate * 5 + roar::kRate / 2, 0.006);

  roar::Chunker chunker;
  auto emitted = feed_all(chunker, pcm);
  CHECK_EQ(emitted.size(), 0);
  roar_finish done{};
  chunker.finish(true, done);
  CHECK_EQ(done.kind, ROAR_FINISH_SINGLE);

  roar::SpeechEdges edges;
  const int32_t block = roar::kRate / 20;
  for (int32_t pos = 0; pos < static_cast<int32_t>(pcm.size()); pos += block) {
    int32_t n = std::min(block, static_cast<int32_t>(pcm.size()) - pos);
    double e = 0.0;
    for (int32_t i = pos; i < pos + n; ++i) {
      double s = static_cast<double>(pcm[static_cast<size_t>(i)]);
      e += s * s;
    }
    edges.block(pos, n, std::sqrt(e / n) / 32768.0 > 0.004);
  }
  int32_t s0 = 0, s1 = 0;
  CHECK(edges.heard(static_cast<int32_t>(pcm.size()), true, s0, s1));
  int32_t kept = s1 - s0;
  CHECK_EQ(done.start, s0);
  CHECK_EQ(done.end, s1);
  CHECK_EQ(done.audio_ms, static_cast<int64_t>(kept) * 1000 / roar::kRate);

  std::vector<float> got(roar::piece_samples(done.start, done.end));
  CHECK(roar::pcm16_to_float(pcm.data(), done.start, done.end, got.data(), got.size()));
  std::vector<float> expected(std::max<size_t>(static_cast<size_t>(kept), roar::kMinPadSamples), 0.0f);
  for (int32_t i = 0; i < kept; ++i) expected[static_cast<size_t>(i)] = pcm[static_cast<size_t>(s0 + i)] / 32768.0f;
  CHECK_EQ(got.size(), expected.size());
  for (size_t i = 0; i < got.size(); ++i) CHECK_EQ(got[i], expected[i]);
}

TEST(cpu_only_chunker_waits_until_30s) {
  std::vector<int16_t> pcm(roar::kRate * 20, 0);
  fill_tone(pcm, roar::kRate, roar::kRate * 8, 0.12);
  roar_chunker_params p = roar::Chunker::default_params();
  p.min_ms = 30000;
  roar::Chunker chunker(p);
  CHECK(feed_all(chunker, pcm).empty());
  roar_finish done{};
  chunker.finish(false, done);
  CHECK_EQ(done.kind, ROAR_FINISH_SINGLE);
}

TEST(describe_says_why_no_background_piece_was_cut) {
  std::vector<int16_t> short_pcm(roar::kRate * 8, 0);
  fill_tone(short_pcm, 0, static_cast<int32_t>(short_pcm.size()), 0.08);
  roar::Chunker c1;
  CHECK(feed_all(c1, short_pcm).empty());
  roar_finish fin{};
  c1.finish(false, fin);
  std::string d1 = c1.describe();
  CHECK_MSG(d1.rfind("no background piece (shorter than 12 s)", 0) == 0, d1);

  std::vector<int16_t> steady(roar::kRate * 25, 0);
  fill_tone(steady, 0, static_cast<int32_t>(steady.size()), 0.08);
  roar::Chunker c2;
  CHECK(feed_all(c2, steady).empty());
  c2.finish(false, fin);
  std::string d2 = c2.describe();
  CHECK_MSG(d2.rfind("no background piece (no pause of 350 ms after 12 s)", 0) == 0 &&
                d2.find("recorded=25.0s") != std::string::npos,
            d2);

  std::vector<int16_t> paused(roar::kRate * 20, 0);
  fill_tone(paused, 0, roar::kRate * 13, 0.08);
  fill_tone(paused, roar::kRate * 13 + roar::kRate / 2, static_cast<int32_t>(paused.size()), 0.08);
  roar::Chunker c3;
  CHECK_EQ(feed_all(c3, paused).size(), 1);
  c3.finish(false, fin);
  std::string d3 = c3.describe();
  CHECK_MSG(d3.rfind("background pieces: ", 0) == 0 && d3.find("cuts=1 (pause=1 edge=0)") != std::string::npos, d3);
}

TEST(describe_uses_dot_and_half_up_regardless_of_locale) {
  // 4000 samples = 0.25 s -> Java String.format(Locale.US, "%.1f", 0.25) = "0.3"
  std::vector<int16_t> pcm(4000, 0);
  roar::Chunker c;
  feed_all(c, pcm);
  const char *prev = std::setlocale(LC_NUMERIC, nullptr);
  std::string saved = prev ? prev : "C";
  std::setlocale(LC_NUMERIC, "de_DE.UTF-8"); // may fail if not installed; still harmless
  std::string d = c.describe();
  std::setlocale(LC_NUMERIC, saved.c_str());
  CHECK_MSG(d.find("recorded=0.3s") != std::string::npos, d);
  CHECK_MSG(d.find(',') != d.find("recorded=0"), d);
  CHECK_MSG(d.find("quiet_thresh=0.0100") != std::string::npos, d);
}

TEST(silence_and_clicks_emit_no_chunks_and_finish_silent) {
  std::vector<int16_t> quiet(roar::kRate * 15, 0);
  roar::Chunker c1;
  CHECK_EQ(feed_all(c1, quiet).size(), 0);
  roar_finish f{};
  c1.finish(false, f);
  CHECK_EQ(f.kind, ROAR_FINISH_SILENT);
  c1.finish(true, f);
  CHECK_EQ(f.kind, ROAR_FINISH_SILENT);

  std::vector<int16_t> clicks(roar::kRate * 16, 0);
  for (int32_t s : {1, 4, 7, 10, 13}) fill_tone(clicks, s * roar::kRate, s * roar::kRate + roar::kRate / 20, 0.2);
  roar::Chunker c2;
  CHECK_EQ(feed_all(c2, clicks).size(), 0);
  c2.finish(true, f);
  CHECK_EQ(f.kind, ROAR_FINISH_SILENT);

  std::vector<int16_t> late(roar::kRate * 36, 0);
  fill_tone(late, roar::kRate * 32, roar::kRate * 36, 0.12);
  roar::Chunker c3;
  CHECK_EQ(feed_all(c3, late).size(), 0);
  c3.finish(true, f);
  CHECK_EQ(f.kind, ROAR_FINISH_SINGLE);
  CHECK(f.audio_ms >= 4000 && f.audio_ms <= 5000);
}

TEST(pause_after_12s_cuts_cleanly_with_zero_overlap_and_skips_silent_tail) {
  std::vector<int16_t> pcm(roar::kRate * 20, 0);
  fill_tone(pcm, 0, roar::kRate * 13, 0.10);
  fill_tone(pcm, roar::kRate * 13 + roar::kRate * 6 / 10, roar::kRate * 18, 0.10);

  roar::Chunker chunker;
  auto emitted = feed_all(chunker, pcm);
  CHECK_EQ(emitted.size(), 1);
  CHECK_EQ(emitted[0].reason, ROAR_CUT_PAUSE);
  CHECK_EQ(emitted[0].has_overlap, 0);
  CHECK(emitted[0].end >= roar::kRate * 13 && emitted[0].end <= roar::kRate * 13 + roar::kRate / 2);

  roar_finish done{};
  chunker.finish(true, done);
  CHECK_EQ(done.kind, ROAR_FINISH_STREAMED);
  CHECK_EQ(done.has_tail, 1);
  CHECK_EQ(done.tail.reason, ROAR_CUT_STOP);
  CHECK_EQ(done.tail.has_overlap, 0);
  CHECK_EQ(done.tail.start, emitted[0].end);
}

TEST(trailing_pause_right_before_stop_skips_empty_tail) {
  std::vector<int16_t> pcm(roar::kRate * 15, 0);
  fill_tone(pcm, 0, roar::kRate * 13, 0.10);
  roar::Chunker chunker;
  CHECK_EQ(feed_all(chunker, pcm).size(), 1);
  roar_finish done{};
  chunker.finish(true, done);
  CHECK_EQ(done.kind, ROAR_FINISH_STREAMED);
  CHECK_EQ(done.has_tail, 0);
}

TEST(adaptive_noise_floor_still_detects_pauses_in_noisy_room) {
  std::vector<int16_t> pcm(roar::kRate * 22, 0);
  fill_tone(pcm, 0, static_cast<int32_t>(pcm.size()), 0.025);
  fill_tone(pcm, 0, roar::kRate * 14, 0.14);
  fill_tone(pcm, roar::kRate * 14 + roar::kRate * 7 / 10, roar::kRate * 20, 0.14);

  roar::Chunker chunker;
  auto emitted = feed_all(chunker, pcm);
  CHECK_EQ(emitted.size(), 1);
  CHECK_EQ(emitted[0].reason, ROAR_CUT_PAUSE);
  CHECK(emitted[0].end >= roar::kRate * 14 && emitted[0].end <= roar::kRate * 15);
}

TEST(continuous_speech_hits_30s_safety_valve_with_1s_overlap_and_handles_60s_cap) {
  std::vector<int16_t> pcm(roar::kCapSamples, 0);
  fill_tone(pcm, 0, roar::kCapSamples, 0.12);
  fill_tone(pcm, roar::kRate * 27 + roar::kRate / 2, roar::kRate * 27 + roar::kRate * 7 / 10, 0.02);

  roar::Chunker chunker;
  auto emitted = feed_all(chunker, pcm);
  CHECK(emitted.size() >= 2);
  CHECK_EQ(emitted[0].reason, ROAR_CUT_EDGE);
  CHECK_EQ(emitted[0].has_overlap, 0);
  CHECK(emitted[0].end >= roar::kRate * 27 && emitted[0].end <= roar::kRate * 28);
  CHECK_EQ(emitted[1].start, emitted[0].end - roar::kRate);
  CHECK_EQ(emitted[1].has_overlap, 1);
  CHECK_EQ(emitted[1].reason, ROAR_CUT_EDGE);

  roar_finish done{};
  chunker.finish(false, done);
  CHECK_EQ(done.kind, ROAR_FINISH_STREAMED);
  CHECK_EQ(done.has_tail, 1);
  CHECK_EQ(done.tail.has_overlap, 1);
  CHECK_EQ(done.tail.reason, ROAR_CUT_STOP);
  CHECK(done.audio_ms >= 59000 && done.audio_ms <= 60000);
}

TEST(capture_detects_muted_microphone_and_computes_level) {
  // 1.0 s of exact zeros triggers muted on the 20th 50 ms block without feeding it.
  std::vector<int16_t> zeros(roar::kRate * 2, 0);
  roar::Chunker c;
  const int32_t block = roar::kRate / 20;
  for (int32_t b = 0; b < 19; ++b) {
    roar_block out{};
    c.capture(zeros.data(), b * block, block, out);
    CHECK_EQ(out.muted, 0);
    CHECK_EQ(out.rms, 0.0);
    CHECK_EQ(out.level, 0.0f);
    CHECK_EQ(out.has_piece, 0);
  }
  roar_block muted_out{};
  c.capture(zeros.data(), 19 * block, block, muted_out);
  CHECK_EQ(muted_out.muted, 1);
  CHECK_EQ(c.total_samples(), 19 * block); // 20th block was not fed

  // A single non-zero sample in block 0 prevents muted forever, even followed by >1s of zeros.
  std::vector<int16_t> live(roar::kRate * 2, 0);
  live[5] = 1;
  roar::Chunker c2;
  for (int32_t b = 0; b < 40; ++b) {
    roar_block out{};
    c2.capture(live.data(), b * block, block, out);
    CHECK_EQ(out.muted, 0);
  }
  CHECK_EQ(c2.total_samples(), roar::kRate * 2);
}

TEST(offline_split_gives_no_empty_piece_and_pads_short_ones) {
  CHECK_EQ(roar::split_offline(nullptr, 0).size(), 0);

  // Under 1.1 s: padded with zeros, while start and end stay those of the recording.
  const std::vector<float> blip(1600, 0.25f);
  auto padded = roar::split_offline(blip.data(), blip.size());
  CHECK_EQ(padded.size(), 1);
  CHECK_EQ(padded.at(0).piece.start, 0);
  CHECK_EQ(padded.at(0).piece.end, 1600);
  CHECK_EQ(padded.at(0).count, static_cast<size_t>(roar::kMinPadSamples));
  CHECK(padded.at(0).pcm[1599] == 0.25f);
  bool zeros = true;
  for (size_t i = blip.size(); i < padded.at(0).count; ++i) zeros = zeros && padded.at(0).pcm[i] == 0.0f;
  CHECK(zeros);

  // Exactly 1.1 s is long enough: not copied.
  const std::vector<float> enough(static_cast<size_t>(roar::kMinPadSamples), 0.25f);
  CHECK(roar::split_offline(enough.data(), enough.size()).at(0).pcm == enough.data());
}

TEST(offline_split_keeps_short_audio_single_and_cuts_long_audio) {
  // <= 30 s stays 1 exact unmodified piece pointing directly into input
  std::vector<float> short_pcm(roar::kRate * 25);
  for (size_t i = 0; i < short_pcm.size(); ++i) {
    short_pcm[i] = static_cast<float>(std::sin(2.0 * kPi * 440.0 * static_cast<double>(i) / roar::kRate) * 0.1);
  }
  auto single = roar::split_offline(short_pcm.data(), short_pcm.size());
  CHECK_EQ(single.size(), 1);
  CHECK_EQ(single.at(0).piece.reason, ROAR_CUT_STOP);
  CHECK_EQ(single.at(0).piece.has_overlap, 0);
  CHECK_EQ(single.at(0).count, short_pcm.size());
  CHECK(single.at(0).pcm == short_pcm.data());

  // 45 s with pauses at 14.0..14.6 s and 29.0..29.6 s cuts into 3 <= 30 s pieces
  std::vector<float> long_pause(roar::kRate * 45, 0.0f);
  for (int32_t i = 0; i < roar::kRate * 14; ++i)
    long_pause[static_cast<size_t>(i)] = static_cast<float>(std::sin(2.0 * kPi * 440.0 * i / roar::kRate) * 0.12);
  for (int32_t i = roar::kRate * 14 + roar::kRate * 6 / 10; i < roar::kRate * 29; ++i)
    long_pause[static_cast<size_t>(i)] = static_cast<float>(std::sin(2.0 * kPi * 440.0 * i / roar::kRate) * 0.12);
  for (int32_t i = roar::kRate * 29 + roar::kRate * 6 / 10; i < roar::kRate * 45; ++i)
    long_pause[static_cast<size_t>(i)] = static_cast<float>(std::sin(2.0 * kPi * 440.0 * i / roar::kRate) * 0.12);
  auto pause_pieces = roar::split_offline(long_pause.data(), long_pause.size());
  CHECK_EQ(pause_pieces.size(), 3);
  CHECK_EQ(pause_pieces.at(0).piece.reason, ROAR_CUT_PAUSE);
  CHECK_EQ(pause_pieces.at(1).piece.reason, ROAR_CUT_PAUSE);
  CHECK_EQ(pause_pieces.at(2).piece.reason, ROAR_CUT_STOP);
  for (size_t i = 0; i < pause_pieces.size(); ++i) CHECK(pause_pieces.at(i).count <= static_cast<size_t>(roar::kMaxPieceSamples));

  // 40 s continuous speech cuts at 30 s safety valve with 1 s overlap
  std::vector<float> cont(roar::kRate * 40);
  for (size_t i = 0; i < cont.size(); ++i) {
    cont[i] = static_cast<float>(std::sin(2.0 * kPi * 440.0 * static_cast<double>(i) / roar::kRate) * 0.12);
  }
  auto edge_pieces = roar::split_offline(cont.data(), cont.size());
  CHECK_EQ(edge_pieces.size(), 2);
  CHECK_EQ(edge_pieces.at(0).piece.reason, ROAR_CUT_EDGE);
  CHECK_EQ(edge_pieces.at(0).piece.has_overlap, 0);
  CHECK_EQ(edge_pieces.at(1).piece.reason, ROAR_CUT_STOP);
  CHECK_EQ(edge_pieces.at(1).piece.has_overlap, 1);
  CHECK_EQ(edge_pieces.at(1).piece.start, edge_pieces.at(0).piece.end - roar::kRate);

  // 36 s audio with 32 s leading silence + 4 s speech trims to a single <= 30 s piece (int16-derived)
  std::vector<float> late_speech(roar::kRate * 36, 0.0f);
  for (int32_t i = roar::kRate * 32; i < roar::kRate * 36; ++i) {
    late_speech[static_cast<size_t>(i)] = static_cast<float>(std::sin(2.0 * kPi * 440.0 * i / roar::kRate) * 0.12);
  }
  auto late_pieces = roar::split_offline(late_speech.data(), late_speech.size(), true);
  CHECK_EQ(late_pieces.size(), 1);
  CHECK(late_pieces.at(0).count <= static_cast<size_t>(roar::kMaxPieceSamples));

  // 40 s of sub-threshold quiet audio splits into <= 30 s windows
  std::vector<float> quiet_long(roar::kRate * 40, 0.0005f);
  auto quiet_pieces = roar::split_offline(quiet_long.data(), quiet_long.size(), false);
  CHECK_EQ(quiet_pieces.size(), 2);
  for (size_t i = 0; i < quiet_pieces.size(); ++i) CHECK(quiet_pieces.at(i).count <= static_cast<size_t>(roar::kMaxPieceSamples));
  CHECK_EQ(quiet_pieces.at(1).piece.has_overlap, 1);
}

ROAR_TEST_MAIN()
