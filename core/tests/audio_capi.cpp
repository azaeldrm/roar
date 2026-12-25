#include "test.h"

#include "log.h"
#include "roar.h"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

TEST(abi_version_status_names_and_string_free) {
  CHECK_EQ(ROAR_ABI_VERSION, 2);
  CHECK_EQ(roar_abi_version(), ROAR_ABI_VERSION);
  CHECK_STREQ(roar_status_name(ROAR_OK), "ok");
  CHECK_STREQ(roar_status_name(ROAR_ERR_INVALID_ARG), "invalid_arg");
  CHECK_STREQ(roar_status_name(ROAR_ERR_OOM), "oom");
  CHECK_STREQ(roar_status_name(ROAR_ERR_LOAD), "load");
  CHECK_STREQ(roar_status_name(ROAR_ERR_BACKEND), "backend");
  CHECK_STREQ(roar_status_name(ROAR_ERR_CANCELLED), "cancelled");
  CHECK_STREQ(roar_status_name(ROAR_ERR_FAILED), "failed");
  CHECK_STREQ(roar_status_name(ROAR_ERR_FORMAT), "format");
  roar_string_free(nullptr);
}

TEST(log_callback_receives_lines_and_null_drops) {
  struct Sink {
    std::vector<std::pair<roar_log_level, std::string>> lines;
  } sink;

  auto cb = [](roar_log_level lvl, const char *line, void *user) {
    auto *s = static_cast<Sink *>(user);
    s->lines.emplace_back(lvl, line);
  };

  roar_log_set(nullptr, nullptr);
  roar::log_info("dropped %d", 1);
  CHECK_EQ(sink.lines.size(), 0);

  roar_log_set(cb, &sink);
  roar::log_info("hello %d", 42);
  roar::log_warn("warn %s", "test");
  roar_log_set(nullptr, nullptr);
  roar::log_info("dropped again");

  CHECK_EQ(sink.lines.size(), 2);
  CHECK_EQ(sink.lines[0].first, ROAR_LOG_INFO);
  CHECK_EQ(sink.lines[0].second, "hello 42");
  CHECK_EQ(sink.lines[1].first, ROAR_LOG_WARN);
  CHECK_EQ(sink.lines[1].second, "warn test");
}

TEST(catalog_lists_and_finds_models_and_respects_struct_size) {
  int32_t n = roar_model_count();
  CHECK_EQ(n, 6);

  for (int32_t i = 0; i < n; ++i) {
    roar_model_info m;
    roar_model_info_init(&m);
    CHECK_EQ(roar_model_at(i, &m), ROAR_OK);
    CHECK(m.url != nullptr && m.url[0] != '\0');
  }

  roar_model_info info;
  roar_model_info_init(&info);
  CHECK_EQ(info.struct_size, sizeof(roar_model_info));
  CHECK_EQ(roar_model_at(0, &info), ROAR_OK);
  CHECK_STREQ(info.id, "whisper");
  CHECK_EQ(info.gpu, 1);
  CHECK_EQ(info.hints, 1);
  CHECK_EQ(info.strict, 0);
  CHECK_EQ(info.npu, 1);
  CHECK_EQ(info.npu_decoder, ROAR_BACKEND_GPU);
  CHECK_EQ(info.gpu_backend, ROAR_BACKEND_VULKAN);

  roar_model_info wsmall;
  roar_model_info_init(&wsmall);
  CHECK_EQ(roar_model_find("whisperSmall", &wsmall), ROAR_OK);
  CHECK_EQ(wsmall.gpu, 1);
  CHECK_EQ(wsmall.hints, 1);
  CHECK_EQ(wsmall.strict, 0);
  CHECK_EQ(wsmall.npu, 1);
  CHECK_EQ(wsmall.npu_decoder, ROAR_BACKEND_GPU);
  CHECK_EQ(wsmall.gpu_backend, ROAR_BACKEND_VULKAN);

  roar_model_info nano;
  roar_model_info_init(&nano);
  CHECK_EQ(roar_model_find("nano", &nano), ROAR_OK);
  CHECK_EQ(nano.gpu, 1);
  CHECK_EQ(nano.hints, 0);
  CHECK_EQ(nano.strict, 1);
  CHECK_EQ(nano.npu, 1);
  CHECK_EQ(nano.npu_decoder, ROAR_BACKEND_GPU);
  CHECK_EQ(nano.gpu_backend, ROAR_BACKEND_VULKAN);

  roar_model_info cohere;
  roar_model_info_init(&cohere);
  CHECK_EQ(roar_model_find("cohere2b", &cohere), ROAR_OK);
  CHECK(cohere.url != nullptr && cohere.url[0] != '\0');
  CHECK_EQ(cohere.gpu, 1);
  CHECK_EQ(cohere.hints, 1);
  CHECK_EQ(cohere.strict, 1);
  CHECK_EQ(cohere.npu, 1);
  CHECK_EQ(cohere.npu_decoder, ROAR_BACKEND_GPU);
  CHECK_EQ(cohere.gpu_backend, ROAR_BACKEND_VULKAN);

  for (const char *id : {"parakeetUltra", "parakeet110m"}) {
    roar_model_info parakeet;
    roar_model_info_init(&parakeet);
    CHECK_EQ(roar_model_find(id, &parakeet), ROAR_OK);
    CHECK_EQ(parakeet.gpu, 1);
    CHECK_EQ(parakeet.hints, 1);
    CHECK_EQ(parakeet.strict, 0);
    CHECK_EQ(parakeet.npu, 1);
    CHECK_EQ(parakeet.npu_decoder, ROAR_BACKEND_CPU);
    CHECK_EQ(parakeet.gpu_backend, ROAR_BACKEND_VULKAN);
  }

  CHECK_EQ(roar_model_at(-1, &info), ROAR_ERR_INVALID_ARG);
  CHECK_EQ(roar_model_at(n, &info), ROAR_ERR_INVALID_ARG);
  CHECK_EQ(roar_model_find("nope", &info), ROAR_ERR_INVALID_ARG);
  CHECK_EQ(roar_model_find(nullptr, &info), ROAR_ERR_INVALID_ARG);

  // Zero struct_size rejected; NULL/0 init are safe no-ops
  roar_model_info_init(nullptr);
  roar_model_info_init_sized(nullptr, sizeof(roar_model_info));
  roar_model_info zero{};
  roar_model_info_init_sized(&zero, 0);
  CHECK_EQ(roar_model_at(0, &zero), ROAR_ERR_INVALID_ARG);

  // Legacy unsized roar_model_info_init initializes only the v0.1.0 prefix and never overwrites trailing bytes.
  struct V010ModelInfo {
    size_t struct_size;
    const char *id;
    const char *name;
    const char *file_name;
    uint64_t size;
    const char *sha256;
    const char *url;
    int32_t gpu;
    int32_t hints;
    int32_t strict;
    int32_t npu;
    int32_t npu_decoder;
  };
  struct V010WithCanary {
    V010ModelInfo info;
    uint8_t canary[16];
  } legacy{};
  std::memset(legacy.canary, 0xA5, sizeof(legacy.canary));
  (roar_model_info_init)(reinterpret_cast<roar_model_info *>(&legacy.info));
  CHECK_EQ(legacy.info.struct_size, offsetof(roar_model_info, gpu_backend));
  CHECK_EQ(roar_model_at(0, reinterpret_cast<roar_model_info *>(&legacy.info)), ROAR_OK);
  CHECK_STREQ(legacy.info.id, "whisper");
  CHECK_EQ(legacy.info.npu_decoder, ROAR_BACKEND_GPU);
  for (uint8_t b : legacy.canary) CHECK_EQ(b, 0xA5);

  // Also verify gpu_backend slot itself is untouched by legacy unsized init & read.
  roar_model_info v010_slot{};
  v010_slot.gpu_backend = 0x5A5A5A5A;
  (roar_model_info_init)(&v010_slot);
  CHECK_EQ(v010_slot.gpu_backend, 0x5A5A5A5A);
  CHECK_EQ(roar_model_at(0, &v010_slot), ROAR_OK);
  CHECK_EQ(v010_slot.gpu_backend, 0x5A5A5A5A);

  // Partial struct_size must not overwrite fields past struct_size
  roar_model_info partial{};
  partial.struct_size = offsetof(roar_model_info, size);
  partial.size = 0xDEADBEEFULL;
  CHECK_EQ(roar_model_at(0, &partial), ROAR_OK);
  CHECK_STREQ(partial.id, "whisper");
  CHECK_EQ(partial.size, 0xDEADBEEFULL);
}

TEST(capi_validates_null_ranges_overflows_and_struct_sizes) {
  // Chunker params validation
  roar_chunker_params bad_p{};
  CHECK(roar_chunker_create(&bad_p) == nullptr); // struct_size == 0

  roar_chunker_params_init(&bad_p);
  bad_p.rate = 0;
  CHECK(roar_chunker_create(&bad_p) == nullptr);

  roar_chunker_params_init(&bad_p);
  bad_p.min_ms = 40000;
  bad_p.max_ms = 30000;
  CHECK(roar_chunker_create(&bad_p) == nullptr);

  // Partial input struct_size: uses defaults for omitted fields
  roar_chunker_params partial_in{};
  partial_in.struct_size = offsetof(roar_chunker_params, min_ms);
  partial_in.rate = 16000;
  partial_in.min_ms = -999; // past struct_size: must be ignored!
  roar_chunker *c = roar_chunker_create(&partial_in);
  CHECK(c != nullptr);

  // Feed validation: NULL, negative offset, negative count, overflow
  int16_t buf[16] = {};
  roar_piece piece{};
  CHECK_EQ(roar_chunker_feed(nullptr, buf, 0, 16, 0.1, &piece), 0);
  CHECK_EQ(roar_chunker_feed(c, nullptr, 0, 16, 0.1, &piece), 0);
  CHECK_EQ(roar_chunker_feed(c, buf, 0, 16, 0.1, nullptr), 0);
  CHECK_EQ(roar_chunker_feed(c, buf, -1, 16, 0.1, &piece), 0);
  CHECK_EQ(roar_chunker_feed(c, buf, 0, -5, 0.1, &piece), 0);
  CHECK_EQ(roar_chunker_feed(c, buf, INT32_MAX - 5, 10, 0.1, &piece), 0);

  // Capture validation
  roar_block blk;
  roar_block_init(&blk);
  CHECK_EQ(roar_chunker_capture(nullptr, buf, 0, 16, &blk), ROAR_ERR_INVALID_ARG);
  CHECK_EQ(roar_chunker_capture(c, nullptr, 0, 16, &blk), ROAR_ERR_INVALID_ARG);
  CHECK_EQ(roar_chunker_capture(c, buf, -1, 16, &blk), ROAR_ERR_INVALID_ARG);
  CHECK_EQ(roar_chunker_capture(c, buf, 0, -1, &blk), ROAR_ERR_INVALID_ARG);
  CHECK_EQ(roar_chunker_capture(c, buf, INT32_MAX - 5, 10, &blk), ROAR_ERR_INVALID_ARG);
  roar_block zero_blk{};
  CHECK_EQ(roar_chunker_capture(c, buf, 0, 16, &zero_blk), ROAR_ERR_INVALID_ARG);

  // Partial output block struct_size preserves canary
  roar_block partial_blk{};
  partial_blk.struct_size = offsetof(roar_block, muted);
  partial_blk.muted = 77;
  CHECK_EQ(roar_chunker_capture(c, buf, 0, 16, &partial_blk), ROAR_OK);
  CHECK_EQ(partial_blk.muted, 77);

  // Finish & speech_span & describe validation
  roar_finish fin{};
  CHECK_EQ(roar_chunker_finish(c, buf, 0, &fin), ROAR_ERR_INVALID_ARG); // struct_size == 0
  roar_finish_init(&fin);
  CHECK_EQ(roar_chunker_finish(nullptr, buf, 0, &fin), ROAR_ERR_INVALID_ARG);
  CHECK_EQ(roar_chunker_finish(c, nullptr, 0, &fin), ROAR_ERR_INVALID_ARG); // total_samples > 0
  CHECK_EQ(roar_chunker_finish(c, buf, 0, &fin), ROAR_OK);
  CHECK_EQ(fin.kind, ROAR_FINISH_SILENT);

  int32_t s = 0, e = 0;
  CHECK_EQ(roar_chunker_speech_span(nullptr, 0, &s, &e), 0);
  CHECK_EQ(roar_chunker_speech_span(c, 0, nullptr, &e), 0);
  CHECK_EQ(roar_chunker_speech_span(c, 0, &s, &e), 1);
  CHECK_EQ(s, 0);
  CHECK_EQ(e, 16);

  CHECK(roar_chunker_describe(nullptr) == nullptr);
  char *desc = roar_chunker_describe(c);
  CHECK(desc != nullptr);
  roar_string_free(desc);
  roar_chunker_free(c);
  roar_chunker_free(nullptr);

  // pcm16_to_float & piece_samples
  CHECK_EQ(roar_piece_samples(-1, 10), 0u);
  CHECK_EQ(roar_piece_samples(10, 5), 0u);
  CHECK_EQ(roar_piece_samples(0, 100), static_cast<size_t>(ROAR_MIN_PIECE_SAMPLES));
  float fbuf[4] = {};
  CHECK_EQ(roar_pcm16_to_float(buf, 5, 2, fbuf, 4), ROAR_ERR_INVALID_ARG);
  CHECK_EQ(roar_pcm16_to_float(buf, -1, 2, fbuf, 4), ROAR_ERR_INVALID_ARG);
  CHECK_EQ(roar_pcm16_to_float(nullptr, 0, 2, fbuf, 4), ROAR_ERR_INVALID_ARG);
  CHECK_EQ(roar_pcm16_to_float(buf, 0, 5, fbuf, 4), ROAR_ERR_INVALID_ARG);
  CHECK_EQ(roar_pcm16_to_float(buf, 0, 2, nullptr, 4), ROAR_ERR_INVALID_ARG);

  // split & pieces
  roar_pieces *ps = nullptr;
  CHECK_EQ(roar_split(nullptr, 10, 0, &ps), ROAR_ERR_INVALID_ARG);
  CHECK_EQ(roar_split(fbuf, 4, 0, nullptr), ROAR_ERR_INVALID_ARG);
  CHECK_EQ(roar_pieces_count(nullptr), 0);
  CHECK_EQ(roar_pieces_get(nullptr, 0, &piece, nullptr, nullptr), ROAR_ERR_INVALID_ARG);
  CHECK_EQ(roar_split(fbuf, 4, 0, &ps), ROAR_OK);
  CHECK_EQ(roar_pieces_count(ps), 1);
  CHECK_EQ(roar_pieces_get(ps, -1, &piece, nullptr, nullptr), ROAR_ERR_INVALID_ARG);
  CHECK_EQ(roar_pieces_get(ps, 1, &piece, nullptr, nullptr), ROAR_ERR_INVALID_ARG);
  size_t padded = 0;
  CHECK_EQ(roar_pieces_get(ps, 0, &piece, nullptr, &padded), ROAR_OK);
  CHECK_EQ(piece.end, 4);
  CHECK_EQ(padded, static_cast<size_t>(ROAR_MIN_PIECE_SAMPLES));
  roar_pieces_free(ps);
  CHECK_EQ(roar_split(nullptr, 0, 0, &ps), ROAR_OK);
  CHECK_EQ(roar_pieces_count(ps), 0);
  roar_pieces_free(ps);
  roar_pieces_free(nullptr);

  // merge_texts NULL
  CHECK(roar_merge_texts(nullptr, "b", 0, nullptr) == nullptr);
  CHECK(roar_merge_texts("a", nullptr, 0, nullptr) == nullptr);
  char *m = roar_merge_texts("hello,", "World", 0, nullptr);
  CHECK(m != nullptr);
  CHECK_STREQ(m, "hello, world");
  roar_string_free(m);

  // wav NULL / small capacity
  CHECK_EQ(roar_wav_read(nullptr, 0, fbuf, 4, nullptr, 0), ROAR_ERR_INVALID_ARG);
  CHECK_EQ(roar_wav_write_pcm16(nullptr, 4, reinterpret_cast<uint8_t *>(buf), 100), ROAR_ERR_INVALID_ARG);
  CHECK_EQ(roar_wav_write_pcm16(fbuf, 4, nullptr, 100), ROAR_ERR_INVALID_ARG);
  CHECK_EQ(roar_wav_write_pcm16(fbuf, 4, reinterpret_cast<uint8_t *>(buf), 10), ROAR_ERR_INVALID_ARG);
}

ROAR_TEST_MAIN()
