// Smoke test against the real roar shared library using ROAR_TEST_MODEL and ROAR_TEST_WAV.
// Skipped (passes) when either environment variable is unset.
#include "roar.h"
#include "test.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

TEST(real_model_smoke) {
    const char *model_path = std::getenv("ROAR_TEST_MODEL");
    const char *wav_path = std::getenv("ROAR_TEST_WAV");
    if (!model_path || !model_path[0] || !wav_path || !wav_path[0]) {
        std::fprintf(stdout, "SKIP: set ROAR_TEST_MODEL and ROAR_TEST_WAV to run real smoke test\n");
        return;
    }

    std::ifstream in(wav_path, std::ios::binary | std::ios::ate);
    CHECK_MSG(in.good(), "could not open ROAR_TEST_WAV");
    const std::streamsize sz = in.tellg();
    CHECK(sz > 0);
    in.seekg(0);
    std::vector<uint8_t> wav(static_cast<size_t>(sz));
    CHECK(in.read(reinterpret_cast<char *>(wav.data()), sz).good());

    char err[256] = {};
    const int64_t n = roar_wav_samples(wav.data(), wav.size(), err, sizeof(err));
    CHECK_MSG(n > 0, err);
    std::vector<float> pcm(static_cast<size_t>(n));
    CHECK_EQ(roar_wav_read(wav.data(), wav.size(), pcm.data(), pcm.size(), err, sizeof(err)), ROAR_OK);

    roar_engine_params ep;
    roar_engine_params_init(&ep);
    ep.model_path = model_path;
    ep.backend = ROAR_BACKEND_CPU;
    ep.threads = 4;

    roar_engine *eng = nullptr;
    const char *detail = nullptr;
    CHECK_EQ(roar_engine_load(&ep, &eng, &detail), ROAR_OK);
    CHECK(eng != nullptr);

    roar_run_params rp;
    roar_run_params_init(&rp);
    roar_result *res = nullptr;
    CHECK_EQ(roar_transcribe(eng, pcm.data(), pcm.size(), &rp, &res), ROAR_OK);
    CHECK(res != nullptr);
    const char *text = roar_result_text(res);
    CHECK(text != nullptr && text[0] != '\0');
    CHECK_STREQ(roar_result_detail(res), "ok");
    const roar_timings tm = roar_result_timings(res);
    CHECK(tm.total_ms > 0.0);
    roar_result_free(res);

    // Regression check: realistic comma-separated identifier hints must also produce clean non-empty text.
    rp.hints = "AgentScreen.tsx, Composer.tsx, voice.ts, ModelPin.kt, RoarVoiceModule.kt, grafana, roar, homelab";
    res = nullptr;
    CHECK_EQ(roar_transcribe(eng, pcm.data(), pcm.size(), &rp, &res), ROAR_OK);
    CHECK(res != nullptr);
    const char *hinted_text = roar_result_text(res);
    CHECK(hinted_text != nullptr && hinted_text[0] != '\0');
    CHECK_STREQ(roar_result_detail(res), "ok");

    roar_result_free(res);
    roar_engine_free(eng);
}

TEST(real_model_vulkan_smoke) {
    const char *model_path = std::getenv("ROAR_TEST_VULKAN_MODEL");
    if (!model_path || !model_path[0]) {
        std::fprintf(stdout, "SKIP: set ROAR_TEST_VULKAN_MODEL to run real Vulkan smoke test\n");
        return;
    }

    const char *wav_path = std::getenv("ROAR_TEST_VULKAN_WAV");
    if (!wav_path || !wav_path[0]) wav_path = std::getenv("ROAR_TEST_WAV");

    std::vector<float> pcm;
    bool has_speech_wav = false;
    if (wav_path && wav_path[0]) {
        std::ifstream in(wav_path, std::ios::binary | std::ios::ate);
        CHECK_MSG(in.good(), "could not open ROAR_TEST_WAV / ROAR_TEST_VULKAN_WAV");
        const std::streamsize sz = in.tellg();
        CHECK(sz > 0);
        in.seekg(0);
        std::vector<uint8_t> wav(static_cast<size_t>(sz));
        CHECK(in.read(reinterpret_cast<char *>(wav.data()), sz).good());

        char err[256] = {};
        const int64_t n = roar_wav_samples(wav.data(), wav.size(), err, sizeof(err));
        CHECK_MSG(n > 0, err);
        pcm.resize(static_cast<size_t>(n));
        CHECK_EQ(roar_wav_read(wav.data(), wav.size(), pcm.data(), pcm.size(), err, sizeof(err)), ROAR_OK);
        has_speech_wav = true;
    } else {
        pcm.assign(ROAR_SAMPLE_RATE * 2, 0.0f);
    }

    roar_engine_params ep;
    roar_engine_params_init(&ep);
    ep.model_path = model_path;
    ep.backend = ROAR_BACKEND_VULKAN;
    ep.threads = 4;
    const char *cache_dir = std::getenv("ROAR_TEST_VULKAN_CACHE_DIR");
    if (cache_dir && cache_dir[0]) ep.pipeline_cache_dir = cache_dir;

    roar_engine *eng = nullptr;
    const char *detail = nullptr;
    CHECK_EQ(roar_engine_load(&ep, &eng, &detail), ROAR_OK);
    CHECK(eng != nullptr);
    CHECK_EQ(roar_engine_backend(eng), ROAR_BACKEND_VULKAN);
    CHECK_EQ(roar_engine_decoder_backend(eng), ROAR_BACKEND_VULKAN);

    roar_run_params rp;
    roar_run_params_init(&rp);
    roar_result *res = nullptr;
    CHECK_EQ(roar_transcribe(eng, pcm.data(), pcm.size(), &rp, &res), ROAR_OK);
    CHECK(res != nullptr);
    CHECK_STREQ(roar_result_detail(res), "ok");
    const char *text = roar_result_text(res);
    CHECK(text != nullptr);
    if (has_speech_wav) CHECK(text[0] != '\0');
    const roar_timings tm = roar_result_timings(res);
    CHECK(tm.total_ms > 0.0);
    // Log timings only (never spoken text).
    std::fprintf(stdout,
                 "vulkan smoke: backend=%d decoder=%d mel_ms=%.1f encode_ms=%.1f decode_ms=%.1f total_ms=%.1f\n",
                 static_cast<int>(roar_engine_backend(eng)),
                 static_cast<int>(roar_engine_decoder_backend(eng)),
                 tm.mel_ms, tm.encode_ms, tm.decode_ms, tm.total_ms);

    roar_result_free(res);
    roar_engine_free(eng);
}

ROAR_TEST_MAIN()
