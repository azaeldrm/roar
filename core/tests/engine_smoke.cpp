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

ROAR_TEST_MAIN()
