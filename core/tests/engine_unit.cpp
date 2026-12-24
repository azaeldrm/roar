#include "roar.h"
#include "test.h"
#include "transcribe.h"

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <new>
#include <string>
#include <vector>

namespace fake_tc {

struct DeviceSpec {
    transcribe_device_type type;
    std::string name;
    std::string desc;
    std::string kind = "";
};

struct LoadCall {
    transcribe_backend_request backend = TRANSCRIBE_BACKEND_CPU;
    transcribe_device_t device = nullptr;
    transcribe_backend_request decoder_backend = TRANSCRIBE_BACKEND_AUTO;
    transcribe_device_t decoder_device = nullptr;
};

struct RunCall {
    int n_samples = 0;
    bool has_prompt = false;
    std::string prompt;
    std::vector<std::string> vocab;
    bool has_language = false;
    std::string language;
    transcribe_timestamp_kind timestamps = TRANSCRIBE_TIMESTAMPS_AUTO;
};

struct RunPlan {
    transcribe_status status = TRANSCRIBE_OK;
    bool has_text = true;
    std::string text;
    std::string detected_lang;
    double mel_ms = 1.0;
    double encode_ms = 2.0;
    double decode_ms = 3.0;
    bool poll_abort = true;
    std::function<void()> before_abort_poll;
    std::function<void()> after_run;
};

struct State {
    bool log_silenced = false;
    std::vector<DeviceSpec> devices;
    transcribe_status load_status = TRANSCRIBE_OK;
    transcribe_status session_status = TRANSCRIBE_OK;
    std::deque<transcribe_status> load_plans;
    std::deque<transcribe_status> session_plans;
    bool model_supports_vocab = false;
    bool model_is_whisper = false;
    bool out_of_memory_on_load = false; // finding a device or keeping the DSP folder allocates
    bool throw_on_load = false;
    bool throw_on_session_free = false;
    bool throw_on_model_free = false;

    int load_calls = 0;
    std::vector<LoadCall> load_history;
    std::string last_load_path;
    transcribe_backend_request last_load_backend = TRANSCRIBE_BACKEND_CPU;
    transcribe_device_t last_load_device = nullptr;
    transcribe_backend_request last_decoder_backend = TRANSCRIBE_BACKEND_AUTO;
    transcribe_device_t last_decoder_device = nullptr;
    int dsp_dir_set_calls = 0;
    std::string last_dsp_dir;
    bool last_dsp_dir_was_null = false;
    std::string env_vk_cache_at_discover;
    std::string env_vk_priority_at_discover;
    int last_n_threads = 0;
    int models_alive = 0;
    int sessions_alive = 0;
    int session_free_calls = 0;
    int model_free_calls = 0;

    std::deque<RunPlan> run_plans;
    std::vector<RunCall> run_calls;
    bool abort_callback_set = false;
};

State &state();
void reset();

}  // namespace fake_tc

namespace {

fake_tc::RunPlan make_plan(transcribe_status status, bool has_text, std::string text,
                           std::string lang = "", double mel = 1.0, double enc = 2.0, double dec = 3.0) {
    fake_tc::RunPlan p;
    p.status = status;
    p.has_text = has_text;
    p.text = std::move(text);
    p.detected_lang = std::move(lang);
    p.mel_ms = mel;
    p.encode_ms = enc;
    p.decode_ms = dec;
    return p;
}

roar_engine *must_load(bool vocab = false, bool is_whisper = false) {
    fake_tc::state().model_supports_vocab = vocab;
    fake_tc::state().model_is_whisper = is_whisper;
    roar_engine_params p;
    roar_engine_params_init(&p);
    p.model_path = "/tmp/fake.gguf";
    p.threads = 4;
    roar_engine *eng = nullptr;
    const char *detail = nullptr;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_OK);
    CHECK(eng != nullptr);
    CHECK_STREQ(detail, "ok");
    return eng;
}

// Builds a sine wave at 440 Hz (amplitude 0.3, well above voice_rms) with optional silence pause.
std::vector<float> make_speech(size_t samples) {
    std::vector<float> v(samples);
    for (size_t i = 0; i < samples; ++i) {
        v[i] = 0.3f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / 16000.0f);
    }
    return v;
}

}  // namespace

TEST(null_and_struct_size_handling) {
    fake_tc::reset();
    roar_engine_params_init(nullptr);
    roar_engine_params_init_sized(nullptr, sizeof(roar_engine_params));
    roar_run_params_init(nullptr);
    roar_engine_free(nullptr);
    roar_canceller_free(nullptr);
    roar_cancel(nullptr, 1);
    roar_result_free(nullptr);
    CHECK_EQ(roar_engine_backend(nullptr), ROAR_BACKEND_CPU);
    CHECK_EQ(roar_engine_decoder_backend(nullptr), ROAR_BACKEND_CPU);
    CHECK(roar_result_text(nullptr) == nullptr);
    CHECK(roar_result_language(nullptr) == nullptr);
    CHECK(roar_result_detail(nullptr) == nullptr);
    const roar_timings z = roar_result_timings(nullptr);
    CHECK_EQ(z.mel_ms, 0.0);
    CHECK_EQ(z.encode_ms, 0.0);
    CHECK_EQ(z.decode_ms, 0.0);
    CHECK_EQ(z.total_ms, 0.0);

    roar_engine *eng = nullptr;
    const char *detail = nullptr;
    CHECK_EQ(roar_engine_load(nullptr, &eng, &detail), ROAR_ERR_INVALID_ARG);
    CHECK(eng == nullptr);
    CHECK_STREQ(detail, "invalid argument");

    roar_engine_params p;
    roar_engine_params_init(&p);
    CHECK_EQ(p.struct_size, sizeof(roar_engine_params));
    p.model_path = "/tmp/m.gguf";
    CHECK_EQ(roar_engine_load(&p, nullptr, &detail), ROAR_ERR_INVALID_ARG);

    p.struct_size = 0;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_INVALID_ARG);
    p.struct_size = sizeof(size_t) - 1;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_INVALID_ARG);
    p.struct_size = sizeof(size_t); // omits model_path
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_INVALID_ARG);

    // v0.1.0-layout roar_engine_params followed by canary/poison bytes:
    // legacy unsized roar_engine_params_init must not overflow into canary, and roar_engine_load must not read past struct_size.
    struct V010EngineParams {
        size_t struct_size;
        const char *model_path;
        int32_t backend;
        int32_t threads;
        int32_t decoder_backend;
        const char *dsp_lib_dir;
    };
    struct V010WithCanary {
        V010EngineParams params;
        uint8_t canary[32];
    } legacy{};
    std::memset(legacy.canary, 0xCC, sizeof(legacy.canary));
    (roar_engine_params_init)(reinterpret_cast<roar_engine_params *>(&legacy.params));
    CHECK_EQ(legacy.params.struct_size, sizeof(V010EngineParams));
    CHECK_EQ(legacy.params.backend, ROAR_BACKEND_CPU);
    CHECK_EQ(legacy.params.threads, 4);
    CHECK_EQ(legacy.params.decoder_backend, ROAR_BACKEND_CPU);
    for (uint8_t b : legacy.canary) CHECK_EQ(b, 0xCC);
    legacy.params.model_path = "/tmp/m.gguf";
    CHECK_EQ(roar_engine_load(reinterpret_cast<const roar_engine_params *>(&legacy.params), &eng, &detail), ROAR_OK);
    CHECK(eng != nullptr);
    CHECK_EQ(roar_engine_backend(eng), ROAR_BACKEND_CPU);
    CHECK_EQ(roar_engine_decoder_backend(eng), ROAR_BACKEND_CPU);
    roar_engine_free(eng);

    // Larger struct_size (newer caller) is accepted.
    struct LargerEngineParams {
        roar_engine_params base;
        int extra_field;
    } larger{};
    roar_engine_params_init(&larger.base);
    larger.base.struct_size = sizeof(larger);
    larger.base.model_path = "/tmp/m.gguf";
    CHECK_EQ(roar_engine_load(&larger.base, &eng, &detail), ROAR_OK);
    CHECK(eng != nullptr);

    // Partial roar_run_params: accepts smaller struct_size and ignores garbage fields past struct_size.
    float buf[4] = {0.1f, 0.2f, 0.3f, 0.4f};
    roar_result *res = nullptr;
    roar_run_params partial_rp{};
    partial_rp.struct_size = offsetof(roar_run_params, language);
    partial_rp.hints = "Roar";
    // Poison fields past struct_size; must never be dereferenced.
    partial_rp.language = reinterpret_cast<const char *>(static_cast<uintptr_t>(0x1));
    partial_rp.canceller = reinterpret_cast<roar_canceller *>(static_cast<uintptr_t>(0x1));
    partial_rp.job = 999;
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_OK, true, "ok", "en"));
    CHECK_EQ(roar_transcribe(eng, buf, 4, &partial_rp, &res), ROAR_OK);
    CHECK_STREQ(roar_result_text(res), "ok");
    CHECK_EQ(fake_tc::state().run_calls.size(), 1u);
    CHECK_STREQ(fake_tc::state().run_calls[0].prompt.c_str(), "Roar.");
    CHECK(!fake_tc::state().run_calls[0].has_language);
    roar_result_free(res);

    // Bad transcribe arguments
    CHECK_EQ(roar_transcribe(nullptr, buf, 4, nullptr, &res), ROAR_ERR_INVALID_ARG);
    CHECK_EQ(roar_transcribe(eng, nullptr, 4, nullptr, &res), ROAR_ERR_INVALID_ARG);
    CHECK_EQ(roar_transcribe(eng, buf, 0, nullptr, &res), ROAR_ERR_INVALID_ARG);
    CHECK_EQ(roar_transcribe(eng, buf, 4, nullptr, nullptr), ROAR_ERR_INVALID_ARG);

    roar_run_params rp{};
    rp.struct_size = 0;
    CHECK_EQ(roar_transcribe(eng, buf, 4, &rp, &res), ROAR_ERR_INVALID_ARG);
    CHECK_EQ(roar_transcribe_long(eng, buf, 4, 0, &rp, &res), ROAR_ERR_INVALID_ARG);
    CHECK_EQ(roar_transcribe_long(nullptr, buf, 4, 0, nullptr, &res), ROAR_ERR_INVALID_ARG);
    CHECK_EQ(roar_transcribe_long(eng, nullptr, 4, 0, nullptr, &res), ROAR_ERR_INVALID_ARG);
    CHECK_EQ(roar_transcribe_long(eng, buf, 0, 0, nullptr, &res), ROAR_ERR_INVALID_ARG);
    CHECK_EQ(roar_transcribe_long(eng, buf, 4, 0, nullptr, nullptr), ROAR_ERR_INVALID_ARG);

    roar_engine_free(eng);
    CHECK_EQ(fake_tc::state().models_alive, 0);
    CHECK_EQ(fake_tc::state().sessions_alive, 0);
}

TEST(load_failures_oom_and_thread_clamping) {
    fake_tc::reset();
    roar_engine_params p;
    roar_engine_params_init(&p);
    p.model_path = "";
    roar_engine *eng = nullptr;
    const char *detail = nullptr;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_INVALID_ARG);

    p.model_path = "/tmp/m.gguf";
    fake_tc::state().load_status = TRANSCRIBE_ERR_OOM;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_OOM);
    CHECK(eng == nullptr);
    CHECK_STREQ(detail, "out of memory");

    fake_tc::state().load_status = TRANSCRIBE_ERR_FILE_NOT_FOUND;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_LOAD);
    CHECK_STREQ(detail, "file not found");

    fake_tc::state().load_status = TRANSCRIBE_ERR_GGUF;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_LOAD);
    CHECK_STREQ(detail, "gguf error");

    fake_tc::state().load_status = TRANSCRIBE_ERR_BACKEND;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_BACKEND);
    CHECK_STREQ(detail, "backend error");

    // Session init failure must free the model cleanly.
    fake_tc::state().load_status = TRANSCRIBE_OK;
    fake_tc::state().session_status = TRANSCRIBE_ERR_OOM;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_OOM);
    CHECK_EQ(fake_tc::state().models_alive, 0);
    CHECK_EQ(fake_tc::state().sessions_alive, 0);

    // Thread clamping: 0 -> 1, 99 -> 8
    fake_tc::state().session_status = TRANSCRIBE_OK;
    p.threads = 0;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_OK);
    CHECK_EQ(fake_tc::state().last_n_threads, 1);
    roar_engine_free(eng);

    p.threads = 99;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_OK);
    CHECK_EQ(fake_tc::state().last_n_threads, 8);
    CHECK(fake_tc::state().log_silenced);
    roar_engine_free(eng);
}

TEST(gpu_device_selection_and_no_gpu) {
    fake_tc::reset();
    fake_tc::state().devices = {
        {TRANSCRIBE_DEVICE_TYPE_CPU, "CPU", "CPU"},
    };
    roar_engine_params p;
    roar_engine_params_init(&p);
    p.model_path = "/tmp/m.gguf";
    p.backend = ROAR_BACKEND_GPU;
    roar_engine *eng = nullptr;
    const char *detail = nullptr;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_BACKEND);
    CHECK_STREQ(detail, "backend error");
    CHECK_EQ(fake_tc::state().load_calls, 0);

    // Add an iGPU device -> picked with BACKEND_AUTO.
    fake_tc::state().devices.push_back({TRANSCRIBE_DEVICE_TYPE_IGPU, "Vulkan0", "Adreno"});
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_OK);
    CHECK_EQ(fake_tc::state().last_load_backend, TRANSCRIBE_BACKEND_AUTO);
    CHECK(fake_tc::state().last_load_device == transcribe_device_get(1));
    roar_engine_free(eng);

    // CPU backend ignores GPU devices.
    p.backend = ROAR_BACKEND_CPU;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_OK);
    CHECK_EQ(fake_tc::state().last_load_backend, TRANSCRIBE_BACKEND_CPU);
    CHECK(fake_tc::state().last_load_device == nullptr);
    roar_engine_free(eng);

    // Invalid backend value rejected.
    p.backend = 99;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_INVALID_ARG);
}

TEST(hexagon_backend_split_decoder_and_dsp_dir) {
    fake_tc::reset();
    fake_tc::state().devices = {
        {TRANSCRIBE_DEVICE_TYPE_CPU, "CPU", "CPU"},
    };
    roar_engine_params p;
    roar_engine_params_init(&p);
    p.model_path = "/tmp/m.gguf";
    p.backend = ROAR_BACKEND_HEXAGON;
    p.dsp_lib_dir = "/data/local/tmp/dsp";
    roar_engine *eng = nullptr;
    const char *detail = nullptr;

    // No Hexagon device -> ROAR_ERR_BACKEND, still forwarded dsp_lib_dir before discovery.
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_BACKEND);
    CHECK_EQ(fake_tc::state().load_calls, 0);
    CHECK_EQ(fake_tc::state().dsp_dir_set_calls, 1);
    CHECK_STREQ(fake_tc::state().last_dsp_dir.c_str(), "/data/local/tmp/dsp");

    // Add Hexagon HTP0 (note: ggml-hexagon reports DEVICE_TYPE_GPU).
    // GPU request must skip HTP0 and fail when no real GPU is present.
    fake_tc::state().devices.push_back({TRANSCRIBE_DEVICE_TYPE_GPU, "HTP0", "Hexagon"});
    p.backend = ROAR_BACKEND_GPU;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_BACKEND);

    // Hexagon encoder + default CPU decoder succeeds.
    p.backend = ROAR_BACKEND_HEXAGON;
    p.decoder_backend = ROAR_BACKEND_CPU;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_OK);
    CHECK_EQ(fake_tc::state().last_load_backend, TRANSCRIBE_BACKEND_AUTO);
    CHECK(fake_tc::state().last_load_device == transcribe_device_get(1));
    CHECK_EQ(fake_tc::state().last_decoder_backend, TRANSCRIBE_BACKEND_CPU);
    CHECK(fake_tc::state().last_decoder_device == nullptr);
    roar_engine_free(eng);

    // Hexagon encoder + GPU decoder fails when only HTP0 is present (no real GPU).
    p.decoder_backend = ROAR_BACKEND_GPU;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_BACKEND);

    // Add Vulkan iGPU -> Hexagon encoder + GPU decoder picks HTP0 and Vulkan separately.
    fake_tc::state().devices.push_back({TRANSCRIBE_DEVICE_TYPE_IGPU, "Vulkan0", "Adreno"});
    p.dsp_lib_dir = nullptr;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_OK);
    CHECK(fake_tc::state().last_load_device == transcribe_device_get(1));
    CHECK_EQ(fake_tc::state().last_decoder_backend, TRANSCRIBE_BACKEND_AUTO);
    CHECK(fake_tc::state().last_decoder_device == transcribe_device_get(2));
    CHECK(fake_tc::state().last_dsp_dir_was_null);
    roar_engine_free(eng);

    // ROAR_BACKEND_GPU skips HTP0 and picks Vulkan.
    p.backend = ROAR_BACKEND_GPU;
    p.decoder_backend = ROAR_BACKEND_CPU;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_OK);
    CHECK(fake_tc::state().last_load_device == transcribe_device_get(2));
    roar_engine_free(eng);

    // Invalid decoder_backend rejected.
    p.backend = ROAR_BACKEND_HEXAGON;
    p.decoder_backend = ROAR_BACKEND_HEXAGON;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_INVALID_ARG);
}

TEST(prompt_vs_vocabulary_and_privacy_of_logs) {
    fake_tc::reset();
    std::vector<std::string> logs;
    roar_log_set([](roar_log_level, const char *line, void *user) {
        static_cast<std::vector<std::string> *>(user)->emplace_back(line ? line : "");
    }, &logs);

    float audio[160] = {};
    roar_run_params rp;
    roar_run_params_init(&rp);
    rp.hints = "Alice, Bob, Roar";

    // Whisper-style model (prompt, even when transcribe.cpp also advertises TRANSCRIBE_FEATURE_VOCABULARY)
    roar_engine *eng = must_load(/*vocab=*/true, /*is_whisper=*/true);
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_OK, true, "SECRET_SPOKEN_WORDS", "en", 1.5, 10.0, 20.0));
    roar_result *res = nullptr;
    CHECK_EQ(roar_transcribe(eng, audio, 160, &rp, &res), ROAR_OK);
    CHECK_STREQ(roar_result_text(res), "SECRET_SPOKEN_WORDS");
    CHECK_STREQ(roar_result_language(res), "en");
    CHECK_STREQ(roar_result_detail(res), "ok");
    const roar_timings tm = roar_result_timings(res);
    CHECK_NEAR(tm.mel_ms, 1.5, 1e-6);
    CHECK_NEAR(tm.encode_ms, 10.0, 1e-6);
    CHECK_NEAR(tm.decode_ms, 20.0, 1e-6);
    CHECK(tm.total_ms >= 0.0);

    CHECK_EQ(fake_tc::state().run_calls.size(), 1u);
    CHECK(fake_tc::state().run_calls[0].has_prompt);
    CHECK_STREQ(fake_tc::state().run_calls[0].prompt.c_str(), "Alice, Bob, Roar.");
    CHECK(fake_tc::state().run_calls[0].vocab.empty());
    CHECK_EQ(fake_tc::state().run_calls[0].timestamps, TRANSCRIBE_TIMESTAMPS_NONE);
    roar_result_free(res);

    // Whisper prompt formatting preserves existing terminal punctuation and drops whitespace-only hints.
    fake_tc::state().run_calls.clear();
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_OK, true, "ok1", "en"));
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_OK, true, "ok2", "en"));
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_OK, true, "ok3", "en"));
    rp.hints = "Already ended.";
    CHECK_EQ(roar_transcribe(eng, audio, 160, &rp, &res), ROAR_OK);
    roar_result_free(res);
    rp.hints = "Question?  ";
    CHECK_EQ(roar_transcribe(eng, audio, 160, &rp, &res), ROAR_OK);
    roar_result_free(res);
    rp.hints = "   \t  ";
    CHECK_EQ(roar_transcribe(eng, audio, 160, &rp, &res), ROAR_OK);
    roar_result_free(res);
    CHECK_STREQ(fake_tc::state().run_calls[0].prompt.c_str(), "Already ended.");
    CHECK_STREQ(fake_tc::state().run_calls[1].prompt.c_str(), "Question?");
    CHECK(!fake_tc::state().run_calls[2].has_prompt);
    roar_engine_free(eng);

    // Cohere-style model (vocabulary phrase boost, no period added)
    rp.hints = "Alice, Bob, Roar";
    fake_tc::state().run_calls.clear();
    eng = must_load(/*vocab=*/true, /*is_whisper=*/false);
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_OK, true, "MORE_SECRET_WORDS", "", 2.0, 5.0, 8.0));
    CHECK_EQ(roar_transcribe(eng, audio, 160, &rp, &res), ROAR_OK);
    CHECK(roar_result_language(res) == nullptr);
    CHECK_EQ(fake_tc::state().run_calls.size(), 1u);
    CHECK(!fake_tc::state().run_calls[0].has_prompt);
    CHECK_EQ(fake_tc::state().run_calls[0].vocab.size(), 3u);
    CHECK_STREQ(fake_tc::state().run_calls[0].vocab[0].c_str(), "Alice");
    CHECK_STREQ(fake_tc::state().run_calls[0].vocab[1].c_str(), "Bob");
    CHECK_STREQ(fake_tc::state().run_calls[0].vocab[2].c_str(), "Roar");
    roar_result_free(res);
    roar_engine_free(eng);

    // Check log lines: never contain spoken words; contain prompt_bytes and vocab_terms.
    bool saw_prompt_bytes = false, saw_vocab_terms = false;
    for (const std::string &l : logs) {
        CHECK(l.find("SECRET_SPOKEN_WORDS") == std::string::npos);
        CHECK(l.find("MORE_SECRET_WORDS") == std::string::npos);
        if (l.find("prompt_bytes=17") != std::string::npos) saw_prompt_bytes = true;
        if (l.find("vocab_terms=3") != std::string::npos) saw_vocab_terms = true;
    }
    CHECK(saw_prompt_bytes);
    CHECK(saw_vocab_terms);
    roar_log_set(nullptr, nullptr);
}

TEST(hint_and_language_retries_and_order) {
    fake_tc::reset();
    roar_engine *eng = must_load(/*vocab=*/false);
    float audio[160] = {};

    // Case 1: hints refused -> retry without hints, keeping language.
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_ERR_INVALID_ARG, false, "", ""));
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_OK, true, "recovered hints", "es"));
    roar_run_params rp;
    roar_run_params_init(&rp);
    rp.hints = "<|bad|>";
    rp.language = "es";
    roar_result *res = nullptr;
    CHECK_EQ(roar_transcribe(eng, audio, 160, &rp, &res), ROAR_OK);
    CHECK_STREQ(roar_result_text(res), "recovered hints");
    CHECK_EQ(fake_tc::state().run_calls.size(), 2u);
    CHECK(fake_tc::state().run_calls[0].has_prompt);
    CHECK(fake_tc::state().run_calls[0].has_language);
    CHECK(!fake_tc::state().run_calls[1].has_prompt);
    CHECK_STREQ(fake_tc::state().run_calls[1].language.c_str(), "es");
    roar_result_free(res);

    // Case 2: language unsupported -> retry without language, keeping hints.
    fake_tc::state().run_calls.clear();
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE, false, "", ""));
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_OK, true, "recovered lang", "en"));
    rp.hints = "Roar";
    rp.language = "zz";
    CHECK_EQ(roar_transcribe(eng, audio, 160, &rp, &res), ROAR_OK);
    CHECK_STREQ(roar_result_text(res), "recovered lang");
    CHECK_EQ(fake_tc::state().run_calls.size(), 2u);
    CHECK_STREQ(fake_tc::state().run_calls[1].prompt.c_str(), "Roar.");
    CHECK(!fake_tc::state().run_calls[1].has_language);
    roar_result_free(res);

    // Case 3: BOTH hints refused AND language unsupported -> hints cleared FIRST, then language cleared.
    fake_tc::state().run_calls.clear();
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_ERR_INVALID_ARG, false, "", ""));
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE, false, "", ""));
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_OK, true, "recovered both", "fr"));
    rp.hints = "<|bad|>";
    rp.language = "zz";
    CHECK_EQ(roar_transcribe(eng, audio, 160, &rp, &res), ROAR_OK);
    CHECK_STREQ(roar_result_text(res), "recovered both");
    CHECK_EQ(fake_tc::state().run_calls.size(), 3u);
    CHECK(fake_tc::state().run_calls[0].has_prompt && fake_tc::state().run_calls[0].has_language);
    CHECK(!fake_tc::state().run_calls[1].has_prompt && fake_tc::state().run_calls[1].has_language);
    CHECK(!fake_tc::state().run_calls[2].has_prompt && !fake_tc::state().run_calls[2].has_language);
    roar_result_free(res);

    // Case 3b: the same two refusals the other way round (transcribe.cpp checks the language before the prompt).
    fake_tc::state().run_calls.clear();
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE, false, "", ""));
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_ERR_INVALID_ARG, false, "", ""));
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_OK, true, "recovered both", "fr"));
    CHECK_EQ(roar_transcribe(eng, audio, 160, &rp, &res), ROAR_OK);
    CHECK_STREQ(roar_result_text(res), "recovered both");
    CHECK_EQ(fake_tc::state().run_calls.size(), 3u);
    CHECK(fake_tc::state().run_calls[1].has_prompt && !fake_tc::state().run_calls[1].has_language);
    CHECK(!fake_tc::state().run_calls[2].has_prompt && !fake_tc::state().run_calls[2].has_language);
    roar_result_free(res);

    // Case 4: only one hint retry when retry still fails with INVALID_ARG.
    fake_tc::state().run_calls.clear();
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_ERR_INVALID_ARG, false, "", ""));
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_ERR_INVALID_ARG, false, "", ""));
    rp.hints = "bad";
    rp.language = nullptr;
    CHECK_EQ(roar_transcribe(eng, audio, 160, &rp, &res), ROAR_ERR_INVALID_ARG);
    CHECK(roar_result_text(res) == nullptr);
    CHECK_STREQ(roar_result_detail(res), "invalid argument");
    CHECK_EQ(fake_tc::state().run_calls.size(), 2u);
    roar_result_free(res);

    roar_engine_free(eng);
}

TEST(out_of_memory_is_a_status_not_a_crash) {
    fake_tc::reset();
    fake_tc::state().out_of_memory_on_load = true;
    roar_engine_params p;
    roar_engine_params_init(&p);
    p.model_path = "/tmp/fake.gguf";
    p.backend = ROAR_BACKEND_HEXAGON;
    roar_engine *eng = nullptr;
    const char *detail = nullptr;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_OOM);
    CHECK(eng == nullptr);
    CHECK_STREQ(detail, "out of memory");

    // While transcribing, it also takes the abort callback off the session: its context was on the stack.
    fake_tc::reset();
    eng = must_load(/*vocab=*/false);
    roar_canceller *canceller = roar_canceller_create();
    fake_tc::RunPlan plan = make_plan(TRANSCRIBE_OK, true, "never");
    bool set_during_run = false;
    plan.after_run = [&] {
        set_during_run = fake_tc::state().abort_callback_set;
        throw std::bad_alloc();
    };
    fake_tc::state().run_plans.push_back(plan);
    roar_run_params rp;
    roar_run_params_init(&rp);
    rp.canceller = canceller;
    rp.job = 7;
    float audio[160] = {};
    roar_result *res = nullptr;
    CHECK_EQ(roar_transcribe(eng, audio, 160, &rp, &res), ROAR_ERR_OOM);
    CHECK(res == nullptr);
    CHECK(set_during_run);
    CHECK(!fake_tc::state().abort_callback_set);
    roar_canceller_free(canceller);
    roar_engine_free(eng);
}

TEST(truncated_repeating_and_failure_details) {
    fake_tc::reset();
    roar_engine *eng = must_load(/*vocab=*/false);
    float audio[160] = {};
    roar_result *res = nullptr;

    // Truncated output still gives its text and preserves detail name.
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_ERR_OUTPUT_TRUNCATED, true, "partial text", "en", 1.0, 2.0, 3.0));
    CHECK_EQ(roar_transcribe(eng, audio, 160, nullptr, &res), ROAR_OK);
    CHECK_STREQ(roar_result_text(res), "partial text");
    CHECK_STREQ(roar_result_detail(res), "output truncated");
    CHECK_STREQ(roar_result_language(res), "en");
    roar_result_free(res);

    // Repeating output still gives its text and preserves detail name.
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_ERR_OUTPUT_REPETITION, true, "trimmed loop", "de", 1.0, 2.0, 3.0));
    CHECK_EQ(roar_transcribe(eng, audio, 160, nullptr, &res), ROAR_OK);
    CHECK_STREQ(roar_result_text(res), "trimmed loop");
    CHECK_STREQ(roar_result_detail(res), "output repetition");
    CHECK_STREQ(roar_result_language(res), "de");
    roar_result_free(res);

    // OK status but NULL full_text fails cleanly.
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_OK, false, "", ""));
    CHECK_EQ(roar_transcribe(eng, audio, 160, nullptr, &res), ROAR_ERR_FAILED);
    CHECK(roar_result_text(res) == nullptr);
    CHECK_STREQ(roar_result_detail(res), "ok");
    roar_result_free(res);

    // OOM during run maps to ROAR_ERR_OOM with detail "out of memory".
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_ERR_OOM, false, "", ""));
    CHECK_EQ(roar_transcribe(eng, audio, 160, nullptr, &res), ROAR_ERR_OOM);
    CHECK(roar_result_text(res) == nullptr);
    CHECK_STREQ(roar_result_detail(res), "out of memory");
    roar_result_free(res);

    roar_engine_free(eng);
}

TEST(cancelling_before_during_other_job_and_between_pieces) {
    fake_tc::reset();
    roar_engine *eng = must_load(/*vocab=*/false);
    roar_canceller *c = roar_canceller_create();
    CHECK(c != nullptr);
    float audio[160] = {};
    roar_result *res = nullptr;

    // 1. Cancel BEFORE transcribe -> transcribe_run never called.
    roar_cancel(c, 42);
    roar_run_params rp;
    roar_run_params_init(&rp);
    rp.canceller = c;
    rp.job = 42;
    CHECK_EQ(roar_transcribe(eng, audio, 160, &rp, &res), ROAR_ERR_CANCELLED);
    CHECK(res != nullptr);
    CHECK(roar_result_text(res) == nullptr);
    CHECK_STREQ(roar_result_detail(res), "aborted");
    CHECK_EQ(fake_tc::state().run_calls.size(), 0u);
    roar_result_free(res);

    // 2. Cancel for ANOTHER job number -> does not cancel job 43.
    rp.job = 43;
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_OK, true, "not cancelled", "en"));
    CHECK_EQ(roar_transcribe(eng, audio, 160, &rp, &res), ROAR_OK);
    CHECK_STREQ(roar_result_text(res), "not cancelled");
    roar_result_free(res);

    // 3. Cancel DURING transcribe (triggered inside run before abort callback poll).
    rp.job = 44;
    fake_tc::RunPlan during;
    during.status = TRANSCRIBE_OK;
    during.text = "should be aborted";
    during.before_abort_poll = [c] { roar_cancel(c, 44); };
    fake_tc::state().run_plans.push_back(std::move(during));
    CHECK_EQ(roar_transcribe(eng, audio, 160, &rp, &res), ROAR_ERR_CANCELLED);
    CHECK(roar_result_text(res) == nullptr);
    CHECK_STREQ(roar_result_detail(res), "aborted");
    roar_result_free(res);

    // 4. Cancel BETWEEN pieces of roar_transcribe_long (45 s with pause at 20 s -> 2 pieces).
    fake_tc::state().run_calls.clear();
    std::vector<float> long_audio = make_speech(45 * 16000);
    // Insert 0.6 s silence at 20 s so chunker cuts cleanly into 2 pieces.
    std::fill(long_audio.begin() + 20 * 16000, long_audio.begin() + 20 * 16000 + 9600, 0.0f);

    rp.job = 55;
    fake_tc::RunPlan p0;
    p0.status = TRANSCRIBE_OK;
    p0.text = "First piece.";
    p0.detected_lang = "en";
    p0.mel_ms = 2.0;
    p0.encode_ms = 5.0;
    p0.decode_ms = 8.0;
    p0.after_run = [c] { roar_cancel(c, 55); };
    fake_tc::state().run_plans.push_back(std::move(p0));
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_OK, true, "Second piece never reached.", "en"));

    CHECK_EQ(roar_transcribe_long(eng, long_audio.data(), long_audio.size(), 0, &rp, &res), ROAR_ERR_CANCELLED);
    CHECK(res != nullptr);
    CHECK(roar_result_text(res) == nullptr);
    CHECK_STREQ(roar_result_detail(res), "aborted");
    CHECK_EQ(fake_tc::state().run_calls.size(), 1u);
    CHECK_NEAR(roar_result_timings(res).encode_ms, 5.0, 1e-6);
    roar_result_free(res);

    roar_canceller_free(c);
    roar_engine_free(eng);
}

TEST(result_language_is_the_one_used) {
    fake_tc::reset();
    roar_engine *eng = must_load(/*vocab=*/false);
    float audio[160] = {};
    roar_run_params rp;
    roar_run_params_init(&rp);
    rp.language = "es";
    roar_result *res = nullptr;

    // Passed and used: the engine detects nothing, so the caller's comes back.
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_OK, true, "hola", ""));
    CHECK_EQ(roar_transcribe(eng, audio, 160, &rp, &res), ROAR_OK);
    CHECK_STREQ(roar_result_language(res), "es");
    roar_result_free(res);

    // Refused by the model and nothing detected: not reported as used.
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE, false, "", ""));
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_OK, true, "hello", ""));
    CHECK_EQ(roar_transcribe(eng, audio, 160, &rp, &res), ROAR_OK);
    CHECK(roar_result_language(res) == nullptr);
    roar_result_free(res);

    // A long recording reports it too.
    std::vector<float> speech = make_speech(45 * 16000);
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_OK, true, "uno", ""));
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_OK, true, "dos", ""));
    CHECK_EQ(roar_transcribe_long(eng, speech.data(), speech.size(), 0, &rp, &res), ROAR_OK);
    CHECK_STREQ(roar_result_language(res), "es");
    roar_result_free(res);
    roar_engine_free(eng);
}

TEST(long_recording_pieces_language_carried_and_merged) {
    fake_tc::reset();
    roar_engine *eng = must_load(/*vocab=*/false);

    // 45 s continuous speech (no pauses) -> fallback cut with 1 s overlap -> 2 pieces.
    std::vector<float> continuous = make_speech(45 * 16000);

    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_OK, true, "Hello world from the first", "en", 1.0, 10.0, 20.0));
    fake_tc::state().run_plans.push_back(make_plan(TRANSCRIBE_OK, true, "from the first half to the end.", "fr", 2.0, 15.0, 25.0));

    roar_run_params rp;
    roar_run_params_init(&rp);
    rp.hints = "Roar";
    roar_result *res = nullptr;
    CHECK_EQ(roar_transcribe_long(eng, continuous.data(), continuous.size(), 0, &rp, &res), ROAR_OK);
    CHECK(res != nullptr);
    CHECK_EQ(fake_tc::state().run_calls.size(), 2u);
    // Both pieces got the hints.
    CHECK_STREQ(fake_tc::state().run_calls[0].prompt.c_str(), "Roar.");
    CHECK_STREQ(fake_tc::state().run_calls[1].prompt.c_str(), "Roar.");
    // Piece 0 autodetected "en"; piece 1 received carried "en".
    CHECK(!fake_tc::state().run_calls[0].has_language);
    CHECK(fake_tc::state().run_calls[1].has_language);
    CHECK_STREQ(fake_tc::state().run_calls[1].language.c_str(), "en");
    CHECK_STREQ(roar_result_language(res), "en");
    // Overlap words "from the first" aligned and merged cleanly.
    CHECK_STREQ(roar_result_text(res), "Hello world from the first half to the end.");
    // Timings summed across pieces.
    const roar_timings tm = roar_result_timings(res);
    CHECK_NEAR(tm.mel_ms, 3.0, 1e-6);
    CHECK_NEAR(tm.encode_ms, 25.0, 1e-6);
    CHECK_NEAR(tm.decode_ms, 45.0, 1e-6);
    roar_result_free(res);

    roar_engine_free(eng);
}

TEST(vulkan_hexagon_classification_and_decoder_backends) {
    fake_tc::reset();
    // Software Vulkan (CPU device type) must NOT count as a GPU or Vulkan GPU.
    fake_tc::state().devices = {
        {TRANSCRIBE_DEVICE_TYPE_CPU, "CPU", "CPU", "cpu"},
        {TRANSCRIBE_DEVICE_TYPE_CPU, "Vulkan0", "llvmpipe", "vulkan"},
    };
    roar_engine_params p;
    roar_engine_params_init(&p);
    p.model_path = "/tmp/m.gguf";
    roar_engine *eng = nullptr;
    const char *detail = nullptr;

    p.backend = ROAR_BACKEND_VULKAN;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_BACKEND);
    p.backend = ROAR_BACKEND_GPU;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_BACKEND);

    // Add Hexagon, another GPU, and hardware Vulkan devices (all GPU type; distinguished by backend/registry name).
    fake_tc::state().devices.push_back({TRANSCRIBE_DEVICE_TYPE_GPU, "HTP0", "Hexagon", "gpu"});
    fake_tc::state().devices.push_back({TRANSCRIBE_DEVICE_TYPE_GPU, "GPUOther", "Other GPU", "gpu"});
    fake_tc::state().devices.push_back({TRANSCRIBE_DEVICE_TYPE_IGPU, "Vulkan1", "Adreno 750", "vulkan"});

    p.backend = ROAR_BACKEND_VULKAN;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_OK);
    CHECK(fake_tc::state().last_load_device == transcribe_device_get(4));
    CHECK_EQ(roar_engine_backend(eng), ROAR_BACKEND_VULKAN);
    CHECK_EQ(roar_engine_decoder_backend(eng), ROAR_BACKEND_VULKAN);
    roar_engine_free(eng);

    // Deprecated OpenCL is a known value that never loads, even with an OpenCL device in the list.
    fake_tc::state().devices.push_back({TRANSCRIBE_DEVICE_TYPE_GPU, "GPUOpenCL", "QUALCOMM Adreno(TM)", "opencl"});
    const int loads_before = fake_tc::state().load_calls;
    p.backend = ROAR_BACKEND_OPENCL;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_BACKEND);
    CHECK(eng == nullptr);
    CHECK_STREQ(detail, "backend error");
    p.backend = ROAR_BACKEND_HEXAGON;
    p.decoder_backend = ROAR_BACKEND_OPENCL;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_BACKEND);
    CHECK_EQ(fake_tc::state().load_calls, loads_before);
    fake_tc::state().devices.pop_back();

    // Hexagon with explicit Vulkan and AUTO decoders.
    p.backend = ROAR_BACKEND_HEXAGON;
    p.decoder_backend = ROAR_BACKEND_VULKAN;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_OK);
    CHECK(fake_tc::state().last_load_device == transcribe_device_get(2));
    CHECK(fake_tc::state().last_decoder_device == transcribe_device_get(4));
    CHECK_EQ(roar_engine_backend(eng), ROAR_BACKEND_HEXAGON);
    CHECK_EQ(roar_engine_decoder_backend(eng), ROAR_BACKEND_VULKAN);
    roar_engine_free(eng);

    // AUTO decoder picks first hardware GPU when present.
    p.decoder_backend = ROAR_BACKEND_AUTO;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_OK);
    CHECK(fake_tc::state().last_decoder_device == transcribe_device_get(3));
    CHECK_EQ(roar_engine_backend(eng), ROAR_BACKEND_HEXAGON);
    CHECK_EQ(roar_engine_decoder_backend(eng), ROAR_BACKEND_GPU);
    roar_engine_free(eng);

    // AUTO decoder falls back to CPU when no hardware GPU is present (even if software Vulkan exists).
    fake_tc::state().devices = {
        {TRANSCRIBE_DEVICE_TYPE_CPU, "CPU", "CPU", "cpu"},
        {TRANSCRIBE_DEVICE_TYPE_CPU, "Vulkan0", "llvmpipe", "vulkan"},
        {TRANSCRIBE_DEVICE_TYPE_GPU, "HTP0", "Hexagon", "gpu"},
    };
    p.backend = ROAR_BACKEND_HEXAGON;
    p.decoder_backend = ROAR_BACKEND_AUTO;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_OK);
    CHECK(fake_tc::state().last_decoder_device == nullptr);
    CHECK_EQ(fake_tc::state().last_decoder_backend, TRANSCRIBE_BACKEND_CPU);
    CHECK_EQ(roar_engine_backend(eng), ROAR_BACKEND_HEXAGON);
    CHECK_EQ(roar_engine_decoder_backend(eng), ROAR_BACKEND_CPU);
    roar_engine_free(eng);

    // Invalid backend and decoder_backend values rejected.
    p.backend = -1;
    p.decoder_backend = ROAR_BACKEND_CPU;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_INVALID_ARG);
    p.backend = 6;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_INVALID_ARG);
    p.backend = ROAR_BACKEND_CPU;
    p.decoder_backend = ROAR_BACKEND_HEXAGON;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_INVALID_ARG);
    p.decoder_backend = -1;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_INVALID_ARG);
}

TEST(auto_backend_tries_hexagon_gpu_then_hexagon_cpu_then_gpu_then_cpu) {
    fake_tc::reset();
    fake_tc::state().devices = {
        {TRANSCRIBE_DEVICE_TYPE_CPU, "CPU", "CPU", "cpu"},
        {TRANSCRIBE_DEVICE_TYPE_GPU, "HTP0", "Hexagon", "gpu"},
        {TRANSCRIBE_DEVICE_TYPE_IGPU, "Vulkan0", "Adreno 750", "vulkan"},
    };
    roar_engine_params p;
    roar_engine_params_init(&p);
    p.model_path = "/tmp/m.gguf";
    p.backend = ROAR_BACKEND_AUTO;
    roar_engine *eng = nullptr;
    const char *detail = nullptr;

    // 1. All succeed -> Hexagon + Vulkan GPU decoder on attempt 1.
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_OK);
    CHECK_EQ(fake_tc::state().load_history.size(), 1u);
    CHECK_EQ(roar_engine_backend(eng), ROAR_BACKEND_HEXAGON);
    CHECK_EQ(roar_engine_decoder_backend(eng), ROAR_BACKEND_VULKAN);
    roar_engine_free(eng);

    // 2. First fails -> Hexagon + CPU decoder on attempt 2.
    fake_tc::state().load_history.clear();
    fake_tc::state().load_plans = {TRANSCRIBE_ERR_BACKEND, TRANSCRIBE_OK};
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_OK);
    CHECK_EQ(fake_tc::state().load_history.size(), 2u);
    CHECK_EQ(roar_engine_backend(eng), ROAR_BACKEND_HEXAGON);
    CHECK_EQ(roar_engine_decoder_backend(eng), ROAR_BACKEND_CPU);
    roar_engine_free(eng);

    // 3. First two fail -> Vulkan GPU on attempt 3.
    fake_tc::state().load_history.clear();
    fake_tc::state().load_plans = {TRANSCRIBE_ERR_BACKEND, TRANSCRIBE_ERR_BACKEND, TRANSCRIBE_OK};
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_OK);
    CHECK_EQ(fake_tc::state().load_history.size(), 3u);
    CHECK_EQ(roar_engine_backend(eng), ROAR_BACKEND_VULKAN);
    CHECK_EQ(roar_engine_decoder_backend(eng), ROAR_BACKEND_VULKAN);
    roar_engine_free(eng);

    // 4. First three fail -> CPU on attempt 4.
    fake_tc::state().load_history.clear();
    fake_tc::state().load_plans = {
        TRANSCRIBE_ERR_BACKEND, TRANSCRIBE_ERR_BACKEND, TRANSCRIBE_ERR_BACKEND, TRANSCRIBE_OK};
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_OK);
    CHECK_EQ(fake_tc::state().load_history.size(), 4u);
    CHECK(fake_tc::state().load_history[0].device == transcribe_device_get(1));
    CHECK(fake_tc::state().load_history[0].decoder_device == transcribe_device_get(2));
    CHECK(fake_tc::state().load_history[1].device == transcribe_device_get(1));
    CHECK(fake_tc::state().load_history[1].decoder_device == nullptr);
    CHECK(fake_tc::state().load_history[2].device == transcribe_device_get(2));
    CHECK(fake_tc::state().load_history[3].backend == TRANSCRIBE_BACKEND_CPU);
    CHECK_EQ(roar_engine_backend(eng), ROAR_BACKEND_CPU);
    CHECK_EQ(roar_engine_decoder_backend(eng), ROAR_BACKEND_CPU);
    roar_engine_free(eng);

    // 5. Missing file fails fast on attempt 1 (no pointless retries).
    fake_tc::state().load_history.clear();
    fake_tc::state().load_plans = {TRANSCRIBE_ERR_FILE_NOT_FOUND};
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_ERR_LOAD);
    CHECK_EQ(fake_tc::state().load_history.size(), 1u);
}

TEST(vulkan_env_forwarding_and_noexcept_teardown) {
    fake_tc::reset();
#if !defined(_WIN32)
    ::unsetenv("GGML_VK_PIPELINE_CACHE_DIR");
    ::unsetenv("GGML_VK_PRIORITY");
#endif
    fake_tc::state().devices = {
        {TRANSCRIBE_DEVICE_TYPE_GPU, "Vulkan0", "TestGPU", "vulkan"},
    };
    roar_engine_params p;
    roar_engine_params_init(&p);
    p.model_path = "/tmp/m.gguf";
    p.backend = ROAR_BACKEND_VULKAN;
    p.pipeline_cache_dir = "/tmp/roar-vk-cache-test";
    p.low_priority = 1;
    roar_engine *eng = nullptr;
    const char *detail = nullptr;
    CHECK_EQ(roar_engine_load(&p, &eng, &detail), ROAR_OK);
    CHECK(eng != nullptr);
    CHECK_STREQ(fake_tc::state().env_vk_cache_at_discover.c_str(), "/tmp/roar-vk-cache-test");
    CHECK_STREQ(fake_tc::state().env_vk_priority_at_discover.c_str(), "low");

    // Simulate vk::SystemError thrown from both session and model free after a lost GPU device:
    // roar_engine_free must never terminate and must still attempt model cleanup after session cleanup throws.
    fake_tc::state().throw_on_session_free = true;
    fake_tc::state().throw_on_model_free = true;
    roar_engine_free(eng);
    CHECK_EQ(fake_tc::state().session_free_calls, 1);
    CHECK_EQ(fake_tc::state().model_free_calls, 1);
    CHECK_EQ(fake_tc::state().models_alive, 0);
    CHECK_EQ(fake_tc::state().sessions_alive, 0);

#if !defined(_WIN32)
    ::unsetenv("GGML_VK_PIPELINE_CACHE_DIR");
    ::unsetenv("GGML_VK_PRIORITY");
#endif
}

ROAR_TEST_MAIN()
