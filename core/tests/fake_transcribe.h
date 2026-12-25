// What engine_unit.cpp scripts and reads back from fake_transcribe.cpp, the stand-in for transcribe.cpp's C API.
#ifndef ROAR_FAKE_TRANSCRIBE_H
#define ROAR_FAKE_TRANSCRIBE_H

#include <deque>
#include <functional>
#include <string>
#include <vector>

#include "transcribe.h"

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
    std::string model_arch;
    bool out_of_memory_on_load = false; // finding a device or keeping the DSP folder allocates
    bool throw_on_load = false;
    bool throw_on_session_free = false;
    bool throw_on_model_free = false;

    // Recorded load observations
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

    // Scripted runs & recorded calls
    std::deque<RunPlan> run_plans;
    std::vector<RunCall> run_calls;
    bool abort_callback_set = false;
};

State &state();
void reset();

}  // namespace fake_tc

#endif
