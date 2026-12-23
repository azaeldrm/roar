// Scripted stand-in for transcribe.cpp's C API used by engine_unit.cpp.
#include "transcribe.h"
#include "transcribe/whisper.h"

#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

struct transcribe_model {
    bool supports_vocab = false;
    bool is_whisper = false;
    bool freed = false;
};

struct transcribe_session {
    transcribe_model *model = nullptr;
    transcribe_abort_callback abort_cb = nullptr;
    void *abort_user = nullptr;
    std::string full_text;
    bool has_text = true;
    std::string detected_lang;
    transcribe_timings timings{};
    bool freed = false;
};

namespace fake_tc {

struct DeviceSpec {
    transcribe_device_type type;
    std::string name;
    std::string desc;
    std::string kind;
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

State &state() {
    static State s;
    return s;
}

void reset() {
    const bool silenced = state().log_silenced;
    state() = State{};
    state().log_silenced = silenced;
}

}  // namespace fake_tc

extern "C" {

void roar_hexagon_set_dsp_lib_dir(const char *dir) {
    auto &st = fake_tc::state();
    if (st.out_of_memory_on_load) throw std::bad_alloc();
    ++st.dsp_dir_set_calls;
    st.last_dsp_dir_was_null = (dir == nullptr);
    st.last_dsp_dir = dir ? dir : "";
}

void transcribe_log_set(transcribe_log_callback cb, void *) {
    // engine.cpp installs a no-op callback so transcribe.cpp never writes recognized words.
    fake_tc::state().log_silenced = (cb != nullptr);
}

const char *transcribe_status_string(int status) {
    switch (status) {
        case TRANSCRIBE_OK: return "ok";
        case TRANSCRIBE_ERR_INVALID_ARG: return "invalid argument";
        case TRANSCRIBE_ERR_NOT_IMPLEMENTED: return "not implemented";
        case TRANSCRIBE_ERR_FILE_NOT_FOUND: return "file not found";
        case TRANSCRIBE_ERR_GGUF: return "gguf error";
        case TRANSCRIBE_ERR_UNSUPPORTED_ARCH: return "unsupported architecture";
        case TRANSCRIBE_ERR_UNSUPPORTED_VARIANT: return "unsupported variant";
        case TRANSCRIBE_ERR_OOM: return "out of memory";
        case TRANSCRIBE_ERR_BACKEND: return "backend error";
        case TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE: return "unsupported language";
        case TRANSCRIBE_ERR_ABORTED: return "aborted";
        case TRANSCRIBE_ERR_BAD_STRUCT_SIZE: return "bad struct size";
        case TRANSCRIBE_ERR_OUTPUT_TRUNCATED: return "output truncated";
        case TRANSCRIBE_ERR_OUTPUT_REPETITION: return "output repetition";
        default: return "unknown status";
    }
}

void transcribe_model_load_params_init(struct transcribe_model_load_params *params) {
    if (!params) return;
    std::memset(params, 0, sizeof(*params));
    params->struct_size = sizeof(*params);
    params->backend = TRANSCRIBE_BACKEND_AUTO;
}

void transcribe_session_params_init(struct transcribe_session_params *params) {
    if (!params) return;
    std::memset(params, 0, sizeof(*params));
    params->struct_size = sizeof(*params);
    params->n_threads = 4;
}

void transcribe_device_info_init(struct transcribe_device_info *info) {
    if (!info) return;
    std::memset(info, 0, sizeof(*info));
    info->struct_size = sizeof(*info);
}

int transcribe_device_count(void) {
    auto &st = fake_tc::state();
    const char *c = std::getenv("GGML_VK_PIPELINE_CACHE_DIR");
    const char *p = std::getenv("GGML_VK_PRIORITY");
    st.env_vk_cache_at_discover = c ? c : "";
    st.env_vk_priority_at_discover = p ? p : "";
    return static_cast<int>(st.devices.size());
}

transcribe_device_t transcribe_device_get(int index) {
    auto &devs = fake_tc::state().devices;
    if (index < 0 || static_cast<size_t>(index) >= devs.size()) return nullptr;
    return reinterpret_cast<transcribe_device_t>(&devs[static_cast<size_t>(index)]);
}

transcribe_status transcribe_device_get_info(transcribe_device_t device, struct transcribe_device_info *out_info) {
    if (!device || !out_info) return TRANSCRIBE_ERR_INVALID_ARG;
    const auto *spec = reinterpret_cast<const fake_tc::DeviceSpec *>(device);
    out_info->device_type = spec->type;
    out_info->name = spec->name.c_str();
    out_info->description = spec->desc.c_str();
    out_info->kind = spec->kind.empty() ? nullptr : spec->kind.c_str();
    return TRANSCRIBE_OK;
}

transcribe_status transcribe_model_load_file(const char *path,
                                             const struct transcribe_model_load_params *params,
                                             struct transcribe_model **out_model) {
    auto &st = fake_tc::state();
    ++st.load_calls;
    st.last_load_path = path ? path : "";
    if (params) {
        st.last_load_backend = params->backend;
        st.last_load_device = params->device;
        st.last_decoder_backend = params->decoder_backend;
        st.last_decoder_device = params->decoder_device;
        st.load_history.push_back({params->backend, params->device, params->decoder_backend, params->decoder_device});
    }
    if (out_model) *out_model = nullptr;
    if (st.throw_on_load) {
        throw std::runtime_error("simulated vk::SystemError on load");
    }
    transcribe_status status = st.load_status;
    if (!st.load_plans.empty()) {
        status = st.load_plans.front();
        st.load_plans.pop_front();
    }
    if (status != TRANSCRIBE_OK) return status;
    auto *m = new transcribe_model{};
    m->supports_vocab = st.model_supports_vocab;
    m->is_whisper = st.model_is_whisper;
    ++st.models_alive;
    *out_model = m;
    return TRANSCRIBE_OK;
}

bool transcribe_model_accepts_ext_kind(const struct transcribe_model *model,
                                       transcribe_ext_slot slot,
                                       uint32_t kind) {
    if (!model) return false;
    return model->is_whisper && slot == TRANSCRIBE_EXT_SLOT_RUN && kind == TRANSCRIBE_EXT_KIND_WHISPER_RUN;
}

bool transcribe_model_supports(const struct transcribe_model *model, transcribe_feature feature) {
    if (!model) return false;
    if (feature == TRANSCRIBE_FEATURE_VOCABULARY) return model->supports_vocab;
    return false;
}

void transcribe_model_free(struct transcribe_model *model) {
    if (!model) return;
    auto &st = fake_tc::state();
    ++st.model_free_calls;
    --st.models_alive;
    delete model;
    if (st.throw_on_model_free) {
        throw std::runtime_error("simulated vk::SystemError on model free");
    }
}

transcribe_status transcribe_session_init(struct transcribe_model *model,
                                          const struct transcribe_session_params *params,
                                          struct transcribe_session **out_session) {
    auto &st = fake_tc::state();
    if (params) st.last_n_threads = params->n_threads;
    if (out_session) *out_session = nullptr;
    if (!model) return TRANSCRIBE_ERR_INVALID_ARG;
    transcribe_status status = st.session_status;
    if (!st.session_plans.empty()) {
        status = st.session_plans.front();
        st.session_plans.pop_front();
    }
    if (status != TRANSCRIBE_OK) return status;
    auto *s = new transcribe_session{};
    s->model = model;
    ++st.sessions_alive;
    *out_session = s;
    return TRANSCRIBE_OK;
}

void transcribe_session_free(struct transcribe_session *session) {
    if (!session) return;
    auto &st = fake_tc::state();
    ++st.session_free_calls;
    --st.sessions_alive;
    delete session;
    if (st.throw_on_session_free) {
        throw std::runtime_error("simulated vk::SystemError on session free");
    }
}

void transcribe_run_params_init(struct transcribe_run_params *params) {
    if (!params) return;
    std::memset(params, 0, sizeof(*params));
    params->struct_size = sizeof(*params);
    params->timestamps = TRANSCRIBE_TIMESTAMPS_AUTO;
}

void transcribe_set_abort_callback(struct transcribe_session *session,
                                   transcribe_abort_callback cb,
                                   void *userdata) {
    if (!session) return;
    session->abort_cb = cb;
    session->abort_user = userdata;
    fake_tc::state().abort_callback_set = (cb != nullptr);
}

transcribe_status transcribe_run(struct transcribe_session *session,
                                 const float *,
                                 int n_samples,
                                 const struct transcribe_run_params *params) {
    auto &st = fake_tc::state();
    fake_tc::RunCall call;
    call.n_samples = n_samples;
    if (params) {
        call.timestamps = params->timestamps;
        if (params->prompt) {
            call.has_prompt = true;
            call.prompt = params->prompt;
        }
        if (params->vocabulary && params->n_vocabulary > 0) {
            for (int32_t i = 0; i < params->n_vocabulary; ++i) {
                call.vocab.emplace_back(params->vocabulary[i] ? params->vocabulary[i] : "");
            }
        }
        if (params->language) {
            call.has_language = true;
            call.language = params->language;
        }
    }
    st.run_calls.push_back(std::move(call));

    fake_tc::RunPlan plan;
    if (!st.run_plans.empty()) {
        plan = std::move(st.run_plans.front());
        st.run_plans.pop_front();
    }

    if (plan.before_abort_poll) plan.before_abort_poll();

    session->timings = {};
    session->timings.struct_size = sizeof(transcribe_timings);
    session->timings.mel_ms = plan.mel_ms;
    session->timings.encode_ms = plan.encode_ms;
    session->timings.decode_ms = plan.decode_ms;
    session->detected_lang = plan.detected_lang;

    if (plan.poll_abort && session->abort_cb && session->abort_cb(session->abort_user)) {
        session->has_text = false;
        session->full_text.clear();
        if (plan.after_run) plan.after_run();
        return TRANSCRIBE_ERR_ABORTED;
    }

    session->has_text = plan.has_text;
    session->full_text = plan.text;
    if (plan.after_run) plan.after_run();
    return plan.status;
}

void transcribe_timings_init(struct transcribe_timings *timings) {
    if (!timings) return;
    std::memset(timings, 0, sizeof(*timings));
    timings->struct_size = sizeof(*timings);
}

transcribe_status transcribe_get_timings(const struct transcribe_session *session,
                                         struct transcribe_timings *out_timings) {
    if (!session || !out_timings) return TRANSCRIBE_ERR_INVALID_ARG;
    out_timings->mel_ms = session->timings.mel_ms;
    out_timings->encode_ms = session->timings.encode_ms;
    out_timings->decode_ms = session->timings.decode_ms;
    return TRANSCRIBE_OK;
}

const char *transcribe_detected_language(const struct transcribe_session *session) {
    if (!session || session->detected_lang.empty()) return "";
    return session->detected_lang.c_str();
}

const char *transcribe_full_text(const struct transcribe_session *session) {
    if (!session || !session->has_text) return nullptr;
    return session->full_text.c_str();
}

}  // extern "C"
