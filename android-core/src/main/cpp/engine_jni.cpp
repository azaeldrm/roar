#ifdef __ANDROID__
#include <android/log.h>
#endif
#include <jni.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>

#include "jni-class.h"
#include "jni-guard.h"
#include "roar.h"
#ifdef ROAR_JNI_VULKAN
#include "vulkan_probe.h"
#endif

namespace {

using roar_jni::jni_guard;
using roar_jni::throw_iae;

// Process-lifetime canceller per library (never destroyed at process exit).
roar_canceller *shared_canceller() {
    static roar_canceller *c = roar_canceller_create();
    return c;
}

// Never destroyed: a worker thread finishing while the process exits must not lock a destroyed mutex.
struct LastState {
    std::mutex mu;
    std::string status = "ok";
    std::string lang;
};

LastState &last_state() {
    static auto *s = new LastState();
    return *s;
}

struct UtfCharsGuard {
    JNIEnv *env;
    jstring str;
    const char *chars;
    ~UtfCharsGuard() {
        if (chars) env->ReleaseStringUTFChars(str, chars);
    }
};

struct ResultGuard {
    roar_result *res;
    ~ResultGuard() {
        if (res) roar_result_free(res);
    }
};

std::atomic<int> g_last_load_status{ROAR_OK};
std::atomic<int64_t> g_last_enc_us{0};
std::atomic<int64_t> g_last_dec_us{0};

#ifdef __ANDROID__
void android_log_cb(roar_log_level level, const char *line, void *) {
    const int prio = (level == ROAR_LOG_WARN) ? ANDROID_LOG_WARN : ANDROID_LOG_INFO;
    __android_log_print(prio, "roar", "%s", line ? line : "");
}
#endif

#ifdef ROAR_JNI_HEXAGON
jlong open_hexagon_engine(JNIEnv *env, jstring file, jint threads, jboolean gpu_decoder, jstring dsp_lib_dir) {
    if (!file) {
        throw_iae(env, "null model path");
        return 0;
    }
    const char *path = env->GetStringUTFChars(file, nullptr);
    if (!path) {
        g_last_load_status.store(ROAR_ERR_OOM);
        return 0;
    }
    const char *dsp_dir = nullptr;
    if (dsp_lib_dir) {
        dsp_dir = env->GetStringUTFChars(dsp_lib_dir, nullptr);
        if (!dsp_dir) {
            env->ReleaseStringUTFChars(file, path);
            g_last_load_status.store(ROAR_ERR_OOM);
            return 0;
        }
    }

    roar_engine_params params;
    roar_engine_params_init(&params);
    params.model_path = path;
    params.backend = ROAR_BACKEND_HEXAGON;
    params.threads = threads;
    params.decoder_backend = gpu_decoder ? ROAR_BACKEND_GPU : ROAR_BACKEND_CPU;
    params.dsp_lib_dir = (dsp_dir && dsp_dir[0]) ? dsp_dir : nullptr;

    roar_engine *engine = nullptr;
    const roar_status st = roar_engine_load(&params, &engine, nullptr);
    if (dsp_dir) env->ReleaseStringUTFChars(dsp_lib_dir, dsp_dir);
    env->ReleaseStringUTFChars(file, path);
    g_last_load_status.store(st);
    if (st != ROAR_OK || !engine) return 0;
    return static_cast<jlong>(reinterpret_cast<uintptr_t>(engine));
}
#else
jlong open_engine(JNIEnv *env, jstring file, jint threads) {
    if (!file) {
        throw_iae(env, "null model path");
        return 0;
    }
    const char *path = env->GetStringUTFChars(file, nullptr);
    if (!path) {
        g_last_load_status.store(ROAR_ERR_OOM);
        return 0;
    }
    roar_engine_params params;
    roar_engine_params_init(&params);
    params.model_path = path;
#ifdef ROAR_JNI_VULKAN
    params.backend = ROAR_BACKEND_VULKAN;
#elif defined(ROAR_JNI_GPU)
    params.backend = ROAR_BACKEND_OPENCL;
#else
    params.backend = ROAR_BACKEND_CPU;
#endif
    params.threads = threads;

    roar_engine *engine = nullptr;
    const roar_status st = roar_engine_load(&params, &engine, nullptr);
    env->ReleaseStringUTFChars(file, path);
    g_last_load_status.store(st);
    if (st != ROAR_OK || !engine) return 0;
    return static_cast<jlong>(reinterpret_cast<uintptr_t>(engine));
}
#endif

}  // namespace

#ifdef __ANDROID__
extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM *, void *) {
    roar_log_set(android_log_cb, nullptr);
    return JNI_VERSION_1_6;
}
#endif

#ifdef ROAR_JNI_HEXAGON
// Encoder on Qualcomm Hexagon HTP (ggml-hexagon) with CPU or Vulkan GPU decoder.
extern "C" JNIEXPORT jlong JNICALL
JNI(nativeLoad)(JNIEnv *env, jobject, jstring file, jint threads, jboolean gpu_decoder, jstring dsp_lib_dir) {
    return open_hexagon_engine(env, file, threads, gpu_decoder, dsp_lib_dir);
}
#else
extern "C" JNIEXPORT jlong JNICALL
JNI(nativeLoad)(JNIEnv *env, jobject, jstring file, jint threads) {
    return open_engine(env, file, threads);
}
#endif

#ifdef ROAR_JNI_VULKAN
// {vendor ID, subgroup size, flags}, read by VulkanGpu.of; null without a usable GPU.
extern "C" JNIEXPORT jintArray JNICALL
JNI(nativeProbeGpu)(JNIEnv *env, jobject) {
    return jni_guard<jintArray>(env, nullptr, [&]() -> jintArray {
        roar_vulkan::GpuFacts g;
        if (!roar_vulkan::probe_gpu(g)) return nullptr;
        const jint flags = (g.integrated ? 1 : 0) | (g.subgroup_arithmetic ? 2 : 0) | (g.float16 ? 4 : 0) |
                           (g.scalar_layout ? 8 : 0);
        const jint raw[3] = {static_cast<jint>(g.vendor_id), static_cast<jint>(g.subgroup_size), flags};
        jintArray out = env->NewIntArray(3);
        if (out) env->SetIntArrayRegion(out, 0, 3, raw);
        return out;
    });
}
#endif

extern "C" JNIEXPORT jboolean JNICALL
JNI(nativeOutOfMemory)(JNIEnv *, jobject) {
    return g_last_load_status.load() == ROAR_ERR_OOM ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT void JNICALL
JNI(nativeFree)(JNIEnv *, jobject, jlong handle) {
    roar_engine_free(reinterpret_cast<roar_engine *>(static_cast<uintptr_t>(handle)));
}

extern "C" JNIEXPORT void JNICALL
JNI(abort)(JNIEnv *, jobject, jlong job) {
    roar_cancel(shared_canceller(), static_cast<int64_t>(job));
}

// UTF-8 text, or null when it failed or abort() stopped it. Reads the direct FloatBuffer in place.
extern "C" JNIEXPORT jbyteArray JNICALL
JNI(nativeTranscribe)(JNIEnv *env, jobject, jlong handle, jobject pcm, jint count,
                      jbyteArray hints, jstring language, jlong job) {
    return jni_guard<jbyteArray>(env, nullptr, [&]() -> jbyteArray {
        if (handle == 0) {
            throw_iae(env, "null engine handle");
            return nullptr;
        }
        if (!pcm) {
            throw_iae(env, "null pcm buffer");
            return nullptr;
        }
        const jlong cap = env->GetDirectBufferCapacity(pcm);
        void *addr = env->GetDirectBufferAddress(pcm);
        if (cap < 0 || !addr) {
            throw_iae(env, "pcm must be a direct FloatBuffer");
            return nullptr;
        }
        if ((reinterpret_cast<uintptr_t>(addr) % alignof(float)) != 0) {
            throw_iae(env, "unaligned pcm buffer");
            return nullptr;
        }
        if (count < 1 || count > cap) {
            throw_iae(env, "pcm count out of bounds");
            return nullptr;
        }

        std::string hint_str;
        if (hints) {
            const jsize len = env->GetArrayLength(hints);
            hint_str.resize(static_cast<size_t>(len));
            if (len > 0) {
                env->GetByteArrayRegion(hints, 0, len, reinterpret_cast<jbyte *>(hint_str.data()));
                if (env->ExceptionCheck()) return nullptr;
            }
        }
        std::string lang_str;
        if (language) {
            const char *chars = env->GetStringUTFChars(language, nullptr);
            if (!chars) return nullptr;
            UtfCharsGuard guard{env, language, chars};
            lang_str = chars;
        }

        roar_run_params params;
        roar_run_params_init(&params);
        params.hints = hint_str.empty() ? nullptr : hint_str.c_str();
        params.language = lang_str.empty() ? nullptr : lang_str.c_str();
        params.canceller = shared_canceller();
        params.job = static_cast<int64_t>(job);

        auto *engine = reinterpret_cast<roar_engine *>(static_cast<uintptr_t>(handle));
        roar_result *res = nullptr;
        const roar_status st = roar_transcribe(engine, static_cast<const float *>(addr),
                                               static_cast<size_t>(count), &params, &res);

        if (res) {
            ResultGuard res_guard{res};
            const roar_timings tm = roar_result_timings(res);
            g_last_enc_us.store(static_cast<int64_t>(tm.encode_ms * 1000.0));
            g_last_dec_us.store(static_cast<int64_t>(tm.decode_ms * 1000.0));
            const char *detail = roar_result_detail(res);
            const char *lang = roar_result_language(res);
            {
                auto &last = last_state();
                std::lock_guard<std::mutex> lk(last.mu);
                last.status = (detail && detail[0]) ? detail : roar_status_name(st);
                last.lang = (lang && lang[0]) ? lang : "";
            }
            const char *text = roar_result_text(res);
            jbyteArray out = nullptr;
            if (text) {
                const size_t len = std::strlen(text);
                out = env->NewByteArray(static_cast<jsize>(len));
                if (out && len > 0) {
                    env->SetByteArrayRegion(out, 0, static_cast<jsize>(len), reinterpret_cast<const jbyte *>(text));
                }
            }
            return out;
        }

        g_last_enc_us.store(0);
        g_last_dec_us.store(0);
        {
            auto &last = last_state();
            std::lock_guard<std::mutex> lk(last.mu);
            last.status = roar_status_name(st);
            last.lang.clear();
        }
        return nullptr;
    });
}

extern "C" JNIEXPORT jstring JNICALL
JNI(lastStatus)(JNIEnv *env, jobject) {
    return jni_guard<jstring>(env, nullptr, [&]() -> jstring {
        std::string copy;
        {
            auto &last = last_state();
            std::lock_guard<std::mutex> lk(last.mu);
            copy = last.status;
        }
        return env->NewStringUTF(copy.c_str());
    });
}

extern "C" JNIEXPORT jstring JNICALL
JNI(nativeLastDetectedLanguage)(JNIEnv *env, jobject) {
    return jni_guard<jstring>(env, nullptr, [&]() -> jstring {
        std::string copy;
        {
            auto &last = last_state();
            std::lock_guard<std::mutex> lk(last.mu);
            copy = last.lang;
        }
        return copy.empty() ? nullptr : env->NewStringUTF(copy.c_str());
    });
}

extern "C" JNIEXPORT jdouble JNICALL
JNI(nativeLastEncMs)(JNIEnv *, jobject) {
    return static_cast<jdouble>(g_last_enc_us.load()) / 1000.0;
}

extern "C" JNIEXPORT jdouble JNICALL
JNI(nativeLastDecMs)(JNIEnv *, jobject) {
    return static_cast<jdouble>(g_last_dec_us.load()) / 1000.0;
}
