#pragma once

#include <jni.h>

#include <new>

namespace roar_jni {

inline void throw_exception(JNIEnv *env, const char *cls_name, const char *msg) noexcept {
    if (env->ExceptionCheck()) return;
    jclass cls = env->FindClass(cls_name);
    if (!cls) return;
    env->ThrowNew(cls, msg ? msg : "");
    env->DeleteLocalRef(cls);
}

inline void throw_iae(JNIEnv *env, const char *msg) noexcept {
    throw_exception(env, "java/lang/IllegalArgumentException", msg);
}

inline void throw_oom(JNIEnv *env, const char *msg) noexcept {
    throw_exception(env, "java/lang/OutOfMemoryError", msg);
}

// Runs a JNI body and converts any C++ allocation failure into java.lang.OutOfMemoryError
// so no C++ exception ever crosses an extern "C" JNI boundary.
template <typename R, typename Fn>
R jni_guard(JNIEnv *env, R fallback, Fn &&fn) noexcept {
    try {
        return fn();
    } catch (const std::bad_alloc &) {
        throw_oom(env, "out of memory");
        return fallback;
    } catch (...) {
        throw_exception(env, "java/lang/RuntimeException", "unexpected native exception");
        return fallback;
    }
}

}  // namespace roar_jni
