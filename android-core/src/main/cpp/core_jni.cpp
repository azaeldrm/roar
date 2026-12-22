#include <jni.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <vector>

#include "jni-guard.h"
#include "roar.h"

namespace {

using roar_jni::jni_guard;
using roar_jni::throw_iae;
using roar_jni::throw_oom;

struct ChunkerHandle {
    roar_chunker *chunker = nullptr;
    int32_t max_end = 0;
};

bool direct_pcm16(JNIEnv *env, jobject buf, const int16_t *&ptr, jlong &samples) {
    if (!buf) {
        throw_iae(env, "null pcm buffer");
        return false;
    }
    const jlong cap = env->GetDirectBufferCapacity(buf);
    if (cap < 0) {
        throw_iae(env, "pcm must be a direct ByteBuffer");
        return false;
    }
    if (cap == 0) {
        static const int16_t kEmpty = 0;
        ptr = &kEmpty;
        samples = 0;
        return true;
    }
    void *addr = env->GetDirectBufferAddress(buf);
    if (!addr) {
        throw_iae(env, "pcm must be a direct ByteBuffer");
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(addr) % alignof(int16_t)) != 0) {
        throw_iae(env, "unaligned pcm buffer");
        return false;
    }
    ptr = static_cast<const int16_t *>(addr);
    samples = cap / 2;
    return true;
}

bool direct_float_ro(JNIEnv *env, jobject buf, const float *&ptr, jlong &samples) {
    if (!buf) {
        throw_iae(env, "null float buffer");
        return false;
    }
    const jlong cap = env->GetDirectBufferCapacity(buf);
    if (cap < 0) {
        throw_iae(env, "buffer must be a direct FloatBuffer");
        return false;
    }
    if (cap == 0) {
        static const float kEmpty = 0.0f;
        ptr = &kEmpty;
        samples = 0;
        return true;
    }
    void *addr = env->GetDirectBufferAddress(buf);
    if (!addr) {
        throw_iae(env, "buffer must be a direct FloatBuffer");
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(addr) % alignof(float)) != 0) {
        throw_iae(env, "unaligned float buffer");
        return false;
    }
    ptr = static_cast<const float *>(addr);
    samples = cap;
    return true;
}

bool direct_float_rw(JNIEnv *env, jobject buf, float *&ptr, jlong &samples) {
    if (!buf) {
        throw_iae(env, "null float buffer");
        return false;
    }
    const jlong cap = env->GetDirectBufferCapacity(buf);
    if (cap < 0) {
        throw_iae(env, "buffer must be a direct FloatBuffer");
        return false;
    }
    if (cap == 0) {
        static float kEmpty = 0.0f;
        ptr = &kEmpty;
        samples = 0;
        return true;
    }
    void *addr = env->GetDirectBufferAddress(buf);
    if (!addr) {
        throw_iae(env, "buffer must be a direct FloatBuffer");
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(addr) % alignof(float)) != 0) {
        throw_iae(env, "unaligned float buffer");
        return false;
    }
    ptr = static_cast<float *>(addr);
    samples = cap;
    return true;
}

bool check_piece_array(JNIEnv *env, jintArray arr) {
    if (!arr || env->GetArrayLength(arr) < 5) {
        throw_iae(env, "piece array needs at least 5 ints");
        return false;
    }
    return true;
}

void write_piece(JNIEnv *env, jintArray arr, const roar_piece &p) {
    const jint vals[5] = {p.index, p.start, p.end, p.has_overlap ? 1 : 0, p.reason};
    env->SetIntArrayRegion(arr, 0, 5, vals);
}

bool read_bytes(JNIEnv *env, jbyteArray arr, std::string &out) {
    const jsize len = env->GetArrayLength(arr);
    out.resize(static_cast<size_t>(len));
    if (len > 0) {
        env->GetByteArrayRegion(arr, 0, len, reinterpret_cast<jbyte *>(out.data()));
        if (env->ExceptionCheck()) return false;
    }
    return true;
}

ChunkerHandle *as_chunker(JNIEnv *env, jlong handle) {
    if (handle == 0) {
        throw_iae(env, "null chunker handle");
        return nullptr;
    }
    return reinterpret_cast<ChunkerHandle *>(static_cast<uintptr_t>(handle));
}

roar_pieces *as_pieces(JNIEnv *env, jlong handle) {
    if (handle == 0) {
        throw_iae(env, "null pieces handle");
        return nullptr;
    }
    return reinterpret_cast<roar_pieces *>(static_cast<uintptr_t>(handle));
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_dev_azaeldrm_roar_Core_chunkerCreate(JNIEnv *env, jobject, jint min_ms) {
    roar_chunker_params params;
    roar_chunker_params_init(&params);
    params.min_ms = min_ms;
    roar_chunker *c = roar_chunker_create(&params);
    if (!c) {
        if (min_ms <= 0 || min_ms > params.max_ms) {
            throw_iae(env, "invalid minMs");
        } else {
            throw_oom(env, "chunker create failed");
        }
        return 0;
    }
    auto *h = new (std::nothrow) ChunkerHandle{c, 0};
    if (!h) {
        roar_chunker_free(c);
        throw_oom(env, "chunker handle allocation failed");
        return 0;
    }
    return static_cast<jlong>(reinterpret_cast<uintptr_t>(h));
}

JNIEXPORT void JNICALL
Java_dev_azaeldrm_roar_Core_chunkerFree(JNIEnv *, jobject, jlong handle) {
    if (handle == 0) return;
    auto *h = reinterpret_cast<ChunkerHandle *>(static_cast<uintptr_t>(handle));
    roar_chunker_free(h->chunker);
    delete h;
}

JNIEXPORT jboolean JNICALL
Java_dev_azaeldrm_roar_Core_chunkerFeed(JNIEnv *env, jobject, jlong handle, jobject pcm,
                                        jint offset, jint count, jdouble rms, jintArray piece) {
    ChunkerHandle *h = as_chunker(env, handle);
    if (!h) return JNI_FALSE;
    const int16_t *ptr = nullptr;
    jlong cap_samples = 0;
    if (!direct_pcm16(env, pcm, ptr, cap_samples)) return JNI_FALSE;
    if (!check_piece_array(env, piece)) return JNI_FALSE;
    const int64_t end = static_cast<int64_t>(offset) + static_cast<int64_t>(count);
    if (offset < 0 || count < 0 || end > cap_samples || end > INT32_MAX) {
        throw_iae(env, "pcm range out of bounds");
        return JNI_FALSE;
    }
    if (end > h->max_end) h->max_end = static_cast<int32_t>(end);
    roar_piece p{};
    const int32_t fired = roar_chunker_feed(h->chunker, ptr, offset, count, rms, &p);
    if (fired) {
        write_piece(env, piece, p);
        return JNI_TRUE;
    }
    return JNI_FALSE;
}

JNIEXPORT jint JNICALL
Java_dev_azaeldrm_roar_Core_chunkerCapture(JNIEnv *env, jobject, jlong handle, jobject pcm,
                                           jint offset, jint count, jfloatArray level, jintArray piece) {
    ChunkerHandle *h = as_chunker(env, handle);
    if (!h) return 0;
    const int16_t *ptr = nullptr;
    jlong cap_samples = 0;
    if (!direct_pcm16(env, pcm, ptr, cap_samples)) return 0;
    if (!level || env->GetArrayLength(level) < 1) {
        throw_iae(env, "level array needs at least 1 float");
        return 0;
    }
    if (!check_piece_array(env, piece)) return 0;
    const int64_t end = static_cast<int64_t>(offset) + static_cast<int64_t>(count);
    if (offset < 0 || count < 0 || end > cap_samples || end > INT32_MAX) {
        throw_iae(env, "pcm range out of bounds");
        return 0;
    }
    roar_block blk;
    roar_block_init(&blk);
    const roar_status st = roar_chunker_capture(h->chunker, ptr, offset, count, &blk);
    if (st != ROAR_OK) {
        throw_iae(env, roar_status_name(st));
        return 0;
    }
    if (blk.muted) return 2;
    if (end > h->max_end) h->max_end = static_cast<int32_t>(end);
    const jfloat lv = blk.level;
    env->SetFloatArrayRegion(level, 0, 1, &lv);
    if (blk.has_piece) {
        write_piece(env, piece, blk.piece);
        return 1;
    }
    return 0;
}

JNIEXPORT jint JNICALL
Java_dev_azaeldrm_roar_Core_chunkerFinish(JNIEnv *env, jobject, jlong handle, jobject pcm,
                                          jboolean strict, jintArray span, jlongArray audio_ms, jintArray piece) {
    ChunkerHandle *h = as_chunker(env, handle);
    if (!h) return 0;
    const int16_t *ptr = nullptr;
    jlong cap_samples = 0;
    if (!direct_pcm16(env, pcm, ptr, cap_samples)) return 0;
    if (cap_samples < h->max_end) {
        throw_iae(env, "pcm buffer smaller than fed audio");
        return 0;
    }
    if (!span || env->GetArrayLength(span) < 3) {
        throw_iae(env, "span array needs at least 3 ints");
        return 0;
    }
    if (!audio_ms || env->GetArrayLength(audio_ms) < 1) {
        throw_iae(env, "audioMs array needs at least 1 long");
        return 0;
    }
    if (!check_piece_array(env, piece)) return 0;

    roar_finish fin;
    roar_finish_init(&fin);
    const roar_status st = roar_chunker_finish(h->chunker, ptr, strict ? 1 : 0, &fin);
    if (st != ROAR_OK) {
        throw_iae(env, roar_status_name(st));
        return 0;
    }
    const jint sp[3] = {fin.start, fin.end, fin.has_tail ? 1 : 0};
    env->SetIntArrayRegion(span, 0, 3, sp);
    const jlong ams = static_cast<jlong>(fin.audio_ms);
    env->SetLongArrayRegion(audio_ms, 0, 1, &ams);
    if (fin.has_tail) write_piece(env, piece, fin.tail);
    return fin.kind;
}

JNIEXPORT jboolean JNICALL
Java_dev_azaeldrm_roar_Core_chunkerSpeechSpan(JNIEnv *env, jobject, jlong handle, jboolean strict, jintArray span) {
    ChunkerHandle *h = as_chunker(env, handle);
    if (!h) return JNI_FALSE;
    if (!span || env->GetArrayLength(span) < 2) {
        throw_iae(env, "span array needs at least 2 ints");
        return JNI_FALSE;
    }
    int32_t s = 0, e = 0;
    if (!roar_chunker_speech_span(h->chunker, strict ? 1 : 0, &s, &e)) return JNI_FALSE;
    const jint sp[2] = {s, e};
    env->SetIntArrayRegion(span, 0, 2, sp);
    return JNI_TRUE;
}

JNIEXPORT jstring JNICALL
Java_dev_azaeldrm_roar_Core_chunkerDescribe(JNIEnv *env, jobject, jlong handle) {
    ChunkerHandle *h = as_chunker(env, handle);
    if (!h) return nullptr;
    char *desc = roar_chunker_describe(h->chunker);
    if (!desc) {
        throw_oom(env, "chunkerDescribe failed");
        return nullptr;
    }
    jstring out = env->NewStringUTF(desc);
    roar_string_free(desc);
    return out;
}

JNIEXPORT void JNICALL
Java_dev_azaeldrm_roar_Core_pcmToFloat(JNIEnv *env, jobject, jobject pcm, jint start, jint end, jobject out) {
    const int16_t *in_ptr = nullptr;
    jlong in_cap = 0;
    if (!direct_pcm16(env, pcm, in_ptr, in_cap)) return;
    float *out_ptr = nullptr;
    jlong out_cap = 0;
    if (!direct_float_rw(env, out, out_ptr, out_cap)) return;
    if (start < 0 || end < start || end > in_cap) {
        throw_iae(env, "pcm range out of bounds");
        return;
    }
    const roar_status st = roar_pcm16_to_float(in_ptr, start, end, out_ptr, static_cast<size_t>(out_cap));
    if (st != ROAR_OK) throw_iae(env, roar_status_name(st));
}

JNIEXPORT jlong JNICALL
Java_dev_azaeldrm_roar_Core_split(JNIEnv *env, jobject, jobject audio, jint count, jboolean strict) {
    const float *ptr = nullptr;
    jlong cap = 0;
    if (!direct_float_ro(env, audio, ptr, cap)) return 0;
    if (count < 0 || count > cap) {
        throw_iae(env, "audio count out of bounds");
        return 0;
    }
    roar_pieces *pieces = nullptr;
    const roar_status st = roar_split(ptr, static_cast<size_t>(count), strict ? 1 : 0, &pieces);
    if (st == ROAR_ERR_OOM) {
        throw_oom(env, roar_status_name(st));
        return 0;
    }
    if (st != ROAR_OK) {
        throw_iae(env, roar_status_name(st));
        return 0;
    }
    return static_cast<jlong>(reinterpret_cast<uintptr_t>(pieces));
}

JNIEXPORT jint JNICALL
Java_dev_azaeldrm_roar_Core_piecesCount(JNIEnv *env, jobject, jlong handle) {
    roar_pieces *p = as_pieces(env, handle);
    if (!p) return 0;
    return roar_pieces_count(p);
}

JNIEXPORT jint JNICALL
Java_dev_azaeldrm_roar_Core_piecesGet(JNIEnv *env, jobject, jlong handle, jint index, jintArray piece) {
    roar_pieces *ps = as_pieces(env, handle);
    if (!ps) return 0;
    if (!check_piece_array(env, piece)) return 0;
    roar_piece p{};
    const float *pcm = nullptr;
    size_t count = 0;
    const roar_status st = roar_pieces_get(ps, index, &p, &pcm, &count);
    if (st != ROAR_OK) {
        throw_iae(env, roar_status_name(st));
        return 0;
    }
    write_piece(env, piece, p);
    return static_cast<jint>(count);
}

JNIEXPORT void JNICALL
Java_dev_azaeldrm_roar_Core_piecesCopy(JNIEnv *env, jobject, jlong handle, jint index, jobject out) {
    roar_pieces *ps = as_pieces(env, handle);
    if (!ps) return;
    float *out_ptr = nullptr;
    jlong out_cap = 0;
    if (!direct_float_rw(env, out, out_ptr, out_cap)) return;
    roar_piece p{};
    const float *pcm = nullptr;
    size_t count = 0;
    const roar_status st = roar_pieces_get(ps, index, &p, &pcm, &count);
    if (st != ROAR_OK) {
        throw_iae(env, roar_status_name(st));
        return;
    }
    if (static_cast<size_t>(out_cap) < count) {
        throw_iae(env, "output FloatBuffer too small");
        return;
    }
    if (count > 0 && pcm) {
        std::memcpy(out_ptr, pcm, count * sizeof(float));
    }
}

JNIEXPORT void JNICALL
Java_dev_azaeldrm_roar_Core_piecesFree(JNIEnv *, jobject, jlong handle) {
    roar_pieces_free(reinterpret_cast<roar_pieces *>(static_cast<uintptr_t>(handle)));
}

JNIEXPORT jbyteArray JNICALL
Java_dev_azaeldrm_roar_Core_mergeTexts(JNIEnv *env, jobject, jbyteArray prev, jbyteArray next,
                                       jboolean overlap, jbyteArray hints) {
    return jni_guard<jbyteArray>(env, nullptr, [&]() -> jbyteArray {
        if (!prev || !next) {
            throw_iae(env, "null text bytes");
            return nullptr;
        }
        std::string prev_s, next_s, hints_s;
        if (!read_bytes(env, prev, prev_s) || !read_bytes(env, next, next_s)) return nullptr;
        const char *hints_ptr = nullptr;
        if (hints) {
            if (!read_bytes(env, hints, hints_s)) return nullptr;
            hints_ptr = hints_s.c_str();
        }
        char *merged = roar_merge_texts(prev_s.c_str(), next_s.c_str(), overlap ? 1 : 0, hints_ptr);
        if (!merged) {
            throw_oom(env, "mergeTexts failed");
            return nullptr;
        }
        const size_t len = std::strlen(merged);
        if (len > static_cast<size_t>(INT32_MAX)) {
            roar_string_free(merged);
            throw_oom(env, "merged text too large");
            return nullptr;
        }
        jbyteArray out = env->NewByteArray(static_cast<jsize>(len));
        if (out && len > 0) {
            env->SetByteArrayRegion(out, 0, static_cast<jsize>(len), reinterpret_cast<const jbyte *>(merged));
        }
        roar_string_free(merged);
        return out;
    });
}

JNIEXPORT jint JNICALL
Java_dev_azaeldrm_roar_Core_wavSamples(JNIEnv *env, jobject, jbyteArray bytes) {
    if (!bytes) {
        throw_iae(env, "null wav bytes");
        return 0;
    }
    const jsize len = env->GetArrayLength(bytes);
    static const uint8_t kEmpty = 0;
    jbyte *raw = len > 0 ? env->GetByteArrayElements(bytes, nullptr) : nullptr;
    if (len > 0 && !raw) return 0;
    char err[256] = {};
    const int64_t n = roar_wav_samples(raw ? reinterpret_cast<const uint8_t *>(raw) : &kEmpty,
                                       static_cast<size_t>(len), err, sizeof(err));
    if (raw) env->ReleaseByteArrayElements(bytes, raw, JNI_ABORT);
    if (n < 0) {
        throw_iae(env, err[0] ? err : "invalid WAV");
        return 0;
    }
    if (n > INT32_MAX) {
        throw_iae(env, "WAV too large");
        return 0;
    }
    return static_cast<jint>(n);
}

JNIEXPORT void JNICALL
Java_dev_azaeldrm_roar_Core_wavRead(JNIEnv *env, jobject, jbyteArray bytes, jobject out) {
    if (!bytes) {
        throw_iae(env, "null wav bytes");
        return;
    }
    float *out_ptr = nullptr;
    jlong out_cap = 0;
    if (!direct_float_rw(env, out, out_ptr, out_cap)) return;
    const jsize len = env->GetArrayLength(bytes);
    static const uint8_t kEmpty = 0;
    jbyte *raw = len > 0 ? env->GetByteArrayElements(bytes, nullptr) : nullptr;
    if (len > 0 && !raw) return;
    char err[256] = {};
    const roar_status st = roar_wav_read(raw ? reinterpret_cast<const uint8_t *>(raw) : &kEmpty,
                                         static_cast<size_t>(len), out_ptr, static_cast<size_t>(out_cap),
                                         err, sizeof(err));
    if (raw) env->ReleaseByteArrayElements(bytes, raw, JNI_ABORT);
    if (st != ROAR_OK) throw_iae(env, err[0] ? err : roar_status_name(st));
}

JNIEXPORT jbyteArray JNICALL
Java_dev_azaeldrm_roar_Core_wavEncode(JNIEnv *env, jobject, jobject samples, jint count) {
    return jni_guard<jbyteArray>(env, nullptr, [&]() -> jbyteArray {
        const float *ptr = nullptr;
        jlong cap = 0;
        if (!direct_float_ro(env, samples, ptr, cap)) return nullptr;
        if (count < 0 || count > cap) {
            throw_iae(env, "sample count out of bounds");
            return nullptr;
        }
        const size_t sz = roar_wav_size_pcm16(static_cast<size_t>(count));
        if (sz == 0 || sz > static_cast<size_t>(INT32_MAX)) {
            throw_iae(env, "WAV too large");
            return nullptr;
        }
        std::vector<uint8_t> buf(sz);
        const roar_status st = roar_wav_write_pcm16(ptr, static_cast<size_t>(count), buf.data(), buf.size());
        if (st != ROAR_OK) {
            throw_iae(env, roar_status_name(st));
            return nullptr;
        }
        jbyteArray out = env->NewByteArray(static_cast<jsize>(sz));
        if (out) {
            env->SetByteArrayRegion(out, 0, static_cast<jsize>(sz), reinterpret_cast<const jbyte *>(buf.data()));
        }
        return out;
    });
}

JNIEXPORT jint JNICALL
Java_dev_azaeldrm_roar_Core_threadsFor(JNIEnv *env, jobject, jlongArray max_freqs, jint cores) {
    return jni_guard<jint>(env, 0, [&]() -> jint {
        if (!max_freqs) {
            throw_iae(env, "null maxFreqs");
            return 0;
        }
        const jsize len = env->GetArrayLength(max_freqs);
        std::vector<int64_t> freqs(static_cast<size_t>(len));
        if (len > 0) {
            static_assert(sizeof(jlong) == sizeof(int64_t));
            env->GetLongArrayRegion(max_freqs, 0, len, reinterpret_cast<jlong *>(freqs.data()));
            if (env->ExceptionCheck()) return 0;
        }
        return roar_threads_for(freqs.empty() ? nullptr : freqs.data(), static_cast<int32_t>(freqs.size()), cores);
    });
}

}  // extern "C"
