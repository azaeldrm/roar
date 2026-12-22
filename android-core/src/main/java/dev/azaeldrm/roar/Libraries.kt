package dev.azaeldrm.roar

import android.system.Os
import java.io.File
import java.nio.FloatBuffer

/** transcribe.cpp through libroar.so (src/main/cpp/engine_jni.cpp): dictation on the CPU. */
internal object SpeechCpu : SpeechLib {
  init { System.loadLibrary("roar") }
  override val processor = "CPU"

  private external fun nativeLoad(file: String, threads: Int): Long
  private external fun nativeOutOfMemory(): Boolean
  private external fun nativeFree(handle: Long)
  private external fun nativeTranscribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, language: String?, job: Long): ByteArray?
  private external fun nativeLastDetectedLanguage(): String?
  private external fun nativeLastEncMs(): Double
  private external fun nativeLastDecMs(): Double

  override fun load(file: String, threads: Int): Long = nativeLoad(file, threads)
  override fun outOfMemory(): Boolean = nativeOutOfMemory()
  override fun free(handle: Long) = nativeFree(handle)
  override fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long): ByteArray? =
    transcribe(handle, pcm, count, hints, job, null)
  override fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long, language: String?): ByteArray? =
    nativeTranscribe(handle, pcm, count, hints, language, job)
  override fun lastDetectedLanguage(): String? = nativeLastDetectedLanguage()
  override fun lastEncMs(): Double = nativeLastEncMs()
  override fun lastDecMs(): Double = nativeLastDecMs()
  external override fun abort(job: Long)
  external override fun lastStatus(): String
}

/** libroar_opencl.so: dictation on the GPU, ggml's OpenCL backend (Qualcomm's Adreno kernels), the CPU for what
 * it can't run. Needs the phone's libOpenCL.so (the manifest's uses-native-library). */
internal object SpeechOpencl : SpeechLib {
  // ggml reads these once, as the library loads
  init { openclSettings(); System.loadLibrary("roar_opencl") }
  override val processor = "GPU"

  private external fun nativeLoad(file: String, threads: Int): Long
  private external fun nativeOutOfMemory(): Boolean
  private external fun nativeFree(handle: Long)
  private external fun nativeTranscribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, language: String?, job: Long): ByteArray?
  private external fun nativeLastDetectedLanguage(): String?
  private external fun nativeLastEncMs(): Double
  private external fun nativeLastDecMs(): Double

  override fun load(file: String, threads: Int): Long = nativeLoad(file, threads)
  override fun outOfMemory(): Boolean = nativeOutOfMemory()
  override fun free(handle: Long) = nativeFree(handle)
  override fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long): ByteArray? =
    transcribe(handle, pcm, count, hints, job, null)
  override fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long, language: String?): ByteArray? =
    nativeTranscribe(handle, pcm, count, hints, language, job)
  override fun lastDetectedLanguage(): String? = nativeLastDetectedLanguage()
  override fun lastEncMs(): Double = nativeLastEncMs()
  override fun lastDecMs(): Double = nativeLastDecMs()
  external override fun abort(job: Long)
  external override fun lastStatus(): String
}

/**
 * libroar_hexagon.so (src/main/cpp/engine_jni.cpp built with ROAR_JNI_HEXAGON): encoder on Qualcomm Hexagon HTP
 * through clean-room ggml-hexagon, paired with either the CPU or OpenCL GPU decoder. Loaded lazily on first use
 * with [openclSettings] applied before loading (ggml creates its single OpenCL context on first device enumeration,
 * for either decoder); a failed load returns 0 cleanly so CPU/GPU fallback runs.
 */
internal object SpeechHexagon : SpeechLib {
  override val processor = "NPU"
  private val loader = HexagonLibraryLoader(
    configureOpencl = ::openclSettings,
    loadLibrary = { System.loadLibrary("roar_hexagon"); true },
  )
  private val libraryLoaded: Boolean get() = loader.loaded

  private external fun nativeLoad(file: String, threads: Int, gpuDecoder: Boolean, dspLibDir: String?): Long
  private external fun nativeOutOfMemory(): Boolean
  private external fun nativeFree(handle: Long)
  private external fun nativeTranscribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, language: String?, job: Long): ByteArray?
  private external fun nativeLastDetectedLanguage(): String?
  private external fun nativeLastEncMs(): Double
  private external fun nativeLastDecMs(): Double
  external override fun abort(job: Long)
  external override fun lastStatus(): String

  /** Loads [file] on Hexagon HTP with CPU or GPU decoder and extracted DSP skeleton directory [dspLibDir]. */
  fun load(file: String, threads: Int, gpuDecoder: Boolean, dspLibDir: String?): Long {
    if (!loader.ensureLoaded()) return 0L
    return runCatching { nativeLoad(file, threads, gpuDecoder, dspLibDir) }.getOrDefault(0L)
  }

  override fun load(file: String, threads: Int): Long = load(file, threads, gpuDecoder = false, dspLibDir = null)
  override fun outOfMemory(): Boolean = libraryLoaded && runCatching { nativeOutOfMemory() }.getOrDefault(false)
  override fun free(handle: Long) { if (libraryLoaded) nativeFree(handle) }
  override fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long): ByteArray? =
    transcribe(handle, pcm, count, hints, job, null)
  override fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long, language: String?): ByteArray? =
    if (libraryLoaded) nativeTranscribe(handle, pcm, count, hints, language, job) else null
  override fun lastDetectedLanguage(): String? = if (libraryLoaded) nativeLastDetectedLanguage() else null
  override fun lastEncMs(): Double = if (libraryLoaded) nativeLastEncMs() else 0.0
  override fun lastDecMs(): Double = if (libraryLoaded) nativeLastDecMs() else 0.0
}

/** Binds [SpeechHexagon] to a specific decoder backend (CPU or GPU) and lazy DSP library extraction. */
internal class HexagonRoute(
  private val lib: SpeechHexagon,
  private val gpuDecoder: Boolean,
  private val dspLibDir: () -> File?,
) : SpeechLib {
  override val processor = lib.processor
  override fun load(file: String, threads: Int): Long {
    val dir = runCatching { dspLibDir() }.getOrNull() ?: return 0L
    return lib.load(file, threads, gpuDecoder, dir.path)
  }
  override fun outOfMemory(): Boolean = lib.outOfMemory()
  override fun free(handle: Long) = lib.free(handle)
  override fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long): ByteArray? =
    lib.transcribe(handle, pcm, count, hints, job)
  override fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long, language: String?): ByteArray? =
    lib.transcribe(handle, pcm, count, hints, job, language)
  override fun abort(job: Long) { runCatching { lib.abort(job) } }
  override fun lastStatus(): String = runCatching { lib.lastStatus() }.getOrDefault("not_loaded")
  override fun lastDetectedLanguage(): String? = lib.lastDetectedLanguage()
  override fun lastEncMs(): Double = lib.lastEncMs()
  override fun lastDecMs(): Double = lib.lastDecMs()
}

/**
 * ggml's OpenCL settings, set before libroar_opencl.so or libroar_hexagon.so first loads (ggml creates its single
 * OpenCL context at first device enumeration, regardless of decoder): the Adreno's own attention path (xmem SDPA,
 * ~1 s less per run), decoder attention on the GPU (transcribe-opencl.patch, compiler E031.45+), low GPU priority so
 * the phone's drawing goes first (at normal priority the encoder held frames up to a second), and compiled kernels
 * kept in the app's cache (Engine.kernelCache).
 */
internal fun openclSettings() {
  Os.setenv("GGML_OPENCL_XMEM_SDPA", "1", false)
  Os.setenv("GGML_OPENCL_A7X_FA_MIXED", "1", false)
  Os.setenv("GGML_OPENCL_PRIORITY", "low", false)
  Engine.kernelCache?.let { it.mkdirs(); Os.setenv("GGML_OPENCL_KERNEL_CACHE_DIR", it.path, false) }
}
