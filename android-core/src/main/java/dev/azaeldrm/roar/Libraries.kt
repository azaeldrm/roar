package dev.azaeldrm.roar

import java.io.File
import java.nio.FloatBuffer

/** Unified pure-Rust libroar.so (engine/crates/roar-abi with --features jni): dictation on the CPU. */
internal object SpeechCpu : SpeechLib {
  init { System.loadLibrary("roar") }
  override val processor = "CPU"
  override val routeName = "CPU"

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
 * Unified pure-Rust libroar.so Vulkan route: loads `libvulkan.so` at runtime via `dlopen` inside the native engine
 * with pipeline cache dir and priority passed through `roar_engine_params`. A failed load returns 0 cleanly so CPU
 * fallback runs.
 */
internal object SpeechVulkan : SpeechLib {
  override val processor = "GPU"
  override val routeName = "GPU+Vulkan"
  override val usesVulkan = true

  private val loader = NativeLibraryLoader(
    configure = ::ensureVulkanCacheDir,
    loadLibrary = { System.loadLibrary("roar"); true },
  )
  private val libraryLoaded: Boolean get() = loader.loaded

  private external fun nativeProbeGpu(): IntArray?
  private external fun nativeLoad(file: String, threads: Int, pipelineCacheDir: String?, lowPriority: Boolean): Long
  private external fun nativeOutOfMemory(): Boolean
  private external fun nativeFree(handle: Long)
  private external fun nativeTranscribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, language: String?, job: Long): ByteArray?
  private external fun nativeLastDetectedLanguage(): String?
  private external fun nativeLastEncMs(): Double
  private external fun nativeLastDecMs(): Double
  external override fun abort(job: Long)
  external override fun lastStatus(): String

  /** Asks the driver about the GPU without opening it; null when the library or Vulkan itself doesn't work. */
  fun probe(): VulkanGpu? = if (loader.ensureLoaded()) runCatching { VulkanGpu.of(nativeProbeGpu()) }.getOrNull() else null

  override fun load(file: String, threads: Int): Long {
    if (!loader.ensureLoaded()) return 0L
    ensureVulkanCacheDir()
    return runCatching {
      nativeLoad(file, threads, Engine.vulkanPipelineCache?.path, Engine.lowVulkanPriority)
    }.getOrDefault(0L)
  }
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

/**
 * Unified pure-Rust libroar.so Hexagon HTP route: loads `libcdsprpc.so` at runtime via `dlopen` and runs the
 * multi-gen `libroar_dsp_skel_v{73,75,79}.so` skeleton extracted into [dspLibDir]. A failed load returns 0 cleanly
 * so fallback runs.
 */
internal object SpeechHexagon : SpeechLib {
  override val processor = "NPU"
  private val loader = NativeLibraryLoader(
    configure = ::ensureVulkanCacheDir,
    loadLibrary = { System.loadLibrary("roar"); true },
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

  /** Loads [file] on Hexagon HTP with optional GPU decoder flag and extracted DSP skeleton directory [dspLibDir]. */
  fun load(file: String, threads: Int, gpuDecoder: Boolean, dspLibDir: String?): Long {
    if (!loader.ensureLoaded()) return 0L
    if (gpuDecoder) ensureVulkanCacheDir()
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

/** Binds [SpeechHexagon] to a specific decoder backend (Vulkan GPU or CPU) and lazy DSP library extraction. */
internal class HexagonRoute(
  private val lib: SpeechHexagon,
  private val gpuDecoder: Boolean,
  private val dspLibDir: () -> File?,
) : SpeechLib {
  override val processor = lib.processor
  override val routeName = if (gpuDecoder) "NPU+Vulkan" else "NPU+CPU"
  override val usesVulkan = gpuDecoder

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

/** Ensures the Vulkan pipeline cache directory exists before passing its path to the native engine. */
internal fun ensureVulkanCacheDir() {
  Engine.vulkanPipelineCache?.let { runCatching { it.mkdirs() } }
}
