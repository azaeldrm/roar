package dev.azaeldrm.roar

import android.os.Build
import android.os.SystemClock
import android.util.Log
import java.io.File

/**
 * Process-wide Android engine holder: wires Android hardware detection, native libraries, clock, and logging into the
 * pure-Kotlin [SpeechWorker] and [Session].
 */
internal object Engine {
  /** Where the GPU library keeps compiled kernels (set by the module from the app's cache folder). */
  @Volatile var kernelCache: File? = null
  /** Cheap check that the Hexagon DSP skeleton asset + hash are packaged (never extracts). */
  @Volatile var dspAssetPresent: () -> Boolean = { false }
  /** Extracts the Hexagon DSP skeleton into app private storage on demand, or null when absent. */
  @Volatile var dspLibDir: () -> File? = { null }

  private val threads by lazy {
    val cores = Runtime.getRuntime().availableProcessors()
    val freqs = LongArray(cores) {
      runCatching { File("/sys/devices/system/cpu/cpu$it/cpufreq/cpuinfo_max_freq").readText().trim().toLong() }.getOrDefault(0L)
    }
    Core.threadsFor(freqs, cores)
  }

  /** The GPU library, configured as it loads (openclSettings). Null when it can't load (no libOpenCL.so on this
   * phone, or an x86_64 build). */
  private fun gpu(): SpeechLib? = runCatching { SpeechOpencl.also { it.lastStatus() } }
    .getOrElse { Log.i("roar", "no GPU engine: ${it.javaClass.simpleName}"); null }

  /** The Hexagon HTP engine with lazy DSP skeleton extraction. */
  private fun hexagon(decoder: NpuDecoder): SpeechLib =
    HexagonRoute(SpeechHexagon, gpuDecoder = decoder == NpuDecoder.GPU, dspLibDir = { dspLibDir() })

  private val hardwareNpuSupported = ModelPin.npuSupported(Build.SUPPORTED_ABIS.toList(), Build.SOC_MODEL, Build.BOARD)

  /** Whether this phone has the Hexagon v75 NPU AND the APK packages the DSP skeleton asset. */
  val npuSupported: Boolean get() = hardwareNpuSupported && runCatching { dspAssetPresent() }.getOrDefault(false)

  /** Whether this phone can load the OpenCL GPU engine: an Adreno/Intel GPU, or an NPU-capable Snapdragon. A Mali GPU
   * is rejected by ggml, so its phones load the CPU engine directly instead of probing the GPU for nothing. */
  val gpuEngineUsable = ModelPin.gpuEngineUsable(Build.SOC_MANUFACTURER, hardwareNpuSupported)

  /** Routes from [ModelPin.npuDecoder] when [npuSupported] is true, falling back cleanly to GPU (where [ModelPin.gpu]
   * and [gpuEngineUsable]) and then CPU. Phones without NPU support never load `libroar_hexagon.so`. */
  private val session = Session(
    { pin ->
      val hex = if (npuSupported) pin.npuDecoder?.let { hexagon(it) } else null
      listOfNotNull(hex, if (pin.gpu && gpuEngineUsable) gpu() else null, SpeechCpu)
    },
    { threads },
  ) { Log.i("roar", it) }

  internal val core = SpeechWorker(
    session = session,
    clockMs = { SystemClock.elapsedRealtime() },
    log = { Log.i("roar", it) },
  )

  val loadMs get() = core.loadMs
  val loadedPin get() = core.loadedPin
}
