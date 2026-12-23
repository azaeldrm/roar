package dev.azaeldrm.roar

import android.os.Build
import android.os.SystemClock
import android.util.Log
import java.io.File

/**
 * Process-wide Android engine holder: wires Android hardware detection, native libraries, Vulkan crash guard, clock,
 * and logging into the pure-Kotlin [SpeechWorker] and [Session].
 */
internal object Engine {
  /** Where `libroar_opencl.so` keeps compiled kernels (set by [Roar] from the app's cache folder). */
  @Volatile var kernelCache: File? = null
  /** Where Vulkan backends keep compiled shader pipelines (set by [Roar] from the app's cache folder). */
  @Volatile var vulkanPipelineCache: File? = null
  /** Cheap check that the Hexagon DSP skeleton asset + hash are packaged (never extracts). */
  @Volatile var dspAssetPresent: () -> Boolean = { false }
  /** Extracts the Hexagon DSP skeleton into app private storage on demand, or null when absent. */
  @Volatile var dspLibDir: () -> File? = { null }
  /** Whether the phone advertises `FEATURE_VULKAN_HARDWARE_VERSION` of at least 1.1 and 1.2 (set by [Roar]). */
  @Volatile var hasVulkan11: Boolean = false
  @Volatile var hasVulkan12: Boolean = false

  private val lowVulkanPriorityFlag = StickyFlag()
  /** Process-wide sticky flag: true once any [Roar] instance requests `lowGpuPriority = true`. */
  val lowVulkanPriority: Boolean get() = lowVulkanPriorityFlag.isSet

  /** Latches low Vulkan GPU queue priority (`GGML_VK_PRIORITY=low`) for the rest of the process when [low] is true. */
  fun requestLowVulkanPriority(low: Boolean) {
    lowVulkanPriorityFlag.request(low)
  }

  private val guardLock = Any()
  @Volatile private var crashGuard: VulkanCrashGuard? = null

  /** Initializes the process-wide Vulkan crash guard once from [markerFile] and app+OS build [tag]. */
  fun configureCrashGuard(markerFile: File?, tag: String) {
    if (markerFile == null || crashGuard != null) return
    synchronized(guardLock) {
      if (crashGuard == null) {
        crashGuard = VulkanCrashGuard(markerFile, tag)
      }
    }
  }

  private val threads by lazy {
    val cores = Runtime.getRuntime().availableProcessors()
    val freqs = LongArray(cores) {
      runCatching { File("/sys/devices/system/cpu/cpu$it/cpufreq/cpuinfo_max_freq").readText().trim().toLong() }.getOrDefault(0L)
    }
    Core.threadsFor(freqs, cores)
  }

  private val hardwareNpuSupported = ModelPin.npuSupported(Build.SUPPORTED_ABIS.toList(), Build.SOC_MODEL, Build.BOARD)

  /** Whether this phone has the Hexagon v75 NPU AND the APK packages the DSP skeleton asset. */
  val npuSupported: Boolean get() = hardwareNpuSupported && runCatching { dspAssetPresent() }.getOrDefault(false)

  /** Whether this phone can load the OpenCL GPU engine: an Adreno/Intel GPU, or an NPU-capable Snapdragon. */
  val gpuEngineUsable = ModelPin.gpuEngineUsable(Build.SOC_MANUFACTURER, hardwareNpuSupported)

  /** Asked once per process, after [Roar] has set the fields above. */
  private val vulkanTier by lazy {
    VulkanTier.of(
      abis = Build.SUPPORTED_ABIS.toList(),
      hasVulkan11 = hasVulkan11,
      hasVulkan12 = hasVulkan12,
      canBeMali = !gpuEngineUsable, // Snapdragon has Adreno, Intel its own
      probe = ::probeGpu,
    ).also { Log.i("roar", "vulkan: $it") }
  }

  /** A driver that crashes here is counted like one that crashes while loading a model. */
  private fun probeGpu(): VulkanGpu? {
    val guard = crashGuard
    if (guard?.beforeVulkanTry() == false) return null
    return try { SpeechVulkan.probe() } finally { guard?.onVulkanCancelled() }
  }

  /** Whether this phone's Mali runs roar's own shaders, so Whisper large-v3-turbo uses Vulkan too. */
  val maliShaders: Boolean get() = vulkanTier == VulkanTier.MALI

  /** Whether this phone can run the Vulkan backend ([vulkanTier]) and it isn't disabled by failure or crash guard. */
  val vulkanSupported: Boolean get() = !session.vulkanDisabled && vulkanUsable()

  private fun vulkanUsable() = crashGuard?.isDisabled() != true && vulkanTier != VulkanTier.NONE

  /** Ordered routes for [pin] on this phone. [Session] skips Vulkan routes once [Session.vulkanDisabled] is set. */
  private fun routesFor(pin: ModelPin): List<SpeechLib> {
    return ModelPin.routeOrder(
      pin = pin,
      npuUsable = npuSupported,
      openclUsable = gpuEngineUsable,
      vulkanUsable = vulkanUsable(),
      maliShaders = maliShaders,
    ).map { kind ->
      when (kind) {
        RouteKind.HEXAGON_VULKAN -> HexagonRoute(SpeechHexagon, gpuDecoder = true, dspLibDir = { dspLibDir() })
        RouteKind.HEXAGON_CPU -> HexagonRoute(SpeechHexagon, gpuDecoder = false, dspLibDir = { dspLibDir() })
        RouteKind.VULKAN -> SpeechVulkan
        RouteKind.OPENCL -> SpeechOpencl
        RouteKind.CPU -> SpeechCpu
      }
    }
  }

  private val session = Session(
    engines = ::routesFor,
    threads = { threads },
    log = { Log.i("roar", it) },
    vulkanGuard = { crashGuard },
  )

  internal val core = SpeechWorker(
    session = session,
    clockMs = { SystemClock.elapsedRealtime() },
    log = { Log.i("roar", it) },
  )

  val loadMs get() = core.loadMs
  val loadedPin get() = core.loadedPin
}
