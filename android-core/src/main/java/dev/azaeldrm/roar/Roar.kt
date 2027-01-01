package dev.azaeldrm.roar

import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.os.Looper
import android.util.Log
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

/**
 * On-device speech-to-text engine implementing the shared engine contract.
 * One loaded model per instance. Call [close] when done.
 */
class Roar internal constructor(
  private val engine: RoarEngine,
  private val isMainThread: () -> Boolean,
) : AutoCloseable {

  companion object {
    const val CURRENT_JOB: Long = 0L

    private const val LOG_TAG = "Roar"
    private val defaultLoggerInstalled = AtomicBoolean(false)
    private val DEFAULT_LOGGER = LogListener { level, message ->
      when (level) {
        LogLevel.WARN -> Log.w(LOG_TAG, message)
        LogLevel.INFO -> Log.i(LOG_TAG, message)
      }
    }

    /** Blocks while loading [model] from disk. Must not be called on the main thread. */
    @JvmOverloads
    @JvmStatic
    fun load(context: Context, model: File, options: RoarOptions = RoarOptions()): Roar {
      if (isAndroidMainThread()) {
        throw RoarException.of(ErrorKind.INVALID_USE, "Roar.load must not be called on the main thread")
      }
      // Validate skipRoutes before touching logging or any hardware probe.
      RouteProbePlan.of(options)
      ensureDefaultLogger()
      val app = context.applicationContext
      val (dspLibDir, gpuEnv) = RouteProbePlan.resolve(
        options = options,
        probeNpu = {
          if (npuHardwareSupported()) RoarAndroidDsp.prepareHexagonDsp(app) else null
        },
        probeGpu = {
          val cacheDir = File(app.cacheDir, "vulkan-pipelines")
          val guard = app.noBackupFilesDir?.let { dir ->
            VulkanCrashGuard(File(dir, "vulkan-guard"), RoarAndroidDsp.appVersionTag(app))
          }
          val disabled = (guard?.isDisabled() == true) || !vulkanTierUsable(app)
          Triple(cacheDir, guard, disabled)
        },
      )
      val pipelineCacheDir = gpuEnv?.first
      val crashGuard = gpuEnv?.second
      val disableVulkan = gpuEnv?.third ?: true
      val resolvedThreads = if (options.threads == 0) {
        val cores = Runtime.getRuntime().availableProcessors()
        Core.threadsFor(readCpuMaxFreqs(cores), cores)
      } else {
        options.threads
      }
      val engine = RoarEngine.load(
        model = model,
        options = options,
        dspLibDir = dspLibDir,
        pipelineCacheDir = pipelineCacheDir,
        crashGuard = crashGuard,
        resolvedThreads = resolvedThreads,
        disableVulkanOverride = disableVulkan,
      )
      return Roar(engine, ::isAndroidMainThread)
    }

    /** Checks that [model] exists and is a valid GGUF speech model. Throws [RoarException] on failure. */
    @JvmStatic
    fun verifyModel(model: File) {
      RoarEngine.verifyModel(model)
    }

    /** Reports whether [route] is supported on this device. */
    @JvmStatic
    fun isSupported(context: Context, route: Route): Boolean {
      val app = context.applicationContext
      return when (route) {
        Route.AUTO, Route.CPU -> true
        Route.GPU -> {
          val guard = app.noBackupFilesDir?.let { dir ->
            VulkanCrashGuard(File(dir, "vulkan-guard"), RoarAndroidDsp.appVersionTag(app))
          }
          if (guard?.isDisabled() == true) return false
          vulkanTierUsable(app) && RoarEngine.isSupported(Route.GPU, null)
        }
        Route.NPU -> {
          if (!npuHardwareSupported()) return false
          val dspLibDir = RoarAndroidDsp.prepareHexagonDsp(app) ?: return false
          RoarEngine.isSupported(Route.NPU, dspLibDir)
        }
      }
    }

    /** Sets the process-wide logger. Passing `null` restores Android logcat logging with tag `"Roar"`. */
    @JvmStatic
    fun setLogger(logger: LogListener?) {
      defaultLoggerInstalled.set(true)
      RoarEngine.setLogger(logger, DEFAULT_LOGGER)
    }

    private fun ensureDefaultLogger() {
      if (defaultLoggerInstalled.compareAndSet(false, true)) {
        RoarEngine.setLogger(null, DEFAULT_LOGGER)
      }
    }

    private fun isAndroidMainThread(): Boolean =
      Looper.myLooper() == Looper.getMainLooper()

    private fun socModel(): String? =
      if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL else null

    private fun socManufacturer(): String? =
      if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MANUFACTURER else null

    private fun npuHardwareSupported(): Boolean =
      ModelPin.npuSupported(Build.SUPPORTED_ABIS.toList(), socModel(), Build.BOARD)

    private fun vulkanTierUsable(app: Context): Boolean {
      fun hasVulkan(version: Int) = runCatching {
        app.packageManager.hasSystemFeature(PackageManager.FEATURE_VULKAN_HARDWARE_VERSION, version)
      }.getOrDefault(false)
      val npu = npuHardwareSupported()
      val canBeMali = !ModelPin.hasOwnGpu(socManufacturer(), npu)
      val tier = VulkanTier.of(
        abis = Build.SUPPORTED_ABIS.toList(),
        hasVulkan11 = hasVulkan(ModelPin.VULKAN_1_1),
        hasVulkan12 = hasVulkan(ModelPin.VULKAN_1_2),
        canBeMali = canBeMali,
        probe = { VulkanGpu.of(Core.nativeProbeGpu()) },
      )
      return tier != VulkanTier.NONE
    }

    private fun readCpuMaxFreqs(cores: Int = Runtime.getRuntime().availableProcessors()): LongArray =
      CpuTopology.probe(cores).metrics
  }

  /** Transcribes 16 kHz mono float PCM [samples]. Blocks; must not be called on the main thread. */
  @JvmOverloads
  fun transcribe(
    samples: FloatArray,
    options: TranscribeOptions = TranscribeOptions(),
    listener: TranscribeListener? = null,
  ): TranscribeResult {
    if (isMainThread()) {
      throw RoarException.of(ErrorKind.INVALID_USE, "Roar.transcribe must not be called on the main thread")
    }
    return engine.transcribe(samples, options, listener)
  }

  /** Metadata describing the loaded model. */
  val model: ModelInfo get() = engine.model

  /** Route the next job will try first. A single-job busy fallback does not change it; `NPU_DROPPED` does. */
  val route: Route get() = engine.route

  /** Cancels [job] (or the current job when [CURRENT_JOB]). Safe from any thread and when idle. */
  @JvmOverloads
  fun cancel(job: Long = CURRENT_JOB) = engine.cancel(job)

  /**
   * Requests yielding NPU and GPU at the next safe point and waits up to [timeoutMs].
   * Returns `true` when hardware is free, or `false` on timeout (the request stays in force until [resumeHardware]).
   * `timeoutMs = 0` is the only form allowed inside a job listener.
   */
  @JvmOverloads
  fun yieldHardware(timeoutMs: Int = 1000): Boolean = engine.yieldHardware(timeoutMs)

  /** Resumes hardware use after [yieldHardware]. Never blocks; allowed anywhere. */
  fun resumeHardware() = engine.resumeHardware()

  /** Whether the engine is currently yielded. */
  val isHardwareYielded: Boolean get() = engine.isHardwareYielded

  /** Listener receiving ordered hardware transition events on an engine-owned thread. */
  var hardwareListener: HardwareListener?
    get() = engine.hardwareListener
    set(value) { engine.hardwareListener = value }

  /** Cancels any active job, waits, joins the event thread, and frees native resources. Idempotent. */
  override fun close() = engine.close()
}
