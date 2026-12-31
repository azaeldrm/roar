package dev.azaeldrm.roar

import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.withLock

/**
 * Pure-Kotlin probe plan computed after validating [RoarOptions.skipRoutes].
 * Guarantees skipped routes under [Route.AUTO] (and unused routes under fixed selection)
 * never invoke NPU asset extraction or GPU/Vulkan probing closures.
 */
internal data class RouteProbePlan(
  val skipRoutesMask: Int,
  val allowNpu: Boolean,
  val allowGpu: Boolean,
) {
  companion object {
    fun of(options: RoarOptions): RouteProbePlan {
      val mask = encodeSkipRoutes(options.route, options.skipRoutes)
      val effectiveSkip = if (options.route == Route.AUTO) options.skipRoutes else emptySet()
      val allowNpu = options.route == Route.NPU ||
        (options.route == Route.AUTO && Route.NPU !in effectiveSkip)
      val allowGpu = options.route == Route.GPU ||
        (options.route == Route.AUTO && Route.GPU !in effectiveSkip)
      return RouteProbePlan(
        skipRoutesMask = mask,
        allowNpu = allowNpu,
        allowGpu = allowGpu,
      )
    }

    inline fun <N, G> resolve(
      options: RoarOptions,
      probeNpu: () -> N,
      probeGpu: () -> G,
    ): Pair<N?, G?> {
      val plan = of(options)
      val npu = if (plan.allowNpu) probeNpu() else null
      val gpu = if (plan.allowGpu) probeGpu() else null
      return npu to gpu
    }
  }
}

/**
 * Pure-Kotlin wrapper around a single native `roar_engine` handle in `libroar.so`.
 * Has zero `android.*` dependencies so it can be tested directly on the JVM.
 */
internal class RoarEngine private constructor(
  private val handle: AtomicLong,
  val model: ModelInfo,
  private val crashGuard: VulkanCrashGuard?,
) : AutoCloseable {
  private val handleLock = ReentrantReadWriteLock()
  private val closed = AtomicBoolean(false)
  private val deferredClose = AtomicBoolean(false)
  private val transcribeThread = AtomicReference<Thread?>(null)
  private val listenerGen = AtomicLong(0L)

  @Volatile private var _hardwareListener: HardwareListener? = null
  @Volatile private var hardwareBridge: NativeHardwareBridge? = null

  private fun ensureOpenLocked(): Long {
    if (closed.get()) throw RoarException.of(ErrorKind.INVALID_USE, "engine is closed")
    val h = handle.get()
    if (h == 0L) throw RoarException.of(ErrorKind.INVALID_USE, "engine is closed")
    return h
  }

  val route: Route
    get() = handleLock.readLock().withLock {
      Route.fromNative(Core.nativeEngineRoute(ensureOpenLocked()))
    }

  val isHardwareYielded: Boolean
    get() = handleLock.readLock().withLock {
      val h = handle.get()
      if (closed.get() || h == 0L) return false
      Core.nativeEngineIsHardwareYielded(h)
    }

  var hardwareListener: HardwareListener?
    get() = _hardwareListener
    set(value) {
      val gen = listenerGen.incrementAndGet()
      handleLock.readLock().withLock {
        val h = handle.get()
        if (closed.get() || h == 0L) {
          if (listenerGen.get() == gen) {
            _hardwareListener = null
            hardwareBridge = null
          }
          return
        }
        if (value == null) {
          Core.nativeEngineSetHardwareListener(h, null)
          if (listenerGen.get() == gen) {
            _hardwareListener = null
            hardwareBridge = null
          }
        } else {
          val bridge = NativeHardwareBridge { type, routeCode, reasonCode, job, waitedMs ->
            val evType = HardwareEventType.entries.getOrNull(type) ?: return@NativeHardwareBridge
            val ev = HardwareEvent(
              type = evType,
              route = Route.fromNative(routeCode),
              reason = HardwareReason.fromNative(reasonCode),
              waitedMs = waitedMs,
              job = job,
            )
            runCatching { value.onHardwareEvent(ev) }
          }
          Core.nativeEngineSetHardwareListener(h, bridge)
          if (listenerGen.get() == gen) {
            _hardwareListener = value
            hardwareBridge = bridge
          }
        }
      }
    }

  fun transcribe(
    samples: FloatArray,
    options: TranscribeOptions = TranscribeOptions(),
    listener: TranscribeListener? = null,
  ): TranscribeResult {
    val strictFlag = when (options.strict) {
      null -> -1
      false -> 0
      true -> 1
    }
    val outStrings = arrayOfNulls<String>(4)
    val outLongs = LongArray(2)
    val outDoubles = DoubleArray(7)
    val outInts = IntArray(4)
    val normalizedLang = normalizeLanguage(options.language)

    val status: Int
    val readLock = handleLock.readLock()
    readLock.lock()
    try {
      val h = ensureOpenLocked()
      transcribeThread.set(Thread.currentThread())
      try {
        status = Core.nativeEngineTranscribe(
          handle = h,
          samples = samples,
          job = options.job,
          hints = options.hints,
          language = normalizedLang,
          strict = strictFlag,
          listener = listener,
          outStrings = outStrings,
          outLongs = outLongs,
          outDoubles = outDoubles,
          outInts = outInts,
        )
      } finally {
        transcribeThread.set(null)
      }
    } finally {
      readLock.unlock()
    }
    if (deferredClose.compareAndSet(true, false)) {
      finishClose()
    }

    if (status != 0) {
      val kind = ErrorKind.fromNativeStatus(status)
      if (kind == ErrorKind.CANCELLED) {
        crashGuard?.onVulkanCancelled()
      }
      val detail = outStrings[3].orEmpty()
      throw RoarException.of(kind, detail)
    }

    val usedRoute = Route.fromNative(outInts[0])
    if (usedRoute == Route.GPU || outStrings[2]?.contains("Vulkan", ignoreCase = true) == true) {
      crashGuard?.onVulkanSuccess()
    }

    return TranscribeResult(
      job = outLongs[0],
      route = usedRoute,
      fellBack = outInts[1] != 0,
      fallbackReason = HardwareReason.fromNative(outInts[2]),
      hardwareWaitMs = outDoubles[0],
      firstOutputMs = outDoubles[1],
      totalMs = outDoubles[2],
      stopped = outInts[3] != 0,
      text = outStrings[0].orEmpty(),
      routeDetail = outStrings[2]?.takeIf { it.isNotEmpty() } ?: usedRoute.name,
      language = outStrings[1]?.takeIf { it.isNotEmpty() },
      audioMs = outLongs[1],
      melMs = outDoubles[3],
      encodeMs = outDoubles[4],
      decodeMs = outDoubles[5],
      swapMs = outDoubles[6],
    )
  }

  fun cancel(job: Long = 0L) {
    handleLock.readLock().withLock {
      val h = handle.get()
      if (closed.get() || h == 0L) return
      Core.nativeEngineCancel(h, job)
    }
  }

  fun yieldHardware(timeoutMs: Int = 1000): Boolean {
    val outError = arrayOfNulls<String>(1)
    val status = handleLock.readLock().withLock {
      Core.nativeEngineYield(ensureOpenLocked(), timeoutMs, outError)
    }
    return when (status) {
      0 -> true
      ErrorKind.TIMEOUT.nativeStatus -> false
      else -> throw RoarException.of(ErrorKind.fromNativeStatus(status), outError[0].orEmpty())
    }
  }

  fun resumeHardware() {
    val outError = arrayOfNulls<String>(1)
    val status = handleLock.readLock().withLock {
      Core.nativeEngineResume(ensureOpenLocked(), outError)
    }
    if (status != 0) {
      throw RoarException.of(ErrorKind.fromNativeStatus(status), outError[0].orEmpty())
    }
  }

  private fun finishClose() {
    val h: Long
    handleLock.writeLock().withLock {
      h = handle.getAndSet(0L)
      if (h != 0L) {
        _hardwareListener = null
        hardwareBridge = null
        // nativeEngineUnload cancels active work, waits, joins the event thread, and frees listener GlobalRef.
        Core.nativeEngineUnload(h)
      }
    }
    if (h != 0L) {
      crashGuard?.onVulkanCancelled()
    }
  }

  override fun close() {
    if (!closed.compareAndSet(false, true)) return
    // Wake any active job or yield waiter before taking the write lock.
    handleLock.readLock().withLock {
      val h = handle.get()
      if (h != 0L) {
        Core.nativeEngineCancel(h, 0L)
      }
    }
    if (transcribeThread.get() === Thread.currentThread()) {
      // Cannot upgrade readLock to writeLock on the same thread; let transcribe()'s exit unload safely.
      deferredClose.set(true)
      return
    }
    finishClose()
  }

  companion object {
    @Volatile private var currentLogger: LogListener? = null
    @Volatile private var defaultLogger: LogListener? = null
    @Volatile private var activeLogBridge: NativeLogBridge? = null

    fun load(
      model: File,
      options: RoarOptions = RoarOptions(),
      dspLibDir: File? = null,
      pipelineCacheDir: File? = null,
      crashGuard: VulkanCrashGuard? = null,
      resolvedThreads: Int = options.threads,
      disableVulkanOverride: Boolean = false,
    ): RoarEngine {
      if (options.threads < 0) {
        throw RoarException.of(ErrorKind.INVALID_USE, "threads must be >= 0")
      }
      if (options.npuWaitMs < 0) {
        throw RoarException.of(ErrorKind.INVALID_USE, "npuWaitMs must be >= 0")
      }
      val plan = RouteProbePlan.of(options)
      val disableVulkan = disableVulkanOverride || !plan.allowGpu || (crashGuard?.isDisabled() == true)
      val tryVulkan = !disableVulkan
      if (tryVulkan && crashGuard != null && !crashGuard.beforeVulkanTry()) {
        // Race with disable: keep going with Vulkan disabled.
        return load(
          model = model,
          options = options,
          dspLibDir = dspLibDir,
          pipelineCacheDir = pipelineCacheDir,
          crashGuard = crashGuard,
          resolvedThreads = resolvedThreads,
          disableVulkanOverride = true,
        )
      }

      val strictFlag = when (options.strict) {
        null -> -1
        false -> 0
        true -> 1
      }
      val outStatus = IntArray(1)
      val outError = arrayOfNulls<String>(1)
      val h = Core.nativeEngineLoad(
        modelPath = model.absolutePath,
        route = options.route.ordinal,
        threads = resolvedThreads,
        lowPriority = options.lowPriority,
        npuWaitMs = options.npuWaitMs,
        dspLibDir = dspLibDir?.absolutePath,
        pipelineCacheDir = pipelineCacheDir?.absolutePath,
        strict = strictFlag,
        disableVulkan = disableVulkan,
        skipRoutes = plan.skipRoutesMask,
        outStatus = outStatus,
        outError = outError,
      )
      if (h == 0L || outStatus[0] != 0) {
        if (tryVulkan) crashGuard?.onVulkanCleanFailure()
        val kind = ErrorKind.fromNativeStatus(if (outStatus[0] != 0) outStatus[0] else ErrorKind.INTERNAL.nativeStatus)
        throw RoarException.of(kind, outError[0].orEmpty())
      }

      val info = readModelInfo(h)
      return RoarEngine(AtomicLong(h), info, crashGuard)
    }

    fun verifyModel(model: File) {
      val outError = arrayOfNulls<String>(1)
      val status = Core.nativeVerifyModel(model.path, outError)
      if (status != 0) {
        throw RoarException.of(ErrorKind.fromNativeStatus(status), outError[0].orEmpty())
      }
    }

    fun isSupported(route: Route, dspLibDir: File? = null): Boolean =
      Core.nativeIsSupported(route.ordinal, dspLibDir?.absolutePath)

    fun setLogger(logger: LogListener?, defaultFallback: LogListener? = defaultLogger) {
      defaultLogger = defaultFallback
      currentLogger = logger
      val target = logger ?: defaultFallback
      if (target == null) {
        activeLogBridge = null
        Core.nativeSetLogger(null)
      } else {
        val bridge = NativeLogBridge { level, message ->
          runCatching { target.onLog(LogLevel.fromNative(level), message) }
        }
        activeLogBridge = bridge
        Core.nativeSetLogger(bridge)
      }
    }

    internal fun log(level: LogLevel, message: String) {
      val target = currentLogger ?: defaultLogger ?: return
      runCatching { target.onLog(level, message) }
    }

    private fun readModelInfo(handle: Long): ModelInfo {
      val outStrings = arrayOfNulls<String>(7)
      val outLongs = LongArray(2)
      val outBools = IntArray(4)
      val status = Core.nativeEngineModelInfo(handle, outStrings, outLongs, outBools)
      if (status != 0) {
        Core.nativeEngineUnload(handle)
        throw RoarException.of(ErrorKind.fromNativeStatus(status), "failed to read model info")
      }
      return ModelInfo(
        id = outStrings[0].orEmpty(),
        name = outStrings[1].orEmpty(),
        family = outStrings[2].orEmpty(),
        license = outStrings[3].orEmpty(),
        memoryBytes = outLongs[0],
        fileName = outStrings[4].orEmpty(),
        size = outLongs[1],
        sha256 = outStrings[5].orEmpty(),
        url = outStrings[6].orEmpty(),
        gpu = outBools[0] != 0,
        hints = outBools[1] != 0,
        strict = outBools[2] != 0,
        npu = outBools[3] != 0,
      )
    }
  }
}
