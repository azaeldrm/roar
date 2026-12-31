package dev.azaeldrm.roar

import android.content.Context
import expo.modules.kotlin.Promise
import expo.modules.kotlin.exception.CodedException
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors

/**
 * Thin Expo Modules adapter over the Draft 7 [Roar] core API plus [RoarModelStore], [RoarRecorder], and [RoarWav].
 * All blocking engine, model-loading, recording-drain, and hardware-yield calls execute off the Android main thread.
 */
class RoarVoiceModule : Module() {
  private val stateLock = Any()
  private val jobExecutor = Executors.newSingleThreadExecutor { r ->
    Thread(r, "roar-expo-job").apply { isDaemon = true }
  }
  private val controlExecutor = Executors.newSingleThreadExecutor { r ->
    Thread(r, "roar-expo-control").apply { isDaemon = true }
  }

  @Volatile private var destroyed = false
  @Volatile private var storeInstance: RoarModelStore? = null
  @Volatile private var roarInstance: Roar? = null
  private var loadedModelId: String? = null
  private var loadedOptions: RoarOptions? = null
  private var lastLoadMs: Long = 0L
  private var recorderInstance: RoarRecorder? = null
  private var activeModelId: String? = null

  private fun requireContext(): Context =
    appContext.reactContext ?: throw CodedException("noContext", "App context isn't available", null)

  private fun store(): RoarModelStore {
    storeInstance?.let { return it }
    val ctx = requireContext()
    return synchronized(stateLock) {
      if (destroyed) throw CodedException(ErrorKind.CANCELLED.camelCase, "Module is destroyed", null)
      storeInstance ?: RoarModelStore(ctx) { state ->
        runCatching { sendEvent("onDownload", state.toMap()) }
      }.also { storeInstance = it }
    }
  }

  private fun Throwable.toCoded(): CodedException = when (this) {
    is CodedException -> this
    is RoarException -> CodedException(kind.camelCase, detail.ifEmpty { kind.name }, cause)
    is ModelStoreException -> CodedException(code, message ?: code, cause)
    else -> CodedException(ErrorKind.INTERNAL.camelCase, message ?: "internal error", this)
  }

  private inline fun <T> mapped(block: () -> T): T = try {
    block()
  } catch (t: Throwable) {
    throw t.toCoded()
  }

  private fun parseRoute(raw: String): Route = when (raw.trim().uppercase(Locale.ROOT)) {
    "AUTO" -> Route.AUTO
    "NPU" -> Route.NPU
    "GPU" -> Route.GPU
    "CPU" -> Route.CPU
    else -> throw RoarException.of(ErrorKind.INVALID_USE, "Unknown route: $raw")
  }

  private fun parseLoadOptions(map: Map<String, Any?>?): RoarOptions {
    if (map == null) return RoarOptions()
    val route = when (val v = map["route"]) {
      null -> Route.AUTO
      is String -> parseRoute(v)
      else -> throw RoarException.of(ErrorKind.INVALID_USE, "options.route must be a string")
    }
    val threads = when (val v = map["threads"]) {
      null -> 0
      is Number -> v.toInt()
      else -> throw RoarException.of(ErrorKind.INVALID_USE, "options.threads must be a number")
    }
    val lowPriority = when (val v = map["lowPriority"]) {
      null -> true
      is Boolean -> v
      else -> throw RoarException.of(ErrorKind.INVALID_USE, "options.lowPriority must be a boolean")
    }
    val npuWaitMs = when (val v = map["npuWaitMs"]) {
      null -> 250
      is Number -> v.toInt()
      else -> throw RoarException.of(ErrorKind.INVALID_USE, "options.npuWaitMs must be a number")
    }
    val strict = when (val v = map["strict"]) {
      null -> null
      is Boolean -> v
      else -> throw RoarException.of(ErrorKind.INVALID_USE, "options.strict must be a boolean")
    }
    val skipRoutes = when (val v = map["skipRoutes"]) {
      null -> emptySet()
      is List<*> -> v.mapTo(linkedSetOf()) { item ->
        if (item is String) parseRoute(item)
        else throw RoarException.of(ErrorKind.INVALID_USE, "options.skipRoutes entries must be strings")
      }
      else -> throw RoarException.of(ErrorKind.INVALID_USE, "options.skipRoutes must be a list of route names")
    }
    return RoarOptions(
      route = route,
      threads = threads,
      lowPriority = lowPriority,
      npuWaitMs = npuWaitMs,
      strict = strict,
      skipRoutes = skipRoutes,
    )
  }

  private fun HardwareEventType.wireName(): String = when (this) {
    HardwareEventType.YIELDED -> "yielded"
    HardwareEventType.RESUMED -> "resumed"
    HardwareEventType.WAITING -> "waiting"
    HardwareEventType.FELL_BACK -> "fellBack"
    HardwareEventType.RETURNED -> "returned"
    HardwareEventType.NPU_DROPPED -> "npuDropped"
  }

  private fun HardwareReason.wireName(): String = when (this) {
    HardwareReason.NPU_BUSY -> "npuBusy"
    HardwareReason.NPU_FAILED -> "npuFailed"
    HardwareReason.NOT_SUPPORTED -> "notSupported"
    HardwareReason.APP_REQUEST -> "appRequest"
  }

  private fun Route.processorName(): String = when (this) {
    Route.NPU -> "NPU"
    Route.GPU -> "GPU"
    Route.CPU, Route.AUTO -> "CPU"
  }

  private fun ModelState.toMap(): Map<String, Any?> = mapOf(
    "model" to model,
    "status" to status,
    "percent" to percent,
    "problem" to problem,
    "bytes" to bytes,
    "size" to size,
  )

  private fun ModelInfo.toMap(): Map<String, Any?> = mapOf(
    "id" to id,
    "name" to name,
    "family" to family,
    "license" to license,
    "memoryBytes" to memoryBytes,
    "fileName" to fileName,
    "size" to size,
    "sha256" to sha256,
    "url" to url,
    "gpu" to gpu,
    "hints" to hints,
    "strict" to strict,
    "npu" to npu,
  )

  private fun TranscribeResult.toHeardMap(modelId: String, waitMs: Long): Map<String, Any?> = mapOf(
    "job" to job,
    "route" to route.name,
    "fellBack" to fellBack,
    "fallbackReason" to fallbackReason?.wireName(),
    "hardwareWaitMs" to hardwareWaitMs,
    "firstOutputMs" to firstOutputMs,
    "totalMs" to totalMs,
    "stopped" to stopped,
    "text" to text,
    "routeDetail" to routeDetail,
    "language" to language,
    "audioMs" to audioMs,
    "swapMs" to swapMs,
    "model" to modelId,
    "ms" to totalMs.toLong(),
    "waitMs" to waitMs,
    "processor" to route.processorName(),
  )

  private fun TranscribeResult.toFileMap(loadMs: Long): Map<String, Any?> = mapOf(
    "job" to job,
    "route" to route.name,
    "fellBack" to fellBack,
    "fallbackReason" to fallbackReason?.wireName(),
    "hardwareWaitMs" to hardwareWaitMs,
    "firstOutputMs" to firstOutputMs,
    "totalMs" to totalMs,
    "stopped" to stopped,
    "text" to text,
    "routeDetail" to routeDetail,
    "language" to language,
    "audioMs" to audioMs,
    "swapMs" to swapMs,
    "ms" to totalMs.toLong(),
    "loadMs" to loadMs,
  )

  private fun HardwareEvent.toMap(): Map<String, Any?> = mapOf(
    "type" to type.wireName(),
    "route" to route.name,
    "reason" to reason?.wireName(),
    "waitedMs" to waitedMs,
    "job" to job,
  )

  private fun runOnJob(promise: Promise, block: () -> Any?) {
    if (destroyed) {
      promise.reject(CodedException(ErrorKind.CANCELLED.camelCase, "Module is destroyed", null))
      return
    }
    try {
      jobExecutor.execute {
        try {
          promise.resolve(block())
        } catch (t: Throwable) {
          promise.reject(t.toCoded())
        }
      }
    } catch (t: Throwable) {
      promise.reject(t.toCoded())
    }
  }

  private fun runOnControl(promise: Promise, block: () -> Any?) {
    if (destroyed) {
      promise.reject(CodedException(ErrorKind.CANCELLED.camelCase, "Module is destroyed", null))
      return
    }
    try {
      controlExecutor.execute {
        try {
          promise.resolve(block())
        } catch (t: Throwable) {
          promise.reject(t.toCoded())
        }
      }
    } catch (t: Throwable) {
      promise.reject(t.toCoded())
    }
  }

  /** Must be called on `jobExecutor` only (blocks during verification and `Roar.load`). */
  private fun loadOrReuse(modelId: String, options: RoarOptions?): Pair<Roar, Long> {
    val existing = synchronized(stateLock) {
      if (destroyed) throw RoarException.of(ErrorKind.CANCELLED, "Module is destroyed")
      val cur = roarInstance
      if (cur != null && loadedModelId == modelId && (options == null || loadedOptions == options)) {
        return cur to lastLoadMs
      }
      cur
    }
    if (existing != null) {
      unloadCurrent()
    }
    val ctx = requireContext()
    val modelFile = store().modelFile(modelId)
      ?: throw ModelStoreException("noModel", "The speech model isn't ready on this phone")
    val effectiveOptions = options ?: RoarOptions()
    val startNs = System.nanoTime()
    val loaded = Roar.load(ctx, modelFile, effectiveOptions)
    val loadMs = (System.nanoTime() - startNs) / 1_000_000L
    loaded.hardwareListener = HardwareListener { event ->
      runCatching { sendEvent("onHardwareEvent", event.toMap()) }
    }
    val keep = synchronized(stateLock) {
      if (destroyed) {
        false
      } else {
        roarInstance = loaded
        loadedModelId = modelId
        loadedOptions = effectiveOptions
        lastLoadMs = loadMs
        true
      }
    }
    if (!keep) {
      loaded.hardwareListener = null
      loaded.close()
      throw RoarException.of(ErrorKind.CANCELLED, "Module is destroyed")
    }
    return loaded to loadMs
  }

  private fun unloadCurrent() {
    val rec: RoarRecorder?
    val cur: Roar?
    synchronized(stateLock) {
      rec = recorderInstance
      recorderInstance = null
      activeModelId = null
      cur = roarInstance
      roarInstance = null
      loadedModelId = null
      loadedOptions = null
      lastLoadMs = 0L
    }
    rec?.close()
    cur?.hardwareListener = null
    cur?.close()
  }

  override fun definition() = ModuleDefinition {
    Name("RoarVoice")

    Events("onLevel", "onDownload", "onTranscript", "onHardwareEvent")

    OnCreate {
      destroyed = false
      appContext.reactContext?.let { ctx ->
        synchronized(stateLock) {
          if (storeInstance == null) {
            storeInstance = RoarModelStore(ctx) { state ->
              runCatching { sendEvent("onDownload", state.toMap()) }
            }
          }
        }
      }
    }

    OnDestroy {
      val st: RoarModelStore?
      val rec: RoarRecorder?
      val cur: Roar?
      synchronized(stateLock) {
        destroyed = true
        st = storeInstance
        storeInstance = null
        rec = recorderInstance
        recorderInstance = null
        activeModelId = null
        cur = roarInstance
        roarInstance = null
        loadedModelId = null
        loadedOptions = null
        lastLoadMs = 0L
      }
      // Cancel immediately on the main thread, then run blocking joins/closes off-thread.
      cur?.cancel(Roar.CURRENT_JOB)
      cur?.hardwareListener = null
      jobExecutor.shutdownNow()
      controlExecutor.shutdownNow()
      if (rec != null || cur != null || st != null) {
        Thread({
          runCatching { rec?.close() }
          runCatching { cur?.close() }
          runCatching { st?.close() }
        }, "roar-expo-teardown").apply {
          isDaemon = true
          start()
        }
      }
    }

    Function("isSupported") { route: String ->
      mapped {
        val ctx = requireContext()
        Roar.isSupported(ctx, parseRoute(route))
      }
    }

    AsyncFunction("load") { model: String, options: Map<String, Any?>?, promise: Promise ->
      runOnJob(promise) {
        val parsed = parseLoadOptions(options)
        val (roar, _) = loadOrReuse(model, parsed)
        roar.model.toMap()
      }
    }

    AsyncFunction("unload") { promise: Promise ->
      runOnJob(promise) {
        unloadCurrent()
        null
      }
    }

    Function("verifyModel") { path: String ->
      mapped {
        Roar.verifyModel(File(path))
      }
    }

    AsyncFunction("yieldHardware") { timeoutMs: Int?, promise: Promise ->
      runOnControl(promise) {
        val cur = roarInstance ?: return@runOnControl true
        cur.yieldHardware(timeoutMs ?: 1000)
      }
    }

    Function("resumeHardware") {
      roarInstance?.resumeHardware()
      Unit
    }

    Function("isHardwareYielded") {
      roarInstance?.isHardwareYielded == true
    }

    Function("currentRoute") {
      roarInstance?.route?.name
    }

    Function("registerModel") { model: Map<String, Any?> ->
      mapped { store().registerModel(ModelValidation.fromMap(model)).toMap() }
    }

    AsyncFunction("unregisterModel") { id: String, promise: Promise ->
      runOnJob(promise) {
        val loadedMatches = synchronized(stateLock) { loadedModelId == id }
        if (loadedMatches) unloadCurrent()
        store().unregisterModel(id)
        null
      }
    }

    Function("setModelMirror") { id: String, url: String? ->
      mapped { store().setModelMirror(id, url) }
    }

    Function("modelState") { model: String ->
      mapped { store().modelState(model).toMap() }
    }

    Function("downloadModel") { model: String, mobileData: Boolean?, url: String?, sha256: String? ->
      mapped { store().downloadModel(model, mobileData == true, url, sha256) }
    }

    Function("setMobileDataDownloads") { allow: Boolean ->
      store().setMobileDataDownloads(allow)
    }

    AsyncFunction("deleteModel") { model: String, promise: Promise ->
      runOnJob(promise) {
        val loadedMatches = synchronized(stateLock) { loadedModelId == model }
        if (loadedMatches) unloadCurrent()
        store().deleteModel(model)
        null
      }
    }

    AsyncFunction("start") { model: String, hints: String?, live: Boolean?, promise: Promise ->
      runOnJob(promise) {
        val ctx = requireContext()
        val prevRec = synchronized(stateLock) {
          recorderInstance?.also {
            recorderInstance = null
            activeModelId = null
          }
        }
        prevRec?.close()

        val (roar, _) = loadOrReuse(model, null)
        val recorder = RoarRecorder(ctx, roar) { level, ms ->
          runCatching { sendEvent("onLevel", mapOf("level" to level, "ms" to ms)) }
        }
        val transcriptListener = if (live == true) {
          TranscribeListener { committed, partial ->
            runCatching {
              sendEvent("onTranscript", mapOf("committed" to committed, "partial" to partial))
            }
            true
          }
        } else {
          null
        }
        try {
          recorder.start(
            hints = hints,
            live = live == true,
            listener = transcriptListener,
          )
        } catch (t: Throwable) {
          recorder.close()
          throw t
        }
        val keep = synchronized(stateLock) {
          if (destroyed) {
            false
          } else {
            recorderInstance = recorder
            activeModelId = model
            true
          }
        }
        if (!keep) {
          recorder.close()
          throw RoarException.of(ErrorKind.CANCELLED, "Module is destroyed")
        }
        null
      }
    }

    AsyncFunction("stop") { hints: String?, promise: Promise ->
      runOnJob(promise) {
        val rec: RoarRecorder
        val modelId: String
        val waitMs: Long
        synchronized(stateLock) {
          rec = recorderInstance ?: throw RoarException.of(ErrorKind.INVALID_USE, "no active recording")
          modelId = activeModelId ?: loadedModelId.orEmpty()
          waitMs = lastLoadMs
          recorderInstance = null
          activeModelId = null
        }
        try {
          rec.stop(hints).toHeardMap(modelId, waitMs)
        } finally {
          rec.close()
        }
      }
    }

    Function("cancel") { job: Double? ->
      val targetJob = job?.toLong() ?: Roar.CURRENT_JOB
      val roar = roarInstance
      roar?.cancel(targetJob)
      if (targetJob == Roar.CURRENT_JOB) {
        val rec = synchronized(stateLock) { recorderInstance }
        if (rec != null && !controlExecutor.isShutdown) {
          runCatching {
            controlExecutor.execute {
              runCatching { rec.cancel() }
            }
          }
        }
      }
      Unit
    }

    AsyncFunction("transcribeFile") { model: String, path: String, hints: String?, promise: Promise ->
      runOnJob(promise) {
        val audioFile = File(path)
        val samples = RoarWav.readSamples(audioFile)
        val (roar, loadMs) = loadOrReuse(model, null)
        val result = roar.transcribe(samples, TranscribeOptions(hints = hints))
        result.toFileMap(loadMs)
      }
    }
  }
}
