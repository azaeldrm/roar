package dev.azaeldrm.roar

import java.util.Locale

/** Monotonic job counter starting at 1, staying below 2^53 so JavaScript keeps it exact. */
fun nextJob(): Long = Core.nativeNextJob()

/** Log severity passed to [LogListener]. */
enum class LogLevel {
  INFO,
  WARN;

  companion object {
    fun fromNative(code: Int): LogLevel = if (code == 1) WARN else INFO
  }
}

/** Receives Roar's log lines (statuses and timings only; never spoken text). */
fun interface LogListener {
  fun onLog(level: LogLevel, message: String)
}

/**
 * Receives incremental transcription updates during [Roar.transcribe] or live sessions.
 * Returns `true` to continue, or `false` to stop cleanly (`TranscribeResult.stopped == true`).
 */
fun interface TranscribeListener {
  fun onText(committed: String, partial: String): Boolean
}

/** Hardware route preference or active route. */
enum class Route {
  AUTO,
  NPU,
  GPU,
  CPU;

  companion object {
    fun fromNative(code: Int): Route = entries.firstOrNull { it.ordinal == code } ?: CPU

    @JvmStatic
    fun fromWireName(raw: String?): Route {
      if (raw == null) return AUTO
      return when (raw.trim().uppercase(Locale.ROOT)) {
        "AUTO" -> AUTO
        "NPU" -> NPU
        "GPU" -> GPU
        "CPU" -> CPU
        else -> throw RoarException.of(ErrorKind.INVALID_USE, "Unknown route: $raw")
      }
    }
  }
}

/** Shared engine error kind, matching `roar_status` values `1..12` in `core/include/roar.h`. */
enum class ErrorKind {
  INVALID_USE,
  OUT_OF_MEMORY,
  MODEL_INVALID,
  HARDWARE_FAILED,
  NPU_BUSY,
  ENGINE_BUSY,
  CANCELLED,
  TIMEOUT,
  INPUT,
  INPUT_TOO_LONG,
  PERMISSION,
  INTERNAL;

  /** Whether retrying the same call later without changes can succeed. */
  val defaultRetryable: Boolean
    get() = this == NPU_BUSY || this == ENGINE_BUSY

  /** Native `roar_status` integer (`1..12`). */
  val nativeStatus: Int
    get() = ordinal + 1

  /** Camel-case wire name for platform bridge adapters. */
  val camelCase: String
    get() = when (this) {
      INVALID_USE -> "invalidUse"
      OUT_OF_MEMORY -> "outOfMemory"
      MODEL_INVALID -> "modelInvalid"
      HARDWARE_FAILED -> "hardwareFailed"
      NPU_BUSY -> "npuBusy"
      ENGINE_BUSY -> "engineBusy"
      CANCELLED -> "cancelled"
      TIMEOUT -> "timeout"
      INPUT -> "input"
      INPUT_TOO_LONG -> "inputTooLong"
      PERMISSION -> "permission"
      INTERNAL -> "internal"
    }

  companion object {
    fun fromNativeStatus(code: Int): ErrorKind = when (code) {
      1 -> INVALID_USE
      2 -> OUT_OF_MEMORY
      3 -> MODEL_INVALID
      4 -> HARDWARE_FAILED
      5 -> NPU_BUSY
      6 -> ENGINE_BUSY
      7 -> CANCELLED
      8 -> TIMEOUT
      9 -> INPUT
      10 -> INPUT_TOO_LONG
      11 -> PERMISSION
      12 -> INTERNAL
      else -> INTERNAL
    }
  }
}

/** Core exception thrown by [Roar] and its engine layers. */
class RoarException @JvmOverloads constructor(
  val kind: ErrorKind,
  val retryable: Boolean,
  val detail: String = "",
  cause: Throwable? = null,
) : RuntimeException(if (detail.isNotEmpty()) "${kind.name}: $detail" else kind.name, cause) {
  companion object {
    @JvmOverloads
    fun of(kind: ErrorKind, detail: String = "", cause: Throwable? = null): RoarException =
      RoarException(kind, kind.defaultRetryable, detail, cause)
  }
}

/** Hardware transition event type, matching `roar_hardware_event_type` (`0..5`). */
enum class HardwareEventType {
  YIELDED,
  RESUMED,
  WAITING,
  FELL_BACK,
  RETURNED,
  NPU_DROPPED;

  /** Camel-case wire name for platform bridge adapters. */
  val wireName: String
    get() = when (this) {
      YIELDED -> "yielded"
      RESUMED -> "resumed"
      WAITING -> "waiting"
      FELL_BACK -> "fellBack"
      RETURNED -> "returned"
      NPU_DROPPED -> "npuDropped"
    }

  companion object {
    fun fromNative(code: Int): HardwareEventType =
      entries.firstOrNull { it.ordinal == code }
        ?: throw IllegalArgumentException("Unknown HardwareEventType code: $code")
  }
}

/** Reason for a hardware transition or fallback, matching `roar_hardware_reason` (`1..4`; `0` maps to null). */
enum class HardwareReason {
  NPU_BUSY,
  NPU_FAILED,
  NOT_SUPPORTED,
  APP_REQUEST;

  /** Camel-case wire name for platform bridge adapters. */
  val wireName: String
    get() = when (this) {
      NPU_BUSY -> "npuBusy"
      NPU_FAILED -> "npuFailed"
      NOT_SUPPORTED -> "notSupported"
      APP_REQUEST -> "appRequest"
    }

  companion object {
    fun fromNative(code: Int): HardwareReason? = when (code) {
      0 -> null
      1 -> NPU_BUSY
      2 -> NPU_FAILED
      3 -> NOT_SUPPORTED
      4 -> APP_REQUEST
      else -> null
    }
  }
}

/** Delivered in order on an engine-owned thread whenever hardware state changes. Never contains speech or audio. */
class HardwareEvent(
  val type: HardwareEventType,
  val route: Route,
  val reason: HardwareReason?,
  val waitedMs: Double,
  val job: Long,
) {
  fun toWireMap(): Map<String, Any?> = mapOf(
    "type" to type.wireName,
    "route" to route.name,
    "reason" to reason?.wireName,
    "waitedMs" to waitedMs,
    "job" to job,
  )

  override fun equals(other: Any?): Boolean =
    this === other || (other is HardwareEvent &&
      type == other.type &&
      route == other.route &&
      reason == other.reason &&
      waitedMs.toBits() == other.waitedMs.toBits() &&
      job == other.job)

  override fun hashCode(): Int {
    var result = type.hashCode()
    result = 31 * result + route.hashCode()
    result = 31 * result + (reason?.hashCode() ?: 0)
    result = 31 * result + waitedMs.toBits().hashCode()
    result = 31 * result + job.hashCode()
    return result
  }

  override fun toString(): String =
    "HardwareEvent(type=$type, route=$route, reason=$reason, waitedMs=$waitedMs, job=$job)"
}

/** Receives hardware transition events for a loaded [Roar] instance. */
fun interface HardwareListener {
  fun onHardwareEvent(event: HardwareEvent)
}

/** Metadata describing the loaded model. For files outside the catalog, [id] is the file stem and [license] is empty. */
data class ModelInfo @JvmOverloads constructor(
  val id: String,
  val name: String,
  val family: String,
  val license: String,
  val memoryBytes: Long = 0L,
  val fileName: String = "",
  val size: Long = 0L,
  val sha256: String = "",
  val url: String = "",
  val gpu: Boolean = true,
  val hints: Boolean = true,
  val strict: Boolean = false,
  val npu: Boolean = true,
) {
  fun toWireMap(): Map<String, Any?> = mapOf(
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
}

/** Options passed to [Roar.load]. */
data class RoarOptions @JvmOverloads constructor(
  val route: Route = Route.AUTO,
  val threads: Int = 0,
  val lowPriority: Boolean = true,
  val npuWaitMs: Int = 250,
  val strict: Boolean? = null,
  val skipRoutes: Set<Route> = emptySet(),
) {
  companion object {
    @JvmStatic
    fun fromMap(map: Map<*, *>?): RoarOptions {
      if (map == null) return RoarOptions()
      val route = when (val v = map["route"]) {
        null -> Route.AUTO
        is String -> Route.fromWireName(v)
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
          if (item is String) Route.fromWireName(item)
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
  }
}

/** Options passed to [Roar.transcribe]. */
data class TranscribeOptions @JvmOverloads constructor(
  val job: Long = nextJob(),
  val hints: String? = null,
  val language: String? = null,
  val strict: Boolean? = null,
) {
  override fun toString(): String =
    "TranscribeOptions(job=$job, hasHints=${hints != null}, language=$language, strict=$strict)"
}

/** Outcome of a single transcription job. */
data class TranscribeResult @JvmOverloads constructor(
  val job: Long,
  val route: Route,
  val fellBack: Boolean,
  val fallbackReason: HardwareReason?,
  val hardwareWaitMs: Double,
  val firstOutputMs: Double,
  val totalMs: Double,
  val stopped: Boolean,
  val text: String,
  val routeDetail: String = route.name,
  val language: String? = null,
  val audioMs: Long = 0L,
  val melMs: Double = 0.0,
  val encodeMs: Double = 0.0,
  val decodeMs: Double = 0.0,
  val swapMs: Double = 0.0,
) {
  override fun toString(): String =
    "TranscribeResult(job=$job, route=$route, fellBack=$fellBack, fallbackReason=$fallbackReason, " +
      "hardwareWaitMs=$hardwareWaitMs, firstOutputMs=$firstOutputMs, totalMs=$totalMs, " +
      "stopped=$stopped, textBytes=${text.length}, routeDetail=$routeDetail, language=$language, " +
      "audioMs=$audioMs, melMs=$melMs, encodeMs=$encodeMs, decodeMs=$decodeMs, swapMs=$swapMs)"
}

/** Error thrown by [RoarModelStore] for download, mirror, registration, and storage errors (kept separate from [ErrorKind]). */
class ModelStoreException @JvmOverloads constructor(
  val code: String,
  message: String,
  cause: Throwable? = null,
) : RuntimeException(message, cause)

/** Download or readiness state of a speech model managed by [RoarModelStore]. */
data class ModelState(
  val model: String,
  val status: String,
  val percent: Int,
  val problem: String?,
  val bytes: Long,
  val size: Long,
) {
  fun toWireMap(): Map<String, Any?> = mapOf(
    "model" to model,
    "status" to status,
    "percent" to percent,
    "problem" to problem,
    "bytes" to bytes,
    "size" to size,
  )
}

/** Normalizes a language tag (trimmed, lowercase, or null if blank). */
internal fun normalizeLanguage(language: String?): String? =
  language?.trim()?.lowercase(Locale.ROOT)?.takeIf { it.isNotEmpty() }

private val ALL_CONCRETE_ROUTES = listOf(Route.NPU, Route.GPU, Route.CPU)

/** Returns the `roar_options.skip_routes` bit for this [Route] (`1 << ordinal`). */
internal fun Route.skipBit(): Int = 1 shl ordinal

/**
 * Validates and encodes [skipRoutes] into the `roar_options.skip_routes` bitmask.
 * - Throws [RoarException] ([ErrorKind.INVALID_USE]) if [Route.AUTO] is in [skipRoutes].
 * - For fixed (non-[Route.AUTO]) [route], ignores [skipRoutes] and returns `0`.
 * - Under [Route.AUTO], throws [ErrorKind.INVALID_USE] if all three concrete routes are skipped.
 */
internal fun encodeSkipRoutes(route: Route, skipRoutes: Set<Route>): Int {
  if (Route.AUTO in skipRoutes) {
    throw RoarException.of(ErrorKind.INVALID_USE, "skipRoutes must not contain Route.AUTO")
  }
  if (route != Route.AUTO) {
    return 0
  }
  if (skipRoutes.containsAll(ALL_CONCRETE_ROUTES)) {
    throw RoarException.of(ErrorKind.INVALID_USE, "skipRoutes cannot skip all routes under Route.AUTO")
  }
  var mask = 0
  for (r in skipRoutes) {
    mask = mask or r.skipBit()
  }
  return mask
}
