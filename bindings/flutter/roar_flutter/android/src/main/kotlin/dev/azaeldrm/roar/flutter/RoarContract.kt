package dev.azaeldrm.roar.flutter

import dev.azaeldrm.roar.ErrorKind
import dev.azaeldrm.roar.HardwareEvent
import dev.azaeldrm.roar.HardwareEventType
import dev.azaeldrm.roar.HardwareReason
import dev.azaeldrm.roar.ModelInfo
import dev.azaeldrm.roar.ModelState
import dev.azaeldrm.roar.ModelStoreException
import dev.azaeldrm.roar.RoarException
import dev.azaeldrm.roar.RoarOptions
import dev.azaeldrm.roar.Route
import dev.azaeldrm.roar.TranscribeOptions
import dev.azaeldrm.roar.TranscribeResult
import dev.azaeldrm.roar.nextJob

/**
 * Shared channel, method, event, permission, and error contract between the
 * Android Kotlin plugin and the Dart `roar_flutter` package.
 *
 * Kept in sync with `lib/src/channel_contract.dart` (verified by contract tests).
 */
object RoarContract {
    const val METHOD_CHANNEL = "dev.azaeldrm.roar.flutter/roar"
    const val LEVEL_EVENT_CHANNEL = "dev.azaeldrm.roar.flutter/level"
    const val TRANSCRIPT_EVENT_CHANNEL = "dev.azaeldrm.roar.flutter/transcript"
    const val MODEL_STATE_EVENT_CHANNEL = "dev.azaeldrm.roar.flutter/model_state"
    const val HARDWARE_EVENT_CHANNEL = "dev.azaeldrm.roar.flutter/hardware_event"

    object Methods {
        // Direct FFI environment helpers.
        const val PREPARE_HEXAGON_DSP = "prepareHexagonDsp"
        const val GET_VULKAN_CACHE_DIR = "getVulkanCacheDir"
        const val GET_SUPPORTED_ABIS = "getSupportedAbis"
        const val GET_ENVIRONMENT = "getEnvironment"

        // Core engine contract.
        const val IS_SUPPORTED = "isSupported"
        const val VERIFY_MODEL = "verifyModel"
        const val LOAD = "load"
        const val UNLOAD = "unload"
        const val TRANSCRIBE = "transcribe"
        const val CANCEL = "cancel"
        const val YIELD_HARDWARE = "yieldHardware"
        const val RESUME_HARDWARE = "resumeHardware"
        const val IS_HARDWARE_YIELDED = "isHardwareYielded"
        const val CURRENT_ROUTE = "currentRoute"
        const val MODEL_INFO = "modelInfo"

        // Model store catalog, state, downloads, mirrors, and custom models.
        const val MODELS = "models"
        const val REGISTERED_MODELS = "registeredModels"
        const val MODEL_STATE = "modelState"
        const val DOWNLOAD_MODEL = "downloadModel"
        const val SET_MOBILE_DATA_DOWNLOADS = "setMobileDataDownloads"
        const val SET_MODEL_MIRROR = "setModelMirror"
        const val DELETE_MODEL = "deleteModel"
        const val REGISTER_MODEL = "registerModel"
        const val UNREGISTER_MODEL = "unregisterModel"

        // Microphone permission.
        const val CHECK_MICROPHONE_PERMISSION = "checkMicrophonePermission"
        const val REQUEST_MICROPHONE_PERMISSION = "requestMicrophonePermission"

        // Recorder dictation and WAV file transcription extras.
        const val START = "start"
        const val STOP = "stop"
        const val TRANSCRIBE_FILE = "transcribeFile"
    }

    object PermissionStatus {
        const val GRANTED = "granted"
        const val DENIED = "denied"
        const val PERMANENTLY_DENIED = "permanentlyDenied"
        const val NO_ACTIVITY = "noActivity"
    }

    object ErrorCodes {
        // Camel-case ErrorKind values (core engine errors).
        const val INVALID_USE = "invalidUse"
        const val OUT_OF_MEMORY = "outOfMemory"
        const val MODEL_INVALID = "modelInvalid"
        const val HARDWARE_FAILED = "hardwareFailed"
        const val NPU_BUSY = "npuBusy"
        const val ENGINE_BUSY = "engineBusy"
        const val CANCELLED = "cancelled"
        const val TIMEOUT = "timeout"
        const val INPUT = "input"
        const val INPUT_TOO_LONG = "inputTooLong"
        const val PERMISSION = "permission"
        const val INTERNAL = "internal"

        // RoarModelStore extra error codes (kept separate from ErrorKind).
        const val BAD_MODEL = "badModel"
        const val DUPLICATE_MODEL = "duplicateModel"
        const val BAD_URL = "badUrl"
        const val NO_MODEL = "noModel"
    }

    /** Normalized Flutter error payload emitted over [io.flutter.plugin.common.MethodChannel.Result.error]. */
    internal data class ErrorPayload(
        val code: String,
        val message: String,
        val details: Any?,
    )

    internal fun mapError(error: RoarException): ErrorPayload = ErrorPayload(
        code = error.kind.camelCase,
        message = error.detail.ifEmpty { error.kind.name },
        details = mapOf("retryable" to error.retryable),
    )

    internal fun mapModelStoreError(error: ModelStoreException): ErrorPayload = ErrorPayload(
        code = error.code,
        message = error.message ?: error.code,
        details = null,
    )

    internal fun parseRoute(raw: String?): Route = Route.fromWireName(raw)

    internal fun encodeRoute(route: Route): String = route.name

    internal fun encodeHardwareEventType(type: HardwareEventType): String = type.wireName

    internal fun encodeHardwareReason(reason: HardwareReason?): String? = reason?.wireName

    internal fun encodeHardwareEvent(event: HardwareEvent): Map<String, Any?> = event.toWireMap()

    internal fun encodeTranscribeResult(result: TranscribeResult): Map<String, Any?> = mapOf(
        "job" to result.job,
        "route" to encodeRoute(result.route),
        "fellBack" to result.fellBack,
        "fallbackReason" to encodeHardwareReason(result.fallbackReason),
        "hardwareWaitMs" to result.hardwareWaitMs,
        "firstOutputMs" to result.firstOutputMs,
        "totalMs" to result.totalMs,
        "stopped" to result.stopped,
        "text" to result.text,
        "routeDetail" to result.routeDetail,
        "language" to result.language,
        "audioMs" to result.audioMs,
        "melMs" to result.melMs,
        "encodeMs" to result.encodeMs,
        "decodeMs" to result.decodeMs,
        "swapMs" to result.swapMs,
    )

    internal fun encodeModelInfo(info: ModelInfo): Map<String, Any?> = info.toWireMap()

    internal fun encodeModelState(state: ModelState): Map<String, Any?> = state.toWireMap()

    internal fun parseRoarOptions(map: Map<*, *>?): RoarOptions = RoarOptions.fromMap(map)

    internal fun parseTranscribeOptions(
        map: Map<*, *>?,
        defaultJob: () -> Long = { nextJob() },
    ): TranscribeOptions {
        if (map == null) return TranscribeOptions(job = defaultJob())
        val job = when (val v = map["job"]) {
            null -> defaultJob()
            is Number -> v.toLong()
            else -> throw RoarException.of(ErrorKind.INVALID_USE, "options.job must be a number")
        }
        val hints = when (val v = map["hints"]) {
            null -> null
            is String -> v
            else -> throw RoarException.of(ErrorKind.INVALID_USE, "options.hints must be a string")
        }
        val language = when (val v = map["language"]) {
            null -> null
            is String -> v
            else -> throw RoarException.of(ErrorKind.INVALID_USE, "options.language must be a string")
        }
        val strict = when (val v = map["strict"]) {
            null -> null
            is Boolean -> v
            else -> throw RoarException.of(ErrorKind.INVALID_USE, "options.strict must be a boolean")
        }
        return TranscribeOptions(
            job = job,
            hints = hints,
            language = language,
            strict = strict,
        )
    }

    internal fun parseSamples(raw: Any?): FloatArray = when (raw) {
        is FloatArray -> raw
        is DoubleArray -> FloatArray(raw.size) { i -> raw[i].toFloat() }
        is List<*> -> FloatArray(raw.size) { i ->
            val v = raw[i]
            if (v is Number) {
                v.toFloat()
            } else {
                throw RoarException.of(ErrorKind.INVALID_USE, "samples[$i] must be a number")
            }
        }
        else -> throw RoarException.of(ErrorKind.INVALID_USE, "samples must be a float array")
    }
}
