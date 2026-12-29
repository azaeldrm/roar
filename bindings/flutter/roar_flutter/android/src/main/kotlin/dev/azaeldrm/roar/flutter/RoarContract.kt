package dev.azaeldrm.roar.flutter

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

    object Methods {
        // Direct FFI environment helpers (preserved from v0.2.0 pass 1).
        const val PREPARE_HEXAGON_DSP = "prepareHexagonDsp"
        const val GET_VULKAN_CACHE_DIR = "getVulkanCacheDir"
        const val GET_SUPPORTED_ABIS = "getSupportedAbis"
        const val GET_ENVIRONMENT = "getEnvironment"

        // Hardware capabilities & catalog.
        const val MODELS = "models"
        const val REGISTERED_MODELS = "registeredModels"
        const val NPU_SUPPORTED = "npuSupported"
        const val GPU_SUPPORTED = "gpuSupported"
        const val VULKAN_SUPPORTED = "vulkanSupported"

        // Model state, downloads, mirrors, and custom models.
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

        // Dictation, file transcription, preload, and unload.
        const val START = "start"
        const val STOP = "stop"
        const val CANCEL = "cancel"
        const val TRANSCRIBE_FILE = "transcribeFile"
        const val LOAD = "load"
        const val UNLOAD = "unload"
    }

    object PermissionStatus {
        const val GRANTED = "granted"
        const val DENIED = "denied"
        const val PERMANENTLY_DENIED = "permanentlyDenied"
        const val NO_ACTIVITY = "noActivity"
    }

    object ErrorCodes {
        const val PERMISSION = "permission"
        const val NO_MODEL = "noModel"
        const val MIC = "mic"
        const val SILENT = "silent"
        const val MUTED = "muted"
        const val MEMORY = "memory"
        const val LOAD = "load"
        const val FAILED = "failed"
        const val FILE = "file"
        const val NO_CONTEXT = "noContext"
        const val BAD_MODEL = "badModel"
        const val DUPLICATE_MODEL = "duplicateModel"
        const val BAD_URL = "badUrl"
    }
}
