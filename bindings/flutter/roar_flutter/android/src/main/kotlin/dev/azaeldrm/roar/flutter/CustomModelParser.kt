package dev.azaeldrm.roar.flutter

import dev.azaeldrm.roar.CustomModel
import dev.azaeldrm.roar.ModelStoreException
import kotlin.math.floor

/**
 * Parses a MethodChannel map payload into a [CustomModel], matching
 * `ModelValidation.fromMap` in `android-core`.
 */
internal object CustomModelParser {
    fun fromMap(map: Map<*, *>): CustomModel {
        val id = map["id"] as? String
            ?: throw ModelStoreException(RoarContract.ErrorCodes.BAD_MODEL, "Model id is required")
        val family = map["family"] as? String
            ?: throw ModelStoreException(RoarContract.ErrorCodes.BAD_MODEL, "Model family is required")

        val path = when (val v = map["path"]) {
            null -> null
            is String -> v
            else -> throw ModelStoreException(RoarContract.ErrorCodes.BAD_MODEL, "Model path must be a string")
        }
        val url = when (val v = map["url"]) {
            null -> null
            is String -> v
            else -> throw ModelStoreException(RoarContract.ErrorCodes.BAD_MODEL, "Model url must be a string")
        }
        val sha256 = when (val v = map["sha256"]) {
            null -> null
            is String -> v
            else -> throw ModelStoreException(RoarContract.ErrorCodes.BAD_MODEL, "Model sha256 must be a string")
        }
        val size = when (val v = map["size"]) {
            null -> null
            is Number -> {
                val d = v.toDouble()
                if (!d.isFinite() || d != floor(d) || d <= 0.0 || d > Long.MAX_VALUE.toDouble()) {
                    throw ModelStoreException(
                        RoarContract.ErrorCodes.BAD_MODEL,
                        "Model size must be a positive integer",
                    )
                }
                v.toLong()
            }
            else -> throw ModelStoreException(RoarContract.ErrorCodes.BAD_MODEL, "Model size must be a number")
        }
        val name = when (val v = map["name"]) {
            null -> id
            is String -> v
            else -> throw ModelStoreException(RoarContract.ErrorCodes.BAD_MODEL, "Model name must be a string")
        }
        val hints = when (val v = map["hints"]) {
            null -> true
            is Boolean -> v
            else -> throw ModelStoreException(RoarContract.ErrorCodes.BAD_MODEL, "Model hints must be a boolean")
        }
        val strict = when (val v = map["strict"]) {
            null -> (family == "cohere")
            is Boolean -> v
            else -> throw ModelStoreException(RoarContract.ErrorCodes.BAD_MODEL, "Model strict must be a boolean")
        }
        val npu = when (val v = map["npu"]) {
            null -> true
            is Boolean -> v
            else -> throw ModelStoreException(RoarContract.ErrorCodes.BAD_MODEL, "Model npu must be a boolean")
        }
        val gpu = when (val v = map["gpu"]) {
            null -> "vulkan"
            is String -> v
            else -> throw ModelStoreException(RoarContract.ErrorCodes.BAD_MODEL, "Model gpu must be a string")
        }

        return CustomModel(
            id = id,
            family = family,
            path = path,
            url = url,
            sha256 = sha256,
            size = size,
            name = name,
            hints = hints,
            strict = strict,
            npu = npu,
            gpu = gpu,
        )
    }
}
