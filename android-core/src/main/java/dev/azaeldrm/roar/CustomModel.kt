package dev.azaeldrm.roar

import kotlin.math.floor

/**
 * Specification for a custom GGUF speech model registered at runtime via [RoarModelStore.registerModel].
 *
 * Supply either [path] (a caller-owned local GGUF file) or [url] (an HTTPS download URL on the default port without
 * credentials, which also requires [sha256]), never both.
 */
data class CustomModel @JvmOverloads constructor(
  /** Unique model ID matching `[A-Za-z][A-Za-z0-9._-]{0,63}` (must not collide with a catalog model ID). */
  val id: String,
  /** Model architecture family: `"whisper"`, `"cohere"`, or `"parakeet"`. */
  val family: String,
  /** Local GGUF file path owned by the caller, or null when using [url]. */
  val path: String? = null,
  /** HTTPS download URL (default port, no credentials), or null when using [path]. */
  val url: String? = null,
  /** Expected 64-character hex SHA-256 digest; required with [url], optional with [path]. */
  val sha256: String? = null,
  /** Optional expected file size in bytes (for [url] models; null to learn from HTTP headers). */
  val size: Long? = null,
  /** Display name; defaults to [id]. */
  val name: String = id,
  /** Whether prompt or vocabulary hints are forwarded to the engine; defaults to `true`. */
  val hints: Boolean = true,
  /** Whether speech detection requires a voiced stretch; defaults to `true` for `"cohere"`, `false` otherwise. */
  val strict: Boolean = (family == "cohere"),
  /** Whether the model may run on the Hexagon NPU when available; defaults to `true`. */
  val npu: Boolean = true,
  /** Preferred GPU backend when not on the NPU: `"vulkan"` or `"none"`; defaults to `"vulkan"`.
   * Deprecated: `"opencl"` is still accepted and means `"vulkan"`. */
  val gpu: String = "vulkan",
) {
  /** Fluent builder for Java callers. */
  class Builder(private val id: String, private val family: String) {
    private var path: String? = null
    private var url: String? = null
    private var sha256: String? = null
    private var size: Long? = null
    private var name: String = id
    private var hints: Boolean = true
    private var strict: Boolean? = null
    private var npu: Boolean = true
    private var gpu: String = "vulkan"

    fun path(path: String?) = apply { this.path = path }
    fun url(url: String?) = apply { this.url = url }
    fun sha256(sha256: String?) = apply { this.sha256 = sha256 }
    fun size(size: Long?) = apply { this.size = size }
    fun name(name: String) = apply { this.name = name }
    fun hints(hints: Boolean) = apply { this.hints = hints }
    fun strict(strict: Boolean) = apply { this.strict = strict }
    fun npu(npu: Boolean) = apply { this.npu = npu }
    fun gpu(gpu: String) = apply { this.gpu = gpu }

    fun build(): CustomModel = CustomModel(
      id = id,
      family = family,
      path = path,
      url = url,
      sha256 = sha256,
      size = size,
      name = name,
      hints = hints,
      strict = strict ?: (family == "cohere"),
      npu = npu,
      gpu = gpu,
    )
  }

  companion object {
    /** Starts a fluent [Builder] for Java callers. */
    @JvmStatic fun builder(id: String, family: String): Builder = Builder(id, family)

    /** Parses a key-value map payload (e.g. from a dynamic language bridge) into a [CustomModel]. */
    @JvmStatic
    fun fromMap(map: Map<*, *>): CustomModel {
      val id = map["id"] as? String ?: throw ModelStoreException("badModel", "Model id is required")
      val family = map["family"] as? String ?: throw ModelStoreException("badModel", "Model family is required")

      val path = when (val v = map["path"]) {
        null -> null
        is String -> v
        else -> throw ModelStoreException("badModel", "Model path must be a string")
      }
      val url = when (val v = map["url"]) {
        null -> null
        is String -> v
        else -> throw ModelStoreException("badModel", "Model url must be a string")
      }
      val sha256 = when (val v = map["sha256"]) {
        null -> null
        is String -> v
        else -> throw ModelStoreException("badModel", "Model sha256 must be a string")
      }
      val size = when (val v = map["size"]) {
        null -> null
        is Number -> {
          val d = v.toDouble()
          if (!d.isFinite() || d != floor(d) || d <= 0.0 || d > Long.MAX_VALUE.toDouble()) {
            throw ModelStoreException("badModel", "Model size must be a positive integer")
          }
          v.toLong()
        }
        else -> throw ModelStoreException("badModel", "Model size must be a number")
      }
      val name = when (val v = map["name"]) {
        null -> id
        is String -> v
        else -> throw ModelStoreException("badModel", "Model name must be a string")
      }
      val hints = when (val v = map["hints"]) {
        null -> true
        is Boolean -> v
        else -> throw ModelStoreException("badModel", "Model hints must be a boolean")
      }
      val strict = when (val v = map["strict"]) {
        null -> (family == "cohere")
        is Boolean -> v
        else -> throw ModelStoreException("badModel", "Model strict must be a boolean")
      }
      val npu = when (val v = map["npu"]) {
        null -> true
        is Boolean -> v
        else -> throw ModelStoreException("badModel", "Model npu must be a boolean")
      }
      val gpu = when (val v = map["gpu"]) {
        null -> "vulkan"
        is String -> v
        else -> throw ModelStoreException("badModel", "Model gpu must be a string")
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
}
