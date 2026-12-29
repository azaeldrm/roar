package dev.azaeldrm.roar

/**
 * Specification for a custom GGUF speech model registered at runtime via [Roar.registerModel].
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
  }
}
