package dev.azaeldrm.roar

import java.io.File
import java.net.URL
import java.nio.file.Files
import java.nio.file.attribute.BasicFileAttributes
import kotlin.math.floor

internal object ModelValidation {
  /** Architectures left in the engine by core/patches/transcribe-model-families.patch. */
  private val FAMILIES = setOf("whisper", "cohere", "parakeet")
  private val idRegex = Regex("^[A-Za-z][A-Za-z0-9._-]{0,63}$")
  private val sha256Regex = Regex("^[0-9a-fA-F]{64}$")

  fun isValidId(id: String): Boolean = idRegex.matches(id)

  fun validateSha256(sha256: String): String {
    if (!sha256Regex.matches(sha256)) {
      throw ModelStoreException("badModel", "SHA-256 must be 64 hexadecimal characters")
    }
    return sha256.lowercase()
  }

  fun parseSafeUrl(raw: String): URL {
    val parsed = try {
      URL(raw)
    } catch (e: Exception) {
      throw ModelStoreException("badUrl", "URL must be a valid HTTPS address", e)
    }
    if (!ModelPin.safe(parsed)) {
      throw ModelStoreException("badUrl", "URL must use HTTPS on the default port without credentials")
    }
    return parsed
  }

  /**
   * Validates that [file] is a regular, readable file longer than 24 bytes starting with `GGUF`.
   * Fast (stat + 4-byte header read only; never hashes the file).
   */
  fun validateGgufFile(file: File) {
    val path = try {
      file.toPath()
    } catch (e: Exception) {
      throw ModelStoreException("badModel", "Invalid model file path", e)
    }
    val attrs = try {
      Files.readAttributes(path, BasicFileAttributes::class.java)
    } catch (e: Exception) {
      throw ModelStoreException("badModel", "Model file is missing or unreadable", e)
    }
    if (!attrs.isRegularFile) {
      throw ModelStoreException("badModel", "Model path is not a regular file")
    }
    if (!Files.isReadable(path)) {
      throw ModelStoreException("badModel", "Model file is not readable")
    }
    if (attrs.size() <= 24L) {
      throw ModelStoreException("badModel", "Model file is empty or too small to be a GGUF")
    }
    val magic = ByteArray(4)
    val read = try {
      file.inputStream().use { input ->
        var total = 0
        while (total < 4) {
          val n = input.read(magic, total, 4 - total)
          if (n <= 0) break
          total += n
        }
        total
      }
    } catch (e: Exception) {
      throw ModelStoreException("badModel", "Model file is unreadable", e)
    }
    if (
      read < 4 ||
      magic[0] != 'G'.code.toByte() ||
      magic[1] != 'G'.code.toByte() ||
      magic[2] != 'U'.code.toByte() ||
      magic[3] != 'F'.code.toByte()
    ) {
      throw ModelStoreException("badModel", "Model file is not a valid GGUF")
    }
  }

  /** Converts a [CustomModel] into a normalized [ModelPin], validating id, family, backend, URL/path, sha256, and size. */
  fun toPin(model: CustomModel): ModelPin {
    if (!isValidId(model.id)) {
      throw ModelStoreException("badModel", "Invalid custom model id: ${model.id}")
    }
    if (ModelPin.named(model.id) != null) {
      throw ModelStoreException("duplicateModel", "Model id '${model.id}' conflicts with a built-in catalog model")
    }
    if (model.family !in FAMILIES) {
      throw ModelStoreException("badModel", "Unsupported model family: ${model.family}")
    }
    val gpuBackend = when (model.gpu) {
      "vulkan", "opencl" -> GpuBackend.VULKAN // OpenCL was removed: old settings run on Vulkan
      "none" -> null
      else -> throw ModelStoreException("badModel", "Unsupported gpu backend: ${model.gpu}")
    }

    val hasPath = model.path != null
    val hasUrl = model.url != null
    if (hasPath == hasUrl) {
      throw ModelStoreException("badModel", "Custom model must specify exactly one of path or url")
    }

    val displayName = model.name.ifBlank { model.id }
    val npuDecoder = when {
      !model.npu -> null
      model.family == "parakeet" -> NpuDecoder.CPU // its decoder has no GPU version
      else -> NpuDecoder.VULKAN
    }

    if (hasPath) {
      val path = model.path!!
      if (path.isBlank()) throw ModelStoreException("badModel", "Model path must not be blank")
      if (model.size != null && model.size <= 0L) {
        throw ModelStoreException("badModel", "Model size must be positive")
      }
      val normalizedHash = model.sha256?.let { validateSha256(it) }.orEmpty()
      return ModelPin(
        id = model.id,
        gpu = gpuBackend,
        prompt = model.hints,
        strict = model.strict,
        name = model.id,
        size = 0L,
        sha256 = normalizedHash,
        url = "",
        npuDecoder = npuDecoder,
        isCustom = true,
        localPath = path,
        family = model.family,
        displayName = displayName,
      )
    } else {
      val rawUrl = model.url!!
      parseSafeUrl(rawUrl)
      val rawHash = model.sha256 ?: throw ModelStoreException("badModel", "URL model requires sha256")
      val normalizedHash = validateSha256(rawHash)
      val expectedSize = model.size?.also {
        if (it <= 0L) throw ModelStoreException("badModel", "Model size must be positive")
      } ?: 0L
      return ModelPin(
        id = model.id,
        gpu = gpuBackend,
        prompt = model.hints,
        strict = model.strict,
        name = model.id,
        size = expectedSize,
        sha256 = normalizedHash,
        url = rawUrl,
        npuDecoder = npuDecoder,
        isCustom = true,
        localPath = null,
        family = model.family,
        displayName = displayName,
      )
    }
  }

  /** Parses a key-value map payload (e.g. from a dynamic language bridge) into a [CustomModel]. */
  fun fromMap(map: Map<String, Any?>): CustomModel {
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
