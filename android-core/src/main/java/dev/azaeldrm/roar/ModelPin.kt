package dev.azaeldrm.roar

import java.net.URL

/** Ordered execution route for a model inside [Session]. */
internal enum class RouteKind(
  val processor: String,
  val routeName: String,
  val usesVulkan: Boolean,
) {
  HEXAGON_VULKAN("NPU", "NPU+Vulkan", true),
  HEXAGON_CPU("NPU", "NPU+CPU", false),
  VULKAN("GPU", "GPU+Vulkan", true),
  OPENCL("GPU", "GPU+OpenCL", false),
  CPU("CPU", "CPU", false),
}

/** Parsed HTTP `Content-Range: bytes <start>-<end>/<total>` covering up to the end of the resource. */
internal data class ContentRange(val start: Long, val end: Long, val total: Long)

/**
 * A speech model roar can run (either a pinned built-in catalog model or a user-registered custom model), plus the
 * pure routing and URL/download checks shared between Android and JVM tests.
 *
 * Value equality (`data class`) gives custom and built-in pins stable identity across [Session], [SpeechWorker],
 * [RoarCoordinator], and model stores.
 */
internal data class ModelPin(
  val id: String,
  /** Preferred GPU engine when not running on the NPU, or null when GPU is disabled (`"none"`). */
  val gpu: GpuBackend?,
  val prompt: Boolean,
  val strict: Boolean,
  val name: String,
  /** Pinned file size in bytes, or `0L` when unknown (custom URL model without size, or local path model). */
  val size: Long,
  /** Lowercase 64-char hex SHA-256, or `""` when omitted for a local path model. */
  val sha256: String,
  /** Default HTTPS download URL, or `""` for a local path model. */
  val url: String,
  /** Decoder used while the encoder runs on the Hexagon NPU, or null when the model has no NPU route. */
  val npuDecoder: NpuDecoder? = null,
  /** True for user-registered models (distinct file naming and mirror/redirect rules). */
  val isCustom: Boolean = false,
  /** Caller-owned local GGUF path when registered via `path`, or null for downloadable models. */
  val localPath: String? = null,
  /** Custom model family (`"whisper"` or `"cohere"`), or null for catalog models. */
  val family: String? = null,
  /** Display name (defaults to [name]). */
  val displayName: String = name,
) {
  /** Whether this model is backed by a caller-owned local file rather than a roar-managed download. */
  val isLocalPath: Boolean get() = localPath != null

  /** The installed file's name, after its SHA-256, so a new pin never reads an old file. */
  val fileName: String get() =
    if (isCustom) "custom-$id-${sha256.lowercase().take(16)}.gguf"
    else "$name-${sha256.lowercase().take(16)}.gguf"

  val partName: String get() =
    if (isCustom) "custom-$id-${sha256.lowercase().take(16)}.part"
    else "$name-${sha256.lowercase().take(16)}.part"

  /** The download's size, said before it starts. */
  val megabytes: Int get() = ((size + 500_000) / 1_000_000).toInt()

  /** Whether a finished file matches this model's size (when pinned) and SHA-256 (hex, any case). */
  fun matches(length: Long, digest: ByteArray): Boolean {
    val sizeOk = if (size > 0L) length == size else length > 0L
    return sizeOk && hex(digest) == sha256.lowercase()
  }

  /** A partial download's progress, kept under 100 until the file is checked and in place. */
  fun percent(done: Long, totalSize: Long = size): Int =
    if (totalSize <= 0L) 0 else (done.coerceIn(0, totalSize) * 100 / totalSize).toInt().coerceAtMost(99)

  /** Whether a 206 reply continues the partial file at [from] bytes to the end of the file. */
  fun resumes(contentRange: String?, from: Long): Boolean {
    val parsed = parseContentRange(contentRange) ?: return false
    if (parsed.start != from) return false
    return if (size > 0L) parsed.total == size else parsed.total > from
  }

  companion object {
    /** Vulkan API 1.1 (`VK_MAKE_VERSION(1, 1, 0)`), enough for an Arm Mali that passes [VulkanGpu.runsMaliShaders]. */
    const val VULKAN_1_1: Int = (1 shl 22) or (1 shl 12)

    /** Vulkan API 1.2 (`VK_MAKE_VERSION(1, 2, 0)`), the minimum version for every other GPU. */
    const val VULKAN_1_2: Int = (1 shl 22) or (2 shl 12)

    private val contentRangeRegex = Regex("^bytes (\\d+)-(\\d+)/(\\d+)$")

    private fun fromFile(f: Catalog.File): ModelPin = ModelPin(
      id = f.id,
      gpu = f.gpu,
      prompt = f.hints,
      strict = f.strict,
      name = f.prefix,
      size = f.size,
      sha256 = f.sha256.lowercase(),
      url = f.url,
      npuDecoder = f.npuDecoder,
      isCustom = false,
      displayName = f.name,
    )

    /** Whisper large-v3-turbo (OpenAI, MIT) Q8_0 GGUF: Hexagon NPU (+ Vulkan/CPU decoder), OpenCL GPU, CPU. */
    val whisper = fromFile(Catalog.whisper)

    /** Whisper small (OpenAI, MIT) Q8_0 GGUF: Hexagon NPU (+ Vulkan/CPU decoder), Vulkan GPU, CPU. */
    val whisperSmall = fromFile(Catalog.whisperSmall)

    /** Cohere Transcribe 2.0-nano (Cohere, Apache 2.0) Q8_0 GGUF: Hexagon NPU (+ Vulkan/CPU decoder), Vulkan GPU, CPU. */
    val nano = fromFile(Catalog.nano)

    /** Cohere Transcribe 2.0 (2B, Apache 2.0) full Q8_0 GGUF: Hexagon NPU (+ Vulkan/CPU decoder), Vulkan GPU, CPU. */
    val cohere2b = fromFile(Catalog.cohere2b)

    /** Every built-in model named in the catalog (matches [Catalog.models] order). */
    val all = listOf(whisper, whisperSmall, nano, cohere2b)

    fun named(id: String): ModelPin? = all.firstOrNull { it.id == id }

    /** Every name roar gives a built-in entry in the models folder: a model, then its hash (16 or more hex digits).
     * Custom models use `custom-<id>-<sha16>.gguf`, so startup cleanup leaves them alone. */
    private val entryName = Regex("(whisper|cohere)-.+-[0-9a-f]{16,}(\\.(gguf|part|tmp))?")

    /** Stale entries in the models folder from earlier pins or versions. The folder is the host app's too, so only
     * names roar itself writes for built-in pins count, never custom models or unrelated entries. */
    fun leftovers(names: List<String>): List<String> {
      val ours = all.flatMap { listOf(it.fileName, it.partName) }.toSet()
      return names.filter { it !in ours && entryName.matches(it) }
    }

    /**
     * Whether this phone has the Hexagon v75 NPU (Snapdragon 8 Gen 3, SM8650 / board `pineapple`, arm64-v8a).
     * [socModel] is Build.SOC_MODEL, [board] is Build.BOARD.
     */
    fun npuSupported(abis: List<String>, socModel: String?, board: String?): Boolean =
      "arm64-v8a" in abis && (socModel?.uppercase()?.startsWith("SM8650") == true || board.equals("pineapple", ignoreCase = true))

    /** Whether ggml's OpenCL engine has kernels for this phone's GPU: Adreno (Qualcomm) or Intel's. A Mali GPU
     * (MediaTek and the like) is rejected by ggml-opencl, so roar skips OpenCL there. */
    fun gpuSupported(manufacturer: String?): Boolean {
      val maker = manufacturer?.trim()?.lowercase().orEmpty()
      return maker.contains("qualcomm") || maker == "qti" || maker.contains("intel")
    }

    /** Whether this phone can load the OpenCL GPU engine: an Adreno/Intel GPU, or an NPU-capable Snapdragon. */
    fun gpuEngineUsable(manufacturer: String?, npu: Boolean): Boolean = npu || gpuSupported(manufacturer)

    /**
     * Ordered execution routes for [pin] on this phone:
     * - NPU phone (when [pin] allows NPU): Hexagon+Vulkan (if Vulkan usable), then Hexagon+CPU.
     * - GPU route: `VULKAN` -> SpeechVulkan if Vulkan usable; `OPENCL` -> SpeechOpencl if OpenCL usable, else SpeechVulkan
     *   on a Mali that runs roar's shaders ([maliShaders]): OpenCL has no kernels for a Mali, and other GPUs without OpenCL
     *   are unmeasured with these models.
     * - CPU last, always.
     */
    fun routeOrder(
      pin: ModelPin,
      npuUsable: Boolean,
      openclUsable: Boolean,
      vulkanUsable: Boolean,
      maliShaders: Boolean = false,
    ): List<RouteKind> {
      val routes = ArrayList<RouteKind>(4)
      if (npuUsable && pin.npuDecoder != null) {
        if (pin.npuDecoder == NpuDecoder.VULKAN && vulkanUsable) {
          routes += RouteKind.HEXAGON_VULKAN
        }
        routes += RouteKind.HEXAGON_CPU
      }
      when (pin.gpu) {
        GpuBackend.VULKAN -> if (vulkanUsable) routes += RouteKind.VULKAN
        GpuBackend.OPENCL -> if (openclUsable) routes += RouteKind.OPENCL else if (vulkanUsable && maliShaders) routes += RouteKind.VULKAN
        null -> Unit
      }
      routes += RouteKind.CPU
      return routes
    }

    /** Whether [pin]'s encoder runs on the CPU here (i.e. CPU is the first route), so a recording isn't cut into
     * pieces before 30 s. Follows the exact same routing as [routeOrder], including Vulkan being marked broken. */
    fun encodesOnCpu(
      pin: ModelPin,
      openclUsable: Boolean,
      npuUsable: Boolean = false,
      vulkanUsable: Boolean = false,
      maliShaders: Boolean = false,
    ): Boolean = routeOrder(pin, npuUsable, openclUsable, vulkanUsable, maliShaders).first() == RouteKind.CPU

    /** Parses `Content-Range: bytes <start>-<end>/<total>` when it extends to the end of the resource (`end == total - 1`). */
    fun parseContentRange(header: String?): ContentRange? {
      val m = header?.trim()?.let { contentRangeRegex.matchEntire(it) } ?: return null
      val start = m.groupValues[1].toLongOrNull() ?: return null
      val end = m.groupValues[2].toLongOrNull() ?: return null
      val total = m.groupValues[3].toLongOrNull() ?: return null
      if (start < 0L || end < start || total != end + 1L) return null
      return ContentRange(start, end, total)
    }

    fun hex(digest: ByteArray): String = digest.joinToString("") { "%02x".format(it) }

    /** Only Hugging Face and its CDNs, over HTTPS on the default port, with no credentials in the address. */
    fun allowed(url: URL): Boolean {
      val host = url.host.lowercase()
      return safe(url) && (host == "huggingface.co" || host.endsWith(".cdn.hf.co") || host == "cas-bridge.xethub.hf.co")
    }

    /** HTTPS on the default port, with a non-empty host and no credentials in the address. */
    fun safe(url: URL): Boolean =
      url.protocol == "https" && url.host.isNotEmpty() && url.userInfo == null && url.port in listOf(-1, 443)

    /** A Wi-Fi-first download waits on a network that charges for data, unless mobile data was allowed. */
    fun waitsForWifi(mobileDataChosen: Boolean, unmetered: Boolean?, allowMobileData: Boolean = false): Boolean =
      !(mobileDataChosen || allowMobileData) && unmetered == false
  }
}
