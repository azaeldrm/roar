package dev.azaeldrm.roar

import java.net.URL

/**
 * A speech model roar can download, pinned by exact revision, size and SHA-256, and the checks ModelStore makes on it:
 * pure functions, so they're unit-tested without a phone (src/test). [id] is its name in the app (index.ts's ModelId),
 * [gpu] whether it runs on the GPU where there is one, [prompt] whether it takes hints (Whisper's prompt or Cohere's
 * decoder vocabulary phrase boost), [strict] whether a recording needs a stretch of speech to reach it, and [npuDecoder]
 * where its decoder runs while its encoder runs on the Hexagon NPU (null when the model has no NPU route).
 */
internal class ModelPin(
  val id: String,
  val gpu: Boolean,
  val prompt: Boolean,
  val strict: Boolean,
  val name: String,
  val size: Long,
  val sha256: String,
  val url: String,
  val npuDecoder: NpuDecoder? = null,
) {
  /** The installed file's name, after its SHA-256, so a new pin never reads an old file. */
  val fileName get() = "$name-${sha256.take(16)}.gguf"
  val partName get() = "$name-${sha256.take(16)}.part"
  /** The download's size, said before it starts. */
  val megabytes get() = ((size + 500_000) / 1_000_000).toInt()

  /** Whether a finished file is this model: its exact size and SHA-256 (hex, any case). */
  fun matches(length: Long, digest: ByteArray) = length == size && hex(digest) == sha256.lowercase()

  /** A partial download's progress, kept under 100 until the file is checked and in place. */
  fun percent(done: Long) = (done.coerceIn(0, size) * 100 / size).toInt().coerceAtMost(99)

  /** Whether a 206 reply continues the partial file at [from] bytes, to the end of this file. */
  fun resumes(contentRange: String?, from: Long) = contentRange == "bytes $from-${size - 1}/$size"

  companion object {
    private fun fromFile(f: Catalog.File): ModelPin = ModelPin(
      id = f.id,
      gpu = f.gpu,
      prompt = f.hints,
      strict = f.strict,
      name = f.prefix,
      size = f.size,
      sha256 = f.sha256,
      url = f.url,
      npuDecoder = f.npuDecoder,
    )

    /** Whisper large-v3-turbo (OpenAI, MIT) Q8_0 GGUF: Hexagon NPU encoder with OpenCL GPU decoder on supported NPU
     * phones, falling back to OpenCL GPU and then CPU. */
    val whisper = fromFile(Catalog.whisper)

    /** Whisper small (OpenAI, MIT) Q8_0 GGUF: the lightweight CPU choice, about a seventh of turbo's encoder work so
     * it keeps up on phones without NPU or GPU acceleration. */
    val whisperSmall = fromFile(Catalog.whisperSmall)

    /** Cohere Transcribe 2.0-nano (Cohere, Apache 2.0) Q8_0 GGUF: Hexagon NPU encoder with CPU decoder on supported
     * NPU phones, falling back to CPU. Takes no hints. */
    val nano = fromFile(Catalog.nano)

    /** Cohere Transcribe 2.0 (2B, Apache 2.0) full Q8_0 GGUF: Hexagon NPU encoder with CPU decoder on supported NPU
     * phones; CPU fallback works but is much slower, meant for NPU phones. Supports vocabulary hints. */
    val cohere2b = fromFile(Catalog.cohere2b)

    /** Every model named in the app (matches [Catalog.models] order). */
    val all = listOf(whisper, whisperSmall, nano, cohere2b)

    fun named(id: String) = all.firstOrNull { it.id == id }

    /** Every name roar gives an entry in the models folder: a model, then its hash (16 or more hex digits). */
    private val entryName = Regex("(whisper|cohere)-.+-[0-9a-f]{16,}(\\.(gguf|part|tmp))?")

    /** Stale entries in the models folder from earlier pins or versions. The folder is the host app's too, so only
     * names roar itself writes count, never just anything that starts like a model. */
    fun leftovers(names: List<String>): List<String> {
      val ours = all.flatMap { listOf(it.fileName, it.partName) }.toSet()
      return names.filter { it !in ours && entryName.matches(it) }
    }

    /**
     * Whether this phone has the Hexagon v75 NPU (Snapdragon 8 Gen 3, SM8650 / board `pineapple`, arm64-v8a).
     * [socModel] is Build.SOC_MODEL, [board] is Build.BOARD.
     */
    fun npuSupported(abis: List<String>, socModel: String?, board: String?) =
      "arm64-v8a" in abis && (socModel?.uppercase()?.startsWith("SM8650") == true || board.equals("pineapple", ignoreCase = true))

    /** Whether ggml's OpenCL engine has kernels for this phone's GPU: Adreno (Qualcomm) or Intel's. `Build.SOC_MANUFACTURER`
     * isn't a single spelling (`"Qualcomm"`, `"Qualcomm Technologies, Inc."`, `"QTI"`), so compare by name. A Mali GPU
     * (MediaTek and the like) is rejected by ggml, so roar skips the GPU probe there and runs the CPU engine directly. */
    fun gpuSupported(manufacturer: String?): Boolean {
      val maker = manufacturer?.trim()?.lowercase().orEmpty()
      return maker.contains("qualcomm") || maker == "qti" || maker.contains("intel")
    }

    /** Whether this phone can load the OpenCL GPU engine: an Adreno/Intel GPU, or an NPU-capable Snapdragon (whose
     * Adreno GPU also serves Whisper's decoder and fallback). */
    fun gpuEngineUsable(manufacturer: String?, npu: Boolean): Boolean = npu || gpuSupported(manufacturer)

    /** Whether [pin]'s encoder runs on the CPU here, so a recording isn't cut into pieces before 30 s (each piece is a
     * full encode). A model with an NPU route on an NPU-capable phone never encodes on the CPU. */
    fun encodesOnCpu(pin: ModelPin, gpuUsable: Boolean, npuUsable: Boolean = false): Boolean =
      !(npuUsable && pin.npuDecoder != null) && (!pin.gpu || !gpuUsable)

    fun hex(digest: ByteArray) = digest.joinToString("") { "%02x".format(it) }

    /** Only Hugging Face and its CDNs, over HTTPS on the default port, with no credentials in the address: a redirect
     * anywhere else ends the download (as Hex's). */
    fun allowed(url: URL): Boolean {
      val host = url.host.lowercase()
      return safe(url) && (host == "huggingface.co" || host.endsWith(".cdn.hf.co") || host == "cas-bridge.xethub.hf.co")
    }

    /** HTTPS on the default port, with no credentials in the address. */
    fun safe(url: URL) = url.protocol == "https" && url.userInfo == null && url.port in listOf(-1, 443)

    /** A Wi-Fi-first download waits on a network that charges for data, unless the person allowed mobile data (either
     * for this download or in Settings › Speech to text). With no network at all it goes ahead and fails, saying there's no connection. */
    fun waitsForWifi(mobileDataChosen: Boolean, unmetered: Boolean?, allowMobileData: Boolean = false) =
      !(mobileDataChosen || allowMobileData) && unmetered == false
  }
}
