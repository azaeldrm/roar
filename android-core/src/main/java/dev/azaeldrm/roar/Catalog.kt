// Generated from core/models.json by scripts/gen-catalog.mjs — do not edit.
package dev.azaeldrm.roar

/** Processor that runs a model's decoder while its encoder is on the NPU. */
internal enum class NpuDecoder { CPU, GPU }

internal object Catalog {
  data class File(
    val id: String,
    val name: String,
    val prefix: String,
    val size: Long,
    val sha256: String,
    val url: String,
    val gpu: Boolean,
    val hints: Boolean,
    val strict: Boolean,
    /** Null when the model has no NPU route. */
    val npuDecoder: NpuDecoder?,
  )

  val whisper: File = File(
    id = "whisper",
    name = "Whisper",
    prefix = "whisper-large-v3-turbo-q8_0",
    size = 886381728L,
    sha256 = "257aa7ec9121c22c167d5e2c49e3e76b4ba0e6e27ebc13074eba0a80f8190220",
    url = "https://huggingface.co/handy-computer/whisper-large-v3-turbo-gguf/resolve/18ada752005f5fddef499256f9a458d0b37a203a/whisper-large-v3-turbo-Q8_0.gguf",
    gpu = true,
    hints = true,
    strict = false,
    npuDecoder = NpuDecoder.GPU,
  )

  val whisperSmall: File = File(
    id = "whisperSmall",
    name = "Whisper Small",
    prefix = "whisper-small-q8_0",
    size = 269751136L,
    sha256 = "9b9c8811bbcc82a7766f0fb0925614bdacb0923b2cc630daeac17108b655b860",
    url = "https://huggingface.co/handy-computer/whisper-small-gguf/resolve/4afdc7942ecf1997f359deae48a63506b062eac4/whisper-small-Q8_0.gguf",
    gpu = false,
    hints = true,
    strict = false,
    npuDecoder = null,
  )

  val nano: File = File(
    id = "nano",
    name = "Cohere Nano",
    prefix = "cohere-transcribe-2.0-nano-q8_0",
    size = 527797280L,
    sha256 = "2afb16bce03e75f2c25aefc3dbc0eaba8734a98a6ddb3bba50147d6b6fcbcd89",
    url = "https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf/resolve/e964315c3683c5c767418452ccce0819f455ac11/cohere-transcribe-2.0-nano-Q8_0.gguf",
    gpu = false,
    hints = false,
    strict = true,
    npuDecoder = NpuDecoder.CPU,
  )

  val cohere2b: File = File(
    id = "cohere2b",
    name = "Cohere 2B",
    prefix = "cohere-transcribe-2.0-q8_0",
    size = 2352361856L,
    sha256 = "5541edf296d1c2eac72aa299d653ad750dc1161c8986e1a3df560c3f1507d9ca",
    url = "https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf/resolve/c5ee570b152bafdede71a08da15a10526d889209/cohere-transcribe-2.0-Q8_0.gguf",
    gpu = false,
    hints = true,
    strict = true,
    npuDecoder = NpuDecoder.CPU,
  )

  val models: List<String> = listOf(
    "whisper",
    "whisperSmall",
    "nano",
    "cohere2b",
  )
}
