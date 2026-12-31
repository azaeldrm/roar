// Generated from core/models.json by scripts/gen-catalog.mjs — do not edit.
package dev.azaeldrm.roar

/** Processor that runs a model's decoder while its encoder is on the NPU. */
internal enum class NpuDecoder { CPU, VULKAN }

/** GPU engine a model runs on where there is no NPU. */
internal enum class GpuBackend { VULKAN }

internal object Catalog {
  data class File(
    val id: String,
    val name: String,
    val family: String,
    val license: String,
    val prefix: String,
    val size: Long,
    val sha256: String,
    val url: String,
    val gpu: GpuBackend,
    val hints: Boolean,
    val strict: Boolean,
    /** Null when the model has no NPU route. */
    val npuDecoder: NpuDecoder?,
  )

  val whisper: File = File(
    id = "whisper",
    name = "Whisper",
    family = "whisper",
    license = "MIT",
    prefix = "whisper-large-v3-turbo-q8_0",
    size = 886381728L,
    sha256 = "257aa7ec9121c22c167d5e2c49e3e76b4ba0e6e27ebc13074eba0a80f8190220",
    url = "https://huggingface.co/azaeldrm/roar-models/resolve/fda53dc9360b3abc18355711f361d61cbd368ed3/whisper-large-v3-turbo-Q8_0.gguf",
    gpu = GpuBackend.VULKAN,
    hints = true,
    strict = false,
    npuDecoder = NpuDecoder.VULKAN,
  )

  val whisperSmall: File = File(
    id = "whisperSmall",
    name = "Whisper Small",
    family = "whisper",
    license = "Apache-2.0",
    prefix = "whisper-small-q8_0",
    size = 269751136L,
    sha256 = "9b9c8811bbcc82a7766f0fb0925614bdacb0923b2cc630daeac17108b655b860",
    url = "https://huggingface.co/azaeldrm/roar-models/resolve/fda53dc9360b3abc18355711f361d61cbd368ed3/whisper-small-Q8_0.gguf",
    gpu = GpuBackend.VULKAN,
    hints = true,
    strict = false,
    npuDecoder = NpuDecoder.VULKAN,
  )

  val nano: File = File(
    id = "nano",
    name = "Cohere Nano",
    family = "cohere",
    license = "Apache-2.0",
    prefix = "cohere-transcribe-2.0-nano-q8_0",
    size = 527797280L,
    sha256 = "2afb16bce03e75f2c25aefc3dbc0eaba8734a98a6ddb3bba50147d6b6fcbcd89",
    url = "https://huggingface.co/azaeldrm/roar-models/resolve/fda53dc9360b3abc18355711f361d61cbd368ed3/cohere-transcribe-2.0-nano-Q8_0.gguf",
    gpu = GpuBackend.VULKAN,
    hints = false,
    strict = true,
    npuDecoder = NpuDecoder.VULKAN,
  )

  val cohere2b: File = File(
    id = "cohere2b",
    name = "Cohere 2B",
    family = "cohere",
    license = "Apache-2.0",
    prefix = "cohere-transcribe-2.0-q8_0",
    size = 2352361856L,
    sha256 = "5541edf296d1c2eac72aa299d653ad750dc1161c8986e1a3df560c3f1507d9ca",
    url = "https://huggingface.co/azaeldrm/roar-models/resolve/fda53dc9360b3abc18355711f361d61cbd368ed3/cohere-transcribe-2.0-Q8_0.gguf",
    gpu = GpuBackend.VULKAN,
    hints = true,
    strict = true,
    npuDecoder = NpuDecoder.VULKAN,
  )

  val parakeetUltra: File = File(
    id = "parakeetUltra",
    name = "Parakeet Ultra",
    family = "parakeet",
    license = "CC-BY-4.0",
    prefix = "parakeet-ultra-q8_0",
    size = 740363168L,
    sha256 = "007a59761e9258779f189df396b50d12b83bb5b79e66df4b955c230d2f2a0a59",
    url = "https://huggingface.co/azaeldrm/roar-models/resolve/fda53dc9360b3abc18355711f361d61cbd368ed3/parakeet-ultra-Q8_0.gguf",
    gpu = GpuBackend.VULKAN,
    hints = true,
    strict = false,
    npuDecoder = NpuDecoder.CPU,
  )

  val parakeet110m: File = File(
    id = "parakeet110m",
    name = "Parakeet 110M",
    family = "parakeet",
    license = "CC-BY-4.0",
    prefix = "parakeet-tdt_ctc-110m-q8_0",
    size = 135373280L,
    sha256 = "7dd44c74a331d788a4e5f8b16913b3feb29ced22cf5613aad0e0f6cd30516296",
    url = "https://huggingface.co/azaeldrm/roar-models/resolve/fda53dc9360b3abc18355711f361d61cbd368ed3/parakeet-tdt_ctc-110m-Q8_0.gguf",
    gpu = GpuBackend.VULKAN,
    hints = true,
    strict = false,
    npuDecoder = NpuDecoder.CPU,
  )

  val models: List<String> = listOf(
    "whisper",
    "whisperSmall",
    "nano",
    "cohere2b",
    "parakeetUltra",
    "parakeet110m",
  )
}
