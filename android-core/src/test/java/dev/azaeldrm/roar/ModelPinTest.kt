package dev.azaeldrm.roar

import java.net.URL
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.security.MessageDigest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelPinTest {
  private val pin = ModelPin.whisper
  private fun sha(bytes: ByteArray) = MessageDigest.getInstance("SHA-256").digest(bytes)

  @Test fun pinsWhisperFromCatalogByRevisionSizeAndHash() {
    assertEquals(Catalog.whisper.url, pin.url)
    assertTrue(pin.url.endsWith("/whisper-large-v3-turbo-Q8_0.gguf"))
    assertEquals(Catalog.whisper.size, pin.size)
    assertEquals(64, pin.sha256.length)
    assertEquals(886, pin.megabytes)
    assertEquals(GpuBackend.VULKAN, pin.gpu)
    assertTrue(pin.prompt)
    assertFalse(pin.strict)
    assertEquals(NpuDecoder.VULKAN, pin.npuDecoder)
    // the file's name carries the hash, so a new pin never reads an old file
    assertTrue(pin.fileName.contains(pin.sha256.take(16)))
  }

  @Test fun pinsWhisperSmallFromCatalogWithVulkanGpuAndNpu() {
    val small = ModelPin.whisperSmall
    assertEquals(Catalog.whisperSmall.url, small.url)
    assertTrue(small.url.endsWith("/whisper-small-Q8_0.gguf"))
    assertEquals(Catalog.whisperSmall.size, small.size)
    assertEquals(Catalog.whisperSmall.sha256, small.sha256)
    assertEquals(270, small.megabytes)
    assertEquals(GpuBackend.VULKAN, small.gpu)
    assertTrue(small.prompt)
    assertFalse(small.strict)
    assertEquals(NpuDecoder.VULKAN, small.npuDecoder)
    assertTrue(ModelPin.allowed(URL(small.url)))
  }

  @Test fun pinsCohereNanoFromCatalogWithVulkanGpuNpuAndNoHints() {
    val nano = ModelPin.nano
    assertEquals(Catalog.nano.url, nano.url)
    assertTrue(ModelPin.allowed(URL(nano.url)))
    assertEquals(Catalog.nano.size, nano.size)
    assertEquals(Catalog.nano.sha256, nano.sha256)
    assertEquals(GpuBackend.VULKAN, nano.gpu)
    assertFalse(nano.prompt)
    assertTrue(nano.strict)
    assertEquals(NpuDecoder.VULKAN, nano.npuDecoder)
  }

  @Test fun pinsFullCohere2bFromCatalogWithVulkanGpuNpuAndHints() {
    val c = ModelPin.cohere2b
    assertEquals(Catalog.cohere2b.url, c.url)
    assertTrue(c.url.endsWith("/cohere-transcribe-2.0-Q8_0.gguf"))
    assertTrue(ModelPin.allowed(URL(c.url)))
    assertEquals(Catalog.cohere2b.size, c.size)
    assertEquals(Catalog.cohere2b.sha256, c.sha256)
    assertEquals(2352, c.megabytes)
    assertEquals(GpuBackend.VULKAN, c.gpu)
    assertTrue(c.prompt)
    assertTrue(c.strict)
    assertEquals(NpuDecoder.VULKAN, c.npuDecoder)
  }

  @Test fun pinsParakeetFromCatalogWithACpuDecoder() {
    for ((pin, file) in listOf(ModelPin.parakeetUltra to Catalog.parakeetUltra, ModelPin.parakeet110m to Catalog.parakeet110m)) {
      assertEquals(file.url, pin.url)
      assertTrue(ModelPin.allowed(URL(pin.url)))
      assertEquals(file.size, pin.size)
      assertEquals(file.sha256, pin.sha256)
      assertEquals(GpuBackend.VULKAN, pin.gpu)
      assertTrue(pin.prompt)
      assertFalse(pin.strict)
      assertEquals(NpuDecoder.CPU, pin.npuDecoder)
    }
    assertEquals(740, ModelPin.parakeetUltra.megabytes)
    assertEquals(135, ModelPin.parakeet110m.megabytes)
  }

  @Test fun runsOnSupportedHexagonSnapdragonGenerations() {
    // Hexagon v73 (Snapdragon 8 Gen 2)
    assertTrue(ModelPin.npuSupported(listOf("arm64-v8a"), "SM8550", "kalama"))
    assertTrue(ModelPin.npuSupported(listOf("arm64-v8a"), "SM8550-AB", null))
    assertTrue(ModelPin.npuSupported(listOf("arm64-v8a"), null, "kalama"))
    // Hexagon v75 (Snapdragon 8 Gen 3)
    assertTrue(ModelPin.npuSupported(listOf("arm64-v8a"), "SM8650", "pineapple"))
    assertTrue(ModelPin.npuSupported(listOf("arm64-v8a"), "SM8650-AC", null))
    assertTrue(ModelPin.npuSupported(listOf("arm64-v8a"), null, "pineapple"))
    // Hexagon v79 (Snapdragon 8 Elite)
    assertTrue(ModelPin.npuSupported(listOf("arm64-v8a"), "SM8750", "sun"))
    assertTrue(ModelPin.npuSupported(listOf("arm64-v8a"), "SM8750-AB", null))
    assertTrue(ModelPin.npuSupported(listOf("arm64-v8a"), null, "sun"))
    // Unsupported SoCs and non-arm64 ABIs
    assertFalse(ModelPin.npuSupported(listOf("arm64-v8a"), "Tensor G4", "caiman"))
    assertFalse(ModelPin.npuSupported(listOf("x86_64"), "SM8650", "pineapple"))
    assertFalse(ModelPin.npuSupported(listOf("x86_64"), "SM8550", "kalama"))
    assertFalse(ModelPin.npuSupported(listOf("x86_64"), "SM8750", "sun"))
  }

  @Test fun onlyPhonesThatCannotHaveAMaliSkipTheGpuProbe() {
    for (maker in listOf("Qualcomm", " qualcomm ", "Qualcomm Technologies, Inc.", "QTI", "Intel", "Intel Corporation")) {
      assertTrue(maker, ModelPin.hasOwnGpu(maker, npu = false))
    }
    for (maker in listOf("MediaTek", "Mali", "", null)) {
      assertFalse("$maker", ModelPin.hasOwnGpu(maker, npu = false))
    }
    // The NPU only exists on a Snapdragon, whatever its manufacturer name says.
    assertTrue(ModelPin.hasOwnGpu(null, npu = true))
  }

  @Test fun vulkanTierGatesMaliByItsShadersAndOtherGpusByVulkan12() {
    assertEquals(0x00401000, ModelPin.VULKAN_1_1)
    assertEquals(0x00402000, ModelPin.VULKAN_1_2)
    val g710 = VulkanGpu(VulkanGpu.ARM, integrated = true, subgroupSize = 16, subgroupArithmetic = true, float16 = true, scalarBlockLayout = true)
    val xclipse = g710.copy(vendorId = 0x144d, subgroupSize = 64)
    fun tier(gpu: VulkanGpu?, v11: Boolean = true, v12: Boolean = true, abi: String = "arm64-v8a") =
      VulkanTier.of(listOf(abi), hasVulkan11 = v11, hasVulkan12 = v12, canBeMali = true) { gpu }

    // A Mali that runs roar's shaders needs only 1.1 (the Mali-G710 in the Lenovo Tab Extreme reports 1.1.177).
    assertEquals(VulkanTier.MALI, tier(g710, v12 = false))
    assertEquals(VulkanTier.MALI, tier(g710))
    assertEquals(VulkanTier.NONE, tier(g710, v11 = false, v12 = false))
    assertEquals(VulkanTier.NONE, tier(g710, abi = "x86_64"))
    // Any other Mali stays on the CPU, whatever its Vulkan version.
    for (old in listOf(
      g710.copy(integrated = false), g710.copy(subgroupSize = 8), g710.copy(subgroupArithmetic = false),
      g710.copy(float16 = false), g710.copy(scalarBlockLayout = false),
    )) {
      assertFalse(old.runsMaliShaders)
      assertEquals(VulkanTier.NONE, tier(old))
      assertEquals(VulkanTier.NONE, tier(old, v12 = false))
    }
    // Every other GPU still needs 1.2, even with the same features.
    assertEquals(VulkanTier.GENERAL, tier(xclipse))
    assertEquals(VulkanTier.NONE, tier(xclipse, v12 = false))
    assertEquals(VulkanTier.GENERAL, tier(g710.copy(vendorId = 0x144d)))
    // The driver doesn't answer: no Vulkan.
    assertEquals(VulkanTier.NONE, tier(null))
  }

  @Test fun vulkanProbeIsSkippedWhereTheGpuCannotBeAMali() {
    val never: () -> VulkanGpu? = { throw AssertionError("probed") }
    fun tier(v11: Boolean, v12: Boolean, canBeMali: Boolean, abi: String = "arm64-v8a") =
      VulkanTier.of(listOf(abi), v11, v12, canBeMali, never)
    assertEquals(VulkanTier.GENERAL, tier(v11 = true, v12 = true, canBeMali = false))
    assertEquals(VulkanTier.NONE, tier(v11 = true, v12 = false, canBeMali = false))
    assertEquals(VulkanTier.NONE, tier(v11 = false, v12 = false, canBeMali = true))
    assertEquals(VulkanTier.NONE, tier(v11 = true, v12 = true, canBeMali = true, abi = "x86_64"))
  }

  @Test fun vulkanGpuReadsTheNativeArray() {
    val raw = VulkanGpu.of(intArrayOf(0x13b5, 16, 0b1111))!!
    assertTrue(raw.runsMaliShaders)
    assertEquals(VulkanGpu(0x13b5, true, 16, false, true, false), VulkanGpu.of(intArrayOf(0x13b5, 16, 0b0101)))
    assertEquals(null, VulkanGpu.of(null))
    assertEquals(null, VulkanGpu.of(intArrayOf(1, 2)))
  }

  @Test fun installedFileNamesMatchExpectedHashPrefixes() {
    assertEquals("whisper-large-v3-turbo-q8_0-${Catalog.whisper.sha256.take(16)}.gguf", ModelPin.whisper.fileName)
    assertEquals("whisper-large-v3-turbo-q8_0-${Catalog.whisper.sha256.take(16)}.part", ModelPin.whisper.partName)
    assertEquals("whisper-small-q8_0-${Catalog.whisperSmall.sha256.take(16)}.gguf", ModelPin.whisperSmall.fileName)
    assertEquals("cohere-transcribe-2.0-nano-q8_0-${Catalog.nano.sha256.take(16)}.gguf", ModelPin.nano.fileName)
    assertEquals("cohere-transcribe-2.0-q8_0-${Catalog.cohere2b.sha256.take(16)}.gguf", ModelPin.cohere2b.fileName)
    assertEquals("parakeet-ultra-q8_0-${Catalog.parakeetUltra.sha256.take(16)}.gguf", ModelPin.parakeetUltra.fileName)
    assertEquals("parakeet-tdt_ctc-110m-q8_0-${Catalog.parakeet110m.sha256.take(16)}.gguf", ModelPin.parakeet110m.fileName)
  }

  @Test fun customPinsUseCustomPrefixAndValueEquality() {
    val hash = "a".repeat(64)
    val p1 = ModelPin("my-model", GpuBackend.VULKAN, true, false, "my-model", 0L, hash, "https://example.com/m.gguf", NpuDecoder.VULKAN, isCustom = true, family = "whisper")
    val p2 = ModelPin("my-model", GpuBackend.VULKAN, true, false, "my-model", 0L, hash, "https://example.com/m.gguf", NpuDecoder.VULKAN, isCustom = true, family = "whisper")
    val p3 = p1.copy(gpu = null)
    assertEquals(p1, p2)
    assertEquals(p1.hashCode(), p2.hashCode())
    assertNotEquals(p1, p3)
    assertEquals("custom-my-model-${hash.take(16)}.gguf", p1.fileName)
    assertEquals("custom-my-model-${hash.take(16)}.part", p1.partName)
  }

  @Test fun eachModelHasItsOwnNameOrderAndFiles() {
    assertEquals(pin, ModelPin.named("whisper"))
    assertEquals(ModelPin.whisperSmall, ModelPin.named("whisperSmall"))
    assertEquals(ModelPin.nano, ModelPin.named("nano"))
    assertEquals(ModelPin.cohere2b, ModelPin.named("cohere2b"))
    assertEquals(ModelPin.parakeetUltra, ModelPin.named("parakeetUltra"))
    assertEquals(ModelPin.parakeet110m, ModelPin.named("parakeet110m"))
    assertEquals(Catalog.models, ModelPin.all.map { it.id })
    assertEquals(listOf("whisper", "whisperSmall", "nano", "cohere2b", "parakeetUltra", "parakeet110m"), ModelPin.all.map { it.id })
    assertNull(ModelPin.named("phone"))
    assertEquals(ModelPin.all.size * 2, ModelPin.all.flatMap { listOf(it.fileName, it.partName) }.distinct().size)
  }

  @Test fun leftoversCleanStaleBuiltInEntriesWhileKeepingCurrentCustomAndGuardFiles() {
    val current = ModelPin.all.flatMap { listOf(it.fileName, it.partName) }
    val stale = listOf(
      ModelPin.nano.fileName.removeSuffix(".gguf") + ".tmp",
      "cohere-transcribe-2.0-nano-q4_k_m-96685bb54510d43e.gguf",
      "cohere-transcribe-2.0-decoder-q8_0-b686c55171701bbb.gguf",
      "cohere-npu-encoder-0000000000000001",
      "cohere-npu-encoder-0000000000000001.part",
      "cohere-npu-ctx-0000000000000001",
      "whisper-large-v3-turbo-q5_k_m-06fc9923c09fb3ae.gguf",
      "whisper-large-v3-turbo-q5_k_m-06fc9923c09fb3ae.part",
      "whisper-npu-encoder-716f9505c9403eaa",
      "whisper-npu-encoder-716f9505c9403eaa.part",
      "parakeet-ultra-q8_0-0000000000000001.gguf",
      "parakeet-tdt_ctc-110m-q8_0-0000000000000001.part",
    )
    val customAndUnrelated = listOf(
      "custom-myModel-0123456789abcdef.gguf",
      "custom-whisper-custom-0123456789abcdef.part",
      "vulkan-guard",
      "opencl-kernels",
      "notes.gguf",
      "roar-dsp",
      "whisper-notes",
      "cohere-settings.json",
      "whisper-mine.gguf",
      "parakeet-mine.gguf",
    )
    assertEquals(stale, ModelPin.leftovers(current + stale + customAndUnrelated))
  }

  @Test fun aRecordingIsCutEarlyUnlessItsEncoderRunsOnTheCpu() {
    for (m in ModelPin.all) {
      // NPU phone, with or without Vulkan: encodes on the NPU.
      assertFalse(ModelPin.encodesOnCpu(m, npuUsable = true, vulkanUsable = true))
      assertFalse(ModelPin.encodesOnCpu(m, npuUsable = true, vulkanUsable = false))
      // Without an NPU: on the GPU where Vulkan works, else on the CPU.
      assertFalse(ModelPin.encodesOnCpu(m, npuUsable = false, vulkanUsable = true))
      assertTrue(ModelPin.encodesOnCpu(m, npuUsable = false, vulkanUsable = false))
    }
  }

  @Test fun shownPercentCapsUnder100UntilReady() {
    assertEquals(100, Shown("ready", null, 100, 100).percent)
    assertEquals(0, Shown("absent", null, 0, 100).percent)
    assertEquals(50, Shown("paused", null, 50, 100).percent)
    assertEquals(99, Shown("downloading", null, 100, 100).percent)
    assertEquals(0, Shown("absent", null, 0, 0).percent)
  }

  @Test fun aFileMatchesOnlyWithItsSizeAndHash() {
    val data = "speech".toByteArray()
    val small = ModelPin("t", gpu = null, prompt = false, strict = false, "t", data.size.toLong(), ModelPin.hex(sha(data)).uppercase(), "https://huggingface.co/x")
    assertTrue(small.matches(data.size.toLong(), sha(data)))
    assertFalse(small.matches(data.size.toLong() + 1, sha(data)))
    assertFalse(small.matches(data.size.toLong(), sha("speecH".toByteArray())))

    val unknownSize = small.copy(size = 0L)
    assertTrue(unknownSize.matches(data.size.toLong(), sha(data)))
    assertFalse(unknownSize.matches(0L, sha(data)))
  }

  @Test fun progressStaysUnder100UntilChecked() {
    assertEquals(0, pin.percent(0))
    assertEquals(50, pin.percent(pin.size / 2))
    assertEquals(99, pin.percent(pin.size))
    assertEquals(99, pin.percent(pin.size + 10))
  }

  @Test fun aResumeMustContinueAtTheRightByte() {
    assertTrue(pin.resumes("bytes 100-${pin.size - 1}/${pin.size}", 100))
    assertFalse(pin.resumes("bytes 0-${pin.size - 1}/${pin.size}", 100))
    assertFalse(pin.resumes(null, 100))
  }

  @Test fun downloadsOnlyFromHuggingFaceOverHttps() {
    assertTrue(ModelPin.allowed(URL(pin.url)))
    assertTrue(ModelPin.allowed(URL("https://us.aws.cdn.hf.co/xet-bridge-us/abc")))
    assertTrue(ModelPin.allowed(URL("https://cas-bridge.xethub.hf.co/x")))
    assertFalse(ModelPin.allowed(URL("http://huggingface.co/x")))
    assertFalse(ModelPin.allowed(URL("https://huggingface.co.evil.com/x")))
    assertFalse(ModelPin.allowed(URL("https://user@huggingface.co/x")))
    assertFalse(ModelPin.allowed(URL("https://huggingface.co:8443/x")))
    assertFalse(ModelPin.safe(URL("https:///path")))
  }

  @Test fun waitsForWifiOnlyOnAMeteredNetworkUnlessMobileDataWasChosen() {
    assertTrue(ModelPin.waitsForWifi(mobileDataChosen = false, unmetered = false))
    assertFalse(ModelPin.waitsForWifi(mobileDataChosen = true, unmetered = false))
    assertFalse(ModelPin.waitsForWifi(mobileDataChosen = false, unmetered = false, allowMobileData = true))
    assertFalse(ModelPin.waitsForWifi(mobileDataChosen = false, unmetered = true))
    assertFalse(ModelPin.waitsForWifi(mobileDataChosen = false, unmetered = null))
  }
}

class AudioTest {
  private fun wav(format: Int, bits: Int, rate: Int, channels: Int, samples: ByteArray): ByteArray {
    val b = ByteBuffer.allocate(44 + samples.size).order(ByteOrder.LITTLE_ENDIAN)
    b.put("RIFF".toByteArray()).putInt(36 + samples.size).put("WAVE".toByteArray())
    b.put("fmt ".toByteArray()).putInt(16).putShort(format.toShort()).putShort(channels.toShort()).putInt(rate)
      .putInt(rate * channels * bits / 8).putShort((channels * bits / 8).toShort()).putShort(bits.toShort())
    b.put("data".toByteArray()).putInt(samples.size).put(samples)
    return b.array()
  }

  private fun FloatBuffer.toList(): List<Float> = List(capacity()) { get(it) }

  @Test fun readsA16kMonoWavThroughJni() {
    val pcm = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putShort(16384).putShort(-32768).array()
    assertEquals(listOf(0.5f, -1f), Wav.samples(wav(1, 16, 16_000, 1, pcm)).toList())
    val float = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putFloat(0.25f).array()
    assertEquals(listOf(0.25f), Wav.samples(wav(3, 32, 16_000, 1, float)).toList())
  }

  @Test fun wavEncodePcm16RoundTripsThroughWavSamples() {
    val expected = floatArrayOf(0f, 0.5f, -0.5f, 1f, -1f)
    val src = directFloats(expected.size).apply { expected.forEachIndexed { i, v -> put(i, v) } }
    val wav = Wav.encodePcm16(src)
    val dst = Wav.samples(wav)
    assertEquals(expected.size, dst.capacity())
    for (i in expected.indices) assertEquals(expected[i], dst.get(i), 0.001f)
  }

  @Test(expected = IllegalArgumentException::class) fun refusesOtherRates() { Wav.samples(wav(1, 16, 44_100, 1, ByteArray(4))) }
  @Test(expected = IllegalArgumentException::class) fun refusesStereo() { Wav.samples(wav(1, 16, 16_000, 2, ByteArray(4))) }

  @Test(expected = IllegalArgumentException::class) fun refusesOverflowingChunkSizeWithoutLooping() {
    val bad = ByteBuffer.allocate(24).order(ByteOrder.LITTLE_ENDIAN)
      .put("RIFF".toByteArray()).putInt(16).put("WAVE".toByteArray())
      .put("JUNK".toByteArray()).putInt(-8) // unsigned 0xFFFFFFF8
      .array()
    Wav.samples(bad)
  }

  @Test(expected = IllegalArgumentException::class) fun refusesTruncatedFmtChunk() {
    val bad = ByteBuffer.allocate(28).order(ByteOrder.LITTLE_ENDIAN)
      .put("RIFF".toByteArray()).putInt(20).put("WAVE".toByteArray())
      .put("fmt ".toByteArray()).putInt(8).put(ByteArray(8))
      .array()
    Wav.samples(bad)
  }

  @Test fun aModelGetsTheFasterCoresThroughJni() {
    // S24 Ultra: 2 small cores, 5 middle, 1 prime
    assertEquals(6, Core.threadsFor(longArrayOf(2_265_600L, 2_265_600, 2_956_800, 2_956_800, 2_956_800, 3_148_800, 3_148_800, 3_398_400), 8))
    assertEquals(4, Core.threadsFor(longArrayOf(0L, 0, 0, 0, 0, 0, 0, 0), 8))
    assertEquals(2, Core.threadsFor(longArrayOf(), 2))
  }
}
