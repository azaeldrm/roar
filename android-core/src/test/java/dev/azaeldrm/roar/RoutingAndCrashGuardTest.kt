package dev.azaeldrm.roar

import java.io.File
import java.nio.FloatBuffer
import java.nio.file.Files
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class RoutingAndCrashGuardTest {
  private class RouteFake(
    override val processor: String,
    override val routeName: String,
    override val usesVulkan: Boolean,
    var loads: Boolean = true,
    var oom: Boolean = false,
    var heard: ByteArray? = "ok-$routeName".toByteArray(),
  ) : SpeechLib {
    val events = mutableListOf<String>()
    val seenAudio = mutableListOf<FloatArray>()
    val seenHints = mutableListOf<String?>()
    val seenLangs = mutableListOf<String?>()
    var replies = ArrayDeque<ByteArray?>()
    var status = "backend_error"
    var onLoad: (() -> Long)? = null
    var onTranscribe: ((handle: Long, count: Int, job: Long) -> ByteArray?)? = null
    private var next = 0L

    override fun load(file: String, threads: Int): Long {
      events += "load"
      onLoad?.let { return it() }
      return if (loads) ++next else 0L
    }
    override fun outOfMemory() = oom
    override fun free(handle: Long) { events += "free $handle" }
    override fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long): ByteArray? =
      transcribe(handle, pcm, count, hints, job, null)
    override fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long, language: String?): ByteArray? {
      events += "transcribe $handle"
      seenAudio += FloatArray(count) { pcm.get(it) }
      seenHints += hints?.toString(Charsets.UTF_8)
      seenLangs += language
      onTranscribe?.let { return it(handle, count, job) }
      if (replies.isNotEmpty()) return replies.removeFirst()
      return heard
    }
    override fun abort(job: Long) { events += "abort $job" }
    override fun lastStatus() = status
  }

  private fun audioSample(tag: Float): FloatBuffer =
    directFloats(8).apply { for (i in 0 until 8) put(i, tag + i * 0.01f) }

  private fun withTempDir(block: (File) -> Unit) {
    val dir = Files.createTempDirectory("roar-guard-test-").toFile()
    try { block(dir) } finally { dir.deleteRecursively() }
  }

  // ─── 1. Route order across every phone class and every model ───

  @Test fun routeOrderMatchesEveryPhoneClassAndModel() {
    // Every built-in model takes the same routes, except that Parakeet's decoder never goes to the GPU.
    for (m in ModelPin.all) {
      val split = if (m.npuDecoder == NpuDecoder.VULKAN) listOf(RouteKind.HEXAGON_VULKAN) else emptyList()
      // NPU phone (Snapdragon 8 Gen 3 with Vulkan 1.2):
      assertEquals(
        split + listOf(RouteKind.HEXAGON_CPU, RouteKind.VULKAN, RouteKind.CPU),
        ModelPin.routeOrder(m, npuUsable = true, vulkanUsable = true),
      )
      // NPU phone when Vulkan is broken or missing: Hexagon+CPU stays allowed.
      assertEquals(
        listOf(RouteKind.HEXAGON_CPU, RouteKind.CPU),
        ModelPin.routeOrder(m, npuUsable = true, vulkanUsable = false),
      )
      // No NPU, a GPU that passes VulkanTier (Adreno with Vulkan 1.2+, Mali Valhall with 1.1+):
      assertEquals(
        listOf(RouteKind.VULKAN, RouteKind.CPU),
        ModelPin.routeOrder(m, npuUsable = false, vulkanUsable = true),
      )
      // No NPU and Vulkan too old, turned off by the crash guard, or x86_64:
      assertEquals(
        listOf(RouteKind.CPU),
        ModelPin.routeOrder(m, npuUsable = false, vulkanUsable = false),
      )
    }

    // Custom models: npu=false / gpu="none" / gpu="opencl" / gpu="vulkan"
    val customCpuOnly = ModelValidation.toPin(CustomModel("c-cpu", "whisper", url = "https://example.com/a.gguf", sha256 = "a".repeat(64), npu = false, gpu = "none"))
    assertEquals(listOf(RouteKind.CPU), ModelPin.routeOrder(customCpuOnly, npuUsable = true, vulkanUsable = true))
    assertTrue(ModelPin.encodesOnCpu(customCpuOnly, npuUsable = true, vulkanUsable = true))

    val customNpuNoGpu = ModelValidation.toPin(CustomModel("c-npu", "cohere", url = "https://example.com/b.gguf", sha256 = "b".repeat(64), npu = true, gpu = "none"))
    assertEquals(
      listOf(RouteKind.HEXAGON_VULKAN, RouteKind.HEXAGON_CPU, RouteKind.CPU),
      ModelPin.routeOrder(customNpuNoGpu, npuUsable = true, vulkanUsable = true),
    )
    assertEquals(listOf(RouteKind.CPU), ModelPin.routeOrder(customNpuNoGpu, npuUsable = false, vulkanUsable = true))

    val customParakeet = ModelValidation.toPin(CustomModel("c-parakeet", "parakeet", url = "https://example.com/p.gguf", sha256 = "d".repeat(64)))
    assertEquals(
      listOf(RouteKind.HEXAGON_CPU, RouteKind.VULKAN, RouteKind.CPU),
      ModelPin.routeOrder(customParakeet, npuUsable = true, vulkanUsable = true),
    )
    val parakeetNoNpu = ModelValidation.toPin(CustomModel("c-parakeet", "parakeet", url = "https://example.com/p.gguf", sha256 = "d".repeat(64), npu = false))
    assertEquals(listOf(RouteKind.VULKAN, RouteKind.CPU), ModelPin.routeOrder(parakeetNoNpu, npuUsable = true, vulkanUsable = true))

    // The deprecated gpu="opencl" is the same model as gpu="vulkan".
    fun customGpu(gpu: String) = ModelValidation.toPin(CustomModel("c-gpu", "whisper", url = "https://example.com/c.gguf", sha256 = "c".repeat(64), gpu = gpu))
    assertEquals(customGpu("vulkan"), customGpu("opencl"))
    assertEquals(listOf(RouteKind.VULKAN, RouteKind.CPU), ModelPin.routeOrder(customGpu("opencl"), npuUsable = false, vulkanUsable = true))
  }

  // ─── 2. Each failure kind (load, warm-up, transcribe) walks the list with the SAME audio ───

  @Test fun everyFailureKindWalksFullChainWithExactSameAudioAndOnlyFailsOnLastRoute() {
    val hexVk = RouteFake("NPU", "NPU+Vulkan", usesVulkan = true, loads = false)
    val hexCpu = RouteFake("NPU", "NPU+CPU", usesVulkan = false).apply { heard = null }
    val gpuVk = RouteFake("GPU", "GPU+Vulkan", usesVulkan = true)
    val cpu = RouteFake("CPU", "CPU", usesVulkan = false)
    val logs = mutableListOf<String>()
    val session = Session({ listOf(hexVk, hexCpu, gpuVk, cpu) }, { 4 }) { logs += it }

    val pcm = audioSample(0.42f)
    val expected = FloatArray(8) { pcm.get(it) }
    val res = session.transcribePiece(ModelPin.whisper, { File("w.gguf") }, pcm, "Roar", "en", job = 1, current = { 1 })!!

    assertEquals("ok-CPU", res.text)
    assertEquals("CPU", res.processor)
    assertTrue(session.fellBack) // NPU was first, result came from CPU
    assertTrue(session.vulkanDisabled)
    assertEquals(listOf("load"), hexVk.events)
    assertEquals(emptyList<String>(), gpuVk.events) // Vulkan already failed beside the NPU
    // Exact same audio, hints, and language reached every route that ran transcribe.
    assertArrayEquals(expected, hexCpu.seenAudio.single(), 0f)
    assertArrayEquals(expected, cpu.seenAudio.single(), 0f)
    assertEquals(listOf("Roar"), cpu.seenHints)
    assertEquals(listOf("en"), cpu.seenLangs)
    assertTrue(logs.any { "NPU+Vulkan" in it })
    assertTrue(logs.any { "NPU+CPU" in it })
    assertTrue(logs.any { "fell back to the CPU" in it })
  }

  @Test fun npuVulkanToNpuCpuFallbackDoesNotSetFellBack() {
    val hexVk = RouteFake("NPU", "NPU+Vulkan", usesVulkan = true).apply { heard = null }
    val hexCpu = RouteFake("NPU", "NPU+CPU", usesVulkan = false)
    val gpuVk = RouteFake("GPU", "GPU+Vulkan", usesVulkan = true)
    val cpu = RouteFake("CPU", "CPU", usesVulkan = false)
    val session = Session({ listOf(hexVk, hexCpu, gpuVk, cpu) }, { 4 }) {}

    val res = session.transcribePiece(ModelPin.nano, { File("n.gguf") }, audioSample(0.1f), null, null, 1, { 1 })!!
    assertEquals("ok-NPU+CPU", res.text)
    assertEquals("NPU", res.processor)
    assertFalse(session.fellBack) // Still ran on NPU!
    assertTrue(session.vulkanDisabled)
    assertEquals(emptyList<String>(), gpuVk.events)
    assertEquals(emptyList<String>(), cpu.events)
  }

  @Test fun vulkanWarmUpRunsOnGpuVulkanAndFallsBackToCpuOnFailure() {
    val gpuVk = RouteFake("GPU", "GPU+Vulkan", usesVulkan = true)
    val cpu = RouteFake("CPU", "CPU", usesVulkan = false)
    val logs = mutableListOf<String>()
    val session = Session({ listOf(gpuVk, cpu) }, { 4 }) { logs += it }
    val file = { File("nano.gguf") }

    // 1. Successful warm-up on GPU+Vulkan.
    session.ensure(ModelPin.nano, file)
    assertTrue(session.warmUp(ModelPin.nano, file))
    assertEquals(listOf("load", "transcribe 1"), gpuVk.events)
    assertFalse(session.vulkanDisabled)

    // 2. Failing warm-up on GPU+Vulkan disables Vulkan and falls back immediately to CPU before real audio.
    session.free()
    gpuVk.heard = null
    gpuVk.status = "vk_device_lost"
    session.ensure(ModelPin.nano, file)
    assertFalse(session.warmUp(ModelPin.nano, file))
    assertTrue(session.vulkanDisabled)
    assertEquals("CPU", session.processor)
    assertEquals("ok-CPU", session.transcribe(ModelPin.nano, file, audioSample(0.2f), null, 1) { 1 })
    assertFalse(session.fellBack) // NPU was not first
  }

  @Test fun npuVulkanWarmUpFailureChainsToNpuCpuWarmUp() {
    val hexVk = RouteFake("NPU", "NPU+Vulkan", usesVulkan = true).apply { heard = null }
    val hexCpu = RouteFake("NPU", "NPU+CPU", usesVulkan = false)
    val cpu = RouteFake("CPU", "CPU", usesVulkan = false)
    val session = Session({ listOf(hexVk, hexCpu, cpu) }, { 4 }) {}
    val file = { File("cohere2b.gguf") }

    session.ensure(ModelPin.cohere2b, file)
    assertTrue(session.warmUp(ModelPin.cohere2b, file))
    assertTrue(session.vulkanDisabled)
    assertEquals("NPU", session.processor)
    assertEquals(listOf("load", "transcribe 1", "free 1"), hexVk.events)
    assertEquals(listOf("load", "transcribe 1"), hexCpu.events)
    assertEquals(emptyList<String>(), cpu.events)
  }

  // ─── 3. Sticky Vulkan-off vs non-sticky OOM ───

  @Test fun stickyVulkanOffSkipsAllVulkanRoutesAcrossModelsWhileKeepingNpuCpuAllowed() {
    val hexVk = RouteFake("NPU", "NPU+Vulkan", usesVulkan = true, loads = false)
    val hexCpu = RouteFake("NPU", "NPU+CPU", usesVulkan = false)
    val gpuVk = RouteFake("GPU", "GPU+Vulkan", usesVulkan = true)
    val cpu = RouteFake("CPU", "CPU", usesVulkan = false)
    val session = Session({ pin ->
      if (pin.id == "nano") listOf(hexVk, hexCpu, gpuVk, cpu) else listOf(gpuVk, cpu)
    }, { 4 }) {}

    // First model fails on NPU+Vulkan load (not OOM) -> disables Vulkan, runs on NPU+CPU.
    assertEquals("ok-NPU+CPU", session.transcribe(ModelPin.nano, { File("n.gguf") }, audioSample(0.1f), null, 1) { 1 })
    assertTrue(session.vulkanDisabled)
    assertEquals(listOf("load"), hexVk.events)
    assertEquals(listOf("load", "transcribe 1"), hexCpu.events)

    // Next dictation of nano reuses NPU+CPU without touching NPU+Vulkan.
    assertEquals("ok-NPU+CPU", session.transcribe(ModelPin.nano, { File("n.gguf") }, audioSample(0.2f), null, 2) { 2 })
    assertEquals(listOf("load"), hexVk.events)

    // Switching to another model whose GPU route is GPU+Vulkan skips GPU+Vulkan straight to CPU!
    assertEquals("ok-CPU", session.transcribe(ModelPin.whisperSmall, { File("s.gguf") }, audioSample(0.3f), null, 3) { 3 })
    assertEquals(emptyList<String>(), gpuVk.events)
    assertEquals(listOf("load", "transcribe 1"), cpu.events)

    // Switching back to nano STILL skips NPU+Vulkan and uses NPU+CPU directly!
    assertEquals("ok-NPU+CPU", session.transcribe(ModelPin.nano, { File("n.gguf") }, audioSample(0.4f), null, 4) { 4 })
    assertEquals(listOf("load"), hexVk.events)
    assertEquals(listOf("load", "transcribe 1", "transcribe 1", "free 1", "load", "transcribe 2"), hexCpu.events)
  }

  @Test fun vulkanOutOfMemoryIsNotSticky() {
    val gpuVk = RouteFake("GPU", "GPU+Vulkan", usesVulkan = true, loads = false, oom = true)
    val cpu = RouteFake("CPU", "CPU", usesVulkan = false)
    val session = Session({ listOf(gpuVk, cpu) }, { 4 }) {}
    val file = { File("nano.gguf") }

    // OOM on GPU+Vulkan falls back to CPU, does NOT disable Vulkan for the process.
    assertEquals("ok-CPU", session.transcribe(ModelPin.nano, file, audioSample(0.1f), null, 1) { 1 })
    assertFalse(session.vulkanDisabled)
    assertEquals(listOf("load"), gpuVk.events)

    // Stays on CPU until reload (load failure stays until reload).
    assertEquals("ok-CPU", session.transcribe(ModelPin.nano, file, audioSample(0.2f), null, 2) { 2 })
    assertEquals(listOf("load"), gpuVk.events)

    // After reload (free), GPU+Vulkan is tried again and succeeds once memory is available!
    session.free()
    gpuVk.loads = true
    gpuVk.oom = false
    assertEquals("ok-GPU+Vulkan", session.transcribe(ModelPin.nano, file, audioSample(0.3f), null, 3) { 3 })
    assertEquals("GPU", session.processor)
    assertFalse(session.vulkanDisabled)
    assertEquals(listOf("load", "load", "transcribe 1"), gpuVk.events)
  }

  // ─── 4. Cancel during fallback ───

  @Test fun cancelDuringVulkanTranscribeOrFallbackLoadNeverRetriesNextRouteOrDisablesVulkan() {
    // Part A: cancel during Vulkan transcribe must NOT disable Vulkan or try CPU.
    val gpuVk = RouteFake("GPU", "GPU+Vulkan", usesVulkan = true).apply { heard = null }
    val cpu = RouteFake("CPU", "CPU", usesVulkan = false)
    val session1 = Session({ listOf(gpuVk, cpu) }, { 4 }) {}
    val r1 = session1.transcribe(ModelPin.nano, { File("n.gguf") }, audioSample(0.1f), null, 1) {
      if ("transcribe 1" in gpuVk.events) 0 else 1
    }
    assertNull(r1)
    assertFalse(session1.vulkanDisabled)
    assertEquals(emptyList<String>(), cpu.events)

    // Part B: cancel while loading the fallback route stops immediately without transcribing on fallback.
    var activeJob = 7L
    val hexCpu = RouteFake("NPU", "NPU+CPU", usesVulkan = false).apply { heard = null }
    val gpuVk2 = RouteFake("GPU", "GPU+Vulkan", usesVulkan = true).apply {
      onLoad = {
        activeJob = 0L // cancelled during fallback load!
        1L
      }
    }
    val cpu2 = RouteFake("CPU", "CPU", usesVulkan = false)
    val session2 = Session({ listOf(hexCpu, gpuVk2, cpu2) }, { 4 }) {}
    val r2 = session2.transcribe(ModelPin.whisper, { File("w.gguf") }, audioSample(0.2f), null, 7L) { activeJob }
    assertNull(r2)
    assertEquals(listOf("load"), gpuVk2.events) // loaded, never transcribed
    assertEquals(emptyList<String>(), cpu2.events)
  }

  // ─── 5. Streaming with fallback in the middle (GPU+Vulkan -> CPU and NPU+CPU -> CPU) ───

  @Test fun streamingMidDictationVulkanToCpuFallbackNeverLosesOrRepeatsPieceAndStaysOnCpu() {
    val gpu = RouteFake("GPU", "GPU+Vulkan", usesVulkan = true)
    gpu.replies.addLast("First part.".toByteArray())
    gpu.replies.addLast(null) // piece 1 fails on Vulkan!
    val cpu = RouteFake("CPU", "CPU", usesVulkan = false)
    cpu.replies.addLast("Second part.".toByteArray())
    cpu.replies.addLast("Third part.".toByteArray())
    cpu.replies.addLast("Fresh dictation.".toByteArray())

    val session = Session({ listOf(gpu, cpu) }, { 4 }) {}
    val file = { File("whisper.gguf") }

    val p0 = AudioPiece(0, 0, RATE * 13, audioSample(0.1f), false, CutReason.PAUSE)
    val p1 = AudioPiece(1, RATE * 13, RATE * 26, audioSample(0.2f), false, CutReason.PAUSE)
    val p2 = AudioPiece(2, RATE * 26, RATE * 34, audioSample(0.3f), false, CutReason.STOP)

    val run1 = StreamRunner(session, ModelPin.whisper, file, null, job = 1, current = { 1 }, clockMs = { 0L }, log = {})
    assertTrue(run1.processPiece(p0))
    assertTrue(run1.processPiece(p1))
    val s1 = run1.finish(p2, 34_000L, null, { 100L }, 0L)!!

    assertEquals("First part. Second part. Third part.", s1.text)
    assertEquals(3, s1.pieces)
    assertFalse(s1.fellBack) // GPU -> CPU (NPU was not first)
    // Vulkan ran p0, failed p1, freed; CPU ran p1 and p2 without retrying Vulkan mid-dictation!
    assertEquals(listOf("load", "transcribe 1", "transcribe 1", "free 1"), gpu.events)
    assertEquals(listOf("load", "transcribe 1", "transcribe 1"), cpu.events)
    // Exact same p1 audio reached CPU.
    assertArrayEquals(gpu.seenAudio[1], cpu.seenAudio[0], 0f)

    // Vulkan stays off for the rest of the process.
    val run2 = StreamRunner(session, ModelPin.whisper, file, null, job = 2, current = { 2 }, clockMs = { 0L }, log = {})
    val s2 = run2.finish(AudioPiece(0, 0, RATE * 5, audioSample(0.4f), false, CutReason.STOP), 5_000L, null, { 50L }, 0L)!!
    assertEquals("Fresh dictation.", s2.text)
    assertEquals("CPU", session.processor)
    assertTrue(session.vulkanDisabled)
  }

  @Test fun streamingMidDictationNpuToCpuFallbackNeverLosesOrRepeatsPieceAndRetriesNpuNextDictation() {
    val npu = RouteFake("NPU", "NPU+CPU", usesVulkan = false)
    npu.replies.addLast("First part.".toByteArray())
    npu.replies.addLast(null) // piece 1 fails on the NPU!
    npu.replies.addLast("Fresh dictation.".toByteArray())
    val cpu = RouteFake("CPU", "CPU", usesVulkan = false)
    cpu.replies.addLast("Second part.".toByteArray())
    cpu.replies.addLast("Third part.".toByteArray())

    val session = Session({ listOf(npu, cpu) }, { 4 }) {}
    val file = { File("whisper.gguf") }

    val p0 = AudioPiece(0, 0, RATE * 13, audioSample(0.1f), false, CutReason.PAUSE)
    val p1 = AudioPiece(1, RATE * 13, RATE * 26, audioSample(0.2f), false, CutReason.PAUSE)
    val p2 = AudioPiece(2, RATE * 26, RATE * 34, audioSample(0.3f), false, CutReason.STOP)

    val run1 = StreamRunner(session, ModelPin.whisper, file, null, job = 1, current = { 1 }, clockMs = { 0L }, log = {})
    assertTrue(run1.processPiece(p0))
    assertTrue(run1.processPiece(p1))
    val s1 = run1.finish(p2, 34_000L, null, { 100L }, 0L)!!

    assertEquals("First part. Second part. Third part.", s1.text)
    assertEquals(3, s1.pieces)
    assertTrue(s1.fellBack)
    // The NPU ran p0, failed p1, freed; CPU ran p1 and p2 without retrying the NPU mid-dictation!
    assertEquals(listOf("load", "transcribe 1", "transcribe 1", "free 1"), npu.events)
    assertEquals(listOf("load", "transcribe 1", "transcribe 1"), cpu.events)
    // Exact same p1 audio reached CPU.
    assertArrayEquals(npu.seenAudio[1], cpu.seenAudio[0], 0f)

    // Next dictation retries the NPU again!
    val run2 = StreamRunner(session, ModelPin.whisper, file, null, job = 2, current = { 2 }, clockMs = { 0L }, log = {})
    val s2 = run2.finish(AudioPiece(0, 0, RATE * 5, audioSample(0.4f), false, CutReason.STOP), 5_000L, null, { 50L }, 0L)!!
    assertEquals("Fresh dictation.", s2.text)
    assertEquals("NPU", session.processor)
  }

  // ─── 6. Crash guard with real files + Session integration ───

  @Test fun crashGuardAllowsOneUnfinishedTryDisablesAfterTwoReEnablesOnTagChangeAndClearsOnSuccessOrCleanFailure() = withTempDir { dir ->
    val marker = File(dir, "vulkan-guard")

    // Process 1: before first Vulkan load writes count=1; process crashes without finishing.
    val p1 = VulkanCrashGuard(marker, "100:1000:fp-a")
    assertFalse(p1.isDisabled())
    assertTrue(p1.beforeVulkanTry())
    assertTrue(marker.isFile)
    // Calling beforeVulkanTry again while try is still active does NOT bump count to 2.
    assertTrue(p1.beforeVulkanTry())
    assertEquals("1", marker.readLines()[0])

    // Process 2 (same tag): 1 unfinished try is still allowed (could be user closing app).
    val p2 = VulkanCrashGuard(marker, "100:1000:fp-a")
    assertFalse(p2.isDisabled())
    assertTrue(p2.beforeVulkanTry())
    assertEquals("2", marker.readLines()[0])
    // Process 2 also crashes!

    // Process 3 (same tag): 2 unfinished tries in a row -> Vulkan is disabled!
    val p3 = VulkanCrashGuard(marker, "100:1000:fp-a")
    assertTrue(p3.isDisabled())
    assertFalse(p3.beforeVulkanTry())
    assertTrue(marker.isFile) // marker kept so Process 4 stays off too

    // Process 4 (app version or Build.FINGERPRINT changed): re-enabled!
    val p4 = VulkanCrashGuard(marker, "101:2000:fp-b")
    assertFalse(p4.isDisabled())
    assertTrue(p4.beforeVulkanTry())
    assertEquals("1", marker.readLines()[0])
    // First successful Vulkan run removes the marker.
    p4.onVulkanSuccess()
    assertFalse(marker.exists())

    // Clean failure also removes the marker.
    val p5 = VulkanCrashGuard(marker, "101:2000:fp-b")
    assertTrue(p5.beforeVulkanTry())
    assertTrue(marker.isFile)
    p5.onVulkanCleanFailure()
    assertFalse(marker.exists())
  }

  @Test fun crashGuardIoErrorsNeverBreakDictationAndIntegratesWithSession() = withTempDir { dir ->
    // Marker path is an existing non-empty directory -> writing/deleting fails cleanly without throwing.
    val badMarker = File(dir, "not-a-file").apply {
      mkdirs()
      File(this, "keep").writeText("x")
    }
    val guardErr = VulkanCrashGuard(badMarker, "1:1:fp")
    assertFalse(guardErr.isDisabled())
    assertTrue(guardErr.beforeVulkanTry())
    guardErr.onVulkanSuccess()
    guardErr.onVulkanCleanFailure()

    // Corrupt marker file -> treated as not disabled, never throws.
    val corruptMarker = File(dir, "corrupt").apply { writeText("garbage") }
    val guardCorrupt = VulkanCrashGuard(corruptMarker, "1:1:fp")
    assertFalse(guardCorrupt.isDisabled())

    // Integration with Session: two simulated crashes disable Vulkan routes in a new Session, leaving NPU+CPU working.
    val realMarker = File(dir, "session-guard")
    VulkanCrashGuard(realMarker, "v1:fp").beforeVulkanTry()
    VulkanCrashGuard(realMarker, "v1:fp").beforeVulkanTry()

    val activeGuard = VulkanCrashGuard(realMarker, "v1:fp")
    val hexVk = RouteFake("NPU", "NPU+Vulkan", usesVulkan = true)
    val hexCpu = RouteFake("NPU", "NPU+CPU", usesVulkan = false)
    val gpuVk = RouteFake("GPU", "GPU+Vulkan", usesVulkan = true)
    val cpu = RouteFake("CPU", "CPU", usesVulkan = false)
    val session = Session({ listOf(hexVk, hexCpu, gpuVk, cpu) }, { 4 }, {}, vulkanGuard = { activeGuard })

    assertEquals("ok-NPU+CPU", session.transcribe(ModelPin.nano, { File("n.gguf") }, audioSample(0.1f), null, 1) { 1 })
    assertEquals(emptyList<String>(), hexVk.events)
    assertEquals(emptyList<String>(), gpuVk.events)
    assertEquals(listOf("load", "transcribe 1"), hexCpu.events)
  }

  @Test fun crashGuardCancelRelaunchTwiceKeepsVulkanOnAndReWritesMarkerOnNextRun() = withTempDir { dir ->
    val marker = File(dir, "vulkan-guard")
    val tag = "200:2000:fp"

    // Two launches in a row where the user cancels Vulkan transcription: marker is cleaned up each time, Vulkan stays on.
    repeat(2) {
      val guard = VulkanCrashGuard(marker, tag)
      assertFalse(guard.isDisabled())
      val gpuVk = RouteFake("GPU", "GPU+Vulkan", usesVulkan = true).apply { heard = null }
      val cpu = RouteFake("CPU", "CPU", usesVulkan = false)
      val session = Session({ listOf(gpuVk, cpu) }, { 4 }, {}, vulkanGuard = { guard })

      val out = session.transcribe(ModelPin.nano, { File("n.gguf") }, audioSample(0.1f), null, 1) {
        if ("transcribe 1" in gpuVk.events) 0 else 1
      }
      assertNull(out)
      assertFalse(session.vulkanDisabled)
      assertEquals(emptyList<String>(), cpu.events)
      assertFalse("No marker may remain on disk after a cancelled Vulkan run", marker.exists())
    }

    // Third launch: Vulkan is still enabled.
    val guard3 = VulkanCrashGuard(marker, tag)
    assertFalse(guard3.isDisabled())
    val markerSeenDuringSecondRun = mutableListOf<Boolean>()
    val gpuVk = RouteFake("GPU", "GPU+Vulkan", usesVulkan = true)
    val cpu = RouteFake("CPU", "CPU", usesVulkan = false)
    val session = Session({ listOf(gpuVk, cpu) }, { 4 }, {}, vulkanGuard = { guard3 })

    // First run cancelled -> marker deleted; second run on the SAME loaded handle writes the marker again while running!
    var activeJob = 1L
    gpuVk.onTranscribe = { _, _, job ->
      markerSeenDuringSecondRun += marker.isFile
      if (job == 1L) {
        activeJob = 0L
        null
      } else {
        "ok-after-cancel".toByteArray()
      }
    }
    assertNull(session.transcribe(ModelPin.nano, { File("n.gguf") }, audioSample(0.1f), null, 1L) { activeJob })
    assertFalse(marker.exists())
    assertFalse(session.vulkanDisabled)

    activeJob = 2L
    assertEquals("ok-after-cancel", session.transcribe(ModelPin.nano, { File("n.gguf") }, audioSample(0.2f), null, 2L) { activeJob })
    assertEquals(listOf(true, true), markerSeenDuringSecondRun)
    assertFalse("Marker removed once verified", marker.exists())
  }

  @Test fun crashGuardHandlesAbortedWarmUpAndLoadThenFreeWithoutRun() = withTempDir { dir ->
    val marker = File(dir, "vulkan-guard")
    val tag = "300:3000:fp"

    // 1. Load then free without any run: load keeps marker until free, then free removes it cleanly.
    val guard1 = VulkanCrashGuard(marker, tag)
    val gpuVk1 = RouteFake("GPU", "GPU+Vulkan", usesVulkan = true)
    val cpu1 = RouteFake("CPU", "CPU", usesVulkan = false)
    val session1 = Session({ listOf(gpuVk1, cpu1) }, { 4 }, {}, vulkanGuard = { guard1 })

    session1.ensure(ModelPin.nano, { File("n.gguf") })
    assertTrue("Load keeps marker until first run or free", marker.isFile)
    session1.free()
    assertFalse("free() of loaded Vulkan route must clear marker", marker.exists())
    assertFalse(session1.vulkanDisabled)

    // 2. Aborted warm-up clears marker without disabling Vulkan or falling back; subsequent run writes marker again.
    val guard2 = VulkanCrashGuard(marker, tag)
    val gpuVk2 = RouteFake("GPU", "GPU+Vulkan", usesVulkan = true)
    val cpu2 = RouteFake("CPU", "CPU", usesVulkan = false)
    val session2 = Session({ listOf(gpuVk2, cpu2) }, { 4 }, {}, vulkanGuard = { guard2 })
    val file = { File("n.gguf") }
    session2.ensure(ModelPin.nano, file)
    assertTrue(marker.isFile)

    val markerInRealRun = mutableListOf<Boolean>()
    gpuVk2.onTranscribe = { _, _, job ->
      if (job < 0L) {
        session2.abortWarmUp()
        null
      } else {
        markerInRealRun += marker.isFile
        "ok-real".toByteArray()
      }
    }
    assertFalse(session2.warmUp(ModelPin.nano, file))
    assertFalse("Aborted warm-up must clear marker", marker.exists())
    assertFalse(session2.vulkanDisabled)
    assertEquals("GPU", session2.processor)
    assertEquals(emptyList<String>(), cpu2.events)

    // Next real run writes marker again while executing and clears it on success.
    assertEquals("ok-real", session2.transcribe(ModelPin.nano, file, audioSample(0.2f), null, 1) { 1 })
    assertEquals(listOf(true), markerInRealRun)
    assertFalse(marker.exists())
  }

  @Test fun crashGuardPreservesPriorCrashAcrossCancelSoCrashThenCancelThenCrashDisablesVulkan() = withTempDir { dir ->
    val marker = File(dir, "vulkan-guard")
    val tag = "400:4000:fp"

    // Process 1: real crash during Vulkan load -> marker has count=1.
    val p1 = VulkanCrashGuard(marker, tag)
    assertTrue(p1.beforeVulkanTry())
    assertEquals("1", marker.readLines()[0])

    // Process 2: starts Vulkan try (count=2), then cancels -> restores prior count=1 on disk (does not lose the crash, does not disable yet).
    val p2 = VulkanCrashGuard(marker, tag)
    assertFalse(p2.isDisabled())
    val gpuVk = RouteFake("GPU", "GPU+Vulkan", usesVulkan = true).apply { heard = null }
    val cpu = RouteFake("CPU", "CPU", usesVulkan = false)
    val session2 = Session({ listOf(gpuVk, cpu) }, { 4 }, {}, vulkanGuard = { p2 })
    assertNull(session2.transcribe(ModelPin.nano, { File("n.gguf") }, audioSample(0.1f), null, 1) {
      if ("transcribe 1" in gpuVk.events) 0 else 1
    })
    assertTrue("Prior crash count of 1 must be restored after cancel", marker.isFile)
    assertEquals("1", marker.readLines()[0])

    // Process 3: starts Vulkan try (count=2) and crashes!
    val p3 = VulkanCrashGuard(marker, tag)
    assertFalse(p3.isDisabled())
    assertTrue(p3.beforeVulkanTry())
    assertEquals("2", marker.readLines()[0])

    // Process 4: two real crashes recorded -> Vulkan is disabled!
    val p4 = VulkanCrashGuard(marker, tag)
    assertTrue(p4.isDisabled())
    assertFalse(p4.beforeVulkanTry())
  }

  @Test fun crashGuardPerformsNoDiskWriteOnceVerified() = withTempDir { dir ->
    val marker = File(dir, "vulkan-guard")
    val tag = "500:5000:fp"
    val guard = VulkanCrashGuard(marker, tag)
    val markerStates = mutableListOf<Boolean>()
    val gpuVk = RouteFake("GPU", "GPU+Vulkan", usesVulkan = true)
    gpuVk.onTranscribe = { _, _, _ ->
      markerStates += marker.exists()
      "ok".toByteArray()
    }
    val cpu = RouteFake("CPU", "CPU", usesVulkan = false)
    val session = Session({ listOf(gpuVk, cpu) }, { 4 }, {}, vulkanGuard = { guard })
    val file = { File("n.gguf") }

    // First run writes marker and verifies on success.
    assertEquals("ok", session.transcribe(ModelPin.nano, file, audioSample(0.1f), null, 1) { 1 })
    assertFalse(marker.exists())

    // Subsequent load, warm-up, transcribe, cancel, and free perform NO marker writes.
    session.free()
    session.ensure(ModelPin.nano, file)
    assertFalse(marker.exists())
    assertTrue(session.warmUp(ModelPin.nano, file))
    assertFalse(marker.exists())
    assertEquals("ok", session.transcribe(ModelPin.nano, file, audioSample(0.2f), null, 2) { 2 })
    assertFalse(marker.exists())
    // Only the first unverified run saw a marker file; warm-up and second run after verification saw none.
    assertEquals(listOf(true, false, false), markerStates)
  }
}
