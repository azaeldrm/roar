package dev.azaeldrm.roar

import java.io.File
import java.nio.FloatBuffer
import java.nio.file.Files
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.PI
import kotlin.math.sin
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class InMemoryAndLifecycleApiTest {
  private class FakeRoute(
    override val processor: String,
    override val routeName: String,
    override val usesVulkan: Boolean = false,
    var loads: Boolean = true,
    var oom: Boolean = false,
    var reply: ByteArray? = "ok-$routeName".toByteArray(),
  ) : SpeechLib {
    val events = CopyOnWriteArrayList<String>()
    val seenAudio = CopyOnWriteArrayList<FloatArray>()
    val seenLangs = CopyOnWriteArrayList<String?>()
    val seenHints = CopyOnWriteArrayList<String?>()
    val abandonedSlot = AtomicLong(0L)
    var detectedLang: String? = "fr"
    @Volatile var onLoad: ((String) -> Long)? = null
    @Volatile var onTranscribe: ((handle: Long, pcm: FloatBuffer, count: Int, job: Long, lang: String?) -> ByteArray?)? = null
    @Volatile var onAbort: ((Long) -> Unit)? = null
    private val next = AtomicLong(0L)

    override fun load(file: String, threads: Int): Long {
      events += "load"
      onLoad?.let { return it(file) }
      return if (loads) next.incrementAndGet() else 0L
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
      onTranscribe?.let { return it(handle, pcm, count, job, language) }
      return reply
    }
    override fun abort(job: Long) {
      abandonedSlot.set(job)
      events += "abort $job"
      onAbort?.invoke(job)
    }
    override fun lastStatus() = "backend_error"
    override fun lastDetectedLanguage() = detectedLang
  }

  private class FakeTake(
    override val pin: ModelPin,
    private val onStartHook: () -> Unit = {},
  ) : RecordingTake {
    @Volatile override var wasCancelled = false
    override val streamNote: String? = null
    override fun start() { onStartHook() }
    override fun requestFinish() {}
    override fun finish(): Take = if (wasCancelled) Take.Cancelled else Take.Speech(directFloats(RATE), 1000L)
    override fun awaitRelease(timeoutMs: Long) {}
    override fun cancel(awaitReleaseMs: Long) { wasCancelled = true }
  }

  private class HeardCb : CoordinatorCallback {
    val done = CountDownLatch(1)
    val calls = AtomicInteger(0)
    val heard = AtomicReference<CoordinatorHeard?>()
    val error = AtomicReference<CoordinatorError?>()
    override fun onResult(heard: CoordinatorHeard?) {
      calls.incrementAndGet()
      this.heard.set(heard)
      done.countDown()
    }
    override fun onError(error: CoordinatorError) {
      calls.incrementAndGet()
      this.error.set(error)
      done.countDown()
    }
    fun await(): HeardCb {
      assertTrue("HeardCb timed out", done.await(5, TimeUnit.SECONDS))
      return this
    }
  }

  private class LoadCb : CoordinatorLoadCallback {
    val done = CountDownLatch(1)
    val calls = AtomicInteger(0)
    val result = AtomicReference<CoordinatorLoadResult?>()
    val error = AtomicReference<CoordinatorError?>()
    override fun onLoaded(result: CoordinatorLoadResult?) {
      calls.incrementAndGet()
      this.result.set(result)
      done.countDown()
    }
    override fun onError(error: CoordinatorError) {
      calls.incrementAndGet()
      this.error.set(error)
      done.countDown()
    }
    fun await(): LoadCb {
      assertTrue("LoadCb timed out", done.await(5, TimeUnit.SECONDS))
      return this
    }
  }

  private class UnloadCb : CoordinatorUnloadCallback {
    val done = CountDownLatch(1)
    val calls = AtomicInteger(0)
    val value = AtomicReference<Boolean?>()
    override fun onUnloaded(unloaded: Boolean) {
      calls.incrementAndGet()
      value.set(unloaded)
      done.countDown()
    }
    fun await(): UnloadCb {
      assertTrue("UnloadCb timed out", done.await(5, TimeUnit.SECONDS))
      return this
    }
  }

  private fun coordFor(
    session: Session,
    clockMs: () -> Long = { System.nanoTime() / 1_000_000L },
    createTake: (ModelPin, (AudioPiece) -> Unit) -> RecordingTake = { pin, _ -> FakeTake(pin) },
    fileFor: (ModelPin) -> (() -> File?) = { pin -> { File("${pin.id}.gguf") } },
    resolvePin: (String) -> ModelPin? = ModelPin::named,
  ): Pair<SpeechWorker, RoarCoordinator> {
    val worker = SpeechWorker(session, clockMs, {})
    val coord = RoarCoordinator(
      engine = worker,
      stopQueue = StopQueue(),
      createTake = createTake,
      fileFor = fileFor,
      readWav = { directFloats(RATE) },
      log = {},
      resolvePin = resolvePin,
    )
    return worker to coord
  }

  private fun withTempDir(block: (File) -> Unit) {
    val dir = Files.createTempDirectory("roar-inmem-test-").toFile()
    try { block(dir) } finally { dir.deleteRecursively() }
  }

  // ─── 1. transcribe(samples): synchronous copy, padding vs audioMs, empty->silent, language on piece 2+ ───

  @Test fun transcribeSamplesCopiesBeforeReturnZeroPadsPreservesAudioMsAndHandlesEmpty() {
    val cpu = FakeRoute("CPU", "CPU")
    val session = Session({ listOf(cpu) }, { 4 }) {}
    val (worker, coord) = coordFor(session)
    try {
      // Short clip (500 ms = 8,000 samples < MIN_PAD_SAMPLES = 17,600): caller wipes array right after call!
      val samples = FloatArray(RATE / 2) { i -> ((i % 100) / 100f) - 0.5f }
      val expectedPrefix = samples.copyOf()
      val cb = HeardCb()
      coord.transcribeSamples("whisper", samples, "Roar", "  EN ", cb)
      samples.fill(0f) // wipe caller buffer immediately!

      cb.await()
      assertEquals(1, cb.calls.get())
      assertNull(cb.error.get())
      val h = cb.heard.get()!!
      assertEquals("ok-CPU", h.text)
      assertEquals(500L, h.audioMs) // unpadded sample count!
      assertEquals("CPU", h.processor)
      assertEquals("CPU", h.route)
      assertNull(h.fallbackReason)

      val seen = cpu.seenAudio.single()
      assertEquals(MIN_PAD_SAMPLES, seen.size)
      assertArrayEquals(expectedPrefix, seen.copyOfRange(0, expectedPrefix.size), 0f)
      for (i in expectedPrefix.size until seen.size) assertEquals(0f, seen[i], 0f)
      assertEquals(listOf<String?>("en"), cpu.seenLangs)
      assertEquals(listOf<String?>("Roar"), cpu.seenHints)

      // Empty FloatArray -> "silent" without loading any new model (and before load on a fresh coordinator).
      val cpu2 = FakeRoute("CPU", "CPU")
      val (w2, c2) = coordFor(Session({ listOf(cpu2) }, { 4 }) {})
      try {
        val emptyCb = HeardCb()
        c2.transcribeSamples("whisper", FloatArray(0), null, null, emptyCb)
        emptyCb.await()
        assertEquals(1, emptyCb.calls.get())
        assertNull(emptyCb.heard.get())
        assertEquals("silent", emptyCb.error.get()?.code)
        assertEquals(emptyList<String>(), cpu2.events)
      } finally {
        c2.close(); w2.shutdown()
      }
    } finally {
      coord.close(); worker.shutdown()
    }
  }

  @Test fun transcribeSamplesAppliesNormalizedLanguageToEverySplitPieceAndBlankMeansDetect() {
    val cpu = FakeRoute("CPU", "CPU")
    val session = Session({ listOf(cpu) }, { 4 }) {}
    val (worker, coord) = coordFor(session)
    try {
      // 40 s continuous tone -> splitOffline splits into 2 pieces (edge cut + stop).
      val longAudio = FloatArray(RATE * 40) { i -> (sin(2.0 * PI * 440.0 * i / RATE) * 0.12).toFloat() }
      val cb1 = HeardCb()
      coord.transcribeSamples("whisper", longAudio, null, "  Es\t", cb1)
      cb1.await()
      assertNull(cb1.error.get())
      assertEquals(40_000L, cb1.heard.get()!!.audioMs)
      // Explicit "es" applied to BOTH piece 0 and piece 1 (even though engine's detectedLang is "fr"!).
      assertEquals(listOf<String?>("es", "es"), cpu.seenLangs)

      // Blank language -> treated as null (auto-detect on piece 0, carries detected "fr" to piece 1).
      cpu.seenLangs.clear()
      val cb2 = HeardCb()
      coord.transcribeSamples("whisper", longAudio, null, "   ", cb2)
      cb2.await()
      assertNull(cb2.error.get())
      assertEquals(listOf<String?>(null, "fr"), cpu.seenLangs)
    } finally {
      coord.close(); worker.shutdown()
    }
  }

  // ─── 2. load(): warm-up, alreadyLoaded, errors, warm-up fallback & recovery ───

  @Test fun loadReportsLoadMsWarmUpMsAlreadyLoadedAndPropagatesErrors() {
    val clock = AtomicLong(1_000L)
    val npu = FakeRoute("NPU", "NPU+Vulkan", usesVulkan = true)
    npu.onTranscribe = { _, _, _, job, _ ->
      if (job < 0L) clock.addAndGet(35L) // warm-up takes 35 ms
      "warm".toByteArray()
    }
    val cpu = FakeRoute("CPU", "CPU")
    val session = Session({ listOf(npu, cpu) }, { 4 }) {}
    val (worker, coord) = coordFor(session, clockMs = { clock.get() })
    try {
      // First load: alreadyLoaded=false, warmUpMs=35, route="NPU+Vulkan", fallbackReason=null.
      val cb1 = LoadCb()
      coord.load("nano", cb1)
      cb1.await()
      assertEquals(1, cb1.calls.get())
      assertNull(cb1.error.get())
      val r1 = cb1.result.get()!!
      assertEquals("nano", r1.model)
      assertFalse(r1.alreadyLoaded)
      assertEquals(35L, r1.warmUpMs)
      assertEquals("NPU", r1.processor)
      assertEquals("NPU+Vulkan", r1.route)
      assertFalse(r1.fellBack)
      assertNull(r1.fallbackReason)

      // Second load of same already-loaded model: alreadyLoaded=true, warmUpMs=0, keeps last loadMs!
      val cb2 = LoadCb()
      coord.load("nano", cb2)
      cb2.await()
      val r2 = cb2.result.get()!!
      assertTrue(r2.alreadyLoaded)
      assertEquals(r1.loadMs, r2.loadMs)
      assertEquals(0L, r2.warmUpMs)
      assertEquals("NPU+Vulkan", r2.route)

      // Errors propagate to onError (not swallowed like prepare): unknown model, missing file, OOM, load failure.
      val errUnknown = LoadCb()
      coord.load("unknownModel", errUnknown)
      errUnknown.await()
      assertEquals("noModel", errUnknown.error.get()?.code)
    } finally {
      coord.close(); worker.shutdown()
    }

    // Missing file -> noModel
    val (wMiss, cMiss) = coordFor(Session({ listOf(FakeRoute("CPU", "CPU")) }, { 4 }) {}, fileFor = { { null } })
    try {
      val cb = LoadCb()
      cMiss.load("nano", cb)
      cb.await()
      assertEquals("noModel", cb.error.get()?.code)
    } finally { cMiss.close(); wMiss.shutdown() }

    // OOM -> memory; non-OOM -> load
    val badCpu = FakeRoute("CPU", "CPU", loads = false, oom = true)
    val (wErr, cErr) = coordFor(Session({ listOf(badCpu) }, { 4 }) {})
    try {
      val cbOom = LoadCb()
      cErr.load("nano", cbOom)
      cbOom.await()
      assertEquals("memory", cbOom.error.get()?.code)

      badCpu.oom = false
      val cbLoad = LoadCb()
      cErr.load("nano", cbLoad)
      cbLoad.await()
      assertEquals("load", cbLoad.error.get()?.code)
    } finally { cErr.close(); wErr.shutdown() }
  }

  @Test fun loadReportsFinalRouteAfterWarmUpFallbackAndRetriesEnsureWhenNoModelLeft() {
    // Part A: NPU+Vulkan warm-up fails -> moves to NPU+CPU and warms up -> reports NPU+CPU with fallbackReason="load", fellBack=false.
    val hexVk = FakeRoute("NPU", "NPU+Vulkan", usesVulkan = true, reply = null)
    val hexCpu = FakeRoute("NPU", "NPU+CPU", usesVulkan = false)
    val cpu = FakeRoute("CPU", "CPU")
    val (wA, cA) = coordFor(Session({ listOf(hexVk, hexCpu, cpu) }, { 4 }) {})
    try {
      val cb = LoadCb()
      cA.load("nano", cb)
      cb.await()
      assertNull(cb.error.get())
      val r = cb.result.get()!!
      assertEquals("NPU", r.processor)
      assertEquals("NPU+CPU", r.route)
      assertFalse(r.fellBack)
      assertEquals("load", r.fallbackReason)
    } finally { cA.close(); wA.shutdown() }

    // Part B: GPU+Vulkan warm-up fails and CPU fails to load inside warm-up (leaving no model in memory) ->
    // loadModel calls ensure() again and propagates the error (memory) to onError!
    val gpuVk = FakeRoute("GPU", "GPU+Vulkan", usesVulkan = true, reply = null)
    val badCpu = FakeRoute("CPU", "CPU", loads = false, oom = true)
    val (wB, cB) = coordFor(Session({ listOf(gpuVk, badCpu) }, { 4 }) {})
    try {
      val cb = LoadCb()
      cB.load("nano", cb)
      cb.await()
      assertNull(cb.result.get())
      assertEquals("memory", cb.error.get()?.code)
    } finally { cB.close(); wB.shutdown() }
  }

  // ─── 3. fallbackReason cases (load, transcribe, Vulkan disabled by earlier model, crash guard) ───

  @Test fun fallbackReasonTracksLoadTranscribeEarlierVulkanFailureAndIgnoresCrashGuard() = withTempDir { dir ->
    // Part A: Model A succeeds warm-up on NPU+Vulkan, then fails real TRANSCRIBE -> Model B (Vulkan first) reports "transcribe";
    // Model C (NPU+CPU first, not Vulkan) reports null!
    val hexVk = FakeRoute("NPU", "NPU+Vulkan", usesVulkan = true).apply {
      onTranscribe = { _, _, _, job, _ -> if (job < 0L) "warm".toByteArray() else null }
    }
    val hexCpu = FakeRoute("NPU", "NPU+CPU", usesVulkan = false)
    val gpuVk = FakeRoute("GPU", "GPU+Vulkan", usesVulkan = true)
    val npuOnly = FakeRoute("NPU", "NPU+CPU", usesVulkan = false)
    val cpu = FakeRoute("CPU", "CPU")

    val sessionA = Session({ pin ->
      when (pin.id) {
        "nano" -> listOf(hexVk, hexCpu, gpuVk, cpu)
        "whisperSmall" -> listOf(gpuVk, cpu)
        else -> listOf(npuOnly, cpu)
      }
    }, { 4 }) {}
    val (wA, cA) = coordFor(sessionA)
    try {
      // Model A (nano): NPU+Vulkan fails transcribe -> NPU+CPU succeeds -> fellBack=false, fallbackReason="transcribe"
      val cbA = HeardCb()
      cA.transcribeSamples("nano", FloatArray(RATE) { 0.1f }, null, null, cbA)
      cbA.await()
      val hA = cbA.heard.get()!!
      assertEquals("NPU", hA.processor)
      assertEquals("NPU+CPU", hA.route)
      assertFalse(hA.fellBack)
      assertEquals("transcribe", hA.fallbackReason)

      // Model B (whisperSmall): first route is GPU+Vulkan, skipped because Vulkan failed earlier -> CPU, fallbackReason="transcribe"!
      val cbB = HeardCb()
      cA.transcribeSamples("whisperSmall", FloatArray(RATE) { 0.1f }, null, null, cbB)
      cbB.await()
      val hB = cbB.heard.get()!!
      assertEquals("CPU", hB.processor)
      assertEquals("CPU", hB.route)
      assertFalse(hB.fellBack)
      assertEquals("transcribe", hB.fallbackReason)

      // Model C (whisper): first route is NPU+CPU (not Vulkan) -> runs on first route -> fallbackReason=null!
      val cbC = HeardCb()
      cA.transcribeSamples("whisper", FloatArray(RATE) { 0.1f }, null, null, cbC)
      cbC.await()
      val hC = cbC.heard.get()!!
      assertEquals("NPU", hC.processor)
      assertEquals("NPU+CPU", hC.route)
      assertFalse(hC.fellBack)
      assertNull(hC.fallbackReason)
    } finally { cA.close(); wA.shutdown() }

    // Part B: Model A disables Vulkan via LOAD failure -> Model B (Vulkan first) reports fallbackReason="load"!
    val vkFailLoad = FakeRoute("GPU", "GPU+Vulkan", usesVulkan = true, loads = false)
    val cpuB = FakeRoute("CPU", "CPU")
    val (wB, cB) = coordFor(Session({ listOf(vkFailLoad, cpuB) }, { 4 }) {})
    try {
      val lA = LoadCb()
      cB.load("nano", lA)
      lA.await()
      assertEquals("CPU", lA.result.get()!!.route)
      assertEquals("load", lA.result.get()!!.fallbackReason)

      val lB = LoadCb()
      cB.load("whisperSmall", lB)
      lB.await()
      assertEquals("CPU", lB.result.get()!!.route)
      assertEquals("load", lB.result.get()!!.fallbackReason)
    } finally { cB.close(); wB.shutdown() }

    // Part C: Persistent crash guard disables Vulkan from startup -> NOT a fallback -> fallbackReason=null!
    val marker = File(dir, "guard")
    VulkanCrashGuard(marker, "v1:fp").beforeVulkanTry()
    VulkanCrashGuard(marker, "v1:fp").beforeVulkanTry()
    val disabledGuard = VulkanCrashGuard(marker, "v1:fp")
    val sessionC = Session({ listOf(FakeRoute("NPU", "NPU+Vulkan", usesVulkan = true), FakeRoute("NPU", "NPU+CPU"), FakeRoute("CPU", "CPU")) }, { 4 }, {}, vulkanGuard = { disabledGuard })
    val (wC, cC) = coordFor(sessionC)
    try {
      val lc = LoadCb()
      cC.load("nano", lc)
      lc.await()
      assertEquals("NPU+CPU", lc.result.get()!!.route)
      assertNull("Crash-guard-excluded route is not a fallback", lc.result.get()!!.fallbackReason)
      assertFalse(lc.result.get()!!.fellBack)
    } finally { cC.close(); wC.shutdown() }

    // Part D: Live dictation (start/stop) and transcribeFile report route and fallbackReason too!
    val liveGpu = FakeRoute("GPU", "GPU+Vulkan", usesVulkan = true).apply {
      onTranscribe = { _, _, _, job, _ -> if (job < 0L) "warm".toByteArray() else null }
    }
    val liveCpu = FakeRoute("CPU", "CPU")
    val (wD, cD) = coordFor(Session({ listOf(liveGpu, liveCpu) }, { 4 }) {})
    try {
      cD.start(ModelPin.whisper, null)
      val stopCb = HeardCb()
      cD.stop(null, stopCb)
      stopCb.await()
      val hs = stopCb.heard.get()!!
      assertEquals("CPU", hs.route)
      assertEquals("transcribe", hs.fallbackReason)

      val fileCb = HeardCb()
      cD.transcribeFile("whisper", "a.wav", null, fileCb)
      fileCb.await()
      assertEquals("CPU", fileCb.heard.get()!!.route)
      assertEquals("transcribe", fileCb.heard.get()!!.fallbackReason)
    } finally { cD.close(); wD.shutdown() }
  }

  @Test fun fallbackReasonNamesTheFailureThatTookTheFirstRouteAway() {
    // NPU+Vulkan fails a real transcription, then NPU+CPU fails to load: the first failure is the reason.
    val hexVk = FakeRoute("NPU", "NPU+Vulkan", usesVulkan = true).apply {
      onTranscribe = { _, _, _, job, _ -> if (job < 0L) "warm".toByteArray() else null }
    }
    val hexCpu = FakeRoute("NPU", "NPU+CPU", loads = false)
    val (worker, coord) = coordFor(Session({ listOf(hexVk, hexCpu, FakeRoute("CPU", "CPU")) }, { 4 }) {})
    try {
      val cb = HeardCb()
      coord.transcribeSamples("nano", FloatArray(RATE) { 0.1f }, null, null, cb)
      cb.await()
      val h = cb.heard.get()!!
      assertEquals("CPU", h.route)
      assertTrue(h.fellBack)
      assertEquals("transcribe", h.fallbackReason)
    } finally { coord.close(); worker.shutdown() }
  }

  // ─── 4. unload(): waits for running work, survives cancel(), false during live/opening/closed, reloads cleanly ───

  @Test fun unloadWaitsForRunningWorkSurvivesCancelKeepsRegistrationAndReloadsOnNextUse() = withTempDir { dir ->
    val gFile = File(dir, "m.gguf").apply {
      writeBytes(ByteArray(64) { 1 }.apply { this[0] = 'G'.code.toByte(); this[1] = 'G'.code.toByte(); this[2] = 'U'.code.toByte(); this[3] = 'F'.code.toByte() })
    }
    val inTranscribe = CountDownLatch(1)
    val releaseTranscribe = CountDownLatch(1)
    val transcribeFinished = AtomicBoolean(false)
    val unloadRanAfterTranscribe = AtomicBoolean(false)

    val cpu = FakeRoute("CPU", "CPU")
    cpu.onTranscribe = { _, _, _, job, _ ->
      if (job == 1L) {
        inTranscribe.countDown()
        assertTrue(releaseTranscribe.await(5, TimeUnit.SECONDS))
        transcribeFinished.set(true)
        "first".toByteArray()
      } else {
        "second".toByteArray()
      }
    }

    val registry = ModelRegistry({ pin -> DownloadStoreAdapter(ModelDownload(pin, object : DownloadHost {
      override fun dir() = dir
      override fun mobileDataChosen() = false
      override fun setMobileDataChosen(chosen: Boolean) {}
      override fun clearMobileDataChosen() {}
      override fun allowMobileData() = false
      override fun unmetered() = true
      override fun watchNetwork(onUnmetered: () -> Unit): (() -> Unit)? = null
      override fun watchForeground(onStarted: () -> Unit, onStopped: () -> Unit): (() -> Unit)? = null
      override fun openHop(url: java.net.URL, from: Long) = throw UnsupportedOperationException()
    })) })
    registry.register(CustomModel("custom-local", "whisper", path = gFile.path))

    val session = Session({ listOf(cpu) }, { 4 }) {}
    val worker = SpeechWorker(session, { System.nanoTime() / 1_000_000L }, {})
    val coord = RoarCoordinator(
      engine = worker,
      stopQueue = StopQueue(),
      createTake = { pin, _ -> FakeTake(pin) },
      fileFor = registry::fileProvider,
      readWav = { directFloats(RATE) },
      log = {},
      resolvePin = registry::resolvePin,
      isPinValid = registry::isPinValid,
    )
    try {
      val t1 = HeardCb()
      coord.transcribeSamples("custom-local", FloatArray(RATE) { 0.1f }, null, null, t1)
      assertTrue(inTranscribe.await(5, TimeUnit.SECONDS))

      // Queue unload while transcribe 1 is running: must NOT interrupt it, must wait until it finishes!
      val u1 = UnloadCb()
      coord.unload(object : CoordinatorUnloadCallback {
        override fun onUnloaded(unloaded: Boolean) {
          unloadRanAfterTranscribe.set(transcribeFinished.get())
          u1.onUnloaded(unloaded)
        }
      })
      releaseTranscribe.countDown()
      t1.await(); u1.await()
      assertEquals("first", t1.heard.get()?.text)
      assertTrue("unload must wait for running work", unloadRanAfterTranscribe.get())
      assertEquals(true, u1.value.get())
      assertNull("No model may remain in memory after unload=true", worker.loadedPin)
      assertTrue("File on disk must be preserved", gFile.isFile)
      assertNotNull("Registration must be preserved", registry.resolvePin("custom-local"))

      // Next transcribe reloads from scratch.
      val t2 = HeardCb()
      coord.transcribeSamples("custom-local", FloatArray(RATE) { 0.2f }, null, null, t2)
      t2.await()
      assertEquals("second", t2.heard.get()?.text)
      assertEquals(2, cpu.events.count { it == "load" })

      // cancel() does NOT drop a queued unload!
      val job3InNative = CountDownLatch(1)
      val job3Aborted = CountDownLatch(1)
      cpu.onAbort = { job3Aborted.countDown() }
      cpu.onTranscribe = { _, _, _, _, _ ->
        job3InNative.countDown()
        assertTrue(job3Aborted.await(5, TimeUnit.SECONDS))
        null
      }
      val t3 = HeardCb()
      coord.transcribeSamples("custom-local", FloatArray(RATE) { 0.1f }, null, null, t3)
      assertTrue(job3InNative.await(5, TimeUnit.SECONDS))
      val uAfterCancel = UnloadCb()
      coord.unload(uAfterCancel)
      coord.cancel()
      t3.await(); uAfterCancel.await()
      assertNull(t3.heard.get())
      assertEquals(true, uAfterCancel.value.get())
      assertNull(worker.loadedPin)
    } finally {
      releaseTranscribe.countDown()
      coord.close(); registry.close(); worker.shutdown()
    }
  }

  // ─── 5. Live dictation / opening / cancel / close arbitration for transcribe(samples), load(), unload() ───

  @Test fun transcribeLoadUnloadRespectLiveOpeningCancelAndCloseWithExactOnceCallbacks() {
    val cpu = FakeRoute("CPU", "CPU")
    val inMicOpen = CountDownLatch(1)
    val releaseMicOpen = CountDownLatch(1)
    val session = Session({ listOf(cpu) }, { 4 }) {}
    lateinit var coord: RoarCoordinator
    val worker = SpeechWorker(session, { System.nanoTime() / 1_000_000L }, {})
    coord = RoarCoordinator(
      engine = worker,
      stopQueue = StopQueue(),
      createTake = { pin, _ ->
        FakeTake(pin, onStartHook = {
          inMicOpen.countDown()
          releaseMicOpen.await(5, TimeUnit.SECONDS)
        })
      },
      fileFor = { pin -> { File("${pin.id}.gguf") } },
      readWav = { directFloats(RATE) },
      log = {},
    )
    val starter = Thread { coord.start(ModelPin.whisper, null) }
    try {
      // Preload first so a model IS in memory.
      val pre = LoadCb()
      coord.load("whisper", pre)
      pre.await()
      assertNotNull(worker.loadedPin)

      // 1. During mic opening: transcribe, load give null; unload returns false and keeps the model!
      starter.start()
      assertTrue(inMicOpen.await(5, TimeUnit.SECONDS))

      val tOpening = HeardCb()
      val lOpening = LoadCb()
      val uOpening = UnloadCb()
      coord.transcribeSamples("whisper", FloatArray(RATE) { 0.1f }, null, null, tOpening)
      coord.load("whisper", lOpening)
      coord.unload(uOpening)
      tOpening.await(); lOpening.await(); uOpening.await()
      assertEquals(1, tOpening.calls.get()); assertNull(tOpening.heard.get()); assertNull(tOpening.error.get())
      assertEquals(1, lOpening.calls.get()); assertNull(lOpening.result.get()); assertNull(lOpening.error.get())
      assertEquals(1, uOpening.calls.get()); assertEquals(false, uOpening.value.get())
      assertNotNull("Model must stay loaded during mic opening", worker.loadedPin)

      releaseMicOpen.countDown()
      starter.join(5_000L)

      // 2. While live recording is active: transcribe, load give null; unload returns false and keeps the model!
      val tLive = HeardCb()
      val lLive = LoadCb()
      val uLive = UnloadCb()
      coord.transcribeSamples("whisper", FloatArray(RATE) { 0.1f }, null, null, tLive)
      coord.load("whisper", lLive)
      coord.unload(uLive)
      tLive.await(); lLive.await(); uLive.await()
      assertNull(tLive.heard.get()); assertNull(tLive.error.get())
      assertNull(lLive.result.get()); assertNull(lLive.error.get())
      assertEquals(false, uLive.value.get())
      assertNotNull(worker.loadedPin)

      val stopCb = HeardCb()
      coord.stop(null, stopCb)
      stopCb.await()
      assertEquals("ok-CPU", stopCb.heard.get()?.text)

      // 3. After close(): transcribe -> null, load -> null, unload -> false, each settled exactly once!
      coord.close()
      val tClosed = HeardCb()
      val lClosed = LoadCb()
      val uClosed = UnloadCb()
      coord.transcribeSamples("whisper", FloatArray(RATE) { 0.1f }, null, null, tClosed)
      coord.load("whisper", lClosed)
      coord.unload(uClosed)
      tClosed.await(); lClosed.await(); uClosed.await()
      assertEquals(1, tClosed.calls.get()); assertNull(tClosed.heard.get()); assertNull(tClosed.error.get())
      assertEquals(1, lClosed.calls.get()); assertNull(lClosed.result.get()); assertNull(lClosed.error.get())
      assertEquals(1, uClosed.calls.get()); assertEquals(false, uClosed.value.get())
    } finally {
      releaseMicOpen.countDown()
      starter.join(2_000L)
      coord.close()
      worker.shutdown()
    }
  }

  // ─── 6. lowGpuPriority pure decision & sticky latching ───

  @Test fun vulkanEnvVarsAndStickyFlagRespectDefaultAndLowGpuPriority() {
    // Default false leaves GGML_VK_PRIORITY untouched (absent).
    val defaultVars = vulkanEnvVars("/cache/vk", lowGpuPriority = false)
    assertEquals(mapOf("GGML_VK_PIPELINE_CACHE_DIR" to "/cache/vk"), defaultVars)
    assertFalse("GGML_VK_PRIORITY" in defaultVars)

    // True sets GGML_VK_PRIORITY=low.
    val lowVars = vulkanEnvVars("/cache/vk", lowGpuPriority = true)
    assertEquals(mapOf("GGML_VK_PIPELINE_CACHE_DIR" to "/cache/vk", "GGML_VK_PRIORITY" to "low"), lowVars)

    // Null cache path with lowGpuPriority=true still sets priority only.
    assertEquals(mapOf("GGML_VK_PRIORITY" to "low"), vulkanEnvVars(null, lowGpuPriority = true))
    assertEquals(emptyMap<String, String>(), vulkanEnvVars(null, lowGpuPriority = false))

    // StickyFlag: stays false until requested true, then stays true forever.
    val flag = StickyFlag()
    assertFalse(flag.isSet)
    flag.request(false)
    assertFalse(flag.isSet)
    flag.request(true)
    assertTrue(flag.isSet)
    flag.request(false)
    assertTrue(flag.isSet)
  }
}
