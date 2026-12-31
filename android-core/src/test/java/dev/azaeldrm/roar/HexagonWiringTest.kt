package dev.azaeldrm.roar

import java.io.ByteArrayInputStream
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.nio.FloatBuffer
import java.nio.file.Files
import java.security.MessageDigest
import java.util.concurrent.Callable
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.zip.ZipEntry
import java.util.zip.ZipFile
import java.util.zip.ZipOutputStream
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class HexagonWiringTest {
  private fun sha256(bytes: ByteArray): String =
    ModelPin.hex(MessageDigest.getInstance("SHA-256").digest(bytes))

  private inner class MemoryDspSource(
    val files: MutableMap<String, ByteArray> = linkedMapOf(),
    val hashOverrides: MutableMap<String, String> = mutableMapOf(),
    var failAfterBytes: Int = -1,
    val openCount: AtomicInteger = AtomicInteger(0),
  ) : DspAssetSource {
    override fun hasSkel(name: String): Boolean = name in files
    override fun expectedSha256(name: String): String? = hashOverrides[name] ?: files[name]?.let { sha256(it) }
    override fun openSkel(name: String): InputStream? {
      val data = files[name] ?: return null
      openCount.incrementAndGet()
      if (failAfterBytes < 0) return ByteArrayInputStream(data)
      return object : InputStream() {
        private var pos = 0
        override fun read(): Int {
          if (pos >= failAfterBytes) throw IOException("simulated interrupted copy")
          return if (pos < data.size) data[pos++].toInt() and 0xff else -1
        }
        override fun read(b: ByteArray, off: Int, len: Int): Int {
          if (pos >= failAfterBytes) throw IOException("simulated interrupted copy")
          if (pos >= data.size) return -1
          val n = minOf(len, data.size - pos, failAfterBytes - pos)
          System.arraycopy(data, pos, b, off, n)
          pos += n
          return n
        }
      }
    }
  }

  private fun allSkels(tag: String): MutableMap<String, ByteArray> =
    DSP_SKEL_NAMES.associateWith { "$it-$tag".toByteArray() }.toMutableMap()

  private fun withTempDir(block: (File) -> Unit) {
    val dir = Files.createTempDirectory("roar-dsp-test-").toFile()
    try {
      block(dir)
    } finally {
      dir.deleteRecursively()
    }
  }

  // ─── DspAssets cheap check and extraction ───

  @Test fun isPackagedChecksAssetAndHashWithoutOpeningOrExtractingSkel() {
    val src = MemoryDspSource(allSkels("v1"))
    assertTrue(DspAssets.isPackaged(src))
    assertEquals(0, src.openCount.get())

    // Invalid hash on one skeleton still leaves the other two packaged.
    src.hashOverrides[DSP_SKEL_NAMES[0]] = "not-a-valid-sha256"
    assertTrue(DspAssets.isPackaged(src))
    assertEquals(0, src.openCount.get())

    // Invalid hashes on every skeleton reports false.
    DSP_SKEL_NAMES.forEach { src.hashOverrides[it] = "not-a-valid-sha256" }
    assertFalse(DspAssets.isPackaged(src))
    assertEquals(0, src.openCount.get())

    src.hashOverrides.clear()
    src.files.clear()
    assertFalse(DspAssets.isPackaged(src))
    assertEquals(0, src.openCount.get())
  }

  @Test fun extractsAllPackagedSkelsOnceAndReusesWithoutReopeningWhenUnchanged() = withTempDir { dir ->
    val payloads = allSkels("v1")
    val src = MemoryDspSource(payloads)

    val out1 = DspAssets.ensureExtracted(dir, "100:1000", src)
    assertEquals(dir, out1)
    for ((name, bytes) in payloads) {
      val f = File(dir, name)
      assertArrayEquals(bytes, f.readBytes())
      assertTrue(f.canRead())
    }
    assertEquals(DSP_SKEL_NAMES.size, src.openCount.get())

    // Second call with same version tag and matching hashes must not re-open any asset stream.
    val out2 = DspAssets.ensureExtracted(dir, "100:1000", src)
    assertEquals(dir, out2)
    assertEquals(DSP_SKEL_NAMES.size, src.openCount.get())
    assertTrue(dir.listFiles { _, name -> name.endsWith(".tmp") }.orEmpty().isEmpty())
  }

  @Test fun refreshesWhenAppVersionChangesOrContentOnDiskDiffers() = withTempDir { dir ->
    val v1 = allSkels("v1")
    val v2 = allSkels("v2-updated")
    val src = MemoryDspSource(v1.toMutableMap())

    assertEquals(dir, DspAssets.ensureExtracted(dir, "100:1000", src))
    assertEquals(DSP_SKEL_NAMES.size, src.openCount.get())

    // App update (new version tag and new bytes) refreshes all packaged skeletons.
    src.files.clear()
    src.files.putAll(v2)
    assertEquals(dir, DspAssets.ensureExtracted(dir, "101:2000", src))
    for ((name, bytes) in v2) {
      assertArrayEquals(bytes, File(dir, name).readBytes())
    }
    assertEquals(DSP_SKEL_NAMES.size * 2, src.openCount.get())

    // Corrupting one extracted file on disk triggers a refresh for only that corrupted file.
    val target = DSP_SKEL_NAMES[1]
    File(dir, target).writeBytes("corrupted".toByteArray())
    assertEquals(dir, DspAssets.ensureExtracted(dir, "101:2000", src))
    assertArrayEquals(v2[target], File(dir, target).readBytes())
    assertEquals(DSP_SKEL_NAMES.size * 2 + 1, src.openCount.get())
  }

  @Test fun survivesInterruptedCopyAndHashMismatchWithoutCorruptingExistingFile() = withTempDir { dir ->
    val good = allSkels("v1")
    val src = MemoryDspSource(good.toMutableMap())
    assertEquals(dir, DspAssets.ensureExtracted(dir, "1:1", src))

    val target = DSP_SKEL_NAMES[1]
    // Simulate a leftover stale .tmp file from an earlier crash.
    val staleTmp = File(dir, "$target.stale.tmp").apply { writeBytes("half".toByteArray()) }

    // Interrupted copy on update leaves existing good files untouched and removes partial tmp.
    val v2 = allSkels("v2-longer-payload")
    src.files.clear()
    src.files.putAll(v2)
    src.failAfterBytes = 5
    assertNull(DspAssets.ensureExtracted(dir, "2:2", src))
    assertFalse(staleTmp.exists())
    assertTrue(dir.listFiles { _, name -> name.endsWith(".tmp") }.orEmpty().isEmpty())
    for ((name, bytes) in good) {
      assertArrayEquals(bytes, File(dir, name).readBytes())
    }

    // Hash mismatch also fails cleanly without touching the good files.
    src.failAfterBytes = -1
    src.hashOverrides[target] = "0".repeat(64)
    assertNull(DspAssets.ensureExtracted(dir, "2:2", src))
    assertArrayEquals(good[target], File(dir, target).readBytes())

    // Once valid again, update completes cleanly.
    src.hashOverrides.clear()
    assertEquals(dir, DspAssets.ensureExtracted(dir, "2:2", src))
    for ((name, bytes) in v2) {
      assertArrayEquals(bytes, File(dir, name).readBytes())
    }
  }

  @Test fun concurrentCallersExtractOnceAndAllSucceed() = withTempDir { dir ->
    val payloads = DSP_SKEL_NAMES.associateWith { name ->
      ByteArray(64 * 1024) { ((it * 31) + name.hashCode()).toByte() }
    }.toMutableMap()
    val src = MemoryDspSource(payloads)
    val pool = Executors.newFixedThreadPool(8)
    val ready = CountDownLatch(8)
    val go = CountDownLatch(1)
    try {
      val futures = (1..8).map {
        pool.submit(Callable {
          ready.countDown()
          go.await()
          DspAssets.ensureExtracted(dir, "500:9999", src)
        })
      }
      ready.await()
      go.countDown()
      for (f in futures) {
        assertEquals(dir, f.get())
      }
      assertEquals(DSP_SKEL_NAMES.size, src.openCount.get())
      for ((name, bytes) in payloads) {
        assertArrayEquals(bytes, File(dir, name).readBytes())
      }
      assertTrue(dir.listFiles { _, name -> name.endsWith(".tmp") }.orEmpty().isEmpty())
    } finally {
      pool.shutdownNow()
    }
  }

  @Test fun absentAssetReturnsNullCleanly() = withTempDir { dir ->
    val absent = MemoryDspSource()
    assertNull(DspAssets.ensureExtracted(dir, "1:1", absent))
    for (name in DSP_SKEL_NAMES) {
      assertFalse(File(dir, name).exists())
    }
  }

  @Test fun parseSha256AcceptsBareHexAndSha256sumLinesAndRejectsMalformedOrMismatched() {
    val skel = "libroar_dsp_skel_v75.so"
    val hex = "a".repeat(64)
    val upper = "A".repeat(64)
    assertEquals(hex, DspAssets.parseSha256(hex, skel))
    assertEquals(hex, DspAssets.parseSha256("  $upper\n", skel))
    assertEquals(hex, DspAssets.parseSha256("$hex  $skel\n", skel))
    assertEquals(hex, DspAssets.parseSha256("$hex *$skel\n", skel))
    assertEquals(hex, DspAssets.parseSha256("$hex  assets/dsp/$skel\n", skel))

    assertNull(DspAssets.parseSha256(null, skel))
    assertNull(DspAssets.parseSha256("", skel))
    assertNull(DspAssets.parseSha256("not-a-sha256", skel))
    assertNull(DspAssets.parseSha256("$hex  libroar_dsp_skel_v73.so\n", skel))
    assertNull(DspAssets.parseSha256("$hex  $skel  extra\n", skel))
  }

  @Test fun loadsPackagedDspAssetsFromAarArchiveInBothBareAndSha256sumFormats() = withTempDir { dir ->
    val payloads = allSkels("packaged")
    for (useSha256sumFormat in listOf(false, true)) {
      val aarFile = File(dir, "test-$useSha256sumFormat.aar")
      ZipOutputStream(FileOutputStream(aarFile)).use { zos ->
        for ((name, bytes) in payloads) {
          zos.putNextEntry(ZipEntry("assets/$DSP_ASSET_DIR/$name"))
          zos.write(bytes)
          zos.closeEntry()

          val sidecar = if (useSha256sumFormat) "${sha256(bytes)}  $name\n" else "${sha256(bytes)}\n"
          zos.putNextEntry(ZipEntry("assets/$DSP_ASSET_DIR/$name.sha256"))
          zos.write(sidecar.toByteArray(Charsets.UTF_8))
          zos.closeEntry()
        }
      }

      ZipFile(aarFile).use { zip ->
        // Mirrors Roar.AndroidDspSource reading assets/dsp/<name> and assets/dsp/<name>.sha256.
        val source = object : DspAssetSource {
          override fun hasSkel(name: String): Boolean =
            zip.getEntry("assets/$DSP_ASSET_DIR/$name") != null
          override fun expectedSha256(name: String): String? =
            zip.getEntry("assets/$DSP_ASSET_DIR/$name.sha256")?.let { entry ->
              zip.getInputStream(entry).use { it.readBytes().toString(Charsets.UTF_8).trim() }
            }
          override fun openSkel(name: String): InputStream? =
            zip.getEntry("assets/$DSP_ASSET_DIR/$name")?.let { zip.getInputStream(it) }
        }

        assertTrue("expected isPackaged=true (sha256sum=$useSha256sumFormat)", DspAssets.isPackaged(source))
        val extractDir = File(dir, "extract-$useSha256sumFormat")
        assertEquals(extractDir, DspAssets.ensureExtracted(extractDir, "10:100", source))
        for ((name, bytes) in payloads) {
          assertArrayEquals(bytes, File(extractDir, name).readBytes())
        }
      }
    }
  }

  // ─── Session fallback and warm-up with Hexagon NPU ───

  private class FakeEngine(override val processor: String, var loads: Boolean = true) : SpeechLib {
    val events = mutableListOf<String>()
    val jobs = mutableListOf<Long>()
    val counts = mutableListOf<Int>()
    val allZeros = mutableListOf<Boolean>()
    val seenHints = mutableListOf<String?>()
    val seenLangs = mutableListOf<String?>()
    val abortedJobs = mutableListOf<Long>()
    var heard: ByteArray? = "ok-$processor".toByteArray()
    var detectedLang: String? = null
    var status = "backend_error"
    var onTranscribe: ((handle: Long, count: Int, job: Long) -> ByteArray?)? = null
    var onAbort: ((job: Long) -> Unit)? = null
    private var next = 0L

    override fun load(file: String, threads: Int): Long {
      events += "load"
      return if (loads) ++next else 0L
    }
    override fun outOfMemory() = false
    override fun free(handle: Long) { events += "free $handle" }
    override fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long): ByteArray? =
      transcribe(handle, pcm, count, hints, job, null)
    override fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long, language: String?): ByteArray? {
      events += "transcribe $handle"
      jobs += job
      counts += count
      var zero = true
      for (i in 0 until minOf(count, pcm.capacity())) {
        if (pcm.get(i) != 0f) { zero = false; break }
      }
      allZeros += zero
      seenHints += hints?.toString(Charsets.UTF_8)
      seenLangs += language
      val hook = onTranscribe
      return if (hook != null) hook(handle, count, job) else heard
    }
    override fun abort(job: Long) {
      events += "abort $job"
      abortedJobs += job
      onAbort?.invoke(job)
    }
    override fun lastStatus() = status
    override fun lastDetectedLanguage() = detectedLang
  }

  private fun routeEngines(hex: SpeechLib?, gpu: SpeechLib, cpu: SpeechLib): (ModelPin) -> List<SpeechLib> = { pin ->
    listOfNotNull(
      if (pin.npuDecoder != null) hex else null,
      if (pin.gpu == GpuBackend.VULKAN) gpu else null,
      cpu,
    )
  }

  @Test fun hexagonLoadFailureFallsBackCleanlyToGpuForEveryModelAndToCpuWithoutAGpuRoute() {
    val hex = FakeEngine("NPU", loads = false)
    val gpu = FakeEngine("GPU")
    val cpu = FakeEngine("CPU")
    val logs = mutableListOf<String>()
    val session = Session(routeEngines(hex, gpu, cpu), { 4 }) { logs += it }

    val whisperOut = session.transcribe(ModelPin.whisper, { File("whisper.gguf") }, directFloats(16), "hint", 1) { 1 }
    assertEquals("ok-GPU", whisperOut)
    assertEquals("GPU", session.processor)
    assertTrue(session.fellBack)
    assertEquals(listOf("load"), hex.events)
    assertEquals(listOf("load", "transcribe 1"), gpu.events)

    // Subsequent dictation keeps GPU fallback without thrashing broken NPU load.
    assertEquals("ok-GPU", session.transcribe(ModelPin.whisper, { File("whisper.gguf") }, directFloats(16), "hint", 2) { 2 })
    assertTrue(session.fellBack)
    assertEquals(listOf("load"), hex.events)

    for ((i, pin) in listOf(ModelPin.whisperSmall, ModelPin.nano, ModelPin.cohere2b).withIndex()) {
      assertEquals(pin.id, "ok-GPU", session.transcribe(pin, { File("${pin.id}.gguf") }, directFloats(16), null, 3L + i) { 3L + i })
      assertEquals("GPU", session.processor)
      assertTrue(session.fellBack)
    }
    assertEquals(emptyList<String>(), cpu.events)

    // A custom model with gpu = "none" goes straight to the CPU.
    val noGpu = ModelPin.nano.copy(id = "no-gpu", gpu = null)
    assertEquals("ok-CPU", session.transcribe(noGpu, { File("no-gpu.gguf") }, directFloats(16), null, 9) { 9 })
    assertEquals("CPU", session.processor)
    assertTrue(session.fellBack)
    assertEquals(listOf("load", "transcribe 1"), cpu.events)
    assertTrue(logs.any { it.contains("couldn't load") })
  }

  @Test fun hexagonTranscribeFailureRetriesSamePieceOnFallbackAndRetriesHexagonNextDictation() {
    val hex = FakeEngine("NPU", loads = true).apply { heard = null }
    val gpu = FakeEngine("GPU", loads = true)
    val cpu = FakeEngine("CPU", loads = true)
    val logs = mutableListOf<String>()
    val session = Session(routeEngines(hex, gpu, cpu), { 4 }) { logs += it }

    // First piece fails on Hexagon and falls back immediately to GPU so the user gets text.
    val r1 = session.transcribePiece(ModelPin.whisper, { File("whisper.gguf") }, directFloats(16), "h", null, 1, { 1 }, sameDictation = false)
    assertNotNull(r1)
    assertEquals("ok-GPU", r1!!.text)
    assertEquals("GPU", r1.processor)
    assertTrue(session.fellBack)
    assertEquals(listOf("load", "transcribe 1", "free 1"), hex.events)
    assertEquals(listOf("load", "transcribe 1"), gpu.events)

    // Subsequent piece in the same dictation (sameDictation = true) stays on GPU without retrying Hexagon.
    val r2 = session.transcribePiece(ModelPin.whisper, { File("whisper.gguf") }, directFloats(16), "h", null, 1, { 1 }, sameDictation = true)
    assertEquals("ok-GPU", r2!!.text)
    assertEquals(listOf("load", "transcribe 1", "free 1"), hex.events)
    assertEquals(listOf("load", "transcribe 1", "transcribe 1"), gpu.events)

    // Next dictation (sameDictation = false) tries Hexagon again and succeeds once Hexagon recovers.
    hex.heard = "ok-NPU".toByteArray()
    val r3 = session.transcribePiece(ModelPin.whisper, { File("whisper.gguf") }, directFloats(16), "h", null, 2, { 2 }, sameDictation = false)
    assertEquals("ok-NPU", r3!!.text)
    assertEquals("NPU", r3.processor)
    assertFalse(session.fellBack)
    assertEquals(listOf("load", "transcribe 1", "free 1", "load", "transcribe 2"), hex.events)
  }

  @Test fun cancelledTranscriptionOnNpuIsNotRetriedOnFallback() {
    val hex = FakeEngine("NPU", loads = true).apply { heard = null }
    val gpu = FakeEngine("GPU", loads = true)
    val cpu = FakeEngine("CPU", loads = true)
    val session = Session(routeEngines(hex, gpu, cpu), { 4 }) {}

    val out = session.transcribe(ModelPin.whisper, { File("whisper.gguf") }, directFloats(16), null, 1) {
      if ("transcribe 1" in hex.events) 0 else 1
    }
    assertNull(out)
    assertEquals(listOf("load", "transcribe 1"), hex.events)
    assertEquals(emptyList<String>(), gpu.events)
  }

  @Test fun whenBothHexagonAndFallbackFailTranscribeThrowsFailed() {
    val hex = FakeEngine("NPU", loads = true).apply { heard = null }
    val cpu = FakeEngine("CPU", loads = true).apply { heard = null }
    val session = Session({ listOf(hex, cpu) }, { 4 }) {}

    val err = assertThrows(EngineError::class.java) {
      session.transcribe(ModelPin.nano, { File("nano.gguf") }, directFloats(16), null, 1) { 1 }
    }
    assertEquals("failed", err.code)
    assertNull(session.loaded)
  }

  // ─── Post-load NPU warm-up tests ───

  @Test fun warmUpRunsOnceAfterNpuLoadWithSilentMinPadBufferAndOwnJobId() {
    val hex = FakeEngine("NPU")
    val gpu = FakeEngine("GPU")
    val cpu = FakeEngine("CPU")
    val logs = mutableListOf<String>()
    var clock = 100L
    val session = Session(routeEngines(hex, gpu, cpu), { 4 }) { logs += it }
    val file = { File("whisper.gguf") }

    session.ensure(ModelPin.whisper, file)
    assertTrue(session.warmUp(ModelPin.whisper, file, clockMs = { clock += 45; clock }))
    // Calling warmUp a second time on the same load is a no-op.
    assertFalse(session.warmUp(ModelPin.whisper, file, clockMs = { clock += 45; clock }))

    assertEquals(listOf("load", "transcribe 1"), hex.events)
    assertEquals(listOf(MIN_PAD_SAMPLES), hex.counts)
    assertEquals(listOf(true), hex.allZeros)
    assertEquals(listOf<String?>(null), hex.seenHints)
    assertEquals(listOf<String?>(null), hex.seenLangs)
    assertTrue(hex.jobs.single() != 0L && hex.jobs.single() < 0L)
    assertTrue(logs.any { it == "warm-up: model=whisper ms=45 status=ok" })
    assertTrue(logs.none { "ok-NPU" in it })
  }

  @Test fun warmUpRunsOnlyOnNpuOrVulkanRoutes() {
    val gpu = FakeEngine("GPU")
    val cpu = FakeEngine("CPU")
    val logs = mutableListOf<String>()
    val session = Session(routeEngines(hex = null, gpu = gpu, cpu = cpu), { 4 }) { logs += it }

    session.ensure(ModelPin.whisper, { File("whisper.gguf") })
    assertEquals("GPU", session.processor)
    assertFalse(session.warmUp(ModelPin.whisper, { File("whisper.gguf") }))
    assertEquals(listOf("load"), gpu.events)

    val noGpu = ModelPin.whisperSmall.copy(id = "no-gpu", gpu = null)
    session.ensure(noGpu, { File("small.gguf") })
    assertEquals("CPU", session.processor)
    assertFalse(session.warmUp(noGpu, { File("small.gguf") }))
    assertEquals(listOf("load"), cpu.events)
    assertTrue(logs.none { it.startsWith("warm-up:") })
  }

  @Test fun warmUpIsSkippedWhenRealWorkIsAlreadyWaitingAndRealWorkMarksHandleWarm() {
    val hex = FakeEngine("NPU")
    val gpu = FakeEngine("GPU")
    val cpu = FakeEngine("CPU")
    val logs = mutableListOf<String>()
    val session = Session(routeEngines(hex, gpu, cpu), { 4 }) { logs += it }
    val file = { File("cohere2b.gguf") }

    session.ensure(ModelPin.cohere2b, file)
    assertFalse(session.warmUp(ModelPin.cohere2b, file, workWaiting = { true }))
    assertEquals(listOf("load"), hex.events)
    assertTrue(logs.none { it.startsWith("warm-up:") })

    // Real work runs right away and warms the handle, so a later warmUp on the same load is a no-op.
    assertEquals("ok-NPU", session.transcribe(ModelPin.cohere2b, file, directFloats(16), "roar", 1) { 1 })
    assertFalse(session.warmUp(ModelPin.cohere2b, file, workWaiting = { false }))
    assertEquals(listOf("load", "transcribe 1"), hex.events)
  }

  @Test fun warmUpAbortedByRealWorkOrCancelDoesNotFallBackAndProtectsSingleSlotCanceller() {
    val hex = FakeEngine("NPU")
    val gpu = FakeEngine("GPU")
    val cpu = FakeEngine("CPU")
    val logs = mutableListOf<String>()
    val session = Session(routeEngines(hex, gpu, cpu), { 4 }) { logs += it }
    val file = { File("whisper.gguf") }

    val started = CountDownLatch(1)
    val release = CountDownLatch(1)
    val abandoned = AtomicLong(0L) // models roar_canceller's single abandoned job slot
    hex.onAbort = { job ->
      abandoned.set(job)
    }
    hex.onTranscribe = { _, _, job ->
      if (job < 0L) {
        started.countDown()
        assertTrue(release.await(5, TimeUnit.SECONDS))
        if (abandoned.get() == job) null else "unexpected".toByteArray()
      } else {
        "real-speech".toByteArray()
      }
    }

    session.ensure(ModelPin.whisper, file)
    val worker = Executors.newSingleThreadExecutor()
    try {
      val warmFuture = worker.submit(Callable { session.warmUp(ModelPin.whisper, file) })
      assertTrue(started.await(5, TimeUnit.SECONDS))

      // Real work aborts the running warm-up; a concurrent Engine.cancel(realJob) must NOT overwrite warmUpJob in the canceller.
      session.abortWarmUp()
      session.abort(42L)
      release.countDown()

      assertFalse(warmFuture.get(5, TimeUnit.SECONDS))
    } finally {
      worker.shutdownNow()
    }

    val warmJob = hex.jobs.single()
    assertTrue(warmJob < 0L)
    // Both abort calls targeted warmJob, never overwriting abandoned with 42L.
    assertEquals(warmJob, abandoned.get())
    assertTrue(hex.abortedJobs.all { it == warmJob })
    assertEquals("NPU", session.processor)
    assertEquals(ModelPin.whisper, session.loaded)
    assertEquals(emptyList<String>(), gpu.events)
    assertTrue(logs.any { it.startsWith("warm-up: model=whisper ") && it.endsWith(" status=aborted") })

    // Once warm-up has ended, abortWarmUp() is a no-op and never overwrites a real job's cancellation.
    session.abort(99L)
    assertEquals(99L, abandoned.get())
    session.abortWarmUp()
    assertEquals(99L, abandoned.get())

    // Real work runs cleanly on the same NPU handle without falling back.
    assertEquals("real-speech", session.transcribe(ModelPin.whisper, file, directFloats(16), null, 1) { 1 })
    assertFalse(session.fellBack)
    assertEquals("NPU", session.processor)
  }

  @Test fun warmUpFailureCountsAsNpuLoadFailureAndFallsBackBeforeRealAudio() {
    val hex = FakeEngine("NPU").apply { heard = null; status = "htp_failed" }
    val gpu = FakeEngine("GPU")
    val cpu = FakeEngine("CPU")
    val logs = mutableListOf<String>()
    val session = Session(routeEngines(hex, gpu, cpu), { 4 }) { logs += it }
    val file = { File("whisper.gguf") }

    session.ensure(ModelPin.whisper, file)
    assertEquals("NPU", session.processor)
    assertFalse(session.warmUp(ModelPin.whisper, file))

    // Warm-up freed the broken NPU handle and loaded GPU fallback, without touching fellBack yet.
    assertEquals("GPU", session.processor)
    assertEquals(ModelPin.whisper, session.loaded)
    assertFalse(session.fellBack)
    assertEquals(listOf("load", "transcribe 1", "free 1"), hex.events)
    assertEquals(listOf("load"), gpu.events)
    assertTrue(logs.any { it.startsWith("warm-up: model=whisper ") && it.endsWith(" status=htp_failed") })

    // User's first real clip runs straight on GPU fallback without retrying NPU, and reports fellBack = true.
    assertEquals("ok-GPU", session.transcribe(ModelPin.whisper, file, directFloats(16), "hint", 1) { 1 })
    assertTrue(session.fellBack)
    assertEquals(listOf("load", "transcribe 1", "free 1"), hex.events)
    assertEquals(listOf("load", "transcribe 1"), gpu.events)
  }

  @Test fun warmUpRunsAgainAfterFreeOrModelSwitch() {
    val hex = FakeEngine("NPU")
    val gpu = FakeEngine("GPU")
    val cpu = FakeEngine("CPU")
    val session = Session(routeEngines(hex, gpu, cpu), { 4 }) {}
    val whisperFile = { File("whisper.gguf") }
    val nanoFile = { File("nano.gguf") }

    session.ensure(ModelPin.whisper, whisperFile)
    assertTrue(session.warmUp(ModelPin.whisper, whisperFile))
    assertFalse(session.warmUp(ModelPin.whisper, whisperFile))

    // Unload / free resets warm-up state, so reloading warms again.
    session.free()
    session.ensure(ModelPin.whisper, whisperFile)
    assertTrue(session.warmUp(ModelPin.whisper, whisperFile))

    // Switching models frees the previous handle and warms the newly loaded model.
    session.ensure(ModelPin.nano, nanoFile)
    assertTrue(session.warmUp(ModelPin.nano, nanoFile))
    assertEquals(3, hex.events.count { it.startsWith("transcribe ") })
    assertEquals(3, hex.jobs.distinct().size)
  }

  @Test fun warmUpHasNoEffectOnFellBackLanguageOrTranscriptResults() {
    val hex = FakeEngine("NPU")
    val gpu = FakeEngine("GPU")
    val cpu = FakeEngine("CPU")
    val logs = mutableListOf<String>()
    val session = Session(routeEngines(hex, gpu, cpu), { 4 }) { logs += it }
    val file = { File("whisper.gguf") }

    hex.onTranscribe = { _, _, job ->
      if (job < 0L) {
        hex.detectedLang = "fr"
        "secret hallucinated warmup text".toByteArray()
      } else {
        hex.detectedLang = "en"
        "Real dictation.".toByteArray()
      }
    }

    session.ensure(ModelPin.whisper, file)
    assertTrue(session.warmUp(ModelPin.whisper, file))
    assertFalse(session.fellBack)
    assertTrue(logs.none { "secret" in it || "hallucinated" in it || "warmup" in it })

    val runner = StreamRunner(session, ModelPin.whisper, file, "roar", job = 1, current = { 1 }, clockMs = { 10L }, log = { logs += it })
    assertTrue(runner.processPiece(AudioPiece(0, 0, RATE * 12, directFloats(RATE * 2), false, CutReason.PAUSE)))
    val summary = runner.finish(AudioPiece(1, RATE * 12, RATE * 18, directFloats(RATE * 2), false, CutReason.STOP), 18_000L, "roar", { 50L }, 0L)!!

    assertEquals("Real dictation. Real dictation.", summary.text)
    assertFalse(summary.fellBack)
    // Piece 0 ran with null language (never warm-up's "fr") and locked "en" for piece 1.
    assertEquals(listOf(null, null, "en"), hex.seenLangs)
    assertTrue(logs.none { "secret" in it || "Real dictation" in it })
  }

  // ─── Transient NPU-busy overlap recovery tests ───

  private class TaggedFakeEngine(
    override val processor: String,
    override val routeName: String,
    override val usesVulkan: Boolean,
    var loads: Boolean = true,
  ) : SpeechLib {
    val events = mutableListOf<String>()
    var heard: ByteArray? = "ok-$routeName".toByteArray()
    var status = "ok"
    private var next = 0L

    override fun load(file: String, threads: Int): Long {
      events += "load"
      return if (loads) ++next else 0L
    }
    override fun outOfMemory() = false
    override fun free(handle: Long) { events += "free $handle" }
    override fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long): ByteArray? =
      transcribe(handle, pcm, count, hints, job, null)
    override fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long, language: String?): ByteArray? {
      events += "transcribe $handle"
      return heard
    }
    override fun abort(job: Long) { events += "abort $job" }
    override fun lastStatus() = status
  }

  @Test fun npuBusyOverlapOnNpuVulkanFallsBackToCpuWithoutDisablingVulkanAndReturnsToNpuNextJob() = withTempDir { dir ->
    val guard = VulkanCrashGuard(File(dir, "vk-guard"), "tag-1")
    val hexVk = TaggedFakeEngine("NPU", "NPU+Vulkan", usesVulkan = true)
    val hexCpu = TaggedFakeEngine("NPU", "NPU+CPU", usesVulkan = false)
    val cpu = TaggedFakeEngine("CPU", "CPU", usesVulkan = false)
    val session = Session(
      engines = { listOf(hexVk, hexCpu, cpu) },
      threads = { 4 },
      log = {},
      vulkanGuard = { guard },
    )
    val file = { File("whisper-small.gguf") }

    // 1. Prime succeeds on NPU+Vulkan.
    val r1 = session.transcribePiece(ModelPin.whisperSmall, file, directFloats(16), null, null, 1, { 1 }, sameDictation = false)!!
    assertEquals("NPU+Vulkan", r1.route)
    assertEquals("NPU", r1.processor)
    assertFalse(session.fellBack)

    // 2. Overlap while peer NPU runtime holds VTCM: NPU+Vulkan transcribe fails with "npu_busy".
    // Session must NOT disable Vulkan, must NOT record a crash-guard strike, and must skip redundant NPU+CPU load.
    hexVk.heard = null
    hexVk.status = "npu_busy"
    hexCpu.loads = false
    hexCpu.status = "npu_busy"
    val r2 = session.transcribePiece(ModelPin.whisperSmall, file, directFloats(16), null, null, 2, { 2 }, sameDictation = false)!!
    assertEquals("CPU", r2.route)
    assertEquals("CPU", r2.processor)
    assertEquals("transcribe", r2.fallbackReason)
    assertTrue(session.fellBack)
    assertFalse(session.vulkanDisabled)
    assertFalse(guard.isDisabled())
    assertEquals(emptyList<String>(), hexCpu.events)

    // Remaining pieces of the same dictation stay on CPU without thrashing busy NPU.
    val r2b = session.transcribePiece(ModelPin.whisperSmall, file, directFloats(16), null, null, 2, { 2 }, sameDictation = true)!!
    assertEquals("CPU", r2b.route)
    assertEquals(1, hexVk.events.count { it == "load" })

    // 3. Peer releases NPU: the NEXT dictation automatically returns to NPU+Vulkan!
    hexVk.heard = "ok-NPU+Vulkan".toByteArray()
    hexVk.status = "ok"
    val r3 = session.transcribePiece(ModelPin.whisperSmall, file, directFloats(16), null, null, 3, { 3 }, sameDictation = false)!!
    assertEquals("NPU+Vulkan", r3.route)
    assertEquals("NPU", r3.processor)
    assertNull(r3.fallbackReason)
    assertFalse(session.fellBack)
    assertFalse(session.vulkanDisabled)
  }

  @Test fun npuBusyDuringLoadOrWarmUpFallsBackTransientlyAndReturnsToNpuNextDictation() = withTempDir { dir ->
    val guard = VulkanCrashGuard(File(dir, "vk-guard"), "tag-1")
    val hexVk = TaggedFakeEngine("NPU", "NPU+Vulkan", usesVulkan = true, loads = false).apply { status = "npu_busy" }
    val hexCpu = TaggedFakeEngine("NPU", "NPU+CPU", usesVulkan = false, loads = false).apply { status = "npu_busy" }
    val cpu = TaggedFakeEngine("CPU", "CPU", usesVulkan = false)
    val session = Session(
      engines = { listOf(hexVk, hexCpu, cpu) },
      threads = { 4 },
      log = {},
      vulkanGuard = { guard },
    )
    val file = { File("whisper-small.gguf") }

    // 1. Cold load while peer holds NPU -> transient CPU fallback (fallbackReason="load", vulkanDisabled=false).
    val r1 = session.transcribePiece(ModelPin.whisperSmall, file, directFloats(16), null, null, 1, { 1 }, sameDictation = false)!!
    assertEquals("CPU", r1.route)
    assertEquals("load", r1.fallbackReason)
    assertTrue(session.fellBack)
    assertFalse(session.vulkanDisabled)
    assertFalse(guard.isDisabled())
    assertEquals(emptyList<String>(), hexCpu.events)

    // 2. Peer finishes -> next dictation returns to NPU+Vulkan.
    hexVk.loads = true
    hexVk.status = "ok"
    val r2 = session.transcribePiece(ModelPin.whisperSmall, file, directFloats(16), null, null, 2, { 2 }, sameDictation = false)!!
    assertEquals("NPU+Vulkan", r2.route)
    assertNull(r2.fallbackReason)
    assertFalse(session.fellBack)

    // 3. Warm-up hitting npu_busy also stays transient and returns to NPU+Vulkan on the next dictation.
    session.free()
    hexVk.heard = null
    hexVk.status = "npu_busy"
    session.ensure(ModelPin.whisperSmall, file)
    assertFalse(session.warmUp(ModelPin.whisperSmall, file))
    assertEquals("CPU", session.routeName)
    assertEquals("load", session.currentFallbackReason)
    assertFalse(session.vulkanDisabled)
    assertFalse(guard.isDisabled())

    hexVk.heard = "ok-NPU+Vulkan".toByteArray()
    hexVk.status = "ok"
    val r3 = session.transcribePiece(ModelPin.whisperSmall, file, directFloats(16), null, null, 3, { 3 }, sameDictation = false)!!
    assertEquals("NPU+Vulkan", r3.route)
    assertNull(r3.fallbackReason)
    assertFalse(session.fellBack)
  }
}
