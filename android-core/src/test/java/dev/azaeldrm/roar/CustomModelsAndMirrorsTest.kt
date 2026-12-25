package dev.azaeldrm.roar

import java.io.ByteArrayInputStream
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.net.URL
import java.nio.FloatBuffer
import java.nio.file.Files
import java.security.MessageDigest
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class CustomModelsAndMirrorsTest {
  private fun sha256Hex(bytes: ByteArray): String =
    ModelPin.hex(MessageDigest.getInstance("SHA-256").digest(bytes))

  private fun ggufBytes(size: Int = 64, fill: Byte = 0x2A): ByteArray {
    require(size >= 4)
    return ByteArray(size) { fill }.apply {
      this[0] = 'G'.code.toByte()
      this[1] = 'G'.code.toByte()
      this[2] = 'U'.code.toByte()
      this[3] = 'F'.code.toByte()
    }
  }

  private fun withTempDir(block: (File) -> Unit) {
    val dir = Files.createTempDirectory("roar-custom-test-").toFile()
    try { block(dir) } finally { dir.deleteRecursively() }
  }

  private class FakeDownloadHost(
    private val dir: File,
    var usableSpaceBytes: Long = 100_000_000L,
    var unmeteredValue: Boolean? = true,
    var onOpen: (URL, Long) -> TransferConnection,
  ) : DownloadHost {
    val openedUrls = CopyOnWriteArrayList<Pair<String, Long>>()
    var mobileChosen = false

    override fun dir(): File = dir
    override fun usableSpace(): Long = usableSpaceBytes
    override fun mobileDataChosen(): Boolean = mobileChosen
    override fun setMobileDataChosen(chosen: Boolean) { mobileChosen = chosen }
    override fun clearMobileDataChosen() { mobileChosen = false }
    override fun allowMobileData(): Boolean = false
    override fun unmetered(): Boolean? = unmeteredValue
    override fun watchNetwork(onUnmetered: () -> Unit): (() -> Unit)? = null
    override fun watchForeground(onStarted: () -> Unit, onStopped: () -> Unit): (() -> Unit)? = null
    override fun openHop(url: URL, from: Long): TransferConnection {
      openedUrls += url.toString() to from
      return onOpen(url, from)
    }
  }

  private fun conn(
    code: Int,
    body: ByteArray = ByteArray(0),
    headers: Map<String, String> = emptyMap(),
  ): TransferConnection = object : TransferConnection {
    override val responseCode = code
    override fun header(name: String): String? = headers.entries.firstOrNull { it.key.equals(name, ignoreCase = true) }?.value
    override fun inputStream(): InputStream = ByteArrayInputStream(body)
    override fun disconnect() {}
  }

  // ─── 1. GGUF checks ───

  @Test fun ggufValidationRejectsMissingDirectorySmallAndBadMagicAndAcceptsValidGguf() = withTempDir { dir ->
    assertEquals("badModel", assertThrows(CoordinatorError::class.java) {
      ModelValidation.validateGgufFile(File(dir, "missing.gguf"))
    }.code)

    assertEquals("badModel", assertThrows(CoordinatorError::class.java) {
      ModelValidation.validateGgufFile(dir)
    }.code)

    val empty = File(dir, "empty.gguf").apply { writeBytes(ByteArray(0)) }
    assertEquals("badModel", assertThrows(CoordinatorError::class.java) {
      ModelValidation.validateGgufFile(empty)
    }.code)

    // Exactly 24 bytes is rejected ("longer than 24 bytes").
    val exactly24 = File(dir, "len24.gguf").apply { writeBytes(ggufBytes(24)) }
    assertEquals("badModel", assertThrows(CoordinatorError::class.java) {
      ModelValidation.validateGgufFile(exactly24)
    }.code)

    // 25 bytes with GGUF magic passes.
    val valid25 = File(dir, "len25.gguf").apply { writeBytes(ggufBytes(25)) }
    ModelValidation.validateGgufFile(valid25)

    // Wrong magic fails.
    val badMagic = File(dir, "bad.gguf").apply { writeBytes("NOTG".toByteArray() + ByteArray(40)) }
    assertEquals("badModel", assertThrows(CoordinatorError::class.java) {
      ModelValidation.validateGgufFile(badMagic)
    }.code)
  }

  // ─── 2. ID collisions, validation, map parsing, and idempotent registration ───

  @Test fun rejectsCatalogIdCollisionsBadIdsBadOptionsAndBadUrls() = withTempDir { dir ->
    val validFile = File(dir, "ok.gguf").apply { writeBytes(ggufBytes(64)) }
    val hash = sha256Hex(validFile.readBytes())
    val registry = ModelRegistry({ pin -> DownloadStoreAdapter(ModelDownload(pin, FakeDownloadHost(dir) { _, _ -> conn(404) })) })

    // Catalog ID collisions -> duplicateModel
    for (catId in Catalog.models) {
      assertEquals("duplicateModel", assertThrows(CoordinatorError::class.java) {
        registry.register(CustomModel(catId, "whisper", path = validFile.path))
      }.code)
    }

    // Invalid IDs -> badModel
    for (badId in listOf("", "1startsWithDigit", "-dash", "has space", "a/b", "a" + "b".repeat(64))) {
      assertEquals("badModel", assertThrows(CoordinatorError::class.java) {
        registry.register(CustomModel(badId, "whisper", path = validFile.path))
      }.code)
    }

    // Valid max-length 64-char ID with dots, underscores, hyphens -> succeeds
    val longId = "A" + "b0._-".repeat(12) + "xyz" // 64 chars
    assertEquals(64, longId.length)
    val snap = registry.register(CustomModel(longId, "whisper", path = validFile.path))
    assertEquals("ready", snap.status)
    assertEquals(64L, snap.size)
    assertEquals(listOf(longId), registry.registeredIds())

    // Bad family / gpu / neither path nor url / both path and url / missing url sha256 / bad sha256 / non-positive size
    assertEquals("badModel", assertThrows(CoordinatorError::class.java) {
      registry.register(CustomModel("m1", "moonshine", path = validFile.path))
    }.code)
    assertEquals("badModel", assertThrows(CoordinatorError::class.java) {
      registry.register(CustomModel("m2", "whisper", path = validFile.path, gpu = "metal"))
    }.code)
    assertEquals("badModel", assertThrows(CoordinatorError::class.java) {
      registry.register(CustomModel("m3", "whisper"))
    }.code)
    assertEquals("badModel", assertThrows(CoordinatorError::class.java) {
      registry.register(CustomModel("m4", "whisper", path = validFile.path, url = "https://example.com/m.gguf", sha256 = hash))
    }.code)
    assertEquals("badModel", assertThrows(CoordinatorError::class.java) {
      registry.register(CustomModel("m5", "whisper", url = "https://example.com/m.gguf", sha256 = null))
    }.code)
    assertEquals("badModel", assertThrows(CoordinatorError::class.java) {
      registry.register(CustomModel("m6", "whisper", url = "https://example.com/m.gguf", sha256 = "short"))
    }.code)
    assertEquals("badModel", assertThrows(CoordinatorError::class.java) {
      registry.register(CustomModel("m7", "whisper", url = "https://example.com/m.gguf", sha256 = hash, size = 0L))
    }.code)

    // Bad URLs -> badUrl
    for (badUrl in listOf(
      "http://example.com/m.gguf",
      "https://example.com:8443/m.gguf",
      "https://user:pass@example.com/m.gguf",
      "https://user@example.com/m.gguf",
      "file:///tmp/m.gguf",
      "not a url",
    )) {
      assertEquals("badUrl", assertThrows(CoordinatorError::class.java) {
        registry.register(CustomModel("m-url", "whisper", url = badUrl, sha256 = hash))
      }.code)
    }

    // Java builder defaults
    val builtWhisper = CustomModel.builder("jw", "whisper").path(validFile.path).build()
    assertEquals("jw", builtWhisper.name)
    assertTrue(builtWhisper.hints)
    assertFalse(builtWhisper.strict)
    assertTrue(builtWhisper.npu)
    assertEquals("vulkan", builtWhisper.gpu)

    val builtCohere = CustomModel.builder("jc", "cohere").path(validFile.path).build()
    assertTrue(builtCohere.strict)
    assertTrue(builtCohere.hints)

    val builtParakeet = CustomModel.builder("jp", "parakeet").path(validFile.path).build()
    assertFalse(builtParakeet.strict)
    assertTrue(builtParakeet.hints)
    assertEquals("parakeet", ModelValidation.toPin(builtParakeet).family)

    // Map parser defaults & Double size from JS bridges
    val parsed = ModelValidation.fromMap(mapOf(
      "id" to "js-m",
      "family" to "cohere",
      "url" to "https://example.com/c.gguf",
      "sha256" to hash,
      "size" to 123456.0,
    ))
    assertEquals(123456L, parsed.size)
    assertTrue(parsed.strict)
    assertTrue(parsed.hints)
    assertTrue(parsed.npu)
    assertEquals("vulkan", parsed.gpu)
    assertEquals("js-m", parsed.name)

    // Non-integer Double size rejected
    assertEquals("badModel", assertThrows(CoordinatorError::class.java) {
      ModelValidation.fromMap(mapOf("id" to "bad-sz", "family" to "whisper", "url" to "https://example.com/a.gguf", "sha256" to hash, "size" to 12.5))
    }.code)
    registry.close()
  }

  @Test fun idempotentRegistrationIsNoOpAndDifferentSettingsThrowsDuplicateModel() = withTempDir { dir ->
    val f1 = File(dir, "a.gguf").apply { writeBytes(ggufBytes(64)) }
    val hash = sha256Hex(f1.readBytes())
    val registry = ModelRegistry({ pin -> DownloadStoreAdapter(ModelDownload(pin, FakeDownloadHost(dir) { _, _ -> conn(404) })) })

    val m1 = CustomModel("my-custom", "whisper", path = f1.path, sha256 = hash.lowercase())
    val s1 = registry.register(m1)
    assertEquals("ready", s1.status)

    // Identical settings (even with uppercase sha256) -> no-op returning current state
    val s2 = registry.register(m1.copy(sha256 = hash.uppercase()))
    assertEquals(s1, s2)
    assertEquals(listOf("my-custom"), registry.registeredIds())

    // Different settings with same ID -> duplicateModel
    assertEquals("duplicateModel", assertThrows(CoordinatorError::class.java) {
      registry.register(m1.copy(npu = false))
    }.code)
    registry.close()
  }

  // ─── 3. Path model behavior: state, background-only SHA-256, deleteModel error, unregister never deletes caller's file ───

  @Test fun pathModelVerifiesHashOnlyInBackgroundRejectsDeleteAndNeverDeletesCallerFileOnUnregister() = withTempDir { dir ->
    val payload = ggufBytes(128, fill = 0x55)
    val callerFile = File(dir, "caller-owned.gguf").apply { writeBytes(payload) }
    val goodHash = sha256Hex(payload)
    val badHash = "0".repeat(64)

    val registry = ModelRegistry({ pin -> DownloadStoreAdapter(ModelDownload(pin, FakeDownloadHost(dir) { _, _ -> conn(404) })) })

    // Register with WRONG sha256: registerModel must NOT hash on the calling/main thread, so it succeeds immediately!
    val snapBad = registry.register(CustomModel("bad-hash", "whisper", path = callerFile.path, sha256 = badHash))
    assertEquals("ready", snapBad.status)
    assertEquals(128L, snapBad.bytes)
    assertEquals(128L, snapBad.size)
    // requireReadyForStart also does not hash on caller thread.
    val badPin = registry.requireReadyForStart("bad-hash")
    // Background worker verification catches the hash mismatch with EngineError("badModel") without deleting the file!
    val err = assertThrows(EngineError::class.java) { registry.fileProvider(badPin).invoke() }
    assertEquals("badModel", err.code)
    assertTrue("Caller's file must NEVER be deleted on hash mismatch", callerFile.isFile)

    // deleteModel / downloadModel / setModelMirror reject with badModel on path models.
    assertEquals("badModel", assertThrows(CoordinatorError::class.java) { registry.requireDeletablePin("bad-hash") }.code)
    assertEquals("badModel", assertThrows(CoordinatorError::class.java) { registry.downloadModel("bad-hash") }.code)
    assertEquals("badModel", assertThrows(CoordinatorError::class.java) { registry.setMirror("bad-hash", "https://example.com/m.gguf") }.code)

    // Unregistering NEVER deletes caller's file.
    registry.unregister("bad-hash") { _, afterUnload -> afterUnload() }
    assertTrue("unregisterModel must NEVER delete caller's path file", callerFile.isFile)
    assertTrue(registry.registeredIds().isEmpty())

    // Register with GOOD sha256: background verify returns file; disappearing file -> modelState reports absent!
    registry.register(CustomModel("good-local", "cohere", path = callerFile.path, sha256 = goodHash))
    val goodPin = registry.resolvePin("good-local")!!
    assertEquals(callerFile, registry.fileProvider(goodPin).invoke())
    assertEquals(callerFile, registry.fileProvider(goodPin).invoke()) // cached second call

    assertTrue(callerFile.delete())
    val afterGone = registry.modelState("good-local")
    assertEquals("absent", afterGone.status)
    assertEquals(0L, afterGone.bytes)
    assertEquals(0L, afterGone.size)
    assertEquals("noModel", assertThrows(CoordinatorError::class.java) { registry.requireReadyForStart("good-local") }.code)
    registry.close()
  }

  // ─── 4. Mirrors: HTTPS only, redirects, pinned hash/size for built-ins, mid-download mirror switch with resume ───

  @Test fun mirrorsEnforceHttpsOnlySafeRedirectsPinnedHashForBuiltinsAndResumePartialOnNextAttempt() = withTempDir { dir ->
    val payload = ggufBytes(64, fill = 0x33)
    val hash = sha256Hex(payload)
    val builtinPin = ModelPin(
      id = "whisper",
      gpu = GpuBackend.VULKAN,
      prompt = true,
      strict = false,
      name = "whisper-test",
      size = payload.size.toLong(),
      sha256 = hash,
      url = "https://huggingface.co/org/repo/resolve/abc/whisper.gguf",
      npuDecoder = NpuDecoder.VULKAN,
      isCustom = false,
    )

    // Part A: Built-in default URL rejects redirect to non-HuggingFace host.
    val doneA = CountDownLatch(1)
    val hostA = FakeDownloadHost(dir) { url, _ ->
      if (url.host == "huggingface.co") conn(302, headers = mapOf("Location" to "https://other.example.com/file.gguf"))
      else conn(200, payload)
    }
    val dlA = ModelDownload(builtinPin, hostA) { n, b -> Thread({ try { b() } finally { doneA.countDown() } }, n).start() }
    dlA.download()
    assertTrue(doneA.await(5, TimeUnit.SECONDS))
    assertEquals(DownloadState.Failed(DownloadProblem.Server), dlA.state)
    dlA.close()

    // Part B: Mirror follows HTTPS redirects across arbitrary hosts and still enforces built-in pinned size & SHA-256.
    // Also rejects HTTP downgrade on a redirect hop.
    val doneDowngrade = CountDownLatch(1)
    val hostDowngrade = FakeDownloadHost(dir) { url, _ ->
      if (url.host == "mirror.example.com") conn(302, headers = mapOf("Location" to "http://cdn.example.net/file.gguf"))
      else conn(200, payload)
    }
    val dlDown = ModelDownload(builtinPin, hostDowngrade) { n, b -> Thread({ try { b() } finally { doneDowngrade.countDown() } }, n).start() }
    dlDown.setMirror("https://mirror.example.com/whisper.gguf")
    dlDown.download()
    assertTrue(doneDowngrade.await(5, TimeUnit.SECONDS))
    assertEquals(DownloadState.Failed(DownloadProblem.Server), dlDown.state)
    dlDown.close()

    // Part C: setModelMirror during an active download applies from the next attempt, resuming .part from the mirror!
    val firstChunkFlushed = CountDownLatch(1)
    val failFirst = CountDownLatch(1)
    val attempt1Done = CountDownLatch(1)
    val attempt2Done = CountDownLatch(1)
    val attemptCounter = AtomicInteger(0)

    val hostC = FakeDownloadHost(dir) { url, from ->
      when (url.host) {
        "huggingface.co" -> object : TransferConnection {
          override val responseCode = 200
          override fun header(name: String): String? = null
          override fun disconnect() {}
          override fun inputStream(): InputStream = object : InputStream() {
            var step = 0
            override fun read(): Int = throw UnsupportedOperationException()
            override fun read(b: ByteArray, off: Int, len: Int): Int = when (step++) {
              0 -> { System.arraycopy(payload, 0, b, off, 24); 24 }
              else -> {
                firstChunkFlushed.countDown()
                failFirst.await(5, TimeUnit.SECONDS)
                throw IOException("dropped connection")
              }
            }
          }
        }
        "mirror.example.com" -> conn(302, headers = mapOf("Location" to "https://cdn2.example.org/blob.gguf"))
        "cdn2.example.org" -> {
          assertEquals(24L, from)
          conn(206, payload.copyOfRange(24, payload.size), mapOf("Content-Range" to "bytes 24-${payload.size - 1}/${payload.size}"))
        }
        else -> error("Unexpected host: ${url.host}")
      }
    }
    val dlC = ModelDownload(builtinPin, hostC) { n, b ->
      val idx = attemptCounter.incrementAndGet()
      Thread({
        try { b() } finally { if (idx == 1) attempt1Done.countDown() else attempt2Done.countDown() }
      }, n).start()
    }
    dlC.download()
    assertTrue(firstChunkFlushed.await(5, TimeUnit.SECONDS))
    val partFile = File(dir, builtinPin.partName)
    val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(2)
    while (partFile.length() < 24L && System.nanoTime() < deadline) Thread.sleep(5)

    // Switch mirror mid-download, then fail attempt 1.
    dlC.setMirror("https://mirror.example.com/whisper.gguf")
    failFirst.countDown()
    assertTrue(attempt1Done.await(5, TimeUnit.SECONDS))
    assertEquals(DownloadState.Failed(DownloadProblem.Connection), dlC.state)

    // Next attempt resumes byte 24 from the mirror (following HTTPS redirect to cdn2.example.org) and verifies pinned hash!
    dlC.download()
    assertTrue(attempt2Done.await(5, TimeUnit.SECONDS))
    assertEquals(DownloadState.Ready, dlC.state)
    assertArrayEquals(payload, dlC.installed()!!.readBytes())
    assertTrue(hostC.openedUrls.any { it.first == "https://mirror.example.com/whisper.gguf" && it.second == 24L })
    assertTrue(hostC.openedUrls.any { it.first == "https://cdn2.example.org/blob.gguf" && it.second == 24L })
    dlC.close()

    // Part D: Built-in sha256 validation in ModelRegistry rejects mismatched sha256 and bad mirror URLs.
    val reg = ModelRegistry({ pin -> DownloadStoreAdapter(ModelDownload(pin, FakeDownloadHost(dir) { _, _ -> conn(404) })) })
    assertEquals("badUrl", assertThrows(CoordinatorError::class.java) {
      reg.setMirror("whisper", "http://mirror.example.com/w.gguf")
    }.code)
    assertEquals("badUrl", assertThrows(CoordinatorError::class.java) {
      reg.setMirror("whisper", "https://mirror.example.com:8443/w.gguf")
    }.code)
    assertEquals("badUrl", assertThrows(CoordinatorError::class.java) {
      reg.setMirror("whisper", "https://user@mirror.example.com/w.gguf")
    }.code)
    assertEquals("badModel", assertThrows(CoordinatorError::class.java) {
      reg.downloadModel("whisper", mobileData = false, url = "https://mirror.example.com/w.gguf", sha256 = "0".repeat(64))
    }.code)
    // Clearing mirror with null succeeds.
    reg.setMirror("whisper", "https://mirror.example.com/w.gguf")
    reg.setMirror("whisper", null)
    reg.close()
  }

  // ─── 5. Unknown-size downloads: learn size from Content-Length / Content-Range, space check, progress, resume, SHA-256 ───

  @Test fun unknownSizeDownloadLearnsSizeChecksSpaceReportsProgressResumesAndVerifiesSha256() = withTempDir { dir ->
    val payload = ggufBytes(200, fill = 0x77)
    val hash = sha256Hex(payload)
    val pin = ModelValidation.toPin(CustomModel("remote-u", "whisper", url = "https://cdn.example.com/m.gguf", sha256 = hash))
    assertEquals(0L, pin.size)

    // 1. Free-space check trips AFTER learning Content-Length when space is insufficient!
    val doneSpace = CountDownLatch(1)
    val hostSpace = FakeDownloadHost(dir, usableSpaceBytes = 8_000_050L) { _, _ ->
      conn(200, payload, mapOf("Content-Length" to payload.size.toString()))
    }
    val dlSpace = ModelDownload(pin, hostSpace) { n, b -> Thread({ try { b() } finally { doneSpace.countDown() } }, n).start() }
    dlSpace.download()
    assertTrue(doneSpace.await(5, TimeUnit.SECONDS))
    assertEquals(DownloadState.Failed(DownloadProblem.Space), dlSpace.state)
    assertEquals(200L, dlSpace.size())
    dlSpace.close()

    // 2. Partial download via Content-Length drops at 80 bytes -> fresh ModelDownload instance resumes with Content-Range!
    val donePartial = CountDownLatch(1)
    val hostPartial = FakeDownloadHost(dir) { _, _ ->
      object : TransferConnection {
        override val responseCode = 200
        override fun header(name: String): String? = if (name.equals("Content-Length", ignoreCase = true)) "200" else null
        override fun disconnect() {}
        override fun inputStream(): InputStream = object : InputStream() {
          var sent = false
          override fun read(): Int = throw UnsupportedOperationException()
          override fun read(b: ByteArray, off: Int, len: Int): Int {
            if (!sent) {
              sent = true
              System.arraycopy(payload, 0, b, off, 80)
              return 80
            }
            throw IOException("network cut")
          }
        }
      }
    }
    val seenPercents = CopyOnWriteArrayList<Int>()
    val dl1 = ModelDownload(pin, hostPartial) { n, b -> Thread({ try { b() } finally { donePartial.countDown() } }, n).start() }
    dl1.onChange = { if (it is DownloadState.Loading) seenPercents += it.percent }
    dl1.download()
    assertTrue(donePartial.await(5, TimeUnit.SECONDS))
    assertEquals(DownloadState.Failed(DownloadProblem.Connection), dl1.state)
    assertEquals(80L, dl1.bytes())
    assertEquals(200L, dl1.size())
    assertTrue("Expected 40% progress from Content-Length", 40 in seenPercents)
    dl1.close()

    // Fresh instance (simulating app restart): unknown size at start, learns 200 from 206 Content-Range and finishes!
    val doneResume = CountDownLatch(1)
    val hostResume = FakeDownloadHost(dir) { _, from ->
      assertEquals(80L, from)
      conn(206, payload.copyOfRange(80, 200), mapOf("Content-Range" to "bytes 80-199/200"))
    }
    val dl2 = ModelDownload(pin, hostResume) { n, b -> Thread({ try { b() } finally { doneResume.countDown() } }, n).start() }
    assertEquals(80L, dl2.bytes())
    assertEquals(0L, dl2.size())
    dl2.download()
    assertTrue(doneResume.await(5, TimeUnit.SECONDS))
    assertEquals(DownloadState.Ready, dl2.state)
    assertEquals(200L, dl2.size())
    assertEquals(200L, dl2.bytes())
    val installed = dl2.installed()!!
    assertEquals("custom-remote-u-${hash.take(16)}.gguf", installed.name)
    assertArrayEquals(payload, installed.readBytes())
    assertEquals(installed, dl2.verified())

    // Corrupting the installed file causes verified() to fail SHA-256 and delete it.
    val dl3 = ModelDownload(pin, hostResume)
    installed.writeBytes(ggufBytes(200, fill = 0x11))
    assertNull(dl3.verified())
    assertFalse(installed.exists())
    dl2.close()
    dl3.close()
  }

  // ─── 6. Unregister ordering (stop work -> unload -> cleanup) & concurrency stress ───

  private class StubSpeech : SpeechLib {
    override val processor = "CPU"
    val unloaded = AtomicInteger(0)
    @Volatile var onTranscribe: ((Long) -> ByteArray?)? = null
    private var next = 0L
    override fun load(file: String, threads: Int): Long = ++next
    override fun outOfMemory() = false
    override fun free(handle: Long) { unloaded.incrementAndGet() }
    override fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long): ByteArray? =
      onTranscribe?.invoke(job) ?: "ok".toByteArray()
    override fun abort(job: Long) {}
    override fun lastStatus() = "ok"
  }

  private class SimpleTake(override val pin: ModelPin) : RecordingTake {
    @Volatile override var wasCancelled = false
    override val streamNote: String? = null
    override fun start() {}
    override fun requestFinish() {}
    override fun finish(): Take = if (wasCancelled) Take.Cancelled else Take.Speech(directFloats(RATE), 1000L)
    override fun awaitRelease(timeoutMs: Long) {}
    override fun cancel(awaitReleaseMs: Long) { wasCancelled = true }
  }

  @Test fun unregisterStopsWorkUnloadsDeletesDownloadedFileAndNeverDeletesCallerPathFile() = withTempDir { dir ->
    val payload = ggufBytes(128, fill = 0x44)
    val hash = sha256Hex(payload)
    val callerPath = File(dir, "user-model.gguf").apply { writeBytes(payload) }

    val lib = StubSpeech()
    val session = Session({ listOf(lib) }, { 4 }) {}
    val worker = SpeechWorker(session, { System.nanoTime() / 1_000_000L }, {})
    val registry = ModelRegistry({ pin -> DownloadStoreAdapter(ModelDownload(pin, FakeDownloadHost(dir) { _, _ -> conn(200, payload) })) })
    val coord = RoarCoordinator(
      engine = worker,
      stopQueue = StopQueue(),
      createTake = { pin, _ -> SimpleTake(pin) },
      fileFor = registry::fileProvider,
      readWav = { directFloats(RATE) },
      log = {},
      onDeleteAfterUnload = registry::deleteStoreFiles,
      onCloseExtras = { registry.close() },
      resolvePin = registry::resolvePin,
      isPinValid = registry::isPinValid,
    )
    try {
      // 1. Custom URL model: place downloaded file on disk, re-register -> immediately ready, run transcribeFile, then unregister -> unloaded & deleted!
      val urlModel = CustomModel("dl-custom", "whisper", url = "https://example.com/m.gguf", sha256 = hash)
      val urlPin = ModelValidation.toPin(urlModel)
      val downloadedFile = File(dir, urlPin.fileName).apply { writeBytes(payload) }
      val snap = registry.register(urlModel)
      assertEquals("ready", snap.status)

      val cb = CountDownLatch(1)
      val got = AtomicReference<CoordinatorHeard?>()
      coord.transcribeFile("dl-custom", "a.wav", null, object : CoordinatorCallback {
        override fun onResult(heard: CoordinatorHeard?) { got.set(heard); cb.countDown() }
        override fun onError(error: CoordinatorError) { cb.countDown() }
      })
      assertTrue(cb.await(5, TimeUnit.SECONDS))
      assertEquals("ok", got.get()?.text)
      assertEquals(urlPin, worker.loadedPin)

      registry.unregister("dl-custom") { pin, afterUnload -> coord.deleteModel(pin, afterUnload) }
      assertNull("Model must be unloaded by unregisterModel", worker.loadedPin)
      assertFalse("Roar-downloaded custom file must be deleted by unregisterModel", downloadedFile.exists())
      assertNull(registry.resolvePin("dl-custom"))

      // 2. Custom path model: run transcribeFile, then unregister -> unloaded, caller's file untouched!
      registry.register(CustomModel("local-custom", "cohere", path = callerPath.path, sha256 = hash))
      val cb2 = CountDownLatch(1)
      coord.transcribeFile("local-custom", "b.wav", null, object : CoordinatorCallback {
        override fun onResult(heard: CoordinatorHeard?) { cb2.countDown() }
        override fun onError(error: CoordinatorError) { cb2.countDown() }
      })
      assertTrue(cb2.await(5, TimeUnit.SECONDS))
      assertNotNull(worker.loadedPin)

      registry.unregister("local-custom") { pin, afterUnload -> coord.deleteModel(pin, afterUnload) }
      assertNull(worker.loadedPin)
      assertTrue("Caller's local path file must NEVER be deleted by unregisterModel", callerPath.isFile)
    } finally {
      coord.close()
      worker.shutdown()
    }
  }

  @Test fun concurrentRegisterUnregisterStartStopTranscribeFileAndCloseNeverDeadlock() = withTempDir { dir ->
    val payload = ggufBytes(64)
    val callerFile = File(dir, "race.gguf").apply { writeBytes(payload) }
    val lib = StubSpeech()
    val session = Session({ listOf(lib) }, { 4 }) {}
    val worker = SpeechWorker(session, { System.nanoTime() / 1_000_000L }, {})
    val registry = ModelRegistry({ pin -> DownloadStoreAdapter(ModelDownload(pin, FakeDownloadHost(dir) { _, _ -> conn(404) })) })
    val coord = RoarCoordinator(
      engine = worker,
      stopQueue = StopQueue(),
      createTake = { pin, _ -> SimpleTake(pin) },
      fileFor = registry::fileProvider,
      readWav = { directFloats(RATE) },
      log = {},
      onDeleteAfterUnload = registry::deleteStoreFiles,
      onCloseExtras = { registry.close() },
      resolvePin = registry::resolvePin,
      isPinValid = registry::isPinValid,
    )
    val pool = Executors.newFixedThreadPool(4)
    val callbacksPending = AtomicInteger(0)
    val errors = CopyOnWriteArrayList<Throwable>()
    try {
      val f1 = pool.submit {
        repeat(40) {
          runCatching {
            registry.register(CustomModel("racer", "whisper", path = callerFile.path))
            registry.unregister("racer") { pin, afterUnload -> coord.deleteModel(pin, afterUnload) }
          }.onFailure { if (it !is CoordinatorError) errors += it }
        }
      }
      val f2 = pool.submit {
        repeat(40) {
          runCatching {
            val pin = registry.resolvePin("racer") ?: return@runCatching
            coord.start(pin, null)
            callbacksPending.incrementAndGet()
            coord.stop(null, object : CoordinatorCallback {
              override fun onResult(heard: CoordinatorHeard?) { callbacksPending.decrementAndGet() }
              override fun onError(error: CoordinatorError) { callbacksPending.decrementAndGet() }
            })
          }.onFailure { if (it !is CoordinatorError) errors += it }
        }
      }
      val f3 = pool.submit {
        repeat(40) {
          callbacksPending.incrementAndGet()
          coord.transcribeFile("racer", "x.wav", null, object : CoordinatorCallback {
            override fun onResult(heard: CoordinatorHeard?) { callbacksPending.decrementAndGet() }
            override fun onError(error: CoordinatorError) { callbacksPending.decrementAndGet() }
          })
        }
      }
      f1.get(10, TimeUnit.SECONDS)
      f2.get(10, TimeUnit.SECONDS)
      f3.get(10, TimeUnit.SECONDS)
      coord.close()
      val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
      while (callbacksPending.get() > 0 && System.nanoTime() < deadline) Thread.sleep(10)
      assertEquals("All callbacks must settle cleanly", 0, callbacksPending.get())
      assertEquals("No unexpected exceptions during race stress", emptyList<Throwable>(), errors)
      assertTrue("Caller's file must remain intact", callerFile.isFile)
    } finally {
      pool.shutdownNow()
      coord.close()
      worker.shutdown()
    }
  }
}
