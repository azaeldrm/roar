package dev.azaeldrm.roar

import java.io.File
import java.nio.ByteBuffer
import java.nio.FloatBuffer
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.PI
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class LiveTest {

  private fun toneShorts(ms: Int, amplitude: Double = 0.25): ShortArray {
    val count = ms * (RATE / 1000)
    return ShortArray(count) { i ->
      (sin(2.0 * PI * 440.0 * i / RATE) * amplitude * 32767.0).toInt().toShort()
    }
  }

  private fun quietShorts(ms: Int): ShortArray {
    val count = ms * (RATE / 1000)
    return ShortArray(count) { i -> if (i % 2 == 0) 3 else -3 }
  }

  private fun toneFloats(ms: Int, amplitude: Double = 0.25): FloatArray {
    val s = toneShorts(ms, amplitude)
    return FloatArray(s.size) { i -> s[i] / 32768f }
  }

  private fun quietFloats(ms: Int): FloatArray {
    val s = quietShorts(ms)
    return FloatArray(s.size) { i -> s[i] / 32768f }
  }

  private fun writeShortsTo(dest: ByteBuffer, src: ShortArray, offset: Int, count: Int) {
    for (i in 0 until count) {
      dest.putShort(i * 2, src[offset + i])
    }
  }

  private fun awaitHeard(cb: RecordingCallback, timeoutSec: Long = 10): CoordinatorHeard? {
    assertTrue("Callback timed out", cb.done.await(timeoutSec, TimeUnit.SECONDS))
    assertNull("Unexpected error: ${cb.error.get()?.code}: ${cb.error.get()?.message}", cb.error.get())
    return cb.heard.get()
  }

  private fun awaitError(cb: RecordingCallback, timeoutSec: Long = 10): CoordinatorError {
    assertTrue("Callback timed out", cb.done.await(timeoutSec, TimeUnit.SECONDS))
    return checkNotNull(cb.error.get()) { "Expected error but got result: ${cb.heard.get()?.text}" }
  }

  private class RecordingCallback : CoordinatorCallback {
    val done = CountDownLatch(1)
    val heard = AtomicReference<CoordinatorHeard?>(null)
    val error = AtomicReference<CoordinatorError?>(null)
    override fun onResult(heard: CoordinatorHeard?) {
      this.heard.set(heard)
      done.countDown()
    }
    override fun onError(error: CoordinatorError) {
      this.error.set(error)
      done.countDown()
    }
  }

  private class FakeLiveLib(
    override val processor: String = "CPU",
    private val handler: (call: Int, count: Int, hints: String?, language: String?, job: Long) -> ByteArray?,
  ) : SpeechLib {
    val calls = AtomicInteger(0)
    val seenHints = CopyOnWriteArrayList<String?>()
    val seenLangs = CopyOnWriteArrayList<String?>()
    val aborted = CopyOnWriteArrayList<Long>()
    val events = CopyOnWriteArrayList<String>()
    @Volatile var detectedLang: String? = null
    @Volatile var status: String = "backend error"
    private var nextHandle = 0L

    override fun load(file: String, threads: Int): Long {
      events += "load"
      return ++nextHandle
    }
    override fun outOfMemory() = false
    override fun free(handle: Long) {
      events += "free"
    }
    override fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long): ByteArray? =
      transcribe(handle, pcm, count, hints, job, null)
    override fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long, language: String?): ByteArray? {
      if (job < 0L) return ByteArray(0) // warm-up clip
      val n = calls.incrementAndGet()
      val h = hints?.toString(Charsets.UTF_8)
      seenHints += h
      seenLangs += language
      events += "${processor.lowercase()}:$n"
      return handler(n, count, h, language, job)
    }
    override fun abort(job: Long) {
      aborted += job
    }
    override fun lastStatus(): String = status
    override fun lastDetectedLanguage(): String? = detectedLang
  }

  private inner class ScriptedAudioInput(private val pcm: ShortArray, private val onFedSamples: (Int) -> Unit = {}) : AudioInput {
    override val isInitialized = true
    @Volatile override var isRecording = false
    @Volatile var pos = 0
    val released = CountDownLatch(1)
    private val drainGate = CountDownLatch(1)

    override fun startRecording() {
      isRecording = true
    }

    override fun read(dest: ByteBuffer, maxBytes: Int): Int {
      val want = maxBytes / 2
      if (pos >= pcm.size) {
        drainGate.await(5, TimeUnit.SECONDS)
        return 0
      }
      val n = minOf(want, pcm.size - pos)
      writeShortsTo(dest, pcm, pos, n)
      pos += n
      onFedSamples(pos)
      return n * 2
    }

    override fun stop() {
      isRecording = false
      drainGate.countDown()
    }

    override fun release() {
      drainGate.countDown()
      released.countDown()
    }
  }

  private fun assertMonotonicCommitted(updates: List<Pair<String, String>>) {
    var prev = ""
    for ((committed, _) in updates) {
      assertTrue(
        "committed shrank or changed from \"$prev\" to \"$committed\"",
        committed.startsWith(prev),
      )
      prev = committed
    }
  }

  private fun newCoord(
    session: Session,
    logs: MutableList<String>,
    clockMs: () -> Long = { 100L },
    createTake: (ModelPin, (AudioPiece) -> Unit) -> RecordingTake = { pin, _ ->
      object : RecordingTake {
        override val pin = pin
        override val wasCancelled = false
        override val streamNote: String? = null
        override fun start() {}
        override fun requestFinish() {}
        override fun finish(): Take = Take.Cancelled
        override fun awaitRelease(timeoutMs: Long) {}
        override fun cancel(awaitReleaseMs: Long) {}
      }
    },
    createLiveTake: ((ModelPin, LiveSession, () -> Unit) -> RecordingTake)? = null,
  ): Triple<SpeechWorker, StopQueue, RoarCoordinator> {
    val worker = SpeechWorker(session, clockMs, { logs += it })
    val stopQueue = StopQueue()
    val coord = RoarCoordinator(
      engine = worker,
      stopQueue = stopQueue,
      createTake = createTake,
      fileFor = { { File("whisper.gguf") } },
      readWav = { directFloats(RATE) },
      log = { logs += it },
      createLiveTake = createLiveTake,
    )
    return Triple(worker, stopQueue, coord)
  }

  @Test fun liveDictationFromFakeAudioInputGrowsCommittedAndEqualsFinalText() {
    val audio = toneShorts(2500) + quietShorts(800) + toneShorts(1200)
    val guessRan = CountDownLatch(1)
    val phrase1Committed = CountDownLatch(1)
    val allAudioFed = CountDownLatch(1)
    val lib = FakeLiveLib("GPU") { _, count, _, _, _ ->
      when {
        phrase1Committed.count == 0L -> "and slept.".toByteArray(Charsets.UTF_8)
        count >= 40_000 -> "I went home.".toByteArray(Charsets.UTF_8)
        else -> {
          guessRan.countDown()
          "I went".toByteArray(Charsets.UTF_8)
        }
      }
    }
    val logs = CopyOnWriteArrayList<String>()
    val updates = CopyOnWriteArrayList<Pair<String, String>>()
    val session = Session({ listOf(lib) }, { 4 }) { logs += it }
    val (worker, _, coord) = newCoord(
      session = session,
      logs = logs,
      createLiveTake = { pin, live, onReady ->
        RecorderRunner(
          pin = pin,
          openAudio = {
            ScriptedAudioInput(audio) { fed ->
              if (fed == 1000 * (RATE / 1000)) assertTrue(guessRan.await(5, TimeUnit.SECONDS))
              if (fed == 3500 * (RATE / 1000)) assertTrue(phrase1Committed.await(5, TimeUnit.SECONDS))
              if (fed >= audio.size) allAudioFed.countDown()
            }
          },
          onLevel = { _, _ -> },
          onPiece = {},
          createChunker = { error("StreamChunker must not be created in live mode") },
          live = live,
          onReady = onReady,
        )
      },
    )
    try {
      coord.start(ModelPin.whisper, "Roar", live = true) { c, p ->
        updates += c to p
        if (c.isNotEmpty()) phrase1Committed.countDown()
      }
      assertTrue(allAudioFed.await(5, TimeUnit.SECONDS))
      assertTrue(guessRan.await(5, TimeUnit.SECONDS))
      assertTrue(phrase1Committed.await(5, TimeUnit.SECONDS))
      val cb = RecordingCallback()
      coord.stop(null, cb)
      val heard = awaitHeard(cb)!!
      assertEquals("I went home and slept.", heard.text)
      assertTrue(updates.isNotEmpty())
      assertMonotonicCommitted(updates)
      assertEquals(heard.text, updates.last().first)
      assertEquals("", updates.last().second)
      assertTrue(logs.any { it.startsWith("dictation: model=whisper path=live ") && "guesses=" in it && "phrases=" in it })
      assertTrue(logs.none { "went" in it || "slept" in it })
    } finally {
      coord.close()
      worker.shutdown()
    }
  }

  @Test fun wordsLockWhenTwoGuessesAgreeAndStayLockedInTheFinalText() {
    val lib = FakeLiveLib("NPU") { n, _, _, _, _ ->
      when (n) {
        1 -> "open the settings and turn"
        2 -> "open the settings and turn on"
        else -> "Open the setting and turn on live text."
      }.toByteArray(Charsets.UTF_8)
    }
    val updates = CopyOnWriteArrayList<Pair<String, String>>()
    val firstShown = CountDownLatch(1)
    val locked = CountDownLatch(1)
    val session = Session({ listOf(lib) }, { 4 }) { }
    val (worker, _, coord) = newCoord(session, CopyOnWriteArrayList())
    try {
      val take = coord.openLive(ModelPin.whisper, null, null) { c, p ->
        updates += c to p
        firstShown.countDown()
        if (c.isNotEmpty()) locked.countDown()
      }
      val speech = toneShorts(1000)
      take.feed(speech, 0, speech.size)
      assertTrue(firstShown.await(5, TimeUnit.SECONDS))
      take.feed(speech, 0, speech.size)
      assertTrue(locked.await(5, TimeUnit.SECONDS)) // no pause and no stop yet
      assertEquals("" to "open the settings and turn", updates[0])
      assertEquals("open the settings and" to " turn on", updates[1])
      val cb = RecordingCallback()
      coord.stopTake(take, null, cb)
      assertEquals("open the settings and turn on live text.", awaitHeard(cb)!!.text)
      assertMonotonicCommitted(updates)
      assertEquals("open the settings and turn on live text." to "", updates.last())
    } finally {
      coord.close()
      worker.shutdown()
    }
  }

  @Test fun silenceTranscribesNothingAndReportsSilentError() {
    val lib = FakeLiveLib("CPU") { _, _, _, _, _ -> error("must not transcribe silence") }
    val logs = CopyOnWriteArrayList<String>()
    val updates = CopyOnWriteArrayList<Pair<String, String>>()
    val session = Session({ listOf(lib) }, { 4 }) { logs += it }
    val (worker, _, coord) = newCoord(session, logs)
    try {
      val take = coord.openLive(ModelPin.whisper, null, null) { c, p -> updates += c to p }
      take.feed(quietShorts(2000), 0, 2000 * (RATE / 1000))
      val cb = RecordingCallback()
      coord.stopTake(take, null, cb)
      val err = awaitError(cb)
      assertEquals("silent", err.code)
      assertEquals(0, lib.calls.get())
      assertTrue(updates.isEmpty())
    } finally {
      coord.close()
      worker.shutdown()
    }
  }

  @Test fun mutedMicrophoneReportsMutedError() {
    val lib = FakeLiveLib("CPU") { _, _, _, _, _ -> error("must not transcribe muted audio") }
    val logs = CopyOnWriteArrayList<String>()
    val session = Session({ listOf(lib) }, { 4 }) { logs += it }
    val (worker, _, coord) = newCoord(session, logs)
    try {
      val take = coord.openLive(ModelPin.whisper, null, null) { _, _ -> }
      val zeros = ShortArray(1200 * (RATE / 1000))
      take.feed(zeros, 0, zeros.size)
      val cb = RecordingCallback()
      coord.stopTake(take, null, cb)
      val err = awaitError(cb)
      assertEquals("muted", err.code)
      assertEquals(0, lib.calls.get())
    } finally {
      coord.close()
      worker.shutdown()
    }
  }

  @Test fun stopDuringGuessFinishesCleanlyWithFinalText() {
    val guessEntered = CountDownLatch(1)
    val releaseGuess = CountDownLatch(1)
    val lib = FakeLiveLib("GPU") { n, _, _, _, _ ->
      if (n == 1) {
        guessEntered.countDown()
        assertTrue(releaseGuess.await(5, TimeUnit.SECONDS))
        "Yes".toByteArray(Charsets.UTF_8)
      } else {
        "Yes!".toByteArray(Charsets.UTF_8)
      }
    }
    val logs = CopyOnWriteArrayList<String>()
    val updates = CopyOnWriteArrayList<Pair<String, String>>()
    val session = Session({ listOf(lib) }, { 4 }) { logs += it }
    val (worker, _, coord) = newCoord(session, logs)
    try {
      val take = coord.openLive(ModelPin.whisper, null, null) { c, p -> updates += c to p }
      val speech = toneShorts(1500)
      take.feed(speech, 0, speech.size)
      assertTrue(guessEntered.await(5, TimeUnit.SECONDS))
      val cb = RecordingCallback()
      coord.stopTake(take, null, cb)
      // Feeding after stop must be ignored.
      take.feed(toneShorts(500), 0, 500 * (RATE / 1000))
      releaseGuess.countDown()
      val heard = awaitHeard(cb)!!
      assertEquals("Yes!", heard.text)
      assertMonotonicCommitted(updates)
      assertEquals("Yes!", updates.last().first)
      assertEquals("", updates.last().second)
    } finally {
      coord.close()
      worker.shutdown()
    }
  }

  @Test fun cancelDuringGuessStopsUpdatesAndDeliversNull() {
    val guessEntered = CountDownLatch(1)
    val releaseGuess = CountDownLatch(1)
    val lib = FakeLiveLib("GPU") { _, _, _, _, _ ->
      guessEntered.countDown()
      assertTrue(releaseGuess.await(5, TimeUnit.SECONDS))
      "Should not appear".toByteArray(Charsets.UTF_8)
    }
    val logs = CopyOnWriteArrayList<String>()
    val updates = CopyOnWriteArrayList<Pair<String, String>>()
    val session = Session({ listOf(lib) }, { 4 }) { logs += it }
    val (worker, _, coord) = newCoord(session, logs)
    try {
      val take = coord.openLive(ModelPin.whisper, null, null) { c, p -> updates += c to p }
      val speech = toneShorts(1500)
      take.feed(speech, 0, speech.size)
      assertTrue(guessEntered.await(5, TimeUnit.SECONDS))
      val cb = RecordingCallback()
      coord.stopTake(take, null, cb)
      coord.cancel()
      releaseGuess.countDown()
      assertNull(awaitHeard(cb))
      assertTrue(updates.isEmpty())
      assertTrue(lib.aborted.isNotEmpty())
    } finally {
      coord.close()
      worker.shutdown()
    }
  }

  @Test fun newStartDuringGuessReplacesOldSessionWithNoOldUpdates() {
    val firstGuessEntered = CountDownLatch(1)
    val releaseFirstGuess = CountDownLatch(1)
    val lib = FakeLiveLib("GPU") { n, _, hints, _, _ ->
      if (n == 1) {
        firstGuessEntered.countDown()
        assertTrue(releaseFirstGuess.await(5, TimeUnit.SECONDS))
        "Old words".toByteArray(Charsets.UTF_8)
      } else {
        "New session ${hints.orEmpty()}".trim().toByteArray(Charsets.UTF_8)
      }
    }
    val logs = CopyOnWriteArrayList<String>()
    val oldUpdates = CopyOnWriteArrayList<Pair<String, String>>()
    val newUpdates = CopyOnWriteArrayList<Pair<String, String>>()
    val session = Session({ listOf(lib) }, { 4 }) { logs += it }
    val (worker, _, coord) = newCoord(session, logs)
    try {
      val oldTake = coord.openLive(ModelPin.whisper, "old", null) { c, p -> oldUpdates += c to p }
      val speech = toneShorts(1500)
      oldTake.feed(speech, 0, speech.size)
      assertTrue(firstGuessEntered.await(5, TimeUnit.SECONDS))

      // Replace old session while old guess is running.
      val newTake = coord.openLive(ModelPin.whisper, "two", null) { c, p -> newUpdates += c to p }
      releaseFirstGuess.countDown()

      // Old session finish must return null and leave newTake running.
      val oldCb = RecordingCallback()
      coord.stopTake(oldTake, null, oldCb)
      assertNull(awaitHeard(oldCb))
      oldTake.feed(speech, 0, speech.size)

      newTake.feed(speech, 0, speech.size)
      val newCb = RecordingCallback()
      coord.stopTake(newTake, null, newCb)
      val heard = awaitHeard(newCb)!!
      assertEquals("New session two", heard.text)
      assertTrue("Replaced session must emit no updates", oldUpdates.isEmpty())
      assertMonotonicCommitted(newUpdates)
      assertEquals(heard.text, newUpdates.last().first)
      assertEquals("", newUpdates.last().second)
    } finally {
      coord.close()
      worker.shutdown()
    }
  }

  @Test fun failingGuessIsIgnoredAndPhraseStillSucceeds() {
    val guessFailed = CountDownLatch(1)
    val lib = FakeLiveLib("CPU") { n, _, _, _, _ ->
      if (n == 1) {
        guessFailed.countDown()
        null
      } else {
        "Final phrase.".toByteArray(Charsets.UTF_8)
      }
    }
    val logs = CopyOnWriteArrayList<String>()
    val updates = CopyOnWriteArrayList<Pair<String, String>>()
    val session = Session({ listOf(lib) }, { 4 }) { logs += it }
    val (worker, _, coord) = newCoord(session, logs)
    try {
      val take = coord.openLive(ModelPin.whisper, null, null) { c, p -> updates += c to p }
      val first = toneShorts(1000)
      take.feed(first, 0, first.size)
      assertTrue(guessFailed.await(5, TimeUnit.SECONDS))
      val rest = toneShorts(1500) + quietShorts(800)
      take.feed(rest, 0, rest.size)
      val cb = RecordingCallback()
      coord.stopTake(take, null, cb)
      val heard = awaitHeard(cb)!!
      assertEquals("Final phrase.", heard.text)
      assertTrue(logs.any { it.startsWith("live guess failed:") && "backend error" in it })
      assertMonotonicCommitted(updates)
      assertEquals("Final phrase.", updates.last().first)
    } finally {
      coord.close()
      worker.shutdown()
    }
  }

  @Test fun failingPhraseReportsError() {
    val lib = FakeLiveLib("CPU") { _, _, _, _, _ -> null }
    val logs = CopyOnWriteArrayList<String>()
    val session = Session({ listOf(lib) }, { 4 }) { logs += it }
    val (worker, _, coord) = newCoord(session, logs)
    try {
      val take = coord.openLive(ModelPin.whisper, null, null) { _, _ -> }
      val audio = toneShorts(2500) + quietShorts(800)
      take.feed(audio, 0, audio.size)
      val cb = RecordingCallback()
      coord.stopTake(take, null, cb)
      val err = awaitError(cb)
      assertEquals("failed", err.code)
      assertTrue(err.message.orEmpty().contains("backend error"))
      assertTrue(logs.any { it.startsWith("live phrase failed:") })
    } finally {
      coord.close()
      worker.shutdown()
    }
  }

  @Test fun npuToGpuFallbackMidDictationKeepsTextAndReportsFallback() {
    val npuGuessDone = CountDownLatch(1)
    val npu = FakeLiveLib("NPU") { n, _, _, _, _ ->
      if (n == 1) {
        npuGuessDone.countDown()
        "First".toByteArray(Charsets.UTF_8)
      } else {
        null // NPU fails on phrase 1
      }
    }
    val gpu = FakeLiveLib("GPU") { n, _, _, _, _ ->
      if (n == 1) "First phrase.".toByteArray(Charsets.UTF_8)
      else "Second phrase.".toByteArray(Charsets.UTF_8)
    }
    val logs = CopyOnWriteArrayList<String>()
    val updates = CopyOnWriteArrayList<Pair<String, String>>()
    val session = Session({ listOf(npu, gpu) }, { 4 }) { logs += it }
    val (worker, _, coord) = newCoord(session, logs)
    try {
      val take = coord.openLive(ModelPin.whisper, null, null) { c, p -> updates += c to p }
      val p1 = toneShorts(1500)
      take.feed(p1, 0, p1.size)
      assertTrue(npuGuessDone.await(5, TimeUnit.SECONDS))
      val p2 = toneShorts(1000) + quietShorts(800) + toneShorts(1500)
      take.feed(p2, 0, p2.size)
      val cb = RecordingCallback()
      coord.stopTake(take, null, cb)
      val heard = awaitHeard(cb)!!
      assertEquals("First phrase. Second phrase.", heard.text)
      assertTrue(heard.fellBack)
      assertEquals("GPU", heard.processor)
      assertEquals("transcribe", heard.fallbackReason)
      assertMonotonicCommitted(updates)
      assertEquals(heard.text, updates.last().first)
      assertEquals("", updates.last().second)
    } finally {
      coord.close()
      worker.shutdown()
    }
  }

  @Test fun readyBeforeBeginIsRememberedAndSubmittedInBegin() {
    val guessDone = CountDownLatch(1)
    val lib = FakeLiveLib("CPU") { n, _, _, _, _ ->
      if (n == 1) { guessDone.countDown(); "Early".toByteArray(Charsets.UTF_8) }
      else "Early bird.".toByteArray(Charsets.UTF_8)
    }
    val logs = CopyOnWriteArrayList<String>()
    val updates = CopyOnWriteArrayList<Pair<String, String>>()
    val session = Session({ listOf(lib) }, { 4 }) { logs += it }
    val worker = SpeechWorker(session, { 100L }, { logs += it })
    try {
      val live = LiveSession(hints = null, language = null, strict = false)
      val handle = worker.newLiveStream(ModelPin.whisper, { File("w.gguf") }, null, null, live) { c, p ->
        updates += c to p
      }
      val speech = toneShorts(1000)
      val fed = live.feed(speech, 0, speech.size)!!
      assertTrue(fed.ready)
      // Notify ready BEFORE begin().
      handle.notifyLiveReady()
      assertEquals(0, lib.calls.get())
      // Now begin(): remembered pump must run.
      handle.begin()
      assertTrue(guessDone.await(5, TimeUnit.SECONDS))
      val heard = handle.finishLive(1000L, null).get(5, TimeUnit.SECONDS)!!
      assertEquals("Early bird.", heard.text)
      assertMonotonicCommitted(updates)
    } finally {
      worker.shutdown()
    }
  }

  @Test fun slowEngineNeverQueuesMoreThanOnePump() {
    val inGuess = CountDownLatch(1)
    val releaseGuess = CountDownLatch(1)
    val calls = AtomicInteger(0)
    val lib = FakeLiveLib("CPU") { _, _, _, _, _ ->
      val n = calls.incrementAndGet()
      if (n == 1) {
        inGuess.countDown()
        assertTrue(releaseGuess.await(5, TimeUnit.SECONDS))
        "One".toByteArray(Charsets.UTF_8)
      } else {
        "One two.".toByteArray(Charsets.UTF_8)
      }
    }
    val logs = CopyOnWriteArrayList<String>()
    val session = Session({ listOf(lib) }, { 4 }) { logs += it }
    val worker = SpeechWorker(session, { 100L }, { logs += it })
    try {
      val live = LiveSession(null, null, false)
      val handle = worker.newLiveStream(ModelPin.whisper, { File("w.gguf") }, null, null, live) { _, _ -> }
      handle.begin()
      val speech = toneShorts(1000)
      assertTrue(live.feed(speech)!!.ready)
      handle.notifyLiveReady()
      assertTrue(inGuess.await(5, TimeUnit.SECONDS))
      // Trigger many ready signals while the single guess is blocked.
      repeat(50) { handle.notifyLiveReady() }
      // Feed a pause+more speech so a phrase is due once the guess finishes.
      live.feed(toneShorts(1500))
      live.feed(quietShorts(800))
      handle.notifyLiveReady()
      releaseGuess.countDown()
      val heard = handle.finishLive(3300L, null).get(5, TimeUnit.SECONDS)!!
      assertEquals("One two.", heard.text)
      // Exactly 1 guess + 1 final phrase ran (not 50 redundant guesses).
      assertEquals(2, calls.get())
    } finally {
      worker.shutdown()
    }
  }

  @Test fun hintsAtStopReplaceInitialHintsAndLanguageLocksFromFinalPhraseOnly() {
    val firstGuessDone = CountDownLatch(1)
    val firstPhraseDone = CountDownLatch(1)
    val lib = FakeLiveLib("CPU") { n, _, _, _, _ ->
      when (n) {
        1 -> { firstGuessDone.countDown(); "Hola".toByteArray(Charsets.UTF_8) }
        2 -> { firstPhraseDone.countDown(); "Hola.".toByteArray(Charsets.UTF_8) }
        else -> "Madrid.".toByteArray(Charsets.UTF_8)
      }
    }
    val logs = CopyOnWriteArrayList<String>()
    val session = Session({ listOf(lib) }, { 4 }) { logs += it }
    val (worker, _, coord) = newCoord(session, logs)
    try {
      val take = coord.openLive(ModelPin.whisper, "Roar", null) { _, _ -> }
      // Guess detects "pt" (must NOT lock language).
      lib.detectedLang = "pt"
      take.feed(toneShorts(1000), 0, 1000 * (RATE / 1000))
      assertTrue(firstGuessDone.await(5, TimeUnit.SECONDS))

      // Final phrase detects "es" (MUST lock language).
      lib.detectedLang = "es"
      val rest = toneShorts(1500) + quietShorts(800)
      take.feed(rest, 0, rest.size)
      assertTrue(firstPhraseDone.await(5, TimeUnit.SECONDS))

      take.feed(toneShorts(1000), 0, 1000 * (RATE / 1000))
      val cb = RecordingCallback()
      coord.stopTake(take, "Madrid", cb)
      val heard = awaitHeard(cb)!!
      assertEquals("Hola. Madrid.", heard.text)
      // First two calls had no locked language; final phrase saw "es".
      assertEquals(listOf(null, null, "es"), lib.seenLangs.take(3))
      assertEquals("Roar", lib.seenHints[0])
      assertEquals("Madrid", lib.seenHints.last())
    } finally {
      coord.close()
      worker.shutdown()
    }
  }

  @Test fun emojiAndAccentsSurviveThroughJniUtf8ByteArrays() {
    val phrase = "Café en Málaga 🚀 東京"
    val lib = FakeLiveLib("CPU") { _, _, _, _, _ -> phrase.toByteArray(Charsets.UTF_8) }
    val logs = CopyOnWriteArrayList<String>()
    val updates = CopyOnWriteArrayList<Pair<String, String>>()
    val session = Session({ listOf(lib) }, { 4 }) { logs += it }
    val (worker, _, coord) = newCoord(session, logs)
    try {
      val take = coord.openLive(ModelPin.whisper, "Málaga 🚀", "es") { c, p -> updates += c to p }
      val audio = toneShorts(2000)
      take.feed(audio, 0, audio.size)
      val cb = RecordingCallback()
      coord.stopTake(take, null, cb)
      val heard = awaitHeard(cb)!!
      assertEquals(phrase, heard.text)
      assertEquals(listOf("Málaga 🚀"), lib.seenHints.distinct())
      assertEquals(listOf("es"), lib.seenLangs.distinct())
      assertMonotonicCommitted(updates)
      assertEquals(phrase, updates.last().first)
      assertEquals("", updates.last().second)
    } finally {
      coord.close()
      worker.shutdown()
    }
  }

  @Test fun openLiveHandlesShortAndFloatOddBlocksSlicesCancelCloseAndReplace() {
    val lib = FakeLiveLib("CPU") { _, _, _, _, _ -> "ok.".toByteArray(Charsets.UTF_8) }
    val logs = CopyOnWriteArrayList<String>()
    val session = Session({ listOf(lib) }, { 4 }) { logs += it }
    val (worker, _, coord) = newCoord(session, logs)
    try {
      // 1. FloatArray with odd block sizes and offset/count slices.
      val updates = CopyOnWriteArrayList<Pair<String, String>>()
      val takeF = coord.openLive(ModelPin.whisper, null, null) { c, p -> updates += c to p }
      val floats = toneFloats(1500) + quietFloats(800)
      val padded = FloatArray(floats.size + 13)
      floats.copyInto(padded, destinationOffset = 7)
      var at = 0
      val step = 777
      while (at < floats.size) {
        val n = minOf(step, floats.size - at)
        takeF.feed(padded, 7 + at, n)
        at += n
      }
      val cbF = RecordingCallback()
      coord.stopTake(takeF, null, cbF)
      assertEquals("ok.", awaitHeard(cbF)!!.text)
      // Feeding after finish does nothing.
      takeF.feed(toneShorts(500), 0, 500 * (RATE / 1000))
      takeF.feed(toneFloats(500), 0, 500 * (RATE / 1000))

      // 2. ShortArray with odd block sizes and cancel.
      val takeS = coord.openLive(ModelPin.whisper, null, null) { _, _ -> }
      val shorts = toneShorts(1500)
      var si = 0
      while (si < shorts.size) {
        val n = minOf(333, shorts.size - si)
        takeS.feed(shorts, si, n)
        si += n
      }
      coord.cancelTake(takeS)
      takeS.feed(shorts, 0, shorts.size)
      val cbS = RecordingCallback()
      coord.stopTake(takeS, null, cbS)
      assertNull(awaitHeard(cbS))

      // 3. Replacement cancels previous take cleanly.
      val takeA = coord.openLive(ModelPin.whisper, null, null) { _, _ -> }
      val takeB = coord.openLive(ModelPin.whisper, null, null) { _, _ -> }
      takeA.feed(shorts, 0, shorts.size)
      val cbA = RecordingCallback()
      coord.stopTake(takeA, null, cbA)
      assertNull(awaitHeard(cbA))
      takeB.feed(shorts, 0, shorts.size)
      val cbB = RecordingCallback()
      coord.stopTake(takeB, null, cbB)
      assertEquals("ok.", awaitHeard(cbB)!!.text)

      // 4. Close cancels active session; feeding afterwards does nothing.
      val takeC = coord.openLive(ModelPin.whisper, null, null) { _, _ -> }
      takeC.feed(shorts, 0, shorts.size)
      coord.close()
      takeC.feed(shorts, 0, shorts.size)
    } finally {
      worker.shutdown()
    }
  }

  @Test fun liveOffMakesNoLiveCallsAndProducesSamePiecesAsBefore() {
    val audio = toneShorts(13_000) + quietShorts(700) + toneShorts(3000)
    val emitted = CopyOnWriteArrayList<AudioPiece>()
    val allFed = CountDownLatch(1)
    val runner = RecorderRunner(
      pin = ModelPin.whisper,
      openAudio = {
        ScriptedAudioInput(audio) { fed ->
          if (fed >= audio.size) allFed.countDown()
        }
      },
      onLevel = { _, _ -> },
      onPiece = { emitted += it },
    )
    runner.start()
    assertTrue(allFed.await(5, TimeUnit.SECONDS))
    val take = runner.finish() as Take.Streamed
    assertEquals(1, emitted.size)
    assertEquals(CutReason.PAUSE, emitted[0].reason)
    assertFalse(emitted[0].hasOverlap)
    assertNotNull(take.tail)
    assertEquals(CutReason.STOP, take.tail!!.reason)
    assertNotNull(runner.streamNote)
    assertTrue(runner.streamNote!!.startsWith("background pieces: "))
  }

  @Test fun liveSessionBoundsAndClosedNoOps() {
    val live = LiveSession("hint", "en", false)
    val s = ShortArray(100)
    val f = FloatArray(100)
    assertThrows(IllegalArgumentException::class.java) { live.feed(s, -1, 10) }
    assertThrows(IllegalArgumentException::class.java) { live.feed(s, 50, 60) }
    assertThrows(IllegalArgumentException::class.java) { live.feed(f, -1, 10) }
    assertThrows(IllegalArgumentException::class.java) { live.feed(f, 50, 60) }
    assertNotNull(live.finish(null))
    assertNull(live.finish(null))
    assertNull(live.feed(s, 0, s.size))
    assertNull(live.feed(f, 0, f.size))
    live.close()
    live.close() // idempotent
    assertNull(live.feed(s, 0, s.size))
    assertNull(live.nextJob())
    assertNull(live.text())
    assertEquals(2, LiveSession.backendCode("NPU"))
    assertEquals(4, LiveSession.backendCode("GPU"))
    assertEquals(0, LiveSession.backendCode("CPU"))
  }

  @Test fun liveSessionCloseWhileFeedRunsNeverCrashes() {
    val live = LiveSession(null, null, false)
    val started = CountDownLatch(1)
    val stop = AtomicBoolean(false)
    val feeder = Thread {
      val block = toneShorts(50)
      started.countDown()
      while (!stop.get()) {
        live.feed(block, 0, block.size)
      }
    }
    feeder.start()
    assertTrue(started.await(5, TimeUnit.SECONDS))
    live.close()
    stop.set(true)
    feeder.join(5000)
    assertFalse(feeder.isAlive)
  }
}
