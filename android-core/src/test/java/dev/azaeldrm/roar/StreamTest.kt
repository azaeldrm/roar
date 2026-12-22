package dev.azaeldrm.roar

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.PI
import kotlin.math.sin
import kotlin.math.sqrt
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class StreamTest {
  private fun directPcm16(samples: Int): ByteBuffer =
    ByteBuffer.allocateDirect(samples * 2).order(ByteOrder.nativeOrder())

  private fun fillTone(pcm: ByteBuffer, startSample: Int, endSample: Int, rms: Double) {
    val amp = (rms * sqrt(2.0) * 32768.0).coerceAtMost(32767.0)
    val limit = minOf(endSample, pcm.capacity() / 2)
    for (i in startSample until limit) {
      val s = (sin(2.0 * PI * 440.0 * i / RATE) * amp).toInt().toShort()
      pcm.putShort(i * 2, s)
    }
  }

  private fun feedAll(chunker: StreamChunker, pcm: ByteBuffer, count: Int = pcm.capacity() / 2): List<AudioPiece> {
    val block = RATE / 20 // 50 ms
    val pieces = mutableListOf<AudioPiece>()
    var pos = 0
    while (pos < count) {
      val n = minOf(block, count - pos)
      var energy = 0.0
      for (i in pos until pos + n) {
        val s = pcm.getShort(i * 2).toDouble()
        energy += s * s
      }
      val rms = sqrt(energy / n) / 32768.0
      chunker.feed(pcm, pos, n, rms)?.let { pieces += it }
      pos += n
    }
    return pieces
  }

  private fun captureAll(chunker: StreamChunker, pcm: ByteBuffer, count: Int = pcm.capacity() / 2): Pair<List<AudioPiece>, Boolean> {
    val block = RATE / 20
    val pieces = mutableListOf<AudioPiece>()
    var pos = 0
    while (pos < count) {
      val n = minOf(block, count - pos)
      when (val res = chunker.capture(pcm, pos, n)) {
        StreamChunker.CaptureResult.Muted -> return pieces to true
        is StreamChunker.CaptureResult.Level -> {
          assertTrue(res.level in 0f..1f)
          res.piece?.let { pieces += it }
        }
      }
      pos += n
    }
    return pieces to false
  }

  // ─── JNI wrapper tests: StreamChunker, splitOffline, mergeChunkTexts, Wav, bad arguments ───

  @Test fun chunkerFinishKindsSilentSingleAndStreamedWorkThroughJni() {
    // 1. Silent (exact zeros muted in capture, and low noise silent in feed)
    val zeros = directPcm16(RATE * 2)
    StreamChunker().use { c ->
      val (_, muted) = captureAll(c, zeros)
      assertTrue(muted)
    }
    StreamChunker().use { c ->
      assertTrue(feedAll(c, zeros).isEmpty())
      assertEquals(StreamChunker.FinishResult.Silent, c.finish(zeros, strict = true))
    }

    // 2. Single (< 12 s speech; start speech before 1.0 s so exact-zero mute check doesn't trigger)
    val shortPcm = directPcm16(RATE * 6)
    fillTone(shortPcm, RATE / 2, RATE * 4, rms = 0.10)
    StreamChunker().use { c ->
      val (pieces, muted) = captureAll(c, shortPcm)
      assertFalse(muted)
      assertTrue(pieces.isEmpty())
      val done = c.finish(shortPcm, strict = true) as StreamChunker.FinishResult.Single
      assertTrue(done.pcm.isDirect)
      assertTrue(done.pcm.capacity() >= MIN_PAD_SAMPLES)
      assertTrue(done.audioMs in 4_000L..4_600L)
      assertTrue(c.describe().startsWith("no background piece (shorter than 12 s)"))
    }

    // 3. Streamed with pause cut and non-silent tail, plus speechSpan before close
    val paused = directPcm16(RATE * 20)
    fillTone(paused, 0, RATE * 13, rms = 0.10)
    fillTone(paused, RATE * 13 + RATE * 6 / 10, RATE * 18, rms = 0.10)
    val fullFloat: FloatBuffer
    StreamChunker().use { c ->
      val (pieces, muted) = captureAll(c, paused)
      assertFalse(muted)
      assertEquals(1, pieces.size)
      assertEquals(CutReason.PAUSE, pieces[0].reason)
      assertFalse(pieces[0].hasOverlap)
      assertTrue(pieces[0].pcm.isDirect)
      val done = c.finish(paused, strict = true) as StreamChunker.FinishResult.Streamed
      assertNotNull(done.tail)
      assertEquals(CutReason.STOP, done.tail!!.reason)
      assertFalse(done.tail!!.hasOverlap)
      assertEquals(pieces[0].endSample, done.tail!!.startSample)
      assertTrue(c.describe().startsWith("background pieces: "))
      val span = c.speechSpan(strict = true)!!
      fullFloat = StreamChunker.pcmToFloat(paused, span.first, span.last + 1)
    }
    // Full PCM extracted from speechSpan stays usable after chunker is closed
    assertTrue(fullFloat.isDirect && fullFloat.capacity() >= RATE * 18)

    // 4. Streamed with silent tail returns null tail
    val silentTail = directPcm16(RATE * 15)
    fillTone(silentTail, 0, RATE * 13, rms = 0.10)
    StreamChunker().use { c ->
      assertEquals(1, feedAll(c, silentTail).size)
      val done = c.finish(silentTail, strict = true) as StreamChunker.FinishResult.Streamed
      assertNull(done.tail)
    }
  }

  @Test fun chunkerOverlapEdgeCutAndCpuOnlyModeWorkThroughJni() {
    val cont = directPcm16(CAP_SAMPLES)
    fillTone(cont, 0, CAP_SAMPLES, rms = 0.12)
    fillTone(cont, RATE * 27 + RATE / 2, RATE * 27 + RATE * 7 / 10, rms = 0.02)
    StreamChunker().use { c ->
      val emitted = feedAll(c, cont)
      assertTrue(emitted.size >= 2)
      assertEquals(CutReason.EDGE, emitted[0].reason)
      assertFalse(emitted[0].hasOverlap)
      assertTrue(emitted[1].hasOverlap)
      assertEquals(emitted[0].endSample - RATE, emitted[1].startSample)
      val done = c.finish(cont, strict = false) as StreamChunker.FinishResult.Streamed
      assertNotNull(done.tail)
      assertTrue(done.tail!!.hasOverlap)
    }

    val cpuAudio = directPcm16(RATE * 20)
    fillTone(cpuAudio, RATE, RATE * 8, rms = 0.12)
    StreamChunker(minMs = 30_000).use { c ->
      assertTrue(feedAll(c, cpuAudio).isEmpty())
      assertTrue(c.finish(cpuAudio, strict = false) is StreamChunker.FinishResult.Single)
    }
  }

  @Test fun splitOfflineKeepsShortAudioUncopiedAndSplitsOver30sThroughJni() {
    val shortBuf = directFloats(RATE * 25)
    for (i in 0 until shortBuf.capacity()) shortBuf.put(i, (sin(2.0 * PI * 440.0 * i / RATE) * 0.1).toFloat())
    val single = splitOffline(shortBuf)
    assertEquals(1, single.size)
    assertSame(shortBuf, single[0].pcm)
    assertEquals(CutReason.STOP, single[0].reason)
    assertFalse(single[0].hasOverlap)

    // 45 s with pauses at 14..14.6 s and 29..29.6 s splits into 3 <= 30 s pieces
    val longPause = directFloats(RATE * 45)
    for (i in 0 until RATE * 14) longPause.put(i, (sin(2.0 * PI * 440.0 * i / RATE) * 0.12).toFloat())
    for (i in (RATE * 14 + RATE * 6 / 10) until RATE * 29) longPause.put(i, (sin(2.0 * PI * 440.0 * i / RATE) * 0.12).toFloat())
    for (i in (RATE * 29 + RATE * 6 / 10) until RATE * 45) longPause.put(i, (sin(2.0 * PI * 440.0 * i / RATE) * 0.12).toFloat())
    val pausePieces = splitOffline(longPause)
    assertEquals(3, pausePieces.size)
    assertEquals(CutReason.PAUSE, pausePieces[0].reason)
    assertEquals(CutReason.PAUSE, pausePieces[1].reason)
    assertEquals(CutReason.STOP, pausePieces[2].reason)
    assertTrue(pausePieces.all { it.pcm.isDirect && it.pcm.capacity() <= RATE * 30 })

    // 40 s continuous speech splits at 30 s edge with 1 s overlap
    val cont = directFloats(RATE * 40)
    for (i in 0 until cont.capacity()) cont.put(i, (sin(2.0 * PI * 440.0 * i / RATE) * 0.12).toFloat())
    val edgePieces = splitOffline(cont)
    assertEquals(2, edgePieces.size)
    assertEquals(CutReason.EDGE, edgePieces[0].reason)
    assertFalse(edgePieces[0].hasOverlap)
    assertEquals(CutReason.STOP, edgePieces[1].reason)
    assertTrue(edgePieces[1].hasOverlap)
    assertEquals(edgePieces[0].endSample - RATE, edgePieces[1].startSample)
  }

  @Test fun mergeChunkTextsHandlesOverlapPausesHintsAndNonAsciiThroughJni() {
    assertEquals(
      "replace the inline styles with Tailwind classes and keep the dark mode",
      mergeChunkTexts("replace the inline styles with Tail", "styles with Tailwind classes and keep the dark mode", hasOverlap = true),
    )
    assertEquals(
      "Convert the checkpoint to GGUF and quantize it to Q8.",
      mergeChunkTexts("Convert the checkpoint to GGUF.", "And quantize it to Q8.", hasOverlap = false),
    )
    assertEquals(
      "installs Docker and enables it",
      mergeChunkTexts("installs", "Docker and enables it", hasOverlap = false, hints = "Docker, Ansible"),
    )
    // Non-ASCII UTF-8: accented Latin, Cyrillic, Greek, CJK, and emoji
    assertEquals(
      "el camión salió de Málaga y llegó a Zürich",
      mergeChunkTexts("el camión salió de Málaga", "Málaga y llegó a Zürich", hasOverlap = true),
    )
    assertEquals(
      "abre la configuración, él dijo café",
      mergeChunkTexts("abre la configuración,", "Él dijo café", hasOverlap = false),
    )
    assertEquals(
      "проверка системы и запуск службы 🚀",
      mergeChunkTexts("проверка системы", "системы и запуск службы 🚀", hasOverlap = true),
    )
    assertEquals(
      "Καλημέρα κόσμε 東京の天気",
      mergeChunkTexts("Καλημέρα", "κόσμε 東京の天気", hasOverlap = false, hints = "Καλημέρα"),
    )
  }

  @Test fun wavErrorsAndBadJniArgumentsThrowIllegalArgumentException() {
    val notWav = assertThrows(IllegalArgumentException::class.java) { Wav.samples("hello".toByteArray()) }
    assertTrue(notWav.message.orEmpty().contains("Not a WAV"))

    assertThrows(IllegalArgumentException::class.java) { Core.chunkerCreate(-1) }

    val direct = directPcm16(1600)
    val heap = ByteBuffer.allocate(3200)
    val piece = IntArray(5)
    val level = FloatArray(1)
    val span = IntArray(3)
    val ms = LongArray(1)

    // Bad handle (0L)
    assertThrows(IllegalArgumentException::class.java) { Core.chunkerFeed(0L, direct, 0, 800, 0.1, piece) }
    assertThrows(IllegalArgumentException::class.java) { Core.chunkerCapture(0L, direct, 0, 800, level, piece) }
    assertThrows(IllegalArgumentException::class.java) { Core.chunkerFinish(0L, direct, false, span, ms, piece) }
    assertThrows(IllegalArgumentException::class.java) { Core.chunkerSpeechSpan(0L, false, span) }
    assertThrows(IllegalArgumentException::class.java) { Core.chunkerDescribe(0L) }
    assertThrows(IllegalArgumentException::class.java) { Core.piecesCount(0L) }

    // Non-direct buffer, out-of-range offset/count, start > end, undersized output buffer
    StreamChunker().use { c ->
      assertThrows(IllegalArgumentException::class.java) { c.feed(heap, 0, 800, 0.1) }
      assertThrows(IllegalArgumentException::class.java) { c.feed(direct, 1000, 800, 0.1) }
      assertThrows(IllegalArgumentException::class.java) { c.feed(direct, -1, 800, 0.1) }
      assertThrows(IllegalArgumentException::class.java) { c.capture(direct, 1200, 800) }
    }
    assertThrows(IllegalArgumentException::class.java) { Core.pcmToFloat(direct, 500, 100, directFloats(100)) }
    assertThrows(IllegalArgumentException::class.java) { Core.pcmToFloat(direct, 0, 200, directFloats(10)) }
    assertThrows(IllegalArgumentException::class.java) { Core.split(FloatBuffer.allocate(100), 100, false) }
    assertThrows(IllegalArgumentException::class.java) { Core.split(directFloats(100), 200, false) }
    assertThrows(IllegalArgumentException::class.java) { Core.wavEncode(directFloats(10), 20) }
  }

  // ─── StreamRunner orchestration tests (hints, language carry-over, cancel, NPU fallback, unload, logs) ───

  private class FakeStreamLib(override val processor: String) : SpeechLib {
    val events = mutableListOf<String>()
    val seenHints = mutableListOf<String?>()
    val seenLangs = mutableListOf<String?>()
    var replies = ArrayDeque<ByteArray?>()
    var detectedLang: String? = "en"
    var encMs = 210.0
    var decMs = 640.0
    var failsAtCall = -1
    private var callCount = 0
    private var nextHandle = 0L

    override fun load(file: String, threads: Int): Long { events += "load $file"; return ++nextHandle }
    override fun outOfMemory() = false
    override fun free(handle: Long) { events += "free $handle" }
    override fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long): ByteArray? =
      transcribe(handle, pcm, count, hints, job, null)
    override fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long, language: String?): ByteArray? {
      events += "${processor.lowercase()}:$handle"
      seenHints += hints?.toString(Charsets.UTF_8)
      seenLangs += language
      if (++callCount == failsAtCall) return null
      return if (replies.isEmpty()) "ok".toByteArray() else replies.removeFirst()
    }
    override fun abort(job: Long) { events += "abort $job" }
    override fun lastStatus() = "backend error"
    override fun lastDetectedLanguage() = detectedLang
    override fun lastEncMs() = encMs
    override fun lastDecMs() = decMs
  }

  private fun piece(i: Int, s0: Int, s1: Int, reason: CutReason = CutReason.PAUSE, ov: Boolean = false) =
    AudioPiece(i, s0 * RATE, s1 * RATE, directFloats(RATE * 2), ov, reason)

  @Test fun whisperCarriesDetectedLanguageAndHintsAcrossPiecesAndLogsTimingsWithoutWords() {
    val npu = FakeStreamLib("NPU")
    npu.detectedLang = "es"
    npu.replies.addLast("Abre AgentScreen.tsx.".toByteArray())
    npu.replies.addLast("Y mueve el composer.".toByteArray())
    val logs = mutableListOf<String>()
    var clock = 1000L
    val session = Session({ listOf(npu) }, { 4 }) { logs += it }
    val runner = StreamRunner(session, ModelPin.whisper, { File("whisper.gguf") }, "AgentScreen.tsx", job = 1, current = { 1 }, clockMs = { clock += 100; clock }, log = { logs += it })

    assertTrue(runner.processPiece(piece(0, 0, 14, CutReason.PAUSE)))
    val summary = runner.finish(piece(1, 14, 22, CutReason.STOP), 22_000L, "AgentScreen.tsx, Composer.tsx", { 420L }, 0L)!!

    assertEquals("Abre AgentScreen.tsx. Y mueve el composer.", summary.text)
    assertEquals(2, summary.pieces)
    assertFalse(summary.fellBack)
    // Piece 0 autodetected "es"; piece 1 carried "es"
    assertEquals(listOf(null, "es"), npu.seenLangs)
    // Hints passed to every piece (fresh hints on stop piece)
    assertEquals(listOf("AgentScreen.tsx", "AgentScreen.tsx, Composer.tsx"), npu.seenHints)
    // Logs contain per-piece & per-dictation timings and NEVER any spoken words
    assertTrue(logs.any { it.startsWith("piece: model=whisper i=0 range=0.00..14.00s reason=pause enc_ms=210.0 dec_ms=640.0") && "lang=es" in it })
    assertTrue(logs.any { it.startsWith("dictation: model=whisper path=stream audio=22.00s pieces=2 wait_after_stop_ms=420") })
    assertTrue(logs.none { "Abre" in it || "mueve" in it || "composer" in it })
  }

  @Test fun promptlessModelPassesNoHintsAndKeepsAutoLanguageWhenNoneReported() {
    val cpu = FakeStreamLib("CPU")
    cpu.detectedLang = null
    cpu.replies.addLast("Convert to GGUF.".toByteArray())
    cpu.replies.addLast("And quantize it.".toByteArray())
    val logs = mutableListOf<String>()
    val session = Session({ listOf(cpu) }, { 4 }) { logs += it }
    val runner = StreamRunner(session, ModelPin.nano, { File("nano.gguf") }, "GGUF", job = 1, current = { 1 }, clockMs = { 100L }, log = { logs += it })

    assertTrue(runner.processPiece(piece(0, 0, 13, CutReason.PAUSE)))
    val summary = runner.finish(piece(1, 13, 20, CutReason.STOP), 20_000L, "GGUF", { 300L }, 0L)!!
    assertEquals("Convert to GGUF and quantize it.", summary.text)
    assertEquals(listOf<String?>(null, null), cpu.seenHints)
    assertEquals(listOf<String?>(null, null), cpu.seenLangs)
  }

  @Test fun cancelMidDictationDiscardsQueuedPiecesAndReturnsNull() {
    val gpu = FakeStreamLib("GPU")
    gpu.replies.addLast("First piece.".toByteArray())
    gpu.replies.addLast("Second piece.".toByteArray())
    var activeJob = 7L
    val session = Session({ listOf(gpu) }, { 4 }) {}
    val runner = StreamRunner(session, ModelPin.whisper, { File("w.gguf") }, null, job = 7L, current = { activeJob }, clockMs = { 0L }, log = {})

    assertTrue(runner.processPiece(piece(0, 0, 14)))
    activeJob = 0L // user tapped cancel!
    assertFalse(runner.processPiece(piece(1, 14, 28)))
    assertNull(runner.finish(piece(2, 28, 35, CutReason.STOP), 35_000L, null, { 0L }, 0L))
    // Only piece 0 ever reached transcribe; pieces 1 & 2 were skipped cleanly
    assertEquals(1, gpu.events.count { it.startsWith("gpu:") })
  }

  @Test fun npuFailureOnPiece1FallsBackWithoutDuplicatingOrLosingPiece0AndNextDictationRetriesNpu() {
    val npu = FakeStreamLib("NPU")
    npu.failsAtCall = 2 // piece 0 succeeds on NPU, piece 1 fails on NPU!
    npu.replies.addLast("First sentence.".toByteArray())
    npu.replies.addLast("Next dictation.".toByteArray())
    val gpu = FakeStreamLib("GPU")
    gpu.replies.addLast("Second sentence.".toByteArray())
    gpu.replies.addLast("Third sentence.".toByteArray())
    val session = Session({ listOf(npu, gpu) }, { 4 }) {}
    val file = { File("whisper.gguf") }
    val run1 = StreamRunner(session, ModelPin.whisper, file, null, job = 1, current = { 1 }, clockMs = { 0L }, log = {})

    assertTrue(run1.processPiece(piece(0, 0, 14, CutReason.PAUSE)))
    assertTrue(run1.processPiece(piece(1, 14, 28, CutReason.PAUSE)))
    val s1 = run1.finish(piece(2, 28, 36, CutReason.STOP), 36_000L, null, { 200L }, 0L)!!

    assertEquals("First sentence. Second sentence. Third sentence.", s1.text)
    assertEquals(3, s1.pieces)
    assertTrue(s1.fellBack)
    // Piece 0 ran on NPU; piece 1 failed NPU -> fell back to GPU; piece 2 stayed on GPU without reloading NPU!
    assertEquals(listOf("load whisper.gguf", "npu:1", "npu:1", "free 1"), npu.events)
    assertEquals(listOf("load whisper.gguf", "gpu:1", "gpu:1"), gpu.events)

    // Next dictation tries NPU again!
    val run2 = StreamRunner(session, ModelPin.whisper, file, null, job = 2, current = { 2 }, clockMs = { 0L }, log = {})
    val s2 = run2.finish(piece(0, 0, 5, CutReason.STOP), 5_000L, null, { 100L }, 0L)!!
    assertEquals("Next dictation.", s2.text)
    assertFalse(s2.fellBack)
    assertEquals(listOf("load whisper.gguf", "npu:2"), npu.events.takeLast(2))
  }

  @Test fun modelDeletedMidRecordingFailsCleanlyWithNoModel() {
    val gpu = FakeStreamLib("GPU")
    var modelPresent = true
    val session = Session({ listOf(gpu) }, { 4 }) {}
    val runner = StreamRunner(session, ModelPin.whisper, { if (modelPresent) File("w.gguf") else null }, null, job = 1, current = { 1 }, clockMs = { 0L }, log = {})

    assertTrue(runner.processPiece(piece(0, 0, 14)))
    // Model unloaded & deleted mid-recording
    session.free()
    modelPresent = false
    assertFalse(runner.processPiece(piece(1, 14, 28)))
    val err = assertThrows(EngineError::class.java) {
      runner.finish(piece(2, 28, 34, CutReason.STOP), 34_000L, null, { 0L }, 0L)
    }
    assertEquals("noModel", err.code)
  }

  @Test fun streamingOffBatchCarriesLanguageMergesPausesLogsStopPathAndHandlesCancel() {
    val gpu = FakeStreamLib("GPU")
    gpu.detectedLang = "en"
    gpu.replies.addLast("Check systemctl status.".toByteArray())
    gpu.replies.addLast("For the GPU service.".toByteArray())
    val logs = mutableListOf<String>()
    val session = Session({ listOf(gpu) }, { 4 }) { logs += it }
    val runner = StreamRunner(session, ModelPin.whisper, { File("whisper.gguf") }, "systemctl", job = 1, current = { 1 }, clockMs = { 50L }, log = { logs += it }, pathLabel = "stop")

    val pieces = listOf(piece(0, 0, 14, CutReason.PAUSE), piece(1, 14, 34, CutReason.STOP))
    val summary = runner.transcribeBatch(pieces, 34_000L, "systemctl", { 1200L }, 0L)!!
    assertEquals("Check systemctl status for the GPU service.", summary.text)
    assertEquals(2, summary.pieces)
    assertEquals(listOf(null, "en"), gpu.seenLangs)
    assertEquals(listOf("systemctl", "systemctl"), gpu.seenHints)
    assertTrue(logs.any { it.startsWith("dictation: model=whisper path=stop audio=34.00s pieces=2 wait_after_stop_ms=1200") })

    // Cancel mid-batch stops before piece 1
    var activeJob = 2L
    val gpu2 = FakeStreamLib("GPU")
    gpu2.replies.addLast("First.".toByteArray())
    gpu2.replies.addLast("Second.".toByteArray())
    val session2 = Session({ listOf(gpu2) }, { 4 }) {}
    val runner2 = StreamRunner(session2, ModelPin.whisper, { File("whisper.gguf") }, null, job = 2L, current = {
      if (gpu2.events.count { it.startsWith("gpu:") } >= 1) activeJob = 0L
      activeJob
    }, clockMs = { 0L }, log = {}, pathLabel = "stop")
    assertNull(runner2.transcribeBatch(pieces, 34_000L, null, { 0L }, 0L))
    assertEquals(1, gpu2.events.count { it.startsWith("gpu:") })
  }

  @Test fun cohere2bStreamsPiecesOnNpuWithVocabHintsAutoLanguageAndCpuFallback() {
    val npu = FakeStreamLib("NPU")
    npu.detectedLang = null
    npu.encMs = 640.0
    npu.decMs = 520.0
    npu.replies.addLast("Convert the checkpoint to GGUF.".toByteArray())
    npu.replies.addLast("And quantize it to Q8.".toByteArray())
    val cpu = FakeStreamLib("CPU")
    cpu.detectedLang = null
    val logs = mutableListOf<String>()
    val session = Session({ listOf(npu, cpu) }, { 6 }) { logs += it }
    val runner = StreamRunner(session, ModelPin.cohere2b, { File("cohere2b.gguf") }, "GGUF, Q8", job = 1, current = { 1 }, clockMs = { 100L }, log = { logs += it })

    assertTrue(runner.processPiece(piece(0, 0, 14, CutReason.PAUSE)))
    val summary = runner.finish(piece(1, 14, 24, CutReason.STOP), 24_000L, "GGUF, Q8, ModelPin.kt", { 850L }, 0L)!!

    assertEquals("Convert the checkpoint to GGUF and quantize it to Q8.", summary.text)
    assertEquals(2, summary.pieces)
    assertFalse(summary.fellBack)
    assertEquals(listOf("GGUF, Q8", "GGUF, Q8, ModelPin.kt"), npu.seenHints)
    assertEquals(listOf<String?>(null, null), npu.seenLangs)
    assertTrue(logs.any { it.startsWith("piece: model=cohere2b i=0 range=0.00..14.00s reason=pause enc_ms=640.0 dec_ms=520.0") })
    assertTrue(logs.any { it.startsWith("dictation: model=cohere2b path=stream audio=24.00s pieces=2 wait_after_stop_ms=850") })
    assertTrue(logs.none { "Convert" in it || "quantize" in it })
  }
}
