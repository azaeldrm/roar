package dev.azaeldrm.roar

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.PI
import kotlin.math.sin
import kotlin.math.sqrt
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class RecorderLoopTest {
  private class FakeAudioInput(
    override var isInitialized: Boolean = true,
    override var isRecording: Boolean = false,
    private val onStartRecording: () -> Unit = {},
    private val onRead: (ByteBuffer, Int) -> Int = { _, _ -> 0 },
  ) : AudioInput {
    val startCount = AtomicInteger(0)
    val stopCount = AtomicInteger(0)
    val releaseCount = AtomicInteger(0)

    override fun startRecording() {
      startCount.incrementAndGet()
      onStartRecording()
      isRecording = true
    }

    override fun read(dest: ByteBuffer, maxBytes: Int): Int = onRead(dest, maxBytes)

    override fun stop() {
      stopCount.incrementAndGet()
      isRecording = false
    }

    override fun release() {
      releaseCount.incrementAndGet()
    }
  }

  private fun writeToneBlock(dest: ByteBuffer, sampleStart: Int, samples: Int, rms: Double = 0.12) {
    val amp = (rms * sqrt(2.0) * 32768.0).coerceAtMost(32767.0)
    for (i in 0 until samples) {
      val s = (sin(2.0 * PI * 440.0 * (sampleStart + i) / RATE) * amp).toInt().toShort()
      dest.putShort(i * 2, s)
    }
  }

  @Test fun releasesAudioInputOnEveryFailurePathFromOpenThroughPreLoopSetup() {
    // 1. Not initialized after build()
    val uninit = FakeAudioInput(isInitialized = false)
    assertThrows(IllegalStateException::class.java) {
      RecorderRunner(ModelPin.whisper, { uninit }, { _, _ -> }, {}).start()
    }
    assertEquals(1, uninit.releaseCount.get())

    // 2. startRecording() throws
    val failStart = FakeAudioInput(onStartRecording = { throw IllegalStateException("audio server dead") })
    assertThrows(IllegalStateException::class.java) {
      RecorderRunner(ModelPin.whisper, { failStart }, { _, _ -> }, {}).start()
    }
    assertEquals(1, failStart.releaseCount.get())

    // 3. recordingState != RECORDSTATE_RECORDING after startRecording()
    val notRecording = object : AudioInput {
      override val isInitialized = true
      override val isRecording = false
      val released = AtomicInteger(0)
      override fun startRecording() {}
      override fun read(dest: ByteBuffer, maxBytes: Int) = 0
      override fun stop() {}
      override fun release() { released.incrementAndGet() }
    }
    assertThrows(IllegalStateException::class.java) {
      RecorderRunner(ModelPin.whisper, { notRecording }, { _, _ -> }, {}).start()
    }
    assertEquals(1, notRecording.released.get())

    // 4. Thread.start() throws after startRecording() succeeded
    val failThread = FakeAudioInput()
    assertThrows(OutOfMemoryError::class.java) {
      RecorderRunner(
        pin = ModelPin.whisper,
        openAudio = { failThread },
        onLevel = { _, _ -> },
        onPiece = {},
        spawnThread = { throw OutOfMemoryError("cannot create thread") },
      ).start()
    }
    assertEquals(1, failThread.stopCount.get())
    assertEquals(1, failThread.releaseCount.get())

    // 5. ByteBuffer.allocateDirect throws inside recording thread before read loop
    val failAlloc = FakeAudioInput()
    val runnerAlloc = RecorderRunner(
      pin = ModelPin.whisper,
      openAudio = { failAlloc },
      onLevel = { _, _ -> },
      onPiece = {},
      allocatePcm = { throw OutOfMemoryError("direct buffer oom") },
    )
    runnerAlloc.start()
    assertThrows(OutOfMemoryError::class.java) { runnerAlloc.finish() }
    assertEquals(1, failAlloc.stopCount.get())
    assertEquals(1, failAlloc.releaseCount.get())

    // 6. StreamChunker creation throws inside recording thread before read loop
    val failChunker = FakeAudioInput()
    val runnerChunker = RecorderRunner(
      pin = ModelPin.whisper,
      openAudio = { failChunker },
      onLevel = { _, _ -> },
      onPiece = {},
      createChunker = { throw RuntimeException("chunker init failed") },
    )
    runnerChunker.start()
    assertThrows(RuntimeException::class.java) { runnerChunker.finish() }
    assertEquals(1, failChunker.stopCount.get())
    assertEquals(1, failChunker.releaseCount.get())
  }

  @Test fun zeroByteReadsAreToleratedBrieflyThenBoundedAndNegativeReadFailsAndReleases() {
    // 1. Transient 0-byte reads followed by real speech succeed without error.
    val calls = AtomicInteger(0)
    val pauses = AtomicInteger(0)
    val enoughAudio = CountDownLatch(1)
    var samplePos = 0
    val transientZero = FakeAudioInput(onRead = { dest, maxBytes ->
      val c = calls.incrementAndGet()
      if (c <= 4) {
        0
      } else {
        val samples = minOf(maxBytes / 2, RATE / 20)
        writeToneBlock(dest, samplePos, samples)
        samplePos += samples
        if (samplePos >= RATE) enoughAudio.countDown()
        samples * 2
      }
    })
    val runnerOk = RecorderRunner(
      pin = ModelPin.whisper,
      openAudio = { transientZero },
      onLevel = { _, _ -> },
      onPiece = {},
      pauseOnZeroRead = { pauses.incrementAndGet() },
      maxZeroReads = 10,
    )
    runnerOk.start()
    assertTrue(enoughAudio.await(5, TimeUnit.SECONDS))
    val got = runnerOk.finish()
    assertTrue("Expected Take.Speech but got $got", got is Take.Speech)
    assertEquals(4, pauses.get())
    assertEquals(1, transientZero.stopCount.get())
    assertEquals(1, transientZero.releaseCount.get())

    // 2. Endless 0-byte reads do not busy-loop or hang forever; bounded and release cleanly.
    val stuckPauses = AtomicInteger(0)
    val stuckReleased = CountDownLatch(1)
    val stuckInput = object : AudioInput {
      override val isInitialized = true
      override var isRecording = false
      val stopCount = AtomicInteger(0)
      val releaseCount = AtomicInteger(0)
      override fun startRecording() { isRecording = true }
      override fun read(dest: ByteBuffer, maxBytes: Int) = 0
      override fun stop() { stopCount.incrementAndGet(); isRecording = false }
      override fun release() { releaseCount.incrementAndGet(); stuckReleased.countDown() }
    }
    val runnerStuck = RecorderRunner(
      pin = ModelPin.whisper,
      openAudio = { stuckInput },
      onLevel = { _, _ -> },
      onPiece = {},
      pauseOnZeroRead = { stuckPauses.incrementAndGet() },
      maxZeroReads = 5,
    )
    runnerStuck.start()
    assertTrue("Stalled 0-byte read loop must terminate on its own without hanging", stuckReleased.await(5, TimeUnit.SECONDS))
    val stalledErr = assertThrows(IllegalStateException::class.java) { runnerStuck.finish() }
    assertTrue(stalledErr.message.orEmpty().contains("stalled"))
    assertEquals(5, stuckPauses.get())
    assertEquals(1, stuckInput.stopCount.get())
    assertEquals(1, stuckInput.releaseCount.get())

    // 3. Negative read error code fails immediately and releases AudioRecord.
    val errReleased = CountDownLatch(1)
    val errInput = object : AudioInput {
      override val isInitialized = true
      override var isRecording = false
      val stopCount = AtomicInteger(0)
      val releaseCount = AtomicInteger(0)
      override fun startRecording() { isRecording = true }
      override fun read(dest: ByteBuffer, maxBytes: Int) = -6
      override fun stop() { stopCount.incrementAndGet(); isRecording = false }
      override fun release() { releaseCount.incrementAndGet(); errReleased.countDown() }
    }
    val runnerErr = RecorderRunner(
      pin = ModelPin.whisper,
      openAudio = { errInput },
      onLevel = { _, _ -> },
      onPiece = {},
    )
    runnerErr.start()
    assertTrue(errReleased.await(5, TimeUnit.SECONDS))
    val negErr = assertThrows(IllegalStateException::class.java) { runnerErr.finish() }
    assertTrue(negErr.message.orEmpty().contains("-6"))
    assertEquals(1, errInput.stopCount.get())
    assertEquals(1, errInput.releaseCount.get())
  }
}
