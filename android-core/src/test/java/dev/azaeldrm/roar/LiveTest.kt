package dev.azaeldrm.roar

import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.PI
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

/** Pure-Kotlin & host JNI tests for [LiveSession] and [RecorderRunner] live/non-live modes. */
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

  private class ScriptedAudioInput(private val pcm: ShortArray, private val onFedSamples: (Int) -> Unit = {}) : AudioInput {
    override val isInitialized = true
    @Volatile override var isRecording = false
    @Volatile var pos = 0
    val released = CountDownLatch(1)

    override fun startRecording() { isRecording = true }
    override fun read(dest: java.nio.ByteBuffer, maxBytes: Int): Int {
      val rem = pcm.size - pos
      if (rem <= 0) {
        Thread.sleep(5)
        return 0
      }
      val n = minOf(rem, maxBytes / 2)
      for (i in 0 until n) dest.putShort(i * 2, pcm[pos + i])
      pos += n
      onFedSamples(pos)
      return n * 2
    }
    override fun stop() { isRecording = false }
    override fun release() { released.countDown() }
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

  @Test fun liveSessionBoundsAcceptRouteAndClosedNoOps() {
    val live = LiveSession("hint", "en", false)
    val s = ShortArray(100)
    val f = FloatArray(100)
    assertThrows(IllegalArgumentException::class.java) { live.feed(s, -1, 10) }
    assertThrows(IllegalArgumentException::class.java) { live.feed(s, 50, 60) }
    assertThrows(IllegalArgumentException::class.java) { live.feed(f, -1, 10) }
    assertThrows(IllegalArgumentException::class.java) { live.feed(f, 50, 60) }

    // Feed speech, pull a job, verify accept() takes roar_route (0=AUTO, 1=NPU, 2=GPU, 3=CPU).
    val tone = toneShorts(2_500)
    live.feed(tone, 0, tone.size)
    val job = live.nextJob()
    assertNotNull(job)
    live.accept("hello world", "en", 12.0, Route.NPU)
    val update = live.text()
    assertNotNull(update)
    assertTrue(update!!.partial.isNotEmpty() || update.committed.isNotEmpty())

    assertNotNull(live.finish(null))
    assertNull(live.finish(null))
    assertNull(live.feed(s, 0, s.size))
    assertNull(live.feed(f, 0, f.size))
    live.close()
    live.close() // idempotent
    assertNull(live.feed(s, 0, s.size))
    assertNull(live.nextJob())
    assertNull(live.text())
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
