package dev.azaeldrm.roar

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.locks.LockSupport

/** What a recording gave: single-shot samples (< 12 s or no pauses), streamed pieces with an optional tail, or why
 * there are none. */
internal sealed interface Take {
  /** Single-shot recording (< 12 s or no background cuts). [ms]: speech and margins without trailing zeros. */
  class Speech(val pcm: FloatBuffer, val ms: Long) : Take
  /** Long recording with >= 1 piece already sent to the recorder's `onPiece` callback. [tail] is null when the trailing
   * audio after the last cut held no speech. */
  class Streamed(val tail: AudioPiece?, val ms: Long) : Take
  /** Live-text recording whose audio was fed directly to a [LiveSession]. */
  class Live(val ms: Long) : Take
  data object Silent : Take
  data object Muted : Take
  data object Cancelled : Take
}

/** Thin abstraction over Android's `AudioRecord` so recording lifecycle and read-loop edge cases run under JVM tests. */
internal interface AudioInput {
  val isInitialized: Boolean
  val isRecording: Boolean
  fun startRecording()
  /** Reads up to [maxBytes] into [dest]. Returns >= 0 bytes read, or a negative error code. */
  fun read(dest: ByteBuffer, maxBytes: Int): Int
  fun stop()
  fun release()
}

/**
 * Pure-Kotlin recording lifecycle and capture loop used by [Recorder]: guarantees [AudioInput.release] on every failure
 * path from open through the read loop, tolerates bounded 0-byte reads without busy-spinning or hanging forever, and
 * exposes [requestFinish] + [awaitRelease] so `stop()` stops the mic immediately while a subsequent `start()`/`close()`
 * waits briefly for release.
 */
internal class RecorderRunner(
  val pin: ModelPin,
  private val openAudio: () -> AudioInput,
  private val onLevel: (Float, Long) -> Unit,
  private val onPiece: (AudioPiece) -> Unit,
  private val cpuOnly: Boolean = false,
  private val onThreadStart: () -> Unit = {},
  private val allocatePcm: (Int) -> ByteBuffer = { ByteBuffer.allocateDirect(it).order(ByteOrder.nativeOrder()) },
  private val createChunker: (Int) -> StreamChunker = { StreamChunker(minMs = it) },
  private val spawnThread: (Runnable) -> Thread = { Thread(it, "roar recording").apply { start() } },
  private val pauseOnZeroRead: () -> Unit = { LockSupport.parkNanos(5_000_000L) },
  private val maxZeroReads: Int = 200,
  private val live: LiveSession? = null,
  private val onReady: () -> Unit = {},
  private val liveFeed: ((ByteBuffer, Int, Int) -> LiveSession.Fed?)? = live?.let { s -> { pcm, off, cnt -> s.feed(pcm, off, cnt) } },
) {
  @Volatile private var finishing = false
  @Volatile private var cancelled = false
  /** After [finish]: the chunker's one-line account of its cuts (or why there were none). */
  @Volatile var streamNote: String? = null
    private set
  @Volatile private var thread: Thread? = null
  private var take: Take? = null
  private var failure: Throwable? = null
  private val lock = Object()
  private val released = CountDownLatch(1)

  /** Opens the audio input and starts the recording thread, releasing the input if any startup step fails. */
  fun start() {
    val record = openAudio()
    var handoffToThread = false
    try {
      if (!record.isInitialized) error("Microphone unavailable")
      record.startRecording()
      if (!record.isRecording) error("Microphone unavailable")
      thread = spawnThread {
        val result = try { record(record) } catch (e: Throwable) { failure = e; null }
        synchronized(lock) { take = result ?: Take.Cancelled; lock.notifyAll() }
      }
      handoffToThread = true
    } finally {
      if (!handoffToThread) {
        stopAndRelease(record)
        released.countDown()
      }
    }
  }

  /** Tells the recording loop to exit immediately without waiting for `stopper`. */
  fun requestFinish() {
    finishing = true
  }

  /** Stops recording and gives what was heard; blocks until the recorder has stopped. */
  fun finish(): Take {
    finishing = true
    synchronized(lock) { while (take == null) lock.wait() }
    failure?.let { throw it }
    return take!!
  }

  /** Waits up to [timeoutMs] for the recording thread to release the audio input. */
  fun awaitRelease(timeoutMs: Long) {
    if (timeoutMs <= 0L) return
    val t = thread ?: return
    if (t === Thread.currentThread()) return
    try {
      released.await(timeoutMs, TimeUnit.MILLISECONDS)
    } catch (_: InterruptedException) {
      Thread.currentThread().interrupt()
    }
  }

  /** Stops recording and keeps nothing, optionally waiting up to [awaitReleaseMs] for the audio input to release. */
  fun cancel(awaitReleaseMs: Long = 0L) {
    cancelled = true
    awaitRelease(awaitReleaseMs)
  }

  /** Whether [cancel] came, even after the recording had already stopped. */
  val wasCancelled: Boolean get() = cancelled

  private fun stopAndRelease(record: AudioInput) {
    try {
      runCatching { if (record.isRecording) record.stop() }
    } finally {
      runCatching { record.release() }
    }
  }

  private fun record(record: AudioInput): Take {
    var releasedInLoop = false
    try {
      onThreadStart()
      val capBytes = CAP_SAMPLES * 2
      val blockBytes = (RATE / 20) * 2 // 50 ms in bytes: the level ~20 times a second
      val pcm = allocatePcm(capBytes)
      var byteOffset = 0
      var consecutiveZeroReads = 0
      if (liveFeed != null) {
        try {
          while (!finishing && !cancelled && byteOffset < capBytes) {
            val toRead = minOf(blockBytes, capBytes - byteOffset)
            pcm.limit(byteOffset + toRead).position(byteOffset)
            val slice = pcm.slice().order(ByteOrder.nativeOrder())
            pcm.clear()
            val bytesRead = record.read(slice, toRead)
            check(bytesRead >= 0) { "Microphone read failed ($bytesRead)" }
            val samplesRead = bytesRead / 2
            if (samplesRead == 0) {
              if (++consecutiveZeroReads > maxZeroReads) error("Microphone read stalled")
              pauseOnZeroRead()
              continue
            }
            consecutiveZeroReads = 0
            val sampleOffset = byteOffset / 2
            byteOffset += samplesRead * 2
            val fed = liveFeed.invoke(pcm, sampleOffset, samplesRead) ?: break
            if (fed.muted) return Take.Muted
            if (fed.ready && !cancelled) onReady()
            onLevel(fed.level, (byteOffset / 2).toLong() * 1000L / RATE)
          }
        } finally {
          stopAndRelease(record)
          releasedInLoop = true
          released.countDown()
        }
        return if (cancelled) Take.Cancelled else Take.Live((byteOffset / 2).toLong() * 1000L / RATE)
      }
      return createChunker(if (cpuOnly) 30_000 else 12_000).use { chunker ->
        try {
          while (!finishing && !cancelled && byteOffset < capBytes) {
            val toRead = minOf(blockBytes, capBytes - byteOffset)
            // Slice at the current offset so AudioRecord writes into the right slot whether or not a device honours position.
            pcm.limit(byteOffset + toRead).position(byteOffset)
            val slice = pcm.slice().order(ByteOrder.nativeOrder())
            pcm.clear()
            val bytesRead = record.read(slice, toRead)
            check(bytesRead >= 0) { "Microphone read failed ($bytesRead)" }
            val samplesRead = bytesRead / 2
            if (samplesRead == 0) {
              if (++consecutiveZeroReads > maxZeroReads) error("Microphone read stalled")
              pauseOnZeroRead()
              continue
            }
            consecutiveZeroReads = 0
            val sampleOffset = byteOffset / 2
            byteOffset += samplesRead * 2
            when (val captured = chunker.capture(pcm, sampleOffset, samplesRead)) {
              StreamChunker.CaptureResult.Muted -> return Take.Muted
              is StreamChunker.CaptureResult.Level -> {
                if (captured.piece != null && !cancelled) onPiece(captured.piece)
                onLevel(captured.level, (byteOffset / 2).toLong() * 1000L / RATE)
              }
            }
          }
        } finally {
          stopAndRelease(record)
          releasedInLoop = true
          released.countDown()
        }
        if (cancelled) return Take.Cancelled
        val done = chunker.finish(pcm, pin.strict)
        streamNote = chunker.describe()
        when (done) {
          StreamChunker.FinishResult.Silent -> Take.Silent
          is StreamChunker.FinishResult.Single -> Take.Speech(done.pcm, done.audioMs)
          is StreamChunker.FinishResult.Streamed -> Take.Streamed(done.tail, done.audioMs)
        }
      }
    } finally {
      if (!releasedInLoop) {
        stopAndRelease(record)
        released.countDown()
      }
    }
  }
}
