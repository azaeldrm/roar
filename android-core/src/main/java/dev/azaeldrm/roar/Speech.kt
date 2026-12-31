package dev.azaeldrm.roar

import java.lang.ref.Reference
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

internal const val RATE = 16_000
/** The longest recording: the box's timer stops at 1:00. */
internal const val CAP_SAMPLES = RATE * 60
/** Shortest buffer handed to transcribe.cpp: Whisper wants a second or more, padded with zeros after the speech. */
internal const val MIN_PAD_SAMPLES = RATE + RATE / 10
/** Maximum single-piece duration (30 s): above this, a finished recording splits at pauses so Whisper never drops sentences. */
internal const val MAX_PIECE_SAMPLES = RATE * 30

/** Allocates a zero-initialized direct [FloatBuffer] in native byte order holding [samples] floats. */
internal fun directFloats(samples: Int): FloatBuffer =
  ByteBuffer.allocateDirect(samples * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()

/** Why a streaming piece ended, for the roar log. */
internal enum class CutReason(val label: String) {
  PAUSE("pause"),
  EDGE("edge"),
  STOP("stop");

  companion object {
    fun fromNative(code: Int): CutReason = when (code) {
      0 -> PAUSE
      1 -> EDGE
      else -> STOP
    }
  }
}

/** One piece cut from an ongoing or offline recording (16 kHz mono float in a direct [FloatBuffer], padded to >= 1.1 s).
 * [hasOverlap] is true when this piece starts 1 s before the previous piece's end (after a 30 s edge cut). */
internal class AudioPiece(
  val index: Int,
  val startSample: Int,
  val endSample: Int,
  val pcm: FloatBuffer,
  val hasOverlap: Boolean,
  val reason: CutReason,
)

/** Thin Kotlin wrapper owning a native `roar_chunker` handle from [Core]. Always close via [use] or [close]. */
internal class StreamChunker(minMs: Int = 12_000) : AutoCloseable {
  sealed interface FinishResult {
    data object Silent : FinishResult
    /** No background chunks were emitted (< 12 s or no pauses before stop): single-shot path. */
    class Single(val pcm: FloatBuffer, val audioMs: Long) : FinishResult
    /** One or more background pieces were already emitted; [tail] is null when the trailing audio is silent. */
    class Streamed(val tail: AudioPiece?, val audioMs: Long) : FinishResult
  }

  sealed interface CaptureResult {
    class Level(val level: Float, val piece: AudioPiece?) : CaptureResult
    data object Muted : CaptureResult
  }

  private var handle: Long = Core.chunkerCreate(minMs)
  private val pieceBuf = IntArray(5)
  private val levelBuf = FloatArray(1)
  private val spanBuf = IntArray(3)
  private val audioMsBuf = LongArray(1)

  private fun requireOpen(): Long {
    val h = handle
    check(h != 0L) { "StreamChunker is closed" }
    return h
  }

  /** Feeds `pcm[offset, offset + count)` (int16 little-endian direct buffer) with known [rms]; returns a cut piece or null. */
  fun feed(pcm: ByteBuffer, offset: Int, count: Int, rms: Double): AudioPiece? {
    val h = requireOpen()
    if (!Core.chunkerFeed(h, pcm, offset, count, rms, pieceBuf)) return null
    return extractPiece(pcm, pieceBuf)
  }

  /** Measures and feeds one live microphone block `pcm[offset, offset + count)` in a single JNI call. */
  fun capture(pcm: ByteBuffer, offset: Int, count: Int): CaptureResult {
    val h = requireOpen()
    return when (Core.chunkerCapture(h, pcm, offset, count, levelBuf, pieceBuf)) {
      0 -> CaptureResult.Level(levelBuf[0], null)
      1 -> CaptureResult.Level(levelBuf[0], extractPiece(pcm, pieceBuf))
      2 -> CaptureResult.Muted
      else -> error("Unexpected chunkerCapture status")
    }
  }

  /** Ends the recording and returns [FinishResult.Silent], [FinishResult.Single], or [FinishResult.Streamed]. */
  fun finish(pcm: ByteBuffer, strict: Boolean): FinishResult {
    val h = requireOpen()
    return when (val kind = Core.chunkerFinish(h, pcm, strict, spanBuf, audioMsBuf, pieceBuf)) {
      0 -> FinishResult.Silent
      1 -> FinishResult.Single(pcmToFloat(pcm, spanBuf[0], spanBuf[1]), audioMsBuf[0])
      2 -> {
        val tail = if (spanBuf[2] != 0) extractPiece(pcm, pieceBuf) else null
        FinishResult.Streamed(tail, audioMsBuf[0])
      }
      else -> error("Unexpected chunkerFinish kind: $kind")
    }
  }

  /** Speech span `[start, end)` for the whole recording (for keeping a failed recording), or null if nothing was recorded. */
  fun speechSpan(strict: Boolean): IntRange? {
    val h = requireOpen()
    if (!Core.chunkerSpeechSpan(h, strict, spanBuf)) return null
    return spanBuf[0] until spanBuf[1]
  }

  /** One-line log description of cuts (or why none fired). */
  fun describe(): String = Core.chunkerDescribe(requireOpen())

  override fun close() {
    val h = handle
    if (h != 0L) {
      handle = 0L
      Core.chunkerFree(h)
    }
  }

  private fun extractPiece(pcm: ByteBuffer, info: IntArray): AudioPiece =
    AudioPiece(info[0], info[1], info[2], pcmToFloat(pcm, info[1], info[2]), info[3] != 0, CutReason.fromNative(info[4]))

  companion object {
    /** Converts int16 little-endian `pcm[start, end)` to a direct [FloatBuffer], zero-padded to at least [MIN_PAD_SAMPLES]. */
    fun pcmToFloat(pcm: ByteBuffer, start: Int, end: Int): FloatBuffer {
      val kept = maxOf(0, end - start)
      val out = directFloats(maxOf(kept, MIN_PAD_SAMPLES))
      Core.pcmToFloat(pcm, start, end, out)
      return out
    }
  }
}

/** Splits a finished recording ([audio], 16 kHz mono direct [FloatBuffer]) into `<= 30 s` pieces via [Core.split].
 * Recordings of 30 s or less stay one uncopied piece. */
internal fun splitOffline(audio: FloatBuffer, strict: Boolean = false): List<AudioPiece> {
  val count = audio.capacity()
  if (count <= MAX_PIECE_SAMPLES) {
    return listOf(AudioPiece(0, 0, count, audio, hasOverlap = false, reason = CutReason.STOP))
  }
  val handle = Core.split(audio, count, strict)
  try {
    val n = Core.piecesCount(handle)
    val info = IntArray(5)
    val out = ArrayList<AudioPiece>(n)
    for (i in 0 until n) {
      val samples = Core.piecesGet(handle, i, info)
      val buf = directFloats(samples)
      Core.piecesCopy(handle, i, buf)
      out += AudioPiece(info[0], info[1], info[2], buf, info[3] != 0, CutReason.fromNative(info[4]))
    }
    return out
  } finally {
    Core.piecesFree(handle)
    Reference.reachabilityFence(audio)
  }
}

/** Joins consecutive piece texts via [Core.mergeTexts] (overlap alignment and mid-sentence thinking-pause repair). */
internal fun mergeChunkTexts(prev: String, next: String, hasOverlap: Boolean, hints: String? = null): String =
  Core.mergeTexts(
    prev.toByteArray(Charsets.UTF_8),
    next.toByteArray(Charsets.UTF_8),
    hasOverlap,
    hints?.toByteArray(Charsets.UTF_8),
  ).toString(Charsets.UTF_8)

/**
 * Thread-safe Kotlin wrapper owning a native `roar_live` handle from [Core].
 * One lock guards `feed`, `finish`, `next`, `audio`, `accept`, `text`, and [close]; it is never held while an engine
 * transcribes. Free on the speech worker thread via [close].
 */
internal class LiveSession(
  hints: String? = null,
  language: String? = null,
  strict: Boolean = false,
) : AutoCloseable {
  class Fed(val level: Float, val muted: Boolean, val ready: Boolean)
  class Finish(val kind: Int, val audioMs: Long)
  class Job(
    val finalPhrase: Boolean,
    val startSample: Int,
    val endSample: Int,
    val pcm: FloatBuffer,
    val hints: String?,
    val language: String?,
  )
  class Update(
    val committed: String,
    val partial: String,
    val language: String?,
    val changed: Boolean,
    val done: Boolean,
  )

  private val lock = Any()
  private var handle: Long = Core.liveCreate(
    hints?.toByteArray(Charsets.UTF_8),
    language?.toByteArray(Charsets.UTF_8),
    strict,
  )
  private val levelBuf = FloatArray(1)
  private val fedOutBuf = IntArray(2)
  private val audioMsBuf = LongArray(1)
  private val jobInfoBuf = IntArray(4)
  private val jobMetaBuf = arrayOfNulls<ByteArray>(2)
  private val textBuf = arrayOfNulls<ByteArray>(3)
  private val flagsBuf = IntArray(2)

  /** Feeds int16 PCM samples; returns null once finished or closed. */
  fun feed(samples: ShortArray, offset: Int = 0, count: Int = samples.size - offset): Fed? = synchronized(lock) {
    val h = handle
    if (h == 0L) return null
    if (!Core.liveFeed(h, samples, offset, count, levelBuf, fedOutBuf)) return null
    Fed(levelBuf[0], fedOutBuf[0] != 0, fedOutBuf[1] != 0)
  }

  /** Feeds float PCM samples; returns null once finished or closed. */
  fun feed(samples: FloatArray, offset: Int = 0, count: Int = samples.size - offset): Fed? = synchronized(lock) {
    val h = handle
    if (h == 0L) return null
    if (!Core.liveFeedFloat(h, samples, offset, count, levelBuf, fedOutBuf)) return null
    Fed(levelBuf[0], fedOutBuf[0] != 0, fedOutBuf[1] != 0)
  }

  /** Feeds int16 PCM samples from a direct [ByteBuffer]; returns null once finished or closed. */
  fun feed(pcm: ByteBuffer, offset: Int, count: Int): Fed? = synchronized(lock) {
    val h = handle
    if (h == 0L) return null
    if (!Core.liveFeedBuffer(h, pcm, offset, count, levelBuf, fedOutBuf)) return null
    Fed(levelBuf[0], fedOutBuf[0] != 0, fedOutBuf[1] != 0)
  }

  /** Ends the audio stream. [hints] replaces earlier hints for remaining jobs; null keeps them. Returns null if already finished or closed. */
  fun finish(hints: String?): Finish? {
    val hintBytes = hints?.toByteArray(Charsets.UTF_8)
    return synchronized(lock) {
      val h = handle
      if (h == 0L) return null
      val kind = Core.liveFinish(h, hintBytes, audioMsBuf)
      if (kind < 0) null else Finish(kind, audioMsBuf[0])
    }
  }

  /** Claims the next due job and copies its padded audio, or returns null when nothing is due or closed. */
  fun nextJob(): Job? {
    val finalPhrase: Boolean
    val start: Int
    val end: Int
    val samples: Int
    val hints: String?
    val language: String?
    synchronized(lock) {
      val h = handle
      if (h == 0L) return null
      if (!Core.liveNext(h, jobInfoBuf, jobMetaBuf)) return null
      finalPhrase = jobInfoBuf[0] != 0
      start = jobInfoBuf[1]
      end = jobInfoBuf[2]
      samples = jobInfoBuf[3]
      hints = jobMetaBuf[0]?.toString(Charsets.UTF_8)
      language = jobMetaBuf[1]?.toString(Charsets.UTF_8)
      jobMetaBuf[0] = null
      jobMetaBuf[1] = null
    }
    val pcm = directFloats(samples)
    synchronized(lock) {
      val h = handle
      if (h == 0L) return null
      Core.liveAudio(h, pcm)
    }
    return Job(finalPhrase, start, end, pcm, hints, language)
  }

  /** Reports the outcome of the current job. [text] null means it failed. [route] is `roar_route` (0=AUTO, 1=NPU, 2=GPU, 3=CPU). */
  fun accept(text: String?, language: String?, ms: Double, route: Int) {
    val textBytes = text?.toByteArray(Charsets.UTF_8)
    val langBytes = language?.toByteArray(Charsets.UTF_8)
    synchronized(lock) {
      val h = handle
      if (h == 0L) return
      Core.liveAccept(h, textBytes, langBytes, ms, route)
    }
  }

  /** Reports the outcome of the current job using a [Route]. */
  fun accept(text: String?, language: String?, ms: Double, route: Route) {
    accept(text, language, ms, route.ordinal)
  }

  /** Returns the current `{ committed, partial }` text and flags, or null when closed. */
  fun text(): Update? = synchronized(lock) {
    val h = handle
    if (h == 0L) return null
    Core.liveText(h, textBuf, flagsBuf)
    val committed = textBuf[0]?.toString(Charsets.UTF_8) ?: ""
    val partial = textBuf[1]?.toString(Charsets.UTF_8) ?: ""
    val language = textBuf[2]?.toString(Charsets.UTF_8)
    textBuf[0] = null
    textBuf[1] = null
    textBuf[2] = null
    Update(committed, partial, language, flagsBuf[0] != 0, flagsBuf[1] != 0)
  }

  override fun close() {
    synchronized(lock) {
      val h = handle
      if (h != 0L) {
        handle = 0L
        Core.liveFree(h)
      }
    }
  }

  companion object {
    const val FINISH_SILENT = 0
  }
}
