package dev.azaeldrm.roar

import java.io.File
import java.nio.FloatBuffer
import java.util.Locale
import java.util.concurrent.atomic.AtomicLong

/** An engine library's JNI functions (src/main/cpp/engine_jni.cpp): [SpeechHexagon] on the NPU, [SpeechOpencl] on the
 * GPU, and [SpeechCpu] on the CPU, each its own library answering for its own class. */
internal interface SpeechLib {
  /** Where it runs, for the log: "NPU", "GPU" or "CPU". */
  val processor: String
  /** A session, or 0 when it failed ([outOfMemory] says whether memory was why). */
  fun load(file: String, threads: Int): Long
  fun outOfMemory(): Boolean
  fun free(handle: Long)
  /** UTF-8 text, or null when it failed or [abort] stopped it. [hints] are UTF-8 bytes for Whisper's prompt or Cohere's vocabulary boost. */
  fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long): ByteArray?
  /** Same as [transcribe], with an optional BCP-47 short [language] code carried from an earlier streaming piece. */
  fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long, language: String?): ByteArray? =
    transcribe(handle, pcm, count, hints, job)
  fun abort(job: Long)
  /** How the last transcription ended, by transcribe.cpp's name for it. */
  fun lastStatus(): String
  /** Detected language code from the last transcription (e.g. "en" for Whisper; null when not reported). */
  fun lastDetectedLanguage(): String? = null
  /** Encoder time (ms) from the last transcription, for roar piece logging. */
  fun lastEncMs(): Double = 0.0
  /** Decoder time (ms) from the last transcription, for roar piece logging. */
  fun lastDecMs(): Double = 0.0
}

/** Why a transcription gave no text. */
internal class EngineError(val code: String, message: String) : Exception(message)

/** One transcribed piece with engine timings, optional detected language (never logged as words), and where it ran. */
internal class PieceResult(val text: String, val encMs: Double, val decMs: Double, val language: String?, val processor: String)

/**
 * The model in an engine: loaded on the first of its [engines] that takes it (NPU, then GPU, then CPU) and kept for
 * the next dictation. Only one is in memory: asking for another frees it first. A transcription that fails on GPU/CPU
 * frees it, so the next dictation loads it afresh instead of failing the same way until the app restarts.
 *
 * On an NPU route:
 * - A load failure falls back at once to GPU/CPU for the same model and stays on fallback until reloaded.
 * - After a fresh NPU load, [warmUp] runs one short silent buffer (1.1 s of zeros) so the first real clip runs at
 *   steady speed; a genuine warm-up failure (not an abort) falls back the same way a failed load does.
 * - A transcription failure retries the same audio on GPU/CPU, stays on fallback for the rest of that dictation, and
 *   tries the NPU again on the next dictation.
 *
 * Used from one thread (Engine's worker), apart from [abort], [abortWarmUp], [loadMs], [loaded], and [fellBack].
 */
internal class Session(
  private val engines: (ModelPin) -> List<SpeechLib>,
  private val threads: () -> Int,
  private val log: (String) -> Unit,
) {
  /** Why the loaded session fell back from the NPU (or [NONE] when running normally). */
  private enum class NpuFallback { NONE, LOAD, TRANSCRIBE }

  private var handle = 0L
  @Volatile private var lib: SpeechLib? = null
  @Volatile var loadMs = 0L
    private set

  /** The model in memory, if any. */
  @Volatile var loaded: ModelPin? = null
    private set
  private var npuFallback = NpuFallback.NONE
  private var warmedUp = false

  /** Whether the last transcription fell back from the NPU to GPU or CPU. */
  @Volatile var fellBack = false
    private set

  /** Serializes [abort], [abortWarmUp], and warm-up active-job transitions so the single-slot native canceller is never overwritten. */
  private val abortLock = Any()
  /** Negative job IDs reserved for warm-up so they never collide with real dictation job IDs or 0. */
  private val warmUpJobs = AtomicLong(0L)
  private var activeWarmUpJob = 0L
  private var warmUpAborted = false

  /** Where the model in memory runs: "NPU", "GPU" or "CPU" ("CPU" before any model loads). */
  val processor: String get() = lib?.processor ?: "CPU"

  /** Loads [pin]'s model from [file] when it isn't the one loaded. A model that fell back after a failed NPU
   * transcription loads on the NPU again unless [allowNpu] is false (staying on fallback for the rest of one streaming
   * dictation). */
  fun ensure(pin: ModelPin, file: () -> File?, allowNpu: Boolean = true): SpeechLib {
    lib?.let { cur ->
      if (handle != 0L && loaded == pin) {
        val reuseAllowed = (allowNpu || cur.processor != "NPU") && (!allowNpu || npuFallback != NpuFallback.TRANSCRIBE)
        if (reuseAllowed) return cur
      }
    }
    val model = file() ?: throw EngineError("noModel", "The speech model isn't on this phone")
    free()
    return loadPlain(pin, model, System.nanoTime(), allowNpu = allowNpu)
  }

  private fun loadPlain(
    pin: ModelPin,
    model: File,
    started: Long,
    allowNpu: Boolean = true,
    fallbackState: NpuFallback? = null,
  ): SpeechLib {
    var tried: SpeechLib? = null
    var npuLoadFailed = false
    for (engine in engines(pin)) {
      if (!allowNpu && engine.processor == "NPU") continue
      tried = engine
      handle = engine.load(model.path, threads())
      if (handle != 0L) {
        npuFallback = fallbackState ?: if (npuLoadFailed) NpuFallback.LOAD else NpuFallback.NONE
        warmedUp = false
        return loadedOn(engine, pin, started, fellBackFromNpu = npuFallback != NpuFallback.NONE)
      }
      if (engine.processor == "NPU") {
        npuLoadFailed = true
        log("${pin.id}: Hexagon NPU couldn't load; falling back")
      }
    }
    val oom = tried?.outOfMemory() == true
    throw EngineError(if (oom) "memory" else "load", if (oom) "Not enough memory for the speech model" else "The speech model couldn't load")
  }

  private fun loadedOn(
    engine: SpeechLib,
    pin: ModelPin,
    started: Long,
    fellBackFromNpu: Boolean,
  ): SpeechLib {
    lib = engine
    loaded = pin
    loadMs = (System.nanoTime() - started) / 1_000_000
    log(
      if (fellBackFromNpu) "${pin.id} fell back to the ${engine.processor}"
      else "${pin.id} on the ${engine.processor}"
    )
    return engine
  }

  /**
   * Runs one short silent buffer ([MIN_PAD_SAMPLES], 1.1 s of zeros) through a freshly loaded NPU handle so the first
   * real clip runs at steady speed.
   * - No-op on CPU/GPU routes, if this load is already warm, or if [workWaiting] is true.
   * - Uses its own job ID; never touches [fellBack], detected language, or results, and throws away any output text.
   * - A genuine failure (not an abort) counts as an NPU load failure and falls back to GPU/CPU immediately.
   * Returns true if the warm-up completed successfully.
   */
  fun warmUp(
    pin: ModelPin,
    file: () -> File?,
    workWaiting: () -> Boolean = { false },
    clockMs: () -> Long = { System.nanoTime() / 1_000_000L },
  ): Boolean {
    val engine = lib ?: return false
    val activeHandle = handle
    if (activeHandle == 0L || loaded != pin || engine.processor != "NPU" || warmedUp) return false

    val warmUpJob: Long
    synchronized(abortLock) {
      if (workWaiting()) return false
      warmUpJob = warmUpJobs.decrementAndGet()
      activeWarmUpJob = warmUpJob
      warmUpAborted = false
    }

    val t0 = clockMs()
    val pcm = directFloats(MIN_PAD_SAMPLES)
    var aborted = false
    val bytes = try {
      engine.transcribe(activeHandle, pcm, MIN_PAD_SAMPLES, hints = null, job = warmUpJob, language = null)
    } finally {
      synchronized(abortLock) {
        aborted = warmUpAborted
        activeWarmUpJob = 0L
        warmUpAborted = false
      }
    }
    val ms = maxOf(0L, clockMs() - t0)

    if (bytes != null) {
      warmedUp = true
      log("warm-up: model=${pin.id} ms=$ms status=ok")
      return true
    }
    if (aborted) {
      log("warm-up: model=${pin.id} ms=$ms status=aborted")
      return false
    }
    val status = engine.lastStatus()
    log("warm-up: model=${pin.id} ms=$ms status=$status")
    free()
    val model = file() ?: return false
    runCatching { loadPlain(pin, model, System.nanoTime(), allowNpu = false, fallbackState = NpuFallback.LOAD) }
    return false
  }

  /** One piece's text, timings and detected language, or null when [job] stopped being [current] (cancelled or replaced). */
  fun transcribePiece(
    pin: ModelPin,
    file: () -> File?,
    pcm: FloatBuffer,
    hints: String?,
    language: String?,
    job: Long,
    current: () -> Long,
    allowNpu: Boolean = true,
  ): PieceResult? {
    fellBack = false
    var engine = ensure(pin, file, allowNpu)
    if (current() != job) return null // cancelled while the model loaded
    var bytes = engine.transcribe(handle, pcm, pcm.capacity(), if (pin.prompt) hints?.toByteArray(Charsets.UTF_8) else null, job, language)
    if (current() != job) return null
    if (bytes == null && engine.processor == "NPU") {
      // Hexagon NPU failed during transcription: retry the same piece on GPU/CPU so the user never loses text,
      // stay on fallback for the rest of this dictation, and try the NPU again on the next dictation.
      log("${pin.id}: transcription failed on the NPU (${engine.lastStatus()}); falling back for this recording")
      free()
      val model = file() ?: throw EngineError("noModel", "The speech model isn't on this phone")
      engine = loadPlain(pin, model, System.nanoTime(), allowNpu = false, fallbackState = NpuFallback.TRANSCRIBE)
      if (current() != job) return null
      bytes = engine.transcribe(handle, pcm, pcm.capacity(), if (pin.prompt) hints?.toByteArray(Charsets.UTF_8) else null, job, language)
      if (current() != job) return null
    }
    fellBack = npuFallback != NpuFallback.NONE
    if (bytes != null) {
      if (engine.processor == "NPU") warmedUp = true
      return PieceResult(bytes.toString(Charsets.UTF_8), engine.lastEncMs(), engine.lastDecMs(), engine.lastDetectedLanguage(), processor)
    }
    val status = engine.lastStatus()
    free()
    log("transcription failed on the ${engine.processor} ($status); the model loads again next time")
    throw EngineError("failed", "Transcription failed ($status)")
  }

  /** The text heard in [pcm], or null when [job] stopped being [current] (cancelled or replaced). */
  fun transcribe(pin: ModelPin, file: () -> File?, pcm: FloatBuffer, hints: String?, job: Long, current: () -> Long): String? =
    transcribePiece(pin, file, pcm, hints, language = null, job = job, current = current, allowNpu = true)?.text

  /** Aborts a running warm-up without touching the native canceller when no warm-up is executing. */
  fun abortWarmUp() {
    synchronized(abortLock) {
      val warm = activeWarmUpJob
      if (warm != 0L) {
        warmUpAborted = true
        lib?.abort(warm)
      }
    }
  }

  /** Stops [job] if it's running, or an active warm-up so the single-slot native canceller is never overwritten. */
  fun abort(job: Long) {
    synchronized(abortLock) {
      val warm = activeWarmUpJob
      if (warm != 0L) {
        warmUpAborted = true
        lib?.abort(warm)
      } else if (job != 0L) {
        lib?.abort(job)
      }
    }
  }

  /** Frees the model, if one is loaded. */
  fun free() {
    val engine = lib
    if (engine != null && handle != 0L) engine.free(handle)
    handle = 0L
    lib = null
    loaded = null
    npuFallback = NpuFallback.NONE
    warmedUp = false
  }
}

/** Assembled output of one streaming (or single-piece) dictation. */
internal class StreamSummary(
  val text: String,
  val pieces: Int,
  val totalMs: Long,
  val fellBack: Boolean,
)

/**
 * Coordinates pieces of one dictation on [session]'s single worker thread: carries detected language from piece 0 to
 * later pieces where the engine reports one (Whisper), keeps hints on every piece, merges pieces across pauses and
 * overlap cuts, keeps an NPU fallback sticky for the rest of the dictation without losing or duplicating pieces,
 * and logs per-piece and per-dictation timings to [log] (never spoken words).
 */
internal class StreamRunner(
  private val session: Session,
  private val pin: ModelPin,
  private val file: () -> File?,
  private val startHints: String?,
  private val job: Long,
  private val current: () -> Long,
  private val clockMs: () -> Long,
  private val log: (String) -> Unit,
  private val pathLabel: String = "stream",
) {
  private var assembled = ""
  private var lockedLanguage: String? = null
  private var pieces = 0
  private var totalComputeMs = 0L
  private var fellBackInRun = false
  private var failed: Throwable? = null

  /** Transcribes one piece; returns false when cancelled or after a prior failure. */
  fun processPiece(piece: AudioPiece, hints: String? = startHints, queuedAtMs: Long = -1L): Boolean {
    if (failed != null) {
      log("piece ${piece.index} skipped: an earlier piece failed (${failed?.message})")
      return false
    }
    if (current() != job) {
      log("piece ${piece.index} skipped: this dictation is no longer current (cancelled or replaced)")
      return false
    }
    val t0 = clockMs()
    val queuedMs = if (queuedAtMs >= 0) maxOf(0L, t0 - queuedAtMs) else -1L
    val result = try {
      session.transcribePiece(pin, file, piece.pcm, hints, lockedLanguage, job, current, allowNpu = !fellBackInRun)
    } catch (e: Throwable) {
      failed = e
      log("piece ${piece.index} failed: ${e.message}; later pieces of this dictation are skipped")
      return false
    } ?: run {
      log("piece ${piece.index} stopped: cancelled while transcribing")
      return false
    }
    val wallMs = clockMs() - t0
    if (session.fellBack) fellBackInRun = true
    if (lockedLanguage == null && !result.language.isNullOrBlank()) {
      lockedLanguage = result.language
    }
    val pieceText = result.text.trim()
    assembled = if (assembled.isEmpty()) pieceText else mergeChunkTexts(assembled, pieceText, piece.hasOverlap, hints)
    pieces++
    totalComputeMs += wallMs
    val s0 = String.format(Locale.US, "%.2f", piece.startSample.toDouble() / RATE)
    val s1 = String.format(Locale.US, "%.2f", piece.endSample.toDouble() / RATE)
    val enc = String.format(Locale.US, "%.1f", result.encMs)
    val dec = String.format(Locale.US, "%.1f", result.decMs)
    val langPart = lockedLanguage?.let { " lang=$it" } ?: ""
    val ovPart = if (piece.hasOverlap) " ov=1" else ""
    val queuedPart = if (queuedMs >= 0) " queued_ms=$queuedMs" else ""
    log("piece: model=${pin.id} i=${piece.index} range=$s0..${s1}s reason=${piece.reason.label}$ovPart enc_ms=$enc dec_ms=$dec wall_ms=$wallMs$queuedPart$langPart")
    return true
  }

  /** Transcribes a whole batch of offline-split [pieces] at stop (a whole recording over 30 s that gave no background piece) and finishes. */
  fun transcribeBatch(pieces: List<AudioPiece>, audioMs: Long, finalHints: String?, waitAfterStopMs: () -> Long, loadWaitMs: Long): StreamSummary? {
    if (pieces.isEmpty()) return finish(null, audioMs, finalHints, waitAfterStopMs, loadWaitMs)
    for (i in 0 until pieces.size - 1) {
      if (!processPiece(pieces[i], finalHints ?: startHints)) {
        failed?.let { throw it }
        return null
      }
    }
    return finish(pieces.last(), audioMs, finalHints, waitAfterStopMs, loadWaitMs)
  }

  /** Finishes the dictation with optional [tail], logging per-dictation timings; returns null when cancelled. */
  fun finish(tail: AudioPiece?, audioMs: Long, finalHints: String?, waitAfterStopMs: () -> Long, loadWaitMs: Long): StreamSummary? {
    if (current() != job) return null
    failed?.let { throw it }
    if (tail != null) {
      if (!processPiece(tail, finalHints ?: startHints)) {
        failed?.let { throw it }
        return null
      }
    }
    if (current() != job) return null
    val waitMs = waitAfterStopMs()
    val audioS = String.format(Locale.US, "%.2f", audioMs / 1000.0)
    log("dictation: model=${pin.id} path=$pathLabel audio=${audioS}s pieces=$pieces wait_after_stop_ms=$waitMs total_ms=$totalComputeMs load_wait_ms=$loadWaitMs fell_back=$fellBackInRun")
    return StreamSummary(assembled, pieces, totalComputeMs, fellBackInRun)
  }
}
