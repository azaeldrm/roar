package dev.azaeldrm.roar

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import java.nio.FloatBuffer
import java.util.ArrayDeque
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Microphone recorder layered on top of a core [Roar] instance.
 * Runs `AudioRecord` on a dedicated urgent-priority audio thread and invokes [Roar.transcribe] per piece so
 * [Roar.yieldHardware] pauses cleanly between pieces while the microphone keeps recording.
 */
class RoarRecorder @JvmOverloads constructor(
  context: Context,
  private val roar: Roar,
  private val onLevel: ((Float, Long) -> Unit)? = null,
) : AutoCloseable {
  private val app = context.applicationContext
  private val stateLock = Any()

  private var activeRecorder: Recorder? = null
  private var activeLiveSession: LiveSession? = null
  private var activeChunkWorker: ChunkWorker? = null
  private var activeHints: String? = null
  private var activeLanguage: String? = null
  private var stopping = false
  private var closed = false

  /**
   * Starts recording from the microphone. Throws [RoarException] with [ErrorKind.PERMISSION] if `RECORD_AUDIO` is not
   * granted, or [ErrorKind.INVALID_USE] if closed or already recording.
   */
  @JvmOverloads
  fun start(
    hints: String? = null,
    live: Boolean = false,
    language: String? = null,
    listener: TranscribeListener? = null,
  ) {
    if (app.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
      throw RoarException.of(ErrorKind.PERMISSION, "Microphone permission is required")
    }
    val modelInfo = roar.model
    val pin = pinForModel(modelInfo)
    val cpuOnly = roar.route == Route.CPU

    synchronized(stateLock) {
      if (closed) throw RoarException.of(ErrorKind.INVALID_USE, "RoarRecorder is closed")
      if (activeRecorder != null || stopping) throw RoarException.of(ErrorKind.ENGINE_BUSY, "recording is already active")
      activeHints = hints
      activeLanguage = normalizeLanguage(language)

      if (live) {
        val liveSession = LiveSession(hints = hints, language = activeLanguage, strict = modelInfo.strict)
        val wake = Object()
        val rec = Recorder(
          pin = pin,
          onLevel = { level, ms -> runCatching { onLevel?.invoke(level, ms) } },
          onPiece = {},
          cpuOnly = cpuOnly,
          live = liveSession,
          onReady = { synchronized(wake) { wake.notifyAll() } },
        )
        val worker = ChunkWorker.forLive(
          roar = roar,
          session = liveSession,
          wake = wake,
          strict = modelInfo.strict,
          hints = hints,
          language = activeLanguage,
          listener = listener,
        )
        activeLiveSession = liveSession
        activeChunkWorker = worker
        activeRecorder = rec
        try {
          rec.start()
          worker.start()
        } catch (t: Throwable) {
          activeRecorder = null
          activeChunkWorker = null
          activeLiveSession = null
          rec.cancel(awaitReleaseMs = 500L)
          worker.cancel()
          liveSession.close()
          if (t is RoarException) throw t
          throw RoarException.of(ErrorKind.HARDWARE_FAILED, t.message ?: "failed to start microphone", t)
        }
      } else {
        val worker = ChunkWorker.forStream(
          roar = roar,
          strict = modelInfo.strict,
          hints = hints,
          language = activeLanguage,
          listener = listener,
        )
        val rec = Recorder(
          pin = pin,
          onLevel = { level, ms -> runCatching { onLevel?.invoke(level, ms) } },
          onPiece = { piece -> worker.enqueue(piece) },
          cpuOnly = cpuOnly,
        )
        activeChunkWorker = worker
        activeRecorder = rec
        try {
          rec.start()
          worker.start()
        } catch (t: Throwable) {
          activeRecorder = null
          activeChunkWorker = null
          rec.cancel(awaitReleaseMs = 500L)
          worker.cancel()
          if (t is RoarException) throw t
          throw RoarException.of(ErrorKind.HARDWARE_FAILED, t.message ?: "failed to start microphone", t)
        }
      }
    }
  }

  /** Stops the active recording, drains remaining audio, and returns the combined [TranscribeResult]. */
  @JvmOverloads
  fun stop(hints: String? = null): TranscribeResult {
    val rec: Recorder
    val worker: ChunkWorker
    val liveSession: LiveSession?
    val effectiveHints: String?
    synchronized(stateLock) {
      if (stopping) throw RoarException.of(ErrorKind.INVALID_USE, "stop already in progress")
      rec = activeRecorder ?: throw RoarException.of(ErrorKind.INVALID_USE, "no active recording")
      worker = activeChunkWorker ?: throw RoarException.of(ErrorKind.INVALID_USE, "no active recording")
      liveSession = activeLiveSession
      effectiveHints = hints ?: activeHints
      // Keep active references intact while stopping so concurrent cancel()/close() can interrupt
      // rec.finish() and worker drain, and start() cannot overlap an in-flight stop().
      stopping = true
    }
    return try {
      rec.requestFinish()
      when (val take = rec.finish()) {
        Take.Cancelled -> {
          worker.cancel()
          throw RoarException.of(ErrorKind.CANCELLED, "recording cancelled")
        }
        Take.Silent -> {
          worker.cancel()
          throw RoarException.of(ErrorKind.INPUT, "no speech detected")
        }
        Take.Muted -> {
          worker.cancel()
          throw RoarException.of(ErrorKind.INPUT, "microphone is muted")
        }
        is Take.Speech -> worker.finishSingle(take.pcm, take.ms, effectiveHints)
        is Take.Streamed -> worker.finishStreamed(take.tail, take.ms, effectiveHints)
        is Take.Live -> worker.finishLive(effectiveHints, take.ms)
      }
    } finally {
      liveSession?.close()
      synchronized(stateLock) {
        if (activeRecorder === rec) {
          activeRecorder = null
          activeChunkWorker = null
          activeLiveSession = null
        }
        stopping = false
      }
    }
  }

  /** Cancels any active recording and in-flight piece transcription. */
  fun cancel() {
    val rec: Recorder?
    val worker: ChunkWorker?
    val liveSession: LiveSession?
    synchronized(stateLock) {
      rec = activeRecorder
      worker = activeChunkWorker
      liveSession = activeLiveSession
      activeRecorder = null
      activeChunkWorker = null
      activeLiveSession = null
    }
    rec?.cancel(awaitReleaseMs = 500L)
    worker?.cancel()
    liveSession?.close()
  }

  override fun close() {
    synchronized(stateLock) {
      closed = true
    }
    cancel()
  }

  private fun pinForModel(info: ModelInfo): ModelPin =
    ModelPin.named(info.id) ?: ModelPin(
      id = info.id,
      gpu = if (info.gpu) GpuBackend.VULKAN else null,
      prompt = info.hints,
      strict = info.strict,
      name = info.fileName.ifEmpty { info.id },
      size = info.size,
      sha256 = info.sha256,
      url = info.url,
      npuDecoder = if (info.npu) {
        if (info.family == "parakeet") NpuDecoder.CPU else NpuDecoder.VULKAN
      } else null,
      isCustom = true,
      family = info.family,
      displayName = info.name,
    )

  private class ChunkWorker private constructor(
    private val roar: Roar,
    private val strict: Boolean,
    private val initialHints: String?,
    private val language: String?,
    private val listener: TranscribeListener?,
    private val liveSession: LiveSession?,
    private val wake: Object,
  ) {
    private val jobId = nextJob()
    private val queue = ArrayDeque<AudioPiece>()
    private val cancelled = AtomicBoolean(false)
    private val finished = AtomicBoolean(false)
    private val stopped = AtomicBoolean(false)
    private var workerDone = false
    private var failure: Throwable? = null

    private var mergedText = ""
    private var lastRoute: Route = Route.CPU
    private var lastRouteDetail = "CPU"
    private var lastLanguage: String? = language
    private var fellBack = false
    private var fallbackReason: HardwareReason? = null
    private var hardwareWaitMs = 0.0
    private var firstOutputMs = -1.0
    private var totalMs = 0.0
    private var melMs = 0.0
    private var encodeMs = 0.0
    private var decodeMs = 0.0
    private var swapMs = 0.0
    private var startNs = 0L
    private var liveFinishKind = -1
    private var liveAudioMs = 0L
    @Volatile private var currentHints: String? = initialHints
    private var thread: Thread? = null

    fun start() {
      startNs = System.nanoTime()
      thread = Thread(::runLoop, "roar-recorder-worker").apply { isDaemon = true; start() }
    }

    fun enqueue(piece: AudioPiece) {
      synchronized(wake) {
        queue.addLast(piece)
        wake.notifyAll()
      }
    }

    fun finishSingle(pcm: FloatBuffer, audioMs: Long, hints: String?): TranscribeResult {
      val piece = AudioPiece(0, 0, pcm.capacity(), pcm, hasOverlap = false, reason = CutReason.STOP)
      return finishStreamed(piece, audioMs, hints)
    }

    fun finishStreamed(tail: AudioPiece?, audioMs: Long, hints: String?): TranscribeResult {
      synchronized(wake) {
        currentHints = hints
        if (tail != null) queue.addLast(tail)
        finished.set(true)
        wake.notifyAll()
      }
      awaitDone()
      return buildResult(audioMs)
    }

    fun finishLive(hints: String?, recordedMs: Long): TranscribeResult {
      val fin = liveSession?.finish(hints)
      synchronized(wake) {
        currentHints = hints
        liveFinishKind = fin?.kind ?: LiveSession.FINISH_SILENT
        liveAudioMs = fin?.audioMs ?: recordedMs
        finished.set(true)
        wake.notifyAll()
      }
      awaitDone()
      if (liveFinishKind == LiveSession.FINISH_SILENT) {
        throw RoarException.of(ErrorKind.INPUT, "no speech detected")
      }
      return buildResult(liveAudioMs)
    }

    fun cancel() {
      if (cancelled.compareAndSet(false, true)) {
        roar.cancel(jobId)
        synchronized(wake) { wake.notifyAll() }
      }
      thread?.let { t ->
        if (t !== Thread.currentThread()) runCatching { t.join(5_000L) }
      }
    }

    private fun awaitDone() {
      synchronized(wake) {
        while (!workerDone && !cancelled.get()) {
          try {
            wake.wait()
          } catch (e: InterruptedException) {
            Thread.currentThread().interrupt()
            throw RoarException.of(ErrorKind.CANCELLED, "interrupted waiting for recorder", e)
          }
        }
      }
      if (cancelled.get()) throw RoarException.of(ErrorKind.CANCELLED, "recording cancelled")
      failure?.let { err ->
        if (err is RoarException) throw err
        throw RoarException.of(ErrorKind.INTERNAL, err.message ?: "recording failed", err)
      }
    }

    private fun buildResult(audioMs: Long): TranscribeResult {
      val effectiveFirst = if (firstOutputMs >= 0.0) firstOutputMs else totalMs
      return TranscribeResult(
        job = jobId,
        route = lastRoute,
        fellBack = fellBack,
        fallbackReason = fallbackReason,
        hardwareWaitMs = hardwareWaitMs,
        firstOutputMs = effectiveFirst,
        totalMs = totalMs,
        stopped = stopped.get(),
        text = mergedText.trim(),
        routeDetail = lastRouteDetail,
        language = lastLanguage,
        audioMs = audioMs,
        melMs = melMs,
        encodeMs = encodeMs,
        decodeMs = decodeMs,
        swapMs = swapMs,
      )
    }

    private fun runLoop() {
      try {
        if (liveSession != null) runLiveLoop(liveSession) else runStreamLoop()
      } finally {
        synchronized(wake) {
          workerDone = true
          wake.notifyAll()
        }
      }
    }

    private fun runLiveLoop(session: LiveSession) {
      while (!cancelled.get() && !stopped.get()) {
        val job = session.nextJob()
        if (job == null) {
          val done = synchronized(wake) {
            if (cancelled.get() || stopped.get() || finished.get()) true
            else {
              runCatching { wake.wait(50L) }
              false
            }
          }
          if (done) break
          continue
        }
        val samples = FloatArray(job.pcm.capacity())
        job.pcm.rewind()
        job.pcm.get(samples)
        val result = try {
          roar.transcribe(samples, TranscribeOptions(job = jobId, hints = job.hints ?: currentHints, language = job.language ?: language, strict = strict))
        } catch (e: RoarException) {
          if (e.kind == ErrorKind.CANCELLED) { cancelled.set(true); break }
          session.accept(null, null, 0.0, roar.route.ordinal)
          failure = e
          break
        } catch (t: Throwable) {
          session.accept(null, null, 0.0, roar.route.ordinal)
          failure = t
          break
        }
        recordStats(result)
        session.accept(result.text, result.language, result.totalMs, result.route.ordinal)
        val update = session.text() ?: continue
        mergedText = update.committed + update.partial
        update.language?.let { lastLanguage = it }
        if (update.changed && listener != null) {
          if (firstOutputMs < 0.0) firstOutputMs = (System.nanoTime() - startNs) / 1_000_000.0
          val cont = try { listener.onText(update.committed, update.partial) } catch (t: Throwable) { failure = t; false }
          if (!cont) { stopped.set(true); break }
        }
      }
    }

    private fun runStreamLoop() {
      while (!cancelled.get() && !stopped.get()) {
        val piece = synchronized(wake) {
          while (queue.isEmpty() && !finished.get() && !cancelled.get()) {
            runCatching { wake.wait() }
          }
          if (queue.isEmpty()) null else queue.removeFirst()
        } ?: break
        val samples = FloatArray(piece.pcm.capacity())
        piece.pcm.rewind()
        piece.pcm.get(samples)
        val result = try {
          roar.transcribe(samples, TranscribeOptions(job = jobId, hints = currentHints, language = language, strict = strict))
        } catch (e: RoarException) {
          if (e.kind == ErrorKind.CANCELLED) { cancelled.set(true); break }
          failure = e
          break
        } catch (t: Throwable) {
          failure = t
          break
        }
        recordStats(result)
        mergedText = if (mergedText.isEmpty()) {
          result.text.trim()
        } else {
          mergeChunkTexts(mergedText, result.text.trim(), piece.hasOverlap, currentHints)
        }
        if (listener != null) {
          if (firstOutputMs < 0.0) firstOutputMs = (System.nanoTime() - startNs) / 1_000_000.0
          val cont = try { listener.onText(mergedText, "") } catch (t: Throwable) { failure = t; false }
          if (!cont) { stopped.set(true); break }
        }
      }
    }

    private fun recordStats(result: TranscribeResult) {
      lastRoute = result.route
      lastRouteDetail = result.routeDetail
      result.language?.let { lastLanguage = it }
      if (result.fellBack) {
        fellBack = true
        if (fallbackReason == null) fallbackReason = result.fallbackReason
      }
      hardwareWaitMs += result.hardwareWaitMs
      totalMs += result.totalMs
      melMs += result.melMs
      encodeMs += result.encodeMs
      decodeMs += result.decodeMs
      swapMs += result.swapMs
    }

    companion object {
      fun forLive(
        roar: Roar,
        session: LiveSession,
        wake: Object,
        strict: Boolean,
        hints: String?,
        language: String?,
        listener: TranscribeListener?,
      ) = ChunkWorker(roar, strict, hints, language, listener, session, wake)

      fun forStream(
        roar: Roar,
        strict: Boolean,
        hints: String?,
        language: String?,
        listener: TranscribeListener?,
      ) = ChunkWorker(roar, strict, hints, language, listener, null, Object())
    }
  }
}
