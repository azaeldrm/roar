package dev.azaeldrm.roar

import java.io.File
import java.nio.FloatBuffer
import java.util.concurrent.Callable
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

/** What a transcription gave: the text, timings, and route metadata captured on the worker thread. */
internal class EngineHeard(
  val text: String,
  val ms: Long,
  val waitMs: Long,
  val fellBack: Boolean,
  val processor: String,
  val loadMs: Long = 0L,
  val route: String = processor,
  val fallbackReason: String? = null,
)

/** What an explicit [SpeechWorker.loadModel] gave, captured on the worker thread. */
internal class EngineLoadResult(
  val model: String,
  val loadMs: Long,
  val warmUpMs: Long,
  val alreadyLoaded: Boolean,
  val processor: String,
  val route: String,
  val fellBack: Boolean,
  val fallbackReason: String?,
)

/**
 * Loads a native backend library at most once, always applying [configure] (e.g. Vulkan pipeline cache or OpenCL
 * settings) before loading so ggml sees the environment variables at first device enumeration.
 */
internal class NativeLibraryLoader(
  private val configure: () -> Unit,
  private val loadLibrary: () -> Boolean,
) {
  private val lock = Any()
  @Volatile private var attempted = false
  @Volatile var loaded: Boolean = false
    private set

  fun ensureLoaded(): Boolean {
    if (attempted) return loaded
    synchronized(lock) {
      if (!attempted) {
        configure()
        loaded = runCatching { loadLibrary() }.getOrDefault(false)
        attempted = true
      }
      return loaded
    }
  }
}

/**
 * Pure-Kotlin job and single-worker coordination for [Engine]: owns monotonically increasing job IDs, live vs file
 * job activation, early-piece buffering before [StreamHandle.begin], job-ID-scoped aborts, and per-model cancellation.
 */
internal class SpeechWorker(
  private val session: Session,
  private val clockMs: () -> Long,
  private val log: (String) -> Unit,
  private val worker: ExecutorService = Executors.newSingleThreadExecutor { Thread(it, "roar speech") },
) {
  private val jobs = AtomicLong()
  private val pendingWork = AtomicInteger(0)
  private val jobLock = Any()

  @Volatile private var currentJob = 0L
  @Volatile private var currentPin: ModelPin? = null
  @Volatile private var currentIsLive = false
  private var supersededThrough = 0L
  private val pendingFileJobs = mutableListOf<FileJob>()
  private val pendingStreams = mutableListOf<StreamHandle>()

  val loadMs: Long get() = session.loadMs
  val loadedPin: ModelPin? get() = session.loaded

  /** Queues real work, marking work waiting and aborting any running warm-up so real work never waits on it. */
  private fun <T> submitWork(task: () -> T): Future<T> {
    pendingWork.incrementAndGet()
    session.abortWarmUp()
    return try {
      worker.submit(Callable {
        pendingWork.decrementAndGet()
        task()
      })
    } catch (t: Throwable) {
      pendingWork.decrementAndGet()
      throw t
    }
  }

  /** One file transcription bound to a single [job] ID from before WAV read through prepare and transcribe. */
  internal inner class FileJob(val pin: ModelPin, val job: Long) {
    @Volatile var cancelled = false
      internal set
    @Volatile var started = false
      internal set

    val isCurrent: Boolean get() = !cancelled && currentJob == job

    fun cancel() {
      val abortId = synchronized(jobLock) {
        cancelled = true
        pendingFileJobs.remove(this)
        if (currentJob == job) {
          currentJob = 0L
          currentPin = null
          currentIsLive = false
          job
        } else 0L
      }
      if (abortId != 0L) session.abort(abortId)
    }
  }

  /** One streaming (or single-shot) dictation bound to a single [job] ID so [cancel] aborts any active piece and
   * drops all queued pieces atomically. */
  internal inner class StreamHandle(
    val pin: ModelPin,
    private val file: () -> File?,
    startHints: String?,
    val job: Long,
  ) {
    @Volatile private var prepareDoneAt = 0L
    private var cancelled = false
    private var started = false
    private var stopped = false
    private val bufferedPieces = mutableListOf<Pair<AudioPiece, Long>>()

    private val runner = StreamRunner(
      session = session,
      pin = pin,
      file = file,
      startHints = startHints,
      job = job,
      current = { currentJob },
      clockMs = clockMs,
      log = log,
    )

    internal fun markCancelledLocked() {
      cancelled = true
      bufferedPieces.clear()
    }

    /** Activates this stream, aborts any superseded job by ID, flushes early pieces, and loads/warms the model. */
    fun begin() {
      val prevToAbort: Long
      val flushed: List<Pair<AudioPiece, Long>>
      synchronized(jobLock) {
        pendingStreams.remove(this)
        if (cancelled || started || job <= supersededThrough) {
          bufferedPieces.clear()
          return
        }
        started = true
        supersededThrough = maxOf(supersededThrough, job)
        prevToAbort = if (currentJob != job) currentJob else 0L
        currentJob = job
        currentPin = pin
        currentIsLive = !stopped // stop() may come between the microphone opening and this
        cancelOlderFileJobsLocked(job)
        flushed = bufferedPieces.toList()
        bufferedPieces.clear()
      }
      if (prevToAbort != 0L) session.abort(prevToAbort)
      worker.submit {
        if (currentJob != job) return@submit
        val wasLoaded = session.loaded == pin
        runCatching { session.ensure(pin, file) }
        if (!wasLoaded && session.loaded != null) log("session load: model=${pin.id} load_ms=${session.loadMs}")
        prepareDoneAt = clockMs()
        if (currentJob != job) return@submit
        runCatching {
          session.warmUp(
            pin,
            file,
            workWaiting = { pendingWork.get() > 0 || currentJob != job },
            clockMs = clockMs,
          )
        }
      }
      for ((piece, queuedAt) in flushed) {
        submitWork { runner.processPiece(piece, queuedAtMs = queuedAt) }
      }
    }

    /** Marks the live microphone phase finished, so a file job may run once the trailing transcription is done. */
    fun markStopped() {
      synchronized(jobLock) {
        stopped = true
        if (currentJob == job) currentIsLive = false
      }
    }

    /** Queues one finished piece cut during recording; pieces arriving before [begin] are buffered and flushed in order. */
    fun submitPiece(piece: AudioPiece) {
      val queuedAt = clockMs()
      val action = synchronized(jobLock) {
        when {
          cancelled -> 0
          !started -> {
            bufferedPieces += piece to queuedAt
            1
          }
          currentJob == job -> 2
          else -> 0
        }
      }
      when (action) {
        0 -> log("piece ${piece.index} dropped: this dictation is no longer current (cancelled or replaced)")
        2 -> submitWork { runner.processPiece(piece, queuedAtMs = queuedAt) }
      }
    }

    private fun activateIfStoppedBeforeBegin(): Boolean {
      val prevToAbort: Long
      val flushed: List<Pair<AudioPiece, Long>>
      synchronized(jobLock) {
        if (cancelled) return false
        if (started) return currentJob == job
        pendingStreams.remove(this)
        if (job <= supersededThrough) {
          bufferedPieces.clear()
          return false
        }
        started = true
        supersededThrough = maxOf(supersededThrough, job)
        prevToAbort = if (currentJob != job) currentJob else 0L
        currentJob = job
        currentPin = pin
        currentIsLive = false
        cancelOlderFileJobsLocked(job)
        flushed = bufferedPieces.toList()
        bufferedPieces.clear()
      }
      if (prevToAbort != 0L) session.abort(prevToAbort)
      for ((piece, queuedAt) in flushed) {
        runner.processPiece(piece, queuedAtMs = queuedAt)
      }
      return currentJob == job
    }

    /** A recording that gave no background piece: <= 30 s runs in one piece; > 30 s splits at pauses. */
    fun finishSingle(pcm: FloatBuffer, audioMs: Long, finalHints: String?): Future<EngineHeard?> {
      val asked = clockMs()
      return submitWork {
        if (!activateIfStoppedBeforeBegin()) return@submitWork null
        session.ensure(pin, file)
        if (currentJob != job) return@submitWork null
        val startedAt = clockMs()
        val loadWait = if (prepareDoneAt in 1L..asked) 0L else maxOf(0L, startedAt - asked)
        val pieces = splitOffline(pcm, pin.strict)
        val summary = runner.transcribeBatch(pieces, audioMs, finalHints, { clockMs() - startedAt }, loadWait) ?: return@submitWork null
        EngineHeard(
          text = summary.text,
          ms = clockMs() - startedAt,
          waitMs = loadWait,
          fellBack = summary.fellBack,
          processor = summary.processor,
          loadMs = session.loadMs,
          route = summary.route,
          fallbackReason = summary.fallbackReason,
        )
      }
    }

    /** Streaming finish: waits for queued pieces, transcribes optional non-silent [tail], and returns wait-after-stop ms. */
    fun finish(tail: AudioPiece?, audioMs: Long, finalHints: String?): Future<EngineHeard?> {
      val stopped = clockMs()
      return submitWork {
        if (!activateIfStoppedBeforeBegin()) return@submitWork null
        val loadWait = if (prepareDoneAt > stopped) prepareDoneAt - stopped else 0L
        val summary = runner.finish(tail, audioMs, finalHints, { clockMs() - stopped }, loadWait) ?: return@submitWork null
        val waitAfterStop = clockMs() - stopped
        EngineHeard(
          text = summary.text,
          ms = maxOf(0L, waitAfterStop - loadWait),
          waitMs = loadWait,
          fellBack = summary.fellBack,
          processor = summary.processor,
          loadMs = session.loadMs,
          route = summary.route,
          fallbackReason = summary.fallbackReason,
        )
      }
    }

    /** Discards queued pieces and aborts any piece currently decoding for this dictation (never aborts a newer job). */
    fun cancel() {
      val abortId = synchronized(jobLock) {
        markCancelledLocked()
        pendingStreams.remove(this)
        if (currentJob == job) {
          currentJob = 0L
          currentPin = null
          currentIsLive = false
          job
        } else 0L
      }
      if (abortId != 0L) session.abort(abortId)
    }
  }

  /** Allocates a [StreamHandle] for a new dictation; call [StreamHandle.begin] once the microphone has opened. */
  fun newStream(pin: ModelPin, file: () -> File?, hints: String?): StreamHandle {
    val handle = StreamHandle(pin, file, hints, jobs.incrementAndGet())
    synchronized(jobLock) { pendingStreams += handle }
    return handle
  }

  /** Allocates a [FileJob] before queuing on `stopper`; becomes current only when [beginFileJob] runs. */
  fun newFileJob(pin: ModelPin): FileJob {
    val fj = FileJob(pin, jobs.incrementAndGet())
    synchronized(jobLock) { pendingFileJobs += fj }
    return fj
  }

  /**
   * Makes [fileJob] current right before WAV read/prepare/transcribe; returns false if cancelled, superseded by a newer
   * job, or a live recording is active.
   */
  fun beginFileJob(fileJob: FileJob): Boolean {
    val prevToAbort = synchronized(jobLock) {
      pendingFileJobs.remove(fileJob)
      if (fileJob.cancelled || currentIsLive || fileJob.job <= supersededThrough) {
        fileJob.cancelled = true
        return false
      }
      fileJob.started = true
      supersededThrough = maxOf(supersededThrough, fileJob.job)
      val old = if (currentJob != fileJob.job) currentJob else 0L
      currentJob = fileJob.job
      currentPin = fileJob.pin
      currentIsLive = false
      cancelOlderFileJobsLocked(fileJob.job)
      old
    }
    if (prevToAbort != 0L) session.abort(prevToAbort)
    return true
  }

  /** Loads [fileJob]'s model and warms it up on NPU while [fileJob] remains current; skips load/warm-up once cancelled. */
  fun prepare(fileJob: FileJob, file: () -> File?): Future<*> = worker.submit {
    if (!fileJob.isCurrent) return@submit
    runCatching {
      val wasLoaded = session.loaded == fileJob.pin
      session.ensure(fileJob.pin, file)
      if (!wasLoaded && session.loaded != null) log("session load: model=${fileJob.pin.id} load_ms=${session.loadMs}")
      if (!fileJob.isCurrent) return@runCatching
      session.warmUp(
        fileJob.pin,
        file,
        workWaiting = { pendingWork.get() > 0 || !fileJob.isCurrent },
        clockMs = clockMs,
      )
    }
  }

  /**
   * Loads [fileJob]'s model and warms it up on NPU/Vulkan routes, propagating load errors (`noModel`, `badModel`,
   * `memory`, `load`) instead of swallowing them. If warm-up leaves no model in memory, calls `ensure()` again and
   * reports that result or its error. Returns null if cancelled or superseded.
   */
  fun loadModel(fileJob: FileJob, file: () -> File?): Future<EngineLoadResult?> = submitWork {
    if (!fileJob.isCurrent) return@submitWork null
    val pin = fileJob.pin
    val alreadyLoaded = session.isLoadedAndReusable(pin)
    session.ensure(pin, file)
    if (!alreadyLoaded) log("session load: model=${pin.id} load_ms=${session.loadMs}")
    if (!fileJob.isCurrent) return@submitWork null

    var warmUpMs = 0L
    if (session.needsWarmUpNow(pin)) {
      session.warmUp(
        pin,
        file,
        workWaiting = { pendingWork.get() > 0 || !fileJob.isCurrent },
        clockMs = clockMs,
      )
      warmUpMs = session.lastWarmUpMs
      if (!fileJob.isCurrent) return@submitWork null
      if (session.loaded != pin) {
        session.ensure(pin, file)
        if (!fileJob.isCurrent) return@submitWork null
      }
    }
    if (!fileJob.isCurrent) return@submitWork null
    EngineLoadResult(
      model = pin.id,
      loadMs = session.loadMs,
      warmUpMs = warmUpMs,
      alreadyLoaded = alreadyLoaded,
      processor = session.processor,
      route = session.routeName,
      fellBack = session.currentFellBack,
      fallbackReason = session.currentFallbackReason,
    )
  }

  /**
   * Unloads any loaded model on the worker thread without interrupting running work, provided no dictation is live or
   * pending and [shouldKeep] is false (checked under [jobLock]). Returns true when no model remains in memory.
   */
  fun unloadIfIdle(shouldKeep: () -> Boolean): Future<Boolean> = worker.submit(Callable {
    val keep = synchronized(jobLock) {
      currentIsLive || pendingStreams.isNotEmpty() || shouldKeep()
    }
    if (keep) return@Callable false
    session.free()
    true
  })

  /** Transcribes [pcm] under [fileJob]'s existing job ID (never allocating a new job or replacing a newer current job). */
  fun transcribe(
    fileJob: FileJob,
    file: () -> File?,
    pcm: FloatBuffer,
    hints: String?,
    language: String? = null,
    audioMs: Long = pcm.capacity().toLong() * 1000L / RATE,
  ): Future<EngineHeard?> {
    val asked = clockMs()
    return submitWork {
      if (!fileJob.isCurrent) return@submitWork null
      val wasLoaded = session.loaded == fileJob.pin
      session.ensure(fileJob.pin, file)
      if (!fileJob.isCurrent) return@submitWork null
      val started = clockMs()
      if (!wasLoaded) log("session load: model=${fileJob.pin.id} load_ms=${session.loadMs}")
      val loadWait = started - asked
      val runner = StreamRunner(
        session = session,
        pin = fileJob.pin,
        file = file,
        startHints = hints,
        job = fileJob.job,
        current = { currentJob },
        clockMs = clockMs,
        log = log,
        pathLabel = "stop",
        initialLanguage = language,
      )
      val pieces = splitOffline(pcm, fileJob.pin.strict)
      val summary = runner.transcribeBatch(pieces, audioMs, hints, { clockMs() - started }, loadWait) ?: return@submitWork null
      EngineHeard(
        text = summary.text,
        ms = clockMs() - started,
        waitMs = loadWait,
        fellBack = summary.fellBack,
        processor = summary.processor,
        loadMs = session.loadMs,
        route = summary.route,
        fallbackReason = summary.fallbackReason,
      )
    }
  }

  /** Stops the transcription or warm-up in progress (and any pending/queued jobs), which then give null. */
  fun cancel() {
    val abortId = synchronized(jobLock) {
      supersededThrough = maxOf(supersededThrough, jobs.get())
      pendingFileJobs.forEach { it.cancelled = true }
      pendingFileJobs.clear()
      pendingStreams.forEach { it.markCancelledLocked() }
      pendingStreams.clear()
      val old = currentJob
      currentJob = 0L
      currentPin = null
      currentIsLive = false
      old
    }
    if (abortId != 0L) session.abort(abortId)
  }

  /** Cancels any pending or active job targeting [pin] (loaded or still loading) without disturbing other models. */
  fun cancelIfUsing(pin: ModelPin) {
    val abortId = synchronized(jobLock) {
      pendingFileJobs.removeAll { fj ->
        if (fj.pin == pin) { fj.cancelled = true; true } else false
      }
      pendingStreams.removeAll { sh ->
        if (sh.pin == pin) { sh.markCancelledLocked(); true } else false
      }
      if (currentPin == pin && currentJob != 0L) {
        val old = currentJob
        currentJob = 0L
        currentPin = null
        currentIsLive = false
        old
      } else 0L
    }
    if (abortId != 0L) session.abort(abortId)
  }

  /** Frees the model if it's one of [pins] (before a file it reads is deleted). */
  fun unload(vararg pins: ModelPin): Future<*> {
    if (session.loaded in pins) session.abortWarmUp()
    return worker.submit { if (session.loaded in pins) session.free() }
  }

  /** For tests: shuts down the worker thread. */
  internal fun shutdown() {
    worker.shutdownNow()
  }

  private fun cancelOlderFileJobsLocked(newerJob: Long) {
    pendingFileJobs.removeAll { fj ->
      if (fj.job < newerJob) { fj.cancelled = true; true } else false
    }
  }
}
