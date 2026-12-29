package dev.azaeldrm.roar

import java.io.File
import java.nio.FloatBuffer
import java.util.concurrent.ExecutionException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.atomic.AtomicBoolean

/** Recording handle managed by [RoarCoordinator] (implemented by [Recorder] / [RecorderRunner]). */
internal interface RecordingTake {
  val pin: ModelPin
  val wasCancelled: Boolean
  val streamNote: String?
  fun start()
  fun requestFinish()
  fun finish(): Take
  fun awaitRelease(timeoutMs: Long)
  fun cancel(awaitReleaseMs: Long = 0L)
}

/** Pure-Kotlin error carried by [RoarCoordinator] and mapped to `RoarException` by [Roar]. */
internal class CoordinatorError(val code: String, message: String, cause: Throwable? = null) : RuntimeException(message, cause)

/** Pure-Kotlin transcription outcome delivered by [RoarCoordinator]. */
internal class CoordinatorHeard(
  val text: String,
  val model: String,
  val audioMs: Long,
  val ms: Long,
  val waitMs: Long,
  val fellBack: Boolean,
  val processor: String,
  val loadMs: Long,
  val route: String = processor,
  val fallbackReason: String? = null,
)

/** Pure-Kotlin load outcome delivered by [RoarCoordinator.load]. */
internal class CoordinatorLoadResult(
  val model: String,
  val loadMs: Long,
  val warmUpMs: Long,
  val alreadyLoaded: Boolean,
  val processor: String,
  val route: String,
  val fellBack: Boolean,
  val fallbackReason: String?,
)

/** Pure-Kotlin callback for [RoarCoordinator.stop], [RoarCoordinator.transcribeFile], and [RoarCoordinator.transcribeSamples]. */
internal interface CoordinatorCallback {
  fun onResult(heard: CoordinatorHeard?)
  fun onError(error: CoordinatorError)
}

/** Pure-Kotlin callback for [RoarCoordinator.load]. */
internal interface CoordinatorLoadCallback {
  fun onLoaded(result: CoordinatorLoadResult?)
  fun onError(error: CoordinatorError)
}

/** Pure-Kotlin callback for [RoarCoordinator.unload]. */
internal interface CoordinatorUnloadCallback {
  fun onUnloaded(unloaded: Boolean)
}

/**
 * Copies [samples] synchronously into a zero-padded direct [FloatBuffer] (at least [MIN_PAD_SAMPLES] floats when
 * non-empty) and returns `(buffer, originalSampleCount)` so callers may reuse or wipe [samples] right after return.
 */
internal fun copySamplesToDirect(samples: FloatArray): Pair<FloatBuffer, Int> {
  val count = samples.size
  if (count == 0) return directFloats(0) to 0
  val buf = directFloats(maxOf(count, MIN_PAD_SAMPLES))
  buf.put(samples)
  buf.rewind()
  return buf to count
}

/**
 * Single-thread callback executor that guarantees every submitted callback settles exactly once (never while holding a
 * lock): [close] marks closed, interrupts the running task, and drains every queued task with its cancellation callback;
 * submissions during or after [close] settle via cancellation without throwing `RejectedExecutionException`.
 */
internal class StopQueue(
  private val executor: ExecutorService = Executors.newSingleThreadExecutor { Thread(it, "roar stop") },
) {
  private val lock = Any()
  @Volatile var isClosed: Boolean = false
    private set

  private class Task(
    private val onCancelled: () -> Unit,
    private val body: () -> Unit,
  ) : Runnable {
    private val claimed = AtomicBoolean(false)

    override fun run() {
      if (!claimed.compareAndSet(false, true)) return
      body()
    }

    fun cancel() {
      if (claimed.compareAndSet(false, true)) onCancelled()
    }
  }

  /** Marks closed early so concurrent submissions settle immediately while [close] finishes mic teardown. */
  fun markClosing() {
    synchronized(lock) { isClosed = true }
  }

  /** Enqueues [body] on the stop thread, or invokes [onCancelled] immediately outside any lock if closed. */
  fun submit(onCancelled: () -> Unit, body: () -> Unit) {
    val task = Task(onCancelled, body)
    val accepted = synchronized(lock) {
      if (isClosed) {
        false
      } else {
        try {
          executor.execute(task)
          true
        } catch (_: RejectedExecutionException) {
          false
        }
      }
    }
    if (!accepted) task.cancel()
  }

  /** Marks closed, interrupts the running task, and settles all queued tasks outside any lock. */
  fun close() {
    val drained: List<Runnable> = synchronized(lock) {
      isClosed = true
      executor.shutdownNow()
    }
    for (r in drained) {
      (r as? Task)?.cancel()
    }
  }
}

/** [RecordingTake] whose audio is pushed from caller-owned buffers via [feed] (no microphone needed). */
internal class LiveTranscriptTake(
  override val pin: ModelPin,
  private val live: LiveSession,
  private val onReady: () -> Unit,
) : RecordingTake {
  @Volatile private var stopped = false
  @Volatile private var cancelled = false
  @Volatile private var sawMuted = false
  override val wasCancelled: Boolean get() = cancelled
  override val streamNote: String? get() = null

  override fun start() {}

  fun feed(samples: ShortArray, offset: Int, count: Int) {
    if (stopped || cancelled) return
    val fed = live.feed(samples, offset, count) ?: return
    if (fed.muted) sawMuted = true
    if (fed.ready && !stopped && !cancelled) onReady()
  }

  fun feed(samples: FloatArray, offset: Int, count: Int) {
    if (stopped || cancelled) return
    val fed = live.feed(samples, offset, count) ?: return
    if (fed.muted) sawMuted = true
    if (fed.ready && !stopped && !cancelled) onReady()
  }

  override fun requestFinish() {
    stopped = true
  }

  override fun finish(): Take {
    stopped = true
    return when {
      cancelled -> Take.Cancelled
      sawMuted -> Take.Muted
      else -> Take.Live(0L)
    }
  }

  override fun awaitRelease(timeoutMs: Long) {}

  override fun cancel(awaitReleaseMs: Long) {
    cancelled = true
  }
}

/**
 * Pure-Kotlin lifecycle coordinator for [Roar]: arbitrates `start`, `stop`, `cancel`, `transcribeFile`, `deleteModel`,
 * and `close` across the recording slot, `StopQueue`, and [SpeechWorker].
 */
internal class RoarCoordinator(
  private val engine: SpeechWorker,
  private val stopQueue: StopQueue,
  private val createTake: (pin: ModelPin, onPiece: (AudioPiece) -> Unit) -> RecordingTake,
  private val fileFor: (ModelPin) -> (() -> File?),
  private val readWav: (String) -> FloatBuffer,
  private val log: (String) -> Unit,
  private val onDeleteAfterUnload: (ModelPin) -> Unit = {},
  private val onCloseExtras: () -> Unit = {},
  private val awaitMicMs: Long = 200L,
  private val resolvePin: (String) -> ModelPin? = ModelPin::named,
  private val isPinValid: (ModelPin) -> Boolean = { true },
  private val createLiveTake: ((pin: ModelPin, live: LiveSession, onReady: () -> Unit) -> RecordingTake)? = null,
) {
  private val stateLock = Any()
  @Volatile private var closed = false
  val isClosed: Boolean get() = closed
  private var generation = 0L
  /** The [generation] of a [start] whose microphone is still opening; it counts as live until it opens or is replaced. */
  private var opening = 0L
  private val pinGenerations = HashMap<ModelPin, Long>()
  private var activeTake: RecordingTake? = null
  private var activeStream: SpeechWorker.StreamHandle? = null
  private val stoppingTakes = LinkedHashSet<RecordingTake>()

  private fun isLiveLocked() = activeTake != null || (opening != 0L && opening == generation)
  private fun hasActiveRecording(): Boolean = synchronized(stateLock) { isLiveLocked() }
  private fun doneOpening(mine: Long) = synchronized(stateLock) { if (opening == mine) opening = 0L }

  private fun wrapOnce(cb: CoordinatorCallback): CoordinatorCallback {
    val settled = AtomicBoolean(false)
    return object : CoordinatorCallback {
      override fun onResult(heard: CoordinatorHeard?) {
        if (settled.compareAndSet(false, true)) cb.onResult(heard)
      }
      override fun onError(error: CoordinatorError) {
        if (settled.compareAndSet(false, true)) cb.onError(error)
      }
    }
  }

  private fun wrapOnce(cb: CoordinatorLoadCallback): CoordinatorLoadCallback {
    val settled = AtomicBoolean(false)
    return object : CoordinatorLoadCallback {
      override fun onLoaded(result: CoordinatorLoadResult?) {
        if (settled.compareAndSet(false, true)) cb.onLoaded(result)
      }
      override fun onError(error: CoordinatorError) {
        if (settled.compareAndSet(false, true)) cb.onError(error)
      }
    }
  }

  private fun wrapOnce(cb: CoordinatorUnloadCallback): CoordinatorUnloadCallback {
    val settled = AtomicBoolean(false)
    return object : CoordinatorUnloadCallback {
      override fun onUnloaded(unloaded: Boolean) {
        if (settled.compareAndSet(false, true)) cb.onUnloaded(unloaded)
      }
    }
  }

  /** Opens a new recording for [pin]; superseded starts cancel/release their take and return cleanly. */
  fun start(pin: ModelPin, hints: String?, live: Boolean = false, onTranscript: ((String, String) -> Unit)? = null) {
    if (!live) {
      startWith(pin, hints, { engine.newStream(pin, fileFor(pin), hints) }) { handle ->
        createTake(pin) { piece -> handle.submitPiece(piece) }
      }
      return
    }
    val factory = checkNotNull(createLiveTake) { "createLiveTake is not configured" }
    startWith(pin, hints, { newLiveHandle(pin, hints, null, onTranscript ?: { _, _ -> }) }) { handle ->
      factory(pin, checkNotNull(handle.live)) { handle.notifyLiveReady() }
    }
  }

  /** Starts a live session whose audio comes from [LiveTranscriptTake.feed], sharing the live slot with [start]. */
  fun openLive(pin: ModelPin, hints: String?, language: String?, onTranscript: (String, String) -> Unit): LiveTranscriptTake {
    val normLang = normalizeLanguage(language)
    return startWith(pin, hints, { newLiveHandle(pin, hints, normLang, onTranscript) }) { handle ->
      LiveTranscriptTake(pin, checkNotNull(handle.live)) { handle.notifyLiveReady() }
    }
  }

  private fun newLiveHandle(pin: ModelPin, hints: String?, language: String?, onTranscript: (String, String) -> Unit) =
    engine.newLiveStream(pin, fileFor(pin), hints, language, LiveSession(hints, language, pin.strict), onTranscript)

  /** Takes the recording slot. The returned take is already cancelled if a newer start or a close won meanwhile. */
  private fun <T : RecordingTake> startWith(
    pin: ModelPin,
    hints: String?,
    newHandle: () -> SpeechWorker.StreamHandle,
    newTake: (SpeechWorker.StreamHandle) -> T,
  ): T {
    val mine: Long
    val myPinGen: Long
    val prevRec: RecordingTake?
    val prevStream: SpeechWorker.StreamHandle?
    val prevStopping: List<RecordingTake>
    synchronized(stateLock) {
      if (closed) throw CoordinatorError("failed", "Roar is closed")
      if (!isPinValid(pin)) throw CoordinatorError("noModel", "Unknown speech model: ${pin.id}")
      mine = ++generation
      opening = mine
      myPinGen = pinGenerations[pin] ?: 0L
      prevRec = activeTake
      prevStream = activeStream
      activeTake = null
      activeStream = null
      prevStopping = stoppingTakes.toList()
    }
    prevRec?.cancel(awaitReleaseMs = awaitMicMs)
    prevStream?.cancel()
    prevStopping.forEach { it.awaitRelease(awaitMicMs) }

    val handle = newHandle()
    val take: T
    try {
      take = newTake(handle)
      take.start()
    } catch (e: SecurityException) {
      doneOpening(mine)
      handle.cancel()
      throw CoordinatorError("permission", "Microphone permission is required", e)
    } catch (e: Throwable) {
      doneOpening(mine)
      handle.cancel()
      throw CoordinatorError("mic", e.message ?: "Microphone unavailable", e)
    }

    val won = synchronized(stateLock) {
      if (opening == mine) opening = 0L
      if (closed || generation != mine || (pinGenerations[pin] ?: 0L) != myPinGen || !isPinValid(pin)) {
        false
      } else {
        activeTake = take
        activeStream = handle
        true
      }
    }
    if (!won) {
      take.cancel(awaitReleaseMs = awaitMicMs)
      handle.cancel()
      return take
    }
    val liveTag = if (handle.live != null) " live=true" else ""
    log("dictation start: model=${pin.id} hints=${if (hints.isNullOrBlank()) "none" else "yes"} model_loaded=${engine.loadedPin == pin}$liveTag")
    handle.begin()
    return take
  }

  /** Stops the active recording immediately on the caller thread and queues transcription onto [stopQueue]. */
  fun stop(hints: String?, callback: CoordinatorCallback) = stopInternal(expectedTake = null, hints = hints, callback = callback)

  /** Stops [expectedTake] only if it is still the active recording; otherwise delivers null without touching the current one. */
  fun stopTake(expectedTake: RecordingTake, hints: String?, callback: CoordinatorCallback) =
    stopInternal(expectedTake = expectedTake, hints = hints, callback = callback)

  private fun stopInternal(expectedTake: RecordingTake?, hints: String?, callback: CoordinatorCallback) {
    val cb = wrapOnce(callback)
    val claimed: Pair<RecordingTake, SpeechWorker.StreamHandle?>? = synchronized(stateLock) {
      if (closed) return@synchronized null
      val t = activeTake ?: return@synchronized null
      if (expectedTake != null && t !== expectedTake) return@synchronized null
      val s = activeStream
      activeTake = null
      activeStream = null
      stoppingTakes += t
      t to s
    }
    if (claimed == null) {
      cb.onResult(null)
      return
    }
    val (take, stream) = claimed
    // Signal the recorder immediately so a stop() queued behind transcribeFile() releases the mic right away.
    take.requestFinish()
    stream?.markStopped()

    stopQueue.submit(
      onCancelled = {
        synchronized(stateLock) { stoppingTakes.remove(take) }
        take.cancel()
        stream?.cancel()
        cb.onResult(null)
      },
      body = {
        try {
          if (closed || stopQueue.isClosed) {
            take.cancel()
            stream?.cancel()
            Thread.interrupted()
            cb.onResult(null)
            return@submit
          }
          val got = take.finish()
          take.streamNote?.let { note -> log("stream: $note") }
          if (closed || stopQueue.isClosed) {
            stream?.cancel()
            Thread.interrupted()
            cb.onResult(null)
            return@submit
          }
          when (got) {
            is Take.Speech -> {
              val heard = if (take.wasCancelled) null else stream?.finishSingle(got.pcm, got.ms, hints)?.get()
              if (closed || stopQueue.isClosed) {
                Thread.interrupted()
                cb.onResult(null)
              } else {
                cb.onResult(heard?.let { toHeard(it, take.pin.id, got.ms) })
              }
            }
            is Take.Streamed -> {
              val heard = if (take.wasCancelled) null else stream?.finish(got.tail, got.ms, hints)?.get()
              if (closed || stopQueue.isClosed) {
                Thread.interrupted()
                cb.onResult(null)
              } else {
                cb.onResult(heard?.let { toHeard(it, take.pin.id, got.ms) })
              }
            }
            is Take.Live -> {
              val heard = if (take.wasCancelled) null else stream?.finishLive(got.ms, hints)?.get()
              if (closed || stopQueue.isClosed) {
                Thread.interrupted()
                cb.onResult(null)
              } else {
                cb.onResult(heard?.let { toHeard(it, take.pin.id, if (it.audioMs >= 0L) it.audioMs else got.ms) })
              }
            }
            Take.Silent -> { stream?.cancel(); cb.onError(CoordinatorError("silent", "Nothing heard")) }
            Take.Muted -> { stream?.cancel(); cb.onError(CoordinatorError("muted", "The phone muted the microphone")) }
            Take.Cancelled -> { stream?.cancel(); cb.onResult(null) }
          }
        } catch (e: InterruptedException) {
          stream?.cancel()
          if (closed || stopQueue.isClosed) {
            Thread.interrupted()
            cb.onResult(null)
          } else {
            cb.onError(CoordinatorError("failed", "Transcription failed (${errorReason(e)})", e))
          }
        } catch (e: ExecutionException) {
          if (closed || stopQueue.isClosed) {
            Thread.interrupted()
            cb.onResult(null)
          } else {
            val cause = e.cause
            cb.onError(
              if (cause is EngineError) CoordinatorError(cause.code, cause.message ?: "Transcription failed")
              else CoordinatorError("failed", "Transcription failed (${errorReason(cause)})", cause)
            )
          }
        } catch (e: Throwable) {
          if (closed || stopQueue.isClosed) {
            Thread.interrupted()
            cb.onResult(null)
          } else {
            cb.onError(CoordinatorError("failed", "Transcription failed (${errorReason(e)})", e))
          }
        } finally {
          synchronized(stateLock) { stoppingTakes.remove(take) }
        }
      },
    )
  }

  /** Drops any active recording or aborts any in-flight/queued transcription immediately. */
  fun cancel() {
    val (oldRec, oldStream) = synchronized(stateLock) {
      generation++
      val pair = activeTake to activeStream
      activeTake = null
      activeStream = null
      pair
    }
    oldRec?.cancel()
    oldStream?.cancel()
    runCatching { engine.cancel() }
  }

  /** Cancels [expectedTake] only if it is still active; a no-op if already replaced or finished. */
  fun cancelTake(expectedTake: RecordingTake) {
    val (oldRec, oldStream) = synchronized(stateLock) {
      if (activeTake !== expectedTake) return@synchronized null
      generation++
      val pair = activeTake to activeStream
      activeTake = null
      activeStream = null
      pair
    } ?: return
    oldRec?.cancel()
    oldStream?.cancel()
  }

  /**
   * Queues a file transcription with one job ID from before WAV read through prepare and transcribe.
   * Files and stopped dictations are transcribed in the order asked, each giving its result; a live dictation (even one
   * whose microphone is still opening) always wins, and a file asked for or reached during one gives null.
   */
  fun transcribeFile(model: String, path: String, hints: String?, callback: CoordinatorCallback) {
    transcribeAudio(model, hints, language = null, sourceErrorPath = path, callback = callback) {
      val pcm = readWav(path)
      pcm to pcm.capacity()
    }
  }

  /**
   * Copies [samples] synchronously into a zero-padded direct buffer and queues transcription on the same path as
   * [transcribeFile]. [audioMs] is computed from the caller's sample count, not the padded buffer length.
   */
  fun transcribeSamples(
    model: String,
    samples: FloatArray,
    hints: String?,
    language: String?,
    callback: CoordinatorCallback,
  ) {
    val copied = copySamplesToDirect(samples)
    transcribeAudio(model, hints, language = normalizeLanguage(language), sourceErrorPath = null, callback = callback) { copied }
  }

  private fun transcribeAudio(
    model: String,
    hints: String?,
    language: String?,
    sourceErrorPath: String?,
    callback: CoordinatorCallback,
    audioSource: () -> Pair<FloatBuffer, Int>,
  ) {
    val cb = wrapOnce(callback)
    val pin = resolvePin(model)
    if (pin == null) {
      stopQueue.submit(
        onCancelled = { cb.onResult(null) },
        body = {
          if (closed || stopQueue.isClosed) {
            Thread.interrupted()
            cb.onResult(null)
          } else {
            cb.onError(CoordinatorError("noModel", "Unknown speech model: $model"))
          }
        },
      )
      return
    }

    val fileJob = engine.newFileJob(pin)
    val liveAtRequest: Boolean
    val alreadyClosed: Boolean
    synchronized(stateLock) {
      alreadyClosed = closed
      liveAtRequest = isLiveLocked()
    }
    if (alreadyClosed) {
      fileJob.cancel()
      cb.onResult(null)
      return
    }

    stopQueue.submit(
      onCancelled = {
        fileJob.cancel()
        cb.onResult(null)
      },
      body = {
        try {
          if (closed || stopQueue.isClosed || fileJob.cancelled || liveAtRequest || hasActiveRecording()) {
            fileJob.cancel()
            Thread.interrupted()
            cb.onResult(null)
            return@submit
          }
          if (!engine.beginFileJob(fileJob)) {
            cb.onResult(null)
            return@submit
          }
          val (pcm, sampleCount) = audioSource()
          if (closed || stopQueue.isClosed || !fileJob.isCurrent) {
            Thread.interrupted()
            cb.onResult(null)
            return@submit
          }
          if (sampleCount == 0 || pcm.capacity() == 0) {
            cb.onError(CoordinatorError("silent", "Nothing heard"))
            return@submit
          }
          engine.prepare(fileJob, fileFor(pin)).get() // loaded and warmed first, so ms is steady-state transcription alone
          if (closed || stopQueue.isClosed || !fileJob.isCurrent) {
            Thread.interrupted()
            cb.onResult(null)
            return@submit
          }
          val audioMs = sampleCount.toLong() * 1000L / RATE
          val heard = engine.transcribe(fileJob, fileFor(pin), pcm, hints, language = language, audioMs = audioMs).get()
          if (closed || stopQueue.isClosed || !fileJob.isCurrent) {
            Thread.interrupted()
            cb.onResult(null)
            return@submit
          }
          cb.onResult(heard?.let { toHeard(it, pin.id, audioMs) })
        } catch (e: InterruptedException) {
          fileJob.cancel()
          if (closed || stopQueue.isClosed) {
            Thread.interrupted()
            cb.onResult(null)
          } else {
            cb.onError(CoordinatorError("failed", "Transcription failed (${errorReason(e)})", e))
          }
        } catch (e: CoordinatorError) {
          if (closed || stopQueue.isClosed || !fileJob.isCurrent) {
            Thread.interrupted()
            cb.onResult(null)
          } else {
            cb.onError(e)
          }
        } catch (e: ExecutionException) {
          if (closed || stopQueue.isClosed || !fileJob.isCurrent) {
            Thread.interrupted()
            cb.onResult(null)
          } else {
            val cause = e.cause
            cb.onError(
              if (cause is EngineError) CoordinatorError(cause.code, cause.message ?: "Transcription failed")
              else CoordinatorError("failed", "Transcription failed (${errorReason(cause)})", cause)
            )
          }
        } catch (e: Throwable) {
          if (closed || stopQueue.isClosed || !fileJob.isCurrent) {
            Thread.interrupted()
            cb.onResult(null)
          } else if (sourceErrorPath != null) {
            cb.onError(CoordinatorError("file", e.message ?: "Couldn't read $sourceErrorPath", e))
          } else {
            cb.onError(CoordinatorError("failed", "Transcription failed (${errorReason(e)})", e))
          }
        }
      },
    )
  }

  /**
   * Queues a preload & warm-up job for [model] in the same queue as [transcribeFile]/[transcribeSamples].
   * Delivers null when cancelled, replaced, closed, or while a live dictation is running; propagates load errors
   * (`noModel`, `badModel`, `memory`, `load`) to [CoordinatorLoadCallback.onError].
   */
  fun load(model: String, callback: CoordinatorLoadCallback) {
    val cb = wrapOnce(callback)
    val pin = resolvePin(model)
    if (pin == null) {
      stopQueue.submit(
        onCancelled = { cb.onLoaded(null) },
        body = {
          if (closed || stopQueue.isClosed) {
            Thread.interrupted()
            cb.onLoaded(null)
          } else {
            cb.onError(CoordinatorError("noModel", "Unknown speech model: $model"))
          }
        },
      )
      return
    }

    val fileJob = engine.newFileJob(pin)
    val liveAtRequest: Boolean
    val alreadyClosed: Boolean
    synchronized(stateLock) {
      alreadyClosed = closed
      liveAtRequest = isLiveLocked()
    }
    if (alreadyClosed) {
      fileJob.cancel()
      cb.onLoaded(null)
      return
    }

    stopQueue.submit(
      onCancelled = {
        fileJob.cancel()
        cb.onLoaded(null)
      },
      body = {
        try {
          if (closed || stopQueue.isClosed || fileJob.cancelled || liveAtRequest || hasActiveRecording()) {
            fileJob.cancel()
            Thread.interrupted()
            cb.onLoaded(null)
            return@submit
          }
          if (!engine.beginFileJob(fileJob)) {
            cb.onLoaded(null)
            return@submit
          }
          val res = engine.loadModel(fileJob, fileFor(pin)).get()
          if (closed || stopQueue.isClosed || !fileJob.isCurrent) {
            Thread.interrupted()
            cb.onLoaded(null)
            return@submit
          }
          cb.onLoaded(res?.let {
            CoordinatorLoadResult(
              model = it.model,
              loadMs = it.loadMs,
              warmUpMs = it.warmUpMs,
              alreadyLoaded = it.alreadyLoaded,
              processor = it.processor,
              route = it.route,
              fellBack = it.fellBack,
              fallbackReason = it.fallbackReason,
            )
          })
        } catch (e: InterruptedException) {
          fileJob.cancel()
          if (closed || stopQueue.isClosed) {
            Thread.interrupted()
            cb.onLoaded(null)
          } else {
            cb.onError(CoordinatorError("failed", "Load failed (${errorReason(e)})", e))
          }
        } catch (e: ExecutionException) {
          if (closed || stopQueue.isClosed || !fileJob.isCurrent) {
            Thread.interrupted()
            cb.onLoaded(null)
          } else {
            val cause = e.cause
            cb.onError(
              if (cause is EngineError) CoordinatorError(cause.code, cause.message ?: "Load failed")
              else CoordinatorError("failed", "Load failed (${errorReason(cause)})", cause)
            )
          }
        } catch (e: Throwable) {
          if (closed || stopQueue.isClosed || !fileJob.isCurrent) {
            Thread.interrupted()
            cb.onLoaded(null)
          } else {
            cb.onError(CoordinatorError("failed", "Load failed (${errorReason(e)})", e))
          }
        }
      },
    )
  }

  /**
   * Queues an unload after work already asked for; never interrupts anything and [cancel] does not drop it.
   * Reports `true` when no model remains in memory, or `false` when kept due to an active/opening/pending dictation
   * or a closed instance.
   */
  fun unload(callback: CoordinatorUnloadCallback) {
    val cb = wrapOnce(callback)
    if (closed || stopQueue.isClosed) {
      cb.onUnloaded(false)
      return
    }
    stopQueue.submit(
      onCancelled = { cb.onUnloaded(false) },
      body = {
        try {
          if (closed || stopQueue.isClosed) {
            Thread.interrupted()
            cb.onUnloaded(false)
            return@submit
          }
          val unloaded = engine.unloadIfIdle {
            synchronized(stateLock) { closed || isLiveLocked() }
          }.get()
          cb.onUnloaded(unloaded)
        } catch (_: InterruptedException) {
          Thread.interrupted()
          cb.onUnloaded(false)
        } catch (_: Throwable) {
          cb.onUnloaded(false)
        }
      },
    )
  }

  /** Cancels any active/loading/queued work for [pin], unloads [pin], and runs [afterUnload] without disturbing other models. */
  fun deleteModel(pin: ModelPin, afterUnload: () -> Unit = { onDeleteAfterUnload(pin) }) {
    val toCancel: Pair<RecordingTake?, SpeechWorker.StreamHandle?>?
    val stoppingForPin: List<RecordingTake>
    synchronized(stateLock) {
      pinGenerations[pin] = (pinGenerations[pin] ?: 0L) + 1L
      toCancel = if (activeTake?.pin == pin) {
        generation++
        val pair = activeTake to activeStream
        activeTake = null
        activeStream = null
        pair
      } else null
      stoppingForPin = stoppingTakes.filter { it.pin == pin }
    }
    if (toCancel != null) {
      toCancel.first?.cancel(awaitReleaseMs = awaitMicMs)
      toCancel.second?.cancel()
    }
    stoppingForPin.forEach { it.cancel(awaitReleaseMs = awaitMicMs) }
    engine.cancelIfUsing(pin)
    engine.unload(pin).get()
    afterUnload()
  }

  /** Cancels active recordings and transcriptions, waits briefly for mic release, and settles every queued/running callback. */
  fun close() {
    val oldRec: RecordingTake?
    val oldStream: SpeechWorker.StreamHandle?
    val stopping: List<RecordingTake>
    synchronized(stateLock) {
      closed = true
      generation++
      oldRec = activeTake
      oldStream = activeStream
      activeTake = null
      activeStream = null
      stopping = stoppingTakes.toList()
    }
    stopQueue.markClosing()
    onCloseExtras()
    oldRec?.cancel(awaitReleaseMs = awaitMicMs)
    oldStream?.cancel()
    stopping.forEach { it.cancel(awaitReleaseMs = awaitMicMs) }
    runCatching { engine.cancel() }
    stopQueue.close()
  }

  private fun toHeard(it: EngineHeard, modelId: String, audioMs: Long) = CoordinatorHeard(
    text = it.text.trim(),
    model = modelId,
    audioMs = audioMs,
    ms = it.ms,
    waitMs = it.waitMs,
    fellBack = it.fellBack,
    processor = it.processor,
    loadMs = it.loadMs,
    route = it.route,
    fallbackReason = it.fallbackReason,
  )
}

/** What went wrong, short, for the error line: the innermost cause's kind and message. */
internal fun errorReason(e: Throwable?): String {
  var c = e ?: return "unknown"
  while (c.cause != null && c.cause !== c) c = c.cause!!
  return listOfNotNull(c.javaClass.simpleName, c.message?.take(120)).joinToString(": ")
}
