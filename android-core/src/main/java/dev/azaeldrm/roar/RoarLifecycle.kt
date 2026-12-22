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
)

/** Pure-Kotlin callback for [RoarCoordinator.stop] and [RoarCoordinator.transcribeFile]. */
internal interface CoordinatorCallback {
  fun onResult(heard: CoordinatorHeard?)
  fun onError(error: CoordinatorError)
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

  /** Opens a new recording for [pin]; superseded starts cancel/release their take and return cleanly. */
  fun start(pin: ModelPin, hints: String?) {
    val mine: Long
    val myPinGen: Long
    val prevRec: RecordingTake?
    val prevStream: SpeechWorker.StreamHandle?
    val prevStopping: List<RecordingTake>
    synchronized(stateLock) {
      if (closed) throw CoordinatorError("failed", "Roar is closed")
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

    val handle = engine.newStream(pin, fileFor(pin), hints)
    val take: RecordingTake
    try {
      take = createTake(pin) { piece -> handle.submitPiece(piece) }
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
      if (closed || generation != mine || (pinGenerations[pin] ?: 0L) != myPinGen) {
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
      return
    }
    log("dictation start: model=${pin.id} hints=${if (hints.isNullOrBlank()) "none" else "yes"} model_loaded=${engine.loadedPin == pin}")
    handle.begin()
  }

  /** Stops the active recording immediately on the caller thread and queues transcription onto [stopQueue]. */
  fun stop(hints: String?, callback: CoordinatorCallback) {
    val cb = wrapOnce(callback)
    val claimed: Pair<RecordingTake, SpeechWorker.StreamHandle?>? = synchronized(stateLock) {
      if (closed) return@synchronized null
      val t = activeTake ?: return@synchronized null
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

  /**
   * Queues a file transcription with one job ID from before WAV read through prepare and transcribe.
   * Files and stopped dictations are transcribed in the order asked, each giving its result; a live dictation (even one
   * whose microphone is still opening) always wins, and a file asked for or reached during one gives null.
   */
  fun transcribeFile(model: String, path: String, hints: String?, callback: CoordinatorCallback) {
    val cb = wrapOnce(callback)
    val pin = ModelPin.named(model)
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
          val pcm = readWav(path)
          if (closed || stopQueue.isClosed || !fileJob.isCurrent) {
            Thread.interrupted()
            cb.onResult(null)
            return@submit
          }
          if (pcm.capacity() == 0) {
            cb.onError(CoordinatorError("silent", "Nothing heard"))
            return@submit
          }
          engine.prepare(fileJob, fileFor(pin)).get() // loaded and warmed first, so ms is steady-state transcription alone
          if (closed || stopQueue.isClosed || !fileJob.isCurrent) {
            Thread.interrupted()
            cb.onResult(null)
            return@submit
          }
          val heard = engine.transcribe(fileJob, fileFor(pin), pcm, hints).get()
          if (closed || stopQueue.isClosed || !fileJob.isCurrent) {
            Thread.interrupted()
            cb.onResult(null)
            return@submit
          }
          val audioMs = pcm.capacity() * 1000L / RATE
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
          } else {
            cb.onError(CoordinatorError("file", e.message ?: "Couldn't read $path", e))
          }
        }
      },
    )
  }

  /** Cancels any active/loading/queued work for [pin], unloads [pin], and deletes its files without disturbing other models. */
  fun deleteModel(pin: ModelPin) {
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
    onDeleteAfterUnload(pin)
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
    loadMs = engine.loadMs,
  )
}

/** What went wrong, short, for the error line: the innermost cause's kind and message. */
internal fun errorReason(e: Throwable?): String {
  var c = e ?: return "unknown"
  while (c.cause != null && c.cause !== c) c = c.cause!!
  return listOfNotNull(c.javaClass.simpleName, c.message?.take(120)).joinToString(": ")
}
