package dev.azaeldrm.roar

import java.nio.ByteBuffer
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Pure-Kotlin driver behind [RoarLiveSession].
 * Feeds 16 kHz mono PCM into a native [LiveSession] on any thread while a background worker thread invokes
 * [transcribe] once per due piece. Because each piece is an independent [transcribe] call, calling
 * `roar.yieldHardware()` pauses cleanly between pieces while incoming audio keeps buffering.
 */
internal class LiveSessionRunner(
  private val transcribe: (FloatArray, TranscribeOptions, TranscribeListener?) -> TranscribeResult,
  private val cancelJob: (Long) -> Unit,
  private val currentRoute: () -> Route,
  private val strict: Boolean = false,
  private val hints: String? = null,
  private val language: String? = null,
  private val listener: TranscribeListener? = null,
  private val sessionJob: Long = nextJob(),
  private val spawnThread: (Runnable) -> Thread = { r -> Thread(r, "roar-live-session").apply { isDaemon = true; start() } },
) : AutoCloseable {
  private val session = LiveSession(hints = hints, language = normalizeLanguage(language), strict = strict)
  private val wake = Object()
  private val finishRequested = AtomicBoolean(false)
  private val cancelled = AtomicBoolean(false)
  private val closed = AtomicBoolean(false)
  private val stoppedByListener = AtomicBoolean(false)
  private var workerDone = false
  private var finishKind = -1
  private var finishAudioMs = 0L
  private var failure: Throwable? = null

  private var lastRoute: Route = Route.CPU
  private var lastRouteDetail: String = "CPU"
  private var lastLanguage: String? = normalizeLanguage(language)
  private var fellBack = false
  private var fallbackReason: HardwareReason? = null
  private var hardwareWaitMs = 0.0
  private var firstOutputMs = -1.0
  private var totalMs = 0.0
  private var melMs = 0.0
  private var encodeMs = 0.0
  private var decodeMs = 0.0
  private var swapMs = 0.0
  private var finalText = ""
  private var sessionStartNs = 0L
  private var muted = false

  private val worker: Thread = spawnThread { runWorker() }

  /** Feeds 16 kHz mono int16 PCM samples. Safe on an audio thread; no-op after finish, cancel, or close. */
  fun feed(samples: ShortArray, offset: Int = 0, count: Int = samples.size - offset): LiveSession.Fed? {
    if (finishRequested.get() || cancelled.get() || closed.get()) return null
    val fed = session.feed(samples, offset, count) ?: return null
    handleFed(fed)
    return fed
  }

  /** Feeds 16 kHz mono float PCM samples. Safe on an audio thread; no-op after finish, cancel, or close. */
  fun feed(samples: FloatArray, offset: Int = 0, count: Int = samples.size - offset): LiveSession.Fed? {
    if (finishRequested.get() || cancelled.get() || closed.get()) return null
    val fed = session.feed(samples, offset, count) ?: return null
    handleFed(fed)
    return fed
  }

  /** Feeds 16 kHz mono int16 PCM samples from a direct [ByteBuffer]. */
  fun feed(pcm: ByteBuffer, offset: Int, count: Int): LiveSession.Fed? {
    if (finishRequested.get() || cancelled.get() || closed.get()) return null
    val fed = session.feed(pcm, offset, count) ?: return null
    handleFed(fed)
    return fed
  }

  private fun handleFed(fed: LiveSession.Fed) {
    if (fed.muted) {
      synchronized(wake) {
        muted = true
        wake.notifyAll()
      }
      return
    }
    if (fed.ready) {
      synchronized(wake) { wake.notifyAll() }
    }
  }

  /** Ends the stream, drains remaining audio, and returns the final [TranscribeResult]. */
  fun finish(hints: String? = null): TranscribeResult {
    if (cancelled.get() || closed.get()) {
      throw RoarException.of(ErrorKind.CANCELLED, "live session cancelled")
    }
    if (finishRequested.compareAndSet(false, true)) {
      val fin = session.finish(hints)
      synchronized(wake) {
        if (fin != null) {
          finishKind = fin.kind
          finishAudioMs = fin.audioMs
        }
        wake.notifyAll()
      }
    }
    synchronized(wake) {
      while (!workerDone && !cancelled.get()) {
        try {
          wake.wait()
        } catch (e: InterruptedException) {
          Thread.currentThread().interrupt()
          throw RoarException.of(ErrorKind.CANCELLED, "interrupted waiting for live session", e)
        }
      }
    }
    if (cancelled.get()) {
      throw RoarException.of(ErrorKind.CANCELLED, "live session cancelled")
    }
    failure?.let { err ->
      if (err is RoarException) throw err
      throw RoarException.of(ErrorKind.INTERNAL, err.message ?: "live session failed", err)
    }
    if (muted || finishKind == LiveSession.FINISH_SILENT) {
      throw RoarException.of(ErrorKind.INPUT, if (muted) "microphone is muted" else "no speech detected")
    }
    val effectiveFirst = if (firstOutputMs >= 0.0) firstOutputMs else totalMs
    return TranscribeResult(
      job = sessionJob,
      route = lastRoute,
      fellBack = fellBack,
      fallbackReason = fallbackReason,
      hardwareWaitMs = hardwareWaitMs,
      firstOutputMs = effectiveFirst,
      totalMs = totalMs,
      stopped = stoppedByListener.get(),
      text = finalText,
      routeDetail = lastRouteDetail,
      language = lastLanguage,
      audioMs = finishAudioMs,
      melMs = melMs,
      encodeMs = encodeMs,
      decodeMs = decodeMs,
      swapMs = swapMs,
    )
  }

  fun cancel() {
    if (cancelled.compareAndSet(false, true)) {
      cancelJob(sessionJob)
      synchronized(wake) { wake.notifyAll() }
    }
  }

  override fun close() {
    if (!closed.compareAndSet(false, true)) return
    cancel()
    if (Thread.currentThread() !== worker) {
      try {
        worker.join(5_000L)
      } catch (_: InterruptedException) {
        Thread.currentThread().interrupt()
      }
    }
    session.close()
  }

  private fun runWorker() {
    sessionStartNs = System.nanoTime()
    try {
      while (!cancelled.get() && !stoppedByListener.get()) {
        val job = session.nextJob()
        if (job == null) {
          val shouldExit = synchronized(wake) {
            if (cancelled.get() || stoppedByListener.get()) {
              true
            } else if (finishRequested.get() || muted) {
              true
            } else {
              try {
                wake.wait(50L)
              } catch (_: InterruptedException) {
                true
              }
              false
            }
          }
          if (shouldExit) break
          continue
        }

        val samples = FloatArray(job.pcm.capacity())
        job.pcm.rewind()
        job.pcm.get(samples)

        val result = try {
          transcribe(
            samples,
            TranscribeOptions(
              job = sessionJob,
              hints = job.hints,
              language = job.language,
              strict = strict,
            ),
            null,
          )
        } catch (e: RoarException) {
          if (e.kind == ErrorKind.CANCELLED) {
            cancelled.set(true)
            break
          }
          session.accept(null, null, 0.0, currentRoute().ordinal)
          failure = e
          break
        } catch (t: Throwable) {
          session.accept(null, null, 0.0, currentRoute().ordinal)
          failure = t
          break
        }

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

        session.accept(result.text, result.language, result.totalMs, result.route.ordinal)
        val update = session.text()
        if (update != null) {
          finalText = update.committed + update.partial
          update.language?.let { lastLanguage = it }
          if (update.changed && listener != null) {
            if (firstOutputMs < 0.0) {
              firstOutputMs = (System.nanoTime() - sessionStartNs) / 1_000_000.0
            }
            val cont = try {
              listener.onText(update.committed, update.partial)
            } catch (t: Throwable) {
              failure = t
              false
            }
            if (!cont) {
              stoppedByListener.set(true)
              break
            }
          }
        }
      }
      if (!cancelled.get() && failure == null && !stoppedByListener.get()) {
        val update = session.text()
        if (update != null) {
          finalText = (update.committed + update.partial).trim()
          update.language?.let { lastLanguage = it }
        }
      }
    } finally {
      synchronized(wake) {
        workerDone = true
        wake.notifyAll()
      }
    }
  }
}
