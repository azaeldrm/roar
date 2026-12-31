package dev.azaeldrm.roar

/**
 * Caller-fed live transcription session layered on top of a core [Roar] instance.
 * Expects 16 kHz mono PCM; [feed] is safe on an audio thread and buffers audio while hardware is yielded.
 */
class RoarLiveSession @JvmOverloads constructor(
  roar: Roar,
  hints: String? = null,
  language: String? = null,
  listener: TranscribeListener? = null,
) : AutoCloseable {
  private val runner = LiveSessionRunner(
    transcribe = { samples, options, cb -> roar.transcribe(samples, options, cb) },
    cancelJob = { job -> roar.cancel(job) },
    currentRoute = { roar.route },
    strict = roar.model.strict,
    hints = hints,
    language = language,
    listener = listener,
  )

  /** Feeds 16 kHz mono int16 PCM samples `[offset, offset + count)`. Safe on an audio thread. */
  @JvmOverloads
  fun feed(samples: ShortArray, offset: Int = 0, count: Int = samples.size - offset) {
    runner.feed(samples, offset, count)
  }

  /** Feeds 16 kHz mono float PCM samples `[offset, offset + count)`. Safe on an audio thread. */
  @JvmOverloads
  fun feed(samples: FloatArray, offset: Int = 0, count: Int = samples.size - offset) {
    runner.feed(samples, offset, count)
  }

  /** Ends the session, drains remaining audio, and returns the final [TranscribeResult]. Blocks; not on main thread. */
  @JvmOverloads
  fun finish(hints: String? = null): TranscribeResult = runner.finish(hints)

  /** Cancels the session and any in-flight piece transcription. */
  fun cancel() = runner.cancel()

  /** Cancels the session, joins the background worker, and frees native buffers. */
  override fun close() = runner.close()
}
