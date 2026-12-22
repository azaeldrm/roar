package dev.azaeldrm.roar

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.util.Log
import java.io.File
import java.io.InputStream
import java.util.concurrent.Executors

/** Error thrown or delivered to callbacks by [Roar], with a stable machine-readable [code]. */
class RoarException @JvmOverloads constructor(
  /** Stable error code (`"permission"`, `"noModel"`, `"mic"`, `"silent"`, `"muted"`, `"memory"`, `"load"`, `"failed"`, or `"file"`). */
  val code: String,
  message: String,
  cause: Throwable? = null,
) : RuntimeException(message, cause)

/** Download state of a speech model on this phone. */
data class ModelState(
  /** Model ID (`"whisper"`, `"whisperSmall"`, `"nano"`, or `"cohere2b"`). */
  val model: String,
  /** Status: `"absent"`, `"paused"`, `"waiting"`, `"downloading"`, `"ready"`, or `"failed"`. */
  val status: String,
  /** Progress percentage (`0..100`). */
  val percent: Int,
  /** Failure category when [status] is `"failed"` (`"connection"`, `"server"`, or `"space"`), or null. */
  val problem: String?,
  /** Bytes currently stored on this phone for this model. */
  val bytes: Long,
  /** Total download size in bytes. */
  val size: Long,
)

/** Completed transcription result: trimmed text, timings, and processor metadata. */
data class Heard @JvmOverloads constructor(
  /** Transcribed text, trimmed. */
  val text: String,
  /** Requested model ID. */
  val model: String,
  /** Speech duration in milliseconds. */
  val audioMs: Long,
  /** Transcription duration in milliseconds (after stop for live dictation, or after load for file transcription). */
  val ms: Long,
  /** Milliseconds spent waiting for the model to load before transcribing. */
  val waitMs: Long,
  /** True when an NPU route fell back to GPU or CPU for this recording. */
  val fellBack: Boolean,
  /** Processor that ran the model: `"NPU"`, `"GPU"`, or `"CPU"`. */
  val processor: String,
  /** Duration in milliseconds of the engine's most recent model load. */
  val loadMs: Long = 0L,
)

/**
 * On-device Android speech-to-text engine: downloads and verifies models, records from the microphone, and transcribes
 * locally on NPU, GPU, or CPU. Call [close] when done.
 */
class Roar @JvmOverloads constructor(
  context: Context,
  /** Listener for microphone levels and model download changes; may be changed or cleared at any time. */
  @Volatile var listener: Listener? = null,
) : AutoCloseable {

  /** Receives live recording levels and model download updates. */
  interface Listener {
    /** Called ~20 times a second on the recording thread with normalized [level] (`0..1`) and elapsed [ms]. */
    fun onLevel(level: Float, ms: Long) {}
    /** Called on the main thread whenever a model's download state changes. */
    fun onModelChange(state: ModelState) {}
  }

  /** Completion callback for asynchronous [stop] and [transcribeFile] calls. */
  interface Callback {
    /** Called on a background thread with the transcription result, or null when cancelled. */
    fun onResult(heard: Heard?)
    /** Called on a background thread when the operation fails. */
    fun onError(error: RoarException)
  }

  private val app: Context = context.applicationContext
  private val stores = ModelPin.all.associateWith { ModelStore(it, app) }
  private val main = Handler(Looper.getMainLooper())
  // Dedicated background executor for startup cleanup of stale model files.
  private val maintenance = Executors.newSingleThreadExecutor { Thread(it, "roar maintenance") }
  private val dspSource = AndroidDspSource(app)
  private val dspPackaged by lazy { DspAssets.isPackaged(dspSource) }
  private val coordinator = RoarCoordinator(
    engine = Engine.core,
    stopQueue = StopQueue(),
    createTake = { pin, onPiece ->
      Recorder(
        pin = pin,
        onLevel = { level, ms ->
          // ~20 a second, as they come: the waveform wants them all.
          runCatching { listener?.onLevel(level, ms) }
        },
        onPiece = onPiece,
        cpuOnly = ModelPin.encodesOnCpu(pin, gpuSupported, npuSupported),
      )
    },
    fileFor = ::file,
    readWav = { path -> Wav.samples(File(path).readBytes()) },
    log = { Log.i("roar", it) },
    onDeleteAfterUnload = { pin -> store(pin).delete() },
    onCloseExtras = {
      listener = null
      stores.values.forEach { it.close() }
      maintenance.shutdownNow()
    },
  )

  init {
    // Compiled GPU kernels survive app runs (the first load compiles them; later ones read them back).
    Engine.kernelCache = File(app.cacheDir, "opencl-kernels")
    Engine.dspAssetPresent = { dspPackaged }
    Engine.dspLibDir = { DspAssets.ensureExtracted(File(app.filesDir, "roar-dsp"), appVersionTag(app), dspSource) }

    stores.forEach { (pin, store) ->
      store.onChange = {
        main.post {
          runCatching { listener?.onModelChange(describe(pin)) }
        }
      }
    }

    // Remove stale model files and folders left behind by earlier pins or versions.
    app.noBackupFilesDir?.let { dir ->
      maintenance.execute {
        ModelPin.leftovers(dir.list()?.toList().orEmpty()).forEach { File(dir, it).deleteRecursively() }
      }
    }
  }

  /** Whether this phone has the Hexagon v75 NPU and this APK packages the DSP skeleton asset. */
  val npuSupported: Boolean get() = Engine.npuSupported

  /** Whether this phone can load the OpenCL GPU engine (Adreno/Intel GPU, or NPU-capable Snapdragon). */
  val gpuSupported: Boolean get() = Engine.gpuEngineUsable

  /** Duration in milliseconds of the engine's most recent model load. */
  val lastLoadMs: Long get() = Engine.loadMs

  /** All user-facing model IDs offered by the catalog (`["whisper", "whisperSmall", "nano", "cohere2b"]`). */
  val models: List<String> get() = Catalog.models

  /** Refreshes and returns the current download state of [model]. */
  @Throws(RoarException::class)
  fun modelState(model: String): ModelState {
    val pin = pin(model)
    store(pin).refresh()
    return describe(pin)
  }

  /** Starts or resumes downloading [model]; progress arrives via [Listener.onModelChange]. */
  @JvmOverloads
  @Throws(RoarException::class)
  fun downloadModel(model: String, mobileData: Boolean = false) {
    store(pin(model)).download(mobileData)
  }

  /** Sets whether model downloads may use metered mobile data without asking; enabling resumes waiting downloads. */
  fun setMobileDataDownloads(allow: Boolean) {
    ModelStore.setAllowMobileData(app, allow)
    if (allow) stores.values.forEach { it.resumeIfWaiting() }
  }

  /**
   * Blocks until any active recording or transcription using [model] stops and the model unloads, then deletes its
   * installed file and any partial download.
   */
  @Throws(RoarException::class)
  fun deleteModel(model: String) {
    coordinator.deleteModel(pin(model))
  }

  /**
   * Blocks briefly to stop any previous recording and open the microphone for [model], then loads the model and
   * transcribes finished speech stretches in the background with [hints].
   */
  @JvmOverloads
  @Throws(RoarException::class)
  fun start(model: String, hints: String? = null) {
    if (coordinator.isClosed) throw RoarException("failed", "Roar is closed")
    val pin = pin(model)
    if (app.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
      throw RoarException("permission", "Microphone permission is required")
    }
    store(pin).refresh()
    if (store(pin).installed() == null) {
      throw RoarException("noModel", "The speech model isn't ready on this phone")
    }
    try {
      coordinator.start(pin, hints)
    } catch (e: CoordinatorError) {
      throw RoarException(e.code, e.message ?: "Microphone unavailable", e.cause)
    }
  }

  /** Stops the active recording and delivers the transcript (or null if cancelled/idle) to [callback]. */
  fun stop(callback: Callback) = stop(null, callback)

  /** Stops the active recording and delivers the transcript using [hints] (or null if cancelled/idle) to [callback]. */
  fun stop(hints: String?, callback: Callback) {
    coordinator.stop(hints, bridge(callback))
  }

  /** Drops any active recording or aborts any in-flight transcription immediately. */
  fun cancel() {
    coordinator.cancel()
  }

  /** Asynchronously transcribes a 16 kHz mono WAV file at [path] using [model] and delivers the result to [callback]. */
  fun transcribeFile(model: String, path: String, callback: Callback) = transcribeFile(model, path, null, callback)

  /**
   * Asynchronously transcribes a 16 kHz mono WAV file at [path] using [model] and [hints], delivering the result to
   * [callback]. Files run one after another; a live dictation always wins, so a file asked for (or still running or
   * waiting) during one gives null.
   */
  fun transcribeFile(model: String, path: String, hints: String?, callback: Callback) {
    coordinator.transcribeFile(model, path, hints, bridge(callback))
  }

  /** Cancels active recordings/transcriptions, unregisters download callbacks, and shuts down background executors. */
  override fun close() {
    coordinator.close()
  }

  private fun bridge(callback: Callback) = object : CoordinatorCallback {
    override fun onResult(heard: CoordinatorHeard?) {
      callback.onResult(heard?.let {
        Heard(
          text = it.text,
          model = it.model,
          audioMs = it.audioMs,
          ms = it.ms,
          waitMs = it.waitMs,
          fellBack = it.fellBack,
          processor = it.processor,
          loadMs = it.loadMs,
        )
      })
    }
    override fun onError(error: CoordinatorError) {
      callback.onError(RoarException(error.code, error.message ?: "Transcription failed", error.cause))
    }
  }

  private fun pin(id: String): ModelPin = ModelPin.named(id) ?: throw RoarException("noModel", "Unknown speech model: $id")
  private fun store(pin: ModelPin): ModelStore = stores.getValue(pin)
  private fun file(pin: ModelPin): () -> File? = { store(pin).verified() }

  private fun describe(pin: ModelPin): ModelState {
    val shown = shown(pin)
    val percent = (store(pin).state as? DownloadState.Loading)?.percent ?: shown.percent
    return ModelState(
      model = pin.id,
      status = shown.status,
      percent = percent,
      problem = shown.problem,
      bytes = shown.bytes,
      size = shown.size,
    )
  }

  private fun shown(pin: ModelPin): Shown {
    val bytes = store(pin).bytes()
    val status = when (val state = store(pin).state) {
      DownloadState.Ready -> "ready"
      is DownloadState.Loading -> "downloading"
      DownloadState.WaitingForWifi -> "waiting"
      is DownloadState.Failed -> return Shown("failed", state.problem.name.lowercase(), bytes, pin.size)
      DownloadState.Absent -> if (bytes > 0) "paused" else "absent"
    }
    return Shown(status, null, bytes, pin.size)
  }

  private fun appVersionTag(app: Context): String = runCatching {
    val info = app.packageManager.getPackageInfo(app.packageName, 0)
    "${info.longVersionCode}:${info.lastUpdateTime}:${Build.FINGERPRINT}"
  }.getOrElse { Build.FINGERPRINT }

  private class AndroidDspSource(private val app: Context) : DspAssetSource {
    override fun hasSkel(): Boolean = runCatching {
      app.assets.list(DSP_ASSET_DIR)?.contains(DSP_SKEL_NAME) == true
    }.getOrDefault(false)

    override fun expectedSha256(): String? = runCatching {
      app.assets.open(DSP_HASH_ASSET).use { it.readBytes().toString(Charsets.UTF_8).trim() }
    }.getOrNull()

    override fun openSkel(): InputStream? = runCatching {
      app.assets.open(DSP_SKEL_ASSET)
    }.getOrNull()
  }
}

/** What went wrong, short, for the error line: the innermost cause's kind and message (e.g. a library that didn't load). */
internal fun why(e: Throwable?): String = errorReason(e)
