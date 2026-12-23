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
  /**
   * Stable error code (`"permission"`, `"noModel"`, `"mic"`, `"silent"`, `"muted"`, `"memory"`, `"load"`, `"failed"`,
   * `"file"`, `"badModel"`, `"duplicateModel"`, or `"badUrl"`).
   */
  val code: String,
  message: String,
  cause: Throwable? = null,
) : RuntimeException(message, cause)

/** Download or readiness state of a speech model on this phone. */
data class ModelState(
  /** Model ID (built-in catalog ID or registered custom model ID). */
  val model: String,
  /** Status: `"absent"`, `"paused"`, `"waiting"`, `"downloading"`, `"ready"`, or `"failed"`. */
  val status: String,
  /** Progress percentage (`0..100`). */
  val percent: Int,
  /** Failure category when [status] is `"failed"` (`"connection"`, `"server"`, or `"space"`), or null. */
  val problem: String?,
  /** Bytes currently stored on this phone for this model. */
  val bytes: Long,
  /** Total model size in bytes (`0` when not yet known for a custom URL model without a declared size). */
  val size: Long,
)

/** Completed transcription result: trimmed text, timings, and processor/route metadata. */
data class Heard @JvmOverloads constructor(
  /** Transcribed text, trimmed. */
  val text: String,
  /** Requested model ID. */
  val model: String,
  /** Speech duration in milliseconds (from the unpadded audio length). */
  val audioMs: Long,
  /** Transcription duration in milliseconds (after stop for live dictation, or after load for offline transcription). */
  val ms: Long,
  /** Milliseconds spent waiting for the model to load before transcribing. */
  val waitMs: Long,
  /** True when an NPU route was first and the result came from GPU or CPU. */
  val fellBack: Boolean,
  /** Processor that ran the model: `"NPU"`, `"GPU"`, or `"CPU"`. */
  val processor: String,
  /** Duration in milliseconds of the engine's most recent model load. */
  val loadMs: Long = 0L,
  /** Detailed route that produced the result (e.g. `"NPU+Vulkan"`, `"NPU+CPU"`, `"GPU+Vulkan"`, `"GPU+OpenCL"`, `"CPU"`). */
  val route: String = processor,
  /** Why the result did not run on the model's first startup-eligible route: `"load"`, `"transcribe"`, or null. */
  val fallbackReason: String? = null,
)

/** Outcome of an explicit [Roar.load] preload and warm-up request. */
data class LoadResult(
  /** Requested model ID. */
  val model: String,
  /** Model load time in milliseconds (excludes warm-up; last load time when [alreadyLoaded] is true). */
  val loadMs: Long,
  /** Warm-up time in milliseconds, or `0` when no warm-up ran. */
  val warmUpMs: Long,
  /** True when [model] was already loaded on a reusable route and did not reload. */
  val alreadyLoaded: Boolean,
  /** Processor holding the loaded model: `"NPU"`, `"GPU"`, or `"CPU"`. */
  val processor: String,
  /** Detailed route holding the loaded model (e.g. `"NPU+Vulkan"`, `"NPU+CPU"`, `"GPU+Vulkan"`, `"GPU+OpenCL"`, `"CPU"`). */
  val route: String,
  /** True when an NPU route was first and the loaded model landed on GPU or CPU. */
  val fellBack: Boolean,
  /** Why the loaded model is not on the first startup-eligible route: `"load"`, `"transcribe"`, or null. */
  val fallbackReason: String?,
)

/**
 * On-device Android speech-to-text engine: downloads and verifies models, supports custom GGUF models and download
 * mirrors, records from the microphone, and transcribes locally on NPU, GPU (Vulkan or OpenCL), or CPU. Call [close]
 * when done.
 */
class Roar @JvmOverloads constructor(
  context: Context,
  /** Listener for microphone levels and model download changes; may be changed or cleared at any time. */
  @Volatile var listener: Listener? = null,
  /**
   * When true, requests low Vulkan GPU queue priority (`GGML_VK_PRIORITY=low`) so UI rendering takes precedence over
   * transcription. Process-wide and sticky once any [Roar] instance sets it, and only effective before the first
   * Vulkan library (`libroar_vulkan.so` or `libroar_hexagon.so`) loads. Defaults to false, leaving the variable
   * untouched (OpenCL always uses low priority).
   */
  lowGpuPriority: Boolean = false,
) : AutoCloseable {

  /** Receives live recording levels and model download updates. */
  interface Listener {
    /** Called ~20 times a second on the recording thread with normalized [level] (`0..1`) and elapsed [ms]. */
    fun onLevel(level: Float, ms: Long) {}
    /** Called on the main thread whenever a model's download state changes. */
    fun onModelChange(state: ModelState) {}
  }

  /** Completion callback for asynchronous [stop], [transcribe], and [transcribeFile] calls. */
  interface Callback {
    /** Called on a background thread with the transcription result, or null when cancelled. */
    fun onResult(heard: Heard?)
    /** Called on a background thread when the operation fails. */
    fun onError(error: RoarException)
  }

  /** Completion callback for asynchronous [load] calls. */
  interface LoadCallback {
    /** Called on a background thread with the load metadata, or null when cancelled, replaced, closed, or during a live dictation. */
    fun onLoaded(result: LoadResult?)
    /** Called on a background thread when loading fails (e.g. `"noModel"`, `"badModel"`, `"memory"`, `"load"`). */
    fun onError(error: RoarException)
  }

  /** Completion callback for asynchronous [unload] calls. */
  interface UnloadCallback {
    /** Called on a background thread with `true` when no model remains in memory, or `false` when kept (live/pending dictation or closed). */
    fun onUnloaded(unloaded: Boolean)
  }

  private val app: Context = context.applicationContext
  private val main = Handler(Looper.getMainLooper())
  // Dedicated background executor for startup cleanup of stale built-in model files.
  private val maintenance = Executors.newSingleThreadExecutor { Thread(it, "roar maintenance") }
  private val dspSource = AndroidDspSource(app)
  private val dspPackaged by lazy { DspAssets.isPackaged(dspSource) }
  private val registry = ModelRegistry(
    createStore = { pin -> ModelStore(pin, app) },
    onModelChange = { snapshot ->
      main.post {
        runCatching { listener?.onModelChange(snapshot.toPublic()) }
      }
    },
  )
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
        cpuOnly = ModelPin.encodesOnCpu(pin, openclUsable = gpuSupported, npuUsable = npuSupported, vulkanUsable = vulkanSupported, maliShaders = Engine.maliShaders),
      )
    },
    fileFor = registry::fileProvider,
    readWav = { path -> Wav.samples(File(path).readBytes()) },
    log = { Log.i("roar", it) },
    onDeleteAfterUnload = registry::deleteStoreFiles,
    onCloseExtras = {
      listener = null
      registry.close()
      maintenance.shutdownNow()
    },
    resolvePin = registry::resolvePin,
    isPinValid = registry::isPinValid,
  )

  init {
    // Compiled GPU kernels and Vulkan pipelines survive app runs.
    Engine.requestLowVulkanPriority(lowGpuPriority)
    Engine.kernelCache = File(app.cacheDir, "opencl-kernels")
    Engine.vulkanPipelineCache = File(app.cacheDir, "vulkan-pipelines")
    Engine.dspAssetPresent = { dspPackaged }
    Engine.dspLibDir = { DspAssets.ensureExtracted(File(app.filesDir, "roar-dsp"), appVersionTag(app), dspSource) }
    fun hasVulkan(version: Int) = runCatching {
      app.packageManager.hasSystemFeature(PackageManager.FEATURE_VULKAN_HARDWARE_VERSION, version)
    }.getOrDefault(false)
    Engine.hasVulkan11 = hasVulkan(ModelPin.VULKAN_1_1)
    Engine.hasVulkan12 = hasVulkan(ModelPin.VULKAN_1_2)
    app.noBackupFilesDir?.let { dir ->
      Engine.configureCrashGuard(File(dir, "vulkan-guard"), appVersionTag(app))
      // Remove stale built-in model files and folders left behind by earlier pins or versions.
      maintenance.execute {
        Engine.vulkanSupported // asks the GPU now, so the first dictation doesn't wait for it
        ModelPin.leftovers(dir.list()?.toList().orEmpty()).forEach { File(dir, it).deleteRecursively() }
      }
    }
  }

  /** Whether this phone has the Hexagon v75 NPU and this APK packages the DSP skeleton asset. */
  val npuSupported: Boolean get() = Engine.npuSupported

  /** Whether this phone can load the OpenCL GPU engine (Adreno/Intel GPU, or NPU-capable Snapdragon). */
  val gpuSupported: Boolean get() = Engine.gpuEngineUsable

  /**
   * Whether this phone can use the Vulkan GPU backend (arm64-v8a, and not disabled by prior failures): Vulkan 1.2+, or on
   * an Arm Mali, Vulkan 1.1+ and a GPU that runs roar's Mali shaders. Other Mali GPUs stay on the CPU, which is faster there.
   */
  val vulkanSupported: Boolean get() = Engine.vulkanSupported

  /** Duration in milliseconds of the engine's most recent model load. */
  val lastLoadMs: Long get() = Engine.loadMs

  /** All built-in model IDs offered by the catalog (`["whisper", "whisperSmall", "nano", "cohere2b"]`). */
  val models: List<String> get() = Catalog.models

  /** IDs of custom models currently registered on this [Roar] instance. */
  val registeredModels: List<String> get() = registry.registeredIds()

  /**
   * Registers a custom GGUF [model] in memory for the lifetime of this [Roar] instance and returns its current
   * [ModelState]. Registering identical settings again is a no-op returning the current state.
   *
   * Throws [RoarException] with code `"badModel"`, `"duplicateModel"`, or `"badUrl"` on invalid inputs.
   */
  @Throws(RoarException::class)
  fun registerModel(model: CustomModel): ModelState = mapped {
    registry.register(model).toPublic()
  }

  /**
   * Stops any active recording or transcription using custom model [id], unloads it if loaded, removes it from this
   * instance, and deletes any file roar downloaded for it. Never deletes a caller-owned `path` file.
   */
  @Throws(RoarException::class)
  fun unregisterModel(id: String) = mapped {
    registry.unregister(id) { pin, afterUnload ->
      coordinator.deleteModel(pin, afterUnload)
    }
  }

  /**
   * Sets or clears (when [url] is null) a download mirror for built-in or custom URL model [id].
   * Takes effect from the next transfer attempt; an existing partial file resumes from the mirror.
   * Built-in models always keep their pinned size and SHA-256 regardless of the mirror.
   */
  @Throws(RoarException::class)
  fun setModelMirror(id: String, url: String?) = mapped {
    registry.setMirror(id, url)
  }

  /** Refreshes and returns the current download or readiness state of [model]. */
  @Throws(RoarException::class)
  fun modelState(model: String): ModelState = mapped {
    registry.modelState(model).toPublic()
  }

  /**
   * Starts or resumes downloading [model]; progress arrives via [Listener.onModelChange].
   * Optional [url] overrides the download URL for this download (must be HTTPS on the default port without
   * credentials); optional [sha256] must match the model's pinned or registered hash.
   */
  @JvmOverloads
  @Throws(RoarException::class)
  fun downloadModel(
    model: String,
    mobileData: Boolean = false,
    url: String? = null,
    sha256: String? = null,
  ) = mapped {
    registry.downloadModel(model, mobileData, url, sha256)
  }

  /** Sets whether model downloads may use metered mobile data without asking; enabling resumes waiting downloads. */
  fun setMobileDataDownloads(allow: Boolean) {
    ModelStore.setAllowMobileData(app, allow)
    if (allow) registry.resumeAllWaiting()
  }

  /**
   * Blocks until any active recording or transcription using [model] stops and the model unloads, then deletes its
   * installed file and any partial download. Rejects with `"badModel"` for caller-owned local `path` models.
   */
  @Throws(RoarException::class)
  fun deleteModel(model: String) = mapped {
    val pin = registry.requireDeletablePin(model)
    coordinator.deleteModel(pin)
  }

  /**
   * Blocks briefly to stop any previous recording and open the microphone for [model], then loads the model and
   * transcribes finished speech stretches in the background with [hints].
   */
  @JvmOverloads
  @Throws(RoarException::class)
  fun start(model: String, hints: String? = null) {
    if (coordinator.isClosed) throw RoarException("failed", "Roar is closed")
    if (registry.resolvePin(model) == null) {
      throw RoarException("noModel", "Unknown speech model: $model")
    }
    if (app.checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
      throw RoarException("permission", "Microphone permission is required")
    }
    mapped {
      val pin = registry.requireReadyForStart(model)
      coordinator.start(pin, hints)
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

  /**
   * Asynchronously transcribes 16 kHz mono float PCM [samples] from memory using [model] with automatic language
   * detection and delivers the result to [callback]. [samples] is copied before returning so the caller may reuse or
   * wipe it immediately.
   */
  fun transcribe(model: String, samples: FloatArray, callback: Callback) =
    transcribe(model, samples, null, null, callback)

  /**
   * Asynchronously transcribes 16 kHz mono float PCM [samples] from memory using [model], optional [hints], and
   * optional BCP-47 short [language] code (trimmed and lowercased; null or blank detects the language on built-in
   * models, while older Cohere v1 custom models default to English when null).
   *
   * Copies [samples] into a zero-padded direct buffer before returning, so the caller may reuse or wipe [samples]
   * immediately; [Heard.audioMs] reflects the caller's sample count. Empty [samples] fails with `"silent"`. Shares the
   * same queue, cancellation, live-dictation-wins, >30 s splitting, and [close] rules as [transcribeFile].
   */
  fun transcribe(model: String, samples: FloatArray, hints: String?, language: String?, callback: Callback) {
    coordinator.transcribeSamples(model, samples, hints, language, bridge(callback))
  }

  /**
   * Asynchronously preloads and warms up [model] in the same queue as [transcribe]/[transcribeFile], without needing
   * microphone permission. Delivers [LoadResult] (or null when cancelled, replaced, closed, or while a live dictation
   * is active) to [callback], and reports load errors (`"noModel"`, `"badModel"`, `"memory"`, `"load"`) to
   * [LoadCallback.onError].
   */
  fun load(model: String, callback: LoadCallback) {
    coordinator.load(model, bridge(callback))
  }

  /**
   * Queues unloading the currently loaded model after any already-queued work finishes, without interrupting running
   * work and unaffected by [cancel]. Keeps all model registrations and files on disk; the next use reloads from the
   * first allowed route. Delivers `true` when no model remains in memory, or `false` when kept because a dictation is
   * recording/opening/pending or this [Roar] instance is closed.
   */
  fun unload(callback: UnloadCallback) {
    coordinator.unload(bridge(callback))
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

  private inline fun <T> mapped(block: () -> T): T = try {
    block()
  } catch (e: CoordinatorError) {
    throw RoarException(e.code, e.message ?: "Operation failed", e.cause)
  }

  private fun ModelSnapshot.toPublic(): ModelState = ModelState(
    model = model,
    status = status,
    percent = percent,
    problem = problem,
    bytes = bytes,
    size = size,
  )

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
          route = it.route,
          fallbackReason = it.fallbackReason,
        )
      })
    }
    override fun onError(error: CoordinatorError) {
      callback.onError(RoarException(error.code, error.message ?: "Transcription failed", error.cause))
    }
  }

  private fun bridge(callback: LoadCallback) = object : CoordinatorLoadCallback {
    override fun onLoaded(result: CoordinatorLoadResult?) {
      callback.onLoaded(result?.let {
        LoadResult(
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
    }
    override fun onError(error: CoordinatorError) {
      callback.onError(RoarException(error.code, error.message ?: "Load failed", error.cause))
    }
  }

  private fun bridge(callback: UnloadCallback) = object : CoordinatorUnloadCallback {
    override fun onUnloaded(unloaded: Boolean) {
      callback.onUnloaded(unloaded)
    }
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
