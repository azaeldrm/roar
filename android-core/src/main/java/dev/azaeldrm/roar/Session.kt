package dev.azaeldrm.roar

import java.io.File
import java.nio.FloatBuffer
import java.util.Locale
import java.util.concurrent.atomic.AtomicLong

/** Normalizes a caller-supplied BCP-47 short language code: trimmed, lowercased ([Locale.ROOT]), blank -> null. */
internal fun normalizeLanguage(language: String?): String? =
  language?.trim()?.lowercase(Locale.ROOT)?.takeIf { it.isNotEmpty() }

/** An engine library's JNI functions (src/main/cpp/engine_jni.cpp): [SpeechHexagon] on the NPU, [SpeechVulkan]
 * on the GPU, and [SpeechCpu] on the CPU, each its own library answering for its own class. */
internal interface SpeechLib {
  /** Where it runs, for public results: "NPU", "GPU" or "CPU". */
  val processor: String
  /** Detailed route name for logs and results (e.g. "NPU+Vulkan", "NPU+CPU", "GPU+Vulkan", "CPU"). */
  val routeName: String get() = processor
  /** Whether this route uses the Vulkan backend (Hexagon+Vulkan decoder or standalone Vulkan GPU). */
  val usesVulkan: Boolean get() = false
  /** Whether a fresh load on this route should run a silent warm-up clip (NPU and Vulkan routes). */
  val needsWarmUp: Boolean get() = processor == "NPU" || usesVulkan
  /** A session, or 0 when it failed ([outOfMemory] says whether memory was why). */
  fun load(file: String, threads: Int): Long
  fun outOfMemory(): Boolean
  fun free(handle: Long)
  /** UTF-8 text, or null when it failed or [abort] stopped it. [hints] are UTF-8 bytes for Whisper's prompt or Cohere's and Parakeet's vocabulary boost. */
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

/** One transcribed piece with engine timings, optional detected language (never logged as words), and route metadata. */
internal class PieceResult(
  val text: String,
  val encMs: Double,
  val decMs: Double,
  val language: String?,
  val processor: String,
  val route: String = processor,
  val fallbackReason: String? = null,
)

/**
 * The model in an engine: walks a model's ordered [engines] list (e.g. NPU+Vulkan -> NPU+CPU -> GPU -> CPU) and keeps
 * one loaded handle in memory at a time.
 *
 * Route-walking rules:
 * - A route that fails to load, warm up, or transcribe moves to the next allowed route and runs the SAME audio again
 *   (including GPU -> CPU). Only when the last allowed route fails does the caller get an error.
 * - After a Vulkan load, warm-up, or transcribe failure (not out of memory, not a cancel), [vulkanDisabled] becomes
 *   true (remembering the failure reason) and every Vulkan route is skipped for the rest of the process; Hexagon+CPU
 *   stays allowed.
 * - Other fallbacks stay on the fallback for the rest of the current dictation and retry the first allowed route at
 *   the next dictation. A load (or warm-up) failure stays on the fallback until reload.
 * - [fellBack] is true when an NPU route was the model's first route and the result came from GPU or CPU.
 * - [currentFallbackReason] is `"load"` or `"transcribe"` whenever the loaded route is not the model's first
 *   startup-eligible route (including when a Vulkan first route was skipped because Vulkan failed earlier in this
 *   process), or null when on the first eligible route.
 * - [warmUp] runs one silent clip ([MIN_PAD_SAMPLES]) on NPU and Vulkan routes so shader compilation / DSP setup
 *   happens before real speech arrives.
 *
 * Used from one thread (Engine's worker), apart from [abort], [abortWarmUp], [loadMs], [loaded], [fellBack],
 * [vulkanDisabled], [processor], and [routeName].
 */
internal class Session(
  private val engines: (ModelPin) -> List<SpeechLib>,
  private val threads: () -> Int,
  private val log: (String) -> Unit,
  private val vulkanGuard: () -> VulkanCrashGuard?,
) {
  constructor(
    engines: (ModelPin) -> List<SpeechLib>,
    threads: () -> Int,
    log: (String) -> Unit,
  ) : this(engines, threads, log, { null })

  /** Why the currently loaded route is past the first allowed route. */
  private enum class FallbackKind(val label: String?, val retryNextDictation: Boolean) {
    NONE(null, false),
    LOAD("load", false),
    TRANSIENT_LOAD("load", true),
    TRANSCRIBE("transcribe", true),
  }

  private var handle = 0L
  @Volatile private var lib: SpeechLib? = null
  private var loadedRouteIndex = -1
  private var npuWasFirst = false
  private var isOnInitialFirstRoute = true
  private var firstRouteUsesVulkan = false
  @Volatile var loadMs = 0L
    private set
  @Volatile var lastWarmUpMs = 0L
    private set

  /** The model in memory, if any. */
  @Volatile var loaded: ModelPin? = null
    private set
  private var fallbackKind = FallbackKind.NONE
  private var warmedUp = false

  /** True for the rest of the process after a non-OOM Vulkan load, warm-up, or transcribe failure. */
  @Volatile var vulkanDisabled = false
    private set
  @Volatile private var vulkanDisabledReason: FallbackKind? = null

  /** Whether the last transcription ran on GPU or CPU when NPU was the model's first route. */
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

  /** Detailed route name of the model in memory (e.g. "NPU+Vulkan", "GPU+Vulkan", "CPU"). */
  val routeName: String get() = lib?.routeName ?: "CPU"

  /** Whether the currently loaded handle is on GPU/CPU when NPU was the first startup-eligible route. */
  val currentFellBack: Boolean get() = handle != 0L && npuWasFirst && lib?.processor != "NPU"

  /** Why the currently loaded route is not the model's first startup-eligible route: `"load"`, `"transcribe"`, or null. */
  val currentFallbackReason: String?
    get() {
      if (handle == 0L || lib == null || isOnInitialFirstRoute) return null
      // The failure that took the first route away wins over a later one on the way down.
      if (firstRouteUsesVulkan) vulkanDisabledReason?.let { return it.label }
      return when (fallbackKind) {
        FallbackKind.TRANSCRIBE -> "transcribe"
        FallbackKind.LOAD, FallbackKind.TRANSIENT_LOAD -> "load"
        FallbackKind.NONE -> vulkanDisabledReason?.label
      }
    }

  private fun isVulkanBlocked(): Boolean = vulkanDisabled || vulkanGuard()?.isDisabled() == true
  private fun isRouteAllowed(engine: SpeechLib): Boolean = !engine.usesVulkan || !isVulkanBlocked()
  private fun isTransientNpuBusy(engine: SpeechLib): Boolean =
    engine.processor == "NPU" && runCatching { engine.lastStatus() }.getOrDefault("") == "npu_busy"

  private fun disableVulkan(reason: FallbackKind) {
    vulkanDisabled = true
    if (vulkanDisabledReason == null) {
      vulkanDisabledReason = reason
    }
  }

  /** Whether [pin] is already loaded on an allowed route and [ensure] will reuse it without reloading. */
  fun isLoadedAndReusable(pin: ModelPin, sameDictation: Boolean = false): Boolean {
    val cur = lib ?: return false
    return handle != 0L && loaded == pin && isRouteAllowed(cur) && (sameDictation || !fallbackKind.retryNextDictation)
  }

  /** Whether [pin]'s currently loaded handle still requires a warm-up clip. */
  fun needsWarmUpNow(pin: ModelPin): Boolean {
    val cur = lib ?: return false
    return handle != 0L && loaded == pin && cur.needsWarmUp && !warmedUp
  }

  /**
   * Loads [pin]'s model from [file] when it isn't the one loaded. A model on a transcribe fallback reloads from the
   * first allowed route at the start of a new dictation ([sameDictation] == false), while staying on the fallback for
   * remaining pieces of the same dictation ([sameDictation] == true). A load fallback stays until reload.
   */
  fun ensure(pin: ModelPin, file: () -> File?, sameDictation: Boolean = false): SpeechLib {
    lib?.let { cur ->
      if (handle != 0L && loaded == pin && isRouteAllowed(cur)) {
        val reuseAllowed = sameDictation || !fallbackKind.retryNextDictation
        if (reuseAllowed) return cur
      }
    }
    val model = file() ?: throw EngineError("noModel", "The speech model isn't on this phone")
    free()
    val routes = engines(pin)
    return loadFrom(pin, model, routes, startIndex = 0, started = System.nanoTime())!!
  }

  private fun loadFrom(
    pin: ModelPin,
    model: File,
    routes: List<SpeechLib>,
    startIndex: Int,
    started: Long,
    priorFallback: FallbackKind? = null,
    isCancelled: () -> Boolean = { false },
    skipNpu: Boolean = false,
  ): SpeechLib? {
    val guardDisabledAtStart = vulkanGuard()?.isDisabled() == true
    val firstEligibleIdx = routes.indexOfFirst { !(it.usesVulkan && guardDisabledAtStart) }
    var tried: SpeechLib? = null
    var loadFailedEarlierAllowed = false
    var npuBusyEarlier = false
    var skipNpuNow = skipNpu
    for (idx in startIndex until routes.size) {
      if (isCancelled()) return null
      val engine = routes[idx]
      if (skipNpuNow && engine.processor == "NPU") continue
      if (!isRouteAllowed(engine)) continue
      if (engine.usesVulkan) {
        val guard = vulkanGuard()
        if (guard != null && !guard.beforeVulkanTry()) {
          // Disabled from startup crash guard (not a runtime failure in this process): leave vulkanDisabledReason null.
          vulkanDisabled = true
          continue
        }
      }
      tried = engine
      val h = engine.load(model.path, threads())
      if (h != 0L) {
        handle = h
        loadedRouteIndex = idx
        npuWasFirst = firstEligibleIdx >= 0 && routes[firstEligibleIdx].processor == "NPU"
        isOnInitialFirstRoute = (idx == firstEligibleIdx)
        firstRouteUsesVulkan = firstEligibleIdx >= 0 && routes[firstEligibleIdx].usesVulkan
        fallbackKind = when {
          priorFallback != null -> priorFallback
          loadFailedEarlierAllowed -> FallbackKind.LOAD
          npuBusyEarlier -> FallbackKind.TRANSIENT_LOAD
          else -> FallbackKind.NONE
        }
        warmedUp = false
        val isFallback = fallbackKind != FallbackKind.NONE || (npuWasFirst && engine.processor != "NPU")
        return loadedOn(engine, pin, started, isFallback)
      }
      val oom = runCatching { engine.outOfMemory() }.getOrDefault(false)
      val npuBusy = !oom && isTransientNpuBusy(engine)
      if (npuBusy) {
        if (engine.usesVulkan) vulkanGuard()?.onVulkanCancelled()
        npuBusyEarlier = true
        skipNpuNow = true
        log("${pin.id}: ${engine.routeName} NPU busy; falling back transiently")
      } else if (engine.usesVulkan) {
        vulkanGuard()?.onVulkanCleanFailure()
        if (!oom) {
          disableVulkan(FallbackKind.LOAD)
          log("${pin.id}: ${engine.routeName} couldn't load; disabling Vulkan and falling back")
        } else {
          loadFailedEarlierAllowed = true
          log("${pin.id}: ${engine.routeName} couldn't load (out of memory); falling back")
        }
      } else {
        loadFailedEarlierAllowed = true
        log("${pin.id}: ${engine.routeName} couldn't load; falling back")
      }
    }
    if (isCancelled()) return null
    val oom = tried?.let { runCatching { it.outOfMemory() }.getOrDefault(false) } == true
    throw EngineError(if (oom) "memory" else "load", if (oom) "Not enough memory for the speech model" else "The speech model couldn't load")
  }

  private fun loadedOn(
    engine: SpeechLib,
    pin: ModelPin,
    started: Long,
    isFallback: Boolean,
  ): SpeechLib {
    lib = engine
    loaded = pin
    loadMs = (System.nanoTime() - started) / 1_000_000
    log(
      if (isFallback) "${pin.id} fell back to the ${engine.routeName}"
      else "${pin.id} on the ${engine.routeName}"
    )
    return engine
  }

  /**
   * Runs one short silent buffer ([MIN_PAD_SAMPLES], 1.1 s of zeros) through a freshly loaded NPU or Vulkan handle so
   * shader compilation and DSP setup happen before the first real clip.
   * - No-op on the CPU route, if this load is already warm, or if [workWaiting] is true.
   * - Uses its own negative job ID; never touches [fellBack], detected language, or results, and discards output text.
   * - A genuine failure (not an abort) moves to the next allowed route (and marks Vulkan broken if it was a Vulkan
   *   route), continuing to warm up if the fallback route also needs warm-up and no real work is waiting.
   * - Updates [lastWarmUpMs] with the time spent inside warm-up runs (excluding fallback loads; 0 if none ran).
   * Returns true if a warm-up completed successfully.
   */
  fun warmUp(
    pin: ModelPin,
    file: () -> File?,
    workWaiting: () -> Boolean = { false },
    clockMs: () -> Long = { System.nanoTime() / 1_000_000L },
  ): Boolean {
    lastWarmUpMs = 0L
    var totalWarmUpMs = 0L
    while (true) {
      val engine = lib ?: return false
      val activeHandle = handle
      if (activeHandle == 0L || loaded != pin || !engine.needsWarmUp || warmedUp) return false

      val warmUpJob: Long
      synchronized(abortLock) {
        if (workWaiting()) return false
        warmUpJob = warmUpJobs.decrementAndGet()
        activeWarmUpJob = warmUpJob
        warmUpAborted = false
      }

      val t0 = clockMs()
      val pcm = directFloats(MIN_PAD_SAMPLES)
      if (engine.usesVulkan) {
        val guard = vulkanGuard()
        if (guard != null && !guard.beforeVulkanTry()) {
          synchronized(abortLock) {
            activeWarmUpJob = 0L
            warmUpAborted = false
          }
          return false
        }
      }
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
      totalWarmUpMs += ms
      lastWarmUpMs = totalWarmUpMs

      if (bytes != null) {
        if (engine.usesVulkan) vulkanGuard()?.onVulkanSuccess()
        warmedUp = true
        log("warm-up: model=${pin.id} ms=$ms status=ok")
        return true
      }
      if (aborted) {
        if (engine.usesVulkan) vulkanGuard()?.onVulkanCancelled()
        log("warm-up: model=${pin.id} ms=$ms status=aborted")
        return false
      }
      val status = runCatching { engine.lastStatus() }.getOrDefault("failed")
      log("warm-up: model=${pin.id} ms=$ms status=$status")
      val failedIdx = loadedRouteIndex
      val wasVulkan = engine.usesVulkan
      val npuBusy = engine.processor == "NPU" && status == "npu_busy"
      if (npuBusy) {
        if (wasVulkan) vulkanGuard()?.onVulkanCancelled()
      } else if (wasVulkan) {
        vulkanGuard()?.onVulkanCleanFailure()
        disableVulkan(FallbackKind.LOAD)
      }
      free()
      val routes = engines(pin)
      val nextStart = failedIdx + 1
      val hasNext = (nextStart until routes.size).any {
        isRouteAllowed(routes[it]) && !(npuBusy && routes[it].processor == "NPU")
      }
      if (!hasNext) return false
      val model = file() ?: return false
      val nextEngine = runCatching {
        loadFrom(
          pin = pin,
          model = model,
          routes = routes,
          startIndex = nextStart,
          started = System.nanoTime(),
          priorFallback = when {
            npuBusy -> FallbackKind.TRANSIENT_LOAD
            wasVulkan -> null
            else -> FallbackKind.LOAD
          },
          skipNpu = npuBusy,
        )
      }.getOrNull() ?: return false
      if (!nextEngine.needsWarmUp || workWaiting()) return false
    }
  }

  /**
   * One piece's text, timings, detected language, and route metadata, or null when [job] stopped being [current]
   * (cancelled or replaced). Walks remaining allowed routes on failure and runs the SAME audio again; throws only
   * when the last allowed route fails.
   */
  fun transcribePiece(
    pin: ModelPin,
    file: () -> File?,
    pcm: FloatBuffer,
    hints: String?,
    language: String?,
    job: Long,
    current: () -> Long,
    sameDictation: Boolean = false,
  ): PieceResult? {
    fellBack = false
    var engine = ensure(pin, file, sameDictation)
    if (current() != job) {
      if (engine.usesVulkan) vulkanGuard()?.onVulkanCancelled()
      return null // cancelled while the model loaded
    }
    val routes = engines(pin)
    var currentIdx = loadedRouteIndex
    var nonVulkanTranscribeFailed = (fallbackKind == FallbackKind.TRANSCRIBE)
    val hintBytes = if (pin.prompt) hints?.toByteArray(Charsets.UTF_8) else null

    while (true) {
      if (engine.usesVulkan) {
        vulkanGuard()?.beforeVulkanTry()
      }
      val bytes = engine.transcribe(handle, pcm, pcm.capacity(), hintBytes, job, language)
      if (current() != job) {
        if (engine.usesVulkan) vulkanGuard()?.onVulkanCancelled()
        return null
      }
      if (bytes != null) {
        if (engine.usesVulkan) vulkanGuard()?.onVulkanSuccess()
        if (engine.needsWarmUp) warmedUp = true
        fellBack = currentFellBack
        return PieceResult(
          text = bytes.toString(Charsets.UTF_8),
          encMs = engine.lastEncMs(),
          decMs = engine.lastDecMs(),
          language = engine.lastDetectedLanguage(),
          processor = engine.processor,
          route = engine.routeName,
          fallbackReason = currentFallbackReason,
        )
      }

      val status = runCatching { engine.lastStatus() }.getOrDefault("failed")
      val npuBusy = engine.processor == "NPU" && status == "npu_busy"
      if (npuBusy) {
        if (engine.usesVulkan) vulkanGuard()?.onVulkanCancelled()
        nonVulkanTranscribeFailed = true
      } else if (engine.usesVulkan) {
        vulkanGuard()?.onVulkanCleanFailure()
        disableVulkan(FallbackKind.TRANSCRIBE)
      } else {
        nonVulkanTranscribeFailed = true
      }

      val nextStart = currentIdx + 1
      val hasNext = (nextStart until routes.size).any {
        isRouteAllowed(routes[it]) && !(npuBusy && routes[it].processor == "NPU")
      }
      if (!hasNext) {
        free()
        log("transcription failed on the ${engine.routeName} ($status); the model loads again next time")
        throw EngineError("failed", "Transcription failed ($status)")
      }

      log("${pin.id}: transcription failed on the ${engine.routeName} ($status); falling back")
      free()
      if (current() != job) return null
      val model = file() ?: throw EngineError("noModel", "The speech model isn't on this phone")
      val nextEngine = loadFrom(
        pin = pin,
        model = model,
        routes = routes,
        startIndex = nextStart,
        started = System.nanoTime(),
        priorFallback = if (nonVulkanTranscribeFailed) FallbackKind.TRANSCRIBE else null,
        isCancelled = { current() != job },
        skipNpu = npuBusy,
      ) ?: return null
      if (current() != job) {
        if (nextEngine.usesVulkan) vulkanGuard()?.onVulkanCancelled()
        return null
      }
      engine = nextEngine
      currentIdx = loadedRouteIndex
    }
  }

  /** The text heard in [pcm], or null when [job] stopped being [current] (cancelled or replaced). */
  fun transcribe(pin: ModelPin, file: () -> File?, pcm: FloatBuffer, hints: String?, job: Long, current: () -> Long): String? =
    transcribePiece(pin, file, pcm, hints, language = null, job = job, current = current, sameDictation = false)?.text

  /** Aborts a running warm-up without touching the native canceller when no warm-up is executing. */
  fun abortWarmUp() {
    synchronized(abortLock) {
      val warm = activeWarmUpJob
      if (warm != 0L) {
        warmUpAborted = true
        runCatching { lib?.abort(warm) }
      }
    }
  }

  /** Stops [job] if it's running, or an active warm-up so the single-slot native canceller is never overwritten. */
  fun abort(job: Long) {
    synchronized(abortLock) {
      val warm = activeWarmUpJob
      if (warm != 0L) {
        warmUpAborted = true
        runCatching { lib?.abort(warm) }
      } else if (job != 0L) {
        runCatching { lib?.abort(job) }
      }
    }
  }

  /** Frees the model, if one is loaded. */
  fun free() {
    val engine = lib
    if (engine != null && handle != 0L) {
      engine.free(handle)
      if (engine.usesVulkan) vulkanGuard()?.onVulkanCancelled()
    }
    handle = 0L
    lib = null
    loaded = null
    loadedRouteIndex = -1
    npuWasFirst = false
    isOnInitialFirstRoute = true
    fallbackKind = FallbackKind.NONE
    warmedUp = false
  }
}

/** Assembled output of one streaming (or single-piece) dictation, with route metadata captured on the worker thread. */
internal class StreamSummary(
  val text: String,
  val pieces: Int,
  val totalMs: Long,
  val fellBack: Boolean,
  val processor: String,
  val route: String,
  val fallbackReason: String?,
)

/**
 * Coordinates pieces of one dictation on [session]'s single worker thread: carries detected language from piece 0 to
 * later pieces where the engine reports one (Whisper), or applies an explicit [initialLanguage] to every piece, keeps
 * hints on every piece, merges pieces across pauses and overlap cuts, keeps any mid-dictation fallback sticky for the
 * rest of the dictation without losing or duplicating pieces, and logs per-piece and per-dictation timings to [log]
 * (never spoken words).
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
  initialLanguage: String? = null,
  private val onTranscript: ((String, String) -> Unit)? = null,
) {
  private var assembled = ""
  private var lockedLanguage: String? = normalizeLanguage(initialLanguage)
  private var pieces = 0
  private var guesses = 0
  private var phrases = 0
  private var totalComputeMs = 0L
  private var startedRun = false
  private var fellBackInRun = false
  private var lastProcessor: String? = null
  private var lastRoute: String? = null
  private var lastFallbackReason: String? = null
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
    val sameDictation = startedRun
    startedRun = true
    val result = try {
      session.transcribePiece(pin, file, piece.pcm, hints, lockedLanguage, job, current, sameDictation = sameDictation)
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
    lastProcessor = result.processor
    lastRoute = result.route
    lastFallbackReason = result.fallbackReason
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
    val proc = lastProcessor ?: session.processor
    val route = lastRoute ?: session.routeName
    val reason = if (lastRoute != null) lastFallbackReason else session.currentFallbackReason
    return StreamSummary(assembled, pieces, totalComputeMs, fellBackInRun, proc, route, reason)
  }

  /** Runs due live jobs until none remain, emitting changed `{ committed, partial }` updates while current. */
  fun pumpLive(live: LiveSession): Boolean {
    while (true) {
      if (failed != null || current() != job) return false
      val next = live.nextJob() ?: return true
      if (!runLiveJob(live, next)) return false
      emitLive(live)
    }
  }

  /** Drains remaining live jobs after [LiveSession.finish], emits the final committed text (partial ""), and logs one line. */
  fun finishLive(live: LiveSession, audioMs: Long, waitAfterStopMs: () -> Long, loadWaitMs: Long): StreamSummary? {
    if (current() != job) return null
    failed?.let { throw it }
    if (!pumpLive(live)) {
      failed?.let { throw it }
      return null
    }
    if (current() != job) return null
    val update = live.text()
    val finalText = update?.committed ?: ""
    if (update != null && update.changed && current() == job) {
      onTranscript?.invoke(finalText, "")
    }
    if (current() != job) return null
    val waitMs = waitAfterStopMs()
    val audioS = String.format(Locale.US, "%.2f", audioMs / 1000.0)
    log("dictation: model=${pin.id} path=live audio=${audioS}s guesses=$guesses phrases=$phrases wait_after_stop_ms=$waitMs total_ms=$totalComputeMs load_wait_ms=$loadWaitMs fell_back=$fellBackInRun")
    val proc = lastProcessor ?: session.processor
    val route = lastRoute ?: session.routeName
    val reason = if (lastRoute != null) lastFallbackReason else session.currentFallbackReason
    return StreamSummary(finalText, phrases, totalComputeMs, fellBackInRun, proc, route, reason)
  }

  private fun runLiveJob(live: LiveSession, next: LiveSession.Job): Boolean {
    val t0 = clockMs()
    val sameDictation = startedRun
    startedRun = true
    val lang = next.language ?: lockedLanguage
    val result = try {
      session.transcribePiece(pin, file, next.pcm, next.hints, lang, job, current, sameDictation = sameDictation)
    } catch (e: Throwable) {
      val wallMs = maxOf(0L, clockMs() - t0)
      if (!next.finalPhrase) {
        if (current() != job) return false
        guesses++
        totalComputeMs += wallMs
        live.accept(null, null, wallMs.toDouble(), session.processor)
        log("live guess failed: model=${pin.id} status=${e.message}")
        return true
      }
      failed = e
      log("live phrase failed: model=${pin.id} status=${e.message}")
      return false
    } ?: run {
      log("live ${if (next.finalPhrase) "phrase" else "guess"} stopped: cancelled while transcribing")
      return false
    }
    if (current() != job) return false
    val wallMs = maxOf(0L, clockMs() - t0)
    totalComputeMs += wallMs
    if (session.fellBack) fellBackInRun = true
    lastProcessor = result.processor
    lastRoute = result.route
    lastFallbackReason = result.fallbackReason
    if (next.finalPhrase) {
      phrases++
      if (lockedLanguage == null && !result.language.isNullOrBlank()) {
        lockedLanguage = result.language
      }
    } else {
      guesses++
    }
    live.accept(result.text, result.language, wallMs.toDouble(), result.processor)
    return true
  }

  private fun emitLive(live: LiveSession) {
    if (current() != job) return
    val update = live.text() ?: return
    if (update.changed && current() == job) {
      onTranscript?.invoke(update.committed, update.partial)
    }
  }
}
