package dev.azaeldrm.roar

import java.io.File
import java.net.URL
import java.nio.file.Files
import java.nio.file.attribute.BasicFileAttributes
import java.security.MessageDigest
import java.util.concurrent.CountDownLatch
import kotlin.math.floor

/**
 * Specification for a custom GGUF speech model registered at runtime via [Roar.registerModel].
 *
 * Supply either [path] (a caller-owned local GGUF file) or [url] (an HTTPS download URL on the default port without
 * credentials, which also requires [sha256]), never both.
 */
data class CustomModel @JvmOverloads constructor(
  /** Unique model ID matching `[A-Za-z][A-Za-z0-9._-]{0,63}` (must not collide with a catalog model ID). */
  val id: String,
  /** Model architecture family: `"whisper"` or `"cohere"`. */
  val family: String,
  /** Local GGUF file path owned by the caller, or null when using [url]. */
  val path: String? = null,
  /** HTTPS download URL (default port, no credentials), or null when using [path]. */
  val url: String? = null,
  /** Expected 64-character hex SHA-256 digest; required with [url], optional with [path]. */
  val sha256: String? = null,
  /** Optional expected file size in bytes (for [url] models; null to learn from HTTP headers). */
  val size: Long? = null,
  /** Display name; defaults to [id]. */
  val name: String = id,
  /** Whether prompt or vocabulary hints are forwarded to the engine; defaults to `true`. */
  val hints: Boolean = true,
  /** Whether speech detection requires a voiced stretch; defaults to `false` for `"whisper"`, `true` for `"cohere"`. */
  val strict: Boolean = (family == "cohere"),
  /** Whether the model may run on the Hexagon NPU when available; defaults to `true`. */
  val npu: Boolean = true,
  /** Preferred GPU backend when not on the NPU: `"vulkan"`, `"opencl"`, or `"none"`; defaults to `"vulkan"`.
   * On a supported Arm Mali, which has no OpenCL kernels, `"opencl"` runs on Vulkan. */
  val gpu: String = "vulkan",
) {
  /** Fluent builder for Java callers. */
  class Builder(private val id: String, private val family: String) {
    private var path: String? = null
    private var url: String? = null
    private var sha256: String? = null
    private var size: Long? = null
    private var name: String = id
    private var hints: Boolean = true
    private var strict: Boolean? = null
    private var npu: Boolean = true
    private var gpu: String = "vulkan"

    fun path(path: String?) = apply { this.path = path }
    fun url(url: String?) = apply { this.url = url }
    fun sha256(sha256: String?) = apply { this.sha256 = sha256 }
    fun size(size: Long?) = apply { this.size = size }
    fun name(name: String) = apply { this.name = name }
    fun hints(hints: Boolean) = apply { this.hints = hints }
    fun strict(strict: Boolean) = apply { this.strict = strict }
    fun npu(npu: Boolean) = apply { this.npu = npu }
    fun gpu(gpu: String) = apply { this.gpu = gpu }

    fun build(): CustomModel = CustomModel(
      id = id,
      family = family,
      path = path,
      url = url,
      sha256 = sha256,
      size = size,
      name = name,
      hints = hints,
      strict = strict ?: (family == "cohere"),
      npu = npu,
      gpu = gpu,
    )
  }

  companion object {
    /** Starts a fluent [Builder] for Java callers. */
    @JvmStatic fun builder(id: String, family: String): Builder = Builder(id, family)
  }
}

internal object ModelValidation {
  private val idRegex = Regex("^[A-Za-z][A-Za-z0-9._-]{0,63}$")
  private val sha256Regex = Regex("^[0-9a-fA-F]{64}$")

  fun isValidId(id: String): Boolean = idRegex.matches(id)

  fun validateSha256(sha256: String): String {
    if (!sha256Regex.matches(sha256)) {
      throw CoordinatorError("badModel", "SHA-256 must be 64 hexadecimal characters")
    }
    return sha256.lowercase()
  }

  fun parseSafeUrl(raw: String): URL {
    val parsed = try {
      URL(raw)
    } catch (e: Exception) {
      throw CoordinatorError("badUrl", "URL must be a valid HTTPS address", e)
    }
    if (!ModelPin.safe(parsed)) {
      throw CoordinatorError("badUrl", "URL must use HTTPS on the default port without credentials")
    }
    return parsed
  }

  /**
   * Validates that [file] is a regular, readable file longer than 24 bytes starting with `GGUF`.
   * Fast (stat + 4-byte header read only; never hashes the file).
   */
  fun validateGgufFile(file: File) {
    val path = try {
      file.toPath()
    } catch (e: Exception) {
      throw CoordinatorError("badModel", "Invalid model file path", e)
    }
    val attrs = try {
      Files.readAttributes(path, BasicFileAttributes::class.java)
    } catch (e: Exception) {
      throw CoordinatorError("badModel", "Model file is missing or unreadable", e)
    }
    if (!attrs.isRegularFile) {
      throw CoordinatorError("badModel", "Model path is not a regular file")
    }
    if (!Files.isReadable(path)) {
      throw CoordinatorError("badModel", "Model file is not readable")
    }
    if (attrs.size() <= 24L) {
      throw CoordinatorError("badModel", "Model file is empty or too small to be a GGUF")
    }
    val magic = ByteArray(4)
    val read = try {
      file.inputStream().use { input ->
        var total = 0
        while (total < 4) {
          val n = input.read(magic, total, 4 - total)
          if (n <= 0) break
          total += n
        }
        total
      }
    } catch (e: Exception) {
      throw CoordinatorError("badModel", "Model file is unreadable", e)
    }
    if (
      read < 4 ||
      magic[0] != 'G'.code.toByte() ||
      magic[1] != 'G'.code.toByte() ||
      magic[2] != 'U'.code.toByte() ||
      magic[3] != 'F'.code.toByte()
    ) {
      throw CoordinatorError("badModel", "Model file is not a valid GGUF")
    }
  }

  /** Converts a [CustomModel] into a normalized [ModelPin], validating id, family, backend, URL/path, sha256, and size. */
  fun toPin(model: CustomModel): ModelPin {
    if (!isValidId(model.id)) {
      throw CoordinatorError("badModel", "Invalid custom model id: ${model.id}")
    }
    if (ModelPin.named(model.id) != null) {
      throw CoordinatorError("duplicateModel", "Model id '${model.id}' conflicts with a built-in catalog model")
    }
    if (model.family != "whisper" && model.family != "cohere") {
      throw CoordinatorError("badModel", "Unsupported model family: ${model.family}")
    }
    val gpuBackend = when (model.gpu) {
      "vulkan" -> GpuBackend.VULKAN
      "opencl" -> GpuBackend.OPENCL
      "none" -> null
      else -> throw CoordinatorError("badModel", "Unsupported gpu backend: ${model.gpu}")
    }

    val hasPath = model.path != null
    val hasUrl = model.url != null
    if (hasPath == hasUrl) {
      throw CoordinatorError("badModel", "Custom model must specify exactly one of path or url")
    }

    val displayName = model.name.ifBlank { model.id }
    val npuDecoder = if (model.npu) NpuDecoder.VULKAN else null

    if (hasPath) {
      val path = model.path!!
      if (path.isBlank()) throw CoordinatorError("badModel", "Model path must not be blank")
      if (model.size != null && model.size <= 0L) {
        throw CoordinatorError("badModel", "Model size must be positive")
      }
      val normalizedHash = model.sha256?.let { validateSha256(it) }.orEmpty()
      return ModelPin(
        id = model.id,
        gpu = gpuBackend,
        prompt = model.hints,
        strict = model.strict,
        name = model.id,
        size = 0L,
        sha256 = normalizedHash,
        url = "",
        npuDecoder = npuDecoder,
        isCustom = true,
        localPath = path,
        family = model.family,
        displayName = displayName,
      )
    } else {
      val rawUrl = model.url!!
      parseSafeUrl(rawUrl)
      val rawHash = model.sha256 ?: throw CoordinatorError("badModel", "URL model requires sha256")
      val normalizedHash = validateSha256(rawHash)
      val expectedSize = model.size?.also {
        if (it <= 0L) throw CoordinatorError("badModel", "Model size must be positive")
      } ?: 0L
      return ModelPin(
        id = model.id,
        gpu = gpuBackend,
        prompt = model.hints,
        strict = model.strict,
        name = model.id,
        size = expectedSize,
        sha256 = normalizedHash,
        url = rawUrl,
        npuDecoder = npuDecoder,
        isCustom = true,
        localPath = null,
        family = model.family,
        displayName = displayName,
      )
    }
  }

  /** Parses a key-value map payload (e.g. from a dynamic language bridge) into a [CustomModel]. */
  fun fromMap(map: Map<String, Any?>): CustomModel {
    val id = map["id"] as? String ?: throw CoordinatorError("badModel", "Model id is required")
    val family = map["family"] as? String ?: throw CoordinatorError("badModel", "Model family is required")

    val path = when (val v = map["path"]) {
      null -> null
      is String -> v
      else -> throw CoordinatorError("badModel", "Model path must be a string")
    }
    val url = when (val v = map["url"]) {
      null -> null
      is String -> v
      else -> throw CoordinatorError("badModel", "Model url must be a string")
    }
    val sha256 = when (val v = map["sha256"]) {
      null -> null
      is String -> v
      else -> throw CoordinatorError("badModel", "Model sha256 must be a string")
    }
    val size = when (val v = map["size"]) {
      null -> null
      is Number -> {
        val d = v.toDouble()
        if (!d.isFinite() || d != floor(d) || d <= 0.0 || d > Long.MAX_VALUE.toDouble()) {
          throw CoordinatorError("badModel", "Model size must be a positive integer")
        }
        v.toLong()
      }
      else -> throw CoordinatorError("badModel", "Model size must be a number")
    }
    val name = when (val v = map["name"]) {
      null -> id
      is String -> v
      else -> throw CoordinatorError("badModel", "Model name must be a string")
    }
    val hints = when (val v = map["hints"]) {
      null -> true
      is Boolean -> v
      else -> throw CoordinatorError("badModel", "Model hints must be a boolean")
    }
    val strict = when (val v = map["strict"]) {
      null -> (family == "cohere")
      is Boolean -> v
      else -> throw CoordinatorError("badModel", "Model strict must be a boolean")
    }
    val npu = when (val v = map["npu"]) {
      null -> true
      is Boolean -> v
      else -> throw CoordinatorError("badModel", "Model npu must be a boolean")
    }
    val gpu = when (val v = map["gpu"]) {
      null -> "vulkan"
      is String -> v
      else -> throw CoordinatorError("badModel", "Model gpu must be a string")
    }

    return CustomModel(
      id = id,
      family = family,
      path = path,
      url = url,
      sha256 = sha256,
      size = size,
      name = name,
      hints = hints,
      strict = strict,
      npu = npu,
      gpu = gpu,
    )
  }
}

/** Pure-Kotlin state snapshot for a model, mapped to `ModelState` by [Roar]. */
internal data class ModelSnapshot(
  val model: String,
  val status: String,
  val percent: Int,
  val problem: String?,
  val bytes: Long,
  val size: Long,
)

/** Abstraction over a downloadable model store ([ModelStore] on Android, [ModelDownload] in JVM tests). */
internal interface ManagedModelStore {
  val state: DownloadState
  var onChange: ((DownloadState) -> Unit)?
  fun installed(): File?
  fun bytes(): Long
  fun size(): Long
  fun verified(): File?
  fun delete()
  fun refresh()
  fun setMirror(url: String?)
  fun download(mobileData: Boolean = false, url: String? = null)
  fun resumeIfWaiting()
  fun close()
}

/** Wraps [ModelDownload] as a [ManagedModelStore] for JVM tests and adapters. */
internal class DownloadStoreAdapter(private val core: ModelDownload) : ManagedModelStore {
  override val state: DownloadState get() = core.state
  override var onChange: ((DownloadState) -> Unit)?
    get() = core.onChange
    set(value) { core.onChange = value }
  override fun installed(): File? = core.installed()
  override fun bytes(): Long = core.bytes()
  override fun size(): Long = core.size()
  override fun verified(): File? = core.verified()
  override fun delete() = core.delete()
  override fun refresh() = core.refresh()
  override fun setMirror(url: String?) = core.setMirror(url)
  override fun download(mobileData: Boolean, url: String?) = core.download(mobileData, url)
  override fun resumeIfWaiting() = core.resumeIfWaiting()
  override fun close() = core.close()
}

/**
 * Tracks a caller-owned local `path` model: never copies or deletes the file, reports ready with its file size (or
 * absent if it disappeared), and verifies optional `sha256` once on the background worker thread before first use.
 */
internal class LocalPathModel(val pin: ModelPin) {
  private val file = File(pin.localPath!!)

  private data class HashCheck(val length: Long, val lastModified: Long, val matched: Boolean)
  @Volatile private var cachedHash: HashCheck? = null

  /** Fast check suitable for the caller/main thread: never hashes. */
  fun quickFile(): File? = runCatching {
    val p = file.toPath()
    val attrs = Files.readAttributes(p, BasicFileAttributes::class.java)
    if (attrs.isRegularFile && Files.isReadable(p) && attrs.size() > 24L) file else null
  }.getOrNull()

  fun snapshot(): ModelSnapshot {
    val present = quickFile() ?: return ModelSnapshot(pin.id, "absent", 0, null, 0L, 0L)
    val len = present.length()
    return ModelSnapshot(pin.id, "ready", 100, null, len, len)
  }

  /**
   * Called on the background speech worker thread before loading: validates the file is still a readable GGUF and,
   * if [ModelPin.sha256] was given, checks it once (cached by file size + mtime). Never deletes the caller's file.
   */
  fun verifyForUse(): File? {
    val path = try {
      file.toPath()
    } catch (_: Exception) {
      return null
    }
    if (!Files.exists(path)) return null
    try {
      ModelValidation.validateGgufFile(file)
    } catch (e: CoordinatorError) {
      throw EngineError(e.code, e.message ?: "Invalid model file")
    }
    val expected = pin.sha256
    if (expected.isEmpty()) return file

    val len = file.length()
    val mtime = file.lastModified()
    val prev = cachedHash
    if (prev != null && prev.length == len && prev.lastModified == mtime) {
      if (prev.matched) return file
      throw EngineError("badModel", "Model file SHA-256 does not match")
    }

    val actual = sha256(file) ?: throw EngineError("badModel", "Model file is unreadable")
    val matched = ModelPin.hex(actual) == expected.lowercase()
    cachedHash = HashCheck(len, mtime, matched)
    if (!matched) {
      throw EngineError("badModel", "Model file SHA-256 does not match")
    }
    return file
  }

  private fun sha256(f: File): ByteArray? {
    val digest = MessageDigest.getInstance("SHA-256")
    return runCatching {
      f.inputStream().use { input ->
        val buf = ByteArray(128 * 1024)
        while (true) {
          val n = input.read(buf)
          if (n == -1) break
          if (n > 0) digest.update(buf, 0, n)
        }
      }
      digest.digest()
    }.getOrNull()
  }
}

/**
 * Pure-Kotlin, thread-safe registry for built-in catalog models and runtime-registered custom models (both local
 * `path` and downloadable `url` models) plus per-model download mirrors.
 */
internal class ModelRegistry(
  private val createStore: (ModelPin) -> ManagedModelStore,
  private val onModelChange: (ModelSnapshot) -> Unit = {},
) {
  internal sealed class Entry(val pin: ModelPin) {
    @Volatile var removed: Boolean = false
    class Managed(pin: ModelPin, val store: ManagedModelStore) : Entry(pin)
    class Local(pin: ModelPin, val local: LocalPathModel) : Entry(pin)
  }

  private val lock = Any()
  private var closed = false
  private val builtins: Map<String, Entry.Managed> = ModelPin.all.associate { pin ->
    val store = createStore(pin)
    val entry = Entry.Managed(pin, store)
    store.onChange = { onModelChange(describe(entry)) }
    pin.id to entry
  }
  private val custom = LinkedHashMap<String, Entry>()
  private val removing = HashMap<String, CountDownLatch>()

  /** Currently registered custom model IDs in registration order. */
  fun registeredIds(): List<String> = synchronized(lock) { custom.keys.toList() }

  fun resolvePin(id: String): ModelPin? = synchronized(lock) {
    builtins[id]?.pin ?: custom[id]?.pin
  }

  fun isPinValid(pin: ModelPin): Boolean = synchronized(lock) {
    if (closed) return@synchronized false
    if (!pin.isCustom) return@synchronized builtins[pin.id]?.pin == pin
    val e = custom[pin.id]
    e != null && !e.removed && e.pin == pin
  }

  /** Registers [model] synchronously (idempotent when identical; throws `duplicateModel`, `badModel`, or `badUrl`). */
  fun register(model: CustomModel): ModelSnapshot {
    val pin = ModelValidation.toPin(model)
    while (true) {
      val waitLatch: CountDownLatch? = synchronized(lock) {
        if (closed) throw CoordinatorError("failed", "Roar is closed")
        val pending = removing[pin.id]
        if (pending != null) {
          pending
        } else {
          val existing = custom[pin.id]
          if (existing != null) {
            if (existing.pin == pin) return describe(existing)
            throw CoordinatorError("duplicateModel", "Model '${pin.id}' is already registered with different settings")
          }
          null
        }
      }
      if (waitLatch != null) {
        try {
          waitLatch.await()
        } catch (e: InterruptedException) {
          Thread.currentThread().interrupt()
          throw CoordinatorError("failed", "Interrupted while registering model", e)
        }
        continue
      }

      // Validate local GGUF header outside the registry lock (fast stat + 4 bytes, never hashes).
      if (pin.isLocalPath) {
        ModelValidation.validateGgufFile(File(pin.localPath!!))
      }

      val entry: Entry = if (pin.isLocalPath) {
        Entry.Local(pin, LocalPathModel(pin))
      } else {
        val store = createStore(pin)
        store.refresh()
        val managed = Entry.Managed(pin, store)
        store.onChange = {
          if (!managed.removed) onModelChange(describe(managed))
        }
        managed
      }

      val raceWinner: ModelSnapshot? = synchronized(lock) {
        if (closed) {
          if (entry is Entry.Managed) entry.store.close()
          throw CoordinatorError("failed", "Roar is closed")
        }
        if (removing.containsKey(pin.id)) {
          if (entry is Entry.Managed) entry.store.close()
          return@synchronized null
        }
        val existing = custom[pin.id]
        if (existing != null) {
          if (entry is Entry.Managed) entry.store.close()
          if (existing.pin == pin) return@synchronized describe(existing)
          throw CoordinatorError("duplicateModel", "Model '${pin.id}' is already registered with different settings")
        }
        custom[pin.id] = entry
        describe(entry)
      }
      if (raceWinner != null) return raceWinner
    }
  }

  /**
   * Unregisters custom model [id]: removes it from lookup immediately, invokes [stopAndUnload] to cancel active work
   * and unload it, and deletes roar-downloaded files (never deleting a caller-owned `path` file).
   */
  fun unregister(id: String, stopAndUnload: (ModelPin, () -> Unit) -> Unit) {
    if (builtins.containsKey(id)) {
      throw CoordinatorError("badModel", "Cannot unregister built-in catalog model: $id")
    }
    while (true) {
      val existingLatch: CountDownLatch?
      val entry: Entry?
      val myLatch: CountDownLatch?
      synchronized(lock) {
        existingLatch = removing[id]
        if (existingLatch != null) {
          entry = null
          myLatch = null
        } else {
          entry = custom.remove(id)
          if (entry != null) {
            entry.removed = true
            myLatch = CountDownLatch(1)
            removing[id] = myLatch
          } else {
            myLatch = null
          }
        }
      }
      if (existingLatch != null) {
        try {
          existingLatch.await()
        } catch (e: InterruptedException) {
          Thread.currentThread().interrupt()
        }
        return
      }
      if (entry == null || myLatch == null) return
      try {
        stopAndUnload(entry.pin) {
          if (entry is Entry.Managed) {
            entry.store.delete()
            entry.store.close()
          }
          // Entry.Local: NEVER delete the caller's own path file.
        }
      } finally {
        synchronized(lock) { removing.remove(id) }
        myLatch.countDown()
      }
      return
    }
  }

  fun setMirror(id: String, url: String?) {
    val entry = requireEntry(id)
    if (entry is Entry.Local) {
      throw CoordinatorError("badModel", "Local path model cannot use a download mirror")
    }
    val managed = entry as Entry.Managed
    if (url != null) ModelValidation.parseSafeUrl(url)
    managed.store.setMirror(url)
  }

  fun modelState(id: String): ModelSnapshot {
    val entry = requireEntry(id)
    if (entry is Entry.Managed) entry.store.refresh()
    return describe(entry)
  }

  fun downloadModel(id: String, mobileData: Boolean = false, url: String? = null, sha256: String? = null) {
    val entry = requireEntry(id)
    if (entry is Entry.Local) {
      throw CoordinatorError("badModel", "Local path model cannot be downloaded")
    }
    val managed = entry as Entry.Managed
    if (sha256 != null) {
      val normalized = ModelValidation.validateSha256(sha256)
      if (normalized != entry.pin.sha256.lowercase()) {
        throw CoordinatorError("badModel", "SHA-256 does not match the pinned model")
      }
    }
    if (url != null) {
      ModelValidation.parseSafeUrl(url)
    }
    managed.store.download(mobileData, url)
  }

  fun resumeAllWaiting() {
    val stores = synchronized(lock) {
      (builtins.values + custom.values.filterIsInstance<Entry.Managed>()).map { it.store }
    }
    stores.forEach { it.resumeIfWaiting() }
  }

  /** Checks readiness for `start()` without hashing on the caller thread; returns the resolved [ModelPin]. */
  fun requireReadyForStart(id: String): ModelPin {
    val entry = requireEntry(id)
    return when (entry) {
      is Entry.Local -> {
        if (entry.local.quickFile() == null) {
          throw CoordinatorError("noModel", "The speech model isn't ready on this phone")
        }
        entry.pin
      }
      is Entry.Managed -> {
        entry.store.refresh()
        if (entry.store.installed() == null) {
          throw CoordinatorError("noModel", "The speech model isn't ready on this phone")
        }
        entry.pin
      }
    }
  }

  /** Validates [id] for `deleteModel`: rejects local `path` models with `badModel`, returns the [ModelPin] to delete. */
  fun requireDeletablePin(id: String): ModelPin {
    val entry = requireEntry(id)
    if (entry is Entry.Local) {
      throw CoordinatorError("badModel", "Cannot delete a local path model")
    }
    return entry.pin
  }

  fun deleteStoreFiles(pin: ModelPin) {
    val entry = synchronized(lock) {
      if (!pin.isCustom) builtins[pin.id] else custom[pin.id]?.takeIf { it.pin == pin }
    }
    if (entry is Entry.Managed) entry.store.delete()
  }

  /** Background file provider for [Session]: verifies SHA-256 once on the speech worker thread. */
  fun fileProvider(pin: ModelPin): () -> File? {
    val entry = synchronized(lock) {
      if (!pin.isCustom) builtins[pin.id] else custom[pin.id]?.takeIf { it.pin == pin }
    } ?: return { null }
    return when (entry) {
      is Entry.Managed -> { { if (entry.removed) null else entry.store.verified() } }
      is Entry.Local -> { { if (entry.removed) null else entry.local.verifyForUse() } }
    }
  }

  fun close() {
    val stores = synchronized(lock) {
      closed = true
      val all = ArrayList<ManagedModelStore>(builtins.size + custom.size)
      builtins.values.forEach { all += it.store }
      custom.values.forEach {
        it.removed = true
        if (it is Entry.Managed) all += it.store
      }
      custom.clear()
      all
    }
    stores.forEach { runCatching { it.close() } }
  }

  private fun requireEntry(id: String): Entry = synchronized(lock) {
    builtins[id] ?: custom[id] ?: throw CoordinatorError("noModel", "Unknown speech model: $id")
  }

  internal fun describe(entry: Entry): ModelSnapshot = when (entry) {
    is Entry.Local -> entry.local.snapshot()
    is Entry.Managed -> {
      val store = entry.store
      val bytes = store.bytes()
      val size = store.size()
      val shown = when (val st = store.state) {
        DownloadState.Ready -> Shown("ready", null, bytes, size)
        is DownloadState.Loading -> Shown("downloading", null, bytes, size)
        DownloadState.WaitingForWifi -> Shown("waiting", null, bytes, size)
        is DownloadState.Failed -> Shown("failed", st.problem.name.lowercase(), bytes, size)
        DownloadState.Absent -> Shown(if (bytes > 0) "paused" else "absent", null, bytes, size)
      }
      val percent = (store.state as? DownloadState.Loading)?.percent ?: shown.percent
      ModelSnapshot(
        model = entry.pin.id,
        status = shown.status,
        percent = percent,
        problem = shown.problem,
        bytes = shown.bytes,
        size = shown.size,
      )
    }
  }
}
