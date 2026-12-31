package dev.azaeldrm.roar

import java.io.File
import java.nio.file.Files
import java.nio.file.attribute.BasicFileAttributes
import java.security.MessageDigest
import java.util.concurrent.CountDownLatch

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
    } catch (e: ModelStoreException) {
      throw ModelStoreException(e.code, e.message ?: "Invalid model file")
    }
    val expected = pin.sha256
    if (expected.isEmpty()) return file

    val len = file.length()
    val mtime = file.lastModified()
    val prev = cachedHash
    if (prev != null && prev.length == len && prev.lastModified == mtime) {
      if (prev.matched) return file
      throw ModelStoreException("badModel", "Model file SHA-256 does not match")
    }

    val actual = sha256(file) ?: throw ModelStoreException("badModel", "Model file is unreadable")
    val matched = ModelPin.hex(actual) == expected.lowercase()
    cachedHash = HashCheck(len, mtime, matched)
    if (!matched) {
      throw ModelStoreException("badModel", "Model file SHA-256 does not match")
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
        if (closed) throw ModelStoreException("failed", "Roar is closed")
        val pending = removing[pin.id]
        if (pending != null) {
          pending
        } else {
          val existing = custom[pin.id]
          if (existing != null) {
            if (existing.pin == pin) return describe(existing)
            throw ModelStoreException("duplicateModel", "Model '${pin.id}' is already registered with different settings")
          }
          null
        }
      }
      if (waitLatch != null) {
        try {
          waitLatch.await()
        } catch (e: InterruptedException) {
          Thread.currentThread().interrupt()
          throw ModelStoreException("failed", "Interrupted while registering model", e)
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
          throw ModelStoreException("failed", "Roar is closed")
        }
        if (removing.containsKey(pin.id)) {
          if (entry is Entry.Managed) entry.store.close()
          return@synchronized null
        }
        val existing = custom[pin.id]
        if (existing != null) {
          if (entry is Entry.Managed) entry.store.close()
          if (existing.pin == pin) return@synchronized describe(existing)
          throw ModelStoreException("duplicateModel", "Model '${pin.id}' is already registered with different settings")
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
      throw ModelStoreException("badModel", "Cannot unregister built-in catalog model: $id")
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
      throw ModelStoreException("badModel", "Local path model cannot use a download mirror")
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
      throw ModelStoreException("badModel", "Local path model cannot be downloaded")
    }
    val managed = entry as Entry.Managed
    if (sha256 != null) {
      val normalized = ModelValidation.validateSha256(sha256)
      if (normalized != entry.pin.sha256.lowercase()) {
        throw ModelStoreException("badModel", "SHA-256 does not match the pinned model")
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
          throw ModelStoreException("noModel", "The speech model isn't ready on this phone")
        }
        entry.pin
      }
      is Entry.Managed -> {
        entry.store.refresh()
        if (entry.store.installed() == null) {
          throw ModelStoreException("noModel", "The speech model isn't ready on this phone")
        }
        entry.pin
      }
    }
  }

  /** Validates [id] for `deleteModel`: rejects local `path` models with `badModel`, returns the [ModelPin] to delete. */
  fun requireDeletablePin(id: String): ModelPin {
    val entry = requireEntry(id)
    if (entry is Entry.Local) {
      throw ModelStoreException("badModel", "Cannot delete a local path model")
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
    builtins[id] ?: custom[id] ?: throw ModelStoreException("noModel", "Unknown speech model: $id")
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
