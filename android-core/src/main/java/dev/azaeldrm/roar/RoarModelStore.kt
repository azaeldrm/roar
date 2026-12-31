package dev.azaeldrm.roar

import android.content.Context
import android.os.Handler
import android.os.Looper
import java.io.File
import java.util.concurrent.Executors

/**
 * Extra layered on top of core [Roar]: manages built-in catalog models, custom GGUF models, download mirrors,
 * Wi-Fi/mobile-data rules, and SHA-256 verification. Returns verified [File] handles to pass to [Roar.load].
 */
class RoarModelStore @JvmOverloads constructor(
  context: Context,
  @Volatile var listener: Listener? = null,
) : AutoCloseable {

  fun interface Listener {
    fun onModelChange(state: ModelState)
  }

  private val app = context.applicationContext
  private val main = Handler(Looper.getMainLooper())
  private val maintenance = Executors.newSingleThreadExecutor { Thread(it, "roar-model-cleanup").apply { isDaemon = true } }
  private val registry = ModelRegistry(
    createStore = { pin -> ModelStore(pin, app) },
    onModelChange = { snapshot ->
      val state = snapshot.toPublic()
      main.post { runCatching { listener?.onModelChange(state) } }
    },
  )

  init {
    app.noBackupFilesDir?.let { dir ->
      maintenance.execute {
        ModelPin.leftovers(dir.list()?.toList().orEmpty()).forEach { File(dir, it).deleteRecursively() }
      }
    }
  }

  /** Built-in catalog model IDs. */
  val models: List<String> get() = Catalog.models

  /** Custom model IDs currently registered on this store. */
  val registeredModels: List<String> get() = registry.registeredIds()

  @Throws(ModelStoreException::class)
  fun registerModel(model: CustomModel): ModelState = registry.register(model).toPublic()

  @Throws(ModelStoreException::class)
  fun unregisterModel(id: String) {
    registry.unregister(id) { _, afterUnload -> afterUnload() }
  }

  @Throws(ModelStoreException::class)
  fun setModelMirror(id: String, url: String?) = registry.setMirror(id, url)

  @Throws(ModelStoreException::class)
  fun modelState(model: String): ModelState = registry.modelState(model).toPublic()

  @JvmOverloads
  @Throws(ModelStoreException::class)
  fun downloadModel(
    model: String,
    mobileData: Boolean = false,
    url: String? = null,
    sha256: String? = null,
  ) = registry.downloadModel(model, mobileData, url, sha256)

  fun setMobileDataDownloads(allow: Boolean) {
    ModelStore.setAllowMobileData(app, allow)
    if (allow) registry.resumeAllWaiting()
  }

  @Throws(ModelStoreException::class)
  fun deleteModel(model: String) {
    val pin = registry.requireDeletablePin(model)
    registry.deleteStoreFiles(pin)
  }

  /**
   * Returns the verified local [File] for [id] ready to pass to [Roar.load], or `null` if not installed.
   * Performs SHA-256 verification once per process on the calling thread; do not call on the main thread.
   */
  @Throws(ModelStoreException::class)
  fun modelFile(id: String): File? {
    val pin = registry.resolvePin(id) ?: throw ModelStoreException("noModel", "Unknown speech model: $id")
    return registry.fileProvider(pin).invoke()
  }

  override fun close() {
    listener = null
    registry.close()
    maintenance.shutdownNow()
  }

  private fun ModelSnapshot.toPublic(): ModelState = ModelState(
    model = model,
    status = status,
    percent = percent,
    problem = problem,
    bytes = bytes,
    size = size,
  )
}
