package dev.azaeldrm.roar

import android.content.Context
import expo.modules.kotlin.Promise
import expo.modules.kotlin.exception.CodedException
import expo.modules.kotlin.modules.Module
import expo.modules.kotlin.modules.ModuleDefinition

/**
 * Thin Expo Modules adapter over [Roar]. Preserves the JS contract (`RoarVoice`): functions, events, payload shapes,
 * error codes, messages, and threading, delegating all speech/model logic to [Roar]'s public API.
 */
class RoarVoiceModule : Module() {
  @Volatile private var roarInstance: Roar? = null

  private fun createRoar(ctx: Context): Roar = Roar(
    context = ctx,
    listener = object : Roar.Listener {
      override fun onLevel(level: Float, ms: Long) {
        runCatching { sendEvent("onLevel", mapOf("level" to level, "ms" to ms)) }
      }
      override fun onTranscript(committed: String, partial: String) {
        runCatching { sendEvent("onTranscript", mapOf("committed" to committed, "partial" to partial)) }
      }
      override fun onModelChange(state: ModelState) {
        runCatching { sendEvent("onDownload", state.toMap()) }
      }
    },
  )

  private fun roar(): Roar {
    roarInstance?.let { return it }
    val ctx = appContext.reactContext ?: throw CodedException("noContext", "App context isn't available", null)
    return synchronized(this) {
      roarInstance ?: createRoar(ctx).also { roarInstance = it }
    }
  }

  private inline fun <T> mapped(block: () -> T): T = try {
    block()
  } catch (e: RoarException) {
    throw CodedException(e.code, e.message, e.cause)
  } catch (e: CoordinatorError) {
    throw CodedException(e.code, e.message, e.cause)
  }

  private fun ModelState.toMap(): Map<String, Any?> = mapOf(
    "model" to model,
    "status" to status,
    "percent" to percent,
    "problem" to problem,
    "bytes" to bytes,
    "size" to size,
  )

  private fun Heard.toMap(): Map<String, Any?> = mapOf(
    "text" to text,
    "model" to model,
    "audioMs" to audioMs,
    "ms" to ms,
    "waitMs" to waitMs,
    "fellBack" to fellBack,
    "processor" to processor,
  )

  override fun definition() = ModuleDefinition {
    Name("RoarVoice")

    Events("onLevel", "onDownload", "onTranscript")

    OnCreate {
      appContext.reactContext?.let { ctx ->
        synchronized(this@RoarVoiceModule) {
          if (roarInstance == null) roarInstance = createRoar(ctx)
        }
      }
    }

    OnDestroy {
      synchronized(this@RoarVoiceModule) {
        roarInstance?.close()
        roarInstance = null
      }
    }

    Function("npuSupported") { roar().npuSupported }

    Function("gpuSupported") { roar().gpuSupported }

    Function("vulkanSupported") { roar().vulkanSupported }

    Function("registerModel") { model: Map<String, Any?> ->
      mapped { roar().registerModel(ModelValidation.fromMap(model)).toMap() }
    }

    AsyncFunction("unregisterModel") { id: String ->
      mapped { roar().unregisterModel(id) }
    }

    Function("setModelMirror") { id: String, url: String? ->
      mapped { roar().setModelMirror(id, url) }
    }

    Function("modelState") { model: String ->
      mapped { roar().modelState(model).toMap() }
    }

    Function("downloadModel") { model: String, mobileData: Boolean?, url: String?, sha256: String? ->
      mapped { roar().downloadModel(model, mobileData == true, url, sha256) }
    }

    Function("setMobileDataDownloads") { allow: Boolean ->
      roar().setMobileDataDownloads(allow)
    }

    AsyncFunction("deleteModel") { model: String ->
      mapped { roar().deleteModel(model) }
    }

    AsyncFunction("start") { model: String, hints: String?, live: Boolean? ->
      mapped { roar().start(model, hints, live == true) }
    }

    AsyncFunction("stop") { hints: String?, promise: Promise ->
      val r = try { roar() } catch (e: CodedException) { promise.reject(e); return@AsyncFunction }
      r.stop(hints, object : Roar.Callback {
        override fun onResult(heard: Heard?) {
          promise.resolve(heard?.toMap())
        }
        override fun onError(error: RoarException) {
          promise.reject(CodedException(error.code, error.message, error.cause))
        }
      })
    }

    Function("cancel") {
      roarInstance?.cancel()
      Unit
    }

    AsyncFunction("transcribeFile") { model: String, path: String, hints: String?, promise: Promise ->
      val r = try { roar() } catch (e: CodedException) { promise.reject(e); return@AsyncFunction }
      r.transcribeFile(model, path, hints, object : Roar.Callback {
        override fun onResult(heard: Heard?) {
          promise.resolve(mapOf(
            "text" to heard?.text,
            "ms" to (heard?.ms ?: 0L),
            "loadMs" to (heard?.loadMs ?: r.lastLoadMs),
            "audioMs" to (heard?.audioMs ?: 0L),
          ))
        }
        override fun onError(error: RoarException) {
          promise.reject(CodedException(error.code, error.message, error.cause))
        }
      })
    }
  }
}
