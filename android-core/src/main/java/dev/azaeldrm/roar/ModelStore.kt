package dev.azaeldrm.roar

import android.app.Activity
import android.app.Application
import android.content.Context
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.os.Bundle
import android.os.SystemClock
import android.util.Log
import java.io.File
import java.io.InputStream
import java.net.URL
import javax.net.ssl.HttpsURLConnection

/**
 * One speech model on this phone: thin Android adapter over [ModelDownload] wiring `noBackupFilesDir`,
 * `SharedPreferences`, `ConnectivityManager`, `ActivityLifecycleCallbacks`, and `HttpsURLConnection`.
 */
internal class ModelStore(private val pin: ModelPin, context: Context) : ManagedModelStore {
  private val app = context.applicationContext
  /** The person's choice to download on mobile data, kept until the file is installed or deleted, so a download that
   * resumes later doesn't wait for Wi-Fi again. */
  private val choice = if (pin == ModelPin.whisper) "mobileData" else "mobileData-${pin.id}" // Whisper's was there first

  private val core = ModelDownload(pin, AndroidDownloadHost())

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

  private fun choices() = app.getSharedPreferences("roar-voice", Context.MODE_PRIVATE)

  private fun unmetered(capabilities: NetworkCapabilities) =
    capabilities.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED) ||
      capabilities.hasCapability(NetworkCapabilities.NET_CAPABILITY_TEMPORARILY_NOT_METERED)

  private inner class AndroidDownloadHost : DownloadHost {
    override fun dir(): File = app.noBackupFilesDir
    override fun mobileDataChosen(): Boolean = choices().getBoolean(choice, false)
    override fun setMobileDataChosen(chosen: Boolean) { choices().edit().putBoolean(choice, chosen).apply() }
    override fun clearMobileDataChosen() { choices().edit().remove(choice).apply() }
    override fun allowMobileData(): Boolean = Companion.allowMobileData(app)
    override fun unmetered(): Boolean? {
      val connectivity = app.getSystemService(ConnectivityManager::class.java) ?: return null
      return connectivity.getNetworkCapabilities(connectivity.activeNetwork ?: return null)?.let(::unmetered)
    }

    override fun watchNetwork(onUnmetered: () -> Unit): (() -> Unit)? {
      val connectivity = app.getSystemService(ConnectivityManager::class.java) ?: return null
      val cb = object : ConnectivityManager.NetworkCallback() {
        override fun onCapabilitiesChanged(changed: Network, capabilities: NetworkCapabilities) {
          if (unmetered(capabilities)) onUnmetered()
        }
      }
      val ok = runCatching { connectivity.registerDefaultNetworkCallback(cb); true }.getOrDefault(false)
      return if (ok) ({ runCatching { connectivity.unregisterNetworkCallback(cb) } }) else null
    }

    override fun watchForeground(onStarted: () -> Unit, onStopped: () -> Unit): (() -> Unit)? {
      val application = app as? Application ?: return null
      val cb = object : Application.ActivityLifecycleCallbacks {
        override fun onActivityStarted(activity: Activity) = onStarted()
        override fun onActivityStopped(activity: Activity) = onStopped()
        override fun onActivityCreated(activity: Activity, state: Bundle?) = Unit
        override fun onActivityResumed(activity: Activity) = Unit
        override fun onActivityPaused(activity: Activity) = Unit
        override fun onActivitySaveInstanceState(activity: Activity, state: Bundle) = Unit
        override fun onActivityDestroyed(activity: Activity) = Unit
      }
      application.registerActivityLifecycleCallbacks(cb)
      return { application.unregisterActivityLifecycleCallbacks(cb) }
    }

    override fun openHop(url: URL, from: Long): TransferConnection {
      val http = url.openConnection() as HttpsURLConnection
      http.instanceFollowRedirects = false
      http.connectTimeout = 15_000
      http.readTimeout = 45_000
      // Android's default user agent names the phone model and OS build.
      http.setRequestProperty("User-Agent", "roar-model-download/1")
      http.setRequestProperty("Accept-Encoding", "identity")
      if (from > 0) http.setRequestProperty("Range", "bytes=$from-")
      return object : TransferConnection {
        override val responseCode: Int get() = http.responseCode
        override fun header(name: String): String? = http.getHeaderField(name)
        override fun inputStream(): InputStream = http.inputStream
        override fun disconnect() = http.disconnect()
      }
    }

    override fun clockMs(): Long = SystemClock.elapsedRealtime()
    override fun log(line: String) { Log.i("roar", line) }
  }

  companion object {
    private const val ALLOW_MOBILE_DATA = "allowMobileData"

    fun setAllowMobileData(context: Context, allow: Boolean) {
      context.applicationContext.getSharedPreferences("roar-voice", Context.MODE_PRIVATE)
        .edit().putBoolean(ALLOW_MOBILE_DATA, allow).apply()
    }

    fun allowMobileData(context: Context): Boolean =
      context.applicationContext.getSharedPreferences("roar-voice", Context.MODE_PRIVATE)
        .getBoolean(ALLOW_MOBILE_DATA, false)
  }
}
