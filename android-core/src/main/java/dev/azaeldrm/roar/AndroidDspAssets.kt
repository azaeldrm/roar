package dev.azaeldrm.roar

import android.content.Context
import android.os.Build
import java.io.File
import java.io.InputStream

/** Android helper for checking and extracting packaged Hexagon DSP skeleton assets into app private storage. */
object RoarAndroidDsp {
  @JvmStatic
  fun prepareHexagonDsp(context: Context): File? {
    val app = context.applicationContext
    val dspSource = AndroidDspSource(app)
    if (!DspAssets.isPackaged(dspSource)) return null
    return DspAssets.ensureExtracted(File(app.filesDir, "roar-dsp"), appVersionTag(app), dspSource)
  }

  internal fun appVersionTag(app: Context): String = runCatching {
    val info = app.packageManager.getPackageInfo(app.packageName, 0)
    "${info.longVersionCode}:${info.lastUpdateTime}:${Build.FINGERPRINT}"
  }.getOrElse { Build.FINGERPRINT }

  private class AndroidDspSource(private val app: Context) : DspAssetSource {
    override fun hasSkel(name: String): Boolean = runCatching {
      app.assets.list(DSP_ASSET_DIR)?.contains(name) == true
    }.getOrDefault(false)

    override fun expectedSha256(name: String): String? = runCatching {
      app.assets.open("$DSP_ASSET_DIR/$name.sha256").use { it.readBytes().toString(Charsets.UTF_8).trim() }
    }.getOrNull()

    override fun openSkel(name: String): InputStream? = runCatching {
      app.assets.open("$DSP_ASSET_DIR/$name")
    }.getOrNull()
  }
}
