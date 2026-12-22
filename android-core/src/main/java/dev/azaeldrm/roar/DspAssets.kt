package dev.azaeldrm.roar

import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.InputStream
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest

internal const val DSP_ASSET_DIR = "dsp"
internal const val DSP_SKEL_NAME = "libggml-htp-v75.so"
internal const val DSP_SKEL_ASSET = "$DSP_ASSET_DIR/$DSP_SKEL_NAME"
internal const val DSP_HASH_ASSET = "$DSP_ASSET_DIR/$DSP_SKEL_NAME.sha256"

/** Where the packaged Hexagon DSP skeleton library and its build-time SHA-256 live (e.g. Android AssetManager). */
internal interface DspAssetSource {
  /** Cheap check that `assets/dsp/libggml-htp-v75.so` is packaged, without opening or extracting the file. */
  fun hasSkel(): Boolean
  /** Lowercase or uppercase 64-char hex SHA-256 recorded at build time, or null when the asset is absent. */
  fun expectedSha256(): String?
  /** Fresh stream of `assets/dsp/libggml-htp-v75.so`, or null when the asset is absent. */
  fun openSkel(): InputStream?
}

/**
 * Checks for and extracts `assets/dsp/libggml-htp-v75.so` into app private storage before the first Hexagon engine load:
 * - [isPackaged] checks that the skeleton asset and a valid build-time SHA-256 exist without extracting anything.
 * - [ensureExtracted] writes to a temporary file, fsyncs, verifies SHA-256 against the build-time digest, then renames
 *   atomically; refreshes whenever the app version tag changes or the file on disk differs from the expected digest.
 * - Survives interrupted copies (cleans stale `.tmp` files and never overwrites a good file with a partial copy)
 *   and concurrent callers (serialized on [lock]).
 */
internal object DspAssets {
  private const val STAMP_NAME = ".roar-dsp-stamp"
  private val lock = Any()

  /** Cheap check that both the DSP skeleton asset and a valid SHA-256 digest are packaged; never opens or extracts the skeleton. */
  fun isPackaged(source: DspAssetSource): Boolean {
    if (!runCatching { source.hasSkel() }.getOrDefault(false)) return false
    val expected = runCatching { source.expectedSha256() }.getOrNull()?.trim()?.lowercase() ?: return false
    return isValidSha256(expected)
  }

  fun ensureExtracted(targetDir: File, appVersionTag: String, source: DspAssetSource): File? = synchronized(lock) {
    val expected = runCatching { source.expectedSha256() }.getOrNull()?.trim()?.lowercase()
    if (expected == null || !isValidSha256(expected)) return@synchronized null

    if (!targetDir.exists() && !targetDir.mkdirs() && !targetDir.isDirectory) return@synchronized null

    // Remove leftover partial copies from any earlier interrupted extraction.
    targetDir.listFiles { _, name -> name.endsWith(".tmp") }?.forEach { runCatching { it.delete() } }

    val dest = File(targetDir, DSP_SKEL_NAME)
    val stamp = File(targetDir, STAMP_NAME)
    val expectedStamp = "$expected:$appVersionTag"

    if (dest.isFile && stamp.isFile) {
      val currentStamp = runCatching { stamp.readText(Charsets.UTF_8).trim() }.getOrNull()
      if (currentStamp == expectedStamp && sha256File(dest) == expected) {
        return@synchronized targetDir
      }
    }

    val input = runCatching { source.openSkel() }.getOrNull() ?: return@synchronized null
    val tmp = File(targetDir, "$DSP_SKEL_NAME.${System.nanoTime()}.tmp")
    val digest = try {
      input.use { src ->
        val md = MessageDigest.getInstance("SHA-256")
        FileOutputStream(tmp).use { out ->
          val buf = ByteArray(65536)
          while (true) {
            val n = src.read(buf)
            if (n <= 0) break
            md.update(buf, 0, n)
            out.write(buf, 0, n)
          }
          out.flush()
          runCatching { out.fd.sync() }
        }
        ModelPin.hex(md.digest())
      }
    } catch (_: Throwable) {
      runCatching { tmp.delete() }
      return@synchronized null
    }

    if (digest != expected) {
      runCatching { tmp.delete() }
      return@synchronized null
    }

    runCatching { tmp.setReadable(true, true) }
    if (!atomicReplace(tmp, dest)) {
      runCatching { tmp.delete() }
      return@synchronized null
    }

    val stampTmp = File(targetDir, "$STAMP_NAME.${System.nanoTime()}.tmp")
    val stampOk = try {
      FileOutputStream(stampTmp).use { out ->
        out.write(expectedStamp.toByteArray(Charsets.UTF_8))
        out.flush()
        runCatching { out.fd.sync() }
      }
      atomicReplace(stampTmp, stamp)
    } catch (_: Throwable) {
      false
    } finally {
      if (stampTmp.exists()) runCatching { stampTmp.delete() }
    }
    if (!stampOk) return@synchronized null

    targetDir
  }

  internal fun sha256File(file: File): String? = runCatching {
    val md = MessageDigest.getInstance("SHA-256")
    FileInputStream(file).use { input ->
      val buf = ByteArray(65536)
      while (true) {
        val n = input.read(buf)
        if (n <= 0) break
        md.update(buf, 0, n)
      }
    }
    ModelPin.hex(md.digest())
  }.getOrNull()

  private fun isValidSha256(hex: String): Boolean =
    hex.length == 64 && hex.all { it in '0'..'9' || it in 'a'..'f' }

  private fun atomicReplace(from: File, to: File): Boolean = try {
    Files.move(from.toPath(), to.toPath(), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE)
    true
  } catch (_: AtomicMoveNotSupportedException) {
    runCatching {
      Files.move(from.toPath(), to.toPath(), StandardCopyOption.REPLACE_EXISTING)
      true
    }.getOrDefault(false)
  } catch (_: Throwable) {
    false
  }
}
