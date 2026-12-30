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
internal val DSP_SKEL_NAMES = listOf(
  "libroar_dsp_skel_v73.so",
  "libroar_dsp_skel_v75.so",
  "libroar_dsp_skel_v79.so",
)

/** Where the packaged Hexagon DSP skeleton libraries and their build-time SHA-256 digests live (e.g. Android AssetManager). */
internal interface DspAssetSource {
  /** Cheap check that `assets/dsp/<name>` is packaged, without opening or extracting the file. */
  fun hasSkel(name: String): Boolean
  /** Lowercase or uppercase 64-char hex SHA-256 recorded at build time for `<name>`, or null when absent. */
  fun expectedSha256(name: String): String?
  /** Fresh stream of `assets/dsp/<name>`, or null when absent. */
  fun openSkel(name: String): InputStream?
}

/**
 * Checks for and extracts packaged `assets/dsp/libroar_dsp_skel_v{73,75,79}.so` skeletons into app private storage
 * before the first Hexagon engine load:
 * - [isPackaged] checks that at least one skeleton asset and valid build-time SHA-256 exist without extracting anything.
 * - [ensureExtracted] writes each skeleton to a temporary file, fsyncs, verifies SHA-256 against the build-time digest,
 *   marks directory and skeleton files world-readable so the FastRPC daemon can open them, then renames atomically;
 *   refreshes whenever the app version tag changes or any file on disk differs from its expected digest.
 * - Survives interrupted copies (cleans stale `.tmp` files and never overwrites a good file with a partial copy)
 *   and concurrent callers (serialized on [lock]).
 */
internal object DspAssets {
  private const val STAMP_NAME = ".roar-dsp-stamp"
  private val lock = Any()

  /** Cheap check that at least one DSP skeleton asset and valid SHA-256 digest are packaged; never extracts files. */
  fun isPackaged(source: DspAssetSource): Boolean = packagedEntries(source).isNotEmpty()

  fun ensureExtracted(targetDir: File, appVersionTag: String, source: DspAssetSource): File? = synchronized(lock) {
    val entries = packagedEntries(source)
    if (entries.isEmpty()) return@synchronized null

    if (!targetDir.exists() && !targetDir.mkdirs() && !targetDir.isDirectory) return@synchronized null
    runCatching { targetDir.setReadable(true, false) }
    runCatching { targetDir.setExecutable(true, false) }

    // Remove leftover partial copies from any earlier interrupted extraction.
    targetDir.listFiles { _, name -> name.endsWith(".tmp") }?.forEach { runCatching { it.delete() } }

    val stamp = File(targetDir, STAMP_NAME)
    val expectedStamp = buildString {
      for ((name, hash) in entries) {
        append(name).append('=').append(hash).append('\n')
      }
      append("version=").append(appVersionTag)
    }

    if (stamp.isFile) {
      val currentStamp = runCatching { stamp.readText(Charsets.UTF_8).trim() }.getOrNull()
      if (currentStamp == expectedStamp && entries.all { (name, hash) ->
          val dest = File(targetDir, name)
          dest.isFile && sha256File(dest) == hash
        }
      ) {
        entries.forEach { (name, _) -> runCatching { File(targetDir, name).setReadable(true, false) } }
        return@synchronized targetDir
      }
    }

    for ((name, expected) in entries) {
      val dest = File(targetDir, name)
      if (dest.isFile && sha256File(dest) == expected) {
        runCatching { dest.setReadable(true, false) }
        continue
      }

      val input = runCatching { source.openSkel(name) }.getOrNull() ?: return@synchronized null
      val tmp = File(targetDir, "$name.${System.nanoTime()}.tmp")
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

      // World-readable so the FastRPC daemon process can open the extracted DSP skeleton.
      runCatching { tmp.setReadable(true, false) }
      if (!atomicReplace(tmp, dest)) {
        runCatching { tmp.delete() }
        return@synchronized null
      }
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

  private fun packagedEntries(source: DspAssetSource): List<Pair<String, String>> = buildList {
    for (name in DSP_SKEL_NAMES) {
      if (!runCatching { source.hasSkel(name) }.getOrDefault(false)) continue
      val expected = parseSha256(runCatching { source.expectedSha256(name) }.getOrNull(), name) ?: continue
      add(name to expected)
    }
  }

  /**
   * Parses a build-time `.sha256` sidecar string for [skelName]. Accepts canonical bare 64-char hex digests as well
   * as standard `sha256sum` lines (`<64-hex>  [*]<skelName>`), rejecting malformed digests or mismatched filenames.
   */
  internal fun parseSha256(raw: String?, skelName: String): String? {
    val trimmed = raw?.trim() ?: return null
    if (trimmed.isEmpty()) return null
    val parts = trimmed.split(Regex("\\s+"))
    val hex = parts[0].lowercase()
    if (!isValidSha256(hex)) return null
    if (parts.size == 1) return hex
    if (parts.size == 2) {
      val fileToken = parts[1].removePrefix("*").substringAfterLast('/')
      if (fileToken == skelName) return hex
    }
    return null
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
