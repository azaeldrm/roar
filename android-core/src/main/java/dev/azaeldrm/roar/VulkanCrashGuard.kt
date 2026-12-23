package dev.azaeldrm.roar

import java.io.File
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption

/**
 * Guards against native Vulkan driver crashes that terminate the process before fallback can catch them.
 *
 * Before a Vulkan load, warm-up, or transcription while not yet [verified], atomically writes a marker file containing
 * an incremented attempt count and a build [tag] (app version + `Build.FINGERPRINT`).
 * - First successful Vulkan run deletes the marker and sets [verified] (no further disk I/O in this process).
 * - A clean Vulkan failure deletes the marker without setting [verified].
 * - A cancel, warm-up abort, or `free()` restores the prior on-disk count (deleting the marker if it was 0) so clean
 *   endings are never counted as crashes while an existing crash count of 1 is preserved.
 * - If the marker on disk already shows two unfinished tries in a row for the same [tag], Vulkan stays off until [tag]
 *   changes. All marker I/O errors are swallowed so storage issues never break dictation.
 */
internal class VulkanCrashGuard(
  private val markerFile: File,
  tag: String,
) {
  private val cleanTag: String = tag.replace('\n', ' ').replace('\r', ' ').trim()
  private var disabled: Boolean? = null
  private var verified = false
  private var attemptActive = false
  private var priorCount = 0

  /** Whether two consecutive unfinished tries were recorded for the current build [tag]. */
  @Synchronized fun isDisabled(): Boolean {
    disabled?.let { return it }
    val saved = readMarker()
    val off = saved != null && saved.tag == cleanTag && saved.count >= 2
    disabled = off
    return off
  }

  /**
   * Called before a Vulkan load, warm-up, or transcription. Returns `false` if Vulkan is disabled by prior crashes;
   * otherwise ensures the crash marker is written once while an unverified try is active, and performs no disk I/O
   * once [verified].
   */
  @Synchronized fun beforeVulkanTry(): Boolean {
    if (isDisabled()) return false
    if (verified || attemptActive) return true
    val saved = readMarker()
    val prev = if (saved != null && saved.tag == cleanTag) saved.count else 0
    priorCount = prev
    writeMarkerAtomically(prev + 1, cleanTag)
    attemptActive = true
    return true
  }

  /** Called after the first Vulkan warm-up or transcription succeeds in this process. */
  @Synchronized fun onVulkanSuccess() {
    if (verified) return
    verified = true
    attemptActive = false
    priorCount = 0
    deleteMarker()
  }

  /** Called when a Vulkan load, warm-up, or transcription fails cleanly without crashing the process. */
  @Synchronized fun onVulkanCleanFailure() {
    if (verified) return
    attemptActive = false
    priorCount = 0
    deleteMarker()
  }

  /**
   * Called when an in-flight Vulkan try ends cleanly via cancel, warm-up abort, or freeing a loaded Vulkan route
   * before a run completes. Restores the count that was on disk before this try (deleting the marker if 0).
   */
  @Synchronized fun onVulkanCancelled() {
    if (verified || !attemptActive) return
    val restore = priorCount
    attemptActive = false
    if (restore <= 0) {
      deleteMarker()
    } else {
      writeMarkerAtomically(restore, cleanTag)
    }
  }

  private data class Marker(val count: Int, val tag: String)

  private fun readMarker(): Marker? = runCatching {
    if (!markerFile.isFile) return null
    val lines = markerFile.readLines(Charsets.UTF_8)
    if (lines.size < 2) return null
    val count = lines[0].trim().toIntOrNull()?.takeIf { it > 0 } ?: return null
    Marker(count, lines[1].trim())
  }.getOrNull()

  private fun writeMarkerAtomically(count: Int, tag: String) {
    runCatching {
      val parent = markerFile.parentFile ?: return
      if (!parent.exists()) parent.mkdirs()
      val tmp = File(parent, "${markerFile.name}.tmp")
      try {
        tmp.writeText("$count\n$tag\n", Charsets.UTF_8)
        try {
          Files.move(tmp.toPath(), markerFile.toPath(), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
        } catch (_: AtomicMoveNotSupportedException) {
          Files.move(tmp.toPath(), markerFile.toPath(), StandardCopyOption.REPLACE_EXISTING)
        }
      } finally {
        if (tmp.exists()) runCatching { tmp.delete() }
      }
    }
  }

  private fun deleteMarker() {
    runCatching { if (markerFile.exists()) markerFile.delete() }
  }
}

/** Process-wide sticky boolean flag (once enabled, stays true for the rest of the process). */
internal class StickyFlag {
  @Volatile private var enabled = false
  val isSet: Boolean get() = enabled
  fun request(enable: Boolean) {
    if (enable) enabled = true
  }
}

/**
 * Pure decision for Vulkan environment variables applied before `libroar_vulkan.so` or `libroar_hexagon.so` loads.
 * When [lowGpuPriority] is false, `GGML_VK_PRIORITY` is omitted so the process environment is left untouched.
 */
internal fun vulkanEnvVars(pipelineCachePath: String?, lowGpuPriority: Boolean): Map<String, String> {
  val vars = LinkedHashMap<String, String>(2)
  if (!pipelineCachePath.isNullOrEmpty()) {
    vars["GGML_VK_PIPELINE_CACHE_DIR"] = pipelineCachePath
  }
  if (lowGpuPriority) {
    vars["GGML_VK_PRIORITY"] = "low"
  }
  return vars
}
