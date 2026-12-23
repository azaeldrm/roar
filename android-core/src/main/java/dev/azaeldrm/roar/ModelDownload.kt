package dev.azaeldrm.roar

import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.net.URL
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.Locale

internal enum class DownloadProblem { Connection, Server, Space }

internal sealed interface DownloadState {
  data object Absent : DownloadState
  data object Ready : DownloadState
  data class Loading(val percent: Int) : DownloadState
  /** On a network that charges for data: it starts by itself on Wi-Fi, or now with download(mobileData). */
  data object WaitingForWifi : DownloadState
  data class Failed(val problem: DownloadProblem) : DownloadState
}

internal interface TransferConnection {
  val responseCode: Int
  fun header(name: String): String?
  fun inputStream(): InputStream
  fun disconnect()
}

internal interface DownloadHost {
  fun dir(): File
  fun usableSpace(): Long = dir().usableSpace
  fun mobileDataChosen(): Boolean
  fun setMobileDataChosen(chosen: Boolean)
  fun clearMobileDataChosen()
  fun allowMobileData(): Boolean
  fun unmetered(): Boolean?
  /** Registers a network observer; returns a handle that unregisters it, or null. */
  fun watchNetwork(onUnmetered: () -> Unit): (() -> Unit)?
  /** Registers a foreground lifecycle observer; returns a handle that unregisters it, or null. */
  fun watchForeground(onStarted: () -> Unit, onStopped: () -> Unit): (() -> Unit)?
  /** Opens one HTTPS hop for [url] at byte offset [from] (without following redirects). */
  fun openHop(url: URL, from: Long): TransferConnection
  fun clockMs(): Long = System.nanoTime() / 1_000_000L
  fun log(line: String) {}
}

/**
 * Pure-Kotlin download state machine and transfer loop for one pinned or custom-URL model ([pin]).
 * Supports optional mirrors, per-download URL overrides, and unknown-size downloads (learning size from
 * `Content-Length` or `Content-Range` while preserving free-space checks, progress, resume, and SHA-256 verification).
 */
internal class ModelDownload(
  private val pin: ModelPin,
  private val host: DownloadHost,
  private val spawnThread: (name: String, body: () -> Unit) -> Unit = { name, body ->
    Thread(body, name).start()
  },
) {
  private class Failure(val problem: DownloadProblem) : Exception()
  private class Stopped : Exception()

  @Volatile var state: DownloadState = DownloadState.Absent
    // Only a change is told: a listener that reads the state back would otherwise be told again by its own read.
    private set(value) { if (field == value) return; field = value; onChange?.invoke(value) }

  /** Told every change of [state] (from the download's thread too). */
  @Volatile var onChange: ((DownloadState) -> Unit)? = null

  private var closed = false
  private var running = false
  private var waiting = false
  private var watching = false
  private var started = 0
  /** Bumped by [delete] and [close], so a transfer in progress stops without writing again. */
  @Volatile private var generation = 0
  /** The file checked against its SHA-256 in this process, so it's hashed once, not at every load. */
  @Volatile private var checked: File? = null
  /** Learned total size for custom URL models registered without an explicit size (`pin.size == 0L`). */
  @Volatile private var knownSize: Long = pin.size
  private var mirrorUrl: String? = null
  private var overrideUrl: String? = null
  private var activeConnection: TransferConnection? = null
  private var unregisterNetwork: (() -> Unit)? = null
  private var unregisterForeground: (() -> Unit)? = null

  private fun part() = File(host.dir(), pin.partName)
  private fun target() = File(host.dir(), pin.fileName)

  /** The model's installed file (at exact pinned size when [pin.size] > 0, or any non-empty installed file when unknown). */
  fun installed(): File? = target().takeIf { f ->
    f.isFile && if (pin.size > 0L) f.length() == pin.size else f.length() > 0L
  }

  /** Total model size in bytes: pinned size, installed file length, learned HTTP size, or 0 if not yet known. */
  fun size(): Long {
    if (pin.size > 0L) return pin.size
    installed()?.let { return it.length() }
    return knownSize
  }

  /** Bytes on the phone: the installed model, or what's downloaded of it so far. */
  fun bytes(): Long {
    installed()?.let { return it.length() }
    return part().takeIf { it.isFile }?.length() ?: 0L
  }

  /** Sets or clears a mirror URL. Applies from the next transfer attempt without stopping an active transfer. */
  @Synchronized fun setMirror(url: String?) {
    mirrorUrl = url
    overrideUrl = null
  }

  /** [installed], once its contents match the expected SHA-256 (hashed once per process). */
  fun verified(): File? {
    val mine = synchronized(this) {
      if (closed) return null
      generation
    }
    val file = installed() ?: return null
    if (checked == file) return file
    val good = sha256(file)?.let { pin.matches(file.length(), it) } == true
    if (good) {
      synchronized(this) {
        if (closed || generation != mine) return null
        checked = file
        if (pin.size == 0L) knownSize = file.length()
      }
      return file
    }
    synchronized(this) {
      if (!closed && generation == mine) {
        file.delete()
        if (pin.size == 0L) knownSize = 0L
        if (!running) state = DownloadState.Absent
      }
    }
    return null
  }

  private fun sha256(file: File): ByteArray? {
    val digest = MessageDigest.getInstance("SHA-256")
    return runCatching {
      file.inputStream().use { input ->
        val buffer = ByteArray(128 * 1024)
        while (true) {
          val count = input.read(buffer)
          if (count == -1) break
          if (count > 0) digest.update(buffer, 0, count)
        }
      }
    }.map { digest.digest() }.getOrNull()
  }

  /** Removes the file and any partial download, stopping a transfer in progress. */
  fun delete() {
    val conn: TransferConnection?
    synchronized(this) {
      generation++
      running = false
      waiting = false
      checked = null
      overrideUrl = null
      if (pin.size == 0L) knownSize = 0L
      conn = activeConnection
      activeConnection = null
      target().delete()
      part().delete()
      host.clearMobileDataChosen()
      if (!closed) state = DownloadState.Absent
    }
    if (conn != null) disconnectAsync(conn)
  }

  @Synchronized fun refresh() {
    if (closed) return
    watchForeground()
    val f = installed()
    if (f != null) {
      if (pin.size == 0L) knownSize = f.length()
      state = DownloadState.Ready
    } else if (state == DownloadState.Ready) {
      state = DownloadState.Absent
    }
  }

  /** Starts (or resumes) the download; [mobileData] chooses mobile data for it, optional [url] overrides the source for this download. */
  @Synchronized fun download(mobileData: Boolean = false, url: String? = null) {
    if (closed) return
    overrideUrl = url
    startDownloadLocked(mobileData)
  }

  private fun startDownloadLocked(mobileData: Boolean) {
    if (closed) return
    if (mobileData) host.setMobileDataChosen(true)
    watchForeground()
    if (installed() != null) { state = DownloadState.Ready; return }
    if (running) return
    if (ModelPin.waitsForWifi(host.mobileDataChosen(), host.unmetered(), host.allowMobileData())) {
      waiting = true
      state = DownloadState.WaitingForWifi
      watchNetwork()
      return
    }
    running = true
    waiting = false
    val mine = generation
    val part = part()
    state = DownloadState.Loading(pin.percent(bytes(), size()))
    spawnThread("roar ${pin.id} download") {
      val startedAt = host.clockMs()
      val result = try {
        val resumed = part.length() > 0
        // A resumed file that fails the checksum is discarded and fetched once more from the start.
        if (transfer(part, mine) || resumed && transfer(part, mine)) DownloadState.Ready else DownloadState.Failed(DownloadProblem.Server)
      } catch (_: Stopped) { null }
      catch (e: Failure) { DownloadState.Failed(e.problem) }
      catch (_: IOException) { DownloadState.Failed(if (host.usableSpace() < 8_000_000) DownloadProblem.Space else DownloadProblem.Connection) }
      catch (_: Exception) { DownloadState.Failed(DownloadProblem.Server) }
      if (result == DownloadState.Ready) {
        val finalBytes = size()
        val elapsedMs = maxOf(1L, host.clockMs() - startedAt)
        val mbPerSec = (finalBytes / 1_000_000.0) / (elapsedMs / 1000.0)
        host.log("download complete: model=${pin.id} bytes=$finalBytes download_ms=$elapsedMs rate_MBps=%.1f".format(Locale.US, mbPerSec))
      }
      synchronized(this) {
        if (closed || generation != mine) return@synchronized // closed or deleted while it ran
        running = false
        if (result == DownloadState.Ready) overrideUrl = null
        when {
          result == null -> state = DownloadState.Absent
          // Wi-Fi went away mid-download, or roar went to the background (Android closes its connections): it waits,
          // and carries on when roar is in front again on a network it may use.
          result == DownloadState.Failed(DownloadProblem.Connection) &&
            (started == 0 || ModelPin.waitsForWifi(host.mobileDataChosen(), host.unmetered(), host.allowMobileData())) -> {
            waiting = true
            state = if (started == 0) result else DownloadState.WaitingForWifi
            watchNetwork()
          }
          else -> state = result
        }
      }
    }
  }

  /** Resumes a download that was waiting for Wi-Fi (e.g. when mobile data downloads are enabled). */
  @Synchronized fun resumeIfWaiting() {
    if (closed) return
    if (waiting && !running && installed() == null) startDownloadLocked(mobileData = false)
  }

  /**
   * Permanently closes this store: stops any active transfer at its next chunk (keeping `.part` for a newer store to
   * resume), unregisters system callbacks, and disconnects an active socket off-thread so close() never blocks.
   */
  fun close() {
    val conn: TransferConnection?
    val unregNet: (() -> Unit)?
    val unregLife: (() -> Unit)?
    synchronized(this) {
      onChange = null
      if (closed) return
      closed = true
      generation++
      running = false
      waiting = false
      started = 0
      watching = false
      conn = activeConnection
      activeConnection = null
      unregNet = unregisterNetwork
      unregisterNetwork = null
      unregLife = unregisterForeground
      unregisterForeground = null
    }
    unregNet?.let { runCatching { it() } }
    unregLife?.let { runCatching { it() } }
    if (conn != null) disconnectAsync(conn)
  }

  /** Returns false, after deleting the partial file, when the finished file fails the checksum. */
  private fun transfer(part: File, mine: Int): Boolean {
    val pinnedSize = pin.size
    if (pinnedSize > 0L) {
      owned(mine) { if (part.length() > pinnedSize) part.delete() }
      if (host.usableSpace() <= pinnedSize - part.length() + 8_000_000) throw Failure(DownloadProblem.Space)
    } else {
      if (host.usableSpace() <= 8_000_000) throw Failure(DownloadProblem.Space)
    }

    val digest = MessageDigest.getInstance("SHA-256")
    var total = owned(mine) { part.length() }
    if (total > 0) part.inputStream().use { input -> pump(input, mine) { buffer, count -> digest.update(buffer, 0, count) } }
    var http = open(total, mine)

    if (total > 0) {
      val badResume = if (http == null) {
        pinnedSize > 0L && total < pinnedSize
      } else {
        http.responseCode == 206 && !pin.resumes(http.header("Content-Range"), total)
      }
      if (badResume) {
        if (http != null) {
          clearConnection(http)
          runCatching { http.disconnect() }
        }
        owned(mine) { part.delete() }
        total = 0
        digest.reset()
        http = open(0, mine) ?: throw Failure(DownloadProblem.Server)
      }
    }

    var expectedTotal = pinnedSize
    if (http != null) try {
      if (http.responseCode == 200) {
        total = 0
        digest.reset()
        if (pinnedSize == 0L) {
          val cl = http.header("Content-Length")?.trim()?.toLongOrNull()?.takeIf { it > 0L }
          if (cl != null) {
            expectedTotal = cl
            knownSize = cl
          }
        }
      } else if (http.responseCode == 206 && pinnedSize == 0L) {
        val range = ModelPin.parseContentRange(http.header("Content-Range"))
          ?: throw Failure(DownloadProblem.Server)
        expectedTotal = range.total
        knownSize = range.total
      }

      if (expectedTotal > 0L) {
        val remaining = maxOf(0L, expectedTotal - total)
        if (host.usableSpace() <= remaining + 8_000_000) throw Failure(DownloadProblem.Space)
      }

      http.inputStream().use { input ->
        owned(mine) { FileOutputStream(part, total > 0) }.use { output ->
          var shown = -1
          pump(input, mine) { buffer, count ->
            total += count
            if (expectedTotal > 0L && total > expectedTotal) throw Failure(DownloadProblem.Server)
            digest.update(buffer, 0, count)
            owned(mine) {
              output.write(buffer, 0, count)
              val percent = pin.percent(total, expectedTotal)
              if (percent != shown) { shown = percent; state = DownloadState.Loading(percent) }
            }
          }
          checkOwned(mine)
          output.fd.sync()
        }
      }
    } finally {
      clearConnection(http)
      runCatching { http.disconnect() }
    }

    checkOwned(mine)
    if (total <= 0L || (expectedTotal > 0L && total < expectedTotal)) throw IOException("Model download ended early")
    if (!pin.matches(total, digest.digest())) { owned(mine) { part.delete() }; return false }
    synchronized(this) {
      if (closed || generation != mine) throw Stopped()
      val file = target()
      Files.move(part.toPath(), file.toPath(), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
      checked = file
      if (pinnedSize == 0L) knownSize = total
      host.clearMobileDataChosen()
    }
    return true
  }

  private fun checkOwned(mine: Int) {
    synchronized(this) {
      if (closed || generation != mine) throw Stopped()
    }
  }

  /** Runs [action] on the part file only while [mine] is still current and open, under the same lock as [delete]/[close]. */
  private fun <T> owned(mine: Int, action: () -> T): T = synchronized(this) {
    if (closed || generation != mine) throw Stopped()
    action()
  }

  private fun registerConnection(mine: Int, conn: TransferConnection) {
    val stillOwned = synchronized(this) {
      if (closed || generation != mine) {
        false
      } else {
        activeConnection = conn
        true
      }
    }
    if (!stillOwned) {
      runCatching { conn.disconnect() }
      throw Stopped()
    }
  }

  private fun clearConnection(conn: TransferConnection) {
    synchronized(this) {
      if (activeConnection === conn) activeConnection = null
    }
  }

  private fun disconnectAsync(conn: TransferConnection) {
    Thread({ runCatching { conn.disconnect() } }, "roar ${pin.id} disconnect").apply {
      isDaemon = true
      start()
    }
  }

  private inline fun pump(input: InputStream, mine: Int, each: (ByteArray, Int) -> Unit) {
    val buffer = ByteArray(128 * 1024)
    while (true) {
      checkOwned(mine)
      val count = input.read(buffer)
      if (count == -1) break
      if (count == 0) continue
      each(buffer, count)
    }
  }

  private fun currentTargetUrl(): Pair<String, Boolean> = synchronized(this) {
    val effective = overrideUrl ?: mirrorUrl ?: pin.url
    val strictHf = !pin.isCustom && effective == pin.url
    effective to strictHf
  }

  /**
   * Opens the model at [from] bytes over HTTPS; null when the server says nothing is left to send (416).
   * Built-in default URLs restrict every hop to [ModelPin.allowed]; mirrors and custom URLs require [ModelPin.safe]
   * on every hop.
   */
  private fun open(from: Long, mine: Int): TransferConnection? {
    val (rawUrl, strictHf) = currentTargetUrl()
    var target = try { URL(rawUrl) } catch (_: Exception) { throw Failure(DownloadProblem.Server) }
    repeat(6) {
      checkOwned(mine)
      val ok = if (strictHf) ModelPin.allowed(target) else ModelPin.safe(target)
      if (!ok) throw Failure(DownloadProblem.Server)
      val conn = host.openHop(target, from)
      registerConnection(mine, conn)
      var keepOpen = false
      try {
        when (conn.responseCode) {
          200, 206 -> {
            keepOpen = true
            return conn
          }
          416 -> return null
          301, 302, 303, 307, 308 -> {
            val location = conn.header("Location") ?: throw Failure(DownloadProblem.Server)
            target = try { URL(target, location) } catch (_: Exception) { throw Failure(DownloadProblem.Server) }
          }
          else -> throw Failure(DownloadProblem.Server)
        }
      } finally {
        if (!keepOpen) {
          clearConnection(conn)
          runCatching { conn.disconnect() }
        }
      }
    }
    throw Failure(DownloadProblem.Server)
  }

  private fun watchNetwork() {
    if (closed || unregisterNetwork != null) return
    unregisterNetwork = host.watchNetwork {
      synchronized(this) {
        if (!closed && waiting && !running && started > 0) startDownloadLocked(mobileData = false)
      }
    }
  }

  private fun watchForeground() {
    if (closed || watching) return
    val handle = host.watchForeground(
      onStarted = {
        synchronized(this) {
          if (closed) return@synchronized
          if (started++ == 0 && !running && waiting && installed() == null) startDownloadLocked(mobileData = false)
        }
      },
      onStopped = {
        synchronized(this) {
          if (closed) return@synchronized
          started = maxOf(0, started - 1)
        }
      },
    ) ?: return
    watching = true
    unregisterForeground = handle
    // Registered from JS, so after the host activity started: it's in front now.
    started = 1
  }
}
