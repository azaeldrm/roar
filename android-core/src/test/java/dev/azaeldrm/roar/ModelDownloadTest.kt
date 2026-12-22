package dev.azaeldrm.roar

import java.io.ByteArrayInputStream
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.net.URL
import java.nio.file.Files
import java.security.MessageDigest
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelDownloadTest {
  private fun sha256Hex(bytes: ByteArray): String =
    ModelPin.hex(MessageDigest.getInstance("SHA-256").digest(bytes))

  private fun testPin(payload: ByteArray): ModelPin = ModelPin(
    id = "test",
    gpu = false,
    prompt = false,
    strict = false,
    name = "test-model",
    size = payload.size.toLong(),
    sha256 = sha256Hex(payload),
    url = "https://huggingface.co/test/model.gguf",
  )

  private fun withTempDir(block: (File) -> Unit) {
    val dir = Files.createTempDirectory("roar-download-test-").toFile()
    try {
      block(dir)
    } finally {
      dir.deleteRecursively()
    }
  }

  private class FakeHost(
    private val dir: File,
    var unmeteredValue: Boolean? = true,
    var allowMobile: Boolean = false,
    var mobileChosen: Boolean = false,
    var onOpen: (URL, Long) -> TransferConnection,
  ) : DownloadHost {
    val openCount = AtomicInteger(0)
    val networkRegistrations = AtomicInteger(0)
    val networkUnregistrations = AtomicInteger(0)
    val foregroundRegistrations = AtomicInteger(0)
    val foregroundUnregistrations = AtomicInteger(0)
    @Volatile var lastNetworkCb: (() -> Unit)? = null
    @Volatile var lastForegroundStartCb: (() -> Unit)? = null
    @Volatile var lastForegroundStopCb: (() -> Unit)? = null

    override fun dir(): File = dir
    override fun usableSpace(): Long = 100_000_000L
    override fun mobileDataChosen(): Boolean = mobileChosen
    override fun setMobileDataChosen(chosen: Boolean) { mobileChosen = chosen }
    override fun clearMobileDataChosen() { mobileChosen = false }
    override fun allowMobileData(): Boolean = allowMobile
    override fun unmetered(): Boolean? = unmeteredValue
    override fun watchNetwork(onUnmetered: () -> Unit): (() -> Unit) {
      networkRegistrations.incrementAndGet()
      lastNetworkCb = onUnmetered
      return { networkUnregistrations.incrementAndGet() }
    }
    override fun watchForeground(onStarted: () -> Unit, onStopped: () -> Unit): (() -> Unit) {
      foregroundRegistrations.incrementAndGet()
      lastForegroundStartCb = onStarted
      lastForegroundStopCb = onStopped
      return { foregroundUnregistrations.incrementAndGet() }
    }
    override fun openHop(url: URL, from: Long): TransferConnection {
      openCount.incrementAndGet()
      return onOpen(url, from)
    }
  }

  @Test fun closeStopsActiveTransferAtNextChunkDisconnectsWithoutBlockingKeepsPartAndAllowsNewStoreToResume() = withTempDir { dir ->
    val payload = "0123456789ABCDEF".toByteArray()
    val pin = testPin(payload)

    val firstChunkWritten = CountDownLatch(1)
    val allowSecondChunk = CountDownLatch(1)
    val disconnectEntered = CountDownLatch(1)
    val allowDisconnectReturn = CountDownLatch(1)
    val transferDone = CountDownLatch(1)
    val disconnected = AtomicBoolean(false)

    val host1 = FakeHost(dir) { _, _ ->
      object : TransferConnection {
        override val responseCode = 200
        override fun header(name: String): String? = null
        override fun disconnect() {
          disconnected.set(true)
          disconnectEntered.countDown()
          allowDisconnectReturn.await(5, TimeUnit.SECONDS)
        }
        override fun inputStream(): InputStream = object : InputStream() {
          private var step = 0
          override fun read(): Int = throw UnsupportedOperationException()
          override fun read(b: ByteArray, off: Int, len: Int): Int {
            return when (step++) {
              0 -> {
                System.arraycopy(payload, 0, b, off, 6)
                6
              }
              1 -> {
                firstChunkWritten.countDown()
                allowSecondChunk.await(5, TimeUnit.SECONDS)
                // Simulate chunk arriving right after close() even if socket read didn't throw yet.
                System.arraycopy(payload, 6, b, off, 10)
                10
              }
              else -> -1
            }
          }
        }
      }
    }

    val changesAfterClose = AtomicInteger(0)
    val closedFlag = AtomicBoolean(false)
    val store1 = ModelDownload(pin, host1) { name, body ->
      Thread({
        try { body() } finally { transferDone.countDown() }
      }, name).start()
    }
    store1.onChange = { if (closedFlag.get()) changesAfterClose.incrementAndGet() }

    store1.download()
    assertTrue(firstChunkWritten.await(5, TimeUnit.SECONDS))
    // Wait briefly for the first 6-byte chunk write to flush to .part.
    val partFile = File(dir, pin.partName)
    val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(2)
    while (partFile.length() < 6L && System.nanoTime() < deadline) Thread.sleep(5)
    assertEquals(6L, partFile.length())

    // close() must not block even when disconnect() blocks on the network.
    closedFlag.set(true)
    val closeStart = System.nanoTime()
    store1.close()
    val closeMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - closeStart)
    assertTrue("close() blocked for ${closeMs}ms", closeMs < 1_000L)
    assertTrue("active connection should be disconnected on close()", disconnectEntered.await(5, TimeUnit.SECONDS))
    assertTrue(disconnected.get())
    allowDisconnectReturn.countDown()

    // Release the second chunk on the old transfer thread: it must stop without writing chunk 2 or deleting .part.
    allowSecondChunk.countDown()
    assertTrue(transferDone.await(5, TimeUnit.SECONDS))
    assertEquals(6L, partFile.length())
    assertArrayEquals(payload.copyOfRange(0, 6), partFile.readBytes())
    assertEquals(0, changesAfterClose.get())
    assertEquals(0, host1.networkRegistrations.get())

    // A newer store targeting the same directory resumes cleanly from byte 6 and finishes without interference.
    val store2Done = CountDownLatch(1)
    val host2 = FakeHost(dir) { _, from ->
      assertEquals(6L, from)
      object : TransferConnection {
        override val responseCode = 206
        override fun header(name: String): String? =
          if (name.equals("Content-Range", ignoreCase = true)) "bytes 6-${payload.size - 1}/${payload.size}" else null
        override fun disconnect() {}
        override fun inputStream(): InputStream = ByteArrayInputStream(payload.copyOfRange(6, payload.size))
      }
    }
    val store2 = ModelDownload(pin, host2) { name, body ->
      Thread({
        try { body() } finally { store2Done.countDown() }
      }, name).start()
    }
    assertEquals(6L, store2.bytes())
    store2.download()
    assertTrue(store2Done.await(5, TimeUnit.SECONDS))
    assertEquals(DownloadState.Ready, store2.state)
    assertNotNull(store2.installed())
    assertArrayEquals(payload, store2.installed()!!.readBytes())
    store2.close()
  }

  @Test fun closePreventsNewDownloadsSystemCallbacksAndEndOfThreadTransitions() = withTempDir { dir ->
    val payload = "abcdef0123456789".toByteArray()
    val pin = testPin(payload)

    val inRead = CountDownLatch(1)
    val failRead = CountDownLatch(1)
    val transferDone = CountDownLatch(1)

    val host = FakeHost(dir, unmeteredValue = true) { _, _ ->
      object : TransferConnection {
        override val responseCode = 200
        override fun header(name: String): String? = null
        override fun disconnect() {}
        override fun inputStream(): InputStream = object : InputStream() {
          override fun read(): Int = throw UnsupportedOperationException()
          override fun read(b: ByteArray, off: Int, len: Int): Int {
            inRead.countDown()
            failRead.await(5, TimeUnit.SECONDS)
            throw IOException("dropped Wi-Fi")
          }
        }
      }
    }

    val store = ModelDownload(pin, host) { name, body ->
      Thread({
        try { body() } finally { transferDone.countDown() }
      }, name).start()
    }

    store.download()
    assertTrue(inRead.await(5, TimeUnit.SECONDS))
    assertEquals(1, host.foregroundRegistrations.get())
    assertEquals(0, host.networkRegistrations.get())

    // Simulate Wi-Fi dropping right before close() so an unguarded end-of-thread branch would register watchNetwork.
    host.unmeteredValue = false
    store.close()
    assertEquals(1, host.foregroundUnregistrations.get())

    // Let the transfer fail with IOException: closed store must NOT transition to WaitingForWifi or register network callback.
    failRead.countDown()
    assertTrue(transferDone.await(5, TimeUnit.SECONDS))
    assertEquals(0, host.networkRegistrations.get())
    assertFalse(store.state is DownloadState.WaitingForWifi)

    // Subsequent API calls and stale callbacks after close() must be strict no-ops.
    val opensBefore = host.openCount.get()
    val fgRegsBefore = host.foregroundRegistrations.get()
    val netRegsBefore = host.networkRegistrations.get()

    store.download()
    store.download(mobileData = true)
    store.resumeIfWaiting()
    store.refresh()
    host.unmeteredValue = true
    host.lastForegroundStopCb?.invoke()
    host.lastForegroundStartCb?.invoke()
    host.lastNetworkCb?.invoke()

    assertEquals(opensBefore, host.openCount.get())
    assertEquals(fgRegsBefore, host.foregroundRegistrations.get())
    assertEquals(netRegsBefore, host.networkRegistrations.get())
  }
}
