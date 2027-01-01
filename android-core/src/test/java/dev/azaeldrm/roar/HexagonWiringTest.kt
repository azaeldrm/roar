package dev.azaeldrm.roar

import java.io.ByteArrayInputStream
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.nio.FloatBuffer
import java.nio.file.Files
import java.security.MessageDigest
import java.util.concurrent.Callable
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.zip.ZipEntry
import java.util.zip.ZipFile
import java.util.zip.ZipOutputStream
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class HexagonWiringTest {
  private fun sha256(bytes: ByteArray): String =
    ModelPin.hex(MessageDigest.getInstance("SHA-256").digest(bytes))

  private inner class MemoryDspSource(
    val files: MutableMap<String, ByteArray> = linkedMapOf(),
    val hashOverrides: MutableMap<String, String> = mutableMapOf(),
    var failAfterBytes: Int = -1,
    val openCount: AtomicInteger = AtomicInteger(0),
  ) : DspAssetSource {
    override fun hasSkel(name: String): Boolean = name in files
    override fun expectedSha256(name: String): String? = hashOverrides[name] ?: files[name]?.let { sha256(it) }
    override fun openSkel(name: String): InputStream? {
      val data = files[name] ?: return null
      openCount.incrementAndGet()
      if (failAfterBytes < 0) return ByteArrayInputStream(data)
      return object : InputStream() {
        private var pos = 0
        override fun read(): Int {
          if (pos >= failAfterBytes) throw IOException("simulated interrupted copy")
          return if (pos < data.size) data[pos++].toInt() and 0xff else -1
        }
        override fun read(b: ByteArray, off: Int, len: Int): Int {
          if (pos >= failAfterBytes) throw IOException("simulated interrupted copy")
          if (pos >= data.size) return -1
          val n = minOf(len, data.size - pos, failAfterBytes - pos)
          System.arraycopy(data, pos, b, off, n)
          pos += n
          return n
        }
      }
    }
  }

  private fun allSkels(tag: String): MutableMap<String, ByteArray> =
    DSP_SKEL_NAMES.associateWith { "$it-$tag".toByteArray() }.toMutableMap()

  private fun withTempDir(block: (File) -> Unit) {
    val dir = Files.createTempDirectory("roar-dsp-test-").toFile()
    try {
      block(dir)
    } finally {
      dir.deleteRecursively()
    }
  }

  // ─── DspAssets cheap check and extraction ───

  @Test fun isPackagedChecksAssetAndHashWithoutOpeningOrExtractingSkel() {
    val src = MemoryDspSource(allSkels("v1"))
    assertTrue(DspAssets.isPackaged(src))
    assertEquals(0, src.openCount.get())

    // Invalid hash on one skeleton still leaves the other two packaged.
    src.hashOverrides[DSP_SKEL_NAMES[0]] = "not-a-valid-sha256"
    assertTrue(DspAssets.isPackaged(src))
    assertEquals(0, src.openCount.get())

    // Invalid hashes on every skeleton reports false.
    DSP_SKEL_NAMES.forEach { src.hashOverrides[it] = "not-a-valid-sha256" }
    assertFalse(DspAssets.isPackaged(src))
    assertEquals(0, src.openCount.get())

    src.hashOverrides.clear()
    src.files.clear()
    assertFalse(DspAssets.isPackaged(src))
    assertEquals(0, src.openCount.get())
  }

  @Test fun extractsAllPackagedSkelsOnceAndReusesWithoutReopeningWhenUnchanged() = withTempDir { dir ->
    val payloads = allSkels("v1")
    val src = MemoryDspSource(payloads)

    val out1 = DspAssets.ensureExtracted(dir, "100:1000", src)
    assertEquals(dir, out1)
    for ((name, bytes) in payloads) {
      val f = File(dir, name)
      assertArrayEquals(bytes, f.readBytes())
      assertTrue(f.canRead())
    }
    assertEquals(DSP_SKEL_NAMES.size, src.openCount.get())

    // Second call with same version tag and matching hashes must not re-open any asset stream.
    val out2 = DspAssets.ensureExtracted(dir, "100:1000", src)
    assertEquals(dir, out2)
    assertEquals(DSP_SKEL_NAMES.size, src.openCount.get())
    assertTrue(dir.listFiles { _, name -> name.endsWith(".tmp") }.orEmpty().isEmpty())
  }

  @Test fun refreshesWhenAppVersionChangesOrContentOnDiskDiffers() = withTempDir { dir ->
    val v1 = allSkels("v1")
    val v2 = allSkels("v2-updated")
    val src = MemoryDspSource(v1.toMutableMap())

    assertEquals(dir, DspAssets.ensureExtracted(dir, "100:1000", src))
    assertEquals(DSP_SKEL_NAMES.size, src.openCount.get())

    // App update (new version tag and new bytes) refreshes all packaged skeletons.
    src.files.clear()
    src.files.putAll(v2)
    assertEquals(dir, DspAssets.ensureExtracted(dir, "101:2000", src))
    for ((name, bytes) in v2) {
      assertArrayEquals(bytes, File(dir, name).readBytes())
    }
    assertEquals(DSP_SKEL_NAMES.size * 2, src.openCount.get())

    // Corrupting one extracted file on disk triggers a refresh for only that corrupted file.
    val target = DSP_SKEL_NAMES[1]
    File(dir, target).writeBytes("corrupted".toByteArray())
    assertEquals(dir, DspAssets.ensureExtracted(dir, "101:2000", src))
    assertArrayEquals(v2[target], File(dir, target).readBytes())
    assertEquals(DSP_SKEL_NAMES.size * 2 + 1, src.openCount.get())
  }

  @Test fun survivesInterruptedCopyAndHashMismatchWithoutCorruptingExistingFile() = withTempDir { dir ->
    val good = allSkels("v1")
    val src = MemoryDspSource(good.toMutableMap())
    assertEquals(dir, DspAssets.ensureExtracted(dir, "1:1", src))

    val target = DSP_SKEL_NAMES[1]
    // Simulate a leftover stale .tmp file from an earlier crash.
    val staleTmp = File(dir, "$target.stale.tmp").apply { writeBytes("half".toByteArray()) }

    // Interrupted copy on update leaves existing good files untouched and removes partial tmp.
    val v2 = allSkels("v2-longer-payload")
    src.files.clear()
    src.files.putAll(v2)
    src.failAfterBytes = 5
    assertNull(DspAssets.ensureExtracted(dir, "2:2", src))
    assertFalse(staleTmp.exists())
    assertTrue(dir.listFiles { _, name -> name.endsWith(".tmp") }.orEmpty().isEmpty())
    for ((name, bytes) in good) {
      assertArrayEquals(bytes, File(dir, name).readBytes())
    }

    // Hash mismatch also fails cleanly without touching the good files.
    src.failAfterBytes = -1
    src.hashOverrides[target] = "0".repeat(64)
    assertNull(DspAssets.ensureExtracted(dir, "2:2", src))
    assertArrayEquals(good[target], File(dir, target).readBytes())

    // Once valid again, update completes cleanly.
    src.hashOverrides.clear()
    assertEquals(dir, DspAssets.ensureExtracted(dir, "2:2", src))
    for ((name, bytes) in v2) {
      assertArrayEquals(bytes, File(dir, name).readBytes())
    }
  }

  @Test fun concurrentCallersExtractOnceAndAllSucceed() = withTempDir { dir ->
    val payloads = DSP_SKEL_NAMES.associateWith { name ->
      ByteArray(64 * 1024) { ((it * 31) + name.hashCode()).toByte() }
    }.toMutableMap()
    val src = MemoryDspSource(payloads)
    val pool = Executors.newFixedThreadPool(8)
    val ready = CountDownLatch(8)
    val go = CountDownLatch(1)
    try {
      val futures = (1..8).map {
        pool.submit(Callable {
          ready.countDown()
          go.await()
          DspAssets.ensureExtracted(dir, "500:9999", src)
        })
      }
      ready.await()
      go.countDown()
      for (f in futures) {
        assertEquals(dir, f.get())
      }
      assertEquals(DSP_SKEL_NAMES.size, src.openCount.get())
      for ((name, bytes) in payloads) {
        assertArrayEquals(bytes, File(dir, name).readBytes())
      }
      assertTrue(dir.listFiles { _, name -> name.endsWith(".tmp") }.orEmpty().isEmpty())
    } finally {
      pool.shutdownNow()
    }
  }

  @Test fun absentAssetReturnsNullCleanly() = withTempDir { dir ->
    val absent = MemoryDspSource()
    assertNull(DspAssets.ensureExtracted(dir, "1:1", absent))
    for (name in DSP_SKEL_NAMES) {
      assertFalse(File(dir, name).exists())
    }
  }

  @Test fun parseSha256AcceptsBareHexAndSha256sumLinesAndRejectsMalformedOrMismatched() {
    val skel = "libroar_dsp_skel_v75.so"
    val hex = "a".repeat(64)
    val upper = "A".repeat(64)
    assertEquals(hex, DspAssets.parseSha256(hex, skel))
    assertEquals(hex, DspAssets.parseSha256("  $upper\n", skel))
    assertEquals(hex, DspAssets.parseSha256("$hex  $skel\n", skel))
    assertEquals(hex, DspAssets.parseSha256("$hex *$skel\n", skel))
    assertEquals(hex, DspAssets.parseSha256("$hex  assets/dsp/$skel\n", skel))

    assertNull(DspAssets.parseSha256(null, skel))
    assertNull(DspAssets.parseSha256("", skel))
    assertNull(DspAssets.parseSha256("not-a-sha256", skel))
    assertNull(DspAssets.parseSha256("$hex  libroar_dsp_skel_v73.so\n", skel))
    assertNull(DspAssets.parseSha256("$hex  $skel  extra\n", skel))
  }

  @Test fun loadsPackagedDspAssetsFromAarArchiveInBothBareAndSha256sumFormats() = withTempDir { dir ->
    val payloads = allSkels("packaged")
    for (useSha256sumFormat in listOf(false, true)) {
      val aarFile = File(dir, "test-$useSha256sumFormat.aar")
      ZipOutputStream(FileOutputStream(aarFile)).use { zos ->
        for ((name, bytes) in payloads) {
          zos.putNextEntry(ZipEntry("assets/$DSP_ASSET_DIR/$name"))
          zos.write(bytes)
          zos.closeEntry()

          val sidecar = if (useSha256sumFormat) "${sha256(bytes)}  $name\n" else "${sha256(bytes)}\n"
          zos.putNextEntry(ZipEntry("assets/$DSP_ASSET_DIR/$name.sha256"))
          zos.write(sidecar.toByteArray(Charsets.UTF_8))
          zos.closeEntry()
        }
      }

      ZipFile(aarFile).use { zip ->
        // Mirrors RoarAndroidDsp.AndroidDspSource reading assets/dsp/<name> and assets/dsp/<name>.sha256.
        val source = object : DspAssetSource {
          override fun hasSkel(name: String): Boolean =
            zip.getEntry("assets/$DSP_ASSET_DIR/$name") != null
          override fun expectedSha256(name: String): String? =
            zip.getEntry("assets/$DSP_ASSET_DIR/$name.sha256")?.let { entry ->
              zip.getInputStream(entry).use { it.readBytes().toString(Charsets.UTF_8).trim() }
            }
          override fun openSkel(name: String): InputStream? =
            zip.getEntry("assets/$DSP_ASSET_DIR/$name")?.let { zip.getInputStream(it) }
        }

        assertTrue("expected isPackaged=true (sha256sum=$useSha256sumFormat)", DspAssets.isPackaged(source))
        val extractDir = File(dir, "extract-$useSha256sumFormat")
        assertEquals(extractDir, DspAssets.ensureExtracted(extractDir, "10:100", source))
        for ((name, bytes) in payloads) {
          assertArrayEquals(bytes, File(extractDir, name).readBytes())
        }
      }
    }
  }

}
