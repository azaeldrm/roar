package dev.azaeldrm.roar

import java.io.File
import java.nio.file.Files
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.PI
import kotlin.math.sin
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Host JNI tests against the real `libroar.so` plus pure-Kotlin tests for [LiveSessionRunner] and [RoarWav].
 */
class RoarEngineJniTest {
  private fun withTempDir(block: (File) -> Unit) {
    val dir = Files.createTempDirectory("roar-jni-test-").toFile()
    try { block(dir) } finally { dir.deleteRecursively() }
  }

  private fun toneShorts(ms: Int, amplitude: Double = 0.25): ShortArray {
    val count = ms * (RATE / 1000)
    return ShortArray(count) { i ->
      (sin(2.0 * PI * 440.0 * i / RATE) * amplitude * 32767.0).toInt().toShort()
    }
  }

  @Test fun nativeAbiVersionNextJobAndIsSupportedWork() {
    assertEquals(1, Core.nativeAbiVersion())
    val jobs = (1..20).map { nextJob() }
    assertTrue(jobs.first() >= 1L)
    assertTrue(jobs.zipWithNext().all { (a, b) -> b > a })
    assertTrue(jobs.last() < (1L shl 53))
    assertTrue(RoarEngine.isSupported(Route.AUTO))
    assertTrue(RoarEngine.isSupported(Route.CPU))
  }

  @Test fun verifyModelRejectsMissingAndCorruptFilesWithModelInvalid() = withTempDir { dir ->
    val missing = File(dir, "does-not-exist.gguf")
    val exMissing = assertThrows(RoarException::class.java) { RoarEngine.verifyModel(missing) }
    assertEquals(ErrorKind.MODEL_INVALID, exMissing.kind)
    assertFalse(exMissing.retryable)

    val corrupt = File(dir, "corrupt.gguf").apply { writeBytes(ByteArray(64) { 0x42 }) }
    val exCorrupt = assertThrows(RoarException::class.java) { RoarEngine.verifyModel(corrupt) }
    assertEquals(ErrorKind.MODEL_INVALID, exCorrupt.kind)
    assertFalse(exCorrupt.retryable)
  }

  @Test fun loadRejectsMissingModelAndNegativeOptionsCleanly() = withTempDir { dir ->
    val missing = File(dir, "missing.gguf")
    val ex = assertThrows(RoarException::class.java) { RoarEngine.load(missing) }
    assertEquals(ErrorKind.MODEL_INVALID, ex.kind)
    assertFalse(ex.retryable)

    val badThreads = assertThrows(RoarException::class.java) {
      RoarEngine.load(missing, RoarOptions(threads = -1))
    }
    assertEquals(ErrorKind.INVALID_USE, badThreads.kind)

    val badWait = assertThrows(RoarException::class.java) {
      RoarEngine.load(missing, RoarOptions(npuWaitMs = -5))
    }
    assertEquals(ErrorKind.INVALID_USE, badWait.kind)

    val badAutoSkip = assertThrows(RoarException::class.java) {
      RoarEngine.load(missing, RoarOptions(route = Route.AUTO, skipRoutes = setOf(Route.AUTO)))
    }
    assertEquals(ErrorKind.INVALID_USE, badAutoSkip.kind)

    val badAllSkip = assertThrows(RoarException::class.java) {
      RoarEngine.load(
        missing,
        RoarOptions(route = Route.AUTO, skipRoutes = setOf(Route.NPU, Route.GPU, Route.CPU)),
      )
    }
    assertEquals(ErrorKind.INVALID_USE, badAllSkip.kind)
  }

  @Test fun skipRoutesEncodingAndZeroProbePlanWork() {
    assertEquals(2, Route.NPU.skipBit())
    assertEquals(4, Route.GPU.skipBit())
    assertEquals(8, Route.CPU.skipBit())
    assertEquals(0, encodeSkipRoutes(Route.AUTO, emptySet()))
    assertEquals(2, encodeSkipRoutes(Route.AUTO, setOf(Route.NPU)))
    assertEquals(4, encodeSkipRoutes(Route.AUTO, setOf(Route.GPU)))
    assertEquals(8, encodeSkipRoutes(Route.AUTO, setOf(Route.CPU)))
    assertEquals(6, encodeSkipRoutes(Route.AUTO, setOf(Route.NPU, Route.GPU)))
    assertEquals(12, encodeSkipRoutes(Route.AUTO, setOf(Route.GPU, Route.CPU)))

    // Fixed routes ignore skipRoutes (even all three concrete routes).
    assertEquals(0, encodeSkipRoutes(Route.CPU, setOf(Route.NPU, Route.GPU, Route.CPU)))
    assertEquals(0, encodeSkipRoutes(Route.NPU, setOf(Route.NPU)))
    assertEquals(0, encodeSkipRoutes(Route.GPU, setOf(Route.GPU)))

    // Route.AUTO is always rejected inside skipRoutes.
    val autoErr = assertThrows(RoarException::class.java) {
      encodeSkipRoutes(Route.AUTO, setOf(Route.AUTO))
    }
    assertEquals(ErrorKind.INVALID_USE, autoErr.kind)
    val autoFixedErr = assertThrows(RoarException::class.java) {
      encodeSkipRoutes(Route.CPU, setOf(Route.AUTO))
    }
    assertEquals(ErrorKind.INVALID_USE, autoFixedErr.kind)

    // Skipping all three routes under AUTO is rejected.
    val allErr = assertThrows(RoarException::class.java) {
      encodeSkipRoutes(Route.AUTO, setOf(Route.NPU, Route.GPU, Route.CPU))
    }
    assertEquals(ErrorKind.INVALID_USE, allErr.kind)

    // Zero-probe checks: skipped routes must invoke probe closures 0 times.
    var npuProbes = 0
    var gpuProbes = 0
    val (npu1, gpu1) = RouteProbePlan.resolve(
      RoarOptions(route = Route.AUTO, skipRoutes = setOf(Route.GPU)),
      probeNpu = { npuProbes++; "npu" },
      probeGpu = { gpuProbes++; "gpu" },
    )
    assertEquals("npu", npu1)
    assertEquals(null, gpu1)
    assertEquals(1, npuProbes)
    assertEquals(0, gpuProbes)

    npuProbes = 0
    gpuProbes = 0
    val (npu2, gpu2) = RouteProbePlan.resolve(
      RoarOptions(route = Route.AUTO, skipRoutes = setOf(Route.NPU)),
      probeNpu = { npuProbes++; "npu" },
      probeGpu = { gpuProbes++; "gpu" },
    )
    assertEquals(null, npu2)
    assertEquals("gpu", gpu2)
    assertEquals(0, npuProbes)
    assertEquals(1, gpuProbes)

    npuProbes = 0
    gpuProbes = 0
    assertThrows(RoarException::class.java) {
      RouteProbePlan.resolve(
        RoarOptions(route = Route.AUTO, skipRoutes = setOf(Route.NPU, Route.GPU, Route.CPU)),
        probeNpu = { npuProbes++; "npu" },
        probeGpu = { gpuProbes++; "gpu" },
      )
    }
    assertEquals(0, npuProbes)
    assertEquals(0, gpuProbes)
  }

  @Test fun setLoggerSetsAndClearsWithoutCrashing() {
    val lines = CopyOnWriteArrayList<Pair<LogLevel, String>>()
    RoarEngine.setLogger(LogListener { level, message -> lines += level to message }, null)
    RoarEngine.log(LogLevel.INFO, "test-info")
    RoarEngine.log(LogLevel.WARN, "test-warn")
    assertEquals(listOf(LogLevel.INFO to "test-info", LogLevel.WARN to "test-warn"), lines.toList())
    RoarEngine.setLogger(null, null)
  }

  @Test fun roarWavRoundTripsAndRejectsBadBytesWithInputError() {
    val samples = FloatArray(1600) { i -> (sin(2.0 * PI * 440.0 * i / RATE) * 0.5).toFloat() }
    val wavBytes = RoarWav.writePcm16(samples)
    val decoded = RoarWav.readSamples(wavBytes)
    assertEquals(samples.size, decoded.size)
    val ex = assertThrows(RoarException::class.java) { RoarWav.readSamples(ByteArray(8)) }
    assertEquals(ErrorKind.INPUT, ex.kind)
    assertFalse(ex.retryable)
  }

  @Test fun liveSessionRunnerStreamsUpdatesYieldsBetweenPiecesAndSupportsCancel() {
    val calls = AtomicInteger(0)
    val updates = CopyOnWriteArrayList<Pair<String, String>>()
    val yieldedGate = CountDownLatch(1)
    val enteredFirst = CountDownLatch(1)

    val runner = LiveSessionRunner(
      transcribe = { _, opts, _ ->
        val n = calls.incrementAndGet()
        if (n == 1) {
          enteredFirst.countDown()
          assertTrue("expected yield gate to open", yieldedGate.await(5, TimeUnit.SECONDS))
        }
        TranscribeResult(
          job = opts.job,
          route = Route.CPU,
          fellBack = false,
          fallbackReason = null,
          hardwareWaitMs = if (n == 2) 25.0 else 0.0,
          firstOutputMs = 10.0,
          totalMs = 10.0,
          stopped = false,
          text = "piece-$n",
          routeDetail = "CPU",
          language = "en",
        )
      },
      cancelJob = {},
      currentRoute = { Route.CPU },
      listener = TranscribeListener { committed, partial ->
        updates += committed to partial
        true
      },
    )

    runner.use {
      // Feed 2.5 s of speech so live runner triggers a partial piece, while still buffering more audio.
      val chunk = toneShorts(500)
      repeat(5) { runner.feed(chunk) }
      assertTrue("worker should start first piece", enteredFirst.await(5, TimeUnit.SECONDS))
      // Buffer another 1.5 s while piece 1 is "yielded" / paused.
      repeat(3) { runner.feed(chunk) }
      yieldedGate.countDown()
      val result = runner.finish()
      assertTrue("final text should contain output", result.text.isNotEmpty())
      assertFalse(result.stopped)
      assertTrue("expected at least one streaming update", updates.isNotEmpty())
    }

    // Cancel scenario
    val cancelledJob = AtomicInteger(0)
    val cancelRunner = LiveSessionRunner(
      transcribe = { _, _, _ -> throw RoarException.of(ErrorKind.CANCELLED, "cancelled") },
      cancelJob = { cancelledJob.incrementAndGet() },
      currentRoute = { Route.CPU },
    )
    cancelRunner.use {
      cancelRunner.feed(toneShorts(500))
      cancelRunner.cancel()
      val ex = assertThrows(RoarException::class.java) { cancelRunner.finish() }
      assertEquals(ErrorKind.CANCELLED, ex.kind)
      assertEquals(1, cancelledJob.get())
    }
  }
}
