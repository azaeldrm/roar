package dev.azaeldrm.roar

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Self-contained shared engine contract test (Draft 7, Sections 1–5a).
 * Checks Kotlin declarations via reflection and `Roar.kt` source, C header constants in `core/include/roar.h`,
 * and live host `libroar.so` ABI version.
 */
class SharedEngineContractTest {
  private fun repoRoot(): File {
    var dir = File(System.getProperty("user.dir")).absoluteFile
    while (dir.parentFile != null) {
      if (File(dir, "core/include/roar.h").isFile && File(dir, "android-core/src/main/java/dev/azaeldrm/roar/Roar.kt").isFile) {
        return dir
      }
      dir = dir.parentFile
    }
    error("Could not locate repo root from ${System.getProperty("user.dir")}")
  }

  @Test fun routeEnumNamesAndOrdinalsMatchContract() {
    assertEquals(listOf("AUTO", "NPU", "GPU", "CPU"), Route.entries.map { it.name })
    assertEquals(listOf(0, 1, 2, 3), Route.entries.map { it.ordinal })
    assertEquals(Route.AUTO, Route.fromNative(0))
    assertEquals(Route.NPU, Route.fromNative(1))
    assertEquals(Route.GPU, Route.fromNative(2))
    assertEquals(Route.CPU, Route.fromNative(3))
  }

  @Test fun errorKindNamesOrdinalsRetryabilityAndNativeMappingMatchContract() {
    val expected = listOf(
      "INVALID_USE" to "invalidUse",
      "OUT_OF_MEMORY" to "outOfMemory",
      "MODEL_INVALID" to "modelInvalid",
      "HARDWARE_FAILED" to "hardwareFailed",
      "NPU_BUSY" to "npuBusy",
      "ENGINE_BUSY" to "engineBusy",
      "CANCELLED" to "cancelled",
      "TIMEOUT" to "timeout",
      "INPUT" to "input",
      "INPUT_TOO_LONG" to "inputTooLong",
      "PERMISSION" to "permission",
      "INTERNAL" to "internal",
    )
    assertEquals(expected.map { it.first }, ErrorKind.entries.map { it.name })
    assertEquals((0..11).toList(), ErrorKind.entries.map { it.ordinal })
    assertEquals(expected.map { it.second }, ErrorKind.entries.map { it.camelCase })

    for ((idx, kind) in ErrorKind.entries.withIndex()) {
      val code = idx + 1
      assertEquals(code, kind.nativeStatus)
      assertEquals(kind, ErrorKind.fromNativeStatus(code))
      val expectedRetry = kind == ErrorKind.NPU_BUSY || kind == ErrorKind.ENGINE_BUSY
      assertEquals("retryable for $kind", expectedRetry, kind.defaultRetryable)
    }
    assertEquals(ErrorKind.INTERNAL, ErrorKind.fromNativeStatus(0))
    assertEquals(ErrorKind.INTERNAL, ErrorKind.fromNativeStatus(99))
    assertEquals(ErrorKind.INTERNAL, ErrorKind.fromNativeStatus(-1))
  }

  @Test fun logLevelAndHardwareEnumsMatchContract() {
    assertEquals(listOf("INFO", "WARN"), LogLevel.entries.map { it.name })
    assertEquals(listOf(0, 1), LogLevel.entries.map { it.ordinal })

    assertEquals(
      listOf("YIELDED", "RESUMED", "WAITING", "FELL_BACK", "RETURNED", "NPU_DROPPED"),
      HardwareEventType.entries.map { it.name },
    )
    assertEquals((0..5).toList(), HardwareEventType.entries.map { it.ordinal })

    assertEquals(
      listOf("NPU_BUSY", "NPU_FAILED", "NOT_SUPPORTED", "APP_REQUEST"),
      HardwareReason.entries.map { it.name },
    )
    assertEquals((0..3).toList(), HardwareReason.entries.map { it.ordinal })
    assertNull(HardwareReason.fromNative(0))
    assertEquals(HardwareReason.NPU_BUSY, HardwareReason.fromNative(1))
    assertEquals(HardwareReason.NPU_FAILED, HardwareReason.fromNative(2))
    assertEquals(HardwareReason.NOT_SUPPORTED, HardwareReason.fromNative(3))
    assertEquals(HardwareReason.APP_REQUEST, HardwareReason.fromNative(4))
  }

  @Test fun exceptionEventOptionsResultAndModelInfoShapesMatchContract() {
    val ex = RoarException.of(ErrorKind.NPU_BUSY, "held by peer")
    assertEquals(ErrorKind.NPU_BUSY, ex.kind)
    assertTrue(ex.retryable)
    assertEquals("held by peer", ex.detail)
    assertNull(ex.cause)

    val exNoRetry = RoarException(ErrorKind.MODEL_INVALID, false, "corrupt", IllegalStateException("io"))
    assertEquals(ErrorKind.MODEL_INVALID, exNoRetry.kind)
    assertFalse(exNoRetry.retryable)
    assertEquals("corrupt", exNoRetry.detail)
    assertNotNull(exNoRetry.cause)

    val ev1 = HardwareEvent(HardwareEventType.FELL_BACK, Route.GPU, HardwareReason.NPU_BUSY, 12.5, 7L)
    val ev2 = HardwareEvent(HardwareEventType.FELL_BACK, Route.GPU, HardwareReason.NPU_BUSY, 12.5, 7L)
    assertEquals(ev1, ev2)
    assertEquals(ev1.hashCode(), ev2.hashCode())
    assertEquals(HardwareEventType.FELL_BACK, ev1.type)
    assertEquals(Route.GPU, ev1.route)
    assertEquals(HardwareReason.NPU_BUSY, ev1.reason)
    assertEquals(12.5, ev1.waitedMs, 0.0)
    assertEquals(7L, ev1.job)

    val opts = RoarOptions()
    assertEquals(Route.AUTO, opts.route)
    assertEquals(0, opts.threads)
    assertTrue(opts.lowPriority)
    assertEquals(250, opts.npuWaitMs)

    val j1 = nextJob()
    val j2 = nextJob()
    assertTrue("nextJob must start at >= 1", j1 >= 1L)
    assertTrue("nextJob must increase monotonically", j2 > j1)
    assertTrue("nextJob must stay below 2^53", j2 < (1L shl 53))

    val txOpts = TranscribeOptions()
    assertTrue(txOpts.job > j2 && txOpts.job < (1L shl 53))

    val res = TranscribeResult(
      job = 42L,
      route = Route.NPU,
      fellBack = false,
      fallbackReason = null,
      hardwareWaitMs = 0.0,
      firstOutputMs = 15.0,
      totalMs = 15.0,
      stopped = false,
      text = "ok",
    )
    assertEquals(42L, res.job)
    assertEquals(Route.NPU, res.route)
    assertFalse(res.fellBack)
    assertNull(res.fallbackReason)
    assertEquals(0.0, res.hardwareWaitMs, 0.0)
    assertEquals(15.0, res.firstOutputMs, 0.0)
    assertEquals(15.0, res.totalMs, 0.0)
    assertFalse(res.stopped)
    assertEquals("NPU", res.routeDetail)

    val info = ModelInfo(id = "whisper", name = "Whisper", family = "whisper", license = "MIT", memoryBytes = 1024L)
    assertEquals("whisper", info.id)
    assertEquals("Whisper", info.name)
    assertEquals("whisper", info.family)
    assertEquals("MIT", info.license)
    assertEquals(1024L, info.memoryBytes)
  }

  @Test fun roarKtSourceDeclaresExactDraft7SurfaceAndLogTag() {
    val src = File(repoRoot(), "android-core/src/main/java/dev/azaeldrm/roar/Roar.kt").readText()
    val expectedSnippets = listOf(
      "const val CURRENT_JOB: Long = 0L",
      "private const val LOG_TAG = \"Roar\"",
      "fun load(context: Context, model: File, options: RoarOptions = RoarOptions()): Roar",
      "fun verifyModel(model: File)",
      "fun isSupported(context: Context, route: Route): Boolean",
      "fun setLogger(logger: LogListener?)",
      "fun transcribe(",
      "samples: FloatArray,",
      "options: TranscribeOptions = TranscribeOptions(),",
      "listener: TranscribeListener? = null,",
      "): TranscribeResult",
      "val model: ModelInfo",
      "val route: Route",
      "fun cancel(job: Long = CURRENT_JOB)",
      "fun yieldHardware(timeoutMs: Int = 1000): Boolean",
      "fun resumeHardware()",
      "val isHardwareYielded: Boolean",
      "var hardwareListener: HardwareListener?",
      "override fun close()",
      "Looper.myLooper() == Looper.getMainLooper()",
    )
    for (snippet in expectedSnippets) {
      assertTrue("Roar.kt missing expected declaration: $snippet", src.contains(snippet))
    }
  }

  @Test fun cHeaderAndLiveNativeAbiMatchDraft7ConstantsAndFunctions() {
    val header = File(repoRoot(), "core/include/roar.h").readText()
    val constants = listOf(
      "#define ROAR_ABI_VERSION 1",
      "ROAR_OK = 0",
      "ROAR_ERR_INVALID_USE = 1",
      "ROAR_ERR_OUT_OF_MEMORY = 2",
      "ROAR_ERR_MODEL_INVALID = 3",
      "ROAR_ERR_HARDWARE_FAILED = 4",
      "ROAR_ERR_NPU_BUSY = 5",
      "ROAR_ERR_ENGINE_BUSY = 6",
      "ROAR_ERR_CANCELLED = 7",
      "ROAR_ERR_TIMEOUT = 8",
      "ROAR_ERR_INPUT = 9",
      "ROAR_ERR_INPUT_TOO_LONG = 10",
      "ROAR_ERR_PERMISSION = 11",
      "ROAR_ERR_INTERNAL = 12",
      "ROAR_ROUTE_AUTO = 0",
      "ROAR_ROUTE_NPU = 1",
      "ROAR_ROUTE_GPU = 2",
      "ROAR_ROUTE_CPU = 3",
      "ROAR_LOG_INFO = 0",
      "ROAR_LOG_WARN = 1",
      "ROAR_EVENT_YIELDED = 0",
      "ROAR_EVENT_RESUMED = 1",
      "ROAR_EVENT_WAITING = 2",
      "ROAR_EVENT_FELL_BACK = 3",
      "ROAR_EVENT_RETURNED = 4",
      "ROAR_EVENT_NPU_DROPPED = 5",
      "ROAR_REASON_NONE = 0",
      "ROAR_REASON_NPU_BUSY = 1",
      "ROAR_REASON_NPU_FAILED = 2",
      "ROAR_REASON_NOT_SUPPORTED = 3",
      "ROAR_REASON_APP_REQUEST = 4",
    )
    for (c in constants) {
      assertTrue("core/include/roar.h missing constant: $c", header.contains(c))
    }

    val functions = listOf(
      "roar_abi_version(",
      "roar_status_name(",
      "roar_log_set(",
      "roar_options_init(",
      "roar_transcribe_params_init(",
      "roar_load(",
      "roar_unload(",
      "roar_verify_model(",
      "roar_last_error(",
      "roar_get_model_info(",
      "roar_transcribe(",
      "roar_cancel(",
      "roar_yield(",
      "roar_resume(",
      "roar_hardware_listener_set(",
    )
    for (fn in functions) {
      assertTrue("core/include/roar.h missing function: $fn", header.contains(fn))
    }

    assertEquals(1, Core.nativeAbiVersion())
  }
}
