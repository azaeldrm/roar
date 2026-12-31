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
    assertEquals(emptySet<Route>(), opts.skipRoutes)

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
    assertEquals(0.0, res.swapMs, 0.0)

    val info = ModelInfo(id = "whisper", name = "Whisper", family = "whisper", license = "MIT", memoryBytes = 1024L)
    assertEquals("whisper", info.id)
    assertEquals("Whisper", info.name)
    assertEquals("whisper", info.family)
    assertEquals("MIT", info.license)
    assertEquals(1024L, info.memoryBytes)
  }

  @Test fun transcribeResultAndOptionsToStringRedactPrivacySensitiveFields() {
    val secretText = "secret spoken transcript 987654"
    val secretHints = "secret medical vocabulary alpha"
    val res = TranscribeResult(
      job = 99L,
      route = Route.GPU,
      fellBack = true,
      fallbackReason = HardwareReason.NPU_BUSY,
      hardwareWaitMs = 12.0,
      firstOutputMs = 20.0,
      totalMs = 50.0,
      stopped = false,
      text = secretText,
      routeDetail = "Vulkan",
      language = "en",
      audioMs = 1200L,
    )
    val resStr = res.toString()
    assertFalse("TranscribeResult.toString() must never leak text", resStr.contains(secretText))
    assertTrue("TranscribeResult.toString() should report textBytes", resStr.contains("textBytes=${secretText.length}"))
    assertTrue("TranscribeResult.toString() should report swapMs", resStr.contains("swapMs=0.0"))

    val opts = TranscribeOptions(job = 100L, hints = secretHints, language = "en", strict = true)
    val optsStr = opts.toString()
    assertFalse("TranscribeOptions.toString() must never leak hints", optsStr.contains(secretHints))
    assertTrue("TranscribeOptions.toString() should report hasHints=true", optsStr.contains("hasHints=true"))
    val optsEmpty = TranscribeOptions(job = 101L, hints = null)
    assertTrue("TranscribeOptions.toString() should report hasHints=false", optsEmpty.toString().contains("hasHints=false"))
  }

  @Test fun listenersMatchContractSignatures() {
    val logMethod = LogListener::class.java.getMethod("onLog", LogLevel::class.java, String::class.java)
    assertEquals(Void.TYPE, logMethod.returnType)
    val txMethod = TranscribeListener::class.java.getMethod("onText", String::class.java, String::class.java)
    assertEquals(java.lang.Boolean.TYPE, txMethod.returnType)
    val hwMethod = HardwareListener::class.java.getMethod("onHardwareEvent", HardwareEvent::class.java)
    assertEquals(Void.TYPE, hwMethod.returnType)
  }

  @Test fun roarKtSourceDeclaresExactDraft7SurfaceAndLogTag() {
    val src = File(repoRoot(), "android-core/src/main/java/dev/azaeldrm/roar/Roar.kt").readText()
    val expectedSnippets = listOf(
      ") : AutoCloseable {",
      "const val CURRENT_JOB: Long = 0L",
      "private const val LOG_TAG = \"Roar\"",
      "fun load(context: Context, model: File, options: RoarOptions = RoarOptions()): Roar",
      "if (isAndroidMainThread()) {",
      "throw RoarException.of(ErrorKind.INVALID_USE, \"Roar.load must not be called on the main thread\")",
      "fun verifyModel(model: File)",
      "fun isSupported(context: Context, route: Route): Boolean",
      "fun setLogger(logger: LogListener?)",
      "fun transcribe(",
      "samples: FloatArray,",
      "options: TranscribeOptions = TranscribeOptions(),",
      "listener: TranscribeListener? = null,",
      "): TranscribeResult",
      "if (isMainThread()) {",
      "throw RoarException.of(ErrorKind.INVALID_USE, \"Roar.transcribe must not be called on the main thread\")",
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

    val signatures = listOf(
      "ROAR_API int32_t roar_abi_version(void);",
      "ROAR_API const char *roar_status_name(roar_status status);",
      "ROAR_API void roar_log_set(roar_log_fn fn, void *user);",
      "ROAR_API void roar_options_init(roar_options *p, size_t struct_size);",
      "ROAR_API void roar_transcribe_params_init(roar_transcribe_params *p, size_t struct_size);",
      "ROAR_API roar_status roar_load(const roar_options *p, roar_engine **out);",
      "ROAR_API void roar_unload(roar_engine *engine);",
      "ROAR_API roar_status roar_verify_model(const char *model);",
      "ROAR_API const char *roar_last_error(void);",
      "ROAR_API roar_status roar_get_model_info(const roar_engine *engine, roar_model_info *out);",
      "ROAR_API roar_status roar_transcribe(roar_engine *engine, const roar_transcribe_params *p, roar_result *out);",
      "ROAR_API void roar_cancel(roar_engine *engine, int64_t job);",
      "ROAR_API roar_status roar_yield(roar_engine *engine, int32_t timeout_ms);",
      "ROAR_API roar_status roar_resume(roar_engine *engine);",
      "ROAR_API void roar_hardware_listener_set(roar_engine *engine, roar_hardware_fn fn, void *user);",
      "ROAR_API roar_route roar_active_route(const roar_engine *engine);",
      "ROAR_API int32_t roar_is_hardware_yielded(const roar_engine *engine);",
      "int64_t memory_bytes;",
      "double swap_ms;",
      "int32_t skip_routes;",
    )
    for (sig in signatures) {
      assertTrue("core/include/roar.h missing exact signature: $sig", header.contains(sig))
    }

    assertEquals(1, Core.nativeAbiVersion())
  }
}
