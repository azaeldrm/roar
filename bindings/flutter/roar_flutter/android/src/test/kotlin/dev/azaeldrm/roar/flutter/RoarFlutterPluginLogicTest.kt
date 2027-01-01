package dev.azaeldrm.roar.flutter

import dev.azaeldrm.roar.CustomModel
import dev.azaeldrm.roar.ErrorKind
import dev.azaeldrm.roar.HardwareEvent
import dev.azaeldrm.roar.HardwareEventType
import dev.azaeldrm.roar.HardwareReason
import dev.azaeldrm.roar.ModelInfo
import dev.azaeldrm.roar.ModelState
import dev.azaeldrm.roar.ModelStoreException
import dev.azaeldrm.roar.RoarException
import dev.azaeldrm.roar.Route
import dev.azaeldrm.roar.TranscribeResult
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

private fun checkEq(expected: Any?, actual: Any?, label: String = "") {
    if (expected != actual) {
        throw AssertionError(
            "Assertion failed${if (label.isNotEmpty()) " ($label)" else ""}: expected=<$expected> actual=<$actual>",
        )
    }
}

private fun checkTrue(condition: Boolean, label: String = "") {
    if (!condition) {
        throw AssertionError("Expected true${if (label.isNotEmpty()) ": $label" else ""}")
    }
}

private fun checkFalse(condition: Boolean, label: String = "") {
    if (condition) {
        throw AssertionError("Expected false${if (label.isNotEmpty()) ": $label" else ""}")
    }
}

private class RecordingSink(
    private val onReply: (() -> Unit)? = null,
) : ResultSink {
    val successValues = ArrayList<Any?>()
    val errors = ArrayList<Triple<String, String?, Any?>>()
    var notImplementedCount = 0

    val totalReplies: Int
        get() = successValues.size + errors.size + notImplementedCount

    override fun success(value: Any?) {
        synchronized(this) { successValues.add(value) }
        onReply?.invoke()
    }

    override fun error(code: String, message: String?, details: Any?) {
        synchronized(this) { errors.add(Triple(code, message, details)) }
        onReply?.invoke()
    }

    override fun notImplemented() {
        synchronized(this) { notImplementedCount++ }
        onReply?.invoke()
    }
}

private class FakePermissionHost(
    var rationale: Boolean = false,
    var throwOnRequest: RuntimeException? = null,
) : PermissionHost {
    val requestedCodes = ArrayList<Int>()

    override fun shouldShowRationale(): Boolean = rationale

    override fun requestMicrophonePermission(requestCode: Int) {
        throwOnRequest?.let { throw it }
        requestedCodes.add(requestCode)
    }
}

private fun testOnceResultAnswersExactlyOnceAcrossConcurrentCallers() {
    val sink = RecordingSink()
    val postedCount = AtomicInteger(0)
    val once = OnceResult(sink, postMain = { block ->
        postedCount.incrementAndGet()
        block()
    })

    val threads = 8
    val start = CountDownLatch(1)
    val done = CountDownLatch(threads)
    val pool = Executors.newFixedThreadPool(threads)
    try {
        repeat(threads) { idx ->
            pool.execute {
                start.await()
                if (idx % 2 == 0) {
                    once.success("ok-$idx")
                } else {
                    once.error(RoarContract.ErrorCodes.INTERNAL, "err-$idx")
                }
                done.countDown()
            }
        }
        start.countDown()
        checkTrue(done.await(5, TimeUnit.SECONDS), "concurrent workers finished")
    } finally {
        pool.shutdownNow()
    }

    checkEq(1, postedCount.get(), "posted once")
    checkEq(1, sink.totalReplies, "single reply")
    checkTrue(once.isAnswered, "isAnswered")
}

private fun testPendingTrackerAnswersAllPendingOnceOnDetachAndRejectsNewCalls() {
    val tracker = PendingResultTracker(postMain = { it() })
    val s1 = RecordingSink()
    val s2 = RecordingSink()
    val s3 = RecordingSink()

    val r1 = tracker.track(s1)
    val r2 = tracker.track(s2)
    checkEq(2, tracker.pendingCount)

    checkTrue(r1.success("done"))
    checkEq(1, tracker.pendingCount)

    tracker.detachAll()
    checkEq(0, tracker.pendingCount)
    checkEq(listOf<Any?>("done"), s1.successValues)
    checkEq(0, s1.errors.size)
    checkEq(1, s2.errors.size)
    checkEq(RoarContract.ErrorCodes.INVALID_USE, s2.errors[0].first)

    checkFalse(r2.success("late"))
    checkEq(1, s2.totalReplies)

    val r3 = tracker.track(s3)
    checkTrue(r3.isAnswered)
    checkEq(1, s3.errors.size)
    checkEq(RoarContract.ErrorCodes.INVALID_USE, s3.errors[0].first)
}

private fun testPermissionAlreadyGrantedReturnsGrantedWithoutActivity() {
    val tracker = PendingResultTracker(postMain = { it() })
    val coordinator = MicrophonePermissionCoordinator(isAppPermissionGranted = { true })
    val sink = RecordingSink()

    checkTrue(coordinator.check())
    coordinator.request(tracker.track(sink))

    checkEq(listOf<Any?>(RoarContract.PermissionStatus.GRANTED), sink.successValues)
    checkEq(0, tracker.pendingCount)
}

private fun testPermissionWithoutActivityReturnsNoActivity() {
    val tracker = PendingResultTracker(postMain = { it() })
    val coordinator = MicrophonePermissionCoordinator(isAppPermissionGranted = { false })
    val sink = RecordingSink()

    checkFalse(coordinator.check())
    coordinator.request(tracker.track(sink))

    checkEq(listOf<Any?>(RoarContract.PermissionStatus.NO_ACTIVITY), sink.successValues)
}

private fun testPermissionGrantedDeniedAndPermanentlyDenied() {
    var granted = false
    val tracker = PendingResultTracker(postMain = { it() })
    val coordinator = MicrophonePermissionCoordinator(isAppPermissionGranted = { granted })
    val host = FakePermissionHost(rationale = true)
    coordinator.attachHost(host)

    val deniedSink = RecordingSink()
    coordinator.request(tracker.track(deniedSink))
    checkEq(listOf(coordinator.requestCode), host.requestedCodes)
    checkTrue(
        coordinator.onRequestPermissionsResult(
            coordinator.requestCode,
            arrayOf("android.permission.RECORD_AUDIO"),
            intArrayOf(-1),
        ),
    )
    checkEq(listOf<Any?>(RoarContract.PermissionStatus.DENIED), deniedSink.successValues)

    host.rationale = false
    val permDeniedSink = RecordingSink()
    coordinator.request(tracker.track(permDeniedSink))
    checkTrue(
        coordinator.onRequestPermissionsResult(
            coordinator.requestCode,
            arrayOf("android.permission.RECORD_AUDIO"),
            intArrayOf(-1),
        ),
    )
    checkEq(
        listOf<Any?>(RoarContract.PermissionStatus.PERMANENTLY_DENIED),
        permDeniedSink.successValues,
    )

    val cancelledSink = RecordingSink()
    coordinator.request(tracker.track(cancelledSink))
    checkTrue(
        coordinator.onRequestPermissionsResult(
            coordinator.requestCode,
            emptyArray(),
            IntArray(0),
        ),
    )
    checkEq(listOf<Any?>(RoarContract.PermissionStatus.DENIED), cancelledSink.successValues)

    val grantedSink = RecordingSink()
    coordinator.request(tracker.track(grantedSink))
    granted = true
    checkTrue(
        coordinator.onRequestPermissionsResult(
            coordinator.requestCode,
            arrayOf("android.permission.RECORD_AUDIO"),
            intArrayOf(MicrophonePermissionCoordinator.PERMISSION_GRANTED),
        ),
    )
    checkEq(listOf<Any?>(RoarContract.PermissionStatus.GRANTED), grantedSink.successValues)
}

private fun testPermissionSurvivesActivityRecreationAndCoalescesConcurrentRequests() {
    val tracker = PendingResultTracker(postMain = { it() })
    val coordinator = MicrophonePermissionCoordinator(isAppPermissionGranted = { false })
    val oldHost = FakePermissionHost(rationale = true)
    val newHost = FakePermissionHost(rationale = false)
    coordinator.attachHost(oldHost)

    val sink1 = RecordingSink()
    val sink2 = RecordingSink()
    coordinator.request(tracker.track(sink1))
    coordinator.request(tracker.track(sink2))
    checkEq(1, oldHost.requestedCodes.size, "single OS dialog")

    coordinator.detachHostForConfigChanges()
    checkEq(0, sink1.totalReplies)
    checkEq(0, sink2.totalReplies)

    coordinator.reattachHostForConfigChanges(newHost)
    checkEq(0, sink1.totalReplies)

    checkFalse(
        coordinator.onRequestPermissionsResult(
            coordinator.requestCode + 1,
            arrayOf("other"),
            intArrayOf(-1),
        ),
    )
    checkEq(0, sink1.totalReplies)

    checkTrue(
        coordinator.onRequestPermissionsResult(
            coordinator.requestCode,
            arrayOf("android.permission.RECORD_AUDIO"),
            intArrayOf(-1),
        ),
    )
    checkEq(
        listOf<Any?>(RoarContract.PermissionStatus.PERMANENTLY_DENIED),
        sink1.successValues,
    )
    checkEq(
        listOf<Any?>(RoarContract.PermissionStatus.PERMANENTLY_DENIED),
        sink2.successValues,
    )
}

private fun testPermanentActivityDetachAnswersPendingWithNoActivity() {
    val tracker = PendingResultTracker(postMain = { it() })
    val coordinator = MicrophonePermissionCoordinator(isAppPermissionGranted = { false })
    coordinator.attachHost(FakePermissionHost())

    val sink = RecordingSink()
    coordinator.request(tracker.track(sink))
    checkEq(0, sink.totalReplies)

    coordinator.detachHostPermanently()
    checkEq(listOf<Any?>(RoarContract.PermissionStatus.NO_ACTIVITY), sink.successValues)
    checkEq(1, sink.totalReplies)
}

private fun testEngineDetachAnswersPendingPermissionExactlyOnce() {
    val tracker = PendingResultTracker(postMain = { it() })
    val coordinator = MicrophonePermissionCoordinator(isAppPermissionGranted = { false })
    coordinator.attachHost(FakePermissionHost())

    val sink = RecordingSink()
    coordinator.request(tracker.track(sink))

    coordinator.detachEngine()
    tracker.detachAll()

    checkEq(1, sink.totalReplies)
    checkEq(1, sink.errors.size)
    checkEq(RoarContract.ErrorCodes.INVALID_USE, sink.errors[0].first)
}

private fun testCustomModelParserValidatesFields() {
    val local = CustomModel.fromMap(
        mapOf(
            "id" to "custom-cohere",
            "family" to "cohere",
            "path" to "/tmp/model.gguf",
        ),
    )
    checkEq("custom-cohere", local.id)
    checkEq("cohere", local.family)
    checkEq("/tmp/model.gguf", local.path)
    checkEq(null, local.url)
    checkTrue(local.strict)
    checkTrue(local.hints)
    checkEq("vulkan", local.gpu)

    val remote = CustomModel.fromMap(
        mapOf(
            "id" to "custom-whisper",
            "family" to "whisper",
            "url" to "https://example.invalid/model.gguf",
            "sha256" to "0".repeat(64),
            "size" to 123456L,
            "hints" to false,
            "npu" to false,
            "gpu" to "none",
        ),
    )
    checkEq(123456L, remote.size)
    checkFalse(remote.strict)
    checkFalse(remote.hints)
    checkFalse(remote.npu)
    checkEq("none", remote.gpu)

    var threwMissingId = false
    try {
        CustomModel.fromMap(mapOf("family" to "whisper"))
    } catch (e: ModelStoreException) {
        threwMissingId = e.code == RoarContract.ErrorCodes.BAD_MODEL
    }
    checkTrue(threwMissingId, "missing id throws badModel")

    var threwBadSize = false
    try {
        CustomModel.fromMap(
            mapOf("id" to "bad-size", "family" to "whisper", "size" to -5),
        )
    } catch (e: ModelStoreException) {
        threwBadSize = e.code == RoarContract.ErrorCodes.BAD_MODEL
    }
    checkTrue(threwBadSize, "non-positive size throws badModel")
}

private fun testContractErrorMappingAndRetryableFlag() {
    for (kind in ErrorKind.entries) {
        val ex = RoarException.of(kind, "detail-${kind.name}")
        val payload = RoarContract.mapError(ex)
        checkEq(kind.camelCase, payload.code, "code for $kind")
        checkEq("detail-${kind.name}", payload.message, "message for $kind")
        val expectedRetryable = kind == ErrorKind.NPU_BUSY || kind == ErrorKind.ENGINE_BUSY
        checkEq(mapOf("retryable" to expectedRetryable), payload.details, "retryable for $kind")
    }

    val emptyDetail = RoarContract.mapError(RoarException(ErrorKind.NPU_BUSY, retryable = true))
    checkEq("npuBusy", emptyDetail.code)
    checkEq("NPU_BUSY", emptyDetail.message)
    checkEq(mapOf("retryable" to true), emptyDetail.details)

    val storeErr = RoarContract.mapModelStoreError(ModelStoreException("badUrl", "bad https url"))
    checkEq("badUrl", storeErr.code)
    checkEq("bad https url", storeErr.message)
    checkEq(null, storeErr.details)
}

private fun testHardwareEventAndResultAndModelInfoEncoding() {
    checkEq(Route.AUTO, RoarContract.parseRoute(null))
    checkEq(Route.NPU, RoarContract.parseRoute("npu"))
    checkEq(Route.GPU, RoarContract.parseRoute("GPU"))
    checkEq(Route.CPU, RoarContract.parseRoute("cpu"))

    var threwBadRoute = false
    try {
        RoarContract.parseRoute("OPENCL")
    } catch (e: RoarException) {
        threwBadRoute = e.kind == ErrorKind.INVALID_USE
    }
    checkTrue(threwBadRoute, "invalid route throws INVALID_USE")

    val hw = RoarContract.encodeHardwareEvent(
        HardwareEvent(
            type = HardwareEventType.FELL_BACK,
            route = Route.GPU,
            reason = HardwareReason.NPU_BUSY,
            waitedMs = 251.5,
            job = 42L,
        ),
    )
    checkEq(
        mapOf(
            "type" to "fellBack",
            "route" to "GPU",
            "reason" to "npuBusy",
            "waitedMs" to 251.5,
            "job" to 42L,
        ),
        hw,
    )

    val hwNullReason = RoarContract.encodeHardwareEvent(
        HardwareEvent(
            type = HardwareEventType.RETURNED,
            route = Route.NPU,
            reason = null,
            waitedMs = 0.0,
            job = 42L,
        ),
    )
    checkEq("returned", hwNullReason["type"])
    checkEq(null, hwNullReason["reason"])

    val res = RoarContract.encodeTranscribeResult(
        TranscribeResult(
            job = 7L,
            route = Route.NPU,
            fellBack = false,
            fallbackReason = null,
            hardwareWaitMs = 1.2,
            firstOutputMs = 120.5,
            totalMs = 240.0,
            stopped = true,
            text = "hello",
            routeDetail = "NPU+Vulkan",
            language = "en",
            audioMs = 1500L,
            melMs = 10.0,
            encodeMs = 100.0,
            decodeMs = 130.0,
            swapMs = 4.5,
        ),
    )
    checkEq(7L, res["job"])
    checkEq("NPU", res["route"])
    checkEq(false, res["fellBack"])
    checkEq(null, res["fallbackReason"])
    checkEq(1.2, res["hardwareWaitMs"])
    checkEq(120.5, res["firstOutputMs"])
    checkEq(240.0, res["totalMs"])
    checkEq(true, res["stopped"])
    checkEq("hello", res["text"])
    checkEq("NPU+Vulkan", res["routeDetail"])
    checkEq("en", res["language"])
    checkEq(1500L, res["audioMs"])
    checkEq(4.5, res["swapMs"])

    val info = RoarContract.encodeModelInfo(
        ModelInfo(
            id = "whisperSmall",
            name = "Whisper Small",
            family = "whisper",
            license = "MIT",
            memoryBytes = 512_000_000L,
        ),
    )
    checkEq("whisperSmall", info["id"])
    checkEq("Whisper Small", info["name"])
    checkEq("whisper", info["family"])
    checkEq("MIT", info["license"])
    checkEq(512_000_000L, info["memoryBytes"])

    val state = RoarContract.encodeModelState(
        ModelState(
            model = "whisperSmall",
            status = "ready",
            percent = 100,
            problem = null,
            bytes = 1234L,
            size = 1234L,
        ),
    )
    checkEq("ready", state["status"])
    checkEq(100, state["percent"])
}

private fun testOptionAndSamplesParsing() {
    val roarOpts = RoarContract.parseRoarOptions(
        mapOf(
            "route" to "NPU",
            "threads" to 4,
            "lowPriority" to false,
            "npuWaitMs" to 500,
            "strict" to true,
            "skipRoutes" to listOf("gpu", "CPU"),
        ),
    )
    checkEq(Route.NPU, roarOpts.route)
    checkEq(4, roarOpts.threads)
    checkFalse(roarOpts.lowPriority)
    checkEq(500, roarOpts.npuWaitMs)
    checkEq(true, roarOpts.strict)
    checkEq(setOf(Route.GPU, Route.CPU), roarOpts.skipRoutes)

    var threwBadSkipType = false
    try {
        RoarContract.parseRoarOptions(mapOf("skipRoutes" to "GPU"))
    } catch (e: RoarException) {
        threwBadSkipType = e.kind == ErrorKind.INVALID_USE
    }
    checkTrue(threwBadSkipType, "non-list skipRoutes throws INVALID_USE")

    var threwBadSkipEntry = false
    try {
        RoarContract.parseRoarOptions(mapOf("skipRoutes" to listOf(123)))
    } catch (e: RoarException) {
        threwBadSkipEntry = e.kind == ErrorKind.INVALID_USE
    }
    checkTrue(threwBadSkipEntry, "non-string skipRoutes entry throws INVALID_USE")

    var threwUnknownSkip = false
    try {
        RoarContract.parseRoarOptions(mapOf("skipRoutes" to listOf("OPENCL")))
    } catch (e: RoarException) {
        threwUnknownSkip = e.kind == ErrorKind.INVALID_USE
    }
    checkTrue(threwUnknownSkip, "unknown route in skipRoutes throws INVALID_USE")

    val txOpts = RoarContract.parseTranscribeOptions(
        mapOf("job" to 9L, "hints" to "Roar", "language" to "en", "strict" to false),
        defaultJob = { 99L },
    )
    checkEq(9L, txOpts.job)
    checkEq("Roar", txOpts.hints)
    checkEq("en", txOpts.language)
    checkEq(false, txOpts.strict)

    val txDefaults = RoarContract.parseTranscribeOptions(null, defaultJob = { 99L })
    checkEq(99L, txDefaults.job)

    val fromFloat = RoarContract.parseSamples(floatArrayOf(0.5f, -0.5f))
    checkEq(2, fromFloat.size)
    checkEq(0.5f, fromFloat[0])

    val fromDouble = RoarContract.parseSamples(doubleArrayOf(0.25, -0.25))
    checkEq(2, fromDouble.size)
    checkEq(0.25f, fromDouble[0])

    val fromList = RoarContract.parseSamples(listOf(0.1, 0.2))
    checkEq(2, fromList.size)
}

private fun testOrderedDictationExecutorPreservesCallOrderAndMapsErrors() {
    val tracker = PendingResultTracker(postMain = { it() })
    val dictation = OrderedDictationExecutor()
    try {
        val events = java.util.Collections.synchronizedList(ArrayList<String>())
        val startEntered = CountDownLatch(1)
        val releaseStart = CountDownLatch(1)
        val allDone = CountDownLatch(3)

        val startSink = RecordingSink { allDone.countDown() }
        val failSink = RecordingSink { allDone.countDown() }
        val secondStartSink = RecordingSink { allDone.countDown() }

        dictation.execute(tracker.track(startSink)) {
            events.add("start1:begin")
            startEntered.countDown()
            checkTrue(releaseStart.await(5, TimeUnit.SECONDS), "releaseStart")
            events.add("start1:end")
            startSink.success(null)
        }

        checkTrue(startEntered.await(5, TimeUnit.SECONDS), "start1 entered")

        dictation.execute(tracker.track(failSink)) {
            events.add("fail")
            throw RoarException.of(ErrorKind.ENGINE_BUSY, "already running")
        }

        dictation.execute(tracker.track(secondStartSink)) {
            events.add("start2")
            secondStartSink.success(null)
        }

        checkEq(listOf("start1:begin"), events.toList())

        releaseStart.countDown()
        checkTrue(allDone.await(5, TimeUnit.SECONDS), "all ordered ops completed")

        checkEq(listOf("start1:begin", "start1:end", "fail", "start2"), events.toList())
        checkEq(1, failSink.errors.size)
        checkEq(RoarContract.ErrorCodes.ENGINE_BUSY, failSink.errors[0].first)
        checkEq("already running", failSink.errors[0].second)
        checkEq(mapOf("retryable" to true), failSink.errors[0].third)

        dictation.shutdown()
        val afterShutdown = RecordingSink()
        dictation.execute(tracker.track(afterShutdown)) {
            events.add("shouldNotRun")
        }
        checkEq(1, afterShutdown.errors.size)
        checkEq(RoarContract.ErrorCodes.INVALID_USE, afterShutdown.errors[0].first)
    } finally {
        dictation.shutdown()
    }
}

fun main() {
    val tests = listOf(
        "onceResultAnswersExactlyOnceAcrossConcurrentCallers" to ::testOnceResultAnswersExactlyOnceAcrossConcurrentCallers,
        "pendingTrackerAnswersAllPendingOnceOnDetachAndRejectsNewCalls" to ::testPendingTrackerAnswersAllPendingOnceOnDetachAndRejectsNewCalls,
        "permissionAlreadyGrantedReturnsGrantedWithoutActivity" to ::testPermissionAlreadyGrantedReturnsGrantedWithoutActivity,
        "permissionWithoutActivityReturnsNoActivity" to ::testPermissionWithoutActivityReturnsNoActivity,
        "permissionGrantedDeniedAndPermanentlyDenied" to ::testPermissionGrantedDeniedAndPermanentlyDenied,
        "permissionSurvivesActivityRecreationAndCoalescesConcurrentRequests" to ::testPermissionSurvivesActivityRecreationAndCoalescesConcurrentRequests,
        "permanentActivityDetachAnswersPendingWithNoActivity" to ::testPermanentActivityDetachAnswersPendingWithNoActivity,
        "engineDetachAnswersPendingPermissionExactlyOnce" to ::testEngineDetachAnswersPendingPermissionExactlyOnce,
        "customModelParserValidatesFields" to ::testCustomModelParserValidatesFields,
        "contractErrorMappingAndRetryableFlag" to ::testContractErrorMappingAndRetryableFlag,
        "hardwareEventAndResultAndModelInfoEncoding" to ::testHardwareEventAndResultAndModelInfoEncoding,
        "optionAndSamplesParsing" to ::testOptionAndSamplesParsing,
        "orderedDictationExecutorPreservesCallOrderAndMapsErrors" to ::testOrderedDictationExecutorPreservesCallOrderAndMapsErrors,
    )
    for ((name, fn) in tests) {
        fn()
        println("PASS: $name")
    }
    println("Kotlin unit tests: ${tests.size} passed, 0 failed")
}
