package dev.azaeldrm.roar.flutter

import dev.azaeldrm.roar.RoarException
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

private class RecordingSink : ResultSink {
    val successValues = ArrayList<Any?>()
    val errors = ArrayList<Triple<String, String?, Any?>>()
    var notImplementedCount = 0

    val totalReplies: Int
        get() = successValues.size + errors.size + notImplementedCount

    override fun success(value: Any?) {
        synchronized(this) { successValues.add(value) }
    }

    override fun error(code: String, message: String?, details: Any?) {
        synchronized(this) { errors.add(Triple(code, message, details)) }
    }

    override fun notImplemented() {
        synchronized(this) { notImplementedCount++ }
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
                    once.error("failed", "err-$idx")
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
    checkEq(RoarContract.ErrorCodes.NO_CONTEXT, s2.errors[0].first)

    checkFalse(r2.success("late"))
    checkEq(1, s2.totalReplies)

    val r3 = tracker.track(s3)
    checkTrue(r3.isAnswered)
    checkEq(1, s3.errors.size)
    checkEq(RoarContract.ErrorCodes.NO_CONTEXT, s3.errors[0].first)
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

    // First denial: rationale == true -> denied.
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

    // Second denial: rationale == false -> permanentlyDenied.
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

    // Cancelled / empty grantResults -> denied (not permanentlyDenied).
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

    // Grant -> granted.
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

    // Activity recreated for config changes: pending requests stay alive.
    coordinator.detachHostForConfigChanges()
    checkEq(0, sink1.totalReplies)
    checkEq(0, sink2.totalReplies)

    coordinator.reattachHostForConfigChanges(newHost)
    checkEq(0, sink1.totalReplies)

    // Unrelated request code ignored.
    checkFalse(
        coordinator.onRequestPermissionsResult(
            coordinator.requestCode + 1,
            arrayOf("other"),
            intArrayOf(-1),
        ),
    )
    checkEq(0, sink1.totalReplies)

    // Result arrives on recreated Activity (rationale == false -> permanentlyDenied).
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
    checkEq(RoarContract.ErrorCodes.NO_CONTEXT, sink.errors[0].first)
}

private fun testCustomModelParserValidatesFields() {
    val local = CustomModelParser.fromMap(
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

    val remote = CustomModelParser.fromMap(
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
        CustomModelParser.fromMap(mapOf("family" to "whisper"))
    } catch (e: RoarException) {
        threwMissingId = e.code == RoarContract.ErrorCodes.BAD_MODEL
    }
    checkTrue(threwMissingId, "missing id throws badModel")

    var threwBadSize = false
    try {
        CustomModelParser.fromMap(
            mapOf("id" to "bad-size", "family" to "whisper", "size" to -5),
        )
    } catch (e: RoarException) {
        threwBadSize = e.code == RoarContract.ErrorCodes.BAD_MODEL
    }
    checkTrue(threwBadSize, "non-positive size throws badModel")
}

private fun testOrderedDictationExecutorPreservesCallOrderWithoutBlockingCancel() {
    val tracker = PendingResultTracker(postMain = { it() })
    val dictation = OrderedDictationExecutor()
    try {
        val events = java.util.Collections.synchronizedList(ArrayList<String>())
        val startEntered = CountDownLatch(1)
        val releaseStart = CountDownLatch(1)
        val allDone = CountDownLatch(4)

        val startSink = RecordingSink()
        val cancelSink = RecordingSink()
        val stopSink = RecordingSink()
        val secondStartSink = RecordingSink()

        // 1. Slow start() blocks on releaseStart.
        dictation.execute(tracker.track(startSink)) {
            events.add("start1:begin")
            startEntered.countDown()
            checkTrue(releaseStart.await(5, TimeUnit.SECONDS), "releaseStart")
            events.add("start1:end")
            startSink.success(null)
            allDone.countDown()
        }

        checkTrue(startEntered.await(5, TimeUnit.SECONDS), "start1 entered")

        // 2. cancel() queued immediately after start1 must NOT overtake start1.
        dictation.execute(tracker.track(cancelSink)) {
            events.add("cancel1")
            cancelSink.success(null)
            allDone.countDown()
        }

        // 3. stop() only registers an async callback and returns immediately without blocking later ops.
        val pendingCallback = AtomicInteger(0)
        dictation.execute(tracker.track(stopSink)) {
            events.add("stop1:queued")
            pendingCallback.incrementAndGet()
            // Do not settle stopSink here (simulating Roar.stop queuing onto StopQueue).
            allDone.countDown()
        }

        // 4. Subsequent command runs right after stop1:queued even while stop1's callback is still pending.
        dictation.execute(tracker.track(secondStartSink)) {
            events.add("start2")
            secondStartSink.success(null)
            allDone.countDown()
        }

        // While start1 is still blocked, nothing after it has run.
        checkEq(listOf("start1:begin"), events.toList())

        releaseStart.countDown()
        checkTrue(allDone.await(5, TimeUnit.SECONDS), "all ordered ops completed")
        checkEq(
            listOf("start1:begin", "start1:end", "cancel1", "stop1:queued", "start2"),
            events.toList(),
        )
        checkEq(1, pendingCallback.get())

        // Shutting down rejects subsequent commands with noContext.
        dictation.shutdown()
        val afterShutdown = RecordingSink()
        dictation.execute(tracker.track(afterShutdown)) {
            events.add("shouldNotRun")
        }
        checkEq(1, afterShutdown.errors.size)
        checkEq(RoarContract.ErrorCodes.NO_CONTEXT, afterShutdown.errors[0].first)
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
        "orderedDictationExecutorPreservesCallOrderWithoutBlockingCancel" to ::testOrderedDictationExecutorPreservesCallOrderWithoutBlockingCancel,
    )
    for ((name, fn) in tests) {
        fn()
        println("PASS: $name")
    }
    println("Kotlin unit tests: ${tests.size} passed, 0 failed")
}
