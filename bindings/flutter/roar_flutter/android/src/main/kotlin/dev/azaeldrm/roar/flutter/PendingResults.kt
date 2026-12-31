package dev.azaeldrm.roar.flutter

import java.util.concurrent.atomic.AtomicBoolean

/** Minimal sink abstraction matching Flutter's `MethodChannel.Result` for pure-JVM testing. */
internal interface ResultSink {
    fun success(value: Any?)
    fun error(code: String, message: String?, details: Any?)
    fun notImplemented()
}

/**
 * Guarantees a Flutter `MethodChannel.Result` is answered AT MOST ONCE and always
 * on the main thread via [postMain], even when callbacks race with plugin detach.
 */
internal class OnceResult(
    private val sink: ResultSink,
    private val postMain: (() -> Unit) -> Unit,
    private val onSettled: (OnceResult) -> Unit = {},
) {
    private val answered = AtomicBoolean(false)

    val isAnswered: Boolean get() = answered.get()

    fun success(value: Any?): Boolean {
        if (!answered.compareAndSet(false, true)) return false
        onSettled(this)
        postMain { sink.success(value) }
        return true
    }

    fun error(code: String, message: String?, details: Any? = null): Boolean {
        if (!answered.compareAndSet(false, true)) return false
        onSettled(this)
        postMain { sink.error(code, message, details) }
        return true
    }

    fun notImplemented(): Boolean {
        if (!answered.compareAndSet(false, true)) return false
        onSettled(this)
        postMain { sink.notImplemented() }
        return true
    }
}

/**
 * Tracks all in-flight [OnceResult] handles so [detachAll] answers every pending
 * method call exactly once when the plugin detaches from the Flutter engine.
 */
internal class PendingResultTracker(
    private val postMain: (() -> Unit) -> Unit,
) {
    private val lock = Any()
    private val pending = LinkedHashSet<OnceResult>()
    @Volatile private var detached = false

    val pendingCount: Int
        get() = synchronized(lock) { pending.size }

    fun reset() {
        synchronized(lock) {
            detached = false
        }
    }

    fun track(sink: ResultSink): OnceResult {
        lateinit var handle: OnceResult
        handle = OnceResult(sink, postMain) { settled ->
            synchronized(lock) { pending.remove(settled) }
        }
        val alreadyDetached = synchronized(lock) {
            if (detached) {
                true
            } else {
                pending.add(handle)
                false
            }
        }
        if (alreadyDetached) {
            handle.error(RoarContract.ErrorCodes.INVALID_USE, "Voice input isn't ready yet.")
        }
        return handle
    }

    fun detachAll(
        code: String = RoarContract.ErrorCodes.INVALID_USE,
        message: String = "Voice input isn't ready yet.",
    ) {
        val snapshot: List<OnceResult> = synchronized(lock) {
            detached = true
            val list = pending.toList()
            pending.clear()
            list
        }
        for (handle in snapshot) {
            handle.error(code, message)
        }
    }
}
