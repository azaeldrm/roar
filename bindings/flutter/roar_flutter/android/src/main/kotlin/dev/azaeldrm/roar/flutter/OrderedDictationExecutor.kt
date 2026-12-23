package dev.azaeldrm.roar.flutter

import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException

/**
 * Single-thread FIFO executor dedicated to dictation lifecycle commands
 * (`start`, `stop`, `cancel`) so a `cancel` or `stop` can never overtake a
 * `start` dispatched just before it.
 */
internal class OrderedDictationExecutor(
    private val executor: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "roar-flutter-dictation").apply { isDaemon = true }
    },
) {
    @Volatile private var closed = false

    val isClosed: Boolean get() = closed || executor.isShutdown

    fun execute(once: OnceResult, block: () -> Unit) {
        if (isClosed) {
            once.error(RoarContract.ErrorCodes.NO_CONTEXT, "Voice input isn't ready yet.")
            return
        }
        try {
            executor.execute {
                try {
                    block()
                } catch (e: dev.azaeldrm.roar.RoarException) {
                    once.error(e.code, e.message ?: "Operation failed")
                } catch (t: Throwable) {
                    once.error(
                        RoarContract.ErrorCodes.FAILED,
                        t.message ?: t.javaClass.simpleName,
                    )
                }
            }
        } catch (_: RejectedExecutionException) {
            once.error(RoarContract.ErrorCodes.NO_CONTEXT, "Voice input isn't ready yet.")
        }
    }

    fun shutdown() {
        closed = true
        executor.shutdownNow()
    }
}
