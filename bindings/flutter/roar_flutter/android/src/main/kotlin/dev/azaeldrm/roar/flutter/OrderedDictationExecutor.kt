package dev.azaeldrm.roar.flutter

import dev.azaeldrm.roar.ModelStoreException
import dev.azaeldrm.roar.RoarException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException

/**
 * Single-thread FIFO executor dedicated to dictation lifecycle commands
 * (`start`, `stop`) so a `stop` can never overtake a `start` dispatched just
 * before it.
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
            once.error(RoarContract.ErrorCodes.INVALID_USE, "Voice input isn't ready yet.")
            return
        }
        try {
            executor.execute {
                try {
                    block()
                } catch (e: RoarException) {
                    val payload = RoarContract.mapError(e)
                    once.error(payload.code, payload.message, payload.details)
                } catch (e: ModelStoreException) {
                    val payload = RoarContract.mapModelStoreError(e)
                    once.error(payload.code, payload.message, payload.details)
                } catch (t: Throwable) {
                    once.error(
                        RoarContract.ErrorCodes.INTERNAL,
                        t.message ?: t.javaClass.simpleName,
                    )
                }
            }
        } catch (_: RejectedExecutionException) {
            once.error(RoarContract.ErrorCodes.INVALID_USE, "Voice input isn't ready yet.")
        }
    }

    fun shutdown() {
        closed = true
        executor.shutdownNow()
    }
}
