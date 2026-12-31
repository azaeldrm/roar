package dev.azaeldrm.roar.flutter

/** Pure-JVM host abstraction over an Android `Activity` for `RECORD_AUDIO` permission prompts. */
internal interface PermissionHost {
    fun shouldShowRationale(): Boolean
    fun requestMicrophonePermission(requestCode: Int)
}

/**
 * Coordinates Android `RECORD_AUDIO` permission requests across Activity lifecycle changes:
 * - Already granted -> immediately returns `"granted"` (even without an Activity).
 * - No attached Activity -> immediately returns `"noActivity"`.
 * - Denied vs permanently denied -> inspects `shouldShowRequestPermissionRationale` after denial.
 * - Interrupted/cancelled dialog (`grantResults.isEmpty()`) -> returns `"denied"`.
 * - Activity recreated for config changes -> preserves in-flight waiters until the new Activity
 *   delivers `onRequestPermissionsResult`.
 * - Permanent Activity detach while pending -> settles all waiters with `"noActivity"`.
 * - Concurrent calls while a dialog is showing -> coalesces waiters onto the single request.
 */
internal class MicrophonePermissionCoordinator(
    private val isAppPermissionGranted: () -> Boolean,
    val requestCode: Int = DEFAULT_REQUEST_CODE,
) {
    private val lock = Any()
    private var host: PermissionHost? = null
    private var awaitingResult: Boolean = false
    private val pending = ArrayList<OnceResult>()

    fun check(): Boolean = isAppPermissionGranted()

    fun attachHost(newHost: PermissionHost) {
        synchronized(lock) {
            host = newHost
        }
    }

    /**
     * Called on `onDetachedFromActivityForConfigChanges`: clears the old Activity reference
     * while keeping pending permission requests alive for the recreated Activity.
     */
    fun detachHostForConfigChanges() {
        synchronized(lock) {
            host = null
        }
    }

    /**
     * Called on `onReattachedToActivityForConfigChanges`: binds the new Activity so the
     * in-flight permission callback can complete against it.
     */
    fun reattachHostForConfigChanges(newHost: PermissionHost) {
        synchronized(lock) {
            host = newHost
        }
    }

    /**
     * Called on permanent `onDetachedFromActivity`: settles any pending permission requests
     * with `"noActivity"` so no Flutter `Result` is left hanging.
     */
    fun detachHostPermanently() {
        val waiters: List<OnceResult> = synchronized(lock) {
            host = null
            if (!awaitingResult && pending.isEmpty()) {
                emptyList()
            } else {
                awaitingResult = false
                val list = pending.toList()
                pending.clear()
                list
            }
        }
        for (waiter in waiters) {
            waiter.success(RoarContract.PermissionStatus.NO_ACTIVITY)
        }
    }

    /**
     * Called on `onDetachedFromEngine`: drops references and fails any pending waiters
     * with `"invalidUse"` if not already settled.
     */
    fun detachEngine() {
        val waiters: List<OnceResult> = synchronized(lock) {
            host = null
            awaitingResult = false
            val list = pending.toList()
            pending.clear()
            list
        }
        for (waiter in waiters) {
            waiter.error(RoarContract.ErrorCodes.INVALID_USE, "Voice input isn't ready yet.")
        }
    }

    fun request(result: OnceResult) {
        if (isAppPermissionGranted()) {
            result.success(RoarContract.PermissionStatus.GRANTED)
            return
        }

        val hostToPrompt: PermissionHost?
        val noActivity: Boolean
        synchronized(lock) {
            if (isAppPermissionGranted()) {
                result.success(RoarContract.PermissionStatus.GRANTED)
                return
            }
            if (awaitingResult) {
                pending.add(result)
                return
            }
            val currentHost = host
            if (currentHost == null) {
                hostToPrompt = null
                noActivity = true
            } else {
                hostToPrompt = currentHost
                noActivity = false
                awaitingResult = true
                pending.add(result)
            }
        }

        if (noActivity) {
            result.success(RoarContract.PermissionStatus.NO_ACTIVITY)
            return
        }

        try {
            hostToPrompt!!.requestMicrophonePermission(requestCode)
        } catch (t: Throwable) {
            val waiters: List<OnceResult> = synchronized(lock) {
                awaitingResult = false
                val list = pending.toList()
                pending.clear()
                list
            }
            for (waiter in waiters) {
                waiter.error(
                    RoarContract.ErrorCodes.PERMISSION,
                    t.message ?: "Failed to request microphone permission",
                )
            }
        }
    }

    fun onRequestPermissionsResult(
        code: Int,
        permissions: Array<out String>,
        grantResults: IntArray,
    ): Boolean {
        if (code != requestCode) return false

        val waiters: List<OnceResult>
        val currentHost: PermissionHost?
        synchronized(lock) {
            if (!awaitingResult && pending.isEmpty()) return false
            awaitingResult = false
            waiters = pending.toList()
            pending.clear()
            currentHost = host
        }

        val outcome = when {
            grantResults.isNotEmpty() && grantResults[0] == PERMISSION_GRANTED ->
                RoarContract.PermissionStatus.GRANTED
            isAppPermissionGranted() ->
                RoarContract.PermissionStatus.GRANTED
            grantResults.isEmpty() ->
                RoarContract.PermissionStatus.DENIED
            currentHost != null && !currentHost.shouldShowRationale() ->
                RoarContract.PermissionStatus.PERMANENTLY_DENIED
            else ->
                RoarContract.PermissionStatus.DENIED
        }

        for (waiter in waiters) {
            waiter.success(outcome)
        }
        return true
    }

    companion object {
        const val DEFAULT_REQUEST_CODE = 0x524F
        const val PERMISSION_GRANTED = 0
    }
}
