package dev.azaeldrm.roar.flutter

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import dev.azaeldrm.roar.Heard
import dev.azaeldrm.roar.LoadResult
import dev.azaeldrm.roar.ModelState
import dev.azaeldrm.roar.Roar
import dev.azaeldrm.roar.RoarException
import io.flutter.embedding.engine.plugins.FlutterPlugin
import io.flutter.embedding.engine.plugins.activity.ActivityAware
import io.flutter.embedding.engine.plugins.activity.ActivityPluginBinding
import io.flutter.plugin.common.EventChannel
import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import io.flutter.plugin.common.MethodChannel.MethodCallHandler
import io.flutter.plugin.common.MethodChannel.Result
import io.flutter.plugin.common.PluginRegistry
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.file.AtomicMoveNotSupportedException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.atomic.AtomicInteger

/**
 * Thin Flutter Android plugin over [dev.azaeldrm.roar.Roar] plus direct-FFI environment helpers.
 *
 * - Blocking operations run off the main thread; every Flutter [Result] and [EventChannel] event
 *   is delivered on the main thread and every [Result] is answered exactly once (including on
 *   engine detach).
 * - Never logs spoken text.
 */
class RoarFlutterPlugin :
    FlutterPlugin,
    MethodCallHandler,
    ActivityAware,
    PluginRegistry.RequestPermissionsResultListener {

    private val mainHandler = Handler(Looper.getMainLooper())
    private val pendingResults = PendingResultTracker(::postToMain)
    private val roarLock = Any()

    private fun postToMain(block: () -> Unit) {
        if (Looper.myLooper() == Looper.getMainLooper()) {
            block()
        } else {
            mainHandler.post(block)
        }
    }

    private var methodChannel: MethodChannel? = null
    private var levelEventChannel: EventChannel? = null
    private var transcriptEventChannel: EventChannel? = null
    private var modelStateEventChannel: EventChannel? = null

    @Volatile private var levelSink: EventChannel.EventSink? = null
    @Volatile private var transcriptSink: EventChannel.EventSink? = null
    @Volatile private var modelStateSink: EventChannel.EventSink? = null
    @Volatile private var attached = false
    @Volatile private var roarInstance: Roar? = null

    private var appContext: Context? = null
    private var executor: ExecutorService? = null
    private var dictationExecutor: OrderedDictationExecutor? = null
    private var activityBinding: ActivityPluginBinding? = null
    private var permissionCoordinator: MicrophonePermissionCoordinator? = null

    override fun onAttachedToEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        val ctx = binding.applicationContext
        appContext = ctx
        attached = true
        pendingResults.reset()

        val threadNum = AtomicInteger(1)
        executor = Executors.newCachedThreadPool { runnable ->
            Thread(runnable, "roar-flutter-${threadNum.getAndIncrement()}").apply {
                isDaemon = true
            }
        }
        dictationExecutor = OrderedDictationExecutor()

        permissionCoordinator = MicrophonePermissionCoordinator(
            isAppPermissionGranted = {
                ctx.checkSelfPermission(Manifest.permission.RECORD_AUDIO) ==
                    PackageManager.PERMISSION_GRANTED
            },
        )

        val messenger = binding.binaryMessenger
        methodChannel = MethodChannel(messenger, RoarContract.METHOD_CHANNEL).also {
            it.setMethodCallHandler(this)
        }
        levelEventChannel = EventChannel(messenger, RoarContract.LEVEL_EVENT_CHANNEL).also {
            it.setStreamHandler(object : EventChannel.StreamHandler {
                override fun onListen(arguments: Any?, events: EventChannel.EventSink) {
                    levelSink = events
                    runCatching { ensureRoar() }
                }

                override fun onCancel(arguments: Any?) {
                    levelSink = null
                }
            })
        }
        transcriptEventChannel = EventChannel(messenger, RoarContract.TRANSCRIPT_EVENT_CHANNEL).also {
            it.setStreamHandler(object : EventChannel.StreamHandler {
                override fun onListen(arguments: Any?, events: EventChannel.EventSink) {
                    transcriptSink = events
                    runCatching { ensureRoar() }
                }

                override fun onCancel(arguments: Any?) {
                    transcriptSink = null
                }
            })
        }
        modelStateEventChannel = EventChannel(messenger, RoarContract.MODEL_STATE_EVENT_CHANNEL).also {
            it.setStreamHandler(object : EventChannel.StreamHandler {
                override fun onListen(arguments: Any?, events: EventChannel.EventSink) {
                    modelStateSink = events
                    runCatching { ensureRoar() }
                }

                override fun onCancel(arguments: Any?) {
                    modelStateSink = null
                }
            })
        }
    }

    override fun onDetachedFromEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        attached = false

        methodChannel?.setMethodCallHandler(null)
        methodChannel = null
        levelEventChannel?.setStreamHandler(null)
        levelEventChannel = null
        transcriptEventChannel?.setStreamHandler(null)
        transcriptEventChannel = null
        modelStateEventChannel?.setStreamHandler(null)
        modelStateEventChannel = null

        levelSink = null
        transcriptSink = null
        modelStateSink = null

        activityBinding?.removeRequestPermissionsResultListener(this)
        activityBinding = null
        permissionCoordinator?.detachEngine()
        permissionCoordinator = null

        pendingResults.detachAll(
            RoarContract.ErrorCodes.NO_CONTEXT,
            "Voice input isn't ready yet.",
        )

        val toClose: Roar? = synchronized(roarLock) {
            val current = roarInstance
            roarInstance = null
            current
        }
        runCatching { toClose?.close() }

        dictationExecutor?.shutdown()
        dictationExecutor = null
        executor?.shutdownNow()
        executor = null
        appContext = null
    }

    override fun onAttachedToActivity(binding: ActivityPluginBinding) {
        activityBinding = binding
        binding.addRequestPermissionsResultListener(this)
        permissionCoordinator?.attachHost(ActivityPermissionHost(binding.activity))
    }

    override fun onDetachedFromActivityForConfigChanges() {
        activityBinding?.removeRequestPermissionsResultListener(this)
        activityBinding = null
        permissionCoordinator?.detachHostForConfigChanges()
    }

    override fun onReattachedToActivityForConfigChanges(binding: ActivityPluginBinding) {
        activityBinding = binding
        binding.addRequestPermissionsResultListener(this)
        permissionCoordinator?.reattachHostForConfigChanges(ActivityPermissionHost(binding.activity))
    }

    override fun onDetachedFromActivity() {
        activityBinding?.removeRequestPermissionsResultListener(this)
        activityBinding = null
        permissionCoordinator?.detachHostPermanently()
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray,
    ): Boolean {
        return permissionCoordinator?.onRequestPermissionsResult(
            requestCode,
            permissions,
            grantResults,
        ) ?: false
    }

    override fun onMethodCall(call: MethodCall, result: Result) {
        val once = pendingResults.track(FlutterResultSink(result))
        if (once.isAnswered) return

        val ctx = appContext
        if (!attached || ctx == null) {
            once.error(RoarContract.ErrorCodes.NO_CONTEXT, "Voice input isn't ready yet.")
            return
        }

        when (call.method) {
            // Direct-FFI environment helpers (preserved from pass 1).
            RoarContract.Methods.PREPARE_HEXAGON_DSP -> runAsync(once) { prepareHexagonDsp(ctx) }
            RoarContract.Methods.GET_VULKAN_CACHE_DIR -> runAsync(once) { getVulkanCacheDir(ctx) }
            RoarContract.Methods.GET_SUPPORTED_ABIS -> once.success(Build.SUPPORTED_ABIS.toList())
            RoarContract.Methods.GET_ENVIRONMENT -> runAsync(once) {
                mapOf(
                    "dspLibDir" to prepareHexagonDsp(ctx),
                    "vulkanCacheDir" to getVulkanCacheDir(ctx),
                    "supportedAbis" to Build.SUPPORTED_ABIS.toList(),
                )
            }

            // Permissions.
            RoarContract.Methods.CHECK_MICROPHONE_PERMISSION -> {
                val coordinator = permissionCoordinator
                if (coordinator == null) {
                    once.error(RoarContract.ErrorCodes.NO_CONTEXT, "Voice input isn't ready yet.")
                } else {
                    once.success(coordinator.check())
                }
            }
            RoarContract.Methods.REQUEST_MICROPHONE_PERMISSION -> {
                val coordinator = permissionCoordinator
                if (coordinator == null) {
                    once.error(RoarContract.ErrorCodes.NO_CONTEXT, "Voice input isn't ready yet.")
                } else {
                    coordinator.request(once)
                }
            }

            // Hardware capabilities & catalog.
            RoarContract.Methods.MODELS -> runAsync(once) { ensureRoar().models }
            RoarContract.Methods.REGISTERED_MODELS -> runAsync(once) { ensureRoar().registeredModels }
            RoarContract.Methods.NPU_SUPPORTED -> runAsync(once) { ensureRoar().npuSupported }
            RoarContract.Methods.GPU_SUPPORTED -> runAsync(once) { ensureRoar().gpuSupported }
            RoarContract.Methods.VULKAN_SUPPORTED -> runAsync(once) { ensureRoar().vulkanSupported }

            // Model state, downloads, mirrors, custom models.
            RoarContract.Methods.MODEL_STATE -> {
                val model = call.argument<String>("model")
                if (model == null) {
                    once.error(RoarContract.ErrorCodes.NO_MODEL, "Model id is required")
                    return
                }
                runAsync(once) { ensureRoar().modelState(model).toMap() }
            }
            RoarContract.Methods.DOWNLOAD_MODEL -> {
                val model = call.argument<String>("model")
                if (model == null) {
                    once.error(RoarContract.ErrorCodes.NO_MODEL, "Model id is required")
                    return
                }
                val mobileData = call.argument<Boolean>("mobileData") == true
                val url = call.argument<String>("url")
                val sha256 = call.argument<String>("sha256")
                runAsync(once) {
                    ensureRoar().downloadModel(model, mobileData, url, sha256)
                    null
                }
            }
            RoarContract.Methods.SET_MOBILE_DATA_DOWNLOADS -> {
                val allow = call.argument<Boolean>("allow") == true
                runAsync(once) {
                    ensureRoar().setMobileDataDownloads(allow)
                    null
                }
            }
            RoarContract.Methods.SET_MODEL_MIRROR -> {
                val id = call.argument<String>("id")
                if (id == null) {
                    once.error(RoarContract.ErrorCodes.BAD_MODEL, "Model id is required")
                    return
                }
                val url = call.argument<String>("url")
                runAsync(once) {
                    ensureRoar().setModelMirror(id, url)
                    null
                }
            }
            RoarContract.Methods.DELETE_MODEL -> {
                val model = call.argument<String>("model")
                if (model == null) {
                    once.error(RoarContract.ErrorCodes.NO_MODEL, "Model id is required")
                    return
                }
                runAsync(once) {
                    ensureRoar().deleteModel(model)
                    null
                }
            }
            RoarContract.Methods.REGISTER_MODEL -> {
                val rawModel = call.argument<Map<*, *>>("model")
                if (rawModel == null) {
                    once.error(RoarContract.ErrorCodes.BAD_MODEL, "Model specification is required")
                    return
                }
                runAsync(once) {
                    val parsed = CustomModelParser.fromMap(rawModel)
                    ensureRoar().registerModel(parsed).toMap()
                }
            }
            RoarContract.Methods.UNREGISTER_MODEL -> {
                val id = call.argument<String>("id")
                if (id == null) {
                    once.error(RoarContract.ErrorCodes.BAD_MODEL, "Model id is required")
                    return
                }
                runAsync(once) {
                    ensureRoar().unregisterModel(id)
                    null
                }
            }

            // Dictation (strictly ordered on one single-thread executor), file transcription, preload, and unload.
            RoarContract.Methods.START -> {
                val model = call.argument<String>("model")
                if (model == null) {
                    once.error(RoarContract.ErrorCodes.NO_MODEL, "Model id is required")
                    return
                }
                val hints = call.argument<String>("hints")
                val live = call.argument<Boolean>("live") == true
                runDictationOrdered(once) {
                    ensureRoar().start(model, hints, live)
                    once.success(null)
                }
            }
            RoarContract.Methods.STOP -> {
                val hints = call.argument<String>("hints")
                runDictationOrdered(once) {
                    val roar = ensureRoar()
                    roar.stop(hints, object : Roar.Callback {
                        override fun onResult(heard: Heard?) {
                            once.success(heard?.toMap())
                        }

                        override fun onError(error: RoarException) {
                            once.error(error.code, error.message ?: "Transcription failed")
                        }
                    })
                }
            }
            RoarContract.Methods.CANCEL -> {
                runDictationOrdered(once) {
                    roarInstance?.cancel()
                    once.success(null)
                }
            }
            RoarContract.Methods.TRANSCRIBE_FILE -> {
                val model = call.argument<String>("model")
                val path = call.argument<String>("path")
                if (model == null) {
                    once.error(RoarContract.ErrorCodes.NO_MODEL, "Model id is required")
                    return
                }
                if (path == null) {
                    once.error(RoarContract.ErrorCodes.FILE, "Audio file path is required")
                    return
                }
                val hints = call.argument<String>("hints")
                runCallbackAsync(once) {
                    val roar = ensureRoar()
                    roar.transcribeFile(model, path, hints, object : Roar.Callback {
                        override fun onResult(heard: Heard?) {
                            once.success(heard?.toMap())
                        }

                        override fun onError(error: RoarException) {
                            once.error(error.code, error.message ?: "Transcription failed")
                        }
                    })
                }
            }
            RoarContract.Methods.LOAD -> {
                val model = call.argument<String>("model")
                if (model == null) {
                    once.error(RoarContract.ErrorCodes.NO_MODEL, "Model id is required")
                    return
                }
                runCallbackAsync(once) {
                    val roar = ensureRoar()
                    roar.load(model, object : Roar.LoadCallback {
                        override fun onLoaded(result: LoadResult?) {
                            once.success(result?.toMap())
                        }

                        override fun onError(error: RoarException) {
                            once.error(error.code, error.message ?: "Load failed")
                        }
                    })
                }
            }
            RoarContract.Methods.UNLOAD -> {
                runCallbackAsync(once) {
                    val roar = ensureRoar()
                    roar.unload(object : Roar.UnloadCallback {
                        override fun onUnloaded(unloaded: Boolean) {
                            once.success(unloaded)
                        }
                    })
                }
            }

            else -> once.notImplemented()
        }
    }

    private fun ensureRoar(): Roar {
        roarInstance?.let { return it }
        synchronized(roarLock) {
            roarInstance?.let { return it }
            val ctx = appContext
            if (!attached || ctx == null) {
                throw RoarException(RoarContract.ErrorCodes.NO_CONTEXT, "Voice input isn't ready yet.")
            }
            return Roar(
                context = ctx,
                listener = object : Roar.Listener {
                    override fun onLevel(level: Float, ms: Long) {
                        val payload = mapOf(
                            "level" to level.toDouble(),
                            "ms" to ms,
                        )
                        mainHandler.post {
                            if (attached) {
                                runCatching { levelSink?.success(payload) }
                            }
                        }
                    }

                    override fun onTranscript(committed: String, partial: String) {
                        if (transcriptSink == null) return
                        val payload = mapOf(
                            "committed" to committed,
                            "partial" to partial,
                        )
                        mainHandler.post {
                            if (attached) {
                                runCatching { transcriptSink?.success(payload) }
                            }
                        }
                    }

                    override fun onModelChange(state: ModelState) {
                        val payload = state.toMap()
                        mainHandler.post {
                            if (attached) {
                                runCatching { modelStateSink?.success(payload) }
                            }
                        }
                    }
                },
            ).also { roarInstance = it }
        }
    }

    private fun runDictationOrdered(once: OnceResult, work: () -> Unit) {
        val exec = dictationExecutor
        if (!attached || exec == null || exec.isClosed) {
            once.error(RoarContract.ErrorCodes.NO_CONTEXT, "Voice input isn't ready yet.")
            return
        }
        exec.execute(once, work)
    }

    private fun <T> runAsync(once: OnceResult, work: () -> T) {
        val exec = executor
        if (!attached || exec == null || exec.isShutdown) {
            once.error(RoarContract.ErrorCodes.NO_CONTEXT, "Voice input isn't ready yet.")
            return
        }
        try {
            exec.execute {
                try {
                    val value = work()
                    once.success(value)
                } catch (e: RoarException) {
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

    private fun runCallbackAsync(once: OnceResult, work: () -> Unit) {
        val exec = executor
        if (!attached || exec == null || exec.isShutdown) {
            once.error(RoarContract.ErrorCodes.NO_CONTEXT, "Voice input isn't ready yet.")
            return
        }
        try {
            exec.execute {
                try {
                    work()
                } catch (e: RoarException) {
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

    private class FlutterResultSink(private val delegate: Result) : ResultSink {
        override fun success(value: Any?) = delegate.success(value)
        override fun error(code: String, message: String?, details: Any?) =
            delegate.error(code, message, details)
        override fun notImplemented() = delegate.notImplemented()
    }

    private class ActivityPermissionHost(private val activity: Activity) : PermissionHost {
        override fun shouldShowRationale(): Boolean =
            activity.shouldShowRequestPermissionRationale(Manifest.permission.RECORD_AUDIO)

        override fun requestMicrophonePermission(requestCode: Int) {
            activity.requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), requestCode)
        }
    }

    companion object {
        private const val DSP_ASSET_DIR = "dsp"
        private val DSP_SKEL_NAMES = listOf(
            "libroar_dsp_skel_v73.so",
            "libroar_dsp_skel_v75.so",
            "libroar_dsp_skel_v79.so",
        )
        private const val STAMP_NAME = ".roar-dsp-stamp"
        private val extractLock = Any()

        internal fun ModelState.toMap(): Map<String, Any?> = mapOf(
            "model" to model,
            "status" to status,
            "percent" to percent,
            "problem" to problem,
            "bytes" to bytes,
            "size" to size,
        )

        internal fun Heard.toMap(): Map<String, Any?> = mapOf(
            "text" to text,
            "model" to model,
            "audioMs" to audioMs,
            "ms" to ms,
            "waitMs" to waitMs,
            "fellBack" to fellBack,
            "processor" to processor,
            "loadMs" to loadMs,
            "route" to route,
            "fallbackReason" to fallbackReason,
        )

        internal fun LoadResult.toMap(): Map<String, Any?> = mapOf(
            "model" to model,
            "loadMs" to loadMs,
            "warmUpMs" to warmUpMs,
            "alreadyLoaded" to alreadyLoaded,
            "processor" to processor,
            "route" to route,
            "fellBack" to fellBack,
            "fallbackReason" to fallbackReason,
        )

        internal fun getVulkanCacheDir(context: Context): String {
            val dir = File(context.cacheDir, "roar-vulkan-cache")
            if (!dir.exists()) {
                dir.mkdirs()
            }
            return dir.absolutePath
        }

        internal fun prepareHexagonDsp(context: Context): String? = synchronized(extractLock) {
            val assets = context.assets
            val dspEntries = runCatching { assets.list(DSP_ASSET_DIR) }.getOrNull()?.toSet()
                ?: return@synchronized null
            val presentSkels = DSP_SKEL_NAMES.filter { it in dspEntries }
            if (presentSkels.isEmpty()) {
                return@synchronized null
            }

            val expectedShas = presentSkels.associateWith { skelName ->
                runCatching {
                    assets.open("$DSP_ASSET_DIR/$skelName.sha256").bufferedReader(Charsets.UTF_8).use { reader ->
                        reader.readText().trim().split(Regex("\\s+")).firstOrNull()?.lowercase(Locale.ROOT)
                    }
                }.getOrNull()?.takeIf { isValidSha256(it) }
            }

            val versionTag = appVersionTag(context)
            val stampMaterial = presentSkels.joinToString("\n") { name ->
                "$name=${expectedShas[name] ?: "unhashed"}"
            }
            val expectedStamp = "$stampMaterial\nversion=$versionTag"
            val versionSegment = runCatching {
                val md = MessageDigest.getInstance("SHA-256")
                toHex(md.digest(expectedStamp.toByteArray(Charsets.UTF_8))).take(16)
            }.getOrDefault(versionTag).replace(Regex("[^A-Za-z0-9._-]"), "_")

            val rootDir = File(context.noBackupFilesDir, "roar-dsp")
            val targetDir = File(rootDir, "$versionTag-$versionSegment")
            if (!targetDir.exists() && !targetDir.mkdirs() && !targetDir.isDirectory) {
                return@synchronized null
            }

            targetDir.listFiles { _, name -> name.endsWith(".tmp") }?.forEach { runCatching { it.delete() } }

            val stamp = File(targetDir, STAMP_NAME)
            val allValid = stamp.isFile &&
                runCatching { stamp.readText(Charsets.UTF_8).trim() }.getOrNull() == expectedStamp &&
                presentSkels.all { skelName ->
                    val dest = File(targetDir, skelName)
                    val expectedSha = expectedShas[skelName]
                    dest.isFile && (expectedSha == null || sha256File(dest) == expectedSha)
                }
            if (allValid) {
                return@synchronized targetDir.absolutePath
            }

            for (skelName in presentSkels) {
                val dest = File(targetDir, skelName)
                val expectedSha = expectedShas[skelName]
                val tmp = File(targetDir, "$skelName.${System.nanoTime()}.tmp")
                val actualSha = try {
                    assets.open("$DSP_ASSET_DIR/$skelName").use { src ->
                        val md = MessageDigest.getInstance("SHA-256")
                        FileOutputStream(tmp).use { out ->
                            val buf = ByteArray(65536)
                            while (true) {
                                val n = src.read(buf)
                                if (n <= 0) break
                                md.update(buf, 0, n)
                                out.write(buf, 0, n)
                            }
                            out.flush()
                            runCatching { out.fd.sync() }
                        }
                        toHex(md.digest())
                    }
                } catch (_: Throwable) {
                    runCatching { tmp.delete() }
                    return@synchronized null
                }

                if (expectedSha != null && actualSha != expectedSha) {
                    runCatching { tmp.delete() }
                    return@synchronized null
                }

                runCatching { tmp.setReadable(true, true) }
                if (!atomicReplace(tmp, dest)) {
                    runCatching { tmp.delete() }
                    return@synchronized null
                }
            }

            val stampTmp = File(targetDir, "$STAMP_NAME.${System.nanoTime()}.tmp")
            val stampOk = try {
                FileOutputStream(stampTmp).use { out ->
                    out.write(expectedStamp.toByteArray(Charsets.UTF_8))
                    out.flush()
                    runCatching { out.fd.sync() }
                }
                atomicReplace(stampTmp, stamp)
            } catch (_: Throwable) {
                false
            } finally {
                if (stampTmp.exists()) runCatching { stampTmp.delete() }
            }
            if (!stampOk) {
                return@synchronized null
            }

            rootDir.listFiles()?.forEach { child ->
                if (child.isDirectory && child.name != targetDir.name) {
                    runCatching { child.deleteRecursively() }
                }
            }

            targetDir.absolutePath
        }

        private fun appVersionTag(context: Context): String {
            return runCatching {
                val pm = context.packageManager
                val info = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                    pm.getPackageInfo(context.packageName, PackageManager.PackageInfoFlags.of(0))
                } else {
                    @Suppress("DEPRECATION")
                    pm.getPackageInfo(context.packageName, 0)
                }
                val code = info.longVersionCode
                val name = (info.versionName ?: "0").replace(Regex("[^A-Za-z0-9._-]"), "_")
                "${name}_$code"
            }.getOrDefault("v0")
        }

        private fun isValidSha256(hex: String): Boolean =
            hex.length == 64 && hex.all { it in '0'..'9' || it in 'a'..'f' }

        private fun sha256File(file: File): String? = runCatching {
            val md = MessageDigest.getInstance("SHA-256")
            FileInputStream(file).use { input ->
                val buf = ByteArray(65536)
                while (true) {
                    val n = input.read(buf)
                    if (n <= 0) break
                    md.update(buf, 0, n)
                }
            }
            toHex(md.digest())
        }.getOrNull()

        private fun toHex(bytes: ByteArray): String =
            bytes.joinToString("") { String.format(Locale.ROOT, "%02x", it) }

        private fun atomicReplace(from: File, to: File): Boolean = try {
            Files.move(
                from.toPath(),
                to.toPath(),
                StandardCopyOption.REPLACE_EXISTING,
                StandardCopyOption.ATOMIC_MOVE,
            )
            true
        } catch (_: AtomicMoveNotSupportedException) {
            runCatching {
                Files.move(from.toPath(), to.toPath(), StandardCopyOption.REPLACE_EXISTING)
                true
            }.getOrDefault(false)
        } catch (_: Throwable) {
            false
        }
    }
}
