package dev.azaeldrm.roar.flutter

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.os.Handler
import android.os.Looper
import dev.azaeldrm.roar.ErrorKind
import dev.azaeldrm.roar.HardwareEvent
import dev.azaeldrm.roar.HardwareListener
import dev.azaeldrm.roar.ModelStoreException
import dev.azaeldrm.roar.Roar
import dev.azaeldrm.roar.RoarException
import dev.azaeldrm.roar.RoarModelStore
import dev.azaeldrm.roar.RoarOptions
import dev.azaeldrm.roar.RoarRecorder
import dev.azaeldrm.roar.RoarWav
import dev.azaeldrm.roar.TranscribeListener
import dev.azaeldrm.roar.TranscribeOptions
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
import java.util.concurrent.atomic.AtomicLong

/**
 * Flutter Android plugin wrapping the Draft 7 [Roar] engine contract plus
 * [RoarModelStore], [RoarRecorder], [RoarWav], and direct-FFI environment helpers.
 *
 * - Blocking operations (`Roar.load`, `roar.transcribe`, `recorder.stop`,
 *   `Roar.verifyModel`, `modelStore.modelFile`) always run off the main thread.
 * - Every Flutter [Result] and [EventChannel] event is delivered on the main thread
 *   and every [Result] is answered exactly once (including on engine detach).
 * - Never logs spoken text.
 */
class RoarFlutterPlugin :
    FlutterPlugin,
    MethodCallHandler,
    ActivityAware,
    PluginRegistry.RequestPermissionsResultListener {

    private val mainHandler = Handler(Looper.getMainLooper())
    private val pendingResults = PendingResultTracker(::postToMain)
    private val stateLock = Any()
    private val dictationGen = AtomicLong(0L)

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
    private var hardwareEventChannel: EventChannel? = null

    @Volatile private var levelSink: EventChannel.EventSink? = null
    @Volatile private var transcriptSink: EventChannel.EventSink? = null
    @Volatile private var modelStateSink: EventChannel.EventSink? = null
    @Volatile private var hardwareEventSink: EventChannel.EventSink? = null
    @Volatile private var attached = false

    @Volatile private var modelStore: RoarModelStore? = null
    @Volatile private var loadedRoar: Roar? = null
    @Volatile private var activeRecorder: RoarRecorder? = null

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
                    runCatching { ensureModelStore() }
                }

                override fun onCancel(arguments: Any?) {
                    modelStateSink = null
                }
            })
        }
        hardwareEventChannel = EventChannel(messenger, RoarContract.HARDWARE_EVENT_CHANNEL).also {
            it.setStreamHandler(object : EventChannel.StreamHandler {
                override fun onListen(arguments: Any?, events: EventChannel.EventSink) {
                    hardwareEventSink = events
                }

                override fun onCancel(arguments: Any?) {
                    hardwareEventSink = null
                }
            })
        }
    }

    override fun onDetachedFromEngine(binding: FlutterPlugin.FlutterPluginBinding) {
        attached = false
        dictationGen.incrementAndGet()

        methodChannel?.setMethodCallHandler(null)
        methodChannel = null
        levelEventChannel?.setStreamHandler(null)
        levelEventChannel = null
        transcriptEventChannel?.setStreamHandler(null)
        transcriptEventChannel = null
        modelStateEventChannel?.setStreamHandler(null)
        modelStateEventChannel = null
        hardwareEventChannel?.setStreamHandler(null)
        hardwareEventChannel = null

        levelSink = null
        transcriptSink = null
        modelStateSink = null
        hardwareEventSink = null

        activityBinding?.removeRequestPermissionsResultListener(this)
        activityBinding = null
        permissionCoordinator?.detachEngine()
        permissionCoordinator = null

        pendingResults.detachAll(
            RoarContract.ErrorCodes.INVALID_USE,
            "Voice input isn't ready yet.",
        )

        val recorderToClose: RoarRecorder?
        val roarToClose: Roar?
        val storeToClose: RoarModelStore?
        synchronized(stateLock) {
            recorderToClose = activeRecorder
            activeRecorder = null
            roarToClose = loadedRoar
            loadedRoar = null
            storeToClose = modelStore
            modelStore = null
        }
        // Cancel immediately without blocking the Android main thread on joins/closes.
        runCatching { roarToClose?.cancel(Roar.CURRENT_JOB) }
        runCatching { roarToClose?.hardwareListener = null }
        if (recorderToClose != null || roarToClose != null || storeToClose != null) {
            Thread({
                runCatching { recorderToClose?.close() }
                runCatching { roarToClose?.close() }
                runCatching { storeToClose?.close() }
            }, "roar-flutter-teardown").apply {
                isDaemon = true
                start()
            }
        }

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
            once.error(RoarContract.ErrorCodes.INVALID_USE, "Voice input isn't ready yet.")
            return
        }

        when (call.method) {
            // Direct-FFI environment helpers.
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

            // Draft 7 core engine contract.
            RoarContract.Methods.IS_SUPPORTED -> runAsync(once) {
                val route = RoarContract.parseRoute(call.argument<String>("route"))
                Roar.isSupported(ctx, route)
            }
            RoarContract.Methods.VERIFY_MODEL -> {
                val path = call.argument<String>("path")
                if (path == null) {
                    once.error(RoarContract.ErrorCodes.INVALID_USE, "Model file path is required")
                    return
                }
                runAsync(once) {
                    Roar.verifyModel(File(path))
                    null
                }
            }
            RoarContract.Methods.LOAD -> {
                val modelId = call.argument<String>("model")
                val path = call.argument<String>("path")
                val rawOptions = call.argument<Map<*, *>>("options")
                if (modelId == null && path == null) {
                    once.error(
                        RoarContract.ErrorCodes.INVALID_USE,
                        "Either model id or path is required",
                    )
                    return
                }
                runAsync(once) {
                    val options = RoarContract.parseRoarOptions(rawOptions)
                    val roar = if (path != null) {
                        loadFromFile(ctx, File(path), options)
                    } else {
                        ensureModelLoaded(ctx, modelId!!, options, forceReload = false)
                    }
                    RoarContract.encodeModelInfo(roar.model)
                }
            }
            RoarContract.Methods.UNLOAD -> runAsync(once) {
                closeLoadedRoar()
            }
            RoarContract.Methods.TRANSCRIBE -> {
                val rawSamples = call.argument<Any>("samples")
                val rawOptions = call.argument<Map<*, *>>("options")
                runAsync(once) {
                    val roar = synchronized(stateLock) { loadedRoar }
                        ?: throw RoarException.of(ErrorKind.INVALID_USE, "No speech model is loaded")
                    val samples = RoarContract.parseSamples(rawSamples)
                    val options = RoarContract.parseTranscribeOptions(rawOptions)
                    val listener = if (transcriptSink != null) {
                        TranscribeListener { committed, partial ->
                            emitTranscript(committed, partial)
                            attached
                        }
                    } else {
                        null
                    }
                    RoarContract.encodeTranscribeResult(
                        roar.transcribe(samples, options, listener),
                    )
                }
            }
            RoarContract.Methods.CANCEL -> {
                val job = when (val raw = call.argument<Any>("job")) {
                    null -> Roar.CURRENT_JOB
                    is Number -> raw.toLong()
                    else -> {
                        once.error(RoarContract.ErrorCodes.INVALID_USE, "job must be a number")
                        return
                    }
                }
                runAsync(once) {
                    val recorderToCancel: RoarRecorder?
                    val roar: Roar?
                    if (job == Roar.CURRENT_JOB) {
                        dictationGen.incrementAndGet()
                        synchronized(stateLock) {
                            recorderToCancel = activeRecorder
                            activeRecorder = null
                            roar = loadedRoar
                        }
                        runCatching { recorderToCancel?.close() }
                        roar?.cancel(Roar.CURRENT_JOB)
                    } else {
                        roar = synchronized(stateLock) { loadedRoar }
                        roar?.cancel(job)
                    }
                    null
                }
            }
            RoarContract.Methods.YIELD_HARDWARE -> {
                val timeoutMs = when (val raw = call.argument<Any>("timeoutMs")) {
                    null -> 1000
                    is Number -> raw.toInt()
                    else -> {
                        once.error(RoarContract.ErrorCodes.INVALID_USE, "timeoutMs must be a number")
                        return
                    }
                }
                runAsync(once) {
                    val roar = synchronized(stateLock) { loadedRoar }
                    roar?.yieldHardware(timeoutMs) ?: true
                }
            }
            RoarContract.Methods.RESUME_HARDWARE -> {
                val roar = synchronized(stateLock) { loadedRoar }
                roar?.resumeHardware()
                once.success(null)
            }
            RoarContract.Methods.IS_HARDWARE_YIELDED -> {
                val roar = synchronized(stateLock) { loadedRoar }
                once.success(roar?.isHardwareYielded ?: false)
            }
            RoarContract.Methods.CURRENT_ROUTE -> {
                val roar = synchronized(stateLock) { loadedRoar }
                once.success(roar?.let { RoarContract.encodeRoute(it.route) })
            }
            RoarContract.Methods.MODEL_INFO -> {
                val roar = synchronized(stateLock) { loadedRoar }
                once.success(roar?.let { RoarContract.encodeModelInfo(it.model) })
            }

            // Permissions.
            RoarContract.Methods.CHECK_MICROPHONE_PERMISSION -> {
                val coordinator = permissionCoordinator
                if (coordinator == null) {
                    once.error(RoarContract.ErrorCodes.INVALID_USE, "Voice input isn't ready yet.")
                } else {
                    once.success(coordinator.check())
                }
            }
            RoarContract.Methods.REQUEST_MICROPHONE_PERMISSION -> {
                val coordinator = permissionCoordinator
                if (coordinator == null) {
                    once.error(RoarContract.ErrorCodes.INVALID_USE, "Voice input isn't ready yet.")
                } else {
                    coordinator.request(once)
                }
            }

            // Model store & catalog.
            RoarContract.Methods.MODELS -> runAsync(once) { ensureModelStore().models }
            RoarContract.Methods.REGISTERED_MODELS -> runAsync(once) {
                ensureModelStore().registeredModels
            }
            RoarContract.Methods.MODEL_STATE -> {
                val model = call.argument<String>("model")
                if (model == null) {
                    once.error(RoarContract.ErrorCodes.NO_MODEL, "Model id is required")
                    return
                }
                runAsync(once) {
                    RoarContract.encodeModelState(ensureModelStore().modelState(model))
                }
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
                    ensureModelStore().downloadModel(model, mobileData, url, sha256)
                    null
                }
            }
            RoarContract.Methods.SET_MOBILE_DATA_DOWNLOADS -> {
                val allow = call.argument<Boolean>("allow") == true
                runAsync(once) {
                    ensureModelStore().setMobileDataDownloads(allow)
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
                    ensureModelStore().setModelMirror(id, url)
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
                    closeLoadedRoarIfMatching(model)
                    ensureModelStore().deleteModel(model)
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
                    RoarContract.encodeModelState(ensureModelStore().registerModel(parsed))
                }
            }
            RoarContract.Methods.UNREGISTER_MODEL -> {
                val id = call.argument<String>("id")
                if (id == null) {
                    once.error(RoarContract.ErrorCodes.BAD_MODEL, "Model id is required")
                    return
                }
                runAsync(once) {
                    closeLoadedRoarIfMatching(id)
                    ensureModelStore().unregisterModel(id)
                    null
                }
            }

            // Dictation recorder (ordered FIFO for start/stop) and WAV file transcription.
            RoarContract.Methods.START -> {
                val modelId = call.argument<String>("model")
                val hints = call.argument<String>("hints")
                val live = call.argument<Boolean>("live") == true
                val language = call.argument<String>("language")
                val rawOptions = call.argument<Map<*, *>>("options")
                val gen = dictationGen.incrementAndGet()
                runDictationOrdered(once) {
                    if (dictationGen.get() != gen) {
                        once.success(null)
                        return@runDictationOrdered
                    }
                    val roar = if (modelId != null) {
                        val options = RoarContract.parseRoarOptions(rawOptions)
                        ensureModelLoaded(ctx, modelId, options, forceReload = false)
                    } else {
                        synchronized(stateLock) { loadedRoar }
                            ?: throw RoarException.of(ErrorKind.INVALID_USE, "No speech model is loaded")
                    }
                    if (dictationGen.get() != gen) {
                        once.success(null)
                        return@runDictationOrdered
                    }
                    val recorder = RoarRecorder(ctx, roar) { level, ms ->
                        emitLevel(level, ms)
                    }
                    val previous: RoarRecorder?
                    synchronized(stateLock) {
                        previous = activeRecorder
                        activeRecorder = recorder
                    }
                    runCatching { previous?.close() }
                    val listener = if (live) {
                        TranscribeListener { committed, partial ->
                            emitTranscript(committed, partial)
                            attached && dictationGen.get() == gen
                        }
                    } else {
                        null
                    }
                    try {
                        recorder.start(
                            hints = hints,
                            live = live,
                            language = language,
                            listener = listener,
                        )
                    } catch (t: Throwable) {
                        synchronized(stateLock) {
                            if (activeRecorder === recorder) {
                                activeRecorder = null
                            }
                        }
                        runCatching { recorder.close() }
                        throw t
                    }
                    once.success(null)
                }
            }
            RoarContract.Methods.STOP -> {
                val hints = call.argument<String>("hints")
                runDictationOrdered(once) {
                    val recorder = synchronized(stateLock) {
                        val current = activeRecorder
                        activeRecorder = null
                        current
                    }
                    if (recorder == null) {
                        once.success(null)
                        return@runDictationOrdered
                    }
                    try {
                        val result = recorder.stop(hints)
                        once.success(RoarContract.encodeTranscribeResult(result))
                    } finally {
                        runCatching { recorder.close() }
                    }
                }
            }
            RoarContract.Methods.TRANSCRIBE_FILE -> {
                val modelId = call.argument<String>("model")
                val path = call.argument<String>("path")
                if (path == null) {
                    once.error(RoarContract.ErrorCodes.INPUT, "Audio file path is required")
                    return
                }
                val hints = call.argument<String>("hints")
                val language = call.argument<String>("language")
                val rawOptions = call.argument<Map<*, *>>("options")
                runAsync(once) {
                    val roar = if (modelId != null) {
                        val options = RoarContract.parseRoarOptions(rawOptions)
                        ensureModelLoaded(ctx, modelId, options, forceReload = false)
                    } else {
                        synchronized(stateLock) { loadedRoar }
                            ?: throw RoarException.of(ErrorKind.INVALID_USE, "No speech model is loaded")
                    }
                    val samples = RoarWav.readSamples(File(path))
                    val transcribeOptions = TranscribeOptions(
                        hints = hints,
                        language = language,
                        strict = roar.model.strict,
                    )
                    val result = roar.transcribe(samples, transcribeOptions)
                    RoarContract.encodeTranscribeResult(result)
                }
            }

            else -> once.notImplemented()
        }
    }

    private fun ensureModelStore(): RoarModelStore {
        modelStore?.let { return it }
        synchronized(stateLock) {
            modelStore?.let { return it }
            val ctx = appContext
            if (!attached || ctx == null) {
                throw RoarException.of(ErrorKind.INVALID_USE, "Voice input isn't ready yet.")
            }
            return RoarModelStore(
                context = ctx,
                listener = RoarModelStore.Listener { state ->
                    val payload = RoarContract.encodeModelState(state)
                    mainHandler.post {
                        if (attached) {
                            runCatching { modelStateSink?.success(payload) }
                        }
                    }
                },
            ).also { modelStore = it }
        }
    }

    private fun ensureModelLoaded(
        ctx: Context,
        modelId: String,
        options: RoarOptions,
        forceReload: Boolean,
    ): Roar {
        if (!forceReload) {
            synchronized(stateLock) {
                val existing = loadedRoar
                if (existing != null && existing.model.id == modelId) {
                    return existing
                }
            }
        }
        val file = ensureModelStore().modelFile(modelId)
            ?: throw ModelStoreException(
                RoarContract.ErrorCodes.NO_MODEL,
                "The speech model isn't ready on this phone",
            )
        return loadFromFile(ctx, file, options)
    }

    private fun loadFromFile(ctx: Context, file: File, options: RoarOptions): Roar {
        closeLoadedRoar()
        val roar = Roar.load(ctx, file, options)
        roar.hardwareListener = HardwareListener { event -> emitHardwareEvent(event) }
        val displaced: Roar?
        synchronized(stateLock) {
            if (!attached) {
                displaced = roar
            } else {
                displaced = loadedRoar
                loadedRoar = roar
            }
        }
        if (displaced != null) {
            runCatching { displaced.close() }
            if (displaced === roar) {
                throw RoarException.of(ErrorKind.INVALID_USE, "Voice input isn't ready yet.")
            }
        }
        return roar
    }

    private fun closeLoadedRoar(): Boolean {
        val recorderToClose: RoarRecorder?
        val roarToClose: Roar?
        synchronized(stateLock) {
            recorderToClose = activeRecorder
            activeRecorder = null
            roarToClose = loadedRoar
            loadedRoar = null
        }
        runCatching { recorderToClose?.close() }
        if (roarToClose != null) {
            runCatching { roarToClose.close() }
            return true
        }
        return false
    }

    private fun closeLoadedRoarIfMatching(modelId: String) {
        val matches = synchronized(stateLock) { loadedRoar?.model?.id == modelId }
        if (matches) {
            closeLoadedRoar()
        }
    }

    private fun emitLevel(level: Float, ms: Long) {
        if (levelSink == null) return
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

    private fun emitTranscript(committed: String, partial: String) {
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

    private fun emitHardwareEvent(event: HardwareEvent) {
        if (hardwareEventSink == null) return
        val payload = RoarContract.encodeHardwareEvent(event)
        mainHandler.post {
            if (attached) {
                runCatching { hardwareEventSink?.success(payload) }
            }
        }
    }

    private fun runDictationOrdered(once: OnceResult, work: () -> Unit) {
        val exec = dictationExecutor
        if (!attached || exec == null || exec.isClosed) {
            once.error(RoarContract.ErrorCodes.INVALID_USE, "Voice input isn't ready yet.")
            return
        }
        exec.execute(once, work)
    }

    private fun <T> runAsync(once: OnceResult, work: () -> T) {
        val exec = executor
        if (!attached || exec == null || exec.isShutdown) {
            once.error(RoarContract.ErrorCodes.INVALID_USE, "Voice input isn't ready yet.")
            return
        }
        try {
            exec.execute {
                try {
                    val value = work()
                    once.success(value)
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
