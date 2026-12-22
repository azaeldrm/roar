package dev.azaeldrm.roar

import java.io.File
import java.nio.FloatBuffer
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class LifecycleTest {
  private class FakeSpeech(override val processor: String = "CPU") : SpeechLib {
    val loadedFiles = CopyOnWriteArrayList<String>()
    val abortedJobs = CopyOnWriteArrayList<Long>()
    val transcribedJobs = CopyOnWriteArrayList<Long>()
    val abandonedSlot = AtomicLong(0L)
    @Volatile var onLoad: ((String) -> Long)? = null
    @Volatile var onTranscribe: ((handle: Long, count: Int, job: Long) -> ByteArray?)? = null
    @Volatile var onAbort: ((Long) -> Unit)? = null
    @Volatile var reply: ByteArray? = "hello".toByteArray()
    private val nextHandle = AtomicLong(0L)

    override fun load(file: String, threads: Int): Long {
      loadedFiles += file
      val hook = onLoad
      return if (hook != null) hook(file) else nextHandle.incrementAndGet()
    }
    override fun outOfMemory() = false
    override fun free(handle: Long) {}
    override fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long): ByteArray? =
      transcribe(handle, pcm, count, hints, job, null)
    override fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long, language: String?): ByteArray? {
      transcribedJobs += job
      val hook = onTranscribe
      return if (hook != null) hook(handle, count, job) else reply
    }
    override fun abort(job: Long) {
      abandonedSlot.set(job)
      abortedJobs += job
      onAbort?.invoke(job)
    }
    override fun lastStatus() = "ok"
  }

  private class FakeTake(
    override val pin: ModelPin,
    private val onStartHook: () -> Unit = {},
    private val onFinishHook: () -> Take = { Take.Speech(directFloats(RATE), 1000L) },
  ) : RecordingTake {
    @Volatile override var wasCancelled: Boolean = false
    @Volatile override var streamNote: String? = null
    val startCalls = AtomicInteger(0)
    val requestFinishCalls = AtomicInteger(0)
    val finishCalls = AtomicInteger(0)
    val cancelCalls = AtomicInteger(0)
    val lastCancelAwaitMs = AtomicLong(-1L)
    val maxCancelAwaitMs = AtomicLong(-1L)
    val lastAwaitReleaseMs = AtomicLong(-1L)
    val requestFinishAt = AtomicLong(0L)
    val awaitReleaseCalls = AtomicInteger(0)

    override fun start() {
      startCalls.incrementAndGet()
      onStartHook()
    }
    override fun requestFinish() {
      requestFinishCalls.incrementAndGet()
      requestFinishAt.compareAndSet(0L, System.nanoTime())
    }
    override fun finish(): Take {
      finishCalls.incrementAndGet()
      return if (wasCancelled) Take.Cancelled else onFinishHook()
    }
    override fun awaitRelease(timeoutMs: Long) {
      awaitReleaseCalls.incrementAndGet()
      lastAwaitReleaseMs.set(timeoutMs)
    }
    override fun cancel(awaitReleaseMs: Long) {
      wasCancelled = true
      cancelCalls.incrementAndGet()
      lastCancelAwaitMs.set(awaitReleaseMs)
      maxCancelAwaitMs.accumulateAndGet(awaitReleaseMs, ::maxOf)
    }
  }

  private class TestCallback : CoordinatorCallback {
    val done = CountDownLatch(1)
    val calls = AtomicInteger(0)
    val result = AtomicReference<CoordinatorHeard?>()
    val error = AtomicReference<CoordinatorError?>()
    @Volatile var onResultHook: ((CoordinatorHeard?) -> Unit)? = null

    override fun onResult(heard: CoordinatorHeard?) {
      calls.incrementAndGet()
      result.set(heard)
      onResultHook?.invoke(heard)
      done.countDown()
    }
    override fun onError(error: CoordinatorError) {
      calls.incrementAndGet()
      this.error.set(error)
      done.countDown()
    }
    fun await(): TestCallback {
      assertTrue("Callback timed out", done.await(5, TimeUnit.SECONDS))
      return this
    }
  }

  private fun speechEngine(lib: SpeechLib): SpeechWorker {
    val session = Session({ listOf(lib) }, { 4 }) {}
    return SpeechWorker(session, { System.nanoTime() / 1_000_000L }, {})
  }

  // ─── AND-02 & AND-12: Roar.close() settles running/queued/post-close callbacks once with null, waits for mic, no callback under lock ───

  @Test fun closeSettlesRunningQueuedAndPostCloseCallbacksOnceWithNullAndAwaitsMic() {
    val lib = FakeSpeech()
    val task1Running = CountDownLatch(1)
    val unblockLib = CountDownLatch(1)
    lib.onTranscribe = { _, _, job ->
      task1Running.countDown()
      unblockLib.await(5, TimeUnit.SECONDS)
      if (lib.abandonedSlot.get() == job) null else "unexpected".toByteArray()
    }
    val worker = speechEngine(lib)
    val createdTakes = CopyOnWriteArrayList<FakeTake>()
    val coord = RoarCoordinator(
      engine = worker,
      stopQueue = StopQueue(),
      createTake = { pin, _ -> FakeTake(pin).also { createdTakes += it } },
      fileFor = { pin -> { File("${pin.id}.gguf") } },
      readWav = { directFloats(RATE) },
      log = {},
      awaitMicMs = 200L,
    )
    try {
      // Task 1 occupies stopper (running in native transcribe).
      val cb1 = TestCallback()
      coord.transcribeFile("whisper", "a.wav", null, cb1)
      assertTrue(task1Running.await(5, TimeUnit.SECONDS))

      // Queue Task 2 (transcribeFile) and Task 3 (stop) behind Task 1.
      val cb2 = TestCallback()
      coord.transcribeFile("whisper", "b.wav", null, cb2)

      coord.start(ModelPin.whisper, null)
      val activeTake = createdTakes.last()
      val cb3 = TestCallback()
      coord.stop(null, cb3)

      // Start one more recording so close() has an active take to wait for.
      coord.start(ModelPin.nano, null)
      val closingTake = createdTakes.last()

      coord.close()
      unblockLib.countDown()

      // Every running and queued callback must settle exactly once with null (no InterruptedException error).
      cb1.await(); cb2.await(); cb3.await()
      assertEquals(1, cb1.calls.get()); assertNull(cb1.result.get()); assertNull(cb1.error.get())
      assertEquals(1, cb2.calls.get()); assertNull(cb2.result.get()); assertNull(cb2.error.get())
      assertEquals(1, cb3.calls.get()); assertNull(cb3.result.get()); assertNull(cb3.error.get())

      // close() waits briefly for the mic like start() does.
      assertEquals(200L, closingTake.maxCancelAwaitMs.get())
      assertEquals(200L, activeTake.maxCancelAwaitMs.get())

      // Post-close stop() and transcribeFile() settle immediately with null (no RejectedExecutionException).
      val postStop = TestCallback()
      val postFile = TestCallback()
      coord.stop(null, postStop)
      coord.transcribeFile("whisper", "c.wav", null, postFile)
      postStop.await(); postFile.await()
      assertEquals(1, postStop.calls.get()); assertNull(postStop.result.get()); assertNull(postStop.error.get())
      assertEquals(1, postFile.calls.get()); assertNull(postFile.result.get()); assertNull(postFile.error.get())
    } finally {
      unblockLib.countDown()
      worker.shutdown()
    }
  }

  @Test fun stopWhileIdleInvokesCallbackOutsideStateLock() {
    val worker = speechEngine(FakeSpeech())
    val coord = RoarCoordinator(
      engine = worker,
      stopQueue = StopQueue(),
      createTake = { pin, _ -> FakeTake(pin) },
      fileFor = { pin -> { File("${pin.id}.gguf") } },
      readWav = { directFloats(RATE) },
      log = {},
    )
    try {
      val nestedDone = AtomicBoolean(false)
      val cb = TestCallback()
      cb.onResultHook = {
        // Calling cancel() on another thread and joining it deadlocks if stateLock is held during onResult(null).
        val t = Thread { coord.cancel(); nestedDone.set(true) }
        t.start()
        t.join(2_000L)
      }
      coord.stop(null, cb)
      cb.await()
      assertTrue("Deadlocked calling cancel() from idle stop() callback", nestedDone.get())
      assertNull(cb.result.get())
      assertNull(cb.error.get())
    } finally {
      coord.close()
      worker.shutdown()
    }
  }

  // ─── AND-03: start() races, immediate stop(), abort-by-job-ID, early onPiece ───

  @Test fun startSupersededDuringMicOpenIsCancelledReleasedNeverInstalledAndNeverBegins() {
    fun runRace(interrupter: (RoarCoordinator) -> Unit, expectInstalledAfter: Boolean) {
      val lib = FakeSpeech()
      val worker = speechEngine(lib)
      val enteredStart1 = CountDownLatch(1)
      val releaseStart1 = CountDownLatch(1)
      val takes = CopyOnWriteArrayList<FakeTake>()
      val count = AtomicInteger(0)
      val coord = RoarCoordinator(
        engine = worker,
        stopQueue = StopQueue(),
        createTake = { pin, _ ->
          val idx = count.incrementAndGet()
          FakeTake(pin, onStartHook = {
            if (idx == 1) {
              enteredStart1.countDown()
              releaseStart1.await(5, TimeUnit.SECONDS)
            }
          }).also { takes += it }
        },
        fileFor = { pin -> { File("${pin.id}.gguf") } },
        readWav = { directFloats(RATE) },
        log = {},
        awaitMicMs = 200L,
      )
      val pool = Executors.newSingleThreadExecutor()
      try {
        val f = pool.submit { coord.start(ModelPin.whisper, null) }
        assertTrue(enteredStart1.await(5, TimeUnit.SECONDS))
        interrupter(coord)
        releaseStart1.countDown()
        // Superseded start() returns cleanly (Unit), never throws.
        f.get(5, TimeUnit.SECONDS)

        val take1 = takes[0]
        assertTrue("Superseded take must be cancelled", take1.wasCancelled)
        assertEquals(200L, take1.lastCancelAwaitMs.get())

        val stopCb = TestCallback()
        coord.stop(null, stopCb)
        stopCb.await()
        if (expectInstalledAfter) {
          assertEquals("hello", stopCb.result.get()?.text)
        } else {
          assertNull(stopCb.result.get())
          assertEquals(0, lib.loadedFiles.size)
        }
      } finally {
        releaseStart1.countDown()
        pool.shutdownNow()
        coord.close()
        worker.shutdown()
      }
    }

    // (a) cancel() during take.start()
    runRace({ it.cancel() }, expectInstalledAfter = false)
    // (b) close() during take.start()
    runRace({ it.close() }, expectInstalledAfter = false)
    // (c) newer start() during take.start()
    runRace({ it.start(ModelPin.nano, null) }, expectInstalledAfter = true)

    // start() AFTER close() throws CoordinatorError("failed", ...).
    val worker = speechEngine(FakeSpeech())
    val coord = RoarCoordinator(worker, StopQueue(), { pin, _ -> FakeTake(pin) }, { { File("w.gguf") } }, { directFloats(RATE) }, {})
    try {
      coord.close()
      val err = assertThrows(CoordinatorError::class.java) { coord.start(ModelPin.whisper, null) }
      assertEquals("failed", err.code)
    } finally {
      worker.shutdown()
    }
  }

  @Test fun stopRequestsFinishImmediatelyBehindTranscribeFileAndNextStartAwaitsMicRelease() {
    val lib = FakeSpeech()
    val fileStarted = CountDownLatch(1)
    val releaseFile = CountDownLatch(1)
    lib.onTranscribe = { _, _, job ->
      if (job == 1L) {
        fileStarted.countDown()
        releaseFile.await(5, TimeUnit.SECONDS)
        if (lib.abandonedSlot.get() == job) null else "file".toByteArray()
      } else {
        "live".toByteArray()
      }
    }
    val worker = speechEngine(lib)
    val takes = CopyOnWriteArrayList<FakeTake>()
    val take2StartedAfterTake1Await = AtomicBoolean(false)
    val coord = RoarCoordinator(
      engine = worker,
      stopQueue = StopQueue(),
      createTake = { pin, _ ->
        val idx = takes.size + 1
        FakeTake(pin, onStartHook = {
          if (idx == 2 && takes[0].awaitReleaseCalls.get() > 0) {
            take2StartedAfterTake1Await.set(true)
          }
        }).also { takes += it }
      },
      fileFor = { pin -> { File("${pin.id}.gguf") } },
      readWav = { directFloats(RATE) },
      log = {},
      awaitMicMs = 200L,
    )
    try {
      val fileCb = TestCallback()
      coord.transcribeFile("whisper", "slow.wav", null, fileCb)
      assertTrue(fileStarted.await(5, TimeUnit.SECONDS))

      // Start recording while stopper is busy, then call stop().
      coord.start(ModelPin.whisper, null)
      val take1 = takes[0]
      val stopCb = TestCallback()
      coord.stop(null, stopCb)

      // stop() must call requestFinish() synchronously on the caller even though stopper is still blocked on slow.wav!
      assertEquals(1, take1.requestFinishCalls.get())
      assertEquals(0, take1.finishCalls.get())

      // Next start() must wait briefly for take1 to release the mic before opening take2.
      coord.start(ModelPin.whisper, null)
      assertEquals(1, take1.awaitReleaseCalls.get())
      assertEquals(200L, take1.lastAwaitReleaseMs.get())
      assertTrue(take2StartedAfterTake1Await.get())

      releaseFile.countDown()
      fileCb.await()
      stopCb.await()
      // Both earlier jobs were superseded cleanly.
      assertNull(fileCb.result.get())
      assertNull(stopCb.result.get())
    } finally {
      releaseFile.countDown()
      coord.close()
      worker.shutdown()
    }
  }

  @Test fun newStartAbortsRunningTranscriptionByJobIdWithoutAbortingNewerJob() {
    val lib = FakeSpeech()
    val job1InNative = CountDownLatch(1)
    val job1Aborted = CountDownLatch(1)
    lib.onAbort = { if (it == 1L) job1Aborted.countDown() }
    lib.onTranscribe = { _, _, job ->
      if (job == 1L) {
        job1InNative.countDown()
        assertTrue("job 1 was never aborted", job1Aborted.await(5, TimeUnit.SECONDS))
        null
      } else {
        "second-$job".toByteArray()
      }
    }
    val worker = speechEngine(lib)
    val coord = RoarCoordinator(worker, StopQueue(), { pin, _ -> FakeTake(pin) }, { { File("w.gguf") } }, { directFloats(RATE) }, {})
    try {
      val file = TestCallback()
      coord.transcribeFile("whisper", "1.wav", null, file)
      assertTrue(job1InNative.await(5, TimeUnit.SECONDS))

      coord.start(ModelPin.whisper, null)
      assertTrue(job1Aborted.await(5, TimeUnit.SECONDS))
      val stop = TestCallback()
      coord.stop(null, stop)

      file.await(); stop.await()
      assertNull(file.result.get())
      assertEquals("second-2", stop.result.get()?.text)
      assertFalse("The newer job must never be aborted", 2L in lib.abortedJobs)
    } finally {
      coord.close()
      worker.shutdown()
    }
  }

  @Test fun filesAskedForAfterAStopOrAnotherFileWaitTheirTurnAndAllGiveResults() {
    val lib = FakeSpeech()
    val firstInNative = CountDownLatch(1)
    val release = CountDownLatch(1)
    lib.onTranscribe = { _, _, job ->
      if (job == 1L) {
        firstInNative.countDown()
        release.await(5, TimeUnit.SECONDS)
      }
      if (lib.abandonedSlot.get() == job) null else "text-$job".toByteArray()
    }
    val worker = speechEngine(lib)
    val coord = RoarCoordinator(worker, StopQueue(), { pin, _ -> FakeTake(pin) }, { { File("w.gguf") } }, { directFloats(RATE) }, {})
    try {
      val stop = TestCallback(); val a = TestCallback(); val b = TestCallback()
      coord.start(ModelPin.whisper, null)
      coord.stop(null, stop)
      assertTrue(firstInNative.await(5, TimeUnit.SECONDS))
      coord.transcribeFile("whisper", "a.wav", null, a)
      coord.transcribeFile("whisper", "b.wav", null, b)
      release.countDown()
      stop.await(); a.await(); b.await()
      assertEquals(listOf("text-1", "text-2", "text-3"), listOf(stop, a, b).map { it.result.get()?.text })
    } finally {
      release.countDown()
      coord.close()
      worker.shutdown()
    }
  }

  @Test fun fileAskedForWhileTheMicrophoneOpensNeverSilencesThatDictation() {
    val worker = speechEngine(FakeSpeech())
    lateinit var coord: RoarCoordinator
    val file = TestCallback()
    coord = RoarCoordinator(
      worker, StopQueue(),
      { pin, _ -> FakeTake(pin, onStartHook = { coord.transcribeFile("whisper", "a.wav", null, file); file.await() }) },
      { { File("w.gguf") } }, { directFloats(RATE) }, {},
    )
    try {
      coord.start(ModelPin.whisper, null)
      val stop = TestCallback()
      coord.stop(null, stop)
      stop.await()
      assertNull(file.result.get())
      assertEquals("hello", stop.result.get()?.text)
    } finally {
      coord.close()
      worker.shutdown()
    }
  }

  @Test fun microphoneThatFailsToOpenDoesNotBlockLaterFiles() {
    val worker = speechEngine(FakeSpeech())
    val coord = RoarCoordinator(
      worker, StopQueue(), { pin, _ -> FakeTake(pin, onStartHook = { error("no mic") }) },
      { { File("w.gguf") } }, { directFloats(RATE) }, {},
    )
    try {
      assertThrows(CoordinatorError::class.java) { coord.start(ModelPin.whisper, null) }
      val file = TestCallback()
      coord.transcribeFile("whisper", "a.wav", null, file)
      assertEquals("hello", file.await().result.get()?.text)
    } finally {
      coord.close()
      worker.shutdown()
    }
  }

  @Test fun stopJustBeforeTheStreamBeginsDoesNotLeaveTheEngineLive() {
    val worker = speechEngine(FakeSpeech())
    try {
      val stream = worker.newStream(ModelPin.whisper, { File("w.gguf") }, null)
      stream.markStopped()
      stream.begin()
      assertEquals("hello", stream.finishSingle(directFloats(RATE), 1000L, null).get(5, TimeUnit.SECONDS)?.text)
      assertTrue("a later file must run", worker.beginFileJob(worker.newFileJob(ModelPin.whisper)))
    } finally {
      worker.shutdown()
    }
  }

  @Test fun onPieceArrivingBeforeHandleBeginIsBufferedAndTranscribed() {
    val lib = FakeSpeech()
    val replies = ArrayDeque(listOf("early piece".toByteArray(), "tail piece".toByteArray()))
    lib.onTranscribe = { _, _, _ -> replies.removeFirst() }
    val worker = speechEngine(lib)
    val coord = RoarCoordinator(
      engine = worker,
      stopQueue = StopQueue(),
      createTake = { pin, onPiece ->
        FakeTake(
          pin = pin,
          onStartHook = {
            // Deliver a piece BEFORE start() installs the take and BEFORE handle.begin() runs!
            onPiece(AudioPiece(0, 0, RATE * 12, directFloats(RATE * 2), false, CutReason.PAUSE))
          },
          onFinishHook = {
            Take.Streamed(AudioPiece(1, RATE * 12, RATE * 15, directFloats(RATE * 2), false, CutReason.STOP), 15_000L)
          },
        )
      },
      fileFor = { pin -> { File("${pin.id}.gguf") } },
      readWav = { directFloats(RATE) },
      log = {},
    )
    try {
      coord.start(ModelPin.whisper, null)
      val cb = TestCallback()
      coord.stop(null, cb)
      cb.await()
      assertNull(cb.error.get())
      assertEquals("early piece tail piece", cb.result.get()?.text)
    } finally {
      coord.close()
      worker.shutdown()
    }
  }

  // ─── AND-04: transcribeFile single job ID, cancel/start at any stage, live dictation protection, last-caller-wins ───

  @Test fun transcribeFileCancelledWhileQueuedOrInPrepareRunsNoWarmUpOrTranscribeAndNeverKillsLiveDictation() {
    // Part A: cancel() while queued on stopper skips WAV read, load, warm-up, and transcribe.
    val libA = FakeSpeech("NPU")
    val firstBlocking = CountDownLatch(1)
    val releaseFirst = CountDownLatch(1)
    libA.onTranscribe = { _, _, job ->
      if (job > 0L) {
        firstBlocking.countDown()
        releaseFirst.await(5, TimeUnit.SECONDS)
        if (libA.abandonedSlot.get() == job) null else "first".toByteArray()
      } else {
        "warm".toByteArray()
      }
    }
    val workerA = speechEngine(libA)
    val wavReads = AtomicInteger(0)
    val coordA = RoarCoordinator(
      engine = workerA,
      stopQueue = StopQueue(),
      createTake = { pin, _ -> FakeTake(pin) },
      fileFor = { pin -> { File("${pin.id}.gguf") } },
      readWav = { wavReads.incrementAndGet(); directFloats(RATE) },
      log = {},
    )
    try {
      val cb1 = TestCallback()
      coordA.transcribeFile("whisper", "1.wav", null, cb1)
      assertTrue(firstBlocking.await(5, TimeUnit.SECONDS))

      val cb2 = TestCallback()
      coordA.transcribeFile("whisper", "2.wav", null, cb2)
      coordA.cancel()
      releaseFirst.countDown()

      cb1.await(); cb2.await()
      assertNull(cb1.result.get()); assertNull(cb1.error.get())
      assertNull(cb2.result.get()); assertNull(cb2.error.get())
      assertEquals("Queued cancelled transcribeFile must not read WAV", 1, wavReads.get())
    } finally {
      releaseFirst.countDown()
      coordA.close()
      workerA.shutdown()
    }

    // Part B: start() while transcribeFile is inside prepare() -> transcribeFile gives null, runs no warm-up or
    // transcribe, and NEVER replaces live dictation as current!
    val libB = FakeSpeech("NPU")
    val inLoad = CountDownLatch(1)
    val releaseLoad = CountDownLatch(1)
    val loadCalls = AtomicInteger(0)
    libB.onLoad = {
      if (loadCalls.incrementAndGet() == 1) {
        inLoad.countDown()
        releaseLoad.await(5, TimeUnit.SECONDS)
      }
      1L
    }
    libB.onTranscribe = { _, _, job ->
      if (job < 0L) "warmup".toByteArray() else "live-speech".toByteArray()
    }
    val workerB = speechEngine(libB)
    val coordB = RoarCoordinator(
      engine = workerB,
      stopQueue = StopQueue(),
      createTake = { pin, _ -> FakeTake(pin) },
      fileFor = { pin -> { File("${pin.id}.gguf") } },
      readWav = { directFloats(RATE) },
      log = {},
    )
    try {
      val fileCb = TestCallback()
      coordB.transcribeFile("whisper", "a.wav", null, fileCb)
      assertTrue(inLoad.await(5, TimeUnit.SECONDS))

      // Live dictation starts while transcribeFile is still in prepare()!
      coordB.start(ModelPin.whisper, null)
      releaseLoad.countDown()

      fileCb.await()
      assertNull(fileCb.result.get())
      assertNull(fileCb.error.get())
      // Live dictation completes intact (transcribeFile did not steal currentJob).
      val stopCb = TestCallback()
      coordB.stop(null, stopCb)
      stopCb.await()
      assertEquals("live-speech", stopCb.result.get()?.text)
      // Job 1 (transcribeFile) never ran transcribe.
      assertFalse(1L in libB.transcribedJobs)
    } finally {
      releaseLoad.countDown()
      coordB.close()
      workerB.shutdown()
    }

    // Part C: transcribeFile requested while a dictation is live does NOT kill the live dictation;
    // once stop() ends the live phase, a subsequent transcribeFile wins as last caller.
    val libC = FakeSpeech("CPU")
    val workerC = speechEngine(libC)
    val coordC = RoarCoordinator(
      engine = workerC,
      stopQueue = StopQueue(),
      createTake = { pin, _ -> FakeTake(pin) },
      fileFor = { pin -> { File("${pin.id}.gguf") } },
      readWav = { directFloats(RATE) },
      log = {},
    )
    try {
      coordC.start(ModelPin.whisper, null)
      val midLiveFile = TestCallback()
      coordC.transcribeFile("whisper", "mid.wav", null, midLiveFile)
      midLiveFile.await()
      assertNull(midLiveFile.result.get())

      val liveStop = TestCallback()
      coordC.stop(null, liveStop)
      liveStop.await()
      assertEquals("hello", liveStop.result.get()?.text)
    } finally {
      coordC.close()
      workerC.shutdown()
    }
  }

  // ─── AND-06: SpeechHexagon openclSettings() before library load for either decoder ───

  @Test fun hexagonLoaderAppliesOpenclSettingsBeforeLibraryLoadForEitherDecoder() {
    val events = mutableListOf<String>()
    val loader = HexagonLibraryLoader(
      configureOpencl = { events += "openclSettings" },
      loadLibrary = { events += "loadLibrary"; true },
    )
    // First load (even for CPU decoder models like nano/cohere2b) must configure OpenCL before loading the library.
    assertTrue(loader.ensureLoaded())
    assertTrue(loader.loaded)
    assertEquals(listOf("openclSettings", "loadLibrary"), events)
    // Second call does not reload or reconfigure.
    assertTrue(loader.ensureLoaded())
    assertEquals(listOf("openclSettings", "loadLibrary"), events)
  }

  // ─── AND-07: deleteModel() never disturbs another model, cancels in-flight work of deleted model ───

  @Test fun deleteModelNeverDisturbsOtherModelAndCancelsInFlightWorkForDeletedModel() {
    // Part A: whisper is loaded in Session, nano is recording (hashing/loading) -> deleteModel(whisper) leaves nano recording intact!
    val libA = FakeSpeech("CPU")
    val nanoFileStarted = CountDownLatch(1)
    val releaseNanoFile = CountDownLatch(1)
    val workerA = speechEngine(libA)
    val deletedPins = CopyOnWriteArrayList<ModelPin>()
    val takesA = CopyOnWriteArrayList<FakeTake>()
    val coordA = RoarCoordinator(
      engine = workerA,
      stopQueue = StopQueue(),
      createTake = { pin, _ -> FakeTake(pin).also { takesA += it } },
      fileFor = { pin ->
        {
          if (pin == ModelPin.nano) {
            nanoFileStarted.countDown()
            releaseNanoFile.await(5, TimeUnit.SECONDS)
          }
          File("${pin.id}.gguf")
        }
      },
      readWav = { directFloats(RATE) },
      log = {},
      onDeleteAfterUnload = { deletedPins += it },
    )
    val delPool = Executors.newSingleThreadExecutor()
    try {
      // Load whisper into Session first.
      val warmCb = TestCallback()
      coordA.transcribeFile("whisper", "w.wav", null, warmCb)
      warmCb.await()
      assertEquals(ModelPin.whisper, workerA.loadedPin)

      // Start nano dictation while whisper is still loaded (nano's file verification is held on a latch).
      coordA.start(ModelPin.nano, null)
      assertTrue(nanoFileStarted.await(5, TimeUnit.SECONDS))
      assertEquals(ModelPin.whisper, workerA.loadedPin)
      val nanoTake = takesA.last()

      // Delete whisper while nano is actively recording and whisper is still Session.loaded.
      val delFuture = delPool.submit { coordA.deleteModel(ModelPin.whisper) }
      Thread.sleep(50)
      assertFalse("deleteModel(whisper) must not cancel active nano recording", nanoTake.wasCancelled)
      releaseNanoFile.countDown()
      delFuture.get(5, TimeUnit.SECONDS)
      assertEquals(listOf(ModelPin.whisper), deletedPins)

      // nano recording finishes and transcribes cleanly!
      val nanoCb = TestCallback()
      coordA.stop(null, nanoCb)
      nanoCb.await()
      assertEquals("hello", nanoCb.result.get()?.text)
      assertEquals("nano", nanoCb.result.get()?.model)
    } finally {
      releaseNanoFile.countDown()
      delPool.shutdownNow()
      coordA.close()
      workerA.shutdown()
    }

    // Part B: deleteModel(whisper) cancels an in-flight transcribeFile(whisper) even before whisper finishes loading.
    val libB = FakeSpeech("CPU")
    val inLoad = CountDownLatch(1)
    val releaseLoad = CountDownLatch(1)
    libB.onLoad = {
      inLoad.countDown()
      releaseLoad.await(5, TimeUnit.SECONDS)
      1L
    }
    val workerB = speechEngine(libB)
    val deletedB = CopyOnWriteArrayList<ModelPin>()
    val coordB = RoarCoordinator(
      engine = workerB,
      stopQueue = StopQueue(),
      createTake = { pin, _ -> FakeTake(pin) },
      fileFor = { pin -> { File("${pin.id}.gguf") } },
      readWav = { directFloats(RATE) },
      log = {},
      onDeleteAfterUnload = { deletedB += it },
    )
    val pool = Executors.newSingleThreadExecutor()
    try {
      val fileCb = TestCallback()
      coordB.transcribeFile("whisper", "w.wav", null, fileCb)
      assertTrue(inLoad.await(5, TimeUnit.SECONDS))
      // whisper is NOT loaded yet (loadedPin == null), still in load().
      assertNull(workerB.loadedPin)

      val delFuture = pool.submit { coordB.deleteModel(ModelPin.whisper) }
      // Give deleteModel a moment to cancel the in-flight job before releasing load().
      Thread.sleep(50)
      releaseLoad.countDown()

      delFuture.get(5, TimeUnit.SECONDS)
      fileCb.await()
      assertNull("in-flight transcribeFile(whisper) must be cancelled by deleteModel(whisper)", fileCb.result.get())
      assertNull(fileCb.error.get())
      assertEquals(0, libB.transcribedJobs.size)
      assertEquals(listOf(ModelPin.whisper), deletedB)
    } finally {
      releaseLoad.countDown()
      pool.shutdownNow()
      coordB.close()
      workerB.shutdown()
    }
  }

  // ─── AND-11 (first half): empty WAV rejected with code "silent" before model loads ───

  @Test fun emptyWavIsRejectedWithSilentBeforeModelLoads() {
    val lib = FakeSpeech("CPU")
    val worker = speechEngine(lib)
    val fileLookups = AtomicInteger(0)
    val emptyWavBytes = Wav.encodePcm16(directFloats(0), 0)
    val coord = RoarCoordinator(
      engine = worker,
      stopQueue = StopQueue(),
      createTake = { pin, _ -> FakeTake(pin) },
      fileFor = { pin -> { fileLookups.incrementAndGet(); File("${pin.id}.gguf") } },
      readWav = { Wav.samples(emptyWavBytes) },
      log = {},
    )
    try {
      val cb = TestCallback()
      coord.transcribeFile("whisper", "empty.wav", null, cb)
      cb.await()
      assertNull(cb.result.get())
      assertNotNull(cb.error.get())
      assertEquals("silent", cb.error.get()!!.code)
      assertEquals("Model file must not be looked up for an empty WAV", 0, fileLookups.get())
      assertEquals("Model must not load for an empty WAV", 0, lib.loadedFiles.size)
    } finally {
      coord.close()
      worker.shutdown()
    }
  }
}
