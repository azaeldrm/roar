package dev.azaeldrm.roar

import java.nio.ByteBuffer
import java.nio.FloatBuffer

/** Callback bridge passed to [Core.nativeSetLogger]. Method signature matches `(ILjava/lang/String;)V`. */
internal class NativeLogBridge(private val delegate: (Int, String) -> Unit) {
  @Suppress("unused")
  fun onLog(level: Int, message: String) {
    delegate(level, message)
  }
}

/** Callback bridge passed to [Core.nativeEngineSetHardwareListener]. Method signature matches `(IIIJD)V`. */
internal class NativeHardwareBridge(private val delegate: (Int, Int, Int, Long, Double) -> Unit) {
  @Suppress("unused")
  fun onEvent(type: Int, route: Int, reason: Int, job: Long, waitedMs: Double) {
    delegate(type, route, reason, job, waitedMs)
  }
}

/** Unified native JNI surface in `libroar.so` (44 methods). On the JVM, load via system property `roar.core.library`. */
internal object Core {
  init {
    val path = System.getProperty("roar.core.library")
    if (path != null) System.load(path) else System.loadLibrary("roar")
  }

  /* ---- Shared engine contract methods (16) ---- */
  external fun nativeAbiVersion(): Int
  external fun nativeNextJob(): Long
  external fun nativeVerifyModel(path: String, outError: Array<String?>): Int
  external fun nativeIsSupported(route: Int, dspLibDir: String?): Boolean
  external fun nativeProbeGpu(): IntArray?
  external fun nativeSetLogger(listener: Any?)
  external fun nativeEngineLoad(
    modelPath: String,
    route: Int,
    threads: Int,
    lowPriority: Boolean,
    npuWaitMs: Int,
    dspLibDir: String?,
    pipelineCacheDir: String?,
    strict: Int,
    disableVulkan: Boolean,
    skipRoutes: Int,
    outStatus: IntArray,
    outError: Array<String?>,
  ): Long
  external fun nativeEngineUnload(handle: Long)
  external fun nativeEngineRoute(handle: Long): Int
  external fun nativeEngineIsHardwareYielded(handle: Long): Boolean
  external fun nativeEngineModelInfo(
    handle: Long,
    outStrings: Array<String?>,
    outLongs: LongArray,
    outBools: IntArray,
  ): Int
  external fun nativeEngineTranscribe(
    handle: Long,
    samples: FloatArray,
    job: Long,
    hints: String?,
    language: String?,
    strict: Int,
    listener: Any?,
    outStrings: Array<String?>,
    outLongs: LongArray,
    outDoubles: DoubleArray,
    outInts: IntArray,
  ): Int
  external fun nativeEngineCancel(handle: Long, job: Long)
  external fun nativeEngineYield(handle: Long, timeoutMs: Int, outError: Array<String?>): Int
  external fun nativeEngineResume(handle: Long, outError: Array<String?>): Int
  external fun nativeEngineSetHardwareListener(handle: Long, listener: Any?)

  /* ---- Audio chunking, splitting, WAV, threads, and live helpers (28) ---- */
  external fun chunkerCreate(minMs: Int): Long
  external fun chunkerFree(handle: Long)
  /** piece: [index, start, end, overlap 0/1, reason]. Returns whether a cut fired. [offset] and [count] in samples. */
  external fun chunkerFeed(handle: Long, pcm: ByteBuffer, offset: Int, count: Int, rms: Double, piece: IntArray): Boolean
  /** Returns 0 nothing, 1 piece filled, 2 muted. level[0] is set unless muted. */
  external fun chunkerCapture(handle: Long, pcm: ByteBuffer, offset: Int, count: Int, level: FloatArray, piece: IntArray): Int
  /** Returns roar_finish_kind. span: [start, end], audioMs[0], piece: the tail, hasTail in span[2]. span has 3 ints. */
  external fun chunkerFinish(handle: Long, pcm: ByteBuffer, strict: Boolean, span: IntArray, audioMs: LongArray, piece: IntArray): Int
  /** span: [start, end]; false when nothing was recorded. */
  external fun chunkerSpeechSpan(handle: Long, strict: Boolean, span: IntArray): Boolean
  external fun chunkerDescribe(handle: Long): String
  external fun pcmToFloat(pcm: ByteBuffer, start: Int, end: Int, out: FloatBuffer)
  /** Handle of a roar_pieces; audio must stay reachable until piecesFree. */
  external fun split(audio: FloatBuffer, count: Int, strict: Boolean): Long
  external fun piecesCount(handle: Long): Int
  /** Fills piece, returns its sample count. */
  external fun piecesGet(handle: Long, index: Int, piece: IntArray): Int
  external fun piecesCopy(handle: Long, index: Int, out: FloatBuffer)
  external fun piecesFree(handle: Long)
  external fun mergeTexts(prev: ByteArray, next: ByteArray, overlap: Boolean, hints: ByteArray?): ByteArray
  /** Both throw IllegalArgumentException with roar.h's reason. */
  external fun wavSamples(bytes: ByteArray): Int
  external fun wavRead(bytes: ByteArray, out: FloatBuffer)
  external fun wavEncode(samples: FloatBuffer, count: Int): ByteArray
  external fun threadsFor(maxFreqs: LongArray, cores: Int): Int
  /** Handle of a roar_live; hints and language are UTF-8 bytes or null. */
  external fun liveCreate(hints: ByteArray?, language: ByteArray?, strict: Boolean): Long
  external fun liveFree(handle: Long)
  /** Feeds `pcm[offset, offset + count)`. out: [muted 0/1, ready 0/1], level[0]. False after finish. */
  external fun liveFeed(handle: Long, pcm: ShortArray, offset: Int, count: Int, level: FloatArray, out: IntArray): Boolean
  /** Feeds `samples[offset, offset + count)`. out: [muted 0/1, ready 0/1], level[0]. False after finish. */
  external fun liveFeedFloat(handle: Long, samples: FloatArray, offset: Int, count: Int, level: FloatArray, out: IntArray): Boolean
  /** Feeds `pcm[offset, offset + count)` from a direct int16 ByteBuffer. out: [muted 0/1, ready 0/1], level[0]. False after finish. */
  external fun liveFeedBuffer(handle: Long, pcm: ByteBuffer, offset: Int, count: Int, level: FloatArray, out: IntArray): Boolean
  /** Ends the live audio. hints is UTF-8 bytes or null. Returns roar_finish_kind (-1 if already finished), audioMs[0]. */
  external fun liveFinish(handle: Long, hints: ByteArray?, audioMs: LongArray): Int
  /** info: [finalPhrase 0/1, start, end, samples]. meta: [hints UTF-8 or null, language UTF-8 or null]. */
  external fun liveNext(handle: Long, info: IntArray, meta: Array<ByteArray?>): Boolean
  /** Writes the current job's padded float audio into [out] (direct FloatBuffer). */
  external fun liveAudio(handle: Long, out: FloatBuffer)
  /** Reports the current job's outcome. text/language are UTF-8 bytes or null. route is roar_route (0=AUTO, 1=NPU, 2=GPU, 3=CPU). */
  external fun liveAccept(handle: Long, text: ByteArray?, language: ByteArray?, ms: Double, route: Int)
  /** text: [committed UTF-8, partial UTF-8, language UTF-8 or null]. flags: [changed 0/1, done 0/1]. */
  external fun liveText(handle: Long, text: Array<ByteArray?>, flags: IntArray)
}
