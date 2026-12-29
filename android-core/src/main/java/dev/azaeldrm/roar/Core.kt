package dev.azaeldrm.roar

import java.nio.ByteBuffer
import java.nio.FloatBuffer

/** In libroar.so. On the JVM the library is the path in the system property roar.core.library. */
internal object Core {
  init { val path = System.getProperty("roar.core.library"); if (path != null) System.load(path) else System.loadLibrary("roar") }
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
  /** Reports the current job's outcome. text/language are UTF-8 bytes or null. backend is roar_backend (0 CPU, 2 NPU, 4 GPU). */
  external fun liveAccept(handle: Long, text: ByteArray?, language: ByteArray?, ms: Double, backend: Int)
  /** text: [committed UTF-8, partial UTF-8, language UTF-8 or null]. flags: [changed 0/1, done 0/1]. */
  external fun liveText(handle: Long, text: Array<ByteArray?>, flags: IntArray)
}
