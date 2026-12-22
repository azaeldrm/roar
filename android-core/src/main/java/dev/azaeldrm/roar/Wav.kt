package dev.azaeldrm.roar

import java.nio.FloatBuffer

/**
 * 16 kHz mono WAV reader and 16-bit PCM WAV writer backed by the native core ([Core]).
 * Throws [IllegalArgumentException] with roar.h's reason for unsupported or malformed WAV bytes.
 */
internal object Wav {
  /** Reads a 16 kHz mono WAV (16-bit PCM or 32-bit float) into a direct [FloatBuffer]. */
  fun samples(bytes: ByteArray): FloatBuffer {
    val count = Core.wavSamples(bytes)
    val out = directFloats(count)
    Core.wavRead(bytes, out)
    return out
  }

  /** Encodes 16 kHz mono float samples (`-1..1`) from a direct [FloatBuffer] as a 16-bit PCM WAV. */
  fun encodePcm16(samples: FloatBuffer, count: Int = samples.capacity()): ByteArray =
    Core.wavEncode(samples, count)
}
