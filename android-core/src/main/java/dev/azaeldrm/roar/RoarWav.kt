package dev.azaeldrm.roar

import java.io.File

/** Public helper for reading and writing 16 kHz mono WAV files for use with [Roar.transcribe]. */
object RoarWav {
  /** Reads a 16 kHz mono WAV file (16-bit PCM or 32-bit float) into a float PCM array. */
  fun readSamples(file: File): FloatArray {
    val bytes = try {
      file.readBytes()
    } catch (e: Exception) {
      throw RoarException.of(ErrorKind.INPUT, "failed to read WAV file: ${e.message}", e)
    }
    return readSamples(bytes)
  }

  /** Reads 16 kHz mono WAV bytes (16-bit PCM or 32-bit float) into a float PCM array. */
  fun readSamples(bytes: ByteArray): FloatArray = try {
    val buf = Wav.samples(bytes)
    FloatArray(buf.capacity()).also { arr ->
      buf.rewind()
      buf.get(arr)
    }
  } catch (e: IllegalArgumentException) {
    throw RoarException.of(ErrorKind.INPUT, e.message ?: "invalid WAV audio", e)
  }

  /** Encodes 16 kHz mono float PCM samples (`-1..1`) as 16-bit PCM WAV bytes. */
  fun writePcm16(samples: FloatArray): ByteArray = try {
    val buf = directFloats(samples.size)
    buf.put(samples)
    buf.rewind()
    Wav.encodePcm16(buf, samples.size)
  } catch (e: IllegalArgumentException) {
    throw RoarException.of(ErrorKind.INPUT, e.message ?: "failed to encode WAV audio", e)
  }
}
