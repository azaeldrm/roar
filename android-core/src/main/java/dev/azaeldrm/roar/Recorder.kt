package dev.azaeldrm.roar

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Process
import java.nio.ByteBuffer

/**
 * One recording from the Android microphone for [pin]'s model: thin wrapper over [RecorderRunner] supplying Android's
 * [AudioRecord] and urgent audio thread priority.
 */
internal class Recorder(
  pin: ModelPin,
  onLevel: (Float, Long) -> Unit,
  onPiece: (AudioPiece) -> Unit,
  cpuOnly: Boolean = false,
  live: LiveSession? = null,
  onReady: () -> Unit = {},
  liveFeed: ((ByteBuffer, Int, Int) -> LiveSession.Fed?)? = live?.let { s -> { pcm, off, cnt -> s.feed(pcm, off, cnt) } },
) {
  private val runner = RecorderRunner(
    pin = pin,
    openAudio = ::openAndroidAudio,
    onLevel = onLevel,
    onPiece = onPiece,
    cpuOnly = cpuOnly,
    onThreadStart = { runCatching { Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO) } },
    live = live,
    onReady = onReady,
    liveFeed = liveFeed,
  )

  val pin: ModelPin get() = runner.pin
  val wasCancelled: Boolean get() = runner.wasCancelled
  val streamNote: String? get() = runner.streamNote

  fun start() = runner.start()
  fun requestFinish() = runner.requestFinish()
  fun finish(): Take = runner.finish()
  fun awaitRelease(timeoutMs: Long) = runner.awaitRelease(timeoutMs)
  fun cancel(awaitReleaseMs: Long = 0L) = runner.cancel(awaitReleaseMs)

  @SuppressLint("MissingPermission")
  private fun openAndroidAudio(): AudioInput {
    val min = AudioRecord.getMinBufferSize(RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
    check(min > 0) { "No microphone" }
    val record = AudioRecord.Builder()
      // MIC, as Hex: its voiced test (RMS above 0.004) was measured on this source
      .setAudioSource(MediaRecorder.AudioSource.MIC)
      .setAudioFormat(AudioFormat.Builder().setSampleRate(RATE).setChannelMask(AudioFormat.CHANNEL_IN_MONO)
        .setEncoding(AudioFormat.ENCODING_PCM_16BIT).build())
      .setBufferSizeInBytes(maxOf(min, RATE * 2)).build()
    return object : AudioInput {
      override val isInitialized: Boolean get() = record.state == AudioRecord.STATE_INITIALIZED
      override val isRecording: Boolean get() = record.recordingState == AudioRecord.RECORDSTATE_RECORDING
      override fun startRecording() = record.startRecording()
      override fun read(dest: ByteBuffer, maxBytes: Int): Int = record.read(dest, maxBytes, AudioRecord.READ_BLOCKING)
      override fun stop() = record.stop()
      override fun release() = record.release()
    }
  }
}
