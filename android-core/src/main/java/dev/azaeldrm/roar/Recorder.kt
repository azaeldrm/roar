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
) : RecordingTake {
  private val runner = RecorderRunner(
    pin = pin,
    openAudio = ::openAndroidAudio,
    onLevel = onLevel,
    onPiece = onPiece,
    cpuOnly = cpuOnly,
    onThreadStart = { runCatching { Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO) } },
    live = live,
    onReady = onReady,
  )

  override val pin: ModelPin get() = runner.pin
  override val wasCancelled: Boolean get() = runner.wasCancelled
  override val streamNote: String? get() = runner.streamNote

  override fun start() = runner.start()
  override fun requestFinish() = runner.requestFinish()
  override fun finish(): Take = runner.finish()
  override fun awaitRelease(timeoutMs: Long) = runner.awaitRelease(timeoutMs)
  override fun cancel(awaitReleaseMs: Long) = runner.cancel(awaitReleaseMs)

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
