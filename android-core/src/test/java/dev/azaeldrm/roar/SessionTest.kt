package dev.azaeldrm.roar

import java.io.File
import java.nio.FloatBuffer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Test

class SessionTest {
  private class Fake(override val processor: String, var loads: Boolean = true, var oom: Boolean = false) : SpeechLib {
    val events = mutableListOf<String>()
    val files = mutableListOf<String>()
    val hints = mutableListOf<String?>()
    var heard: ByteArray? = "hello".toByteArray()
    private var next = 0L
    override fun load(file: String, threads: Int): Long { events += "load"; files += file; return if (loads) ++next else 0L }
    override fun outOfMemory() = oom
    override fun free(handle: Long) { events += "free $handle" }
    override fun transcribe(handle: Long, pcm: FloatBuffer, count: Int, hints: ByteArray?, job: Long): ByteArray? { this.hints += hints?.toString(Charsets.UTF_8); events += "transcribe $handle"; return heard }
    override fun abort(job: Long) { events += "abort $job" }
    override fun lastStatus() = "graph_failed"
  }

  private val model = { File("model.gguf") }
  private val gpu = Fake("GPU")
  private val cpu = Fake("CPU")
  private val logs = mutableListOf<String>()
  private val whisper = ModelPin.whisper
  private val cpuOnly = ModelPin("cpuOnly", gpu = null, prompt = false, strict = true, "cpu-only", 10L, "0".repeat(64), "https://huggingface.co/x")
  private val session = Session({ pin -> if (pin.gpu != null) listOf(gpu, cpu) else listOf(cpu) }, { 4 }) { logs += it }
  private fun say(job: Long = 1, current: () -> Long = { job }) = session.transcribe(whisper, model, directFloats(16), "roar", job, current)
  private fun sayCpuOnly(file: () -> File? = { File("cpu-only.gguf") }) = session.transcribe(cpuOnly, file, directFloats(16), "roar", 1) { 1 }

  @Test fun saysWhereTheLoadedModelRunsAndUsesCpuBeforeAnyLoad() {
    assertEquals("CPU", session.processor)
    say()
    assertEquals("GPU", session.processor)
    sayCpuOnly()
    assertEquals("CPU", session.processor)
  }

  @Test fun loadsOnTheGpuOnceAndKeepsItForTheNextDictation() {
    assertEquals("hello", say())
    assertEquals("hello", say())
    assertEquals(listOf("load", "transcribe 1", "transcribe 1"), gpu.events)
    assertEquals(listOf<String>(), cpu.events)
    assertEquals(listOf("whisper on the GPU"), logs)
  }

  @Test fun theCpuTakesTheModelWhenTheGpuCantLoadIt() {
    gpu.loads = false
    assertEquals("hello", say())
    assertEquals(listOf("load", "transcribe 1"), cpu.events)
  }

  @Test fun aFailedGpuTranscriptionMovesToCpuWithSameAudioAndRetriesGpuNextDictation() {
    gpu.heard = null
    cpu.heard = "from-cpu".toByteArray()
    assertEquals("from-cpu", say(job = 1))
    assertEquals("CPU", session.processor)
    assertFalse(session.fellBack) // NPU was not the first route
    assertEquals(listOf("load", "transcribe 1", "free 1"), gpu.events)
    assertEquals(listOf("load", "transcribe 1"), cpu.events)

    // Next dictation retries non-Vulkan GPU again.
    gpu.heard = "again".toByteArray()
    assertEquals("again", say(job = 2))
    assertEquals("GPU", session.processor)
    assertEquals(listOf("load", "transcribe 1", "free 1", "load", "transcribe 2"), gpu.events)
    assertEquals(listOf("load", "transcribe 1", "free 1"), cpu.events)
  }

  @Test fun whenTheLastRouteFailsTranscribeThrowsAndFreesTheModel() {
    gpu.heard = null
    cpu.heard = null
    val e = assertThrows(EngineError::class.java) { say() }
    assertEquals("failed", e.code)
    assertEquals("Transcription failed (graph_failed)", e.message)
    assertNull(session.loaded)
    gpu.heard = "again".toByteArray()
    assertEquals("again", say())
    assertEquals(listOf("load", "transcribe 1", "free 1", "load", "transcribe 2"), gpu.events)
    assertEquals(listOf("load", "transcribe 1", "free 1"), cpu.events)
  }

  @Test fun aCancelledTranscriptionGivesNothingAndKeepsTheModel() {
    gpu.heard = null
    assertNull(say(job = 1, current = { if ("transcribe 1" in gpu.events) 0 else 1 }))
    session.abort(1)
    assertEquals(listOf("load", "transcribe 1", "abort 1"), gpu.events)
    assertEquals(listOf<String>(), cpu.events)
  }

  @Test fun cancelledWhileTheModelLoadedNothingIsTranscribed() {
    assertNull(say(job = 1, current = { 0 }))
    assertEquals(listOf("load"), gpu.events)
  }

  @Test fun switchingFreesTheModelInMemoryBeforeLoadingTheOther() {
    say()
    assertEquals(whisper, session.loaded)
    sayCpuOnly(); sayCpuOnly()
    assertEquals(cpuOnly, session.loaded)
    assertEquals(listOf("load", "transcribe 1", "free 1"), gpu.events)
    assertEquals(listOf("load", "transcribe 1", "transcribe 1"), cpu.events) // cpu-only never on the GPU
    assertEquals(listOf("cpu-only.gguf"), cpu.files)
    say()
    assertEquals("free 1", cpu.events.last())
    assertEquals(listOf("load", "transcribe 2"), gpu.events.takeLast(2))
  }

  @Test fun onlyModelsWithPromptGetTheHints() {
    say(); sayCpuOnly()
    assertEquals(listOf<String?>("roar"), gpu.hints)
    assertEquals(listOf<String?>(null), cpu.hints)
  }

  @Test fun aModelThatIsntOnThePhoneLeavesTheOneInMemoryLoaded() {
    say()
    assertEquals("noModel", assertThrows(EngineError::class.java) { sayCpuOnly { null } }.code)
    assertEquals(whisper, session.loaded)
    say()
    assertEquals(1, gpu.files.size)
  }

  @Test fun nothingLoadedMeansNothingToAbortOrFree() {
    session.abort(1)
    session.free()
    assertEquals(listOf<String>(), gpu.events + cpu.events)
  }

  @Test fun noModelFileOrNoEngineThatLoadsItSaysWhy() {
    assertEquals("noModel", assertThrows(EngineError::class.java) { session.transcribe(whisper, { null }, directFloats(1), null, 1) { 1 } }.code)
    gpu.loads = false; cpu.loads = false
    assertEquals("load", assertThrows(EngineError::class.java) { say() }.code)
    cpu.oom = true
    assertEquals("memory", assertThrows(EngineError::class.java) { say() }.code)
  }
}
