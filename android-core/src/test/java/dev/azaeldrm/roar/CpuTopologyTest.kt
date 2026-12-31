package dev.azaeldrm.roar

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.File
import java.nio.file.Files

class CpuTopologyTest {

  private fun writeMetric(root: File, relPath: String, values: LongArray) {
    values.forEachIndexed { idx, v ->
      val f = File(root, "cpu$idx/$relPath")
      f.parentFile.mkdirs()
      f.writeText("$v\n")
    }
  }

  @Test
  fun probesCpuinfoScalingCapacityInPriorityOrderWithoutMixing() {
    val base = Files.createTempDirectory("roar-cpu-topo").toFile()
    try {
      val s24Freqs = longArrayOf(2265600, 2265600, 2956800, 2956800, 3148800, 3148800, 3148800, 3398400)
      val s24Scaling = longArrayOf(1800000, 1800000, 1824000, 1824000, 1824000, 1824000, 1824000, 2600000)
      val s24Caps = longArrayOf(256, 256, 512, 512, 512, 512, 512, 1024)

      // 1. cpuinfo_max_freq wins when all 8 cores are readable.
      val d1 = File(base, "c1")
      writeMetric(d1, "cpufreq/cpuinfo_max_freq", s24Freqs)
      writeMetric(d1, "cpu_capacity", s24Caps)
      val p1 = CpuTopology.probeFrom(d1, 8)
      assertEquals("cpuinfo_max_freq", p1.source)
      assertArrayEquals(s24Freqs, p1.metrics)
      assertEquals(6, Core.threadsFor(p1.metrics, 8))

      // 2. Partial cpuinfo_max_freq is rejected (no mixing); falls back to scaling_max_freq.
      val d2 = File(base, "c2")
      writeMetric(d2, "cpufreq/cpuinfo_max_freq", s24Freqs.copyOf(4))
      writeMetric(d2, "cpufreq/scaling_max_freq", s24Scaling)
      writeMetric(d2, "cpu_capacity", s24Caps)
      val p2 = CpuTopology.probeFrom(d2, 8)
      assertEquals("scaling_max_freq", p2.source)
      assertArrayEquals(s24Scaling, p2.metrics)
      assertEquals(6, Core.threadsFor(p2.metrics, 8))

      // 3. Both cpufreq files absent/denied -> falls back to world-readable cpu_capacity -> 6 threads.
      val d3 = File(base, "c3")
      writeMetric(d3, "cpu_capacity", s24Caps)
      val p3 = CpuTopology.probeFrom(d3, 8)
      assertEquals("cpu_capacity", p3.source)
      assertArrayEquals(s24Caps, p3.metrics)
      assertEquals(6, Core.threadsFor(p3.metrics, 8))

      // 4. Zero/invalid metric rejects that source; all denied returns empty and threadsFor falls back to cores/2 = 4.
      val d4 = File(base, "c4")
      writeMetric(d4, "cpu_capacity", longArrayOf(0, 256, 512, 512, 512, 512, 512, 1024))
      val p4 = CpuTopology.probeFrom(d4, 8)
      assertEquals("none", p4.source)
      assertEquals(0, p4.metrics.size)
      assertEquals(4, Core.threadsFor(p4.metrics, 8))

      // 5. Missing root directory -> empty, threadsFor(&[], 8) == 4.
      val p5 = CpuTopology.probeFrom(File(base, "missing"), 8)
      assertEquals("none", p5.source)
      assertEquals(0, p5.metrics.size)
      assertEquals(4, Core.threadsFor(p5.metrics, 8))
    } finally {
      base.deleteRecursively()
    }
  }
}
