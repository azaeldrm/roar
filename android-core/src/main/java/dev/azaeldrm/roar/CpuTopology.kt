package dev.azaeldrm.roar

import java.io.File

internal data class CpuTopologyProbe(
  val metrics: LongArray,
  val source: String,
) {
  override fun equals(other: Any?): Boolean {
    if (this === other) return true
    if (other !is CpuTopologyProbe) return false
    return source == other.source && metrics.contentEquals(other.metrics)
  }

  override fun hashCode(): Int = 31 * metrics.contentHashCode() + source.hashCode()
}

/**
 * Pure-Kotlin Linux/Android sysfs CPU topology probe.
 *
 * Probes `cpu0..cpu{cores-1}` directly without `File.listFiles()` (so SELinux
 * restrictions on listing `/sys/devices/system/cpu` do not hide topology) and
 * tries consistent per-core metric sources in priority order so metrics are
 * never mixed across cores:
 *   1. `cpufreq/cpuinfo_max_freq`
 *   2. `cpufreq/scaling_max_freq`
 *   3. `cpu_capacity` (world-readable ARM EAS capacity)
 */
internal object CpuTopology {
  private val SYSFS_CPU_ROOT = File("/sys/devices/system/cpu")
  private val METRIC_SOURCES = listOf(
    "cpuinfo_max_freq" to "cpufreq/cpuinfo_max_freq",
    "scaling_max_freq" to "cpufreq/scaling_max_freq",
    "cpu_capacity" to "cpu_capacity",
  )

  fun probe(cores: Int = Runtime.getRuntime().availableProcessors()): CpuTopologyProbe =
    probeFrom(SYSFS_CPU_ROOT, cores)

  internal fun probeFrom(cpuRoot: File, cores: Int): CpuTopologyProbe {
    if (cores <= 0) return CpuTopologyProbe(LongArray(0), "none")
    for ((name, relPath) in METRIC_SOURCES) {
      val values = readAllCores(cpuRoot, cores, relPath)
      if (values != null) {
        return CpuTopologyProbe(values, name)
      }
    }
    return CpuTopologyProbe(LongArray(0), "none")
  }

  private fun readAllCores(cpuRoot: File, cores: Int, relPath: String): LongArray? {
    val out = LongArray(cores)
    for (i in 0 until cores) {
      val file = File(cpuRoot, "cpu$i/$relPath")
      val v = runCatching { file.readText().trim().toLong() }.getOrNull() ?: return null
      if (v <= 0L) return null
      out[i] = v
    }
    return out
  }
}
