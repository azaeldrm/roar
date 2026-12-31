package dev.azaeldrm.roar

import java.io.File
import java.nio.FloatBuffer
import java.nio.file.Files
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class RoutingAndCrashGuardTest {
  private fun withTempDir(block: (File) -> Unit) {
    val dir = Files.createTempDirectory("roar-guard-test-").toFile()
    try { block(dir) } finally { dir.deleteRecursively() }
  }

  // ─── 1. Route order across every phone class and every model ───

  @Test fun routeOrderMatchesEveryPhoneClassAndModel() {
    // Every built-in model takes the same routes, except that Parakeet's decoder never goes to the GPU.
    for (m in ModelPin.all) {
      val split = if (m.npuDecoder == NpuDecoder.VULKAN) listOf(RouteKind.HEXAGON_VULKAN) else emptyList()
      // NPU phone (Snapdragon 8 Gen 3 with Vulkan 1.2):
      assertEquals(
        split + listOf(RouteKind.HEXAGON_CPU, RouteKind.VULKAN, RouteKind.CPU),
        ModelPin.routeOrder(m, npuUsable = true, vulkanUsable = true),
      )
      // NPU phone when Vulkan is broken or missing: Hexagon+CPU stays allowed.
      assertEquals(
        listOf(RouteKind.HEXAGON_CPU, RouteKind.CPU),
        ModelPin.routeOrder(m, npuUsable = true, vulkanUsable = false),
      )
      // No NPU, a GPU that passes VulkanTier (Adreno with Vulkan 1.2+, Mali Valhall with 1.1+):
      assertEquals(
        listOf(RouteKind.VULKAN, RouteKind.CPU),
        ModelPin.routeOrder(m, npuUsable = false, vulkanUsable = true),
      )
      // No NPU and Vulkan too old, turned off by the crash guard, or x86_64:
      assertEquals(
        listOf(RouteKind.CPU),
        ModelPin.routeOrder(m, npuUsable = false, vulkanUsable = false),
      )
    }

    // Custom models: npu=false / gpu="none" / gpu="opencl" / gpu="vulkan"
    val customCpuOnly = ModelValidation.toPin(CustomModel("c-cpu", "whisper", url = "https://example.com/a.gguf", sha256 = "a".repeat(64), npu = false, gpu = "none"))
    assertEquals(listOf(RouteKind.CPU), ModelPin.routeOrder(customCpuOnly, npuUsable = true, vulkanUsable = true))
    assertTrue(ModelPin.encodesOnCpu(customCpuOnly, npuUsable = true, vulkanUsable = true))

    val customNpuNoGpu = ModelValidation.toPin(CustomModel("c-npu", "cohere", url = "https://example.com/b.gguf", sha256 = "b".repeat(64), npu = true, gpu = "none"))
    assertEquals(
      listOf(RouteKind.HEXAGON_VULKAN, RouteKind.HEXAGON_CPU, RouteKind.CPU),
      ModelPin.routeOrder(customNpuNoGpu, npuUsable = true, vulkanUsable = true),
    )
    assertEquals(listOf(RouteKind.CPU), ModelPin.routeOrder(customNpuNoGpu, npuUsable = false, vulkanUsable = true))

    val customParakeet = ModelValidation.toPin(CustomModel("c-parakeet", "parakeet", url = "https://example.com/p.gguf", sha256 = "d".repeat(64)))
    assertEquals(
      listOf(RouteKind.HEXAGON_CPU, RouteKind.VULKAN, RouteKind.CPU),
      ModelPin.routeOrder(customParakeet, npuUsable = true, vulkanUsable = true),
    )
    val parakeetNoNpu = ModelValidation.toPin(CustomModel("c-parakeet", "parakeet", url = "https://example.com/p.gguf", sha256 = "d".repeat(64), npu = false))
    assertEquals(listOf(RouteKind.VULKAN, RouteKind.CPU), ModelPin.routeOrder(parakeetNoNpu, npuUsable = true, vulkanUsable = true))

    // The deprecated gpu="opencl" is the same model as gpu="vulkan".
    fun customGpu(gpu: String) = ModelValidation.toPin(CustomModel("c-gpu", "whisper", url = "https://example.com/c.gguf", sha256 = "c".repeat(64), gpu = gpu))
    assertEquals(customGpu("vulkan"), customGpu("opencl"))
    assertEquals(listOf(RouteKind.VULKAN, RouteKind.CPU), ModelPin.routeOrder(customGpu("opencl"), npuUsable = false, vulkanUsable = true))
  }

  // ─── 6. Crash guard with real files + Session integration ───

  @Test fun crashGuardAllowsOneUnfinishedTryDisablesAfterTwoReEnablesOnTagChangeAndClearsOnSuccessOrCleanFailure() = withTempDir { dir ->
    val marker = File(dir, "vulkan-guard")

    // Process 1: before first Vulkan load writes count=1; process crashes without finishing.
    val p1 = VulkanCrashGuard(marker, "100:1000:fp-a")
    assertFalse(p1.isDisabled())
    assertTrue(p1.beforeVulkanTry())
    assertTrue(marker.isFile)
    // Calling beforeVulkanTry again while try is still active does NOT bump count to 2.
    assertTrue(p1.beforeVulkanTry())
    assertEquals("1", marker.readLines()[0])

    // Process 2 (same tag): 1 unfinished try is still allowed (could be user closing app).
    val p2 = VulkanCrashGuard(marker, "100:1000:fp-a")
    assertFalse(p2.isDisabled())
    assertTrue(p2.beforeVulkanTry())
    assertEquals("2", marker.readLines()[0])
    // Process 2 also crashes!

    // Process 3 (same tag): 2 unfinished tries in a row -> Vulkan is disabled!
    val p3 = VulkanCrashGuard(marker, "100:1000:fp-a")
    assertTrue(p3.isDisabled())
    assertFalse(p3.beforeVulkanTry())
    assertTrue(marker.isFile) // marker kept so Process 4 stays off too

    // Process 4 (app version or Build.FINGERPRINT changed): re-enabled!
    val p4 = VulkanCrashGuard(marker, "101:2000:fp-b")
    assertFalse(p4.isDisabled())
    assertTrue(p4.beforeVulkanTry())
    assertEquals("1", marker.readLines()[0])
    // First successful Vulkan run removes the marker.
    p4.onVulkanSuccess()
    assertFalse(marker.exists())

    // Clean failure also removes the marker.
    val p5 = VulkanCrashGuard(marker, "101:2000:fp-b")
    assertTrue(p5.beforeVulkanTry())
    assertTrue(marker.isFile)
    p5.onVulkanCleanFailure()
    assertFalse(marker.exists())
  }
}
