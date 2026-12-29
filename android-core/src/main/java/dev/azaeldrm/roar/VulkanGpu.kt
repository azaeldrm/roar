package dev.azaeldrm.roar

/** What the Vulkan driver says about the phone's GPU (`vulkan_probe.h` fills it, without opening the GPU). */
internal data class VulkanGpu(
  val vendorId: Int,
  val integrated: Boolean,
  val subgroupSize: Int,
  /** Subgroup arithmetic in compute shaders. */
  val subgroupArithmetic: Boolean,
  /** F16 math and storage. */
  val float16: Boolean,
  val scalarBlockLayout: Boolean,
) {
  val isMali: Boolean get() = vendorId == ARM

  /** Whether roar's Arm Valhall shaders run here: the same test as `device->mali` in core/patches/ggml-vulkan-mali.patch
   * (its cooperative matrix condition never applies on Android: the NDK's glslc can't compile those shaders).
   * A Mali that fails it gets the general shaders, which were 2 to 4 times slower than the CPU on a Mali-G710. */
  val runsMaliShaders: Boolean
    get() = isMali && integrated && subgroupSize == 16 && subgroupArithmetic && float16 && scalarBlockLayout

  companion object {
    const val ARM = 0x13b5

    /** Reads the array `nativeProbeGpu` returns: vendor ID, subgroup size, then flags. */
    fun of(raw: IntArray?): VulkanGpu? {
      if (raw == null || raw.size != 3) return null
      fun flag(bit: Int) = raw[2] and (1 shl bit) != 0
      return VulkanGpu(raw[0], flag(0), raw[1], flag(1), flag(2), flag(3))
    }
  }
}

/** Which Vulkan shaders the phone's GPU is worth using with. */
internal enum class VulkanTier {
  /** Dictation stays off Vulkan. */
  NONE,
  /** Vulkan 1.2+ on a GPU that isn't an Arm Mali. */
  GENERAL,
  /** Vulkan 1.1+ on an Arm Mali that runs roar's Valhall shaders. */
  MALI;

  companion object {
    /** [probe] is asked only where the GPU can be a Mali, so Adreno/Intel devices never dlopen `libvulkan.so`. */
    fun of(abis: List<String>, hasVulkan11: Boolean, hasVulkan12: Boolean, canBeMali: Boolean, probe: () -> VulkanGpu?): VulkanTier {
      if ("arm64-v8a" !in abis || !(hasVulkan11 || hasVulkan12)) return NONE
      val general = if (hasVulkan12) GENERAL else NONE
      if (!canBeMali) return general
      val gpu = probe() ?: return NONE
      return if (!gpu.isMali) general else if (gpu.runsMaliShaders) MALI else NONE
    }
  }
}
