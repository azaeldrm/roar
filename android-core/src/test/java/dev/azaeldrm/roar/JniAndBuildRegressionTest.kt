package dev.azaeldrm.roar

import java.io.File
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Regression tests for the unified pure-Rust `libroar.so` layout, multi-gen Hexagon DSP skeleton packaging
 * (`libroar_dsp_skel_v{73,75,79}.so`), Gradle Cargo/Hexagon build script, and ProGuard JNI rules.
 */
class JniAndBuildRegressionTest {
  private fun repoRoot(): File {
    var dir = File(System.getProperty("user.dir")).absoluteFile
    while (dir.parentFile != null) {
      if (File(dir, "engine/Cargo.toml").isFile && File(dir, "android-core/gradle/roar-native.gradle").isFile) {
        return dir
      }
      dir = dir.parentFile
    }
    error("Could not locate repo root from ${System.getProperty("user.dir")}")
  }

  @Test fun librariesKtLoadsOnlyUnifiedLibroarSoWithoutGgmlEnvVars() {
    val root = repoRoot()
    val libsKt = File(root, "android-core/src/main/java/dev/azaeldrm/roar/Libraries.kt").readText()
    val guardKt = File(root, "android-core/src/main/java/dev/azaeldrm/roar/VulkanCrashGuard.kt").readText()
    val rules = File(root, "android-core/consumer-rules.pro").readText()

    assertTrue(libsKt.contains("System.loadLibrary(\"roar\")"))
    assertFalse("Libraries.kt must not load libroar_vulkan.so", libsKt.contains("roar_vulkan"))
    assertFalse("Libraries.kt must not load libroar_hexagon.so", libsKt.contains("roar_hexagon"))
    assertFalse("Libraries.kt must not set GGML_VK_* env vars", libsKt.contains("GGML_VK_"))
    assertFalse("VulkanCrashGuard.kt must not reference GGML_VK_* env vars", guardKt.contains("GGML_VK_"))
    assertTrue(
      "SpeechVulkan must pass pipelineCacheDir and lowPriority directly to nativeLoad",
      libsKt.contains("nativeLoad(file: String, threads: Int, pipelineCacheDir: String?, lowPriority: Boolean): Long"),
    )
    assertTrue(
      "SpeechHexagon must keep gpuDecoder and dspLibDir parameters in nativeLoad",
      libsKt.contains("nativeLoad(file: String, threads: Int, gpuDecoder: Boolean, dspLibDir: String?): Long"),
    )

    for (cls in listOf("Core", "SpeechCpu", "SpeechVulkan", "SpeechHexagon")) {
      assertTrue("consumer-rules.pro must keep $cls native methods", rules.contains("dev.azaeldrm.roar.$cls"))
    }
    assertFalse("consumer-rules.pro must not mention libroar_vulkan.so", rules.contains("libroar_vulkan.so"))
    assertFalse("consumer-rules.pro must not mention libroar_hexagon.so", rules.contains("libroar_hexagon.so"))
  }

  @Test fun dspAssetsUseMultiGenSkeletonsWithWorldReadablePermissions() {
    val root = repoRoot()
    val dspKt = File(root, "android-core/src/main/java/dev/azaeldrm/roar/DspAssets.kt").readText()

    for (name in listOf("libroar_dsp_skel_v73.so", "libroar_dsp_skel_v75.so", "libroar_dsp_skel_v79.so")) {
      assertTrue("DspAssets.kt must include $name", dspKt.contains(name))
    }
    assertFalse("DspAssets.kt must not reference libggml-htp-v75.so", dspKt.contains("libggml-htp-v75.so"))
    assertTrue(
      "DspAssets.kt must mark extracted skeletons world-readable for FastRPC daemon",
      dspKt.contains("tmp.setReadable(true, false)"),
    )
    assertTrue(
      "DspAssets.kt must mark target directory world-readable and executable",
      dspKt.contains("targetDir.setReadable(true, false)") && dspKt.contains("targetDir.setExecutable(true, false)"),
    )
  }

  @Test fun roarNativeGradleUsesCargoAndMultiGenDspBuildWithoutCmake() {
    val root = repoRoot()
    val gradleText = File(root, "android-core/gradle/roar-native.gradle").readText()

    assertFalse("roar-native.gradle must not invoke externalNativeBuild cmake", gradleText.contains("externalNativeBuild"))
    assertFalse("roar-native.gradle must not reference libroar_vulkan.so", gradleText.contains("libroar_vulkan.so"))
    assertFalse("roar-native.gradle must not reference libroar_hexagon.so", gradleText.contains("libroar_hexagon.so"))
    assertFalse("roar-native.gradle must not reference libggml-htp-v75.so", gradleText.contains("libggml-htp-v75.so"))

    assertTrue("roar-native.gradle must define BuildRustAndroidLibsTask", gradleText.contains("class BuildRustAndroidLibsTask"))
    assertTrue("roar-native.gradle must define BuildHexagonDspAssetsTask", gradleText.contains("class BuildHexagonDspAssetsTask"))
    assertTrue("roar-native.gradle must remap build paths via --remap-path-prefix", gradleText.contains("--remap-path-prefix="))
    assertTrue("roar-native.gradle must call build_dsp.sh for v73/v75/v79", gradleText.contains("build_dsp.sh") && gradleText.contains("\"v73\", \"v75\", \"v79\""))
    assertTrue("roar-native.gradle must support -ProarHexagon opt-out", gradleText.contains("roarHexagon"))
    assertTrue("roar-native.gradle must support -ProarHexagonToolchain override", gradleText.contains("roarHexagonToolchain"))
    assertTrue("roar-native.gradle must support prebuilt mode", gradleText.contains("StagePrebuiltJniLibsTask") && gradleText.contains("StagePrebuiltDspAssetTask"))
    assertTrue("roar-native.gradle must use per-build-type hexagon-dsp dir", gradleText.contains("hexagon-dsp/\${buildTypeName}"))
    assertTrue("roar-native.gradle must strip built Rust libraries", gradleText.contains("llvm-strip"))
    assertTrue("roar-native.gradle must preserve attribution staging", gradleText.contains("StageRoarAttributionTask"))
  }

  @Test fun jvmGradlePointsToRustHostLibrary() {
    val root = repoRoot()
    val jvmGradle = File(root, "jvm/build.gradle.kts").readText()

    assertFalse("jvm/build.gradle.kts must not point to CMake libroar_core_jni.so", jvmGradle.contains("libroar_core_jni.so"))
    assertTrue("jvm/build.gradle.kts must point to engine/target/release", jvmGradle.contains("../engine/target/release/"))
    assertTrue("jvm/build.gradle.kts error must mention cargo build --features jni", jvmGradle.contains("--features jni"))
  }

  @Test fun rustAbiCrateDeclaresJniFeatureAndVersionScript() {
    val root = repoRoot()
    val cargoToml = File(root, "engine/crates/roar-abi/Cargo.toml").readText()
    val buildRs = File(root, "engine/crates/roar-abi/build.rs").readText()
    val jniEntry = File(root, "engine/crates/roar-abi/src/jni.rs")
    val jniDir = File(root, "engine/crates/roar-abi/src/jni")

    assertTrue("roar-abi Cargo.toml must declare jni feature", cargoToml.contains("jni = []"))
    assertTrue("roar-abi build.rs must use -Wl,-Bsymbolic", buildRs.contains("-Wl,-Bsymbolic"))
    assertTrue("roar-abi build.rs must align Android ELF to 16 KB pages", buildRs.contains("max-page-size=16384"))
    assertTrue("roar-abi must contain src/jni.rs or src/jni/", jniEntry.isFile || jniDir.isDirectory)
  }
}
