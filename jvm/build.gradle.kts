import java.io.File

plugins {
  kotlin("jvm") version "2.2.20"
}

repositories { mavenCentral() }

kotlin {
  jvmToolchain(17)
  compilerOptions { allWarningsAsErrors = true }
}

// Pure-Kotlin files with zero android.* imports (shared engine contract, JNI bridge, model stores, audio helpers).
val pure = listOf(
  "Catalog.kt",
  "Contract.kt",
  "Core.kt",
  "CpuTopology.kt",
  "RoarEngine.kt",
  "RoarWav.kt",
  "LiveSessionRunner.kt",
  "ModelPin.kt",
  "VulkanCrashGuard.kt",
  "VulkanGpu.kt",
  "DspAssets.kt",
  "Shown.kt",
  "Wav.kt",
  "Speech.kt",
  "ModelDownload.kt",
  "CustomModel.kt",
  "ModelValidation.kt",
  "ModelRegistry.kt",
  "RecorderLoop.kt",
)

sourceSets {
  main { kotlin { srcDir("../android-core/src/main/java/dev/azaeldrm/roar"); include(pure) } }
  test { kotlin.srcDir("../android-core/src/test/java") }
}

dependencies {
  testImplementation("junit:junit:4.13.2")
}

val osName = System.getProperty("os.name").lowercase()
val defaultRustLibName = when {
  osName.contains("mac") || osName.contains("darwin") -> "libroar.dylib"
  osName.contains("win") -> "roar.dll"
  else -> "libroar.so"
}

val coreJniLib = (System.getProperty("roar.core.library")?.takeIf { it.isNotBlank() }
  ?: providers.gradleProperty("roar.core.library").orNull?.takeIf { it.isNotBlank() })
  ?.let { File(it) }
  ?: layout.projectDirectory.file("../engine/target/release/$defaultRustLibName").asFile

tasks.test {
  // So a change in the Rust engine runs the tests again instead of reporting them up to date.
  inputs.files(coreJniLib)
  doFirst {
    if (!coreJniLib.isFile) {
      throw GradleException(
        "Missing native JNI library: ${coreJniLib.absolutePath}. " +
          "Build it first with: cargo build --manifest-path engine/Cargo.toml -p roar-abi --release --features jni"
      )
    }
  }
  systemProperty("roar.core.library", coreJniLib.absolutePath)
  testLogging { events("passed", "skipped", "failed"); showStandardStreams = false; exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL }
}
