import java.io.File

plugins {
  kotlin("jvm") version "2.2.20"
}

repositories { mavenCentral() }

kotlin {
  jvmToolchain(17)
  compilerOptions { allWarningsAsErrors = true }
}

// The files with no Android in them: generated catalog, JNI core bridge, model pins, DSP asset helper,
// what Settings shows, WAV/speech wrappers, model session, and pure lifecycle coordinators.
val pure = listOf(
  "Catalog.kt",
  "Core.kt",
  "ModelPin.kt",
  "VulkanCrashGuard.kt",
  "VulkanGpu.kt",
  "DspAssets.kt",
  "Shown.kt",
  "Wav.kt",
  "Speech.kt",
  "Session.kt",
  "ModelDownload.kt",
  "CustomModel.kt",
  "ModelValidation.kt",
  "ModelRegistry.kt",
  "SpeechWorker.kt",
  "RecorderLoop.kt",
  "RoarLifecycle.kt",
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
