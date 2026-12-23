package dev.azaeldrm.roar

import java.io.File
import java.nio.file.Files
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Regression tests for JNI native safety (AND-05, AND-08) and Hexagon DSP asset incremental build/staging (AND-09).
 */
class JniAndBuildRegressionTest {
  private fun repoRoot(): File {
    var dir = File(System.getProperty("user.dir")).absoluteFile
    while (dir.parentFile != null) {
      if (File(dir, "android-core/src/main/cpp/engine_jni.cpp").isFile) return dir
      dir = dir.parentFile
    }
    error("Could not locate repo root from ${System.getProperty("user.dir")}")
  }

  private fun jdkIncludeDir(): File {
    val home = File(System.getProperty("java.home"))
    val candidates = listOf(File(home, "include"), File(home.parentFile, "include"))
    return candidates.firstOrNull { File(it, "jni.h").isFile }
      ?: error("Could not locate jni.h under ${home.absolutePath}")
  }

  private fun findCmake(): Pair<String, String?> {
    val sdks = listOfNotNull(
      System.getenv("ANDROID_HOME"),
      System.getenv("ANDROID_SDK_ROOT"),
      File(System.getProperty("user.home"), "Android/Sdk").path,
    ).distinct()
    val candidates = mutableListOf("cmake")
    for (sdk in sdks) {
      val cmakeRoot = File(sdk, "cmake")
      if (!cmakeRoot.isDirectory) continue
      cmakeRoot.listFiles()?.sortedByDescending { it.name }?.forEach { v ->
        val bin = File(v, "bin/cmake")
        if (bin.canExecute()) candidates += bin.absolutePath
      }
    }
    for (c in candidates) {
      val ok = runCatching {
        val p = ProcessBuilder(c, "--version").redirectErrorStream(true).start()
        p.waitFor() == 0
      }.getOrDefault(false)
      if (ok) {
        val f = File(c)
        return c to if (f.isAbsolute) f.parent else null
      }
    }
    error("Could not find cmake on PATH or in Android SDK")
  }

  private fun runCmd(workDir: File, vararg cmd: String, extraPathDir: String? = null): Pair<Int, String> {
    val pb = ProcessBuilder(*cmd).directory(workDir).redirectErrorStream(true)
    if (extraPathDir != null) {
      val cur = pb.environment()["PATH"].orEmpty()
      pb.environment()["PATH"] = if (cur.isEmpty()) extraPathDir else "$extraPathDir${File.pathSeparator}$cur"
    }
    val proc = pb.start()
    val out = proc.inputStream.bufferedReader().readText()
    val rc = proc.waitFor()
    return rc to out
  }

  private fun withTempDir(prefix: String, block: (File) -> Unit) {
    val dir = Files.createTempDirectory(prefix).toFile()
    try {
      block(dir)
    } finally {
      dir.deleteRecursively()
    }
  }

  // ─── AND-05: engine_jni.cpp must register no static destructors (__cxa_atexit) ───

  @Test fun engineJniHasNoStaticDestructors() = withTempDir("roar-and05-") { tmp ->
    val root = repoRoot()
    val jniInc = jdkIncludeDir()
    val mdInc = listOf("linux", "darwin", "win32").map { File(jniInc, it) }.firstOrNull { it.isDirectory } ?: jniInc
    val obj = File(tmp, "engine_jni.o")
    val (rc, out) = runCmd(
      tmp,
      "c++", "-std=c++17", "-Wall", "-Wextra",
      "-I${jniInc.absolutePath}",
      "-I${mdInc.absolutePath}",
      "-I${File(root, "core/include").absolutePath}",
      "-c", File(root, "android-core/src/main/cpp/engine_jni.cpp").absolutePath,
      "-o", obj.absolutePath,
    )
    assertEquals("Failed to compile engine_jni.cpp:\n$out", 0, rc)
    val (nmRc, nmOut) = runCmd(tmp, "nm", "-u", obj.absolutePath)
    assertEquals("nm failed:\n$nmOut", 0, nmRc)
    assertFalse(
      "engine_jni.cpp must not register static destructors (__cxa_atexit):\n$nmOut",
      nmOut.contains("__cxa_atexit"),
    )
  }

  // ─── AND-08: GetStringUTFChars null return + bad_alloc converted to OutOfMemoryError across JNI boundaries ───

  @Test fun jniGuardsPendingGetStringUtfCharsExceptionAndBadAlloc() = withTempDir("roar-and08-") { tmp ->
    val root = repoRoot()
    val jniInc = jdkIncludeDir()
    val mdInc = listOf("linux", "darwin", "win32").map { File(jniInc, it) }.firstOrNull { it.isDirectory } ?: jniInc
    val harness = File(tmp, "jni_safety_test.cpp")
    harness.writeText(
      """
      #include <jni.h>
      #include <atomic>
      #include <cassert>
      #include <cstdint>
      #include <cstdio>
      #include <cstdlib>
      #include <cstring>
      #include <new>
      #include <string>

      #include "roar.h"

      // Controllable operator new failure to test std::bad_alloc conversion across JNI entry points.
      static std::atomic<int> g_fail_alloc_at{0};
      void *operator new(std::size_t sz) {
          int cur = g_fail_alloc_at.load(std::memory_order_relaxed);
          if (cur > 0) {
              if (g_fail_alloc_at.fetch_sub(1, std::memory_order_relaxed) == 1) {
                  throw std::bad_alloc();
              }
          }
          void *p = std::malloc(sz ? sz : 1);
          if (!p) throw std::bad_alloc();
          return p;
      }
      void operator delete(void *p) noexcept { std::free(p); }
      void operator delete(void *p, std::size_t) noexcept { std::free(p); }

      // Stub roar_* C API symbols referenced by engine_jni.cpp and core_jni.cpp.
      static int g_transcribe_calls = 0;
      extern "C" {
      roar_canceller *roar_canceller_create(void) { return reinterpret_cast<roar_canceller *>(0x1); }
      void roar_cancel(roar_canceller *, int64_t) {}
      void roar_engine_params_init_sized(roar_engine_params *p, size_t sz) { std::memset(p, 0, sz); p->struct_size = sz; }
      roar_status roar_engine_load(const roar_engine_params *, roar_engine **, const char **) { return ROAR_ERR_LOAD; }
      void roar_engine_free(roar_engine *) {}
      void roar_run_params_init(roar_run_params *p) { std::memset(p, 0, sizeof(*p)); }
      roar_status roar_transcribe(roar_engine *, const float *, size_t, const roar_run_params *, roar_result **out) {
          g_transcribe_calls++;
          *out = nullptr;
          return ROAR_OK;
      }
      roar_timings roar_result_timings(const roar_result *) { return roar_timings{}; }
      const char *roar_result_detail(const roar_result *) { return "ok"; }
      const char *roar_result_language(const roar_result *) { return "en"; }
      const char *roar_result_text(const roar_result *) { return "ok"; }
      void roar_result_free(roar_result *) {}
      const char *roar_status_name(roar_status) { return "ok"; }

      void roar_chunker_params_init(roar_chunker_params *p) { std::memset(p, 0, sizeof(*p)); }
      roar_chunker *roar_chunker_create(const roar_chunker_params *) { return nullptr; }
      void roar_chunker_free(roar_chunker *) {}
      int32_t roar_chunker_feed(roar_chunker *, const int16_t *, int32_t, int32_t, double, roar_piece *) { return 0; }
      void roar_block_init(roar_block *b) { std::memset(b, 0, sizeof(*b)); }
      roar_status roar_chunker_capture(roar_chunker *, const int16_t *, int32_t, int32_t, roar_block *) { return ROAR_OK; }
      void roar_finish_init(roar_finish *f) { std::memset(f, 0, sizeof(*f)); }
      roar_status roar_chunker_finish(roar_chunker *, const int16_t *, int32_t, roar_finish *) { return ROAR_OK; }
      int32_t roar_chunker_speech_span(const roar_chunker *, int32_t, int32_t *, int32_t *) { return 0; }
      char *roar_chunker_describe(const roar_chunker *) { return nullptr; }
      void roar_string_free(char *) {}
      roar_status roar_pcm16_to_float(const int16_t *, int32_t, int32_t, float *, size_t) { return ROAR_OK; }
      roar_status roar_split(const float *, size_t, int32_t, roar_pieces **) { return ROAR_OK; }
      int32_t roar_pieces_count(const roar_pieces *) { return 0; }
      roar_status roar_pieces_get(const roar_pieces *, int32_t, roar_piece *, const float **, size_t *) { return ROAR_OK; }
      void roar_pieces_free(roar_pieces *) {}
      char *roar_merge_texts(const char *, const char *, int32_t, const char *) { return nullptr; }
      int64_t roar_wav_samples(const uint8_t *, size_t, char *, size_t) { return 0; }
      roar_status roar_wav_read(const uint8_t *, size_t, float *, size_t, char *, size_t) { return ROAR_OK; }
      size_t roar_wav_size_pcm16(size_t count) { return 44 + count * 2; }
      roar_status roar_wav_write_pcm16(const float *, size_t, uint8_t *, size_t) { return ROAR_OK; }
      int32_t roar_threads_for(const int64_t *, int32_t, int32_t) { return 4; }

      JNIEXPORT jbyteArray JNICALL Java_dev_azaeldrm_roar_SpeechCpu_nativeTranscribe(
          JNIEnv *, jobject, jlong, jobject, jint, jbyteArray, jstring, jlong);
      JNIEXPORT jbyteArray JNICALL Java_dev_azaeldrm_roar_Core_wavEncode(JNIEnv *, jobject, jobject, jint);
      JNIEXPORT jbyteArray JNICALL Java_dev_azaeldrm_roar_Core_mergeTexts(
          JNIEnv *, jobject, jbyteArray, jbyteArray, jboolean, jbyteArray);
      JNIEXPORT jint JNICALL Java_dev_azaeldrm_roar_Core_threadsFor(JNIEnv *, jobject, jlongArray, jint);
      }

      // Mock JNIEnv state.
      static bool g_exc_pending = false;
      static char g_last_exc_cls[128] = {};
      static bool g_fail_utf_chars = false;
      static int g_release_utf_calls = 0;
      static float g_pcm_buf[64] = {};

      static void reset_env() {
          g_exc_pending = false;
          g_last_exc_cls[0] = '\0';
          g_fail_utf_chars = false;
          g_release_utf_calls = 0;
          g_transcribe_calls = 0;
          g_fail_alloc_at.store(0);
      }

      static jboolean mock_ExceptionCheck(JNIEnv *) { return g_exc_pending ? JNI_TRUE : JNI_FALSE; }
      static jclass mock_FindClass(JNIEnv *, const char *name) {
          std::strncpy(g_last_exc_cls, name ? name : "", sizeof(g_last_exc_cls) - 1);
          return reinterpret_cast<jclass>(0x2);
      }
      static jint mock_ThrowNew(JNIEnv *, jclass, const char *) {
          g_exc_pending = true;
          return 0;
      }
      static void mock_DeleteLocalRef(JNIEnv *, jobject) {}
      static jlong mock_GetDirectBufferCapacity(JNIEnv *, jobject) { return 64; }
      static void *mock_GetDirectBufferAddress(JNIEnv *, jobject) { return g_pcm_buf; }
      static jsize mock_GetArrayLength(JNIEnv *, jarray) { return 64; }
      static void mock_GetByteArrayRegion(JNIEnv *, jbyteArray, jsize, jsize len, jbyte *buf) {
          std::memset(buf, 'a', static_cast<size_t>(len));
      }
      static void mock_GetLongArrayRegion(JNIEnv *, jlongArray, jsize, jsize len, jlong *buf) {
          std::memset(buf, 0, static_cast<size_t>(len) * sizeof(jlong));
      }
      static const char *mock_GetStringUTFChars(JNIEnv *, jstring, jboolean *) {
          if (g_fail_utf_chars) {
              g_exc_pending = true;
              std::strcpy(g_last_exc_cls, "java/lang/OutOfMemoryError");
              return nullptr;
          }
          return "english-language-tag-long-enough-to-heap-allocate-past-sso";
      }
      static void mock_ReleaseStringUTFChars(JNIEnv *, jstring, const char *) {
          g_release_utf_calls++;
      }

      int main() {
          JNINativeInterface_ table{};
          table.ExceptionCheck = mock_ExceptionCheck;
          table.FindClass = mock_FindClass;
          table.ThrowNew = mock_ThrowNew;
          table.DeleteLocalRef = mock_DeleteLocalRef;
          table.GetDirectBufferCapacity = mock_GetDirectBufferCapacity;
          table.GetDirectBufferAddress = mock_GetDirectBufferAddress;
          table.GetArrayLength = mock_GetArrayLength;
          table.GetByteArrayRegion = mock_GetByteArrayRegion;
          table.GetLongArrayRegion = mock_GetLongArrayRegion;
          table.GetStringUTFChars = mock_GetStringUTFChars;
          table.ReleaseStringUTFChars = mock_ReleaseStringUTFChars;
          JNIEnv env{&table};
          jobject dummy_obj = reinterpret_cast<jobject>(0x10);
          jbyteArray dummy_ba = reinterpret_cast<jbyteArray>(0x20);
          jlongArray dummy_la = reinterpret_cast<jlongArray>(0x30);
          jstring dummy_str = reinterpret_cast<jstring>(0x40);

          // 1. GetStringUTFChars returning nullptr (pending OOM) must return immediately without calling roar_transcribe.
          reset_env();
          g_fail_utf_chars = true;
          jbyteArray r1 = Java_dev_azaeldrm_roar_SpeechCpu_nativeTranscribe(&env, nullptr, 1, dummy_obj, 16, nullptr, dummy_str, 1);
          assert(r1 == nullptr);
          assert(g_exc_pending);
          assert(g_transcribe_calls == 0);

          // 2. std::bad_alloc during lang_str copy in nativeTranscribe must release UTF chars and throw OutOfMemoryError.
          reset_env();
          g_fail_alloc_at.store(1);
          jbyteArray r2 = Java_dev_azaeldrm_roar_SpeechCpu_nativeTranscribe(&env, nullptr, 1, dummy_obj, 16, nullptr, dummy_str, 1);
          assert(r2 == nullptr);
          assert(g_exc_pending);
          assert(std::strcmp(g_last_exc_cls, "java/lang/OutOfMemoryError") == 0);
          assert(g_release_utf_calls == 1);

          // 3. std::bad_alloc in Core_wavEncode throws OutOfMemoryError instead of aborting.
          reset_env();
          g_fail_alloc_at.store(1);
          jbyteArray r3 = Java_dev_azaeldrm_roar_Core_wavEncode(&env, nullptr, dummy_obj, 16);
          assert(r3 == nullptr);
          assert(g_exc_pending);
          assert(std::strcmp(g_last_exc_cls, "java/lang/OutOfMemoryError") == 0);

          // 4. std::bad_alloc in Core_mergeTexts throws OutOfMemoryError instead of aborting.
          reset_env();
          g_fail_alloc_at.store(1);
          jbyteArray r4 = Java_dev_azaeldrm_roar_Core_mergeTexts(&env, nullptr, dummy_ba, dummy_ba, JNI_FALSE, nullptr);
          assert(r4 == nullptr);
          assert(g_exc_pending);
          assert(std::strcmp(g_last_exc_cls, "java/lang/OutOfMemoryError") == 0);

          // 5. std::bad_alloc in Core_threadsFor throws OutOfMemoryError instead of aborting.
          reset_env();
          g_fail_alloc_at.store(1);
          jint r5 = Java_dev_azaeldrm_roar_Core_threadsFor(&env, nullptr, dummy_la, 8);
          assert(r5 == 0);
          assert(g_exc_pending);
          assert(std::strcmp(g_last_exc_cls, "java/lang/OutOfMemoryError") == 0);

          std::puts("JNI_SAFETY_OK");
          return 0;
      }
      """.trimIndent() + "\n"
    )

    val exe = File(tmp, "jni_safety_test")
    val (compileRc, compileOut) = runCmd(
      tmp,
      "c++", "-std=c++17", "-Wall", "-Wextra",
      "-I${jniInc.absolutePath}",
      "-I${mdInc.absolutePath}",
      "-I${File(root, "core/include").absolutePath}",
      harness.absolutePath,
      File(root, "android-core/src/main/cpp/engine_jni.cpp").absolutePath,
      File(root, "android-core/src/main/cpp/core_jni.cpp").absolutePath,
      "-o", exe.absolutePath,
    )
    assertEquals("Failed to compile JNI safety harness:\n$compileOut", 0, compileRc)

    val (runRc, runOut) = runCmd(tmp, exe.absolutePath)
    assertEquals("JNI safety harness failed:\n$runOut", 0, runRc)
    assertTrue("Expected JNI_SAFETY_OK:\n$runOut", runOut.contains("JNI_SAFETY_OK"))
  }

  // ─── AND-09: DSP incremental build + copy follows DSP build + per-build-type Gradle staging ───

  @Test fun hexagonDspCmakeAndGradleStagingSupportIncrementalPerBuildTypeFlavoredBuilds() = withTempDir("roar-and09-") { tmp ->
    val root = repoRoot()
    val cmakeText = File(root, "android-core/src/main/cpp/CMakeLists.txt").readText()
    val dspBlock = cmakeText.substringAfter("ExternalProject_Add(roar_hexagon_dsp")

    assertTrue("roar_hexagon_dsp must specify BUILD_ALWAYS TRUE", dspBlock.contains("BUILD_ALWAYS TRUE"))
    assertTrue(
      "DSP copy step must be attached to roar_hexagon_dsp after build (not roar_hexagon POST_BUILD)",
      dspBlock.contains("ExternalProject_Add_Step(roar_hexagon_dsp") && dspBlock.contains("DEPENDEES build"),
    )
    assertFalse(
      "DSP copy step must not be attached to TARGET roar_hexagon POST_BUILD",
      cmakeText.contains("add_custom_command(TARGET roar_hexagon POST_BUILD"),
    )

    // Verify with a real CMake + Ninja incremental build mirroring CMakeLists.txt that modifying a DSP source
    // updates the staged DSP file when building only the outer library target (even though it does not relink).
    val hasBuildAlways = dspBlock.contains("BUILD_ALWAYS TRUE")
    val hasDspStepCopy = dspBlock.contains("ExternalProject_Add_Step(roar_hexagon_dsp")
    val innerSrc = File(tmp, "dsp-src").apply { mkdirs() }
    val innerData = File(innerSrc, "rt.txt").apply { writeText("v1") }
    File(innerSrc, "CMakeLists.txt").writeText(
      """
      cmake_minimum_required(VERSION 3.22)
      project(fake_dsp NONE)
      add_custom_command(
        OUTPUT "${'$'}{CMAKE_CURRENT_BINARY_DIR}/libggml-htp-v75.so"
        COMMAND "${'$'}{CMAKE_COMMAND}" -E copy "${'$'}{CMAKE_CURRENT_SOURCE_DIR}/rt.txt" "${'$'}{CMAKE_CURRENT_BINARY_DIR}/libggml-htp-v75.so"
        DEPENDS "${'$'}{CMAKE_CURRENT_SOURCE_DIR}/rt.txt"
      )
      add_custom_target(dsp ALL DEPENDS "${'$'}{CMAKE_CURRENT_BINARY_DIR}/libggml-htp-v75.so")
      """.trimIndent() + "\n"
    )
    val outerSrc = File(tmp, "outer-src").apply { mkdirs() }
    val outDir = File(tmp, "staged-out")
    File(outerSrc, "lib.c").writeText("int roar_stub(void) { return 1; }\n")
    File(outerSrc, "CMakeLists.txt").writeText(
      """
      cmake_minimum_required(VERSION 3.22)
      project(fake_outer C)
      include(ExternalProject)
      add_library(roar_hexagon SHARED lib.c)
      ExternalProject_Add(roar_hexagon_dsp
        SOURCE_DIR "${innerSrc.absolutePath}"
        ${if (hasBuildAlways) "BUILD_ALWAYS TRUE" else ""}
        INSTALL_COMMAND ""
        BUILD_BYPRODUCTS <BINARY_DIR>/libggml-htp-v75.so)
      ExternalProject_Get_Property(roar_hexagon_dsp BINARY_DIR)
      ${
        if (hasDspStepCopy) {
          """
          ExternalProject_Add_Step(roar_hexagon_dsp copy_dsp
            COMMAND ${'$'}{CMAKE_COMMAND} -E make_directory "${outDir.absolutePath}"
            COMMAND ${'$'}{CMAKE_COMMAND} -E copy_if_different "${'$'}{BINARY_DIR}/libggml-htp-v75.so" "${outDir.absolutePath}/libggml-htp-v75.so"
            DEPENDEES build
            DEPENDERS install
            ALWAYS TRUE)
          add_dependencies(roar_hexagon roar_hexagon_dsp)
          """.trimIndent()
        } else {
          """
          add_dependencies(roar_hexagon roar_hexagon_dsp)
          add_custom_command(TARGET roar_hexagon POST_BUILD
            COMMAND ${'$'}{CMAKE_COMMAND} -E make_directory "${outDir.absolutePath}"
            COMMAND ${'$'}{CMAKE_COMMAND} -E copy_if_different "${'$'}{BINARY_DIR}/libggml-htp-v75.so" "${outDir.absolutePath}/libggml-htp-v75.so")
          """.trimIndent()
        }
      }
      """.trimIndent() + "\n"
    )

    val (cmakeBin, cmakeDir) = findCmake()
    val buildDir = File(tmp, "outer-build")
    val (cfgRc, cfgOut) = runCmd(tmp, cmakeBin, "-S", outerSrc.absolutePath, "-B", buildDir.absolutePath, "-G", "Ninja", extraPathDir = cmakeDir)
    assertEquals("CMake configure failed:\n$cfgOut", 0, cfgRc)
    val (b1Rc, b1Out) = runCmd(tmp, cmakeBin, "--build", buildDir.absolutePath, "--target", "roar_hexagon", extraPathDir = cmakeDir)
    assertEquals("Initial build failed:\n$b1Out", 0, b1Rc)
    val stagedSo = File(outDir, "libggml-htp-v75.so")
    assertEquals("v1", stagedSo.readText())

    // Edit DSP source (without touching lib.c) and rebuild only roar_hexagon (what AGP builds).
    Thread.sleep(20)
    innerData.writeText("v2-updated")
    val (b2Rc, b2Out) = runCmd(tmp, cmakeBin, "--build", buildDir.absolutePath, "--target", "roar_hexagon", extraPathDir = cmakeDir)
    assertEquals("Incremental build failed:\n$b2Out", 0, b2Rc)
    assertEquals("Incremental rebuild after DSP edit must update staged .so", "v2-updated", stagedSo.readText())

    // Verify roar-native.gradle uses per-build-type DSP dirs and depends only on externalNativeBuild<Variant>.
    val gradleText = File(root, "android-core/gradle/roar-native.gradle").readText()
    assertTrue(
      "roar-native.gradle must configure per-build-type ROAR_HEXAGON_DSP_OUT_DIR",
      gradleText.contains("buildTypes.all") && gradleText.contains("hexagon-dsp/\${bt.name}"),
    )
    assertTrue(
      "stageHexagonDspAsset must read from per-build-type directory",
      gradleText.contains("hexagon-dsp/\${buildTypeName}/libggml-htp-v75.so"),
    )
    assertTrue(
      "stageHexagonDspAsset must depend only on externalNativeBuild<Variant>",
      gradleText.contains("task.dependsOn(\"externalNativeBuild\${suffix}\")"),
    )
    assertFalse(
      "roar-native.gradle must not guess buildCMakeDebug / buildCMakeRelWithDebInfo names",
      gradleText.contains("buildCMakeRelWithDebInfo") || gradleText.contains("buildCMakeDebug"),
    )
  }
}
