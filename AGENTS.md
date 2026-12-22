# AGENTS.md

`roar`: on-device speech-to-text engine. `core/` (C++17 + C ABI) ← `android-core/` (plain Android library) ← `android/` + `src/` (Expo module and TypeScript SDK).

`npm run check` is the whole gate: model catalog, TypeScript build/typecheck/tests, Expo plugin tests, release APK check tests, Hexagon toolchain script tests, AAR verification tests, release packaging tests, contract tests, policy tests, core C++ tests, and the Kotlin JVM tests (`jvm/`).

## Rules & Invariants

- **Layers:** `core/` never includes JNI, Android, or Expo headers. `android-core/` never mentions Expo or React. `android/` holds only the Expo adapter (enforced by `scripts/repo-policy.test.mjs`).
- **One catalog:** Models, URLs, hashes, sizes, and the `transcribe.cpp`, OpenCL, `llama.cpp`, FastRPC, and LLVM Hexagon toolchain pins live only in `core/models.json`. After editing it run `npm run gen:catalog`, then update `NOTICE`, `LICENSES.md`, and `README.md`, which the policy tests compare with it. Never edit generated files.
- **No proprietary Qualcomm SDK or runtime:** Roar is 100% open source and zero-SDK. Never add proprietary Qualcomm runtimes, headers, prebuilt binaries, or third-party notice fetchers (enforced by `scripts/repo-policy.test.mjs` and `scripts/release-apk-check.sh`).
- **Hexagon NPU default & toolchain:** The zero-SDK Hexagon HTP backend (`libroar_hexagon.so` + `assets/dsp/libggml-htp-v75.so`) is built and enabled by default on `arm64-v8a`. Build the pinned upstream LLVM Hexagon toolchain once with `scripts/build-hexagon-toolchain.sh` (lookup order: `-ProarHexagonToolchain=...`, env `ROAR_HEXAGON_TOOLCHAIN`, `<roar>/.local/toolchain/llvm-hmx/build`), or opt out for CPU+GPU-only builds with `-ProarHexagon=false`. `npm run check`, Gradle sync, JVM tests, and `x86_64`-only builds need no LLVM toolchain.
- **C ABI (`core/include/`):** Nothing throws across it. Add struct fields only at the end, behind `struct_size`.
- **Pure Kotlin:** The classes compiled by `jvm/` must never import Android SDK classes, so their tests run without Android. They call the real C++ core through a host build of `core_jni.cpp`.
- **Native contract:** Every `Function`, `AsyncFunction`, `Event`, and error code in `android/src/main/java/dev/azaeldrm/roar/RoarVoiceModule.kt` must match `src/native.ts` and `src/testing/mock.ts` (enforced by `scripts/native-contract.test.mjs`).
- **Three native libraries & C ABI:** `libroar.so`, `libroar_opencl.so`, and `libroar_hexagon.so` stay separate (with `libggml-htp-v75.so` packaged under `assets/dsp/`, not `jniLibs`), so a phone never loads OpenCL or Hexagon libraries it doesn't need. On Android, `libroar.so` exports every `roar_*` function from `core/include/roar.h` plus JNI symbols (giving C/C++ callers the CPU engine), while `libroar_opencl.so` and `libroar_hexagon.so` export only JNI symbols. `core/cmake/check-imports.cmake` limits what each may import and export.
- **Version source:** `package.json` is the single version source; `android-core/build.gradle` and `android/build.gradle` read it (overridable via `-ProarVersion`) and never hardcode a version string.
- **Prebuilt binaries never in git:** `android-core/prebuilt/` is gitignored and populated only in staged release tarballs (`roar-<ver>.tgz`). No prebuilt or native binaries are tracked in git (except `gradle-wrapper.jar`).
- **Release scripts & Gradle daemons:** `scripts/build-aar.sh`, `scripts/verify-aar.sh`, `scripts/package-release.sh`, and `scripts/consumer-smoke.sh` build, verify, package, and smoke-test releases. Always run `./gradlew ... --no-daemon` in scripts and workflows, and never call `./gradlew --stop` from scripts or workflows.
- **No static destructors in native code** for mutexes or global runtime state, so process teardown cannot abort after driver unload. Android C++ (ours, ggml, `transcribe.cpp`) is compiled with `-fno-c++-static-destructors`; keep the flag on every new native target.
- **C++ patches:** After changing any file in `core/patches/`, delete `core/build`, `android-core/.cxx`, `android-core/build`, `android/.cxx`, and `android/build` before rebuilding, or `patch` reports "Reversed patch".
- **Privacy:** Never log spoken words in C++, Kotlin, or JS — only statuses, durations, and timings.
