# roar

On-device speech-to-text engine — a platform-neutral C++17 core with a C ABI, a plain Android library, and an Expo module — built on [`transcribe.cpp`](https://github.com/handy-computer/transcribe.cpp) (`ggml`) across **CPU**, **Adreno/Intel OpenCL GPU**, and a **zero-SDK Qualcomm Hexagon NPU** backend (`ggml-hexagon`, no proprietary Qualcomm SDK or runtime), with live background streaming chunking, verified single-file GGUF downloads, and domain-aware spelling post-processing.

Everything runs **100% locally on the phone**. No audio or transcript text ever leaves the device or is written to Android logs.

---

## Hardware & Model Matrix

Each model is a single verified `Q8_0` GGUF file downloaded from Hugging Face on demand. Fallback always stays on the same model: **NPU → GPU** (where supported) **→ CPU**.

| Model ID | Model & Quant | NPU (Hexagon v75) | GPU (Adreno / Intel OpenCL) | CPU | Size | Hints / Spelling |
|---|---|---|---|---|---|---|
| `whisper` | Whisper Large-v3-Turbo (`Q8_0`) | Hexagon encoder + OpenCL GPU decoder | OpenCL GPU (encoder + decoder) | CPU fallback | 886 MB | Whisper prompt (200-token budget) |
| `whisperSmall` | Whisper Small (`Q8_0`) | — | — | CPU (`armv8.2-a+dotprod+fp16`) | 270 MB | Whisper prompt |
| `nano` | Cohere Transcribe 2.0-nano (`Q8_0`) | Hexagon encoder + CPU decoder | — | CPU fallback | 528 MB | Post-processed via `fixSpelling` (SCOWL) |
| `cohere2b` | Cohere Transcribe 2.0 2B (`Q8_0`) | Hexagon encoder + CPU decoder | — | CPU fallback (3.1–3.5 s for an 11 s clip on the S24 Ultra, ~2.5 GB RAM) | 2.35 GB | Decoder PhraseBoost trie + `fixSpelling` |

NPU acceleration runs on Snapdragon 8 Gen 3 (`SM8650` / `pineapple`, Hexagon v75, `arm64-v8a`) when the APK includes the Hexagon DSP asset. Other phones fall back cleanly to OpenCL GPU (`whisper`) or CPU (`nano`, `whisperSmall`) without ever loading `libroar_hexagon.so`.

---

## Benchmarks (Galaxy S24 Ultra)

Measured on a **Samsung Galaxy S24 Ultra** (Snapdragon 8 Gen 3, Hexagon v75, unplugged, screen off, thermal status 0). Speed is measured over 7 dictation clips (3–28 s, 1 warm-up + 3 timed runs per clip, two alternating rounds); RTF is processing time divided by audio length (lower is faster). Accuracy is measured over 80 dictation clips with 0 failures.

| Model & Route | RTF | 11 s Clip Total (mel / enc / dec) | Warm Load | Word Error Rate (80 clips) |
|---|---|---|---|---|
| `cohere2b` — NPU + CPU decoder | **0.118** | **1,035 ms** (11 / 367 / 655 ms) | 2.4–3.1 s | **2.69%** (64/80 perfect) |
| `cohere2b` — CPU | 0.32–0.37 | 3,100–3,545 ms | ~92 ms | 2.69% |
| `nano` — NPU + CPU decoder | **0.076** | **630 ms** (12 / 122 / 479 ms) | 1.0–1.1 s | **4.38%** (55/80 perfect) |
| `nano` — CPU | 0.124 | 1,109 ms (14 / 549 / 541 ms) | 39–80 ms | 4.38% |
| `whisper` — NPU + GPU decoder | **0.103** | **1,126 ms** (60 / 544 / 516 ms) | 2.3–2.4 s* | **5.71%** (52/80 perfect) |
| `whisper` — OpenCL GPU | 0.336 | 6,188 ms (74 / 5,196 / 942 ms) | — | 5.72% |
| `whisper` — CPU | 1.454 | 18,874 ms (63 / 17,529 / 1,273 ms) | ~65 ms | 5.31% |
| `whisperSmall` — CPU | 0.338 | 3,790 ms (46 / 2,497 / 1,239 ms) | ~77 ms | 4.81% |

*\*`whisper`'s very first load after install compiles and caches its OpenCL decoder kernels (~25–29 s once); subsequent loads take ~2.3–2.9 s.*

After loading a model on the Hexagon NPU route, Roar runs a short cancellable background warm-up buffer on the speech thread so the first real dictation hits steady-state speed instead of paying the cold DSP first-run penalty.

---

## Architecture

| Folder | What it is | Depends on |
|---|---|---|
| [`core/`](core/) | Platform-neutral C++17: live chunking, splitting, text merging, WAV, model catalog, zero-SDK Hexagon host/DSP runtime (`core/hexagon/`), and the engine over patched `transcribe.cpp`. Public C ABI in [`core/include/roar.h`](core/include/roar.h). | `transcribe.cpp` only |
| [`android-core/`](android-core/) | Plain Android library (no Expo, no React): JNI bridge, microphone, downloads, DSP asset extraction, NPU/GPU/CPU routing and fallback, and the Kotlin class `Roar`. | `core/` |
| [`android/`](android/) + `src/` | Expo module `RoarVoice` and the TypeScript SDK: a thin adapter over `Roar`. | `android-core/` |

[`core/models.json`](core/models.json) is the only place where models, hashes, sizes, and pinned source commits are written. `npm run gen:catalog` writes the C++, Kotlin, and TypeScript copies from it.

Expo autolinking sees only `android/`, which compiles `android-core/`'s sources into the same Gradle project, so an app needs no `settings.gradle` changes.

---

## Key Optimizations

- **3 isolated native libraries** (`android-core/src/main/cpp/CMakeLists.txt`):
  - `libroar.so` — CPU Whisper & Cohere Transcribe 2 (other model families pruned via `transcribe-model-families.patch`, `check-imports.cmake` bans `fork`/`exec`/`prctl`/`dlopen`/`system`, 16 KB page-size aligned, `armv8.2-a+dotprod+fp16` keeping ggml's `tinyBLAS`).
  - `libroar_opencl.so` — Adreno OpenCL GPU backend with whole-tensor quantized uploads, F16 embedding & conv stem conversion at load, single-row Adreno softmax fix, Adreno 7xx mixed-precision flash attention (`>= E031.45`) + XMEM SDPA, persistent kernel cache, and `CL_PRIORITY_HINT_LOW_QCOM`.
  - `libroar_hexagon.so` + `assets/dsp/libggml-htp-v75.so` — Zero-SDK Hexagon v75 NPU backend built from pinned upstream `llama.cpp` (`ggml-hexagon`), public `qualcomm/fastrpc` headers, clean-room DSP runtime shims (`core/hexagon/`), and upstream Apache-2.0 LLVM. Loaded lazily only on supported Hexagon v75 devices; the DSP library is unpacked and SHA-256 verified into app private storage on first load. No proprietary Qualcomm SDK or runtime is linked or packaged.
- **Transcribe while talking** (`core/src/audio/`, `Session.kt`, `Recorder.kt`):
  - The causal 50 ms chunker (`roar_chunker`) cuts at natural pauses (>= 350 ms below adaptive noise floor after 12 s) or 30 s lowest-energy safety valve (with 1 s overlap), while keeping a fixed speech threshold (RMS 0.004) for leading/trailing speech edge preservation.
  - Carries detected language from piece 0 across subsequent pieces (Whisper), merges overlap cuts and mid-sentence thinking pauses (`roar_merge_texts`), and performs automatic sticky per-dictation NPU → GPU/CPU fallback on the same model without losing or duplicating audio.
- **Tamper-proof downloads** (`ModelStore.kt`, `ModelPin.kt`):
  - Exact size + SHA-256 verification on download and once per process before inference, resumable HTTP Range transfers, and Wi-Fi-first scheduling with foreground resume.

---

## Installation

Roar is **not** published on the npm registry or Maven Central. Prebuilt release files are distributed as GitHub Release assets (examples below use `v0.1.0` as a version placeholder — substitute the tag you are installing):

| Release file | Audience |
|---|---|
| `roar-<ver>.tgz` | Expo / React Native package with prebuilt `arm64-v8a` + `x86_64` libraries and Hexagon DSP asset baked in |
| `roar-android-<ver>-maven.zip` | Plain Android / Kotlin local Maven repository (`dev.azaeldrm.roar:roar-android:<ver>`) |
| `roar-android-<ver>.aar` | Standalone Android library archive (`.aar`) |
| `roar-native-android-<ver>.tar.gz` | C / C++ Android native libraries (`lib/`, `dsp/`, `include/roar.h`), also usable with `-ProarPrebuiltDir` |
| `SHA256SUMS.txt` | SHA-256 checksums for all release files |

Verify downloaded release files against `SHA256SUMS.txt` before installing:

```sh
curl -fsSLO https://github.com/azaeldrm/roar/releases/download/v0.1.0/SHA256SUMS.txt
sha256sum --ignore-missing -c SHA256SUMS.txt
```

---

## Expo / React Native

### 1. Install from the prebuilt release tarball (recommended)

Download and verify `roar-v0.1.0.tgz` (or install directly from its release URL):

```sh
npm install https://github.com/azaeldrm/roar/releases/download/v0.1.0/roar-v0.1.0.tgz
```

Or pin it in `package.json`:

```json
{
  "dependencies": {
    "roar": "https://github.com/azaeldrm/roar/releases/download/v0.1.0/roar-v0.1.0.tgz"
  }
}
```

Register the Expo Config Plugin in `app.json`:

```json
{
  "expo": {
    "plugins": [
      "roar"
    ]
  }
}
```

Optional build-time configuration (for example, omitting the Hexagon NPU backend or restricting ABIs):

```json
{
  "expo": {
    "plugins": [
      [
        "roar",
        {
          "hexagon": false,
          "architectures": ["arm64-v8a", "x86_64"]
        }
      ]
    ]
  }
}
```

Then prebuild Android:

```sh
npx expo prebuild -p android --clean
```

In prebuilt mode, **Roar itself needs no Android NDK, CMake, or LLVM Hexagon toolchain** (Expo and React Native still compile their own native code with the Android NDK and CMake, which the Android Gradle plugin installs when the SDK licences are accepted). Prebuilt mode honours `{ "hexagon": false }` / `-ProarHexagon=false` (omits `libroar_hexagon.so` and `assets/dsp/`) and `reactNativeArchitectures` (packages only the requested supported ABIs). Setting `armArch` in plugin options (or `-ProarArmArch=...`) forces a source build.

> [!IMPORTANT]
> The plugin sets `expo.useLegacyPackaging=true` in `android/gradle.properties` so native `.so` libraries stay compressed in the APK, raises `android.minSdkVersion` to at least `31`, and defaults `reactNativeArchitectures` to `arm64-v8a,x86_64`. After adding or changing plugin options, run `npx expo prebuild -p android --clean`.

### 2. Local checkout with prebuilt native libraries (`roarPrebuiltDir`)

If you install Roar from a local git checkout (`"roar": "file:../roar"`), you can still skip compiling Roar's C++ and Hexagon DSP code by extracting `roar-native-android-v0.1.0.tar.gz` into a directory and pointing Gradle at it:

```sh
mkdir -p roar-native && tar xzf roar-native-android-v0.1.0.tar.gz -C roar-native
export ROAR_PREBUILT_DIR="$PWD/roar-native"
# or pass -ProarPrebuiltDir=/path/to/roar-native to Gradle
```

npm links a `file:` dependency instead of copying it, so tell Metro to watch the checkout and to resolve packages from the app:

```js
// metro.config.js
const path = require("node:path");
const { getDefaultConfig } = require("expo/metro-config");

const config = getDefaultConfig(__dirname);
config.watchFolders = [path.resolve(__dirname, "../roar")];
config.resolver.nodeModulesPaths = [path.resolve(__dirname, "node_modules")];
module.exports = config;
```

### 3. Building from source (optional)

Gradle selects prebuilt vs. source mode in this priority order:
1. `-ProarBuildFromSource=true` or non-empty `-ProarArmArch=...` (including plugin `{ "armArch": "..." }`) — **source build** via CMake
2. `-ProarPrebuiltDir=<path>` or env `ROAR_PREBUILT_DIR` — **prebuilt** from that directory (same `lib/<abi>/*.so` + `dsp/` layout as `roar-native-android-<ver>.tar.gz`)
3. Bundled `android-core/prebuilt/` (present inside `roar-<ver>.tgz`) — **prebuilt** automatically
4. Otherwise (e.g. a plain git checkout with `"roar": "file:../roar"`) — **source build** via CMake

Pass `-ProarVersion=<ver>` to override the Gradle library version (a leading `v` is stripped; by default Gradle reads `package.json`).

**Source-build prerequisites (only needed when building Roar's native code from source):**

Install the Android SDK build tools:

```sh
sdkmanager "cmake;3.22.1" "ndk;27.1.12297006"
```

Because Hexagon NPU acceleration is **enabled by default** on `arm64-v8a`, build the pinned upstream Apache-2.0 LLVM Hexagon toolchain once outside `node_modules/` (so `npm ci` does not wipe it), then export `ROAR_HEXAGON_TOOLCHAIN`:

```sh
node_modules/roar/scripts/build-hexagon-toolchain.sh ~/.cache/roar-llvm-hmx
export ROAR_HEXAGON_TOOLCHAIN="$HOME/.cache/roar-llvm-hmx/build"
```

The script fetches and builds into `<dest>/build` and prints the exact `export ROAR_HEXAGON_TOOLCHAIN=...` line for a custom destination. When working inside a checkout of this repository, running `scripts/build-hexagon-toolchain.sh` with no arguments installs into `<roar>/.local/toolchain/llvm-hmx/build`, which Gradle finds automatically.

Gradle looks for the toolchain root (the directory containing `bin/clang`) in this order:
1. Gradle property `-ProarHexagonToolchain=/path/to/llvm-hmx/build`
2. Environment variable `ROAR_HEXAGON_TOOLCHAIN=/path/to/llvm-hmx/build`
3. Default path `<roar>/.local/toolchain/llvm-hmx/build` (for work inside this repository when `build-hexagon-toolchain.sh` is run with no arguments)

**Without the toolchain (source builds):** Gradle sync, JVM tests, and `x86_64`-only emulator builds work normally without LLVM. An `arm64-v8a` source build fails fast before CMake with instructions to either run `scripts/build-hexagon-toolchain.sh` or opt out with `-ProarHexagon=false` (or `{ "hexagon": false }` in the Expo plugin) for a CPU + OpenCL GPU-only build.

### Verifying your release APK

```sh
node_modules/roar/scripts/release-apk-check.sh android/app/build/outputs/apk/release/app-release.apk
# Or for a build that opted out of Hexagon (-ProarHexagon=false):
node_modules/roar/scripts/release-apk-check.sh --no-hexagon android/app/build/outputs/apk/release/app-release.apk
```

---

## Plain Android Apps (Kotlin or Java, no Expo)

### Option A: Local Maven repository (`-maven.zip`, recommended)

Download and verify `roar-android-v0.1.0-maven.zip`, then unzip it into a directory (its root contains `dev/azaeldrm/roar/roar-android/...`):

```sh
curl -fsSLO https://github.com/azaeldrm/roar/releases/download/v0.1.0/roar-android-v0.1.0-maven.zip
curl -fsSLO https://github.com/azaeldrm/roar/releases/download/v0.1.0/SHA256SUMS.txt
sha256sum --ignore-missing -c SHA256SUMS.txt
unzip -q roar-android-v0.1.0-maven.zip -d roar-maven
```

```groovy
// settings.gradle
dependencyResolutionManagement {
  repositories {
    google()
    mavenCentral()
    maven { url = uri("roar-maven") }
  }
}

// app/build.gradle
android {
  defaultConfig { minSdk = 31 }
  packaging { jniLibs { useLegacyPackaging = true } }
}
dependencies {
  implementation "dev.azaeldrm.roar:roar-android:0.1.0"
}
```

### Option B: Standalone `.aar`

Download and verify `roar-android-v0.1.0.aar`, copy it to `app/libs/`, and depend on it directly:

```groovy
// app/build.gradle
android {
  defaultConfig { minSdk = 31 }
  packaging { jniLibs { useLegacyPackaging = true } }
}
dependencies {
  implementation files("libs/roar-android-v0.1.0.aar")
}
```

### Option C: Source project include

Include the library in `settings.gradle`, keeping `core/` beside `android-core/` as in this repository (needs the source-build prerequisites above unless `-ProarPrebuiltDir` / `ROAR_PREBUILT_DIR` is set):

```groovy
// settings.gradle
include ':roar'
project(':roar').projectDir = file('../roar/android-core')

// app/build.gradle
android {
  packaging { jniLibs { useLegacyPackaging = true } }
}
dependencies {
  implementation project(':roar')
}
```

The AAR declares `<uses-native-library>` for `libOpenCL.so` and `libcdsprpc.so` (`required="false"`), ships its R8/ProGuard keep rules, and bundles `LICENSE`, `NOTICE`, and `LICENSES.md` under `META-INF/roar/`. The host app declares `android.permission.INTERNET` for model downloads and requests `RECORD_AUDIO` before calling `start()`.

```kotlin
val roar = Roar(context)
roar.listener = object : Roar.Listener {
  override fun onLevel(level: Float, ms: Long) { /* draw the waveform */ }
  override fun onModelChange(state: ModelState) { /* show the download */ }
}
roar.downloadModel("whisper")

roar.start("whisper", hints = "Traefik, AgentScreen.tsx") // the app asks for RECORD_AUDIO first
roar.stop(object : Roar.Callback {
  override fun onResult(heard: Heard?) { /* heard?.text; null when cancelled */ }
  override fun onError(error: RoarException) { /* error.code */ }
})
```

---

## C / C++ (`core/include/roar.h`)

### Prebuilt Android native tarball

Download, verify, and extract `roar-native-android-v0.1.0.tar.gz` into a directory of your choice (entries sit at the archive root: `lib/`, `dsp/`, `include/roar.h`, `LICENSE`, `NOTICE`, `LICENSES.md`, `README-native.txt`):

```sh
curl -fsSLO https://github.com/azaeldrm/roar/releases/download/v0.1.0/roar-native-android-v0.1.0.tar.gz
curl -fsSLO https://github.com/azaeldrm/roar/releases/download/v0.1.0/SHA256SUMS.txt
sha256sum --ignore-missing -c SHA256SUMS.txt
mkdir -p roar-native && tar xzf roar-native-android-v0.1.0.tar.gz -C roar-native
```

On Android, `lib/arm64-v8a/libroar.so` and `lib/x86_64/libroar.so` export every `roar_*` function declared in `include/roar.h` (plus JNI symbols), giving C and C++ callers the **CPU engine**. `libroar_opencl.so` and `libroar_hexagon.so` export only JNI symbols; OpenCL GPU and Hexagon NPU acceleration are reached through the Kotlin library (`android-core` / `.aar`).

```sh
"$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android31-clang" \
  -O2 -Iroar-native/include app.c -Lroar-native/lib/arm64-v8a -lroar -Wl,-rpath,'$ORIGIN' -o app
```

### Host Linux source build

```sh
cmake -S core -B core/build/host && cmake --build core/build/host
```

This builds `libroar.so`, exporting only `roar_*` functions. Only Linux and Android builds exist so far.

```c
roar_engine_params ep; roar_engine_params_init(&ep);
ep.model_path = "whisper-small-Q8_0.gguf";
roar_engine *engine;
if (roar_engine_load(&ep, &engine, NULL) != ROAR_OK) return 1;

roar_result *result = NULL;
if (roar_transcribe_long(engine, samples, count, 1, NULL, &result) == ROAR_OK) puts(roar_result_text(result));
roar_result_free(result);
roar_engine_free(engine);
```

---

## TypeScript API

```ts
import {
  buildHints,
  createRecorder,
  downloadModel,
  offeredModels,
  recommendedModel,
  useModelStates,
} from "roar";

const states = useModelStates({ allowMobileData: false });
const models = offeredModels();
const chosen = recommendedModel();

// Download a model (Wi-Fi first by default)
downloadModel(chosen);

// Record and transcribe with context hints & automatic Cohere spelling repair
const recorder = createRecorder(
  () => chosen,
  () => buildHints({ priority: ["my-host"], terms: ["AgentScreen.tsx"], recent: [lastMessage] }),
  { onHeard: (meta) => console.log(meta.processor, meta.ms) },
);

const off = recorder.onLevel((level, ms) => { /* animate waveform */ });
await recorder.start();
const text = await recorder.stop();
off();
```

### Subpath Exports

| Import | Contents |
|---|---|
| `roar` | Full SDK barrel (native bridge, models, hints, spelling, recorder, hooks) |
| `roar/native` | Raw Expo native module (`RoarVoice`) and TypeScript types (`ModelId`, `ModelState`, `Heard`, `VoiceErrorCode`) |
| `roar/models` | Capability probes, model catalog helpers, download/delete wrappers, formatting helpers |
| `roar/hints` | `buildHints`, `techWords`, `tokensIn`, `recentTexts`, `HINT_BUDGET` |
| `roar/spelling` | `fixSpelling`, `isOrdinary` (with SCOWL English word list) |
| `roar/recording` | `createRecorder`, `insertSaid`, `VoiceError`, `VOICE_LINES` |
| `roar/hooks` | `useModelStates`, `useVoiceEngine` |
| `roar/testing` | Test mock (`RoarVoice`, `installRoarMock`, `uninstallRoarMock`, `SIZES`, `modelOf`, `readyModel`, `withReady`, `heard`, `emit`) |
| `roar/plugin` | Expo Config Plugin (`app.plugin.js`) |

---

## Development & Verification

```sh
npm install
npm run check
```

It needs JDK 17, CMake 3.22+ with Ninja (the Android SDK's copy works), `unzip`, `zip`, and a C++17 compiler, with no Android SDK or LLVM Hexagon toolchain required. `npm run check` runs:
1. Model catalog check (generated files match `core/models.json`)
2. TypeScript build (`dist/`)
3. TypeScript strict typecheck
4. TypeScript unit tests (`jest`, including the 200-transcript LibriSpeech regression test for `fixSpelling`)
5. Expo Config Plugin tests (`plugin/with-roar.test.mjs`)
6. Release APK check tests (`scripts/release-apk-check.test.mjs`)
7. Hexagon toolchain script tests (`scripts/build-hexagon-toolchain.test.mjs`, with fake tools; nothing is built)
8. AAR verification tests (`scripts/verify-aar.test.mjs`, synthetic and tampered-AAR checks)
9. Release packaging tests (`scripts/package-release.test.mjs`, layout and determinism checks)
10. Native contract tests (`scripts/native-contract.test.mjs` — `RoarVoiceModule.kt` ↔ `src/native.ts` ↔ `src/testing/mock.ts`)
11. Repository policy tests (`scripts/repo-policy.test.mjs` — zero proprietary references, pins in lockstep, `core/` and `android-core/` isolation, no prebuilt binaries in git, version/workflow/hygiene invariants, complete npm pack)
12. Core C++ tests (`core/tests/` — chunker, splitting, merging, WAV, C ABI, hints, language retry, cancelling)
13. Kotlin JVM tests (`jvm/` — pins, session fallback, NPU warm-up, and streaming, running the real C++ core)

To transcribe a real recording in the C++ tests, set `ROAR_TEST_MODEL` (a GGUF) and `ROAR_TEST_WAV`.

Hexagon backend details live in [`core/hexagon/README.md`](core/hexagon/README.md).

## Releasing (Maintainers)

1. Update `"version"` in `package.json` (`android-core/build.gradle` and `android/build.gradle` read it automatically; `-ProarVersion` overrides it for tagged builds).
2. Run the **release** workflow (`.github/workflows/release.yml`) once manually via `workflow_dispatch` from `main` to populate the cached LLVM Hexagon toolchain on the default branch.
3. Push a semver tag (for example `git tag v0.1.0 && git push origin v0.1.0`). The workflow runs `npm run check`, builds and verifies the AAR (`scripts/build-aar.sh`, `scripts/verify-aar.sh`), packages all release archives (`scripts/package-release.sh`), runs end-to-end consumer smoke builds (`scripts/consumer-smoke.sh`), and attaches `roar-android-<ver>.aar`, `roar-android-<ver>-maven.zip`, `roar-native-android-<ver>.tar.gz`, `roar-<ver>.tgz`, and `SHA256SUMS.txt` to the GitHub Release.

## License

MIT (`LICENSE`). Third-party attributions and full license texts are in [`NOTICE`](NOTICE) and [`LICENSES.md`](LICENSES.md).
