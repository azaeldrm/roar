# roar

On-device speech-to-text engine — a platform-neutral C++17 core with a C ABI, a plain Android library, and an Expo module — built on [`transcribe.cpp`](https://github.com/handy-computer/transcribe.cpp) (`ggml`) across **CPU**, **Vulkan GPU**, and a **zero-SDK Qualcomm Hexagon NPU** backend (`ggml-hexagon`, no proprietary Qualcomm SDK or runtime), with live background streaming chunking, verified single-file GGUF downloads (plus custom local `.gguf` models and download mirrors), and domain-aware spelling post-processing.

Everything runs **100% locally on the device**. No audio or transcript text ever leaves the device or is written to Android logs.

---

## Hardware & Model Matrix

Roar ships six built-in `Q8_0` GGUF catalog entries downloaded on demand from the Hugging Face mirror [`azaeldrm/roar-models`](https://huggingface.co/azaeldrm/roar-models) at commit `fda53dc9360b3abc18355711f361d61cbd368ed3` (or from a caller-configured HTTPS mirror via `setModelMirror`). Those six files are unmodified copies of the `Q8_0` GGUFs converted by [`handy-computer`](https://huggingface.co/handy-computer), at the upstream revisions listed in [`NOTICE`](NOTICE) and [`LICENSES.md`](LICENSES.md), from these weights:

- **Whisper**, by OpenAI: MIT for `whisper`, Apache-2.0 for `whisperSmall`.
- **Cohere Transcribe 2.0**, by Cohere: Apache-2.0 for `nano` and `cohere2b`.
- **Parakeet**: CC-BY-4.0, which asks you to credit the authors in your app. `parakeetUltra` is by Moondream, trained further from NVIDIA's Parakeet v3; `parakeet110m` is by NVIDIA.

Apps can also register custom local or HTTPS-hosted Whisper, Cohere Transcribe 2, and Parakeet `.gguf` models.

| Model ID | Model & Quant | NPU route (Hexagon v75) | GPU route (no NPU) | CPU fallback | Size | Hints / Spelling |
|---|---|---|---|---|---|---|
| `whisper` | Whisper Large-v3-Turbo (`Q8_0`) | Hexagon encoder + Vulkan GPU decoder | Vulkan GPU | CPU | 886 MB | Whisper prompt (200-token budget) |
| `whisperSmall` | Whisper Small (`Q8_0`) | Hexagon encoder + Vulkan GPU decoder | Vulkan GPU | CPU (`armv8.2-a+dotprod+fp16`) | 270 MB | Whisper prompt |
| `nano` | Cohere Transcribe 2.0-nano (`Q8_0`) | Hexagon encoder + Vulkan GPU decoder | Vulkan GPU | CPU | 528 MB | Post-processed via `fixSpelling` (SCOWL) |
| `cohere2b` | Cohere Transcribe 2.0 2B (`Q8_0`) | Hexagon encoder + Vulkan GPU decoder | Vulkan GPU | CPU | 2.35 GB | Decoder PhraseBoost trie + `fixSpelling` |
| `parakeetUltra` | Moondream Parakeet Ultra (`Q8_0`) | Hexagon encoder + CPU decoder | Vulkan GPU encoder + CPU decoder | CPU | 740 MB | Decoder phrase boost + `fixSpelling` |
| `parakeet110m` | NVIDIA Parakeet TDT-CTC 110M (`Q8_0`) | Hexagon encoder + CPU decoder | Vulkan GPU encoder + CPU decoder | CPU | 135 MB | Decoder phrase boost + `fixSpelling` |

### Which model to choose

- **`nano`** is the recommended default, and what `recommendedModel()` returns on every device: fast, and more accurate than any other model its size or smaller.
- **`cohere2b`** is the most accurate, and the largest.
- **`parakeetUltra`** is the fastest accurate model on an NPU. It covers 25 European languages (Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Greek, Hungarian, Italian, Latvian, Lithuanian, Maltese, Polish, Portuguese, Romanian, Russian, Slovak, Slovenian, Spanish, Swedish, and Ukrainian).
- **`parakeet110m`** is the smallest and fastest, for English dictation. It makes more mistakes than the others, mostly on technical terms, so pass hints.
- **`whisper`** covers the most languages, and **`whisperSmall`** does so in a smaller download.

### Routing & Fallback

For every model, fallback stays on the same model and retries the same audio without losing or duplicating speech:

- **Snapdragon 8 Gen 3 (`SM8650` / `pineapple`, Hexagon v75, `arm64-v8a`) with the DSP asset packaged:**
  `Hexagon encoder + Vulkan decoder` → `Hexagon encoder + CPU decoder` → `Vulkan GPU` → `CPU`.
- **Other `arm64-v8a` phones (no Hexagon v75 NPU):** `Vulkan GPU` → `CPU`, for every model.
- **Parakeet:** the decoder is small and always runs on the CPU, so the NPU phone starts at `Hexagon encoder + CPU decoder`, and `Vulkan GPU` means the encoder.
- **Driver protection:** After a Vulkan load or runtime failure (excluding out-of-memory and cancellation), Roar skips all Vulkan routes for the rest of the process (`Hexagon + CPU` and `CPU` remain available). A persistent crash guard tracks unfinished first Vulkan loads per app version and OS fingerprint and disables Vulkan automatically after two crashes in a row.
- **Arm Mali:** Roar has its own shaders for Mali GPUs with 16-wide subgroups (subgroup arithmetic in compute, `shaderFloat16`, `scalarBlockLayout`). The Android library asks the Vulkan driver for these before using it: a Mali that has them runs every model on Vulkan, from Vulkan 1.1 up; any other Mali stays on the CPU, which was 2.1–4.0× faster than the general shaders on a Mali-G710. Every other GPU needs Vulkan 1.2+.
- **Adreno:** Roar has its own matrix-multiply and attention shaders for Qualcomm Adreno GPUs. An Adreno whose limits are too small for them uses the general mobile shaders. The environment variable `GGML_VK_ADRENO=0` turns them off.
- **GPU coverage:** Tested on Adreno 750 and one Arm Mali-G710 (see [Arm Mali-G710](#arm-mali-g710-vulkan-11-command-line)). **Parakeet has not been tested on any Mali. Other Mali GPUs, Samsung Xclipse, and Imagination GPUs have not been tested**; on a Mali that passes the check, Vulkan is expected but not proven to beat the CPU. C and C++ callers choose the backend themselves: `ROAR_BACKEND_AUTO` takes any usable Vulkan GPU and does not make the Mali check.

---

## Benchmarks (Command-Line Benchmark, One Galaxy S24 Ultra)

> [!NOTE]
> The numbers below are from a **command-line benchmark on a single Samsung Galaxy S24 Ultra** (Snapdragon 8 Gen 3, Hexagon v75, Adreno 750), except where a table says "in an app". One Arm Mali-G710 tablet was measured separately ([below](#arm-mali-g710-vulkan-11-command-line)). Samsung Xclipse and Windows GPUs have not been tested.

Speed is for an 11 s clip over two rounds (sustained over 7 dictation clips); RTF is processing time divided by audio length over 7 clips (lower is faster). Word Error Rate (WER) is over 80 dictation clips.

### In an installed release app

The same 11 s clip through `transcribeFile`, model already loaded and warmed up, two or more runs. Every run had 0 word errors.

| Model | Galaxy S24 Ultra, Hexagon + Vulkan | Galaxy S24 Ultra, no NPU | Lenovo Tab Extreme (Mali-G710), Vulkan | Lenovo Tab Extreme, CPU |
|---|---|---|---|---|
| `nano` | 269–310 ms | Vulkan: 466–470 ms | 556–617 ms | 796–994 ms |
| `whisperSmall` | 696–698 ms | Vulkan: 1,471–1,474 ms | 1,726–1,750 ms | 3,420–3,452 ms |
| `cohere2b` | 630–684 ms | Vulkan: 1,633–1,635 ms | 2,062–2,118 ms | 3,612–4,095 ms |
| `whisper` | 1,029–1,042 ms | Vulkan: 3,736–6,416 ms* | 7,008–7,046 ms | 17,009–17,462 ms |

*\*v0.2.1 on a warm phone (battery at 38 °C); see [Whisper Large-v3-Turbo on Adreno Vulkan](#whisper-large-v3-turbo-on-adreno-vulkan). The other S24 Ultra numbers in this table are v0.2.0's, from before the Adreno shaders, on a cool phone (30–32 °C).*

### Hexagon v75 encoder with Vulkan decoder vs. previous decoder

| Model | Hexagon + Vulkan decoder (11 s clip: total, enc / dec) | RTF | WER (80 clips) | Previous decoder (11 s clip, RTF) |
|---|---|---|---|---|
| `nano` | 358 ms (132 / 188), 366 ms (136 / 182) | 0.035–0.037 | 4.38% | CPU: 567–584 ms (RTF 0.065) |
| `cohere2b` | 736 ms (395 / 294), 745 ms (399 / 298) | 0.073 | 2.69% | CPU: 946–970 ms (RTF 0.106–0.108) |
| `whisperSmall` | 643 ms (139 / 445), 699 ms (140 / 496) | 0.068–0.071 | —* | CPU: 1,236–1,238 ms (RTF 0.139–0.141) |
| `whisper` | 1,052 ms (554 / 427), 1,094 ms (568 / 427) | 0.093 | 5.72% | OpenCL: 1,158–1,162 ms (RTF 0.107, WER 5.81%) |

*\*`whisperSmall` WER was measured on Vulkan alone (4.81%) and PC (4.71%); the 80-clip Hexagon+Vulkan run was not executed.*
*On 80 clips of `whisper` on Hexagon+Vulkan, two runs matched on 78 of 80 clips (OpenCL matched on 80 of 80).*

### Parakeet

The same S24 Ultra, with a CPU decoder on every route. Speed is the median of three runs on the 11 s clip, in two rounds; WER is over the 80 dictation clips with each clip's hints, before `fixSpelling`.

| Model | Route | 11 s clip (two rounds) | Encoder / decoder | WER (80 clips) |
|---|---|---|---|---|
| `parakeet110m` | Hexagon NPU | 150 ms, 147 ms | 87 / 30, 84 / 48 ms | 7.62% |
| `parakeet110m` | Vulkan GPU | 245 ms, 260 ms | — | 7.86% |
| `parakeet110m` | CPU | 283 ms, 426 ms | — | 8.06% |
| `parakeetUltra` | Hexagon NPU | 222 ms, 254 ms | 134 / 69, 136 / 91 ms | 4.87% |
| `parakeetUltra` | Vulkan GPU | 668 ms, 691 ms | — | 4.55% |
| `parakeetUltra` | CPU | 1,267 ms, 889 ms | — | 4.46% |

- With `fixSpelling` (on by default in the TypeScript SDK), WER on the NPU drops to 4.60% for `parakeetUltra` and 7.43% for `parakeet110m`.
- Over the 80 clips on the NPU, RTF was 0.032 (`parakeetUltra`) and 0.020 (`parakeet110m`), with 0 failed clips on every route.
- The first clip after loading took 345–941 ms on the NPU; Roar's warm-up normally absorbs it.
- The NPU rounds differently from the CPU, so its text isn't always the same: 58 of 80 clips matched for `parakeetUltra`, and 46 of 80 for `parakeet110m`.
- On silence and noise, both models returned no text.

### Vulkan GPU alone (no Hexagon NPU), v0.2.0

These are from before the Adreno shaders; the next section has the numbers with them.

| Model | Vulkan alone (11 s clip, two rounds) | CPU (earlier evaluation) | WER (80 clips, Vulkan alone) |
|---|---|---|---|
| `nano` | 553 ms, 530 ms | 974 ms | 4.58% |
| `cohere2b` | 1,906 ms, 1,856 ms | 3,100–3,545 ms | 2.69% |
| `whisperSmall` | 1,539 ms, 1,633 ms | 4,041 ms | 4.81% |
| `whisper` | 7,861 ms, 8,226 ms | — | 5.32% |

0 failed clips across ~1,160 timed Vulkan clips on the S24 Ultra (616 Vulkan alone, 544 with Hexagon).

### Adreno Vulkan shaders against v0.2.0 (Vulkan alone)

Time in the encoder, summed over the same 7 clips on the S24 Ultra. Each number is one run, and the phone warmed up during the series, so treat them as rough.

| Model | v0.2.0 encoder | With the Adreno shaders | Same text as v0.2.0 |
|---|---|---|---|
| `nano` | 7.6 s, 7.3 s | 4.2 s, 5.8 s | 6 of 7 clips |
| `whisperSmall` | 32.7 s (one run) | 8.3 s, 12.3 s | 7 of 7 clips |
| `cohere2b` | 40.2 s, 36.7 s | 17.8 s, 22.9 s | 6 of 7 clips |

This is encoder time, not the whole transcription: for `nano`, the total did not clearly improve (13.9 s and 13.3 s before, 10.0 s and 14.0 s after). Over 80 clips `nano` had a WER of 4.58%, the same as on the CPU. With Hexagon + Vulkan, encoder times stayed within 4%; `whisper` got faster (1,113 ms and 1,141 ms against 1,286 ms and 1,378 ms), and the other models' totals moved between -5% and +11% with one run each.

### Whisper Large-v3-Turbo on Adreno Vulkan

`whisper` on the S24 Ultra's GPU alone, with the Adreno shaders:

| Phone | Total | Notes |
|---|---|---|
| Cool (34–35 °C) | 2,772 ms, 2,955 ms, 3,481 ms | 11 s clip, three runs |
| Warm (38 °C, charging), installed app | 3,736–6,416 ms | 11 s clip, six runs, 0 word errors |
| Hot (38–41 °C, on battery) | about 5.1 s (median) | 80 dictation clips, WER 5.72%, 0 failures |

Heat matters here: on a hot phone the encoder takes much longer. The OpenCL engine that Roar shipped up to v0.2.0 was a little slower on the cool phone (3,120–3,722 ms) and faster on the hot one (about 4.0 s, WER 5.32%). It was removed so that every GPU uses the same backend, the Android package is smaller, and the first load no longer waits about 30 s for OpenCL to compile. Only one Adreno (750) has been tested.

### Arm Mali-G710, Vulkan 1.1 (command line)

One Lenovo Tab Extreme (MediaTek Dimensity 9000, Mali-G710 MC10, driver `r32p1`, Vulkan 1.1.177), 7 dictation clips per model, CPU with 4 threads:

| Model | Vulkan (11 s clip, RTF) | CPU (11 s clip, RTF) | Vulkan faster by (RTF) |
|---|---|---|---|
| `nano` | 706 ms, 0.076 | 959 ms, 0.094 | 1.2× |
| `whisperSmall` | 1,766 ms, 0.161 | 3,894 ms, 0.327 | 2.0× |
| `cohere2b` | 2,176 ms, 0.206 | 3,801 ms, 0.372 | 1.8× |
| `whisper` | 7,563 ms, 0.601 | 20,538 ms, 1.616 | 2.7× |

The CPU column is the faster of two sessions; in the session that measured Vulkan, the CPU was slower and Vulkan led by 1.8–3.2×. Vulkan text was identical to the CPU's on all 28 clips, with no failures. Over 80 dictation clips, WER was 4.38% on both for `nano`, and 4.71% (Vulkan) against 4.81% (CPU) for `whisperSmall`; the other two were not run on that set. The first 11 s clip in a new process took 953 ms (`nano`) and 2,157 ms (`whisperSmall`) with the pipeline cache filled, 2,187 ms and 3,794 ms without. During `cohere2b`, `whisper`, and long dictation runs the tablet's surface reached 47 °C, on the CPU as well as on Vulkan.

### First clip after an app start (3 s clip, on-disk `VkPipelineCache`)

| Model | Without pipeline cache | With pipeline cache |
|---|---|---|
| `nano` | 2,342 ms | 272–293 ms |
| `cohere2b` | 3,405 ms | 820–821 ms |
| `whisperSmall` | 2,383 ms | 1,370–1,392 ms |
| `whisper` | 6,817 ms | 5,765–5,881 ms |

After loading a model on an NPU or Vulkan route, Roar runs a short cancellable background warm-up on the speech thread so the first dictation pays less cold-start overhead.

---

## Architecture

| Folder | What it is | Depends on |
|---|---|---|
| [`core/`](core/) | Platform-neutral C++17: live chunking, splitting, text merging, WAV, model catalog, zero-SDK Hexagon host/DSP runtime (`core/hexagon/`), and the engine over patched `transcribe.cpp`. Public C ABI in [`core/include/roar.h`](core/include/roar.h). | `transcribe.cpp` only |
| [`android-core/`](android-core/) | Plain Android library (no Expo, no React): JNI bridge, microphone, downloads, DSP asset extraction, NPU/GPU/CPU routing and fallback, and the Kotlin class `Roar`. | `core/` |
| [`android/`](android/) + `src/` | Expo module `RoarVoice` and the TypeScript SDK: a thin adapter over `Roar`. | `android-core/` |
| [`bindings/`](bindings/) | Language connectors: Go, Rust, Dart/Flutter, and Blood. See [Language Connectors](#language-connectors). | C ABI of `core/`; the Flutter plugin also uses `android-core/` |

[`core/models.json`](core/models.json) is the only place where models, hashes, sizes, and pinned source commits are written. `npm run gen:catalog` writes the C++, Kotlin, and TypeScript copies from it.

Expo autolinking sees only `android/`, which compiles `android-core/`'s sources into the same Gradle project, so an app needs no `settings.gradle` changes.

---

## Key Optimizations

- **3 isolated native libraries** (`android-core/src/main/cpp/CMakeLists.txt`):
  - `libroar.so` (`arm64-v8a`, `x86_64`) — CPU Whisper, Cohere Transcribe 2 & Parakeet + full `roar_*` C ABI and JNI (`Core`, `SpeechCpu`). Other model families are pruned via `transcribe-model-families.patch`, 16 KB page-size aligned, `armv8.2-a+dotprod+fp16` keeping ggml's `tinyBLAS`.
  - `libroar_vulkan.so` (`arm64-v8a`, ~7.38 MB stripped / ~2.65 MB compressed) — `ggml-vulkan` + CPU + full `roar_*` C ABI and JNI (`SpeechVulkan`). Includes `core/patches/ggml-vulkan-mobile.patch` (mobile matrix-multiply and flash-attention shaders, GPU submit-work caps to avoid driver watchdogs, on-disk `VkPipelineCache`, Q8_0/F16/F32 shader pruning, optional low GPU priority), `core/patches/ggml-vulkan-mali.patch` (Arm Mali matrix-multiply, attention, and elementwise shaders), and `core/patches/ggml-vulkan-adreno.patch` (Qualcomm Adreno matrix-multiply and attention shaders). Built with pinned `Vulkan-Headers` and `SPIRV-Headers` from `core/models.json` and the Android NDK's bundled `glslc` (no external Vulkan SDK); links the system `libvulkan.so` without packaging it.
  - `libroar_hexagon.so` (`arm64-v8a`, ~7.90 MB stripped / ~2.91 MB compressed) + `assets/dsp/libggml-htp-v75.so` — Zero-SDK Hexagon v75 NPU encoder + Vulkan GPU decoder + CPU + full `roar_*` C ABI and JNI (`SpeechHexagon`). Built from pinned upstream `llama.cpp` (`ggml-hexagon`), public `qualcomm/fastrpc` headers, clean-room DSP runtime shims (`core/hexagon/`), and upstream Apache-2.0 LLVM. Loaded lazily only on supported Hexagon v75 devices; the DSP library is unpacked and SHA-256 verified into app private storage on first load. No proprietary Qualcomm SDK or runtime is linked or packaged.
  - Every library is checked by `core/cmake/check-imports.cmake` and `scripts/verify-aar.sh` for 16 KB page alignment, exact `DT_NEEDED`, exact symbol exports, zero forbidden imports (`fork`/`exec`/`prctl`/`dlopen`/`system`), and zero build-machine path leaks.
- **Transcribe while talking** (`core/src/audio/`, `Session.kt`, `Recorder.kt`):
  - The causal 50 ms chunker (`roar_chunker`) cuts at natural pauses (>= 350 ms below adaptive noise floor after 12 s) or 30 s lowest-energy safety valve (with 1 s overlap), while keeping a fixed speech threshold (RMS 0.004) for leading/trailing speech edge preservation.
  - Carries detected language from piece 0 across subsequent pieces (Whisper), merges overlap cuts and mid-sentence thinking pauses (`roar_merge_texts`), and performs automatic route fallback (NPU → GPU → CPU) on the same model without losing or duplicating audio.
- **Tamper-proof downloads, custom models & mirrors** (`ModelStore.kt`, `ModelPin.kt`):
  - Built-in models always enforce their pinned byte size and SHA-256 even when downloaded from an HTTPS mirror. Custom models can be registered from a local `.gguf` file (validated for readable `GGUF` magic, never deleted by Roar) or an HTTPS URL with a required SHA-256, with resumable HTTP Range transfers and Wi-Fi-first scheduling.

---

## Installation

Roar is **not** published on the npm registry or Maven Central. Prebuilt release files are distributed as GitHub Release assets (examples below use `v0.2.1` as a version placeholder — substitute the tag you are installing):

| Release file | Audience |
|---|---|
| `roar-<ver>.tgz` | Expo / React Native package with prebuilt `arm64-v8a` + `x86_64` libraries and Hexagon DSP asset baked in |
| `roar-android-<ver>-maven.zip` | Plain Android / Kotlin local Maven repository (`dev.azaeldrm.roar:roar-android:<ver>`) |
| `roar-android-<ver>.aar` | Standalone Android library archive (`.aar`) |
| `roar-native-android-<ver>.tar.gz` | C / C++ Android native libraries (`lib/`, `dsp/`, `include/roar.h`), also usable with `-ProarPrebuiltDir` |
| `SHA256SUMS.txt` | SHA-256 checksums for all release files |

Verify downloaded release files against `SHA256SUMS.txt` before installing:

```sh
curl -fsSLO https://github.com/azaeldrm/roar/releases/download/v0.2.1/SHA256SUMS.txt
sha256sum --ignore-missing -c SHA256SUMS.txt
```

---

## Expo / React Native

### 1. Install from the prebuilt release tarball (recommended)

Download and verify `roar-v0.2.1.tgz` (or install directly from its release URL):

```sh
npm install https://github.com/azaeldrm/roar/releases/download/v0.2.1/roar-v0.2.1.tgz
```

Or pin it in `package.json`:

```json
{
  "dependencies": {
    "roar": "https://github.com/azaeldrm/roar/releases/download/v0.2.1/roar-v0.2.1.tgz"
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

If you install Roar from a local git checkout (`"roar": "file:../roar"`), you can still skip compiling Roar's C++ and Hexagon DSP code by extracting `roar-native-android-v0.2.1.tar.gz` into a directory and pointing Gradle at it:

```sh
mkdir -p roar-native && tar xzf roar-native-android-v0.2.1.tar.gz -C roar-native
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

**Without the toolchain (source builds):** Gradle sync, JVM tests, and `x86_64`-only emulator builds work normally without LLVM. An `arm64-v8a` source build fails fast before CMake with instructions to either run `scripts/build-hexagon-toolchain.sh` or opt out with `-ProarHexagon=false` (or `{ "hexagon": false }` in the Expo plugin) for a CPU + Vulkan-only build. Android Vulkan shaders compile with the Android NDK's bundled `glslc`; no external Vulkan SDK is needed. Optional `-ProarVulkanHeadersLocal=<archive>` and `-ProarSpirvHeadersLocal=<archive>` Gradle properties allow offline source builds using local copies of the pinned Khronos header archives.

### Verifying your release APK

```sh
node_modules/roar/scripts/release-apk-check.sh android/app/build/outputs/apk/release/app-release.apk
# Or for a build that opted out of Hexagon (-ProarHexagon=false):
node_modules/roar/scripts/release-apk-check.sh --no-hexagon android/app/build/outputs/apk/release/app-release.apk
```

---

## Plain Android Apps (Kotlin or Java, no Expo)

### Option A: Local Maven repository (`-maven.zip`, recommended)

Download and verify `roar-android-v0.2.1-maven.zip`, then unzip it into a directory (its root contains `dev/azaeldrm/roar/roar-android/...`):

```sh
curl -fsSLO https://github.com/azaeldrm/roar/releases/download/v0.2.1/roar-android-v0.2.1-maven.zip
curl -fsSLO https://github.com/azaeldrm/roar/releases/download/v0.2.1/SHA256SUMS.txt
sha256sum --ignore-missing -c SHA256SUMS.txt
unzip -q roar-android-v0.2.1-maven.zip -d roar-maven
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
  implementation "dev.azaeldrm.roar:roar-android:0.2.1"
}
```

### Option B: Standalone `.aar`

Download and verify `roar-android-v0.2.1.aar`, copy it to `app/libs/`, and depend on it directly:

```groovy
// app/build.gradle
android {
  defaultConfig { minSdk = 31 }
  packaging { jniLibs { useLegacyPackaging = true } }
}
dependencies {
  implementation files("libs/roar-android-v0.2.1.aar")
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

The AAR declares `<uses-native-library>` for `libcdsprpc.so` (`required="false"`), ships its R8/ProGuard keep rules, and bundles `LICENSE`, `NOTICE`, and `LICENSES.md` under `META-INF/roar/`. The host app declares `android.permission.INTERNET` for model downloads and requests `RECORD_AUDIO` before calling `start()`.

```kotlin
val roar = Roar(context)
roar.listener = object : Roar.Listener {
  override fun onLevel(level: Float, ms: Long) { /* draw the waveform */ }
  override fun onModelChange(state: ModelState) { /* show the download */ }
}

// Optional HTTPS mirror for a built-in model (pinned byte size and SHA-256 still enforced)
roar.setModelMirror("nano", "https://models.example.com/roar/nano.gguf")
roar.downloadModel("nano")

// Or register a custom local or HTTPS-hosted Whisper / Cohere Transcribe 2 / Parakeet .gguf
// (Java callers can use CustomModel.builder(id, family)...build()):
roar.registerModel(
  CustomModel(
    id = "my-whisper",
    family = "whisper",
    path = "${context.filesDir}/my-whisper.gguf",
    name = "My Whisper",
  )
)

roar.start("nano", hints = "Traefik, AgentScreen.tsx") // the app asks for RECORD_AUDIO first
roar.stop(object : Roar.Callback {
  override fun onResult(heard: Heard?) { /* heard?.text; null when cancelled */ }
  override fun onError(error: RoarException) { /* error.code */ }
})

// Later, to remove a custom model (never deletes caller-owned path files):
roar.unregisterModel("my-whisper")
```

Properties and methods on `Roar`: `npuSupported`, `vulkanSupported`, `gpuSupported` (the same as `vulkanSupported`), `models` (built-in catalog IDs), `registeredModels`, `registerModel(model)`, `unregisterModel(id)`, `setModelMirror(id, url?)`, `downloadModel(model, mobileData = false, url = null, sha256 = null)`, `modelState(model)`, `deleteModel(model)`, `load(model, callback)`, `unload(callback)`, `transcribe(model, samples, hints?, language?, callback)`, `transcribeFile(model, wavPath, hints?, callback)`, `start(model, hints?)`, `stop(callback)`, `cancel()`, `close()`.

### In-memory transcription, preload, and explicit unload

Apps that record audio themselves (keeping speech off storage) can preload a model without `RECORD_AUDIO`, transcribe 16 kHz mono `FloatArray` PCM directly, inspect `route` / `fallbackReason` on `LoadResult` and `Heard`, and free model memory on an idle timer while keeping registrations and files:

```kotlin
// lowGpuPriority sets GGML_VK_PRIORITY=low (process-wide, sticky once any Roar asks,
// effective only before the first Vulkan library loads; default false leaves it untouched).
val roar = Roar(context, lowGpuPriority = true)

roar.load("nano", object : Roar.LoadCallback {
  override fun onLoaded(result: LoadResult?) {
    // result?.route ("NPU+Vulkan", "GPU+Vulkan", "CPU", ...), result?.loadMs, result?.warmUpMs, result?.fallbackReason
  }
  override fun onError(error: RoarException) { /* noModel, badModel, memory, load */ }
})

// samples is copied before transcribe() returns (caller may reuse/wipe immediately);
// language = null detects language on every built-in model that has more than one (older Cohere v1 custom models use English when null).
roar.transcribe("nano", samples, hints = "Traefik", language = null, object : Roar.Callback {
  override fun onResult(heard: Heard?) { /* heard?.text, heard?.route, heard?.fallbackReason */ }
  override fun onError(error: RoarException) { /* silent, noModel, failed, ... */ }
})

// Runs after queued work without interrupting anything (cancel() does not drop it); keeps files and registrations.
roar.unload(object : Roar.UnloadCallback {
  override fun onUnloaded(unloaded: Boolean) { /* true = freed; false = active/pending dictation or closed */ }
})
```

---

## C / C++ (`core/include/roar.h`)

### Prebuilt Android native tarball

Download, verify, and extract `roar-native-android-v0.2.1.tar.gz` into a directory of your choice (entries sit at the archive root: `lib/`, `dsp/`, `include/roar.h`, `LICENSE`, `NOTICE`, `LICENSES.md`, `README-native.txt`):

```sh
curl -fsSLO https://github.com/azaeldrm/roar/releases/download/v0.2.1/roar-native-android-v0.2.1.tar.gz
curl -fsSLO https://github.com/azaeldrm/roar/releases/download/v0.2.1/SHA256SUMS.txt
sha256sum --ignore-missing -c SHA256SUMS.txt
mkdir -p roar-native && tar xzf roar-native-android-v0.2.1.tar.gz -C roar-native
```

On Android, three libraries export the full `roar_*` C ABI from `include/roar.h` (each bound with `-Wl,-Bsymbolic`). **Link exactly ONE of them** into your binary:

- `lib/<abi>/libroar.so` (`arm64-v8a`, `x86_64`): CPU engine (needs only standard Android NDK libraries).
- `lib/arm64-v8a/libroar_vulkan.so`: Vulkan GPU + CPU engine (links system `libvulkan.so`; never package `libvulkan.so`).
- `lib/arm64-v8a/libroar_hexagon.so`: Hexagon v75 NPU + Vulkan GPU + CPU engine (links system `libvulkan.so` and device `libcdsprpc.so`; declare `<uses-native-library android:name="libcdsprpc.so" android:required="false" />`, unpack `dsp/libggml-htp-v75.so` outside `jniLibs/`, and pass its folder in `ep.dsp_lib_dir`).

```sh
"$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android31-clang" \
  -O2 -Iroar-native/include app.c -Lroar-native/lib/arm64-v8a -lroar_vulkan -Wl,-rpath,'$ORIGIN' -o app
```

### Desktop Linux / Windows source build

```sh
# CPU only (default; no Vulkan SDK or headers fetched):
cmake -S core -B core/build/host && cmake --build core/build/host

# With Vulkan GPU enabled (uses system glslc or NDK glslc and system libvulkan):
cmake -S core -B core/build/host-vk -DROAR_VULKAN=ON && cmake --build core/build/host-vk
```

This builds `libroar.so` (or `roar.dll` on Windows), exporting only `roar_*` functions.

```c
roar_engine_params ep;
roar_engine_params_init(&ep);
ep.model_path = "cohere-transcribe-2.0-nano-Q8_0.gguf";
ep.backend = ROAR_BACKEND_AUTO;           /* or ROAR_BACKEND_VULKAN / ROAR_BACKEND_HEXAGON / ROAR_BACKEND_CPU */
ep.decoder_backend = ROAR_BACKEND_VULKAN; /* when backend is ROAR_BACKEND_HEXAGON */
ep.pipeline_cache_dir = "/path/to/app/cache/vulkan-pipelines";
ep.dsp_lib_dir = "/path/to/app/files/dsp"; /* only needed for ROAR_BACKEND_HEXAGON */

roar_engine *engine = NULL;
if (roar_engine_load(&ep, &engine, NULL) != ROAR_OK) return 1;

roar_result *result = NULL;
if (roar_transcribe_long(engine, samples, count, 1, NULL, &result) == ROAR_OK) {
  /* use roar_result_text(result); don't log it */
}
roar_result_free(result);
roar_engine_free(engine);
```

---

### Known limits

- **Whisper can end a piece early.** After a pause or a change of speaker inside one piece, Whisper sometimes ends its text and leaves out the rest, and the status is still `ok`. OpenAI's own `whisper-small` weights do the same on the same audio (seen with an 8 s sentence after another reader's), so this is the model, not the engine. Pieces longer than 30 s make it more likely: use `roar_transcribe_long`, not `roar_transcribe`, for them.
- **Cancelling waits for the encoder.** `roar_cancel` stops a run between encoder and decoder steps, so on a slow CPU it can take a few seconds.

---

## Language Connectors

Each connector starts with a three-step quick start (install, link or set up, transcribe) and also exports the low-level functions (engine, chunker, splitting, merging, WAV, catalog) for custom audio pipelines.

| Connector | Transcribe a file | Live dictation | Model download | Read this |
|---|---|---|---|---|
| **Flutter** (Android) | yes | microphone, permission, controller, and widget | yes | [`bindings/flutter/roar_flutter`](bindings/flutter/roar_flutter/README.md) |
| **Dart** | yes | you supply the audio | yes | [`bindings/flutter/roar_dart`](bindings/flutter/roar_dart/README.md) |
| **Rust** | yes | you supply the audio | yes (`download` feature) | [`bindings/rust`](bindings/rust/README.md) |
| **Go** | yes | you supply the audio | yes | [`bindings/go`](bindings/go/README.md) |
| **Blood** (pre-alpha, `0.0.19`) | yes | you supply the audio | no, it only verifies a file | [`bindings/blood`](bindings/blood/README.md) |

They are tested on Linux x86-64. Windows and running the Flutter plugin on a phone are untested, and the core has no macOS build yet. The connectors aren't on crates.io or pub.dev yet, so their READMEs install them from this repository. There is no iOS support.

---

## TypeScript API

### `useRoarDictation` (React hook)

`useRoarDictation` wraps `createRecorder` and single-model download state (`onDownload`) with stable callback identities and unmount cleanup:

```tsx
import { buildHints, useRoarDictation } from "roar";

const dictation = useRoarDictation({
  model: "nano",
  hints: () => buildHints({ priority: ["my-host"], terms: ["AgentScreen.tsx"], recent: [lastMessage] }),
  onHeard: (meta) => console.log(meta.processor, meta.ms),
});

// dictation.status: "idle" | "starting" | "recording" | "transcribing"
// dictation.level, dictation.elapsedMs, dictation.error (VoiceError | null)
// dictation.modelState, dictation.download(options?), dictation.start(), dictation.stop(), dictation.cancel()
```

### Lower-level recorder, custom models, and download mirrors

```ts
import {
  buildHints,
  createRecorder,
  downloadModel,
  offeredModels,
  recommendedModel,
  registerModel,
  setModelMirror,
  unregisterModel,
  useModelStates,
  vulkanSupported,
} from "roar";

const states = useModelStates({ allowMobileData: false }); // catalog models only
const models = offeredModels();
const chosen = recommendedModel();

// Download a built-in model (Wi-Fi first by default) or from an HTTPS mirror
// (built-in models always verify their pinned byte size and SHA-256).
setModelMirror(chosen, "https://models.example.com/roar/nano.gguf");
downloadModel(chosen, { mobileData: false });

// Or register a custom local or HTTPS-hosted Whisper / Cohere Transcribe 2 / Parakeet .gguf:
registerModel({
  id: "my-whisper",
  family: "whisper",
  path: "/data/user/0/com.example.app/files/my-whisper.gguf",
  name: "My Whisper",
});
// Or HTTPS URL (sha256 required; size optional):
// registerModel({ id: "my-remote", family: "cohere", url: "https://...", sha256: "..." });
// Later: await unregisterModel("my-whisper"); // stops/unloads; never deletes caller's path file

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

`ModelId` remains the closed union of the six catalog IDs (`"whisper" | "whisperSmall" | "nano" | "cohere2b" | "parakeetUltra" | "parakeet110m"`), while `CustomModelId` and `AnyModelId` allow registered custom IDs across `createRecorder`, `useRoarDictation`, `downloadModel`, `modelState`, `deleteModel`, `dictationLine`, and `defaultPostProcess` (which also runs `fixSpelling` for custom `"cohere"` and `"parakeet"` models). `vulkanSupported()` reports whether Vulkan acceleration is used on this phone (Vulkan 1.2+, or a supported Arm Mali with 1.1+); `gpuSupported()` returns the same, because Vulkan is the only GPU backend.

### Subpath Exports

| Import | Contents |
|---|---|
| `roar` | Full SDK barrel (native bridge, models, custom registration/mirrors, hints, spelling, recorder, hooks) |
| `roar/native` | Raw Expo native module (`RoarVoice`) and TypeScript types (`ModelId`, `CustomModelId`, `AnyModelId`, `CustomModel`, `DownloadOptions`, `ModelState`, `Heard`, `VoiceErrorCode`) |
| `roar/models` | Capability probes (`npuSupported`, `vulkanSupported`, `gpuSupported`), catalog helpers, `registerModel`, `unregisterModel`, `registeredModels`, `setModelMirror`, `downloadModel`, `deleteModel`, formatting helpers |
| `roar/hints` | `buildHints`, `techWords`, `tokensIn`, `recentTexts`, `HINT_BUDGET` |
| `roar/spelling` | `fixSpelling`, `isOrdinary` (with SCOWL English word list) |
| `roar/recording` | `createRecorder`, `defaultPostProcess`, `insertSaid`, `VoiceError`, `VOICE_LINES`, `toVoiceError` |
| `roar/hooks` | `useRoarDictation`, `useModelStates`, `useVoiceEngine` |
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
11. Repository policy tests (`scripts/repo-policy.test.mjs` — zero proprietary references, pins in lockstep, `core/` and `android-core/` isolation, no prebuilt binaries in git, connector headers and versions in step, version/workflow/hygiene invariants, complete npm pack)
12. Core C++ tests (`core/tests/` — chunker, splitting, merging, WAV, C ABI, hints, language retry, cancelling)
13. Kotlin JVM tests (`jvm/` — pins, session fallback, NPU warm-up, and streaming, running the real C++ core)

To transcribe a real recording in the C++ tests, set `ROAR_TEST_MODEL` (a GGUF) and `ROAR_TEST_WAV`.

The connectors have their own test suites, which need a host build of `libroar`. CI runs Go, Rust, and Dart; see each connector's README. The real-model tests skip themselves unless both variables above are set.

Hexagon backend details live in [`core/hexagon/README.md`](core/hexagon/README.md).

## Releasing (Maintainers)

1. Update `"version"` in `package.json` (`android-core/build.gradle` and `android/build.gradle` read it automatically; `-ProarVersion` overrides it for tagged builds), then in the `bindings/` manifests that `npm run test:policy` lists. The connector READMEs and `site/index.html` name the tag in their install lines, so update those too. A Go release also needs the tag `bindings/go/v<version>` on the same commit; `go get …/bindings/go@v<version>` fails without it.
2. Run the **release** workflow (`.github/workflows/release.yml`) once manually via `workflow_dispatch` from `main` to populate the cached LLVM Hexagon toolchain on the default branch.
3. Push a semver tag (for example `git tag v0.2.1 && git push origin v0.2.1`). The workflow runs `npm run check`, builds and verifies the AAR (`scripts/build-aar.sh`, `scripts/verify-aar.sh`), packages all release archives (`scripts/package-release.sh`), runs end-to-end consumer smoke builds (`scripts/consumer-smoke.sh`), and attaches `roar-android-<ver>.aar`, `roar-android-<ver>-maven.zip`, `roar-native-android-<ver>.tar.gz`, `roar-<ver>.tgz`, and `SHA256SUMS.txt` to the GitHub Release.

## Migrating from 0.2.1 to the next release

- **`recommendedModel()` returns `nano` on every device.** It used to return `whisper` on phones with a supported NPU, and in the Go, Rust, and Dart packages also with a desktop GPU. The parameters are still accepted and no longer change the result. Choose `whisper` yourself if you want it.
- **`ModelId` has two new values,** `parakeetUltra` and `parakeet110m`, so a TypeScript `Record<ModelId, …>` or an exhaustive `switch` needs them too.

## Migrating from 0.2.0 to 0.2.1

- **OpenCL is gone, and Vulkan is the only GPU backend.** `arm64-v8a` builds package three native libraries instead of four: `libroar.so`, `libroar_vulkan.so`, and `libroar_hexagon.so` (the first two with `-ProarHexagon=false`). Remove any packaging rule for `libroar_opencl.so`; `scripts/verify-aar.sh` and `scripts/release-apk-check.sh` reject it. The AAR no longer declares `libOpenCL.so`.
- **`whisper` runs on Vulkan without an NPU**, on every GPU that Roar uses Vulkan on, then on the CPU.
- **`gpuSupported` now equals `vulkanSupported`.** It used to mean that OpenCL was usable, so it can change on some phones: true on a supported Arm Mali, false on an Adreno without Vulkan 1.2 or after Vulkan fails.
- **`recommendedModel()` picks `nano` on every phone without a supported NPU.** Before, it picked `whisper` when OpenCL was usable. Whisper Large-v3-Turbo still runs on the GPU there, but takes seconds for a short clip; choose it yourself if you want its accuracy. The `gpu` option is still accepted and no longer changes the result.
- **Custom models:** `gpu: "opencl"` is deprecated and runs on Vulkan.
- **C ABI (`ROAR_ABI_VERSION` stays `2`):** `ROAR_BACKEND_OPENCL` keeps its value but is deprecated; loading with it returns `ROAR_ERR_BACKEND`. Use `ROAR_BACKEND_VULKAN`. The built-in `whisper` model reports `ROAR_BACKEND_VULKAN` in `gpu_backend`.
- **Gradle:** `-ProarOpenclHeadersLocal` and `-ProarOpenclIcdLocal` no longer do anything.

## Migrating from 0.1.0 to 0.2.0

- **Existing Kotlin, Expo/TypeScript, and C ABI calls stay compatible.** Existing `Roar` methods, `createRecorder`, `useModelStates`, `useVoiceEngine`, `ModelId`, `downloadModel(id, mobileData)`, and `v0.1.0`-sized C ABI structs continue to work unchanged.
- **Four Android native libraries instead of three:** `arm64-v8a` builds now package `libroar_vulkan.so` alongside `libroar.so`, `libroar_opencl.so`, and `libroar_hexagon.so` (or the first three with `-ProarHexagon=false`). `libroar_hexagon.so` now links `libvulkan.so` + `libcdsprpc.so` instead of `libOpenCL.so`. If you use `scripts/release-apk-check.sh` or custom APK packaging scripts, update them to the v0.2.0 scripts.
- **C ABI additions (`ROAR_ABI_VERSION` stays `2`):** `roar_engine_params` adds `pipeline_cache_dir` and `low_priority` at the end behind `struct_size`; `roar_model_info` adds `gpu_backend`; `roar_backend` adds `ROAR_BACKEND_OPENCL`, `ROAR_BACKEND_VULKAN`, and `ROAR_BACKEND_AUTO`. Recompile against the new `roar.h` to use the new fields; callers linked against `roar-native-android` on Android can now link `libroar_vulkan.so` or `libroar_hexagon.so` directly (link exactly one).
- **C ABI fixes:** `roar_split` gives no pieces for an empty recording (it gave one of 0 samples, which `roar_transcribe` refuses) and pads a recording under 1.1 s with zeros as `roar.h` describes, so a piece's audio can be longer than `end - start`. `roar_result_language` returns the language you passed when the model used it (it was `NULL`).
- **New `gpuSupported()` vs. `vulkanSupported()`:** `gpuSupported()` keeps its v0.1.0 meaning (OpenCL GPU usable for Whisper Large-v3-Turbo); use `vulkanSupported()` to check Vulkan support.
- **Three new error codes:** `badModel`, `duplicateModel`, and `badUrl` for custom model registration and download mirrors.

## License

MIT (`LICENSE`). Third-party attributions and full license texts are in [`NOTICE`](NOTICE) and [`LICENSES.md`](LICENSES.md).
