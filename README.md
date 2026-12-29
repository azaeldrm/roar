# roar

On-device speech-to-text engine — a 100% **pure-Rust, zero-external-Cargo-dependency** engine (`engine/`) with a C ABI (`core/include/roar.h`), a plain Android library (`android-core/`), and an Expo module (`android/` + `src/`). Runs across **CPU**, **custom mobile Vulkan 1.1+ compute shaders**, and a **zero-SDK Qualcomm Hexagon DSP** backend (`assets/dsp/libroar_dsp_skel_v{73,75,79}.so`, no proprietary Qualcomm SDK or runtime), with **Live Text** streaming (`LocalAgreement-2`), verified single-file GGUF downloads (plus custom local `.gguf` models and download mirrors), and domain-aware spelling post-processing.

Everything runs **100% locally on the device**. No audio or transcript text ever leaves the device or is written to Android logs.

---

## Hardware & Model Matrix

Roar ships six built-in `Q8_0` GGUF catalog entries downloaded on demand from the Hugging Face mirror [`azaeldrm/roar-models`](https://huggingface.co/azaeldrm/roar-models) at commit `fda53dc9360b3abc18355711f361d61cbd368ed3` (or from a caller-configured HTTPS mirror via `setModelMirror`). Those six files are unmodified copies of the `Q8_0` GGUFs converted by [`handy-computer`](https://huggingface.co/handy-computer), at the upstream revisions listed in [`NOTICE`](NOTICE) and [`LICENSES.md`](LICENSES.md), from these weights:

- **Whisper**, by OpenAI: MIT for `whisper`, Apache-2.0 for `whisperSmall`.
- **Cohere Transcribe 2.0**, by Cohere: Apache-2.0 for `nano` and `cohere2b`.
- **Parakeet**: CC-BY-4.0, which asks you to credit the authors in your app. `parakeetUltra` is by Moondream, trained further from NVIDIA's Parakeet v3; `parakeet110m` is by NVIDIA.

Apps can also register custom local or HTTPS-hosted Whisper, Cohere Transcribe 2, and Parakeet `.gguf` models.

| Model ID | Model & Quant | NPU route (Hexagon v73/v75/v79) | GPU route (no NPU) | CPU fallback | Size | Hints / Spelling |
|---|---|---|---|---|---|---|
| `whisper` | Whisper Large-v3-Turbo (`Q8_0`) | Hexagon encoder + Vulkan GPU decoder | Vulkan GPU | CPU | 886 MB | Whisper prompt (200-token budget) |
| `whisperSmall` | Whisper Small (`Q8_0`) | Hexagon encoder + Vulkan GPU decoder | Vulkan GPU | CPU | 270 MB | Whisper prompt |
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

For every model, fallback stays on the same model inside the unified `libroar.so` and retries the same audio without losing or duplicating speech:

- **Snapdragon 8 Gen 2 / Gen 3 / Elite (Hexagon v73 / v75 / v79, `arm64-v8a`) with the DSP asset packaged:**
  `Hexagon encoder + Vulkan decoder` → `Hexagon encoder + CPU decoder` → `Vulkan GPU` → `CPU`.
- **Other `arm64-v8a` phones (no supported Hexagon NPU):** `Vulkan GPU` → `CPU`, for every model.
- **Parakeet:** the decoder is small and always runs on the CPU, so the NPU phone starts at `Hexagon encoder + CPU decoder`, and `Vulkan GPU` means the encoder.
- **Driver protection:** After a Vulkan load or runtime failure (excluding out-of-memory and cancellation), Roar skips all Vulkan routes for the rest of the process (`Hexagon + CPU` and `CPU` remain available). A persistent crash guard tracks unfinished first Vulkan loads per app version and OS fingerprint and disables Vulkan automatically after two crashes in a row.
- **Arm Mali:** Roar includes custom shaders for Mali GPUs with 16-wide subgroups (subgroup arithmetic in compute, `shaderFloat16`, `scalarBlockLayout`). The Android library queries the Vulkan driver before using it: a Mali that has them runs every model on Vulkan, from Vulkan 1.1 up; any other Mali stays on the CPU. Every other GPU needs Vulkan 1.2+.
- **Adreno:** Custom mobile compute shaders (`engine/shaders/`) use integer bit-extraction for IEEE-754 binary16 → binary32 conversion so Adreno GPUs never flush FP16 subnormals to zero.
- **GPU coverage:** Previously validated on Adreno 750 and one Arm Mali-G710 (see [Benchmarks](#benchmarks-historical-baseline)). **Parakeet has not been tested on any Mali. Other Mali GPUs, Samsung Xclipse, and Imagination GPUs have not been tested**; C and C++ callers choose the backend themselves (`ROAR_BACKEND_AUTO` takes any usable Vulkan GPU and does not make the Mali check).

---

## Live Text

By default a dictation gives its text when you stop. With `live` on, the same model also writes while the person speaks, as `{ committed, partial }`:

- **`committed`** is locked. It only ever grows, and at the end it is the whole text.
- **`partial`** is a guess at the phrase being spoken. It may change until its words are locked, usually the last two or three.
- **`committed + partial` is the text so far.** Join them exactly as they are: `partial` starts with a space when one belongs there.

| Layer | Turn it on | Updates |
|---|---|---|
| React hook | `useRoarDictation({ model, live: true })` | `dictation.committed`, `dictation.partial` |
| TypeScript recorder | `createRecorder(model, hints, { live: true })` | `recorder.onTranscript(({ committed, partial }) => …)` |
| Kotlin, Roar's microphone | `roar.start(model, hints, live = true)` | `Roar.Listener.onTranscript(committed, partial)` |
| Kotlin, your own audio | `roar.openLive(model, hints, language, listener)` | `TranscriptListener.onTranscript(committed, partial)` |
| C / C++ | `roar_live_create`, `roar_live_feed`, `roar_live_step` | `roar_live_update` |
| Connectors | `live` in the session or dictation options | see each connector's README |

How it works (`LocalAgreement-2`): the phrase being spoken is transcribed again and again, first after 0.8 s of speech. Words lock as soon as two guesses in a row agree on them, except the last two, and the rest of the phrase locks at a 0.7 s pause or after 20 s. A locked word stays as it was, even if the model later hears it differently. Nothing is transcribed in silence. How often depends on the processor that ran last:

| Processor | Shortest time between guesses |
|---|---|
| Hexagon NPU | 0.6 s |
| GPU | 0.8 s |
| CPU | 1.2 s, and guesses take at most half of the time |

A guess never starts sooner after the previous one started than that one took, so work can't pile up. When one run takes over 2.5 s there are no guesses, and text comes a phrase at a time.

What to expect: with `nano` on a Galaxy S24 Ultra's NPU, the first words came about 1.0 s after speech began, then about 1.3 updates a second, and the final text was as accurate as without live text (3.8% word errors over 80 clips, with `fixSpelling`). Those numbers come from a command-line prototype with the same timing that locked words only at pauses. With early word locking (`LocalAgreement-2`), the same 80 clips on a PC gave 3.5%, the same as without it, and usually two words were still open. The first guess of a phrase often has a wrong last word, which corrects itself. Live text computes far more (about a third of the time on that phone), so it uses more battery; how much more has not been measured. It has not been tried live on any other phone.

---

## Benchmarks (Historical Baseline)

> [!NOTE]
> The numbers below were measured on a **prior C++ baseline (`v0.2.0`–`v0.2.1`)** on a single Samsung Galaxy S24 Ultra (Snapdragon 8 Gen 3, Hexagon v75, Adreno 750) and one Lenovo Tab Extreme (Arm Mali-G710). They remain here as reference targets while the pure-Rust engine is benchmarked across devices. Samsung Xclipse and Windows GPUs have not been tested.

Speed is for an 11 s clip over two rounds (sustained over 7 dictation clips); RTF is processing time divided by audio length over 7 clips (lower is faster). Word Error Rate (WER) is over 80 dictation clips.

### In an installed release app (v0.2.0 / v0.2.1 baseline)

The same 11 s clip through `transcribeFile`, model already loaded and warmed up, two or more runs. Every run had 0 word errors.

| Model | Galaxy S24 Ultra, Hexagon + Vulkan | Galaxy S24 Ultra, no NPU | Lenovo Tab Extreme (Mali-G710), Vulkan | Lenovo Tab Extreme, CPU |
|---|---|---|---|---|
| `nano` | 269–310 ms | Vulkan: 466–470 ms | 556–617 ms | 796–994 ms |
| `whisperSmall` | 696–698 ms | Vulkan: 1,471–1,474 ms | 1,726–1,750 ms | 3,420–3,452 ms |
| `cohere2b` | 630–684 ms | Vulkan: 1,633–1,635 ms | 2,062–2,118 ms | 3,612–4,095 ms |
| `whisper` | 1,029–1,042 ms | Vulkan: 3,736–6,416 ms | 7,008–7,046 ms | 17,009–17,462 ms |

### Hexagon v75 encoder with Vulkan decoder (command-line baseline)

| Model | Hexagon + Vulkan decoder (11 s clip: total, enc / dec) | RTF | WER (80 clips) | Previous CPU/OpenCL decoder (11 s clip, RTF) |
|---|---|---|---|---|
| `nano` | 358 ms (132 / 188), 366 ms (136 / 182) | 0.035–0.037 | 4.38% | CPU: 567–584 ms (RTF 0.065) |
| `cohere2b` | 736 ms (395 / 294), 745 ms (399 / 298) | 0.073 | 2.69% | CPU: 946–970 ms (RTF 0.106–0.108) |
| `whisperSmall` | 643 ms (139 / 445), 699 ms (140 / 496) | 0.068–0.071 | — | CPU: 1,236–1,238 ms (RTF 0.139–0.141) |
| `whisper` | 1,052 ms (554 / 427), 1,094 ms (568 / 427) | 0.093 | 5.72% | OpenCL: 1,158–1,162 ms (RTF 0.107, WER 5.81%) |

### Parakeet (command-line baseline, CPU decoder on every route)

| Model | Route | 11 s clip (two rounds) | Encoder / decoder | WER (80 clips) |
|---|---|---|---|---|
| `parakeet110m` | Hexagon NPU | 150 ms, 147 ms | 87 / 30, 84 / 48 ms | 7.62% |
| `parakeet110m` | Vulkan GPU | 245 ms, 260 ms | — | 7.86% |
| `parakeet110m` | CPU | 283 ms, 426 ms | — | 8.06% |
| `parakeetUltra` | Hexagon NPU | 222 ms, 254 ms | 134 / 69, 136 / 91 ms | 4.87% |
| `parakeetUltra` | Vulkan GPU | 668 ms, 691 ms | — | 4.55% |
| `parakeetUltra` | CPU | 1,267 ms, 889 ms | — | 4.46% |

With `fixSpelling` (on by default in the TypeScript SDK), WER on the NPU drops to 4.60% for `parakeetUltra` and 7.43% for `parakeet110m`.

### Arm Mali-G710, Vulkan 1.1 (command-line baseline)

One Lenovo Tab Extreme (MediaTek Dimensity 9000, Mali-G710 MC10, driver `r32p1`, Vulkan 1.1.177), 7 dictation clips per model, CPU with 4 threads:

| Model | Vulkan (11 s clip, RTF) | CPU (11 s clip, RTF) | Vulkan faster by (RTF) |
|---|---|---|---|
| `nano` | 706 ms, 0.076 | 959 ms, 0.094 | 1.2× |
| `whisperSmall` | 1,766 ms, 0.161 | 3,894 ms, 0.327 | 2.0× |
| `cohere2b` | 2,176 ms, 0.206 | 3,801 ms, 0.372 | 1.8× |
| `whisper` | 7,563 ms, 0.601 | 20,538 ms, 1.616 | 2.7× |

After loading a model on an NPU or Vulkan route, Roar runs a short cancellable background warm-up on the speech thread so the first dictation pays less cold-start overhead.

---

## Architecture

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the complete file map.

| Folder | What it is | Depends on |
|---|---|---|
| [`engine/`](engine/) | 100% pure-Rust Cargo workspace (zero external Cargo dependencies): `roar-core` (GGUF, mel, chunker, merging, live text, tokenizer, PhraseBoost, catalog), `roar-cpu`, `roar-vulkan` (custom mobile Vulkan 1.1+ compute shaders), `roar-hexagon` (zero-SDK FastRPC host), `roar-abi` (unified `libroar.so` + optional zero-dep `jni` feature), plus `engine/shaders/` and `engine/dsp/roar_dsp/`. | None (std only; NDK `glslc` for shaders, LLVM Hexagon for DSP skeletons) |
| [`core/`](core/) | Public C ABI header ([`core/include/roar.h`](core/include/roar.h), ABI-2, 62 `roar_*` functions including `roar_live_*`) and single catalog source [`core/models.json`](core/models.json). | — |
| [`android-core/`](android-core/) | Plain Android library (no Expo, no React): Kotlin `Roar` API, microphone, downloads, DSP asset extraction, NPU/GPU/CPU routing and fallback, and Gradle Rust/DSP build (`gradle/roar-native.gradle`). | `engine/`, `core/include/roar.h` |
| [`android/`](android/) + `src/` | Expo module `RoarVoice` and the TypeScript SDK: a thin adapter over `Roar`. | `android-core/` |
| [`bindings/`](bindings/) | Language connectors: Go, Rust, Dart/Flutter, and Blood. See [Language Connectors](#language-connectors). | C ABI (`core/include/roar.h`); the Flutter plugin also uses `android-core/` |

[`core/models.json`](core/models.json) is the only place where models, hashes, sizes, and pinned reference/toolchain commits are written. `engine/crates/roar-core/build.rs` reads it directly, and `npm run gen:catalog` writes the Kotlin (`Catalog.kt`) and TypeScript (`src/catalog.ts`) copies from it.

Expo autolinking sees only `android/`, which compiles `android-core/`'s sources into the same Gradle project, so an app needs no `settings.gradle` changes.

---

## Key Design Points

- **Unified single `libroar.so` + multi-gen Hexagon DSP skeletons:**
  - `lib/<abi>/libroar.so` (`arm64-v8a`, `x86_64`) — One self-contained native library built from the pure-Rust workspace (`engine/`), exporting all 62 `roar_*` C ABI functions (`roar.map`) plus JNI entry points (`roar_jni.map`) on Android and `jvm/`.
  - **Zero `libvulkan.so` / `libcdsprpc.so` / `libc++_shared.so` in `DT_NEEDED`:** `libroar.so` depends only on standard Android libraries (`libandroid.so`, `liblog.so`, `libm.so`, `libdl.so`, `libc.so`). Runtime `dlopen` is strictly allowlisted to hardcoded `"libvulkan.so"`, `"libvulkan.so.1"`, `"libcdsprpc.so"`, and `"/vendor/lib64/libcdsprpc.so"` with `RTLD_NOW | RTLD_LOCAL`.
  - **Custom mobile Vulkan 1.1+ compute shaders** (`engine/shaders/`) compiled to SPIR-V at build time with the Android NDK's bundled `glslc` (no external Vulkan SDK or header archives needed).
  - **Multi-gen zero-SDK Hexagon DSP skeletons** (`assets/dsp/libroar_dsp_skel_v{73,75,79}.so` + `.sha256` sidecars, Snapdragon 8 Gen 2 / Gen 3 / Elite) compiled with the pinned upstream Apache-2.0 LLVM Hexagon toolchain and unpacked and SHA-256 verified into app private storage on first load. No proprietary Qualcomm SDK or runtime is linked or packaged.
  - Every library is checked by `scripts/verify-aar.sh` and `scripts/release-apk-check.sh` for 16 KB `PT_LOAD` alignment, exact `DT_NEEDED`, exact symbol exports, forbidden imports (`fork`, `execlp`, `execve`, `prctl`, `system`), and zero build-machine path leaks (`--remap-path-prefix` / `-ffile-prefix-map`).
- **Transcribe while talking & Live Text** (`engine/crates/roar-core/src/audio/`, `Session.kt`, `Recorder.kt`):
  - The causal 50 ms chunker (`roar_chunker`) cuts at natural pauses (>= 350 ms below adaptive noise floor after 12 s) or 30 s lowest-energy safety valve (with 1 s overlap), while keeping a fixed speech threshold (RMS 0.004) for leading/trailing speech edge preservation.
  - Carries detected language from piece 0 across subsequent pieces (Whisper), merges overlap cuts and mid-sentence thinking pauses (`roar_merge_texts`), and performs automatic route fallback (NPU → GPU → CPU) on the same model without losing or duplicating audio.
  - [Live Text](#live-text) (`engine/crates/roar-core/src/audio/live.rs`) is one engine-free state machine shared by every layer: it uses `LocalAgreement-2` to lock words early, retries blank results, and guarantees that committed text never changes.
- **Tamper-proof downloads, custom models & mirrors** (`ModelStore.kt`, `ModelPin.kt`):
  - Built-in models always enforce their pinned byte size and SHA-256 even when downloaded from an HTTPS mirror. Custom models can be registered from a local `.gguf` file (validated for readable `GGUF` magic, never deleted by Roar) or an HTTPS URL with a required SHA-256, with resumable HTTP Range transfers and Wi-Fi-first scheduling.

---

## Installation

Roar is **not** published on the npm registry or Maven Central. Prebuilt release files are distributed as GitHub Release assets (examples below use `v0.1.0` as a version placeholder — substitute the tag you are installing):

| Release file | Audience |
|---|---|
| `roar-<ver>.tgz` | Expo / React Native package with prebuilt `arm64-v8a` + `x86_64` `libroar.so` and Hexagon DSP assets baked in |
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

Optional build-time configuration (for example, omitting the Hexagon NPU DSP assets or restricting ABIs):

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

In prebuilt mode, **Roar itself needs no Rust toolchain, Android NDK, or LLVM Hexagon toolchain** (Expo and React Native still compile their own native code with the Android NDK and CMake, which the Android Gradle plugin installs when the SDK licences are accepted). Prebuilt mode honours `{ "hexagon": false }` / `-ProarHexagon=false` (omits `assets/dsp/libroar_dsp_skel_v{73,75,79}.so`) and `reactNativeArchitectures` (packages only the requested supported ABIs). Setting `armArch` in plugin options (or `-ProarArmArch=...`) forces a source build.

> [!IMPORTANT]
> The plugin sets `expo.useLegacyPackaging=true` in `android/gradle.properties` so native `.so` libraries stay compressed in the APK, raises `android.minSdkVersion` to at least `31`, and defaults `reactNativeArchitectures` to `arm64-v8a,x86_64`. After adding or changing plugin options, run `npx expo prebuild -p android --clean`.

### 2. Local checkout with prebuilt native libraries (`roarPrebuiltDir`)

If you install Roar from a local git checkout (`"roar": "file:../roar"`), you can still skip compiling Roar's Rust and Hexagon DSP code by extracting `roar-native-android-v0.1.0.tar.gz` into a directory and pointing Gradle at it:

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
1. `-ProarBuildFromSource=true` or non-empty `-ProarArmArch=...` (including plugin `{ "armArch": "..." }`) — **source build** via Cargo/NDK
2. `-ProarPrebuiltDir=<path>` or env `ROAR_PREBUILT_DIR` — **prebuilt** from that directory (same `lib/<abi>/libroar.so` + `dsp/` layout as `roar-native-android-<ver>.tar.gz`)
3. Bundled `android-core/prebuilt/` (present inside `roar-<ver>.tgz`) — **prebuilt** automatically
4. Otherwise (e.g. a plain git checkout with `"roar": "file:../roar"`) — **source build** via Cargo/NDK

Pass `-ProarVersion=<ver>` to override the Gradle library version (a leading `v` is stripped; by default Gradle reads `package.json`).

**Source-build prerequisites (only needed when building Roar's native code from source):**

Install the Rust targets (`aarch64-linux-android`, `x86_64-linux-android`) and the Android SDK NDK (which bundles `glslc` for compiling custom Vulkan shaders in `engine/shaders/`):

```sh
rustup target add aarch64-linux-android x86_64-linux-android
sdkmanager "ndk;27.1.12297006"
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

**Without the toolchain (source builds):** Gradle sync, JVM tests, and `x86_64`-only emulator builds work normally without LLVM. An `arm64-v8a` source build fails fast before building DSP skeletons with instructions to either run `scripts/build-hexagon-toolchain.sh` or opt out with `-ProarHexagon=false` (or `{ "hexagon": false }` in the Expo plugin) for a CPU + Vulkan-only build. Custom Vulkan compute shaders compile with the Android NDK's bundled `glslc`; no external Vulkan SDK or header archives are required.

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

Include the library in `settings.gradle`, keeping `engine/` and `core/` beside `android-core/` as in this repository (needs the source-build prerequisites above unless `-ProarPrebuiltDir` / `ROAR_PREBUILT_DIR` is set):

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

Properties and methods on `Roar`: `npuSupported`, `vulkanSupported`, `gpuSupported` (the same as `vulkanSupported`), `models` (built-in catalog IDs), `registeredModels`, `registerModel(model)`, `unregisterModel(id)`, `setModelMirror(id, url?)`, `downloadModel(model, mobileData = false, url = null, sha256 = null)`, `modelState(model)`, `deleteModel(model)`, `load(model, callback)`, `unload(callback)`, `transcribe(model, samples, hints?, language?, callback)`, `transcribeFile(model, wavPath, hints?, callback)`, `start(model, hints?, live = false)`, `openLive(model, hints?, language?, listener)`, `stop(callback)`, `cancel()`, `close()`.

### In-memory transcription, preload, and explicit unload

Apps that record audio themselves (keeping speech off storage) can preload a model without `RECORD_AUDIO`, transcribe 16 kHz mono `FloatArray` PCM directly, inspect `route` / `fallbackReason` on `LoadResult` and `Heard`, and free model memory on an idle timer while keeping registrations and files:

```kotlin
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

### Live Text from your own audio

For keyboards and other apps that own the microphone. It needs no `RECORD_AUDIO` from Roar, and it takes the same slot as `start()`, so one replaces the other. A `start()` recording ends at 60 s; `openLive` has no limit, and keeps its audio in memory until it ends (about 115 MB an hour).

```kotlin
val live = roar.openLive("nano", hints = "Traefik") { committed, partial ->
  show(committed + partial) // on a background thread
}
live.feed(samples) // 16 kHz mono ShortArray or FloatArray, any length; never waits for a transcription
live.finish(object : Roar.Callback {
  override fun onResult(heard: Heard?) { /* heard?.text is the last committed */ }
  override fun onError(error: RoarException) { /* silent, muted, failed, ... */ }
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

On Android, a single unified library `lib/<abi>/libroar.so` (`arm64-v8a`, `x86_64`) exports all 62 `roar_*` functions from `include/roar.h` (bound with `-Wl,-Bsymbolic`):

- Links only standard Android NDK libraries (`libandroid.so`, `liblog.so`, `libm.so`, `libdl.so`, `libc.so`).
- Loads system `libvulkan.so` and device `libcdsprpc.so` dynamically at runtime via allowlisted `dlopen` (`RTLD_NOW | RTLD_LOCAL`); never package them.
- For Hexagon NPU acceleration, declare `<uses-native-library android:name="libcdsprpc.so" android:required="false" />`, unpack `dsp/libroar_dsp_skel_v{73,75,79}.so` outside `jniLibs/`, and pass that folder in `ep.dsp_lib_dir`.

```sh
"$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android31-clang" \
  -O2 -Iroar-native/include app.c -Lroar-native/lib/arm64-v8a -lroar -Wl,-rpath,'$ORIGIN' -o app
```

### Desktop Linux / Windows source build

```sh
# CPU only (default):
cargo build --manifest-path engine/Cargo.toml --release -p roar-abi

# With Vulkan GPU enabled (uses system glslc or NDK glslc and system libvulkan):
cargo build --manifest-path engine/Cargo.toml --release -p roar-abi --features vulkan
```

This builds `engine/target/release/libroar.so` (or `roar.dll` on Windows), exporting only `roar_*` functions.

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

[Live Text](#live-text), here on one thread. In an app, feed on the audio thread and step on another: feeding never waits for a transcription.

```c
roar_live *live = roar_live_create(NULL);
roar_live_update update;
roar_live_update_init(&update);

while (read_microphone(pcm, &count)) {
  roar_live_feed(live, pcm, count, NULL);
  do {
    if (roar_live_step(live, engine, NULL, 0, &update) != ROAR_OK) return 1;
    if (update.changed) show(update.committed, update.partial);
  } while (update.ran);
}
roar_live_finish(live, NULL, NULL);
do {
  if (roar_live_step(live, engine, NULL, 0, &update) != ROAR_OK) return 1;
} while (!update.done);
/* update.committed is the final text */
roar_live_free(live);
```

A host that runs the engine itself can use `roar_live_next` and `roar_live_accept` instead of `roar_live_step`.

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

With `live: true` it also returns the [Live Text](#live-text). `stop()` returns the same text that was shown:

```tsx
const dictation = useRoarDictation({ model: "nano", live: true });

<Text>
  {dictation.committed}
  <Text style={{ opacity: 0.6 }}>{dictation.partial}</Text>
</Text>
```

Spelling fixes run on text as it is committed, and a word that may be the start of a hinted name (`agent` in `agent screen.tsx`) stays in `partial` until the rest is locked too. If you pass your own `postProcess`, live text stays as the model wrote it, and `stop()` returns your function's result for the whole text.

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

It needs JDK 17, Rust (with `cargo`), `unzip`, and `zip`, with no Android SDK or LLVM Hexagon toolchain required. `npm run check` runs:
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
11. Repository policy tests (`scripts/repo-policy.test.mjs` — zero proprietary references, zero external Cargo deps, pins in lockstep, `engine/`/`core/`/`android-core/` isolation, no prebuilt binaries in git, connector headers and versions in step, version/workflow/hygiene invariants, complete npm pack)
12. Rust engine tests (`engine/` — chunker, splitting, merging, live text, WAV, C ABI, hints, language retry, cancelling)
13. Kotlin JVM tests (`jvm/` — pins, session fallback, NPU warm-up, streaming, and live text, running the real Rust engine via host `libroar.so`)

To transcribe a real recording in the engine tests, set `ROAR_TEST_MODEL` (a GGUF) and `ROAR_TEST_WAV`.

The connectors have their own test suites, which need a host build of `libroar`. CI runs Go, Rust, and Dart; see each connector's README.

## Releasing (Maintainers)

1. Update `"version"` in `package.json` (`android-core/build.gradle` and `android/build.gradle` read it automatically; `-ProarVersion` overrides it for tagged builds), then in the `bindings/` manifests that `npm run test:policy` lists. The connector READMEs and `site/index.html` name the tag in their install lines, so update those too. A Go release also needs the tag `bindings/go/v<version>` on the same commit; `go get …/bindings/go@v<version>` fails without it.
2. Run the **release** workflow (`.github/workflows/release.yml`) once manually via `workflow_dispatch` from `main` to populate the cached LLVM Hexagon toolchain on the default branch.
3. Push a semver tag (for example `git tag v0.1.0 && git push origin v0.1.0`). The workflow runs `npm run check`, builds and verifies the AAR (`scripts/build-aar.sh`, `scripts/verify-aar.sh`), packages all release archives (`scripts/package-release.sh`), runs end-to-end consumer smoke builds (`scripts/consumer-smoke.sh`), and attaches `roar-android-<ver>.aar`, `roar-android-<ver>-maven.zip`, `roar-native-android-<ver>.tar.gz`, `roar-<ver>.tgz`, and `SHA256SUMS.txt` to the GitHub Release.

## License

MIT (`LICENSE`). Third-party attributions and full license texts are in [`NOTICE`](NOTICE) and [`LICENSES.md`](LICENSES.md).
