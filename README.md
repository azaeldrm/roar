# roar

On-device speech-to-text engine — a 100% **pure-Rust, zero-external-Cargo-dependency** engine (`engine/`) with a C ABI (`core/include/roar.h`, C ABI v1, 62 `roar_*` exports implementing the shared engine contract), a unified **`2.44 MiB` (`2.56 MB`) Android AAR** (`android-core/`, `~1.8 MiB` with `-ProarHexagon=false`, `2.3 MB` consumer Maven APK footprint), and an Expo module (`android/` + `src/`). Runs across **CPU**, **custom mobile Vulkan 1.1+ compute shaders**, and a **zero-SDK Qualcomm Hexagon DSP** backend (`assets/dsp/libroar_dsp_skel_v{73,75,79}.so`, **100% DSP-resident with zero Vulkan on NPU** for Cohere & Whisper; no proprietary Qualcomm SDK or runtime), with opt-in **Rolling Live Streaming (`LocalAgreement-2`)**, verified single-file GGUF downloads (plus custom local `.gguf` models and download mirrors), and domain-aware spelling post-processing.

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
| `whisper` | Whisper Large-v3-Turbo (`Q8_0`) | Hexagon NPU (**100% DSP, 0 Vulkan**) | Custom Vulkan GPU | CPU | 845 MiB (886 MB) | Whisper prompt (200-token budget) |
| `whisperSmall` | Whisper Small (`Q8_0`) | Hexagon NPU (**100% DSP, 0 Vulkan**) | Custom Vulkan GPU | CPU | 257 MiB (270 MB) | Whisper prompt |
| `nano` | Cohere Transcribe 2.0-nano (`Q8_0`) | Hexagon NPU (**100% DSP, 0 Vulkan**) | Custom Vulkan GPU | CPU | 504 MiB (528 MB) | In-DSP PhraseBoost + `fixSpelling` (SCOWL) |
| `cohere2b` | Cohere Transcribe 2.0 2B (`Q8_0`) | Hexagon NPU (**100% DSP, 0 Vulkan**) | Custom Vulkan GPU | CPU | 2.24 GiB (2.35 GB) | In-DSP PhraseBoost trie + `fixSpelling` |
| `parakeetUltra` | Moondream Parakeet Ultra (`Q8_0`) | Hexagon DSP encoder + CPU TDT decoder | Custom Vulkan GPU encoder + CPU decoder | CPU | 706 MiB (740 MB) | Decoder phrase boost + `fixSpelling` |
| `parakeet110m` | NVIDIA Parakeet TDT-CTC 110M (`Q8_0`) | Hexagon DSP encoder + CPU TDT decoder | Custom Vulkan GPU encoder + CPU decoder | CPU | 129 MiB (135 MB) | Decoder phrase boost + `fixSpelling` |

### Which model to choose

- **`nano`** is the recommended default, and what `recommendedModel()` returns on every device: fast, and more accurate than any other model its size or smaller.
- **`cohere2b`** is the most accurate, and the largest.
- **`parakeetUltra`** is the fastest accurate model on an NPU. It covers 25 European languages (Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Greek, Hungarian, Italian, Latvian, Lithuanian, Maltese, Polish, Portuguese, Romanian, Russian, Slovak, Slovenian, Spanish, Swedish, and Ukrainian).
- **`parakeet110m`** is the smallest and fastest, for English dictation. It makes more mistakes than the others, mostly on technical terms, so pass hints.
- **`whisper`** covers the most languages, and **`whisperSmall`** does so in a smaller download.

### Routing & Fallback

For every model, fallback stays on the same model inside the unified `libroar.so` and retries the same audio without losing or duplicating speech:

- **Snapdragon 8 Gen 2 (`v73` / SM8550), Snapdragon 8 Gen 3 (`v75` / SM8650), and Snapdragon 8 Elite (`v79` / SM8750) (`arm64-v8a`) with the DSP asset packaged:**
  - **Cohere & Whisper:** `Hexagon NPU (100% DSP, 0 Vulkan)` → `Hexagon encoder + CPU decoder` → `Custom Vulkan GPU` → `CPU`.
  - **Parakeet:** `Hexagon DSP encoder + CPU TDT decoder` → `Custom Vulkan GPU encoder + CPU decoder` → `CPU`.
- **Other `arm64-v8a` phones (no supported Hexagon NPU):** `Custom Vulkan GPU` → `CPU`, for every model.
- **Driver protection:** After a Vulkan load or runtime failure (excluding out-of-memory and cancellation), Roar skips all Vulkan routes for the rest of the process (`Hexagon + CPU` and `CPU` remain available). A persistent crash guard tracks unfinished first Vulkan loads per app version and OS fingerprint and disables Vulkan automatically after two crashes in a row.
- **Arm Mali:** Roar includes custom shaders for Mali GPUs with 16-wide subgroups (subgroup arithmetic in compute, `shaderFloat16`, `scalarBlockLayout`). The Android library queries the Vulkan driver before using it: a Mali that has them runs every model on Vulkan, from Vulkan 1.1 up; any other Mali stays on the CPU. Every other GPU needs Vulkan 1.2+.
- **Adreno:** Custom mobile compute shaders (`engine/shaders/`) use integer bit-extraction for IEEE-754 binary16 → binary32 conversion so Adreno GPUs never flush FP16 subnormals to zero.
- **GPU coverage:** Verified live on Adreno 750 (Galaxy S24 Ultra, see [Benchmarks](#benchmarks)). **Parakeet has not been tested on any Mali. Other Mali GPUs, Samsung Xclipse, and Imagination GPUs have not been tested**; C and C++ callers choose the backend themselves (`ROAR_ROUTE_AUTO` takes any usable Vulkan GPU and does not make the Mali check).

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
| Kotlin, Roar's microphone | `RoarRecorder.start(hints, live = true, language, listener)` | `TranscribeListener.onText(committed, partial)` |
| Kotlin, your own audio | `RoarLiveSession(roar, hints, language, listener)` | `TranscribeListener.onText(committed, partial)` |
| C / C++ | `roar_live_create`, `roar_live_feed`, `roar_live_step` | `roar_live_update` |
| Connectors | `live` in the session or dictation options | see each connector's README |

How it works (`LocalAgreement-2`): the phrase being spoken is transcribed again and again, first after 0.8 s of speech. Words lock as soon as two guesses in a row agree on them, except the last two, and the rest of the phrase locks at a 0.7 s pause or after 20 s. A locked word stays as it was, even if the model later hears it differently. Nothing is transcribed in silence. How often depends on the processor that ran last:

| Processor | Shortest time between guesses |
|---|---|
| Hexagon NPU | 0.6 s |
| GPU | 0.8 s |
| CPU | 1.2 s, and guesses take at most half of the time |

A guess never starts sooner after the previous one started than that one took, so work can't pile up. When one run takes over 2.5 s there are no guesses, and text comes a phrase at a time.

What to expect: with `nano` and early rolling word-locking (`LocalAgreement-2`), words lock once 2 updates agree (holding back the trailing ~2 words) with **0 committed mutations**, **0 noise hallucinations**, and **`3.50%` WER** with `fixSpelling` on 80-clip dictation. The first guess of a phrase often has a wrong last word, which corrects itself before locking. Live text runs more inference than pause-only transcription, so it uses more battery; how much more has not been measured. It has not been tried live on any other phone.

---

## Benchmarks

Measured on **Galaxy S24 Ultra (Snapdragon 8 Gen 3, SM8650, Hexagon v75 + Adreno 750 + ARMv8.6-A `i8mm`/`dotprod`/NEON, `low_power=0`, `Thermal Status: 0`)** — **100% pure Rust (`v0.1.1`)**, zero external Cargo dependencies, zero Qualcomm SDK. **100% DSP-resident Cohere & Whisper runs hold 12–19 MiB host RSS with zero Vulkan mappings.**

### 11 s JFK clip (warm median, all 3 backends) & 80-clip dictation (NPU)

| Model | Size | Backend | Warm (enc / dec) | Steady / Peak RSS | 80-clip dictation median | Word accuracy (WER) |
|---|---|---|---|---|---|---|
| **`parakeet110m`** | 129 MiB | **Hexagon NPU (DSP enc + CPU TDT dec)** | **89.9 ms** (min `88.2 ms`) | **15.9 / 25.0 MiB** | **67.6 ms** | **92.14%** (`7.86%` w/ hints; `10.14%` plain) |
| `parakeet110m` | 129 MiB | **CPU (6 threads, ARM64 NEON/`i8mm`)** | **123.3 ms** (104.5 / 2.8) | 23.6 / 180.9 MiB | — | **92.14%** (`7.86%` w/ hints) |
| `parakeet110m` | 129 MiB | Custom Vulkan (Adreno 750) + CPU dec | 192.6 ms (154.4 / 26.7) | 171.6 / 178.0 MiB | — | — |
| **`parakeetUltra`** | 706 MiB | **Hexagon NPU (DSP enc + CPU TDT dec)** | **214.3 ms** (min `202.9 ms`) | **68.1 / 74.6 MiB** | **144.8 ms** | **95.45%** (`4.55%` w/ hints; `4.88%` plain) |
| `parakeetUltra` | 706 MiB | **CPU (6 threads, ARM64 NEON/`i8mm`)** | **559.0 ms** (521.0 / 10.6) | 69.1 / 812.8 MiB | — | **95.74%** (`4.26%` w/ hints) |
| `parakeetUltra` | 706 MiB | Custom Vulkan (Adreno 750) + CPU dec | 783.5 ms (732.9 / 41.7) | 788.5 / 797.9 MiB | — | — |
| **`nano`** *(recommended)* | 504 MiB | **Hexagon NPU (100% DSP, 0 Vulkan)** | **254.0 ms** (min `251.3 ms`) | **12.0 / 34.0 MiB** | **178.8 ms** | **95.62%** (`4.38%` plain; `3.50%` live w/ `fixSpelling`) |
| `nano` | 504 MiB | **CPU (6 threads, ARM64 NEON/`i8mm`)** | **347.8 ms** (269.1 / 62.5) | 24.6 / 532.1 MiB | — | **96.71%** (`3.29%` w/ `fixSpelling`) |
| `nano` | 504 MiB | Custom Vulkan (Adreno 750) | 403.7 ms (227.5 / 166.5) | 519.1 / 526.8 MiB | — | — |
| **`whisperSmall`** | 257 MiB | **Hexagon NPU (100% DSP, 0 Vulkan)** | **571.4 ms** (183 / 373.0) | **19.0 / 78.2 MiB** | **458.6 ms** plain / **963.0 ms** hints | **94.98%** (`5.02%` w/ hints; `6.55%` plain) |
| `whisperSmall` | 257 MiB | Custom Vulkan (Adreno 750) | 1,213.7 ms (822.3 / 355.8) | 313.7 / 322.0 MiB | — | — |
| `whisperSmall` | 257 MiB | CPU (6 threads, ARM64 NEON/`i8mm`) | 1,543.5 ms (1,295.2 / 226.3) | 55.9 / 434.3 MiB | — | **95.29%** (`4.71%` w/ hints, PC parity) |
| **`cohere2b`** | 2.24 GiB | **Hexagon NPU (100% DSP, 0 Vulkan)** | **656.0 ms** (411 / 240) | **11.8 / 38.5 MiB** | **459.4 ms** | **97.31%** (`2.69%` w/ PhraseBoost; `3.39%` plain) |
| `cohere2b` | 2.24 GiB | **CPU (6 threads, ARM64 NEON/`i8mm`)** | **1,436.6 ms** (1,295.9 / 114.1) | 44.8 / 2,261.3 MiB | — | **97.31%** (`2.69%` w/ PhraseBoost, PC parity) |
| `cohere2b` | 2.24 GiB | Custom Vulkan (Adreno 750) | 1,468.7 ms (1,074.3 / 372.3) | 2,261.0 / 2,273.4 MiB | — | — |
| **`whisper`** | 845 MiB | **Hexagon NPU (100% DSP, 0 Vulkan)** | **1,047.9 ms** (782 / 252.8) | **19.1 / 131.3 MiB** | **979.7 ms** plain / **1,315.2 ms** hints | **94.69%** (`5.31%` w/ hints; `5.95%` plain) |
| `whisper` | 845 MiB | Custom Vulkan (Adreno 750) | 4,853.4 ms (4,531.9 / 281.3) | 906.2 / 918.2 MiB | — | — |
| `whisper` | 845 MiB | CPU (6 threads, ARM64 NEON/`i8mm`) | 8,705.2 ms (8,426.9 / 250.2) | 94.2 / 1,074.2 MiB | — | **94.69%** (`5.31%` w/ hints, PC parity) |

### Long-audio multi-lane batched Whisper (193.4 s continuous LibriSpeech, Hexagon NPU)

For recordings over 30 s, Roar splits at quiet 200 ms energy pauses (`roar-core::audio::lanes`) and decodes up to 4–8 lanes in lockstep on Hexagon NPU (`B=4` HMX on Small, `B=8` HMX on Turbo), keeping zero-reencode per-lane fallback retries:

| Model | Mode | Encode | Decode | Total Wall | Speed | Peak RSS |
|---|---|---:|---:|---:|---:|---:|
| **`whisper`** (Turbo) | Sequential `B=1` (blind 30 s) | 5,460 ms | 5,667 ms | 11,217 ms | 17.2× RT | 131.0 MiB |
| **`whisper`** (Turbo) | **Batched `B=8` HMX (pause-cut)** | 6,264 ms | **3,558 ms** (`1.59×`) | **9,959 ms** | **19.4× RT** | 131.1 MiB |
| **`whisperSmall`** | **Batched `B=4` HMX (pause-cut)** | 1,461 ms | **6,540 ms** | **8,103 ms** | **23.9× RT** | 77.7 MiB |

> [!NOTE]
> Samsung Xclipse, Imagination, Windows GPUs, and additional Android phones have not yet been benchmarked on `v0.1.1`.

After loading a model on an NPU or Vulkan route, Roar runs a short cancellable background warm-up on the speech thread so the first dictation pays less cold-start overhead.

---

## Architecture

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the complete file map.

| Folder | What it is | Depends on |
|---|---|---|
| [`engine/`](engine/) | 100% pure-Rust Cargo workspace (zero external Cargo dependencies): `roar-core` (GGUF, mel, chunker, merging, live text, tokenizer, PhraseBoost, catalog), `roar-cpu`, `roar-vulkan` (custom mobile Vulkan 1.1+ compute shaders), `roar-hexagon` (zero-SDK FastRPC host), `roar-abi` (unified `libroar.so` + optional zero-dep `jni` feature), plus `engine/shaders/` and `engine/dsp/roar_dsp/`. | None (std only; NDK `glslc` for shaders, LLVM Hexagon for DSP skeletons) |
| [`core/`](core/) | Public C ABI header ([`core/include/roar.h`](core/include/roar.h), C ABI v1, 62 `roar_*` functions implementing the shared engine contract) and single catalog source [`core/models.json`](core/models.json). | — |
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
- **Transcribe while talking & Live Text** (`engine/crates/roar-core/src/audio/`, `LiveSessionRunner.kt`, `Recorder.kt`):
  - The causal 50 ms chunker (`roar_chunker`) cuts at natural pauses (>= 350 ms below adaptive noise floor after 12 s) or 30 s lowest-energy safety valve (with 1 s overlap), while keeping a fixed speech threshold (RMS 0.004) for leading/trailing speech edge preservation.
  - Carries detected language from piece 0 across subsequent pieces (Whisper), merges overlap cuts and mid-sentence thinking pauses (`roar_merge_texts`), and performs automatic route fallback (NPU → GPU → CPU) on the same model without losing or duplicating audio.
  - [Live Text](#live-text) (`engine/crates/roar-core/src/audio/live.rs`) is one engine-free state machine shared by every layer: it uses `LocalAgreement-2` to lock words early, retries blank results, and guarantees that committed text never changes.
- **Tamper-proof downloads, custom models & mirrors** (`ModelStore.kt`, `ModelPin.kt`):
  - Built-in models always enforce their pinned byte size and SHA-256 even when downloaded from an HTTPS mirror. Custom models can be registered from a local `.gguf` file (validated for readable `GGUF` magic, never deleted by Roar) or an HTTPS URL with a required SHA-256, with resumable HTTP Range transfers and Wi-Fi-first scheduling.

---

## Installation

Roar is **not** published on the npm registry or Maven Central. Prebuilt release files are distributed as GitHub Release assets (examples below use `v0.1.3` as a version placeholder — substitute the tag you are installing):

| Release file | Audience |
|---|---|
| `roar-<ver>.tgz` | Expo / React Native package with prebuilt `arm64-v8a` + `x86_64` `libroar.so` and Hexagon DSP assets baked in |
| `roar-android-<ver>-maven.zip` | Plain Android / Kotlin local Maven repository (`dev.azaeldrm.roar:roar-android:<ver>`) |
| `roar-android-<ver>.aar` | Standalone unified Android library archive (`2.44 MiB` / `2.56 MB`, `~1.8 MiB` w/o Hexagon) |
| `roar-native-android-<ver>.tar.gz` | C / C++ Android native libraries (`lib/`, `dsp/`, `include/roar.h`), also usable with `-ProarPrebuiltDir` |
| `SHA256SUMS.txt` | SHA-256 checksums for all release files |

Verify downloaded release files against `SHA256SUMS.txt` before installing:

```sh
curl -fsSLO https://github.com/azaeldrm/roar/releases/download/v0.1.3/SHA256SUMS.txt
sha256sum --ignore-missing -c SHA256SUMS.txt
```

---

## Expo / React Native

### 1. Install from the prebuilt release tarball (recommended)

Download and verify `roar-v0.1.3.tgz` (or install directly from its release URL):

```sh
npm install https://github.com/azaeldrm/roar/releases/download/v0.1.3/roar-v0.1.3.tgz
```

Or pin it in `package.json`:

```json
{
  "dependencies": {
    "roar": "https://github.com/azaeldrm/roar/releases/download/v0.1.3/roar-v0.1.3.tgz"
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

In prebuilt mode, **Roar itself needs no Rust toolchain, Android NDK, or LLVM Hexagon toolchain** (Expo and React Native still compile their own native code with the Android Gradle plugin's native toolchain when the SDK licences are accepted). Prebuilt mode honours `{ "hexagon": false }` / `-ProarHexagon=false` (omits `assets/dsp/libroar_dsp_skel_v{73,75,79}.so`) and `reactNativeArchitectures` (packages only the requested supported ABIs). Setting `armArch` in plugin options (or `-ProarArmArch=...`) forces a source build.

> [!IMPORTANT]
> The plugin sets `expo.useLegacyPackaging=true` in `android/gradle.properties` so native `.so` libraries stay compressed in the APK, raises `android.minSdkVersion` to at least `31`, and defaults `reactNativeArchitectures` to `arm64-v8a,x86_64`. After adding or changing plugin options, run `npx expo prebuild -p android --clean`.

### 2. Local checkout with prebuilt native libraries (`roarPrebuiltDir`)

If you install Roar from a local git checkout (`"roar": "file:../roar"`), you can still skip compiling Roar's Rust and Hexagon DSP code by extracting `roar-native-android-v0.1.3.tar.gz` into a directory and pointing Gradle at it:

```sh
mkdir -p roar-native && tar xzf roar-native-android-v0.1.3.tar.gz -C roar-native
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

Download and verify `roar-android-v0.1.3-maven.zip`, then unzip it into a directory (its root contains `dev/azaeldrm/roar/roar-android/...`):

```sh
curl -fsSLO https://github.com/azaeldrm/roar/releases/download/v0.1.3/roar-android-v0.1.3-maven.zip
curl -fsSLO https://github.com/azaeldrm/roar/releases/download/v0.1.3/SHA256SUMS.txt
sha256sum --ignore-missing -c SHA256SUMS.txt
unzip -q roar-android-v0.1.3-maven.zip -d roar-maven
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
  implementation "dev.azaeldrm.roar:roar-android:0.1.3"
}
```

### Option B: Standalone `.aar`

Download and verify `roar-android-v0.1.3.aar`, copy it to `app/libs/`, and depend on it directly:

```groovy
// app/build.gradle
android {
  defaultConfig { minSdk = 31 }
  packaging { jniLibs { useLegacyPackaging = true } }
}
dependencies {
  implementation files("libs/roar-android-v0.1.3.aar")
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

The AAR declares `<uses-native-library>` for `libcdsprpc.so` (`required="false"`), ships its R8/ProGuard keep rules, and bundles `LICENSE`, `NOTICE`, and `LICENSES.md` under `META-INF/roar/`. The host app declares `android.permission.INTERNET` for model downloads and requests `RECORD_AUDIO` before calling `RoarRecorder.start()`.

The Kotlin API splits model management (`RoarModelStore`), core engine inference (`Roar`), microphone recording (`RoarRecorder`), and caller-fed live streaming (`RoarLiveSession`):

```kotlin
val store = RoarModelStore(context) { state: ModelState -> /* show download progress */ }

// Optional HTTPS mirror for a built-in model (pinned byte size and SHA-256 still enforced)
store.setModelMirror("nano", "https://models.example.com/roar/nano.gguf")
store.downloadModel("nano")

// Or register a custom local or HTTPS-hosted Whisper / Cohere Transcribe 2 / Parakeet .gguf
// (Java callers can use CustomModel.builder(id, family)...build()):
store.registerModel(
  CustomModel(
    id = "my-whisper",
    family = "whisper",
    path = "${context.filesDir}/my-whisper.gguf",
    name = "My Whisper",
  )
)

// Off the main thread: verify the model file and load Roar with RoarOptions.
val modelFile = store.modelFile("nano") ?: error("model not downloaded")
Roar.setLogger { level, message -> /* statuses and timings only; null restores logcat */ }
Roar.verifyModel(modelFile)
val canUseNpu = Roar.isSupported(context, Route.NPU)

val roar = Roar.load(
  context,
  modelFile,
  RoarOptions(
    route = Route.AUTO,
    threads = 0,
    lowPriority = true,
    npuWaitMs = 250,
    skipRoutes = if (canUseNpu) emptySet() else setOf(Route.NPU),
  ),
)
roar.hardwareListener = HardwareListener { event ->
  // event.type (YIELDED, RESUMED, WAITING, FELL_BACK, RETURNED, NPU_DROPPED), event.route, event.reason, event.waitedMs, event.job
}

// Transcribe 16 kHz mono FloatArray PCM off the main thread.
// Inspect result.route, result.fellBack, result.fallbackReason, result.hardwareWaitMs, result.swapMs, result.totalMs, result.text.
val result: TranscribeResult = roar.transcribe(
  samples,
  TranscribeOptions(hints = "Traefik, AgentScreen.tsx", language = null),
) { committed, partial ->
  show(committed + partial)
  true // return false to stop cleanly (result.stopped == true)
}

// Yield/resume NPU & GPU cooperatively (e.g. while another task needs hardware).
val yielded = roar.yieldHardware(timeoutMs = 1000)
roar.resumeHardware()

// Clean up when done (and unregister custom models; never deletes caller-owned path files).
roar.close()
store.unregisterModel("my-whisper")
store.close()
```

### Microphone recording (`RoarRecorder`)

`RoarRecorder` runs `AudioRecord` on a dedicated urgent-audio thread and calls `Roar.transcribe` per piece so `yieldHardware()` pauses cleanly between pieces. The host app must hold `RECORD_AUDIO` before calling `start()`, or `start()` throws `RoarException` with `ErrorKind.PERMISSION`:

```kotlin
val recorder = RoarRecorder(context, roar) { level, ms -> /* draw waveform */ }
recorder.start(hints = "Traefik, AgentScreen.tsx", live = true) { committed, partial ->
  show(committed + partial)
  true
}
val result: TranscribeResult = recorder.stop() // throws RoarException (check error.kind) on failure/silence/cancel
recorder.close()
```

### Live Text from your own audio (`RoarLiveSession`)

For keyboards and other apps that own the microphone. It needs no `RECORD_AUDIO` permission from Roar, buffers incoming audio while hardware is yielded, and takes 16 kHz mono `ShortArray` or `FloatArray` PCM of any length:

```kotlin
val live = RoarLiveSession(roar, hints = "Traefik") { committed, partial ->
  show(committed + partial) // called on a background thread
  true
}
live.feed(samples) // safe on an audio thread; never waits for inference
val result: TranscribeResult = live.finish() // blocks; do not call on the main thread
live.close()
```

Core errors throw `RoarException` with `kind: ErrorKind`, `retryable: Boolean`, and `detail: String`. Model-store errors throw `ModelStoreException` with `code: String`. Key `Roar` members: `load`, `verifyModel`, `isSupported`, `setLogger`, `transcribe`, `model`, `route`, `cancel(job = CURRENT_JOB)`, `yieldHardware(timeoutMs = 1000)`, `resumeHardware()`, `isHardwareYielded`, `hardwareListener`, and `close()`.

---

## C / C++ (`core/include/roar.h`)

### Prebuilt Android native tarball

Download, verify, and extract `roar-native-android-v0.1.3.tar.gz` into a directory of your choice (entries sit at the archive root: `lib/`, `dsp/`, `include/roar.h`, `LICENSE`, `NOTICE`, `LICENSES.md`, `README-native.txt`):

```sh
curl -fsSLO https://github.com/azaeldrm/roar/releases/download/v0.1.3/roar-native-android-v0.1.3.tar.gz
curl -fsSLO https://github.com/azaeldrm/roar/releases/download/v0.1.3/SHA256SUMS.txt
sha256sum --ignore-missing -c SHA256SUMS.txt
mkdir -p roar-native && tar xzf roar-native-android-v0.1.3.tar.gz -C roar-native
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
roar_options opts;
roar_options_init(&opts, sizeof(opts));
opts.model_path = "cohere-transcribe-2.0-nano-Q8_0.gguf";
opts.route = ROAR_ROUTE_AUTO; /* or ROAR_ROUTE_NPU / ROAR_ROUTE_GPU / ROAR_ROUTE_CPU */
opts.skip_routes = 0; /* bitmask of (1 << roar_route) for AUTO to skip: NPU=2, GPU=4, CPU=8 */
opts.pipeline_cache_dir = "/path/to/app/cache/vulkan-pipelines";
opts.dsp_lib_dir = "/path/to/app/files/dsp"; /* only needed for ROAR_ROUTE_NPU */

roar_engine *engine = NULL;
if (roar_load(&opts, &engine) != ROAR_OK) return 1;

roar_transcribe_params tp;
roar_transcribe_params_init(&tp, sizeof(tp));
tp.samples = samples;
tp.sample_count = count;

roar_result result;
roar_result_init(&result, sizeof(result));
if (roar_transcribe(engine, &tp, &result) == ROAR_OK) {
  /* use result.text; don't log it */
}
roar_result_free(&result);
roar_unload(engine);
```

[Live Text](#live-text), here on one thread. In an app, feed on the audio thread and step on another: feeding never waits for a transcription.

```c
roar_live *live = roar_live_create(NULL);
roar_live_fed fed;
roar_live_fed_init(&fed, sizeof(fed));
roar_live_update update;
roar_live_update_init(&update, sizeof(update));

while (read_microphone(pcm, &count)) {
  roar_live_feed(live, pcm, count, &fed);
  do {
    if (roar_live_step(live, engine, 0, &update) != ROAR_OK) return 1;
    if (update.changed) show(update.committed, update.partial);
  } while (update.ran);
}
roar_live_finish(live, NULL, NULL);
do {
  if (roar_live_step(live, engine, 0, &update) != ROAR_OK) return 1;
} while (!update.done);
/* update.committed is the final text */
roar_live_free(live);
```

A host that runs the engine itself can use `roar_live_next` and `roar_live_accept` instead of `roar_live_step`.

---

### Known limits

- **Whisper can end a piece early.** After a pause or a change of speaker inside one piece, Whisper sometimes ends its text and leaves out the rest, and the status is still `ok`. OpenAI's own `whisper-small` weights do the same on the same audio (seen with an 8 s sentence after another reader's), so this is the model, not the engine. `roar_transcribe` splits recordings longer than 30 s automatically.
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

`ModelId` remains the closed union of the six catalog IDs (`"whisper" | "whisperSmall" | "nano" | "cohere2b" | "parakeetUltra" | "parakeet110m"`), while `CustomModelId` and `AnyModelId` allow registered custom IDs across `createRecorder`, `useRoarDictation`, `downloadModel`, `modelState`, `deleteModel`, `dictationLine`, and `defaultPostProcess` (which also runs `fixSpelling` for custom `"cohere"` and `"parakeet"` models). `vulkanSupported()` reports whether Vulkan acceleration is used on this phone (Vulkan 1.2+, or a supported Arm Mali with 1.1+); `gpuSupported()` returns the same, because Vulkan is the only GPU backend. `RoarVoice.load(model, options)` accepts `LoadOptions` including `skipRoutes` (to skip concrete routes under `route: "AUTO"`), and `Heard` / `TranscribeFileResult` include `swapMs` (time spent reloading/swapping routes during fallback).

### Subpath Exports

| Import | Contents |
|---|---|
| `roar` | Full SDK barrel (native bridge, models, custom registration/mirrors, hints, spelling, recorder, hooks) |
| `roar/native` | Raw Expo native module (`RoarVoice`) and TypeScript types (`ModelId`, `CustomModelId`, `AnyModelId`, `CustomModel`, `DownloadOptions`, `ModelState`, `ModelInfo`, `LoadOptions`, `Route`, `HardwareEvent`, `HardwareEventType`, `HardwareReason`, `Heard`, `CoreErrorCode`, `ModelStoreErrorCode`, `VoiceErrorCode`) |
| `roar/models` | Capability probes (`isSupported`, `npuSupported`, `vulkanSupported`, `gpuSupported`), catalog helpers, `registerModel`, `unregisterModel`, `registeredModels`, `setModelMirror`, `downloadModel`, `deleteModel`, formatting helpers |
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

1. Update `"version"` in `package.json` (`android-core/build.gradle` and `android/build.gradle` read it automatically; `-ProarVersion` overrides it for tagged builds), then in the `bindings/` manifests that `npm run test:policy` lists. The root `README.md`, connector READMEs, and `site/setup.html` name the tag in their install lines, so update those too. A Go release also needs the tag `bindings/go/v<version>` on the same commit; `go get …/bindings/go@v<version>` fails without it.
2. Run the **release** workflow (`.github/workflows/release.yml`) once manually via `workflow_dispatch` from `main` to populate the cached LLVM Hexagon toolchain on the default branch.
3. Push a semver tag (for example `git tag v0.1.3 && git push origin v0.1.3`). The workflow runs `npm run check`, builds and verifies the AAR (`scripts/build-aar.sh`, `scripts/verify-aar.sh`), packages all release archives (`scripts/package-release.sh`), runs end-to-end consumer smoke builds (`scripts/consumer-smoke.sh`), and attaches `roar-android-<ver>.aar`, `roar-android-<ver>-maven.zip`, `roar-native-android-<ver>.tar.gz`, `roar-<ver>.tgz`, and `SHA256SUMS.txt` to the GitHub Release.

## License

MIT (`LICENSE`). Third-party attributions and full license texts are in [`NOTICE`](NOTICE) and [`LICENSES.md`](LICENSES.md).
