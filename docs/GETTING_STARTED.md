# Getting Started

Prebuilt release artifacts are published on [GitHub Releases](https://github.com/azaeldrm/roar/releases/latest) (Roar is not published on npm or Maven Central). Substitute the release tag you are installing for `<version>` below (for example, `0.2.0`), or use the interactive [Setup Guide](https://azaeldrm.github.io/roar/setup.html).

## Release Assets

| Release file | Audience |
| --- | --- |
| `roar-v<version>.tgz` | Expo / React Native package with prebuilt `arm64-v8a` + `x86_64` `libroar.so` and Hexagon DSP assets baked in |
| `roar-android-v<version>-maven.zip` | Plain Android / Kotlin local Maven repository (`dev.azaeldrm.roar:roar-android:<version>`) |
| `roar-android-v<version>.aar` | Standalone Android library archive (`~2.5 MiB`; `~1.8 MiB` without Hexagon) |
| `roar-native-android-v<version>.tar.gz` | C / C++ Android native libraries (`lib/`, `dsp/`, `include/roar.h`) |
| `SHA256SUMS.txt` | SHA-256 checksums for all release assets |

Verify downloaded files against `SHA256SUMS.txt` before installing:

```sh
curl -fsSLO https://github.com/azaeldrm/roar/releases/download/v<version>/SHA256SUMS.txt
sha256sum --ignore-missing -c SHA256SUMS.txt
```

---

## Expo / React Native

Install the prebuilt release tarball:

```sh
npm install https://github.com/azaeldrm/roar/releases/download/v<version>/roar-v<version>.tgz
```

Register the Expo Config Plugin in `app.json` (pass `["roar", { "hexagon": false }]` to omit Hexagon NPU DSP assets, or `"architectures": ["arm64-v8a"]` to restrict ABIs):

```json
{
  "expo": {
    "plugins": ["roar"]
  }
}
```

Then prebuild Android:

```sh
npx expo prebuild -p android --clean
```

The plugin sets `expo.useLegacyPackaging=true`, raises `android.minSdkVersion` to at least `31`, and requires no Rust, NDK, or LLVM Hexagon toolchain in prebuilt mode.

### React Hook (`useRoarDictation`)

```tsx
import { buildHints, useRoarDictation } from "roar";

const dictation = useRoarDictation({
  model: "nano",
  live: true,
  hints: () => buildHints({ priority: ["my-host"], terms: ["AgentScreen.tsx"], recent: [lastMessage] }),
  onHeard: (res) => console.log(res.route, res.totalMs),
});

// dictation.download(), dictation.start(), dictation.stop(), dictation.cancel()
// Live text: dictation.committed + dictation.partial
```

### Lower-Level TypeScript API

```ts
import {
  buildHints,
  createRecorder,
  downloadModel,
  recommendedModel,
  registerModel,
  setModelMirror,
  unregisterModel,
  useModelStates,
} from "roar";

const model = recommendedModel(); // "nano"
setModelMirror(model, "https://models.example.com/roar/nano.gguf"); // optional; pinned size & SHA-256 still enforced
await downloadModel(model, { mobileData: false });

// Or register a custom local or HTTPS Whisper / Cohere Transcribe 2 / Parakeet .gguf:
registerModel({
  id: "my-whisper",
  family: "whisper",
  path: "/data/user/0/com.example.app/files/my-whisper.gguf",
  name: "My Whisper",
});

const recorder = createRecorder(() => model, () => buildHints({ terms: ["AgentScreen.tsx"] }));
const off = recorder.onLevel((level, ms) => { /* animate waveform */ });
await recorder.start();
const text = await recorder.stop();
off();
await unregisterModel("my-whisper");
```

Subpath exports: `roar`, `roar/native`, `roar/models`, `roar/hints`, `roar/spelling`, `roar/recording`, `roar/hooks`, `roar/testing`, and `roar/plugin`.

---

## Android (Kotlin / Java, no Expo)

### Install via Local Maven Repository (recommended)

Unzip `roar-android-v<version>-maven.zip` into a directory (its root contains `dev/azaeldrm/roar/roar-android/...`):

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
  implementation("dev.azaeldrm.roar:roar-android:<version>")
}
```

Alternatively, drop `roar-android-v<version>.aar` into `app/libs/` and depend on `files("libs/roar-android-v<version>.aar")`.

The AAR declares `<uses-native-library android:name="libcdsprpc.so" android:required="false" />`, ships R8/ProGuard keep rules, and bundles `LICENSE`, `NOTICE`, and `LICENSES.md` under `META-INF/roar/`. The host app declares `INTERNET` for downloads and requests `RECORD_AUDIO` before calling `RoarRecorder.start()`.

### Core API (`Roar` + `RoarModelStore`)

The Kotlin API separates model management (`RoarModelStore`), core inference (`Roar`), microphone recording (`RoarRecorder`), and caller-fed live streaming (`RoarLiveSession`):

```kotlin
val store = RoarModelStore(context) { state: ModelState -> /* download progress */ }
store.downloadModel("nano")

// Off the main thread:
val file = store.modelFile("nano") ?: error("model not downloaded")
Roar.setLogger { level, message -> /* statuses and timings only; null restores logcat */ }
Roar.verifyModel(file)

val roar = Roar.load(
  context,
  file,
  RoarOptions(
    route = Route.AUTO,
    threads = 0,
    lowPriority = true,
    npuWaitMs = 250,
    skipRoutes = emptySet(),
  ),
)
roar.hardwareListener = HardwareListener { event ->
  // YIELDED, RESUMED, WAITING, FELL_BACK, RETURNED, NPU_DROPPED
}

val result: TranscribeResult = roar.transcribe(
  samples, // 16 kHz mono FloatArray
  TranscribeOptions(hints = "AgentScreen.tsx", language = null),
) { committed, partial ->
  show(committed + partial)
  true // return false to stop cleanly (result.stopped == true)
}

roar.close()
store.close()
```

### Microphone Recording (`RoarRecorder`)

`RoarRecorder` runs `AudioRecord` on a dedicated audio thread and calls `Roar.transcribe` per piece so `roar.yieldHardware()` pauses cleanly between pieces. The host app must hold `RECORD_AUDIO` before calling `start()` (otherwise `start()` throws `RoarException` with `ErrorKind.PERMISSION`):

```kotlin
val recorder = RoarRecorder(context, roar) { level, ms -> /* waveform */ }
recorder.start(hints = "AgentScreen.tsx", live = true) { committed, partial ->
  show(committed + partial)
  true
}
val result: TranscribeResult = recorder.stop()
recorder.close()
```

### Caller-Fed Live Text (`RoarLiveSession`)

For keyboards and apps that own the microphone (needs no `RECORD_AUDIO` permission from Roar):

```kotlin
val live = RoarLiveSession(roar, hints = "AgentScreen.tsx") { committed, partial ->
  show(committed + partial) // background thread
  true
}
live.feed(samples) // 16 kHz mono ShortArray or FloatArray; safe on audio thread
val result: TranscribeResult = live.finish() // blocks; call off main thread
live.close()
```

Errors from `Roar`, `RoarRecorder`, and `RoarLiveSession` throw `RoarException(kind: ErrorKind, retryable: Boolean, detail: String)`. Model store errors throw `ModelStoreException(code: String)`.

---

## C / C++ (`core/include/roar.h`)

Extract `roar-native-android-v<version>.tar.gz` for Android (`lib/<abi>/libroar.so`, `dsp/`, `include/roar.h`), or build a desktop library from source:

```sh
cargo build --manifest-path engine/Cargo.toml --release -p roar-abi
# Add --features vulkan for desktop Vulkan GPU support
```

```c
roar_options opts;
roar_options_init(&opts, sizeof(opts));
opts.model_path = "cohere-transcribe-2.0-nano-Q8_0.gguf";
opts.route = ROAR_ROUTE_AUTO;
opts.skip_routes = 0; /* bitmask (1 << roar_route) for AUTO to skip: NPU=2, GPU=4, CPU=8 */
opts.pipeline_cache_dir = "/path/to/app/cache/vulkan-pipelines";
opts.dsp_lib_dir = "/path/to/app/files/dsp"; /* Android Hexagon NPU only */

roar_engine *engine = NULL;
if (roar_load(&opts, &engine) != ROAR_OK) return 1;

roar_transcribe_params tp;
roar_transcribe_params_init(&tp, sizeof(tp));
tp.samples = samples;
tp.sample_count = count;

roar_result result;
roar_result_init(&result, sizeof(result));
if (roar_transcribe(engine, &tp, &result) == ROAR_OK) {
  /* use result.text; never log spoken words */
}
roar_result_free(&result);
roar_unload(engine);
```

For streaming live text from C, use `roar_live_create`, `roar_live_feed` (safe on an audio thread), `roar_live_step` (on a worker thread), `roar_live_finish`, and `roar_live_free`. See [`core/include/roar.h`](../core/include/roar.h) for all 62 exported functions.

---

## Language Connectors

Each connector provides a high-level transcription/dictation API and exposes the low-level C ABI helpers:

| Connector | Highlights | Guide |
| --- | --- | --- |
| **Flutter** (Android) | Microphone, permissions, controller & widget, downloads | [`bindings/flutter/roar_flutter`](../bindings/flutter/roar_flutter/README.md) |
| **Dart** | C ABI bindings, live dictation, downloads | [`bindings/flutter/roar_dart`](../bindings/flutter/roar_dart/README.md) |
| **Rust** | `roar-stt` crate, live sessions, optional `download` + `vendored` | [`bindings/rust`](../bindings/rust/README.md) |
| **Go** | cgo package (`github.com/azaeldrm/roar/bindings/go`) | [`bindings/go`](../bindings/go/README.md) |
| **Blood** *(pre-alpha)* | Linear-handle FFI and dictation layer | [`bindings/blood`](../bindings/blood/README.md) |
