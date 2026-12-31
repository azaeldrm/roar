# roar_flutter

On-device speech-to-text plugin for Flutter implementing the shared Draft 7 engine contract over `dev.azaeldrm.roar:roar-android`, plus direct C-ABI FFI primitives re-exported from `roar_dart`.

## Quick start

1. **Install** `roar_flutter` in your `pubspec.yaml` (not published on pub.dev):

   ```yaml
   dependencies:
     roar_flutter:
       git:
         url: https://github.com/azaeldrm/roar.git
         ref: v0.1.3
         path: bindings/flutter/roar_flutter
   ```

2. **Set up Android.** The engine, `dev.azaeldrm.roar:roar-android`, isn't on Maven Central. Unzip it from GitHub Releases into your app folder:

   ```sh
   curl -fsSLO https://github.com/azaeldrm/roar/releases/download/v0.1.3/roar-android-v0.1.3-maven.zip
   unzip -q roar-android-v0.1.3-maven.zip -d roar-maven
   ```

   Then add the folder to `android/build.gradle.kts`, which covers both your app and the plugin:

   ```kotlin
   allprojects {
       repositories {
           google()
           mavenCentral()
           maven { url = rootDir.resolve("../roar-maven").toURI() }
       }
   }
   ```

   Set `minSdk = 31` (Android 12) in `android/app/build.gradle.kts`. To keep the Maven folder outside the app, read its path from `ROAR_MAVEN_REPO` instead, as [`example/android/build.gradle.kts`](example/android/build.gradle.kts) does.

   Add `INTERNET` to your app's `android/app/src/main/AndroidManifest.xml` for model downloads (`RECORD_AUDIO`, `ACCESS_NETWORK_STATE`, and optional GPU/NPU native library declarations are merged automatically from `roar-android`):

   ```xml
   <uses-permission android:name="android.permission.INTERNET" />
   ```

3. **Dictate** with `RoarDictationBuilder` (downloads the model, checks readiness before prompting for microphone permission, streams levels, and shows the transcript in your UI):

   ```dart
   import 'package:flutter/widgets.dart';
   import 'package:roar_flutter/roar_flutter.dart';

   Widget buildDictationCard(void Function(String text) onTranscript) {
     return RoarDictationBuilder(
       model: 'whisperSmall',
       builder: (context, controller) {
         if (!controller.isAvailable) {
           return Text(controller.unavailableReason ?? 'Not available');
         }
         final ready = controller.modelState?.isReady ?? false;
         return Column(
           children: [
             if (!ready)
               GestureDetector(
                 onTap: controller.download,
                 child: Text(
                   'Download (${controller.modelState?.percent ?? 0}%)',
                 ),
               ),
             GestureDetector(
               onTap: () async {
                 if (controller.status == RoarDictationStatus.idle) {
                   await controller.start();
                 } else {
                   final text = await controller.stop();
                   if (text != null) onTranscript(text);
                 }
               },
               child: Text(controller.status.name),
             ),
           ],
         );
       },
     );
   }
   ```

## Streaming dictation

### Android (`RoarDictationController` & `RoarDictationBuilder`)

`RoarDictationController` is a `ChangeNotifier` wired to the bundled Kotlin `dev.azaeldrm.roar.Roar` engine (microphone capture, runtime permissions, SHA-256 verified downloads, custom GGUF models, mirrors, Hexagon NPU / Vulkan / CPU routing with fallback, and the Vulkan crash guard).

- `status` transitions through `idle` -> `starting` -> `recording` -> `transcribing` -> `idle`.
- `start()` checks that the model is ready **before** requesting microphone permission, ignores calls when not `idle`, and never steals a recording owned by another controller.
- `stop()` while `starting` cancels cleanly and returns `null`; stale async replies are dropped; `dispose()` cancels only its own recording and never notifies listeners afterwards.
- Expo's Cohere and Parakeet spelling repair (`fixSpelling`) is **not** ported. Supply `postProcess` when you want custom transcript cleanup:

```dart
import 'package:roar_flutter/roar_flutter.dart';

RoarDictationController createController(String Function() getContextHints) {
  return RoarDictationController(
    model: 'whisperSmall',
    hintsBuilder: getContextHints,
    onResult: (result) {
      // Metadata only (result.totalMs, result.audioMs, result.routeDetail); never log result.text.
    },
    postProcess: (text, hints, result) => text.replaceAll('roar flutter', 'roar_flutter'),
  );
}
```

You can also pass an existing controller to `RoarDictationBuilder(controller: myController, builder: ...)` so your state object manages its lifetime instead of the widget.

### Live text while speaking

Pass `live: true` to `RoarDictationController`, `RoarDictationBuilder`, or `RoarAndroid.start(model, hints: hints, live: true)` (with `RoarAndroid.instance.onTranscript`). When `live` is `false` (default), nothing changes and `committed` and `partial` stay `""` during dictation.

- `controller.committed + controller.partial`, joined exactly as they are, is the text so far. `partial` brings its own leading space when one belongs between the two.
- `committed` only ever grows during a dictation. `partial` is a guess that may change, shrink, or become empty.
- Live updates keep arriving while `status` is `transcribing` until `stop()` finishes or fails.
- Both reset to `""` on `start()` and `cancel()`. On a live run, `stop()` sets `committed` to the text it returns (after `postProcess`) and `partial` to `""`. On a non-live run, both stay `""` (including after `stop()`).
- Late events from an older dictation are ignored.
- On desktop, pass `live: true` to `DictationSession` (re-exported from `roar_dart`).
- `RoarTranscriptEvent.toString()` omits spoken text.

### Non-Android platforms (Linux, Windows, macOS, iOS)

On platforms other than Android, `RoarDictationController` and `RoarModelStatesController` report `isAvailable == false` with a clear `unavailableReason` and `modelState == null` / `states == null` — they never throw `MissingPluginException`.

For live streaming dictation on desktop (or custom audio pipelines anywhere), use `DictationSession` re-exported from `roar_dart` with any 16 kHz mono 16-bit PCM microphone stream. Note that `DictationSession` keeps the full recording's PCM in memory (~115 MB per hour) so chunker offsets stay valid.

## Model management and hints

### Android model store (`RoarModelStatesController` & `RoarAndroid`)

`RoarModelStatesController` tracks live download states for all built-in catalog models (`whisper`, `whisperSmall`, `nano`, `cohere2b`, `parakeetUltra`, `parakeet110m`), ignoring custom-model events so its map keys stay strictly the catalog IDs:

```dart
import 'package:roar_flutter/roar_flutter.dart';

Future<void> manageAndroidModels() async {
  final android = RoarAndroid.instance;
  if (!android.isAvailable) return;

  final recommended = await android.recommendedModel();
  await android.setModelMirror(recommended, null);
  await android.downloadModel(recommended, mobileData: false);

  // Register a custom local GGUF file (never deleted by Roar) or HTTPS URL.
  await android.registerModel(
    const RoarAndroidCustomModel.localPath(
      id: 'custom-whisper',
      family: RoarAndroidModelFamily.whisper,
      path: '/path/to/model.gguf',
    ),
  );
}
```

`RoarAndroid` exposes the Draft 7 core contract (`isSupported(route)`, `verifyModel(path)`, `load(model:/path:, options:)`, `unload()`, `transcribe(samples, options:)`, `cancel(job:)`, `yieldHardware(timeoutMs:)`, `resumeHardware()`, `isHardwareYielded()`, `currentRoute()`, `modelInfo()`, and `hardwareEvents`) alongside model-store and dictation extras (`models()`, `registeredModels()`, `modelState(id)`, `allModelStates()`, `setMobileDataDownloads(allow)`, `deleteModel(id)`, `unregisterModel(id)`, `checkMicrophonePermission()`, `requestMicrophonePermission()`, `start()`, `stop()`, `transcribeFile()`, `onLevel`, `onTranscript`, and `onModelState`).

Core engine errors use Draft 7 camel-case `ErrorKind` wire codes (`invalidUse`, `outOfMemory`, `modelInvalid`, `hardwareFailed`, `npuBusy`, `engineBusy`, `cancelled`, `timeout`, `input`, `inputTooLong`, `permission`, `internal`) with `retryable` metadata; `RoarModelStore` keeps its separate extra codes (`badModel`, `duplicateModel`, `badUrl`, `noModel`).

### Desktop model store and hints (`roar_dart`)

`roar_flutter` re-exports all of `roar_dart`, including `ModelStore` (for resumable SHA-256 verified downloads and mirrors on desktop) and `buildHints({priority, machines, names, terms, folder, recent, budget})` for building 200-token vocabulary hint strings. `buildHints` strips only the `<|`, `<`, `|>`, and `>` markers (so `<|endoftext|>` becomes `endoftext`), prioritizes `priority` → `machines` → `folder` leaf → `names` → `terms` → `recent` technical words, and joins them in reverse order so the highest-priority terms sit last.

## Direct FFI & primitives

`package:roar_flutter/roar_flutter.dart` **re-exports all of `roar_dart`**. Use `RoarFlutter.openLibrary` and `RoarFlutter.loadEngine` when you want direct FFI access (desktop apps, offline file transcription, or custom PCM pipelines):

```dart
import 'dart:typed_data';
import 'package:roar_flutter/roar_flutter.dart';

Future<String> transcribeClip(String modelPath, Float32List samples) async {
  final engine = await RoarFlutter.loadEngine(
    modelPath,
    options: const RoarOptions(route: Route.auto, threads: 4),
  );
  try {
    final result = await engine.transcribe(samples);
    return result.text;
  } finally {
    await engine.dispose();
  }
}
```

> **Two models in memory:** Using Android's Kotlin engine (`RoarAndroid` / `RoarDictationController`) and a direct FFI `RoarFfiEngine` (`RoarFlutter.loadEngine`) at the same time loads and holds **two separate models in memory**. Prefer `RoarAndroid` on Android unless you specifically need direct FFI.

### Primitives summary (`roar_dart`, re-exported)

| Primitive | Purpose |
|---|---|
| `RoarFlutter.openLibrary({route, androidLibrary, path})` | Opens the native library (on Android opens the unified `libroar.so`). |
| `RoarFlutter.loadEngine(modelPath, {options, dspLibDir, pipelineCacheDir, androidLibrary, libraryPath})` | Prepares Android DSP/Vulkan paths (on Android) and loads an async worker-isolate `RoarFfiEngine` typed with `roar_flutter`'s exported contract types. |
| `library.abiVersion`, `library.models`, `library.findModel(id)` | Draft 7 ABI version (`1`) and catalog entries (`ModelInfo`: `id`, `name`, `family`, `license`, `memoryBytes`, `fileName`, `size`, `sha256`, `url`, `gpu`, `hints`, `strict`, `npu`). |
| `RoarOptions` & `Route` | `auto`, `npu`, `gpu`, `cpu`; `threads` (`0`: engine picks), `lowPriority`, `npuWaitMs` (`250` default), `strict`. Pass `dspLibDir`/`pipelineCacheDir` to `RoarFlutter.loadEngine(...)`. |
| `engine.transcribe(samples, {options, cancelToken})` | Transcribes audio on the worker isolate using `TranscribeOptions` (`job`, `hints`, `language`, `strict`). `hints` are `", "`-separated with most important last. |
| `TranscribeResult` | `job`, `route`, `fellBack`, `fallbackReason`, `hardwareWaitMs`, `firstOutputMs`, `totalMs`, `stopped`, `text`, `routeDetail`, `language`, `audioMs`, `melMs`, `encodeMs`, `decodeMs`. |
| `library.split(samples, {strict})` | Offline splitter returning `RoarPieces` (`length`, `pieceAt(i)` with `.piece` and `.audio`, `dispose`). |
| `library.createChunker([params])` | Live 50 ms chunker: `capture(pcm16)` (returns `RoarBlock` with `rms`, `level`, `muted`, `piece`), `finish(strict: ...)`, `pieceAudio(piece)`, `speechSpan`, `describe`, `dispose`. |
| `library.mergeTexts(prev, next, {hasOverlap, hints})` & `library.threadsFor(...)` | Joins consecutive piece transcripts and picks optimal CPU thread count (2..6). |
| `library.readWav`, `writeWavPcm16`, `wavSampleCount`, `wavSizePcm16` | 16 kHz mono WAV decode (PCM16 or float32) and PCM16 WAV encode. |
| `engine.cancel(job)` | Cancels `job` (or the current job when `job == 0`) without blocking the UI isolate. |
| `RoarException` / `ErrorKind` | Draft 7 camel-case `invalidUse`, `outOfMemory`, `modelInvalid`, `hardwareFailed`, `npuBusy`, `engineBusy`, `cancelled`, `timeout`, `input`, `inputTooLong`, `permission`, `internal`; Android `RoarVoiceError` adds `retryable` and `ModelStoreErrorCode` (`badModel`, `duplicateModel`, `badUrl`, `noModel`). |
| `library.setLogCallback((RoarLogLevel level, String line) { ... })` | Receives native status/timing log lines (pass `null` to clear); safe across Flutter hot restarts. |

```dart
import 'dart:typed_data';
import 'package:roar_flutter/roar_flutter.dart';

Future<void> runPrimitivesExample(String modelPath, Uint8List wavBytes) async {
  final lib = RoarFlutter.openLibrary();
  lib.setLogCallback((RoarLogLevel level, String line) {
    // Handle status/timing lines only; roar never logs spoken words.
  });

  final info = lib.findModel('whisperSmall');
  final samples = lib.readWav(wavBytes);
  final roundTripWav = lib.writeWavPcm16(samples);
  final threads = lib.threadsFor(cores: 4);

  final engine = await RoarFlutter.loadEngine(
    modelPath,
    options: RoarOptions(route: Route.auto, threads: threads),
  );
  try {
    final res = await engine.transcribe(
      samples,
      options: TranscribeOptions(
        strict: info.strict,
        hints: 'Kubernetes, PostgreSQL',
      ),
    );
    // Use res.text in UI or write to a user-chosen file (never log it).
    final _ = (res.text.length, roundTripWav.length);
  } finally {
    await engine.dispose();
    lib.setLogCallback(null);
  }
}
```

## Platform setup, testing, threading, cancellation, limits & privacy

### Requirements & Android setup

- **Flutter >= 3.38.0** and **Dart >= 3.10.0** (stable Dart build hooks used by `roar_dart`).
- **Android toolchain:** AGP 9+, Kotlin 2.4+, Java 17, `compileSdk 36`, `minSdk 31`, ABIs `arm64-v8a` and `x86_64`.
- Resolves `dev.azaeldrm.roar:roar-android` from the unzipped Maven repository listed in your app's `android/build.gradle.kts` (see Quick start). The plugin alone also reads `ROAR_MAVEN_REPO` or `-ProarMavenRepo=<dir>`.
- **Direct FFI on Android:** Android ships a single unified `libroar.so` supporting CPU, Vulkan GPU, and Hexagon NPU execution (with `assets/dsp/libroar_dsp_skel_v{73,75,79}.so` extracted automatically). Select routes via Draft 7 `Route` (`auto`, `npu`, `gpu`, `cpu`).

### Linux, Windows, and macOS

- **Linux / Windows:** Supply `libroar.so` / `roar.dll` via `ROAR_LIB_DIR`, `ROAR_LIB_PATH`, or `linux/libs/` / `windows/libs/`. CMake bundles it into the app's `lib/` directory (Linux, loaded via `$ORIGIN/lib` without `LD_LIBRARY_PATH`) or executable folder (Windows).
- **macOS:** See [macos/README.md](macos/README.md) to embed `libroar.dylib` in `Frameworks/`.

### Testing

- **Widget & controller tests (no device required):** Pass a fake `RoarAndroidPlatform` via `platform:` on `RoarDictationController` / `RoarDictationBuilder`, or assign `RoarAndroidPlatform.instance = fake` (and call `RoarAndroidPlatform.resetInstance()` in `tearDown`). Stub the methods your test exercises and forward the rest to `noSuchMethod`:

  ```dart
  import 'dart:async';
  import 'package:flutter_test/flutter_test.dart';
  import 'package:roar_flutter/roar_flutter.dart';

  class FakeRoarPlatform extends RoarAndroidPlatform {
    final levels = StreamController<RoarLevelEvent>.broadcast();
    final states = StreamController<RoarModelState>.broadcast();
    @override bool get isAvailable => true;
    @override Stream<RoarLevelEvent> get levelStream => levels.stream;
    @override Stream<RoarModelState> get modelStateStream => states.stream;
    @override Future<RoarModelState> modelState(String model) async => RoarModelState(
      model: model, status: RoarModelStatus.ready, percent: 100, problem: null, bytes: 1, size: 1,
    );
    @override Future<RoarMicrophonePermission> requestMicrophonePermission() async =>
        RoarMicrophonePermission.granted;
    @override Future<void> start(String model, {String? hints, bool live = false, String? language, RoarOptions? options}) async {}
    @override Future<TranscribeResult?> stop({String? hints}) async => const TranscribeResult(
      job: 1, route: Route.cpu, fellBack: false, fallbackReason: null,
      hardwareWaitMs: 0.0, firstOutputMs: 20.0, totalMs: 20.0, stopped: false,
      text: 'synthetic', routeDetail: 'CPU', audioMs: 500,
    );
    @override Future<void> cancel({int job = 0}) async {}
    @override dynamic noSuchMethod(Invocation invocation) => super.noSuchMethod(invocation);
  }

  void main() {
    test('dictates with a fake RoarAndroidPlatform', () async {
      final fake = FakeRoarPlatform();
      final controller = RoarDictationController(model: 'whisperSmall', platform: fake);
      await controller.start();
      fake.levels.add(const RoarLevelEvent(level: 0.5, ms: 100));
      expect(await controller.stop(), 'synthetic');
      controller.dispose();
      await fake.levels.close();
      await fake.states.close();
    });
  }
  ```

- **Real-model tests on desktop:** `flutter test` can load and run a real GGUF model directly on Linux/desktop whenever `ROAR_LIB_DIR` points to `libroar.so` (and your test passes a model/WAV path via environment variables).

### Threading, cancellation, and limits

- **Android Kotlin plugin:** Blocking calls run off the main thread; all MethodChannel replies and EventChannel events are delivered on the main thread; every MethodChannel result is answered exactly once (including on engine detach); detach closes `Roar`.
- **Direct FFI isolate:** `RoarEngine` runs on a dedicated worker isolate. Always call `await engine.dispose()` when finished; an undisposed engine keeps its worker isolate and model in memory.
- **Cancellation latency:** Native cancellation is polled between encoder and decoder steps, so cancelling early in a piece on CPU usually takes **2 to 3 s** (up to about **6 s** on a busy machine), and **milliseconds** once decoding has started.
- **Primitive `Transcript.language`:** Returns the **detected** language, or the explicit `language` you passed when the model used it (`null` when neither).
- **`split` edge cases:** `split` returns **0 pieces** for empty audio, and pads pieces shorter than 1.1 s (`17,600` samples) with trailing zeros so a piece's audio can be longer than `end - start`.
- **Threads:** `threads: 0` is silently raised to `1` by the C core.
- **Single-piece length:** Passing more than 30 s (`480,000` samples) to single-piece `transcribe` silently loses speech; use `transcribeLong` or `DictationSession` instead.
- **Whisper can end a piece early:** after a pause or speaker change inside a piece, Whisper can end its text early and omit the rest while still returning status `ok`. OpenAI's own `whisper-small` weights do the same in Hugging Face Transformers on the same audio, so this is the model, not Roar.
- **glibc servers:** Long-running Linux processes that reload engines repeatedly may set `MALLOC_ARENA_MAX=1` to keep glibc per-thread heap arenas flat.
- **Standalone Dart CLI binaries:** Use `dart build cli` rather than `dart compile exe` (which does not support Dart build hooks).
- **Privacy:** Never log spoken text or print it by default; `TranscribeResult.toString()`, `RoarTranscriptEvent.toString()`, and `HardwareEvent` omit transcript text.

## License

MIT
