# roar_dart

Pure Dart FFI bindings, streaming dictation, and verified model management for Roar on-device speech-to-text (C ABI v1).

## Quick start

### 1. Install

`roar_dart` is not published on pub.dev. Add it from Git in your `pubspec.yaml`:

```yaml
dependencies:
  roar_dart:
    git:
      url: https://github.com/azaeldrm/roar.git
      ref: v0.2.0
      path: bindings/flutter/roar_dart
```

You also need the Roar shared library (`libroar.so`, `libroar.dylib`, or `roar.dll`). Set `ROAR_LIB_DIR` to the folder holding it, or place it on your platform's library search path.

### 2. Get a model

`ModelStore.ensureModel` downloads and verifies the model, returning a `StoredModel` that carries the file path together with its catalog `strict` and `hints` flags. If you place a built-in model file in `modelsDir` yourself instead of letting `ModelStore` download it, give it the catalog's hash-suffixed file name from `RoarModelInfo.fileName` (or `store.fileFor(id)`, e.g. `whisper-small-q8_0-9b9c8811bbcc82a7.gguf`), not the shorter name from the download URL.

```dart
import 'dart:io';

import 'package:roar_dart/roar_dart.dart';

Future<StoredModel> downloadDefaultModel(Directory modelsDir) async {
  final store = ModelStore(directory: modelsDir);
  return store.ensureModel(
    ModelStore.recommendedModel(),
    onProgress: (p) {
      // Report bytes downloaded without logging anything sensitive.
      stderr.writeln('${p.bytes}/${p.totalBytes}');
    },
  );
}
```

### 3. Transcribe a file

Pass the `StoredModel` directly to `transcribeFile` so `strict` and `hints` always match the downloaded model:

```dart
import 'dart:io';

import 'package:roar_dart/roar_dart.dart';

Future<void> transcribeWavToFile(
  Directory modelsDir,
  String wavPath,
  String outputPath,
) async {
  final store = ModelStore(directory: modelsDir);
  final model = await store.ensureModel(ModelStore.recommendedModel());

  final transcript = await transcribeFile(wavPath, storedModel: model);
  await File(outputPath).writeAsString('${transcript.text}\n');
}
```

`transcribeFile` opens a temporary `RoarEngine` with `Route.auto`, transcribes short recordings (up to 30 s) as one piece and longer ones with `transcribe`, and disposes the engine. For multiple files or live dictation, open one `RoarEngine` via `RoarEngine.openModel(model)` and reuse it.

**Parameters and defaults for `transcribeFile` and `RoarEngine.openModel`:**

| Call | Parameters & defaults |
|---|---|
| `transcribeFile(wavPath, ...)` | `modelPath: String?`, `storedModel: StoredModel?` (pass one of the two), `library: RoarLibrary?`, `model: RoarModelInfo?`, `modelId: String?`, `route: Route = Route.auto`, `threads: int = 0`, `lowPriority: bool = true`, `npuWaitMs: int = 250`, `dspLibDir: String?`, `pipelineCacheDir: String?`, `disableVulkan: bool = false`, `strict: bool?` (defaults from `model` / `modelId` / `storedModel`, else `false`), `acceptsHints: bool?` (defaults from `model` / `modelId` / `storedModel`, else `true`), `hints: String?`, `language: String?`, `job: int?`, `cancelToken: RoarCancelToken?` |
| `RoarEngine.openModel(model, ...)` | `library: RoarLibrary?`, `route: Route = Route.auto`, `threads: int = 0`, `lowPriority: bool = true`, `npuWaitMs: int = 250`, `dspLibDir: String?`, `pipelineCacheDir: String?`, `disableVulkan: bool = false`, `skipRoutes: Set<Route> = const <Route>{}` |
| `engine.transcribeFile(wavPath, ...)` | `storedModel: StoredModel?`, `model: RoarModelInfo?`, `modelId: String?`, `strict: bool?`, `acceptsHints: bool?`, `hints: String?`, `language: String?`, `job: int?`, `cancelToken: RoarCancelToken?` |

**`TranscribeResult` fields:** `job: int`, `route: Route`, `fellBack: bool`, `fallbackReason: HardwareReason?`, `hardwareWaitMs: double`, `firstOutputMs: double`, `totalMs: double`, `stopped: bool`, `text: String`, `language: String?` (detected language, or the explicit `language` you passed when the model used it, else `null`), `routeDetail: String`, `audioMs: int`, `melMs: double`, `encodeMs: double`, `decodeMs: double`, `swapMs: double`, and `timings: RoarTimings` (`melMs`, `encodeMs`, `decodeMs`, `totalMs`).

## Streaming dictation

`DictationSession` sits on top of `RoarEngine`. It accepts 16 kHz mono signed 16-bit PCM in chunks of any size (`feed`, `feedBytes`, or `feedStream` for `Stream<List<int>>` microphone streams with odd byte boundaries).

Audio is regrouped into 50 ms (800-sample) blocks and chunked on a background isolate so capture and float conversion never block your UI or event loop. Cut pieces are transcribed in order on `RoarEngine`'s worker isolate while capture continues.

- `minMs` defaults to `30000` when the engine encodes on CPU, otherwise `12000`.
- `strict` and hint support come from the `StoredModel` passed to `RoarEngine.openModel(model)` (or passed explicitly via `storedModel`, `model`, or `modelId`). For custom models without a `StoredModel`, pass `strict` (default `false`) and `acceptsHints` (default `true`).
- Language detected in piece 0 is passed to later pieces; an explicit `language` is passed to all pieces. `DictationResult.language` reports the language used.
- A full second of exact zeros from the start ends the session with `RoarMutedException` (emitted on `levels` immediately and thrown by `finish`).
- If no speech was heard (or the final transcript is empty), `finish()` throws `RoarSilentException`.
- A failed piece stops later pieces and surfaces the error on `levels` and from `finish()`.
- **Memory:** the chunker keeps the recording's full PCM16 buffer until `finish()` or `cancel()` because overlap offsets index into it (~115 MB per hour of audio).

```dart
import 'dart:async';
import 'dart:io';
import 'dart:typed_data';

import 'package:roar_dart/roar_dart.dart';

Future<DictationResult> dictateFromMic(
  Directory modelsDir,
  Stream<List<int>> micPcm16Bytes, {
  String? hints,
}) async {
  final store = ModelStore(directory: modelsDir);
  final model = await store.ensureModel(ModelStore.recommendedModel());

  // RoarEngine.openModel attaches model.strict and model.hints to the engine,
  // so DictationSession inherits them automatically.
  final engine = await RoarEngine.openModel(model);
  try {
    final session = DictationSession(
      engine: engine,
      hints: hints,
      onLevel: (level, elapsedMs) {
        // Drive a waveform meter with level (0..1) and elapsedMs.
        assert(level >= 0.0 && elapsedMs >= 0);
      },
    );
    final sub = session.levels.listen((event) {
      assert(event.level >= 0.0);
    });
    try {
      await session.feedStream(micPcm16Bytes);
      return await session.finish();
    } finally {
      await sub.cancel();
    }
  } finally {
    await engine.dispose();
  }
}

Stream<Int16List> decodeMicBytes(Stream<List<int>> micPcm16Bytes) {
  return decodePcm16Stream(micPcm16Bytes);
}
```

Call `session.cancel()` at any time (including during `finish()` or inside `onLevel`) to stop an in-flight piece. `cancel()` rejects `finish()` immediately with `RoarCancelledException` while any in-flight native piece finishes stopping on the worker isolate; the underlying `RoarEngine` stays usable afterwards. Always call `finish()` or `cancel()` when done.

**`DictationSession` parameters and result fields:**

| Type / Call | Fields / parameters & defaults |
|---|---|
| `DictationSession(...)` | `required engine: RoarEngine`, `library: RoarLibrary?` (`engine.library`), `storedModel: StoredModel?` (`engine.storedModel`), `model: RoarModelInfo?`, `modelId: String?`, `strict: bool?` (from `model` / `modelId` / `storedModel`, else `false`), `acceptsHints: bool?` (from `model` / `modelId` / `storedModel`, else `true`), `hints: String?`, `language: String?`, `minMs: int?` (`chunkerParams?.minMs`, else `30000` on `Route.cpu` or `12000` otherwise when `live` is `false`), `chunkerParams: RoarChunkerParams?`, `live: bool = false`, `onLevel: void Function(double level, int elapsedMs)?`, `onTranscript: void Function(DictationTranscript transcript)?` |
| `session.finish({String? hints})` | Optional updated `hints` for the final piece and text merging |
| `DictationLevel` | `level: double` (`0.0..1.0`), `elapsedMs: int` |
| `DictationTranscript` | `committed: String` (only grows), `partial: String` (tentative, may change or shrink), `text: String` (`committed + partial`) |
| `DictationResult` | `text: String`, `language: String?` (explicit language, or detected on piece 0, else `null`), `audioMs: int`, `pieces: int`, `timings: RoarTimings`, `waitAfterStopMs: int` |

### Live text while speaking

Pass `live: true` to `DictationSession` to receive `DictationTranscript` updates on `onTranscript` and `session.transcripts` while the user is still speaking. This uses `roar_live` instead of the chunker: the active phrase is transcribed repeatedly and locked at a pause.

- `committed + partial`, joined exactly as they are, is the text so far. `partial` brings its own leading space when one belongs between the two.
- `committed` only ever grows during a dictation. `partial` is a guess that may change, shrink, or become empty.
- At the end, `committed` equals `result.text` and `partial` is `""`.
- Feeding audio never waits for transcription. When `live` is `false` (default), behavior is unchanged.
- `DictationTranscript.toString()` omits spoken text.

## Model store and hints

### Model store

`ModelStore` reads built-in catalog metadata (name, URL, size, SHA-256, `strict`, `hints`) from the C library at run time.

- Downloads stream into `<fileName>.part`, resume with HTTP `Range`, verify exact size and SHA-256 off the calling isolate (`package:crypto`), fsync, and atomically rename into place.
- **Verification policy (`ensure` vs `verify`):** a store-managed file only receives its final filename after full SHA-256 verification and atomic rename. For store-managed models with a known size (all built-in catalog models and custom URL models with `size`), `ensure` / `ensureModel` checks existence and exact byte size instead of re-hashing on every app start. Unknown-size custom URL models and caller-owned local-path models with `sha256` are hashed off-isolate once per `(path, size, mtime)` in-process. Call `verify(id)` whenever you want an unconditional full off-isolate SHA-256 check on disk.
- HTTPS only on the default port, no URL credentials, at most 6 redirects, `Accept-Encoding: identity`, `User-Agent: roar-model-download/1`, 15 s connect timeout, 45 s stall timeout.
- Built-in URLs only follow hops on Hugging Face hosts (`huggingface.co`, `*.cdn.hf.co`, `cas-bridge.xethub.hf.co`). Mirrors (`setMirror`) may use any safe HTTPS host without relaxing a built-in model's pinned size or SHA-256.
- Parallel `ensure` / `ensureModel` calls for the same file in one process share one serialized check/download operation. Cancelling keeps `.part` for later resume.

```dart
import 'dart:io';

import 'package:roar_dart/roar_dart.dart';

Future<StoredModel> manageModels(
  Directory modelsDir,
  String localGgufPath,
) async {
  final store = ModelStore(directory: modelsDir);

  // The recommended built-in model ID ("nano").
  final defaultId = recommendedModel();

  // Optional HTTPS mirror (never alters built-in pinned size/SHA-256).
  store.setMirror(defaultId, 'https://mirror.example.com/models/nano.gguf');
  store.setMirror(defaultId, null);

  // Register a custom local-path or HTTPS URL model.
  store.register(
    RoarCustomModel(
      id: 'my-local-model',
      path: localGgufPath,
      strict: false,
      hints: true,
    ),
  );

  final ok = await store.verify('my-local-model');
  if (!ok) {
    throw StateError('Local model is missing or failed verification');
  }
  return store.ensureModel('my-local-model');
}
```

Use `await store.delete(id)` to remove a downloaded model and its `.part` file. `ModelStoreException.kind` separates `connection`, `serverStatus`, `insufficientSpace`, `checksum`, `cancelled`, and `invalidArgument`.

### Hints

`buildHints` builds a `", "`-separated vocabulary prompt trimmed to a conservative token budget (default `hintBudget = 200`), deduplicated case-insensitively. Only the `<|`, `<`, `|>`, and `>` markers are stripped (not the text between them, so `<|endoftext|>` becomes `endoftext`).

- **Priority order (kept first when trimming to `budget`, and wins duplicates):** `priority` → `machines` → `folder` (leaf segment) → `names` → `terms` → `recent` (technical identifiers extracted by `techWords`, newest first).
- **Output order:** reversed and joined with `", "` so the highest-priority terms sit **last** in the prompt where Whisper keeps the tail (`recent` → `terms` → `names` → `folder` leaf → `machines` → `priority`).

```dart
import 'package:roar_dart/roar_dart.dart';

String makePromptHints(List<String> recentMessages) {
  return buildHints(
    priority: const ['RoarVoice'],
    machines: const ['homelab'],
    names: const ['immich'],
    terms: const ['Hexagon', 'Vulkan'],
    folder: '/workspace/code/roar',
    recent: recentMessages,
    budget: 200,
  );
}
```

## Primitives

Every low-level C ABI primitive remains exported from `package:roar_dart/roar_dart.dart`.

### ABI version and catalog

`RoarLibrary.open` checks `roar_abi_version() == 1` and throws `UnsupportedError` on a mismatch.

| Field on `RoarModelInfo` | Meaning |
|---|---|
| `id`, `name`, `family`, `license`, `memoryBytes`, `fileName` | Catalog ID (`whisper`, `whisperSmall`, `nano`, `cohere2b`, `parakeetUltra`, `parakeet110m`), display name, family, SPDX license, RAM estimate, installed GGUF filename |
| `size`, `sha256`, `url` | Pinned byte size, 64-char SHA-256 hex digest, download URL |
| `gpu`, `npu` | Hardware capability flags |
| `hints`, `strict` | Whether the model accepts hints and whether it needs strict speech detection |

```dart
import 'package:roar_dart/roar_dart.dart';

List<String> listCatalogIds() {
  final lib = RoarLibrary.open();
  assert(lib.abiVersion == roarAbiVersion);
  final small = lib.findModel('whisperSmall');
  assert(small.hints && !small.strict);
  return [for (final m in lib.models) m.id];
}
```

### Engine options and backends

`Route` values: `auto`, `npu`, `gpu`, `cpu`.

- `threads`: `0` lets the engine pick automatically (or pass an explicit count).

```dart
import 'package:roar_dart/roar_dart.dart';

Future<RoarEngine> loadCustomEngine(String modelPath) {
  return RoarEngine.load(
    RoarOptions(
      modelPath: modelPath,
      route: Route.auto,
      threads: 4,
          ),
  );
}
```

### Run options, `TranscribeResult`, and `RoarTimings`

- `hints`: `", "`-separated terms with the most important last (use `buildHints`).
- `language`: optional short code (e.g. `'en'`). `null` auto-detects.
- **Language:** `TranscribeResult.language` contains the language detected by the model, or the language you passed when the model used it, and is `null` when neither.
- `TranscribeResult.timings` holds `melMs`, `encodeMs`, `decodeMs`, and `totalMs` (and `swapMs` is on `TranscribeResult`).

```dart
import 'dart:typed_data';

import 'package:roar_dart/roar_dart.dart';

Future<RoarTimings> runSinglePiece(
  RoarEngine engine,
  Float32List samples,
) async {
  // Single-piece transcribe expects <= 30 s (roarMaxPieceSamples).
  // Passing more than 30 s silently loses speech; transcribe handles any length.
  final transcript = await engine.transcribe(
    samples,
    hints: 'Hexagon, Roar',
    language: 'en',
  );
  // transcript.language is 'en' here when the model used the passed language.
  return transcript.timings;
}
```

### Long form, `split`, and `strict`

- `transcribe(samples, strict: model.strict)` splits recordings over 30 s at pauses (or 30 s edges with 1 s overlap), carries the detected language from piece 0, and merges piece texts.
- `strict`: enables stricter voice-activity detection requiring a sustained voiced stretch (at least 300 ms). Models such as Cohere hallucinate on silence when `strict` is false; match the model's `RoarModelInfo.strict` flag.
- `library.split(samples, strict: ...)` returns 0 pieces for empty audio and pads any piece shorter than 1.1 s (`roarMinPieceSamples = 17600`) with trailing zeros, so a piece's `audio.length` can be longer than `end - start`.

```dart
import 'dart:typed_data';

import 'package:roar_dart/roar_dart.dart';

Future<int> splitAndTranscribeLong(
  RoarEngine engine,
  Float32List samples,
) async {
  final lib = engine.library;
  final model = lib.findModel('whisperSmall');

  final pieces = lib.split(samples, strict: model.strict);
  final pieceCount = pieces.length;
  pieces.dispose();

  final result = await engine.transcribe(samples, strict: model.strict);
  assert(result.timings.totalMs >= 0);
  return pieceCount;
}
```

### Live chunker (`RoarChunker`), `mergeTexts`, and `threadsFor`

`RoarChunker` owns a growable native PCM16 buffer. `capture` measures RMS and level (`0..1`), rolls back `muted` blocks (1 s of exact zeros from the start), and returns cut `RoarPiece` indices.

```dart
import 'dart:typed_data';

import 'package:roar_dart/roar_dart.dart';

Future<String> manualChunkingLoop(
  RoarEngine engine,
  List<Int16List> blocks,
) async {
  final lib = engine.library;
  final model = lib.findModel('whisperSmall');
  final threads = lib.threadsFor(cores: 8);
  assert(threads >= 2 && threads <= 6);

  // Use 30 s minMs on CPU so short pauses don't split pieces early; 12 s on GPU/NPU.
  final minMs = engine.route == Route.cpu ? 30000 : 12000;
  final chunker = lib.createChunker(
    params: RoarChunkerParams(minMs: minMs, maxMs: 30000),
  );
  var assembled = '';
  String? language;
  try {
    for (final pcm in blocks) {
      final block = chunker.capture(pcm);
      if (block.muted) {
        throw RoarMutedException();
      }
      final piece = block.piece;
      if (piece != null) {
        final audio = chunker.pieceAudio(piece.start, piece.end);
        final part = await engine.transcribe(audio, language: language);
        language ??= part.language;
        assembled = assembled.isEmpty
            ? part.text.trim()
            : lib.mergeTexts(
                assembled,
                part.text.trim(),
                hasOverlap: piece.hasOverlap,
              );
      }
    }
    final fin = chunker.finish(strict: model.strict);
    if (fin.kind == RoarFinishKind.single) {
      final audio = chunker.pieceAudio(fin.start, fin.end);
      final part = audio.length > roarMaxPieceSamples
          ? await engine.transcribe(
              audio,
              strict: model.strict,
              language: language,
            )
          : await engine.transcribe(audio, language: language);
      assembled = part.text.trim();
    } else if (fin.kind == RoarFinishKind.streamed && fin.tail != null) {
      final tail = fin.tail!;
      final audio = chunker.pieceAudio(tail.start, tail.end);
      final part = await engine.transcribe(audio, language: language);
      assembled = lib.mergeTexts(
        assembled,
        part.text.trim(),
        hasOverlap: tail.hasOverlap,
      );
    }
    return assembled;
  } finally {
    chunker.dispose();
  }
}
```

### WAV read and write

Roar reads 16 kHz mono 16-bit PCM or 32-bit float WAVs and writes 16-bit PCM WAVs.

```dart
import 'dart:typed_data';

import 'package:roar_dart/roar_dart.dart';

Float32List roundTripWav(RoarLibrary lib, Float32List samples) {
  final expectedBytes = lib.wavSizePcm16(samples.length);
  final wavBytes = lib.writeWavPcm16(samples);
  assert(wavBytes.length == expectedBytes);
  assert(lib.wavSampleCount(wavBytes) == samples.length);
  return lib.readWav(wavBytes);
}
```

### Cancellation (`RoarCancelToken`)

Create a `RoarCancelToken`, pass it to `transcribe`, `transcribeFile`, `ModelStore.ensure`, or `ModelStore.ensureModel`, and call `token.cancel()`.

```dart
import 'dart:async';
import 'dart:typed_data';

import 'package:roar_dart/roar_dart.dart';

Future<void> cancelInFlight(RoarEngine engine, Float32List longAudio) async {
  final token = RoarCancelToken();
  final timer = Timer(const Duration(milliseconds: 500), token.cancel);
  try {
    await engine.transcribe(longAudio, cancelToken: token);
  } on RoarCancelledException {
    // Engine stays usable after cancellation.
  } finally {
    timer.cancel();
  }
}
```

### Errors

- `RoarException(status, detail)` for C ABI errors (`ErrorKind`: `invalidUse`, `outOfMemory`, `modelInvalid`, `hardwareFailed`, `npuBusy`, `engineBusy`, `cancelled`, `timeout`, `input`, `inputTooLong`, `permission`, `internal`).
- `RoarCancelledException` (subclass of `RoarException` with `ErrorKind.cancelled`).
- `RoarMutedException` and `RoarSilentException` (subclasses of `RoarException`, thrown by `DictationSession`).
- `ModelStoreException(kind, message, statusCode: ...)` (`ModelStoreErrorKind`: `connection`, `serverStatus`, `insufficientSpace`, `checksum`, `cancelled`, `invalidArgument`).
- `StateError` when using a disposed `RoarEngine`, `RoarChunker`, or `RoarPieces`, or calling `DictationSession.finish()` twice.

### Log callback

Signature: `typedef RoarLogCallback = void Function(RoarLogLevel level, String line);`

Roar logs only statuses and timings, never spoken words. The callback uses a small C shim (`src/roar_dart_log.c`) built by `hook/build.dart` that posts lines asynchronously to a `RawReceivePort` via `Dart_PostCObject_DL`. If no C compiler is available when the build hook runs, the shim is skipped and `setLogCallback(nonNull)` throws `UnsupportedError`.

```dart
import 'dart:io';

import 'package:roar_dart/roar_dart.dart';

void attachLogger(RoarLibrary lib) {
  lib.setLogCallback((RoarLogLevel level, String line) {
    stderr.writeln('[roar:${level.name}] $line');
  });

  // Clear when done so the log ReceivePort closes cleanly.
  lib.setLogCallback(null);
}
```

## Library lookup, building, threading, cancellation, limits, and privacy

### Library lookup

`RoarLibrary.open({path})` checks in order:

1. Explicit `path` argument, if provided.
2. `ROAR_LIB_DIR` joined with `libroar.so` (Linux/Android), `libroar.dylib` (macOS/iOS), or `roar.dll` (Windows).
3. Platform default name passed directly to `DynamicLibrary.open` (system loader, `LD_LIBRARY_PATH`, `DYLD_LIBRARY_PATH`, `PATH`, or bundled app libraries).

### Building standalone binaries

`roar_dart` uses Dart build hooks (`hook/build.dart`) for its optional C log shim. `dart compile exe` does not support build hooks; build standalone CLI executables with `dart build cli`:

```bash
dart build cli -t example/transcribe.dart -o build/transcribe
```

### Threading and lifecycle

- `RoarEngine` runs on one dedicated worker isolate. Jobs execute strictly in FIFO order, one native call at a time. Audio is snapshotted at enqueue via `TransferableTypedData`.
- Always call `await engine.dispose()` when finished; an undisposed engine keeps its worker isolate alive and prevents the Dart process from exiting.
- `DictationSession` spawns a background chunker isolate while active and shuts it down on `finish()` or `cancel()`.
- `ModelStore` runs SHA-256 verification off the calling isolate using short-lived `Isolate.run` calls.
- On Linux glibc servers that repeatedly load and dispose engines, setting `MALLOC_ARENA_MAX=1` keeps resident memory flat across reloads.

### Cancellation latency

Native cancellation is polled between encoder and decoder steps (not inside the encoder pass). On CPU, cancelling early in a piece usually takes 2 to 3 seconds (up to about 6 seconds on a busy machine), while cancelling during decoding takes milliseconds.

### Limits and known issues

- Audio must be 16 kHz mono float32 (`[-1, 1]`) or 16-bit PCM / 32-bit float WAV.
- Strings containing interior NUL bytes (`\u0000`) are rejected with `RoarException(ErrorKind.invalidUse)`.
- Single-piece `engine.transcribe` silently loses speech on inputs longer than 30 s (`roarMaxPieceSamples`). Use `transcribe` or `transcribeFile`.
- **Whisper can end a piece early:** after a pause or speaker change inside a piece, Whisper can end its text early and omit the rest while still returning status `ok`. OpenAI's own `whisper-small` weights do the same in Hugging Face Transformers on the same audio, so this is the model, not Roar.

### Privacy

`TranscribeResult.toString()` and `DictationResult.toString()` omit `text`. Never log or print spoken words to stdout/stderr by default; write them to a caller-chosen file or pass them directly to your app.

## License

MIT
