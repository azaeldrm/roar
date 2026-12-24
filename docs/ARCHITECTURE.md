# Architecture

How Roar's code is laid out, and where to make a change. The rules that must hold are in [`AGENTS.md`](../AGENTS.md).

```
core/  C++17, C ABI in core/include/roar.h
 ├── android-core/   Kotlin library and the three Android native libraries
 │    ├── android/ + src/                 Expo module and TypeScript SDK
 │    └── bindings/flutter/roar_flutter   Flutter plugin (also re-exports roar_dart)
 └── bindings/{go, rust, flutter/roar_dart, blood}   call the C ABI directly
```

Each layer depends only on the ones above it in this diagram.

## `core/`

| Path | Holds |
| --- | --- |
| `include/roar.h` | The whole public C ABI |
| `src/capi_audio.cpp`, `src/capi_engine.cpp` | The ABI functions: check arguments, catch exceptions |
| `src/audio/` | Chunking, text merging, Unicode, WAV |
| `src/engine_params.cpp` | Reads caller-sized parameter structs |
| `src/engine_device.cpp` | Finds the CPU, Vulkan, or Hexagon device |
| `src/engine_load.cpp` | Model loading and the order of fallbacks |
| `src/engine_run.cpp` | Transcription, cancellation, retries, long recordings |
| `cmake/sources.cmake` | The one list of source files; every target builds from it |
| `cmake/transcribe.cmake` | Fetches, patches, and builds `transcribe.cpp` |
| `hexagon/` | The Hexagon NPU backend: `host/` (phone side), `iface/` (RPC), `dsp/` (DSP side), `htp/` (HMX and HVX helpers) |
| `tests/` | `engine_unit.cpp` runs the engine against `fake_transcribe.cpp`, declared in `fake_transcribe.h` |

`hexagon/dsp/rt.c` is the DSP library's small C runtime. It includes its `rt_*.inc` parts, so it stays one translation unit.

## `android-core/`

| Files | Hold |
| --- | --- |
| `Roar.kt` | The public class |
| `RoarLifecycle.kt`, `Session.kt`, `Speech*.kt` | When to load, run, and unload |
| `Engine.kt`, `Core.kt`, `Libraries.kt` | JNI calls and the choice of native library |
| `VulkanGpu.kt`, `VulkanCrashGuard.kt`, `DspAssets.kt` | GPU checks, crash protection, DSP files |
| `Recorder*.kt`, `Wav.kt` | Microphone and WAV |
| `ModelPin.kt`, `ModelStore.kt`, `ModelDownload.kt` | Downloads and checksums |
| `CustomModel.kt`, `ModelValidation.kt`, `ModelRegistry.kt` | The app's own models: public types, checks, lookup |
| `src/main/cpp/` | JNI bridges and the Android native build |

`jvm/` compiles the Kotlin files that need no Android and tests them on a computer, against the real C++ core.

## `android/`, `src/`, and `plugin/`

`android/` adapts `Roar` to Expo. `src/native.ts` types that module and `src/testing/mock.ts` imitates it. `src/hooks.ts`, `src/models.ts`, and `src/recording.ts` are the SDK on top. `plugin/` is the Expo config plugin.

## `bindings/`

The connectors share one shape: engine, chunker, hints, model store (download and verify), and session (live dictation with a worker). Large parts are split by topic:

| | Model store | Session |
| --- | --- | --- |
| Rust | `src/store/` | `src/session/` |
| Go | `store*.go` | `session*.go` |
| Dart | `lib/src/model_store.dart` and `model_store/` | `lib/src/dictation.dart` and `dictation/` |
| Blood | none: `dictation.blood` verifies files the app supplies | `dictation.blood` |

## `scripts/`

| Path | Does |
| --- | --- |
| `check.mjs` | `npm run check` |
| `gen-catalog.mjs` | Writes the generated catalogs from `core/models.json` |
| `build-aar.sh`, `verify-aar.sh`, `package-release.sh`, `consumer-smoke.sh` | Build, verify, package, and smoke-test a release |
| `verify-aar/`, `package-release/` | The Python steps and templates of those two scripts |
| `lib/` | Helpers that scripts and their tests share |
| `release-apk-check.sh` | Ships in the npm package for apps to run, so it depends on no other file here |
| `repo-policy.test.mjs`, `policy/` | Repository rules; `policy/hygiene.test.mjs` proves that each hygiene rule catches a violation |
