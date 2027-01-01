<p align="center">
  <img src="site/favicon.svg" alt="Roar logo" width="64" height="64" />
</p>

<h1 align="center">roar</h1>

<p align="center">
  Fast, private, on-device speech-to-text for Android and desktop.<br />
  <a href="https://azaeldrm.github.io/roar/">Website &amp; Setup Guide</a> ·
  <a href="https://github.com/azaeldrm/roar/releases/latest">Latest Release</a>
</p>

Roar runs locally in a single native library (`libroar.so`, ~2.5 MiB Android AAR) with zero external Rust dependencies and zero proprietary Qualcomm SDKs. Audio and transcripts never leave the device and are never written to logs.

- **Hardware-accelerated:** Qualcomm Hexagon NPU (Snapdragon 8 Gen 2 / Gen 3 / Elite via `assets/dsp/libroar_dsp_skel_v{73,75,79}.so`, opt-out `-ProarHexagon=false`), mobile Vulkan GPU, and ARM64 `i8mm`/NEON CPU — with automatic fallback and cooperative NPU/GPU sharing.
- **Six built-in models + custom GGUFs:** Whisper, Cohere Transcribe 2.0, and Parakeet, verified by SHA-256 on download, plus custom local or HTTPS `.gguf` models and download mirrors.
- **Live streaming text:** optional `{ committed, partial }` updates while speaking, using the same model.
- **Multi-language SDKs:** Expo / React Native, plain Android (Kotlin / Java), C / C++, Flutter, Dart, Rust, Go, and Blood.

---

## Models

| Model ID | Model | License | Size | Best for |
| --- | --- | --- | ---: | --- |
| **`nano`** *(default)* | Cohere Transcribe 2.0-nano (`Q8_0`) | Apache-2.0 | 504 MiB | Best everyday accuracy/speed balance |
| **`parakeetUltra`** | Moondream Parakeet Ultra (`Q8_0`) | CC-BY-4.0 | 706 MiB | Fastest accurate NPU model (25 European languages) |
| **`parakeet110m`** | NVIDIA Parakeet 110M (`Q8_0`) | CC-BY-4.0 | 129 MiB | Smallest & fastest English dictation (pass hints) |
| **`whisperSmall`** | OpenAI Whisper Small (`Q8_0`) | Apache-2.0 | 257 MiB | Broad multilingual support in a small download |
| **`whisper`** | OpenAI Whisper Large-v3-Turbo (`Q8_0`) | MIT | 845 MiB | Broadest multilingual accuracy |
| **`cohere2b`** | Cohere Transcribe 2.0 2B (`Q8_0`) | Apache-2.0 | 2.24 GiB | Highest accuracy |

Built-in models are downloaded on demand with SHA-256 verification from [`azaeldrm/roar-models`](https://huggingface.co/azaeldrm/roar-models) (`fda53dc9360b3abc18355711f361d61cbd368ed3`), unmodified copies of [`handy-computer`](https://huggingface.co/handy-computer)'s `Q8_0` GGUFs (see [`NOTICE`](NOTICE) and [`LICENSES.md`](LICENSES.md)).

---

## Documentation

| Guide | What it covers |
| --- | --- |
| **[Getting Started](docs/GETTING_STARTED.md)** | Installing prebuilt releases (`roar-<ver>.tgz`, Android Maven/AAR, native C tarball) and quick-start examples for Expo, Kotlin/Java, and C/C++ |
| **[Hardware, Coexistence & Live Text](docs/HARDWARE.md)** | `Route.AUTO` fallback, `skipRoutes`, cooperative `yieldHardware`/`resumeHardware`, live streaming `{ committed, partial }`, and reference benchmarks |
| **[Development & Source Builds](docs/DEVELOPMENT.md)** | Building from source (including `scripts/build-hexagon-toolchain.sh`), `roarPrebuiltDir`, `npm run check`, APK verification, and releasing |
| **[Architecture](docs/ARCHITECTURE.md)** | Crate, Kotlin, shader, Hexagon DSP, and connector layout |

### Language Connectors

- **Flutter (Android):** [`bindings/flutter/roar_flutter`](bindings/flutter/roar_flutter/README.md)
- **Dart:** [`bindings/flutter/roar_dart`](bindings/flutter/roar_dart/README.md)
- **Rust:** [`bindings/rust`](bindings/rust/README.md)
- **Go:** [`bindings/go`](bindings/go/README.md)
- **Blood** *(pre-alpha)*: [`bindings/blood`](bindings/blood/README.md)

Supported platforms: Android (`arm64-v8a`, `x86_64`) and Linux x86-64. iOS and macOS are not supported yet.

---

## License

MIT ([`LICENSE`](LICENSE)). Third-party attributions and full license texts are in [`NOTICE`](NOTICE) and [`LICENSES.md`](LICENSES.md).
