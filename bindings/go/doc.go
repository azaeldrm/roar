// Package roar provides Go bindings to the Roar on-device speech-to-text C ABI (ABI version 1).
//
// It exposes two layers:
//   - Plug-and-play pipeline: ModelStore (HTTPS/SHA-256 model downloads), OpenModel,
//     Engine.TranscribeFile, StartSession / Engine.NewSession (live streaming dictation),
//     and BuildHints.
//   - Low-level primitives: Engine (Load, Transcribe, Cancel, YieldHardware,
//     ResumeHardware, SetHardwareListener), Chunker, Live, Split, MergeTexts,
//     DecodeWAV/EncodeWAV, Models/FindModel,
//     SetLogger.
//
// By default the package links against -lroar; set CGO_CFLAGS, CGO_LDFLAGS,
// LIBRARY_PATH, or LD_LIBRARY_PATH as needed to locate libroar. Build with
// -tags roar_pkgconfig to resolve compiler and linker flags via pkg-config
// ("roar") instead.
//
// Transcript and Dictation text is never logged, included in errors, or formatted
// by String, GoString, %v, %+v, or %#v.
package roar
