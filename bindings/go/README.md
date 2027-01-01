# Roar Go Connector

Version: `0.1.3` | License: MIT | C ABI: `1` | Go `1.24+` (cgo, standard library only)

Go bindings for `libroar`, Roar's on-device speech-to-text engine.

## Quick start

1. **Install the module**, build `libroar` once (needs Rust/Cargo), and tell the linker and loader where it is (Linux shown; see [Library lookup](#library-lookup) for others):

```sh
go get github.com/azaeldrm/roar/bindings/go@v0.1.3

git clone --branch v0.1.3 https://github.com/azaeldrm/roar.git
cargo build --manifest-path roar/engine/Cargo.toml --release -p roar-abi
export LIBRARY_PATH="$PWD/roar/engine/target/release" LD_LIBRARY_PATH="$PWD/roar/engine/target/release"
```

For a local checkout of this repository, add a `replace` directive in your `go.mod`:

```go.mod
replace github.com/azaeldrm/roar/bindings/go => /path/to/roar/bindings/go
```

2. **Get a model** with `ModelStore` (downloads over HTTPS with SHA-256 verification and resume). A model you place yourself in the store directory must use the catalog's hash-suffixed file name (for example `whisper-small-q8_0-9b9c8811bbcc82a7.gguf`, from `ModelInfo.FileName` via `FindModel`).
3. **Transcribe a 16 kHz mono WAV file** with `OpenModel` and `TranscribeFile`. `OpenModel` carries the model's `Strict` and `Hints` flags automatically:

```go
package main

import (
	"context"
	"log"
	"os"

	roar "github.com/azaeldrm/roar/bindings/go"
)

func main() {
	ctx := context.Background()

	// Step 2: download (or reuse) the recommended model.
	store := roar.NewModelStore("./models")
	model, err := store.Ensure(ctx, roar.RecommendedModel(false, false), nil)
	if err != nil {
		log.Fatal(err)
	}

	// Step 3: open the model and transcribe a 16 kHz mono WAV file.
	eng, err := roar.OpenModel(model)
	if err != nil {
		log.Fatal(err)
	}
	defer eng.Close()

	tr, err := eng.TranscribeFile(ctx, "speech.wav", nil)
	if err != nil {
		log.Fatal(err)
	}

	// Write the transcript to a user-chosen file (never log spoken words).
	if err := os.WriteFile("transcript.txt", []byte(tr.Text+"\n"), 0o600); err != nil {
		log.Fatal(err)
	}
}
```

See [examples/transcribe/main.go](examples/transcribe/main.go) for a complete CLI that writes transcripts to `-out <file>`.

## Streaming dictation

`Session` handles live microphone audio. Pass 16 kHz mono `int16` PCM blocks of any size to `Feed`; the session regroups them into 50 ms blocks (800 samples), reports waveform levels at ~20 Hz, cuts pieces live, and transcribes them in order on one background goroutine while capture keeps going. `Feed` never blocks on transcription.

- `StartSession(ctx, eng, opts)` binds the session to `ctx` (a cancelled `ctx` cancels the session). `eng.NewSession(opts)` uses `context.Background()`.
- Receive live levels via `opts.OnLevel` (called on the `Feed` goroutine outside every lock; panics are recovered and calling `Cancel` inside it will not deadlock) and/or `sess.Levels()` (buffered channel that drops the oldest event instead of blocking `Feed`, and is closed when the session ends or is cancelled).
- Set `opts.Live = true` with `opts.OnTranscript` to receive incremental `LiveTranscript{Committed, Partial}` updates while speaking (false by default). See [Live text](#live-text) below.
- `Finish(ctx)` flushes any partial trailing block, finishes queued pieces and any tail, merges overlaps with `MergeTexts`, and returns `*Dictation`.
- `Dictation.Language` reports the language actually used (explicit if passed, otherwise detected from the first piece).
- `Session` keeps the full recording's `int16` PCM in memory until `Finish` or `Close` (about 115 MB per hour).
- Closing or dropping an unfinished session cancels it. Calling `Finish` twice returns `ErrClosed`.

| `SessionOptions` field | Type | Default | Meaning |
|---|---|---|---|
| `Hints` | `string` | `""` | `", "`-separated hints (most important last); ignored when `AcceptsHints` is false |
| `Language` | `string` | `""` | Optional short code (e.g. `"en"`); empty auto-detects on piece 0 and carries it forward |
| `MinMs` | `int` | `0` (`30000` CPU, `12000` GPU/NPU; `2000` in `Live` mode) | Minimum piece duration in ms before a live pause cut |
| `Strict` | `*bool` | `nil` (engine's `Strict()`) | Stricter speech detection requiring a continuous voiced stretch |
| `AcceptsHints` | `*bool` | `nil` (engine's `AcceptsHints()`) | Whether `Hints` are forwarded to the model |
| `OnLevel` | `func(LevelEvent)` | `nil` | Live meter callback (~20 Hz) invoked on the `Feed` goroutine outside every lock |
| `LevelBuffer` | `int` | `0` (`32`) | Capacity of the drop-oldest `Levels()` channel |
| `Live` | `bool` | `false` | Use `roar_live` for incremental `OnTranscript` updates instead of the chunker |
| `OnTranscript` | `func(LiveTranscript)` | `nil` | Live text callback invoked outside every lock when `Live` is true |

| `Dictation` field | Type | Meaning |
|---|---|---|
| `Text` | `string` | Final merged transcript (redacted by `String()` and `GoString()`) |
| `Language` | `string` | Explicit `Language` passed in `SessionOptions`, or detected from the first piece |
| `AudioMs` | `int64` | Speech span duration (with margins) in milliseconds |
| `Pieces` | `int` | Number of transcribed pieces |
| `Timings` | `Timings` | Summed per-stage timings (`MelMs`, `EncodeMs`, `DecodeMs`, `TotalMs`) across all pieces |
| `WaitAfterStopMs` | `float64` | Wall-clock milliseconds waited after `Finish` was called |

```go
func streamDictation(
	ctx context.Context,
	eng *roar.Engine,
	readMic func() ([]int16, bool),
	onMeter func(level float32, ms int64),
) (*roar.Dictation, error) {
	sess, err := roar.StartSession(ctx, eng, roar.SessionOptions{
		Hints: roar.BuildHints(roar.HintSources{
			Terms: []string{"OpenCL", "Hexagon"},
		}),
		OnLevel: func(ev roar.LevelEvent) {
			onMeter(ev.Level, ev.ElapsedMs)
		},
	})
	if err != nil {
		return nil, err
	}
	defer sess.Close()

	for {
		block, ok := readMic()
		if !ok {
			break
		}
		if err := sess.Feed(block); err != nil {
			// errors.Is(err, roar.ErrMuted) indicates 1 s of exact zeros from the start.
			return nil, err
		}
	}

	// Finish returns ErrNoSpeech if nothing was heard, or ErrMuted / ErrCancelled.
	return sess.Finish(ctx)
}
```

### Live text

Set `Live: true` and `OnTranscript` in `SessionOptions` to receive incremental `LiveTranscript{Committed, Partial}` updates while the user is still speaking (using `roar_live` instead of the chunker).

- **`Committed + Partial` rule:** join `Committed` and `Partial` directly with no extra separator to get the text so far. `Partial` brings its own leading space when one belongs there (it may also start with `". "`).
- `Committed` only ever grows during a dictation. `Partial` is a guess that may change, shrink, or become empty. At the end, `Partial` is `""` and `Committed` equals `Dictation.Text`.
- `Live` is false by default. The core paces guesses by the processor that ran last.
- `OnTranscript` runs outside every internal lock. Panics are recovered, and calling `Cancel` or `Close` from inside `OnTranscript` does not deadlock.
- Low-level callers can use `NewLive`, `DefaultLiveOptions`, `Feed`, `FeedFloat`, `Finish`, `Step`, `Next`, `Audio`, `Accept`, and `Text` directly. Two mutexes enforce the one-feeder, one-worker rule without blocking feeding during transcription.

```go
func liveDictation(
	ctx context.Context,
	eng *roar.Engine,
	readMic func() ([]int16, bool),
	show func(text string),
) (*roar.Dictation, error) {
	sess, err := roar.StartSession(ctx, eng, roar.SessionOptions{
		Live: true,
		OnTranscript: func(t roar.LiveTranscript) {
			show(t.Committed + t.Partial)
		},
	})
	if err != nil {
		return nil, err
	}
	defer sess.Close()

	for {
		block, ok := readMic()
		if !ok {
			break
		}
		if err := sess.Feed(block); err != nil {
			return nil, err
		}
	}
	return sess.Finish(ctx)
}
```

## Model store and hints

### Model store

`ModelStore` uses only the Go standard library (`net/http` and `crypto/sha256`). Built-in model names, URLs, sizes, SHA-256 hashes, `Strict`, and `Hints` flags come from the C catalog at run time.

- Files are stored in the caller-chosen directory under their catalog file name (`ModelInfo.FileName`, which carries a hash suffix such as `whisper-small-q8_0-9b9c8811bbcc82a7.gguf`), downloading into `<name>.part` with HTTP `Range` resume, fsync, and atomic rename.
- Enforces HTTPS on port 443 with no credentials and at most 6 redirects. Built-in URLs only follow redirects within Hugging Face's allowlisted hosts.
- `SetMirror(id, url)` routes a built-in or custom URL model through any HTTPS host on port 443 without credentials (including local addresses), without changing a built-in's pinned size or SHA-256. Pass `""` to clear. Invalid or unsafe URLs return `ErrInvalidUse`.
- `Register(CustomModel{...})` adds a custom GGUF model by HTTPS `URL` + `SHA256` (optional `Size` as `int64`) or caller-owned local `Path` (optional `SHA256`). Defaults: `Strict: false`, `Hints: nil` (meaning `true`; `*bool`). Invalid or unsafe URLs return `ErrInvalidUse`.
- `Verify(id) (*StoredModel, error)` checks that model `id` exists (`os.ErrNotExist` if missing) and matches its expected size and SHA-256 (when configured). For a store-managed model (built-in or custom URL), a corrupted file on disk is deleted and `Verify` returns a `*DownloadError` matching `ErrChecksum`. Caller-owned local `Path` files are checked for a `GGUF` header (and optional `Size`/`SHA256`) and are never deleted. `Ensure` also deletes a corrupted managed file and downloads a fresh copy.
- `Delete(id)` removes store-managed files and `.part` files (refused with `ErrInvalidUse` for caller-owned local `Path` models).
- `RecommendedModel(npu, gpu)` returns `"nano"` on every device. The arguments are accepted for compatibility and don't change the result.
- Concurrent `Ensure` calls for the same model ID serialize safely and never write together. Cancelling `ctx` keeps `.part` so the next call resumes.

```go
func prepareModel(ctx context.Context, dir string) (*roar.StoredModel, error) {
	store := roar.NewModelStore(dir)

	// Optional HTTPS mirror for a built-in model (keeps pinned size and SHA-256).
	if err := store.SetMirror("nano", "https://mirror.example.com/nano.gguf"); err != nil {
		return nil, err
	}
	// Clear the mirror to use the catalog default again.
	_ = store.SetMirror("nano", "")

	// Register a caller-owned local GGUF model.
	if err := store.Register(roar.CustomModel{
		ID:   "my-custom",
		Path: "/path/to/custom.gguf",
	}); err != nil {
		return nil, err
	}

	return store.Ensure(ctx, roar.RecommendedModel(false, false), func(done, total int64) {
		_ = done
		_ = total
	})
}
```

### Hints

`BuildHints` constructs a `", "`-separated prompt string ordered **most important last** (over Whisper's token limit, the tail is kept). Groups are ranked from highest to lowest priority as `Priority` → `Machines` → `Folder` leaf → `Names` → `Terms` → `Recent` technical words, so the output reads `Recent` → `Terms` → `Names` → `Folder` leaf → `Machines` → `Priority`.

- **Budget:** trimmed to `HintSources.Budget` tokens (`*int`, `nil` defaults to `HintBudget` = 200), dropping least-important entries first.
- **Control tokens:** tokens are not removed whole; only the `<|` and `|>` markers (and bare `<` / `>`) are stripped, so `<|endoftext|>` becomes `endoftext`.

```go
func makeHints() string {
	return roar.BuildHints(roar.HintSources{
		Priority: []string{"RoarVoice"},
		Folder:   "/workspace/roar",
		Names:    []string{"grafana", "immich"},
		Terms:    []string{"OpenCL", "Hexagon"},
		Recent:   []string{"check npu_encoder.cpp and Composer.tsx"},
	})
}
```

## Primitives

All low-level C ABI primitives stay exported under the high-level pipeline.

### ABI version and catalog

`ABIVersion()` reports the loaded library's C ABI revision (must match `ExpectedABIVersion == 1`). `Models()` lists every built-in model in catalog order and `FindModel(id)` looks one up by ID.

| `ModelInfo` field | Meaning |
|---|---|
| `ID`, `Name`, `FileName` | Model ID (`"whisper"`, `"whisperSmall"`, `"nano"`, `"cohere2b"`, `"parakeetUltra"`, `"parakeet110m"`), display name, GGUF file name |
| `Size`, `SHA256`, `URL` | Exact byte size, lowercase hex SHA-256, default HTTPS URL |
| `GPU`, `Family`, `License`, `MemoryBytes` | GPU support flag, family, license, and memory estimate |
| `NPU` | Hexagon NPU support flag |
| `Hints` | Whether the model accepts prompt or phrase-boost hints |
| `Strict` | Whether the model needs stricter speech detection (true for Cohere, false for Whisper and Parakeet) |

```go
func inspectCatalog() (int, roar.ModelInfo, error) {
	abi := roar.ABIVersion()
	models, err := roar.Models()
	if err != nil {
		return abi, roar.ModelInfo{}, err
	}
	_ = models
	info, err := roar.FindModel("whisperSmall")
	return abi, info, err
}
```

### Engine options and backends

`Load(opts Options)` loads a GGUF file directly. `OpenModel(model *StoredModel, opts ...Options)` loads a model from `ModelStore` (accepting 0 or 1 `Options` value) and carries `model.Strict` and `model.Hints` onto the `Engine` for `TranscribeFile` and `Session`.

When `opts` is omitted in `OpenModel`, it defaults to `RouteAuto` and `Threads: 0` (engine picks automatically).

| `Options` field | Type | Default in `Load` | Default in `OpenModel` |
|---|---|---|---|
| `Model` | `*StoredModel` | `nil` (`Strict=false`, `AcceptsHints=true`) | Always set to `model` |
| `ModelPath` | `string` | Required (or `Model.Path`) | `model.Path` when empty |
| `Route` | `Route` | `RouteAuto` (zero value) | `RouteAuto` |
| `Threads` | `int` | `0` (engine picks automatically) | `0` (engine picks automatically) |
| `LowPriority` | `*bool` | `nil` (`true` in engine) | `nil` (`true` in engine) |
| `NPUWaitMs` | `int` | `0` (`250` ms default unless `NoNPUWait` is `true`) | `0` (`250` ms default unless `NoNPUWait` is `true`) |
| `NoNPUWait` | `bool` | `false` | `false` (when `true`, passes `npu_wait_ms = 0` explicitly) |
| `DSPLibDir` | `string` | `""` | `""` (directory holding `libroar_dsp_skel_v*.so`) |
| `PipelineCacheDir` | `string` | `""` | `""` (Vulkan pipeline cache dir; first load only) |
| `Strict` | `*bool` | `nil` (auto from model/catalog) | `nil` (inherits `model.Strict`) |
| `DisableVulkan` | `bool` | `false` | `false` (disables Vulkan GPU route) |
| `SkipRoutes` | `[]Route` | `nil` | `nil` (concrete routes to skip under `RouteAuto`; ignored for fixed routes) |

Routes: `RouteAuto` (zero value), `RouteNPU`, `RouteGPU`, `RouteCPU`. Inspect the active route with `eng.Route()`.

```go
func openRawEngine(modelPath string) (*roar.Engine, error) {
	return roar.Load(roar.Options{
		ModelPath: modelPath,
		Route:     roar.RouteAuto,
		Threads:   4,
	})
}
```

### Transcribe options, results, and timings

`TranscribeOptions` configures `Job` (`0` allocates via `NextJob()`), `Hints` (`", "`-separated, most important last), `Language` (short code such as `"en"`, empty auto-detects), `Strict` (`*bool`, `nil` uses engine default), and optional `Listener` (`TranscribeListener`).

`TranscribeResult` holds `Job`, `Route`, `FellBack`, `FallbackReason`, `HardwareWaitMs`, `FirstOutputMs`, `TotalMs`, `Stopped`, `Text`, `Language`, `RouteDetail`, `AudioMs`, `MelMs`, `EncodeMs`, `DecodeMs`, and `SwapMs` (plus `Timings()` returning `Timings{MelMs, EncodeMs, DecodeMs, TotalMs}`).

- **`TranscribeResult.Language`:** reports the detected language, or the language you passed in `TranscribeOptions.Language` when the model used it, and is empty when neither.
- **Audio length:** `Engine.Transcribe` handles audio of any length, splitting internally at pauses up to `MaxPieceSamples` (30 s) per piece.

```go
func transcribeShort(ctx context.Context, eng *roar.Engine, samples []float32) (*roar.TranscribeResult, error) {
	return eng.Transcribe(ctx, samples, &roar.TranscribeOptions{
		Hints:    "Hexagon, RoarVoice",
		Language: "en",
	})
}
```

### Long form, `Split`, and `strict`

`Engine.Transcribe(ctx, samples, opts)` splits recordings of any length at pauses (up to 30 s per piece), carries the detected language from the first piece, and merges pieces with `MergeTexts`. `Split(samples, strict)` exposes the offline splitter directly (`[]SplitPiece`).

- **`strict`:** enables stricter speech detection that requires a continuous voiced stretch, preventing models that make up words on silence (such as Cohere models) from hallucinating. Match the model's `ModelInfo.Strict` flag (`false` for Whisper and Parakeet, `true` for Cohere).
- **Short and empty `Split` behavior:** `Split` returns no pieces for empty audio and pads any piece shorter than `MinPieceSamples` (1.1 s) with trailing zeros, so `len(sp.Audio)` can be longer than `sp.Piece.End - sp.Piece.Start`.

```go
func splitAndTranscribe(ctx context.Context, eng *roar.Engine, samples []float32, strict bool) (*roar.TranscribeResult, []roar.SplitPiece, error) {
	pieces, err := roar.Split(samples, strict)
	if err != nil {
		return nil, nil, err
	}
	tr, err := eng.Transcribe(ctx, samples, nil)
	return tr, pieces, err
}
```

### Live chunker, merge, PCM helpers, and thread helper

`Chunker` owns its growing `int16` PCM buffer in C memory. Feed live blocks via `Capture` (which measures `RMS`, `Level`, and `Muted` — a full second of exact zeros from the start) or `Feed(block, rms)`, read cut pieces with `ReadPiece`, finalize with `Finish(strict)`, and join texts with `MergeTexts(prev, next, hasOverlap, hints)`.

Helper functions: `DefaultChunkerOptions`, `PieceSamples`, `PCM16ToFloat`, `PCM16ToFloatInto`, `Chunker.SpeechSpan`, `Chunker.Describe`, `Chunker.BufferedSamples`, and `ThreadsFor(maxFreqs, cores)` (returns 2 to 6).

```go
func manualChunking(ctx context.Context, eng *roar.Engine, blocks [][]int16, strict bool) (string, error) {
	opts := roar.DefaultChunkerOptions()
	opts.MinMs = 30000 // 30 s when encoding on CPU; 12 s on GPU/NPU
	ch, err := roar.NewChunker(&opts)
	if err != nil {
		return "", err
	}
	defer ch.Close()

	var text string
	var lang string
	for _, block := range blocks {
		blk, err := ch.Capture(block)
		if err != nil {
			return "", err
		}
		if blk.Muted {
			return "", roar.ErrMuted
		}
		if blk.HasPiece {
			pcm, err := ch.ReadPiece(blk.Piece.Start, blk.Piece.End)
			if err != nil {
				return "", err
			}
			tr, err := eng.Transcribe(ctx, pcm, &roar.TranscribeOptions{Language: lang})
			if err != nil {
				return "", err
			}
			if lang == "" && tr.Language != "" {
				lang = tr.Language
			}
			if text == "" {
				text = tr.Text
			} else {
				text, err = roar.MergeTexts(text, tr.Text, blk.Piece.HasOverlap, "")
				if err != nil {
					return "", err
				}
			}
		}
	}

	fin, err := ch.Finish(strict)
	if err != nil {
		return "", err
	}
	if fin.Kind == roar.FinishSingle {
		pcm, err := ch.ReadPiece(fin.Start, fin.End)
		if err != nil {
			return "", err
		}
		tr, err := eng.Transcribe(ctx, pcm, nil)
		if err != nil {
			return "", err
		}
		return tr.Text, nil
	}
	if fin.Kind == roar.FinishStreamed && fin.HasTail {
		pcm, err := ch.ReadPiece(fin.Tail.Start, fin.Tail.End)
		if err != nil {
			return "", err
		}
		tr, err := eng.Transcribe(ctx, pcm, &roar.TranscribeOptions{Language: lang})
		if err != nil {
			return "", err
		}
		text, err = roar.MergeTexts(text, tr.Text, fin.Tail.HasOverlap, "")
		if err != nil {
			return "", err
		}
	}
	_ = roar.ThreadsFor(nil, 8)
	return text, nil
}
```

### WAV read and write

`DecodeWAV` reads 16 kHz mono 16-bit PCM or 32-bit float WAV bytes into `[]float32`. `EncodeWAV` writes `[]float32` as 16-bit PCM WAV bytes (`EncodeWAV(nil)` writes a valid 44-byte empty WAV header).

```go
func wavRoundTrip(inBytes []byte) ([]byte, error) {
	samples, err := roar.DecodeWAV(inBytes)
	if err != nil {
		return nil, err
	}
	return roar.EncodeWAV(samples)
}
```

### Manual job cancellation

Call `eng.Cancel(job)` with a job ID from `roar.NextJob()` (or `roar.CurrentJob` / `0` to cancel the active job).

### Errors

Match sentinel errors with `errors.Is`, and inspect structured native details with `errors.As(err, &re)` (`*roar.Error`) or download details with `errors.As(err, &de)` (`*roar.DownloadError`).

| Sentinel | Meaning |
|---|---|
| `ErrInvalidUse` | Invalid argument, empty samples, interior NUL byte, unknown model ID, closed handle, or invalid custom model/URL |
| `ErrOutOfMemory` | Native out-of-memory error |
| `ErrModelInvalid` | Model file missing, unreadable, or not a usable GGUF |
| `ErrHardwareFailed` | No usable compute route works |
| `ErrNPUBusy` | Another program holds the NPU and no other route may be used (retryable) |
| `ErrEngineBusy` | Engine is already running a job (retryable) |
| `ErrCancelled` | Cancelled by `context.Context`, `Engine.Cancel`, or `Session.Cancel()`; also unwraps `ctx.Err()` |
| `ErrTimeout` | Hardware stopped answering or yield timed out |
| `ErrInput` | Invalid or unusable audio/WAV input |
| `ErrInputTooLong` | Input does not fit the model |
| `ErrPermission` | Missing required permission |
| `ErrInternal` | Any other internal native error (see `(*roar.Error).Detail`) |
| `ErrClosed` | Handle (`Engine`, `Chunker`, `Live`, or `Session`) already closed or finished |
| `ErrABIMismatch` | Loaded `libroar` ABI version does not equal `ExpectedABIVersion` (1) |
| `ErrMuted` | `Session` detected 1 s of exact zeros from the start (dead microphone) |
| `ErrNoSpeech` | `Session.Finish` heard no speech |
| `ErrConnection` | `ModelStore` network, TLS, stall timeout, or truncated transfer error |
| `ErrServer` | `ModelStore` HTTP status error, bad `Content-Range`, or unsafe/disallowed/excessive redirects during download |
| `ErrSpace` | `ModelStore` insufficient disk space |
| `ErrChecksum` | `ModelStore` size or SHA-256 verification failure |

### Log callback

`SetLogger` installs or clears (`nil`) a process-wide native log callback. Panics inside the callback are recovered before returning to C. Roar never passes spoken words to logs.

```go
func configureLogging() {
	roar.SetLogger(func(level roar.LogLevel, line string) {
		log.Printf("[roar %s] %s", level, line)
	})
	defer roar.SetLogger(nil)
}
```

## Library lookup, threading, cancellation, limits, and privacy

### Library lookup

The module bundles `roar.h` (ABI 1), so no extra include path is needed. By default it links with `-lroar`:

- **Linux:** set `LIBRARY_PATH` (or `CGO_LDFLAGS="-L/path/to/lib"`) when building, and `LD_LIBRARY_PATH` (or `-Wl,-rpath,/path/to/lib`) when running.
- **macOS:** set `LIBRARY_PATH` (or `CGO_LDFLAGS="-L/path/to/lib"`) when building, and `DYLD_LIBRARY_PATH` (or rpath) when running.
- **Windows:** pass `CGO_LDFLAGS="-L/path/to/lib"` when building, and put the directory holding `roar.dll` on `PATH` when running.
- **pkg-config:** build with `-tags roar_pkgconfig` to resolve flags via `pkg-config roar`:
  ```sh
  PKG_CONFIG_PATH=/path/to/pkgconfig go build -tags roar_pkgconfig ./...
  ```

### Threading and cancellation

- **One run at a time per `Engine`:** `Transcribe` and `TranscribeFile` are serialized by a context-aware mutex, so multiple goroutines may safely share one `*Engine`.
- **Context cancellation:** a done `ctx` never enters C; active calls watch `ctx.Done()` in a goroutine that calls `roar_cancel(eng, job)` (stopped and joined before returning). Cancelled calls match both `errors.Is(err, roar.ErrCancelled)` and `errors.Is(err, ctx.Err())`.
- **Cancellation latency:** native cancellation is polled between encoder and decoder steps, not inside the encoder. Cancelling early in a piece on CPU usually takes 2 to 3 s (up to about 6 s on a busy machine), and milliseconds while decoding.
- **Closing:** `Engine.Close()` cancels any active job, waits for in-flight calls, frees native memory, and is idempotent. `Session.Close()` cancels an unfinished session and waits for its worker to exit.

### Limits and known behavior

- Audio must be 16 kHz mono (`SampleRate = 16000`).
- `Engine.Transcribe` handles audio of any length (splitting internally at pauses up to `MaxPieceSamples` = 30 s per piece).
- `Split` returns no pieces for empty audio and pads pieces under 1.1 s (`MinPieceSamples`) with zeros, so a piece's audio can be longer than `end - start`.
- `Options.Threads == 0` lets the engine pick automatically.
- `Session` keeps the recording's full `int16` PCM in memory until `Finish` or `Close` (~115 MB per hour).
- **Whisper can end a piece early:** after a pause or speaker change inside a piece, Whisper can end its text early and leave out the rest while returning status `ok`. OpenAI's own `whisper-small` weights do the same in Hugging Face Transformers on the same audio, so this is the model, not Roar.
- **Linux servers (glibc):** processes that repeatedly open and close engines across goroutines may see resident memory step up due to glibc per-thread malloc arenas; set `MALLOC_ARENA_MAX=1` to keep RSS flat.
- **Android:** Roar ships a single unified `libroar.so` exporting the C ABI (with optional Vulkan GPU and Hexagon NPU support loaded at runtime). The Kotlin layer's Vulkan crash guard is not part of the C ABI.
- Strings passed to C must not contain interior NUL bytes (`ErrInvalidUse`).

### Privacy

Roar never logs spoken words or puts them in error messages. `TranscribeResult.String()`, `TranscribeResult.GoString()`, `Dictation.String()`, `Dictation.GoString()`, `LiveTranscript.String()`, `LiveTranscript.GoString()`, `LiveUpdate.String()`, and `LiveUpdate.GoString()` redact spoken text, so `%s`, `%v`, `%+v`, and `%#v` never print spoken words.
