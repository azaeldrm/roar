# roar — on-device speech-to-text for Blood (ABI 2)

Blood (`anomalyco/blood` `0.0.19`) bindings for Roar's C ABI (version `0.1.0`), with a plug-and-play streaming dictation and file-transcription layer built on top of zero-`std.Unsafe` linear handles and swappable typed services.

## Quick start

### 1. Install

Add `roar` as a dependency with `caps: [.Clock, .Fs, .Scheduler]` and `allow_ffi: true`.

For a Git dependency (standalone `package.blood`):

```blood
Package {
    name: "my-app"
    toolchain: "0.0.19"
    deps: [
        Dep {
            name: "roar"
            source: .Git { url: "https://github.com/azaeldrm/roar.git", tag: "v0.1.0", path: "bindings/blood" }
            caps: [.Clock, .Fs, .Scheduler]
            allow_ffi: true
            allow_callbacks: ["blood_roar_log_cb"]
        }
    ]
}
```

For a local `.Path` dependency (see `example/`), Blood `0.0.19` requires a **real (non-symlink) folder inside the same `workspace.blood`**, refuses paths outside the workspace, and requires `toolchain: "0.0.19"` to live in `workspace.blood` rather than member `package.blood` files (`allow_callbacks` is omitted on local `.Path` deps):

```blood
// workspace.blood
Workspace {
    members: [".", "example"]
    toolchain: "0.0.19"
}
```

```blood
// example/package.blood
Package {
    name: "roar-example"
    version: "0.1.0"
    entry: "roar_example.main"
    deps: [
        Dep {
            name: "roar"
            source: .Path { path: ".." }
            caps: [.Clock, .Fs, .Scheduler]
            allow_ffi: true
        }
    ]
}
```

If you are outside the `roar` workspace, use `.Git` or vendor a real copy of `bindings/blood/` inside your workspace. Place `libroar` on your linker/loader path (see [Library lookup](#library-lookup)).

### 2. Get and verify a model

This package does not bundle a downloader. Read a built-in model's download URL, file name, size, and SHA-256 from the compiled C catalog at run time, download it with your tool of choice (such as `curl -L`), and verify its exact size and SHA-256 with `roar.verify_model`:

```blood
let info = roar.find_model("whisperSmall")?
std.sys.Stdio.write_out("download ${info.url} -> ${info.file_name} (${info.size} bytes)\n")?
// After downloading to `model_path`:
let _verified = roar.verify_model(model_path, "whisperSmall")?
```

### 3. Transcribe a file (one call)

`roar.transcribe_file(model_path: str, wav_path: str, options: TranscribeFileOptions) -> Transcript` reads a 16 kHz mono WAV, applies the catalog model's `strict` and `hints` flags automatically, picks single-piece (`<= 30 s`) or long-form (`> 30 s`), and closes the engine on exit. Write transcripts to a file the user names rather than logging or printing spoken words by default:

```blood
namespace my_app

pub fn main() -> u8 {
    provide { std.sys.Host, roar.Native } {
        try {
            let hints = roar.Hints.new()
                .add_priority("Roar")
                .add_term("OpenCL")
                .build_opt()
            let res = roar.transcribe_file(
                "whisper-small-Q8_0.gguf",
                "clip.wav",
                roar.TranscribeFileOptions {
                    model_id: .Some("whisperSmall"),
                    backend: .Auto,
                    hints,
                },
            )?
            let summary = std.text.show(res)
            std.sys.write_text("transcript.txt", res.into_text())?
            std.sys.Stdio.write_out("$summary\n")?
            0u8
        } catch {
            std.sys.IoError { .. } => {
                std.sys.Stdio.eprintln("i/o error")
                1u8
            }
            roar.Error.Load { detail } => {
                std.sys.Stdio.eprintln("model load failed: $detail")
                1u8
            }
            e => {
                std.sys.Stdio.eprintln("roar error: ${std.text.show(e)}")
                1u8
            }
        }
    }
}
```

`TranscribeFileOptions` fields and defaults:

| Field | Type | Default | Meaning |
|---|---|---|---|
| `model_id` | `Option<str>` | `.None` | Built-in catalog ID; when `.Some(id)`, `strict` and `accepts_hints` come from `find_model(id)` |
| `backend` | `Backend` | `.Auto` | Requested encoder backend |
| `threads` | `i32` | `4i32` | CPU threads (`1..=8`; `0` is raised to `1`) |
| `decoder_backend` | `Backend` | `.Auto` | Decoder backend when `backend` is `.Hexagon` |
| `dsp_lib_dir` | `Option<str>` | `.None` | Directory holding the Hexagon DSP library |
| `pipeline_cache_dir` | `Option<str>` | `.None` | Directory for the Vulkan pipeline cache |
| `low_priority` | `bool` | `false` | Request low Vulkan GPU queue priority |
| `strict` | `bool` | `false` | Used only when `model_id` is `.None` |
| `accepts_hints` | `bool` | `true` | Used only when `model_id` is `.None`; hints are dropped when `false` |
| `hints` | `Option<str>` | `.None` | `", "`-separated hints string (most important last) |
| `language` | `Option<str>` | `.None` | Optional BCP-47 code (e.g. `.Some("en")`); `.None` auto-detects |

## Streaming dictation

`roar.Dictation` streams 16 kHz mono `i16` PCM blocks of any size, regroups them into 50 ms (800-sample) blocks (flushing any partial tail on `finish`), emits ~20 Hz level events outside all locks, and transcribes cut pieces in order on **one background worker** while capture continues.

**Why scoped `Dictation.open` instead of a returned `Dictation.start()` handle?**
Blood `0.0.19` uses stack-pinned structured concurrency (`scope { ... }`): every `fork`ed task must be joined before its enclosing `scope` exits, so a returned struct cannot own a live background task. `Dictation.open` / `Dictation.open_with_cancel` own the `scope` and background worker, hand `mut Dictation` (`feed`, `finish`, `cancel`, `elapsed_ms`, `is_cancelled`, `is_muted`) to your block, and guarantee cancellation, worker join, and linear handle release on every exit path—including early return or `?`.

**Memory note:** `Dictation` keeps the recording's raw 16 kHz mono `i16` PCM in memory so chunker offsets remain valid (~115 MB per hour of audio).

### Dictation with live engine and channel events

```blood
provide { std.sys.Host, std.tasks.PoolTasks, roar.Native } {
    let ev_ch = std.sync.Channel.unbounded<roar.DictationEvent>()
    defer std.sync.Channel.release<roar.DictationEvent>(move ev_ch)
    let ev_sink = ev_ch.sink()
    let cfg = roar.EngineConfig { model_path: "whisper-small-Q8_0.gguf", backend: .Auto, threads: 4i32 }

    let res: roar.DictationResult = provide { roar.DictationEvents.Live(move ev_sink) } {
        provide { roar.Roar.Live(cfg) } {
            roar.Dictation.open<roar.DictationResult>(roar.DictationConfig {
                model_id: .Some("whisperSmall"),
            }) { mut d =>
                // Feed int16 PCM blocks of any size as they arrive from your audio source:
                d.feed(pcm_block)?
                d.finish()?
            }?
        }
    }
    // `res.language` is the language used (explicit, or detected from piece 0).
    // `std.text.show(res)` prints metadata only, never spoken words.
    std.sys.write_text("dictation.txt", res.into_text())?
}
```

Use `roar.Dictation.open_with_cancel(cfg, cancel_source) { mut d => ... }` when another task or a custom `DictationEvents` layer needs to cancel the session (including during `finish()`), or `roar.dictate_channel(cfg, blocks_channel, cancel_source)` to feed directly from a `std.sync.Channel<Vec<i16>>`.

**`DictationConfig` fields and defaults:**

| Field | Type | Default | Meaning |
|---|---|---|---|
| `model_id` | `Option<str>` | `.None` | Built-in catalog ID; when `.Some(id)`, `strict` and `accepts_hints` come from `find_model(id)` |
| `strict` | `bool` | `false` | Used only when `model_id` is `.None` |
| `accepts_hints` | `bool` | `true` | Used only when `model_id` is `.None` |
| `min_ms` | `Option<i32>` | `.None` | Pause-cut minimum piece length (`30000` on `Backend.Cpu`, else `12000`) |
| `hints` | `Option<str>` | `.None` | Initial hints string (`", "`-separated, most important last) |
| `language` | `Option<str>` | `.None` | Optional BCP-47 code; `.None` detects on piece 0 and reuses it |

**`Dictation` signatures:**

- `Dictation.open<R: ?Discard>(config: DictationConfig, body: |mut Dictation| -> R from { body } fails E) -> R needs { Native, Roar, DictationEvents, std.tasks.Tasks } fails { Error, E }`
- `Dictation.open_with_cancel<R: ?Discard>(config: DictationConfig, cancel: std.tasks.CancelSource, body: |mut Dictation| -> R from { body } fails E) -> R needs { Native, Roar, DictationEvents, std.tasks.Tasks } fails { Error, E }` (`cancel` is borrowed, not `move`d)
- `dictate_channel(config: DictationConfig, blocks: std.sync.Channel<Vec<i16>>, cancel: std.tasks.CancelSource) -> DictationResult needs { Native, Roar, DictationEvents, std.tasks.Tasks, std.sys.Clock } fails { Error }`
- `Dictation.feed(mut d: Dictation, samples: [i16]) needs { Native, DictationEvents } fails { Error }`
- `Dictation.finish(mut d: Dictation) -> DictationResult needs { Native, Roar, DictationEvents, std.tasks.Tasks, std.sys.Clock } fails { Error }`

**`DictationEvent` variants, `PieceDone`, and `DictationResult`:**

- `DictationEvent` variants (none carry spoken words):
  - `Level { level: f32, elapsed_ms: i64 }`
  - `Muted`
  - `PieceDone { piece: PieceDone }`
  - `Error { error: Error }`
- `PieceDone` fields: `index: i32`, `start: i32`, `end: i32`, `has_overlap: bool`, `reason: CutReason`, `timings: Timings`.
- `DictationResult` fields: `language: Option<str>`, `audio_ms: i64`, `pieces: u64`, `timings: Timings`, `wait_after_stop_ms: i64`. Text accessors: `text()`, `text_view()`, `into_text()`, `text_len()`, `is_empty()`.

### Key dictation rules

- **`min_ms` default:** `30000` when `Roar.backend() == Backend.Cpu`, otherwise `12000`. Override with `DictationConfig.min_ms`.
- **Model flags:** set `model_id: .Some(id)` for built-in models (`strict` and `accepts_hints` come from the catalog, never guessed). For custom models leave `model_id: .None` (defaults: `strict: false`, `accepts_hints: true`). Hints are never passed to a model with `accepts_hints == false`.
- **Muted mic & silence:** 1 s of exact zeros from the start emits `on_muted()` and fails `Error.Muted` immediately (and again on `finish()`). No detected speech—or speech whose merged transcript is empty—fails `Error.Silent`.
- **Piece errors & double finish:** a failed piece stops later pieces and surfaces on `finish()` (and `on_error`). Calling `finish()` twice or `feed()` after `finish()` fails `Error.SessionClosed`.
- **Caller `CancelSource` reuse:** `Dictation.open_with_cancel` links an internal session source to the caller's `CancelSource` and never cancels the caller's source on exit (normal finish, `d.cancel()`, or early exit), so the caller can reuse it across sequential sessions.
- **Language propagation:** detected language on piece 0 is passed to later pieces; an explicit `DictationConfig.language` is passed to all pieces. `DictationResult.language` reports the language used.
- **Scheduler width:** requires `std.tasks.Tasks.width() >= 2` (e.g. `PoolTasks` with `>= 2` threads). Under `BLOOD_THREADS=1` or `Tasks.Deterministic`, `Dictation.open` fails up front with `Error.SchedulerWidth` rather than hanging.

### Swappable services (`service Roar` and `service DictationEvents`)

Both services are `shareable` so scoped `PoolTasks` workers can call them. `Roar.Live` caches both backends at load time (so `backend()` and `decoder_backend()` never block behind an active transcription) and tracks cancellation per job id (`next_job` / `transcribe_job` / `cancel_job`), so cancelling one session sharing a provider never cancels another session's job.

**Where `Roar.Live` can be provided:** in a consumer package using `Dep { allow_ffi: true }` (without its own `ffi:` section in `package.blood`), Blood `0.0.19` allows `provide { roar.Roar.Live(cfg) }` only inside `main` or a `test` block. Putting it in a helper function fails `blood check` with a `.Ffi` capability error; declare `needs { roar.Roar }` on helper functions and provide `Roar.Live` at the top level.

| Service | Methods | Built-in layers |
|---|---|---|
| `roar.Roar` | `transcribe(samples, opts)`, `transcribe_long(samples, strict, opts)`, `next_job()`, `transcribe_job(samples, opts, job)`, `transcribe_long_job(samples, strict, opts, job)`, `cancel_job(job)`, `backend()`, `decoder_backend()` | `Roar.Live(config)`, `Roar.Fake(reply, backend)`, `Roar.Failing(err)` |
| `roar.DictationEvents` | `on_level(level, elapsed_ms)`, `on_muted()`, `on_piece_done(piece)`, `on_live_text(text)`, `on_error(error)` | `DictationEvents.Live(move sink)`, `DictationEvents.Fake(move shared_log)`, `DictationEvents.Noop` |

## Live text (`committed + partial`)

Live text is opt-in via `DictationConfig { live: true, .. }`. Without it, `Dictation` uses the chunker as before and never emits `on_live_text`.

With `live: true`, `Dictation` runs `roar_live` on the same single background worker thread (using `roar_live_next` / `audio` / `Roar.transcribe_job` / `accept` / `text`, so `Roar.Live`, `Roar.Fake`, and per-call job cancellation all work) and emits `DictationEvents.on_live_text(text: LiveText)` (and `DictationEvent.LiveText { text }`) whenever the text changes:

- **`committed + partial`, joined exactly as they are, is the text so far.**
- **`committed` only ever grows** during a dictation: each value starts with the previous one.
- **`partial` is a guess:** it may change, shrink, or become empty, and brings its own leading space when one belongs there (it may also start with `". "`).
- **At the end:** `committed` is the whole final text, `partial` is `""`, and `DictationResult.text()` equals `committed`.
- **Pacing and errors:** the core paces guesses by the processor that ran last. `Silent`, `Muted`, `Cancelled`, `SessionClosed`, and phrase failures match a normal dictation; failed guesses are skipped.
- **Privacy:** `LiveText` and `LiveUpdate` redact spoken words in `std.Show` (printing only byte lengths and flags).

For direct access to the C API, `roar.Live` is a linear handle beside `roar.Chunker`: `Live.default_params()`, `Live.new()`, `Live.with_params(params)`, `feed(pcm)`, `feed_float(samples)`, `finish(hints)`, `step(mut engine, job)`, `step_with_canceller(mut engine, canceller, job)`, `next()`, `audio(sample_count)`, `accept(text, language, ms, backend)`, `text()`, and `close()`.

Offline unit test with `Roar.Fake`, `Roar.Failing`, and `DictationEvents.Fake` (no model file needed):

```blood
test "offline dictation and service fakes" {
    provide { std.sys.Host, std.tasks.PoolTasks, roar.Native } {
        let fake = roar.Transcript.new(
            "synthetic-check",
            .Some("en"),
            "ok",
            roar.Timings { mel_ms: 1.0, encode_ms: 1.0, decode_ms: 1.0, total_ms: 3.0 },
        )
        let ev_log = std.sync.Shared.new_mutex<Vec<roar.DictationEvent>>([])
        defer std.sync.Shared.release_mutex<Vec<roar.DictationEvent>>(move ev_log)
        let ev_s = ev_log.share()
        let res: roar.DictationResult = provide {
            roar.Roar.Fake(fake, .Cpu),
            roar.DictationEvents.Fake(move ev_s),
        } {
            roar.Dictation.open<roar.DictationResult>(roar.DictationConfig {}) { mut d =>
                d.feed(pcm_samples)?
                d.finish()?
            }?
        }
        assert res.pieces == 1u64
    }
}
```

## Model verification and hints

### Model verification

- `roar.verify_model(path: str, id: str) -> ModelInfo`: looks up `id` in the C catalog, streams `path` in 64 KiB chunks with `std.crypto.Sha256`, and checks exact size (`Error.SizeMismatch`) and SHA-256 (`Error.ChecksumMismatch`).
- `roar.verify_file_sha256(path: str, expected_size: Option<u64>, expected_sha256: str) -> u64`: same streaming check for custom GGUF files.

### Hints builder (`roar.Hints`)

Ports Roar's `buildHints` with budget `HINT_BUDGET = 200` tokens. Strips only the `<|`, `<`, `|>`, and `>` markers (not the text between them, so `<|endoftext|>` becomes `endoftext`), extracts technical identifiers (`tech_words`, newest first) from `recent`, and deduplicates case-insensitively.

- **Priority order (kept first when trimming to `budget`, and wins duplicates):** `priority` → `machines` → `folder` (leaf segment) → `names` → `terms` → `recent` technical words.
- **Output order:** reversed and joined with `", "` so the highest-priority terms sit **last** in the prompt where Whisper keeps the tail (`recent` → `terms` → `names` → `folder` leaf → `machines` → `priority`).

```blood
let hints: Option<str> = roar.Hints.new()
    .add_priority("RoarVoice")
    .add_term("OpenCL")
    .add_term("Hexagon")
    .with_folder("/workspace/code/roar/")
    .add_recent("check npu_encoder.cpp")
    .build_opt()
// .Some("npu_encoder.cpp, Hexagon, OpenCL, roar, RoarVoice")
```

Builder methods on `Hints`: `Hints.new()`, `add_priority`, `with_priority`, `with_machines`, `with_folder`, `add_name`, `with_names`, `add_term`, `with_terms`, `add_recent`, `with_recent`, `with_budget`, `build`, `build_opt`. Also exported: `roar.HINT_BUDGET` (`200u64`), `roar.build_hints(h: Hints) -> str`, `roar.tokens_in(text: str) -> u64`, `roar.tech_words(texts: [str]) -> Vec<str>`.

## Primitives

All low-level linear handles and C ABI wrappers remain exported and compatible.

### ABI version and model catalog

- `roar.ABI_VERSION` (`2i32`), `roar.SAMPLE_RATE` (`16000i32`), `roar.MIN_PIECE_SAMPLES` (`17600u64`), `roar.MAX_PIECE_SAMPLES` (`480000u64`).
- `roar.abi_version() -> i32`, `roar.status_name(status: i32) -> str`.
- `roar.model_count() -> i32`, `roar.model_at(index: i32) -> ModelInfo`, `roar.find_model(id: str) -> ModelInfo`, `roar.models() -> Vec<ModelInfo>`.
- `ModelInfo` fields: `id`, `name`, `file_name`, `size`, `sha256`, `url`, `gpu`, `hints`, `strict`, `npu`, `npu_decoder`, `gpu_backend`.

### Engine and backends

- `Backend` variants: `.Cpu`, `.Gpu`, `.Hexagon`, `.OpenCl` (deprecated; OpenCL was removed — loading fails with `Error.Backend`, use `.Vulkan`), `.Vulkan`, `.Auto`, `.Unknown { code: i32 }`.
- `EngineConfig` fields: `model_path: str`, `backend: Backend = .Cpu`, `threads: i32 = 4i32` (`1..=8`; the core raises `0` to `1`), `decoder_backend: Backend = .Cpu`, `dsp_lib_dir: Option<str> = .None`, `pipeline_cache_dir: Option<str> = .None`, `low_priority: bool = false`.
- `Engine` (linear handle): `Engine.load(config)`, `e.backend()`, `e.decoder_backend()`, `e.close()`.

### Run options, single-piece transcribe, and results

- `RunOptions { hints: Option<str> = .None, language: Option<str> = .None }`. `hints` are `", "`-separated, most important last.
- `e.transcribe(samples, opts)`: single piece up to 30 s (`MAX_PIECE_SAMPLES`). **Warning:** passing more than 30 s to single-piece `transcribe` silently loses speech while returning ok; use `transcribe_long` or `transcribe_file` for longer audio.
- `Transcript`: `t.text()`, `t.text_view()`, `t.into_text()`, `t.text_len()`, `t.is_empty()`, `t.language: Option<str>` (the detected language, or the language you passed when the model used it, and `.None` when neither), `t.detail: str`, `t.timings: Timings { mel_ms, encode_ms, decode_ms, total_ms }`.

### Long-form transcription and offline splitting (`Pieces`)

- `e.transcribe_long(samples, strict, opts)`: splits audio > 30 s, propagates detected language from piece 0, and merges piece texts.
- `Pieces` (linear handle owning the backing `Vec<f32>`): `Pieces.split(move samples, strict)`, `p.len() -> i32`, `p.get(index) -> (Piece, Vec<f32>)`, `p.close()`.
- `Piece` fields: `index`, `start`, `end`, `has_overlap`, `reason: CutReason` (`.Pause`, `.Edge`, `.Stop`, `.Unknown { code }`).
- **`strict`:** enables stricter speech detection requiring a sustained voiced stretch (should match the model's catalog `strict` flag—models like Cohere Nano make up words on silence when `strict` is false).
- **`split` edge cases:** `Pieces.split` returns `0` pieces for empty audio, and pads pieces under 1.1 s (`MIN_PIECE_SAMPLES` = 17,600) with trailing zeros so a piece's returned audio can be longer than `end - start`.

### Live chunker, merge, and thread helper

```blood
let chunker = roar.Chunker.new()? // or Chunker.with_params(Chunker.default_params()?)
defer chunker.close()
let pcm: Vec<i16> = []
let offset: i32 = 0i32
// For each captured block appended to `pcm`:
let blk = chunker.capture(pcm.view_of(), offset, block_len)?
if blk.muted {
    // 1 s of exact zeros from start: Roar did NOT feed this block.
    // Drop it from `pcm` and do NOT advance `offset`.
    pcm.truncate(offset.to_u64())
} else {
    offset += block_len
    if blk.piece is .Some(piece) {
        let flt = roar.pcm16_to_float(pcm.view_of(), piece.start, piece.end)?
        // transcribe `flt`, then join consecutive pieces with:
        // roar.merge_texts(prev, next, piece.has_overlap, hints)?
    }
}
let fin = chunker.finish(pcm.view_of(), strict)? // Finish { kind: .Silent | .Single | .Streamed, start, end, tail, audio_ms }
// Note: a `FinishKind.Single` span can exceed 30 s (`roar.MAX_PIECE_SAMPLES`) if no pause cut fired;
// pass it to `engine.transcribe_long(flt, strict, opts)` when `flt.len() > roar.MAX_PIECE_SAMPLES`.
let _span = chunker.speech_span(strict)          // Option<SpeechSpan { start, end }>
let _note = chunker.describe()?                 // diagnostic summary (no spoken words)
let threads = roar.threads_for(max_freqs, cores)? // recommended thread count (2..=6)
```

Also exported: `Chunker.feed(pcm, offset, count, rms)` and `roar.piece_samples(start, end)`.

### WAV read and write

```blood
let expected_bytes = roar.wav_size_pcm16(samples.len())?
let wav_bytes = roar.wav_write_pcm16(samples.view_of())?
let n_samples = roar.wav_samples(wav_bytes.view_of())?
let decoded = roar.wav_read(wav_bytes.view_of())?
```

### Canceller and `with_timeout`

Explicit thread-safe `Canceller` (linear, `Portable + Shareable`, `cancel(0)` fails `Error.InvalidArg`; remembers only the last cancelled job number):

```blood
let canceller = roar.Canceller.new()?
defer canceller.close()
scope {
    let killer = fork {
        canceller.cancel(1i64)?
    }
    let res = {
        errdefer std.tasks.Task.cancel(move killer)
        try {
            Option<roar.Transcript>.Some(engine.transcribe_with_canceller(samples, roar.RunOptions {}, canceller, 1i64)?)
        } catch {
            roar.Error.Cancelled { .. } => .None
            e => fail e
        }
    }
    let _ = std.tasks.Task.join(move killer)
}
```

Structured timeout using `with_timeout`, `Mutex<Engine>`, and a named helper calling `transcribe_long_scoped`:

```blood
priv fn run_long_with_mutex(
    eng: std.sync.Mutex<roar.Engine>,
    samples: [f32],
    strict: bool,
    opts: roar.RunOptions,
) -> roar.Transcript needs { roar.Native, std.tasks.Tasks } fails { roar.Error } {
    eng.with { mut e => e.transcribe_long_scoped(samples, strict, opts)? }
}

let shared = std.sync.Mutex.new<roar.Engine>(move engine)
let _res = with_timeout(std.time.millis(500)) {
    run_long_with_mutex(shared, samples, false, roar.RunOptions {})?
}
let engine_back = std.sync.Mutex.into_inner<roar.Engine>(move shared)
```

Cancellable `Engine` call signatures:

- `Engine.transcribe_with_canceller(mut e: Engine, samples: [f32], options: RunOptions, canceller: Canceller, job: i64) -> Transcript needs { Native } fails { Error }`
- `Engine.transcribe_long_with_canceller(mut e: Engine, samples: [f32], strict: bool, options: RunOptions, canceller: Canceller, job: i64) -> Transcript needs { Native } fails { Error }`
- `Engine.transcribe_cancellable(mut e: Engine, samples: [f32], options: RunOptions, token: std.tasks.CancelToken) -> Transcript needs { Native, std.tasks.Tasks } fails { Error }`
- `Engine.transcribe_long_cancellable(mut e: Engine, samples: [f32], strict: bool, options: RunOptions, token: std.tasks.CancelToken) -> Transcript needs { Native, std.tasks.Tasks } fails { Error }`
- `Engine.transcribe_scoped(mut e: Engine, samples: [f32], options: RunOptions) -> Transcript needs { Native, std.tasks.Tasks } fails { Error }`
- `Engine.transcribe_long_scoped(mut e: Engine, samples: [f32], strict: bool, options: RunOptions) -> Transcript needs { Native, std.tasks.Tasks } fails { Error }`

### Errors (`roar.Error`)

| Variant | Meaning |
|---|---|
| `InvalidArg { detail }` | Invalid argument, bad chunker params, unknown model id, or job `0` |
| `OutOfMemory { detail }` | Native allocation or log-sink slot table exhausted |
| `Load { detail }` | Model file missing, corrupt, or failed to load |
| `Backend { detail }` | Requested hardware backend unavailable |
| `Cancelled { detail }` | Cancelled before start or mid-run |
| `Failed { detail }` | Transcription failed (`detail` holds the engine's status name) |
| `Format { detail }` | Invalid or unsupported WAV file |
| `InteriorNul` | String argument contained an interior NUL byte |
| `InvalidUtf8 { at }` | Native string was not valid UTF-8 |
| `AbiMismatch { expected, actual }` | Linked `libroar` ABI revision differs from `ABI_VERSION` (2) |
| `SchedulerWidth { width, required }` | `std.tasks.Tasks.width() < 2` for cancellable/dictation APIs |
| `UnknownStatus { code, detail }` | Unrecognized `roar_status` code |
| `Silent` | Live dictation finished without detecting speech |
| `Muted` | Microphone produced 1 s of exact zeros from start |
| `SessionClosed` | `Dictation.feed` or `finish` called on a closed session |
| `Io { detail }` | Filesystem error in `transcribe_file` or `verify_model` |
| `SizeMismatch { expected, actual }` | File byte size did not match expected/catalog size |
| `ChecksumMismatch { expected, actual }` | File SHA-256 did not match expected/catalog hash |

### Log callback (`LogSink`)

The C callback signature is `void (*roar_log_fn)(roar_log_level level, const char *line, void *user)`, exported by Blood as `@c_fn("blood_roar_log_cb")`.

```blood
let sink = roar.LogSink.install_with_capacity(1024u64)? // or LogSink.install() (DEFAULT_LOG_CAPACITY = 1024)
let _recent: Vec<roar.LogEntry> = sink.drain()          // LogEntry { level: LogLevel, message: str }
let _evicted: u64 = sink.dropped()
let remaining: Vec<roar.LogEntry> = sink.close()        // or sink.uninstall() to discard
roar.clear_log()                                        // explicitly clears process-wide callback
```

Closing an earlier `LogSink` retires its generation-tagged `std.hot` slot without clearing `roar_log_set(NULL, NULL)`, so a newer sink keeps receiving lines and late callbacks for retired slots return immediately with zero allocations.

## Library lookup, threading, cancellation, limits, and privacy

### Library lookup

`package.blood` links `-lroar`. Place `libroar` where your linker and loader can find it:

- **Linux:** set `LIBRARY_PATH` at build time and `LD_LIBRARY_PATH` (or an rpath) at run time to the folder holding `libroar.so`. Blood on Linux requires Clang 16+ and `lld`.
- **macOS:** set `LIBRARY_PATH` and `DYLD_LIBRARY_PATH` (or install `libroar.dylib` in a standard library directory).
- **Windows:** place `roar.lib` on `LIB` and `roar.dll` on `PATH` (or beside the executable).
- **Android:** Roar ships a single unified `libroar.so` exporting the C ABI (with optional Vulkan GPU and Hexagon NPU support loaded at runtime). For Hexagon, extract the DSP skeleton libraries (`libroar_dsp_skel_v*.so`) to a directory and pass it in `EngineConfig.dsp_lib_dir`. The Kotlin layer's Vulkan crash guard is not part of the C ABI.

### Threading and cancellation

- **Linear handles:** `Engine`, `Chunker`, `Pieces`, `Canceller`, and `LogSink` are linear; the Blood compiler rejects leaks, double-close, and use-after-close at check time.
- **Engine:** one call at a time (`mut e: Engine`), movable between threads or inside `std.sync.Mutex<Engine>`.
- **Cancellation latency:** `libroar` polls cancellation between encoder and decoder steps, so cancelling early in a piece on CPU usually takes 2 to 3 s (up to about 6 s on a busy machine), and milliseconds while decoding.
- **Single-thread pools (`BLOOD_THREADS=1` / `Tasks.Deterministic`):** C calls do not lend `PoolTasks` slots, so `transcribe_cancellable`, `transcribe_scoped`, and `Dictation.open` require `Tasks.width() >= 2` and fail immediately with `Error.SchedulerWidth` when `width < 2`.

### Blood `0.0.19` language traps to watch for

1. **Workspace `.Path` rules:** `.Path` targets must be real (non-symlink) directories inside one `workspace.blood`, and `toolchain:` must move from member `package.blood` to `workspace.blood`.
2. **Linear handles + `errdefer`:** registering `errdefer x.close()` prevents manually calling `x.close()` later in the same scope (`use_after_move`); use `defer` or narrow blocks instead.
3. **`fork { ... }` captures:** Blood forbids moving non-copy/linear outer locals into `fork`; borrow `Shareable` handles (`Canceller`, `CancelSource`, `Mutex`, `Atomic`) directly inside `fork`.
4. **Failing layers in `provide`:** write `provide { roar.Roar.Live(cfg) } { ... }` without `?` inside the `provide { ... }` braces. If combining a failing layer with a linear `move` layer (like `DictationEvents.Live(move sink)`), put the linear layer in an outer `provide` so it is always consumed if `Roar.Live` fails.
5. **Sleeping in tasks and tests:** `blood lint` rejects `std.time.sleep` inside tasks (`blocking_sleep_in_task`)—use `std.tasks.sleep` (and `WaitFlag.wait_timeout` in tests to avoid `sleep_in_test`).
6. **Passing shared state into layers:** layers cannot capture a borrowed local `Mutex`/`Atomic` (`layer_captures_borrow`); pass `move sink` (`Channel.sink()`) or `move shared` (`Shared.share()`), bound to a `let` variable before `provide`.
7. **Providing `Roar.Live` outside `main`/`test`:** under `Dep { allow_ffi: true }` (without an `ffi:` section in `package.blood`), `provide { roar.Roar.Live(cfg) }` is accepted only in `main` or `test` blocks; helper functions should declare `needs { roar.Roar }` instead.

### Limits and known issues

- Pinned to `anomalyco/blood` `0.0.19` (pre-alpha). Tested on Linux x86-64 against CPU `libroar.so` (ABI 2); macOS, Windows, GPU/NPU backends, and Android were not tested here.
- `EngineConfig.threads: 0` is silently raised to `1` by the C core.
- Long-lived servers on glibc that repeatedly load and unload engines may set `MALLOC_ARENA_MAX=1` to keep per-thread allocator arenas flat.
- **Whisper can end a piece early:** after a pause or speaker change inside a piece, Whisper can end its text early and omit the rest while still returning status `ok`. OpenAI's own `whisper-small` weights do the same in Hugging Face Transformers on the same audio, so this is the model, not Roar.
- Interior NUL bytes in any string argument fail with `Error.InteriorNul`.
- `blood test --asan` requires Clang's ASan runtime archives (`libclang_rt.asan*.a`) in the toolchain.

### Privacy

- `Transcript`, `DictationResult`, `LiveText`, and `LiveUpdate` redact spoken words in `std.Show` (printing only metadata).
- `LogSink` and all `DictationEvents` callbacks except `on_live_text` (when `live: true`) never receive spoken words.
- Examples never print transcripts to logs or stdout by default; they write transcripts only to an output file named by the caller.

### Running tests and example

```sh
blood check
blood lint
blood test --timeout 120
blood test --release --timeout 120
BLOOD_THREADS=1 blood test --timeout 120
blood build roar_example.main -o ./example/roar-example
./example/roar-example
./example/roar-example "$ROAR_TEST_MODEL" "$ROAR_TEST_WAV" /tmp/roar-out.txt
```

Real-model tests run when `ROAR_TEST_MODEL` and `ROAR_TEST_WAV` are set, and skip visibly otherwise.

## License

MIT. See [LICENSE](LICENSE).
