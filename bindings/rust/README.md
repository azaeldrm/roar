# Roar Rust Bindings

On-device speech-to-text for Rust (`roar-stt`, imported as `roar`, targeting `roar.h` ABI version 2).

## Quick start

### 1. Install

`roar-stt` is not published on crates.io yet. Add it from Git (MSRV 1.88):

```toml
[dependencies]
roar-stt = { git = "https://github.com/azaeldrm/roar", tag = "v0.1.1", features = ["download", "vendored"] }
```

- **`vendored`** builds Roar's C++ core from the same Git checkout via CMake (needs CMake and a C++17 compiler) and links it statically. Drop `vendored` to link your own `libroar` (see [Library lookup](#library-lookup)).
- **`download`** enables HTTPS model downloads in `ModelStore`. Without `download`, the lighter default depends only on `roar-sys` and `sha2`: `ModelStore` verifies locally placed files and tells you the exact URL and file name to fetch if a model is missing.

When using a local checkout of this workspace, the `roar-stt` crate lives in the `roar/` folder:

```toml
[dependencies]
roar-stt = { path = "path/to/bindings/rust/roar", features = ["download"] }
```

### 2. Get a model & 3. Transcribe a file

`ModelStore::ensure` downloads (or resumes) the recommended catalog model (`"nano"`) on first run, verifies its exact size and SHA-256, and reuses the cached file thereafter. A model you place yourself in the store directory must use the catalog's hash-suffixed file name (for example `whisper-small-q8_0-9b9c8811bbcc82a7.gguf`, from `ModelInfo::file_name` or `ResolvedModel::file_name`). `transcribe_file` reads a 16 kHz mono WAV, splits automatically over 30 s, and applies the model's `strict` and `hints` settings:

```rust,no_run
use std::fs;
use roar::{recommended_model, transcribe_file, Backend, EngineOptions, ModelStore};

fn main() -> roar::Result<()> {
    // 2. Resolve and verify/download the recommended catalog model into ./models.
    let store = ModelStore::new("./models");
    let model = store.resolve(recommended_model(false))?;
    let model_path = store.ensure(&model.id)?;

    // 3. Load the engine and transcribe a 16 kHz mono WAV file.
    let mut engine = EngineOptions::new(&model_path)
        .backend(Backend::Auto)
        .load()?;

    let transcript = transcribe_file(&mut engine, "speech.wav", &model.file_options())?;
    fs::write("transcript.txt", &transcript.text).expect("write transcript");
    println!(
        "done in {:.1} ms (language: {:?})",
        transcript.timings.total_ms, transcript.language
    );
    Ok(())
}
```

### `FileOptions`

Use `model.file_options()` (from `ResolvedModel`), `FileOptions::for_model(&info)`, or `FileOptions::new()` to configure `transcribe_file` and `SharedEngine::transcribe_file`:

| Method | Default (`FileOptions::new()`) | Meaning |
|---|---|---|
| `FileOptions::new()` | `strict = false`, `accepts_hints = true` | Defaults for custom models |
| `FileOptions::for_model(&info)` | From `ModelInfo` | Copies `strict` and `hints` from a catalog entry |
| `.strict(bool)` | `false` | Stricter speech detection when splitting audio over 30 s |
| `.accepts_hints(bool)` | `true` | Whether hints are forwarded to the model |
| `.hints(impl Into<String>)` | `None` | `", "`-separated hints (most important last); ignored if `accepts_hints` is `false` |
| `.language(impl Into<String>)` | `None` | Short language code (e.g. `"en"`); `None` auto-detects |
| `.canceller(&Canceller, job: i64)` | `None` | Attach a canceller and non-zero `job` ID to cancel from another thread |
| `.is_strict()` / `.model_accepts_hints()` | — | Read back the current flags |

```rust,no_run
use roar::{transcribe_file, Canceller, Engine, FileOptions, HintsBuilder, ModelStore};

fn run_file(engine: &mut Engine, store: &ModelStore) -> roar::Result<()> {
    let model = store.resolve("whisperSmall")?;
    let canceller = Canceller::new()?;
    let job = canceller.next_job();
    let hints = HintsBuilder::new().terms(["OpenCL", "Hexagon"]).build();

    let opts = model
        .file_options()
        .language("en")
        .hints(hints)
        .canceller(&canceller, job);

    let transcript = transcribe_file(engine, "speech.wav", &opts)?;
    let _ = (transcript.text, FileOptions::new().is_strict());
    Ok(())
}
```

## Streaming dictation

`DictationSession` accepts 16 kHz mono `i16` PCM in blocks of any size, regroups into 50 ms blocks, reports live audio levels (~20 Hz) on the feeding thread outside every lock, transcribes cut pieces on one background worker thread, and merges overlaps on `finish()`.

Wrap `Engine` in `SharedEngine` (`Clone + Send + Sync`) so the same loaded engine is reused across sessions. Dropping an unfinished session cancels any active piece and joins the worker thread.

Note: the chunker retains the session's 16-bit PCM buffer in memory until the session is dropped (about 115 MB per hour at 16 kHz).

```rust,no_run
use std::fs;
use roar::{
    Backend, DictationEvent, DictationOptions, DictationSession, EngineOptions, ErrorKind,
    ModelStore, SharedEngine,
};

fn main() -> roar::Result<()> {
    let store = ModelStore::new("./models");
    let model = store.resolve("whisperSmall")?;
    let model_path = store.ensure(&model.id)?;

    let engine = SharedEngine::load(
        &EngineOptions::new(&model_path).backend(Backend::Auto),
    )?;

    let options = model
        .dictation_options()
        .on_event(|event| {
            if let DictationEvent::Level { level, elapsed_ms } = event {
                let _ = (level, elapsed_ms);
            }
        });

    let (mut session, events) = DictationSession::start_with_events(engine.clone(), options)?;
    let cancel_handle = session.cancel_handle(); // Clone + Send + Sync; safe from any thread

    // Feed live 16 kHz mono PCM chunks of any size from your audio input.
    let pcm_block = vec![0_i16; 1024];
    match session.feed_pcm(&pcm_block) {
        Ok(()) => {}
        Err(e) if e.kind() == ErrorKind::Muted => {
            // A full second of exact zeros from the start: dead/muted microphone.
            return Err(e);
        }
        Err(e) => return Err(e),
    }

    let result = match session.finish() {
        Ok(r) => r,
        Err(e) if e.kind() == ErrorKind::Silent => {
            // No speech was heard.
            return Err(e);
        }
        Err(e) => return Err(e),
    };

    for event in events {
        if let DictationEvent::PieceDone { index, timings, .. } = event {
            println!("piece {index}: {:.1} ms", timings.total_ms);
        }
    }

    fs::write("dictation.txt", &result.text).expect("write transcript");
    println!(
        "language={:?} audio_ms={} pieces={} wait_after_stop_ms={:.1}",
        result.language, result.audio_ms, result.pieces, result.wait_after_stop_ms
    );
    let _ = cancel_handle;
    // `engine` is immediately ready for the next DictationSession::start(engine.clone(), ...).
    Ok(())
}
```

Key dictation rules:

- `min_ms` defaults to `30_000` when the engine encodes on CPU and `12_000` on GPU/NPU (override with `DictationOptions::min_ms`).
- `strict` and `accepts_hints` come from the catalog entry via `model.dictation_options()` or `DictationOptions::for_model(&info)` (custom models default to `strict = false`, `accepts_hints = true`). Hints are never passed to models with `hints == false`.
- The language detected in the first piece is passed to later pieces; an explicit language is passed to all pieces. `DictationResult::language` reports the language used (explicit or detected).
- `DictationEvent` variants: `Level { level, elapsed_ms }` and `Muted` run on the feeding thread; `Transcript { committed, partial }`, `PieceDone { index, start_sample, end_sample, has_overlap, reason, timings, language }`, and `Error(Error)` run on the worker thread. `DictationSession::start_with_events` returns `(DictationSession, mpsc::Receiver<DictationEvent>)`.
- Set `.live(true)` on `DictationOptions` to receive incremental `DictationEvent::Transcript` updates while speaking (false by default). See [Live text](#live-text) below.
- A failed piece skips later pieces, emits `DictationEvent::Error`, and returns that error from `finish()`.
- Call `session.cancel()` directly or `cancel_handle.cancel()` from any thread (`cancel_handle.is_cancelled()` checks state). Calling `finish()` twice returns `ErrorKind::Closed`. Panics inside `on_event` are caught, and callbacks may call `cancel_handle.cancel()` without deadlocking.
- If another session or call holds `SharedEngine`'s mutex while this session's worker is waiting for it, `cancel()` and `Drop` cancel only this session's work (leaving the other job unaffected) and wait for the other job to release the mutex before joining the worker.

| `DictationOptions` method | Default (`DictationOptions::new()`) | Meaning |
|---|---|---|
| `DictationOptions::new()` | `strict = false`, `accepts_hints = true` | Defaults for custom models |
| `DictationOptions::for_model(&info)` | From `ModelInfo` | Copies `strict` and `hints` from a catalog entry |
| `.strict(bool)` | `false` | Stricter speech detection on finish and long spans |
| `.accepts_hints(bool)` | `true` | Whether hints are forwarded to the model |
| `.min_ms(i32)` | `30_000` CPU / `12_000` GPU or NPU (`2_000` when `live`) | Minimum piece duration in ms before a pause cut |
| `.live(bool)` | `false` | Use `roar_live` for incremental `DictationEvent::Transcript` updates |
| `.hints(impl Into<String>)` | `None` | `", "`-separated hints (most important last); ignored if `accepts_hints` is `false` |
| `.language(impl Into<String>)` | `None` | Explicit short language code passed to every piece; `None` carries piece 0's detected language |
| `.on_event(F)` | `None` | Event callback (`Fn(DictationEvent) + Send + Sync + 'static`), invoked outside every lock |
| `.event_sender(mpsc::Sender<DictationEvent>)` | `None` | Send every `DictationEvent` to a channel (used by `start_with_events`) |

| `SharedEngine` method | Meaning |
|---|---|
| `SharedEngine::new(engine)` / `From<Engine>` | Wraps a loaded `Engine` in `Arc<Mutex<Engine>>`, caching backend metadata |
| `SharedEngine::load(&EngineOptions)` | Loads an `Engine` and wraps it in `SharedEngine` |
| `.backend()` / `.decoder_backend()` | Returns cached encoder/decoder `Backend` without locking the mutex |
| `.transcribe(samples, &RunOptions)` | Transcribes one piece (up to 30 s) under the mutex |
| `.transcribe_long(samples, strict, &RunOptions)` | Transcribes audio of any length under the mutex |
| `.transcribe_file(path, &FileOptions)` | Reads a 16 kHz mono WAV file and transcribes it under the mutex |
| `.with_engine(\|eng\| ...)` | Runs a closure with exclusive `&mut Engine` access |
| `.close()` / `.is_closed()` | Idempotently frees the native engine / checks whether closed |

### Live text

Enable `.live(true)` on `DictationOptions` to receive incremental `DictationEvent::Transcript { committed, partial }` updates while speaking (using `roar_live` instead of the chunker).

- **`committed + partial` rule:** join `committed` and `partial` directly with no extra separator to get the text so far. `partial` brings its own leading space when one belongs there (it may also start with `". "`).
- `committed` only ever grows during a dictation. `partial` is a guess that may change, shrink, or become empty. At the end, `partial` is empty and `committed` equals `DictationResult::text`.
- `live` is `false` by default. The core paces guesses by the processor that ran last.
- Low-level callers can use `Live`, `LiveOptions`, `feed_pcm`, `feed_float`, `finish`, `step`, `next`, `audio`, `audio_into`, `accept`, and `text` directly. Two mutexes enforce the one-feeder, one-worker rule without blocking feeding during transcription.

```rust,no_run
use roar::{DictationEvent, DictationOptions, DictationSession, SharedEngine};

fn live_dictation(
    engine: SharedEngine,
    blocks: &[Vec<i16>],
    show: impl Fn(&str) + Send + Sync + 'static,
) -> roar::Result<roar::DictationResult> {
    let options = DictationOptions::new()
        .live(true)
        .on_event(move |event| {
            if let DictationEvent::Transcript { committed, partial } = event {
                let text = format!("{committed}{partial}");
                show(&text);
            }
        });
    let mut session = DictationSession::start(engine, options)?;
    for block in blocks {
        session.feed_pcm(block)?;
    }
    session.finish()
}
```

## Model store and hints

### Model store

`ModelStore` resolves built-in catalog models at runtime, verifies exact file sizes and SHA-256 digests, supports custom models (local path or HTTPS URL) and mirrors, and optionally downloads/resumes over HTTPS when compiled with `--features download`:

```rust,no_run
use roar::{CustomModel, ModelStore};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut store = ModelStore::new("./models");

    // Optional HTTPS mirror for a built-in model (never changes pinned size or SHA-256).
    store.set_mirror("whisperSmall", Some("https://mirror.example.com/whisper-small.gguf"))?;

    // Register a caller-owned local GGUF file (optional SHA-256; never copied or deleted).
    store.register_custom(
        CustomModel::from_path("my-model", "/path/to/custom.gguf")
            .strict(false)
            .hints(true),
    )?;

    let resolved = store.resolve("whisperSmall")?;
    println!("file={} path={}", resolved.file_name, resolved.path.display());

    // Non-mutating check: returns StoreErrorKind::NotFound or Checksum without deleting files.
    let _verified = store.verify("whisperSmall");

    // Verifies local size + SHA-256; with `download` enabled, downloads/resumes if missing
    // and deletes + re-downloads a corrupted managed file.
    let _path = store.ensure("whisperSmall")?;
    Ok(())
}
```

| `CustomModel` method | Default | Meaning |
|---|---|---|
| `CustomModel::from_url(id, url, sha256)` | `name = id`, `size = None`, `strict = false`, `hints = true` | Downloadable custom model (HTTPS on port 443 without credentials + 64-char hex SHA-256) |
| `CustomModel::from_path(id, path)` | `name = id`, `sha256 = None`, `strict = false`, `hints = true` | Caller-owned local GGUF file (never copied, overwritten, or deleted) |
| `.name(impl Into<String>)` | `id` | Display name |
| `.size(u64)` | `None` | Optional expected byte size for URL models (must be > 0) |
| `.sha256(impl Into<String>)` | `None` (path) / required (URL) | Expected 64-char hex SHA-256 digest |
| `.strict(bool)` | `false` | Whether the model requires stricter speech detection |
| `.hints(bool)` | `true` | Whether the model accepts prompt/vocabulary hints |

Verification and download rules:

- **`ModelStore::verify(&id) -> StoreResult<PathBuf>`** checks that the file exists (`StoreErrorKind::NotFound`) and matches its expected size and SHA-256 (`StoreErrorKind::Checksum`) without modifying or deleting any file.
- **`ModelStore::ensure(&id)`** returns the path immediately if the file is present and valid. For local-path custom models it only verifies (never downloads or deletes). For managed models (built-in or custom URL), with feature `download` enabled, a missing file is downloaded/resumed and a **corrupted installed file is deleted and re-downloaded**. Without feature `download`, a missing or corrupted managed file returns `StoreErrorKind::DownloadDisabled` (without deleting the file) naming the exact URL and `file_name` to fetch.
- **`ModelStore::download(&id, &DownloadOptions)`** (feature `download`) accepts `DownloadOptions::new().on_progress(...).cancel_handle(&handle)`. Use `ModelStore::with_hop_client(Arc<dyn HopClient>)` to plug in a custom single-hop HTTPS client.
- Downloads write to `<file_name>.part`, resume with `Range`, re-hash bytes already on disk, accept `206` only when `Content-Range` matches start and total, restart on `200`, accept `416` on a complete file, drop `.part` and restart once from zero on a missing/mismatched `Content-Range` or incomplete `416`, fsync, and atomically rename into place.
- A resumed file with a bad checksum is deleted and retried once from zero; a fresh bad checksum deletes `.part` and returns `StoreErrorKind::Checksum`.
- HTTPS only on port 443, no credentials in URLs, at most 6 redirects, 15 s connect timeout, 45 s per-read stall timeout, `Accept-Encoding: identity`, `User-Agent: roar-model-download/1`. Built-in URLs allow only Hugging Face hosts (`huggingface.co`, `*.cdn.hf.co`, `cas-bridge.xethub.hf.co`). `set_mirror` and `CustomModel::from_url` accept any HTTPS host on port 443 without credentials, including local addresses (such as `localhost` or `127.0.0.1`).
- Cancelling via `DownloadCancelHandle` keeps `.part` for later resume. Parallel calls for the same file wait rather than writing together.

### Hints

`HintsBuilder` mirrors Roar's `buildHints`: it extracts technical identifiers from recent text (`tech_words`), orders most-important terms last, and trims to a token budget (`HINT_BUDGET = 200`, measured with `tokens_in`, override with `.budget(...)`).

- **Priority order:** groups are ranked from highest to lowest priority as `priority` → `machines` → `folder` leaf → `names` → `terms` → `recent` technical words, so the output reads `recent` → `terms` → `names` → `folder` leaf → `machines` → `priority`. Least-important entries are dropped first when over budget.
- **Control tokens:** tokens are not removed whole; only the `<|` and `|>` markers (and bare `<` / `>`) are stripped, so `<|endoftext|>` becomes `endoftext`.

```rust
use roar::HintsBuilder;

let hints = HintsBuilder::new()
    .priority(["RoarVoice"])
    .folder("/workspace/code/roar/")
    .terms(["OpenCL", "Hexagon"])
    .recent(["check npu_encoder.cpp"])
    .build();

assert_eq!(hints, "npu_encoder.cpp, Hexagon, OpenCL, roar, RoarVoice");
```

## Primitives

Every low-level primitive stays exported for custom pipelines.

### ABI version and catalog

```rust
use roar::{abi_version, check_abi, model_at, model_count, model_find, models, ABI_VERSION};

check_abi().unwrap();
assert_eq!(abi_version(), ABI_VERSION);
assert_eq!(model_count().unwrap(), 6);

let all = models().unwrap();
assert_eq!(model_at(0).unwrap(), all[0]);

let info = model_find("whisperSmall").unwrap();
let _ = (
    info.id,
    info.name,
    info.file_name,
    info.size,
    info.sha256,
    info.url,
    info.gpu,
    info.hints,
    info.strict,
    info.npu,
    info.npu_decoder,
    info.gpu_backend,
);
```

### Engine options and backends

`Backend` variants: `Cpu`, `Gpu`, `Hexagon`, `OpenCl` (deprecated; OpenCL was removed — loading fails with `ErrorKind::Backend`, use `Vulkan`), `Vulkan`, `Auto`, `Unknown(i32)`.

`EngineOptions::threads` accepts `1..=8` (`threads: 0` is silently raised to `1` by the native library). Both `Engine` and `Chunker` free native resources on `Drop` and also expose idempotent `close()` and `is_closed()` (calls after `close()` return `ErrorKind::Closed`).

```rust,no_run
use roar::{Backend, EngineOptions, ErrorKind};

fn main() -> roar::Result<()> {
    let mut engine = EngineOptions::new("model.gguf")
        .backend(Backend::Auto)
        .threads(4)
        .decoder_backend(Backend::Auto)
        .load()?;

    let _ = (engine.backend(), engine.decoder_backend());
    engine.close();
    assert!(engine.is_closed());
    assert_eq!(
        engine.transcribe(&[0.0; 16_000], &roar::RunOptions::new()).unwrap_err().kind(),
        ErrorKind::Closed
    );
    Ok(())
}
```

### Run options, transcript, and timings

`RunOptions` sets `", "`-separated `hints` (most important last), an optional short `language` code, and an optional `Canceller` + non-zero `job`.

- `Transcript` fields: `text`, `language`, `timings`, `detail`.
- `Timings` fields: `mel_ms`, `encode_ms`, `decode_ms`, `total_ms`.
- `Transcript::language` is the language detected by the model, or the language you passed via `.language(...)` when the model used it, and `None` when neither applies.

```rust,no_run
use roar::{Engine, RunOptions};

fn run(engine: &mut Engine, samples: &[f32]) -> roar::Result<()> {
    let opts = RunOptions::new()
        .hints("Hexagon, Roar")
        .language("en");
    let t = engine.transcribe(samples, &opts)?;
    println!(
        "lang={:?} mel={:.1} enc={:.1} dec={:.1} total={:.1} detail={:?}",
        t.language, t.timings.mel_ms, t.timings.encode_ms, t.timings.decode_ms, t.timings.total_ms, t.detail
    );
    let _ = t.text;
    Ok(())
}
```

### Long form, `split`, and `strict`

- `Engine::transcribe` handles **at most 30 seconds** (`MAX_PIECE_SAMPLES = 480_000`). Passing more than 30 s succeeds with `Ok` but **silently drops speech** past 30 s. Use `Engine::transcribe_long` (or `transcribe_file` / `DictationSession`) for longer audio.
- `strict: bool` enables stricter speech detection requiring a sustained stretch of voiced audio before treating audio as speech, so models that hallucinate on silence (such as Cohere Nano / Cohere 2B) do not emit phantom words. Always match the model's `ModelInfo::strict` flag (`false` for Whisper, `true` for Cohere).
- `split(samples, strict)` returns `Pieces<'a>` borrowing `samples`. Empty audio returns `0` pieces (`is_empty() == true`). Any piece under 1.1 s (`MIN_PIECE_SAMPLES = 17_600`) is padded with trailing zeros inside `Pieces`, so `sp.samples.len()` can be longer than `sp.piece.end - sp.piece.start`.

```rust
use roar::{split, MIN_PIECE_SAMPLES, SAMPLE_RATE};

// Empty input returns 0 pieces.
let empty = split(&[], false).unwrap();
assert!(empty.is_empty());

// Short input (< 1.1 s) is zero-padded to MIN_PIECE_SAMPLES.
let short = vec![0.0_f32; 8_000];
let short_pieces = split(&short, false).unwrap();
assert_eq!(short_pieces.len(), 1);
assert_eq!(short_pieces.get(0).unwrap().samples.len(), MIN_PIECE_SAMPLES);

// Audio > 30 s splits into multiple pieces, each at least MIN_PIECE_SAMPLES.
let long = vec![0.0_f32; (SAMPLE_RATE as usize) * 35];
let pieces = split(&long, false).unwrap();
for sp in &pieces {
    assert!(sp.samples.len() >= MIN_PIECE_SAMPLES);
    let _ = (sp.piece.index, sp.piece.start, sp.piece.end, sp.piece.has_overlap, sp.piece.reason);
}
```

### Live `Chunker`, `merge_texts`, and `threads_for`

`Chunker` owns its 16-bit PCM buffer so offsets passed to C always remain valid.

```rust,no_run
use roar::{
    merge_texts, pcm16_to_float, piece_samples, threads_for, Backend, Chunker, ChunkerOptions,
    Engine, FinishKind, RunOptions, MAX_PIECE_SAMPLES,
};

fn stream(
    engine: &mut Engine,
    blocks: &[Vec<i16>],
    strict: bool,
) -> Result<String, Box<dyn std::error::Error>> {
    let _recommended_threads = threads_for(&[], 8)?;
    let min_ms = if engine.backend() == Backend::Cpu {
        30_000
    } else {
        12_000
    };
    let mut chunker = Chunker::with_options(&ChunkerOptions::new().min_ms(min_ms))?;
    let mut assembled = String::new();
    let mut lang: Option<String> = None;

    for block in blocks {
        let b = chunker.capture(block)?;
        if b.muted {
            return Err("microphone muted (1 s of zeros)".into());
        }
        if let Some(piece) = b.piece {
            let audio = chunker.piece_audio(&piece)?;
            let mut opts = RunOptions::new();
            if let Some(l) = lang.as_deref() {
                opts = opts.language(l);
            }
            let t = engine.transcribe(&audio, &opts)?;
            if lang.is_none() {
                lang = t.language;
            }
            assembled = if assembled.is_empty() {
                t.text
            } else {
                merge_texts(&assembled, &t.text, piece.has_overlap, None)?
            };
        }
    }

    let fin = chunker.finish(strict)?;
    match fin.kind {
        FinishKind::Silent => return Err("no speech heard".into()),
        FinishKind::Single => {
            let audio = chunker.range_audio(fin.start, fin.end)?;
            let opts = RunOptions::new();
            let t = if audio.len() <= MAX_PIECE_SAMPLES {
                engine.transcribe(&audio, &opts)?
            } else {
                engine.transcribe_long(&audio, strict, &opts)?
            };
            assembled = t.text;
        }
        FinishKind::Streamed => {
            if let Some(tail) = fin.tail {
                let needed = piece_samples(tail.start, tail.end)?;
                let audio = pcm16_to_float(chunker.pcm(), tail.start, tail.end)?;
                assert_eq!(audio.len(), needed);
                let mut opts = RunOptions::new();
                if let Some(l) = lang.as_deref() {
                    opts = opts.language(l);
                }
                let t = engine.transcribe(&audio, &opts)?;
                assembled = merge_texts(&assembled, &t.text, tail.has_overlap, None)?;
            }
        }
        _ => {}
    }

    let _note = chunker.describe()?;
    chunker.close();
    assert!(chunker.is_closed());
    Ok(assembled)
}
```

### WAV read and write

```rust
use roar::wav;

let input = vec![0.0_f32, 0.25, -0.25, 0.5];
let expected_bytes = wav::size_pcm16(input.len()).unwrap();
let encoded = wav::write_pcm16(&input).unwrap();
assert_eq!(encoded.len(), expected_bytes);
assert_eq!(wav::samples(&encoded).unwrap(), input.len());

let decoded = wav::read(&encoded).unwrap();
assert_eq!(decoded.len(), input.len());
```

### Canceller

`Canceller` is `Clone + Send + Sync`. Always pass a non-zero job ID (from `canceller.next_job()`). The native canceller remembers only the last cancelled job number, so do not share one `Canceller` across concurrent runs.

```rust,no_run
use std::thread;
use std::time::Duration;
use roar::{Canceller, Engine, ErrorKind, RunOptions};

fn run_with_cancel(engine: &mut Engine, samples: &[f32]) -> roar::Result<()> {
    let canceller = Canceller::new()?;
    let job = canceller.next_job();

    let cancel_clone = canceller.clone();
    let stopper = thread::spawn(move || {
        thread::sleep(Duration::from_millis(200));
        cancel_clone.cancel(job);
    });

    let opts = RunOptions::new().canceller(&canceller, job);
    let res = engine.transcribe_long(samples, false, &opts);
    stopper.join().expect("join stopper");

    match res {
        Ok(t) => {
            let _ = t.text;
            Ok(())
        }
        Err(e) if e.kind() == ErrorKind::Cancelled => Ok(()),
        Err(e) => Err(e),
    }
}
```

### Errors

- `roar::Error`: inspect with `err.kind() -> ErrorKind` and `err.detail() -> Option<&str>`.
  - `ErrorKind` variants: `InvalidArg`, `OutOfMemory`, `Load`, `Backend`, `Cancelled`, `Failed`, `Format`, `AbiMismatch`, `Closed`, `Muted`, `Silent`, `Io`, `Unknown(i32)`.
- `roar::StoreError`: inspect with `err.kind() -> StoreErrorKind`, `err.status_code() -> Option<u16>`, and `err.detail() -> &str`. Converts into `roar::Error` via `From`.
  - `StoreErrorKind` variants: `InvalidModel`, `NotFound`, `Connection`, `ServerStatus`, `NotEnoughSpace`, `Checksum`, `Cancelled`, `Io`, `DownloadDisabled`.

### Log callback

`log::set_handler` takes `Fn(LogLevel, &str) + Send + Sync + 'static` (`LogLevel::Info`, `LogLevel::Warn`, `LogLevel::Unknown(i32)`). Panics inside the callback are caught before returning to C. Call `log::clear_handler()` to stop receiving lines.

```rust,no_run
use roar::log::{self, LogLevel};

fn main() -> roar::Result<()> {
    log::set_handler(|level: LogLevel, line: &str| {
        eprintln!("[{level:?}] {line}");
    })?;
    // ... run engine ...
    log::clear_handler()?;
    Ok(())
}
```

## Library lookup, threading, cancellation, limits, privacy

### Workspace layout

- `roar/` — safe Rust crate (`roar-stt`, imported as `roar`).
- `roar-sys/` — raw `extern "C"` FFI declarations (no `bindgen`).

### Library lookup

`roar-sys` looks for the native `roar` library in this order:

1. **`ROAR_LIB_DIR`** — directory containing `libroar.so` / `libroar.dylib` / `roar.dll`.
   - Dynamic linking is the default.
   - Set `ROAR_STATIC=1` to link the pure-Rust `libroar.a` (or `roar.lib`) static archive.
2. **`pkg-config`** — queries `pkg-config --libs roar` (or `--static` when `ROAR_STATIC=1`).
3. **`vendored` feature** — builds the pure-Rust `engine/` workspace (`roar-abi`) into `OUT_DIR` via Cargo (overridable with `ROAR_SOURCE_DIR`, optional `ROAR_VULKAN=1` / `ROAR_HEXAGON=1`) and links `libroar.a` statically.

`docs.rs` builds skip native linking automatically. `roar-sys` does not embed `rpath` entries; when linking dynamically, configure the runtime loader:

- **Linux:** `export LD_LIBRARY_PATH="/path/to/roar/lib:${LD_LIBRARY_PATH:-}"`
- **macOS:** `export DYLD_LIBRARY_PATH="/path/to/roar/lib:${DYLD_LIBRARY_PATH:-}"`
- **Windows:** add the directory containing `roar.dll` to `PATH`.

### Threading and cancellation

- `Engine` is `Send`, not `Sync` (one call at a time via `&mut self`). Wrap it in `SharedEngine` (`Clone + Send + Sync`) to reuse across sessions; `SharedEngine::backend()`, `decoder_backend()`, and `DictationSession::start()` never block on the engine mutex.
- `Canceller` and `DictationCancelHandle` are `Clone + Send + Sync`.
- If a session is cancelled or dropped while its worker is blocked waiting for a `SharedEngine` mutex held by another session or call, only the cancelled session's own work stops (the other job finishes normally), and `cancel()` / `Drop` waits for the other job to release the mutex before joining the worker.
- **Cancellation latency:** the native engine polls for cancellation between encoder and decoder steps, not inside the encoder pass. Cancelling before start returns immediately, and cancelling during decoding returns in milliseconds. Cancelling early in a piece on CPU typically takes 2 to 3 seconds (up to about 6 seconds on a busy machine) while the active encoder pass completes.
- `threads: 0` is raised to `1` by the native engine (valid range `1..=8`).

### Limits

- Audio must be 16 kHz mono (`SAMPLE_RATE = 16000`).
- `Engine::transcribe` handles up to 30 s (`MAX_PIECE_SAMPLES`); longer input silently loses speech.
- `split` returns `0` pieces for empty audio and pads any piece under 1.1 s (`MIN_PIECE_SAMPLES`) with trailing zeros, so its audio slice can be longer than `end - start`.
- `DictationSession` and `Chunker` retain the recording's 16-bit PCM buffer in memory (~115 MB per hour).
- On Android, Roar ships a single unified `libroar.so` exporting the C ABI (with optional Vulkan GPU and Hexagon NPU support loaded at runtime).
- Long-running server processes on glibc that load and drop engines repeatedly may set `MALLOC_ARENA_MAX=1` to keep per-thread allocator arenas from growing resident memory.
- **Whisper can end a piece early:** after a pause or speaker change inside a piece, Whisper can end its text early and leave out the rest while returning status `ok`. OpenAI's own `whisper-small` weights do the same in Hugging Face Transformers on the same audio, so this is the model, not Roar.

### Privacy

Roar never passes spoken words to log callbacks or error details. `Transcript`, `DictationResult`, and `DictationEvent` omit spoken text from `Debug` output. Write recognized text only to a user-chosen file or application target, never to logs or default stdout.

## License

MIT
