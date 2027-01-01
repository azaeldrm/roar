# Roar Rust Bindings

On-device speech-to-text for Rust (`roar-stt`, imported as `roar`, targeting `roar.h` shared engine contract, ABI version 1).

## Quick start

### 1. Install

`roar-stt` is not published on crates.io yet. Add it from Git (MSRV 1.88):

```toml
[dependencies]
roar-stt = { git = "https://github.com/azaeldrm/roar", tag = "v0.1.3", features = ["download", "vendored"] }
```

### 2. Get a model & 3. Transcribe a file

```rust,no_run
use std::fs;
use roar::{recommended_model, transcribe_file, ModelStore, RoarOptions, Route};

fn main() -> roar::Result<()> {
    let store = ModelStore::new("./models");
    let model = store.resolve(recommended_model(false))?;
    let model_path = store.ensure(&model.id)?;

    let engine = RoarOptions::new(&model_path)
        .route(Route::Auto)
        .load()?;

    let result = transcribe_file(&engine, "speech.wav", &model.file_options())?;
    fs::write("transcript.txt", &result.text).expect("write transcript");
    println!(
        "done in {:.1} ms (route: {:?}, detail: {}, language: {:?})",
        result.total_ms, result.route, result.route_detail, result.language
    );
    Ok(())
}
```

### Engine API (shared engine contract)

```rust,no_run
use roar::{next_job, Engine, ErrorKind, RoarOptions, Route, TranscribeOptions};

fn run_engine(model_path: &str, samples: &[f32]) -> roar::Result<()> {
    Engine::verify_model(model_path)?;
    let _npu_ok = Engine::is_supported(Route::Npu, None);

    let engine = RoarOptions::new(model_path)
        .route(Route::Auto)
        .threads(0)
        .low_priority(true)
        .npu_wait_ms(250)
        .skip_route(Route::Gpu) // or .skip_routes([Route::Gpu]) to skip routes under Route::Auto
        .load()?;

    let info = engine.model_info()?;
    let _ = (&info.id, &info.family, &info.license, info.memory_bytes);

    let job = next_job();
    let opts = TranscribeOptions::new()
        .job(job)
        .language("en")
        .hints("Hexagon, Roar");

    let mut listener = |_committed: &str, _partial: &str| true;
    let res = engine.transcribe(samples, &opts, Some(&mut listener))?;
    let _ = (res.route, res.fell_back, res.fallback_reason, res.stopped, res.swap_ms, res.text);

    let _yielded = engine.yield_hardware(1000)?;
    engine.resume_hardware()?;
    engine.cancel(job);
    engine.close();
    assert!(engine.is_closed());
    let err = engine.transcribe(samples, &TranscribeOptions::new(), None).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidUse);
    Ok(())
}
```

### Streaming dictation

```rust,no_run
use std::fs;
use roar::{
    DictationEvent, DictationOptions, DictationSession, ErrorKind, ModelStore, RoarOptions, Route,
    SharedEngine,
};

fn main() -> roar::Result<()> {
    let store = ModelStore::new("./models");
    let model = store.resolve("whisperSmall")?;
    let model_path = store.ensure(&model.id)?;

    let engine = SharedEngine::load(&RoarOptions::new(&model_path).route(Route::Auto))?;
    let options = model.dictation_options().on_event(|event| {
        if let DictationEvent::Level { level, elapsed_ms } = event {
            let _ = (level, elapsed_ms);
        }
    });

    let (mut session, events) = DictationSession::start_with_events(engine.clone(), options)?;
    let cancel_handle = session.cancel_handle();

    let pcm_block = vec![0_i16; 1024];
    match session.feed_pcm(&pcm_block) {
        Ok(()) => {}
        Err(e) if e.kind() == ErrorKind::Input => return Err(e),
        Err(e) => return Err(e),
    }

    let result = session.finish()?;
    for event in events {
        if let DictationEvent::PieceDone { index, timings, .. } = event {
            println!("piece {index}: {:.1} ms", timings.total_ms);
        }
    }

    fs::write("dictation.txt", &result.text).expect("write transcript");
    let _ = cancel_handle;
    Ok(())
}
```

### Live text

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
                show(&format!("{committed}{partial}"));
            }
        });
    let mut session = DictationSession::start(engine, options)?;
    for block in blocks {
        session.feed_pcm(block)?;
    }
    session.finish()
}
```

### Hints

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

### Errors

- `roar::Error`: inspect with `err.kind() -> ErrorKind`, `err.retryable() -> bool`, and `err.detail() -> &str`.
  - `ErrorKind` variants (matching `roar_status`): `InvalidUse`, `OutOfMemory`, `ModelInvalid`, `HardwareFailed`, `NpuBusy`, `EngineBusy`, `Cancelled`, `Timeout`, `Input`, `InputTooLong`, `Permission`, `Internal`.
  - `retryable()` is `true` only for `NpuBusy` and `EngineBusy`.
- `roar::StoreError`: inspect with `err.kind() -> StoreErrorKind`, `err.status_code() -> Option<u16>`, and `err.detail() -> &str`.

### Log callback

```rust,no_run
use roar::log::{self, LogLevel};

fn main() -> roar::Result<()> {
    log::set_handler(|level: LogLevel, line: &str| {
        eprintln!("[{level:?}] {line}");
    })?;
    log::clear_handler()?;
    Ok(())
}
```

### Library lookup

`roar-sys` looks for the native `roar` library in this order:
1. **`ROAR_LIB_DIR`** (add `ROAR_STATIC=1` for static `libroar.a` / `roar.lib`).
2. **`pkg-config`** (`pkg-config --libs roar`).
3. **`vendored` feature** (builds pure-Rust `engine/` `roar-abi` via Cargo).

## License

MIT
