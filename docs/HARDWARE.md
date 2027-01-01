# Hardware Routing, Coexistence & Live Text

## Routing & Fallback

Every `Roar` instance loads one model and runs one job at a time (a concurrent job fails immediately with `ErrorKind.ENGINE_BUSY` rather than queuing silently).

- **Fixed route (`NPU`, `GPU`, `CPU`):** runs strictly on that processor or fails (`NPU_BUSY` if another app holds the NPU; `HARDWARE_FAILED` if unavailable).
- **`Route.AUTO`:** tries `NPU → GPU → CPU`, skipping any routes listed in `skipRoutes`:
  - **Qualcomm Hexagon NPU:** supported on Snapdragon 8 Gen 2 (`v73` / SM8550), Snapdragon 8 Gen 3 (`v75` / SM8650), and Snapdragon 8 Elite (`v79` / SM8750) when `assets/dsp/libroar_dsp_skel_v{73,75,79}.so` is packaged. Cohere and Whisper run 100% DSP-resident (zero Vulkan on NPU); Parakeet runs DSP encoder + CPU TDT decoder.
  - **Vulkan GPU:** custom mobile Vulkan 1.1+ compute shaders (verified on Adreno 750; Mali GPUs require 16-wide subgroups, `shaderFloat16`, and `scalarBlockLayout`, otherwise Roar uses CPU). A persistent crash guard disables Vulkan automatically after repeated load crashes, and mobile GPU submits are bounded so a stalled GPU never hangs the app.
  - **CPU:** multi-threaded ARM64 `i8mm`/`dotprod`/NEON (or desktop x86-64) fallback.
- **Transient NPU contention:** when another process or in-app engine holds the NPU, `Route.AUTO` waits up to `npuWaitMs` (default `250 ms`), falls back to the next allowed route for that job without losing audio, and tries the NPU again on the next job (or mid-job between audio pieces on long recordings when remaining work exceeds the switch cost). Only a fatal NPU error or hang drops the NPU permanently (`NPU_DROPPED`).
- **Idle release:** a loaded-but-idle `Roar` instance holds no VTCM, HMX, or DSP power votes, and preserves other engines' entries in `ADSP_LIBRARY_PATH` and `DSP_LIBRARY_PATH`.

## Multi-Engine Coexistence

Apps sharing the NPU or GPU with other on-device engines (such as a local LLM or TTS engine) can coordinate cleanly without unloading models:

- **`skipRoutes`:** exclude a route from `Route.AUTO` (for example, `skipRoutes = setOf(Route.GPU)` when another engine owns the GPU so a busy NPU falls straight back to CPU without probing or loading Vulkan).
- **`yieldHardware(timeoutMs)` / `resumeHardware()`:** cooperatively pause at the next piece boundary and release NPU/GPU until resumed (`timeoutMs = 0` requests a yield without blocking and is safe from inside a `TranscribeListener`).
- **`hardwareListener`:** observe hardware transitions (`YIELDED`, `RESUMED`, `WAITING`, `FELL_BACK`, `RETURNED`, `NPU_DROPPED`) on a dedicated engine thread without blocking inference.

## Live Streaming Text

By default, dictation returns text when recording stops. With `live: true` (or `RoarLiveSession` / `roar_live_*`), Roar emits `{ committed, partial }` updates while the user speaks:

- **`committed`** only ever grows; locked words never mutate, and at the end `committed` is the final transcript.
- **`partial`** is a rolling guess for the trailing phrase (usually the last two or three words) and may revise until locked.
- **`committed + partial`**, joined verbatim, is the live text so far.

Guesses run after `0.8 s` of speech and lock words once two consecutive updates agree (holding back the trailing two words), locking the rest of a phrase at a `0.7 s` pause or after `20 s`. Nothing is transcribed in silence, and guess cadence adapts to the active processor (`0.6 s` NPU, `0.8 s` GPU, `1.2 s` CPU; pauses guessing automatically if a run exceeds `2.5 s`).

## Known Limits

- **Whisper early-stop:** Whisper weights can occasionally end a piece early after a long pause or speaker change inside a single 30 s window; recordings longer than 30 s are split automatically at quiet pauses.
- **Cancel granularity:** `cancel()` stops between encoder/decoder steps (or Vulkan submit chunks), so cancellation can take a moment on a slow CPU.

## Reference Benchmarks

Measured on a **Galaxy S24 Ultra** (Snapdragon 8 Gen 3, SM8650, Hexagon v75, Adreno 750, 6-thread ARM64 `i8mm`/NEON, cool / `low_power=0`), 11 s JFK clip (warm median) and 80-clip dictation:

| Model | Size | NPU (warm) | NPU RSS (steady / peak) | CPU (6T) | GPU (Adreno 750) | 80-clip accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`parakeet110m`** | 129 MiB | **90 ms** | 15.9 / 25.0 MiB | 123 ms | 193 ms | 92.1% (w/ hints) |
| **`parakeetUltra`** | 706 MiB | **214 ms** | 68.1 / 74.6 MiB | 559 ms | 784 ms | 95.5% (w/ hints) |
| **`nano`** *(default)* | 504 MiB | **254 ms** | 12.0 / 34.0 MiB | 348 ms | 404 ms | 95.6% plain / 96.5% live |
| **`whisperSmall`** | 257 MiB | **571 ms** | 19.0 / 78.2 MiB | 1,544 ms | 1,214 ms | 95.0% (w/ hints) |
| **`cohere2b`** | 2.24 GiB | **656 ms** | 11.8 / 38.5 MiB | 1,437 ms | 1,469 ms | 97.3% (w/ PhraseBoost) |
| **`whisper`** | 845 MiB | **1,048 ms** | 19.1 / 131.3 MiB | 8,705 ms | 4,853 ms | 94.7% (w/ hints) |

Long-audio multi-lane batched Whisper (193.4 s continuous LibriSpeech, Hexagon NPU, pause-cut):
- **`whisper` (Turbo, `B=8` HMX):** `9.96 s` wall (**19.4× real-time**, `131 MiB` peak RSS)
- **`whisperSmall` (`B=4` HMX):** `8.10 s` wall (**23.9× real-time**, `78 MiB` peak RSS)
