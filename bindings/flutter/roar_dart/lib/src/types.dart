import 'dart:typed_data';

import 'model_store.dart';

/// Expected Roar C ABI revision (`ROAR_ABI_VERSION`).
const int roarAbiVersion = 2;

/// Expected audio sample rate in Hz (`ROAR_SAMPLE_RATE`).
const int roarSampleRate = 16000;

/// Shortest buffer passed to a model in samples (1.1 s, `ROAR_MIN_PIECE_SAMPLES`).
const int roarMinPieceSamples = 17600;

/// Longest single piece in samples (30 s, `ROAR_MAX_PIECE_SAMPLES`).
const int roarMaxPieceSamples = 480000;

/// Status codes returned by the Roar C ABI (`roar_status`).
enum RoarStatus {
  /// Operation succeeded (`ROAR_OK`).
  ok(0),

  /// Invalid argument (`ROAR_ERR_INVALID_ARG`).
  invalidArg(1),

  /// Out of memory (`ROAR_ERR_OOM`).
  oom(2),

  /// Model file could not be loaded (`ROAR_ERR_LOAD`).
  load(3),

  /// Requested backend is unavailable (`ROAR_ERR_BACKEND`).
  backend(4),

  /// Job was cancelled (`ROAR_ERR_CANCELLED`).
  cancelled(5),

  /// Transcription or internal operation failed (`ROAR_ERR_FAILED`).
  failed(6),

  /// Audio buffer is not a WAV format Roar can read (`ROAR_ERR_FORMAT`).
  format(7);

  const RoarStatus(this.code);

  /// Underlying C enum value.
  final int code;

  /// Converts a C `roar_status` integer into a [RoarStatus].
  static RoarStatus fromCode(int code) {
    for (final value in values) {
      if (value.code == code) {
        return value;
      }
    }
    return RoarStatus.failed;
  }
}

/// Severity of lines emitted by Roar's log callback (`roar_log_level`).
enum RoarLogLevel {
  /// Informational status or timing line (`ROAR_LOG_INFO`).
  info(0),

  /// Warning line (`ROAR_LOG_WARN`).
  warn(1);

  const RoarLogLevel(this.code);

  /// Underlying C enum value.
  final int code;

  /// Converts a C `roar_log_level` integer into a [RoarLogLevel].
  static RoarLogLevel fromCode(int code) {
    return code == warn.code ? warn : info;
  }
}

/// Reason a live chunker emitted a piece (`roar_cut_reason`).
enum RoarCutReason {
  /// Cut on a natural pause in speech (`ROAR_CUT_PAUSE`).
  pause(0),

  /// Cut at the maximum piece edge with overlap (`ROAR_CUT_EDGE`).
  edge(1),

  /// Cut because recording stopped (`ROAR_CUT_STOP`).
  stop(2);

  const RoarCutReason(this.code);

  /// Underlying C enum value.
  final int code;

  /// Converts a C `roar_cut_reason` integer into a [RoarCutReason].
  static RoarCutReason fromCode(int code) {
    for (final value in values) {
      if (value.code == code) {
        return value;
      }
    }
    throw ArgumentError.value(code, 'code', 'Unknown roar_cut_reason');
  }
}

/// Outcome of finishing a live chunking session (`roar_finish_kind`).
enum RoarFinishKind {
  /// No speech was detected (`ROAR_FINISH_SILENT`).
  silent(0),

  /// No intermediate piece was cut; transcribe `[start, end)` as one piece (`ROAR_FINISH_SINGLE`).
  single(1),

  /// One or more intermediate pieces were cut; transcribe [RoarFinish.tail] if present (`ROAR_FINISH_STREAMED`).
  streamed(2);

  const RoarFinishKind(this.code);

  /// Underlying C enum value.
  final int code;

  /// Converts a C `roar_finish_kind` integer into a [RoarFinishKind].
  static RoarFinishKind fromCode(int code) {
    for (final value in values) {
      if (value.code == code) {
        return value;
      }
    }
    throw ArgumentError.value(code, 'code', 'Unknown roar_finish_kind');
  }
}

/// Execution backend for Roar's encoder or decoder (`roar_backend`).
enum RoarBackend {
  /// CPU backend (`ROAR_BACKEND_CPU`).
  cpu(0),

  /// First available hardware GPU (`ROAR_BACKEND_GPU`).
  gpu(1),

  /// Qualcomm Hexagon NPU (`ROAR_BACKEND_HEXAGON`).
  hexagon(2),

  /// Deprecated: OpenCL was removed from Roar (`ROAR_BACKEND_OPENCL`).
  ///
  /// Retained for C ABI compatibility (value `3`). Loading an engine with this
  /// backend fails with [RoarStatus.backend]; use [vulkan] instead.
  opencl(3),

  /// Vulkan GPU (`ROAR_BACKEND_VULKAN`).
  vulkan(4),

  /// Automatic backend selection (`ROAR_BACKEND_AUTO`).
  auto(5);

  const RoarBackend(this.code);

  /// Underlying C enum value.
  final int code;

  /// Converts a C `roar_backend` integer into a [RoarBackend].
  static RoarBackend fromCode(int code) {
    for (final value in values) {
      if (value.code == code) {
        return value;
      }
    }
    throw ArgumentError.value(code, 'code', 'Unknown roar_backend');
  }
}

/// Callback invoked for Roar's internal status and timing logs.
///
/// Spoken words are never passed to log callbacks.
typedef RoarLogCallback = void Function(RoarLogLevel level, String line);

/// Exception thrown when a Roar C API call returns a non-OK status.
class RoarException implements Exception {
  /// Creates a [RoarException] with a [status] and optional [detail].
  const RoarException(this.status, [this.detail]);

  /// Roar status code describing the failure kind.
  final RoarStatus status;

  /// Optional engine or format detail message. Never contains spoken words.
  final String? detail;

  @override
  String toString() {
    final d = detail;
    if (d != null && d.isNotEmpty) {
      return 'RoarException(${status.name}: $d)';
    }
    return 'RoarException(${status.name})';
  }
}

/// Exception thrown when a transcription job is cancelled.
class RoarCancelledException extends RoarException {
  /// Creates a [RoarCancelledException] with an optional [detail] message.
  const RoarCancelledException([String? detail])
    : super(RoarStatus.cancelled, detail ?? 'cancelled');

  @override
  String toString() {
    final d = detail;
    if (d != null && d.isNotEmpty) {
      return 'RoarCancelledException($d)';
    }
    return 'RoarCancelledException';
  }
}

/// Exception thrown when live capture sees a full second of exact zeros from
/// the start of a recording, indicating a muted or dead microphone.
class RoarMutedException extends RoarException {
  /// Creates a [RoarMutedException] with an optional [detail] message.
  const RoarMutedException([String? detail])
    : super(RoarStatus.failed, detail ?? 'microphone muted');

  @override
  String toString() {
    final d = detail;
    if (d != null && d.isNotEmpty) {
      return 'RoarMutedException($d)';
    }
    return 'RoarMutedException';
  }
}

/// Exception thrown when a dictation session finishes without detecting speech
/// or produces an empty final transcript.
class RoarSilentException extends RoarException {
  /// Creates a [RoarSilentException] with an optional [detail] message.
  const RoarSilentException([String? detail])
    : super(RoarStatus.failed, detail ?? 'nothing was heard');

  @override
  String toString() {
    final d = detail;
    if (d != null && d.isNotEmpty) {
      return 'RoarSilentException($d)';
    }
    return 'RoarSilentException';
  }
}

/// Metadata for a model entry in Roar's built-in catalog (`roar_model_info`).
final class RoarModelInfo {
  /// Creates a [RoarModelInfo].
  const RoarModelInfo({
    required this.id,
    required this.name,
    required this.fileName,
    required this.size,
    required this.sha256,
    required this.url,
    required this.gpu,
    required this.hints,
    required this.strict,
    required this.npu,
    required this.npuDecoder,
    required this.gpuBackend,
  });

  /// Short catalog identifier (for example, `"whisper"` or `"nano"`).
  final String id;

  /// Human-readable model name.
  final String name;

  /// Installed GGUF file name.
  final String fileName;

  /// Expected file size in bytes.
  final int size;

  /// Expected SHA-256 hex digest.
  final String sha256;

  /// Download URL.
  final String url;

  /// Whether the model supports GPU execution.
  final bool gpu;

  /// Whether the model accepts hints.
  final bool hints;

  /// Whether the model requires a stretch of speech (avoids hallucinating on silence).
  final bool strict;

  /// Whether the encoder supports Hexagon NPU execution.
  final bool npu;

  /// Preferred decoder backend when running the encoder on Hexagon NPU.
  final RoarBackend npuDecoder;

  /// Preferred GPU backend when running without NPU.
  final RoarBackend gpuBackend;

  @override
  String toString() => 'RoarModelInfo(id: $id, name: $name, size: $size)';
}

/// One indexed audio span cut by a live chunker or offline splitter (`roar_piece`).
final class RoarPiece {
  /// Creates a [RoarPiece].
  const RoarPiece({
    required this.index,
    required this.start,
    required this.end,
    required this.hasOverlap,
    required this.reason,
  });

  /// Zero-based piece index.
  final int index;

  /// Inclusive start sample index.
  final int start;

  /// Exclusive end sample index.
  final int end;

  /// Whether this piece overlaps the previous piece by 1 second.
  final bool hasOverlap;

  /// Why this cut fired.
  final RoarCutReason reason;

  @override
  String toString() =>
      'RoarPiece(index: $index, start: $start, end: $end, '
      'hasOverlap: $hasOverlap, reason: ${reason.name})';
}

/// Optional parameters for creating a [RoarChunker] (`roar_chunker_params`).
///
/// Any `null` field uses Roar's built-in default from `roar_chunker_params_init`.
final class RoarChunkerParams {
  /// Creates a [RoarChunkerParams].
  const RoarChunkerParams({
    this.rate,
    this.minMs,
    this.maxMs,
    this.pauseMs,
    this.fallbackWindowMs,
    this.fallbackOverlapMs,
    this.voiceRms,
  });

  /// Sample rate in Hz (default `16000`).
  final int? rate;

  /// Minimum piece duration in milliseconds before cutting on a pause.
  final int? minMs;

  /// Maximum piece duration in milliseconds.
  final int? maxMs;

  /// Silence duration in milliseconds required for a pause cut.
  final int? pauseMs;

  /// Fallback window duration in milliseconds when no pause is found.
  final int? fallbackWindowMs;

  /// Overlap duration in milliseconds for fallback edge cuts.
  final int? fallbackOverlapMs;

  /// RMS voice activity threshold (0..1).
  final double? voiceRms;
}

/// Result of capturing one live microphone PCM block (`roar_block`).
final class RoarBlock {
  /// Creates a [RoarBlock].
  const RoarBlock({
    required this.rms,
    required this.level,
    required this.muted,
    required this.piece,
  });

  /// Measured root-mean-square amplitude in `0..1`.
  final double rms;

  /// Waveform level mapped from `0` (-60 dBFS) to `1`.
  final double level;

  /// Whether the microphone appears muted (1 second of exact zeros from start).
  final bool muted;

  /// Cut piece emitted by this block, or `null` if no cut fired.
  final RoarPiece? piece;

  /// Whether a cut piece was emitted by this block.
  bool get hasPiece => piece != null;
}

/// Summary returned when finishing a live chunker (`roar_finish`).
final class RoarFinish {
  /// Creates a [RoarFinish].
  const RoarFinish({
    required this.kind,
    required this.start,
    required this.end,
    required this.tail,
    required this.audioMs,
  });

  /// Finish outcome kind.
  final RoarFinishKind kind;

  /// Inclusive start sample index for [RoarFinishKind.single].
  final int start;

  /// Exclusive end sample index for [RoarFinishKind.single].
  final int end;

  /// Optional trailing piece for [RoarFinishKind.streamed].
  final RoarPiece? tail;

  /// Total speech duration including margins, in milliseconds.
  final int audioMs;

  /// Whether a trailing piece should be transcribed.
  bool get hasTail => tail != null;
}

/// Inclusive-start, exclusive-end sample span returned by speech span queries.
final class RoarSpan {
  /// Creates a [RoarSpan].
  const RoarSpan({required this.start, required this.end});

  /// Inclusive start sample index.
  final int start;

  /// Exclusive end sample index.
  final int end;

  @override
  String toString() => 'RoarSpan(start: $start, end: $end)';
}

/// One piece produced by offline splitting (`roar_split`), paired with its float audio.
final class RoarSplitPiece {
  /// Creates a [RoarSplitPiece].
  const RoarSplitPiece({required this.piece, required this.audio});

  /// Piece metadata.
  final RoarPiece piece;

  /// Mono 16 kHz float audio samples for this piece.
  final Float32List audio;
}

/// Options for loading a [RoarEngine] (`roar_engine_params`).
final class RoarEngineOptions {
  /// Creates a [RoarEngineOptions].
  const RoarEngineOptions({
    required this.modelPath,
    this.backend = RoarBackend.cpu,
    this.threads = 4,
    this.decoderBackend = RoarBackend.cpu,
    this.dspLibDir,
    this.pipelineCacheDir,
    this.lowPriority = false,
  });

  /// Creates a [RoarEngineOptions] pointing at a [StoredModel] returned by
  /// [ModelStore.ensureModel], defaulting to [RoarBackend.auto].
  factory RoarEngineOptions.forModel(
    StoredModel model, {
    RoarBackend backend = RoarBackend.auto,
    int threads = 4,
    RoarBackend decoderBackend = RoarBackend.auto,
    String? dspLibDir,
    String? pipelineCacheDir,
    bool lowPriority = false,
  }) => RoarEngineOptions(
    modelPath: model.path,
    backend: backend,
    threads: threads,
    decoderBackend: decoderBackend,
    dspLibDir: dspLibDir,
    pipelineCacheDir: pipelineCacheDir,
    lowPriority: lowPriority,
  );

  /// Path to the GGUF model file on disk.
  final String modelPath;

  /// Requested encoder backend.
  final RoarBackend backend;

  /// Number of CPU threads (`1` to `8`). Passing `0` is raised to `1` by the C core.
  final int threads;

  /// Requested decoder backend when [backend] is [RoarBackend.hexagon].
  final RoarBackend decoderBackend;

  /// Directory containing `libroar_dsp_skel_v*.so` for Hexagon NPU execution.
  final String? dspLibDir;

  /// Directory for Vulkan pipeline cache (applies on first Vulkan load in process).
  final String? pipelineCacheDir;

  /// Requests low Vulkan GPU queue priority (applies on first Vulkan load in process).
  final bool lowPriority;
}

/// Timing breakdown for a transcription run (`roar_timings`).
final class RoarTimings {
  /// Creates a [RoarTimings].
  const RoarTimings({
    required this.melMs,
    required this.encodeMs,
    required this.decodeMs,
    required this.totalMs,
  });

  /// Mel spectrogram computation time in milliseconds.
  final double melMs;

  /// Encoder time in milliseconds.
  final double encodeMs;

  /// Decoder time in milliseconds.
  final double decodeMs;

  /// Total transcription time in milliseconds.
  final double totalMs;

  @override
  String toString() =>
      'RoarTimings(melMs: $melMs, encodeMs: $encodeMs, '
      'decodeMs: $decodeMs, totalMs: $totalMs)';
}

/// Output of a completed transcription.
///
/// [toString] intentionally omits [text] to prevent spoken words from leaking
/// into logs or diagnostic output.
final class Transcript {
  /// Creates a [Transcript].
  const Transcript({
    required this.text,
    required this.language,
    required this.detail,
    required this.timings,
  });

  /// Transcribed text.
  final String text;

  /// Language detected by the model, or the explicit language passed when the
  /// model used it, or `null` when neither.
  final String? language;

  /// Engine status detail string.
  final String? detail;

  /// Performance timings in milliseconds.
  final RoarTimings timings;

  @override
  String toString() =>
      'Transcript(language: $language, detail: $detail, timings: $timings)';
}

/// Cancellation handle for an async [RoarEngine] transcription job.
///
/// Calling [cancel] cancels any queued or in-flight transcription associated
/// with this token. If a job is already running in native code on the worker
/// isolate, the calling isolate invokes `roar_cancel` directly on the shared
/// native canceller.
final class RoarCancelToken {
  bool _cancelled = false;
  final List<void Function()> _listeners = [];

  /// Whether [cancel] has been called.
  bool get isCancelled => _cancelled;

  /// Signals cancellation to any attached transcription jobs.
  ///
  /// Safe to call multiple times.
  void cancel() {
    if (_cancelled) {
      return;
    }
    _cancelled = true;
    final callbacks = List<void Function()>.of(_listeners);
    _listeners.clear();
    for (final callback in callbacks) {
      callback();
    }
  }

  /// Registers a cancellation listener (internal).
  void addListener(void Function() listener) {
    if (_cancelled) {
      listener();
      return;
    }
    _listeners.add(listener);
  }

  /// Removes a previously registered cancellation listener (internal).
  void removeListener(void Function() listener) {
    _listeners.remove(listener);
  }
}
