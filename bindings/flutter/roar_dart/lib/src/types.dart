import 'dart:typed_data';

import 'model_store.dart';

/// Expected Roar C ABI revision (`ROAR_ABI_VERSION`).
const int roarAbiVersion = 1;

/// Expected audio sample rate in Hz (`ROAR_SAMPLE_RATE`).
const int roarSampleRate = 16000;

/// Shortest buffer passed to a model in samples (1.1 s, `ROAR_MIN_PIECE_SAMPLES`).
const int roarMinPieceSamples = 17600;

/// Longest single piece in samples (30 s, `ROAR_MAX_PIECE_SAMPLES`).
const int roarMaxPieceSamples = 480000;

/// Sentinel job ID targeting the active job when passed to `roar_cancel`.
const int currentJob = 0;

/// Error classification matching the shared engine contract (`roar_status`).
enum ErrorKind {
  /// Wrong argument, wrong thread, or closed (`ROAR_ERR_INVALID_USE = 1`).
  invalidUse(1),

  /// Not enough memory (`ROAR_ERR_OUT_OF_MEMORY = 2`).
  outOfMemory(2),

  /// File missing, damaged, or unsupported (`ROAR_ERR_MODEL_INVALID = 3`).
  modelInvalid(3),

  /// No usable route works (`ROAR_ERR_HARDWARE_FAILED = 4`).
  hardwareFailed(4),

  /// Another program holds the NPU and no other route may be used (`ROAR_ERR_NPU_BUSY = 5`).
  npuBusy(5),

  /// This engine object is already doing a job (`ROAR_ERR_ENGINE_BUSY = 6`).
  engineBusy(6),

  /// `cancel()` or `close()` ended it (`ROAR_ERR_CANCELLED = 7`).
  cancelled(7),

  /// Hardware stopped answering (`ROAR_ERR_TIMEOUT = 8`).
  timeout(8),

  /// Nothing usable in the input (`ROAR_ERR_INPUT = 9`).
  input(9),

  /// Input does not fit the model (`ROAR_ERR_INPUT_TOO_LONG = 10`).
  inputTooLong(10),

  /// Missing permission (`ROAR_ERR_PERMISSION = 11`).
  permission(11),

  /// Anything else (`ROAR_ERR_INTERNAL = 12`).
  internal(12);

  const ErrorKind(this.code);

  /// Underlying C `roar_status` integer.
  final int code;

  /// Whether the same call can succeed later without changes by the app.
  bool get retryable => this == npuBusy || this == engineBusy;

  /// Converts a non-OK C `roar_status` integer into an [ErrorKind].
  static ErrorKind fromCode(int code) {
    for (final value in values) {
      if (value.code == code) {
        return value;
      }
    }
    return ErrorKind.internal;
  }
}

/// Compute route selector (`roar_route`).
enum Route {
  /// Automatic route selection (`ROAR_ROUTE_AUTO = 0`).
  auto(0),

  /// Qualcomm Hexagon NPU (`ROAR_ROUTE_NPU = 1`).
  npu(1),

  /// GPU via Vulkan (`ROAR_ROUTE_GPU = 2`).
  gpu(2),

  /// CPU execution (`ROAR_ROUTE_CPU = 3`).
  cpu(3);

  const Route(this.code);

  /// Underlying C enum value.
  final int code;

  /// Converts a C `roar_route` integer into a [Route].
  static Route fromCode(int code) {
    for (final value in values) {
      if (value.code == code) {
        return value;
      }
    }
    return Route.cpu;
  }
}

/// Severity of lines emitted by Roar's log callback (`roar_log_level`).
enum RoarLogLevel {
  /// Informational status or timing line (`ROAR_LOG_INFO = 0`).
  info(0),

  /// Warning line (`ROAR_LOG_WARN = 1`).
  warn(1);

  const RoarLogLevel(this.code);

  /// Underlying C enum value.
  final int code;

  /// Converts a C `roar_log_level` integer into a [RoarLogLevel].
  static RoarLogLevel fromCode(int code) {
    return code == warn.code ? warn : info;
  }
}

/// Hardware lifecycle event type (`roar_hardware_event_type`).
enum HardwareEventType {
  yielded(0),
  resumed(1),
  waiting(2),
  fellBack(3),
  returned(4),
  npuDropped(5);

  const HardwareEventType(this.code);

  final int code;

  static HardwareEventType? fromCode(int code) {
    for (final value in values) {
      if (value.code == code) {
        return value;
      }
    }
    return null;
  }
}

/// Hardware event or fallback reason (`roar_hardware_reason`).
enum HardwareReason {
  none(0),
  npuBusy(1),
  npuFailed(2),
  notSupported(3),
  appRequest(4);

  const HardwareReason(this.code);

  final int code;

  static HardwareReason fromCode(int code) {
    for (final value in values) {
      if (value.code == code) {
        return value;
      }
    }
    return HardwareReason.none;
  }
}

/// Hardware event delivered by [HardwareListener].
final class HardwareEvent {
  const HardwareEvent({
    required this.type,
    required this.route,
    required this.reason,
    required this.job,
    required this.waitedMs,
  });

  final HardwareEventType type;
  final Route route;
  final HardwareReason? reason;
  final int job;
  final double waitedMs;
}

typedef HardwareListener = void Function(HardwareEvent event);
typedef TranscribeListener = bool Function(String committed, String partial);
typedef RoarLogCallback = void Function(RoarLogLevel level, String line);

/// Reason a live chunker emitted a piece (`roar_cut_reason`).
enum RoarCutReason {
  pause(0),
  edge(1),
  stop(2);

  const RoarCutReason(this.code);

  final int code;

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
  silent(0),
  single(1),
  streamed(2);

  const RoarFinishKind(this.code);

  final int code;

  static RoarFinishKind fromCode(int code) {
    for (final value in values) {
      if (value.code == code) {
        return value;
      }
    }
    throw ArgumentError.value(code, 'code', 'Unknown roar_finish_kind');
  }
}

/// Exception thrown when a Roar C API call returns a non-OK status.
class RoarException implements Exception {
  /// Creates a [RoarException] with a [kind] and optional [detail].
  RoarException(this.kind, [this.detail = ''])
    : retryable = kind.retryable;

  final ErrorKind kind;
  final bool retryable;
  final String detail;

  @override
  String toString() =>
      detail.isNotEmpty
          ? 'RoarException(${kind.name}: $detail)'
          : 'RoarException(${kind.name})';
}

/// Exception thrown when a transcription job is cancelled.
class RoarCancelledException extends RoarException {
  RoarCancelledException([String detail = 'cancelled'])
    : super(ErrorKind.cancelled, detail);

  @override
  String toString() =>
      detail.isNotEmpty
          ? 'RoarCancelledException($detail)'
          : 'RoarCancelledException';
}

/// Exception thrown when live capture sees a full second of exact zeros from start.
class RoarMutedException extends RoarException {
  RoarMutedException([String detail = 'microphone muted'])
    : super(ErrorKind.input, detail);

  @override
  String toString() =>
      detail.isNotEmpty ? 'RoarMutedException($detail)' : 'RoarMutedException';
}

/// Exception thrown when a dictation session finishes without detecting speech.
class RoarSilentException extends RoarException {
  RoarSilentException([String detail = 'nothing was heard'])
    : super(ErrorKind.input, detail);

  @override
  String toString() =>
      detail.isNotEmpty
          ? 'RoarSilentException($detail)'
          : 'RoarSilentException';
}

/// Metadata for a catalog or loaded model (`roar_model_info`).
final class RoarModelInfo {
  const RoarModelInfo({
    required this.id,
    required this.name,
    required this.family,
    required this.license,
    required this.memoryBytes,
    required this.fileName,
    required this.size,
    required this.sha256,
    required this.url,
    required this.gpu,
    required this.hints,
    required this.strict,
    required this.npu,
  });

  final String id;
  final String name;
  final String family;
  final String license;
  final int memoryBytes;
  final String fileName;
  final int size;
  final String sha256;
  final String url;
  final bool gpu;
  final bool hints;
  final bool strict;
  final bool npu;

  @override
  String toString() =>
      'RoarModelInfo(id: $id, name: $name, family: $family, size: $size)';
}

/// One indexed audio span cut by a live chunker or offline splitter (`roar_piece`).
final class RoarPiece {
  const RoarPiece({
    required this.index,
    required this.start,
    required this.end,
    required this.hasOverlap,
    required this.reason,
  });

  final int index;
  final int start;
  final int end;
  final bool hasOverlap;
  final RoarCutReason reason;

  @override
  String toString() =>
      'RoarPiece(index: $index, start: $start, end: $end, '
      'hasOverlap: $hasOverlap, reason: ${reason.name})';
}

/// Optional parameters for creating a [RoarChunker] (`roar_chunker_params`).
final class RoarChunkerParams {
  const RoarChunkerParams({
    this.rate,
    this.minMs,
    this.maxMs,
    this.pauseMs,
    this.fallbackWindowMs,
    this.fallbackOverlapMs,
    this.voiceRms,
  });

  final int? rate;
  final int? minMs;
  final int? maxMs;
  final int? pauseMs;
  final int? fallbackWindowMs;
  final int? fallbackOverlapMs;
  final double? voiceRms;
}

/// Result of capturing one live microphone PCM block (`roar_block`).
final class RoarBlock {
  const RoarBlock({
    required this.rms,
    required this.level,
    required this.muted,
    required this.piece,
  });

  final double rms;
  final double level;
  final bool muted;
  final RoarPiece? piece;

  bool get hasPiece => piece != null;
}

/// Summary returned when finishing a live chunker (`roar_finish`).
final class RoarFinish {
  const RoarFinish({
    required this.kind,
    required this.start,
    required this.end,
    required this.tail,
    required this.audioMs,
  });

  final RoarFinishKind kind;
  final int start;
  final int end;
  final RoarPiece? tail;
  final int audioMs;

  bool get hasTail => tail != null;
}

/// Inclusive-start, exclusive-end sample span.
final class RoarSpan {
  const RoarSpan({required this.start, required this.end});

  final int start;
  final int end;

  @override
  String toString() => 'RoarSpan(start: $start, end: $end)';
}

/// One piece produced by offline splitting (`roar_split`).
final class RoarSplitPiece {
  const RoarSplitPiece({required this.piece, required this.audio});

  final RoarPiece piece;
  final Float32List audio;
}

/// Options for loading a [RoarEngine] (`roar_options`).
final class RoarOptions {
  const RoarOptions({
    required this.modelPath,
    this.route = Route.auto,
    this.threads = 0,
    this.lowPriority = true,
    this.npuWaitMs = 250,
    this.dspLibDir,
    this.pipelineCacheDir,
    this.strict,
    this.disableVulkan = false,
    this.skipRoutes = const <Route>{},
  });

  factory RoarOptions.forModel(
    StoredModel model, {
    Route route = Route.auto,
    int threads = 0,
    bool lowPriority = true,
    int npuWaitMs = 250,
    String? dspLibDir,
    String? pipelineCacheDir,
    bool disableVulkan = false,
    Set<Route> skipRoutes = const <Route>{},
  }) => RoarOptions(
    modelPath: model.path,
    route: route,
    threads: threads,
    lowPriority: lowPriority,
    npuWaitMs: npuWaitMs,
    dspLibDir: dspLibDir,
    pipelineCacheDir: pipelineCacheDir,
    strict: model.strict,
    disableVulkan: disableVulkan,
    skipRoutes: skipRoutes,
  );

  final String modelPath;
  final Route route;
  final int threads;
  final bool lowPriority;
  final int npuWaitMs;
  final String? dspLibDir;
  final String? pipelineCacheDir;
  final bool? strict;
  final bool disableVulkan;
  final Set<Route> skipRoutes;
}

/// Timing breakdown in milliseconds.
final class RoarTimings {
  const RoarTimings({
    required this.melMs,
    required this.encodeMs,
    required this.decodeMs,
    required this.totalMs,
  });

  final double melMs;
  final double encodeMs;
  final double decodeMs;
  final double totalMs;

  @override
  String toString() =>
      'RoarTimings(melMs: $melMs, encodeMs: $encodeMs, '
      'decodeMs: $decodeMs, totalMs: $totalMs)';
}

/// Output of a completed transcription (`roar_result`).
///
/// [toString] omits [text] to avoid leaking spoken words into logs.
final class TranscribeResult {
  const TranscribeResult({
    required this.job,
    required this.route,
    required this.fellBack,
    required this.fallbackReason,
    required this.hardwareWaitMs,
    required this.firstOutputMs,
    required this.totalMs,
    required this.stopped,
    required this.text,
    required this.language,
    required this.routeDetail,
    required this.audioMs,
    required this.melMs,
    required this.encodeMs,
    required this.decodeMs,
    this.swapMs = 0.0,
  });

  final int job;
  final Route route;
  final bool fellBack;
  final HardwareReason? fallbackReason;
  final double hardwareWaitMs;
  final double firstOutputMs;
  final double totalMs;
  final bool stopped;
  final String text;
  final String? language;
  final String routeDetail;
  final int audioMs;
  final double melMs;
  final double encodeMs;
  final double decodeMs;
  final double swapMs;

  RoarTimings get timings => RoarTimings(
    melMs: melMs,
    encodeMs: encodeMs,
    decodeMs: decodeMs,
    totalMs: totalMs,
  );

  @override
  String toString() =>
      'TranscribeResult(job: $job, route: ${route.name}, '
      'routeDetail: $routeDetail, fellBack: $fellBack, stopped: $stopped, '
      'language: $language, textBytes: ${text.length}, totalMs: $totalMs)';
}

/// Cancellation handle for an async [RoarEngine] transcription job.
final class RoarCancelToken {
  bool _cancelled = false;
  final List<void Function()> _listeners = [];

  bool get isCancelled => _cancelled;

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

  void addListener(void Function() listener) {
    if (_cancelled) {
      listener();
      return;
    }
    _listeners.add(listener);
  }

  void removeListener(void Function() listener) {
    _listeners.remove(listener);
  }
}
