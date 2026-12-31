import 'package:flutter/services.dart';
import 'package:meta/meta.dart';

import 'channel_contract.dart';

/// Shared engine error kind (Draft 7 Section 3), matching `roar_status` `1..12`
/// and Kotlin `dev.azaeldrm.roar.ErrorKind` in exact declaration order.
enum ErrorKind {
  /// Wrong argument, wrong thread, or closed engine.
  invalidUse(RoarChannelContract.errorInvalidUse),

  /// Not enough memory.
  outOfMemory(RoarChannelContract.errorOutOfMemory),

  /// Model file missing, damaged, or unsupported.
  modelInvalid(RoarChannelContract.errorModelInvalid),

  /// No usable hardware route works.
  hardwareFailed(RoarChannelContract.errorHardwareFailed),

  /// Another program holds the NPU and no other route may be used.
  npuBusy(RoarChannelContract.errorNpuBusy),

  /// This engine object is already doing a job.
  engineBusy(RoarChannelContract.errorEngineBusy),

  /// `cancel()` or `close()` ended the job.
  cancelled(RoarChannelContract.errorCancelled),

  /// Hardware stopped answering.
  timeout(RoarChannelContract.errorTimeout),

  /// Nothing usable in the input.
  input(RoarChannelContract.errorInput),

  /// The input does not fit the model.
  inputTooLong(RoarChannelContract.errorInputTooLong),

  /// The app lacks a required permission, such as the microphone.
  permission(RoarChannelContract.errorPermission),

  /// Anything else.
  internal(RoarChannelContract.errorInternal);

  const ErrorKind(this.wireName);

  /// Camel-case wire code emitted by Android's `RoarFlutterPlugin`.
  final String wireName;

  /// Native `roar_status` integer (`1..12`).
  int get nativeStatus => index + 1;

  /// Whether retrying the same call later with no change can succeed.
  bool get defaultRetryable =>
      this == ErrorKind.npuBusy || this == ErrorKind.engineBusy;

  /// Parses a camel-case wire [code], or returns `null` if unknown.
  static ErrorKind? tryParse(String? code) {
    if (code == null) return null;
    for (final value in values) {
      if (value.wireName == code) return value;
    }
    return null;
  }

  /// Maps a native `roar_status` code (`1..12`) to its [ErrorKind].
  static ErrorKind fromNativeStatus(int code) {
    if (code >= 1 && code <= values.length) return values[code - 1];
    return ErrorKind.internal;
  }
}

/// Extra error codes thrown by Android `RoarModelStore` (kept separate from [ErrorKind]).
enum ModelStoreErrorCode {
  /// Custom model configuration or GGUF file is invalid.
  badModel(RoarChannelContract.errorBadModel),

  /// A custom model with the same ID is already registered.
  duplicateModel(RoarChannelContract.errorDuplicateModel),

  /// Download or mirror URL is not a valid default-port HTTPS address.
  badUrl(RoarChannelContract.errorBadUrl),

  /// The requested speech model is not downloaded or unknown.
  noModel(RoarChannelContract.errorNoModel);

  const ModelStoreErrorCode(this.wireName);

  /// Wire string emitted by Android's `ModelStoreException.code`.
  final String wireName;

  /// Parses a wire [code], or returns `null` if unknown.
  static ModelStoreErrorCode? tryParse(String? code) {
    if (code == null) return null;
    for (final value in values) {
      if (value.wireName == code) return value;
    }
    return null;
  }
}

/// Default user-facing error lines for Draft 7 [ErrorKind] values.
const Map<ErrorKind, String> roarErrorLines = <ErrorKind, String>{
  ErrorKind.invalidUse: "Voice input isn't ready yet. Try again.",
  ErrorKind.outOfMemory:
      'Not enough memory for the speech model. Close other apps and try again.',
  ErrorKind.modelInvalid:
      "The speech model couldn't load. Delete it in Settings and download it again.",
  ErrorKind.hardwareFailed: 'The speech engine hardware is unavailable. Try again.',
  ErrorKind.npuBusy: 'The NPU is busy with another task. Try again.',
  ErrorKind.engineBusy: 'Transcription is already in progress. Try again.',
  ErrorKind.cancelled: 'Transcription was cancelled.',
  ErrorKind.timeout: 'Transcription timed out. Try again.',
  ErrorKind.input: 'Nothing heard.',
  ErrorKind.inputTooLong: 'The audio clip is too long for this model.',
  ErrorKind.permission: 'Microphone permission is required.',
  ErrorKind.internal: 'Transcription failed. Try again.',
};

/// Default user-facing error lines for [ModelStoreErrorCode] values.
const Map<ModelStoreErrorCode, String> roarModelStoreErrorLines =
    <ModelStoreErrorCode, String>{
      ModelStoreErrorCode.badModel:
          'The speech model file or configuration is invalid.',
      ModelStoreErrorCode.duplicateModel:
          'A speech model with that ID is already registered.',
      ModelStoreErrorCode.badUrl:
          'The model download URL must be a valid HTTPS address.',
      ModelStoreErrorCode.noModel: "The speech model isn't on this phone yet.",
    };

/// Structured error from the Android Roar engine, model store, or dictation controller.
@immutable
final class RoarVoiceError implements Exception {
  /// Creates a [RoarVoiceError] for a core Draft 7 [ErrorKind].
  factory RoarVoiceError.core(
    ErrorKind kind,
    String message, {
    bool? retryable,
  }) => RoarVoiceError(
    kind.wireName,
    message,
    kind: kind,
    retryable: retryable ?? kind.defaultRetryable,
  );

  /// Creates a [RoarVoiceError] for a `RoarModelStore` error code.
  factory RoarVoiceError.modelStore(
    ModelStoreErrorCode storeCode,
    String message,
  ) => RoarVoiceError(
    storeCode.wireName,
    message,
    modelStoreCode: storeCode,
    retryable: false,
  );

  /// Creates a [RoarVoiceError].
  const RoarVoiceError(
    this.code,
    this.message, {
    this.kind,
    this.modelStoreCode,
    this.retryable = false,
  });

  /// Camel-case wire error code (`ErrorKind.wireName` or `ModelStoreErrorCode.wireName`).
  final String code;

  /// Draft 7 core [ErrorKind], or `null` for a `RoarModelStore` error.
  final ErrorKind? kind;

  /// `RoarModelStore` error code, or `null` for a core [ErrorKind] error.
  final ModelStoreErrorCode? modelStoreCode;

  /// Whether retrying the same call later without changes can succeed.
  final bool retryable;

  /// User-facing error message (never contains transcript text).
  final String message;

  static final RegExp _whitespace = RegExp(r'\s+');

  /// Maps any thrown platform or Dart error into a typed [RoarVoiceError].
  factory RoarVoiceError.fromError(
    Object error, {
    Map<String, String>? errorLines,
  }) {
    if (error is RoarVoiceError) {
      final override = errorLines?[error.code];
      if (override != null && override.isNotEmpty) {
        return RoarVoiceError(
          error.code,
          override,
          kind: error.kind,
          modelStoreCode: error.modelStoreCode,
          retryable: error.retryable,
        );
      }
      return error;
    }

    if (error is MissingPluginException) {
      final code = ErrorKind.invalidUse.wireName;
      final line = errorLines?[code] ?? roarErrorLines[ErrorKind.invalidUse]!;
      return RoarVoiceError.core(ErrorKind.invalidUse, line);
    }

    String? rawCode;
    String ownMessage = '';
    bool? retryableFromDetails;
    if (error is PlatformException) {
      rawCode = error.code;
      ownMessage = (error.message ?? '').replaceAll(_whitespace, ' ').trim();
      final details = error.details;
      if (details is Map && details['retryable'] is bool) {
        retryableFromDetails = details['retryable'] as bool;
      }
    } else {
      ownMessage = error.toString().replaceAll(_whitespace, ' ').trim();
    }

    final parsedKind = ErrorKind.tryParse(rawCode);
    if (parsedKind != null) {
      final override = errorLines?[parsedKind.wireName];
      final defaultLine = roarErrorLines[parsedKind]!;
      final message = (override != null && override.isNotEmpty)
          ? override
          : (parsedKind == ErrorKind.internal && ownMessage.isNotEmpty)
          ? 'Transcription failed (${_tail160(ownMessage)}). Try again.'
          : defaultLine;
      return RoarVoiceError.core(
        parsedKind,
        message,
        retryable: retryableFromDetails ?? parsedKind.defaultRetryable,
      );
    }

    final parsedStore = ModelStoreErrorCode.tryParse(rawCode);
    if (parsedStore != null) {
      final override = errorLines?[parsedStore.wireName];
      final defaultLine = roarModelStoreErrorLines[parsedStore]!;
      final message = (override != null && override.isNotEmpty)
          ? override
          : (ownMessage.isNotEmpty && parsedStore != ModelStoreErrorCode.noModel)
          ? ownMessage
          : defaultLine;
      return RoarVoiceError.modelStore(parsedStore, message);
    }

    final tail = _tail160(ownMessage);
    return RoarVoiceError.core(
      ErrorKind.internal,
      'Transcription failed (${rawCode ?? 'no code'}: '
      '${tail.isEmpty ? 'no message' : tail}). Try again.',
      retryable: retryableFromDetails ?? false,
    );
  }

  static String _tail160(String value) {
    if (value.length <= 160) return value;
    return value.substring(value.length - 160);
  }

  @override
  bool operator ==(Object other) =>
      other is RoarVoiceError &&
      other.code == code &&
      other.kind == kind &&
      other.modelStoreCode == modelStoreCode &&
      other.retryable == retryable &&
      other.message == message;

  @override
  int get hashCode =>
      Object.hash(code, kind, modelStoreCode, retryable, message);

  @override
  String toString() =>
      'RoarVoiceError($code, retryable: $retryable: $message)';
}

/// Hardware route preference or active route (Draft 7 Section 5a: `AUTO 0, NPU 1, GPU 2, CPU 3`).
enum Route {
  /// Automatically select the fastest supported route with fallback.
  auto('AUTO'),

  /// Hexagon NPU route.
  npu('NPU'),

  /// Vulkan GPU route.
  gpu('GPU'),

  /// CPU-only route.
  cpu('CPU');

  const Route(this.wireName);

  /// Uppercase wire name matching Kotlin `Route.name`.
  final String wireName;

  /// Parses [value] into a [Route] (case-insensitive; defaults to [Route.auto]).
  static Route fromWireName(String? value) {
    if (value == null) return Route.auto;
    final upper = value.trim().toUpperCase();
    for (final route in values) {
      if (route.wireName == upper) return route;
    }
    return Route.auto;
  }
}

/// Hardware state transition event type (Draft 7 Section 4 & 5a).
enum HardwareEventType {
  /// Hardware is free after `yieldHardware` (including late completion).
  yielded('yielded'),

  /// `resumeHardware` took effect.
  resumed('resumed'),

  /// The NPU is busy and the engine has started to wait.
  waiting('waiting'),

  /// This job continues on another route.
  fellBack('fellBack'),

  /// A job returned to the NPU after a fallback.
  returned('returned'),

  /// BROKEN: the NPU won't be used again until the model is reloaded.
  npuDropped('npuDropped');

  const HardwareEventType(this.wireName);

  /// Camel-case wire name emitted by Android's `RoarFlutterPlugin`.
  final String wireName;

  /// Parses [value] into a [HardwareEventType].
  static HardwareEventType fromWireName(String? value) {
    for (final type in values) {
      if (type.wireName == value) return type;
    }
    throw ArgumentError('Unknown HardwareEventType: $value');
  }
}

/// Reason for a hardware transition or fallback (Draft 7 Section 4 & 5a).
enum HardwareReason {
  /// Another program held the NPU.
  npuBusy('npuBusy'),

  /// NPU initialization or execution failed.
  npuFailed('npuFailed'),

  /// Device cannot support this route.
  notSupported('notSupported'),

  /// Requested by the app via `yieldHardware` / `resumeHardware`.
  appRequest('appRequest');

  const HardwareReason(this.wireName);

  /// Camel-case wire name emitted by Android's `RoarFlutterPlugin`.
  final String wireName;

  /// Parses [value] into a [HardwareReason], or `null` when absent.
  static HardwareReason? tryParse(String? value) {
    if (value == null) return null;
    for (final reason in values) {
      if (reason.wireName == value) return reason;
    }
    return null;
  }
}

/// Ordered hardware transition event emitted on `hardwareEvents`. Never contains speech or audio.
@immutable
final class HardwareEvent {
  /// Creates a [HardwareEvent].
  const HardwareEvent({
    required this.type,
    required this.route,
    required this.reason,
    required this.waitedMs,
    required this.job,
  });

  /// Event type.
  final HardwareEventType type;

  /// Affected route (see Draft 7 Section 4 table).
  final Route route;

  /// Transition reason, or `null` when none applies.
  final HardwareReason? reason;

  /// Time waited in milliseconds.
  final double waitedMs;

  /// Job counter (`0` when not tied to a job).
  final int job;

  /// Decodes an EventChannel map into a [HardwareEvent].
  factory HardwareEvent.fromMap(Map<Object?, Object?> map) => HardwareEvent(
    type: HardwareEventType.fromWireName(map['type'] as String?),
    route: Route.fromWireName(map['route'] as String?),
    reason: HardwareReason.tryParse(map['reason'] as String?),
    waitedMs: (map['waitedMs'] as num?)?.toDouble() ?? 0.0,
    job: (map['job'] as num?)?.toInt() ?? 0,
  );

  /// Encodes this event to a channel-compatible map.
  Map<String, Object?> toMap() => <String, Object?>{
    'type': type.wireName,
    'route': route.wireName,
    'reason': reason?.wireName,
    'waitedMs': waitedMs,
    'job': job,
  };

  @override
  bool operator ==(Object other) =>
      other is HardwareEvent &&
      other.type == type &&
      other.route == route &&
      other.reason == reason &&
      other.waitedMs == waitedMs &&
      other.job == job;

  @override
  int get hashCode => Object.hash(type, route, reason, waitedMs, job);

  @override
  String toString() =>
      'HardwareEvent(type: ${type.wireName}, route: ${route.wireName}, '
      'reason: ${reason?.wireName}, waitedMs: $waitedMs, job: $job)';
}

/// Metadata describing a loaded model (Draft 7 Section 1).
@immutable
final class ModelInfo {
  /// Creates a [ModelInfo].
  const ModelInfo({
    required this.id,
    required this.name,
    required this.family,
    required this.license,
    this.memoryBytes = 0,
    this.fileName = '',
    this.size = 0,
    this.sha256 = '',
    this.url = '',
    this.gpu = true,
    this.hints = true,
    this.strict = false,
    this.npu = true,
  });

  /// Catalog ID, or file stem for files outside the catalog.
  final String id;

  /// Human-readable model name.
  final String name;

  /// Model architecture family (`"whisper"`, `"cohere"`, `"parakeet"`).
  final String family;

  /// License string (empty for files outside the catalog).
  final String license;

  /// Approximate RAM used while loaded (`0` if unknown).
  final int memoryBytes;

  /// Model file name.
  final String fileName;

  /// Expected file size in bytes.
  final int size;

  /// Expected SHA-256 digest hex string.
  final String sha256;

  /// Download URL.
  final String url;

  /// Whether GPU acceleration is supported for this model.
  final bool gpu;

  /// Whether vocabulary hints are supported.
  final bool hints;

  /// Whether strict silence gating is enabled by default.
  final bool strict;

  /// Whether NPU acceleration is supported for this model.
  final bool npu;

  /// Decodes a MethodChannel map into a [ModelInfo].
  factory ModelInfo.fromMap(Map<Object?, Object?> map) => ModelInfo(
    id: map['id'] as String? ?? '',
    name: map['name'] as String? ?? '',
    family: map['family'] as String? ?? '',
    license: map['license'] as String? ?? '',
    memoryBytes: (map['memoryBytes'] as num?)?.toInt() ?? 0,
    fileName: map['fileName'] as String? ?? '',
    size: (map['size'] as num?)?.toInt() ?? 0,
    sha256: map['sha256'] as String? ?? '',
    url: map['url'] as String? ?? '',
    gpu: map['gpu'] as bool? ?? true,
    hints: map['hints'] as bool? ?? true,
    strict: map['strict'] as bool? ?? false,
    npu: map['npu'] as bool? ?? true,
  );

  /// Encodes this metadata to a channel-compatible map.
  Map<String, Object?> toMap() => <String, Object?>{
    'id': id,
    'name': name,
    'family': family,
    'license': license,
    'memoryBytes': memoryBytes,
    'fileName': fileName,
    'size': size,
    'sha256': sha256,
    'url': url,
    'gpu': gpu,
    'hints': hints,
    'strict': strict,
    'npu': npu,
  };

  @override
  bool operator ==(Object other) =>
      other is ModelInfo &&
      other.id == id &&
      other.name == name &&
      other.family == family &&
      other.license == license &&
      other.memoryBytes == memoryBytes &&
      other.fileName == fileName &&
      other.size == size &&
      other.sha256 == sha256 &&
      other.url == url &&
      other.gpu == gpu &&
      other.hints == hints &&
      other.strict == strict &&
      other.npu == npu;

  @override
  int get hashCode => Object.hash(
    id,
    name,
    family,
    license,
    memoryBytes,
    fileName,
    size,
    sha256,
    url,
    gpu,
    hints,
    strict,
    npu,
  );

  @override
  String toString() =>
      'ModelInfo(id: $id, family: $family, memoryBytes: $memoryBytes)';
}

/// Shared options passed to `load` (Draft 7 Section 1).
@immutable
final class RoarOptions {
  /// Creates [RoarOptions].
  const RoarOptions({
    this.route = Route.auto,
    this.threads = 0,
    this.lowPriority = true,
    this.npuWaitMs = 250,
    this.strict,
    this.skipRoutes = const <Route>{},
  });

  /// Preferred execution route.
  final Route route;

  /// Worker thread count (`0` lets the engine pick).
  final int threads;

  /// Best-effort lower GPU/compute priority so UI rendering stays smooth.
  final bool lowPriority;

  /// Maximum time in milliseconds to wait for a busy NPU (Roar default: `250`).
  final int npuWaitMs;

  /// Optional override for strict silence gating.
  final bool? strict;

  /// Routes to skip when [route] is [Route.auto] (ignored for fixed routes).
  final Set<Route> skipRoutes;

  /// Encodes these options to a channel-compatible map.
  Map<String, Object?> toMap() => <String, Object?>{
    'route': route.wireName,
    'threads': threads,
    'lowPriority': lowPriority,
    'npuWaitMs': npuWaitMs,
    if (strict != null) 'strict': strict,
    if (skipRoutes.isNotEmpty)
      'skipRoutes': skipRoutes.map((r) => r.wireName).toList(growable: false),
  };

  /// Decodes a map into [RoarOptions].
  factory RoarOptions.fromMap(Map<Object?, Object?> map) => RoarOptions(
    route: Route.fromWireName(map['route'] as String?),
    threads: (map['threads'] as num?)?.toInt() ?? 0,
    lowPriority: map['lowPriority'] as bool? ?? true,
    npuWaitMs: (map['npuWaitMs'] as num?)?.toInt() ?? 250,
    strict: map['strict'] as bool?,
    skipRoutes: _parseSkipRoutes(map['skipRoutes']),
  );

  static Set<Route> _parseSkipRoutes(Object? raw) {
    if (raw == null) return const <Route>{};
    if (raw is! List) {
      throw ArgumentError('options.skipRoutes must be a list of route names');
    }
    final out = <Route>{};
    for (final item in raw) {
      if (item is! String) {
        throw ArgumentError('options.skipRoutes entries must be strings');
      }
      final upper = item.trim().toUpperCase();
      Route? matched;
      for (final r in Route.values) {
        if (r.wireName == upper) {
          matched = r;
          break;
        }
      }
      if (matched == null) {
        throw ArgumentError('Unknown route in skipRoutes: $item');
      }
      out.add(matched);
    }
    return Set<Route>.unmodifiable(out);
  }

  static bool _sameRouteSet(Set<Route> a, Set<Route> b) {
    if (a.length != b.length) return false;
    for (final item in a) {
      if (!b.contains(item)) return false;
    }
    return true;
  }

  @override
  bool operator ==(Object other) =>
      other is RoarOptions &&
      other.route == route &&
      other.threads == threads &&
      other.lowPriority == lowPriority &&
      other.npuWaitMs == npuWaitMs &&
      other.strict == strict &&
      _sameRouteSet(other.skipRoutes, skipRoutes);

  @override
  int get hashCode => Object.hash(
    route,
    threads,
    lowPriority,
    npuWaitMs,
    strict,
    Object.hashAllUnordered(skipRoutes),
  );

  @override
  String toString() =>
      'RoarOptions(route: ${route.wireName}, threads: $threads, '
      'lowPriority: $lowPriority, npuWaitMs: $npuWaitMs, strict: $strict, '
      'skipRoutes: ${skipRoutes.map((r) => r.wireName).toList(growable: false)})';
}

/// Options passed to `transcribe` (Draft 7 Section 1).
@immutable
final class TranscribeOptions {
  /// Creates [TranscribeOptions].
  const TranscribeOptions({
    this.job,
    this.hints,
    this.language,
    this.strict,
  });

  /// Optional caller-supplied job ID (`< 2^53`). When `null`, native assigns `nextJob()`.
  final int? job;

  /// Optional comma-separated vocabulary hints (most important last).
  final String? hints;

  /// Optional ISO language code hint.
  final String? language;

  /// Optional override for strict silence gating.
  final bool? strict;

  /// Encodes these options to a channel-compatible map.
  Map<String, Object?> toMap() => <String, Object?>{
    if (job != null) 'job': job,
    if (hints != null) 'hints': hints,
    if (language != null) 'language': language,
    if (strict != null) 'strict': strict,
  };

  /// Decodes a map into [TranscribeOptions].
  factory TranscribeOptions.fromMap(Map<Object?, Object?> map) =>
      TranscribeOptions(
        job: (map['job'] as num?)?.toInt(),
        hints: map['hints'] as String?,
        language: map['language'] as String?,
        strict: map['strict'] as bool?,
      );
}

/// Outcome of a single transcription job (Draft 7 Section 1).
///
/// For privacy, [toString] intentionally omits [text].
@immutable
final class TranscribeResult {
  /// Creates a [TranscribeResult].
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
    this.routeDetail = '',
    this.language,
    this.audioMs = 0,
    this.melMs = 0.0,
    this.encodeMs = 0.0,
    this.decodeMs = 0.0,
    this.swapMs = 0.0,
  });

  /// Job counter assigned to this transcription.
  final int job;

  /// Route used for execution.
  final Route route;

  /// Whether the job fell back from a preferred route.
  final bool fellBack;

  /// Fallback reason, or `null` when [fellBack] is `false`.
  final HardwareReason? fallbackReason;

  /// Milliseconds spent waiting for hardware.
  final double hardwareWaitMs;

  /// Milliseconds until the first output callback (equals [totalMs] when emitted once).
  final double firstOutputMs;

  /// Total execution time in milliseconds.
  final double totalMs;

  /// True when stopped early by the listener returning `false`.
  final bool stopped;

  /// Transcribed text (never log this field).
  final String text;

  /// Finer route description (e.g. `"NPU+Vulkan"`, `"GPU+Vulkan"`, `"CPU"`).
  final String routeDetail;

  /// Detected or requested language code, or `null`.
  final String? language;

  /// Audio duration in milliseconds.
  final int audioMs;

  /// Mel spectrogram extraction time in milliseconds.
  final double melMs;

  /// Encoder runtime in milliseconds.
  final double encodeMs;

  /// Decoder runtime in milliseconds.
  final double decodeMs;

  /// Runtime backend swap overhead in milliseconds.
  final double swapMs;

  /// Decodes a MethodChannel map into a [TranscribeResult].
  factory TranscribeResult.fromMap(Map<Object?, Object?> map) {
    final route = Route.fromWireName(map['route'] as String?);
    return TranscribeResult(
      job: (map['job'] as num?)?.toInt() ?? 0,
      route: route,
      fellBack: map['fellBack'] as bool? ?? false,
      fallbackReason: HardwareReason.tryParse(map['fallbackReason'] as String?),
      hardwareWaitMs: (map['hardwareWaitMs'] as num?)?.toDouble() ?? 0.0,
      firstOutputMs: (map['firstOutputMs'] as num?)?.toDouble() ?? 0.0,
      totalMs: (map['totalMs'] as num?)?.toDouble() ?? 0.0,
      stopped: map['stopped'] as bool? ?? false,
      text: map['text'] as String? ?? '',
      routeDetail: map['routeDetail'] as String? ?? route.wireName,
      language: map['language'] as String?,
      audioMs: (map['audioMs'] as num?)?.toInt() ?? 0,
      melMs: (map['melMs'] as num?)?.toDouble() ?? 0.0,
      encodeMs: (map['encodeMs'] as num?)?.toDouble() ?? 0.0,
      decodeMs: (map['decodeMs'] as num?)?.toDouble() ?? 0.0,
      swapMs: (map['swapMs'] as num?)?.toDouble() ?? 0.0,
    );
  }

  /// Encodes this result to a channel-compatible map.
  Map<String, Object?> toMap() => <String, Object?>{
    'job': job,
    'route': route.wireName,
    'fellBack': fellBack,
    'fallbackReason': fallbackReason?.wireName,
    'hardwareWaitMs': hardwareWaitMs,
    'firstOutputMs': firstOutputMs,
    'totalMs': totalMs,
    'stopped': stopped,
    'text': text,
    'routeDetail': routeDetail,
    'language': language,
    'audioMs': audioMs,
    'melMs': melMs,
    'encodeMs': encodeMs,
    'decodeMs': decodeMs,
    'swapMs': swapMs,
  };

  @override
  bool operator ==(Object other) =>
      other is TranscribeResult &&
      other.job == job &&
      other.route == route &&
      other.fellBack == fellBack &&
      other.fallbackReason == fallbackReason &&
      other.hardwareWaitMs == hardwareWaitMs &&
      other.firstOutputMs == firstOutputMs &&
      other.totalMs == totalMs &&
      other.stopped == stopped &&
      other.text == text &&
      other.routeDetail == routeDetail &&
      other.language == language &&
      other.audioMs == audioMs &&
      other.melMs == melMs &&
      other.encodeMs == encodeMs &&
      other.decodeMs == decodeMs &&
      other.swapMs == swapMs;

  @override
  int get hashCode => Object.hash(
    job,
    route,
    fellBack,
    fallbackReason,
    hardwareWaitMs,
    firstOutputMs,
    totalMs,
    stopped,
    text,
    routeDetail,
    language,
    audioMs,
    melMs,
    encodeMs,
    decodeMs,
    swapMs,
  );

  @override
  String toString() =>
      'TranscribeResult(job: $job, route: ${route.wireName}, '
      'routeDetail: $routeDetail, fellBack: $fellBack, '
      'fallbackReason: ${fallbackReason?.wireName}, '
      'hardwareWaitMs: $hardwareWaitMs, firstOutputMs: $firstOutputMs, '
      'totalMs: $totalMs, swapMs: $swapMs, stopped: $stopped, audioMs: $audioMs, '
      'language: $language)';
}

/// Outcome of an Android `RECORD_AUDIO` permission request.
enum RoarMicrophonePermission {
  /// Microphone permission is granted.
  granted(RoarChannelContract.permissionGranted),

  /// Permission was denied, but the app can ask again.
  denied(RoarChannelContract.permissionDenied),

  /// Permission was permanently denied ("Don't ask again"); send the user to
  /// app settings.
  permanentlyDenied(RoarChannelContract.permissionPermanentlyDenied),

  /// No Android Activity was attached to display a permission prompt.
  noActivity(RoarChannelContract.permissionNoActivity);

  const RoarMicrophonePermission(this.wireName);

  /// Wire string sent by `RoarFlutterPlugin`.
  final String wireName;

  /// Parses [value] into a [RoarMicrophonePermission].
  static RoarMicrophonePermission fromWireName(String? value) {
    for (final status in values) {
      if (status.wireName == value) return status;
    }
    return RoarMicrophonePermission.denied;
  }
}

/// Download or readiness state of a model on Android.
enum RoarModelStatus {
  /// Not downloaded.
  absent('absent'),

  /// Partial download saved on disk.
  paused('paused'),

  /// Queued until an unmetered (Wi-Fi) network is available.
  waiting('waiting'),

  /// Download in progress.
  downloading('downloading'),

  /// Verified and ready for transcription.
  ready('ready'),

  /// Download failed (see [RoarModelState.problem]).
  failed('failed');

  const RoarModelStatus(this.wireName);

  /// Wire string from Android's `ModelState.status`.
  final String wireName;

  /// Parses [value] into a [RoarModelStatus].
  static RoarModelStatus fromWireName(String? value) {
    for (final status in values) {
      if (status.wireName == value) return status;
    }
    return RoarModelStatus.absent;
  }
}

/// Failure category when [RoarModelState.status] is [RoarModelStatus.failed].
enum RoarDownloadProblem {
  /// Network connection failure.
  connection('connection'),

  /// HTTP error, invalid redirect, or checksum mismatch.
  server('server'),

  /// Not enough free storage space.
  space('space');

  const RoarDownloadProblem(this.wireName);

  /// Wire string from Android's `ModelState.problem`.
  final String wireName;

  /// Parses [value], or returns `null`.
  static RoarDownloadProblem? tryParse(String? value) {
    if (value == null) return null;
    for (final problem in values) {
      if (problem.wireName == value) return problem;
    }
    return null;
  }
}

/// Download and readiness snapshot for a model on Android.
@immutable
final class RoarModelState {
  /// Creates a [RoarModelState].
  const RoarModelState({
    required this.model,
    required this.status,
    required this.percent,
    required this.problem,
    required this.bytes,
    required this.size,
  });

  /// Model ID (built-in catalog ID or registered custom model ID).
  final String model;

  /// Current status.
  final RoarModelStatus status;

  /// Download completion percentage (`0..100`).
  final int percent;

  /// Failure category when [status] is [RoarModelStatus.failed], else `null`.
  final RoarDownloadProblem? problem;

  /// Bytes currently stored on disk (installed file or partial download).
  final int bytes;

  /// Expected total model size in bytes (`0` if unknown for an unsized custom URL model).
  final int size;

  /// Whether the model is verified and ready to transcribe.
  bool get isReady => status == RoarModelStatus.ready;

  /// Decodes a MethodChannel / EventChannel map into a [RoarModelState].
  factory RoarModelState.fromMap(Map<Object?, Object?> map) {
    return RoarModelState(
      model: map['model'] as String? ?? '',
      status: RoarModelStatus.fromWireName(map['status'] as String?),
      percent: (map['percent'] as num?)?.toInt() ?? 0,
      problem: RoarDownloadProblem.tryParse(map['problem'] as String?),
      bytes: (map['bytes'] as num?)?.toInt() ?? 0,
      size: (map['size'] as num?)?.toInt() ?? 0,
    );
  }

  /// Encodes this snapshot to a channel-compatible map.
  Map<String, Object?> toMap() => <String, Object?>{
    'model': model,
    'status': status.wireName,
    'percent': percent,
    'problem': problem?.wireName,
    'bytes': bytes,
    'size': size,
  };

  @override
  bool operator ==(Object other) =>
      other is RoarModelState &&
      other.model == model &&
      other.status == status &&
      other.percent == percent &&
      other.problem == problem &&
      other.bytes == bytes &&
      other.size == size;

  @override
  int get hashCode => Object.hash(model, status, percent, problem, bytes, size);

  @override
  String toString() =>
      'RoarModelState(model: $model, status: ${status.wireName}, '
      'percent: $percent, bytes: $bytes, size: $size, '
      'problem: ${problem?.wireName})';
}

/// Live microphone level event emitted ~20 times per second during recording.
@immutable
final class RoarLevelEvent {
  /// Creates a [RoarLevelEvent].
  const RoarLevelEvent({required this.level, required this.ms});

  /// Normalized audio level (`0.0` at -60 dBFS to `1.0`).
  final double level;

  /// Elapsed recording duration in milliseconds.
  final int ms;

  /// Decodes an EventChannel map into a [RoarLevelEvent].
  factory RoarLevelEvent.fromMap(Map<Object?, Object?> map) {
    return RoarLevelEvent(
      level: (map['level'] as num?)?.toDouble() ?? 0.0,
      ms: (map['ms'] as num?)?.toInt() ?? 0,
    );
  }

  /// Encodes this event to a channel-compatible map.
  Map<String, Object?> toMap() => <String, Object?>{'level': level, 'ms': ms};

  @override
  bool operator ==(Object other) =>
      other is RoarLevelEvent && other.level == level && other.ms == ms;

  @override
  int get hashCode => Object.hash(level, ms);

  @override
  String toString() => 'RoarLevelEvent(level: $level, ms: $ms)';
}

/// Live `{committed, partial}` transcript update emitted while speaking when `live: true`.
///
/// For privacy, [toString] intentionally omits spoken text.
@immutable
final class RoarTranscriptEvent {
  /// Creates a [RoarTranscriptEvent].
  const RoarTranscriptEvent({required this.committed, required this.partial});

  /// Locked text emitted so far. Only grows during a dictation.
  final String committed;

  /// Tentative text for the active phrase (may change or shrink).
  final String partial;

  /// Full text so far: `committed + partial`, joined exactly as they are.
  String get text => committed + partial;

  /// Decodes an EventChannel map into a [RoarTranscriptEvent].
  factory RoarTranscriptEvent.fromMap(Map<Object?, Object?> map) {
    return RoarTranscriptEvent(
      committed: map['committed'] as String? ?? '',
      partial: map['partial'] as String? ?? '',
    );
  }

  /// Encodes this event to a channel-compatible map.
  Map<String, Object?> toMap() => <String, Object?>{
    'committed': committed,
    'partial': partial,
  };

  @override
  bool operator ==(Object other) =>
      other is RoarTranscriptEvent &&
      other.committed == committed &&
      other.partial == partial;

  @override
  int get hashCode => Object.hash(committed, partial);

  @override
  String toString() =>
      'RoarTranscriptEvent(committed: ${committed.length}, '
      'partial: ${partial.length})';
}

/// Model architecture family for an Android custom GGUF model.
enum RoarAndroidModelFamily {
  /// OpenAI Whisper GGUF architecture.
  whisper('whisper'),

  /// Cohere Transcribe 2 GGUF architecture.
  cohere('cohere'),

  /// NVIDIA Parakeet GGUF architecture.
  parakeet('parakeet');

  const RoarAndroidModelFamily(this.wireName);

  /// Wire string sent to Android's `CustomModel.family`.
  final String wireName;
}

/// Preferred non-NPU GPU backend for an Android custom model.
enum RoarAndroidGpuBackend {
  /// Vulkan GPU backend.
  vulkan('vulkan'),

  /// Disable GPU backends (CPU or NPU only).
  none('none');

  const RoarAndroidGpuBackend(this.wireName);

  /// Wire string sent to Android's `CustomModel.gpu`.
  final String wireName;
}

/// Specification for a custom GGUF speech model registered on Android.
@immutable
final class RoarAndroidCustomModel {
  /// Creates a custom model backed by a caller-owned local GGUF file.
  const RoarAndroidCustomModel.localPath({
    required this.id,
    required this.family,
    required String this.path,
    this.sha256,
    this.name,
    this.hints = true,
    bool? strict,
    this.npu = true,
    this.gpu = RoarAndroidGpuBackend.vulkan,
  }) : url = null,
       size = null,
       strict = strict ?? (family == RoarAndroidModelFamily.cohere);

  /// Creates a custom model downloaded and verified by Roar from an HTTPS URL.
  const RoarAndroidCustomModel.remoteUrl({
    required this.id,
    required this.family,
    required String this.url,
    required String this.sha256,
    this.size,
    this.name,
    this.hints = true,
    bool? strict,
    this.npu = true,
    this.gpu = RoarAndroidGpuBackend.vulkan,
  }) : path = null,
       strict = strict ?? (family == RoarAndroidModelFamily.cohere);

  /// Unique model ID (`[A-Za-z][A-Za-z0-9._-]{0,63}`), distinct from catalog IDs.
  final String id;

  /// Model architecture family.
  final RoarAndroidModelFamily family;

  /// Local GGUF path, or `null` for a remote URL model.
  final String? path;

  /// Default-port HTTPS URL without credentials, or `null` for a local path model.
  final String? url;

  /// Expected 64-character hex SHA-256 digest (required for URL models, optional for local files).
  final String? sha256;

  /// Optional expected file size in bytes (for URL models).
  final int? size;

  /// Display name (defaults to [id]).
  final String? name;

  /// Whether prompt or vocabulary hints are passed to this model.
  final bool hints;

  /// Whether strict silence gating is enabled (defaults to `true` for Cohere, `false` otherwise).
  final bool strict;

  /// Whether Hexagon NPU encoding may be used when supported.
  final bool npu;

  /// Preferred GPU backend when not running on NPU.
  final RoarAndroidGpuBackend gpu;

  /// Serializes this model specification for `registerModel`.
  Map<String, Object?> toMap() {
    final map = <String, Object?>{
      'id': id,
      'family': family.wireName,
      'hints': hints,
      'strict': strict,
      'npu': npu,
      'gpu': gpu.wireName,
    };
    if (path != null) map['path'] = path;
    if (url != null) map['url'] = url;
    if (sha256 != null) map['sha256'] = sha256;
    if (size != null) map['size'] = size;
    if (name != null) map['name'] = name;
    return map;
  }
}

/// Optional settings for starting or resuming a model download.
@immutable
final class RoarDownloadOptions {
  /// Creates [RoarDownloadOptions].
  const RoarDownloadOptions({this.mobileData = false, this.url, this.sha256});

  /// Allow downloading over metered mobile data for this transfer.
  final bool mobileData;

  /// Optional one-off HTTPS override URL (default port, no credentials).
  final String? url;

  /// Optional expected SHA-256 digest (must match the pinned/registered hash).
  final String? sha256;
}

/// Lifecycle state of [RoarDictationController].
enum RoarDictationStatus {
  /// Ready for a new dictation.
  idle,

  /// Checking model readiness, requesting permission, or opening the microphone.
  starting,

  /// Actively capturing audio from the microphone.
  recording,

  /// Recording stopped; waiting for the final transcript.
  transcribing,
}
