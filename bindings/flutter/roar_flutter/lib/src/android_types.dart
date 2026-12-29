import 'package:flutter/services.dart';
import 'package:meta/meta.dart';

import 'channel_contract.dart';

/// Machine-readable error codes returned by the Android Roar engine.
enum RoarVoiceErrorCode {
  /// Microphone permission was denied or unavailable.
  permission(RoarChannelContract.errorPermission),

  /// The requested speech model is not downloaded or unknown.
  noModel(RoarChannelContract.errorNoModel),

  /// The microphone could not be opened or is busy.
  mic(RoarChannelContract.errorMic),

  /// No speech was detected in the recording.
  silent(RoarChannelContract.errorSilent),

  /// The system muted the microphone (one full second of exact zeros).
  muted(RoarChannelContract.errorMuted),

  /// Not enough memory to load or run the speech model.
  memory(RoarChannelContract.errorMemory),

  /// The speech model file failed to load.
  load(RoarChannelContract.errorLoad),

  /// General transcription failure.
  failed(RoarChannelContract.errorFailed),

  /// Audio file could not be read or parsed.
  file(RoarChannelContract.errorFile),

  /// The Android plugin or engine context is not available on this platform.
  noContext(RoarChannelContract.errorNoContext),

  /// Custom model configuration or GGUF file is invalid.
  badModel(RoarChannelContract.errorBadModel),

  /// A custom model with the same ID is already registered.
  duplicateModel(RoarChannelContract.errorDuplicateModel),

  /// Download or mirror URL is not a valid default-port HTTPS address.
  badUrl(RoarChannelContract.errorBadUrl);

  const RoarVoiceErrorCode(this.wireName);

  /// String code emitted by Android's `RoarException.code`.
  final String wireName;

  /// Parses a native error [code], or returns `null` if unknown.
  static RoarVoiceErrorCode? tryParse(String? code) {
    if (code == null) return null;
    for (final value in values) {
      if (value.wireName == code) return value;
    }
    return null;
  }
}

/// Default user-facing error messages matching Roar's `src/errors.ts`.
const Map<RoarVoiceErrorCode, String>
roarVoiceErrorLines = <RoarVoiceErrorCode, String>{
  RoarVoiceErrorCode.permission: 'Microphone permission is required.',
  RoarVoiceErrorCode.noModel: "The speech model isn't on this phone yet.",
  RoarVoiceErrorCode.mic: 'The microphone is unavailable. Try again.',
  RoarVoiceErrorCode.silent: 'Nothing heard.',
  RoarVoiceErrorCode.muted: 'The phone muted the microphone.',
  RoarVoiceErrorCode.memory:
      'Not enough memory for the speech model. Close other apps and try again.',
  RoarVoiceErrorCode.load:
      "The speech model couldn't load. Delete it in Settings and download it again.",
  RoarVoiceErrorCode.failed: 'Transcription failed. Try again.',
  RoarVoiceErrorCode.file: 'Transcription failed. Try again.',
  RoarVoiceErrorCode.noContext: "Voice input isn't ready yet. Try again.",
  RoarVoiceErrorCode.badModel:
      'The speech model file or configuration is invalid.',
  RoarVoiceErrorCode.duplicateModel:
      'A speech model with that ID is already registered.',
  RoarVoiceErrorCode.badUrl:
      'The model download URL must be a valid HTTPS address.',
};

/// Structured error from the Android Roar engine or dictation controller.
@immutable
final class RoarVoiceError implements Exception {
  /// Creates a [RoarVoiceError] with [code] and user-facing [message].
  const RoarVoiceError(this.code, this.message);

  /// Stable error code.
  final RoarVoiceErrorCode code;

  /// User-facing error message (never contains transcript text).
  final String message;

  static final RegExp _whitespace = RegExp(r'\s+');
  static final RegExp _wrappedWhy = RegExp(r'Transcription failed \((.+)\)');

  /// Maps any thrown platform or Dart error into a typed [RoarVoiceError],
  /// matching `toVoiceError` in Roar's `src/errors.ts`.
  factory RoarVoiceError.fromError(
    Object error, {
    Map<RoarVoiceErrorCode, String>? errorLines,
  }) {
    if (error is RoarVoiceError) {
      final override = errorLines?[error.code];
      if (override != null && override.isNotEmpty) {
        return RoarVoiceError(error.code, override);
      }
      return error;
    }

    if (error is MissingPluginException) {
      final line =
          errorLines?[RoarVoiceErrorCode.noContext] ??
          roarVoiceErrorLines[RoarVoiceErrorCode.noContext]!;
      return RoarVoiceError(RoarVoiceErrorCode.noContext, line);
    }

    String? rawCode;
    String ownMessage = '';
    if (error is PlatformException) {
      rawCode = error.code;
      ownMessage = (error.message ?? '').replaceAll(_whitespace, ' ').trim();
    } else {
      ownMessage = error.toString().replaceAll(_whitespace, ' ').trim();
    }

    final parsed = RoarVoiceErrorCode.tryParse(rawCode);
    final message = ownMessage;
    if (parsed == null) {
      final tail = _tail160(message);
      return RoarVoiceError(
        RoarVoiceErrorCode.failed,
        'Transcription failed (${rawCode ?? 'no code'}: '
        '${tail.isEmpty ? 'no message' : tail}). Try again.',
      );
    }

    final customLine = errorLines?[parsed];
    final defaultLine = roarVoiceErrorLines[parsed]!;

    if (parsed == RoarVoiceErrorCode.badModel ||
        parsed == RoarVoiceErrorCode.duplicateModel ||
        parsed == RoarVoiceErrorCode.badUrl) {
      if (customLine != null && customLine.isNotEmpty) {
        return RoarVoiceError(parsed, customLine);
      }
      return RoarVoiceError(
        parsed,
        ownMessage.isNotEmpty ? ownMessage : defaultLine,
      );
    }

    if (parsed != RoarVoiceErrorCode.failed &&
        parsed != RoarVoiceErrorCode.file) {
      return RoarVoiceError(
        parsed,
        (customLine != null && customLine.isNotEmpty)
            ? customLine
            : defaultLine,
      );
    }

    if (customLine != null && customLine.isNotEmpty) {
      return RoarVoiceError(parsed, customLine);
    }
    final match = _wrappedWhy.firstMatch(message);
    final why = match?.group(1) ?? _tail160(message);
    return RoarVoiceError(
      parsed,
      why.isNotEmpty ? 'Transcription failed ($why). Try again.' : defaultLine,
    );
  }

  static String _tail160(String value) {
    if (value.length <= 160) return value;
    return value.substring(value.length - 160);
  }

  @override
  bool operator ==(Object other) =>
      other is RoarVoiceError && other.code == code && other.message == message;

  @override
  int get hashCode => Object.hash(code, message);

  @override
  String toString() => 'RoarVoiceError(${code.wireName}: $message)';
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

/// Completed transcription result from the Android Roar engine.
///
/// For privacy, [toString] intentionally omits [text].
@immutable
final class RoarHeard {
  /// Creates a [RoarHeard].
  const RoarHeard({
    required this.text,
    required this.model,
    required this.audioMs,
    required this.ms,
    required this.waitMs,
    required this.fellBack,
    required this.processor,
    this.loadMs = 0,
    String? route,
    this.fallbackReason,
  }) : route = route ?? processor;

  /// Transcribed text (never log this field).
  final String text;

  /// Model ID that produced the transcript.
  final String model;

  /// Speech duration in milliseconds.
  final int audioMs;

  /// Transcription time after stop (or after load for file transcription), in ms.
  final int ms;

  /// Milliseconds spent waiting for the model to load before transcribing.
  final int waitMs;

  /// True when an NPU route was tried first and execution fell back to GPU or CPU.
  final bool fellBack;

  /// Processor that ran the model (`"NPU"`, `"GPU"`, or `"CPU"`).
  final String processor;

  /// Duration in milliseconds of the engine's most recent model load.
  final int loadMs;

  /// Detailed route (e.g. `"NPU+Vulkan"`, `"GPU+Vulkan"`, `"CPU"`).
  final String route;

  /// Fallback reason (`"load"`, `"transcribe"`), or `null`.
  final String? fallbackReason;

  /// Decodes a MethodChannel map into a [RoarHeard].
  factory RoarHeard.fromMap(Map<Object?, Object?> map) {
    final processor = map['processor'] as String? ?? 'CPU';
    return RoarHeard(
      text: map['text'] as String? ?? '',
      model: map['model'] as String? ?? '',
      audioMs: (map['audioMs'] as num?)?.toInt() ?? 0,
      ms: (map['ms'] as num?)?.toInt() ?? 0,
      waitMs: (map['waitMs'] as num?)?.toInt() ?? 0,
      fellBack: map['fellBack'] as bool? ?? false,
      processor: processor,
      loadMs: (map['loadMs'] as num?)?.toInt() ?? 0,
      route: map['route'] as String? ?? processor,
      fallbackReason: map['fallbackReason'] as String?,
    );
  }

  /// Encodes this result to a channel-compatible map.
  Map<String, Object?> toMap() => <String, Object?>{
    'text': text,
    'model': model,
    'audioMs': audioMs,
    'ms': ms,
    'waitMs': waitMs,
    'fellBack': fellBack,
    'processor': processor,
    'loadMs': loadMs,
    'route': route,
    'fallbackReason': fallbackReason,
  };

  @override
  bool operator ==(Object other) =>
      other is RoarHeard &&
      other.text == text &&
      other.model == model &&
      other.audioMs == audioMs &&
      other.ms == ms &&
      other.waitMs == waitMs &&
      other.fellBack == fellBack &&
      other.processor == processor &&
      other.loadMs == loadMs &&
      other.route == route &&
      other.fallbackReason == fallbackReason;

  @override
  int get hashCode => Object.hash(
    text,
    model,
    audioMs,
    ms,
    waitMs,
    fellBack,
    processor,
    loadMs,
    route,
    fallbackReason,
  );

  @override
  String toString() =>
      'RoarHeard(model: $model, audioMs: $audioMs, ms: $ms, waitMs: $waitMs, '
      'loadMs: $loadMs, processor: $processor, route: $route, '
      'fellBack: $fellBack, fallbackReason: $fallbackReason)';
}

/// Outcome of an explicit model preload (`RoarAndroid.load`).
@immutable
final class RoarLoadResult {
  /// Creates a [RoarLoadResult].
  const RoarLoadResult({
    required this.model,
    required this.loadMs,
    required this.warmUpMs,
    required this.alreadyLoaded,
    required this.processor,
    required this.route,
    required this.fellBack,
    this.fallbackReason,
  });

  /// Requested model ID.
  final String model;

  /// Model load duration in milliseconds.
  final int loadMs;

  /// Warm-up duration in milliseconds (`0` if skipped).
  final int warmUpMs;

  /// True when the model was already loaded on a reusable route.
  final bool alreadyLoaded;

  /// Processor holding the loaded model (`"NPU"`, `"GPU"`, or `"CPU"`).
  final String processor;

  /// Detailed route holding the loaded model.
  final String route;

  /// True when an NPU route was first and the loaded model landed on GPU or CPU.
  final bool fellBack;

  /// Fallback reason (`"load"`, `"transcribe"`), or `null`.
  final String? fallbackReason;

  /// Decodes a MethodChannel map into a [RoarLoadResult].
  factory RoarLoadResult.fromMap(Map<Object?, Object?> map) {
    final processor = map['processor'] as String? ?? 'CPU';
    return RoarLoadResult(
      model: map['model'] as String? ?? '',
      loadMs: (map['loadMs'] as num?)?.toInt() ?? 0,
      warmUpMs: (map['warmUpMs'] as num?)?.toInt() ?? 0,
      alreadyLoaded: map['alreadyLoaded'] as bool? ?? false,
      processor: processor,
      route: map['route'] as String? ?? processor,
      fellBack: map['fellBack'] as bool? ?? false,
      fallbackReason: map['fallbackReason'] as String?,
    );
  }

  /// Encodes this result to a channel-compatible map.
  Map<String, Object?> toMap() => <String, Object?>{
    'model': model,
    'loadMs': loadMs,
    'warmUpMs': warmUpMs,
    'alreadyLoaded': alreadyLoaded,
    'processor': processor,
    'route': route,
    'fellBack': fellBack,
    'fallbackReason': fallbackReason,
  };

  @override
  bool operator ==(Object other) =>
      other is RoarLoadResult &&
      other.model == model &&
      other.loadMs == loadMs &&
      other.warmUpMs == warmUpMs &&
      other.alreadyLoaded == alreadyLoaded &&
      other.processor == processor &&
      other.route == route &&
      other.fellBack == fellBack &&
      other.fallbackReason == fallbackReason;

  @override
  int get hashCode => Object.hash(
    model,
    loadMs,
    warmUpMs,
    alreadyLoaded,
    processor,
    route,
    fellBack,
    fallbackReason,
  );

  @override
  String toString() =>
      'RoarLoadResult(model: $model, loadMs: $loadMs, warmUpMs: $warmUpMs, '
      'alreadyLoaded: $alreadyLoaded, processor: $processor, route: $route, '
      'fellBack: $fellBack, fallbackReason: $fallbackReason)';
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

/// Live `{committed, partial}` transcript update emitted while speaking when
/// `live: true`.
///
/// [committed] only ever grows during a dictation. [partial] is a guess that
/// may change, shrink, or become empty, and brings its own leading space when
/// one belongs between the two. [text] is `committed + partial`, joined as-is.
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

  /// Deprecated alias for [vulkan]; OpenCL was removed from Roar, so this runs on Vulkan.
  opencl('opencl'),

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
  ///
  /// Roar never deletes local `path` files when unregistering or deleting.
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

  /// Whether strict silence gating is enabled (defaults to `true` for Cohere, `false` for Whisper).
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
