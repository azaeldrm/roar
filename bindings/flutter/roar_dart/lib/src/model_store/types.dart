part of '../model_store.dart';

/// Error categories reported by [ModelStoreException].
enum ModelStoreErrorKind {
  /// Network/TLS failure, timeout, stall, or truncated response body.
  connection,

  /// Unexpected HTTP status, invalid `Content-Range`, bad redirect, or policy
  /// refusal (such as redirecting to HTTP or a disallowed host).
  serverStatus,

  /// Not enough free disk space to store the model.
  insufficientSpace,

  /// File size or SHA-256 verification failed.
  checksum,

  /// Download was cancelled through a [RoarCancelToken].
  cancelled,

  /// Invalid model ID, URL, SHA-256, missing local file, or unsupported action.
  invalidArgument,
}

/// Typed exception thrown by [ModelStore] operations.
class ModelStoreException implements Exception {
  /// Creates a [ModelStoreException].
  const ModelStoreException(
    this.kind,
    this.message, {
    this.statusCode,
    this.cause,
  });

  /// Failure category.
  final ModelStoreErrorKind kind;

  /// Human-readable description (never contains spoken text).
  final String message;

  /// Optional HTTP status code associated with [ModelStoreErrorKind.serverStatus].
  final int? statusCode;

  /// Optional underlying cause.
  final Object? cause;

  @override
  String toString() {
    final code = statusCode != null ? ' (HTTP $statusCode)' : '';
    return 'ModelStoreException(${kind.name}$code: $message)';
  }
}

/// Download progress update reported by [ModelStore.ensure] and
/// [ModelStore.ensureModel].
final class ModelDownloadProgress {
  /// Creates a [ModelDownloadProgress].
  const ModelDownloadProgress({required this.bytes, required this.totalBytes});

  /// Bytes written to disk so far.
  final int bytes;

  /// Expected total size in bytes, or `0` when unknown.
  final int totalBytes;

  /// Progress ratio in `0.0..1.0`, or `null` when [totalBytes] is unknown.
  double? get fraction =>
      totalBytes > 0 ? (bytes / totalBytes).clamp(0.0, 1.0) : null;

  @override
  String toString() =>
      'ModelDownloadProgress(bytes: $bytes, totalBytes: $totalBytes)';
}

/// A verified model on disk paired with its catalog or custom flags.
///
/// Returned by [ModelStore.ensureModel] and accepted directly by
/// [RoarEngine.openModel], [RoarEngineOptions.forModel], [transcribeFile], and
/// [DictationSession] so `strict` and `hints` stay in sync with the model file.
final class StoredModel {
  /// Creates a [StoredModel].
  const StoredModel({
    required this.id,
    required this.file,
    required this.strict,
    required this.hints,
  });

  /// Catalog or registered custom model identifier.
  final String id;

  /// Verified model file on disk.
  final File file;

  /// Filesystem path of [file].
  String get path => file.path;

  /// Whether the model requires stricter speech detection.
  final bool strict;

  /// Whether the model accepts prompt/vocabulary hints.
  final bool hints;

  @override
  String toString() => 'StoredModel(id: $id, strict: $strict, hints: $hints)';
}

/// Specification for registering a custom GGUF model with [ModelStore.register].
///
/// Provide either [url] (HTTPS on default port, no credentials, with required
/// [sha256] and optional [size]) or [path] (caller-owned local file with
/// optional [sha256]), never both.
final class RoarCustomModel {
  /// Creates a [RoarCustomModel] specification.
  const RoarCustomModel({
    required this.id,
    this.url,
    this.path,
    this.sha256,
    this.size,
    this.name,
    this.strict = false,
    this.hints = true,
  });

  /// Unique model ID matching `^[A-Za-z][A-Za-z0-9._-]{0,63}$`.
  final String id;

  /// HTTPS download URL (mutually exclusive with [path]).
  final String? url;

  /// Caller-owned local file path (mutually exclusive with [url]).
  final String? path;

  /// Expected 64-character hex SHA-256 digest (required for [url], optional for [path]).
  final String? sha256;

  /// Optional expected file size in bytes (for [url] models).
  final int? size;

  /// Optional human-readable display name (defaults to [id]).
  final String? name;

  /// Whether the model requires stricter speech detection (defaults to `false`).
  final bool strict;

  /// Whether the model accepts prompt/vocabulary hints (defaults to `true`).
  final bool hints;
}
