import 'dart:async';
import 'dart:io';
import 'dart:isolate';

import 'package:crypto/crypto.dart';

import 'library.dart';
import 'types.dart';
import 'utf8_utils.dart';

const String _userAgent = 'roar-model-download/1';
const int _maxRedirects = 6;
const int _spaceMarginBytes = 8 * 1024 * 1024;
const int _hashChunkBytes = 128 * 1024;

final RegExp _idRegex = RegExp(r'^[A-Za-z][A-Za-z0-9._-]{0,63}$');
final RegExp _sha256Regex = RegExp(r'^[0-9a-fA-F]{64}$');
final RegExp _contentRangeRegex = RegExp(r'^bytes (\d+)-(\d+)/(\d+)$');

/// Recommends the default built-in model ID for the current hardware.
///
/// Returns `"whisper"` when an NPU or a desktop GPU is available, otherwise
/// `"nano"`. On a phone, leave [gpu] false: Roar's Android SDKs recommend
/// `"whisper"` only with an NPU, because it takes seconds on a phone's GPU.
String recommendedModel({bool npu = false, bool gpu = false}) =>
    (npu || gpu) ? 'whisper' : 'nano';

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

/// Resumable, SHA-256-verified model downloader and store backed by Roar's
/// runtime C catalog (`RoarLibrary.models`).
///
/// - Built-in model names, URLs, sizes, hashes, `strict`, and `hints` are read
///   from the C catalog at runtime.
/// - Downloads stream into `<fileName>.part`, resume with HTTP `Range`, verify
///   exact size and SHA-256 off the calling isolate via `package:crypto`,
///   fsync, and atomically rename into place.
/// - Because a store-managed file only receives its final filename after full
///   SHA-256 verification and atomic rename, [ensure] / [ensureModel] checks
///   only file existence and exact size for known-size store-managed models
///   (avoiding multi-second pure-Dart re-hashing on every app start). Unknown-
///   size custom URL models and caller-owned local-path models with a SHA-256
///   are hashed once per `(path, size, mtime)` in-process. Call [verify] for an
///   unconditional full off-isolate SHA-256 check on disk.
/// - Parallel [ensure] / [ensureModel] calls for the same file within one
///   process share one serialized check/download operation and never write to
///   the same `.part` file concurrently.
final class ModelStore {
  /// Creates a [ModelStore] storing models inside [directory].
  ///
  /// [httpClientFactory] and [freeSpaceProvider] are optional hooks primarily
  /// for custom transports or offline TLS tests; production URL and redirect
  /// security rules are always enforced.
  ModelStore({
    required Directory directory,
    RoarLibrary? library,
    HttpClient Function()? httpClientFactory,
    this.connectTimeout = const Duration(seconds: 15),
    this.stallTimeout = const Duration(seconds: 45),
    Future<int?> Function(Directory directory)? freeSpaceProvider,
  }) : _directory = directory,
       _library = library ?? RoarLibrary.open(),
       _httpClientFactory = httpClientFactory ?? HttpClient.new,
       _freeSpaceProvider = freeSpaceProvider;

  /// Recommends the default built-in model ID for hardware capabilities.
  static String recommendedModel({bool npu = false, bool gpu = false}) =>
      (npu || gpu) ? 'whisper' : 'nano';

  /// Directory where downloaded models and `.part` files are stored.
  Directory get directory => _directory;

  /// TCP/TLS connection timeout (defaults to 15 seconds).
  final Duration connectTimeout;

  /// Per-chunk read/response stall timeout (defaults to 45 seconds).
  final Duration stallTimeout;

  final Directory _directory;
  final RoarLibrary _library;
  final HttpClient Function() _httpClientFactory;
  final Future<int?> Function(Directory directory)? _freeSpaceProvider;

  final Map<String, _ModelSpec> _customModels = {};
  final Map<String, String> _mirrors = {};

  /// Process-wide registry of active ensure operations keyed by absolute target path.
  static final Map<String, _SharedDownload> _inFlight = {};

  /// Process-wide registry of active delete operations keyed by absolute target path.
  static final Map<String, Completer<void>> _deleting = {};

  /// Process-wide cache of verified SHA-256 digests keyed by absolute path for
  /// unknown-size custom URL models and local-path models.
  static final Map<String, _VerifiedStamp> _verifiedCache = {};

  /// Registers a custom model (either downloadable HTTPS [RoarCustomModel.url]
  /// or caller-owned local [RoarCustomModel.path]).
  ///
  /// Re-registering an identical specification is idempotent. Conflicting
  /// re-registration or colliding with a built-in catalog ID throws
  /// [ModelStoreException] with [ModelStoreErrorKind.invalidArgument].
  void register(RoarCustomModel model) {
    assertNoInteriorNul(model.id, 'id');
    if (!_idRegex.hasMatch(model.id)) {
      throw ModelStoreException(
        ModelStoreErrorKind.invalidArgument,
        'Invalid custom model id: ${model.id}',
      );
    }
    if (_findCatalogModel(model.id) != null) {
      throw ModelStoreException(
        ModelStoreErrorKind.invalidArgument,
        'Model id "${model.id}" conflicts with a built-in catalog model',
      );
    }

    final hasUrl = model.url != null;
    final hasPath = model.path != null;
    if (hasUrl == hasPath) {
      throw const ModelStoreException(
        ModelStoreErrorKind.invalidArgument,
        'Custom model must specify exactly one of url or path',
      );
    }

    if (model.size != null && model.size! <= 0) {
      throw const ModelStoreException(
        ModelStoreErrorKind.invalidArgument,
        'Model size must be positive',
      );
    }

    final String? normalizedHash;
    if (model.sha256 != null) {
      normalizedHash = _validateSha256(model.sha256!);
    } else {
      normalizedHash = null;
    }

    final _ModelSpec spec;
    if (hasPath) {
      final path = model.path!;
      assertNoInteriorNul(path, 'path');
      if (path.trim().isEmpty) {
        throw const ModelStoreException(
          ModelStoreErrorKind.invalidArgument,
          'Model path must not be blank',
        );
      }
      spec = _ModelSpec(
        id: model.id,
        name: (model.name?.trim().isNotEmpty ?? false)
            ? model.name!.trim()
            : model.id,
        fileName: '',
        size: 0,
        sha256: normalizedHash ?? '',
        url: '',
        strict: model.strict,
        hints: model.hints,
        isCustom: true,
        localPath: path,
      );
    } else {
      final rawUrl = model.url!;
      assertNoInteriorNul(rawUrl, 'url');
      _parseSafeHttpsUri(rawUrl);
      if (normalizedHash == null) {
        throw const ModelStoreException(
          ModelStoreErrorKind.invalidArgument,
          'URL custom model requires a 64-character hex sha256',
        );
      }
      final fileName =
          'custom-${model.id}-${normalizedHash.substring(0, 16)}.gguf';
      spec = _ModelSpec(
        id: model.id,
        name: (model.name?.trim().isNotEmpty ?? false)
            ? model.name!.trim()
            : model.id,
        fileName: fileName,
        size: model.size ?? 0,
        sha256: normalizedHash,
        url: rawUrl,
        strict: model.strict,
        hints: model.hints,
        isCustom: true,
        localPath: null,
      );
    }

    final existing = _customModels[model.id];
    if (existing != null) {
      if (existing == spec) {
        return;
      }
      throw ModelStoreException(
        ModelStoreErrorKind.invalidArgument,
        'Model "${model.id}" is already registered with different settings',
      );
    }
    _customModels[model.id] = spec;
  }

  /// Sets or clears (`null`) an HTTPS mirror URL for a built-in or registered
  /// downloadable model.
  ///
  /// A mirror may point to any safe HTTPS host (default port, no credentials)
  /// and never changes a built-in model's pinned size or SHA-256.
  void setMirror(String id, String? url) {
    final spec = _resolveSpec(id);
    if (spec.isLocalPath) {
      throw ModelStoreException(
        ModelStoreErrorKind.invalidArgument,
        'Local path model "$id" cannot use a download mirror',
      );
    }
    if (url == null) {
      _mirrors.remove(id);
      return;
    }
    assertNoInteriorNul(url, 'url');
    _parseSafeHttpsUri(url);
    _mirrors[id] = url;
  }

  /// Returns the target [File] path where model [id] lives on disk (whether or
  /// not it has been downloaded yet).
  File fileFor(String id) {
    final spec = _resolveSpec(id);
    if (spec.isLocalPath) {
      return File(spec.localPath!);
    }
    return File(_joinPath(_directory.path, spec.fileName));
  }

  /// Unconditionally verifies that model [id] exists on disk and matches its
  /// expected size (when known) and full SHA-256 digest (when specified).
  ///
  /// Hashing runs off the calling isolate. Returns `false` if the file is
  /// missing or fails verification; never deletes files or starts downloads.
  Future<bool> verify(String id) async {
    final spec = _resolveSpec(id);
    final file = fileFor(id);
    if (!await file.exists()) {
      return false;
    }
    final stat = await file.stat();
    if (stat.type != FileSystemEntityType.file) {
      return false;
    }
    if (spec.size > 0 && stat.size != spec.size) {
      return false;
    }
    if (stat.size <= 0) {
      return false;
    }
    if (spec.sha256.isEmpty) {
      return true;
    }
    try {
      final digest = await _sha256FileOffIsolate(file.path);
      return digest == spec.sha256;
    } on FileSystemException {
      return false;
    }
  }

  /// Deletes the installed file and any `.part` file for downloadable model [id].
  ///
  /// Refuses to delete a caller-owned local path model. Serializes cleanly with
  /// any concurrent [ensure] or [delete] for the same file in this process,
  /// cancelling an active download and waiting for it to finish before removing
  /// files.
  Future<void> delete(String id) async {
    final spec = _resolveSpec(id);
    if (spec.isLocalPath) {
      throw ModelStoreException(
        ModelStoreErrorKind.invalidArgument,
        'Cannot delete caller-owned local path model "$id"',
      );
    }
    final target = fileFor(id);
    final part = File('${target.path}.part');
    final key = target.absolute.path;

    while (_deleting[key] != null) {
      await _deleting[key]!.future;
    }

    final deleteCompleter = Completer<void>();
    _deleting[key] = deleteCompleter;
    try {
      while (true) {
        final active = _inFlight[key];
        if (active == null) {
          break;
        }
        active.forceCancel();
        await active.done;
      }

      _verifiedCache.remove(key);
      if (await target.exists()) {
        await target.delete();
      }
      if (await part.exists()) {
        await part.delete();
      }
    } finally {
      if (identical(_deleting[key], deleteCompleter)) {
        _deleting.remove(key);
      }
      if (!deleteCompleter.isCompleted) {
        deleteCompleter.complete();
      }
    }
  }

  /// Ensures model [id] is present on disk and returns a [StoredModel] bundling
  /// its verified [File] with its catalog or custom `strict` and `hints` flags.
  Future<StoredModel> ensureModel(
    String id, {
    void Function(ModelDownloadProgress progress)? onProgress,
    RoarCancelToken? cancelToken,
  }) async {
    final spec = _resolveSpec(id);
    final file = await ensure(
      id,
      onProgress: onProgress,
      cancelToken: cancelToken,
    );
    return StoredModel(
      id: spec.id,
      file: file,
      strict: spec.strict,
      hints: spec.hints,
    );
  }

  /// Ensures model [id] is present on disk, downloading (or resuming from
  /// `.part`) if needed, and returns the [File].
  ///
  /// Integrity policy:
  /// - For store-managed models with a known size (all built-in catalog models
  ///   and custom URL models with `size`), an already-installed file is accepted
  ///   when its byte length matches `size` (since files only get their final
  ///   name after full SHA-256 verification and atomic rename). Call [verify]
  ///   for a full off-isolate SHA-256 re-check.
  /// - For custom URL models without an explicit `size`, an already-installed
  ///   file is SHA-256 verified off-isolate once per `(path, size, mtime)` in
  ///   this process; if corrupted, it is removed and re-downloaded inside the
  ///   serialized per-file operation.
  /// - For caller-owned local-path models with `sha256`, the digest is verified
  ///   off-isolate once per `(path, size, mtime)` without ever deleting the file.
  /// - Parallel calls for the same target file in this process share one
  ///   serialized check/download operation; cancelling immediately before a new
  ///   `ensure` waits for the aborted transfer to settle and resumes cleanly.
  Future<File> ensure(
    String id, {
    void Function(ModelDownloadProgress progress)? onProgress,
    RoarCancelToken? cancelToken,
  }) async {
    final spec = _resolveSpec(id);
    if (cancelToken != null && cancelToken.isCancelled) {
      throw const ModelStoreException(
        ModelStoreErrorKind.cancelled,
        'Download cancelled before start',
      );
    }

    if (spec.isLocalPath) {
      return _ensureLocalPath(spec, cancelToken: cancelToken);
    }

    final target = fileFor(id);
    final key = target.absolute.path;

    while (true) {
      if (cancelToken != null && cancelToken.isCancelled) {
        throw const ModelStoreException(
          ModelStoreErrorKind.cancelled,
          'Download cancelled before start',
        );
      }

      // Wait if a delete is in progress for this target file.
      final pendingDelete = _deleting[key];
      if (pendingDelete != null) {
        await pendingDelete.future;
        continue;
      }

      // If another ensure is already running for this target file:
      // - If it is already cancelled or completed, wait for it to finish
      //   releasing .part and loop to start (or resume) afresh.
      // - Otherwise attach to the active shared operation.
      final existing = _inFlight[key];
      if (existing != null) {
        if (existing.isCancelled || existing.isCompleted) {
          await existing.done;
          continue;
        }
        final attached = existing.tryAttachWaiter(
          onProgress: onProgress,
          cancelToken: cancelToken,
        );
        if (attached != null) {
          return attached;
        }
        await existing.done;
        continue;
      }

      // Start one serialized operation that covers checking the installed file,
      // removing a corrupt installed file, downloading/resuming, verifying, and
      // atomic rename so parallel callers and delete() can never race.
      final mirror = _mirrors[id];
      final effectiveUrl = mirror ?? spec.url;
      final restrictToBuiltinHosts = !spec.isCustom && mirror == null;

      final shared = _SharedDownload();
      _inFlight[key] = shared;

      final waiterFuture = shared.tryAttachWaiter(
        onProgress: onProgress,
        cancelToken: cancelToken,
      )!;

      unawaited(
        _runEnsureOperation(
          key: key,
          spec: spec,
          target: target,
          url: effectiveUrl,
          restrictToBuiltinHosts: restrictToBuiltinHosts,
          shared: shared,
        ),
      );

      return waiterFuture;
    }
  }

  Future<File> _ensureLocalPath(
    _ModelSpec spec, {
    RoarCancelToken? cancelToken,
  }) async {
    final localFile = File(spec.localPath!);
    if (!await localFile.exists()) {
      throw ModelStoreException(
        ModelStoreErrorKind.invalidArgument,
        'Local model file does not exist: ${spec.localPath}',
      );
    }
    final stat = await localFile.stat();
    if (stat.type != FileSystemEntityType.file || stat.size <= 0) {
      throw ModelStoreException(
        ModelStoreErrorKind.invalidArgument,
        'Local model path is not a readable non-empty file: ${spec.localPath}',
      );
    }
    if (spec.sha256.isNotEmpty) {
      final cacheKey = localFile.absolute.path;
      final cached = _verifiedCache[cacheKey];
      if (cached == null ||
          !cached.matches(stat.size, stat.modified, spec.sha256)) {
        final actual = await _sha256FileOffIsolate(localFile.path);
        if (cancelToken != null && cancelToken.isCancelled) {
          throw const ModelStoreException(
            ModelStoreErrorKind.cancelled,
            'Verification cancelled',
          );
        }
        if (actual != spec.sha256) {
          _verifiedCache.remove(cacheKey);
          throw const ModelStoreException(
            ModelStoreErrorKind.checksum,
            'Local model file SHA-256 does not match',
          );
        }
        _verifiedCache[cacheKey] = _VerifiedStamp(
          size: stat.size,
          modified: stat.modified,
          sha256: actual,
        );
      }
    }
    return localFile;
  }

  Future<void> _runEnsureOperation({
    required String key,
    required _ModelSpec spec,
    required File target,
    required String url,
    required bool restrictToBuiltinHosts,
    required _SharedDownload shared,
  }) async {
    try {
      await _directory.create(recursive: true);
      shared.throwIfCancelled();

      // Check existing installed file INSIDE the serialized operation.
      if (await target.exists()) {
        final stat = await target.stat();
        final isRegularFile = stat.type == FileSystemEntityType.file;
        if (spec.size > 0) {
          // Known-size store-managed file: final name is only created after
          // verified atomic rename, so exact size check avoids re-hashing.
          if (isRegularFile && stat.size == spec.size) {
            _finishSuccess(key, shared, target);
            return;
          }
        } else if (isRegularFile && stat.size > 0) {
          // Unknown-size custom URL model: verify SHA-256 once per (size, mtime).
          final cached = _verifiedCache[key];
          if (cached != null &&
              cached.matches(stat.size, stat.modified, spec.sha256)) {
            _finishSuccess(key, shared, target);
            return;
          }
          final digest = await _sha256FileOffIsolate(target.path);
          shared.throwIfCancelled();
          if (digest == spec.sha256) {
            _verifiedCache[key] = _VerifiedStamp(
              size: stat.size,
              modified: stat.modified,
              sha256: digest,
            );
            _finishSuccess(key, shared, target);
            return;
          }
        }

        // Existing installed entry is corrupt or wrong size: remove before downloading.
        _verifiedCache.remove(key);
        if (isRegularFile) {
          try {
            await target.delete();
          } on FileSystemException {
            // Ignore if already removed.
          }
        }
      }

      final part = File('${target.path}.part');
      final firstOutcome = await _transferAttempt(
        spec: spec,
        target: target,
        part: part,
        rawUrl: url,
        restrictToBuiltinHosts: restrictToBuiltinHosts,
        shared: shared,
      );

      if (!firstOutcome.verified) {
        if (firstOutcome.usedExistingPart) {
          // Resumed file failed checksum: .part was deleted; retry once from 0.
          final retryOutcome = await _transferAttempt(
            spec: spec,
            target: target,
            part: part,
            rawUrl: url,
            restrictToBuiltinHosts: restrictToBuiltinHosts,
            shared: shared,
          );
          if (!retryOutcome.verified) {
            throw const ModelStoreException(
              ModelStoreErrorKind.checksum,
              'Model SHA-256 verification failed after fresh retry',
            );
          }
        } else {
          throw const ModelStoreException(
            ModelStoreErrorKind.checksum,
            'Model SHA-256 verification failed',
          );
        }
      }

      if (spec.size == 0) {
        final stat = await target.stat();
        _verifiedCache[key] = _VerifiedStamp(
          size: stat.size,
          modified: stat.modified,
          sha256: spec.sha256,
        );
      }

      _finishSuccess(key, shared, target);
    } catch (err, st) {
      _finishError(key, shared, err, st);
    }
  }

  void _finishSuccess(String key, _SharedDownload shared, File target) {
    if (identical(_inFlight[key], shared)) {
      _inFlight.remove(key);
    }
    shared.completeSuccess(target);
  }

  void _finishError(
    String key,
    _SharedDownload shared,
    Object error,
    StackTrace stackTrace,
  ) {
    if (identical(_inFlight[key], shared)) {
      _inFlight.remove(key);
    }
    shared.completeError(error, stackTrace);
  }

  /// Performs one download/resume attempt. If resuming fails due to a wrong or
  /// missing `Content-Range` on HTTP 206 or HTTP 416 for an incomplete `.part`,
  /// deletes `.part` and restarts once from byte 0 (matching `ModelDownload.kt`).
  Future<_TransferOutcome> _transferAttempt({
    required _ModelSpec spec,
    required File target,
    required File part,
    required String rawUrl,
    required bool restrictToBuiltinHosts,
    required _SharedDownload shared,
  }) async {
    shared.throwIfCancelled();

    final pinnedSize = spec.size;
    var existingLen = 0;
    if (await part.exists()) {
      existingLen = await part.length();
      if (pinnedSize > 0 && existingLen > pinnedSize) {
        await part.delete();
        existingLen = 0;
      }
    }

    if (pinnedSize > 0) {
      await _checkFreeSpace(pinnedSize - existingLen);
    } else {
      await _checkFreeSpace(0);
    }

    final client = _httpClientFactory();
    client.connectionTimeout = connectTimeout;
    client.autoUncompress = false;

    void abortClient() {
      client.close(force: true);
    }

    shared.setAbortHook(abortClient);
    try {
      var hop = await _openWithRedirects(
        client: client,
        rawUrl: rawUrl,
        from: existingLen,
        restrictToBuiltinHosts: restrictToBuiltinHosts,
        shared: shared,
      );

      // Mirror ModelDownload.kt: if resuming and the server replies with 416
      // for an incomplete file or 206 with a missing/wrong Content-Range, drop
      // the poisoned .part and restart once from byte 0.
      if (existingLen > 0) {
        final bool badResume;
        if (hop == null) {
          badResume = pinnedSize > 0 && existingLen < pinnedSize;
        } else if (hop.response.statusCode == HttpStatus.partialContent) {
          final parsed = _parseContentRange(
            hop.response.headers.value(HttpHeaders.contentRangeHeader),
          );
          badResume =
              parsed == null ||
              parsed.start != existingLen ||
              (pinnedSize > 0
                  ? parsed.total != pinnedSize
                  : parsed.total <= existingLen);
        } else {
          badResume = false;
        }

        if (badResume) {
          if (hop != null) {
            await hop.response.drain<void>().catchError((_) {});
          }
          if (await part.exists()) {
            await part.delete();
          }
          existingLen = 0;
          hop = await _openWithRedirects(
            client: client,
            rawUrl: rawUrl,
            from: 0,
            restrictToBuiltinHosts: restrictToBuiltinHosts,
            shared: shared,
          );
          if (hop == null) {
            throw const ModelStoreException(
              ModelStoreErrorKind.serverStatus,
              'Server returned HTTP 416 for fresh download',
              statusCode: 416,
            );
          }
        }
      }

      var expectedTotal = pinnedSize;
      var written = existingLen;
      var usedExistingPart = existingLen > 0;

      if (hop == null) {
        // 416 Range Not Satisfiable on an already-complete .part file.
        if (existingLen <= 0 || (pinnedSize > 0 && existingLen < pinnedSize)) {
          throw const ModelStoreException(
            ModelStoreErrorKind.serverStatus,
            'Server returned HTTP 416 for incomplete partial file',
            statusCode: 416,
          );
        }
        final raf = await part.open(mode: FileMode.append);
        try {
          await raf.flush();
        } finally {
          await raf.close();
        }
        shared.notifyProgress(
          ModelDownloadProgress(
            bytes: existingLen,
            totalBytes: expectedTotal > 0 ? expectedTotal : existingLen,
          ),
        );
      } else {
        final response = hop.response;
        final status = response.statusCode;
        var appendMode = false;

        if (status == HttpStatus.ok) {
          // 200 restarts from byte 0.
          written = 0;
          usedExistingPart = false;
          appendMode = false;
          final cl = response.contentLength;
          if (pinnedSize > 0) {
            if (cl > 0 && cl > pinnedSize) {
              throw ModelStoreException(
                ModelStoreErrorKind.serverStatus,
                'Content-Length ($cl) exceeds pinned size ($pinnedSize)',
                statusCode: status,
              );
            }
          } else if (cl > 0) {
            expectedTotal = cl;
          }
        } else if (status == HttpStatus.partialContent) {
          final rangeHeader = response.headers.value(
            HttpHeaders.contentRangeHeader,
          );
          final parsed = _parseContentRange(rangeHeader);
          if (parsed == null ||
              parsed.start != existingLen ||
              (pinnedSize > 0
                  ? parsed.total != pinnedSize
                  : parsed.total <= existingLen)) {
            await response.drain<void>().catchError((_) {});
            throw ModelStoreException(
              ModelStoreErrorKind.serverStatus,
              'Invalid Content-Range "$rangeHeader" at byte $existingLen',
              statusCode: status,
            );
          }
          expectedTotal = parsed.total;
          written = existingLen;
          appendMode = existingLen > 0;
        } else {
          throw ModelStoreException(
            ModelStoreErrorKind.serverStatus,
            'Unexpected HTTP status $status',
            statusCode: status,
          );
        }

        if (expectedTotal > 0) {
          final remaining = expectedTotal - written;
          await _checkFreeSpace(remaining > 0 ? remaining : 0);
        }

        final raf = await part.open(
          mode: appendMode ? FileMode.append : FileMode.writeOnly,
        );
        try {
          if (appendMode) {
            await raf.setPosition(written);
          }
          final iterator = StreamIterator<List<int>>(response);
          try {
            while (true) {
              shared.throwIfCancelled();
              final bool hasNext;
              try {
                hasNext = await iterator.moveNext().timeout(stallTimeout);
              } on TimeoutException catch (e) {
                throw ModelStoreException(
                  ModelStoreErrorKind.connection,
                  'Download stalled for ${stallTimeout.inSeconds}s',
                  cause: e,
                );
              } on SocketException catch (e) {
                if (shared.isCancelled) {
                  throw const ModelStoreException(
                    ModelStoreErrorKind.cancelled,
                    'Download cancelled',
                  );
                }
                throw ModelStoreException(
                  ModelStoreErrorKind.connection,
                  'Connection error during download: ${e.message}',
                  cause: e,
                );
              } on HttpException catch (e) {
                if (shared.isCancelled) {
                  throw const ModelStoreException(
                    ModelStoreErrorKind.cancelled,
                    'Download cancelled',
                  );
                }
                throw ModelStoreException(
                  ModelStoreErrorKind.connection,
                  'HTTP transfer error: ${e.message}',
                  cause: e,
                );
              } on HandshakeException catch (e) {
                throw ModelStoreException(
                  ModelStoreErrorKind.connection,
                  'TLS handshake error: ${e.message}',
                  cause: e,
                );
              }

              if (!hasNext) {
                break;
              }
              shared.throwIfCancelled();
              final chunk = iterator.current;
              if (chunk.isEmpty) {
                continue;
              }
              written += chunk.length;
              if (expectedTotal > 0 && written > expectedTotal) {
                throw const ModelStoreException(
                  ModelStoreErrorKind.serverStatus,
                  'Server sent more bytes than expected',
                );
              }
              try {
                await raf.writeFrom(chunk);
              } on FileSystemException catch (e) {
                if (_isOutOfSpaceError(e)) {
                  throw ModelStoreException(
                    ModelStoreErrorKind.insufficientSpace,
                    'Not enough free space while writing model',
                    cause: e,
                  );
                }
                rethrow;
              }
              shared.notifyProgress(
                ModelDownloadProgress(
                  bytes: written,
                  totalBytes: expectedTotal,
                ),
              );
            }
          } finally {
            await iterator.cancel();
          }

          shared.throwIfCancelled();
          try {
            await raf.flush();
          } on FileSystemException catch (e) {
            if (_isOutOfSpaceError(e)) {
              throw ModelStoreException(
                ModelStoreErrorKind.insufficientSpace,
                'Not enough free space while flushing model',
                cause: e,
              );
            }
            rethrow;
          }
        } finally {
          await raf.close();
        }
      }

      shared.throwIfCancelled();

      final actualSize = await part.length();
      if (actualSize <= 0 ||
          (expectedTotal > 0 && actualSize < expectedTotal)) {
        throw ModelStoreException(
          ModelStoreErrorKind.connection,
          'Download ended early ($actualSize of $expectedTotal bytes)',
        );
      }

      // Hash the full .part file off the calling isolate (including any bytes
      // that were already on disk prior to resume).
      final actualHash = await _sha256FileOffIsolate(part.path);
      shared.throwIfCancelled();

      final sizeMatches = pinnedSize > 0
          ? actualSize == pinnedSize
          : actualSize > 0;
      if (!sizeMatches || actualHash != spec.sha256) {
        if (await part.exists()) {
          await part.delete();
        }
        return _TransferOutcome(
          verified: false,
          usedExistingPart: usedExistingPart,
        );
      }

      // Atomic rename into final target path.
      await part.rename(target.path);
      return _TransferOutcome(
        verified: true,
        usedExistingPart: usedExistingPart,
      );
    } finally {
      shared.clearAbortHook(abortClient);
      client.close(force: true);
    }
  }

  Future<_HopResult?> _openWithRedirects({
    required HttpClient client,
    required String rawUrl,
    required int from,
    required bool restrictToBuiltinHosts,
    required _SharedDownload shared,
  }) async {
    var currentUri = _validateHopUri(
      rawUrl,
      restrictToBuiltinHosts: restrictToBuiltinHosts,
    );

    for (
      var redirectCount = 0;
      redirectCount <= _maxRedirects;
      redirectCount++
    ) {
      shared.throwIfCancelled();
      final HttpClientRequest request;
      final HttpClientResponse response;
      try {
        request = await client
            .openUrl('GET', currentUri)
            .timeout(connectTimeout);
        request.followRedirects = false;
        request.headers.set(HttpHeaders.userAgentHeader, _userAgent);
        request.headers.set(HttpHeaders.acceptEncodingHeader, 'identity');
        if (from > 0) {
          request.headers.set(HttpHeaders.rangeHeader, 'bytes=$from-');
        }
        response = await request.close().timeout(stallTimeout);
      } on TimeoutException catch (e) {
        throw ModelStoreException(
          ModelStoreErrorKind.connection,
          'Connection or response timed out',
          cause: e,
        );
      } on SocketException catch (e) {
        if (shared.isCancelled) {
          throw const ModelStoreException(
            ModelStoreErrorKind.cancelled,
            'Download cancelled',
          );
        }
        throw ModelStoreException(
          ModelStoreErrorKind.connection,
          'Connection failed: ${e.message}',
          cause: e,
        );
      } on HandshakeException catch (e) {
        throw ModelStoreException(
          ModelStoreErrorKind.connection,
          'TLS handshake failed: ${e.message}',
          cause: e,
        );
      } on TlsException catch (e) {
        throw ModelStoreException(
          ModelStoreErrorKind.connection,
          'TLS error: ${e.message}',
          cause: e,
        );
      } on HttpException catch (e) {
        if (shared.isCancelled) {
          throw const ModelStoreException(
            ModelStoreErrorKind.cancelled,
            'Download cancelled',
          );
        }
        throw ModelStoreException(
          ModelStoreErrorKind.connection,
          'HTTP error: ${e.message}',
          cause: e,
        );
      }

      final status = response.statusCode;
      if (status == HttpStatus.ok || status == HttpStatus.partialContent) {
        return _HopResult(uri: currentUri, response: response);
      }

      // Drain non-data responses before following redirect or throwing.
      await response.drain<void>().catchError((_) {});

      if (status == HttpStatus.requestedRangeNotSatisfiable) {
        return null;
      }

      if (_isRedirectStatus(status)) {
        if (redirectCount == _maxRedirects) {
          throw ModelStoreException(
            ModelStoreErrorKind.serverStatus,
            'Too many redirects (exceeded $_maxRedirects)',
            statusCode: status,
          );
        }
        final location = response.headers.value(HttpHeaders.locationHeader);
        if (location == null || location.trim().isEmpty) {
          throw ModelStoreException(
            ModelStoreErrorKind.serverStatus,
            'Redirect response missing Location header',
            statusCode: status,
          );
        }
        final Uri nextUri;
        try {
          nextUri = currentUri.resolve(location.trim());
        } on FormatException catch (e) {
          throw ModelStoreException(
            ModelStoreErrorKind.serverStatus,
            'Invalid redirect Location: $location',
            statusCode: status,
            cause: e,
          );
        }
        currentUri = _validateHopUriObject(
          nextUri,
          restrictToBuiltinHosts: restrictToBuiltinHosts,
          statusCode: status,
        );
        continue;
      }

      throw ModelStoreException(
        ModelStoreErrorKind.serverStatus,
        'Server returned HTTP $status',
        statusCode: status,
      );
    }

    throw const ModelStoreException(
      ModelStoreErrorKind.serverStatus,
      'Too many redirects',
    );
  }

  Future<void> _checkFreeSpace(int neededBytes) async {
    final provider = _freeSpaceProvider;
    if (provider == null) {
      return;
    }
    final available = await provider(_directory);
    if (available != null && available <= neededBytes + _spaceMarginBytes) {
      throw ModelStoreException(
        ModelStoreErrorKind.insufficientSpace,
        'Insufficient disk space ($available bytes available, need ${neededBytes + _spaceMarginBytes})',
      );
    }
  }

  RoarModelInfo? _findCatalogModel(String id) {
    try {
      return _library.findModel(id);
    } on RoarException {
      return null;
    }
  }

  _ModelSpec _resolveSpec(String id) {
    assertNoInteriorNul(id, 'id');
    final custom = _customModels[id];
    if (custom != null) {
      return custom;
    }
    final catalog = _findCatalogModel(id);
    if (catalog != null) {
      return _ModelSpec(
        id: catalog.id,
        name: catalog.name,
        fileName: catalog.fileName,
        size: catalog.size,
        sha256: catalog.sha256.toLowerCase(),
        url: catalog.url,
        strict: catalog.strict,
        hints: catalog.hints,
        isCustom: false,
        localPath: null,
      );
    }
    throw ModelStoreException(
      ModelStoreErrorKind.invalidArgument,
      'Unknown model id: $id',
    );
  }
}

final class _TransferOutcome {
  const _TransferOutcome({
    required this.verified,
    required this.usedExistingPart,
  });

  final bool verified;
  final bool usedExistingPart;
}

final class _VerifiedStamp {
  const _VerifiedStamp({
    required this.size,
    required this.modified,
    required this.sha256,
  });

  final int size;
  final DateTime modified;
  final String sha256;

  bool matches(int fileSize, DateTime fileModified, String expectedSha256) =>
      size == fileSize && modified == fileModified && sha256 == expectedSha256;
}

final class _ModelSpec {
  const _ModelSpec({
    required this.id,
    required this.name,
    required this.fileName,
    required this.size,
    required this.sha256,
    required this.url,
    required this.strict,
    required this.hints,
    required this.isCustom,
    required this.localPath,
  });

  final String id;
  final String name;
  final String fileName;
  final int size;
  final String sha256;
  final String url;
  final bool strict;
  final bool hints;
  final bool isCustom;
  final String? localPath;

  bool get isLocalPath => localPath != null;

  @override
  bool operator ==(Object other) =>
      other is _ModelSpec &&
      other.id == id &&
      other.name == name &&
      other.fileName == fileName &&
      other.size == size &&
      other.sha256 == sha256 &&
      other.url == url &&
      other.strict == strict &&
      other.hints == hints &&
      other.isCustom == isCustom &&
      other.localPath == localPath;

  @override
  int get hashCode => Object.hash(
    id,
    name,
    fileName,
    size,
    sha256,
    url,
    strict,
    hints,
    isCustom,
    localPath,
  );
}

final class _HopResult {
  const _HopResult({required this.uri, required this.response});
  final Uri uri;
  final HttpClientResponse response;
}

final class _ContentRange {
  const _ContentRange({
    required this.start,
    required this.end,
    required this.total,
  });

  final int start;
  final int end;
  final int total;
}

final class _Waiter {
  _Waiter({
    required this.completer,
    required this.onProgress,
    required this.cancelToken,
  });

  final Completer<File> completer;
  final void Function(ModelDownloadProgress progress)? onProgress;
  final RoarCancelToken? cancelToken;
  void Function()? cancelListener;

  void detach() {
    final token = cancelToken;
    final listener = cancelListener;
    if (token != null && listener != null) {
      token.removeListener(listener);
      cancelListener = null;
    }
  }
}

final class _SharedDownload {
  final List<_Waiter> _waiters = [];
  final Completer<void> _doneCompleter = Completer<void>();
  void Function()? _abortHook;
  bool _cancelled = false;
  bool _completed = false;

  bool get isCancelled => _cancelled;
  bool get isCompleted => _completed;
  Future<void> get done => _doneCompleter.future;

  void setAbortHook(void Function() hook) {
    _abortHook = hook;
    if (_cancelled) {
      hook();
    }
  }

  void clearAbortHook(void Function() hook) {
    if (identical(_abortHook, hook)) {
      _abortHook = null;
    }
  }

  void throwIfCancelled() {
    if (_cancelled) {
      throw const ModelStoreException(
        ModelStoreErrorKind.cancelled,
        'Download cancelled',
      );
    }
  }

  void forceCancel() {
    if (_cancelled) {
      return;
    }
    _cancelled = true;
    final waiters = List<_Waiter>.of(_waiters);
    _waiters.clear();
    for (final w in waiters) {
      w.detach();
      if (!w.completer.isCompleted) {
        w.completer.completeError(
          const ModelStoreException(
            ModelStoreErrorKind.cancelled,
            'Download cancelled',
          ),
        );
      }
    }
    _abortHook?.call();
  }

  /// Attaches a waiter if this shared operation is still active (not cancelled
  /// or completed). Returns `null` if the caller should wait for [done] and
  /// start a fresh operation instead.
  Future<File>? tryAttachWaiter({
    required void Function(ModelDownloadProgress progress)? onProgress,
    required RoarCancelToken? cancelToken,
  }) {
    if (_cancelled || _completed) {
      return null;
    }
    final completer = Completer<File>();
    if (cancelToken != null && cancelToken.isCancelled) {
      completer.completeError(
        const ModelStoreException(
          ModelStoreErrorKind.cancelled,
          'Download cancelled before start',
        ),
      );
      return completer.future;
    }

    final waiter = _Waiter(
      completer: completer,
      onProgress: onProgress,
      cancelToken: cancelToken,
    );
    _waiters.add(waiter);

    if (cancelToken != null) {
      void onCancel() {
        if (!_waiters.remove(waiter)) {
          return;
        }
        waiter.detach();
        if (!waiter.completer.isCompleted) {
          waiter.completer.completeError(
            const ModelStoreException(
              ModelStoreErrorKind.cancelled,
              'Download cancelled',
            ),
          );
        }
        // Only abort the shared download when every caller has cancelled.
        if (_waiters.isEmpty && !_completed) {
          _cancelled = true;
          _abortHook?.call();
        }
      }

      waiter.cancelListener = onCancel;
      cancelToken.addListener(onCancel);
    }

    return completer.future;
  }

  void notifyProgress(ModelDownloadProgress progress) {
    final snapshot = List<_Waiter>.of(_waiters);
    for (final waiter in snapshot) {
      final cb = waiter.onProgress;
      if (cb != null) {
        try {
          cb(progress);
        } catch (_) {
          // User progress callback errors must never break the download.
        }
      }
    }
  }

  void completeSuccess(File file) {
    if (_completed) {
      return;
    }
    _completed = true;
    final waiters = List<_Waiter>.of(_waiters);
    _waiters.clear();
    for (final w in waiters) {
      w.detach();
      if (!w.completer.isCompleted) {
        w.completer.complete(file);
      }
    }
    if (!_doneCompleter.isCompleted) {
      _doneCompleter.complete();
    }
  }

  void completeError(Object error, StackTrace stackTrace) {
    if (_completed) {
      return;
    }
    _completed = true;
    final waiters = List<_Waiter>.of(_waiters);
    _waiters.clear();
    for (final w in waiters) {
      w.detach();
      if (!w.completer.isCompleted) {
        w.completer.completeError(error, stackTrace);
      }
    }
    if (!_doneCompleter.isCompleted) {
      _doneCompleter.complete();
    }
  }
}

bool _isRedirectStatus(int status) =>
    status == HttpStatus.movedPermanently ||
    status == HttpStatus.found ||
    status == HttpStatus.seeOther ||
    status == HttpStatus.temporaryRedirect ||
    status == HttpStatus.permanentRedirect;

bool _isSafeHttpsUri(Uri uri) =>
    uri.scheme == 'https' &&
    uri.host.isNotEmpty &&
    uri.userInfo.isEmpty &&
    (!uri.hasPort || uri.port == 443);

bool _isAllowedBuiltinHost(Uri uri) {
  if (!_isSafeHttpsUri(uri)) {
    return false;
  }
  final host = uri.host.toLowerCase();
  return host == 'huggingface.co' ||
      host.endsWith('.cdn.hf.co') ||
      host == 'cas-bridge.xethub.hf.co';
}

Uri _parseSafeHttpsUri(String raw) {
  final Uri uri;
  try {
    uri = Uri.parse(raw);
  } on FormatException catch (e) {
    throw ModelStoreException(
      ModelStoreErrorKind.invalidArgument,
      'Invalid URL: $raw',
      cause: e,
    );
  }
  if (!_isSafeHttpsUri(uri)) {
    throw const ModelStoreException(
      ModelStoreErrorKind.invalidArgument,
      'URL must use HTTPS on the default port without credentials',
    );
  }
  return uri;
}

Uri _validateHopUri(String raw, {required bool restrictToBuiltinHosts}) {
  final Uri uri;
  try {
    uri = Uri.parse(raw);
  } on FormatException catch (e) {
    throw ModelStoreException(
      ModelStoreErrorKind.serverStatus,
      'Invalid download URL: $raw',
      cause: e,
    );
  }
  return _validateHopUriObject(
    uri,
    restrictToBuiltinHosts: restrictToBuiltinHosts,
  );
}

Uri _validateHopUriObject(
  Uri uri, {
  required bool restrictToBuiltinHosts,
  int? statusCode,
}) {
  final allowed = restrictToBuiltinHosts
      ? _isAllowedBuiltinHost(uri)
      : _isSafeHttpsUri(uri);
  if (!allowed) {
    throw ModelStoreException(
      ModelStoreErrorKind.serverStatus,
      restrictToBuiltinHosts
          ? 'Refused disallowed download URL for built-in model: ${uri.scheme}://${uri.host}'
          : 'Refused unsafe download URL: ${uri.scheme}://${uri.host}',
      statusCode: statusCode,
    );
  }
  return uri;
}

String _validateSha256(String sha256) {
  if (!_sha256Regex.hasMatch(sha256)) {
    throw const ModelStoreException(
      ModelStoreErrorKind.invalidArgument,
      'SHA-256 must be 64 hexadecimal characters',
    );
  }
  return sha256.toLowerCase();
}

_ContentRange? _parseContentRange(String? header) {
  if (header == null) {
    return null;
  }
  final match = _contentRangeRegex.firstMatch(header.trim());
  if (match == null) {
    return null;
  }
  final start = int.tryParse(match.group(1)!);
  final end = int.tryParse(match.group(2)!);
  final total = int.tryParse(match.group(3)!);
  if (start == null || end == null || total == null) {
    return null;
  }
  if (start < 0 || end < start || total != end + 1) {
    return null;
  }
  return _ContentRange(start: start, end: end, total: total);
}

bool _isOutOfSpaceError(FileSystemException e) {
  final code = e.osError?.errorCode;
  // POSIX ENOSPC (28), Linux EDQUOT (122), Windows ERROR_DISK_FULL (112).
  return code == 28 || code == 112 || code == 122;
}

String _joinPath(String dir, String name) {
  final sep = Platform.pathSeparator;
  if (dir.endsWith('/') || dir.endsWith('\\')) {
    return '$dir$name';
  }
  return '$dir$sep$name';
}

/// Computes the lowercase hex SHA-256 of [filePath] on a short-lived worker
/// isolate so large model files never block the calling isolate.
Future<String> _sha256FileOffIsolate(String filePath) =>
    Isolate.run(() => _sha256FileSync(filePath));

String _sha256FileSync(String filePath) {
  Digest? digest;
  final sink = _DigestSink((d) => digest = d);
  final byteSink = sha256.startChunkedConversion(sink);
  final raf = File(filePath).openSync(mode: FileMode.read);
  try {
    final buffer = List<int>.filled(_hashChunkBytes, 0);
    while (true) {
      final read = raf.readIntoSync(buffer);
      if (read <= 0) {
        break;
      }
      byteSink.add(read == _hashChunkBytes ? buffer : buffer.sublist(0, read));
    }
  } finally {
    raf.closeSync();
  }
  byteSink.close();
  return digest.toString();
}

final class _DigestSink implements Sink<Digest> {
  _DigestSink(this._onValue);

  final void Function(Digest) _onValue;

  @override
  void add(Digest data) => _onValue(data);

  @override
  void close() {}
}
