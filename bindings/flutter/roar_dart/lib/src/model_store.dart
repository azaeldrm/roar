import 'dart:async';
import 'dart:io';
import 'dart:isolate';

import 'package:crypto/crypto.dart';

import 'library.dart';
import 'types.dart';
import 'utf8_utils.dart';

part 'model_store/ensure.dart';
part 'model_store/shared_download.dart';
part 'model_store/types.dart';
part 'model_store/validation.dart';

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
