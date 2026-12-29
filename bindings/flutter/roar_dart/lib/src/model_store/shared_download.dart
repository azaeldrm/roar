part of '../model_store.dart';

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
