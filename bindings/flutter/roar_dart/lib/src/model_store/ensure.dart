part of '../model_store.dart';

/// The check, download, and verify steps behind [ModelStore.ensure].
extension _ModelStoreEnsure on ModelStore {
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
      final cached = ModelStore._verifiedCache[cacheKey];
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
          ModelStore._verifiedCache.remove(cacheKey);
          throw const ModelStoreException(
            ModelStoreErrorKind.checksum,
            'Local model file SHA-256 does not match',
          );
        }
        ModelStore._verifiedCache[cacheKey] = _VerifiedStamp(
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
          final cached = ModelStore._verifiedCache[key];
          if (cached != null &&
              cached.matches(stat.size, stat.modified, spec.sha256)) {
            _finishSuccess(key, shared, target);
            return;
          }
          final digest = await _sha256FileOffIsolate(target.path);
          shared.throwIfCancelled();
          if (digest == spec.sha256) {
            ModelStore._verifiedCache[key] = _VerifiedStamp(
              size: stat.size,
              modified: stat.modified,
              sha256: digest,
            );
            _finishSuccess(key, shared, target);
            return;
          }
        }

        // Existing installed entry is corrupt or wrong size: remove before downloading.
        ModelStore._verifiedCache.remove(key);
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
        ModelStore._verifiedCache[key] = _VerifiedStamp(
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
    if (identical(ModelStore._inFlight[key], shared)) {
      ModelStore._inFlight.remove(key);
    }
    shared.completeSuccess(target);
  }

  void _finishError(
    String key,
    _SharedDownload shared,
    Object error,
    StackTrace stackTrace,
  ) {
    if (identical(ModelStore._inFlight[key], shared)) {
      ModelStore._inFlight.remove(key);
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
}
