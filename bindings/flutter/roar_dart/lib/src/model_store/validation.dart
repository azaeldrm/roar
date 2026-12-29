part of '../model_store.dart';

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
