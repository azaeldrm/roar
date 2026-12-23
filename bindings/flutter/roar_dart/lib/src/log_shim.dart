import 'dart:convert';
import 'dart:ffi';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:meta/meta.dart';

import 'raw_bindings.dart';
import 'types.dart';

@Native<IntPtr Function(Pointer<Void> data)>(symbol: 'roar_dart_log_init')
external int _roarDartLogInit(Pointer<Void> data);

@Native<Void Function(Int64 port)>(symbol: 'roar_dart_log_set_port')
external void _roarDartLogSetPort(int port);

@Native<Pointer<Void> Function()>(symbol: 'roar_dart_log_trampoline_ptr')
external Pointer<Void> _roarDartLogTrampolinePtr();

/// Manages the process-global C log shim and [RawReceivePort] listener.
///
/// Uses `Dart_PostCObject_DL` instead of `NativeCallable.listener` so that if
/// the registering isolate exits without clearing the callback (such as during
/// a Flutter hot restart), subsequent native log lines safely observe a dead
/// port and drop the message rather than aborting the Dart VM.
abstract final class RoarLogBridge {
  static RawReceivePort? _activePort;
  static bool _apiInitialized = false;

  /// Installs [callback] for Roar's log lines, or clears logging when `null`.
  ///
  /// When [callback] is non-null, requires the native log shim built by
  /// `hook/build.dart`. Clearing with `null` works even without the shim.
  static void setCallback(RoarBindings bindings, RoarLogCallback? callback) {
    if (callback == null) {
      bindings.logSet(nullptr, nullptr);
      final old = _activePort;
      if (old != null) {
        _roarDartLogSetPort(0);
        old.close();
        _activePort = null;
      }
      return;
    }

    final Pointer<Void> trampolinePtr;
    try {
      if (!_apiInitialized) {
        final initResult = _roarDartLogInit(NativeApi.initializeApiDLData);
        if (initResult != 0) {
          throw UnsupportedError(
            'Failed to initialize Dart DL API in roar_dart_log shim '
            '(code $initResult).',
          );
        }
        _apiInitialized = true;
      }
      trampolinePtr = _roarDartLogTrampolinePtr();
    } on UnsupportedError {
      rethrow;
    } catch (e) {
      throw UnsupportedError(
        'Roar log callbacks require the native log shim built by '
        'hook/build.dart with a C compiler: $e',
      );
    }

    final nextPort = RawReceivePort((Object? message) {
      if (message is! List<Object?> || message.length != 2) {
        return;
      }
      final levelCode = message[0];
      final rawBytes = message[1];
      if (levelCode is! int || rawBytes is! Uint8List) {
        return;
      }
      final line = utf8.decode(rawBytes, allowMalformed: true);
      callback(RoarLogLevel.fromCode(levelCode), line);
    }, 'roar_dart_log')..keepIsolateAlive = false;

    final old = _activePort;
    _roarDartLogSetPort(nextPort.sendPort.nativePort);
    bindings.logSet(trampolinePtr.cast(), nullptr);
    _activePort = nextPort;
    old?.close();
  }

  /// Exposes the C log trampoline function pointer for tests (e.g. malformed UTF-8).
  @visibleForTesting
  static Pointer<NativeFunction<RoarLogFnNative>> trampolinePtrForTesting() {
    return _roarDartLogTrampolinePtr().cast();
  }
}
