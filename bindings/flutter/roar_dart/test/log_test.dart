import 'dart:async';
import 'dart:ffi';
import 'dart:io';

import 'package:ffi/ffi.dart';
import 'package:roar_dart/roar_dart.dart';
import 'package:roar_dart/src/log_shim.dart';
import 'package:roar_dart/src/utf8_utils.dart';
import 'package:test/test.dart';

void main() {
  late RoarLibrary lib;

  setUpAll(() {
    lib = RoarLibrary.open();
  });

  tearDown(() {
    lib.setLogCallback(null);
  });

  test('log callback receives native lines and unsets cleanly', () async {
    final received = <(RoarLogLevel, String)>[];
    final gotFirst = Completer<void>();

    lib.setLogCallback((level, line) {
      received.add((level, line));
      if (!gotFirst.isCompleted) {
        gotFirst.complete();
      }
    });

    // Loading a missing model triggers Roar's internal warn log line from the
    // worker isolate (a foreign thread relative to the calling isolate).
    await expectLater(
      RoarEngine.load(
        const RoarEngineOptions(
          modelPath: 'nonexistent-model-for-log-test.gguf',
        ),
        library: lib,
      ),
      throwsA(
        isA<RoarException>().having((e) => e.status, 'status', RoarStatus.load),
      ),
    );

    await gotFirst.future.timeout(const Duration(seconds: 5));
    expect(received, isNotEmpty);
    expect(received.any((entry) => entry.$2.isNotEmpty), isTrue);

    // Replacing callback swaps atomically under the C shim mutex.
    final secondReceived = <String>[];
    final gotSecond = Completer<void>();
    lib.setLogCallback((level, line) {
      secondReceived.add(line);
      if (!gotSecond.isCompleted) {
        gotSecond.complete();
      }
    });

    await expectLater(
      RoarEngine.load(
        const RoarEngineOptions(
          modelPath: 'nonexistent-model-for-log-test-2.gguf',
        ),
        library: lib,
      ),
      throwsA(isA<RoarException>()),
    );
    await gotSecond.future.timeout(const Duration(seconds: 5));
    expect(secondReceived, isNotEmpty);

    // Unsetting clears the port and closes the ReceivePort safely.
    lib.setLogCallback(null);
    final countAfterUnset = secondReceived.length;
    await expectLater(
      RoarEngine.load(
        const RoarEngineOptions(
          modelPath: 'nonexistent-model-for-log-test-3.gguf',
        ),
        library: lib,
      ),
      throwsA(isA<RoarException>()),
    );
    await Future<void>.delayed(const Duration(milliseconds: 50));
    expect(secondReceived.length, equals(countAfterUnset));
  });

  test(
    'child isolate exiting without clearing log callback does not abort process',
    () async {
      final result = await Process.run(Platform.resolvedExecutable, const [
        'run',
        'test/log_hot_restart_helper.dart',
      ]);
      expect(
        result.exitCode,
        equals(0),
        reason:
            'subprocess crashed or failed:\n'
            'stdout: ${result.stdout}\n'
            'stderr: ${result.stderr}',
      );
    },
  );

  test(
    'malformed UTF-8 decodes safely with replacement chars in utils and log shim',
    () async {
      // 1. Direct native UTF-8 helper used for results, details, and errors.
      final badBytes = <int>[0x61, 0xFF, 0xFE, 0x62, 0x00]; // "a\xFF\xFEb\0"
      final rawPtr = malloc.allocate<Uint8>(badBytes.length);
      try {
        rawPtr.asTypedList(badBytes.length).setAll(0, badBytes);
        expect(
          () => fromNullableNativeUtf8(rawPtr.cast(), allowMalformed: false),
          throwsFormatException,
        );
        expect(
          fromNullableNativeUtf8(rawPtr.cast(), allowMalformed: true),
          equals('a\uFFFD\uFFFDb'),
        );
      } finally {
        malloc.free(rawPtr);
      }

      // 2. C log shim posting malformed UTF-8 bytes through Dart_PostCObject_DL.
      final received = Completer<String>();
      lib.setLogCallback((level, line) {
        if (!received.isCompleted) {
          received.complete(line);
        }
      });

      final logBytes = <int>[0x68, 0x69, 0xFF, 0x21, 0x00]; // "hi\xFF!\0"
      final logPtr = malloc.allocate<Uint8>(logBytes.length);
      try {
        logPtr.asTypedList(logBytes.length).setAll(0, logBytes);
        final trampoline = RoarLogBridge.trampolinePtrForTesting()
            .asFunction<void Function(int, Pointer<Utf8>, Pointer<Void>)>();
        trampoline(RoarLogLevel.warn.code, logPtr.cast(), nullptr);
      } finally {
        malloc.free(logPtr);
      }

      final decoded = await received.future.timeout(const Duration(seconds: 5));
      expect(decoded, equals('hi\uFFFD!'));
    },
  );
}
