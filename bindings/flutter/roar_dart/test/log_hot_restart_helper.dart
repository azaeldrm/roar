import 'dart:async';
import 'dart:isolate';

import 'package:roar_dart/roar_dart.dart';

/// Subprocess helper for `test/log_test.dart`.
///
/// Reproduces the Flutter hot-restart scenario:
/// 1. A child isolate registers a log callback and exits WITHOUT clearing it.
/// 2. The main isolate triggers a native Roar log line (loading a missing model).
/// 3. The process must survive without aborting, and registering a new log
///    callback afterward must still deliver lines cleanly.
Future<void> main() async {
  final exitPort = ReceivePort();
  final child = await Isolate.spawn(
    (_) {
      final lib = RoarLibrary.open();
      lib.setLogCallback((level, line) {
        // Intentionally left installed when this isolate exits.
      });
    },
    null,
    onExit: exitPort.sendPort,
  );
  await exitPort.first;
  exitPort.close();
  // Ensure the child isolate reference is unused after exit.
  child.hashCode;

  final lib = RoarLibrary.open();
  try {
    await RoarEngine.load(
      const RoarEngineOptions(modelPath: 'missing-after-isolate-exit.gguf'),
      library: lib,
    );
  } on RoarException catch (e) {
    if (e.status != RoarStatus.load) {
      rethrow;
    }
  }

  // Installing a fresh callback after the dead isolate's port was dropped
  // must work cleanly too.
  final gotLine = Completer<void>();
  lib.setLogCallback((level, line) {
    if (line.isNotEmpty && !gotLine.isCompleted) {
      gotLine.complete();
    }
  });
  try {
    await RoarEngine.load(
      const RoarEngineOptions(modelPath: 'missing-after-reattach.gguf'),
      library: lib,
    );
  } on RoarException {
    // Expected.
  }
  await gotLine.future.timeout(const Duration(seconds: 5));
  lib.setLogCallback(null);
}
