import 'dart:io';
import 'dart:typed_data';

import 'package:roar_dart/roar_dart.dart';

/// Child-process helper verifying that no background isolate or ReceivePort is
/// left alive after [DictationSession], [ModelStore], and [RoarEngine.dispose].
///
/// Intentionally returns from `main()` WITHOUT calling `exit(0)`: if any
/// isolate or port leaks, the Dart VM will hang until the test times out.
Future<void> main() async {
  final modelPath = Platform.environment['ROAR_TEST_MODEL'];
  final wavPath = Platform.environment['ROAR_TEST_WAV'];
  if (modelPath == null || wavPath == null) {
    stderr.writeln('ROAR_TEST_MODEL and ROAR_TEST_WAV must be set');
    exitCode = 2;
    return;
  }

  final lib = RoarLibrary.open();
  final tempDir = await Directory.systemTemp.createTemp('roar_exit_check_');
  try {
    // Exercise ModelStore off-isolate hashing.
    final store = ModelStore(directory: tempDir, library: lib);
    final dummyFile = File('${tempDir.path}/dummy.bin');
    await dummyFile.writeAsBytes(Uint8List(4096));
    store.register(RoarCustomModel(id: 'exit-dummy', path: dummyFile.path));
    await store.verify('exit-dummy');

    // Exercise RoarEngine + DictationSession (both normal finish and cancel).
    final engine = await RoarEngine.load(
      RoarEngineOptions(
        modelPath: modelPath,
        backend: RoarBackend.auto,
        threads: 4,
      ),
      library: lib,
    );
    try {
      final samples = lib.readWav(await File(wavPath).readAsBytes());
      final pcm16 = Int16List(samples.length);
      for (var i = 0; i < samples.length; i++) {
        pcm16[i] = (samples[i].clamp(-1.0, 1.0) * 32767.0).round();
      }

      final s1 = DictationSession(engine: engine, modelId: 'whisperSmall');
      s1.feed(pcm16);
      final res = await s1.finish();
      if (res.text.trim().isEmpty) {
        stderr.writeln('expected non-empty dictation result');
        exitCode = 1;
      }

      final s2 = DictationSession(engine: engine, modelId: 'whisperSmall');
      s2.feed(Int16List.sublistView(pcm16, 0, 1600));
      s2.cancel();
    } finally {
      await engine.dispose();
    }
  } finally {
    if (await tempDir.exists()) {
      await tempDir.delete(recursive: true);
    }
  }
}
