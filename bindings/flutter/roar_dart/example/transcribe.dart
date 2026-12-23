import 'dart:io';

import 'package:roar_dart/roar_dart.dart';

/// CLI example: transcribes a 16 kHz mono WAV file and optionally writes the
/// transcript to a caller-named output file.
///
/// Never prints spoken words to stdout or stderr.
///
/// Usage:
///   dart run example/transcribe.dart [model.gguf] [audio.wav] [output.txt]
///
/// If model and audio arguments are omitted, falls back to `ROAR_TEST_MODEL`
/// and `ROAR_TEST_WAV`.
Future<void> main(List<String> args) async {
  final modelPath = args.isNotEmpty
      ? args[0]
      : Platform.environment['ROAR_TEST_MODEL'];
  final wavPath = args.length > 1
      ? args[1]
      : Platform.environment['ROAR_TEST_WAV'];
  final outputPath = args.length > 2 ? args[2] : null;

  if (modelPath == null ||
      modelPath.isEmpty ||
      wavPath == null ||
      wavPath.isEmpty) {
    stderr.writeln(
      'Usage: dart run example/transcribe.dart <model.gguf> <audio.wav> [output.txt]\n'
      'Or set ROAR_TEST_MODEL and ROAR_TEST_WAV.',
    );
    exitCode = 64;
    return;
  }

  final transcript = await transcribeFile(
    wavPath,
    modelPath: modelPath,
    threads: 4,
  );

  final words = transcript.text
      .trim()
      .split(RegExp(r'\s+'))
      .where((w) => w.isNotEmpty)
      .length;
  stderr.writeln(
    'total_ms=${transcript.timings.totalMs.toStringAsFixed(1)} '
    'language=${transcript.language ?? 'unknown'} '
    'words=$words',
  );

  if (outputPath != null && outputPath.isNotEmpty) {
    await File(outputPath).writeAsString('${transcript.text}\n');
  }
}
