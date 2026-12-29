import 'dart:async';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:roar_flutter/roar_flutter.dart';

// --- Compiled copy of the README.md fake RoarAndroidPlatform example ---

class _ReadmeFakeRoarPlatform extends RoarAndroidPlatform {
  final levels = StreamController<RoarLevelEvent>.broadcast();
  final states = StreamController<RoarModelState>.broadcast();

  @override
  bool get isAvailable => true;

  @override
  Stream<RoarLevelEvent> get levelStream => levels.stream;

  @override
  Stream<RoarModelState> get modelStateStream => states.stream;

  @override
  Future<RoarModelState> modelState(String model) async => RoarModelState(
    model: model,
    status: RoarModelStatus.ready,
    percent: 100,
    problem: null,
    bytes: 1,
    size: 1,
  );

  @override
  Future<RoarMicrophonePermission> requestMicrophonePermission() async =>
      RoarMicrophonePermission.granted;

  @override
  Future<void> start(String model, {String? hints, bool live = false}) async {}

  @override
  Future<RoarHeard?> stop({String? hints}) async => const RoarHeard(
    text: 'synthetic',
    model: 'whisperSmall',
    audioMs: 500,
    ms: 20,
    waitMs: 0,
    fellBack: false,
    processor: 'CPU',
  );

  @override
  Future<void> cancel() async {}

  @override
  dynamic noSuchMethod(Invocation invocation) => super.noSuchMethod(invocation);
}

// --- Compiled copies of the README.md Dart snippets (ensuring they never go stale) ---

Widget buildDictationCard(void Function(String text) onTranscript) {
  return RoarDictationBuilder(
    model: 'whisperSmall',
    builder: (context, controller) {
      if (!controller.isAvailable) {
        return Text(controller.unavailableReason ?? 'Not available');
      }
      final ready = controller.modelState?.isReady ?? false;
      return Column(
        children: [
          if (!ready)
            GestureDetector(
              onTap: controller.download,
              child: Text('Download (${controller.modelState?.percent ?? 0}%)'),
            ),
          GestureDetector(
            onTap: () async {
              if (controller.status == RoarDictationStatus.idle) {
                await controller.start();
              } else {
                final text = await controller.stop();
                if (text != null) onTranscript(text);
              }
            },
            child: Text(controller.status.name),
          ),
        ],
      );
    },
  );
}

RoarDictationController createController(String Function() getContextHints) {
  return RoarDictationController(
    model: 'whisperSmall',
    hintsBuilder: getContextHints,
    onHeard: (heard) {
      // Metadata only; never log heard.text.
      final _ = (heard.ms, heard.audioMs, heard.route);
    },
    postProcess: (text, hints, heard) =>
        text.replaceAll('roar flutter', 'roar_flutter'),
  );
}

Future<void> manageAndroidModels() async {
  final android = RoarAndroid.instance;
  if (!android.isAvailable) return;

  final recommended = await android.recommendedModel();
  await android.setModelMirror(recommended, null);
  await android.downloadModel(recommended, mobileData: false);

  await android.registerModel(
    const RoarAndroidCustomModel.localPath(
      id: 'custom-whisper',
      family: RoarAndroidModelFamily.whisper,
      path: '/path/to/model.gguf',
    ),
  );
}

Future<String> transcribeClip(String modelPath, Float32List samples) async {
  final engine = await RoarFlutter.loadEngine(
    RoarEngineOptions(
      modelPath: modelPath,
      backend: RoarBackend.auto,
      threads: 4,
    ),
  );
  try {
    final transcript = await engine.transcribeLong(samples);
    return transcript.text;
  } finally {
    await engine.dispose();
  }
}

Future<void> runPrimitivesExample(String modelPath, Uint8List wavBytes) async {
  final lib = RoarFlutter.openLibrary();
  lib.setLogCallback((RoarLogLevel level, String line) {});

  final info = lib.findModel('whisperSmall');
  final samples = lib.readWav(wavBytes);
  final roundTripWav = lib.writeWavPcm16(samples);
  final threads = lib.threadsFor(cores: 4);

  final engine = await RoarFlutter.loadEngine(
    RoarEngineOptions(modelPath: modelPath, threads: threads),
  );
  final token = RoarCancelToken();
  try {
    final res = await engine.transcribeLong(
      samples,
      strict: info.strict,
      hints: 'Kubernetes, PostgreSQL',
      cancelToken: token,
    );
    final _ = (res.text.length, roundTripWav.length);
  } finally {
    await engine.dispose();
    lib.setLogCallback(null);
  }
}

void main() {
  final modelPath = Platform.environment['ROAR_TEST_MODEL'];
  final wavPath = Platform.environment['ROAR_TEST_WAV'];
  final hasRealModel =
      modelPath != null &&
      modelPath.isNotEmpty &&
      wavPath != null &&
      wavPath.isNotEmpty &&
      File(modelPath).existsSync() &&
      File(wavPath).existsSync();

  setUp(() {
    RoarFlutter.resetForTesting();
    RoarAndroidPlatform.resetInstance();
  });

  tearDown(() {
    RoarFlutter.resetForTesting();
    RoarAndroidPlatform.resetInstance();
  });

  testWidgets(
    'README Quick Start widget compiles and renders safely on desktop',
    (WidgetTester tester) async {
      RoarFlutter.isAndroidOverride = false;

      await tester.pumpWidget(
        Directionality(
          textDirection: TextDirection.ltr,
          child: buildDictationCard((_) {}),
        ),
      );
      expect(find.text(roarAndroidUnavailableMessage), findsOneWidget);

      final ctrl = createController(() => 'Roar');
      expect(ctrl.isAvailable, isFalse);
      ctrl.dispose();

      await manageAndroidModels();
    },
  );

  test('README fake RoarAndroidPlatform example runs cleanly', () async {
    final fake = _ReadmeFakeRoarPlatform();
    final controller = RoarDictationController(
      model: 'whisperSmall',
      platform: fake,
    );
    await controller.start();
    fake.levels.add(const RoarLevelEvent(level: 0.5, ms: 100));
    expect(await controller.stop(), 'synthetic');
    controller.dispose();
    await fake.levels.close();
    await fake.states.close();
  });

  test(
    'README transcribeClip & primitives run with real model under flutter test',
    () async {
      final wavBytes = await File(wavPath!).readAsBytes();
      final lib = RoarFlutter.openLibrary();
      expect(lib.abiVersion, equals(roarAbiVersion));
      expect(lib.models.length, equals(6));

      final samples = lib.readWav(wavBytes);
      // Verify updated core split behaviour: empty -> 0 pieces, < 1.1 s -> padded to 17,600.
      final emptyPieces = lib.split(Float32List(0));
      try {
        expect(emptyPieces.length, equals(0));
      } finally {
        emptyPieces.dispose();
      }
      final shortPieces = lib.split(Float32List.sublistView(samples, 0, 4000));
      try {
        expect(shortPieces.length, equals(1));
        expect(
          shortPieces.pieceAt(0).audio.length,
          equals(roarMinPieceSamples),
        );
      } finally {
        shortPieces.dispose();
      }

      // README snippet uses RoarBackend.auto (never hardcoded Vulkan), so it succeeds on CPU-only desktop.
      final text = await transcribeClip(modelPath!, samples);
      expect(text.trim(), isNotEmpty);

      await runPrimitivesExample(modelPath, wavBytes);
    },
    skip: hasRealModel
        ? false
        : 'Set ROAR_TEST_MODEL and ROAR_TEST_WAV (plus ROAR_LIB_DIR) to run live model tests.',
  );

  test(
    'live real-model >30 s looped chunking and repeated cancellation recovery',
    () async {
      final lib = RoarFlutter.openLibrary();
      final wavBytes = await File(wavPath!).readAsBytes();
      final clip = lib.readWav(wavBytes);
      final silence = Float32List(roarSampleRate); // 1.0 s silence

      // Build >30 s audio by looping clip with 1 s silences between copies.
      final totalLen = (clip.length + silence.length) * 3;
      final longFloat = Float32List(totalLen);
      var pos = 0;
      for (var i = 0; i < 3; i++) {
        longFloat.setRange(pos, pos + clip.length, clip);
        pos += clip.length + silence.length;
      }
      expect(longFloat.length, greaterThan(roarMaxPieceSamples));

      final engine = await RoarFlutter.loadEngine(
        RoarEngineOptions(
          modelPath: modelPath!,
          backend: RoarBackend.auto,
          threads: 4,
        ),
      );
      try {
        // 1. Long-form baseline.
        final longRes = await engine.transcribeLong(longFloat);
        expect(longRes.text.trim(), isNotEmpty);
        expect(longRes.timings.totalMs, greaterThan(0));
        expect(longRes.toString(), isNot(contains(longRes.text.trim())));

        // 2. Repeated cancel + recovery rounds (3 rounds with the real model).
        for (var round = 0; round < 3; round++) {
          final token = RoarCancelToken();
          final future = engine.transcribeLong(longFloat, cancelToken: token);
          Future<void>.delayed(const Duration(milliseconds: 50), token.cancel);
          await expectLater(future, throwsA(isA<RoarCancelledException>()));
        }

        // Engine remains usable after repeated cancels; explicit language is returned when used.
        final recovered = await engine.transcribe(clip, language: 'en');
        expect(recovered.text.trim(), isNotEmpty);
        expect(recovered.language, equals('en'));
        expect(recovered.timings.totalMs, greaterThan(0));
      } finally {
        await engine.dispose();
      }
    },
    skip: hasRealModel
        ? false
        : 'Set ROAR_TEST_MODEL and ROAR_TEST_WAV (plus ROAR_LIB_DIR) to run live model tests.',
  );
}
