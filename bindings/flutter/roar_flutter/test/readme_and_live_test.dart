import 'dart:async';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:roar_flutter/roar_flutter.dart';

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
  Future<void> start(
    String model, {
    String? hints,
    bool live = false,
    String? language,
    RoarOptions? options,
  }) async {}

  @override
  Future<TranscribeResult?> stop({String? hints}) async =>
      const TranscribeResult(
        job: 1,
        route: Route.cpu,
        fellBack: false,
        fallbackReason: null,
        hardwareWaitMs: 0.0,
        firstOutputMs: 20.0,
        totalMs: 20.0,
        stopped: false,
        text: 'synthetic',
        routeDetail: 'CPU',
        audioMs: 500,
      );

  @override
  Future<void> cancel({int job = 0}) async {}

  @override
  dynamic noSuchMethod(Invocation invocation) => super.noSuchMethod(invocation);
}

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
    onResult: (result) {
      // Metadata only; never log result.text.
      final _ = (result.totalMs, result.audioMs, result.routeDetail);
    },
    postProcess: (text, hints, result) =>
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
    RoarEngineOptions(modelPath: modelPath, route: Route.auto, threads: 4),
    route: Route.auto,
  );
  try {
    final result = await engine.transcribe(samples);
    return result.text;
  } finally {
    await engine.dispose();
  }
}

void main() {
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

  final modelPath = Platform.environment['ROAR_TEST_MODEL'];
  final wavPath = Platform.environment['ROAR_TEST_WAV'];
  final hasRealModel =
      modelPath != null &&
      modelPath.isNotEmpty &&
      wavPath != null &&
      wavPath.isNotEmpty &&
      File(modelPath).existsSync() &&
      File(wavPath).existsSync();

  test(
    'README transcribeClip runs with real model under flutter test',
    () async {
      final wavBytes = await File(wavPath!).readAsBytes();
      final lib = RoarFlutter.openLibrary();
      final samples = lib.readWav(wavBytes);
      final text = await transcribeClip(modelPath!, samples);
      expect(text.trim(), isNotEmpty);
    },
    skip: hasRealModel
        ? false
        : 'Set ROAR_TEST_MODEL and ROAR_TEST_WAV (plus ROAR_LIB_DIR) to run live model tests.',
  );
}
