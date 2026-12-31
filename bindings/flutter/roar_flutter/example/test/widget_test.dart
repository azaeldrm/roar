import 'dart:async';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:roar_flutter/roar_flutter.dart';
import 'package:roar_flutter_example/main.dart';

class _FakePlatform extends RoarAndroidPlatform {
  final StreamController<RoarLevelEvent> levelController =
      StreamController<RoarLevelEvent>.broadcast();
  final StreamController<RoarModelState> modelStateController =
      StreamController<RoarModelState>.broadcast();
  final StreamController<HardwareEvent> hardwareEventController =
      StreamController<HardwareEvent>.broadcast();

  RoarModelState currentState = const RoarModelState(
    model: 'whisperSmall',
    status: RoarModelStatus.absent,
    percent: 0,
    problem: null,
    bytes: 0,
    size: 1000,
  );

  int downloads = 0;

  @override
  bool get isAvailable => true;

  @override
  Future<bool> isSupported(Route route) async => route == Route.cpu;

  @override
  Future<void> verifyModel(String path) async {}

  @override
  Future<ModelInfo?> load({
    String? model,
    String? path,
    RoarOptions? options,
  }) async => null;

  @override
  Future<bool> unload() async => true;

  @override
  Future<TranscribeResult> transcribe(
    Float32List samples, {
    TranscribeOptions? options,
  }) async => const TranscribeResult(
    job: 1,
    route: Route.cpu,
    fellBack: false,
    fallbackReason: null,
    hardwareWaitMs: 0.0,
    firstOutputMs: 150.0,
    totalMs: 150.0,
    stopped: false,
    text: 'hello from test',
    routeDetail: 'CPU',
    audioMs: 1200,
  );

  @override
  Future<bool> yieldHardware({int timeoutMs = 1000}) async => true;

  @override
  Future<void> resumeHardware() async {}

  @override
  Future<bool> isHardwareYielded() async => false;

  @override
  Future<Route?> currentRoute() async => Route.cpu;

  @override
  Future<ModelInfo?> modelInfo() async => null;

  @override
  Future<List<String>> models() async => const ['whisperSmall'];

  @override
  Future<List<String>> registeredModels() async => const [];

  @override
  Future<RoarModelState> modelState(String model) async => currentState;

  @override
  Future<void> downloadModel(
    String model, {
    RoarDownloadOptions? options,
  }) async {
    downloads++;
    currentState = const RoarModelState(
      model: 'whisperSmall',
      status: RoarModelStatus.ready,
      percent: 100,
      problem: null,
      bytes: 1000,
      size: 1000,
    );
    modelStateController.add(currentState);
  }

  @override
  Future<void> setMobileDataDownloads(bool allow) async {}

  @override
  Future<void> setModelMirror(String id, String? url) async {}

  @override
  Future<void> deleteModel(String model) async {}

  @override
  Future<RoarModelState> registerModel(RoarAndroidCustomModel model) async =>
      currentState;

  @override
  Future<void> unregisterModel(String id) async {}

  @override
  Future<bool> checkMicrophonePermission() async => true;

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
        firstOutputMs: 150.0,
        totalMs: 150.0,
        stopped: false,
        text: 'hello from test',
        routeDetail: 'CPU',
        audioMs: 1200,
      );

  @override
  Future<void> cancel({int job = 0}) async {}

  @override
  Future<TranscribeResult?> transcribeFile(
    String path, {
    String? model,
    String? hints,
    String? language,
    RoarOptions? options,
  }) async => null;

  @override
  Stream<RoarLevelEvent> get levelStream => levelController.stream;

  @override
  Stream<RoarModelState> get modelStateStream => modelStateController.stream;

  @override
  Stream<HardwareEvent> get hardwareEventStream =>
      hardwareEventController.stream;

  void close() {
    levelController.close();
    modelStateController.close();
    hardwareEventController.close();
  }
}

void main() {
  testWidgets('renders non-Android unavailable state without throwing', (
    WidgetTester tester,
  ) async {
    RoarFlutter.isAndroidOverride = false;
    addTearDown(RoarFlutter.resetForTesting);

    await tester.pumpWidget(const RoarExampleApp());
    expect(find.text('Roar Dictation'), findsOneWidget);
    expect(find.text(roarAndroidUnavailableMessage), findsOneWidget);
  });

  testWidgets('supports download, recording level updates, and transcript UI', (
    WidgetTester tester,
  ) async {
    final fake = _FakePlatform();
    addTearDown(fake.close);

    await tester.pumpWidget(RoarExampleApp(platform: fake));
    await tester.pumpAndSettle();

    expect(find.text('Download Model'), findsOneWidget);
    await tester.tap(find.text('Download Model'));
    await tester.pumpAndSettle();
    expect(fake.downloads, equals(1));
    expect(find.text('Download Model'), findsNothing);

    await tester.tap(find.text('Start Dictation'));
    await tester.pumpAndSettle();
    expect(find.text('Stop Dictation'), findsOneWidget);

    fake.levelController.add(const RoarLevelEvent(level: 0.6, ms: 500));
    await tester.pumpAndSettle();
    expect(find.text('Level: 60%  |  0.5s'), findsOneWidget);

    await tester.tap(find.text('Stop Dictation'));
    await tester.pumpAndSettle();
    expect(find.text('hello from test'), findsOneWidget);
    expect(find.text('whisperSmall on CPU (150 ms)'), findsOneWidget);
  });
}
