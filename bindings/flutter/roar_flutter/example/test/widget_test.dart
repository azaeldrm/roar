import 'dart:async';

import 'package:flutter_test/flutter_test.dart';
import 'package:roar_flutter/roar_flutter.dart';
import 'package:roar_flutter_example/main.dart';

class _FakePlatform extends RoarAndroidPlatform {
  final StreamController<RoarLevelEvent> levelController =
      StreamController<RoarLevelEvent>.broadcast();
  final StreamController<RoarModelState> modelStateController =
      StreamController<RoarModelState>.broadcast();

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
  Future<List<String>> models() async => const ['whisperSmall'];

  @override
  Future<List<String>> registeredModels() async => const [];

  @override
  Future<bool> npuSupported() async => false;

  @override
  Future<bool> gpuSupported() async => false;

  @override
  Future<bool> vulkanSupported() async => false;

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
  Future<void> start(String model, {String? hints, bool live = false}) async {}

  @override
  Future<RoarHeard?> stop({String? hints}) async => const RoarHeard(
    text: 'hello from test',
    model: 'whisperSmall',
    audioMs: 1200,
    ms: 150,
    waitMs: 0,
    fellBack: false,
    processor: 'CPU',
    route: 'CPU',
  );

  @override
  Future<void> cancel() async {}

  @override
  Future<RoarHeard?> transcribeFile(
    String model,
    String path, {
    String? hints,
  }) async => null;

  @override
  Future<RoarLoadResult?> load(String model) async => null;

  @override
  Future<bool> unload() async => true;

  @override
  Stream<RoarLevelEvent> get levelStream => levelController.stream;

  @override
  Stream<RoarModelState> get modelStateStream => modelStateController.stream;

  void close() {
    levelController.close();
    modelStateController.close();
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
