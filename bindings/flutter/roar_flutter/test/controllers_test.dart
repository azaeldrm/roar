import 'dart:async';
import 'dart:typed_data';

import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:roar_flutter/roar_flutter.dart';

class FakeRoarAndroidPlatform extends RoarAndroidPlatform {
  FakeRoarAndroidPlatform({this.available = true});

  final bool available;
  final StreamController<RoarLevelEvent> levelController =
      StreamController<RoarLevelEvent>.broadcast();
  final StreamController<RoarTranscriptEvent> transcriptController =
      StreamController<RoarTranscriptEvent>.broadcast();
  final StreamController<RoarModelState> modelStateController =
      StreamController<RoarModelState>.broadcast();
  final StreamController<HardwareEvent> hardwareEventController =
      StreamController<HardwareEvent>.broadcast();

  final List<String> callLog = <String>[];
  List<String> catalogModels = const [
    'whisper',
    'whisperSmall',
    'nano',
    'cohere2b',
    'parakeetUltra',
    'parakeet110m',
  ];
  final Map<String, RoarModelState> states = <String, RoarModelState>{
    'whisper': const RoarModelState(
      model: 'whisper',
      status: RoarModelStatus.absent,
      percent: 0,
      problem: null,
      bytes: 0,
      size: 1000,
    ),
    'whisperSmall': const RoarModelState(
      model: 'whisperSmall',
      status: RoarModelStatus.ready,
      percent: 100,
      problem: null,
      bytes: 500,
      size: 500,
    ),
    'nano': const RoarModelState(
      model: 'nano',
      status: RoarModelStatus.absent,
      percent: 0,
      problem: null,
      bytes: 0,
      size: 600,
    ),
    'cohere2b': const RoarModelState(
      model: 'cohere2b',
      status: RoarModelStatus.absent,
      percent: 0,
      problem: null,
      bytes: 0,
      size: 2000,
    ),
    'parakeetUltra': const RoarModelState(
      model: 'parakeetUltra',
      status: RoarModelStatus.absent,
      percent: 0,
      problem: null,
      bytes: 0,
      size: 700,
    ),
    'parakeet110m': const RoarModelState(
      model: 'parakeet110m',
      status: RoarModelStatus.absent,
      percent: 0,
      problem: null,
      bytes: 0,
      size: 100,
    ),
  };

  RoarMicrophonePermission permissionResult = RoarMicrophonePermission.granted;
  Completer<void>? startGate;
  final List<Completer<void>> startGates = <Completer<void>>[];
  Completer<TranscribeResult?>? stopGate;
  Object? startError;
  Object? stopError;
  Object? downloadError;
  bool nativeRecordingActive = false;
  final List<String> nativeEvents = <String>[];

  TranscribeResult? nextResult = const TranscribeResult(
    job: 1,
    route: Route.cpu,
    fellBack: false,
    fallbackReason: null,
    hardwareWaitMs: 0.0,
    firstOutputMs: 120.0,
    totalMs: 120.0,
    stopped: false,
    text: 'sample dictated text',
    routeDetail: 'CPU',
    audioMs: 1500,
  );

  final List<String?> startHintsSeen = <String?>[];
  final List<bool> startLiveSeen = <bool>[];
  final List<String?> stopHintsSeen = <String?>[];
  int startCalls = 0;
  int stopCalls = 0;
  int cancelCalls = 0;
  int permissionCalls = 0;
  int downloadCalls = 0;
  int deleteCalls = 0;
  bool? mobileDataSetting;
  bool modelStateListenerAttachedAtMobileDataSync = false;

  @override
  bool get isAvailable => available;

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
  }) async => nextResult!;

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
  Future<List<String>> models() async {
    callLog.add('models');
    return catalogModels;
  }

  @override
  Future<List<String>> registeredModels() async => const [];

  @override
  Future<RoarModelState> modelState(String model) async {
    callLog.add('modelState:$model');
    return states[model] ??
        RoarModelState(
          model: model,
          status: RoarModelStatus.absent,
          percent: 0,
          problem: null,
          bytes: 0,
          size: 0,
        );
  }

  @override
  Future<void> downloadModel(
    String model, {
    RoarDownloadOptions? options,
  }) async {
    callLog.add('downloadModel:$model');
    downloadCalls++;
    if (downloadError != null) throw downloadError!;
  }

  @override
  Future<void> setMobileDataDownloads(bool allow) async {
    callLog.add('setMobileDataDownloads:$allow');
    mobileDataSetting = allow;
    modelStateListenerAttachedAtMobileDataSync =
        modelStateController.hasListener;
  }

  @override
  Future<void> setModelMirror(String id, String? url) async {}

  @override
  Future<void> deleteModel(String model) async {
    callLog.add('deleteModel:$model');
    deleteCalls++;
    states[model] = RoarModelState(
      model: model,
      status: RoarModelStatus.absent,
      percent: 0,
      problem: null,
      bytes: 0,
      size: states[model]?.size ?? 0,
    );
  }

  @override
  Future<RoarModelState> registerModel(RoarAndroidCustomModel model) async {
    return RoarModelState(
      model: model.id,
      status: RoarModelStatus.ready,
      percent: 100,
      problem: null,
      bytes: 10,
      size: 10,
    );
  }

  @override
  Future<void> unregisterModel(String id) async {}

  @override
  Future<bool> checkMicrophonePermission() async =>
      permissionResult == RoarMicrophonePermission.granted;

  @override
  Future<RoarMicrophonePermission> requestMicrophonePermission() async {
    callLog.add('requestMicrophonePermission');
    permissionCalls++;
    return permissionResult;
  }

  @override
  Future<void> start(
    String model, {
    String? hints,
    bool live = false,
    String? language,
    RoarOptions? options,
  }) async {
    final idx = ++startCalls;
    callLog.add('start:$model');
    nativeEvents.add('start#$idx:begin');
    startHintsSeen.add(hints);
    startLiveSeen.add(live);
    final gate = startGates.isNotEmpty ? startGates.removeAt(0) : startGate;
    if (identical(gate, startGate)) {
      startGate = null;
    }
    if (gate != null) {
      try {
        await gate.future;
      } catch (_) {
        nativeEvents.add('start#$idx:error');
        rethrow;
      }
    }
    if (startError != null) {
      nativeEvents.add('start#$idx:error');
      throw startError!;
    }
    nativeRecordingActive = true;
    nativeEvents.add('start#$idx:done');
  }

  @override
  Future<TranscribeResult?> stop({String? hints}) async {
    callLog.add('stop');
    stopCalls++;
    stopHintsSeen.add(hints);
    nativeRecordingActive = false;
    nativeEvents.add('stop#$stopCalls');
    final gate = stopGate;
    if (gate != null) {
      stopGate = null;
      return gate.future;
    }
    if (stopError != null) throw stopError!;
    return nextResult;
  }

  @override
  Future<void> cancel({int job = 0}) async {
    callLog.add('cancel');
    cancelCalls++;
    nativeRecordingActive = false;
    nativeEvents.add('cancel#$cancelCalls');
  }

  @override
  Future<TranscribeResult?> transcribeFile(
    String path, {
    String? model,
    String? hints,
    String? language,
    RoarOptions? options,
  }) async => nextResult;

  @override
  Stream<RoarLevelEvent> get levelStream => levelController.stream;

  @override
  Stream<RoarTranscriptEvent> get transcriptStream =>
      transcriptController.stream;

  @override
  Stream<RoarModelState> get modelStateStream => modelStateController.stream;

  @override
  Stream<HardwareEvent> get hardwareEventStream =>
      hardwareEventController.stream;

  Future<void> close() async {
    await levelController.close();
    await transcriptController.close();
    await modelStateController.close();
    await hardwareEventController.close();
  }
}

void main() {
  group('RoarDictationController (Draft 7)', () {
    test(
      'checks model readiness before prompting for microphone permission',
      () async {
        final fake = FakeRoarAndroidPlatform();
        addTearDown(fake.close);

        final controller = RoarDictationController(
          model: 'whisper',
          platform: fake,
        );
        addTearDown(controller.dispose);

        await controller.start();

        expect(controller.status, equals(RoarDictationStatus.idle));
        expect(
          controller.error?.modelStoreCode,
          equals(ModelStoreErrorCode.noModel),
        );
        expect(fake.permissionCalls, equals(0));
        expect(fake.startCalls, equals(0));
      },
    );

    test(
      'handles denied, permanentlyDenied, and noActivity permission outcomes',
      () async {
        final fake = FakeRoarAndroidPlatform();
        addTearDown(fake.close);

        final controller = RoarDictationController(
          model: 'whisperSmall',
          platform: fake,
        );
        addTearDown(controller.dispose);

        for (final perm in [
          RoarMicrophonePermission.denied,
          RoarMicrophonePermission.permanentlyDenied,
          RoarMicrophonePermission.noActivity,
        ]) {
          fake.permissionResult = perm;
          await controller.start();
          expect(controller.status, equals(RoarDictationStatus.idle));
          expect(controller.lastPermissionStatus, equals(perm));
          expect(controller.error?.kind, equals(ErrorKind.permission));
          expect(fake.startCalls, equals(0));
        }
      },
    );

    test(
      'full dictation lifecycle with dynamic hints, level updates, onResult, and postProcess',
      () async {
        final fake = FakeRoarAndroidPlatform();
        addTearDown(fake.close);

        var hintPhase = 'initial';
        TranscribeResult? callbackResult;
        final statuses = <RoarDictationStatus>[];

        final controller = RoarDictationController(
          model: 'whisperSmall',
          hintsBuilder: () => 'ctx-$hintPhase',
          onResult: (r) => callbackResult = r,
          postProcess: (text, hints, res) => '$text [$hints]',
          platform: fake,
        );
        addTearDown(controller.dispose);
        controller.addListener(() {
          if (statuses.isEmpty || statuses.last != controller.status) {
            statuses.add(controller.status);
          }
        });

        await controller.start();
        expect(controller.status, equals(RoarDictationStatus.recording));
        expect(fake.startHintsSeen, equals(['ctx-initial']));

        fake.levelController.add(const RoarLevelEvent(level: 0.45, ms: 300));
        await Future<void>.delayed(Duration.zero);
        expect(controller.level, equals(0.45));
        expect(controller.elapsedMs, equals(300));

        hintPhase = 'updated';
        final text = await controller.stop();

        expect(text, equals('sample dictated text [ctx-updated]'));
        expect(fake.stopHintsSeen, equals(['ctx-updated']));
        expect(callbackResult?.routeDetail, equals('CPU'));
        expect(controller.status, equals(RoarDictationStatus.idle));
        expect(
          statuses,
          equals([
            RoarDictationStatus.starting,
            RoarDictationStatus.recording,
            RoarDictationStatus.transcribing,
            RoarDictationStatus.idle,
          ]),
        );
      },
    );

    test('blank transcript reports ErrorKind.input', () async {
      final fake = FakeRoarAndroidPlatform();
      addTearDown(fake.close);
      fake.nextResult = const TranscribeResult(
        job: 2,
        route: Route.cpu,
        fellBack: false,
        fallbackReason: null,
        hardwareWaitMs: 0.0,
        firstOutputMs: 50.0,
        totalMs: 50.0,
        stopped: false,
        text: '   ',
        routeDetail: 'CPU',
        audioMs: 400,
      );

      final controller = RoarDictationController(
        model: 'whisperSmall',
        platform: fake,
      );
      addTearDown(controller.dispose);

      await controller.start();
      expect(await controller.stop(), isNull);
      expect(controller.error?.kind, equals(ErrorKind.input));
    });

    test('two controllers never steal or cancel each other recording', () async {
      final fake = FakeRoarAndroidPlatform();
      addTearDown(fake.close);

      final a = RoarDictationController(model: 'whisperSmall', platform: fake);
      final b = RoarDictationController(model: 'whisperSmall', platform: fake);
      addTearDown(a.dispose);
      addTearDown(b.dispose);

      await a.start();
      expect(a.status, equals(RoarDictationStatus.recording));

      await b.start();
      expect(b.status, equals(RoarDictationStatus.idle));
      expect(b.error?.kind, equals(ErrorKind.engineBusy));
      expect(b.error?.retryable, isTrue);

      b.cancel();
      b.dispose();
      expect(fake.cancelCalls, equals(0));
      expect(await a.stop(), equals('sample dictated text'));
    });

    test(
      'stale start resolving after cancel and second start cancels first before starting second',
      () async {
        final fake = FakeRoarAndroidPlatform();
        addTearDown(fake.close);

        final gate1 = Completer<void>();
        final gate2 = Completer<void>();
        fake.startGates.addAll([gate1, gate2]);

        final c = RoarDictationController(
          model: 'whisperSmall',
          platform: fake,
        );
        addTearDown(c.dispose);

        final s1 = c.start();
        await Future<void>.delayed(Duration.zero);
        c.cancel();

        final s2 = c.start();
        await Future<void>.delayed(Duration.zero);
        expect(fake.startCalls, equals(1));

        gate1.complete();
        await s1;
        await Future<void>.delayed(Duration.zero);
        gate2.complete();
        await s2;

        expect(
          fake.nativeEvents,
          equals([
            'start#1:begin',
            'start#1:done',
            'cancel#1',
            'start#2:begin',
            'start#2:done',
          ]),
        );
        expect(await c.stop(), equals('sample dictated text'));
      },
    );

    test('non-Android reports unavailable with ErrorKind.invalidUse', () async {
      final fake = FakeRoarAndroidPlatform(available: false);
      addTearDown(fake.close);

      final controller = RoarDictationController(
        model: 'whisperSmall',
        platform: fake,
      );
      addTearDown(controller.dispose);

      expect(controller.isAvailable, isFalse);
      await controller.start();
      expect(controller.error?.kind, equals(ErrorKind.invalidUse));
      expect(fake.callLog, isEmpty);
    });
  });

  group('RoarModelStatesController', () {
    test(
      'subscribes before syncing mobile data and ignores custom models',
      () async {
        final fake = FakeRoarAndroidPlatform();
        addTearDown(fake.close);

        final controller = RoarModelStatesController(
          allowMobileData: true,
          platform: fake,
        );
        addTearDown(controller.dispose);
        await Future<void>.delayed(Duration.zero);
        await Future<void>.delayed(Duration.zero);

        expect(fake.modelStateListenerAttachedAtMobileDataSync, isTrue);
        expect(fake.mobileDataSetting, isTrue);
        expect(controller.states?.keys.length, equals(6));

        fake.modelStateController.add(
          const RoarModelState(
            model: 'my-custom-model',
            status: RoarModelStatus.ready,
            percent: 100,
            problem: null,
            bytes: 100,
            size: 100,
          ),
        );
        await Future<void>.delayed(Duration.zero);
        expect(controller.states!.containsKey('my-custom-model'), isFalse);

        await controller.download('whisper');
        expect(fake.downloadCalls, equals(1));
        await controller.deleteModel('whisperSmall');
        expect(fake.deleteCalls, equals(1));
      },
    );
  });

  group('RoarDictationBuilder', () {
    testWidgets('live mode updates committed and partial via builder', (
      WidgetTester tester,
    ) async {
      final fake = FakeRoarAndroidPlatform();
      addTearDown(fake.close);
      late RoarDictationController captured;

      await tester.pumpWidget(
        Directionality(
          textDirection: TextDirection.ltr,
          child: RoarDictationBuilder(
            model: 'whisperSmall',
            live: true,
            platform: fake,
            builder: (context, controller) {
              captured = controller;
              return Text('${controller.committed}|${controller.partial}');
            },
          ),
        ),
      );

      await captured.start();
      fake.transcriptController.add(
        const RoarTranscriptEvent(committed: 'Hello', partial: ' there'),
      );
      await tester.pump();
      expect(find.text('Hello| there'), findsOneWidget);

      fake.nextResult = const TranscribeResult(
        job: 3,
        route: Route.cpu,
        fellBack: false,
        fallbackReason: null,
        hardwareWaitMs: 0.0,
        firstOutputMs: 80.0,
        totalMs: 80.0,
        stopped: false,
        text: 'Hello there friend.',
        routeDetail: 'CPU',
        audioMs: 1200,
      );
      expect(await captured.stop(), equals('Hello there friend.'));
      await tester.pump();
      expect(find.text('Hello there friend.|'), findsOneWidget);

      await tester.pumpWidget(const SizedBox.shrink());
      expect(captured.isDisposed, isTrue);
    });
  });
}
