import 'dart:async';

import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:roar_flutter/roar_flutter.dart';

class FakeRoarAndroidPlatform extends RoarAndroidPlatform {
  FakeRoarAndroidPlatform({this.available = true});

  final bool available;
  final StreamController<RoarLevelEvent> levelController =
      StreamController<RoarLevelEvent>.broadcast();
  final StreamController<RoarModelState> modelStateController =
      StreamController<RoarModelState>.broadcast();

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
  Completer<RoarModelState>? modelStateGate;
  Completer<RoarMicrophonePermission>? permissionGate;
  Completer<void>? startGate;
  final List<Completer<void>> startGates = <Completer<void>>[];
  Completer<RoarHeard?>? stopGate;
  Object? startError;
  Object? stopError;
  Object? downloadError;
  bool nativeRecordingActive = false;
  final List<String> nativeEvents = <String>[];

  RoarHeard? nextHeard = const RoarHeard(
    text: 'sample dictated text',
    model: 'whisperSmall',
    audioMs: 1500,
    ms: 120,
    waitMs: 0,
    fellBack: false,
    processor: 'CPU',
    route: 'CPU',
  );

  final List<String?> startHintsSeen = <String?>[];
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
  Future<List<String>> models() async {
    callLog.add('models');
    return catalogModels;
  }

  @override
  Future<List<String>> registeredModels() async => const [];

  @override
  Future<bool> npuSupported() async => false;

  @override
  Future<bool> gpuSupported() async => false;

  @override
  Future<bool> vulkanSupported() async => false;

  @override
  Future<RoarModelState> modelState(String model) async {
    callLog.add('modelState:$model');
    final gate = modelStateGate;
    if (gate != null) {
      modelStateGate = null;
      return gate.future;
    }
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
    final gate = permissionGate;
    if (gate != null) {
      permissionGate = null;
      return gate.future;
    }
    return permissionResult;
  }

  @override
  Future<void> start(String model, {String? hints}) async {
    final idx = ++startCalls;
    callLog.add('start:$model');
    nativeEvents.add('start#$idx:begin');
    startHintsSeen.add(hints);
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
  Future<RoarHeard?> stop({String? hints}) async {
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
    return nextHeard;
  }

  @override
  Future<void> cancel() async {
    callLog.add('cancel');
    cancelCalls++;
    nativeRecordingActive = false;
    nativeEvents.add('cancel#$cancelCalls');
  }

  @override
  Future<RoarHeard?> transcribeFile(
    String model,
    String path, {
    String? hints,
  }) async => nextHeard;

  @override
  Future<RoarLoadResult?> load(String model) async => null;

  @override
  Future<bool> unload() async => true;

  @override
  Stream<RoarLevelEvent> get levelStream => levelController.stream;

  @override
  Stream<RoarModelState> get modelStateStream => modelStateController.stream;

  Future<void> close() async {
    await levelController.close();
    await modelStateController.close();
  }
}

void main() {
  group('RoarDictationController', () {
    test(
      'checks model readiness before prompting for microphone permission',
      () async {
        final fake = FakeRoarAndroidPlatform();
        addTearDown(fake.close);

        final controller = RoarDictationController(
          model: 'whisper', // absent
          platform: fake,
        );
        addTearDown(controller.dispose);

        await controller.start();

        expect(controller.status, equals(RoarDictationStatus.idle));
        expect(controller.error?.code, equals(RoarVoiceErrorCode.noModel));
        expect(
          controller.error?.message,
          equals(roarVoiceErrorLines[RoarVoiceErrorCode.noModel]),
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
          expect(controller.error?.code, equals(RoarVoiceErrorCode.permission));
          expect(fake.startCalls, equals(0));
        }
      },
    );

    test(
      'full dictation lifecycle with dynamic hints, level updates, onHeard, and postProcess',
      () async {
        final fake = FakeRoarAndroidPlatform();
        addTearDown(fake.close);

        var hintPhase = 'initial';
        RoarHeard? heardCallbackValue;
        final statuses = <RoarDictationStatus>[];

        final controller = RoarDictationController(
          model: 'whisperSmall',
          hintsBuilder: () => 'ctx-$hintPhase',
          onHeard: (h) => heardCallbackValue = h,
          postProcess: (text, hints, heard) => '$text [$hints]',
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
        expect(heardCallbackValue?.model, equals('whisperSmall'));
        expect(controller.status, equals(RoarDictationStatus.idle));
        expect(controller.level, equals(0.0));
        expect(controller.elapsedMs, equals(0));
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

    test('start is ignored unless idle', () async {
      final fake = FakeRoarAndroidPlatform();
      addTearDown(fake.close);
      final startGate = Completer<void>();
      fake.startGate = startGate;

      final controller = RoarDictationController(
        model: 'whisperSmall',
        platform: fake,
      );
      addTearDown(controller.dispose);

      final firstStart = controller.start();
      await Future<void>.delayed(Duration.zero);
      expect(controller.status, equals(RoarDictationStatus.starting));

      // Ignored during starting.
      await controller.start();
      expect(fake.startCalls, equals(1));

      startGate.complete();
      await firstStart;
      expect(controller.status, equals(RoarDictationStatus.recording));

      // Ignored during recording.
      await controller.start();
      expect(fake.startCalls, equals(1));

      // Ignored during transcribing.
      final stopGate = Completer<RoarHeard?>();
      fake.stopGate = stopGate;
      final stopFuture = controller.stop();
      expect(controller.status, equals(RoarDictationStatus.transcribing));
      await controller.start();
      expect(fake.startCalls, equals(1));

      stopGate.complete(fake.nextHeard);
      await stopFuture;
      expect(controller.status, equals(RoarDictationStatus.idle));
    });

    test(
      'stop while starting cancels cleanly and drops late start resolution',
      () async {
        final fake = FakeRoarAndroidPlatform();
        addTearDown(fake.close);

        final startGate = Completer<void>();
        fake.startGate = startGate;

        final controller = RoarDictationController(
          model: 'whisperSmall',
          platform: fake,
        );
        addTearDown(controller.dispose);

        final startFuture = controller.start();
        await Future<void>.delayed(Duration.zero);
        expect(controller.status, equals(RoarDictationStatus.starting));
        expect(fake.startCalls, equals(1));

        final stoppedText = await controller.stop();
        expect(stoppedText, isNull);
        expect(controller.status, equals(RoarDictationStatus.idle));

        // Late start completion must be dropped, cancelled cleanly, and leave no recording active.
        startGate.complete();
        await startFuture;
        await Future<void>.delayed(Duration.zero);
        expect(controller.status, equals(RoarDictationStatus.idle));
        expect(fake.cancelCalls, equals(1));
        expect(fake.nativeRecordingActive, isFalse);
      },
    );

    test('stale stop answer and error after cancel are dropped', () async {
      final fake = FakeRoarAndroidPlatform();
      addTearDown(fake.close);

      var onHeardCount = 0;
      final controller = RoarDictationController(
        model: 'whisperSmall',
        onHeard: (_) => onHeardCount++,
        platform: fake,
      );
      addTearDown(controller.dispose);

      await controller.start();
      final stopGate = Completer<RoarHeard?>();
      fake.stopGate = stopGate;

      final stopFuture = controller.stop();
      expect(controller.status, equals(RoarDictationStatus.transcribing));

      controller.cancel();
      expect(controller.status, equals(RoarDictationStatus.idle));

      stopGate.complete(fake.nextHeard);
      expect(await stopFuture, isNull);
      expect(onHeardCount, equals(0));
      expect(controller.error, isNull);
    });

    test('blank transcript reports silent error', () async {
      final fake = FakeRoarAndroidPlatform();
      addTearDown(fake.close);
      fake.nextHeard = const RoarHeard(
        text: '   ',
        model: 'whisperSmall',
        audioMs: 400,
        ms: 50,
        waitMs: 0,
        fellBack: false,
        processor: 'CPU',
      );

      final controller = RoarDictationController(
        model: 'whisperSmall',
        platform: fake,
      );
      addTearDown(controller.dispose);

      await controller.start();
      expect(await controller.stop(), isNull);
      expect(controller.error?.code, equals(RoarVoiceErrorCode.silent));
      expect(
        controller.error?.message,
        equals(roarVoiceErrorLines[RoarVoiceErrorCode.silent]),
      );
    });

    test(
      'dispose cancels only its own recording and never notifies after dispose',
      () async {
        final fake = FakeRoarAndroidPlatform();
        addTearDown(fake.close);

        // 1. Disposing an idle controller does NOT call platform.cancel().
        final idleController = RoarDictationController(
          model: 'whisperSmall',
          platform: fake,
        );
        var idleNotificationsAfterDispose = 0;
        idleController.addListener(() {
          if (idleController.isDisposed) idleNotificationsAfterDispose++;
        });
        idleController.dispose();
        expect(fake.cancelCalls, equals(0));

        // 2. Disposing an active controller cancels native and never notifies after dispose.
        final activeController = RoarDictationController(
          model: 'whisperSmall',
          platform: fake,
        );
        var notificationsAfterDispose = 0;
        activeController.addListener(() {
          if (activeController.isDisposed) notificationsAfterDispose++;
        });

        await activeController.start();
        final stopGate = Completer<RoarHeard?>();
        fake.stopGate = stopGate;
        final stopFuture = activeController.stop();

        activeController.dispose();
        expect(fake.cancelCalls, equals(1));

        // Late events/futures must not notify or throw.
        fake.levelController.add(const RoarLevelEvent(level: 0.9, ms: 900));
        fake.modelStateController.add(
          const RoarModelState(
            model: 'whisperSmall',
            status: RoarModelStatus.absent,
            percent: 0,
            problem: null,
            bytes: 0,
            size: 500,
          ),
        );
        stopGate.complete(fake.nextHeard);
        expect(await stopFuture, isNull);
        await Future<void>.delayed(Duration.zero);

        expect(idleNotificationsAfterDispose, equals(0));
        expect(notificationsAfterDispose, equals(0));
      },
    );

    test('two controllers never steal or cancel each other recording', () async {
      final fake = FakeRoarAndroidPlatform();
      addTearDown(fake.close);

      final a = RoarDictationController(model: 'whisperSmall', platform: fake);
      final b = RoarDictationController(model: 'whisperSmall', platform: fake);
      addTearDown(a.dispose);
      addTearDown(b.dispose);

      // A starts recording.
      await a.start();
      expect(a.status, equals(RoarDictationStatus.recording));
      expect(fake.startCalls, equals(1));

      // B tries to start while A is recording: blocked, does NOT call native start/cancel.
      await b.start();
      expect(b.status, equals(RoarDictationStatus.idle));
      expect(b.error?.code, equals(RoarVoiceErrorCode.mic));
      expect(fake.startCalls, equals(1));
      expect(fake.cancelCalls, equals(0));
      expect(a.status, equals(RoarDictationStatus.recording));

      // Level updates reach A only, never B.
      fake.levelController.add(const RoarLevelEvent(level: 0.8, ms: 400));
      await Future<void>.delayed(Duration.zero);
      expect(a.level, equals(0.8));
      expect(b.level, equals(0.0));

      // B cancel, stop, and dispose must NEVER cancel A.
      b.cancel();
      expect(await b.stop(), isNull);
      b.dispose();
      expect(fake.cancelCalls, equals(0));
      expect(a.status, equals(RoarDictationStatus.recording));

      // A finishes cleanly; now a new controller C can acquire and record.
      expect(await a.stop(), equals('sample dictated text'));
      expect(a.status, equals(RoarDictationStatus.idle));

      final c = RoarDictationController(model: 'whisperSmall', platform: fake);
      addTearDown(c.dispose);
      await c.start();
      expect(c.status, equals(RoarDictationStatus.recording));
      expect(fake.startCalls, equals(2));
      expect(await c.stop(), equals('sample dictated text'));
    });

    test(
      'stale start from controller A resolving after controller B started is cancelled before B starts',
      () async {
        final fake = FakeRoarAndroidPlatform();
        addTearDown(fake.close);

        final aStartGate = Completer<void>();
        final bStartGate = Completer<void>();
        fake.startGates.addAll([aStartGate, bStartGate]);

        final a = RoarDictationController(
          model: 'whisperSmall',
          platform: fake,
        );
        final b = RoarDictationController(
          model: 'whisperSmall',
          platform: fake,
        );
        addTearDown(a.dispose);
        addTearDown(b.dispose);

        final aStart = a.start();
        await Future<void>.delayed(Duration.zero);
        expect(a.status, equals(RoarDictationStatus.starting));
        expect(fake.startCalls, equals(1));

        // Cancel A mid-start: UI returns to idle immediately.
        a.cancel();
        expect(a.status, equals(RoarDictationStatus.idle));

        // B starts while A's native start is still pending.
        final bStart = b.start();
        await Future<void>.delayed(Duration.zero);
        expect(b.status, equals(RoarDictationStatus.starting));
        // B must NOT reach native until A's start settles and cancels.
        expect(fake.startCalls, equals(1));

        // Complete A's late start -> A's cleanup cancel runs -> then B's start runs.
        aStartGate.complete();
        await aStart;
        await Future<void>.delayed(Duration.zero);
        expect(fake.startCalls, equals(2));
        expect(fake.cancelCalls, equals(1));

        bStartGate.complete();
        await bStart;
        expect(a.status, equals(RoarDictationStatus.idle));
        expect(b.status, equals(RoarDictationStatus.recording));
        expect(fake.nativeRecordingActive, isTrue);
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

        // B receives levels cleanly and stops with no leaked native recording.
        fake.levelController.add(const RoarLevelEvent(level: 0.7, ms: 250));
        await Future<void>.delayed(Duration.zero);
        expect(b.level, equals(0.7));
        expect(a.level, equals(0.0));
        expect(await b.stop(), equals('sample dictated text'));
        expect(fake.nativeRecordingActive, isFalse);
      },
    );

    test(
      'start -> cancel -> start on one controller cancels first before starting second',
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
        expect(c.status, equals(RoarDictationStatus.starting));

        c.cancel();
        expect(c.status, equals(RoarDictationStatus.idle));

        final s2 = c.start();
        await Future<void>.delayed(Duration.zero);
        expect(c.status, equals(RoarDictationStatus.starting));
        expect(fake.startCalls, equals(1));

        gate1.complete();
        await s1;
        await Future<void>.delayed(Duration.zero);
        expect(fake.startCalls, equals(2));

        gate2.complete();
        await s2;

        expect(c.status, equals(RoarDictationStatus.recording));
        expect(fake.nativeRecordingActive, isTrue);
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

        fake.levelController.add(const RoarLevelEvent(level: 0.55, ms: 300));
        await Future<void>.delayed(Duration.zero);
        expect(c.level, equals(0.55));
        expect(c.elapsedMs, equals(300));

        expect(await c.stop(), equals('sample dictated text'));
        expect(fake.nativeRecordingActive, isFalse);
      },
    );

    test(
      'start -> stop -> start on one controller cancels first before starting second',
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
        expect(await c.stop(), isNull);
        expect(c.status, equals(RoarDictationStatus.idle));

        final s2 = c.start();
        await Future<void>.delayed(Duration.zero);
        expect(c.status, equals(RoarDictationStatus.starting));
        expect(fake.startCalls, equals(1));

        gate1.complete();
        await s1;
        await Future<void>.delayed(Duration.zero);
        gate2.complete();
        await s2;

        expect(c.status, equals(RoarDictationStatus.recording));
        expect(fake.nativeRecordingActive, isTrue);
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

        fake.levelController.add(const RoarLevelEvent(level: 0.42, ms: 200));
        await Future<void>.delayed(Duration.zero);
        expect(c.level, equals(0.42));

        expect(await c.stop(), equals('sample dictated text'));
        expect(fake.nativeRecordingActive, isFalse);
      },
    );

    test(
      'dispose mid-start then another controller starts cleanly without leaks',
      () async {
        final fake = FakeRoarAndroidPlatform();
        addTearDown(fake.close);

        final gate1 = Completer<void>();
        final gate2 = Completer<void>();
        fake.startGates.addAll([gate1, gate2]);

        final a = RoarDictationController(
          model: 'whisperSmall',
          platform: fake,
        );
        var aNotifiedAfterDispose = 0;
        a.addListener(() {
          if (a.isDisposed) aNotifiedAfterDispose++;
        });

        final b = RoarDictationController(
          model: 'whisperSmall',
          platform: fake,
        );
        addTearDown(b.dispose);

        final s1 = a.start();
        await Future<void>.delayed(Duration.zero);
        a.dispose();

        final s2 = b.start();
        await Future<void>.delayed(Duration.zero);
        expect(fake.startCalls, equals(1));

        gate1.complete();
        await s1;
        await Future<void>.delayed(Duration.zero);
        gate2.complete();
        await s2;

        expect(aNotifiedAfterDispose, equals(0));
        expect(b.status, equals(RoarDictationStatus.recording));
        expect(fake.nativeRecordingActive, isTrue);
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

        fake.levelController.add(const RoarLevelEvent(level: 0.65, ms: 150));
        await Future<void>.delayed(Duration.zero);
        expect(b.level, equals(0.65));

        expect(await b.stop(), equals('sample dictated text'));
        expect(fake.nativeRecordingActive, isFalse);
      },
    );

    test(
      'first start failing late after cancel and second start does not disturb second recording',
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

        gate1.completeError(
          const RoarVoiceError(RoarVoiceErrorCode.mic, 'mic busy'),
        );
        await s1;
        await Future<void>.delayed(Duration.zero);
        gate2.complete();
        await s2;

        // Run 2 survives with no leaked error from Run 1 and no spurious cancel.
        expect(c.status, equals(RoarDictationStatus.recording));
        expect(c.error, isNull);
        expect(fake.cancelCalls, equals(0));
        expect(fake.nativeRecordingActive, isTrue);
        expect(
          fake.nativeEvents,
          equals([
            'start#1:begin',
            'start#1:error',
            'start#2:begin',
            'start#2:done',
          ]),
        );

        fake.levelController.add(const RoarLevelEvent(level: 0.88, ms: 500));
        await Future<void>.delayed(Duration.zero);
        expect(c.level, equals(0.88));

        expect(await c.stop(), equals('sample dictated text'));
        expect(fake.nativeRecordingActive, isFalse);
      },
    );

    test(
      'hintsBuilder throwing in start cleans up status and lease and rethrows',
      () async {
        final fake = FakeRoarAndroidPlatform();
        addTearDown(fake.close);

        var shouldThrow = true;
        final c = RoarDictationController(
          model: 'whisperSmall',
          hintsBuilder: () {
            if (shouldThrow) throw StateError('bad start hints');
            return 'ok';
          },
          platform: fake,
        );
        addTearDown(c.dispose);

        await expectLater(c.start(), throwsStateError);
        expect(c.status, equals(RoarDictationStatus.idle));
        expect(fake.startCalls, equals(0));
        expect(fake.nativeRecordingActive, isFalse);

        // Lease was released: another controller (or retry) can start cleanly.
        shouldThrow = false;
        await c.start();
        expect(c.status, equals(RoarDictationStatus.recording));
        expect(await c.stop(), equals('sample dictated text'));
        expect(fake.nativeRecordingActive, isFalse);
      },
    );

    test(
      'hintsBuilder throwing in stop cancels active recording, cleans up state/lease, and rethrows',
      () async {
        final fake = FakeRoarAndroidPlatform();
        addTearDown(fake.close);

        var callCount = 0;
        final c = RoarDictationController(
          model: 'whisperSmall',
          hintsBuilder: () {
            callCount++;
            if (callCount == 2) throw StateError('bad stop hints');
            return 'ok';
          },
          platform: fake,
        );
        addTearDown(c.dispose);

        await c.start();
        expect(c.status, equals(RoarDictationStatus.recording));
        expect(fake.nativeRecordingActive, isTrue);

        await expectLater(c.stop(), throwsStateError);
        await Future<void>.delayed(Duration.zero);

        expect(c.status, equals(RoarDictationStatus.idle));
        expect(fake.cancelCalls, equals(1));
        expect(fake.nativeRecordingActive, isFalse);

        // Lease was released: next dictation succeeds cleanly.
        await c.start();
        expect(c.status, equals(RoarDictationStatus.recording));
        expect(await c.stop(), equals('sample dictated text'));
        expect(fake.nativeRecordingActive, isFalse);
      },
    );

    test(
      'non-Android platform reports unavailable without MissingPluginException',
      () async {
        final fake = FakeRoarAndroidPlatform(available: false);
        addTearDown(fake.close);

        final controller = RoarDictationController(
          model: 'whisperSmall',
          platform: fake,
        );
        addTearDown(controller.dispose);

        expect(controller.isAvailable, isFalse);
        expect(controller.unavailableReason, isNotNull);
        expect(controller.modelState, isNull);

        await controller.start();
        expect(controller.status, equals(RoarDictationStatus.idle));
        expect(controller.error?.code, equals(RoarVoiceErrorCode.noContext));

        await controller.download();
        expect(controller.error?.code, equals(RoarVoiceErrorCode.noContext));

        expect(await controller.stop(), isNull);
        controller.cancel();
        expect(fake.callLog, isEmpty);
      },
    );

    test(
      'concurrency stress: 25 interleaved rounds of start/stop/cancel/races',
      () async {
        final fake = FakeRoarAndroidPlatform();
        addTearDown(fake.close);

        final a = RoarDictationController(
          model: 'whisperSmall',
          platform: fake,
        );
        final b = RoarDictationController(
          model: 'whisperSmall',
          platform: fake,
        );
        addTearDown(a.dispose);
        addTearDown(b.dispose);

        for (var round = 0; round < 25; round++) {
          if (round % 3 == 0) {
            final gate = Completer<void>();
            fake.startGate = gate;
            final s = a.start();
            await Future<void>.delayed(Duration.zero);
            // B attempts to steal during A's starting phase.
            await b.start();
            expect(b.status, equals(RoarDictationStatus.idle));
            final stopped = await a.stop();
            expect(stopped, isNull);
            gate.complete();
            await s;
          } else if (round % 3 == 1) {
            await a.start();
            expect(a.status, equals(RoarDictationStatus.recording));
            await b.start();
            expect(b.status, equals(RoarDictationStatus.idle));
            a.cancel();
            expect(a.status, equals(RoarDictationStatus.idle));
          } else {
            await b.start();
            expect(b.status, equals(RoarDictationStatus.recording));
            await a.start();
            expect(a.status, equals(RoarDictationStatus.idle));
            final text = await b.stop();
            expect(text, equals('sample dictated text'));
            expect(b.status, equals(RoarDictationStatus.idle));
          }
        }
      },
    );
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
        expect(
          controller.states?.keys.toSet(),
          equals({
            'whisper',
            'whisperSmall',
            'nano',
            'cohere2b',
            'parakeetUltra',
            'parakeet110m',
          }),
        );

        // Live update for catalog model updates states.
        fake.modelStateController.add(
          const RoarModelState(
            model: 'whisper',
            status: RoarModelStatus.downloading,
            percent: 55,
            problem: null,
            bytes: 550,
            size: 1000,
          ),
        );
        await Future<void>.delayed(Duration.zero);
        expect(controller.states!['whisper']!.percent, equals(55));

        // Live update for custom model is ignored.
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
        expect(
          controller.states!['whisperSmall']!.status,
          equals(RoarModelStatus.absent),
        );
      },
    );

    test(
      'reports unavailable on non-Android without MissingPluginException',
      () async {
        final fake = FakeRoarAndroidPlatform(available: false);
        addTearDown(fake.close);

        final controller = RoarModelStatesController(
          allowMobileData: true,
          platform: fake,
        );
        addTearDown(controller.dispose);
        await Future<void>.delayed(Duration.zero);

        expect(controller.isAvailable, isFalse);
        expect(controller.unavailableReason, isNotNull);
        expect(controller.states, isNull);
        expect(fake.callLog, isEmpty);
      },
    );
  });

  group('RoarDictationBuilder', () {
    testWidgets('creates, updates, and disposes its own controller', (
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
            platform: fake,
            builder: (context, controller) {
              captured = controller;
              return Text('${controller.model}:${controller.status.name}');
            },
          ),
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('whisperSmall:idle'), findsOneWidget);

      await captured.start();
      await tester.pump();
      expect(find.text('whisperSmall:recording'), findsOneWidget);

      // Removing widget disposes the owned controller and cancels its recording.
      await tester.pumpWidget(const SizedBox.shrink());
      expect(captured.isDisposed, isTrue);
      expect(fake.cancelCalls, equals(1));
    });

    testWidgets('uses external controller without disposing it on unmount', (
      WidgetTester tester,
    ) async {
      final fake = FakeRoarAndroidPlatform();
      addTearDown(fake.close);

      final external = RoarDictationController(
        model: 'whisperSmall',
        platform: fake,
      );
      addTearDown(external.dispose);

      await tester.pumpWidget(
        Directionality(
          textDirection: TextDirection.ltr,
          child: RoarDictationBuilder(
            controller: external,
            builder: (context, controller) => Text(controller.status.name),
          ),
        ),
      );
      expect(find.text('idle'), findsOneWidget);

      await external.start();
      await tester.pump();
      expect(find.text('recording'), findsOneWidget);

      await tester.pumpWidget(const SizedBox.shrink());
      expect(external.isDisposed, isFalse);
      expect(fake.cancelCalls, equals(0));
    });
  });
}
