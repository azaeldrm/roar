import 'dart:typed_data';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:roar_flutter/roar_flutter.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  const methodChannel = MethodChannel(RoarChannelContract.methodChannelName);
  const codec = StandardMethodCodec();

  setUp(() {
    RoarFlutter.resetForTesting();
    RoarAndroidPlatform.resetInstance();
  });

  tearDown(() {
    RoarFlutter.resetForTesting();
    RoarAndroidPlatform.resetInstance();
    final messenger =
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
    messenger.setMockMethodCallHandler(methodChannel, null);
    messenger.setMockMessageHandler(
      RoarChannelContract.levelEventChannelName,
      null,
    );
    messenger.setMockMessageHandler(
      RoarChannelContract.transcriptEventChannelName,
      null,
    );
    messenger.setMockMessageHandler(
      RoarChannelContract.modelStateEventChannelName,
      null,
    );
    messenger.setMockMessageHandler(
      RoarChannelContract.hardwareEventChannelName,
      null,
    );
  });

  group('MethodChannelRoarAndroidPlatform encoding & decoding (Draft 7)', () {
    test('encodes every RoarAndroid method and decodes typed results', () async {
      RoarFlutter.isAndroidOverride = true;
      final calls = <MethodCall>[];

      final sampleResultMap = <String, Object?>{
        'job': 42,
        'route': 'GPU',
        'fellBack': true,
        'fallbackReason': 'npuBusy',
        'hardwareWaitMs': 250.5,
        'firstOutputMs': 310.0,
        'totalMs': 620.0,
        'stopped': false,
        'text': 'secret transcript text',
        'routeDetail': 'GPU+Vulkan',
        'language': 'en',
        'audioMs': 2400,
        'melMs': 12.5,
        'encodeMs': 410.0,
        'decodeMs': 197.5,
        'swapMs': 4.5,
      };

      final sampleModelInfoMap = <String, Object?>{
        'id': 'whisperSmall',
        'name': 'Whisper Small',
        'family': 'whisper',
        'license': 'MIT',
        'memoryBytes': 512000000,
        'fileName': 'ggml-small.gguf',
        'size': 488000000,
        'sha256': 'a' * 64,
        'url': 'https://example.invalid/model.gguf',
        'gpu': true,
        'hints': true,
        'strict': false,
        'npu': true,
      };

      TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(methodChannel, (MethodCall call) async {
            calls.add(call);
            switch (call.method) {
              case RoarChannelContract.methodIsSupported:
                final args = call.arguments as Map<Object?, Object?>;
                return args['route'] == 'NPU' || args['route'] == 'CPU';
              case RoarChannelContract.methodVerifyModel:
              case RoarChannelContract.methodCancel:
              case RoarChannelContract.methodResumeHardware:
              case RoarChannelContract.methodDownloadModel:
              case RoarChannelContract.methodSetMobileDataDownloads:
              case RoarChannelContract.methodSetModelMirror:
              case RoarChannelContract.methodDeleteModel:
              case RoarChannelContract.methodUnregisterModel:
              case RoarChannelContract.methodStart:
                return null;
              case RoarChannelContract.methodLoad:
              case RoarChannelContract.methodModelInfo:
                return sampleModelInfoMap;
              case RoarChannelContract.methodUnload:
              case RoarChannelContract.methodYieldHardware:
              case RoarChannelContract.methodCheckMicrophonePermission:
                return true;
              case RoarChannelContract.methodIsHardwareYielded:
                return false;
              case RoarChannelContract.methodCurrentRoute:
                return 'NPU';
              case RoarChannelContract.methodTranscribe:
              case RoarChannelContract.methodStop:
              case RoarChannelContract.methodTranscribeFile:
                return sampleResultMap;
              case RoarChannelContract.methodModels:
                return <String>[
                  'whisper',
                  'whisperSmall',
                  'nano',
                  'cohere2b',
                  'parakeetUltra',
                  'parakeet110m',
                ];
              case RoarChannelContract.methodRegisteredModels:
                return <String>['custom-local'];
              case RoarChannelContract.methodModelState:
                final args = call.arguments as Map<Object?, Object?>;
                return <String, Object?>{
                  'model': args['model'],
                  'status': 'ready',
                  'percent': 100,
                  'problem': null,
                  'bytes': 1234,
                  'size': 1234,
                };
              case RoarChannelContract.methodRegisterModel:
                final args = call.arguments as Map<Object?, Object?>;
                final spec = args['model'] as Map<Object?, Object?>;
                return <String, Object?>{
                  'model': spec['id'],
                  'status': 'absent',
                  'percent': 0,
                  'problem': null,
                  'bytes': 0,
                  'size': spec['size'] ?? 0,
                };
              case RoarChannelContract.methodRequestMicrophonePermission:
                return 'permanentlyDenied';
              default:
                throw PlatformException(
                  code: 'UNEXPECTED',
                  message: call.method,
                );
            }
          });

      const android = RoarAndroid();
      expect(android.isAvailable, isTrue);

      // Core Draft 7 contract.
      expect(await android.isSupported(Route.npu), isTrue);
      expect(await android.isSupported(Route.gpu), isFalse);
      await android.verifyModel('/tmp/model.gguf');

      final loaded = await android.load(
        model: 'whisperSmall',
        options: const RoarOptions(
          route: Route.npu,
          threads: 4,
          lowPriority: false,
          npuWaitMs: 500,
          skipRoutes: <Route>{Route.gpu, Route.cpu},
        ),
      );
      final loadCall = calls.firstWhere(
        (c) => c.method == RoarChannelContract.methodLoad,
      );
      final loadOpts =
          (loadCall.arguments as Map<Object?, Object?>)['options']
              as Map<Object?, Object?>;
      expect(loadOpts['skipRoutes'], equals(<String>['GPU', 'CPU']));
      final decodedOpts = RoarOptions.fromMap(loadOpts);
      expect(
        decodedOpts,
        equals(
          const RoarOptions(
            route: Route.npu,
            threads: 4,
            lowPriority: false,
            npuWaitMs: 500,
            skipRoutes: <Route>{Route.cpu, Route.gpu},
          ),
        ),
      );
      expect(
        decodedOpts.hashCode,
        equals(
          const RoarOptions(
            route: Route.npu,
            threads: 4,
            lowPriority: false,
            npuWaitMs: 500,
            skipRoutes: <Route>{Route.cpu, Route.gpu},
          ).hashCode,
        ),
      );
      expect(decodedOpts.toString(), contains('skipRoutes:'));
      expect(loaded?.id, equals('whisperSmall'));
      expect(loaded?.family, equals('whisper'));
      expect(loaded?.license, equals('MIT'));
      expect(loaded?.memoryBytes, equals(512000000));

      expect(await android.currentRoute(), equals(Route.npu));
      expect((await android.modelInfo())?.id, equals('whisperSmall'));
      expect(await android.yieldHardware(timeoutMs: 250), isTrue);
      expect(await android.isHardwareYielded(), isFalse);
      await android.resumeHardware();

      final txRes = await android.transcribe(
        Float32List.fromList([0.0, 0.25, -0.25]),
        options: const TranscribeOptions(job: 42, hints: 'Roar', language: 'en'),
      );
      expect(txRes.job, equals(42));
      expect(txRes.route, equals(Route.gpu));
      expect(txRes.fellBack, isTrue);
      expect(txRes.fallbackReason, equals(HardwareReason.npuBusy));
      expect(txRes.hardwareWaitMs, equals(250.5));
      expect(txRes.firstOutputMs, equals(310.0));
      expect(txRes.totalMs, equals(620.0));
      expect(txRes.stopped, isFalse);
      expect(txRes.routeDetail, equals('GPU+Vulkan'));
      expect(txRes.language, equals('en'));
      expect(txRes.audioMs, equals(2400));
      expect(txRes.swapMs, equals(4.5));
      expect(txRes.toMap()['swapMs'], equals(4.5));
      expect(txRes.toString(), contains('swapMs: 4.5'));
      // Privacy invariant: toString() must NEVER leak transcript text.
      expect(txRes.toString(), isNot(contains('secret')));

      await android.cancel(job: 42);
      expect(
        calls.last.arguments,
        equals(<String, Object?>{'job': 42}),
      );
      await android.cancel();
      expect(calls.last.arguments, isNull);

      expect(await android.unload(), isTrue);

      // Model store extras.
      expect((await android.models()).length, equals(6));
      expect(await android.registeredModels(), equals(['custom-local']));
      expect(await android.recommendedModel(), equals('nano'));
      final st = await android.modelState('whisperSmall');
      expect(st.isReady, isTrue);

      await android.downloadModel(
        'whisperSmall',
        mobileData: true,
        url: 'https://mirror.example/model.gguf',
        sha256: 'a' * 64,
      );
      await android.setMobileDataDownloads(true);
      await android.setModelMirror(
        'whisperSmall',
        'https://mirror.example/m.gguf',
      );
      await android.deleteModel('whisperSmall');

      final registered = await android.registerModel(
        RoarAndroidCustomModel.remoteUrl(
          id: 'custom-url',
          family: RoarAndroidModelFamily.cohere,
          url: 'https://example.invalid/custom.gguf',
          sha256: 'b' * 64,
          size: 4096,
          name: 'Custom Cohere',
          hints: false,
          npu: false,
          gpu: RoarAndroidGpuBackend.none,
        ),
      );
      expect(registered.model, equals('custom-url'));
      await android.unregisterModel('custom-url');

      // Permissions.
      expect(await android.checkMicrophonePermission(), isTrue);
      expect(
        await android.requestMicrophonePermission(),
        equals(RoarMicrophonePermission.permanentlyDenied),
      );

      // Dictation & file transcription extras.
      await android.start('whisperSmall', hints: 'Docker', live: true);
      final stopped = await android.stop(hints: 'Docker');
      expect(stopped?.routeDetail, equals('GPU+Vulkan'));
      expect(stopped.toString(), isNot(contains('secret')));

      final fileRes = await android.transcribeFile(
        '/tmp/clip.wav',
        model: 'nano',
        hints: 'Roar',
      );
      expect(fileRes?.job, equals(42));
      expect(fileRes.toString(), isNot(contains('secret')));
    });

    test(
      'decodes EventChannel level, transcript, modelState, and hardwareEvent streams',
      () async {
        RoarFlutter.isAndroidOverride = true;
        final messenger =
            TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;

        for (final channelName in [
          RoarChannelContract.levelEventChannelName,
          RoarChannelContract.transcriptEventChannelName,
          RoarChannelContract.modelStateEventChannelName,
          RoarChannelContract.hardwareEventChannelName,
        ]) {
          messenger.setMockMessageHandler(channelName, (ByteData? message) async {
            final call = codec.decodeMethodCall(message);
            if (call.method == 'listen' || call.method == 'cancel') {
              return codec.encodeSuccessEnvelope(null);
            }
            return null;
          });
        }

        final platform = MethodChannelRoarAndroidPlatform();
        final levels = <RoarLevelEvent>[];
        final transcripts = <RoarTranscriptEvent>[];
        final states = <RoarModelState>[];
        final hwEvents = <HardwareEvent>[];

        final levelSub = platform.levelStream.listen(levels.add);
        final transcriptSub = platform.transcriptStream.listen(transcripts.add);
        final stateSub = platform.modelStateStream.listen(states.add);
        final hwSub = platform.hardwareEventStream.listen(hwEvents.add);
        await Future<void>.delayed(Duration.zero);

        await messenger.handlePlatformMessage(
          RoarChannelContract.levelEventChannelName,
          codec.encodeSuccessEnvelope(<String, Object?>{
            'level': 0.75,
            'ms': 850,
          }),
          (_) {},
        );
        await messenger.handlePlatformMessage(
          RoarChannelContract.transcriptEventChannelName,
          codec.encodeSuccessEnvelope(<String, Object?>{
            'committed': 'Hello',
            'partial': ' world',
          }),
          (_) {},
        );
        await messenger.handlePlatformMessage(
          RoarChannelContract.modelStateEventChannelName,
          codec.encodeSuccessEnvelope(<String, Object?>{
            'model': 'whisperSmall',
            'status': 'downloading',
            'percent': 42,
            'problem': null,
            'bytes': 420,
            'size': 1000,
          }),
          (_) {},
        );
        await messenger.handlePlatformMessage(
          RoarChannelContract.hardwareEventChannelName,
          codec.encodeSuccessEnvelope(<String, Object?>{
            'type': 'fellBack',
            'route': 'GPU',
            'reason': 'npuBusy',
            'waitedMs': 250.25,
            'job': 9,
          }),
          (_) {},
        );
        await Future<void>.delayed(Duration.zero);

        expect(levels, equals([const RoarLevelEvent(level: 0.75, ms: 850)]));
        expect(
          transcripts,
          equals([
            const RoarTranscriptEvent(committed: 'Hello', partial: ' world'),
          ]),
        );
        expect(transcripts.single.toString(), isNot(contains('Hello')));
        expect(
          states,
          equals([
            const RoarModelState(
              model: 'whisperSmall',
              status: RoarModelStatus.downloading,
              percent: 42,
              problem: null,
              bytes: 420,
              size: 1000,
            ),
          ]),
        );
        expect(
          hwEvents,
          equals([
            const HardwareEvent(
              type: HardwareEventType.fellBack,
              route: Route.gpu,
              reason: HardwareReason.npuBusy,
              waitedMs: 250.25,
              job: 9,
            ),
          ]),
        );

        await levelSub.cancel();
        await transcriptSub.cancel();
        await stateSub.cancel();
        await hwSub.cancel();
      },
    );

    test('maps every Draft 7 ErrorKind and ModelStoreErrorCode with retryable', () {
      for (final kind in ErrorKind.values) {
        final mapped = RoarVoiceError.fromError(
          PlatformException(
            code: kind.wireName,
            details: <String, Object?>{'retryable': kind.defaultRetryable},
          ),
        );
        expect(mapped.code, equals(kind.wireName));
        expect(mapped.kind, equals(kind));
        expect(mapped.modelStoreCode, isNull);
        expect(mapped.retryable, equals(kind.defaultRetryable));
        expect(mapped.message, equals(roarErrorLines[kind]));
      }

      for (final storeCode in ModelStoreErrorCode.values) {
        final mapped = RoarVoiceError.fromError(
          PlatformException(code: storeCode.wireName),
        );
        expect(mapped.code, equals(storeCode.wireName));
        expect(mapped.kind, isNull);
        expect(mapped.modelStoreCode, equals(storeCode));
        expect(mapped.retryable, isFalse);
      }

      final internal = RoarVoiceError.fromError(
        PlatformException(code: 'internal', message: 'decoder timed out'),
      );
      expect(internal.kind, equals(ErrorKind.internal));
      expect(
        internal.message,
        equals('Transcription failed (decoder timed out). Try again.'),
      );

      final missing = RoarVoiceError.fromError(MissingPluginException());
      expect(missing.kind, equals(ErrorKind.invalidUse));
    });

    test('non-Android platform never throws MissingPluginException', () async {
      RoarFlutter.isAndroidOverride = false;
      final platform = MethodChannelRoarAndroidPlatform();

      expect(platform.isAvailable, isFalse);
      expect(await platform.levelStream.isEmpty, isTrue);
      expect(await platform.transcriptStream.isEmpty, isTrue);
      expect(await platform.modelStateStream.isEmpty, isTrue);
      expect(await platform.hardwareEventStream.isEmpty, isTrue);

      await expectLater(
        platform.models(),
        throwsA(
          isA<RoarVoiceError>().having(
            (e) => e.kind,
            'kind',
            ErrorKind.invalidUse,
          ),
        ),
      );
    });
  });
}
