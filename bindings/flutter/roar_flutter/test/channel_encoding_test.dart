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
  });

  group('MethodChannelRoarAndroidPlatform encoding & decoding', () {
    test(
      'encodes every RoarAndroid method and decodes typed results',
      () async {
        RoarFlutter.isAndroidOverride = true;
        final calls = <MethodCall>[];

        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(methodChannel, (MethodCall call) async {
              calls.add(call);
              switch (call.method) {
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
                case RoarChannelContract.methodNpuSupported:
                  return true;
                case RoarChannelContract.methodGpuSupported:
                  return true;
                case RoarChannelContract.methodVulkanSupported:
                  return false;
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
                case RoarChannelContract.methodDownloadModel:
                case RoarChannelContract.methodSetMobileDataDownloads:
                case RoarChannelContract.methodSetModelMirror:
                case RoarChannelContract.methodDeleteModel:
                case RoarChannelContract.methodUnregisterModel:
                case RoarChannelContract.methodStart:
                case RoarChannelContract.methodCancel:
                  return null;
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
                case RoarChannelContract.methodCheckMicrophonePermission:
                  return true;
                case RoarChannelContract.methodRequestMicrophonePermission:
                  return 'permanentlyDenied';
                case RoarChannelContract.methodStop:
                  return <String, Object?>{
                    'text': 'secret transcript text',
                    'model': 'whisperSmall',
                    'audioMs': 2400,
                    'ms': 320,
                    'waitMs': 15,
                    'fellBack': true,
                    'processor': 'GPU',
                    'loadMs': 410,
                    'route': 'GPU+Vulkan',
                    'fallbackReason': 'load',
                  };
                case RoarChannelContract.methodTranscribeFile:
                  return <String, Object?>{
                    'text': 'another secret line',
                    'model': 'nano',
                    'audioMs': 1100,
                    'ms': 180,
                    'waitMs': 0,
                    'fellBack': false,
                    'processor': 'NPU',
                    'loadMs': 200,
                    'route': 'NPU+Vulkan',
                    'fallbackReason': null,
                  };
                case RoarChannelContract.methodLoad:
                  return <String, Object?>{
                    'model': 'whisperSmall',
                    'loadMs': 350,
                    'warmUpMs': 90,
                    'alreadyLoaded': false,
                    'processor': 'NPU',
                    'route': 'NPU+Vulkan',
                    'fellBack': false,
                    'fallbackReason': null,
                  };
                case RoarChannelContract.methodUnload:
                  return true;
                default:
                  throw PlatformException(
                    code: 'UNEXPECTED',
                    message: call.method,
                  );
              }
            });

        const android = RoarAndroid();
        expect(android.isAvailable, isTrue);

        expect(
          await android.models(),
          equals([
            'whisper',
            'whisperSmall',
            'nano',
            'cohere2b',
            'parakeetUltra',
            'parakeet110m',
          ]),
        );
        expect(await android.registeredModels(), equals(['custom-local']));
        expect(await android.npuSupported(), isTrue);
        expect(await android.gpuSupported(), isTrue);
        expect(await android.vulkanSupported(), isFalse);
        expect(await android.recommendedModel(), equals('nano'));
        expect(await android.recommendedModel(npu: true), equals('nano'));
        expect(
          await android.recommendedModel(npu: false, gpu: false),
          equals('nano'),
        );
        expect(
          await android.recommendedModel(npu: false, gpu: true),
          equals('nano'),
        );
        expect(await android.recommendedModel(npu: false), equals('nano'));

        final st = await android.modelState('whisperSmall');
        expect(st.model, equals('whisperSmall'));
        expect(st.status, equals(RoarModelStatus.ready));
        expect(st.isReady, isTrue);
        expect(st.bytes, equals(1234));

        await android.downloadModel(
          'whisperSmall',
          mobileData: true,
          url: 'https://mirror.example/model.gguf',
          sha256: 'a' * 64,
        );
        expect(
          calls.last.arguments,
          equals(<String, Object?>{
            'model': 'whisperSmall',
            'mobileData': true,
            'url': 'https://mirror.example/model.gguf',
            'sha256': 'a' * 64,
          }),
        );

        await android.setMobileDataDownloads(true);
        expect(calls.last.arguments, equals(<String, Object?>{'allow': true}));

        await android.setModelMirror(
          'whisperSmall',
          'https://mirror.example/m.gguf',
        );
        expect(
          calls.last.arguments,
          equals(<String, Object?>{
            'id': 'whisperSmall',
            'url': 'https://mirror.example/m.gguf',
          }),
        );

        await android.deleteModel('whisperSmall');
        expect(
          calls.last.arguments,
          equals(<String, Object?>{'model': 'whisperSmall'}),
        );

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
        expect(registered.size, equals(4096));
        final sentSpec =
            (calls.last.arguments as Map<Object?, Object?>)['model']
                as Map<Object?, Object?>;
        expect(sentSpec['family'], equals('cohere'));
        expect(sentSpec['strict'], isTrue); // defaults true for cohere
        expect(sentSpec['hints'], isFalse);
        expect(sentSpec['gpu'], equals('none'));

        await android.unregisterModel('custom-url');
        expect(
          calls.last.arguments,
          equals(<String, Object?>{'id': 'custom-url'}),
        );

        expect(await android.checkMicrophonePermission(), isTrue);
        expect(
          await android.requestMicrophonePermission(),
          equals(RoarMicrophonePermission.permanentlyDenied),
        );

        await android.start('whisperSmall', hints: 'Docker, Kubernetes');
        expect(
          calls.last.arguments,
          equals(<String, Object?>{
            'model': 'whisperSmall',
            'hints': 'Docker, Kubernetes',
          }),
        );

        await android.start('whisperSmall', hints: 'Docker', live: true);
        expect(
          calls.last.arguments,
          equals(<String, Object?>{
            'model': 'whisperSmall',
            'hints': 'Docker',
            'live': true,
          }),
        );

        final heard = await android.stop(hints: 'Docker');
        expect(heard, isNotNull);
        expect(heard!.text, isNotEmpty);
        expect(heard.model, equals('whisperSmall'));
        expect(heard.audioMs, equals(2400));
        expect(heard.ms, equals(320));
        expect(heard.waitMs, equals(15));
        expect(heard.fellBack, isTrue);
        expect(heard.processor, equals('GPU'));
        expect(heard.loadMs, equals(410));
        expect(heard.route, equals('GPU+Vulkan'));
        expect(heard.fallbackReason, equals('load'));
        // Privacy invariant: toString() must NEVER leak transcript text.
        expect(heard.toString(), isNot(contains('secret')));

        await android.cancel();

        final fileHeard = await android.transcribeFile(
          'nano',
          '/tmp/clip.wav',
          hints: 'Roar',
        );
        expect(fileHeard, isNotNull);
        expect(fileHeard!.processor, equals('NPU'));
        expect(fileHeard.toString(), isNot(contains('secret')));

        final loaded = await android.load('whisperSmall');
        expect(loaded, isNotNull);
        expect(loaded!.loadMs, equals(350));
        expect(loaded.warmUpMs, equals(90));
        expect(loaded.route, equals('NPU+Vulkan'));

        expect(await android.unload(), isTrue);
      },
    );

    test('decodes EventChannel level and model state streams', () async {
      RoarFlutter.isAndroidOverride = true;
      final messenger =
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;

      messenger.setMockMessageHandler(
        RoarChannelContract.levelEventChannelName,
        (ByteData? message) async {
          final call = codec.decodeMethodCall(message);
          if (call.method == 'listen' || call.method == 'cancel') {
            return codec.encodeSuccessEnvelope(null);
          }
          return null;
        },
      );
      messenger.setMockMessageHandler(
        RoarChannelContract.transcriptEventChannelName,
        (ByteData? message) async {
          final call = codec.decodeMethodCall(message);
          if (call.method == 'listen' || call.method == 'cancel') {
            return codec.encodeSuccessEnvelope(null);
          }
          return null;
        },
      );
      messenger.setMockMessageHandler(
        RoarChannelContract.modelStateEventChannelName,
        (ByteData? message) async {
          final call = codec.decodeMethodCall(message);
          if (call.method == 'listen' || call.method == 'cancel') {
            return codec.encodeSuccessEnvelope(null);
          }
          return null;
        },
      );

      final platform = MethodChannelRoarAndroidPlatform();
      final levels = <RoarLevelEvent>[];
      final transcripts = <RoarTranscriptEvent>[];
      final states = <RoarModelState>[];

      final levelSub = platform.levelStream.listen(levels.add);
      final transcriptSub = platform.transcriptStream.listen(transcripts.add);
      final stateSub = platform.modelStateStream.listen(states.add);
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
      await Future<void>.delayed(Duration.zero);

      expect(levels, equals([const RoarLevelEvent(level: 0.75, ms: 850)]));
      expect(
        transcripts,
        equals([
          const RoarTranscriptEvent(committed: 'Hello', partial: ' world'),
        ]),
      );
      expect(transcripts.single.text, equals('Hello world'));
      expect(transcripts.single.toString(), isNot(contains('Hello')));
      expect(transcripts.single.toString(), isNot(contains('world')));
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

      await levelSub.cancel();
      await transcriptSub.cancel();
      await stateSub.cancel();
    });

    test('maps every PlatformException error code matching src/errors.ts', () {
      for (final code in RoarVoiceErrorCode.values) {
        final mapped = RoarVoiceError.fromError(
          PlatformException(code: code.wireName),
        );
        expect(mapped.code, equals(code));
        expect(mapped.message, equals(roarVoiceErrorLines[code]));
      }

      // badModel preserves native message unless custom errorLines overrides it.
      final bad = RoarVoiceError.fromError(
        PlatformException(code: 'badModel', message: 'Invalid GGUF header'),
      );
      expect(bad.code, equals(RoarVoiceErrorCode.badModel));
      expect(bad.message, equals('Invalid GGUF header'));

      final badOverride = RoarVoiceError.fromError(
        PlatformException(code: 'badModel', message: 'Invalid GGUF header'),
        errorLines: const {RoarVoiceErrorCode.badModel: 'Custom model error'},
      );
      expect(badOverride.message, equals('Custom model error'));

      // failed preserves diagnostic cause.
      final failed = RoarVoiceError.fromError(
        PlatformException(code: 'failed', message: 'decoder timed out'),
      );
      expect(failed.code, equals(RoarVoiceErrorCode.failed));
      expect(
        failed.message,
        equals('Transcription failed (decoder timed out). Try again.'),
      );

      // MissingPluginException maps to noContext.
      final missing = RoarVoiceError.fromError(MissingPluginException());
      expect(missing.code, equals(RoarVoiceErrorCode.noContext));
      expect(
        missing.message,
        equals(roarVoiceErrorLines[RoarVoiceErrorCode.noContext]),
      );
    });

    test('non-Android platform never throws MissingPluginException', () async {
      RoarFlutter.isAndroidOverride = false;
      final platform = MethodChannelRoarAndroidPlatform();

      expect(platform.isAvailable, isFalse);
      expect(await platform.levelStream.isEmpty, isTrue);
      expect(await platform.transcriptStream.isEmpty, isTrue);
      expect(await platform.modelStateStream.isEmpty, isTrue);

      await expectLater(
        platform.models(),
        throwsA(
          isA<RoarVoiceError>().having(
            (e) => e.code,
            'code',
            RoarVoiceErrorCode.noContext,
          ),
        ),
      );
    });
  });
}
