import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:roar_flutter/roar_flutter.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  const channel = MethodChannel(RoarPlatformChannel.channelName);

  setUp(RoarFlutter.resetForTesting);

  tearDown(() {
    RoarFlutter.resetForTesting();
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(channel, null);
  });

  group('Android route and library selection', () {
    test('maps Draft 7 Route values to the right unified library profiles', () {
      expect(
        RoarFlutter.resolveAndroidLibrary(Route.cpu),
        equals(RoarAndroidLibrary.cpu),
      );
      expect(
        RoarFlutter.resolveAndroidLibrary(Route.gpu),
        equals(RoarAndroidLibrary.vulkan),
      );
      expect(
        RoarFlutter.resolveAndroidLibrary(Route.npu),
        equals(RoarAndroidLibrary.hexagon),
      );
      expect(
        RoarFlutter.resolveAndroidLibrary(
          Route.auto,
          supportedAbis: const ['arm64-v8a'],
        ),
        equals(RoarAndroidLibrary.hexagon),
      );
      expect(
        RoarFlutter.resolveAndroidLibrary(
          Route.auto,
          supportedAbis: const ['x86_64'],
        ),
        equals(RoarAndroidLibrary.cpu),
      );
    });

    test('all Android library profiles map to unified libroar.so', () {
      expect(RoarFlutter.selectedAndroidLibrary, isNull);
      expect(RoarAndroidLibrary.cpu.fileName, equals('libroar.so'));
      expect(RoarAndroidLibrary.vulkan.fileName, equals('libroar.so'));
      expect(RoarAndroidLibrary.hexagon.fileName, equals('libroar.so'));
    });

    test(
      'openLibrary on Android opens libroar.so and only records selection on success',
      () {
        RoarFlutter.isAndroidOverride = true;
        final attempted = <String?>[];
        var failFirst = true;
        RoarFlutter.libraryOpenerOverride = ({String? path}) {
          attempted.add(path);
          if (failFirst) {
            failFirst = false;
            throw ArgumentError('Failed to load $path');
          }
          return RoarLibrary.open();
        };

        expect(
          () => RoarFlutter.openLibrary(route: Route.gpu),
          throwsArgumentError,
        );
        expect(RoarFlutter.selectedAndroidLibrary, isNull);

        final cpuLib = RoarFlutter.openLibrary(route: Route.cpu);
        expect(
          RoarFlutter.selectedAndroidLibrary,
          equals(RoarAndroidLibrary.cpu),
        );
        expect(attempted, equals(['libroar.so', 'libroar.so']));

        final vkLib = RoarFlutter.openLibrary(route: Route.gpu);
        expect(identical(vkLib, cpuLib), isTrue);
      },
    );
  });

  group('Android MethodChannel environment helpers', () {
    test(
      'returns DSP path, Vulkan cache path, and supported ABIs on Android',
      () async {
        RoarFlutter.isAndroidOverride = true;

        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(channel, (MethodCall call) async {
              switch (call.method) {
                case 'prepareHexagonDsp':
                  return '/data/user/0/app/no_backup/roar-dsp/1.0_1';
                case 'getVulkanCacheDir':
                  return '/data/user/0/app/cache/roar-vulkan-cache';
                case 'getSupportedAbis':
                  return <String>['arm64-v8a', 'x86_64'];
                case 'getEnvironment':
                  return <String, Object?>{
                    'dspLibDir': '/data/user/0/app/no_backup/roar-dsp/1.0_1',
                    'vulkanCacheDir':
                        '/data/user/0/app/cache/roar-vulkan-cache',
                    'supportedAbis': <String>['arm64-v8a', 'x86_64'],
                  };
                default:
                  return null;
              }
            });

        expect(
          await RoarFlutter.prepareHexagonDsp(),
          equals('/data/user/0/app/no_backup/roar-dsp/1.0_1'),
        );
        expect(
          await RoarFlutter.getVulkanCacheDir(),
          equals('/data/user/0/app/cache/roar-vulkan-cache'),
        );
        expect(
          await RoarFlutter.getSupportedAbis(),
          equals(['arm64-v8a', 'x86_64']),
        );

        final env = await RoarFlutter.getAndroidEnvironment();
        expect(env, isNotNull);
        expect(env!.supportsArm64, isTrue);
      },
    );

    test(
      'explicit Route.npu with null dspLibDir fails with ErrorKind.hardwareFailed',
      () async {
        RoarFlutter.isAndroidOverride = true;
        TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
            .setMockMethodCallHandler(channel, (MethodCall call) async {
              if (call.method == 'getEnvironment') {
                return <String, Object?>{
                  'dspLibDir': null,
                  'vulkanCacheDir': '/data/user/0/app/cache/roar-vulkan-cache',
                  'supportedAbis': <String>['arm64-v8a'],
                };
              }
              return null;
            });

        await expectLater(
          RoarFlutter.loadEngine(
            const RoarEngineOptions(modelPath: 'missing.gguf', route: Route.npu),
            route: Route.npu,
          ),
          throwsA(
            isA<RoarVoiceError>()
                .having((e) => e.kind, 'kind', ErrorKind.hardwareFailed)
                .having((e) => e.message, 'message', contains('dspLibDir')),
          ),
        );
      },
    );

    test('returns null/empty Android environment helpers on desktop', () async {
      RoarFlutter.isAndroidOverride = false;

      expect(await RoarFlutter.prepareHexagonDsp(), isNull);
      expect(await RoarFlutter.getVulkanCacheDir(), isNull);
      expect(await RoarFlutter.getSupportedAbis(), isEmpty);
      expect(await RoarFlutter.getAndroidEnvironment(), isNull);
    });
  });
}
