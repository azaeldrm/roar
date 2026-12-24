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

  group('Android backend and library selection', () {
    test(
      'maps CPU, Vulkan, GPU, Hexagon, and Auto to the right C-ABI libraries',
      () {
        expect(
          RoarFlutter.resolveAndroidLibrary(RoarBackend.cpu),
          equals(RoarAndroidLibrary.cpu),
        );
        expect(
          RoarFlutter.resolveAndroidLibrary(RoarBackend.vulkan),
          equals(RoarAndroidLibrary.vulkan),
        );
        expect(
          RoarFlutter.resolveAndroidLibrary(RoarBackend.gpu),
          equals(RoarAndroidLibrary.vulkan),
        );
        expect(
          RoarFlutter.resolveAndroidLibrary(RoarBackend.hexagon),
          equals(RoarAndroidLibrary.hexagon),
        );
        expect(
          RoarFlutter.resolveAndroidLibrary(
            RoarBackend.auto,
            supportedAbis: const ['arm64-v8a'],
          ),
          equals(RoarAndroidLibrary.hexagon),
        );
        expect(
          RoarFlutter.resolveAndroidLibrary(
            RoarBackend.auto,
            supportedAbis: const ['x86_64'],
          ),
          equals(RoarAndroidLibrary.cpu),
        );
      },
    );

    test(
      'requesting OpenCL on Android throws UnsupportedError saying OpenCL was removed',
      () {
        RoarFlutter.isAndroidOverride = true;

        expect(
          () => RoarFlutter.resolveAndroidLibrary(RoarBackend.opencl),
          throwsA(
            isA<UnsupportedError>().having(
              (e) => e.message,
              'message',
              allOf(
                contains('OpenCL was removed'),
                contains('RoarBackend.vulkan'),
              ),
            ),
          ),
        );

        expect(
          () => RoarFlutter.openLibrary(backend: RoarBackend.opencl),
          throwsUnsupportedError,
        );

        expect(
          () => RoarFlutter.loadEngine(
            const RoarEngineOptions(
              modelPath: 'model.gguf',
              backend: RoarBackend.opencl,
            ),
          ),
          throwsUnsupportedError,
        );

        expect(
          () => RoarFlutter.loadEngine(
            const RoarEngineOptions(
              modelPath: 'model.gguf',
              backend: RoarBackend.hexagon,
              decoderBackend: RoarBackend.opencl,
            ),
          ),
          throwsUnsupportedError,
        );
      },
    );

    test('enforces one C-ABI library per Android process', () {
      expect(RoarFlutter.selectedAndroidLibrary, isNull);

      expect(
        RoarFlutter.selectAndroidLibrary(RoarAndroidLibrary.vulkan),
        equals(RoarAndroidLibrary.vulkan),
      );
      // Re-selecting the same library is allowed.
      expect(
        RoarFlutter.selectAndroidLibrary(RoarAndroidLibrary.vulkan),
        equals(RoarAndroidLibrary.vulkan),
      );
      // Switching to a different library throws StateError.
      expect(
        () => RoarFlutter.selectAndroidLibrary(RoarAndroidLibrary.hexagon),
        throwsStateError,
      );
      expect(
        () => RoarFlutter.selectAndroidLibrary(RoarAndroidLibrary.cpu),
        throwsStateError,
      );
    });

    test(
      'failed openLibrary on Android does not lock library choice and allows CPU fallback',
      () {
        RoarFlutter.isAndroidOverride = true;
        final attempted = <String?>[];
        RoarFlutter.libraryOpenerOverride = ({String? path}) {
          attempted.add(path);
          if (path == RoarAndroidLibrary.vulkan.fileName) {
            throw ArgumentError('Failed to load $path');
          }
          // Fall back to the real host library via default lookup.
          return RoarLibrary.open();
        };

        // Attempting Vulkan fails (e.g. on x86_64 emulator) and must NOT lock.
        expect(
          () => RoarFlutter.openLibrary(backend: RoarBackend.vulkan),
          throwsArgumentError,
        );
        expect(RoarFlutter.selectedAndroidLibrary, isNull);

        // Falling back to CPU succeeds and locks CPU.
        final cpuLib = RoarFlutter.openLibrary(backend: RoarBackend.cpu);
        expect(cpuLib.abiVersion, equals(roarAbiVersion));
        expect(
          RoarFlutter.selectedAndroidLibrary,
          equals(RoarAndroidLibrary.cpu),
        );
        expect(attempted, equals(['libroar_vulkan.so', 'libroar.so']));

        // Switching after a successful open now throws StateError.
        expect(
          () => RoarFlutter.openLibrary(backend: RoarBackend.vulkan),
          throwsStateError,
        );
      },
    );
  });

  group('Android MethodChannel integration', () {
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
        expect(env.dspLibDir, endsWith('roar-dsp/1.0_1'));
        expect(env.vulkanCacheDir, endsWith('roar-vulkan-cache'));
      },
    );

    test(
      'explicit hexagon with null dspLibDir fails cleanly while auto continues',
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

        // Explicit hexagon must fail with RoarStatus.backend without locking.
        await expectLater(
          RoarFlutter.loadEngine(
            const RoarEngineOptions(
              modelPath: 'missing.gguf',
              backend: RoarBackend.hexagon,
            ),
          ),
          throwsA(
            isA<RoarException>()
                .having((e) => e.status, 'status', RoarStatus.backend)
                .having((e) => e.detail, 'detail', contains('dspLibDir')),
          ),
        );
        expect(RoarFlutter.selectedAndroidLibrary, isNull);

        // Auto must proceed past the DSP check (reaches library open / engine load).
        var openerCalledForAuto = false;
        RoarFlutter.libraryOpenerOverride = ({String? path}) {
          openerCalledForAuto = true;
          return RoarLibrary.open();
        };
        await expectLater(
          RoarFlutter.loadEngine(
            const RoarEngineOptions(
              modelPath: 'definitely-missing-for-auto-test.gguf',
              backend: RoarBackend.auto,
            ),
          ),
          throwsA(
            isA<RoarException>().having(
              (e) => e.status,
              'status',
              RoarStatus.load,
            ),
          ),
        );
        expect(openerCalledForAuto, isTrue);
      },
    );

    test('returns null/empty Android environment helpers on desktop', () async {
      RoarFlutter.isAndroidOverride = false;

      expect(await RoarFlutter.prepareHexagonDsp(), isNull);
      expect(await RoarFlutter.getVulkanCacheDir(), isNull);
      expect(await RoarFlutter.getSupportedAbis(), isEmpty);
      expect(await RoarFlutter.getAndroidEnvironment(), isNull);
    });

    test(
      'requesting OpenCL on desktop fails with RoarStatus.backend from native core',
      () async {
        RoarFlutter.isAndroidOverride = false;

        await expectLater(
          RoarFlutter.loadEngine(
            const RoarEngineOptions(
              modelPath: 'definitely-missing-roar-model.gguf',
              backend: RoarBackend.opencl,
            ),
          ),
          throwsA(
            isA<RoarException>().having(
              (e) => e.status,
              'status',
              RoarStatus.backend,
            ),
          ),
        );
      },
    );
  });
}
