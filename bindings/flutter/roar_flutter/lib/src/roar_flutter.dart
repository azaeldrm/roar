import 'dart:io';

import 'package:meta/meta.dart';
import 'package:roar_dart/roar_dart.dart' as dart_ffi
    show RoarEngine, RoarLibrary, RoarOptions, Route;

import 'android_environment.dart';
import 'android_types.dart';

/// Android native library selector for Roar's Draft 7 C ABI.
///
/// Android ships a single unified `libroar.so` supporting CPU, Vulkan GPU, and
/// Hexagon NPU execution in one library, so every profile maps to `'libroar.so'`.
enum RoarAndroidLibrary {
  /// Unified native library (`libroar.so`, `arm64-v8a` + `x86_64`).
  cpu('libroar.so'),

  /// Unified native library with Vulkan GPU support (`libroar.so`, `arm64-v8a`).
  vulkan('libroar.so'),

  /// Unified native library with Hexagon NPU + Vulkan GPU support (`libroar.so`, `arm64-v8a`).
  hexagon('libroar.so');

  const RoarAndroidLibrary(this.fileName);

  /// Shared library filename packaged inside the Android AAR (`libroar.so`).
  final String fileName;
}

/// Flutter entry point for Roar direct-FFI access on Android and desktop platforms.
abstract final class RoarFlutter {
  static RoarAndroidLibrary? _selectedAndroidLibrary;
  static dart_ffi.RoarLibrary? _openedAndroidLibrary;

  /// Test hook to simulate Android or desktop behavior in host unit tests.
  @visibleForTesting
  static bool? isAndroidOverride;

  /// Test hook to intercept [dart_ffi.RoarLibrary.open] calls in host unit tests.
  @visibleForTesting
  static dart_ffi.RoarLibrary Function({String? path})? libraryOpenerOverride;

  static bool get _isAndroid => isAndroidHost;

  /// Whether the current host is Android (honoring [isAndroidOverride] in tests).
  static bool get isAndroidHost => isAndroidOverride ?? Platform.isAndroid;

  static dart_ffi.RoarLibrary _openNativeLibrary({String? path}) {
    final override = libraryOpenerOverride;
    if (override != null) {
      return override(path: path);
    }
    return dart_ffi.RoarLibrary.open(path: path);
  }

  /// The Android library profile last selected for this process, or `null`.
  static RoarAndroidLibrary? get selectedAndroidLibrary =>
      _selectedAndroidLibrary;

  /// Maps a requested Draft 7 [Route] to the corresponding [RoarAndroidLibrary]
  /// profile. All profiles resolve to the unified `libroar.so`.
  static RoarAndroidLibrary resolveAndroidLibrary(
    Route route, {
    List<String>? supportedAbis,
  }) {
    switch (route) {
      case Route.cpu:
        return RoarAndroidLibrary.cpu;
      case Route.gpu:
        return RoarAndroidLibrary.vulkan;
      case Route.npu:
        return RoarAndroidLibrary.hexagon;
      case Route.auto:
        if (supportedAbis != null && !supportedAbis.contains('arm64-v8a')) {
          return RoarAndroidLibrary.cpu;
        }
        return RoarAndroidLibrary.hexagon;
    }
  }

  /// Records the preferred Android library profile for this process.
  static RoarAndroidLibrary selectAndroidLibrary(RoarAndroidLibrary library) {
    _selectedAndroidLibrary = library;
    return library;
  }

  /// Extracts `assets/dsp/libroar_dsp_skel_v{73,75,79}.so` atomically on Android.
  static Future<String?> prepareHexagonDsp() async {
    if (!_isAndroid) {
      return null;
    }
    return RoarPlatformChannel.prepareHexagonDsp();
  }

  /// Returns the app-private cache directory for Vulkan pipelines on Android.
  static Future<String?> getVulkanCacheDir() async {
    if (!_isAndroid) {
      return null;
    }
    return RoarPlatformChannel.getVulkanCacheDir();
  }

  /// Returns `Build.SUPPORTED_ABIS` on Android, or an empty list on desktop.
  static Future<List<String>> getSupportedAbis() async {
    if (!_isAndroid) {
      return const <String>[];
    }
    return RoarPlatformChannel.getSupportedAbis();
  }

  /// Returns DSP directory, Vulkan cache directory, and supported ABIs on Android.
  static Future<RoarAndroidEnvironment?> getAndroidEnvironment() async {
    if (!_isAndroid) {
      return null;
    }
    return RoarPlatformChannel.getEnvironment();
  }

  /// Opens [dart_ffi.RoarLibrary] for the current platform.
  static dart_ffi.RoarLibrary openLibrary({
    Route route = Route.cpu,
    RoarAndroidLibrary? androidLibrary,
    String? path,
  }) {
    if (_isAndroid) {
      final desired = androidLibrary ?? resolveAndroidLibrary(route);

      final cached = _openedAndroidLibrary;
      if (cached != null && path == null) {
        _selectedAndroidLibrary = desired;
        return cached;
      }

      final opened = _openNativeLibrary(path: path ?? 'libroar.so');
      _selectedAndroidLibrary = desired;
      if (path == null) {
        _openedAndroidLibrary = opened;
      }
      return opened;
    }

    return _openNativeLibrary(path: path);
  }

  /// Prepares platform directories (DSP skeleton and Vulkan cache on Android),
  /// opens the native library, and loads a [dart_ffi.RoarEngine].
  ///
  /// When `options.route` is explicitly [Route.npu] and no `dspLibDir` is available on
  /// Android, throws [RoarVoiceError] with [ErrorKind.hardwareFailed].
  static Future<dart_ffi.RoarEngine> loadEngine(
    String modelPath, {
    RoarOptions options = const RoarOptions(),
    String? dspLibDir,
    String? pipelineCacheDir,
    RoarAndroidLibrary? androidLibrary,
    String? libraryPath,
  }) async {
    final route = options.route;
    final ffiRoute = dart_ffi.Route.values[route.index];
    if (!_isAndroid) {
      final lib = openLibrary(path: libraryPath);
      return dart_ffi.RoarEngine.load(
        dart_ffi.RoarOptions(
          modelPath: modelPath,
          route: ffiRoute,
          threads: options.threads,
          lowPriority: options.lowPriority,
          npuWaitMs: options.npuWaitMs,
          dspLibDir: dspLibDir,
          pipelineCacheDir: pipelineCacheDir,
          strict: options.strict,
        ),
        library: lib,
      );
    }

    final env = await RoarPlatformChannel.getEnvironment();
    final desired =
        androidLibrary ??
        resolveAndroidLibrary(route, supportedAbis: env.supportedAbis);

    final needsDsp =
        desired == RoarAndroidLibrary.hexagon &&
        (route == Route.npu || route == Route.auto);
    final effectiveDspDir = dspLibDir ?? (needsDsp ? env.dspLibDir : null);

    if (route == Route.npu &&
        (effectiveDspDir == null || effectiveDspDir.isEmpty)) {
      throw RoarVoiceError.core(
        ErrorKind.hardwareFailed,
        'Hexagon DSP library could not be extracted (dspLibDir is null). '
        'Ensure assets/dsp/libroar_dsp_skel_v{73,75,79}.so are packaged or '
        'fall back to another route.',
      );
    }

    final needsVulkanCache =
        desired == RoarAndroidLibrary.vulkan ||
        desired == RoarAndroidLibrary.hexagon;

    final effectiveOptions = dart_ffi.RoarOptions(
      modelPath: modelPath,
      route: ffiRoute,
      threads: options.threads,
      lowPriority: options.lowPriority,
      npuWaitMs: options.npuWaitMs,
      dspLibDir: effectiveDspDir,
      pipelineCacheDir:
          pipelineCacheDir ?? (needsVulkanCache ? env.vulkanCacheDir : null),
      strict: options.strict,
    );

    final lib = openLibrary(
      route: route,
      androidLibrary: desired,
      path: libraryPath,
    );
    return dart_ffi.RoarEngine.load(effectiveOptions, library: lib);
  }

  /// Resets the cached Android library handle and test overrides.
  @visibleForTesting
  static void resetForTesting() {
    _selectedAndroidLibrary = null;
    _openedAndroidLibrary = null;
    isAndroidOverride = null;
    libraryOpenerOverride = null;
  }
}
