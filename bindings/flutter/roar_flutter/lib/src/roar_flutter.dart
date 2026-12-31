import 'dart:io';
import 'dart:typed_data';

import 'package:meta/meta.dart';
import 'package:roar_dart/roar_dart.dart' as dart_ffi
    show
        HardwareReason,
        RoarCancelToken,
        RoarEngine,
        RoarException,
        RoarLibrary,
        RoarModelInfo,
        RoarOptions,
        Route,
        StoredModel,
        TranscribeResult,
        currentJob;

import 'android_environment.dart';
import 'android_types.dart';

/// Direct-FFI engine wrapper typed exclusively in `roar_flutter`'s exported
/// contract types ([Route], [TranscribeOptions], [TranscribeResult],
/// [HardwareReason], and [RoarVoiceError]).
final class RoarFfiEngine {
  RoarFfiEngine._(this._inner);

  final dart_ffi.RoarEngine _inner;

  dart_ffi.RoarLibrary get library => _inner.library;
  dart_ffi.RoarModelInfo get modelInfo => _inner.modelInfo;
  dart_ffi.StoredModel? get storedModel => _inner.storedModel;
  bool get isDisposed => _inner.isDisposed;

  Route get route => Route.values[_inner.route.index];

  bool get isHardwareYielded => _inner.isHardwareYielded;

  void cancel([int job = dart_ffi.currentJob]) => _inner.cancel(job);

  bool yieldHardware({int timeoutMs = 1000}) {
    try {
      return _inner.yieldHardware(timeoutMs: timeoutMs);
    } on dart_ffi.RoarException catch (e) {
      throw _mapError(e);
    }
  }

  void resumeHardware() {
    try {
      _inner.resumeHardware();
    } on dart_ffi.RoarException catch (e) {
      throw _mapError(e);
    }
  }

  Future<TranscribeResult> transcribe(
    Float32List samples, {
    TranscribeOptions? options,
    dart_ffi.RoarCancelToken? cancelToken,
  }) async {
    try {
      final res = await _inner.transcribe(
        samples,
        job: options?.job,
        hints: options?.hints,
        language: options?.language,
        strict: options?.strict,
        cancelToken: cancelToken,
      );
      return _mapResult(res);
    } on dart_ffi.RoarException catch (e) {
      throw _mapError(e);
    }
  }

  Future<void> dispose() => _inner.dispose();

  static RoarVoiceError _mapError(dart_ffi.RoarException e) =>
      RoarVoiceError.core(ErrorKind.fromNativeStatus(e.kind.code), e.detail);

  static HardwareReason? _mapReason(dart_ffi.HardwareReason? reason) =>
      switch (reason) {
        null || dart_ffi.HardwareReason.none => null,
        dart_ffi.HardwareReason.npuBusy => HardwareReason.npuBusy,
        dart_ffi.HardwareReason.npuFailed => HardwareReason.npuFailed,
        dart_ffi.HardwareReason.notSupported => HardwareReason.notSupported,
        dart_ffi.HardwareReason.appRequest => HardwareReason.appRequest,
      };

  static TranscribeResult _mapResult(dart_ffi.TranscribeResult res) =>
      TranscribeResult(
        job: res.job,
        route: Route.values[res.route.index],
        fellBack: res.fellBack,
        fallbackReason: _mapReason(res.fallbackReason),
        hardwareWaitMs: res.hardwareWaitMs,
        firstOutputMs: res.firstOutputMs,
        totalMs: res.totalMs,
        stopped: res.stopped,
        text: res.text,
        routeDetail: res.routeDetail,
        language: res.language,
        audioMs: res.audioMs,
        melMs: res.melMs,
        encodeMs: res.encodeMs,
        decodeMs: res.decodeMs,
        swapMs: res.swapMs,
      );
}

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
  /// opens the native library, and loads a [RoarFfiEngine].
  ///
  /// When `options.route` is explicitly [Route.npu] and no `dspLibDir` is available on
  /// Android, throws [RoarVoiceError] with [ErrorKind.hardwareFailed].
  static Future<RoarFfiEngine> loadEngine(
    String modelPath, {
    RoarOptions options = const RoarOptions(),
    String? dspLibDir,
    String? pipelineCacheDir,
    RoarAndroidLibrary? androidLibrary,
    String? libraryPath,
  }) async {
    final route = options.route;
    if (options.skipRoutes.contains(Route.auto)) {
      throw RoarVoiceError.core(
        ErrorKind.invalidUse,
        'skipRoutes must not contain Route.auto',
      );
    }
    final effectiveSkip =
        route == Route.auto ? options.skipRoutes : const <Route>{};
    if (route == Route.auto &&
        effectiveSkip.contains(Route.npu) &&
        effectiveSkip.contains(Route.gpu) &&
        effectiveSkip.contains(Route.cpu)) {
      throw RoarVoiceError.core(
        ErrorKind.invalidUse,
        'skipRoutes cannot skip all routes under Route.auto',
      );
    }
    final ffiRoute = dart_ffi.Route.values[route.index];
    final ffiSkipRoutes = options.skipRoutes
        .map((r) => dart_ffi.Route.values[r.index])
        .toSet();
    if (!_isAndroid) {
      final lib = openLibrary(path: libraryPath);
      final inner = await dart_ffi.RoarEngine.load(
        dart_ffi.RoarOptions(
          modelPath: modelPath,
          route: ffiRoute,
          threads: options.threads,
          lowPriority: options.lowPriority,
          npuWaitMs: options.npuWaitMs,
          dspLibDir: dspLibDir,
          pipelineCacheDir: pipelineCacheDir,
          strict: options.strict,
          skipRoutes: ffiSkipRoutes,
        ),
        library: lib,
      );
      return RoarFfiEngine._(inner);
    }

    final env = await RoarPlatformChannel.getEnvironment();
    final desired =
        androidLibrary ??
        resolveAndroidLibrary(route, supportedAbis: env.supportedAbis);

    final needsDsp =
        desired == RoarAndroidLibrary.hexagon &&
        (route == Route.npu ||
            (route == Route.auto && !effectiveSkip.contains(Route.npu)));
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
        (desired == RoarAndroidLibrary.vulkan ||
            desired == RoarAndroidLibrary.hexagon) &&
        (route == Route.gpu ||
            (route == Route.auto && !effectiveSkip.contains(Route.gpu)));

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
      skipRoutes: ffiSkipRoutes,
    );

    final lib = openLibrary(
      route: route,
      androidLibrary: desired,
      path: libraryPath,
    );
    final inner = await dart_ffi.RoarEngine.load(effectiveOptions, library: lib);
    return RoarFfiEngine._(inner);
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
