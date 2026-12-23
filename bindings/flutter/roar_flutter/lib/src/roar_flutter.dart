import 'dart:io';

import 'package:meta/meta.dart';
import 'package:roar_dart/roar_dart.dart';

import 'android_environment.dart';

/// The three Android native libraries that export Roar's C ABI.
///
/// Only ONE of these may be loaded per Android process, chosen before first use.
/// `libroar_opencl.so` exports JNI symbols only and cannot be used through FFI.
enum RoarAndroidLibrary {
  /// CPU-only library (`libroar.so`, `arm64-v8a` + `x86_64`).
  cpu('libroar.so'),

  /// Vulkan GPU + CPU library (`libroar_vulkan.so`, `arm64-v8a`).
  vulkan('libroar_vulkan.so'),

  /// Hexagon v75 NPU + Vulkan GPU + CPU library (`libroar_hexagon.so`, `arm64-v8a`).
  hexagon('libroar_hexagon.so');

  const RoarAndroidLibrary(this.fileName);

  /// Shared library filename packaged inside the Android AAR.
  final String fileName;
}

/// Flutter entry point for Roar on Android and desktop platforms.
///
/// On Android:
/// - Enforces choosing exactly ONE C-ABI library (`libroar.so`,
///   `libroar_vulkan.so`, or `libroar_hexagon.so`) per process before first use.
///   The choice is locked only after opening the library succeeds, so a failed
///   open (for example Vulkan on an x86_64 emulator) still permits falling back
///   to CPU.
/// - Rejects [RoarBackend.opencl] with a clear [UnsupportedError] because
///   `libroar_opencl.so` exports JNI symbols only.
/// - Extracts `assets/dsp/libggml-htp-v75.so` and prepares the Vulkan pipeline
///   cache directory through the Android Kotlin plugin.
///
/// On desktop (Linux, macOS, Windows):
/// - Opens the bundled or user-supplied `libroar` via [RoarLibrary.open].
abstract final class RoarFlutter {
  static RoarAndroidLibrary? _selectedAndroidLibrary;
  static RoarLibrary? _openedAndroidLibrary;

  /// Test hook to simulate Android or desktop behavior in host unit tests.
  @visibleForTesting
  static bool? isAndroidOverride;

  /// Test hook to intercept [RoarLibrary.open] calls in host unit tests.
  @visibleForTesting
  static RoarLibrary Function({String? path})? libraryOpenerOverride;

  static bool get _isAndroid => isAndroidHost;

  /// Whether the current host is Android (honoring [isAndroidOverride] in tests).
  static bool get isAndroidHost => isAndroidOverride ?? Platform.isAndroid;

  static RoarLibrary _openNativeLibrary({String? path}) {
    final override = libraryOpenerOverride;
    if (override != null) {
      return override(path: path);
    }
    return RoarLibrary.open(path: path);
  }

  /// The Android C-ABI library locked for this process, or `null` if none has
  /// been selected yet.
  static RoarAndroidLibrary? get selectedAndroidLibrary =>
      _selectedAndroidLibrary;

  /// Maps a requested [RoarBackend] to the single Android C-ABI library that
  /// supports it.
  ///
  /// Throws [UnsupportedError] when [backend] is [RoarBackend.opencl].
  static RoarAndroidLibrary resolveAndroidLibrary(
    RoarBackend backend, {
    List<String>? supportedAbis,
  }) {
    switch (backend) {
      case RoarBackend.opencl:
        throw UnsupportedError(
          'OpenCL is not available via Dart FFI on Android: '
          'libroar_opencl.so exports JNI symbols only. '
          'Use RoarBackend.vulkan, RoarBackend.hexagon, or RoarBackend.cpu.',
        );
      case RoarBackend.cpu:
        return RoarAndroidLibrary.cpu;
      case RoarBackend.vulkan:
      case RoarBackend.gpu:
        return RoarAndroidLibrary.vulkan;
      case RoarBackend.hexagon:
        return RoarAndroidLibrary.hexagon;
      case RoarBackend.auto:
        if (supportedAbis != null && !supportedAbis.contains('arm64-v8a')) {
          return RoarAndroidLibrary.cpu;
        }
        return RoarAndroidLibrary.hexagon;
    }
  }

  static void _checkAndroidLibraryConflict(RoarAndroidLibrary desired) {
    final current = _selectedAndroidLibrary;
    if (current != null && current != desired) {
      throw StateError(
        'Android allows only one Roar C-ABI library per process: '
        'already locked to ${current.fileName}, cannot switch to '
        '${desired.fileName}. Choose the library before first use.',
      );
    }
  }

  /// Locks the process-wide Android native library choice before first use.
  ///
  /// Calling this again with the same [library] is allowed; calling it with a
  /// different [library] throws [StateError].
  static RoarAndroidLibrary selectAndroidLibrary(RoarAndroidLibrary library) {
    _checkAndroidLibraryConflict(library);
    _selectedAndroidLibrary = library;
    return library;
  }

  /// Extracts `assets/dsp/libggml-htp-v75.so` to a versioned folder atomically
  /// on Android and returns its directory path.
  ///
  /// Returns `null` on non-Android platforms or when Hexagon DSP assets are not
  /// packaged.
  static Future<String?> prepareHexagonDsp() async {
    if (!_isAndroid) {
      return null;
    }
    return RoarPlatformChannel.prepareHexagonDsp();
  }

  /// Returns the app-private cache directory for Vulkan pipelines on Android,
  /// or `null` on non-Android platforms.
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

  /// Opens [RoarLibrary] for the current platform.
  ///
  /// On Android:
  /// - Rejects [RoarBackend.opencl] with [UnsupportedError].
  /// - Enforces ONE of `libroar.so`, `libroar_vulkan.so`, or
  ///   `libroar_hexagon.so` per process, locking the choice only after opening
  ///   succeeds so failed opens still allow fallback to another library.
  ///
  /// On desktop, opens [path] if given or uses [RoarLibrary.open] lookup rules
  /// (finding the bundled `libroar.so` / `roar.dll` / `libroar.dylib`).
  static RoarLibrary openLibrary({
    RoarBackend backend = RoarBackend.cpu,
    RoarAndroidLibrary? androidLibrary,
    String? path,
  }) {
    if (_isAndroid) {
      if (backend == RoarBackend.opencl) {
        // Always reject OpenCL on Android, even if androidLibrary was supplied.
        resolveAndroidLibrary(RoarBackend.opencl);
      }
      final desired = androidLibrary ?? resolveAndroidLibrary(backend);
      _checkAndroidLibraryConflict(desired);

      final cached = _openedAndroidLibrary;
      if (cached != null &&
          _selectedAndroidLibrary == desired &&
          path == null) {
        return cached;
      }

      final opened = _openNativeLibrary(path: path ?? desired.fileName);
      // Lock the process-wide choice ONLY after opening succeeds.
      _selectedAndroidLibrary = desired;
      if (path == null) {
        _openedAndroidLibrary = opened;
      }
      return opened;
    }

    return _openNativeLibrary(path: path);
  }

  /// Prepares platform directories (DSP skeleton and Vulkan cache on Android),
  /// opens the matching native library, and loads a [RoarEngine].
  ///
  /// On Android:
  /// - Rejects [RoarBackend.opencl] for both [RoarEngineOptions.backend] and
  ///   [RoarEngineOptions.decoderBackend] with [UnsupportedError].
  /// - When [RoarEngineOptions.backend] is explicitly [RoarBackend.hexagon]
  ///   and no `dspLibDir` is available (extraction failed or asset missing),
  ///   throws [RoarException] with [RoarStatus.backend]. [RoarBackend.auto]
  ///   continues so the native engine can fall back to Vulkan or CPU.
  static Future<RoarEngine> loadEngine(
    RoarEngineOptions options, {
    RoarAndroidLibrary? androidLibrary,
    String? libraryPath,
  }) async {
    if (!_isAndroid) {
      final lib = openLibrary(path: libraryPath);
      return RoarEngine.load(options, library: lib);
    }

    if (options.backend == RoarBackend.opencl ||
        options.decoderBackend == RoarBackend.opencl) {
      resolveAndroidLibrary(RoarBackend.opencl);
    }

    final env = await RoarPlatformChannel.getEnvironment();
    final desired =
        androidLibrary ??
        resolveAndroidLibrary(
          options.backend,
          supportedAbis: env.supportedAbis,
        );

    final needsDsp =
        desired == RoarAndroidLibrary.hexagon &&
        (options.backend == RoarBackend.hexagon ||
            options.backend == RoarBackend.auto);
    final effectiveDspDir =
        options.dspLibDir ?? (needsDsp ? env.dspLibDir : null);

    if (options.backend == RoarBackend.hexagon &&
        (effectiveDspDir == null || effectiveDspDir.isEmpty)) {
      throw const RoarException(
        RoarStatus.backend,
        'Hexagon DSP library could not be extracted (dspLibDir is null). '
        'Ensure assets/dsp/libggml-htp-v75.so is packaged or fall back to '
        'another backend.',
      );
    }

    final needsVulkanCache =
        desired == RoarAndroidLibrary.vulkan ||
        desired == RoarAndroidLibrary.hexagon;

    final effectiveOptions = RoarEngineOptions(
      modelPath: options.modelPath,
      backend: options.backend,
      threads: options.threads,
      decoderBackend: options.decoderBackend,
      dspLibDir: effectiveDspDir,
      pipelineCacheDir:
          options.pipelineCacheDir ??
          (needsVulkanCache ? env.vulkanCacheDir : null),
      lowPriority: options.lowPriority,
    );

    final lib = openLibrary(
      backend: options.backend,
      androidLibrary: desired,
      path: libraryPath,
    );
    return RoarEngine.load(effectiveOptions, library: lib);
  }

  /// Resets the process-wide Android library selection lock and test overrides.
  @visibleForTesting
  static void resetForTesting() {
    _selectedAndroidLibrary = null;
    _openedAndroidLibrary = null;
    isAndroidOverride = null;
    libraryOpenerOverride = null;
  }
}
